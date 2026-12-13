"""ClaudeClient: LLMClient on the Anthropic API. Everything Anthropic-specific lives in this file.

SDK errors are mapped to the neutral LLMError classes. parse() validates the JSON itself, so a
cut-off reply returns output=None (with its token counts) instead of raising.
"""
import functools
from contextlib import contextmanager
from dataclasses import dataclass

import anthropic
from pydantic import BaseModel, ValidationError

from agent_core.llm.client import (
    LLMClient,
    LLMError,
    LLMRateLimitError,
    LLMResponse,
    LLMUnavailableError,
    Output,
    Parsed,
    StopReason,
    ToolCall,
    ToolResult,
)
from agent_core.tracing import langfuse, observe

# $ per 1M tokens (input, output), for cost tracking. Update if prices change.
PRICES = {"claude-opus-5-5": (4.00, 20.00), "claude-sonnet-5-5": (2.00, 10.00)}
CACHE_READ = 0.05    # reading cached input costs 5% of the input price on these models
CACHE_WRITE = 1.25   # writing input to the 5-minute cache costs 125% of the input price

MAX_RETRIES = 4         # retried with backoff: connection errors, 408, 409, 429, 5xx
TIMEOUT_SECONDS = 120   # per request

STOP_REASONS: dict[str, StopReason] = {"tool_use": "tool_use", "max_tokens": "max_tokens", "refusal": "refusal"}


@functools.cache
def get_client() -> anthropic.Anthropic:
    """One SDK client for the process, created on first use (it needs ANTHROPIC_API_KEY)."""
    return anthropic.Anthropic(max_retries=MAX_RETRIES, timeout=TIMEOUT_SECONDS)


@contextmanager
def _neutral_errors():
    """Turn SDK exceptions into the provider-neutral ones callers handle."""
    try:
        yield
    except anthropic.RateLimitError as error:
        raise LLMRateLimitError(str(error)) from error
    except (anthropic.APIConnectionError, anthropic.InternalServerError) as error:
        # APIConnectionError includes timeouts; InternalServerError covers 5xx/overloaded.
        raise LLMUnavailableError(str(error)) from error
    except anthropic.APIError as error:
        raise LLMError(str(error)) from error


def _usage(u) -> dict:
    # The three input counts don't overlap: input_tokens is only the uncached part.
    return {
        "input": u.input_tokens,
        "input_cache_read": u.cache_read_input_tokens or 0,
        "input_cache_creation": u.cache_creation_input_tokens or 0,
        "output": u.output_tokens,
    }


def cost_of(model: str, usage: dict) -> dict | None:
    if model not in PRICES:
        return None
    in_price, out_price = PRICES[model]
    return {
        "input": usage["input"] * in_price / 1e6,
        "input_cache_read": usage["input_cache_read"] * in_price * CACHE_READ / 1e6,
        "input_cache_creation": usage["input_cache_creation"] * in_price * CACHE_WRITE / 1e6,
        "output": usage["output"] * out_price / 1e6,
    }


def _record(model: str, input: dict, response, usage: dict) -> None:
    """Record this call in Langfuse: what was sent, what came back, tokens and cost."""
    langfuse().update_current_generation(
        model=model,
        input=input,
        output=response.content,
        usage_details=usage,
        cost_details=cost_of(model=model, usage=usage),
        metadata={"stop_reason": response.stop_reason},
    )


def _total_input(usage: dict) -> int:
    return usage["input"] + usage["input_cache_read"] + usage["input_cache_creation"]


@dataclass(frozen=True)
class ClaudeClient(LLMClient):
    model: str

    @observe(name="claude", as_type="generation", capture_input=False, capture_output=False)
    def chat(self, system_prompt: str, messages: list[dict], tools: list[dict], max_tokens: int,
             force_answer: bool = False, output_format: type[BaseModel] | None = None) -> LLMResponse:
        with _neutral_errors():
            response = get_client().messages.create(
                model=self.model,
                max_tokens=max_tokens,
                cache_control={"type": "ephemeral"},  # cache everything up to the last message for the next turn
                system=system_prompt,
                messages=messages,
                tools=tools or anthropic.omit,  # omit = leave the field out when there are no tools
                tool_choice={"type": "none"} if force_answer else anthropic.omit,
                output_config={"format": {"type": "json_schema",
                                          "schema": anthropic.transform_schema(output_format)}}
                if output_format else anthropic.omit,
            )

        usage = _usage(response.usage)
        _record(self.model, {"system": system_prompt, "messages": messages}, response, usage)

        return LLMResponse(
            text="\n".join(b.text for b in response.content if b.type == "text"),
            tool_calls=[ToolCall(id=b.id, name=b.name, input=b.input)
                        for b in response.content if b.type == "tool_use"],
            stop_reason=STOP_REASONS.get(response.stop_reason, "end"),  # end_turn, stop_sequence -> end
            message={"role": "assistant", "content": response.content},  # sent back unchanged (e.g. thinking blocks)
            input_tokens=_total_input(usage),
            output_tokens=usage["output"],
        )

    def tool_results_message(self, results: list[ToolResult], text: str = "") -> dict:
        content = [{"type": "tool_result", "tool_use_id": r.tool_call_id, "content": r.content, "is_error": r.is_error}
                   for r in results]
        if text:
            content.append({"type": "text", "text": text})
        return {"role": "user", "content": content}

    @observe(name="claude", as_type="generation", capture_input=False, capture_output=False)
    def parse(self, prompt: str, output_format: type[Output], max_tokens: int,
              system_prompt: str = "") -> Parsed[Output]:
        with _neutral_errors():
            response = get_client().beta.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                # If the request is declined by a safety classifier, retry on a fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                system=system_prompt or anthropic.omit,
                messages=[{"role": "user", "content": prompt}],
                output_config={"format": {"type": "json_schema",
                                          "schema": anthropic.transform_schema(output_format)}},
            )

        usage = _usage(response.usage)
        _record(self.model, {"system": system_prompt, "prompt": prompt}, response, usage)

        stop_reason = STOP_REASONS.get(response.stop_reason, "end")
        output = None
        if stop_reason == "end":
            # The first block can be a thinking (or fallback) block, so find the text block.
            text = next((b.text for b in response.content if b.type == "text"), None)
            if text is not None:
                try:
                    output = output_format.model_validate_json(text)
                except ValidationError as error:
                    raise LLMError(f"{self.model} returned JSON that doesn't match "
                                   f"{output_format.__name__}: {error}") from error

        return Parsed(output=output, stop_reason=stop_reason,
                      input_tokens=_total_input(usage), output_tokens=usage["output"])
