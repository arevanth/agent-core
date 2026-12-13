"""LLMClient: what the agent loop, rag.py and the judge need from a model, with no provider's types in it.
ClaudeClient (llm/claude.py) is the implementation. Another provider is a new class with the same methods.

parse() returns a Parsed result: output is None (not an exception) when the reply is cut off or refused.
Provider SDK errors surface as LLMError / LLMRateLimitError / LLMUnavailableError.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel

StopReason = Literal["end", "tool_use", "max_tokens", "refusal"]
Output = TypeVar("Output", bound=BaseModel)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass(frozen=True)
class ToolResult:
    tool_call_id: str  # the ToolCall this answers
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: StopReason
    message: dict  # the reply in the provider's format, appended to messages as-is for the next call
    input_tokens: int  # all input, cached or not
    output_tokens: int


@dataclass(frozen=True)
class Parsed(Generic[Output]):
    output: Output | None  # None if the reply was cut off (max_tokens) or refused
    stop_reason: StopReason
    input_tokens: int
    output_tokens: int


class LLMError(RuntimeError):
    """Any failure calling the model that isn't one of the cases below."""


class LLMRateLimitError(LLMError):
    """The provider is rate limiting us. Callers may retry later (HTTP 429)."""


class LLMUnavailableError(LLMError):
    """Network error, timeout, or provider outage. Callers may retry (HTTP 502/503)."""


class LLMClient(ABC):
    model: str

    @abstractmethod
    def chat(self, system_prompt: str, messages: list[dict], tools: list[dict], max_tokens: int,
             force_answer: bool = False, output_format: type[BaseModel] | None = None) -> LLMResponse:
        """One model call. tools: name, description, input_schema each.
        force_answer: no more tool calls, answer now.
        output_format: if set, a text reply is JSON matching this model (tool calls are unaffected)."""

    @abstractmethod
    def tool_results_message(self, results: list[ToolResult], text: str = "") -> dict:
        """The message that sends tool results (and optional text) back to the model."""

    @abstractmethod
    def parse(self, prompt: str, output_format: type[Output], max_tokens: int,
              system_prompt: str = "") -> Parsed[Output]:
        """One model call whose answer is filled into output_format (structured output)."""
