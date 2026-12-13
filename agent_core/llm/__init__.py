"""
LLM access for the app. Callers get a client with make_llm(provider, model)
and use the LLMClient interface; they never import a provider SDK.

To add a provider (e.g. OpenAI): write a class implementing LLMClient like
ClaudeClient, add it to _PROVIDERS, and add the name to Provider. Then a
config can use provider="openai".
"""
import functools
from typing import Literal

from agent_core.llm.claude import ClaudeClient
from agent_core.llm.client import (
    LLMClient,
    LLMError,
    LLMRateLimitError,
    LLMResponse,
    LLMUnavailableError,
    Parsed,
    ToolCall,
    ToolResult,
)

Provider = Literal["anthropic"]

_PROVIDERS = {
    "anthropic": ClaudeClient,
}


@functools.cache
def make_llm(provider: Provider, model: str) -> LLMClient:
    """The client for this provider and model. Cheap: SDK clients are shared per process."""
    try:
        return _PROVIDERS[provider](model=model)
    except KeyError:
        raise ValueError(f"Unknown LLM provider {provider!r}; use one of {list(_PROVIDERS)}") from None


__all__ = [
    "ClaudeClient", "LLMClient", "LLMError", "LLMRateLimitError", "LLMResponse",
    "LLMUnavailableError", "Parsed", "Provider", "ToolCall", "ToolResult", "make_llm",
]
