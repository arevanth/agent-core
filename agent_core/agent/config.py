"""What defines one agent: its model, limits, system prompt and tools."""
from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel

from agent_core.llm import LLMClient


@dataclass(frozen=True)
class Tool:
    definition: dict  # sent to the model: name, description, input_schema
    function: Callable  # run by our code when the model asks for this tool

    @property
    def name(self) -> str:
        return self.definition["name"]


@dataclass(frozen=True)
class AgentConfig:
    version: str               # shows up in Langfuse traces and eval run names
    llm: LLMClient             # the model and the provider, e.g. ClaudeClient(model="claude-opus-5-5")
    max_tokens: int
    max_turns: int
    system_prompt: str
    tools: tuple[Tool, ...]    # the only tools this agent can see or run
    # For agents other agents can call: when to use this agent. The caller reads it, not this agent.
    # (A2A calls this the agent's card.)
    description: str = ""
    # If set, run_agent returns the final answer as this model instead of text.
    output_format: type[BaseModel] | None = None
