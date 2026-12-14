# agent-core

A small shared library for tool-using agents: a provider-neutral LLM client (with a Claude
implementation), a tool-use agent loop, and Langfuse tracing. Used by
[codebase-assistant](https://github.com/arevanth/codebase-assistant) and
[k8s-incident-agent](https://github.com/arevanth/k8s-incident-agent).

| Module | What it is |
|---|---|
| `agent_core.llm` | `LLMClient` interface (`chat`, `tool_results_message`, `parse`), `ClaudeClient`, provider-neutral errors, `make_llm(provider, model)` |
| `agent_core.agent` | `run_agent(user_message, AgentConfig)`: call the model, run the tools it asks for, repeat. Returns the final text, or, with `AgentConfig(output_format=SomePydanticModel)`, the answer parsed into that model; `Tool`, `AgentConfig` |
| `agent_core.tracing` | Langfuse `observe` / `langfuse()`; switched off when no `LANGFUSE_*` keys are set |

## The agent loop

```
user message ──▶ model ──▶ tool calls? ──yes──▶ run the tools ──▶ send results back ──┐
                   ▲                                                                   │
                   └───────────────────────────────────────────────────────────────────┘
                              no ──▶ final answer (text, or a Pydantic model)
```

- Only tools in the agent's config can run; a tool error goes back to the model as an error
  result instead of crashing the loop.
- After `max_turns` rounds of tool use, the model is told to stop and answer with what it has.
- Every model call and tool call is recorded in Langfuse (with token counts and cost) when keys are set.

## Example

```python
from pydantic import BaseModel
from agent_core.agent import AgentConfig, Tool, run_agent
from agent_core.llm import make_llm


def get_weather(city: str) -> str:
    return f"{city}: 21°C, sunny"


class Weather(BaseModel):
    city: str
    temp_c: int


weather_tool = Tool(
    definition={
        "name": "get_weather",
        "description": "Current weather for a city.",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
    function=get_weather,
)

agent = AgentConfig(
    version="weather-v1",
    llm=make_llm("anthropic", "claude-sonnet-5-5"),
    max_tokens=1024,
    max_turns=3,
    system_prompt="Answer weather questions using the tools.",
    tools=(weather_tool,),
    output_format=Weather,      # omit to get plain text back
)

print(run_agent("What's the weather in Paris?", agent))
# Weather(city='Paris', temp_c=21)
```

Set `ANTHROPIC_API_KEY` in the environment. For tracing, also set `LANGFUSE_PUBLIC_KEY`,
`LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL`.

## Use it from another project

```
uv add "agent-core @ git+https://github.com/arevanth/agent-core@v0.2.0"
```

Pin a tag, and bump it deliberately in each project after a release.

Note: `agent_core.tracing` checks the `LANGFUSE_*` keys when first imported, so entry points
must load `.env` before importing anything from `agent_core`.

## Adding a provider

Implement `LLMClient` (`agent_core/llm/client.py`) for the new provider, map its SDK errors to
the neutral `LLMError` classes, and register it in `_PROVIDERS` in `agent_core/llm/__init__.py`.
Projects then switch with `make_llm("<provider>", "<model>")`; the agent loop doesn't change.

## Release

1. Change code, bump `version` in `pyproject.toml`.
2. Commit, then `git tag vX.Y.Z && git push origin main --tags`.
3. In each project: `uv add "agent-core @ git+https://github.com/arevanth/agent-core@vX.Y.Z"`.
