# agent-core

Shared code for agent projects (codebase-assistant, k8s-incident-agent):

| Module | What it is |
|---|---|
| `agent_core.llm` | `LLMClient` interface (`chat`, `tool_results_message`, `parse`), `ClaudeClient`, neutral errors, `make_llm(provider, model)` |
| `agent_core.agent` | `run_agent(user_message, AgentConfig)`: call the model, run the tools it asks for, repeat. Returns the final text, or, with `AgentConfig(output_format=SomePydanticModel)`, the answer parsed into that model; `Tool`, `AgentConfig` |
| `agent_core.tracing` | Langfuse `observe` / `langfuse()`; switched off when no `LANGFUSE_*` keys are set |

## Use it from another project

```
uv add "agent-core @ git+https://github.com/arevanth/agent-core@v0.2.0"
```

Pin a tag, and bump it deliberately in each project after a release.

## Release

1. Change code, bump `version` in `pyproject.toml`.
2. Commit, then `git tag vX.Y.Z && git push origin main --tags`.
3. In each project: `uv add "agent-core @ git+https://github.com/arevanth/agent-core@vX.Y.Z"`.

Note: `agent_core.tracing` checks the `LANGFUSE_*` keys when first imported, so entry points
must load `.env` before importing anything from `agent_core`.
