"""The agent loop, shared by every agent: call the model, run the tools it asks for, repeat."""
from pydantic import BaseModel

from agent_core.agent.config import AgentConfig, Tool
from agent_core.llm import ToolCall, ToolResult
from agent_core.tracing import langfuse, observe


@observe(name="tool", as_type="tool", capture_input=False)
def run_tool(call: ToolCall, allowed_tools: tuple[Tool, ...]) -> ToolResult:
    """Run one tool the model asked for; return its output (or the error) as a ToolResult."""
    langfuse().update_current_span(name=call.name, input=call.input)  # show e.g. "describe_pod" in the trace
    try:
        # Only this agent's own tools can be found, so a tool outside its list is refused.
        tool = next((t for t in allowed_tools if t.name == call.name), None)
        if tool is None:
            return ToolResult(tool_call_id=call.id, content=f"tool {call.name} is not available to you", is_error=True)
        return ToolResult(tool_call_id=call.id, content=tool.function(**call.input))
    except Exception as e:
        return ToolResult(tool_call_id=call.id, content=f"tool failed: {e}", is_error=True)


WRAP_UP = ("Stop investigating now: your turn limit is used up. The tools above were not run. "
           "Write your answer with the evidence you already have, and say what you could not check.")


@observe(name="agent", as_type="agent")
def run_agent(user_message: str, config: AgentConfig) -> str | BaseModel | None:
    """Run one agent until it stops asking for tools; return its final text, or, if
    config.output_format is set, the final answer parsed into it (None if cut off)."""
    langfuse().update_current_span(name=config.version)  # e.g. "lead-v1" or "network-specialist-v1"
    llm = config.llm
    messages = [{"role": "user", "content": user_message}]
    tool_definitions = [t.definition for t in config.tools]  # what the model sees
    response = llm.chat(system_prompt=config.system_prompt, messages=messages, tools=tool_definitions,
                        max_tokens=config.max_tokens, output_format=config.output_format)
    turn = 0

    while response.stop_reason == "tool_use" and turn < config.max_turns:
        messages.append(response.message)
        tool_results = []
        for call in response.tool_calls:
            print(f"[{config.version} turn {turn}] {call.name}({call.input})", flush=True)
            tool_results.append(run_tool(call=call, allowed_tools=config.tools))
        messages.append(llm.tool_results_message(results=tool_results))
        response = llm.chat(system_prompt=config.system_prompt, messages=messages, tools=tool_definitions,
                            max_tokens=config.max_tokens, output_format=config.output_format)
        turn = turn + 1

    if response.stop_reason == "tool_use":
        # Out of turns while the model still wants tools. Every tool call needs a result,
        # so answer each with "not run", ask for the final answer, and forbid more tool calls.
        print(f"⚠️ {config.version} stopped early: hit max_turns; asking for its answer", flush=True)
        messages.append(response.message)
        not_run = [ToolResult(tool_call_id=c.id, content="not run", is_error=True) for c in response.tool_calls]
        messages.append(llm.tool_results_message(results=not_run, text=WRAP_UP))
        response = llm.chat(system_prompt=config.system_prompt, messages=messages, tools=tool_definitions,
                            max_tokens=config.max_tokens, force_answer=True,
                            output_format=config.output_format)

    if response.stop_reason == "max_tokens":
        print(f"⚠️ {config.version} stopped early: ran out of max_tokens", flush=True)

    if config.output_format is None:
        return response.text or None
    if response.stop_reason != "end" or not response.text:
        return None  # cut off (max_tokens) or refused: no complete answer to parse
    return config.output_format.model_validate_json(response.text)
