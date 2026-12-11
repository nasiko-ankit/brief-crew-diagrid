"""One LLM turn of the crew's conductor, in place of Diagrid's `call_llm_activity` body.

Diagrid's own body calls `litellm.completion(model, messages, tools)` with no headers and no base
URL, so the Nasiko LLM router could neither attribute the call to the flow nor even be reached with
the injected OPENAI_BASE_URL. This turn makes the same decision from the same `CallLlmInput`, but
through the OpenAI client the platform configures, with the request's `traceparent` header (inside
the inbound OTel context, as tool_loop.py does for every other call), and:

- `tool_choice="required"` and no parallel calls while the job is running, so every turn is exactly
  one step's tool call; once a step has stopped the job (or paused it for an approval), no tools at
  all, so the next turn is the final answer and the workflow ends.
- Diagrid's message and output models, so its workflow loop reads the result unchanged.
"""

from __future__ import annotations

import json
from typing import Any

from diagrid.agent.crewai.models import (
    AgentConfig,
    CallLlmInput,
    CallLlmOutput,
    Message,
    MessageRole,
    TaskConfig,
    ToolCall,
    ToolDefinition,
)

from nasiko_mcp import MissingTraceparentError
from nasiko_trace import bound_traceparent

EMPTY_PARAMETERS = {"type": "object", "properties": {}}


def system_prompt(agent: AgentConfig, task: TaskConfig) -> str:
    return (f"You are {agent.role}.\n\nYour goal: {agent.goal}\n\n{agent.backstory}\n\n"
            f"Current task:\n{task.description}\n\nExpected output:\n{task.expected_output}")


def openai_messages(llm_input: CallLlmInput) -> list[dict]:
    messages = [{"role": "system", "content": system_prompt(llm_input.agent_config, llm_input.task_config)}]
    for message in llm_input.messages:
        messages.append(_openai_message(message))
    return messages


def _openai_message(message: Message) -> dict:
    if message.role == MessageRole.TOOL:
        return {"role": "tool", "tool_call_id": message.tool_call_id or "", "content": message.content or ""}
    if message.role == MessageRole.ASSISTANT:
        out: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
        if message.tool_calls:
            out["tool_calls"] = [{"id": call.id, "type": "function",
                                  "function": {"name": call.name, "arguments": json.dumps(call.args)}}
                                 for call in message.tool_calls]
        return out
    return {"role": "user", "content": message.content or ""}


def openai_tools(definitions: list[ToolDefinition]) -> list[dict]:
    return [{"type": "function", "function": {"name": d.name, "description": d.description,
                                              "parameters": d.parameters or EMPTY_PARAMETERS}}
            for d in definitions]


async def decide(llm: Any, model: str, traceparent: str | None, llm_input: CallLlmInput,
                 offer_tools: bool) -> CallLlmOutput:
    """One conductor turn through the LLM router. Raises without a traceparent: an unattributed
    call is refused by the router anyway, and must never be sent."""
    if not traceparent:
        raise MissingTraceparentError("the crew's LLM turn requires the inbound traceparent")
    request: dict[str, Any] = {"model": model, "messages": openai_messages(llm_input),
                               "extra_headers": {"traceparent": traceparent}}
    tools = openai_tools(llm_input.agent_config.tool_definitions) if offer_tools else []
    if tools:
        request.update(tools=tools, tool_choice="required", parallel_tool_calls=False)
    with bound_traceparent(traceparent):
        response = await llm.chat.completions.create(**request)
    reply = response.choices[0].message
    calls = [ToolCall(id=call.id, name=call.function.name, args=_arguments(call.function.arguments))
             for call in reply.tool_calls or []]
    return CallLlmOutput(message=Message(role=MessageRole.ASSISTANT, content=reply.content, tool_calls=calls),
                         is_final=not calls)


def _arguments(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}
