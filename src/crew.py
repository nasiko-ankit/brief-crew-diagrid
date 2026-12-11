"""The CrewAI crew: one conductor Agent whose seven tools are the job's seven steps.

A job is two runs of the crew, with the human's choice between them:

    part one   plan_search → search_web → shortlist_sources            then ask: which source?
    part two   read_source → write_brief → add_to_graph → save_brief

Each run is one Diagrid CrewAI workflow (`agent_workflow`): the conductor's LLM turn picks the next
tool, the tool runs as its own activity, and so on. The conductor is offered only its part's tools
(the tool definitions in the workflow input) while every tool is registered, so one runner serves
both parts. The last tool of each part has `result_as_answer`, so the run ends right after it
without a closing LLM turn.

The tools take no arguments and return only "done, call X next": what a step works on and produces
is in the job's work record (work.py), so the model can neither change a step's input nor see any
web content.
"""

from __future__ import annotations

from typing import Any

from crewai import Agent
from crewai.tools import BaseTool
from diagrid.agent.crewai import workflow as diagrid_workflow
from diagrid.agent.crewai.models import (
    AgentConfig,
    AgentWorkflowInput,
    Message,
    MessageRole,
    TaskConfig,
    ToolDefinition,
)

import activities
import prompts
from steps import STEP_TOOL

PART_ONE, PART_TWO = "one", "two"
PARTS = {PART_ONE: ("plan", "search", "shortlist"), PART_TWO: ("read", "write", "graph", "save")}
TASKS = {PART_ONE: prompts.PART_ONE_TASK, PART_TWO: prompts.PART_TWO_TASK}
# The longer part is four tool turns; the rest is room for a turn the conductor gets wrong.
MAX_ITERATIONS = 10

DESCRIPTIONS = {
    "plan": "Step 1: plan the web search for the user's request.",
    "search": "Step 2: run the planned web search.",
    "shortlist": "Step 3: shortlist three sources for the user to choose from.",
    "read": "Step 4: read the source the user chose.",
    "write": "Step 5: write the brief from that source.",
    "graph": "Step 6: add the brief to the workspace graph briefs/brief-crew/graph.rl.",
    "save": "Step 7: save the brief as markdown in the workspace.",
}
LAST_OF_PART = {parts[-1] for parts in PARTS.values()}


class StepTool(BaseTool):
    """One step of the job. Its body runs in Diagrid's tool activity (activities.run_tool)."""

    def _run(self, **_ignored: Any) -> str:
        return activities.run_tool(self.name)


def build_tools() -> list[StepTool]:
    return [StepTool(name=STEP_TOOL[step], description=DESCRIPTIONS[step], result_as_answer=step in LAST_OF_PART)
            for parts in PARTS.values() for step in parts]


def build_agent(model: str) -> Agent:
    """The conductor. `model` is a label for CrewAI only: every turn uses the request's model,
    through the platform's LLM router (conductor.py)."""
    return Agent(role=prompts.CREW_ROLE, goal=prompts.CREW_GOAL, backstory=prompts.CREW_BACKSTORY,
                 tools=build_tools(), llm=model, allow_delegation=False, max_iter=MAX_ITERATIONS)


def tool_definition(tool: BaseTool) -> ToolDefinition:
    return ToolDefinition(name=tool.name, description=tool.description,
                          parameters={"type": "object", "properties": {}},
                          result_as_answer=bool(tool.result_as_answer))


def register_tools(agent: Agent) -> None:
    """Put the agent's tools in Diagrid's tool registry, where its tool activity looks them up.
    (Diagrid's runner does the same for durable runs.)"""
    diagrid_workflow.clear_tool_registry()
    for tool in agent.tools:
        diagrid_workflow.register_tool(tool.name, tool, tool_definition(tool))


def workflow_input(agent: Agent, part: str, run_id: str) -> dict:
    """The input of one run of Diagrid's `agent_workflow`, offering only this part's tools."""
    names = {STEP_TOOL[step] for step in PARTS[part]}
    task = TaskConfig(description=TASKS[part], expected_output=prompts.PART_EXPECTED_OUTPUT)
    config = AgentConfig(role=agent.role, goal=agent.goal, backstory=agent.backstory, model=str(agent.llm.model),
                         tool_definitions=[tool_definition(t) for t in agent.tools if t.name in names],
                         max_iter=MAX_ITERATIONS)
    first = Message(role=MessageRole.USER,
                    content=f"Please complete the following task:\n\n{task.description}\n\n"
                            f"Expected output: {task.expected_output}")
    return AgentWorkflowInput(agent_config=config, task_config=task, messages=[first], session_id=run_id,
                              max_iterations=MAX_ITERATIONS).to_dict()
