"""In-process runs: Diagrid's CrewAI workflow driven without Dapr, used when Catalyst is not set up.

`agent_workflow` is a plain generator that yields `ctx.call_activity(...)` and is sent each result.
`run_workflow` plays the Dapr worker's part for one run: it resolves each call by activity name,
exactly as Dapr does (the name an activity was registered under, else its function name), and
numbers the calls like Dapr's task ids. So the in-process agent runs the same workflow and the same
activities as the durable one; it only has no history to resume from after a restart.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from crewai import Agent
from diagrid.agent.crewai import agent_workflow

import crew
from activities import ACTIVITIES
from recovery import COMPLETED, GONE


@dataclass(frozen=True)
class ActivityCall:
    name: str
    input: Any


@dataclass(frozen=True)
class ActivityContext:
    workflow_id: str
    task_id: int


class WorkflowContext:
    def __init__(self, instance_id: str):
        self.instance_id = instance_id
        self.is_replaying = False

    def call_activity(self, activity: Callable | str, *, input: Any = None, **_options: Any) -> ActivityCall:
        if isinstance(activity, str):
            return ActivityCall(activity, input)
        return ActivityCall(activity.__dict__.get("_dapr_alternate_name") or activity.__name__, input)


def run_workflow(workflow: Callable, workflow_input: dict, activities: Mapping[str, Callable],
                 instance_id: str) -> Any:
    """Run one workflow instance to its end, calling each activity in this thread."""
    steps = workflow(WorkflowContext(instance_id), workflow_input)
    task_id = 0
    try:
        call = next(steps)
        while True:
            result = activities[call.name](ActivityContext(instance_id, task_id), call.input)
            task_id += 1
            call = steps.send(result)
    except StopIteration as finished:
        return finished.value


class InlineRunner:
    """Runs each part of a job in a worker thread, where the activities make their own event loops."""

    def __init__(self, agent: Agent, activities: Mapping[str, Callable] = ACTIVITIES):
        self._agent = agent
        self._activities = activities
        crew.register_tools(agent)

    def new_run_id(self, context_id: str) -> str:
        return f"crew-{context_id}-{uuid.uuid4().hex[:8]}"

    async def run(self, part: str, run_id: str) -> str:
        payload = crew.workflow_input(self._agent, part, run_id)
        await asyncio.to_thread(run_workflow, agent_workflow, payload, self._activities, run_id)
        return COMPLETED

    async def recover(self, run_id: str) -> str:
        return GONE  # an in-process run dies with its process: there is nothing to resume

    def shutdown(self) -> None:
        pass
