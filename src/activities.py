"""The crew's two workflow activities, under the names Diagrid's CrewAI workflow calls them by.

Diagrid's `agent_workflow` (left as it is) loops `call_llm_activity` → `execute_tool_activity`
and schedules both by name. We register our own functions under those two names (durable.py; the
in-process driver in inline.py looks them up the same way), so the workflow runs ours:

- `call_llm_activity`  the conductor's turn (conductor.py) through the LLM router, with the
  request's traceparent; recorded, uncharged, in the job's turn list (ledger.py).
- `execute_tool_activity`  Diagrid's own tool activity, unchanged, wrapped so the CrewAI tool it
  runs knows which activity it is (`run#task`) — see crew.py.

How the request reaches an activity: an activity may run in a worker thread, or in a new process
after a restart, so nothing can ride in memory. Before a run starts, job.py writes the TURN RECORD
`turn/<run_id>` — job id, part, traceparent, model, date — to the platform's state store, and the
run id is the workflow instance id. Every activity reads `ctx.workflow_id`, loads that record and
builds its own LLM, gateway and store clients from the environment the platform injects
(`configure` sets the factory once at start-up). The record outlives the pod, so the activities
Catalyst runs on the replacement pod carry the original request's traceparent.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from diagrid.agent.crewai import workflow as diagrid_workflow
from diagrid.agent.crewai.models import CallLlmInput

import conductor
import ledger
import steps
import work
from nasiko_mcp import NasikoMcpClient
from store import Kv

log = logging.getLogger("brief_crew.activities")

LLM_ACTIVITY = "call_llm_activity"
TOOL_ACTIVITY = "execute_tool_activity"

ClientFactory = Callable[[], tuple[Any, NasikoMcpClient | None, Kv]]
_clients: ClientFactory | None = None

# The activity a tool runs in, set only around one synchronous execute_tool_activity call.
_activity: ContextVar[str | None] = ContextVar("brief_crew_activity", default=None)


@dataclass(frozen=True)
class Turn:
    job_id: str
    part: str
    traceparent: str
    model: str
    today: str

    def to_dict(self) -> dict:
        return {"job_id": self.job_id, "part": self.part, "traceparent": self.traceparent,
                "model": self.model, "today": self.today}


def configure(clients: ClientFactory) -> None:
    """Set how an activity builds its LLM, gateway and store clients (once, at start-up)."""
    global _clients
    _clients = clients


def turn_key(run_id: str) -> str:
    return f"turn/{run_id}"


async def save_turn(kv: Kv, run_id: str, turn: Turn) -> None:
    await kv.put(turn_key(run_id), turn.to_dict())


def activity_id(ctx: Any) -> str:
    return f"{ctx.workflow_id}#{ctx.task_id}"


@asynccontextmanager
async def _turn_deps(run_id: str) -> AsyncIterator[tuple[steps.Deps, Turn]]:
    if _clients is None:
        raise RuntimeError("activities.configure() was not called before the crew ran")
    llm, gateway, kv = _clients()
    try:
        row = await kv.get(turn_key(run_id))
        if row is None:
            raise RuntimeError(f"no turn record for run {run_id}")
        turn = Turn(**row[0])
        yield steps.Deps(llm=llm, model=turn.model, gateway=gateway, kv=kv, traceparent=turn.traceparent,
                         today=turn.today), turn
    finally:
        await llm.close()
        if gateway is not None:
            await gateway.aclose()
        await kv.aclose()


# --- call_llm_activity ------------------------------------------------------------------------------

def call_llm_activity(ctx: Any, input_data: dict) -> dict:
    return asyncio.run(_conductor_turn(ctx.workflow_id, activity_id(ctx), input_data))


async def _conductor_turn(run_id: str, activity: str, input_data: dict) -> dict:
    llm_input = CallLlmInput.from_dict(input_data)
    async with _turn_deps(run_id) as (deps, turn):
        state = await work.read(deps.kv, turn.job_id)
        stopped = bool(state.get("error") or state.get("pause"))  # stopped, or paused for an approval
        output = await conductor.decide(deps.llm, deps.model, deps.traceparent, llm_input, offer_tools=not stopped)
        await ledger.record_turn(deps.kv, turn.job_id, turn.part, activity,
                                 [call.name for call in output.message.tool_calls])
    return output.to_dict()


# --- execute_tool_activity ------------------------------------------------------------------------

def execute_tool_activity(ctx: Any, input_data: dict) -> dict:
    token = _activity.set(activity_id(ctx))
    try:
        return diagrid_workflow.execute_tool_activity(ctx, input_data)
    finally:
        _activity.reset(token)


def run_tool(tool: str) -> str:
    """The body of every crew tool: run its step for the activity calling it."""
    activity = _activity.get()
    if activity is None:
        raise RuntimeError(f"{tool} ran outside a workflow activity")
    run_id = activity.rsplit("#", 1)[0]
    return asyncio.run(_tool_step(steps.TOOL_STEP[tool], run_id, activity))


async def _tool_step(step: str, run_id: str, activity: str) -> str:
    async with _turn_deps(run_id) as (deps, turn):
        return await steps.run_tool_step(step, activity, turn.job_id, deps)


ACTIVITIES: dict[str, Callable[[Any, dict], dict]] = {LLM_ACTIVITY: call_llm_activity,
                                                       TOOL_ACTIVITY: execute_tool_activity}
