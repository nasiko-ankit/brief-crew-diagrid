"""Durable execution through Diagrid Catalyst (hosted Dapr), switched on by environment only.

Set these three as agent secrets and every part of a job is a Dapr workflow run of Diagrid's CrewAI
workflow, each conductor turn and each tool call a durable activity:

    DAPR_HTTP_ENDPOINT   the Catalyst project's HTTP endpoint
    DAPR_GRPC_ENDPOINT   the Catalyst project's gRPC endpoint
    DAPR_API_TOKEN       the API token of THIS agent's own Catalyst App ID

Use an App ID of its own: two agents sharing one would pull each other's workflow work.

None set → the agent runs in process (inline.py). Some but not all → it logs which are missing and
runs in process. There is no Dapr sidecar: the SDK reaches Catalyst outbound only, and the workflow
worker pulls its work over that stream, so Catalyst never calls into the agent.
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from collections.abc import Mapping

from crewai import Agent

import crew
from activities import ACTIVITIES, LLM_ACTIVITY, TOOL_ACTIVITY
from recovery import COMPLETED, FAILED, GONE, RUNNING

log = logging.getLogger("brief_crew.durable")

CATALYST_ENV = ("DAPR_HTTP_ENDPOINT", "DAPR_GRPC_ENDPOINT", "DAPR_API_TOKEN")
WORKFLOW_NAME = "brief-crew"
# A turn waits up to RECOVER_WAIT_SECONDS for an interrupted run, or up to TURN_TIMEOUT_SECONDS for
# its own; both stay below Nasiko's per-hop agent call budget (AGENT_CALL_TIMEOUT_SECS, 600).
RECOVER_WAIT_SECONDS = 60
TURN_TIMEOUT_SECONDS = 500


def missing_settings(env: Mapping[str, str] | None = None) -> list[str]:
    env = os.environ if env is None else env
    return [name for name in CATALYST_ENV if not env.get(name, "").strip()]


def catalyst_requested(env: Mapping[str, str] | None = None) -> bool:
    return len(missing_settings(env)) < len(CATALYST_ENV)


def _runner_class():
    """Diagrid's CrewAI runner, registering OUR two activities under its activity names.

    Its `agent_workflow` schedules `call_llm_activity` and `execute_tool_activity` by name; the
    library's own functions are never registered, so Dapr resolves those names to ours
    (activities.py). Imported lazily: the import needs the durable-mode dependencies only."""
    from diagrid.agent.crewai import DaprWorkflowAgentRunner, agent_workflow

    class BriefCrewRunner(DaprWorkflowAgentRunner):
        def _register_workflow_components(self) -> None:
            self._workflow_runtime.register_workflow(agent_workflow, name=self.workflow_name)
            for name in (LLM_ACTIVITY, TOOL_ACTIVITY):
                self._workflow_runtime.register_activity(ACTIVITIES[name], name=name)

    return BriefCrewRunner


class CatalystRunner:
    """One Catalyst workflow instance per part of a job; the run id is the instance id."""

    def __init__(self, agent: Agent):
        from dapr.ext.workflow import DaprWorkflowClient
        from diagrid.agent.crewai import agent_workflow

        self._agent = agent
        self._workflow = agent_workflow
        # The runner also puts the agent's tools in Diagrid's tool registry.
        self._runner = _runner_class()(agent, name=WORKFLOW_NAME, max_iterations=crew.MAX_ITERATIONS)
        self._runner.start()
        self._client = DaprWorkflowClient()
        log.info("durable mode: each part of a job is a Catalyst workflow (%s)", self._runner.workflow_name)

    def new_run_id(self, context_id: str) -> str:
        return f"crew-{context_id}-{uuid.uuid4().hex[:8]}"

    async def run(self, part: str, run_id: str) -> str:
        payload = crew.workflow_input(self._agent, part, run_id)
        # Scheduling and waiting are blocking gRPC calls: keep them off the event loop.
        await asyncio.to_thread(self._client.schedule_new_workflow, workflow=self._workflow, input=payload,
                                instance_id=run_id)
        return await asyncio.to_thread(self._wait, run_id, TURN_TIMEOUT_SECONDS, True)

    async def recover(self, run_id: str) -> str:
        return await asyncio.to_thread(self._wait, run_id, RECOVER_WAIT_SECONDS, False)

    def _wait(self, run_id: str, seconds: int, own_run: bool) -> str:
        from dapr.ext.workflow import WorkflowStatus

        try:
            state = self._client.wait_for_workflow_completion(run_id, timeout_in_seconds=seconds)
        except TimeoutError:
            if own_run:
                raise  # the turn fails; the job stays pending and the next message or GetTask collects it
            return RUNNING
        if state is None:
            return GONE
        if state.runtime_status == WorkflowStatus.COMPLETED:
            return COMPLETED
        log.info("run %s ended %s", run_id, state.runtime_status.name)
        return FAILED

    def shutdown(self) -> None:
        self._runner.shutdown()
