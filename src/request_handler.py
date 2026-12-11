"""GetTask that finishes a task whose run Catalyst completed on the replacement pod.

The platform polls GetTask after a cut stream. A task still `working` whose job record is
`pending` is collected here: the finished task is saved and returned, and the job record moves on,
so the answer is delivered once whether or not the tab is still open.
"""

from __future__ import annotations

from a2a.server.context import ServerCallContext
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.types import GetTaskRequest, Task, TaskState
from a2a.utils.task import apply_history_length

from agent_executor import finished_task
from job import BriefAgent
from store import Kv

UNFINISHED = (TaskState.TASK_STATE_SUBMITTED, TaskState.TASK_STATE_WORKING)


class BriefRequestHandler(DefaultRequestHandler):
    def __init__(self, *args, agent: BriefAgent, kv: Kv, **kwargs):
        super().__init__(*args, **kwargs)
        self._agent = agent
        self._kv = kv

    async def on_get_task(self, params: GetTaskRequest, context: ServerCallContext) -> Task | None:
        task = await super().on_get_task(params, context)
        if task is None or task.status.state not in UNFINISHED:
            return task
        outcome = await self._agent.collect(task.context_id, self._kv)
        if outcome is None:
            return task
        # `task` may be trimmed to the request's history_length: save the full one.
        full = await self.task_store.get(params.id, context) or task
        done = finished_task(full, outcome)
        await self.task_store.save(done, context)
        return apply_history_length(done, params)
