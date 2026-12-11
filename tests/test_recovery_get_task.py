"""GetTask finishes a task whose run Catalyst completed on the replacement pod."""

from __future__ import annotations

import pytest
import respx
from a2a.server.context import ServerCallContext
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCard,
    GetTaskRequest,
    Message,
    Role,
    Task,
    TaskState,
    TaskStatus,
)
from support import (
    BRIEF,
    PLAN,
    SHORTLIST,
    FakeGateway,
    FakeLlm,
    LostReplyRunner,
    brief_agent,
    mock_platform,
    request,
)

import prompts
from agent_executor import BriefExecutor, finished_task
from job import BriefAgent, Outcome
from recovery import RUNNING
from request_handler import BriefRequestHandler
from store import MEMORY

CTX = "ctx-1"
TASK_ID = "task-1"
QUESTION = "Brief me on the latest Nvidia AI chip news."


def working_task(state=TaskState.TASK_STATE_WORKING) -> Task:
    return Task(id=TASK_ID, context_id=CTX, status=TaskStatus(state=state))


async def handler_for(agent: BriefAgent, task: Task) -> tuple[BriefRequestHandler, InMemoryTaskStore]:
    store = InMemoryTaskStore()
    await store.save(task, ServerCallContext())
    handler = BriefRequestHandler(agent_executor=BriefExecutor(agent, "m", MEMORY),
                                  task_store=store, agent_card=AgentCard(), agent=agent, kv=MEMORY)
    return handler, store


async def get(handler: BriefRequestHandler) -> Task:
    return await handler.on_get_task(GetTaskRequest(id=TASK_ID), ServerCallContext())


async def lose_the_reply(agent: BriefAgent, router, gw, model) -> None:
    mock_platform(router, gw, model)
    with pytest.raises(ConnectionError):
        await agent.answer(QUESTION, CTX, request())


async def test_get_task_delivers_a_run_finished_on_the_new_pod():
    gw, model = FakeGateway(), FakeLlm([PLAN, SHORTLIST, BRIEF])
    agent = brief_agent(LostReplyRunner())
    with respx.mock(assert_all_called=False) as router:
        await lose_the_reply(agent, router, gw, model)
        calls_before = (len(model.requests), len(gw.calls))
        handler, store = await handler_for(agent, working_task())

        task = await get(handler)

    assert task.status.state == TaskState.TASK_STATE_INPUT_REQUIRED
    assert [o["label"] for o in task.status.message.metadata["options"]] == [
        "1. Nvidia ships Blackwell Ultra", "2. Nvidia earnings beat", "3. Nvidia roadmap 2027", "Cancel"]
    stored = await store.get(TASK_ID, ServerCallContext())
    assert stored.status.state == TaskState.TASK_STATE_INPUT_REQUIRED
    assert (await MEMORY.get(f"job/{CTX}"))[0]["phase"] == "awaiting_choice"
    assert (len(model.requests), len(gw.calls)) == calls_before


async def test_get_task_with_history_length_saves_the_full_history_and_returns_a_trimmed_one():
    gw, model = FakeGateway(), FakeLlm([PLAN, SHORTLIST, BRIEF])
    agent = brief_agent(LostReplyRunner())
    seeded = working_task()
    for n in range(3):
        seeded.history.append(Message(role=Role.ROLE_USER, message_id=f"m{n}"))
    with respx.mock(assert_all_called=False) as router:
        await lose_the_reply(agent, router, gw, model)
        handler, store = await handler_for(agent, seeded)

        returned = await handler.on_get_task(GetTaskRequest(id=TASK_ID, history_length=1), ServerCallContext())

    stored = await store.get(TASK_ID, ServerCallContext())
    assert [m.message_id for m in stored.history] == ["m0", "m1", "m2"]
    assert [m.message_id for m in returned.history] == ["m2"]
    assert returned.status.state == TaskState.TASK_STATE_INPUT_REQUIRED


async def test_get_task_leaves_a_still_running_job_working():
    class StillRunning(LostReplyRunner):
        async def recover(self, run_id):
            return RUNNING

    gw, model = FakeGateway(), FakeLlm([PLAN, SHORTLIST, BRIEF])
    agent = brief_agent(StillRunning())
    with respx.mock(assert_all_called=False) as router:
        await lose_the_reply(agent, router, gw, model)
        handler, _ = await handler_for(agent, working_task())

        task = await get(handler)

    assert task.status.state == TaskState.TASK_STATE_WORKING
    assert "pending" in (await MEMORY.get(f"job/{CTX}"))[0]


async def test_get_task_on_a_finished_task_changes_nothing():
    class Spy(BriefAgent):
        collected = 0

        async def collect(self, context_id, kv):
            Spy.collected += 1
            return await super().collect(context_id, kv)

    done = working_task(TaskState.TASK_STATE_COMPLETED)
    handler, _ = await handler_for(Spy(LostReplyRunner()), done)

    task = await get(handler)

    assert task == done
    assert Spy.collected == 0


async def test_the_next_message_after_get_task_delivery_starts_fresh():
    gw, model = FakeGateway(), FakeLlm([PLAN, SHORTLIST, BRIEF])
    runner = LostReplyRunner()
    agent = brief_agent(runner)
    with respx.mock(assert_all_called=False) as router:
        await lose_the_reply(agent, router, gw, model)
        handler, _ = await handler_for(agent, working_task())
        await get(handler)

        runner.lose_reply = False
        final = await agent.answer("1", CTX, request())

    assert "Credits: 14/14 used" in final.reply
    assert not final.reply.startswith(prompts.RECOVERED_NOTE)


class Queue:
    def __init__(self):
        self.events = []

    async def enqueue_event(self, event):
        self.events.append(event)


@pytest.mark.parametrize("outcome", [
    Outcome("the brief"),
    Outcome("pick one", {"options": [{"label": "1. A"}, {"label": "Cancel"}]}),
])
async def test_finished_task_matches_the_live_reply(outcome):
    queue = Queue()
    await BriefExecutor._reply(TaskUpdater(queue, TASK_ID, CTX), outcome)
    statuses = [e for e in queue.events if hasattr(e, "status")]
    artifacts = [e.artifact for e in queue.events if hasattr(e, "artifact")]

    task = working_task()
    before = Task()
    before.CopyFrom(task)
    done = finished_task(task, outcome)

    assert task == before  # the input is left alone
    live = statuses[-1].status
    assert done.status.state == live.state
    assert list(done.status.message.parts) == list(live.message.parts)
    assert dict(done.status.message.metadata) == dict(live.message.metadata)
    assert [(a.name, list(a.parts)) for a in done.artifacts] == [(a.name, list(a.parts)) for a in artifacts]
