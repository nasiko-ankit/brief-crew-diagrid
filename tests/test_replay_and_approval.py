"""Retry-safe writes (a step replayed after its write already happened), approval pauses, and this
agent's own graph file."""

from __future__ import annotations

import pytest
import respx
from support import (
    BRIEF,
    PART_ONE_TOOLS,
    PART_TWO_TOOLS,
    PLAN,
    SHORTLIST,
    TP,
    FakeGateway,
    FakeLlm,
    brief_agent,
    conductor,
    gateway,
    mock_platform,
    replaying_activities,
    request,
)

import graphdb
import ledger
import prompts
import steps
from inline import InlineRunner
from job import AWAITING_APPROVAL, final_reply
from store import MEMORY

CTX = "ctx-replay"
QUESTION = "Brief me on the latest Nvidia AI chip news."
TOPIC_STATE = {"plan": {"topic": "Nvidia AI chips"}, "brief": BRIEF}


@pytest.fixture(autouse=True)
def clean_store():
    MEMORY.clear()
    yield
    MEMORY.clear()


async def charges() -> list[dict]:
    job_id = (await MEMORY.get(f"job/{CTX}"))[0]["job_id"]
    return (await ledger.read(MEMORY, job_id))["charges"]


def step_deps() -> steps.Deps:
    return steps.Deps(llm=None, model="m", gateway=gateway(), kv=MEMORY, traceparent=TP, today="2026-12-11")


def test_the_graph_is_this_agents_own_file():
    assert graphdb.GRAPH_PATH == "briefs/brief-crew/graph.rl"


async def test_a_graph_step_catalyst_runs_again_writes_the_brief_once_and_the_reply_shows_it():
    gw, model = FakeGateway(), FakeLlm([PLAN, SHORTLIST, BRIEF])
    agent = brief_agent(InlineRunner(conductor(), activities=replaying_activities("add_to_graph")))
    with respx.mock(assert_all_called=False) as router:
        mock_platform(router, gw, model)
        await agent.answer(QUESTION, CTX, request())
        final = await agent.answer("1", CTX, request())

    # The repeat found this job's brief already in the graph and saved nothing. It is still charged
    # (Catalyst re-ran a finished activity: the repeat the ledger shows), so save runs out of credits.
    assert len(gw.files[graphdb.GRAPH_PATH]) == 1
    assert graphdb.counts_in(gw.files[graphdb.GRAPH_PATH][-1], (await MEMORY.get(f"job/{CTX}"))[0]["job_id"])["briefs_for_job"] == 1
    assert "Charged more than once: graph" in final.reply


async def test_a_save_replayed_after_its_write_reads_the_file_back_and_writes_nothing():
    gw = FakeGateway()
    with respx.mock(assert_all_called=False) as router:
        mock_platform(router, gw, FakeLlm([]))
        state = {"job_id": "job-s", **TOPIC_STATE}
        first = await steps.save(state, step_deps(), [])
        again = await steps.save(state, step_deps(), [])

    path = "briefs/nvidia-ai-chips-job-s.md"
    assert first["saved"] == {"path": path, "version": 1}
    assert again["saved"] == {"path": path, "version": 1, "replayed": True}
    assert gw.files[path] == [BRIEF.encode()]


async def test_a_save_replayed_before_its_write_happened_saves_once():
    gw = FakeGateway()
    with respx.mock(assert_all_called=False) as router:
        mock_platform(router, gw, FakeLlm([]))
        await steps.first_attempt(MEMORY, "job-t", "save")  # an attempt died before its save_file
        update = await steps.save({"job_id": "job-t", **TOPIC_STATE}, step_deps(), [])

    assert update["saved"] == {"path": "briefs/nvidia-ai-chips-job-t.md", "version": 1}
    assert gw.files["briefs/nvidia-ai-chips-job-t.md"] == [BRIEF.encode()]


def test_the_normal_reply_has_no_replay_line():
    state = {"brief": BRIEF, "graph": {"path": graphdb.GRAPH_PATH, "version": 1}, "saved": {"path": "x.md"}}
    assert prompts.REPLAYED_STEPS not in final_reply(state, "ledger")


async def test_a_tool_that_needs_approval_pauses_and_continues_without_running_or_charging_steps_twice():
    # Part two pauses at graph (read_file is under `ask`). After the approval, part two runs again:
    # read and write are refused as already done, graph and save run.
    script = PART_ONE_TOOLS + PART_TWO_TOOLS + PART_TWO_TOOLS
    gw, model = FakeGateway(ask=("read_file",)), FakeLlm([PLAN, SHORTLIST, BRIEF], conductor=script)
    agent = brief_agent()
    with respx.mock(assert_all_called=False) as router:
        mock_platform(router, gw, model)
        await agent.answer(QUESTION, CTX, request())
        paused = await agent.answer("1", CTX, request())

        assert paused.question == {"hitl_request_id": "hitl-1"}
        assert "step **graph**" in paused.reply and "`read_file`" in paused.reply
        assert "Approve it in Nasiko, then reply here to continue" in paused.reply
        assert (await MEMORY.get(f"job/{CTX}"))[0]["phase"] == AWAITING_APPROVAL
        assert [c["step"] for c in await charges()] == ["plan", "search", "shortlist", "read", "write"]
        assert not any(path.endswith(".md") for path in gw.files)  # save did not run while paused

        gw.approve()
        final = await agent.answer("approved", CTX, request())

    assert "Credits: 14/14 used" in final.reply and "Charged more than once" not in final.reply
    assert "this job's brief is in it 1 time(s)" in final.reply
    assert [c["step"] for c in await charges()] == list(ledger.STEPS)
    assert gw.count("firecrawl_scrape") == 1 and gw.asked == ["read_file"]
    assert (await MEMORY.get(f"job/{CTX}"))[0]["phase"] == "done"


async def test_an_approval_with_no_request_id_still_says_what_to_do():
    gw, model = FakeGateway(ask=("read_file",), hitl_id=None), FakeLlm([PLAN, SHORTLIST, BRIEF])
    agent = brief_agent()
    with respx.mock(assert_all_called=False) as router:
        mock_platform(router, gw, model)
        await agent.answer(QUESTION, CTX, request())
        paused = await agent.answer("1", CTX, request())

    assert paused.question is None
    assert "`read_file`" in paused.reply and "then reply here to continue" in paused.reply


async def test_cancel_while_waiting_for_an_approval_stops_the_job():
    gw, model = FakeGateway(ask=("read_file",)), FakeLlm([PLAN, SHORTLIST, BRIEF])
    agent = brief_agent()
    with respx.mock(assert_all_called=False) as router:
        mock_platform(router, gw, model)
        await agent.answer(QUESTION, CTX, request())
        await agent.answer("1", CTX, request())
        cancelled = await agent.answer("Cancel", CTX, request())

    assert cancelled.reply.startswith(prompts.CANCELLED)
    assert (await MEMORY.get(f"job/{CTX}"))[0]["phase"] == "done"


async def test_a_graph_file_owned_by_another_agent_stops_the_job_with_the_platforms_reason():
    gw, model = FakeGateway(), FakeLlm([PLAN, SHORTLIST, BRIEF])
    gw.foreign.add(graphdb.GRAPH_PATH)
    agent = brief_agent()
    with respx.mock(assert_all_called=False) as router:
        mock_platform(router, gw, model)
        await agent.answer(QUESTION, CTX, request())
        final = await agent.answer("1", CTX, request())

    assert final.reply.startswith(f"Step 'graph' stopped: could not save {graphdb.GRAPH_PATH}: permission denied")
    assert "Credits: 10/14 used" in final.reply
