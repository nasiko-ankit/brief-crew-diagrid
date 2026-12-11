"""The whole job run by the crew, the credit ledger and crash recovery, against the fake platform."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import respx
from support import (
    BRIEF,
    PART_ONE_TOOLS,
    PART_TWO_TOOLS,
    PLAN,
    SHORTLIST,
    TP,
    URL_A,
    URL_B,
    FakeGateway,
    FakeLlm,
    LostReplyRunner,
    brief_agent,
    conductor,
    mock_platform,
    replaying_activities,
    request,
)

import card
import graphdb
import ledger
import prompts
from inline import InlineRunner
from job import pick, user_words
from store import MEMORY

CTX = "ctx-1"
QUESTION = "Brief me on the latest Nvidia AI chip news."
STEP_CALLS = [["llm"], ["mcp:firecrawl_search"], ["llm"], ["mcp:firecrawl_scrape"], ["llm"],
              ["mcp:read_file", "mcp:save_file"], ["mcp:save_file"]]


async def current_job() -> str:
    return (await MEMORY.get(f"job/{CTX}"))[0]["job_id"]


async def test_full_job_asks_then_writes_saves_and_charges_each_step_once():
    gw, model = FakeGateway(), FakeLlm([PLAN, SHORTLIST, BRIEF])
    agent = brief_agent()
    with respx.mock(assert_all_called=False) as router:
        mock_platform(router, gw, model)
        first = await agent.answer(QUESTION, CTX, request())
        assert first.question is not None
        assert [o["label"] for o in first.question["options"]] == [
            "1. Nvidia ships Blackwell Ultra", "2. Nvidia earnings beat", "3. Nvidia roadmap 2027", "Cancel"]
        assert URL_A in first.reply

        final = await agent.answer("1. Nvidia ships Blackwell Ultra", CTX, request())

    assert final.question is None
    assert "# Nvidia ships Blackwell Ultra" in final.reply
    assert "Credits: 14/14 used" in final.reply
    assert "Charged more than once" not in final.reply
    assert "Crew LLM turns: 7 (not charged)" in final.reply
    assert "this job's brief is in it 1 time(s)" in final.reply
    spent = await ledger.read(MEMORY, await current_job())
    assert [c["step"] for c in spent["charges"]] == list(ledger.STEPS)
    assert [c["calls"] for c in spent["charges"]] == STEP_CALLS
    assert len(model.requests) == 7 + 3  # seven conductor turns, three step calls
    assert (gw.count("firecrawl_search"), gw.count("firecrawl_scrape"), gw.count("read_file"),
            gw.count("save_file")) == (1, 1, 1, 2)
    assert len(gw.files[graphdb.GRAPH_PATH]) == 1
    assert gw.calls[1][1]["url"] == URL_A  # the scrape read the source the human chose


async def test_every_llm_and_mcp_call_carries_the_requests_traceparent():
    gw, model = FakeGateway(), FakeLlm([PLAN, SHORTLIST, BRIEF])
    agent = brief_agent()
    with respx.mock(assert_all_called=False) as router:
        mock_platform(router, gw, model)
        await agent.answer(QUESTION, CTX, request())
        await agent.answer("1", CTX, request())

    assert [r.headers.get("traceparent") for r in model.requests] == [TP] * 10
    assert set(gw.traceparents) == {TP}


async def test_the_conductor_is_offered_only_its_parts_tools_one_call_at_a_time():
    gw, model = FakeGateway(), FakeLlm([PLAN, SHORTLIST, BRIEF])
    agent = brief_agent()
    with respx.mock(assert_all_called=False) as router:
        mock_platform(router, gw, model)
        await agent.answer(QUESTION, CTX, request())
        await agent.answer("1", CTX, request())

    offered = [sorted(t["function"]["name"] for t in body["tools"]) for body in model.conductor_requests]
    assert offered == [sorted(PART_ONE_TOOLS)] * 3 + [sorted(PART_TWO_TOOLS)] * 4
    assert all(body["tool_choice"] == "required" and body["parallel_tool_calls"] is False
               for body in model.conductor_requests)
    assert all(QUESTION not in json.dumps(body) for body in model.conductor_requests)  # no user or web text


async def test_a_finished_step_that_catalyst_runs_again_is_charged_twice_and_shown():
    gw, model = FakeGateway(), FakeLlm([PLAN, SHORTLIST, BRIEF])
    agent = brief_agent(InlineRunner(conductor(), activities=replaying_activities("search_web")))
    with respx.mock(assert_all_called=False) as router:
        mock_platform(router, gw, model)
        await agent.answer(QUESTION, CTX, request())
        final = await agent.answer("1", CTX, request())

    assert "Out of budget: step 'save'" in final.reply
    assert "Charged more than once: search" in final.reply
    assert gw.count("firecrawl_search") == 2
    assert all(not path.endswith(".md") for path in gw.files)  # the refused step saved nothing


async def test_a_step_the_conductor_calls_twice_is_refused_without_charging():
    conductor_script = ["plan_search", "search_web", "search_web", "shortlist_sources"]
    gw, model = FakeGateway(), FakeLlm([PLAN, SHORTLIST], conductor=conductor_script)
    agent = brief_agent()
    with respx.mock(assert_all_called=False) as router:
        mock_platform(router, gw, model)
        first = await agent.answer(QUESTION, CTX, request())

    assert first.question is not None
    spent = await ledger.read(MEMORY, await current_job())
    assert [c["step"] for c in spent["charges"]] == ["plan", "search", "shortlist"]
    assert gw.count("firecrawl_search") == 1
    refusal = model.conductor_requests[3]["messages"][-1]["content"]
    assert "search_web already ran in this job" in refusal


async def test_a_step_called_out_of_order_is_refused_and_the_conductor_corrects_itself():
    conductor_script = ["search_web", "plan_search", "search_web", "shortlist_sources"]
    gw, model = FakeGateway(), FakeLlm([PLAN, SHORTLIST], conductor=conductor_script)
    agent = brief_agent()
    with respx.mock(assert_all_called=False) as router:
        mock_platform(router, gw, model)
        first = await agent.answer(QUESTION, CTX, request())

    assert first.question is not None
    assert "call plan_search first" in model.conductor_requests[1]["messages"][-1]["content"]
    spent = await ledger.read(MEMORY, await current_job())
    assert [c["step"] for c in spent["charges"]] == ["plan", "search", "shortlist"]


async def test_a_step_that_stops_the_job_ends_the_run_with_its_message_and_the_ledger():
    gw, model = FakeGateway(listed=("abcd1234__firecrawl_scrape",)), FakeLlm([PLAN])
    agent = brief_agent()
    with respx.mock(assert_all_called=False) as router:
        mock_platform(router, gw, model)
        reply = await agent.answer(QUESTION, CTX, request())

    assert reply.question is None
    assert reply.reply.startswith("Step 'search' stopped: the platform did not grant this agent")
    assert "Credits: 2/14 used" in reply.reply
    assert "tools" not in model.conductor_requests[-1]  # once stopped, the conductor gets no tools
    assert (await MEMORY.get(f"job/{CTX}"))[0]["phase"] == "done"


async def test_a_run_finished_after_a_crash_is_delivered_by_the_next_message_without_new_work():
    gw, model = FakeGateway(), FakeLlm([PLAN, SHORTLIST, BRIEF])
    runner = LostReplyRunner()
    agent = brief_agent(runner)
    with respx.mock(assert_all_called=False) as router:
        mock_platform(router, gw, model)
        with pytest.raises(ConnectionError):
            await agent.answer(QUESTION, CTX, request())
        calls_before = (len(model.requests), len(gw.calls))

        recovered = await agent.answer("latest Nvidia chip news please", CTX, request())

        assert (len(model.requests), len(gw.calls)) == calls_before  # nothing ran again
        assert recovered.reply.startswith(prompts.RECOVERED_NOTE)
        assert recovered.question is not None

        runner.lose_reply = False
        final = await agent.answer("2", CTX, request())

    assert "Credits: 14/14 used" in final.reply
    assert "Charged more than once" not in final.reply
    assert gw.calls[1][1]["url"] == URL_B


async def test_a_pending_run_that_is_gone_is_reported_lost():
    agent = brief_agent()
    await MEMORY.put(f"job/{CTX}", {"phase": "one", "job_id": "j", "pending": {"run_id": "r", "part": "one"}})

    reply = await agent.answer("hello?", CTX, request())

    assert reply.reply == prompts.LOST_RUN
    assert (await MEMORY.get(f"job/{CTX}"))[0]["phase"] == "done"


async def test_workspace_tools_missing_from_the_listing_are_found_and_called_through_the_gateway():
    listed = ("abcd1234__firecrawl_search", "abcd1234__firecrawl_scrape", "nasiko_search_tools", "nasiko_call_tool")
    gw, model = FakeGateway(listed), FakeLlm([PLAN, SHORTLIST, BRIEF])
    agent = brief_agent()
    with respx.mock(assert_all_called=False) as router:
        mock_platform(router, gw, model)
        await agent.answer(QUESTION, CTX, request())
        final = await agent.answer("1", CTX, request())

    assert "Credits: 14/14 used" in final.reply
    assert gw.count("save_file") == 2
    graph_step = (await ledger.read(MEMORY, await current_job()))["charges"][5]
    assert graph_step["calls"] == ["mcp:nasiko_search_tools", "mcp:read_file", "mcp:save_file"]


async def test_an_answer_that_is_not_an_option_asks_again_without_charging():
    gw, model = FakeGateway(), FakeLlm([PLAN, SHORTLIST])
    agent = brief_agent()
    with respx.mock(assert_all_called=False) as router:
        mock_platform(router, gw, model)
        await agent.answer(QUESTION, CTX, request())
        again = await agent.answer("something else entirely", CTX, request())
        cancelled = await agent.answer("Cancel", CTX, request())

    assert again.question is not None and again.reply.startswith(prompts.NOT_A_CHOICE)
    assert cancelled.reply.startswith(prompts.CANCELLED)
    assert "Credits: 6/14 used" in cancelled.reply


def test_the_graph_counts_a_brief_added_twice_for_one_job():
    brief = {"job_id": "job-1", "title": "T", "topic": "Nvidia", "created": "2026-12-06",
             "sources": [{"url": URL_A, "title": "A"}, {"url": URL_B, "title": "B"}], "chosen_url": URL_A}
    data, counts = graphdb.add_brief(None, **brief)
    assert counts == {"briefs_for_job": 1, "briefs": 1, "topics": 1, "sources": 2}
    _, again = graphdb.add_brief(data, **brief)
    assert again == {"briefs_for_job": 2, "briefs": 2, "topics": 1, "sources": 2}


def test_choices_and_the_users_own_words():
    choices = [{"title": "Nvidia ships Blackwell Ultra", "url": URL_A}, {"title": "Earnings", "url": URL_B}]
    assert pick("2. Earnings", choices) == choices[1]
    assert pick(URL_A, choices) == choices[0]
    assert pick("cancel please", choices) == prompts.CANCEL
    assert pick("the third one", choices) is None
    wrapped = "Current date and time: 2026-12-06 10:00 UTC\nBrief me on Nvidia"
    assert user_words(wrapped) == "Brief me on Nvidia"


def test_card_json_matches_the_served_card():
    doc = json.loads((Path(__file__).resolve().parent.parent / "AgentCard.json").read_text())
    assert (doc["name"], doc["version"], doc["description"]) == (card.AGENT_NAME, card.AGENT_VERSION,
                                                                 card.AGENT_DESCRIPTION)
    assert doc["agentFramework"] == card.AGENT_FRAMEWORK
    assert doc["skills"][0]["id"] == card.SKILL_ID
    assert doc["capabilities"]["streaming"] is True
    (extension,) = doc["capabilities"]["extensions"]
    assert extension == {"uri": card.RESUMABLE_EXTENSION_URI, "description": card.RESUMABLE_EXTENSION_DESCRIPTION,
                         "required": False}
