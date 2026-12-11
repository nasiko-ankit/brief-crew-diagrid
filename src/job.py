"""The brief job and the conversation around it.

One job takes two runs of the crew (crew.py), with a human choice between them:

    part one   plan → search → shortlist        then ask: which source?
    part two   read → write → graph → save

Each run is one workflow run (inline.py in process, durable.py on Catalyst). Before it starts, the
run's TURN RECORD (activities.py) is written to the platform store, carrying the request's
traceparent, model and date to every activity, wherever and whenever it runs.

Per conversation (A2A contextId) a job record in the platform store says where the job stands:
`awaiting_choice`, `awaiting_approval` (a step's tool is under a Nasiko `ask` rule: the next message
runs the same part again, where the finished steps are refused as done and the paused step calls
its tool again; Cancel stops it), or `pending` (a run that started and has not delivered). A pending record means
the pod died mid-run: the next message (or the platform's GetTask) delivers what Catalyst finished
on the new pod and starts nothing new, whatever the message says.

The reply is built from the job's work record (work.py), not from the crew's last words: that is
where every step left its result.
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass, replace

import ledger
import prompts
import work
from activities import Turn, save_turn
from crew import PART_ONE, PART_TWO
from nasiko_hitl import question_metadata
from recovery import COMPLETED, RUNNING, CrewRunner
from store import Kv

log = logging.getLogger("brief_crew.job")

AWAITING, AWAITING_APPROVAL, DONE, PENDING = "awaiting_choice", "awaiting_approval", "done", "pending"
_PLATFORM_LINE = re.compile(r"^\s*current date and time:.*$", re.IGNORECASE | re.MULTILINE)
_CURRENT_MESSAGE = "Current message:"


@dataclass(frozen=True)
class Request:
    """What one A2A turn brings: the store, and what the crew's activities must carry."""

    kv: Kv
    traceparent: str
    model: str
    today: str


@dataclass(frozen=True)
class Outcome:
    """What the turn sends back: a reply, or a question that pauses the task."""

    reply: str
    question: dict | None = None


class BriefAgent:
    def __init__(self, runner: CrewRunner):
        self._runner = runner

    def close(self) -> None:
        self._runner.shutdown()

    async def answer(self, text: str, context_id: str, request: Request) -> Outcome:
        row = await request.kv.get(job_key(context_id))
        record = row[0] if row else {}
        if record.get(PENDING):
            return await self.collect(context_id, request.kv) or Outcome(prompts.STILL_FINISHING)
        if record.get("phase") == AWAITING:
            return await self._resume(record["job_id"], user_words(text), context_id, request)
        if record.get("phase") == AWAITING_APPROVAL:
            return await self._after_approval(record, user_words(text), context_id, request)
        job_id = uuid.uuid4().hex
        await ledger.open_job(request.kv, job_id)
        await work.start(request.kv, job_id, user_words(text))
        return await self._run(context_id, job_id, PART_ONE, request)

    async def _resume(self, job_id: str, text: str, context_id: str, request: Request) -> Outcome:
        choices = (await work.read(request.kv, job_id))["choices"]
        choice = pick(text, choices)
        if choice == prompts.CANCEL:
            return await self._cancel(job_id, context_id, request.kv)
        if choice is None:
            text_, metadata = question(choices)
            return Outcome(f"{prompts.NOT_A_CHOICE}\n\n{text_}", metadata)
        await work.merge(request.kv, job_id, {"chosen": choice})
        return await self._run(context_id, job_id, PART_TWO, request)

    async def _after_approval(self, record: dict, text: str, context_id: str, request: Request) -> Outcome:
        """Run the paused part again (the paused step calls its tool again; the steps that finished
        before the pause are refused as done, not run or charged again), or stop on Cancel."""
        job_id = record["job_id"]
        if text.strip().lower().startswith(prompts.CANCEL.lower()):
            return await self._cancel(job_id, context_id, request.kv)
        await work.merge(request.kv, job_id, {"pause": None})
        return await self._run(context_id, job_id, record["part"], request)

    async def _cancel(self, job_id: str, context_id: str, kv: Kv) -> Outcome:
        await kv.put(job_key(context_id), {"phase": DONE, "job_id": job_id})
        return Outcome(f"{prompts.CANCELLED}\n\n{await _ledger_text(kv, job_id)}")

    async def _run(self, context_id: str, job_id: str, part: str, request: Request) -> Outcome:
        """Record the run as pending, run it, and deliver it. A pod that dies in between leaves
        the pending record for the next message, or GetTask, to collect."""
        run_id = self._runner.new_run_id(context_id)
        await save_turn(request.kv, run_id, Turn(job_id=job_id, part=part, traceparent=request.traceparent,
                                                 model=request.model, today=request.today))
        await request.kv.put(job_key(context_id), {"phase": part, "job_id": job_id,
                                                   PENDING: {"run_id": run_id, "part": part}})
        status = await self._runner.run(part, run_id)
        return await self._finish(context_id, job_id, part, status, request.kv)

    async def collect(self, context_id: str, kv: Kv) -> Outcome | None:
        """Collect a run that started and never delivered: what Catalyst finished on the new pod.

        None when there is nothing to collect (no pending run) or the run is still going, so the
        caller keeps the task working. Moves the job record on, so each run is delivered once."""
        row = await kv.get(job_key(context_id))
        record = row[0] if row else {}
        pending = record.get(PENDING)
        if not pending:
            return None
        status = await self._runner.recover(pending["run_id"])
        if status == RUNNING:
            return None
        if status != COMPLETED:
            await kv.put(job_key(context_id), {"phase": DONE, "job_id": record.get("job_id", "")})
            return Outcome(prompts.LOST_RUN)
        log.info("delivering run %s, finished after a restart", pending["run_id"])
        outcome = await self._finish(context_id, record["job_id"], pending["part"], status, kv)
        note = prompts.recovered_note(ledger.resumed_split(await ledger.read(kv, record["job_id"])))
        return replace(outcome, reply=note + outcome.reply)

    async def _finish(self, context_id: str, job_id: str, part: str, status: str, kv: Kv) -> Outcome:
        """Turn a finished run into the reply, from the work record, and record where the job stands."""
        state = await work.read(kv, job_id)
        key = job_key(context_id)
        last = "choices" if part == PART_ONE else "saved"
        if state.get("pause"):
            await kv.put(key, {"phase": AWAITING_APPROVAL, "job_id": job_id, "part": part})
            pause = state["pause"]
            request_id = pause.get("hitl_request_id")
            return Outcome(prompts.approval_needed(pause), {"hitl_request_id": request_id} if request_id else None)
        if part == PART_ONE and status == COMPLETED and not state.get("error") and last in state:
            await kv.put(key, {"phase": AWAITING, "job_id": job_id})
            return Outcome(*question(state["choices"]))
        await kv.put(key, {"phase": DONE, "job_id": job_id})
        if state.get("error") or status != COMPLETED or last not in state:
            problem = state.get("error") or prompts.CREW_STOPPED_EARLY
            return Outcome(f"{problem}\n\n{await _ledger_text(kv, job_id)}")
        return Outcome(final_reply(state, await _ledger_text(kv, job_id)))


def job_key(context_id: str) -> str:
    return f"job/{context_id}"


async def _ledger_text(kv: Kv, job_id: str) -> str:
    return ledger.render(await ledger.read(kv, job_id), await ledger.read_turns(kv, job_id))


# --- the human's choice --------------------------------------------------------------------------

def question(choices: list[dict]) -> tuple[str, dict]:
    """(chat text, input-required metadata) for "which source should I read in full?"."""
    lines = [f"**{prompts.QUESTION_HEADER}**", ""]
    options = []
    for n, choice in enumerate(choices, 1):
        why = f" — {choice['why']}" if choice.get("why") else ""
        lines.append(f"{n}. [{choice['title']}]({choice['url']}){why}")
        options.append((f"{n}. {choice['title']}"[:190], (choice.get("why") or choice["url"])[:1900]))
    options.append((prompts.CANCEL, ""))
    return "\n".join(lines), question_metadata(prompts.QUESTION_HEADER, options)


def pick(text: str, choices: list[dict]) -> dict | str | None:
    """The chosen source, prompts.CANCEL, or None when the answer matches no option."""
    answer = text.strip()
    if answer.lower().startswith(prompts.CANCEL.lower()):
        return prompts.CANCEL
    number = re.match(r"^\s*(\d+)\b", answer)
    if number and 1 <= int(number.group(1)) <= len(choices):
        return choices[int(number.group(1)) - 1]
    lowered = answer.lower()
    for choice in choices:
        if choice["url"] in answer or choice["title"].lower() in lowered:
            return choice
    return None


def user_words(text: str) -> str:
    """The user's own message: the platform may wrap it with a date line and a history preamble."""
    if _CURRENT_MESSAGE in text:
        text = text.rsplit(_CURRENT_MESSAGE, 1)[1]
    return _PLATFORM_LINE.sub("", text).strip()


# --- the final reply -----------------------------------------------------------------------------

def final_reply(state: dict, ledger_text: str) -> str:
    graph = state.get("graph") or {}
    saved = state.get("saved") or {}
    saved_line = f"**Saved** `{saved.get('path')}`" + (f" (version {saved['version']})" if saved.get("version") else "")
    graph_line = (f"**Graph** `{graph.get('path')}`" + (f" (version {graph['version']})" if graph.get("version") else "")
                  + f": {graph.get('briefs', 0)} briefs, {graph.get('topics', 0)} topics and "
                    f"{graph.get('sources', 0)} sources in total; this job's brief is in it "
                    f"{graph.get('briefs_for_job', 0)} time(s).")
    replayed = [name for name, result in (("graph", graph), ("save", saved)) if result.get("replayed")]
    replay_lines = [prompts.replayed_line(replayed)] if replayed else []
    return "\n".join([state["brief"], "", "---", saved_line, graph_line, *replay_lines, "", ledger_text])
