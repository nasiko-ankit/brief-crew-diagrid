"""The credit ledger: the visible proof that no finished step ran twice.

Every job gets exactly enough credits for its seven steps (2 each, 14 in all). A step checks the
balance before it starts and is charged once its work is done. A step that dies half-way is not
charged, so Catalyst re-running it is free; a step that finished and runs again pays a second
time, and the last step then finds the job out of credits and refuses.

The ledger lives in the platform's agent-state store (store.py), outside the pod and outside the
workflow history, and every charge is a versioned write, so two charges never overwrite each
other. Each charge records which process made it (`boot`, new on every start; the pod name alone
is not enough, Kubernetes reuses it), which workflow activity (`run#task`), when, and which LLM and
MCP calls the step made.

The crew's own LLM turns (the conductor deciding which step to call next) are not steps and cost
nothing, but each is recorded under `turns/<job>` with its activity, so a turn Catalyst ran twice
shows up too.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from store import Kv, KvConflict

STEPS = ("plan", "search", "shortlist", "read", "write", "graph", "save")
CREDITS_PER_STEP = 2
LIMIT = CREDITS_PER_STEP * len(STEPS)
BOOT = uuid.uuid4().hex[:6]
MAX_WRITE_ATTEMPTS = 5


class OutOfBudget(Exception):
    """The job has no credits left for this step."""


def key(job_id: str) -> str:
    return f"ledger/{job_id}"


def turns_key(job_id: str) -> str:
    return f"turns/{job_id}"


def empty() -> dict:
    return {"limit": LIMIT, "spent": 0, "charges": []}


async def open_job(kv: Kv, job_id: str) -> None:
    """Create the job's ledger; a ledger that already exists is left alone."""
    try:
        await kv.put(key(job_id), empty(), if_match=0)
    except KvConflict:
        pass


async def read(kv: Kv, job_id: str) -> dict:
    row = await kv.get(key(job_id))
    return row[0] if row else empty()


async def read_turns(kv: Kv, job_id: str) -> list[dict]:
    row = await kv.get(turns_key(job_id))
    return list(row[0]) if row else []


async def ensure_funds(kv: Kv, job_id: str, step: str) -> None:
    _require_funds(await read(kv, job_id), step)


async def charge(kv: Kv, job_id: str, step: str, calls: Sequence[str], activity: str) -> dict:
    """Charge one step, retrying when another writer got there first. Returns the new ledger."""
    entry = {"step": step, "boot": BOOT, "host": os.environ.get("HOSTNAME", ""), "activity": activity,
             "at": _now(), "calls": list(calls)}

    def add(ledger: dict | None) -> dict:
        current = ledger or empty()
        _require_funds(current, step)
        return {**current, "spent": current["spent"] + CREDITS_PER_STEP, "charges": [*current["charges"], entry]}

    return await _update(kv, key(job_id), add)


async def record_turn(kv: Kv, job_id: str, part: str, activity: str, tools: Sequence[str]) -> None:
    """Note one crew LLM turn (uncharged) and the tools it asked for."""
    entry = {"part": part, "boot": BOOT, "activity": activity, "at": _now(), "tools": list(tools)}
    await _update(kv, turns_key(job_id), lambda turns: [*(turns or []), entry])


async def _update(kv: Kv, name: str, change) -> Any:
    for _ in range(MAX_WRITE_ATTEMPTS):
        row = await kv.get(name)
        value, version = (row[0], row[1]) if row else (None, 0)
        updated = change(value)
        try:
            await kv.put(name, updated, if_match=version)
            return updated
        except KvConflict:
            continue
    raise RuntimeError(f"could not write {name!r} after {MAX_WRITE_ATTEMPTS} attempts")


def _require_funds(ledger: dict, step: str) -> None:
    if ledger["spent"] + CREDITS_PER_STEP > ledger["limit"]:
        ran = ", ".join(c["step"] for c in ledger["charges"])
        raise OutOfBudget(
            f"Out of budget: step '{step}' needs {CREDITS_PER_STEP} credits but "
            f"{ledger['spent']}/{ledger['limit']} are already spent (charged: {ran}). "
            "A step that had already finished ran again.")


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def repeated_steps(ledger: dict) -> list[str]:
    steps = [c["step"] for c in ledger["charges"]]
    return sorted({s for s in steps if steps.count(s) > 1})


def repeated_turns(turns: Sequence[dict]) -> list[str]:
    activities = [t["activity"] for t in turns]
    return sorted({a for a in activities if activities.count(a) > 1})


def render(ledger: dict, turns: Sequence[dict] = ()) -> str:
    """The ledger as a short table for the chat, then one line on the crew's own turns."""
    lines = [f"**Credits: {ledger['spent']}/{ledger['limit']} used**", "",
             "| # | Step | Process | Calls |", "|---|---|---|---|"]
    for n, entry in enumerate(ledger["charges"], 1):
        calls = ", ".join(entry["calls"]) or "none"
        lines.append(f"| {n} | {entry['step']} | {entry['boot']} | {calls} |")
    repeated = repeated_steps(ledger)
    if repeated:
        lines.append(f"\nCharged more than once: {', '.join(repeated)}")
    if turns:
        lines.append(f"\nCrew LLM turns: {len(turns)} (not charged)")
        twice = repeated_turns(turns)
        if twice:
            lines.append(f"Crew turns run more than once: {', '.join(twice)}")
    return "\n".join(lines)


@dataclass(frozen=True)
class Resumed:
    """How a job's steps split across a restart: what the first process finished, what ran after."""

    before: tuple[str, ...]
    after: tuple[str, ...]
    old_process: str
    new_process: str


def resumed_split(ledger: dict) -> Resumed | None:
    """The split of the job's charged steps by process, or None when one process ran them all."""
    charges = ledger["charges"]
    if not charges:
        return None
    first = charges[0]["boot"]
    later = [c for c in charges if c["boot"] != first]
    if not later:
        return None
    before = tuple(c["step"] for c in charges if c["boot"] == first)
    return Resumed(before, tuple(c["step"] for c in later), first, later[0]["boot"])
