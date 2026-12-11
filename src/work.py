"""The job's work record: what each step produced, kept in the platform's agent-state store.

The crew's tools take no arguments (so the model cannot change what a step works on), which means
a step's inputs and outputs cannot ride in the tool call. They live here instead, under
`work/<job_id>`: the job id and the user's query, then one key per finished step (`plan`, `results`, `choices`,
`page`, `brief`, `graph`, `saved`), the human's `chosen` source, an `error` once a step stopped the
job, and `done` — which workflow activity finished each step, so a second call of a step by the
model can be told apart from Catalyst re-running the same activity.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from store import Kv, KvConflict

MAX_WRITE_ATTEMPTS = 5


def key(job_id: str) -> str:
    return f"work/{job_id}"


async def read(kv: Kv, job_id: str) -> dict:
    row = await kv.get(key(job_id))
    return dict(row[0]) if row else {}


async def start(kv: Kv, job_id: str, query: str) -> None:
    await kv.put(key(job_id), {"job_id": job_id, "query": query, "done": {}})


async def merge(kv: Kv, job_id: str, update: Mapping[str, Any]) -> dict:
    """Write `update` over the record (a `done` map is merged, not replaced). Returns the new record."""
    for _ in range(MAX_WRITE_ATTEMPTS):
        row = await kv.get(key(job_id))
        current, version = (dict(row[0]), row[1]) if row else ({}, 0)
        done = {**current.get("done", {}), **update.get("done", {})}
        updated = {**current, **update, "done": done}
        try:
            await kv.put(key(job_id), updated, if_match=version)
            return updated
        except KvConflict:
            continue
    raise RuntimeError(f"could not update the work record of job {job_id} after {MAX_WRITE_ATTEMPTS} attempts")
