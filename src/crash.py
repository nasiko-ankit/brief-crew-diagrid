"""A test switch that kills the agent's process once, at the start of a chosen step.

Set the agent secret `CRASH_AT_STEP` to a step name (`plan`, `search`, ..., `save`) and the first
time any job reaches that step the process exits at once, as an OOM kill or a lost node would.
The pod restarts and Catalyst resumes the workflow on the new process.

"Once" is per job and step, and is recorded in the platform's state store before the process exits,
so the resumed step on the new process runs normally instead of crashing again. Without the secret
the switch does nothing.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping

import ledger
import telemetry
from store import Kv, KvConflict

CRASH_ENV = "CRASH_AT_STEP"
CRASH_EXIT_CODE = 1

log = logging.getLogger("brief_crew.crash")


def _key(job_id: str, step: str) -> str:
    return f"crash/{job_id}/{step}"


async def maybe_crash(kv: Kv, job_id: str, step: str, *, env: Mapping[str, str] | None = None,
                      exit_process: Callable[[int], None] = os._exit) -> None:
    """Exit the process if `CRASH_AT_STEP` names `step` and this job has not crashed there yet."""
    chosen = (env if env is not None else os.environ).get(CRASH_ENV, "").strip()
    if chosen != step:
        return
    try:
        await kv.put(_key(job_id, step), {"boot": ledger.BOOT}, if_match=0)
    except KvConflict:
        return  # this job already crashed here once; the resumed step runs normally
    log.warning("CRASH_AT_STEP=%s: exiting process %s at the start of step %s of job %s",
                chosen, ledger.BOOT, step, job_id)
    telemetry.flush()
    exit_process(CRASH_EXIT_CODE)
