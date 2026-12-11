"""What a crew runner reports about a run, and the shape both runners share."""

from __future__ import annotations

from typing import Protocol

COMPLETED, FAILED, RUNNING, GONE = "completed", "failed", "running", "gone"


class CrewRunner(Protocol):
    """Runs one part of a job as one workflow run (inline.py in process, durable.py on Catalyst)."""

    def new_run_id(self, context_id: str) -> str: ...

    async def run(self, part: str, run_id: str) -> str:
        """Run the part to its end: COMPLETED or FAILED."""
        ...

    async def recover(self, run_id: str) -> str:
        """A run that started before a restart: COMPLETED, FAILED, RUNNING or GONE (not found)."""
        ...

    def shutdown(self) -> None: ...
