"""A small versioned key-value store: the platform's agent-state KV, or memory when there is none.

The platform store (`/api/agent-state/kv`, reached with NASIKO_AGENT_TOKEN) lives outside this pod
and outside Catalyst, so what is written there survives the pod being killed and is never rolled
back by a workflow replay. That is why the credit ledger and the per-conversation job record live
here. Every write can carry the version it read (If-Match); a missing key is version 0, so
`put(key, value, if_match=0)` creates a key only if nobody else has.

Without NASIKO_STATE_URL (local runs, tests) a process-wide in-memory store stands in, shared by
every thread so a durable node running in a worker thread sees the same data.
"""

from __future__ import annotations

import threading
from typing import Any, Protocol

from nasiko_state import NasikoStateClient, NasikoStateConflict


class KvConflict(Exception):
    """The key changed since it was read (If-Match failed)."""


class Kv(Protocol):
    async def get(self, key: str) -> tuple[Any, int] | None:
        """(value, version), or None when the key does not exist."""
        ...

    async def put(self, key: str, value: Any, if_match: int | None = None) -> int:
        """Write and return the new version; KvConflict when `if_match` is stale."""
        ...

    async def aclose(self) -> None: ...


class MemoryKv:
    def __init__(self) -> None:
        self._rows: dict[str, tuple[Any, int]] = {}
        self._lock = threading.Lock()

    async def get(self, key: str) -> tuple[Any, int] | None:
        with self._lock:
            return self._rows.get(key)

    async def put(self, key: str, value: Any, if_match: int | None = None) -> int:
        with self._lock:
            current = self._rows.get(key, (None, 0))[1]
            if if_match is not None and if_match != current:
                raise KvConflict(f"{key}: expected version {if_match}, found {current}")
            self._rows[key] = (value, current + 1)
            return current + 1

    def clear(self) -> None:
        with self._lock:
            self._rows.clear()

    async def aclose(self) -> None:
        pass


class NasikoKv:
    def __init__(self, client: NasikoStateClient) -> None:
        self._client = client

    async def get(self, key: str) -> tuple[Any, int] | None:
        record = await self._client.aget_kv(key)
        return None if record is None else (record.value, record.version)

    async def put(self, key: str, value: Any, if_match: int | None = None) -> int:
        try:
            return (await self._client.aput_kv(key, value, if_match=if_match)).version
        except NasikoStateConflict as e:
            raise KvConflict(str(e)) from e

    async def aclose(self) -> None:
        await self._client.aclose()


MEMORY = MemoryKv()


def kv_from_env() -> Kv:
    """A fresh platform-store client (one per event loop), or the shared memory store."""
    client = NasikoStateClient.from_env()
    return MEMORY if client is None else NasikoKv(client)
