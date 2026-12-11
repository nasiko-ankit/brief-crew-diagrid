"""The brief graph: a Relate (Neo4j's embedded graph database) `.rl` file kept in the user's workspace.

Relate opens a local file only, so the `graph` step does three things in one go:
1. `read_file briefs/brief-crew/graph.rl` from the workspace (a binary file comes back as a short-lived
   download link, which is fetched); `no such file` means this is the first brief.
2. Open that copy with Relate in a temporary folder and add this job:
       (:Brief {job_id, title, created})-[:ABOUT]->(:Topic {name})
       (:Brief)-[:CITES {chosen}]->(:Source {url, title})
   The Brief is CREATEd, never MERGEd: if this step ever ran twice for one job, the graph would
   hold two Brief nodes for that job_id, and `briefs_for_job` would say 2.
3. Close Relate (one `.rl` file again) and `save_file` it back as base64. The workspace keeps
   every version, so a second save for one job would also show as an extra version.

Dapr runs an activity at least once: a pod that dies after the save but before the step completes
runs the step again on the new pod. `record` therefore checks the loaded graph first: when this
job's Brief is already in it, the earlier attempt's write happened, so nothing is added or saved and
the result says `replayed` (the reply shows it). `add_brief` itself still CREATEs unconditionally.
"""

from __future__ import annotations

import asyncio
import base64
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import httpx
import relate

from toolbox import Toolbox, ToolProblem, structured

GRAPH_PATH = "briefs/brief-crew/graph.rl"  # this agent's own: the workspace lets only a file's writer agent overwrite it
FILE_HINT = "read or save a file in the user's workspace"
DOWNLOAD_TIMEOUT_SECONDS = 60.0
# Nasiko runs agents on a read-only root filesystem with no /tmp; /dev/shm (a memory-backed tmpfs)
# is the one place a container can always write. The graph file lives there only while it is edited.
MEMORY_SCRATCH = "/dev/shm"


def scratch_dir() -> str | None:
    """Where the graph is edited: the system temp dir when there is one, else /dev/shm."""
    try:
        return tempfile.gettempdir()
    except FileNotFoundError:
        return MEMORY_SCRATCH


async def read_file(toolbox: Toolbox, path: str) -> tuple[bytes | None, int | None]:
    """(body, workspace version) of a workspace file, or (None, None) when there is no such file.

    Small text comes back inline (`structuredContent.content`); a binary or large file as a
    short-lived download link, which is fetched."""
    result = await toolbox.call("read_file", {"path": path}, FILE_HINT)
    if result.is_error:
        if "no such file" in result.text.lower():
            return None, None
        raise ToolProblem(f"could not read {path}: {result.text[:200]}")
    found = structured(result)
    version = _version(found)
    if isinstance(found.get("content"), str):
        return found["content"].encode(), version
    url = found.get("url")
    if not url:
        raise ToolProblem(f"{path} came back without its content or a download link")
    async with httpx.AsyncClient(timeout=DOWNLOAD_TIMEOUT_SECONDS) as http:
        response = await http.get(url)
        response.raise_for_status()
        return response.content, version


async def load(toolbox: Toolbox) -> tuple[bytes | None, int | None]:
    return await read_file(toolbox, GRAPH_PATH)


async def save(toolbox: Toolbox, data: bytes) -> int | None:
    """Save the graph; returns the workspace version number when the platform reports one."""
    result = await toolbox.call("save_file", {"path": GRAPH_PATH, "content": base64.b64encode(data).decode(),
                                              "encoding": "base64"}, FILE_HINT)
    if result.is_error:
        raise ToolProblem(f"could not save {GRAPH_PATH}: {result.text[:200]}")
    return _version(structured(result))


def _version(found) -> int | None:
    version = found.get("version")
    return int(version) if isinstance(version, int | float) else None


@contextmanager
def _scratch(data: bytes | None) -> Iterator[Path]:
    """A scratch copy of the graph file (no file when `data` is None), removed afterwards."""
    with tempfile.TemporaryDirectory(dir=scratch_dir()) as folder:
        path = Path(folder) / "graph.rl"
        if data:
            path.write_bytes(data)
        yield path


def add_brief(data: bytes | None, *, job_id: str, title: str, topic: str, created: str,
              sources: Sequence[dict], chosen_url: str) -> tuple[bytes, dict]:
    """Add one job's brief to the graph. Returns the new file and counts read back from it."""
    with _scratch(data) as path:
        db = relate.Database(str(path))
        try:
            db.execute("CREATE (b:Brief {job_id: $job, title: $title, created: $created}) "
                       "MERGE (t:Topic {name: $topic}) CREATE (b)-[:ABOUT]->(t)",
                       {"job": job_id, "title": title, "created": created, "topic": topic})
            for source in sources:
                db.execute("MATCH (b:Brief {job_id: $job}) MERGE (s:Source {url: $url}) SET s.title = $title "
                           "CREATE (b)-[:CITES {chosen: $chosen}]->(s)",
                           {"job": job_id, "url": source["url"], "title": source.get("title", ""),
                            "chosen": source["url"] == chosen_url})
            counts = _counts(db, job_id)
        finally:
            db.close()
        return path.read_bytes(), counts


def counts_in(data: bytes, job_id: str) -> dict:
    """The counts of a graph file as it is, without changing it."""
    with _scratch(data) as path:
        db = relate.Database(str(path))
        try:
            return _counts(db, job_id)
        finally:
            db.close()


def _counts(db: relate.Database, job_id: str) -> dict:
    def one(query: str, params: dict | None = None) -> int:
        rows = db.execute(query, params or {}).data
        return int(rows[0]["n"]) if rows else 0

    return {"briefs_for_job": one("MATCH (b:Brief {job_id: $job}) RETURN count(b) AS n", {"job": job_id}),
            "briefs": one("MATCH (b:Brief) RETURN count(b) AS n"),
            "topics": one("MATCH (t:Topic) RETURN count(t) AS n"),
            "sources": one("MATCH (s:Source) RETURN count(s) AS n")}


async def record(toolbox: Toolbox, **brief) -> dict:
    """load → add_brief → save, as the `graph` step does it; a replay that finds this job's brief
    already in the graph adds and saves nothing."""
    data, version = await load(toolbox)
    if data:
        existing = await asyncio.to_thread(counts_in, data, brief["job_id"])
        if existing["briefs_for_job"]:
            return {"path": GRAPH_PATH, "version": version, "bytes": len(data), **existing, "replayed": True}
    updated, counts = await asyncio.to_thread(add_brief, data, **brief)
    version = await save(toolbox, updated)
    return {"path": GRAPH_PATH, "version": version, "bytes": len(updated), **counts}
