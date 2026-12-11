"""Process settings CrewAI needs on Nasiko, applied before crewai is first imported.

Nasiko runs agents on a read-only root filesystem with no /tmp. CrewAI writes under the home
directory as soon as an Agent is built — its data folder (`~/.local/share/<CREWAI_STORAGE_DIR>`),
an encryption key for its login store (`~/.local/share/crewai/credentials`) and its settings
(`~/.config/crewai`) — and crashes with PermissionError when it cannot. All three are found from
HOME, so when HOME is not writable it is pointed at a folder in the temp dir, or in /dev/shm (a
memory-backed tmpfs, the one place such a container can always write) when there is no temp dir.
Nothing kept there needs to survive a restart.

CrewAI's own telemetry, tracing and version check are switched off. OTEL_SDK_DISABLED is NOT set:
that is the OpenTelemetry-wide opt-out and would also stop this agent's own traces.
"""

from __future__ import annotations

import logging
import os
import tempfile
from collections.abc import MutableMapping
from pathlib import Path

log = logging.getLogger("brief_crew.runtime_env")

MEMORY_SCRATCH = "/dev/shm"
HOME_DIR_NAME = "brief-crew-home"
CREWAI_SETTINGS = {
    "CREWAI_DISABLE_TELEMETRY": "true",
    "CREWAI_DISABLE_TRACKING": "true",
    "CREWAI_TRACING_ENABLED": "false",
    "CREWAI_DISABLE_VERSION_CHECK": "true",
    "CREWAI_STORAGE_DIR": "brief-crew-diagrid",
}


def scratch_dir() -> str:
    """The system temp dir when there is one, else /dev/shm."""
    try:
        return tempfile.gettempdir()
    except FileNotFoundError:
        return MEMORY_SCRATCH


def _writable(path: str) -> bool:
    return bool(path) and os.path.isdir(path) and os.access(path, os.W_OK)


def prepare(env: MutableMapping[str, str] | None = None) -> None:
    env = os.environ if env is None else env
    for name, value in CREWAI_SETTINGS.items():
        env.setdefault(name, value)
    home = env.get("HOME", "")
    if _writable(home):
        return
    fallback = Path(scratch_dir()) / HOME_DIR_NAME
    fallback.mkdir(parents=True, exist_ok=True)
    env["HOME"] = str(fallback)
    log.info("HOME %r is not writable: CrewAI keeps its files in %s", home, fallback)
