"""Make src/ (the agent's flat modules) and this directory importable; give the crew's activities
the fake platform's clients; start every test with an empty platform store."""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import runtime_env

runtime_env.prepare()


@pytest.fixture(autouse=True)
def platform():
    from support import make_clients

    import activities
    from store import MEMORY

    activities.configure(make_clients)
    MEMORY.clear()
    yield
    MEMORY.clear()
