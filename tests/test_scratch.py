"""The graph is edited in /dev/shm when the container has no usable temp dir (read-only root fs)."""

import tempfile

import graphdb


def test_scratch_falls_back_to_shared_memory_without_a_temp_dir(monkeypatch):
    def no_temp_dir():
        raise FileNotFoundError("No usable temporary directory found")

    monkeypatch.setattr(tempfile, "gettempdir", no_temp_dir)
    assert graphdb.scratch_dir() == graphdb.MEMORY_SCRATCH


def test_scratch_uses_the_system_temp_dir_when_there_is_one():
    assert graphdb.scratch_dir() == tempfile.gettempdir()
