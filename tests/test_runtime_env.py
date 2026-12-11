"""CrewAI gets a writable home on a read-only root filesystem, and its telemetry is off while the
agent's own OpenTelemetry is left alone."""

import tempfile

import runtime_env


def test_a_read_only_home_is_moved_to_scratch(tmp_path, monkeypatch):
    read_only = tmp_path / "home"
    read_only.mkdir(mode=0o555)
    monkeypatch.setattr(runtime_env, "scratch_dir", lambda: str(tmp_path / "scratch"))
    env = {"HOME": str(read_only)}

    runtime_env.prepare(env)

    assert env["HOME"] == str(tmp_path / "scratch" / runtime_env.HOME_DIR_NAME)
    assert (tmp_path / "scratch" / runtime_env.HOME_DIR_NAME).is_dir()


def test_a_writable_home_is_kept(tmp_path):
    env = {"HOME": str(tmp_path)}
    runtime_env.prepare(env)
    assert env["HOME"] == str(tmp_path)


def test_crewai_telemetry_is_off_and_otel_is_left_on(tmp_path):
    env = {"HOME": str(tmp_path), "CREWAI_TRACING_ENABLED": "true"}
    runtime_env.prepare(env)
    assert env["CREWAI_DISABLE_TELEMETRY"] == "true"
    assert env["CREWAI_TRACING_ENABLED"] == "true"  # an explicit setting wins
    assert "OTEL_SDK_DISABLED" not in env


def test_scratch_falls_back_to_shared_memory_without_a_temp_dir(monkeypatch):
    def no_temp_dir():
        raise FileNotFoundError("No usable temporary directory found")

    monkeypatch.setattr(tempfile, "gettempdir", no_temp_dir)
    assert runtime_env.scratch_dir() == runtime_env.MEMORY_SCRATCH
