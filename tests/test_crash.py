"""The crash switch exits once per job and step, and never without CRASH_AT_STEP."""

from __future__ import annotations

import pytest

from crash import CRASH_ENV, CRASH_EXIT_CODE, maybe_crash
from store import MEMORY


class Exited(Exception):
    pass


def fake_exit(code: int) -> None:
    raise Exited(code)


async def test_the_chosen_step_exits_once_then_runs_normally_after_the_restart():
    env = {CRASH_ENV: "search"}
    with pytest.raises(Exited) as exited:
        await maybe_crash(MEMORY, "job-1", "search", env=env, exit_process=fake_exit)
    assert exited.value.args == (CRASH_EXIT_CODE,)

    await maybe_crash(MEMORY, "job-1", "search", env=env, exit_process=fake_exit)  # resumed step


async def test_another_job_crashes_at_the_same_step_again():
    env = {CRASH_ENV: "search"}
    with pytest.raises(Exited):
        await maybe_crash(MEMORY, "job-1", "search", env=env, exit_process=fake_exit)
    with pytest.raises(Exited):
        await maybe_crash(MEMORY, "job-2", "search", env=env, exit_process=fake_exit)


async def test_other_steps_and_an_unset_switch_never_exit():
    await maybe_crash(MEMORY, "job-1", "plan", env={CRASH_ENV: "search"}, exit_process=fake_exit)
    await maybe_crash(MEMORY, "job-1", "search", env={}, exit_process=fake_exit)
    assert await MEMORY.get("crash/job-1/search") is None
