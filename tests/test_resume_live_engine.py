"""A resume never starts a second engine in a run directory whose engine is still alive.

The lock is held by a real child process: the runner can die while its engine lives on, and two
engines writing one workspace would mix or lose the user's work.
"""
from __future__ import annotations

import pytest
from _resume_fixture import lock_held_elsewhere, stopped_run, tree

from stateframe import resume


def test_resume_is_refused_while_the_engine_still_holds_its_lock(tmp_path):
    run = stopped_run(tmp_path)
    with lock_held_elsewhere(run / resume.ENGINE_LOCK) as pid:
        before = tree(run)
        with pytest.raises(resume.ResumeRefused) as refused:
            resume.assess(run)
        assert f"an engine is still running on this run directory (pid {pid})" in str(refused.value)
        assert tree(run) == before
    # The lock file stays behind after the engine exits; only a held lock refuses.
    assert resume.assess(run)["run"] == run
