"""Exercise recovery helpers without starting a guest, process or signal."""
import os
import signal
import subprocess
import sys
from unittest.mock import Mock

import pytest
from fixtures import process_signals


@pytest.fixture
def driver(monkeypatch):
    # The standalone driver adds the test fixtures and installed engine to its import path.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    from tools import macos_mutation_recovery

    return macos_mutation_recovery


def test_discovery_uses_system_path_and_checks_exact_run(driver, monkeypatch, tmp_path):
    run = tmp_path / "run"
    runner = Mock(pid=71)
    runner.poll.return_value = None
    program = str(tmp_path / "pgrep")
    which = Mock(return_value=program)
    children = Mock(return_value="72\n73\n")
    owned = process_signals.ProcessIdentity(73, 5, f"_child.py {run}")
    capture = Mock(side_effect=[process_signals.ProcessIdentity(72, 5, f"_child.py {run}-other"), owned])
    monkeypatch.setattr(driver.shutil, "which", which)
    monkeypatch.setattr(driver.subprocess, "check_output", children)
    monkeypatch.setattr(driver, "record_identity", capture)
    assert driver.engine_identity(runner, run, 5) is owned
    which.assert_called_once_with("pgrep", path=os.defpath)
    children.assert_called_once_with([program, "-P", "71"], text=True)
    capture.assert_called_with(73, launched_after=5, command_fragment="_child.py")


def test_discovery_refuses_missing_system_program(driver, monkeypatch, tmp_path):
    monkeypatch.setattr(driver.shutil, "which", Mock(return_value=None))
    children = Mock(side_effect=AssertionError("unexpected process lookup"))
    monkeypatch.setattr(driver.subprocess, "check_output", children)
    with pytest.raises(RuntimeError, match="pgrep"):
        driver.engine_identity(Mock(pid=71), tmp_path, 5)
    children.assert_not_called()


def test_planned_interruption_waits_for_checkpoint(driver, monkeypatch, tmp_path):
    identity = process_signals.ProcessIdentity(73, 5, "_child.py")
    verified = Mock()
    monkeypatch.setattr(process_signals, "signal_verified", verified)
    with pytest.raises(AssertionError, match="checkpoint save not seen"):
        driver._interrupt_engine(tmp_path, identity, 0)
    verified.assert_not_called()
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints/events.jsonl").write_text('{"event":"checkpoint_saved"}\n')
    driver._interrupt_engine(tmp_path, identity, 0)
    verified.assert_called_once_with(73, identity, signal.SIGKILL)


@pytest.mark.parametrize("second_poll", [None, 0])
def test_abort_reaps_held_runner_before_first_save(driver, tmp_path, second_poll):
    runner = Mock(spec=subprocess.Popen)
    runner.poll.side_effect = [None, second_poll]
    driver._cleanup_runner(tmp_path, runner)
    if second_poll is None:
        runner.send_signal.assert_called_once_with(signal.SIGTERM)
    else:
        runner.send_signal.assert_not_called()
    runner.wait.assert_called_once_with(timeout=30)
