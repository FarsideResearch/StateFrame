"""A bad model read or a slow probe cleanup must never end a live run (12-02, two voided runs).

1. 0.11.12 perms: read(path=<task page>, cursor=..., start_line=...) raised ReadArgumentError out of
   kernel_guaranteed_floor.read_task_page -> deliver_source and killed the engine.
2. webhook/quota under host load 75: a probe descendant outlived SIGKILL during run-env
   provisioning; ProbeCleanupError (BaseException) ended the run.
"""
from __future__ import annotations

import json
import sys

import pytest

import kernel_guaranteed_floor as floor
import kernel_read_exec
import kernel_run_env
import kernel_safe_probe
from kernel_exec_session import CleanupReport, ExecResult
from kernel_safe_probe import ProbeCleanupError, run_probe

TASK = "Task: fix perms.\n" + "\n".join(f"line {n}" for n in range(1, 200))
BAD_READS = (
    {"cursor": "c1", "start_line": 5},
    {"cursor": "c1", "line": 3},
    {"cursor": "c1", "end_line": 9},
    {"cursor": "c1", "symbol": "main"},
)


@pytest.mark.parametrize("bad", BAD_READS)
def test_floor_task_page_returns_a_tool_error_for_cursor_plus_lines(monkeypatch, bad):
    monkeypatch.setattr(floor, "certified_floor_task", lambda _capture, _path: TASK)
    page = floor.read_task_page(object(), {"path": "task://x", **bad})
    assert page is not None, "the dispatch must still run so the read gets a receipt"
    repair = json.loads(page)
    assert repair["status"] == "REJECTED" and repair["tool"] == "read"
    assert "cursor cannot be combined" in repair["reason"]


@pytest.mark.parametrize("bad", BAD_READS)
def test_task_page_dispatch_returns_invalid_argument_with_receipt(monkeypatch, tmp_path, bad):
    receipts = []
    monkeypatch.setattr(kernel_read_exec, "emit_read_receipt",
                        lambda *args, **kwargs: receipts.append(args))
    result, observation, delivery = kernel_read_exec.dispatch_task_page_read(
        tmp_path, TASK, "task://x", {"path": "task://x", **bad}, measurement=None, bolt=None)
    assert result == "INVALID_ARGUMENT"
    assert json.loads(observation)["status"] == "REJECTED"
    assert delivery["argument_error"]["field"]
    assert receipts and receipts[0][5] == "INVALID_ARGUMENT"


def _boundary(failure: str, output: bytes = b"ok"):
    class Boundary:
        def __init__(self, _directory):
            pass

        def run(self, argv, cap, **kwargs):
            return ExecResult(0, False, output, False, len(output), 0,
                              CleanupReport(failure != "result", 0, (123,),
                                            "unattributed namespace descendant; session stopped"))

        def close(self):
            if failure == "close":
                raise OSError("cleanup unavailable")
    return Boundary


@pytest.mark.parametrize("failure", ["result", "close"])
def test_advisory_probe_keeps_output_and_a_cleanup_receipt(monkeypatch, tmp_path, failure):
    monkeypatch.setattr(kernel_safe_probe, "ExecSession", _boundary(failure))
    result = run_probe([sys.executable, "-I", "-c", "pass"], tmp_path, fatal_cleanup=False)
    assert result.output == b"ok"
    evidence = kernel_safe_probe.probe_evidence(result)
    assert evidence and evidence["failures"][-1]["classification"] == "PROBE_CLEANUP_FAILED"


@pytest.mark.parametrize("failure", ["result", "close"])
def test_default_probe_cleanup_stays_fatal(monkeypatch, tmp_path, failure):
    monkeypatch.setattr(kernel_safe_probe, "ExecSession", _boundary(failure))
    with pytest.raises(ProbeCleanupError):
        run_probe([sys.executable, "-I", "-c", "pass"], tmp_path)


def test_run_env_provisioning_survives_a_cleanup_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(kernel_safe_probe, "ExecSession", _boundary("result", b"3.12.1"))
    destination = tmp_path / "env"
    destination.mkdir()
    assert kernel_run_env._run([sys.executable, "-c", "pass"], workspace=tmp_path,
                               destination=destination) == "3.12.1"


@pytest.mark.parametrize("module, needle", [
    ("kernel_run_env", "fatal_cleanup=False"),
    ("kernel_post_edit_checks", "fatal_cleanup=False"),
    ("kernel_plain_host", "fatal_cleanup=False"),
    ("kernel_obligation_assess", "fatal_cleanup=False"),
])
def test_in_run_probe_sites_opt_out_of_fatal_cleanup(module, needle):
    import importlib
    import inspect
    assert needle in inspect.getsource(importlib.import_module(module))
