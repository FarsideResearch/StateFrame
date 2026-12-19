"""A product loop that never ends, reached from the public check, through the real CLI path.

The scripted model edits a function into ``while True: pass``. The engine's post-edit check must be
stopped by its derived CPU bound, the next request must tell the model the truth, the run must go on
to the repair and the done, and no process of the stopped check may survive.
"""
from __future__ import annotations

import json
import subprocess

import pytest

import enginecheck
import kernel_execution_policy as policy

pytestmark = pytest.mark.host_sandbox

_MARK = "checkbound_regression_loop"
_GOOD = "def add(a, b):\n    return a + b\n"
_BROKEN = "def add(a, b):\n    return a - b\n"
_LOOP = f"def add(a, b):\n    while True:  # {_MARK}\n        pass\n"


def _step(tool: str, **arguments: object) -> dict:
    return {"tool": tool, "required": True, "arguments": arguments}


def _texts(request: dict) -> str:
    out = []
    for message in request.get("messages", ()):
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        if isinstance(content, str):
            out.append(content)
    return "\n".join(out)


def _forced(request: dict) -> str | None:
    choice = request.get("tool_choice")
    return choice.get("function", {}).get("name") if isinstance(choice, dict) else None


def _engine_log_events(run_dir) -> list[dict]:
    rows = []
    for line in (run_dir / "engine.log").read_text(errors="replace").splitlines():
        if line.startswith("[sf] {"):
            try:
                rows.append(json.loads(line[5:]))
            except ValueError:
                continue
    return rows


def test_product_loop_is_stopped_reported_and_the_run_goes_on(tmp_path):
    if not policy.available():
        pytest.skip("check sandbox unavailable")
    edit = lambda old, new: _step("str_replace", path="pkg/core.py", old_str=old, new_str=new)  # noqa: E731
    steps = [
        _step("run_tests", target="tests/test_core.py"),   # an honest completed run: history
        edit(_BROKEN, _LOOP),                              # the product now loops in the public check
        _step("run_tests", target="tests/test_core.py"),   # same files: answered from the stop record
        _step("read", path="pkg/core.py"),
        edit(_LOOP, _GOOD),
        _step("run_tests", target="tests/test_core.py"),
        _step("done", summary="add returns the sum; the loop is gone."),
    ]
    scenario = enginecheck.Scenario(
        files={"pkg/__init__.py": b"", "pkg/core.py": _BROKEN.encode(),
               "tests/test_core.py": b"from pkg.core import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"},
        task="Fix add in pkg/core.py so the tests pass.", steps=steps, max_turns=len(steps) + 2)
    trace = enginecheck.run(scenario, tmp_path)

    events = _engine_log_events(trace.run_dir)
    stopped = [row for row in events if row.get("kind") == "check_stopped_by_bound"]
    assert stopped, [row.get("kind") for row in events]
    first = stopped[0]
    assert first["trigger"] == "process" and first["cleanup_ok"] is True
    assert first["basis"] == "history" and first["remembered"] is True
    assert first["process_cpu_seconds"] >= first["limit_cpu_seconds"] == 60.0
    assert any(row.get("kind") == "check_not_rerun_unchanged" for row in events)
    started_rows = [row for row in events if row.get("kind") == "check_started"]
    assert len(started_rows) >= len(stopped) + 2
    journal_kinds = {row.get("kind") for row in trace.events}
    assert {"check_started", "check_stopped_by_bound"} <= journal_kinds

    # The next main request after the loop edit tells the model the truth.
    main = [request for request in trace.request_json if _forced(request) is None]
    told = [index for index, request in enumerate(main) if "did not complete:" in _texts(request)]
    assert told, "no request reported the stopped check"
    text = _texts(main[told[0]])
    assert "was stopped by the engine after" in text and "s of CPU in one process" in text
    assert "The check has no pass or fail result: this is not a test failure." in text
    assert "tests/test_core.py" in text
    _assert_no_false_wrappers(main)
    # ...and the run went on: the repair, a green check and the done were all requested afterwards.
    assert len(main) > told[0] + 2

    summary = json.loads((trace.run_dir / "summary.json").read_text())
    assert not summary.get("error"), summary.get("error")
    assert summary.get("check_outcome") == "pass", summary.get("check_outcome")
    assert (trace.repo / "pkg/core.py").read_text() == _BROKEN  # not applied in place
    final = (trace.run_dir / "final.diff").read_text()
    assert "return a + b" in final and _MARK not in final

    # Nothing of the stopped check survives.
    rows = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout.splitlines()
    assert not [row for row in rows if _MARK in row or str(trace.run_dir) in row]


_FALSE_AROUND_A_STOP = ("pytest exit -1", "required selector not run", "required selectors not run",
                        "partial check, not a full pass", "FAILURE_OBSERVED", "RESULT_NO_VERDICT",
                        "<root>", "check incomplete:")


def _assert_no_false_wrappers(requests: list[dict]) -> None:
    for request in requests:
        text = _texts(request)
        if "did not complete:" in text:
            assert not [phrase for phrase in _FALSE_AROUND_A_STOP if phrase in text], text[-3000:]


# Six forked workers, each burning a fixed amount of its own process CPU and reporting through
# a pipe: an honest suite whose tree CPU (6 x 13 s) is above the 60 s per-process limit while no
# single process comes near it. Each worker stops on its own measured CPU time, so the figures
# do not depend on how fast the host or the check sandbox runs Python.
_SUITE_BROKEN = "def total():\n    return -1\n"
_SUITE_FIXED = (
    "import os\nimport time\n\nWORKERS = 6\nWORKER_CPU_SECONDS = 13.0\n\n\n"
    "def _burn():\n    start = time.process_time()\n"
    "    while time.process_time() - start < WORKER_CPU_SECONDS:\n        pass\n    return 1\n\n\n"
    "def total():\n    pipes = []\n    for _ in range(WORKERS):\n        read, write = os.pipe()\n"
    "        if os.fork() == 0:\n            os.close(read)\n            os.write(write, str(_burn()).encode())\n"
    "            os._exit(0)\n        os.close(write)\n        pipes.append(read)\n"
    "    out = 0\n    for read in pipes:\n        out += int(os.read(read, 64))\n        os.close(read)\n"
    "    for _ in pipes:\n        os.wait()\n    return out\n")
_SUITE_TEST = b"from pkg.work import WORKERS, total\n\n\ndef test_total():\n    assert total() == WORKERS\n"


def test_honest_parallel_suite_after_a_fast_red_run_completes(tmp_path):
    if not policy.available():
        pytest.skip("check sandbox unavailable")
    steps = [
        _step("run_tests", target="tests/test_work.py"),                         # fast red: history ~0 s
        _step("str_replace", path="pkg/work.py", old_str=_SUITE_BROKEN, new_str=_SUITE_FIXED),
        _step("run_tests", target="tests/test_work.py"),                         # honest, heavy, parallel
        _step("done", summary="total sums six workers."),
    ]
    scenario = enginecheck.Scenario(
        files={"pkg/__init__.py": b"", "pkg/work.py": _SUITE_BROKEN.encode(), "tests/test_work.py": _SUITE_TEST},
        task="Make total in pkg/work.py return the sum of six workers.", steps=steps,
        max_turns=len(steps) + 2)
    trace = enginecheck.run(scenario, tmp_path)
    events = _engine_log_events(trace.run_dir)
    assert not [row for row in events if row.get("kind") == "check_stopped_by_bound"]
    finished = [row for row in events if row.get("kind") == "check_finished"]
    heavy = [row for row in finished if row.get("cpu_seconds", 0) > 60.0]
    assert heavy, [(row.get("check"), row.get("cpu_seconds")) for row in finished]
    # The first heavy run had only the fast red runs as history: limit 60 s per process, tree above it.
    first_heavy = heavy[0]
    assert first_heavy["basis"] == "history" and first_heavy["limit_cpu_seconds"] == 60.0
    assert first_heavy["process_cpu_seconds"] < 60.0 < first_heavy["cpu_seconds"]
    main = [request for request in trace.request_json if _forced(request) is None]
    assert any("pytest exit 0" in _texts(request) for request in main)
    assert not any("did not complete:" in _texts(request) for request in main)
    summary = json.loads((trace.run_dir / "summary.json").read_text())
    assert summary.get("check_outcome") == "pass", summary.get("check_outcome")
