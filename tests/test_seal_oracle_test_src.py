"""The SWE-bench runner belongs to the grader throughout a scripted engine run."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from _journal import measurement_events, measurement_journal_paths
from engine_run import run_monitored
from enginecheck import _engine_environment

from stateframe.engine import check_selection, kernel_measurement
from stateframe.engine.build_tasks import swebench_adapter
from stateframe.scripted_endpoint import Script, serve

_TARGET = "answer.py"
_TASK = "Make answer return forty-two."
_PARENT = "def answer():\n    return 41\n"
_FIXED = "def answer():\n    return 42\n"
_PATCH = (
    "diff --git a/answer.py b/answer.py\n"
    "--- a/answer.py\n"
    "+++ b/answer.py\n"
    "@@ -1,2 +1,2 @@\n"
    " def answer():\n"
    "-    return 41\n"
    "+    return 42\n"
)


def _oracle_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marker: str):
    instance = swebench_adapter.SWEInstance(
        instance_id="fixture__answer-1",
        repo="fixture/answer",
        base_commit="1" * 40,
        patch=_PATCH,
        problem_statement=_TASK,
        fail_to_pass=("tests/test_hidden.py::test_answer",),
        pass_to_pass=(),
    )
    cache = tmp_path / "cache"
    cache_key = "a" * 32
    workspace = cache / "instances" / cache_key
    base, gold = workspace / "base", workspace / "gold"
    for directory, source in ((base, _PARENT), (gold, _FIXED)):
        directory.mkdir(parents=True)
        (directory / _TARGET).write_text(source, encoding="utf-8")
    materialized = swebench_adapter.MaterializedWorkspace(
        instance.instance_id, base, gold, _TARGET, cache_key,
    )
    materializer = SimpleNamespace(materialize=lambda _instance: materialized)
    runner = (f"# {marker}\n"
              + swebench_adapter.make_runner_test(instance.fail_to_pass, repo=instance.repo))
    # Only the runner text carries the marker. Let the production adapter place
    # it in the row so the same test can demonstrate the pre-fix leak.
    with monkeypatch.context() as patch:
        patch.setattr(swebench_adapter, "make_runner_test", lambda *_args, **_kwargs: runner)
        row = swebench_adapter.convert_instance(instance, materializer=materializer)
    row.update(cache_key=materialized.cache_key, _skip_db=True)
    return row, cache, runner


def _scripted_worker(row_path: Path, run: Path, endpoint: str) -> None:
    import kernel_stateframe_runtime as runtime
    from probes import react_repair

    observed = run / "observed.jsonl"
    frame_for_request = runtime.StateFrameRuntime._frame
    build_view = runtime.build_working_view

    def record(surface, value):
        with observed.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"surface": surface, "value": value}, default=str) + "\n")

    def capture_frame(self):
        result = frame_for_request(self)
        if isinstance(result, tuple):
            frame = result[0]
            record("frame", frame)
            if "kernel_findings" in frame:
                record("findings record", frame["kernel_findings"])
        return result

    def capture_view(mode, frame, capture=None):
        message = build_view(mode, frame, capture)
        if mode == "findings":
            record("findings message", message)
        return message

    runtime.StateFrameRuntime._frame = capture_frame
    runtime.build_working_view = capture_view
    react_repair.API = endpoint
    react_repair.MODEL = "scripted"
    react_repair.KEY = ""
    react_repair.POC = run / "worker"
    result = react_repair.work(json.loads(row_path.read_text(encoding="utf-8")))
    (run / "result.json").write_text(json.dumps(result, default=str), encoding="utf-8")


@pytest.mark.host_sandbox
def test_swebench_oracle_runner_stays_out_of_scripted_worker(tmp_path, monkeypatch):
    marker = uuid4().hex
    row, cache, runner = _oracle_row(tmp_path, monkeypatch, marker)
    grader_checkout = tmp_path / "grader"
    grader_checkout.mkdir()
    assert check_selection.overlay_fix_tests(grader_checkout, row) == 1
    assert (grader_checkout / row["test_path"]).read_text(encoding="utf-8") == runner

    run = tmp_path / "run"
    (run / "worker" / "measurement-runs").mkdir(parents=True)
    repo_intel_cache = run / "worker" / "repo-intel-cache"
    row_path = tmp_path / "grader-row.json"
    row_path.write_text(json.dumps(row), encoding="utf-8")
    script = Script({
        "model": "scripted",
        "steps": [{"tool": "read", "required": True, "arguments": {"path": _TARGET}}] * 2,
        "tokenize": {"mode": "ok", "record_request_bytes": True},
    })
    server = serve(script)
    try:
        environment = {key: value for key, value in _engine_environment({}).items()
                       if not key.startswith(("KERNEL_", "LONG_HORIZON_"))}
        environment.update({
            "INITIAL_ORACLE_SYMPTOM": "ON",
            "LIVE_GRADER_FEEDBACK": "DIAGNOSTIC",
            "KERNEL_MODE": "render_selection:ENFORCE",
            "KERNEL_WORKING_VIEW": "findings",
            "REACT_STEPS": "2",
            "STATEFRAME_FRAME_CLARITY": "on",
            "STATEFRAME_PROJECTOR": "rich",
            "STATEFRAME_VIEW": "operational",
            "STATEFRAME_HOME": str(tmp_path / "home"),
            # This subprocess bypasses the normal runner, which isolates this cache per attempt.
            "STATEFRAME_REPO_CACHE_DIR": str(repo_intel_cache),
            "STATEFRAME_TEST_PYTHON": sys.executable,
            "SWEBENCH_WORKSPACE_CACHE_DIR": str(cache),
        })
        engine = Path(__file__).resolve().parents[1] / "src" / "stateframe" / "engine"
        environment["PYTHONPATH"] += os.pathsep + str(engine)
        completed = run_monitored(
            [sys.executable, __file__, str(row_path), str(run),
             f"http://127.0.0.1:{server.server_port}/v1/chat/completions"],
            env=environment, expected_seconds=30, run_dir=run, step="oracle source seal",
        )
    finally:
        server.shutdown()
        server.server_close()

    assert completed.returncode == 0, completed.stdout + completed.stderr
    script.assert_consumed()
    assert any(entry.is_file() for entry in repo_intel_cache.rglob("*")), (
        "the worker must build repo intelligence in its private cache"
    )
    outcome = json.loads((run / "result.json").read_text(encoding="utf-8"))
    assert not outcome["result"].startswith("ERR:"), outcome
    messages = [message for request in script.requests for message in request["messages"]]
    assert any("[FRAME_CLARITY_BOOTSTRAP]" in str(message["content"]) for message in messages)

    observed = [json.loads(line) for line in
                (run / "observed.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {"frame", "findings record", "findings message"} <= {
        record["surface"] for record in observed
    }
    journal_path, = measurement_journal_paths(run)
    events = [kernel_measurement.resolve_journal_blob_refs(event, journal_path)
              for event in measurement_events(run)]
    assert any(event["kind"] == "request_final_wire_prepared" and event.get("messages")
               for event in events)

    surfaces = {"provider messages": messages, "prompt journal": events}
    for record in observed:
        surfaces.setdefault(record["surface"], []).append(record["value"])
    leaks = [surface for surface, value in surfaces.items() if marker in json.dumps(value)]
    if any(marker.encode() in wire for wire in (*script.request_bytes, *script.tokenize_request_bytes)):
        leaks.append("provider wire")
    assert not leaks, f"grader-only runner appeared in {', '.join(leaks)}"
    assert row["oracle_test_src"] == runner
    assert "test_src" not in row


if __name__ == "__main__":
    _scripted_worker(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
