"""What a run costs on disk, measured in bytes and files instead of by how it is stored."""
from __future__ import annotations

import hashlib
import json
import pickle
import random
import shutil
import sys
import zlib

import enginecheck
import pytest
import test_resume_keeps_saved_work as work
from _journal import write_journal_bytes
from _timeouts import scaled
from engine_run import run_monitored
from enginecheck.resume import _document, _engine_arguments

from stateframe.engine import kernel_checkpoint as checkpoint
from stateframe.engine.kernel_history_spool import HistorySpool
from stateframe.engine.kernel_measurement import _read_journal_blob
from stateframe.engine.kernel_memfix_history import SpoolEventMap
from stateframe.scripted_endpoint import Script, serve

STORE = "worker/measurement-runs/fixture/blobs"


def test_a_history_of_small_rows_costs_little_more_than_the_rows(tmp_path):
    spool = HistorySpool(directory=tmp_path)
    row = {"kind": "event", "text": "x" * 1700}
    for _ in range(3000):
        spool.append(row)
    assert spool.spool_bytes < 3000 * len(pickle.dumps(row, protocol=5)) * 1.15
    assert len(spool) == 3000 and spool[0] == spool[2999] == row
    spool.close()


def test_large_evidence_takes_a_fraction_of_its_size(tmp_path):
    events = SpoolEventMap(directory=tmp_path)
    rows = {f"id-{n}": {"event_id": f"id-{n}", "body": f"line {n} of evidence\n" * 2000} for n in range(70)}
    for key, value in rows.items():
        events.append(key, value)
    assert events._rows.spool_bytes < sum(len(pickle.dumps(value, protocol=5)) for value in rows.values()) / 5
    assert dict(events) == rows


def test_checkpoints_do_not_store_a_file_for_every_journal_record(tmp_path, monkeypatch):
    monkeypatch.setenv(checkpoint.LEGACY_DIRECT_ENGINE_ENV, "1")
    monkeypatch.setattr(checkpoint, "_SIGNING_KEY", [b"disk-footprint-signing-key-0123456"])
    context = {name: {} for name in ("hostfns", "participants", "framecells", "framefuncs", "cvars")}
    state = {"frame": {}, "modules": {}, "classes": {}, "patched": {}, "participants": {},
             "context": [], "random": random.Random(1).getstate()}
    monkeypatch.setattr(checkpoint, "collect", lambda _frame: (dict(state), context))
    monkeypatch.setattr(checkpoint, "dump_to",
                        lambda stream, payload, _ctx, protocol=5: pickle.dump(payload, stream))
    run, blobs = tmp_path / "run", tmp_path / "run" / STORE
    blobs.mkdir(parents=True)
    records = {}
    for step in range(1, 6):
        for n in range(60):
            data = json.dumps({"step": step, "n": n, "text": "shared line\n" * 400}).encode()
            name = hashlib.sha256(data).hexdigest()
            (blobs / f"{name}.zlib").write_bytes(zlib.compress(data, 6))
            records[name] = data
            write_journal_bytes(blobs.parent / "events.jsonl", name.encode() + b"\n", append=True)
        saved = checkpoint.save(None, step, run)

    stored = {(info.st_dev, info.st_ino): info.st_blocks * 512
              for path in (run / "checkpoints").rglob("*") if path.is_file() for info in [path.stat()]}
    live = sum(path.stat().st_blocks * 512 for path in blobs.iterdir())
    assert len(stored) < len(records) / 3
    assert sum(stored.values()) < live / 2
    shutil.rmtree(blobs)
    checkpoint._restore_files(saved, run, checkpoint.validate(saved))
    assert {name: _read_journal_blob(blobs.parent / "events.jsonl", name) for name in records} == records


# The time limit passes while the records are packed, however long the engine took before that. Like a slow
# fsync, the step cannot be interrupted: it moves the clock past the limit and holds the alarm until it returns.
LIMIT_PASSES_IN_STORAGE = """
import pathlib, runpy, signal, sys, time
from stateframe import storage_gc
real = time.monotonic
def outlast(*args, **kwargs):
    signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGALRM])
    time.monotonic = lambda: real() + {limit}
    if signal.getitimer(signal.ITIMER_REAL)[0]:
        signal.setitimer(signal.ITIMER_REAL, 0.01)
        time.sleep(0.1)
    stopped_by = "nothing"
    try:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGALRM])
    except BaseException as error:
        stopped_by = type(error).__name__
        raise
    finally:
        pathlib.Path({record!r}).write_text(stopped_by)
storage_gc.seal_measurements = outlast
sys.argv = ["stateframe", *sys.argv[1:]]
runpy.run_module("stateframe", run_name="__main__")
"""


@pytest.mark.host_sandbox
def test_storage_work_that_outlasts_the_time_limit_keeps_the_finished_result(tmp_path):
    limit = 7200  # far away until storage starts, so a slow machine cannot reach it earlier
    scenario = enginecheck.Scenario(files=work.FILES, task="Fix add and mul in pkg/core.py so the tests pass.",
                                    steps=[work.FIRST, *work.FINISH],
                                    max_turns=6, cli_args=("--run-timeout-seconds", str(limit)))
    repo, run, record = tmp_path / "repo", tmp_path / "run", tmp_path / "stopped-by"
    enginecheck._write_repo(repo, scenario.files)
    endpoint = serve(Script(_document(scenario.steps)))
    try:
        arguments = _engine_arguments(scenario, repo, run, f"http://127.0.0.1:{endpoint.server_port}/v1")
        at = arguments.index("-m")
        assert arguments[0] == sys.executable and arguments[at + 1] == "stateframe"
        arguments[at:at + 2] = ["-c", LIMIT_PASSES_IN_STORAGE.format(limit=limit, record=str(record))]
        done = run_monitored(arguments, env=enginecheck._engine_environment(scenario.switches), run_dir=run,
                             expected_seconds=scaled(300), step="storage past the time limit", check=False)
    finally:
        endpoint.shutdown()
        endpoint.server_close()
    assert record.exists(), done.stdout + done.stderr
    assert done.returncode == 0, done.stdout + done.stderr
    assert record.read_text() == "_StorageTimeUp"
    summary = json.loads((run / "summary.json").read_text())
    assert json.loads(done.stdout)["engine_result"] == summary["engine_result"] == "SUBMITTED"
