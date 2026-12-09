"""Subframe hardening audit (crew-23, 2026-12-09).

REAL findings are pinned as strict xfails: they fail today and must flip to
passing (and lose the marker) when fixed. Passing tests cover HANDLED cases that
had no existing proof.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from stateframe import outcomes, parallel_worker, runner
from stateframe.engine import kernel_parallel
from stateframe.engine.kernel_parallel_unit_accounting import log_truncations
from stateframe.parallel_host import ParallelHostError, ParallelSupervisor
from stateframe.parallel_worker import _pump_output


def _materialize_with(monkeypatch, tmp_path, candidate, owns=("pkg/a.py",), creates=()):
    monkeypatch.setattr(outcomes, "terminal_receipt", lambda run_dir: {"result": "SUBMITTED"})
    monkeypatch.setattr(outcomes, "sealed_artifact_digest", lambda terminal: "0" * 64)
    monkeypatch.setattr(runner, "final_candidate_with_file_digests",
                        lambda run_dir: (candidate, {path: "0" * 64 for path in candidate}))
    worker = SimpleNamespace(run_dir=tmp_path / "run")
    spec = SimpleNamespace(contract=SimpleNamespace(owns=tuple(owns), creates=tuple(creates)))
    return ParallelSupervisor._materialize_submission(worker, spec, tmp_path / "ws")


# Scenario 2 (rogue child writes outside its scope): HANDLED at parallel_host.py:3037-3039.
def test_rogue_child_submission_with_unowned_path_is_refused_before_materializing(monkeypatch, tmp_path):
    with pytest.raises(ParallelHostError, match=r"unowned paths: \['tests/test_a.py'\]"):
        _materialize_with(monkeypatch, tmp_path, {"pkg/a.py": b"x = 1\n", "tests/test_a.py": b"assert True\n"})
    assert not (tmp_path / "ws").exists()


# Scenario 2 (rogue child deletes an owned file): HANDLED at parallel_host.py:3040-3041.
def test_rogue_child_submission_with_deletion_is_refused(monkeypatch, tmp_path):
    with pytest.raises(ParallelHostError, match="cannot delete files"):
        _materialize_with(monkeypatch, tmp_path, {"pkg/a.py": None})


# Scenario 2 (journal/log flood): parallel_worker.py:1182-1193 appends child stdout to
# engine.log with no byte cap, so a chatty or looping child can fill the disk.
# Fixed: the pump keeps a per-child head and tail and drops the middle.
def test_child_log_pump_caps_runaway_output(tmp_path):
    cap = parallel_worker.LOG_HEAD_BYTES + parallel_worker.LOG_TAIL_BYTES
    line = "x" * 1023 + "\n"
    stream = io.StringIO(line * ((cap // 1024) * 2))  # 16 MiB of output
    log = tmp_path / "engine.log"
    _pump_output(stream, log, {"handle": None})
    assert log.stat().st_size <= cap + 256  # plus the single truncation marker line


def _small_cap(monkeypatch, head=10, tail=8):
    monkeypatch.setattr(parallel_worker, "LOG_HEAD_BYTES", head)
    monkeypatch.setattr(parallel_worker, "LOG_TAIL_BYTES", tail)


def test_log_pump_keeps_head_and_tail_and_counts_exact_drop(monkeypatch, tmp_path):
    _small_cap(monkeypatch)
    text = "".join(f"line{i:02d}\n" for i in range(20))  # 140 bytes
    log = tmp_path / "proc" / "1" / "engine.log"
    log.parent.mkdir(parents=True)
    _pump_output(io.StringIO(text), log, {"handle": None})
    data = log.read_bytes()
    marker = parallel_worker._truncation_marker(140 - 18)
    assert data == text.encode()[:10] + marker + text.encode()[-8:]
    assert data.count(b"truncated") == 1
    receipt = json.loads((log.parent / "engine-log-truncated.json").read_text())
    assert receipt["dropped_bytes"] == 122
    assert log_truncations(tmp_path) == [{"incarnation": 1, "dropped_bytes": 122}]


def test_log_pump_under_cap_is_verbatim_without_receipt(monkeypatch, tmp_path):
    _small_cap(monkeypatch)
    for text in ("short\n", "0123456789abcdefg\n"):  # under head; between head and head+tail
        log = tmp_path / f"{len(text)}" / "engine.log"
        log.parent.mkdir()
        _pump_output(io.StringIO(text), log, {"handle": None})
        assert log.read_text() == text
        assert not (log.parent / "engine-log-truncated.json").exists()


def test_log_truncation_is_journaled_with_unit_and_dropped_bytes(monkeypatch, tmp_path):
    _small_cap(monkeypatch)
    log = tmp_path / "units" / "u1" / "proc" / "2" / "engine.log"
    log.parent.mkdir(parents=True)
    _pump_output(io.StringIO("z" * 50), log, {"handle": None})
    events = []
    journal = SimpleNamespace(emit=lambda kind, **fields: events.append((kind, fields)))
    kernel_parallel._journal_unit_accounting(SimpleNamespace(runtime=SimpleNamespace(journal=journal)),
                                             tmp_path, "u1")
    assert events == [("parallel_unit_log_truncated", {"unit": "u1", "incarnation": 2, "dropped_bytes": 32})]


def test_runaway_child_completes_without_blocking_on_its_pipe(monkeypatch, tmp_path):
    _small_cap(monkeypatch, head=4096, tail=4096)
    child = subprocess.Popen([sys.executable, "-c",
                              "import sys\nfor _ in range(20000): sys.stdout.write('y' * 511 + '\\n')"],
                             stdout=subprocess.PIPE, text=True)
    log = tmp_path / "engine.log"
    _pump_output(child.stdout, log, {"handle": None})
    assert child.wait(timeout=60) == 0
    assert log.stat().st_size <= 8192 + 256
    assert json.loads((tmp_path / "engine-log-truncated.json").read_text())["dropped_bytes"] == 20000 * 512 - 8192
