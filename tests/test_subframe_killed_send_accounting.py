"""A subframe killed mid-request must not leave its in-flight tokens silently uncounted."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from stateframe import runner
from stateframe.engine import kernel_parallel
from stateframe.engine.kernel_parallel_records import UnitUsage
from stateframe.engine.kernel_parallel_unit_accounting import (
    KILLED_SENDS_FILE,
    inflight_usage,
    killed_rows,
    record_killed_inflight,
)
from stateframe.parallel_worker import WorkerHandle


@pytest.fixture(autouse=True)
def _frame_tokens(monkeypatch):
    monkeypatch.setattr(kernel_parallel, "_initial_frame_tokens", lambda run_dir: 100)


def _unit(tmp_path: Path) -> Path:
    run = tmp_path / "units" / "u1"
    run.mkdir(parents=True)
    return run


def _ledger(run: Path, *rows: tuple[str, str, dict | None]) -> None:
    with (run / "sends-ledger.jsonl").open("a") as stream:
        for send_id, state, usage in rows:
            row = {"schema": "x", "send_id": send_id, "state": state}
            if usage is not None:
                row["usage"] = usage
            stream.write(json.dumps(row) + "\n")


def _send(run: Path, index: int, prompt: int, completion: int) -> None:
    with (run / "sends.jsonl").open("a") as stream:
        stream.write(json.dumps({"send": index, "prompt_tokens": prompt, "completion_tokens": completion}) + "\n")


def _sid(index: int, attempt: int = 0) -> str:
    return f"1:4242:{index}:{attempt}:{'a' * 20}"


def _completed_then_killed(run: Path) -> None:
    _ledger(run, (_sid(1), "AUTHORIZED", None), (_sid(1), "SETTLED", {"prompt_tokens": 10}))
    _send(run, 1, 10, 2)
    _ledger(run, (_sid(2), "AUTHORIZED", None))  # killed while request 2 was in flight


def test_killed_inflight_request_gets_a_row_with_unknown_tokens(tmp_path):
    run = _unit(tmp_path)
    _completed_then_killed(run)
    rows = record_killed_inflight(run, reason="timed_out")
    assert rows == [{"send": 2, "killed": True, "send_ids": [_sid(2)], "prompt_tokens": None,
                     "completion_tokens": None, "tokens_unknown": True, "reason": "timed_out"}]
    assert killed_rows(run) == rows
    assert "send" in json.loads((run / "sends.jsonl").read_text().splitlines()[-1])
    assert len((run / "sends.jsonl").read_text().splitlines()) == 1  # replay tape input untouched


def test_settled_but_unrecorded_request_keeps_its_ledger_tokens(tmp_path):
    run = _unit(tmp_path)
    _ledger(run, (_sid(1, 0), "AUTHORIZED", None), (_sid(1, 0), "SETTLED", {}),
            (_sid(1, 1), "AUTHORIZED", None),
            (_sid(1, 1), "SETTLED", {"prompt_tokens": 7, "completion_tokens": 3}))
    [row] = record_killed_inflight(run, reason="cancelled")
    assert (row["prompt_tokens"], row["completion_tokens"], row["tokens_unknown"]) == (7, 3, False)
    assert row["send_ids"] == [_sid(1, 0), _sid(1, 1)]
    assert inflight_usage(run) == (1, 7, 3, 0)


def test_unit_usage_counts_killed_request_and_flags_lower_bound(tmp_path):
    run = _unit(tmp_path)
    _completed_then_killed(run)
    usage = kernel_parallel._usage(run)
    assert (usage.requests, usage.prompt_tokens, usage.completion_tokens) == (2, 10, 2)
    assert usage.unknown_token_requests == 1 and usage.tokens_lower_bound is True
    record_killed_inflight(run, reason="timed_out")
    assert kernel_parallel._usage(run) == usage  # durable row and ledger gap are the same request


def test_record_is_idempotent_and_never_double_counts_a_completed_request(tmp_path):
    run = _unit(tmp_path)
    _completed_then_killed(run)
    assert len(record_killed_inflight(run, reason="timed_out")) == 1
    assert record_killed_inflight(run, reason="timed_out") == []
    assert len((run / KILLED_SENDS_FILE).read_text().splitlines()) == 1
    # A resumed incarnation later records request 2 for real: the killed row stops counting.
    _send(run, 2, 20, 5)
    usage = kernel_parallel._usage(run)
    assert (usage.requests, usage.prompt_tokens, usage.completion_tokens) == (2, 30, 7)
    assert usage.tokens_lower_bound is False
    assert record_killed_inflight(run, reason="timed_out") == []


def test_clean_unit_is_exact_and_has_no_killed_file(tmp_path):
    run = _unit(tmp_path)
    _ledger(run, (_sid(1), "AUTHORIZED", None), (_sid(1), "SETTLED", {"prompt_tokens": 4}))
    _send(run, 1, 4, 1)
    assert record_killed_inflight(run, reason="cancelled") == []
    assert not (run / KILLED_SENDS_FILE).exists()
    assert kernel_parallel._usage(run).tokens_lower_bound is False


def test_unit_usage_reads_results_written_before_the_field():
    old = {"requests": 1, "physical_sends": 1, "prompt_tokens": 5, "completion_tokens": 3,
           "initial_frame_tokens": 100}
    usage = UnitUsage.from_json(old)
    assert usage.unknown_token_requests == 0 and not usage.tokens_lower_bound
    assert UnitUsage.from_json(UnitUsage(1, 1, 5, 3, 100, 2).to_json()).unknown_token_requests == 2


def test_run_summary_totals_are_marked_lower_bound(tmp_path, monkeypatch):
    outcomes = [SimpleNamespace(unit_id=u, status="FAILED", reason="TIMEOUT", wall_seconds=1.0, usage=usage)
                for u, usage in (("a", UnitUsage(2, 2, 10, 2, 100, 1)), ("b", UnitUsage(1, 1, 5, 1, 100)))]
    result = SimpleNamespace(call_id="c1", outcomes=outcomes, final_check=None, integration=None,
                             admission=SimpleNamespace(refusal=None),
                             measured=SimpleNamespace(parallel_wall_seconds=1.0,
                                                      to_json=lambda: defaultdict(float, peak_active_workers=2)))
    (tmp_path / "parallel" / "c1").mkdir(parents=True)
    (tmp_path / "parallel" / "c1" / "result.json").write_text("{}")
    from stateframe.engine import kernel_parallel_records
    monkeypatch.setattr(kernel_parallel_records.ParallelResult, "from_json", staticmethod(lambda raw: result))
    summary = runner._parallel_summary(tmp_path)
    assert summary["totals"]["prompt_tokens"] == 15
    assert summary["totals"]["unknown_token_requests"] == 1
    assert summary["totals"]["tokens_lower_bound"] is True
    assert [item["tokens_lower_bound"] for item in summary["subframes"]] == [True, False]


def test_reaped_killed_child_records_its_inflight_request(tmp_path):
    run = _unit(tmp_path)
    _completed_then_killed(run)
    handle = SimpleNamespace(run_dir=run, timed_out=True, cancel_started=1.0, _log_error=None)
    WorkerHandle._record_killed_sends(handle, -9)
    assert [row["reason"] for row in killed_rows(run)] == ["timed_out"]


def test_killed_send_is_journaled(tmp_path):
    run = _unit(tmp_path)
    _completed_then_killed(run)
    record_killed_inflight(run, reason="timed_out")
    events = []
    journal = SimpleNamespace(emit=lambda kind, **fields: events.append((kind, fields)))
    kernel_parallel._journal_unit_accounting(SimpleNamespace(runtime=SimpleNamespace(journal=journal)),
                                             tmp_path, "u1")
    assert events == [("parallel_unit_send_killed", {"unit": "u1", "send": 2, "tokens_unknown": True})]
