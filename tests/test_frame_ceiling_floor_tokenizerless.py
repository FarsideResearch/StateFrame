"""A required floor above the frame ceiling dispatches on endpoints with no tokenizer."""
from __future__ import annotations

import importlib
import json
import re

from test_frame_ceiling_required_floor import CEILING, EVENT, _events
from stateframe.workcopy import create
from test_reduced_reserve_frame_ceiling import _declare_required_source
from test_turn_rebuild_fresh_allocation import _run_live_turn
from _separate_runs import separate_runs  # noqa: F401


def _big_work_copy(tmp_path, source_bytes: int):
    repository = tmp_path / "big-source-repo"
    (repository / "app").mkdir(parents=True)
    (repository / "tests").mkdir()
    (repository / "app" / "__init__.py").write_text("", encoding="utf-8")
    filler = "".join(f"# filler line {i:06d} {'x' * 40}\n" for i in range(source_bytes // 60))
    (repository / "app" / "answer.py").write_text(
        filler + "def answer():\n    return 1\n", encoding="utf-8")
    (repository / "tests" / "test_answer.py").write_text(
        "from app.answer import answer\n\ndef test_answer():\n    assert answer() == 2\n",
        encoding="utf-8")
    return create(repository, tmp_path / "big-source-copy")


def _bind_request_byte_limits(monkeypatch) -> None:
    """Re-derive the import-time byte limits from this test's own context setting.

    kernel_request_budget fixes HARD_MAX_REQUEST_BYTES and its siblings from the environment
    of whichever test imported it first, so a floor sized for a 262144-token context was clamped
    to an earlier test's smaller context when the two shared a process.
    """
    import kernel_endpoint_size as size
    import kernel_request_budget as budget

    legacy = size._legacy_endpoint_size(size.resolve_endpoint_size())
    limit = int(legacy.prompt_budget * budget.ENDPOINT_REQUEST_BYTES_PER_TOKEN)
    for name in ("ENDPOINT_MAX_REQUEST_BYTES", "DEFAULT_MAX_REQUEST_BYTES",
                 "S3_MAX_REQUEST_BYTES", "HARD_MAX_REQUEST_BYTES"):
        monkeypatch.setattr(budget, name, limit)


def _run(tmp_path, monkeypatch, *, context: int, source_bytes: int):
    monkeypatch.setenv("STATEFRAME_CONTEXT_TOKENS", str(context))
    monkeypatch.setenv("STATEFRAME_CEILING", str(CEILING))
    _bind_request_byte_limits(monkeypatch)
    import kernel_request_kind

    monkeypatch.setattr(kernel_request_kind, "guard_physical_send", lambda *a, **k: None)
    copy = _big_work_copy(tmp_path, source_bytes)
    live = importlib.import_module("kernel_working_set_live")

    def live_measure(_meter, **_options):
        def measure(wire):
            from kernel_working_set_prepare import Measurement

            tokens = len(wire) // 4
            return Measurement(tokens, tokens, "calibrated_bytes")
        return measure

    monkeypatch.setattr(live, "live_measure", live_measure)
    return _run_live_turn(
        tmp_path, monkeypatch, copy, task_id=f"nt-{context}-{source_bytes}",
        expected_output_tokens=16_000, prepare_input_hook=_declare_required_source,
        slots=[context], script_steps=[{"tool": "done", "arguments": {}}],
        max_steps=1, stop_after=None,
        task_text="Fix answer in app/answer.py so the public test passes.")


def test_tokenizerless_floor_above_ceiling_dispatches_floor_only(
        tmp_path, monkeypatch, shipped_runtime_profile):
    _o, events, requests, _c, _w = _run(
        tmp_path, monkeypatch, context=262_144, source_bytes=270_000)

    assert requests, [(e.get("kind"), e.get("reason_code")) for e in events]
    assert not _events(events, "working_set_blocked")
    exceeded, = _events(events, EVENT)
    assert exceeded["measurement_method"] == "calibrated_bytes"
    assert exceeded["floor_tokens"] > exceeded["ceiling_tokens"] == CEILING
    # Optional rows never ride above the ceiling: the wire is the floor.
    assert exceeded["floor_tokens"] <= exceeded["context_budget_tokens"]


def test_tokenizerless_source_larger_than_the_context_is_listed_in_a_request_that_fits(
        tmp_path, monkeypatch, shipped_runtime_profile):
    _o, events, requests, _c, _w = _run(
        tmp_path, monkeypatch, context=65_536, source_bytes=270_000)

    assert requests and not _events(events, "working_set_blocked")
    assert not _events(events, EVENT)
    for request in requests:
        # The same measure as the meter above: four bytes a token, the whole request with its answer.
        assert len(json.dumps(request, ensure_ascii=False).encode()) // 4 + request["max_tokens"] <= 65_536
        text = "\n".join(str(row.get("content") or "") for row in request["messages"])
        assert re.search(r"^- app/answer\.py \(\d+ bytes\)$", text, re.M)
        assert "[Current source: app/answer.py]" not in text


def test_tokenizerless_floor_under_ceiling_is_silent(
        tmp_path, monkeypatch, shipped_runtime_profile):
    _o, events, requests, _c, _w = _run(
        tmp_path, monkeypatch, context=262_144, source_bytes=20_000)

    assert requests
    assert not _events(events, EVENT)
    assert _events(events, "working_set_capacity")[-1]["prompt_tokens"] <= CEILING


def test_tokenizerless_floor_dispatches_after_another_test_fixed_a_smaller_byte_limit(
        tmp_path, monkeypatch, shipped_runtime_profile):
    import kernel_request_budget as budget

    # What a 65536-token test leaves behind when it imports the module first.
    for name in ("ENDPOINT_MAX_REQUEST_BYTES", "HARD_MAX_REQUEST_BYTES"):
        monkeypatch.setattr(budget, name, 82_026)
    _o, events, requests, _c, _w = _run(
        tmp_path, monkeypatch, context=262_144, source_bytes=270_000)

    assert requests, [(e.get("kind"), e.get("reason_code")) for e in events]
    exceeded, = _events(events, EVENT)
    assert exceeded["measurement_method"] == "calibrated_bytes"
    assert budget.HARD_MAX_REQUEST_BYTES > 82_026
