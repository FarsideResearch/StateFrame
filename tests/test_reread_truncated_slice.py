"""Regression coverage for rereads after a truncated source slice."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

from kernel_read_exec import execute_read
from kernel_source_delivery import deliver_source
from test_read_receipts import Journal


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/hero_fail_open/fx-r4et1-8162-webhook-o48"


def _runtime(tmp_path: Path, request_number: int = 18):
    return SimpleNamespace(
        owner=SimpleNamespace(workspace_revision=1),
        _frame_budget_request_count=request_number,
        current_request_id=f"request-{request_number}",
        retained=None,
        step_ledger=None,
        journal=Journal(tmp_path / "audit/events.jsonl"),
    )


def _workspace(tmp_path: Path) -> tuple[Path, Path, str]:
    root = tmp_path / "workspace"
    path = root / "tests/test_delivery.py"
    path.parent.mkdir(parents=True)
    shutil.copyfile(FIXTURE / "workspace/tests/test_delivery.py.txt", path)
    return root, path, path.read_text()


def _read(root, path, runtime, arguments, *, step, visible_messages=(), page_byte_limit=3200,
          fit_on_next_request=False):
    result, observation, _source_bytes = execute_read(
        root, path, arguments["path"], arguments["path"], 0,
        args=arguments, measurement=runtime, step=step,
        visible_messages=visible_messages, page_byte_limit=page_byte_limit,
        fit_on_next_request=fit_on_next_request,
    )
    assert result == "OK", observation
    return observation


def _wire_0020():
    return json.loads((FIXTURE / "wire-0020.json").read_text())


def test_wire_0020_reread_returns_whole_test_file_without_unchanged_stub(
        tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    monkeypatch.setenv("STATEFRAME_CODE_BOOKMARKS", "on")
    monkeypatch.setenv("STATEFRAME_REREAD_RESULT_TRUTH", "on")
    root, path, source = _workspace(tmp_path)
    wire = _wire_0020()
    source_revision = hashlib.sha256(path.read_bytes()).hexdigest()
    assert f"read1:{source_revision}:" in wire["visible_messages"][0]["content"]
    runtime = _runtime(tmp_path, 18)
    arguments = wire["tool_call"]["arguments"]

    _read(root, path, runtime, arguments, step=18)
    runtime._frame_budget_request_count = 20
    runtime.current_request_id = "request-20"
    observation = _read(
        root, path, runtime, arguments, step=20,
        visible_messages=wire["visible_messages"],
    )

    assert f"\n{source}" in observation
    assert "unchanged since request" not in observation


def test_truncated_source_slice_does_not_satisfy_plain_read(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "off")
    monkeypatch.setenv("STATEFRAME_CODE_BOOKMARKS", "on")
    monkeypatch.setenv("STATEFRAME_REREAD_RESULT_TRUTH", "on")
    root, path, source = _workspace(tmp_path)
    wire = _wire_0020()

    observation = _read(
        root, path, _runtime(tmp_path), wire["tool_call"]["arguments"], step=20,
        visible_messages=wire["visible_messages"],
    )

    assert f"\n{source}" in observation
    assert "unchanged since request" not in observation


def test_full_file_present_in_request_allows_unchanged_note(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "off")
    monkeypatch.setenv("STATEFRAME_CODE_BOOKMARKS", "on")
    monkeypatch.setenv("STATEFRAME_REREAD_RESULT_TRUTH", "on")
    root, path, source = _workspace(tmp_path)
    runtime = _runtime(tmp_path, 18)
    arguments = {"path": "tests/test_delivery.py"}
    _read(root, path, runtime, arguments, step=18)

    full_page = deliver_source(
        source.encode(), "tests/test_delivery.py", 0,
        args={"path": "tests/test_delivery.py", "max_lines": 1000, "max_chars": 64000},
    )
    runtime._frame_budget_request_count = 20
    runtime.current_request_id = "request-20"
    observation = _read(
        root, path, runtime, arguments, step=20,
        visible_messages=[{"role": "tool", "content": full_page.text}],
    )

    assert f"\n{source}" in observation
    assert "unchanged since request 18" in observation


def test_explicit_line_range_remains_limited(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "off")
    monkeypatch.setenv("STATEFRAME_CODE_BOOKMARKS", "on")
    monkeypatch.setenv("STATEFRAME_REREAD_RESULT_TRUTH", "on")
    root, path, source = _workspace(tmp_path)
    lines = source.splitlines(keepends=True)

    observation = _read(
        root, path, _runtime(tmp_path),
        {"path": "tests/test_delivery.py", "start_line": 3, "end_line": 4},
        step=1,
    )

    assert f"\n{''.join(lines[2:4])}" in observation
    assert lines[0] not in observation
    assert lines[5] not in observation


def test_reread_uses_sent_slice_even_when_draft_has_whole_file(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    monkeypatch.setenv("STATEFRAME_CODE_BOOKMARKS", "on")
    monkeypatch.setenv("STATEFRAME_REREAD_RESULT_TRUTH", "on")
    root, path, source = _workspace(tmp_path)
    wire = _wire_0020()
    runtime = _runtime(tmp_path, 18)
    arguments = wire["tool_call"]["arguments"]
    full = _read(root, path, runtime, arguments, step=18)

    runtime._frame_budget_request_count = 20
    runtime.current_request_id = "request-20"
    runtime._last_wire_messages_for_reads = wire["visible_messages"]
    observation = _read(
        root, path, runtime, arguments, step=20,
        visible_messages=[{"role": "tool", "content": full}],
    )
    assert f"\n{source}" in observation
    assert "unchanged since request" not in observation


def test_plain_read_presents_final_cache_layout_file_past_line_1000(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    monkeypatch.setenv("STATEFRAME_HERO_SOURCE_EVIDENCE", "on")
    path = ROOT / "tests/test_final_cache_layout.py"
    source = path.read_text()
    assert len(source.splitlines()) > 1000
    monkeypatch.setattr("kernel_read_receipts.source_first_enabled", lambda: True)
    runtime = _runtime(tmp_path)
    runtime._active_capture = SimpleNamespace()
    observation = _read(ROOT, path, runtime, {"path": "tests/test_final_cache_layout.py"},
                        step=1, fit_on_next_request=True)

    assert f"\n{source}" in observation
