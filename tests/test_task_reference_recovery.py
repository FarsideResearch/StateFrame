from __future__ import annotations

import json
from types import SimpleNamespace

from kernel_guaranteed_floor import _task_path, prepare_floor
from kernel_read_exec import execute_read
from test_floor_task_page import _character_measurement, _ticket_floor_case


def test_only_current_missing_task_reference_gets_a_recovery_hint(tmp_path, monkeypatch):
    _, _, original, snapshot, capture = _ticket_floor_case("message")
    prepared = prepare_floor(snapshot, measure=_character_measurement, exact_bytes=8192 * 16,
                             original_task=original, qualifies=lambda _: True)
    capture.qualified_request = SimpleNamespace(body=json.loads(prepared.wire), wire=prepared.wire)
    capture._guaranteed_floor_used = True
    runtime = SimpleNamespace(_active_capture=capture, retained=None, step_ledger=None)
    path = _task_path(original)
    bare = path[1:]

    def read(name, **arguments):
        delivery = {}
        result, text, _ = execute_read(tmp_path, tmp_path / name, name, name, 0,
                                       args={"path": name, **arguments}, measurement=runtime, step=1,
                                       delivery=delivery)
        return result, text, delivery

    result, text, delivery = read(bare)
    assert result == "MISSING"
    assert delivery["failure_class"] == "missing"
    assert text == f'MISSING: this task reference needs its leading @. Use read(path="{path}").'
    result, text, _ = read(bare, start_line=4)
    assert result == "MISSING" and f'path="{path}" and the same read arguments' in text
    with monkeypatch.context() as hidden:
        import kernel_unit_policy

        hidden.setattr(kernel_unit_policy, "active", lambda: SimpleNamespace(visible=lambda name: False))
        result, text, _ = read(bare)
        assert result == "HIDDEN_PATH" and path not in text
    for other in ("missing.py", bare[:-1], bare + "f", bare[:-1] + "z",
                  "stateframe-task-" + "0" * 64, "./" + bare):
        assert "Closest real paths" in read(other)[1]
    (tmp_path / bare).write_text("ordinary file contents\n")
    with monkeypatch.context() as regular_read:
        regular_read.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "off")
        result, text, _ = read(bare)
    assert result == "OK" and "ordinary file contents" in text

    other_root = tmp_path / "current"
    other_root.mkdir()
    capture._guaranteed_floor_used = False
    result, text, _ = execute_read(other_root, other_root / bare, bare, bare, 0,
                                   args={"path": bare}, measurement=runtime, step=2)
    assert result == "MISSING" and "Closest real paths" in text
