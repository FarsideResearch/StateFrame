"""FU-070-ALLOC: the child edit gate judges the request that was sent, not the pre-render list."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from kernel_source_view import file_floor_messages

PATH = "owned_source.py"
SOURCE = "".join(f"VALUE_{line:04d} = {line}\n" for line in range(2100))
TASK = {"role": "user", "content": "Task: inspect the owned source."}


def _prepared(pre_render: list[dict], sent: list[dict] | None) -> SimpleNamespace:
    """A prepared request whose pre-render list lacks the source window; ``sent`` is the wire."""
    qualified = None if sent is None else SimpleNamespace(body={"messages": sent})
    capture = SimpleNamespace(request_id="req-sent", qualified_request=qualified)
    return SimpleNamespace(messages=tuple(pre_render), capture=capture)


def _admit(prepared: SimpleNamespace):
    from probes.react_repair import _admit_sent_edit

    return _admit_sent_edit(prepared, path=PATH, source=SOURCE.encode("utf-8"))


def test_edit_admitted_from_complete_sent_wire_when_pre_render_has_no_pages() -> None:
    pages = file_floor_messages(PATH, SOURCE)
    prepared = _prepared([TASK], [TASK, *pages])
    assert _admit(prepared) == (True, "", "")


def test_edit_refused_when_sent_wire_is_missing_a_middle_page() -> None:
    pages = file_floor_messages(PATH, SOURCE)
    # pages[0..2] are the three source pages and pages[3] is the map line; drop the middle page.
    partial = [TASK, pages[0], pages[2], pages[3]]
    ok, reason, _detail = _admit(_prepared([TASK], partial))
    assert ok is False
    assert reason == "incomplete_view"


def test_edit_refused_when_only_one_page_of_several_is_sent() -> None:
    pages = file_floor_messages(PATH, SOURCE)
    ok, reason, _detail = _admit(_prepared([TASK], [TASK, pages[0], pages[3]]))
    assert ok is False
    assert reason == "incomplete_view"


def test_edit_fails_closed_without_a_qualified_sent_wire() -> None:
    pages = file_floor_messages(PATH, SOURCE)
    # The pre-render list is complete, but no sent wire exists: must refuse, never admit on pre-render.
    ok, reason, _detail = _admit(_prepared([TASK, *pages], None))
    assert ok is False
    assert reason == "incomplete_view"


def _unit(owns: set[str], creates: set[str] = frozenset()) -> SimpleNamespace:
    contract = SimpleNamespace(owns=tuple(sorted(owns)), creates=tuple(sorted(creates)))
    return SimpleNamespace(spec=SimpleNamespace(contract=contract))


def _owned_file(tmp_path: Path) -> Path:
    target = tmp_path / PATH
    target.write_text(SOURCE, encoding="utf-8")
    return target


def test_gate_scope_reads_allocator_enabled_not_the_raw_environment(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import kernel_read_receipts
    from probes.react_repair import _unit_edit_needs_sent_view

    owned = _owned_file(tmp_path)
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "off")
    monkeypatch.setattr(kernel_read_receipts, "enabled", lambda: True)
    assert _unit_edit_needs_sent_view(_unit({PATH}), op="edit", path=PATH, file=owned) is True
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    monkeypatch.setattr(kernel_read_receipts, "enabled", lambda: False)
    assert _unit_edit_needs_sent_view(_unit({PATH}), op="edit", path=PATH, file=owned) is False


def test_gate_never_runs_with_the_allocator_off(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from probes.react_repair import _unit_edit_needs_sent_view

    owned = _owned_file(tmp_path)
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "off")
    assert _unit_edit_needs_sent_view(_unit({PATH}), op="edit", path=PATH, file=owned) is False
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    assert _unit_edit_needs_sent_view(_unit({PATH}), op="edit", path=PATH, file=owned) is True


def test_gate_skips_missing_and_symlinked_owned_paths(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from probes.react_repair import _unit_edit_needs_sent_view

    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    owned = _owned_file(tmp_path)
    link = tmp_path / "linked.py"
    link.symlink_to(owned)
    unit = _unit({PATH, "linked.py", "absent.py"})
    assert _unit_edit_needs_sent_view(unit, op="edit", path="linked.py", file=link) is False
    assert _unit_edit_needs_sent_view(
        unit, op="edit", path="absent.py", file=tmp_path / "absent.py") is False
    assert _unit_edit_needs_sent_view(unit, op="edit", path="", file=owned) is False


def test_created_path_edit_is_outside_the_gate_by_documented_scope(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from probes.react_repair import _unit_edit_needs_sent_view
    from test_unit_visibility import policy

    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    owned = _owned_file(tmp_path)
    created = tmp_path / "new_module.py"
    created.write_text("VALUE = 1\n", encoding="utf-8")
    unit = _unit({PATH}, creates={"new_module.py"})
    assert _unit_edit_needs_sent_view(unit, op="edit", path="new_module.py", file=created) is False
    assert _unit_edit_needs_sent_view(unit, op="create", path=PATH, file=owned) is False
    assert _unit_edit_needs_sent_view(unit, op="edit", path=PATH, file=owned) is True
    # The scope rests on this: a unit edits only through tools anchored on current bytes.
    # A new unit edit tool must revisit the created-path exclusion (CHANGELOG, helper docstring).
    assert policy((PATH,)).mutating_tools == {"str_replace", "insert_before", "file_create"}


def test_edit_gate_refusal_path_never_dereferences_capture_directly() -> None:
    # The refusal journal line runs exactly when the sent wire is missing,
    # which includes prepared.capture being None; a direct attribute access
    # there turned a clean SOURCE_NOT_VERIFIED refusal into AttributeError.
    import pathlib
    import re

    import probes.react_repair as rr

    text = pathlib.Path(rr.__file__).read_text(encoding="utf-8")
    block = text[text.index('"edit_admission_refused"'):][:400]
    assert "_prepared.capture." not in block
    assert re.search(r"getattr\(getattr\(_prepared, \"capture\", None\)", block)
    assert rr._admit_sent_edit(SimpleNamespace(messages=(), capture=None),
                            path="a.py", source=b"x\n")[0] is False


@pytest.mark.parametrize("case", [
    "sent", "stale", "omitted", "foreign_request", "foreign_response", "foreign_snapshot",
    "foreign_dispatch", "unverified_delivery", "missing_selection", "prefix_disabled",
    "truncated", "foreign_empty", "empty_sent", "empty_omitted",
])
def test_queued_unit_edit_is_bound_to_its_own_complete_sent_source(monkeypatch, case):
    import hashlib
    from contextlib import nullcontext
    import kernel_native_prefix as prefix
    from kernel_continuation_executive import ContinuationExecutive
    from kernel_continuation_state import ContinuationError
    from probes.react_repair import _admit_sent_edit

    origin = "original-send"
    old = "" if case in {"empty_sent", "empty_omitted"} else "return_value = 1\n"
    wire = (file_floor_messages(PATH, old) if old else
            [{"role": "user", "content": f"[Working source: {PATH}]\n"}])
    batch = SimpleNamespace(selected_ref="selected", index=2, origin=origin,
                            origin_snapshot="origin-snapshot", origin_response_event_id="response")
    selected = dict(batch_index=1, new_model_request=False, request_id="logical-dispatch",
                    dispatch_snapshot_id="after-first-write", origin_request_id=origin,
                    origin_snapshot_id="origin-snapshot", origin_response_event_id="response")

    def event(ref, kind):
        if case == "missing_selection":
            raise ContinuationError("missing selection")
        assert (ref, kind) == ("selected", "native_batch_action_selected")
        return selected

    def verified_origin(evidence, actual):
        assert actual == selected
        bound = {"origin_snapshot_id":"origin-snapshot", "origin_binding":{
            "product_files":{PATH:"sha256:" + hashlib.sha256(old.encode()).hexdigest()}}}
        body = {"messages": ([TASK] if case in {"omitted", "empty_omitted"} else wire)}
        return [], bound, {"event_id":"response"}, {}, body, case != "unverified_delivery"

    monkeypatch.setattr(prefix, "_origin_delivery", verified_origin)
    executive = ContinuationExecutive.__new__(ContinuationExecutive)
    executive._evidence = SimpleNamespace(native_prefix=case != "prefix_disabled", event=event)
    executive.journal = SimpleNamespace(ownership=nullcontext)
    queued = _prepared(wire, wire)
    queued.capture.request_id = "logical-dispatch"
    queued.capture.snapshot_id = "after-first-write"
    current = old.encode() if case != "stale" else b"return_value = 4\n"
    if case in {"truncated", "foreign_empty"}:
        current = b""
    if case in {"foreign_request", "foreign_empty"}:
        batch.origin = "another-send"
    if case == "foreign_response":
        batch.origin_response_event_id = "another-response"
    if case == "foreign_snapshot":
        batch.origin_snapshot = "other-origin-snapshot"
    if case == "foreign_dispatch":
        queued.capture.snapshot_id = "other-dispatch-snapshot"
    ok, _, _ = _admit_sent_edit(queued, batch=batch, continuation=SimpleNamespace(engine=executive),
                                path=PATH, source=current)
    assert ok is (case in {"sent", "empty_sent"})


def test_native_worker_applies_two_sent_disjoint_edits_and_parent_submits(tmp_path, monkeypatch):
    import json
    import os
    import sys

    from engine_run import run_monitored
    from stateframe.scripted_endpoint import Script, serve

    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "left.py").write_text("VALUE = 1\n")
    (repo / "right.py").write_text("VALUE = 2\n")
    check = "tests/test_values.py"
    selector = check + "::test_pair"
    (repo / check).write_text("import left, right\n\ndef test_pair():\n"
                              "    assert (left.VALUE, right.VALUE) == (3, 4)\n")
    config = tmp_path / "config.toml"
    config.write_text("[checks]\nspec_obligations = false\nspec_witnesses = false\n")
    config.chmod(0o600)
    paths = ("left.py", "right.py")
    writes = [{"tool":"str_replace", "arguments":{"path":path, "old_str":f"VALUE = {before}",
                                                  "new_str":f"VALUE = {before + 2}"}}
              for before, path in enumerate(paths, 1)]
    script = Script({"slots":[65536, 65536], "steps":[
        {"tool":"parallel", "arguments":{"subframes":[{"id":"pair", "goal":"Update both values",
                                                       "owns":list(paths), "check":selector}]}},
        {**writes[0], "also":[writes[1]]},
        {"tool":"run_tests", "arguments":{"target":check}},
        {"tool":"done", "arguments":{"summary":"Both updates verified."}},
    ]})
    server = serve(script)
    run = tmp_path / "run"
    from _stateframe_home import isolated_stateframe_home

    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    environment = {key:value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    environment.update({"PYTHONPATH":str(Path(__file__).resolve().parents[1] / "src"),
                        "STATEFRAME_HOME":isolated_stateframe_home()})
    command = [sys.executable, "-m", "stateframe", "run", "--config", str(config), "--repo", str(repo),
               "--task", "Update left.py VALUE to 3 and right.py VALUE to 4.", "--model", "scripted",
               "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--check", check,
               "--test-python", sys.executable,
               "--parallel", "1", "--parallel-min-subframes", "1", "--parallel-max-subframes", "1",
               "--parallel-subframe-max-requests", "3", "--slot", "0", "--parallel-slots", "1",
               "--protect-tests", "all", "--max-turns", "14", "--run-dir", str(run),
               "--keep-run-environment", "--json"]
    try:
        completed = run_monitored(command, cwd=repo, env=environment, run_dir=run,
                                  expected_seconds=60, step="native worker sibling edits")
    finally:
        server.shutdown()
        server.server_close()
    assert completed.returncode == 0, (completed.stdout + completed.stderr)[-1500:]
    calls = [req for req in script.requests if req.get("id_slot") == 1]
    assert len(calls) == 1, "both edits must apply from the one provider response"
    for path in paths:
        assert any(msg["role"] == "user" and msg.get("content", "").startswith(f"[Current source: {path}]")
                   and (repo / path).read_text() in msg["content"] for msg in calls[0]["messages"])
    result_file, = (run / "parallel").glob("*/result.json")
    unit, = json.loads(result_file.read_bytes())["outcomes"]
    assert unit["status"] == "COMMITTED" and unit["check"] == "PASS"
    assert {row["path"] for row in unit["files"]} == set(paths)
    assert json.loads(completed.stdout)["succeeded"] is True
    assert (run / "workspace" / check).read_bytes() == (repo / check).read_bytes()
