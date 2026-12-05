"""Render and schedule XC receipts and stage them through the micrograph slot."""

from __future__ import annotations

import os
import stat
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import kernel_mg_slot
import kernel_xc_deliver as xc
import pytest
from _journal import CaptureJournal
from _stateframe_home import isolated_stateframe_home


def _failure(
    check: str = "load", module: str = "src/pkg/store.py", line: int = 3, **overrides: object,
) -> dict[str, object]:
    evidence: dict[str, object] = {
        "check": check,
        "kind": "NameError",
        "module": module,
        "symbol": "",
        "line": line,
        "selector": "import pkg.store",
        "observed": "name 'registry' is not defined",
        "span": "if enabled:\n\tkey = 'café'  \n\tregistry.add(key)\n\nready = True\n",
    }
    evidence.update(overrides)
    identity = "|".join(str(evidence[field]) for field in ("check", "kind", "module", "symbol", "observed"))
    evidence["signature"] = sha256(identity.encode()).hexdigest()
    return evidence


@pytest.fixture
def slot_offer(monkeypatch: pytest.MonkeyPatch) -> Mock:
    offer = Mock()
    monkeypatch.setattr(kernel_mg_slot, "offer", offer)
    return offer


def test_render_exact_shape_and_verbatim_source() -> None:
    failure = _failure()
    block, marker, node_key, node_hash = xc.render(failure)

    assert marker == "[EXECUTED RED load src/pkg/store.py:3]"
    assert block == (
        f"{marker}\n"
        "Exercised: import pkg.store\n"
        "Observed: NameError: name 'registry' is not defined\n"
        "Owner (src/pkg/store.py lines 1-5):\n"
        "    if enabled:\n"
        "    \tkey = 'café'  \n"
        "    \tregistry.add(key)\n"
        "    \n"
        "    ready = True\n"
        "Expected: import pkg.store runs without NameError."
    )
    assert marker == kernel_mg_slot.wire_marker(block)
    assert node_hash == failure["signature"]
    assert node_key == f"xc:{node_hash}"


@pytest.mark.parametrize("dirname", ["workspace", "Ada Workspace"])
def test_render_shortens_absolute_paths_inside_and_outside_the_repo(tmp_path: Path, dirname: str) -> None:
    root = tmp_path / dirname
    module = "vaultdocs/permissions.py"
    failure = _failure(module=module, observed=f"({root / module})")

    block, _, _, _ = xc.render(failure, root=root)

    assert block.splitlines()[2] == "Observed: NameError: (vaultdocs/permissions.py)"
    failure["observed"] = f"'{tmp_path / 'host files' / 'external.py'}'"
    failure["selector"] = f"open('{root / module}')"
    failure["span"] = f"open('{root / module}')\nget('https://example.com/status')\n"
    block, _, _, _ = xc.render(failure, root=root)
    assert block.splitlines()[2] == "Observed: NameError: 'external.py'"
    assert f"Exercised: open('{module}')\n" in block
    assert f"    open('{module}')\n    get('https://example.com/status')\n" in block


def test_render_drops_outer_lines_before_changing_owner_source() -> None:
    failure = _failure(
        line=24,
        span=f"# {'あ' * 200}\n  \n    registry.add(key)\n# {'é' * 300}\n",
    )

    block, _, _, _ = xc.render(failure)

    assert len(block.encode()) <= 700
    assert "Owner (src/pkg/store.py lines 23-24):\n      \n        registry.add(key)\n" in block


def test_render_caps_utf8_with_one_long_line_and_flattens_exception_text() -> None:
    failure = _failure(
        line=9,
        selector="store.open(" + "'文'" * 150 + ")",
        observed="malformed payload\r\n" + "🙂" * 210,
        span=f"    return registry['{'é' * 400}']",
    )

    block, marker, _, _ = xc.render(failure)
    header, exercised, observed, owner, excerpt, expected = block.splitlines()

    assert len(block.encode()) <= 700
    assert header == marker == "[EXECUTED RED load src/pkg/store.py:9]"
    assert owner == "Owner (src/pkg/store.py lines 9-9):"
    assert excerpt.startswith("        return registry['é")
    assert observed.startswith("Observed: NameError: malformed payload 🙂")
    assert expected == f"Expected: {exercised.removeprefix('Exercised: ')} runs without NameError."


def test_offers_sorted_capped_signatures_once_across_revisions(slot_offer: Mock, tmp_path: Path) -> None:
    journal = CaptureJournal(tmp_path / "events.jsonl")
    measurement = SimpleNamespace(journal=journal)
    state = xc.tail(measurement)
    state.revision = "old product digest"
    first = _failure(module="src/pkg/a.py", line=5, observed="name 'a' is not defined")
    second = _failure(module="src/pkg/a.py", line=15, observed="name 'b' is not defined")
    third = _failure(module="src/pkg/z.py")
    delayed = _failure(check="smoke", module="src/pkg/a.py")
    records = [delayed, second, third, first, {**first, "line": 6}]

    assert xc.deliver(measurement, records) == 3
    assert xc.tail(measurement) is state
    for call, failure in zip(slot_offer.call_args_list, [first, second, third], strict=True):
        block, marker, key, digest = xc.render(failure)
        assert not call.args
        assert call.kwargs == {
            "name": "xc_load", "block": block, "marker": marker, "priority": 2,
            "node_key": key, "node_hash": digest, "measurement": measurement,
        }
    assert [event["signature"] for event in journal.events] == [
        failure["signature"] for failure in [first, second, third]
    ]
    assert journal.events[-1] == {
        "kind": "xc_red_offered", "dispatch": False, "signature": third["signature"], "check": "load",
        "failure_kind": "NameError", "module": "src/pkg/z.py", "bytes": len(xc.render(third)[0].encode()),
    }

    state.revision = "new product digest"
    assert xc.deliver(measurement, records) == 1
    assert slot_offer.call_args.kwargs["name"] == "xc_smoke"
    assert slot_offer.call_args.kwargs["node_hash"] == delayed["signature"]
    assert xc.deliver(measurement, records) == 0
    assert slot_offer.call_count == len(journal.events) == 4
    assert xc.deliver(SimpleNamespace(), [first]) == 1


def test_delivery_delegates_budget_to_the_slot(slot_offer: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(kernel_mg_slot.BUDGET_ENV, "1")
    measurement = SimpleNamespace()

    assert xc.deliver(measurement, [_failure()]) == 1
    slot_offer.assert_called_once()
    assert len(slot_offer.call_args.kwargs["block"].encode()) > kernel_mg_slot.budget()


def test_bad_evidence_and_slot_errors_fail_open(slot_offer: Mock) -> None:
    measurement = SimpleNamespace(journal=Mock())
    measurement.journal.emit.side_effect = OSError("journal unavailable")
    fail = _failure(module="a.py")
    keep = _failure(module="z.py")
    incomplete = _failure(module="m.py")
    del incomplete["span"]
    slot_offer.side_effect = [RuntimeError("slot failed"), None]

    assert xc.deliver(object(), [keep]) == 0
    assert xc.deliver(measurement, [{}, incomplete, fail, keep]) == 1
    assert xc.deliver(measurement, [fail, keep]) == 0
    assert slot_offer.call_count == 2
    measurement.journal.emit.assert_called_once()


@pytest.mark.parametrize("module", [
    "conftest.py", "src/pkg/test_store.py", "src/pkg/store_test.py", "tests/helper.py",
    "tests/_witness/owner.py", "src/_witness/owner.py", "src/__tests__/helper.py",
    "../store.py", "/store.py",
])
def test_non_product_owners_never_reach_slot(module: str, slot_offer: Mock) -> None:
    measurement = SimpleNamespace(journal=Mock())

    assert xc.deliver(measurement, [_failure(module=module)]) == 0
    slot_offer.assert_not_called()
    measurement.journal.emit.assert_not_called()


@pytest.mark.parametrize("source", [
    "def exercise(obj, name):\n    return getattr(obj, name)\n",
    "def __getattr__(name):\n    return name\n",
    "try:\n    from add_on import api\nexcept ImportError:\n    api = None\n",
    "from unittest.mock import Mock\napi = Mock()\n",
    "class Adapter(unknown_base):\n    pass\n",
])
def test_ambiguous_sites_without_upstream_evidence_create_no_offer(
    tmp_path: Path, source: str, slot_offer: Mock,
) -> None:
    (tmp_path / "site.py").write_text(source, encoding="utf-8")
    measurement = SimpleNamespace(repo=tmp_path, journal=Mock())

    assert xc.deliver(measurement, []) == 0
    slot_offer.assert_not_called()
    measurement.journal.emit.assert_not_called()


def test_trigger_order_uses_only_a_full_visible_green() -> None:
    state = xc.Tail()
    state.on_product_write("store.py", turn=1)
    state.on_test_result(passed=True, covered_all_visible=False, turn=1)
    state.on_test_result(passed=False, covered_all_visible=True, turn=1)
    assert state.due(1, capture_changed=True) is None

    state.on_test_result(passed=True, covered_all_visible=True, turn=2)
    assert state.due(2, capture_changed=False) == "first_green"
    assert state.due(3, capture_changed=False) == "dead_tail"
    state.on_done(4)
    assert state.due(4, capture_changed=False) == "done"

    state.on_test_result(passed=True, covered_all_visible=True, turn=5)
    state.on_done(5)
    assert state.due(5, capture_changed=False) is None


def test_product_content_revision_rearms_each_trigger_only_once(tmp_path: Path) -> None:
    owner = tmp_path / "store.py"
    state = xc.Tail()
    for turn, source in [(1, b"item = 1\n"), (4, b"item = 2\n"), (7, b"item = 1\n")]:
        owner.write_bytes(source)
        state.revision = sha256(owner.read_bytes()).hexdigest()
        state.on_product_write(owner.name)
        state.on_test_result(passed=True, covered_all_visible=True, turn=turn)

        assert state.due(turn, capture_changed=True) == ("first_green" if turn < 7 else None)
        assert state.due(turn, capture_changed=False) is None
        assert state.due(turn + 1, capture_changed=False) == ("dead_tail" if turn < 7 else None)
        state.on_done(turn + 2)
        assert state.due(turn + 2, capture_changed=False) == ("done" if turn < 7 else None)


def test_test_only_edit_after_green_qualifies_even_with_a_changed_capture() -> None:
    state = xc.Tail()
    state.revision = "product digest"
    state.on_product_write("tests/test_store.py")
    assert state.due(1, capture_changed=True) is None
    state.on_test_result(passed=True, covered_all_visible=True, turn=2)
    assert state.due(2, capture_changed=False) == "first_green"
    assert state.due(3, capture_changed=False) is None

    state.on_product_write("tests/test_store.py")
    assert state.due(4, capture_changed=True) == "dead_tail"
    state.on_product_write("conftest.py")
    assert state.due(5, capture_changed=True) is None


def test_combined_product_and_test_edit_waits_for_a_stable_later_turn() -> None:
    state = xc.Tail()
    state.on_test_result(passed=True, covered_all_visible=True, turn=1)
    assert state.due(1, capture_changed=False) == "first_green"
    state.revision = "new product digest"
    state.on_product_write("store.py", turn=2)
    state.on_product_write("tests/test_store.py")
    assert state.due(2, capture_changed=True) is None
    assert state.due(3, capture_changed=True) is None
    assert state.due(4, capture_changed=False) == "dead_tail"


def test_pending_green_and_done_do_not_follow_a_new_product_revision() -> None:
    state = xc.Tail()
    state.revision = "old product digest"
    state.on_test_result(passed=True, covered_all_visible=True, turn=1)
    state.on_done(1)
    state.revision = "new product digest"
    state.on_product_write("store.py")
    assert state.due(2, capture_changed=True) is None
    state.revision = "old product digest"
    assert state.due(3, capture_changed=True) == "first_green"
    assert state.due(3, capture_changed=True) is None
    state.revision = "new product digest"
    state.on_test_result(passed=True, covered_all_visible=True, turn=4)
    assert state.due(4, capture_changed=False) == "first_green"


def test_run_checks_only_uses_a_green_observed_on_the_current_revision(tmp_path, monkeypatch):
    import kernel_xc_smoke

    module = tmp_path / "service.py"
    module.write_text("value = 0\n")
    journal = CaptureJournal(tmp_path / "events.jsonl")
    check = Mock(return_value=[])
    monkeypatch.setattr(kernel_xc_smoke, "check", check)
    run = xc.RunChecks(SimpleNamespace(journal=journal), tmp_path, {}, load=False, smoke=True)

    for turn, passed in [(1, True), (2, False), (3, True)]:
        module.write_text(f"value = {turn}\n")
        run.on_product_write(module.name, turn)
        run.on_test_result(passed=passed, covered_all_visible=True, turn=turn)
        run.offer_due(turn)

    assert check.call_count == 2
    assert [(event["kind"], event["trigger"], event["check"]) for event in journal.events] == [
        ("xc_check_ran", "first_green", "smoke"), ("xc_check_ran", "first_green", "smoke"),
    ]


@pytest.mark.parametrize(("problem", "reason"), [
    ("read_only", "smoke filesystem error"),
    ("scratch_file", "smoke filesystem error"),
    ("sandbox_error", "smoke execution failed"),
    ("timeout", "smoke timed out"),
])
def test_smoke_errors_are_journaled_without_offering_reds(tmp_path, monkeypatch, slot_offer, problem, reason):
    import kernel_execution_policy as policy
    import kernel_xc_smoke as smoke

    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv(smoke.SWITCH, "on")
    monkeypatch.setattr(policy, "capability_report", lambda: SimpleNamespace(path_contained=True, available=True))
    root = tmp_path / "workspace"
    root.mkdir()
    module = root / "service.py"
    module.write_text("value = 0\n")
    visible = root / "test_public.py"
    visible.write_text("def test_visible(): pass\n")
    journal = CaptureJournal(tmp_path / "events.jsonl")
    run = xc.RunChecks(SimpleNamespace(journal=journal), root, {"original_test_paths": [visible.name]},
                       load=False, smoke=True)
    module.write_text("def operation(): return missing\n")
    mode = stat.S_IMODE(root.stat().st_mode)

    try:
        if problem == "read_only":
            root.chmod(mode & ~0o222)
            if os.access(root, os.W_OK):
                pytest.skip("the test process can write to a read-only directory")
        elif problem == "scratch_file":
            (root / ".test-tmp").write_text("scratch path occupied\n")
        elif problem == "sandbox_error":
            monkeypatch.setattr(policy, "run_sandboxed", Mock(side_effect=policy.ExecutionPolicyError(str(root))))
        else:
            monkeypatch.setattr(policy, "run_sandboxed", Mock(return_value=SimpleNamespace(timed_out=True)))

        assert smoke.check(root, [module.name], [visible.name]) == [
            {"check": "smoke", "kind": "XC_ERROR", "reason": reason},
        ]
        run.on_test_result(passed=True, covered_all_visible=True, turn=1)
        run.offer_due(1)
    finally:
        root.chmod(mode)

    assert journal.events == [{"kind": "xc_check_error", "dispatch": False, "check": "smoke",
                               "trigger": "first_green", "reason": reason}]
    slot_offer.assert_not_called()


@pytest.mark.parametrize("problem", ["sandbox_error", "timeout", "unparsable"])
def test_incomplete_import_runner_is_journaled(tmp_path, monkeypatch, slot_offer, problem):
    import kernel_ship_tree_smoke as ship_tree
    import kernel_xc_load as load

    monkeypatch.setenv(load.SWITCH, "on")
    module = tmp_path / "service.py"
    module.write_text("value = 0\n")
    journal = CaptureJournal(tmp_path / "events.jsonl")
    touched = []
    runtime = SimpleNamespace(journal=journal, stateframe_ship_tree_smoke_mode="on", _ship_tree_touched=touched,
                              ship_tree_smoke=lambda: ship_tree.run_smoke(tmp_path, touched, roots=(tmp_path,)))
    if problem == "sandbox_error":
        execute = Mock(side_effect=PermissionError(str(tmp_path)))
    else:
        execute = Mock(return_value=SimpleNamespace(cleanup=SimpleNamespace(ok=True), exit_code=0,
                                                     timed_out=problem == "timeout", output=b"invalid receipt"))
    monkeypatch.setattr(ship_tree, "_execute_smoke", execute)
    run = xc.RunChecks(runtime, tmp_path, {}, load=True, smoke=False)
    module.write_text("def operation(): return missing\n")
    run.on_test_result(passed=True, covered_all_visible=True, turn=1)
    run.offer_due(1)

    execute.assert_called_once()
    assert journal.events == [{"kind": "xc_check_error", "dispatch": False, "check": "load",
                               "trigger": "first_green", "reason": "import runner did not complete"}]
    slot_offer.assert_not_called()


def test_done_boundary_checks_only_changed_python_and_pinned_visible_tests(tmp_path, monkeypatch, slot_offer):
    import kernel_xc_load
    import kernel_xc_smoke

    (tmp_path / "unchanged.py").write_text("value = 0\n")
    module = tmp_path / "service.py"
    module.write_text("value = 1\n")
    runtime = SimpleNamespace(
        journal=Mock(), stateframe_ship_tree_smoke_mode="on", _ship_tree_touched=[],
        ship_tree_smoke=Mock(),
    )
    load = Mock(side_effect=RuntimeError("advisory check unavailable"))
    smoke = Mock(return_value=[_failure("smoke", module.name, observed=f"({module})")])
    monkeypatch.setattr(kernel_xc_load, "check", load)
    monkeypatch.setattr(kernel_xc_smoke, "check", smoke)
    run = xc.RunChecks(runtime, tmp_path, {
        "original_test_hashes": {
            "tests/test_public.py": "original",
            "tests/_witness/test_witness.py": "blocked",
            "hidden_tests/test_private.py": "blocked",
        },
    }, load=True, smoke=True)

    module.write_text("value = 2\n")
    (tmp_path / "README.md").write_text("Some changes are outside the Python check.\n")
    run.on_product_write(module.name, turn=0)
    run.on_done(turn=0)
    run.offer_due(turn=1)

    load.assert_called_once_with(tmp_path, [module.name], ship_tree_smoke=runtime.ship_tree_smoke)
    smoke.assert_called_once_with(tmp_path, [module.name], ("tests/test_public.py",))
    assert runtime._ship_tree_touched == [module.name]
    assert slot_offer.call_args.kwargs["name"] == "xc_smoke"
    assert "Observed: NameError: (service.py)\n" in slot_offer.call_args.kwargs["block"]
    ran = [call.kwargs for call in runtime.journal.emit.call_args_list if call.args == ("xc_check_ran",)]
    assert [(event["trigger"], event["check"], event["failures"]) for event in ran] == [
        ("done", "smoke", 1),
    ]
    runtime.journal.emit.assert_any_call("xc_check_error", dispatch=False, check="load", trigger="done",
                                         reason="check execution failed")


def test_check_error_keeps_partial_evidence_and_stays_loud(tmp_path):
    journal = CaptureJournal(tmp_path / "events.jsonl")
    run = xc.RunChecks(SimpleNamespace(journal=journal), tmp_path, {}, load=False, smoke=False)
    finding = {"check": "load", "kind": "ImportError", "module": "pkg/a.py", "signature": "s1"}
    error = {"check": "load", "kind": "XC_ERROR", "reason": "load static pass failed"}

    assert run._run_check("first_green", "load", lambda: [finding, error]) == [finding]
    assert journal.events == [{"kind": "xc_check_error", "dispatch": False, "check": "load",
                               "trigger": "first_green", "reason": "load static pass failed"}]
