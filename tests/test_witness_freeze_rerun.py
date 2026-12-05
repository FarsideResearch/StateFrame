"""Frozen witness bytes and delivered-red repair receipts survive solver edits."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from kernel_blind_witness import author_witnesses
from kernel_first_green_disclosure import carry_witness_reds
from kernel_stateframe_resume import (
    capture_owner_restore,
    restore_owner_state,
    validate_owner_restore,
)
from kernel_witness_execution import (
    REGRESSED_LABEL,
    VisibleCheckResult,
    _tree_revision,
    current_verdicts,
    decoupled,
    execute_current,
    mark_delivered,
    pending_product_reds,
    register_atom_check,
)


class Journal:
    def __init__(self, path):
        self.path = path
        self.run_state = {}
        self.events = []

    def emit(self, kind, **fields):
        self.events.append((kind, fields))

    def by_kind(self, kind):
        return [fields for event, fields in self.events if event == kind]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_WITNESS_DECOUPLED", "on")
    # The shipped profile turns the coupled execution rail off.
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "off")
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "off")
    run_dir = tmp_path / "run"
    root = run_dir / "workspace"
    root.mkdir(parents=True)
    product = root / "product.py"
    product.write_text("def value():\n    return 0\n", encoding="utf-8")
    return root, product, Journal(run_dir / "events.jsonl")


def _source(ident, expected):
    return f"from product import value\n\ndef test_{ident}_behavior():\n    assert value() == {expected}\n"


def _register(root, state, ident="O1", expected=1):
    path = Path("tests/_witness") / f"test_W_{ident}.py"
    source = _source(ident, expected).encode()
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_bytes(source)
    state.setdefault("blind_witnesses", {})[ident] = {
        "path": path.as_posix(), "sha256": hashlib.sha256(source).hexdigest(), "status": "authored",
    }
    return root / path


@pytest.mark.host_sandbox
@pytest.mark.parametrize("mutation", ["edit", "delete"])
def test_authoring_freezes_before_the_first_execution(workspace, mutation):
    root, _, journal = workspace
    state = journal.run_state
    text = "The public `value` function returns one."
    obligations = [{"id": "O1", "status": "READY", "obligation": text, "check": text,
                    "source": {"clause": "behavior", "quote": text}}]
    paths = author_witnesses(
        obligations, spec_text=text, repo_root=root, call=lambda *_: _source("O1", 1),
        window=4096, cap=1024, journal=journal,
    )
    path = root / paths["O1"]
    record = state["witness_frozen"]["O1"]
    frozen = Path(record["frozen"])
    assert record == {"path": paths["O1"], "sha256": state["blind_witnesses"]["O1"]["sha256"],
                      "frozen": str(frozen)}
    assert frozen.parent == journal.path.parent / "witness_frozen"
    assert frozen.read_bytes() == path.read_bytes()

    untouched, = execute_current(root, state, journal)
    assert untouched.outcome == "product_red"
    if mutation == "edit":
        path.write_text("def test_O1_behavior():\n    assert True\n", encoding="utf-8")
    else:
        path.unlink()
        path.parent.rmdir()
    # Calibration must use the frozen test too when the edited source drops the named symbol.
    state["spec_obligations"] = {"obligations": obligations}
    rerun, = execute_current(root, state, journal)
    assert rerun.revision != untouched.revision
    assert (rerun.node_id, rerun.outcome, rerun.observation) == (
        untouched.node_id, untouched.outcome, untouched.observation,
    )
    assert pending_product_reds(state) == (rerun,)
    assert path.exists() is (mutation == "edit")


@pytest.mark.host_sandbox
def test_older_states_lazy_freeze_to_a_run_owned_temp_directory(workspace, tmp_path, monkeypatch):
    root, _, journal = workspace
    path = _register(root, journal.run_state)
    journal.run_dir = tmp_path / "missing-run"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    first, = execute_current(root, journal.run_state, journal)
    frozen = Path(journal.run_state["witness_frozen"]["O1"]["frozen"])
    assert frozen.is_absolute() and frozen.is_relative_to(scratch)
    assert frozen.parent.name == "witness_frozen"
    assert frozen.read_bytes() == path.read_bytes()
    path.unlink()
    rerun, = execute_current(root, journal.run_state, journal)
    assert rerun.observation == first.observation
    assert rerun.outcome == first.outcome == "product_red"


@pytest.mark.host_sandbox
def test_missing_frozen_file_invalidates_the_cached_verdict(workspace):
    root, _, journal = workspace
    state = journal.run_state
    path = _register(root, state)
    execute_current(root, state, journal)
    path.unlink()
    cached, = execute_current(root, state, journal)
    assert cached.outcome == "product_red"
    Path(state["witness_frozen"]["O1"]["frozen"]).unlink()
    failed, = execute_current(root, state, journal)
    assert failed.revision == cached.revision
    assert (failed.outcome, failed.observation) == ("setup_error", "frozen witness unavailable")


@pytest.mark.host_sandbox
@pytest.mark.parametrize("visible_passed", [True, False, None])
def test_verifies_delivered_repairs_with_one_visible_check(workspace, visible_passed, caplog):
    root, product, journal = workspace
    state = journal.run_state
    _register(root, state, "O1")
    _register(root, state, "O2")
    reds = execute_current(root, state, journal)
    mark_delivered(state, reds, "request-1")
    delivered_at = dict(state["witness_execution"]["delivered_at"])
    mark_delivered(state, reds, "request-2")
    assert state["witness_execution"]["delivered_at"] == delivered_at
    assert set(state["witness_execution"]["delivered"].values()) == {"request-1"}

    # Carry the original deliveries across a newer revision where both witnesses still fail.
    product.write_text("def value():\n    return -1\n", encoding="utf-8")
    execute_current(root, state, journal)
    assert not journal.by_kind("witness_repair_verified")
    product.write_text("def value():\n    return 1\n", encoding="utf-8")
    visible = Mock(return_value=visible_passed, side_effect=RuntimeError if visible_passed is None else None)
    passes = execute_current(root, state, journal, visible_check=visible)
    assert execute_current(root, state, journal, visible_check=visible) == passes
    visible.assert_called_once_with()
    assert all(row.outcome == "pass" for row in passes)
    events = journal.by_kind("witness_repair_verified")
    assert len(events) == len(reds)
    for event, red, passed in zip(events, reds, passes, strict=True):
        assert event["obligation_id"] == red.obligation_id == passed.obligation_id
        assert event["node_id"] == red.node_id == passed.node_id
        assert event["red_receipt"] == red.receipt_id
        assert event["pass_receipt"] == passed.receipt_id
        assert event["delivered_at"] == delivered_at[red.receipt_id]
        assert event["wall_s"] == event["verified_at"] - event["delivered_at"] > 0
        assert event["visible_passed"] is visible_passed

    if visible_passed is False:
        assert journal.by_kind("witness_repair_broke_visible") == events
        assert not pending_product_reds(state)
        _register(root, state, "O3", expected=0)
        execute_current(root, state, journal, visible_check=visible)
        runtime = SimpleNamespace(_blind_witness_state=state, journal=journal)
        (red, carried), = carry_witness_reds(runtime, [], call_purpose="ORDINARY")
        assert red.obligation_id == "O3"
        assert carried.startswith(f"[{REGRESSED_LABEL}]")
    else:
        assert not journal.by_kind("witness_repair_broke_visible")
    if visible_passed is None:
        assert "visible check failed to run (RuntimeError)" in caplog.text


@pytest.mark.host_sandbox
@pytest.mark.parametrize("source_state", ["frozen", "recoverable", "unavailable"])
def test_checkpoint_round_trip_recovers_only_the_authored_digest(workspace, source_state):
    root, product, journal = workspace
    state = journal.run_state
    path = _register(root, state)
    red, = execute_current(root, state, journal)
    mark_delivered(state, (red,), "request-1")
    manifest = capture_owner_restore(SimpleNamespace(_blind_witness_state=state))
    restored = SimpleNamespace()
    restore_owner_state(restored, validate_owner_restore(json.loads(json.dumps(manifest))))
    resumed = restored._blind_witness_state
    assert resumed == state and resumed is not state

    frozen = Path(resumed["witness_frozen"]["O1"]["frozen"])
    if source_state != "frozen":
        frozen.unlink()
    if source_state != "recoverable":
        path.write_text(_source("O1", 0), encoding="utf-8")

    product.write_text("def value():\n    return 1\n", encoding="utf-8")
    passed, = execute_current(root, resumed, journal)
    if source_state == "unavailable":
        assert (passed.outcome, passed.observation) == ("setup_error", "frozen witness unavailable")
        assert not frozen.exists()
        assert not journal.by_kind("witness_repair_verified")
    else:
        assert passed.outcome == "pass"
        assert frozen.read_bytes() == _source("O1", 1).encode()
        repair, = journal.by_kind("witness_repair_verified")
        assert repair["red_receipt"] == red.receipt_id
        assert repair["delivered_at"] == state["witness_execution"]["delivered_at"][red.receipt_id]
        assert repair["visible_passed"] is None


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("switch", "witnesses", "obligations"), [
    (None, "on", "off"), ("off", "on", "off"), ("other", "on", "off"),
    ("on", "off", "off"), ("on", "on", "on"),
])
def test_inactive_switch_keeps_legacy_execution(workspace, monkeypatch, switch, witnesses, obligations):
    root, _, journal = workspace
    if switch is None:
        monkeypatch.delenv("STATEFRAME_WITNESS_DECOUPLED")
    else:
        monkeypatch.setenv("STATEFRAME_WITNESS_DECOUPLED", switch)
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", witnesses)
    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", obligations)
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "on")
    assert decoupled() is (switch == "on")
    state = journal.run_state
    path = _register(root, state)
    red, = execute_current(root, state, journal)
    mark_delivered(state, (red,), "request-1")
    path.unlink()
    verdict, = execute_current(root, state, journal)
    assert verdict.outcome == "setup_error"
    assert verdict.observation == "WorkspaceError: witness is unavailable or its authored digest changed"
    assert "witness_frozen" not in state
    assert "delivered_at" not in state["witness_execution"]


@pytest.mark.host_sandbox
def test_a_red_from_an_older_tree_is_held_until_it_reruns(workspace):
    root, product, journal = workspace
    state = journal.run_state
    _register(root, state, "O1")
    execute_current(root, state, journal)
    runtime = SimpleNamespace(_blind_witness_state=state, journal=journal)

    # The model edits the product after the last execution; the red still names the old tree.
    product.write_text("def value():\n    return -1\n", encoding="utf-8")
    assert carry_witness_reds(runtime, [], call_purpose="ORDINARY") == ()

    execute_current(root, state, journal)
    (red, carried), = carry_witness_reds(runtime, [], call_purpose="ORDINARY")
    assert red.revision == state["witness_execution"]["revision"]
    assert "revision=" not in carried


@pytest.mark.host_sandbox
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("routing", [False, True])
def test_visible_regression_uses_witness_delivery_and_clears_on_pass(workspace, monkeypatch, enabled, routing):
    monkeypatch.setenv("STATEFRAME_VISIBLE_NO_BREAK", "on" if enabled else "off")
    monkeypatch.setenv("STATEFRAME_TESTMAKER", "off")
    monkeypatch.setenv("STATEFRAME_DECOMP_ATOMS", "on" if routing else "off")
    root, product, journal = workspace
    state = journal.run_state
    node = "tests/test_public.py::test_behavior[original id]"
    already_red = "tests/test_public.py::test_preexisting"
    state["visible_baseline"] = [node]
    path = _register(root, state)
    if routing:
        register_atom_check(state, atom="check", node=f"{path.relative_to(root)}::test_O1_behavior",
                            source_digest=hashlib.sha256(path.read_bytes()).hexdigest(),
                            public_basis="public requirement", assertion_line=4)
    witness, = execute_current(root, state, journal)
    mark_delivered(state, (witness,), "request-1")
    product.write_text("def value():\n    return 1\n")
    visible = Mock(return_value=VisibleCheckResult(False, {node: "failed", already_red: "failed"}))
    rows = execute_current(root, state, journal, visible_check=visible)
    assert execute_current(root, state, journal, visible_check=visible) == rows
    visible.assert_called_once_with()
    if not enabled:
        assert not pending_product_reds(state)
        assert not any("source" in row for row in journal.by_kind("witness_executed"))
        assert not {"visible_passes", "visible_reds"} & state["witness_execution"].keys()
        assert journal.by_kind("witness_repair_broke_visible")[0]["visible_passed"] is False
        return

    red, = pending_product_reds(state)
    assert (red.obligation_id, red.node_id, red.source) == ("visible", node, "visible_regression")
    assert red.revision == state["witness_execution"]["revision"]
    assert red in rows
    runtime = SimpleNamespace(_blind_witness_state=state, journal=journal)
    (carried_red, text), = carry_witness_reds(runtime, [], call_purpose="ORDINARY")
    assert carried_red == red
    assert text.startswith(
        "Executed check: these visible tests PASSED before your last edits and FAIL now (regression):\n"
        f"{node}\n"
    )
    assert "revision=" not in text
    mark_delivered(state, (red,), "request-2")
    assert not pending_product_reds(state)
    assert red.receipt_id in state["witness_execution"]["delivered_at"]
    assert "source_digest" not in state["witness_execution"]["pending_repairs"][red.receipt_id]

    # Recover through the same public rerun after a checkpoint, retaining the original red identity.
    manifest = capture_owner_restore(runtime)
    restore_owner_state(runtime, validate_owner_restore(json.loads(json.dumps(manifest))))
    restored = runtime._blind_witness_state
    product.write_text("def value():\n    return 1\n\n# next repair\n")
    execute_current(root, restored, journal, visible_check=visible)
    assert not pending_product_reds(restored)
    assert len(journal.by_kind("witness_regressed")) == 1
    assert visible.call_count == 2

    product.write_text("def value():\n    return 1\n\n# final repair\n")
    visible.return_value = VisibleCheckResult(False, {node: "passed", already_red: "failed"})
    execute_current(root, restored, journal, visible_check=visible)
    assert visible.call_count == 3
    recovered, = (row for row in current_verdicts(restored) if row.obligation_id == "visible")
    assert (recovered.outcome, recovered.node_id, recovered.revision) == (
        "pass", node, restored["witness_execution"]["revision"])
    assert not restored["witness_execution"]["visible_reds"]
    assert not pending_product_reds(restored)
    _, verified = journal.by_kind("witness_repair_verified")
    assert verified["red_receipt"] == red.receipt_id
    assert verified["pass_receipt"] == recovered.receipt_id


@pytest.mark.host_sandbox
@pytest.mark.parametrize("routing", [False, True])
def test_native_public_check_reports_all_exact_nodes_from_one_session(workspace, monkeypatch, routing):
    from kernel_pilot import ACTIVE_RUNTIME

    from stateframe.engine.probes import react_repair

    monkeypatch.setenv("STATEFRAME_TESTMAKER", "on")
    monkeypatch.setenv("STATEFRAME_DECOMP_ATOMS", "on" if routing else "off")
    monkeypatch.setattr(react_repair, "_effect_boundary_enabled", lambda: False)
    root, product, journal = workspace
    path = "test_public.py"
    (root / path).write_text(
        "import pytest\nfrom product import value\n\n"
        "@pytest.mark.parametrize('item', ['first', 'second'])\n"
        "def test_public(item):\n    assert value() == 0\n\n"
        "def test_outside_scope():\n    pass\n",
        encoding="utf-8",
    )
    if not routing:
        journal.run_state["starter_product_revision"] = "starter"
    node = f"{path}::test_public"
    observed = []
    runtime = SimpleNamespace(
        owner=SimpleNamespace(f2p_ids=[node]), journal=journal,
        _blind_witness_state=None if routing else journal.run_state,
        required_public_selectors=lambda: [path],
        binding=lambda: {"product_revision": product.read_text(), "test_harness_revision": "original"},
        test_observation=lambda *args, **kwargs: observed.append(args),
    )
    row = {"rel": "product.py", "python": sys.executable}
    token = ACTIVE_RUNTIME.set(runtime)
    try:
        # The ordinary check collects the baseline without starting another pytest session.
        react_repair.run_tests(root, "", path, row=row)
        state = runtime._blind_witness_state
        nodes = state["visible_no_break"]["nodes"]
        assert nodes == [f"{node}[first]", f"{node}[second]"]
        assert len(observed) == 1
        product.write_text("def value():\n    return 1\n")
        _, revision = react_repair._visible_no_break_revision(runtime, root, row)
        receipt = react_repair._check_visible_nodes(root, "", row, nodes, revision)
    finally:
        ACTIVE_RUNTIME.reset(token)
    assert receipt.passed is False
    assert receipt.outcomes == {f"{node}[first]": "failed", f"{node}[second]": "failed"}
    assert receipt.failures == dict.fromkeys(receipt.outcomes, ("assert 1 == 0", f"{path}:6"))
    assert len(observed) == 1


def test_witness_delivery_supports_producer_without_decoupled_budget(monkeypatch):
    from fixtures import witness_execution_fake as producer

    assert not hasattr(producer, "decoupled")
    monkeypatch.setitem(sys.modules, "kernel_witness_execution", producer)
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "on")
    red = producer.WitnessVerdict(
        "O1", "tests/test_public.py::test_behavior", "revision", "product_red", "assertion failed", "receipt",
    )
    runtime = SimpleNamespace(_test_witness_verdicts=(red,))
    messages = []
    (carried, block), = carry_witness_reds(runtime, messages, call_purpose="ORDINARY")
    assert carried == red
    assert block == (
        "[generated check, failing] obligation=O1 node=tests/test_public.py::test_behavior\n"
        "This check fails on the current tree: assertion failed"
    )
    assert messages == [{"role": "user", "content": block}]


@pytest.mark.host_sandbox
def test_decoupled_delivery_budget_counts_grouped_regressions_as_one_block(workspace, monkeypatch):
    monkeypatch.setenv("STATEFRAME_VISIBLE_NO_BREAK", "on")
    root, product, journal = workspace
    state = journal.run_state
    nodes = ["tests/test_public.py::test_behavior", "tests/test_public.py::test_compatibility"]
    state["visible_no_break"] = {
        "nodes": nodes, "revision": _tree_revision(root), "product_revision": "starter",
    }
    for index in range(5):
        _register(root, state, f"O{index + 1}")
    product.write_text("def value():\n    return -1\n", encoding="utf-8")
    execute_current(
        root, state, journal, visible_recheck=("edited", _tree_revision(root)),
        visible_check=lambda: VisibleCheckResult(False, dict.fromkeys(nodes, "failed")),
    )
    runtime = SimpleNamespace(_blind_witness_state=state, journal=journal)
    pending = pending_product_reds(state)
    assert len(pending) == 7

    messages = []
    first = carry_witness_reds(runtime, messages, call_purpose="ORDINARY")
    assert len(first) == 4
    blocks = list(dict.fromkeys(text for _, text in first))
    assert len(blocks) == 3
    # Reds deferred by the request budget stay pending. Held notes describe TESTMAKER admission.
    assert messages == [{"role": "user", "content": "\n\n".join(blocks)}]
    assert len(messages[0]["content"].encode("utf-8")) <= 2400
    visible = first[:2]
    assert [red.node_id for red, _ in visible if red.source == "visible_regression"] == nodes
    assert all(text == blocks[0] for _, text in visible)
    assert blocks[0] == (
        "Executed check: these visible tests PASSED before your last edits and FAIL now (regression):\n"
        + "\n".join(nodes) + "\n\n"
        "________ test_behavior ________\n"
        "E   Previously passing public pytest node failed\n"
        "(+1 more tests with this failure)"
    )
    assert [red.obligation_id for red, _ in first[2:]] == ["O1", "O2"]
    assert blocks[1:] == [
        f"[generated check, failing] obligation={red.obligation_id} node={red.node_id}\n"
        f"This check fails on the current tree: {red.observation}"
        for red, _ in first[2:]
    ]
    mark_delivered(state, [red for red, _ in first], "request-1")
    assert state["witness_execution"]["delivered"] == {red.receipt_id: "request-1" for red, _ in first}
    second_messages = []
    second = carry_witness_reds(runtime, second_messages, call_purpose="ORDINARY")
    assert len(second) == 3
    assert [red.obligation_id for red, _ in second] == ["O3", "O4", "O5"]
    assert {red.receipt_id for red, _ in second} == {red.receipt_id for red in pending} - {
        red.receipt_id for red, _ in first
    }
    assert second_messages == [{"role": "user", "content": "\n\n".join(text for _, text in second)}]
