"""Prioritize new regressions without losing evidence from other delivery channels."""

import hashlib
from dataclasses import asdict
from types import SimpleNamespace

import kernel_check_validator as validator
import kernel_focused_red as focus
import kernel_visible_regression as visible
import kernel_witness_execution as execution
import pytest
from test_focused_red_delivery import _consistent, _request


def _runtime(tmp_path, monkeypatch, *ids, unvalidated=None):
    for switch in ("SPEC_WITNESSES", "WITNESS_DECOUPLED", "TESTMAKER", "DECOMP_ATOMS",
                   "VISIBLE_NO_BREAK", "CHECK_VALIDATOR", "FOCUSED_RED"):
        monkeypatch.setenv("STATEFRAME_" + switch, "on")
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "off")
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT", "low")
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_MAX_CALLS", "3")
    monkeypatch.delenv("STATEFRAME_REASONING_PROFILE", raising=False)
    monkeypatch.delenv("STATEFRAME_REASONING_MODE", raising=False)
    monkeypatch.setattr(execution, "_EXECUTED_ROOTS", {})
    state = {"sources": {}, "decomp_atoms": True, "delivered": {}, "regressed": {}, "passed": {}}
    rail = {"witness_execution": state, "witness_frozen": {}}
    journal = SimpleNamespace(emit=lambda *args, **kwargs: None)
    reviewer = validator.build("Each function returns one.", send=_consistent, emit=journal.emit,
                               state=rail, model="scripted")
    for ident in ids:
        code = f"def test_{ident}():\n    assert get_{ident}() == 1\n"
        path = tmp_path / f"test_W_{ident}.py"
        path.write_bytes(code.encode())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rail["witness_frozen"][ident] = {"frozen": str(path), "sha256": digest}
        state["sources"][ident] = {"path": f"tests/_witness/{path.name}", "sha256": digest}
        if ident != unvalidated:
            assert reviewer.review(ident, code).outcome == "consistent"
    return SimpleNamespace(_blind_witness_state=rail, journal=journal, owner=SimpleNamespace(root=tmp_path))


def _observe(runtime, revision, *, passing=(), unfit=None):
    state = runtime._blind_witness_state["witness_execution"]
    state.update(revision=revision, receipts=[], witness_lines={})
    for ident, source in state["sources"].items():
        node = source["path"] + "::test_" + ident
        if ident in passing:
            verdict = execution._verdict(ident, node, revision, "pass", "passed")
            state["passed"][node] = verdict.receipt_id
        else:
            verdict = execution._verdict(ident, node, revision, "product_red", "AssertionError: assert 3 == 1")
            if node in state["passed"]:
                state["regressed"][verdict.receipt_id] = state["passed"][node]
            if ident != unfit:
                state["witness_lines"][verdict.receipt_id] = 2
        state["receipts"].append(asdict(verdict))


@pytest.mark.parametrize("skip", [None, "unfit", "unvalidated"])
def test_first_renderable_validated_regression_preempts_an_ordinary_failure(tmp_path, monkeypatch, skip):
    runtime = _runtime(tmp_path, monkeypatch, "O1", "O2", "O3", unvalidated="O2" if skip == "unvalidated" else None)
    _observe(runtime, "first", passing=("O2", "O3"))
    assert "def test_O1()" in _request(runtime, "initial")
    _observe(runtime, "second", unfit="O2" if skip == "unfit" else None)
    expected = "O3" if skip else "O2"
    assert expected in focus.deferral_notice(runtime)
    text = _request(runtime, "after-edit")
    assert text.count(focus.SOURCE_HEADER) == 1 and f"def test_{expected}()" in text
    assert focus.focused_id(runtime) == expected


def test_regressed_focus_stays_when_an_earlier_check_also_regresses(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, monkeypatch, "O1", "O2")
    _observe(runtime, "first", passing=("O1", "O2"))
    _observe(runtime, "second", passing=("O1",))
    assert "def test_O2()" in _request(runtime, "initial")
    _observe(runtime, "third")
    for request in ("after-edit", "retry"):
        assert "def test_O2()" in _request(runtime, request)
        assert focus.focused_id(runtime) == "O2"


@pytest.mark.parametrize("skip", ["unfit", "unvalidated"])
def test_ineligible_regression_still_has_ordinary_evidence(tmp_path, monkeypatch, skip):
    runtime = _runtime(tmp_path, monkeypatch, "O2", unvalidated="O2" if skip == "unvalidated" else None)
    _observe(runtime, "first", passing=("O2",))
    _observe(runtime, "second", unfit="O2" if skip == "unfit" else None)
    text = _request(runtime, "after-edit")
    assert "O2" in text and "assert 3 == 1" in text
    assert focus.SOURCE_HEADER not in text and not focus.focused_id(runtime)


def test_unfit_regression_is_named_beside_the_existing_focus(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, monkeypatch, "O1", "O2")
    _observe(runtime, "first", passing=("O2",))
    assert "def test_O1()" in _request(runtime, "initial")
    _observe(runtime, "second", unfit="O2")
    text = _request(runtime, "after-edit")
    assert text.count(focus.SOURCE_HEADER) == 1 and "def test_O1()" in text
    assert "O2" in text and "def test_O2()" not in text


def _atom(runtime, ident, number):
    rail = runtime._blind_witness_state
    state = rail["witness_execution"]
    node = f"tests/_witness/test_W_O{number}.py::test_{ident}"
    digest = hashlib.sha256(ident.encode()).hexdigest()
    execution.register_atom_check(rail, atom=ident, node=node, source_digest=digest,
                                  public_basis="Returns one.", assertion_line=2)
    state["sources"][ident] = execution.atom_checks(rail)[ident]
    state.setdefault("frozen_available", {})[ident] = True
    verdict = execution._verdict(ident, node, state["revision"], "product_red",
                                 f"AssertionError: assert {number} == 1")
    state["receipts"].append(asdict(verdict))
    return verdict


@pytest.mark.parametrize("reshow", [False, True])
@pytest.mark.parametrize("switch", ["off", "on"])
def test_focus_preserves_public_and_live_atom_blocks_and_both_testmaker_notes(tmp_path, monkeypatch, switch, reshow):
    runtime = _runtime(tmp_path, monkeypatch, "O1")
    monkeypatch.setenv("STATEFRAME_FOCUSED_RED", switch)
    rail = runtime._blind_witness_state
    revision = execution._tree_revision(tmp_path)
    _observe(runtime, revision)
    live = _atom(runtime, "active", 2)
    waiting = _atom(runtime, "returned", 3)
    proof = {"node_id": waiting.node_id, "source_digest": execution.atom_checks(rail)["returned"]["sha256"],
             "revision": "earlier"}
    held = {"records": [{"atom_id": "queued", "validity": {"kept": True}}],
            "reds": {"queued": {"node": "test_queued", "failure": "AssertionError: assert 4 == 1"}}}
    rail["testmaker_admission"] = {
        "atom_clauses": {"active": "2", "returned": "3"}, "live": {"2": {}}, "retired": {},
        "held": [held], "deferred": [], "released": {"3": {"passes": {"returned": proof}}},
    }
    public = execution._visible_verdict("tests/test_values.py::test_public", revision, "product_red",
                                       ("AssertionError: assert 5 == 1", "tests/test_values.py:12"))
    state = rail["witness_execution"]
    state["receipts"].append(asdict(public))
    assert waiting in execution.open_product_reds(runtime) and waiting not in execution.scheduled_product_reds(runtime)
    if reshow:
        execution.queue_red_reshow(runtime)
    text = _request(runtime, "solver")
    assert text.count(focus.SOURCE_HEADER) == int(switch == "on")
    assert ("def test_O1()" in text) == (switch == "on")
    expected = (
        visible.render((public,)),
        (f"[{execution.RED_LABEL}] obligation=active node={live.node_id}\n"
         f"This check fails on the current tree: {live.observation}"),
        f"- held: {waiting.node_id}: {waiting.observation}",
        "- held: test_queued: AssertionError: assert 4 == 1",
    )
    assert [block for block in expected if block not in text] == []
    assert state["delivered"][public.receipt_id] == state["delivered"][live.receipt_id] == "solver"
    assert waiting.receipt_id not in state["delivered"]
    assert not execution.red_reshow_pending(runtime)
