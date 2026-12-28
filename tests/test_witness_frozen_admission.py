"""A frozen preflight diagnostic and an ordinary file start have different costs."""

from __future__ import annotations

import os
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import kernel_blind_witness as witness
import kernel_witness_bounds as bounds
import kernel_witness_execution as execution
import pytest
from kernel_spec_obligations import applicable

from stateframe import runner


def _source(ident, value):
    return f"from rules import label\n\ndef test_{ident}_behavior():\n    assert label({value!r}) == {value.strip()!r}\n"


@pytest.fixture
def rail(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    options = runner.RunOptions(root, "Verify the label specification", None, profile="hosted")
    hosted = runner._provider_environment(options)
    for key in (
        "STATEFRAME_SPEC_WITNESSES", "STATEFRAME_WITNESS_EXECUTION",
        "STATEFRAME_WITNESS_DECOUPLED", "STATEFRAME_DECOMP_ATOMS", "STATEFRAME_TESTMAKER",
        "STATEFRAME_VISIBLE_NO_BREAK", bounds.MAX_RUNS_ENV, bounds.REVISION_BUDGET_ENV,
    ):
        monkeypatch.setenv(key, hosted[key])
    product = root / "rules.py"
    product.write_text("def label(value):\n    return value.strip()\n", encoding="utf-8")
    state = {}
    events = []

    def emit(kind, **fields):
        events.append((kind, fields))

    journal = SimpleNamespace(run_dir=tmp_path, run_state=state, emit=emit)
    return SimpleNamespace(root=root, product=product, state=state, journal=journal, events=events)


def _add(rail, ident, *, available=True):
    path = rail.root / "tests" / "_witness" / f"test_W_{ident}.py"
    source = _source(ident, " a ").encode()
    if available:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source)
    record = {"path": path.relative_to(rail.root).as_posix(), "sha256": sha256(source).hexdigest(),
              "status": "authored"}
    rail.state.setdefault("blind_witnesses", {})[ident] = record
    return record


def _refresh(rail):
    return execution.execute_current(rail.root, rail.state, rail.journal)


def _plan(rail):
    return [fields for kind, fields in rail.events if kind == bounds.EVENT][-1]


@pytest.fixture
def observed(monkeypatch):
    calls = []
    reds = set()

    def selector(_root, node, ident, _revision, _journal, _timeout, *, frozen, **_options):
        assert frozen is not None
        calls.append(ident)
        if ident in reds:
            return (node,), "product_red", "AssertionError: wrong label"
        return (node,), "pass", "passed"

    monkeypatch.setattr(execution, "_execute_selector", selector)
    return SimpleNamespace(calls=calls, reds=reds)


@pytest.mark.parametrize(("cap", "total"), [(12, 13), (12, 14), (13, 15)])
def test_missing_seal_does_not_reduce_file_starts(rail, observed, monkeypatch, cap, total):
    if cap != 12:
        monkeypatch.setenv(bounds.MAX_RUNS_ENV, str(cap))
    ids = [f"O{index}" for index in range(1, total + 1)]
    for ident in ids:
        _add(rail, ident, available=ident != "O6")
    available = [ident for ident in ids if ident != "O6"]
    observed.reds.add(available[cap - 1])

    rows = _refresh(rail)
    assert observed.calls == _plan(rail)["ran"] == available[:cap]
    assert _plan(rail)["max_runs"] == cap
    assert _plan(rail)["skipped"] == dict.fromkeys(available[cap:], "run_cap")
    assert [row.obligation_id for row in rows] == ids[:cap + 1]
    diagnostic, = (row for row in rows if row.obligation_id == "O6")
    assert (diagnostic.outcome, diagnostic.observation) == ("setup_error", "frozen witness unavailable")
    red, = execution.pending_product_reds(rail.state)
    assert red.obligation_id == available[cap - 1]
    assert red in rows


def test_started_workspace_failure_keeps_spent_cap(rail, monkeypatch):
    monkeypatch.setenv(bounds.MAX_RUNS_ENV, "1")
    _add(rail, "O1")
    _add(rail, "O2", available=False)
    _add(rail, "O3")
    copies = []

    def fail_copy(_root, _workspace, *, journal, obligation_id, relative):
        copies.append((obligation_id, relative))
        return "copy unavailable"

    monkeypatch.setattr(witness, "_copy_witness_workspace", fail_copy)
    row, = _refresh(rail)
    assert copies == [("O1", "tests/_witness/test_W_O1.py")]
    assert _plan(rail)["ran"] == ["O1"]
    assert _plan(rail)["skipped"] == {"O2": "run_cap", "O3": "run_cap"}
    assert (row.obligation_id, row.outcome, row.observation) == (
        "O1", "setup_error", "WorkspaceError: copy unavailable",
    )


@pytest.mark.parametrize("first_available", [False, True], ids=["after-diagnostic", "after-start"])
def test_elapsed_cutoff_still_controls_admission(rail, observed, monkeypatch, first_available):
    _add(rail, "O1", available=first_available)
    _add(rail, "O2", available=not first_available)
    _add(rail, "O3")
    now = 0.0
    original_plan = execution._revision_plan
    original_file = execution._execute_file

    def plan_at_zero(*args):
        plan = original_plan(*args)
        plan.clock = lambda: now
        plan.started = 0.0
        return plan

    def execute_at_deadline(*args, **kwargs):
        nonlocal now
        rows = original_file(*args, **kwargs)
        now = 90.0
        return rows

    monkeypatch.setattr(execution, "_revision_plan", plan_at_zero)
    monkeypatch.setattr(execution, "_execute_file", execute_at_deadline)
    row, = _refresh(rail)
    assert (row.obligation_id, row.outcome) == ("O1", "pass" if first_available else "setup_error")
    assert observed.calls == _plan(rail)["ran"] == (["O1"] if first_available else [])
    assert _plan(rail)["skipped"] == {"O2": "time_budget", "O3": "time_budget"}


def test_diagnostic_preserves_fairness_and_deferred_red_stays_stale(rail, observed, monkeypatch):
    monkeypatch.setenv(bounds.MAX_RUNS_ENV, "1")
    _add(rail, "O1", available=False)
    _add(rail, "O2")
    _add(rail, "O3")
    observed.reds.add("O2")
    first = _refresh(rail)
    old_red, = execution.pending_product_reds(rail.state)
    assert old_red.obligation_id == "O2" and old_red in first
    assert _plan(rail)["ran"] == ["O2"]
    assert _plan(rail)["skipped"] == {"O3": "run_cap"}

    _add(rail, "O1")
    rail.product.write_text("def label(value):\n    return value\n", encoding="utf-8")
    current, = _refresh(rail)
    assert observed.calls == ["O2", "O3"]
    assert _plan(rail)["skipped"] == {"O1": "run_cap", "O2": "run_cap"}
    assert current.obligation_id == "O3" and current.revision != old_red.revision
    assert execution.current_verdicts(rail.state) == (current,)
    assert execution.pending_product_reds(rail.state) == ()
    stored, = (row for row in rail.state["witness_execution"]["receipts"] if row["obligation_id"] == "O2")
    assert stored["receipt_id"] == old_red.receipt_id
    assert stored["revision"] == old_red.revision


def test_bound_node_keeps_its_own_start_path(rail, observed, monkeypatch):
    monkeypatch.setenv(bounds.MAX_RUNS_ENV, "1")
    _add(rail, "O1", available=False)
    _add(rail, "O2")
    registered = _add(rail, "O3")
    node = f"{registered['path']}::test_O3_behavior"
    execution.register_atom_check(rail.state, atom="bound", node=node, source_digest=registered["sha256"],
                                  public_basis="Trim surrounding whitespace.", assertion_line=4)

    rows = _refresh(rail)
    assert observed.calls == ["O2", "bound"]
    assert _plan(rail)["ran"] == ["O2"] and _plan(rail)["skipped"] == {}
    assert [(row.obligation_id, row.outcome) for row in rows] == [
        ("O1", "setup_error"), ("O2", "pass"), ("bound", "pass"),
    ]


@pytest.mark.parametrize("bounded", [False, True], ids=["unbounded-frozen", "bounded-nonfrozen"])
def test_other_execution_modes_keep_their_setup_policy(rail, monkeypatch, bounded):
    _add(rail, "O1", available=False)
    _add(rail, "O2")
    starts = []

    def selector(_root, node, ident, _revision, _journal, _timeout, **_options):
        starts.append(ident)
        return (node,), "pass", "passed"

    monkeypatch.setattr(execution, "_execute_selector", selector)
    if bounded:
        monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "on")
        monkeypatch.setenv("STATEFRAME_WITNESS_DECOUPLED", "off")
        monkeypatch.setenv("STATEFRAME_DECOMP_ATOMS", "off")
        monkeypatch.setenv(bounds.MAX_RUNS_ENV, "1")
        row, = _refresh(rail)
        assert row.observation == "WorkspaceError: witness is unavailable or its authored digest changed"
        assert _plan(rail)["ran"] == ["O1"] and _plan(rail)["skipped"] == {"O2": "run_cap"}
        assert starts == []
    else:
        monkeypatch.setenv(bounds.MAX_RUNS_ENV, "0")
        monkeypatch.setenv(bounds.REVISION_BUDGET_ENV, "0")
        diagnostic, passed = _refresh(rail)
        assert diagnostic.observation == "frozen witness unavailable"
        assert (passed.obligation_id, passed.outcome) == ("O2", "pass")
        assert starts == ["O2"]
        assert not any(kind == bounds.EVENT for kind, _ in rail.events)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("access", ["readable", "missing", "unreadable"])
def test_hosted_authoring_and_seal_access(rail, tmp_path, monkeypatch, access):
    """The registry and seals come from an ordinary wave. Only the author reply is scripted."""
    assert witness.enabled() and execution.decoupled() and execution.decomp_atoms_enabled()
    assert execution.mode() == "on" and execution.visible_no_break_enabled()
    assert bounds.bounds() == (12, 90.0)
    if access != "readable":
        # A single start exposes the contested charge with two real authored files.
        monkeypatch.setenv(bounds.MAX_RUNS_ENV, "1")
    assert bounds.bounds() == (12 if access == "readable" else 1, 90.0)
    requirements = (
        "`label` must remove leading whitespace.",
        "`label` must remove trailing whitespace.",
    )
    spec = "\n".join(f"{index}. {text}" for index, text in enumerate(requirements, 1))
    public_test = rail.root / "tests" / "test_rules.py"
    public_test.parent.mkdir()
    public_test.write_text("from rules import label\n\ndef test_plain():\n    assert label('a') == 'a'\n",
                           encoding="utf-8")
    assert applicable(spec, product_paths=("rules.py",), check_paths=("tests/test_rules.py",), runner_kind="pytest")
    obligations = [
        {"id": f"O{index}", "status": "READY", "obligation": text, "check": text,
         "source": {"clause": str(index), "quote": text}}
        for index, text in enumerate(requirements, 1)
    ]
    rail.state["spec_obligations"] = {"obligations": obligations}
    schedule = witness.prepare_witness_authoring_schedule(
        obligations, spec_text=spec, repo_root=rail.root, journal=rail.journal,
    )

    def reply(prompt, _max_tokens):
        if "OBLIGATION ID:\nO1\n" in prompt:
            return _source("O1", " a")
        assert "OBLIGATION ID:\nO2\n" in prompt
        return _source("O2", "a ")

    wave = witness.author_witness_wave(
        schedule, spec_text=spec, repo_root=rail.root, call=reply, window=4096, cap=1024,
        journal=rail.journal, max_groups=2,
    )
    assert wave["status"] == "complete" and list(wave["authored_paths"]) == ["O1", "O2"]
    assert not execution.atom_checks(rail.state)
    first_seal, second_seal = (Path(rail.state["witness_frozen"][ident]["frozen"]) for ident in ("O1", "O2"))
    authored = rail.root / wave["authored_paths"]["O1"]
    first_bytes = authored.read_bytes()
    assert first_seal.read_bytes() == first_bytes
    assert second_seal.read_bytes() != first_bytes

    calls = []
    run_selector = execution._execute_selector

    def selector(root, node, ident, *args, **options):
        calls.append(ident)
        return run_selector(root, node, ident, *args, **options)

    monkeypatch.setattr(execution, "_execute_selector", selector)
    if access == "missing":
        first_seal.rename(tmp_path / "held-seal.py")
    if access == "unreadable":
        original_mode = first_seal.stat().st_mode & 0o777
        first_seal.chmod(0)
        try:
            if os.access(first_seal, os.R_OK):
                pytest.skip("requires a host user subject to file read permissions")
            with pytest.raises(PermissionError):
                first_seal.read_bytes()
            rows = _refresh(rail)
        finally:
            first_seal.chmod(original_mode)
        assert calls == _plan(rail)["ran"] == ["O2"]
        assert [(row.obligation_id, row.outcome) for row in rows] == [("O1", "setup_error"), ("O2", "pass")]
        assert rows[1].node_id == f"{wave['authored_paths']['O2']}::test_O2_behavior"
        assert rows[0].observation == "frozen witness unavailable"
        diagnostic, = (fields for kind, fields in rail.events
                       if kind == "witness_executed" and fields["outcome"] == "setup_error")
        assert diagnostic["receipt_id"] == rows[0].receipt_id
        assert diagnostic["observation"] == rows[0].observation
        repaired = _refresh(rail)
        assert calls == ["O2", "O1"] and _plan(rail)["ran"] == ["O1"]
        assert repaired[0].revision == rows[0].revision and repaired[0].outcome == "pass"
        assert repaired[1] == rows[1]
    else:
        expected = ["O1", "O2"] if access == "readable" else ["O1"]
        rows = _refresh(rail)
        assert calls == _plan(rail)["ran"] == expected
        assert [(row.obligation_id, row.outcome) for row in rows] == [(ident, "pass") for ident in expected]
        assert tuple(row.node_id for row in rows) == tuple(
            f"{wave['authored_paths'][ident]}::test_{ident}_behavior" for ident in expected
        )
        assert _plan(rail)["skipped"] == ({"O2": "run_cap"} if access == "missing" else {})
        assert _refresh(rail) == rows
        assert calls == expected
    assert first_seal.read_bytes() == authored.read_bytes() == first_bytes
