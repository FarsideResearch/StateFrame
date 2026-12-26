"""Exact-node routing on the shared witness executor and solver wire."""
from __future__ import annotations

import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import replace
from types import SimpleNamespace

import enginecheck
import kernel_blind_witness
import kernel_plateau_stop
import kernel_witness_execution as execution
import pytest
from kernel_first_green_disclosure import carry_witness_reds, settle_witness_reds
from test_jit_wire_delivery_e2e import ROOT, _step
from test_witness_decoupled_loop import (
    AUTHOR,
    DONE,
    EXTRACTION,
    PUBLIC_CHECK,
    _events,
    _scenario,
)
from tools.feature_removed import removed_calls, tree_without
from tools.pinned_tree import pinned_tree

PATH = "tests/_witness/test_W_O1.py"
NODE = f"{PATH}::test_value"
ATOM = "A1"
SWITCH = "STATEFRAME_DECOMP_ATOMS"
CHECK = "from sample import value\n\ndef test_value():\n    assert value() == 1\n"


@pytest.fixture
def rail(tmp_path, monkeypatch):
    monkeypatch.setenv(SWITCH, "on")
    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "off")
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "off")
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "off")
    monkeypatch.setenv("STATEFRAME_WITNESS_DECOUPLED", "off")
    root = tmp_path / "workspace"
    test = root / PATH
    test.parent.mkdir(parents=True)
    product = root / "sample.py"
    product.write_text("def value():\n    return 0\n")
    events = []
    state = {}
    runtime = SimpleNamespace(
        _blind_witness_state=state, owner=SimpleNamespace(root=root),
        journal=SimpleNamespace(path=tmp_path / "events.jsonl",
                                emit=lambda kind, **fields: events.append((kind, fields))),
    )

    def register(source, *, line=0, node=NODE):
        test.write_text(source)
        execution.register_atom_check(
            state, atom=ATOM, node=node, source_digest=hashlib.sha256(source.encode()).hexdigest(),
            public_basis="public-clause:1" if line else "", assertion_line=line,
        )

    def carry():
        body = {"messages": [{"role": "user", "content": "Continue."}]}
        reds = carry_witness_reds(runtime, body["messages"], call_purpose="ORDINARY")
        return reds, body

    def rows(kind):
        return [row for event, row in events if event == kind]

    return SimpleNamespace(
        state=state, root=root, test=test, product=product, runtime=runtime, register=register, carry=carry,
        execute=lambda **kwargs: execution.execute_current(root, state, runtime.journal, **kwargs), rows=rows,
    )


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("source", "error_type"), [
    ("from sample import missing\n\ndef test_value():\n    assert True\n", "ImportError"),
    ("def test_value(unknown_fixture):\n    assert unknown_fixture\n", "FixtureLookupError"),
    ("def test_value(:\n    pass\n", "SyntaxError"),
    ("def test_value():\n    missing()\n", "NameError"),
])
def test_construction_verdict_feeds_author_queue_without_wire(rail, source, error_type):
    rail.register(source)
    verdict, = rail.execute()
    assert rail.carry() == ((), {"messages": [{"role": "user", "content": "Continue."}]})
    defect, = execution.list_construction_defects(rail.runtime)
    assert verdict.outcome == "setup_error"
    assert verdict.observation.startswith(execution.CONSTRUCTION_PREFIX + error_type + ":")
    assert defect == {
        "atom": ATOM, "node": NODE, "revision": verdict.revision, "receipt": verdict.receipt_id,
        "source_digest": hashlib.sha256(source.encode()).hexdigest(), "observation": verdict.observation,
    }
    assert rail.rows("decomp_atom_routed") == [{
        "atom": ATOM, "node": NODE, "revision": verdict.revision, "route": "construction",
        "receipt": verdict.receipt_id, "producer": "kernel_witness_execution", "dispatch": False,
    }]
    assert rail.rows("witness_construction_error") == [{
        "obligation_id": ATOM, "node_id": NODE, "revision": verdict.revision, "error_type": error_type,
        "producer": "kernel_witness_execution", "dispatch": False,
    }]
    defect["observation"] = "changed"
    assert execution.list_construction_defects(rail.state)[0]["observation"] == verdict.observation


@pytest.mark.host_sandbox
def test_initial_conftest_import_uses_the_shared_verdict(rail):
    rail.register(CHECK, line=4)
    (rail.test.parent / "conftest.py").write_text("import fixture_support\n")
    rail.execute()
    assert rail.carry()[0] == ()
    assert execution.list_construction_defects(rail.state) == ()
    assert not rail.rows("witness_construction_error")
    assert [row["route"] for row in rail.rows("decomp_atom_routed")] == ["unresolved"]


@pytest.mark.host_sandbox
@pytest.mark.parametrize("register", [False, True])
def test_coupled_completion_leaves_construction_with_the_author(rail, monkeypatch, register):
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    source = "def test_value(unknown_fixture):\n    assert unknown_fixture\n"
    if register:
        rail.register(source)
    else:
        rail.test.write_text(source)
    rail.state["blind_witnesses"] = {
        "O1": {"path": PATH, "sha256": hashlib.sha256(source.encode()).hexdigest()},
    }
    rail.state["spec_obligations"] = {"obligations": [{"id": "O1", "obligation": "Check the value."}]}
    rail.runtime.journal.run_state = rail.state
    result = kernel_blind_witness.triage_witnesses(rail.root, {"O1": PATH}, journal=rail.runtime.journal)
    assert result["dropped_invalid"] == []
    assert kernel_blind_witness.witness_gate(rail.state, result["receipts"]) == (True, (), "")
    assert execution.list_construction_defects(rail.state)[0]["atom"] == (ATOM if register else "O1")
    assert rail.test.read_text() == source


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("source", "line", "node"), [
    (CHECK, 0, NODE),
    (CHECK, 4, f"{PATH}::test_missing"),
])
def test_unvalidated_or_unsupported_outcome_stays_unresolved(rail, source, line, node):
    rail.register(source, line=line, node=node)
    verdict, = rail.execute()
    assert rail.carry()[0] == ()
    assert execution.list_construction_defects(rail.state) == ()
    assert [row["route"] for row in rail.rows("decomp_atom_routed")] == ["unresolved"]
    assert (verdict.outcome, verdict.observation) == ("setup_error", "")


@pytest.mark.host_sandbox
def test_a_missing_exception_is_shown_and_does_not_refuse_done(rail, monkeypatch):
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    rail.register(("import pytest\nfrom sample import value\n\ndef test_value():\n"
                   "    with pytest.raises(ValueError):\n        value()\n"), line=5)
    verdict, = rail.execute()
    assert (verdict.outcome, verdict.not_raised) == ("product_red", True)
    assert [row["route"] for row in rail.rows("decomp_atom_routed")] == ["product_red"]
    assert execution.open_product_reds(rail.state) == ()
    assert execution.scheduled_product_reds(rail.state) == (verdict,)
    assert kernel_plateau_stop.red_ids(rail.runtime) == frozenset()
    assert execution.NOT_RAISED_NOTE in execution.compact_status(rail.state)
    ((_, block),), _ = rail.carry()
    assert block.endswith(
        f"DID NOT RAISE <class 'ValueError'> [{PATH}:5]\n{execution.NOT_RAISED_NOTE}")


@pytest.mark.parametrize("recovers", [False, True])
def test_transient_host_error_retries_once(rail, monkeypatch, recovers):
    rail.register(CHECK, line=4)
    calls = []

    def sandbox(command, *_args, **_kwargs):
        calls.append(command)
        if recovers and len(calls) == 2:
            selector, prefix = command[-4], command[-2]
            payload = json.dumps([[selector], "pass", "passed"])
            return SimpleNamespace(completed=SimpleNamespace(stdout=prefix + payload, returncode=0))
        return SimpleNamespace(timed_out=True)

    monkeypatch.setattr(kernel_blind_witness, "_run_witness_sandboxed", sandbox)
    rail.execute()
    assert rail.carry()[0] == ()
    routes = rail.rows("decomp_atom_routed")
    assert [row["route"] for row in routes] == ["retry", "pass" if recovers else "unresolved"]
    assert len({row["receipt"] for row in routes}) == 2
    assert len(calls) == 2
    assert all(command[-4] == NODE and command[-2:] == calls[0][-2:] for command in calls)
    assert execution.list_construction_defects(rail.state) == ()
    rail.execute()
    assert len(calls) == 2


@pytest.mark.host_sandbox
def test_exact_validated_red_uses_only_existing_wire_carrier(rail):
    rail.register(CHECK + "\ndef test_sibling():\n    assert False, 'sibling'\n", line=4)
    assert kernel_blind_witness.witnesses_for_separate_collection(rail.root, rail.state, ["tests"]) == (PATH,)
    assert rail.carry()[0] == ()
    assert rail.rows("decomp_atom_routed") == []
    rail.execute()
    ((verdict, block),), body = rail.carry()
    assert block == (
        f"[generated check, failing] obligation={ATOM} node={NODE}\n"
        f"This check fails on the current tree: {verdict.observation}"
    )
    assert "AssertionError" in block and "sibling" not in block
    assert [row["route"] for row in rail.rows("decomp_atom_routed")] == ["product_red"]
    shed = {"messages": body["messages"][:1]}
    settle_witness_reds(rail.runtime, rail.runtime.journal, ((verdict, block),),
                        json.dumps(shed).encode(), shed, "request-1")
    assert rail.rows("witness_red_shed")[0]["receipt_id"] == verdict.receipt_id
    assert rail.carry()[0] == ((verdict, block),)
    settle_witness_reds(rail.runtime, rail.runtime.journal, ((verdict, block),),
                        json.dumps(body).encode(), body, "request-2")
    assert rail.rows("witness_red_delivered")[0]["receipt_id"] == verdict.receipt_id
    assert rail.carry()[0] == ()
    assert execution.open_product_reds(rail.runtime) == (verdict,)


@pytest.mark.host_sandbox
def test_validated_product_exception_uses_shared_observation(rail):
    rail.product.write_text("def value():\n    raise RuntimeError('operation failed')\n")
    rail.register(CHECK, line=4)
    rail.execute()
    ((_, block),), _ = rail.carry()
    assert "RuntimeError: operation failed [sample.py:2 in value]" in block


@pytest.mark.host_sandbox
def test_restored_atom_red_waits_for_the_shared_step_executor(rail):
    rail.register(CHECK, line=4)
    old_red, = rail.execute()
    restored = json.loads(json.dumps(rail.state))
    rail.runtime._blind_witness_state = restored
    assert execution.execute_current(rail.root, restored, rail.runtime.journal) == (old_red,)

    rail.product.write_text("def value():\n    return -1\n")
    assert rail.carry()[0] == ()
    assert [row["receipt"] for row in rail.rows("decomp_atom_routed")] == [old_red.receipt_id]

    new_red, = execution.execute_current(rail.root, restored, rail.runtime.journal)
    ((carried, block),), _ = rail.carry()
    assert carried == new_red
    assert new_red.revision != old_red.revision
    assert block.splitlines()[0] == (
        f"[generated check, failing] obligation={ATOM} node={NODE}"
    )


@pytest.mark.host_sandbox
def test_reregistration_and_product_change_use_frozen_witness_and_verify_repair(rail):
    rail.register("def test_value(unknown_fixture):\n    assert unknown_fixture\n")
    rail.execute()
    assert rail.carry()[0] == ()
    broken, = execution.list_construction_defects(rail.state)

    # A workspace write alone leaves the pinned source and attestation in force.
    rail.test.write_text(CHECK)
    rail.execute()
    assert rail.carry()[0] == ()
    assert execution.list_construction_defects(rail.state)[0]["source_digest"] == broken["source_digest"]
    rail.register(CHECK, line=4)
    assert execution.list_construction_defects(rail.state) == ()
    rail.execute()
    ((old_red, _),), _ = rail.carry()
    assert execution.list_construction_defects(rail.state) == ()
    execution.mark_delivered(rail.state, (old_red,), "request-1")

    rail.test.write_text("def test_value():\n    assert False, 'unregistered rewrite'\n")
    rail.product.write_text("def value():\n    return 1\n")
    passing, = rail.execute(visible_check=lambda: True)
    assert passing.outcome == "pass"
    red_event, pass_event = [
        row for row in rail.rows("witness_executed")
        if row["receipt_id"] in {old_red.receipt_id, passing.receipt_id}
    ]
    assert red_event["node_id"] == pass_event["node_id"] == NODE
    assert red_event["revision"] != pass_event["revision"]
    assert red_event["source_digest"] == pass_event["source_digest"] == hashlib.sha256(CHECK.encode()).hexdigest()
    assert execution.open_product_reds(rail.runtime) == ()
    repair, = rail.rows("witness_repair_verified")
    assert repair["red_receipt"] == old_red.receipt_id and repair["pass_receipt"] == passing.receipt_id
    assert repair["visible_passed"] is True and repair["verified_at"] >= repair["delivered_at"]

    rail.product.write_text("def value():\n    return 2\n")
    rail.execute()
    ((new_red, block),), _ = rail.carry()
    assert new_red.revision != old_red.revision
    assert block.startswith(f"[generated check, failing] obligation={ATOM} ")
    assert "unregistered rewrite" not in block
    assert [row["route"] for row in rail.rows("decomp_atom_routed")] == [
        "construction", "construction", "product_red", "pass", "product_red",
    ]


@pytest.mark.host_sandbox
def test_reauthoring_does_not_verify_a_delivered_product_repair(rail):
    rail.register(CHECK, line=4)
    rail.execute()
    ((red, _),), _ = rail.carry()
    execution.mark_delivered(rail.state, (red,), "request-1")
    rail.register(CHECK.replace("== 1", "== 0"), line=4)
    passing, = rail.execute(visible_check=lambda: pytest.fail("source changed instead of product"))
    assert passing.outcome == "pass"
    assert not rail.rows("witness_repair_verified")


FAULTY = 'if a < 0:\n        raise ValueError("negative operand")\n    return a + b'
# Differs from the starting file: `done` refuses a finish that changes nothing.
REPAIR = _step("str_replace", path="pkg/core.py", old_str=FAULTY, new_str="return b + a")


# Registers the delivered red as an atom, so that the run has something to route.
REGISTER_ATOM = '''
_testmaker_execute_current = execute_current

def execute_current(root, state, journal, **kwargs):
    if not atom_checks(state) and (record := state.get("blind_witnesses", {}).get("O1")):
        register_atom_check(state, atom="A1", node=record["path"] + "::test_O1_negative",
                            source_digest=record["sha256"], public_basis="public-clause:1", assertion_line=4)
    return _testmaker_execute_current(root, state, journal, **kwargs)
'''


def _wire_scenario(tmp_path, *extra_steps, profile_source=ROOT, profile_switches=None):
    return _scenario(tmp_path, [
        EXTRACTION,
        PUBLIC_CHECK,
        _step("str_replace", path="pkg/core.py", old_str="return a + b",
              new_str=FAULTY),
        AUTHOR,
        *extra_steps,
        DONE,
    ], starter="return a + b",
       profile_source=profile_source, profile_switches=profile_switches)


@pytest.mark.host_sandbox
def test_routed_red_and_visible_repair_through_solver_loop(tmp_path, monkeypatch):
    package_root = tmp_path / "fixture"
    shutil.copytree(ROOT / "src/stateframe", package_root / "src/stateframe",
                    ignore=shutil.ignore_patterns("__pycache__"))
    executor = package_root / "src/stateframe/engine/kernel_witness_execution.py"
    with executor.open("a", encoding="utf-8") as stream:
        stream.write(REGISTER_ATOM)
    monkeypatch.setattr(enginecheck, "ROOT", package_root)
    scenario = _wire_scenario(tmp_path, REPAIR)
    scenario = replace(scenario, switches={"STATEFRAME_WITNESS_DECOUPLED": "on", SWITCH: "on"})
    trace = enginecheck.run(scenario, tmp_path / "route")
    assert trace.exit_code == 0, trace.output
    red, passed = _events(trace, "decomp_atom_routed")
    assert [red["route"], passed["route"]] == ["product_red", "pass"]
    assert red["atom"] == passed["atom"] == ATOM
    header = f"[generated check, failing] obligation={ATOM} node={red['node']}"
    assert any(header.encode() + b"\\n" in wire and b"negative operand" in wire for wire in trace.requests)
    repair, = _events(trace, "witness_repair_verified")
    assert repair["red_receipt"] == red["receipt"] and repair["pass_receipt"] == passed["receipt"]
    assert repair["visible_passed"] is True


@pytest.mark.host_sandbox
def test_switch_off_preserves_base_solver_request_bytes(tmp_path, tmp_path_factory):
    """Unset or off, atom routing changes no request: the baseline is this tree without atoms."""
    without = tree_without({
        "engine/kernel_decomp_atoms.py": ("admit_atoms", "bind_receipt", "parse_atom", "render_atom"),
        "engine/kernel_witness_execution.py": ("register_atom_check", "_atom_verdict"),
    }, tmp_path / "without")
    scenario = replace(_wire_scenario(tmp_path, _step("read", path="pkg/core.py")), switches={
        "STATEFRAME_WITNESS_DECOUPLED": "on",
        "STATEFRAME_REQUIRED_TEST_LEDGER": "off",
    })
    off = replace(scenario, switches={**scenario.switches, SWITCH: "off"})
    published = pinned_tree("bb944536076c2210b108eb1d6f94516d48f08ff4", tmp_path_factory)
    with ThreadPoolExecutor(max_workers=3) as runs:
        base_run = runs.submit(enginecheck.run, scenario, tmp_path / "baseline", source_root=without)
        unset_run = runs.submit(enginecheck.run, scenario, tmp_path / "unset")
        off_run = runs.submit(enginecheck.run, off, tmp_path / "off")
        published_run = runs.submit(enginecheck.run, off, tmp_path / "published", source_root=published)
        baseline = base_run.result()
        candidates = (("unset", unset_run.result()), ("off", off_run.result()),
                      ("published 0.12.54", published_run.result()))
    assert baseline.exit_code == 0, baseline.output
    assert _events(baseline, "witness_red_delivered")
    assert not removed_calls(without)
    for name, current in candidates:
        assert current.exit_code == 0, current.output
        assert current.requests == baseline.requests, name
        assert not _events(current, "decomp_atom_routed")

    # With atoms on and one registered, the same run does reach the removed code.
    reached = tree_without({"engine/kernel_witness_execution.py": ("_atom_verdict",)}, tmp_path / "reached")
    with (reached / "src/stateframe/engine/kernel_witness_execution.py").open("a", encoding="utf-8") as stream:
        stream.write(REGISTER_ATOM)
    on = replace(scenario, switches={**scenario.switches, SWITCH: "on"})
    with suppress(enginecheck.HarnessError):
        enginecheck.run(on, tmp_path / "on", source_root=reached)
    assert removed_calls(reached)


@pytest.mark.host_sandbox
def test_atoms_never_swallow_unbound_decoupled_witness_red(tmp_path, monkeypatch):
    """Routing may add, never swallow: with atoms on and no admitted atom, the
    decoupled witness red keeps its delivery path and is delivered once."""
    from test_witness_decoupled_loop import EXECUTION_OBSERVER
    from test_witness_decoupled_loop import SWITCH as DECOUPLED

    package_root = tmp_path / "fixture"
    shutil.copytree(ROOT / "src/stateframe", package_root / "src/stateframe",
                    ignore=shutil.ignore_patterns("__pycache__"))
    executor = package_root / "src/stateframe/engine/kernel_witness_execution.py"
    with executor.open("a", encoding="utf-8") as stream:
        stream.write(EXECUTION_OBSERVER)
    monkeypatch.setattr(enginecheck, "ROOT", package_root)
    scenario = _scenario(tmp_path, [
        EXTRACTION,
        PUBLIC_CHECK,
        _step("str_replace", path="pkg/core.py", old_str="return a + b",
              new_str=FAULTY),
        AUTHOR,
        _step("read", path="pkg/core.py"),
        DONE,
    ], starter="return a + b")

    trace = enginecheck.run(replace(scenario, switches={DECOUPLED: "on", SWITCH: "on"}), tmp_path / "atoms-on")

    assert trace.exit_code == 0, trace.output
    assert not [row for row in _events(trace, "decomp_atom_routed") if row["atom"] == "O1"]
    delivered = _events(trace, "witness_red_delivered")
    assert [row["obligation_id"] for row in delivered] == ["O1"]
    assert any(b"[generated check, failing]" in raw and b"negative operand" in raw for raw in trace.requests)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("visible_no_break", [None, "off"], ids=["default", "off"])
def test_done_defers_each_time_for_delivered_unbound_witness_red(tmp_path, visible_no_break):
    scenario = _wire_scenario(tmp_path, _step("read", path="pkg/core.py"))
    switches = {
        SWITCH: "on",
        "STATEFRAME_WITNESS_DECOUPLED": "on",
        "STATEFRAME_DONE_DEFERRAL": "on",
    }
    if visible_no_break is not None:
        switches["STATEFRAME_VISIBLE_NO_BREAK"] = visible_no_break
    scenario = replace(scenario, switches=switches, steps=[*scenario.steps, DONE, REPAIR, DONE])
    trace = enginecheck.run(scenario, tmp_path / "deferral")

    assert trace.exit_code == 0, trace.output
    deliveries = _events(trace, "witness_red_delivered")
    assert [delivered["obligation_id"] for delivered in deliveries] == ["O1"] * 3
    receipt = deliveries[0]["receipt_id"]
    assert {delivered["receipt_id"] for delivered in deliveries} == {receipt}
    assert len({delivered["wire_request_id"] for delivered in deliveries}) == 3
    assert not _events(trace, "decomp_atom_routed")
    deferrals = _events(trace, "done_deferred")
    assert [event["reds"] for event in deferrals] == [[receipt], [receipt]]
    submitted, = _events(trace, "done_submit_requested")
    sealed, = _events(trace, "done_sealed")
    first, second = deferrals
    assert trace.events.index(deliveries[0]) < trace.events.index(first)
    assert trace.events.index(first) < trace.events.index(deliveries[1]) < trace.events.index(second)
    assert trace.events.index(second) < trace.events.index(deliveries[2]) < trace.events.index(submitted)
    assert trace.events.index(submitted) < trace.events.index(sealed)


@pytest.mark.host_sandbox
def test_done_does_not_defer_for_repaired_unbound_witness_red(tmp_path):
    scenario = _wire_scenario(tmp_path, _step("read", path="pkg/core.py"), REPAIR)
    trace = enginecheck.run(replace(scenario, switches={
        SWITCH: "on",
        "STATEFRAME_WITNESS_DECOUPLED": "on",
        "STATEFRAME_DONE_DEFERRAL": "on",
    }), tmp_path / "repaired")

    assert trace.exit_code == 0, trace.output
    delivered, = _events(trace, "witness_red_delivered")
    red, passed = [row for row in _events(trace, "witness_executed") if row["node_id"] == delivered["node_id"]]
    assert red["receipt_id"] == delivered["receipt_id"]
    assert [red["outcome"], passed["outcome"]] == ["product_red", "pass"]
    assert trace.events.index(delivered) < trace.events.index(passed)
    assert not _events(trace, "done_deferred")
    sealed, = _events(trace, "done_sealed")
    assert trace.events.index(passed) < trace.events.index(sealed)
