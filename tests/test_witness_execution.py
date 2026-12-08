"""Exact-node receipts for host-authored spec witnesses."""
from __future__ import annotations

import hashlib
import json
import runpy
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from kernel_obligation_ledger import Ledger
from probes.react_repair import _refresh_spec_obligations


class Journal:
    def __init__(self):
        self.events = []

    def emit(self, kind, **fields):
        self.events.append((kind, fields))


@pytest.fixture
def rail(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    monkeypatch.delenv("STATEFRAME_WITNESS_EXECUTION", raising=False)
    package = tmp_path / "sample"
    package.mkdir()
    product = package / "__init__.py"
    product.write_text("def result():\n    return 0\n", encoding="utf-8")
    witness_dir = tmp_path / "tests" / "_witness"
    witness_dir.mkdir(parents=True)
    public = tmp_path / "tests" / "test_public.py"
    public.write_text("def test_public():\n    assert True\n", encoding="utf-8")
    suite = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--ignore=tests/_witness", "tests/"],
        cwd=tmp_path, capture_output=True, text=True, check=True,
        env={"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONDONTWRITEBYTECODE": "1"},
    )
    records = {}
    runtime = SimpleNamespace(journal=Journal(), _blind_witness_state={
        "blind_witnesses": records,
    })
    bolt = SimpleNamespace(_receipts=[{
        "kind": "test", "intent": "tests/", "result_class": "PARTIAL_PASS", "turn": 1,
    }])
    runtime._check_output_receipts = {"suite": {
        "selector": "tests/", "selector_scope": ["tests"], "status": "PASS",
        "stdout": suite.stdout,
    }}
    obligations = {}

    def add(ident, source, name=None, text="Return a result."):
        name = name or f"test_{ident}_behavior"
        path = f"tests/_witness/test_W_{ident}.py"
        (tmp_path / path).write_text(source, encoding="utf-8")
        records[ident] = {"path": path, "sha256": hashlib.sha256(source.encode()).hexdigest(),
                          "status": "authored"}
        obligations[ident] = {"id": ident, "clause": "intro", "obligation": text,
                              "check": "Check the result.",
                              "source": {"clause": "intro", "quote": "Return a result."}}
        return f"{path}::{name}"

    def refresh():
        if not hasattr(runtime, "spec_obligations"):
            rows = [
                obligations.get(f"O{i}", {
                    "id": f"O{i}", "clause": "intro", "obligation": f"Unrelated requirement {i}.",
                    "check": "Check the result.", "source": {"clause": "intro", "quote": "Return a result."},
                })
                for i in range(1, max(int(ident[1:]) for ident in obligations) + 1)
            ]
            runtime.spec_obligations = Ledger(rows)
            runtime._blind_witness_state["spec_obligations"] = {"obligations": rows}
        _refresh_spec_obligations({}, tmp_path, bolt, runtime)

    return SimpleNamespace(add=add, refresh=refresh, product=product, runtime=runtime, root=tmp_path)


def _executions(rail):
    return [fields for event, fields in rail.runtime.journal.events if event == "witness_executed"]


def _credited(rail, ident):
    return ident not in {item["id"] for item in rail.runtime.spec_obligations.open_items()}


@pytest.mark.host_sandbox
def test_broad_pass_cannot_credit_a_failing_witness(rail):
    node = rail.add("O98", "from sample import result\n"
                    "def test_O98_behavior():\n    assert result() == 1\n")
    rail.refresh()
    assert not _credited(rail, "O98")
    receipt, = _executions(rail)
    assert (receipt["node_id"], receipt["outcome"]) == (node, "product_red")
    assert "AssertionError" in receipt["observation"]


@pytest.mark.host_sandbox
def test_product_runtime_error_keeps_origin_and_message(rail):
    rail.product.write_text(
        "def result():\n    raise RuntimeError('sink unavailable' + 'x' * 1000)\n",
        encoding="utf-8",
    )
    node = rail.add("O1", "from sample import result\n"
                    "def test_O1_behavior():\n    assert result() == 1\n")
    rail.refresh()
    receipt, = _executions(rail)
    assert (receipt["node_id"], receipt["outcome"]) == (node, "product_red")
    observation = receipt["observation"]
    assert "RuntimeError: sink unavailable" in observation
    assert "sample/__init__.py:2" in observation
    assert len(observation) <= 600


@pytest.mark.host_sandbox
def test_teardown_error_does_not_erase_reached_product_failure(rail):
    rail.add("O1", """import pytest
from sample import result

@pytest.fixture
def broken_cleanup():
    yield
    raise RuntimeError("cleanup failed")

def test_O1_behavior(broken_cleanup):
    assert result() == 1
""")
    rail.refresh()
    receipt, = _executions(rail)
    assert receipt["outcome"] == "product_red"
    assert "AssertionError" in receipt["observation"]


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("source", "message"), [
    ("from sample import missing\ndef test_O1_behavior():\n    assert missing() == 1\n",
     "ImportError"),
    ("def test_O1_behavior(unknown_fixture):\n    assert unknown_fixture == 1\n",
     "unknown_fixture"),
    ("def test_O1_behavior():\n    assert missing() == 1\n", "NameError"),
    ("def test_O1_behavior():\n    raise RuntimeError('witness setup')\n", "RuntimeError"),
    ("def test_O1_behavior():\n    assert False\ntest_O1_behavior.__test__ = False\n",
     "not found"),
])
def test_setup_defects_do_not_supply_credit_or_product_reds(rail, source, message):
    node = rail.add("O1", source)
    rail.refresh()
    assert not _credited(rail, "O1")
    receipt, = _executions(rail)
    assert (receipt["node_id"], receipt["outcome"]) == (node, "setup_error")
    assert message.lower() in receipt["observation"].lower()
    from kernel_witness_execution import pending_product_reds

    assert pending_product_reds(rail.runtime._blind_witness_state) == ()


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("imports", "expression", "exception"), [
    ("from importlib.util import source_from_cache", 'source_from_cache("fixture.py")', "ValueError"),
    ("from zipimport import zipimporter", 'zipimporter("absent-fixture.zip")', "ZipImportError"),
], ids=["importlib-cache", "zip-import"])
@pytest.mark.parametrize("product_call", [False, True], ids=["generated-setup", "product-call"])
def test_frozen_interpreter_frames_preserve_the_reached_source(
        rail, monkeypatch, imports, expression, exception, product_call):
    import kernel_done_deferral

    monkeypatch.setenv("STATEFRAME_DONE_DEFERRAL", "on")
    if product_call:
        rail.product.write_text(f"{imports}\ndef result():\n    return {expression}\n", encoding="utf-8")
        source = "from sample import result\ndef test_O1_behavior():\n    assert result()\n"
    else:
        source = f"{imports}\ndef test_O1_behavior():\n    assert {expression}\n"
    node = rail.add("O1", source)
    rail.refresh()
    receipt, = _executions(rail)
    assert receipt["node_id"] == node
    assert exception in receipt["observation"]
    assert "<frozen " not in receipt["observation"]
    assert len(receipt["observation"]) <= 600
    assert not _credited(rail, "O1")
    deferred = kernel_done_deferral.decide(rail.runtime, rail.runtime.journal)
    if product_call:
        assert receipt["outcome"] == "product_red"
        assert "sample/__init__.py:3" in receipt["observation"]
        assert deferred == {"reds": [receipt["receipt_id"]], "clauses": [], "exports": []}
    else:
        assert receipt["outcome"] == "setup_error"
        assert deferred is None


@pytest.mark.host_sandbox
def test_exact_pass_is_credited_and_rechecked_after_product_change(rail):
    node = rail.add("O1", "from sample import result\n"
                    "def test_O1_behavior():\n    assert result() == 0\n")
    rail.refresh()
    assert _credited(rail, "O1")
    passed, = _executions(rail)
    assert (passed["node_id"], passed["outcome"], passed["observation"]) == (node, "pass", "passed")
    assert passed["receipt_id"] and passed["revision"]
    rail.refresh()
    assert _executions(rail) == [passed]
    rail.product.write_text("def result():\n    return 1\n", encoding="utf-8")
    rail.refresh()
    assert not _credited(rail, "O1")
    passed, failed = _executions(rail)
    assert failed["outcome"] == "product_red"
    assert failed["revision"] != passed["revision"]
    assert failed["receipt_id"] != passed["receipt_id"]


@pytest.mark.host_sandbox
def test_synthetic_two_witness_replay_and_delivery_state(rail):
    from kernel_blind_witness import _parse_python_responses

    authored = _parse_python_responses("""import pytest
from sample import items, write

class TestO98Behavior:
    def test_failure_type(self):
        with pytest.raises(ValueError):
            write()

class TestO100Behavior:
    def test_snapshot(self):
        before = tuple(items)
        try:
            write()
        except ValueError:
            pass
        assert tuple(items) == before
""", ("O98", "O100"))
    assert tuple(authored) == ("O98", "O100")
    rail.add("O98", authored["O98"], "TestO98Behavior::test_failure_type")
    rail.add("O100", authored["O100"], "TestO100Behavior::test_snapshot")
    rail.product.write_text(
        "items = []\ndef write():\n    raise RuntimeError('sink unavailable')\n",
        encoding="utf-8",
    )
    rail.refresh()
    assert not _credited(rail, "O98")
    assert not _credited(rail, "O100")
    assert {row["obligation_id"]: row["outcome"] for row in _executions(rail)} == {
        "O98": "product_red", "O100": "product_red",
    }
    from kernel_witness_execution import mark_delivered, pending_product_reds

    state = rail.runtime._blind_witness_state
    first, second = pending_product_reds(state)
    assert (first.obligation_id, second.obligation_id) == ("O98", "O100")
    mark_delivered(state, (first,), "wire-1")
    assert pending_product_reds(state) == (second,)
    assert pending_product_reds(json.loads(json.dumps(state))) == (second,)
    rail.product.write_text(
        "items = []\ndef write():\n    items.append(1)\n    raise ValueError('write failed')\n",
        encoding="utf-8",
    )
    rail.refresh()
    assert _credited(rail, "O98")
    assert not _credited(rail, "O100")
    assert {row["obligation_id"]: row["outcome"] for row in _executions(rail)[2:]} == {
        "O98": "pass", "O100": "product_red",
    }
    pending, = pending_product_reds(state)
    assert pending.obligation_id == "O100" and pending.revision != second.revision


@pytest.mark.host_sandbox
def test_completion_requires_all_exact_parametrized_nodes(rail):
    from kernel_blind_witness import triage_witnesses, witness_gate, witness_paths
    from kernel_witness_execution import current_verdicts

    node = rail.add("O1", """import pytest
from sample import result

@pytest.mark.parametrize("expected", [0, 1])
def test_O1_behavior(expected):
    assert result() == expected
""")
    rail.refresh()
    state = rail.runtime._blind_witness_state
    passed, failed = current_verdicts(state)
    assert (passed.node_id, passed.outcome) == (node + "[0]", "pass")
    assert (failed.node_id, failed.outcome) == (node + "[1]", "product_red")
    assert not _credited(rail, "O1")
    assert witness_gate(state, (passed,)) == (False, ("O1",), "")
    path = node.partition("::")[0]
    assert witness_gate(state, {path: {"status": "passed"}}) == (False, ("O1",), "")
    result = triage_witnesses(rail.root, witness_paths(state), journal=state)
    assert result["failing"] == ["O1"]
    assert witness_gate(state, result["receipts"]) == (False, ("O1",), failed.observation)


@pytest.mark.host_sandbox
def test_workspace_failure_leaves_witness_open_and_retries(rail, monkeypatch):
    import errno

    from kernel_blind_witness import triage_witnesses, witness_gate, witness_paths
    from kernel_witness_execution import pending_product_reds

    rail.add("O1", "from sample import result\n"
             "def test_O1_behavior():\n    assert result() == 0\n")
    state = rail.runtime._blind_witness_state
    with monkeypatch.context() as patch:
        def no_space(*args, **kwargs):
            raise OSError(errno.ENOSPC, "no space")

        patch.setattr(shutil, "copytree", no_space)
        rail.refresh()
    assert _executions(rail)[0]["outcome"] == "setup_error"
    assert not _credited(rail, "O1")
    assert pending_product_reds(state) == ()
    assert witness_gate(state, {}) == (False, ("O1",), "")
    result = triage_witnesses(rail.root, witness_paths(state), journal=state)
    assert witness_gate(state, result["receipts"]) == (True, (), "")
    rail.refresh()
    assert _credited(rail, "O1")


def test_switch_off_preserves_suite_credit(rail, monkeypatch):
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "off")
    rail.add("O98", "from sample import result\n"
             "def test_O98_behavior():\n    assert result() == 1\n")
    rail.refresh()
    assert _credited(rail, "O98")
    assert _executions(rail) == []


def test_shared_contract_imports_without_engine_path_bootstrap():
    source = Path(__file__).resolve().parents[1] / "src"
    child = """
import os
from stateframe.engine.kernel_witness_execution import mode, pending_product_reds, mark_delivered

assert mode() == 'on'
assert pending_product_reds({}) == ()
mark_delivered({}, (), 'wire-1')
os.environ['STATEFRAME_WITNESS_EXECUTION'] = 'off'
assert mode() == 'off'
"""
    subprocess.run(
        [sys.executable, "-S", "-c", child], check=True, capture_output=True,
        env={"PYTHONPATH": str(source), "PYTHONDONTWRITEBYTECODE": "1"},
    )


@pytest.mark.host_sandbox
def test_switch_off_matches_pinned_base_wire(tmp_path, tmp_path_factory):
    from dataclasses import replace

    import enginecheck
    from tools.pinned_tree import pinned_tree

    requirement = "Return the public result as 2."
    scenario = enginecheck.Scenario(
        files={
            "counter.py": b"def result():\n    return 1\n",
            "tests/test_public.py": b"from counter import result\ndef test_public():\n    assert result() == 2\n",
        },
        task=requirement + " Preserve the separate public check.",
        steps=[
            {"tool": "spec_obligations_answer", "arguments": {"obligations": [{
                "id": "O1", "clause": "intro", "obligation": requirement,
                "check": "Call result and check 2.", "files": ["counter.py"],
                "source": {"clause": "intro", "quote": requirement},
            }]}},
            {"tool": "decide2_answer", "arguments": {
                "source": "from counter import result\ndef test_O1_behavior():\n    assert result() == 2\n",
            }},
            {"tool": "str_replace", "arguments": {
                "path": "counter.py",
                "old_str": "return 1",
                "new_str": "return 2",
            }},
            {"tool": "run_tests", "arguments": {"target": "tests/"}},
            {"tool": "obligations", "arguments": {"op": "list"}},
            {"tool": "done", "arguments": {"summary": "Repaired and confirmed the public result."}},
        ],
        switches={
            "STATEFRAME_SPEC_OBLIGATIONS": "on",
            "STATEFRAME_SPEC_WITNESSES": "on",
        },
        cli_args=("--no-run-environment", "--apply-changes"),
        max_turns=7,
    )
    # a82a296a introduced witness execution. Compare with its immediate parent.
    base = pinned_tree("8622c459ffc858a37808b0cb2d89bce84b70ca42", tmp_path_factory)
    profile = json.loads((base / "src/stateframe/profiles/r2hc3.json").read_bytes())
    # The final-wire carrier now delivers these independent notices
    # (d635ec40 and ecfba4c5).
    profile["switches"].update({
        "STATEFRAME_REFUSAL_COMPACT": "off",
        "STATEFRAME_DETREASON_FRONT_DOOR": "off",
        "STATEFRAME_DETREASON_SUFFICIENCY": "off",
        # Match the historical edit preflight on both engines.
        "STATEFRAME_DETREASON_PREMORTEM": "off",
        "STATEFRAME_DETREASON_WORLD_MODEL": "off",
    })
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile))
    scenario = replace(scenario, cli_args=(*scenario.cli_args, "--profile", str(profile_path)))
    execution_off = replace(scenario, switches={
        **scenario.switches,
        "STATEFRAME_WITNESS_EXECUTION": "off",
        "STATEFRAME_DONE_DEFERRAL": "off",
        "STATEFRAME_MENU_AVAILABILITY_TAIL": "off",
        "STATEFRAME_REQUIRED_TEST_LEDGER": "off",
        "STATEFRAME_VISIBLE_NO_BREAK": "off",
    })
    with ThreadPoolExecutor(max_workers=2) as runs:
        base_run = runs.submit(enginecheck.run, scenario, tmp_path / "base", source_root=base)
        off_run = runs.submit(enginecheck.run, execution_off, tmp_path / "candidate")
        baseline, candidate = base_run.result(), off_run.result()

    def witness_discharges(trace):
        return [row["event"] for row in trace.events
                if row.get("kind") == "spec_obligation_ledger_event"
                and row["event"].get("op") == "discharge"
                and row["event"]["test"].startswith("tests/_witness/")]

    assert witness_discharges(baseline)
    assert witness_discharges(candidate) == witness_discharges(baseline)
    assert not any(event["kind"] == "witness_executed" for event in candidate.events)
    assert candidate.requests == baseline.requests
    for trace in (baseline, candidate):
        summary = json.loads((trace.run_dir / "summary.json").read_bytes())
        assert summary["engine_result"] == "SUBMITTED"
        assert runpy.run_path(str(trace.repo / "counter.py"))["result"]() == 2
        assert (trace.repo / "tests/test_public.py").read_bytes() == scenario.files["tests/test_public.py"]
        assert b"-    return 1\n+    return 2\n" in (trace.run_dir / "final.diff").read_bytes()
    assert not list((candidate.repo / "tests/_witness").glob("test_*.py"))
