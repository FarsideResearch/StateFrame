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
from kernel_witness_execution import current_verdicts, execute_current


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
    records = {}
    runtime = SimpleNamespace(journal=Journal(), _blind_witness_state={
        "blind_witnesses": records,
    })

    def add(ident, source, name=None, text="Return a result."):
        name = name or f"test_{ident}_behavior"
        path = f"tests/_witness/test_W_{ident}.py"
        (tmp_path / path).write_text(source, encoding="utf-8")
        records[ident] = {"path": path, "sha256": hashlib.sha256(source.encode()).hexdigest(),
                          "status": "authored"}
        return f"{path}::{name}"

    def refresh():
        execute_current(tmp_path, runtime._blind_witness_state, runtime.journal)

    return SimpleNamespace(add=add, refresh=refresh, product=product, runtime=runtime, root=tmp_path)


def _executions(rail):
    return [fields for event, fields in rail.runtime.journal.events if event == "witness_executed"]


def _credited(rail, ident):
    rows = [row for row in current_verdicts(rail.runtime._blind_witness_state)
            if row.obligation_id == ident]
    return bool(rows) and all(row.outcome == "pass" for row in rows)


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


WITNESS_RUNNER_CODE = {"engine/kernel_witness_execution.py": ("_execute_selector", "_execute_file",
                                                                "_execute_atom_node")}


@pytest.mark.host_sandbox
def test_switch_off_matches_tree_with_witness_execution_disabled(tmp_path, tmp_path_factory):
    """Off, a generated check is written but never run, and no request shows the difference."""
    from dataclasses import replace

    import enginecheck
    from tools.feature_removed import removed_calls, tree_without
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
            {"tool": "done", "arguments": {"summary": "Repaired and confirmed the public result."}},
        ],
        switches={
            "STATEFRAME_SPEC_WITNESSES": "on",
        },
        cli_args=("--no-run-environment", "--apply-changes"),
        max_turns=6,
    )
    removed = tree_without(WITNESS_RUNNER_CODE, tmp_path / "without-execution")

    def run(label: str, mode: str, source_root=None) -> enginecheck.Trace:
        chosen = replace(scenario, switches={
            **scenario.switches, "STATEFRAME_WITNESS_EXECUTION": mode,
            # Each of these turns execution on by itself.
            "STATEFRAME_DECOMP_ATOMS": "off", "STATEFRAME_WITNESS_DECOUPLED": "off",
        })
        return enginecheck.run(chosen, tmp_path / label, source_root=source_root or enginecheck.ROOT)

    published = pinned_tree("bb944536076c2210b108eb1d6f94516d48f08ff4", tmp_path_factory)
    arms = (("off", "off"), ("removed", "off", removed), ("published", "off", published))
    with ThreadPoolExecutor(max_workers=2) as runs:
        off, without, release = runs.map(lambda arm: run(*arm), arms)
    assert removed_calls(removed) == []
    assert len(off.requests) == 5
    assert without.requests == release.requests == off.requests
    diff = (off.run_dir / "final.diff").read_bytes()
    assert (without.run_dir / "final.diff").read_bytes() == (release.run_dir / "final.diff").read_bytes() == diff
    for artifact, count in (("response", 5), ("witness-author", 1)):
        written = [[(path.name, path.read_bytes())
                    for path in sorted((trace.run_dir / "wire").glob(f"*.{artifact}.json"))]
                   for trace in (off, without, release)]
        assert len(written[0]) == count and written[0] == written[1] == written[2]
    for trace in (off, without, release):
        assert trace.exit_code == 0, trace.output
        assert not any(event["kind"] == "witness_executed" for event in trace.events)
        assert json.loads((trace.run_dir / "summary.json").read_bytes())["engine_result"] == "SUBMITTED"
        assert b"-    return 1\n+    return 2\n" in (trace.run_dir / "final.diff").read_bytes()
        assert (trace.repo / "counter.py").read_bytes() == b"def result():\n    return 2\n"
        assert runpy.run_path(str(trace.repo / "counter.py"))["result"]() == 2
        assert (trace.repo / "tests/test_public.py").read_bytes() == scenario.files["tests/test_public.py"]
        assert not list((trace.repo / "tests/_witness").glob("test_*.py"))
    # With the switch on, the same run does reach the removed code.
    with pytest.raises(enginecheck.HarnessError, match="removed from this tree: kernel_witness_execution.py"):
        run("removed-on", "on", removed)
    assert removed_calls(removed)
