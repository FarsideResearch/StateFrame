"""Exercise decoupled witnesses through the solver loop and its final wire."""
from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import enginecheck
import pytest
from test_jit_wire_delivery_e2e import ROOT, _profile, _step

SWITCH = "STATEFRAME_WITNESS_DECOUPLED"
DONE = _step("done", summary="Updated add and verified the public check.")
PUBLIC_CHECK = _step("run_tests", target="tests/test_core.py")
REQUIREMENTS = ("Return the arithmetic sum from pkg/core.py.", "Support negative inputs to add.")
EXTRACTION = _step("spec_obligations_answer", obligations=[{
    "id": "O1", "clause": "intro", "obligation": REQUIREMENTS[1],
    "check": "Test add with a negative first operand.",
    "files": ["pkg/core.py"], "source": {"clause": "intro", "quote": REQUIREMENTS[1]},
}])
AUTHOR = _step(
    "decide2_answer",
    source="from pkg.core import add\n\ndef test_O1_negative():\n    assert add(-2, 3) == 1\n",
)
NEW_EVENTS = {"witness_authoring_started", "witness_done_open", "witness_decoupled_ignored"}

# The copied child uses bare engine imports. Observe calls at the executor seam,
# while leaving witness receipts, their wire carrier and completion reporting active.
EXECUTION_OBSERVER = """
from unittest.mock import patch

_observed_execute_current = execute_current


def _observe_execute_current(root, state, journal, *, timeout=None, visible_check=None, **kwargs):
    if visible_check is not None:
        assert callable(visible_check)
        journal.emit("fixture_witness_step", dispatch=False)
    return _observed_execute_current(root, state, journal, timeout=timeout, **kwargs)


patch(__name__ + ".execute_current", _observe_execute_current).start()
"""


def _scenario(tmp_path: Path, steps: list[dict], *, starter: str, obligations: str,
              profile_source: Path = ROOT,
              profile_switches: dict[str, str] | None = None) -> enginecheck.Scenario:
    profile = _profile(tmp_path, source=profile_source)
    document = json.loads(profile.read_text())
    document["switches"].update({
        "STATEFRAME_AUTO_VERIFY": "off",
        "STATEFRAME_DESIGN_CALL": "off",
        "STATEFRAME_DONE_DEFERRAL": "off",
        "STATEFRAME_FIRST_GREEN_DISCLOSURE": "off",
        "STATEFRAME_FL_CHECKPOINT_CAPTURE": "off",
        "STATEFRAME_GET_SURE": "off",
        "STATEFRAME_GREEN_LOCK": "off",
        "STATEFRAME_GREEN_LOCK_REPAIR": "off",
        "STATEFRAME_JIT_CLAUSES": "off",
        "STATEFRAME_JIT_CLEARING_LINES": "off",
        "STATEFRAME_SPEC_OBLIGATIONS": obligations,
        "STATEFRAME_SPEC_WITNESSES": "on",
        "STATEFRAME_VISIBLE_REFRESH": "off",
        "STATEFRAME_WITNESS_EXECUTION": "on",
        **(profile_switches or {}),
    })
    document["switches"].update(profile_switches or {})
    # A pinned older profile may still list switches removed from this engine.
    for removed in ("FAILURE_CARDS", "GUIDANCE_MODELS", "HYPOTHESIS_GUIDANCE",
                    "NAVIGATION", "SURFACE_COVERAGE"):
        document["switches"].pop(f"STATEFRAME_GAPS_{removed}", None)
    profile.write_text(json.dumps(document))
    return enginecheck.Scenario(
        files={
            "pkg/__init__.py": b"",
            "pkg/core.py": ("def add(a, b):\n    " + starter + "\n").encode(),
            "tests/test_core.py": b"from pkg.core import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        },
        task=" ".join(REQUIREMENTS),
        steps=steps,
        max_turns=10,
        cli_args=("--profile", str(profile), "--no-run-environment"),
    )


def _events(trace: enginecheck.Trace, kind: str) -> list[dict]:
    return [row for row in trace.events if row.get("kind") == kind]


@pytest.mark.host_sandbox
def test_first_changed_public_green_enables_step_execution_and_open_done(tmp_path, monkeypatch):
    package_root = tmp_path / "fixture"
    shutil.copytree(ROOT / "src/stateframe", package_root / "src/stateframe",
                    ignore=shutil.ignore_patterns("__pycache__"))
    execution = package_root / "src/stateframe/engine/kernel_witness_execution.py"
    with execution.open("a", encoding="utf-8") as stream:
        stream.write(EXECUTION_OBSERVER)
    monkeypatch.setattr(enginecheck, "ROOT", package_root)

    scenario = _scenario(tmp_path, [
        EXTRACTION,
        PUBLIC_CHECK,
        _step("str_replace", path="pkg/core.py", old_str="return a + b",
              new_str='if a < 0:\n        raise ValueError("negative operand")\n    return a + b'),
        AUTHOR,
        _step("read", path="pkg/core.py"),
        DONE,
        DONE,  # the first done is refused once by the open-obligations backstop
    ], starter="return a + b", obligations="off")
    trace = enginecheck.run(replace(scenario, switches={
        SWITCH: "on", "STATEFRAME_VISIBLE_NO_BREAK": "off",
    }), tmp_path / "decoupled")
    assert trace.exit_code == 0, trace.output
    assert [row["outcome"] for row in _events(trace, "spec_obligations_extract")] == ["model"]
    assert not _events(trace, "spec_obligation_ledger_event")
    assert not any(
        tool["function"]["name"] == "obligations"
        for request in trace.request_json for tool in request.get("tools", [])
    )
    assert b"[STATE: OPEN SPEC OBLIGATIONS]" not in b"".join(trace.requests)

    start, = _events(trace, "witness_authoring_started")
    passes = [row for row in _events(trace, "check_receipt") if row["outcome"] == "PASS"]
    assert passes[0]["revision"] != start["revision"]
    changed_pass = next(row for row in passes if row["revision"] != passes[0]["revision"])
    assert changed_pass["revision"] == start["revision"]
    assert passes[0]["sequence"] < changed_pass["sequence"] < start["sequence"]
    author, = _events(trace, "blind_witness_author_request")
    executions = _events(trace, "fixture_witness_step")
    # The open O1 witness makes the one-time backstop refuse the first done, which costs one more step.
    assert len(_events(trace, "done_refused_open_obligations")) == 1
    assert len(executions) == 3
    assert trace.events.index(start) < trace.events.index(author) < trace.events.index(executions[0])

    delivered, = _events(trace, "witness_red_delivered")
    assert delivered["obligation_id"] == "O1"
    assert any(b"[generated check, failing]" in raw and b"negative operand" in raw
               for raw in trace.requests)
    first_done, second_done = _events(trace, "witness_done_open")
    for at_done in (first_done, second_done):
        assert at_done["open_ids"] == ["O1"]
        assert at_done["pending_reds"] == []
    assert b"blind acceptance witnesses are incomplete" not in b"".join(trace.requests)
    assert json.loads((trace.run_dir / "engine-result.json").read_text())["result"]["result"] == "SUBMITTED"


@pytest.mark.host_sandbox
def test_decoupled_off_is_inert_and_obligations_take_precedence(tmp_path):
    scenario = _scenario(tmp_path, [
        EXTRACTION,
        AUTHOR,
        _step("str_replace", path="pkg/core.py", old_str="return a - b", new_str="return a + b"),
        PUBLIC_CHECK,
        DONE,
    ], starter="return a - b", obligations="on")
    off = enginecheck.run(replace(scenario, switches={SWITCH: "off"}), tmp_path / "off")
    ignored = enginecheck.run(replace(scenario, switches={SWITCH: "on"}), tmp_path / "ignored")
    assert off.exit_code == ignored.exit_code == 0, off.output + ignored.output
    assert off.requests == ignored.requests
    assert _events(off, "blind_witness_authored")
    assert _events(off, "spec_obligation_ledger_event")
    assert not {row.get("kind") for row in off.events} & NEW_EVENTS
    ignored_event, = _events(ignored, "witness_decoupled_ignored")
    assert ignored_event["reason"] == "spec obligations on"
    assert not _events(ignored, "witness_authoring_started")
    assert not _events(ignored, "witness_done_open")


@pytest.mark.host_sandbox
def test_solver_sees_a_visible_regression_during_witness_repair(tmp_path):
    initial = "return a + b"
    partial = 'if a < 0:\n        raise ValueError("negative operand")\n    return a + b'
    regression = "if a < 0:\n        return a + b\n    return a - b"
    scenario = _scenario(tmp_path, [
        EXTRACTION,
        PUBLIC_CHECK,
        _step("str_replace", path="pkg/core.py", old_str=initial, new_str=partial),
        PUBLIC_CHECK,
        AUTHOR,
        _step("str_replace", path="pkg/core.py", old_str=partial, new_str=regression),
        _step("str_replace", path="pkg/core.py", old_str=regression, new_str="return b + a"),
        PUBLIC_CHECK,
        DONE,
    ], starter=initial, obligations="off", profile_switches={"STATEFRAME_HOST_AUTOPILOT": "off"})
    trace = enginecheck.run(
        replace(scenario, switches={SWITCH: "on", "STATEFRAME_TESTMAKER": "on"}), tmp_path / "repair")
    assert trace.exit_code == 0, trace.output
    visible = [row for row in _events(trace, "witness_executed") if row.get("source") == "visible_regression"]
    assert [(row["node_id"], row["outcome"]) for row in visible] == [
        ("tests/test_core.py::test_add", "product_red"), ("tests/test_core.py::test_add", "pass"),
    ]
    delivered, = [row for row in _events(trace, "witness_red_delivered") if row["obligation_id"] == "visible"]
    assert delivered["receipt_id"] == visible[0]["receipt_id"]
    assert any(b"FAIL now (regression):\\ntests/test_core.py::test_add" in raw for raw in trace.requests)
    assert not _events(trace, "witness_done_open")[-1]["pending_reds"]


def test_visible_repair_check_caches_pass_and_failure_per_revision(tmp_path, monkeypatch):
    from stateframe.engine.probes import react_repair

    calls = []
    binding = {"product_revision": "one", "test_harness_revision": "original"}
    runtime = SimpleNamespace(
        owner=SimpleNamespace(f2p_ids=["tests/test_core.py"]),
        required_public_selectors=lambda: ["tests/test_other.py"],
        binding=lambda: dict(binding),
    )
    task = {"rel": "pkg/core.py"}

    def run_public(root, fn, selectors, rel_hint, *, row):
        calls.append((root, fn, tuple(selectors), rel_hint, row))
        return "", (0 if binding["test_harness_revision"] == "original" else 1,)

    monkeypatch.setattr(react_repair, "run_tests_for_selectors", run_public)
    state = {}

    def verify():
        return react_repair._check_witness_repair_public(runtime, state, tmp_path, "fixture", task)

    assert verify() and verify()
    binding["test_harness_revision"] = "changed"
    assert not verify() and not verify()
    binding["test_harness_revision"] = "original"
    assert verify()
    assert calls == [(tmp_path, "fixture", ("tests/test_core.py",), "pkg/core.py", task)] * 2


@pytest.mark.host_sandbox
def test_full_suite_result_lists_failing_generated_checks_compactly(tmp_path):
    scenario = _scenario(tmp_path, [
        EXTRACTION,
        PUBLIC_CHECK,
        _step("str_replace", path="pkg/core.py", old_str="return a + b",
              new_str='if a < 0:\n        raise ValueError("negative operand")\n    return a + b'),
        AUTHOR,
        _step("run_tests", target="tests"),
        _step("read", path="pkg/core.py"),
        DONE,
    ], starter="return a + b", obligations="off")
    trace = enginecheck.run(replace(scenario, switches={SWITCH: "on"}), tmp_path / "decoupled")
    assert trace.exit_code == 0, trace.output
    wire = b"".join(trace.requests).decode("utf-8", "replace").replace("\\n", "\n")
    assert "Generated checks failing on this tree: 1" in wire
    assert "FAIL tests/_witness/test_W_O1.py::test_O1_negative" in wire
    assert "negative operand" in wire
