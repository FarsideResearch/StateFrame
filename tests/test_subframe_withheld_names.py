"""A subframe is not told about a file it may not read: not by suggestion, note, summary or search."""
import hashlib
import json
from types import SimpleNamespace

import kernel_check_permits
import kernel_original_tests
import kernel_unit_policy
from kernel_parallel_records import CheckRecipe, ParallelLimits, UnitContract, UnitSpec
from kernel_pilot import ACTIVE_RUNTIME
from kernel_unit_policy import UnitPolicy, run_frozen_check
from probes import react_repair

_VISIBLE = ("pkg/pricing.py", "tests/test_a.py")
_HIDDEN = ("pkg/pricing_rules.py", "tests/test_vault.py")


def _policy():
    recipe = CheckRecipe(("tests/test_a.py",), ("tests/test_a.py::test_value",), "pytest")
    contract = UnitContract("a", "fix a", ("pkg/pricing.py",), (), (), (), (), (), recipe)
    return UnitPolicy(UnitSpec("call", "a", "execution", "seed", contract, (), (), _VISIBLE,
                               _HIDDEN, "", 0, 0, "manifest", "policy", ParallelLimits()))


def _repo(tmp_path):
    root = tmp_path / "candidate"
    (root / "pkg").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "pkg/pricing.py").write_text("RATE = 1\n")
    (root / "pkg/pricing_rules.py").write_text("MARKER_WITHHELD = 1\n")
    for name in ("tests/test_a.py", "tests/test_vault.py"):
        (root / name).write_text("def test_value():\n    pass\n")
    return root


def test_missing_path_suggestions_never_name_a_withheld_file(tmp_path, monkeypatch):
    root = _repo(tmp_path)

    def check_of_a_missing_path():
        token = ACTIVE_RUNTIME.set(None)
        try:
            return str(react_repair._run_tests_impl(root, "apply", "pkg/pricing_rule.py"))
        finally:
            ACTIVE_RUNTIME.reset(token)

    # Without a subframe the withheld name is the closest match, so it is suggested.
    assert "Closest real paths: pkg/pricing_rules.py" in check_of_a_missing_path()

    monkeypatch.setattr(kernel_unit_policy, "active", _policy)
    refusal = check_of_a_missing_path()
    assert "Closest real paths: pkg/pricing.py" in refusal
    assert "pricing_rules" not in refusal


def test_search_returns_no_line_from_a_withheld_file(tmp_path):
    page = _policy().search_visible(_repo(tmp_path), "MARKER_WITHHELD|RATE")

    assert "pkg/pricing.py:1:RATE = 1" in page.text
    assert "MARKER_WITHHELD =" not in page.text and "pricing_rules" not in page.text


def test_check_summary_withholds_the_node_id_of_a_withheld_test():
    shown = _policy().project_check_output(
        "pytest exit 1\nFAILED tests/test_vault.py::test_value - boom\n"
        "FAILED tests/test_a.py::test_value\n2 failed", "pytest")

    assert "test_vault" not in shown
    assert "FAILED [node id withheld]" in shown and "FAILED tests/test_a.py::test_value" in shown


def test_contested_original_note_never_names_a_withheld_test(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    parent = tmp_path / "parent"
    (parent / "tests").mkdir(parents=True)
    hashes = {}
    for name in ("tests/test_a.py", "tests/test_vault.py"):
        raw = b"def test_value():\n    assert False\n"
        (parent / name).write_bytes(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(kernel_original_tests, "_parent", parent)
    monkeypatch.setattr(kernel_check_permits, "_installed", (tmp_path / "permits", 1))
    events = []
    runtime = SimpleNamespace(
        owner=SimpleNamespace(task_row={"original_test_hashes": hashes, "protect_tests": "off"}),
        journal=SimpleNamespace(emit=lambda kind, **fields: events.append((kind, fields))))
    token = ACTIVE_RUNTIME.set(runtime)
    try:
        receipt = run_frozen_check(
            _policy(), root, evidence_dir=tmp_path / "evidence",
            execute=lambda clone, selector: ("pytest exit 1\nFAILED tests/test_vault.py::test_value\n"
                                             "FAILED tests/test_a.py::test_value\n2 failed"))
    finally:
        ACTIVE_RUNTIME.reset(token)

    assert receipt.status == "FAIL"
    assert "contested original tests/test_a.py" in receipt.projected_observation
    assert "test_vault" not in receipt.projected_observation
    notes = kernel_original_tests.contested_notices_for_request(runtime, "r1")
    assert notes and "test_vault" not in json.dumps([notes, events])
