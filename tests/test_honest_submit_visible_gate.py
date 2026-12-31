"""Submission authority exercised against real, task-linked pytest cases."""
import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

import kernel_done_is_submit_authority as submit
from kernel_done_acceptance import done_accepted

pytestmark = pytest.mark.host_sandbox

CASE = "test_feature.py::test_reservation"
TEST = """from ledger import QuotaLedger

def test_reservation():
    ledger = QuotaLedger()
    assert ledger.reserve(2) == 3
"""
BAD = "class QuotaLedger:\n    pass\n"
DIRECT = "class QuotaLedger:\n    def reserve(self, amount): return 5 - amount\n"
INHERITED = DIRECT.replace("class QuotaLedger:", "class Base:") + "class QuotaLedger(Base): pass\n"
DELEGATED = DIRECT.replace("class QuotaLedger:", "class Backend:") + """
class QuotaLedger:
    def __getattr__(self, name): return getattr(Backend(), name)
"""


def prepare(root, *, designated=(CASE,), brief="", source=TEST):
    from kernel_required_tests import pin_visible_cases

    root.mkdir(exist_ok=True)
    (root / "ledger.py").write_text(BAD)
    (root / "test_feature.py").write_text(source)
    (root / "test_legacy.py").write_text(
        "import pytest\n@pytest.mark.parametrize('i', range(43))\ndef test_legacy(i): assert i >= 0\n")
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    row = {"visible_acceptance_cases": list(designated), "msg": brief,
           "public_tests": {"test_feature.py": source}, "public_check_paths": ["test_feature.py"]}
    pin_visible_cases(runtime, root, row)
    return runtime


def done(runtime):
    return submit.request_submission(runtime, source="model")


@pytest.mark.parametrize("repair", [DIRECT, INHERITED, DELEGATED, DIRECT, INHERITED, DELEGATED, DIRECT, DIRECT],
                         ids=("direct-1", "inherited-1", "delegated-1", "direct-2",
                              "inherited-2", "delegated-2", "direct-3", "direct-4"))
def test_baseline_red_after_43_legacy_passes_then_single_file_repair(tmp_path, repair):
    runtime = prepare(tmp_path)
    legacy = subprocess.run([sys.executable, "-m", "pytest", "-q", "test_legacy.py"],
                            cwd=tmp_path, capture_output=True, text=True)
    assert legacy.returncode == 0 and "43 passed" in legacy.stdout
    (tmp_path / "ledger.py").write_text(BAD + "# partial product edit\n")
    refusal = done(runtime)
    assert not refusal.accepted and not done_accepted(runtime) and not submit.submission_pending(runtime)
    assert CASE in refusal.refusal_detail and "reserve" in refusal.refusal_detail
    assert "AttributeError" in refusal.refusal_detail
    (tmp_path / "ledger.py").write_text(repair)
    assert done(runtime).accepted and done_accepted(runtime)
    seal = submit.capture_and_seal(runtime, destination=tmp_path.parent / "sealed", task_id="quota",
                                   sources={"ledger.py": repair}, parent_sources={"ledger.py": BAD})
    assert seal.artifact_digest == submit.artifact_digest({"ledger.py": repair})


@pytest.mark.parametrize("change", ["edited", "deleted", "deselected"])
def test_case_integrity_even_after_green_pending(tmp_path, change):
    runtime = prepare(tmp_path)
    (tmp_path / "ledger.py").write_text(DIRECT)
    assert done(runtime).accepted
    path = tmp_path / "test_feature.py"
    if change == "deleted":
        path.unlink()
    elif change == "edited":
        path.write_text("def test_reservation(): pass\n")
    else:
        (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = -k never_matches\n")
    refusal = done(runtime)
    assert not refusal.accepted and not done_accepted(runtime)
    assert CASE in refusal.refusal_detail and change in refusal.refusal_detail


def test_same_bytes_reuse_host_receipt(tmp_path, monkeypatch):
    import kernel_required_tests as checks

    runtime = prepare(tmp_path)
    calls = []
    run = checks.run_visible_pytest

    def counted(*args, **kwargs):
        calls.append(1)
        return run(*args, **kwargs)

    monkeypatch.setattr(checks, "run_visible_pytest", counted)
    first = done(runtime)
    assert not first.accepted
    (tmp_path / "ledger.py").write_text(BAD)
    assert done(runtime) == first and len(calls) == 1
    (tmp_path / "ledger.py").write_text(DIRECT.replace("5 - amount", "4 - amount"))
    detail = done(runtime).refusal_detail
    assert CASE in detail and "reserve" in detail and "2 == 3" in detail and len(calls) == 2


def test_capture_requires_identical_checked_artifact(tmp_path):
    runtime = prepare(tmp_path)
    (tmp_path / "ledger.py").write_text(DIRECT)
    assert done(runtime).accepted
    with pytest.raises(submit.DoneCaptureError):
        submit.capture_and_seal(runtime, destination=tmp_path.parent / "stale", task_id="quota",
                                sources={"ledger.py": BAD}, parent_sources={"ledger.py": BAD})
    assert not done_accepted(runtime)


def test_unrunnable_required_case_is_unverified(tmp_path):
    runtime = prepare(tmp_path, source=TEST.replace("test_reservation()", "test_reservation(missing_fixture)"))
    refusal = done(runtime)
    assert not refusal.accepted and "unverified" in refusal.refusal_detail
    assert "missing_fixture" in refusal.refusal_detail


def test_required_public_api_selects_applicable_case(tmp_path):
    runtime = prepare(tmp_path, designated=(), brief="Implement QuotaLedger.reserve.")
    refusal = done(runtime)
    assert not refusal.accepted and CASE in refusal.refusal_detail
    (tmp_path / "ledger.py").write_text(DELEGATED)
    assert done(runtime).accepted


def test_task_can_designate_a_parametrized_file_and_pin_each_node(tmp_path):
    source = TEST.replace("def test_reservation():", "import pytest\n@pytest.mark.parametrize('n',[1,2])\ndef test_reservation(n):")
    runtime = prepare(tmp_path, designated=(), brief="Pass test_feature.py.", source=source)
    (tmp_path / "ledger.py").write_text(DIRECT)
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = -k [1]\n")
    refusal = done(runtime)
    assert not refusal.accepted and CASE + "[2]" in refusal.refusal_detail


def test_no_designation_or_bound_receiver_preserves_base_bytes(tmp_path):
    source = TEST.replace("ledger = QuotaLedger()", "ledger = object()")
    runtime = prepare(tmp_path, designated=(), brief="Implement QuotaLedger.reserve.", source=source)
    # Exact pending model reply from 391e0f0b.
    assert json.dumps(done(runtime).to_dict(), separators=(",", ":")).encode() == (
        b'{"outcome":"SUBMIT_PENDING","accepted":true,"source":"model","label":"submitted"}')
    assert done_accepted(runtime)


@pytest.mark.skipif(sys.platform != "linux", reason="scripted CLI uses Linux abstract sockets")
def test_scripted_cli_repairs_visible_failure(tmp_path, monkeypatch):
    from test_green_partial_done_continues_on_same_candidate import DONE, _engine_result, _events, _run, step

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "ledger.py").write_text(BAD)
    (repo / "test_feature.py").write_text(TEST)
    (repo / "test_legacy.py").write_text("def test_legacy(): assert True\n")
    monkeypatch.setenv("STATEFRAME_HONEST_SUBMIT_VISIBLE_GATE", "on")
    result, run, script = _run(
        tmp_path, [step("str_replace", path="ledger.py", old_str="pass", new_str="value = 5"),
                   step("run_tests", target="test_legacy.py"), DONE,
                   step("str_replace", path="ledger.py", old_str="value = 5",
                        new_str="def reserve(self, amount): return 5 - amount"), DONE],
        switch="off", task="Implement QuotaLedger.reserve.",
        flags=("--edit", "ledger.py", "--check", "test_legacy.py",
               "--test-cmd", "python -m pytest -q test_legacy.py"), repo=repo)
    assert result.returncode == 0, result.stdout + result.stderr
    script.assert_consumed()
    assert _engine_result(run)["result"] == "SUBMITTED"
    assert CASE in str(script.requests[3]["messages"]) and "AttributeError" in str(script.requests[3]["messages"])
    assert [row["kind"] for row in _events(run) if row["kind"] in {
        "visible_case_receipt", "done_submit_requested", "done_sealed"}] == [
            "visible_case_receipt", "visible_case_receipt", "done_submit_requested", "done_sealed"]


@pytest.mark.skipif(sys.platform != "linux", reason="scripted CLI uses Linux abstract sockets")
def test_no_designated_case_wire_parity(tmp_path, tmp_path_factory, monkeypatch):
    from test_green_partial_done_continues_on_same_candidate import (
        DONE, EDIT_A, PARITY_BASELINE, ROOT, _engine_result, _run, baseline_off_switch,
    )
    from tools.pinned_tree import pinned_tree

    sequences = []
    baseline = pinned_tree(PARITY_BASELINE, tmp_path_factory) / "src"
    for name, source in [("base", baseline), ("gate", ROOT / "src")]:
        case = tmp_path / name
        case.mkdir()
        monkeypatch.delenv("STATEFRAME_HONEST_SUBMIT_VISIBLE_GATE", raising=False)
        if name == "gate":
            monkeypatch.setenv("STATEFRAME_HONEST_SUBMIT_VISIBLE_GATE", "on")
        result, run, script = _run(case, [EDIT_A, DONE], source_root=source,
                                   profile_source=baseline, switch="off" if name == "gate" else baseline_off_switch(baseline))
        assert result.returncode == 0, result.stdout + result.stderr
        script.assert_consumed()
        assert _engine_result(run)["result"] == "SUBMITTED"
        sequences.append([p.read_bytes() for p in sorted((run / "wire").glob("*.request.json"))])
    assert sequences[0] and sequences[0] == sequences[1]


@pytest.mark.parametrize("designated,brief", [
    ((), "QuotaLedger.reserve must return the balance."),
    ((CASE,), "Fix the reservation balance."),
])
def test_fixture_receiver_and_separate_assertion(tmp_path, designated, brief):
    source = """from ledger import QuotaLedger
import pytest

@pytest.fixture
def ledger():
    return QuotaLedger()

def test_reservation(ledger):
    remaining = ledger.reserve(2)
    assert remaining == 3
"""
    runtime = prepare(tmp_path, designated=designated, brief=brief, source=source)
    first = done(runtime)
    assert not first.accepted and "ledger.reserve(2)" in first.refusal_detail
    (tmp_path / "ledger.py").write_text(DIRECT.replace("5 - amount", "9"))
    failure = done(runtime)
    assert not failure.accepted and "ledger.reserve(2)" in failure.refusal_detail and "9 == 3" in failure.refusal_detail


def test_done_checks_submission_overlay_before_pending(tmp_path):
    runtime = prepare(tmp_path)
    (tmp_path / "ledger.py").write_text(DIRECT)
    runtime._visible_submission_sources = lambda: {"ledger.py": BAD}
    refusal = done(runtime)
    assert not refusal.accepted and not done_accepted(runtime)
    assert CASE in refusal.refusal_detail and "AttributeError" in refusal.refusal_detail


def test_submission_tombstone_runs_as_candidate_overlay(tmp_path):
    runtime = prepare(tmp_path)
    (tmp_path / "ledger.py").write_text(DIRECT)
    (tmp_path / "unused.txt").write_text("parent file removed by candidate")
    runtime._visible_submission_sources = lambda: {"ledger.py": DIRECT, "unused.txt": None}

    result = done(runtime)

    assert result.accepted, result.refusal_detail


def test_direct_seal_cannot_skip_pending_gate(tmp_path):
    runtime = prepare(tmp_path)
    with pytest.raises(submit.DoneCaptureError, match="visible cases"):
        submit.seal_submission(runtime, source="host", artifact_digest_value=submit.artifact_digest({"ledger.py": BAD}),
                               label="submitted")
    assert not done_accepted(runtime)


def test_factory_result_is_the_receiver(tmp_path):
    from kernel_required_tests import pin_visible_cases

    source = TEST.replace("    ledger = QuotaLedger()\n    assert ledger.reserve", "    assert QuotaLedger().reserve")
    runtime = prepare(tmp_path, designated=(), brief="", source=source)
    (tmp_path / "ledger.py").write_text("class QuotaLedger:\n    def __new__(cls): return object()\n")
    pin_visible_cases(runtime, tmp_path, {"msg": "Implement QuotaLedger.reserve.", "public_tests": {"test_feature.py": source}})
    assert done(runtime).accepted


def test_direct_constructor_call_return_value(tmp_path):
    source = TEST.replace("    ledger = QuotaLedger()\n    assert ledger.reserve", "    assert QuotaLedger().reserve")
    runtime = prepare(tmp_path, designated=(), brief="Implement QuotaLedger.reserve.", source=source)
    assert not done(runtime).accepted
    (tmp_path / "ledger.py").write_text(DIRECT.replace("5 - amount", "99"))
    assert "99 == 3" in done(runtime).refusal_detail


def test_legacy_completion_does_not_accept_visible_red(tmp_path):
    from kernel_stateframe_runtime import StateFrameRuntime
    from kernel_verdict import CompletionBasis

    runtime = prepare(tmp_path)
    runtime.stateframe_done_is_submit_mode = "off"
    runtime._completion_basis = lambda: CompletionBasis.capture("done", {})
    decision = StateFrameRuntime.completion_decision(runtime, admissible=True)
    assert not decision.accepted and CASE in decision.detail


def test_pinned_fixture_cannot_weaken_assertion(tmp_path):
    fixture = tmp_path / "conftest.py"
    fixture.write_text("import pytest\n@pytest.fixture\ndef expected(): return 3\n")
    source = TEST.replace("test_reservation()", "test_reservation(expected)").replace("== 3", "== expected")
    runtime = prepare(tmp_path, source=source)
    (tmp_path / "ledger.py").write_text(DIRECT.replace("5 - amount", "99"))
    fixture.write_text(fixture.read_text().replace("return 3", "return 99"))
    refusal = done(runtime)
    assert not refusal.accepted and CASE in refusal.refusal_detail and "conftest.py" in refusal.refusal_detail


def test_fail_fast_baseline_still_pins_selected_nodes(tmp_path):
    from kernel_required_tests import pin_visible_cases

    runtime = prepare(tmp_path, designated=())
    pin_visible_cases(runtime, tmp_path, {
        "visible_collection_args": ["-x", "-k", "reservation"],
        "public_tests": {"test_feature.py": TEST},
    })
    assert runtime._visible_cases.nodes == (CASE,)
    assert not done(runtime).accepted
    (tmp_path / "ledger.py").write_text(DIRECT)
    assert done(runtime).accepted


def test_worker_projection_keeps_visible_gate_inputs(tmp_path):
    from kernel_information_policy import InformationPolicy
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    root.mkdir()
    (root / "ledger.py").write_text(BAD)
    (root / "test_feature.py").write_text(TEST)
    row = {"msg": "Fix discount arithmetic", "visible_acceptance_cases": [CASE],
           "visible_collection_args": ["-k", "reservation"],
           "information_policy": {"information_policy_version": "information-policy/1",
                                  "initial_oracle_symptom": "OFF",
                                  "live_grader_feedback": "FINAL_ONLY",
                                  "target_disclosure": "FILE_AND_SYMBOL"},
           "public_tests": {"test_feature.py": TEST}}
    worker_row = InformationPolicy(row).worker_row(row)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")

    pin_visible_cases(runtime, root, worker_row)

    assert runtime._visible_cases is not None and CASE in runtime._visible_cases.nodes


def test_case_data_read_is_pinned_even_if_candidate_includes_changed_input(tmp_path):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    root.mkdir()
    (root / "tickets.csv").write_text("id\n" + "\n".join(str(i) for i in range(8)) + "\n")
    product = """import csv
from pathlib import Path
def build_report():
    with open('tickets.csv', newline='') as stream:
        count = sum(1 for _ in csv.DictReader(stream))
    Path('report.md').write_text(str(count))
    return count
"""
    test_source = """import csv
from report import build_report
def test_report_count_uses_ticket_input():
    with open('tickets.csv', newline='') as stream:
        expected = sum(1 for _ in csv.DictReader(stream))
    assert build_report() == expected
"""
    (root / "report.py").write_text(product)
    (root / "test_report.py").write_text(test_source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    row = {"msg": "Build the ticket report", "visible_acceptance_cases": ["test_report.py::test_report_count_uses_ticket_input"],
           "public_tests": {"test_report.py": test_source}}
    pin_visible_cases(runtime, root, row)
    data = "id\n"
    (root / "tickets.csv").write_text(data)
    (root / "report.md").write_text("0")
    runtime._visible_submission_sources = lambda: {
        "report.py": product, "tickets.csv": data, "report.md": "0"}

    refusal = done(runtime)

    assert not refusal.accepted and "tickets.csv" in refusal.refusal_detail


def test_collection_failure_at_start_is_retried_on_repaired_candidate(tmp_path):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    root.mkdir()
    (root / "ledger.py").write_text("# QuotaLedger is the requested new public class\n")
    (root / "test_feature.py").write_text(TEST)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    pin_visible_cases(runtime, root, {"msg": "Implement QuotaLedger.reserve.",
                                      "visible_acceptance_cases": [CASE],
                                      "public_tests": {"test_feature.py": TEST}})
    (root / "ledger.py").write_text(DIRECT)

    result = done(runtime)

    assert result.accepted, result.refusal_detail


def test_api_case_blocked_before_required_call_is_kept_for_candidate_recheck(tmp_path):
    from kernel_required_tests import pin_visible_cases

    source = """from ledger import QuotaLedger
def test_reservation():
    ledger = QuotaLedger()
    assert ledger.balance() == 3
    assert ledger.reserve(2) == 1
"""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "ledger.py").write_text("class QuotaLedger:\n    def balance(self): return 0\n")
    (root / "test_feature.py").write_text(source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    pin_visible_cases(runtime, root, {"msg": "Implement QuotaLedger.reserve.", "public_tests": {"test_feature.py": source}})
    (root / "ledger.py").write_text("class QuotaLedger:\n    def balance(self): return 3\n")

    result = done(runtime)

    assert not result.accepted and CASE in result.refusal_detail and "reserve" in result.refusal_detail


def test_direct_imported_public_function_selects_its_case(tmp_path):
    from kernel_required_tests import pin_visible_cases

    source = """from shop.pricing import apply_discount
def test_quarter_off():
    assert apply_discount(80, 25) == 60
"""
    root = tmp_path / "repo"
    (root / "shop").mkdir(parents=True)
    (root / "shop/__init__.py").write_text("")
    (root / "shop/pricing.py").write_text("def apply_discount(price, percent): return price * percent / 100\n")
    (root / "test_pricing.py").write_text(source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    pin_visible_cases(runtime, root, {"msg": "Implement shop.pricing.apply_discount.",
                                      "public_tests": {"test_pricing.py": source}})

    assert runtime._visible_cases is not None and "test_pricing.py::test_quarter_off" in runtime._visible_cases.nodes
    refusal = done(runtime)
    assert not refusal.accepted and "apply_discount(80, 25)" in refusal.refusal_detail
    assert "20.0 == 60" in refusal.refusal_detail


def test_negative_task_clause_does_not_hide_required_api(tmp_path):
    runtime = prepare(tmp_path, designated=(),
                      brief="Implement QuotaLedger.reserve and do not mutate the balance on rejection.")

    assert runtime._visible_cases is not None and CASE in runtime._visible_cases.nodes


@pytest.mark.parametrize("is_public", [False, True])
def test_test_path_and_test_src_designate_public_case(tmp_path, is_public):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    root.mkdir()
    (root / "ledger.py").write_text(BAD)
    (root / "test_feature.py").write_text(TEST)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    row = {"msg": "Fix discount arithmetic", "test_path": "test_feature.py", "test_src": TEST}
    if is_public:
        row["test_src_public"] = True
    pin_visible_cases(runtime, root, row)

    cases = getattr(runtime, "_visible_cases", None)
    assert (cases is not None and CASE in cases.nodes) is is_public


def test_visible_gate_uses_declared_pytest_options(tmp_path):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    test_path = "examples/discount_bug/tests/test_pricing.py"
    (root / "examples/discount_bug/shop").mkdir(parents=True)
    (root / "examples/discount_bug/shop/__init__.py").write_text("")
    (root / "examples/discount_bug/shop/pricing.py").write_text(
        "def apply_discount(price, percent): return round(price * (100 - percent) / 100, 2)\n")
    source = "from shop.pricing import apply_discount\ndef test_quarter_off(): assert apply_discount(80, 25) == 60\n"
    (root / test_path).parent.mkdir(parents=True, exist_ok=True)
    (root / test_path).write_text(source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    pin_visible_cases(runtime, root, {"msg": "Fix discount arithmetic", "test_path": test_path,
                                      "test_src": source, "public_tests": {test_path: source},
                                      "public_check_paths": [test_path],
                                      "test_command": "python -m pytest -o pythonpath=examples/discount_bug " + test_path})

    assert runtime._visible_cases is not None and not runtime._visible_cases.pin_error
    assert done(runtime).accepted


def test_xdist_case_run_produces_gate_receipt(tmp_path):
    runtime = prepare(tmp_path)
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = -n 2\n")
    (tmp_path / "ledger.py").write_text(DIRECT)

    result = done(runtime)

    if "unrecognized arguments: -n" in result.refusal_detail:
        assert not result.accepted and "unverified" in result.refusal_detail
    else:
        assert result.accepted, result.refusal_detail


def test_unsubmitted_scratch_test_does_not_change_candidate_identity(tmp_path, monkeypatch):
    import kernel_required_tests as checks

    runtime = prepare(tmp_path)
    (tmp_path / "ledger.py").write_text(DIRECT)
    runtime._visible_submission_sources = lambda: {"ledger.py": DIRECT}
    calls = []
    run = checks.run_visible_pytest

    def counted(*args, **kwargs):
        calls.append(1)
        return run(*args, **kwargs)

    monkeypatch.setattr(checks, "run_visible_pytest", counted)
    first = done(runtime)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_repro.py").write_text("def test_scratch(): assert False\n")

    result = done(runtime)

    assert first.accepted and result.accepted, result.refusal_detail
    assert len(calls) == 1


def test_missing_required_output_is_a_product_failure_not_environment_error(tmp_path):
    source = """from pathlib import Path
def test_report_exists():
    assert Path('report/report.md').read_text() == '8'
"""
    runtime = prepare(tmp_path, designated=("test_feature.py::test_report_exists",), source=source)

    result = done(runtime)

    assert not result.accepted and "FileNotFoundError" in result.refusal_detail
    assert "unverified" not in result.refusal_detail


def test_external_oserror_is_unverified_not_a_product_failure(tmp_path):
    source = """from pathlib import Path
def test_environment_file_is_available():
    Path('/stateframe-visible-gate-missing-input.txt').read_text()
"""
    runtime = prepare(tmp_path, designated=("test_feature.py::test_environment_file_is_available",), source=source)

    result = done(runtime)

    assert not result.accepted and "unverified" in result.refusal_detail
    assert "FileNotFoundError" in result.refusal_detail


def test_visible_failure_detail_is_stable_across_full_replay(tmp_path):
    source = """from pathlib import Path
def test_report_exists():
    assert Path('report/report.md').read_text() == '8'
"""
    node = "test_feature.py::test_report_exists"
    first = prepare(tmp_path / "first", designated=(node,), source=source)
    second = prepare(tmp_path / "second", designated=(node,), source=source)

    first_detail = done(first).refusal_detail
    second_detail = done(second).refusal_detail

    assert first_detail == second_detail


def test_cli_task_row_keeps_declared_pytest_options_for_visible_gate(tmp_path):
    import hashlib
    from stateframe.task_row import build_row
    from stateframe.runner import _bind_visible_gate_task_metadata
    from stateframe.workcopy import WorkCopy
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    package = root / "examples/discount_bug/shop"
    tests = root / "examples/discount_bug/tests"
    package.mkdir(parents=True)
    tests.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    product = "def apply_discount(price, percent): return round(price * (100 - percent) / 100, 2)\n"
    test_path = "examples/discount_bug/tests/test_pricing.py"
    test_source = ("from shop.pricing import apply_discount\n"
                   "def test_quarter_off(): assert apply_discount(80, 25) == 60\n")
    (package / "pricing.py").write_text(product)
    (tests / "test_pricing.py").write_text(test_source)
    baseline = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }
    work = WorkCopy(root, root, baseline)
    command = ("python", "-m", "pytest", "-o", "pythonpath=examples/discount_bug", test_path)
    row = build_row(work, task="Fix discount arithmetic in shop/pricing.py",
                    checks=[test_path], target="examples/discount_bug/shop/pricing.py",
                    test_command=command)
    row["visible_acceptance_cases"] = [test_path]
    _bind_visible_gate_task_metadata(row, enabled=True, runner_kind="pytest", test_command=command)
    row_without_gate = {"files": {}}
    _bind_visible_gate_task_metadata(row_without_gate, enabled=False, runner_kind="pytest",
                                     test_command=command)
    assert "test_command" not in row_without_gate
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")

    pin_visible_cases(runtime, root, row)

    assert done(runtime).accepted


def test_autodiscovered_cli_test_is_not_an_acceptance_case_without_a_selector(tmp_path):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    root.mkdir()
    source = "def test_unrelated_legacy_failure(): assert False\n"
    (root / "tests").mkdir()
    (root / "tests/test_unrelated.py").write_text(source)
    (root / "README.md").write_text("old\n")
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    row = {"tier": "USER-REPO", "msg": "Update the README wording.",
           "test_path": "tests/test_unrelated.py", "test_src": source,
           "public_check_paths": ["tests/test_unrelated.py"],
           "public_tests": {"tests/test_unrelated.py": source},
           "test_file_paths": ["tests/test_unrelated.py"]}

    pin_visible_cases(runtime, root, row, original_test_paths=("tests/test_unrelated.py",))

    assert getattr(runtime, "_visible_cases", None) is None
    assert done(runtime).accepted


def test_file_designation_survives_initial_collection_failure(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    # The initial source imports a product class that does not exist, so pytest
    # can only pin the designated file until the model supplies the class.
    (tmp_path / "ledger.py").write_text("# QuotaLedger is the requested new public class\n")
    (tmp_path / "test_feature.py").write_text(TEST)

    from kernel_required_tests import pin_visible_cases
    runtime = SimpleNamespace(owner=SimpleNamespace(root=tmp_path), stateframe_done_is_submit_mode="on")
    pin_visible_cases(runtime, tmp_path, {"msg": "Fix the reservation test.",
                                          "visible_acceptance_cases": ["test_feature.py"],
                                          "public_tests": {"test_feature.py": TEST}})
    (tmp_path / "ledger.py").write_text(DIRECT)

    result = done(runtime)

    assert result.accepted, result.refusal_detail


def test_fail_fast_cli_selection_does_not_drop_required_api_cases(tmp_path):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    root.mkdir()
    discount = "from shop.pricing import apply_discount\ndef test_discount(): assert apply_discount(80, 25) == 60\n"
    tax = "from shop.tax import calculate_tax\ndef test_calculate_tax(): assert calculate_tax(100, 10) == 10\n"
    (root / "shop").mkdir()
    (root / "shop/__init__.py").write_text("")
    (root / "shop/pricing.py").write_text("def apply_discount(price, percent): return round(price * (100-percent)/100, 2)\n")
    (root / "shop/tax.py").write_text("def calculate_tax(amount, rate): return amount * rate\n")
    (root / "tests").mkdir()
    (root / "tests/test_discount.py").write_text(discount)
    (root / "tests/test_tax.py").write_text(tax)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    row = {"msg": "Implement shop.pricing.apply_discount. Implement shop.tax.calculate_tax.",
           "visible_acceptance_cases": ["tests/test_discount.py::test_discount"],
           "visible_collection_args": ["-x", "tests/test_discount.py"],
           "public_tests": {"tests/test_discount.py": discount, "tests/test_tax.py": tax}}
    pin_visible_cases(runtime, root, row)

    result = done(runtime)

    assert not result.accepted and "calculate_tax" in result.refusal_detail


def test_wrong_signature_direct_public_function_call_is_reported(tmp_path):
    source = "from shop.pricing import apply_discount\ndef test_quarter_off(): assert apply_discount(80, 25) == 60\n"
    runtime = prepare(tmp_path, designated=(), brief="Implement shop.pricing.apply_discount.", source=source)
    (tmp_path / "shop").mkdir()
    (tmp_path / "shop/__init__.py").write_text("")
    (tmp_path / "shop/pricing.py").write_text("def apply_discount(price): return price\n")
    from kernel_required_tests import pin_visible_cases
    pin_visible_cases(runtime, tmp_path, {"msg": "Implement shop.pricing.apply_discount.",
                                          "public_tests": {"test_feature.py": source}})

    refusal = done(runtime)

    assert not refusal.accepted
    assert "apply_discount(80, 25)" in refusal.refusal_detail and "TypeError" in refusal.refusal_detail


def test_wrong_module_receiver_is_not_an_api_witness(tmp_path):
    source = "from old_ledger import QuotaLedger\ndef test_reservation(): assert QuotaLedger().reserve(2) == 3\n"
    runtime = prepare(tmp_path, designated=(), brief="Implement new_ledger.QuotaLedger.reserve.", source=source)
    (tmp_path / "old_ledger.py").write_text("class QuotaLedger: pass\n")
    from kernel_required_tests import pin_visible_cases
    pin_visible_cases(runtime, tmp_path, {"msg": "Implement new_ledger.QuotaLedger.reserve.",
                                          "public_tests": {"test_feature.py": source}})

    assert done(runtime).accepted


def test_explicitly_excluded_api_does_not_veto_documentation_task(tmp_path):
    source = "from shop.pricing import apply_discount\ndef test_quarter_off(): assert apply_discount(80, 25) == 60\n"
    runtime = prepare(tmp_path, designated=(),
                      brief="Do not implement shop.pricing.apply_discount. Update the README.",
                      source=source)
    (tmp_path / "shop").mkdir()
    (tmp_path / "shop/__init__.py").write_text("")
    (tmp_path / "shop/pricing.py").write_text("def apply_discount(price, percent): return price * percent / 100\n")
    (tmp_path / "README.md").write_text("old\n")
    from kernel_required_tests import pin_visible_cases
    pin_visible_cases(runtime, tmp_path, {"msg": "Do not implement shop.pricing.apply_discount. Update the README.",
                                          "public_tests": {"test_feature.py": source}})

    assert getattr(runtime, "_visible_cases", None) is None
    assert done(runtime).accepted


def test_module_import_time_case_input_is_pinned(tmp_path):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    root.mkdir()
    (root / "input").mkdir()
    (root / "input/tickets.csv").write_text("id\n1\n2\n")
    product = "def count_tickets(): return 0\n"
    source = ("from pathlib import Path\n"
              "INPUT_PATH = Path(__file__).parent / 'input' / 'tickets.csv'\n"
              "EXPECTED = len(INPUT_PATH.read_text().splitlines()) - 1\n"
              "from report import count_tickets\n"
              "def test_ticket_count(): assert count_tickets() == EXPECTED\n")
    (root / "report.py").write_text(product)
    (root / "test_feature.py").write_text(source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    pin_visible_cases(runtime, root, {"msg": "Build the ticket report.",
                                      "visible_acceptance_cases": ["test_feature.py::test_ticket_count"],
                                      "public_tests": {"test_feature.py": source}})
    changed = "id\n"
    (root / "input/tickets.csv").write_text(changed)
    runtime._visible_submission_sources = lambda: {"report.py": product, "input/tickets.csv": changed}

    refusal = done(runtime)

    assert not refusal.accepted and "tickets.csv" in refusal.refusal_detail


def test_product_markdown_read_by_case_can_be_repaired(tmp_path):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    root.mkdir()
    (root / "report").mkdir()
    (root / "report/report.md").write_text("incorrect\n")
    source = "from pathlib import Path\ndef test_report(): assert Path('report/report.md').read_text() == 'correct\\n'\n"
    (root / "test_feature.py").write_text(source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    pin_visible_cases(runtime, root, {"msg": "Correct report/report.md.",
                                      "visible_acceptance_cases": ["test_feature.py::test_report"],
                                      "public_tests": {"test_feature.py": source},
                                      "files": {"report/report.md": {"parent_src": "incorrect\\n"}}})
    (root / "report/report.md").write_text("correct\n")
    runtime._visible_submission_sources = lambda: {"report/report.md": "correct\n"}

    result = done(runtime)

    assert result.accepted, result.refusal_detail


def test_xdist_api_failure_produces_a_product_refusal(tmp_path):
    source = "from shop.pricing import apply_discount\ndef test_quarter_off(): assert apply_discount(80, 25) == 60\n"
    runtime = prepare(tmp_path, designated=(), brief="Implement shop.pricing.apply_discount.", source=source)
    (tmp_path / "shop").mkdir()
    (tmp_path / "shop/__init__.py").write_text("")
    (tmp_path / "shop/pricing.py").write_text("def apply_discount(price, percent): return price * percent / 100\n")
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = -n 2\n")
    from kernel_required_tests import pin_visible_cases
    pin_visible_cases(runtime, tmp_path, {"msg": "Implement shop.pricing.apply_discount.",
                                          "public_tests": {"test_feature.py": source}})

    refusal = done(runtime)

    if "unrecognized arguments: -n" in refusal.refusal_detail:
        assert not refusal.accepted and "unverified" in refusal.refusal_detail
        return
    assert not refusal.accepted and "apply_discount(80, 25)" in refusal.refusal_detail
    assert "TypeError" not in refusal.refusal_detail


def test_controller_api_failure_report_accepts_full_site_record(tmp_path):
    import ast
    import linecache
    import os
    import pytest
    import kernel_required_tests as checks

    source_line = "def test_quarter_off(): assert apply_discount(80, 25) == 60\n"
    test_file = tmp_path / "test_pricing.py"
    test_file.write_text(source_line)
    node = os.path.relpath(test_file, os.getcwd()) + "::test_quarter_off"
    site = (1, source_line.index("apply_discount"), (1, len(source_line.rstrip())),
            "apply_discount", ("function:shop.pricing.apply_discount",), "",
            "apply_discount(80, 25)")
    tree = ast.parse(checks._VISIBLE_PLUGIN)
    report_class = next(item for item in tree.body
                        if isinstance(item, ast.ClassDef) and item.name == "Report")
    namespace = {"pytest": pytest, "linecache": linecache, "os": os, "sys": sys,
                 "re": __import__("re"), "product_error_text": lambda detail: True,
                 "api_sites": {node.split("[", 1)[0]: [site]},
                 "accesses": {}, "active_node": [None]}
    exec(compile(ast.Module(body=[report_class], type_ignores=[]), "visible-plugin-test", "exec"), namespace)
    report_plugin = namespace["Report"]()
    report_plugin.config = SimpleNamespace(rootpath=tmp_path)
    node = report_plugin.identity("test_pricing.py::test_quarter_off", report_plugin.config)
    namespace["api_sites"] = {node.split("[", 1)[0]: [site]}
    report_plugin.nodes = []
    report_plugin.phases = {}
    report_plugin.calls = {}
    report_plugin.fixtures = {}
    file_location = SimpleNamespace(path=str(test_file), lineno=1)
    traceback = SimpleNamespace(reprentries=[SimpleNamespace(reprfileloc=file_location)])
    longrepr = SimpleNamespace(
        reprcrash=SimpleNamespace(message="TypeError: apply_discount() takes 1 positional argument but 2 were given"),
        reprtraceback=traceback,
    )
    report = SimpleNamespace(nodeid="test_pricing.py::test_quarter_off", when="call",
                             outcome="failed", failed=True, skipped=False, longrepr=longrepr,
                             user_properties=[("_stateframe_visible_api_call",
                                               "pricing.apply_discount(80, 25)")])

    report_plugin.pytest_runtest_logreport(report)

    assert report_plugin.calls[node] == "apply_discount(80, 25)"


def test_top_level_scratch_test_does_not_change_candidate_identity(tmp_path, monkeypatch):
    import kernel_required_tests as checks

    runtime = prepare(tmp_path)
    (tmp_path / "ledger.py").write_text(DIRECT)
    runtime._visible_submission_sources = lambda: {"ledger.py": DIRECT}
    calls = []
    run = checks.run_visible_pytest

    def counted(*args, **kwargs):
        calls.append(1)
        return run(*args, **kwargs)

    monkeypatch.setattr(checks, "run_visible_pytest", counted)
    first = done(runtime)
    (tmp_path / "test_repro.py").write_text("def test_scratch(): assert False\n")

    result = done(runtime)

    assert first.accepted and result.accepted, result.refusal_detail
    assert len(calls) == 1


def test_missing_executable_is_unverified_not_a_product_failure(tmp_path):
    source = "import subprocess\ndef test_environment_tool_exists(): subprocess.run(['stateframe-visible-gate-no-pandoc', '--version'], check=True)\n"
    runtime = prepare(tmp_path, designated=("test_feature.py::test_environment_tool_exists",), source=source)

    refusal = done(runtime)

    assert not refusal.accepted and "unverified" in refusal.refusal_detail
    assert "FileNotFoundError" in refusal.refusal_detail


def test_whole_repository_csv_is_pinned_even_when_listed_as_a_product_file(tmp_path):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    data_path = "examples/brief_to_report/input/tickets.csv"
    (root / "examples/brief_to_report/input").mkdir(parents=True)
    original = "id\n1\n2\n"
    (root / data_path).write_text(original)
    product = ("import csv\n"
               "def ticket_count():\n"
               f"    with open({data_path!r}, newline='') as stream:\n"
               "        return sum(1 for _ in csv.DictReader(stream))\n")
    test_source = ("import csv\n"
                   f"with open({data_path!r}, newline='') as stream:\n"
                   "    EXPECTED = sum(1 for _ in csv.DictReader(stream))\n"
                   "from report import ticket_count\n"
                   "def test_report_uses_ticket_input(): assert ticket_count() == EXPECTED\n")
    (root / "report.py").write_text(product)
    (root / "test_report.py").write_text(test_source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    row = {"msg": "Build a report from the tickets.",
           "visible_acceptance_cases": ["test_report.py::test_report_uses_ticket_input"],
           "public_tests": {"test_report.py": test_source},
           "files": {data_path: {"parent_src": original}, "report.py": {"parent_src": product}}}
    pin_visible_cases(runtime, root, row)

    changed = "id\n"
    (root / data_path).write_text(changed)
    (root / "report.py").write_text(product)
    runtime._visible_submission_sources = lambda: {data_path: changed, "report.py": product}

    refusal = done(runtime)

    assert not refusal.accepted and "tickets.csv" in refusal.refusal_detail


def test_declared_k_filter_does_not_hide_required_api_case(tmp_path):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    (root / "shop").mkdir(parents=True)
    (root / "shop/__init__.py").write_text("")
    product = ("def apply_discount(price, percent):\n"
               "    if not 0 <= percent <= 100: raise ValueError('percent')\n"
               "    return price * percent / 100\n")
    (root / "shop/pricing.py").write_text(product)
    source = ("import pytest\nfrom shop.pricing import apply_discount\n"
              "def test_quarter_off(): assert apply_discount(80, 25) == 60\n"
              "def test_rejects_out_of_range():\n"
              "    with pytest.raises(ValueError): apply_discount(80, 120)\n")
    (root / "test_pricing.py").write_text(source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    row = {"msg": "Implement shop.pricing.apply_discount.",
           "test_command": "pytest -k rejects_out_of_range",
           "public_tests": {"test_pricing.py": source}}
    pin_visible_cases(runtime, root, row)

    assert runtime._visible_cases is not None
    assert "test_pricing.py::test_quarter_off" in runtime._visible_cases.nodes
    refusal = done(runtime)

    assert not refusal.accepted and "apply_discount(80, 25)" in refusal.refusal_detail
    assert "20.0 == 60" in refusal.refusal_detail


def test_imported_module_alias_selects_required_api_case(tmp_path):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    (root / "shop").mkdir(parents=True)
    (root / "shop/__init__.py").write_text("")
    (root / "shop/pricing.py").write_text(
        "def apply_discount(price, percent): return price * percent / 100\n")
    source = ("import shop.pricing as pricing\n"
              "def test_quarter_off(): assert pricing.apply_discount(80, 25) == 60\n")
    (root / "test_pricing.py").write_text(source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    pin_visible_cases(runtime, root, {"msg": "Implement shop.pricing.apply_discount.",
                                      "public_tests": {"test_pricing.py": source}})

    assert runtime._visible_cases is not None
    assert "test_pricing.py::test_quarter_off" in runtime._visible_cases.nodes
    refusal = done(runtime)
    assert not refusal.accepted and "apply_discount(80, 25)" in refusal.refusal_detail


def _controller_report_for_source(tmp_path, source, api_site, *, report_line):
    import ast
    import linecache
    import os
    import pytest
    import kernel_required_tests as checks

    test_file = tmp_path / "test_pricing.py"
    test_file.write_text(source)
    tree = ast.parse(checks._VISIBLE_PLUGIN)
    report_class = next(item for item in tree.body
                        if isinstance(item, ast.ClassDef) and item.name == "Report")
    namespace = {"pytest": pytest, "linecache": linecache, "os": os, "sys": sys,
                 "re": __import__("re"), "product_error_text": lambda detail: True,
                 "api_sites": {}, "accesses": {}, "active_node": [None]}
    exec(compile(ast.Module(body=[report_class], type_ignores=[]), "visible-plugin-test", "exec"), namespace)
    report_plugin = namespace["Report"]()
    report_plugin.config = SimpleNamespace(rootpath=tmp_path)
    node = report_plugin.identity("test_pricing.py::test_quarter_off", report_plugin.config)
    namespace["api_sites"] = {node.split("[", 1)[0]: [api_site]}
    report_plugin.nodes = []
    report_plugin.phases = {}
    report_plugin.calls = {}
    report_plugin.fixtures = {}
    traceback = SimpleNamespace(reprentries=[SimpleNamespace(
        reprfileloc=SimpleNamespace(path=str(test_file), lineno=report_line))])
    longrepr = SimpleNamespace(
        reprcrash=SimpleNamespace(message="AttributeError: pricing has no attribute apply_discount"),
        reprtraceback=traceback)
    report = SimpleNamespace(nodeid="test_pricing.py::test_quarter_off", when="call",
                             outcome="failed", failed=True, skipped=False, longrepr=longrepr,
                             user_properties=[("_stateframe_visible_api_call",
                                               "pricing.apply_discount(80, 25)")])
    report_plugin.pytest_runtest_logreport(report)
    return report_plugin, node


def test_controller_uses_one_based_worker_line_for_failure_site(tmp_path):
    source = ("# heading\n"
              "def test_quarter_off():\n"
              "    assert pricing.apply_discount(80, 25) == 60\n"
              "\n")
    site = (3, 15, (3, 46), "apply_discount", ("function:shop.pricing.apply_discount",),
            "pricing", "pricing.apply_discount(80, 25)")

    report_plugin, node = _controller_report_for_source(tmp_path, source, site, report_line=3)

    assert report_plugin.phases[node]["call"][1] == "assert pricing.apply_discount(80, 25) == 60"


def test_xdist_controller_records_multiline_api_lookup_without_worker_call_map(tmp_path):
    source = ("# heading\n"
              "def test_quarter_off():\n"
              "    assert pricing.apply_discount(\n"
              "        80, 25\n"
              "    ) == 60\n")
    site = (3, 19, (5, 5), "apply_discount", ("function:shop.pricing.apply_discount",),
            "pricing", "pricing.apply_discount(80, 25)")

    report_plugin, node = _controller_report_for_source(tmp_path, source, site, report_line=3)

    assert report_plugin.calls[node] == "pricing.apply_discount(80, 25)"


def test_collection_failure_retries_declared_test_target_after_product_repair(tmp_path):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    (root / "shop").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "shop/__init__.py").write_text("")
    (root / "shop/tax.py").write_text("# calculate_tax will be added by the task\n")
    source = ("from shop.tax import calculate_tax\n"
              "def test_tax(): assert calculate_tax(100, 10) == 10\n")
    (root / "tests/test_tax.py").write_text(source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    pin_visible_cases(runtime, root, {"msg": "Run the tax test.",
                                      "test_command": "pytest tests/test_tax.py",
                                      "visible_collection_args": ["-k", "tax"],
                                      "public_tests": {"tests/test_tax.py": source}})
    assert runtime._visible_cases is not None
    assert "tests/test_tax.py" in runtime._visible_cases.nodes
    (root / "shop/tax.py").write_text("def calculate_tax(amount, rate): return amount * rate / 100\n")

    result = done(runtime)

    assert result.accepted, result.refusal_detail


@pytest.mark.parametrize("arguments", [["-q", "tests"], ["-q"], ["-x", "-rA", "--strict-markers", "tests"], []])
def test_done_is_accepted_once_code_that_could_not_be_imported_is_written(tmp_path, arguments):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    (root / "shop.py").write_text("# calculate_tax will be added by the task\n")
    source = "from shop import calculate_tax\ndef test_tax(): assert calculate_tax(100, 10) == 10\n"
    (root / "tests/test_tax.py").write_text(source)
    (root / "conftest.py").write_text("")
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    pin_visible_cases(runtime, root, {
        "msg": "Implement the module.", "test_command": ["python", "-m", "pytest", *arguments],
        "visible_collection_args": arguments, "public_tests": {"tests/test_tax.py": source}})

    (root / "shop.py").write_text("def calculate_tax(amount, rate): return amount\n")
    wrong = done(runtime)
    assert not wrong.accepted and "test_tax" in wrong.refusal_detail
    (root / "shop.py").write_text("def calculate_tax(amount, rate): return amount * rate / 100\n")
    result = done(runtime)
    assert result.accepted, result.refusal_detail
    assert runtime._visible_cases.nodes == ("tests/test_tax.py::test_tax",)


@pytest.mark.parametrize(("command", "options", "targets"), [
    ("python -m pytest -q tests", ("-q",), ("tests",)),
    ("pytest -vv --no-header tests unit", ("-vv", "--no-header"), ("tests", "unit")),
    ("pytest -k tax tests", ("-k", "tax"), ("tests",)),
    ("pytest --some-plugin-option value tests/a.py", ("--some-plugin-option", "value"), ("tests/a.py",)),
    *((f"pytest {option} tests", (option,), ("tests",)) for option in (
        "-qrA", "-vrA", "-kexpr", "-n4", "-pno:x", "-ca.ini", "-Werror", "--co", "--cov-branch", "--forked")),
    ("pytest -qk tax tests", ("-qk", "tax"), ("tests",)),
    ("pytest -r A -n 4 tests", ("-r", "A", "-n", "4"), ("tests",)),
])
def test_a_bare_directory_after_a_flag_is_a_target(command, options, targets):
    from kernel_required_tests import _pytest_command_parts

    assert _pytest_command_parts(command) == (options, targets)
@pytest.mark.parametrize(("arguments", "accepted"), [(["."], False), ([], True)])
def test_the_retry_keeps_the_declared_scope(tmp_path, arguments, accepted):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    sources = {"tests/test_unit.py": "from shop import price\ndef test_unit(): assert price() == 1\n",
               "integration/test_api.py": "from shop import price\ndef test_api(): assert price() == 2\n"}
    for path, source in sources.items():
        (root / path).parent.mkdir(parents=True)
        (root / path).write_text(source)
    (root / "pytest.ini").write_text("[pytest]\ntestpaths = tests\npythonpath = .\n")
    (root / "shop.py").write_text("")
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    pin_visible_cases(runtime, root, {
        "msg": "Implement the module.", "test_command": ["pytest", *arguments],
        "visible_collection_args": arguments, "public_tests": sources})
    (root / "shop.py").write_text("def price(): return 1\n")
    assert done(runtime).accepted is accepted


def _unimportable(tmp_path, sources, *, command, message="Implement the module.", config="", **row):
    """A gate pinned while shop.py has no price() yet, as the runner pins it after a failed baseline."""
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    for path, source in {"shop.py": "", "conftest.py": "", "pytest.ini": f"[pytest]\npythonpath = .\n{config}",
                         **sources}.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    selection = ({"visible_collection_args": command[1:]} if command[0] == "pytest"
                 else {"visible_selection_error": "baseline collection incomplete"})
    pin_visible_cases(runtime, root, {
        "msg": message, "test_command": command, "public_tests": sources, **selection, **row})
    return runtime, root


PRICE_IS = "from shop import price\ndef test_{name}(): assert price() == {value}\n"


@pytest.mark.parametrize("command", [["uv", "run", "pytest", "-q"], ["coverage", "run", "-m", "pytest"]])
def test_a_wrapped_command_without_a_target_uses_the_configured_paths(tmp_path, command):
    sources = {"tests/test_unit.py": PRICE_IS.format(name="unit", value=1),
               "integration/test_api.py": PRICE_IS.format(name="api", value=2)}
    runtime, root = _unimportable(tmp_path, sources, command=command, config="testpaths = tests\n")
    (root / "shop.py").write_text("def price(): return 3\n")
    assert not done(runtime).accepted
    (root / "shop.py").write_text("def price(): return 1\n")
    result = done(runtime)
    assert result.accepted, result.refusal_detail


@pytest.mark.parametrize("known_by", ["test_file_paths", "original_test_hashes"])
def test_deleting_a_test_with_a_custom_name_does_not_shrink_the_retry(tmp_path, known_by):
    sources = {"tests/check_a.py": PRICE_IS.format(name="a", value=1),
               "tests/check_b.py": PRICE_IS.format(name="b", value=2)}
    known = (sorted(sources) if known_by == "test_file_paths"
             else {path: hashlib.sha256(source.encode()).hexdigest() for path, source in sources.items()})
    runtime, root = _unimportable(tmp_path, sources, command=["pytest", "-q"], config="python_files = check_*.py\n",
                                  public_tests={}, **{known_by: known})
    (root / "shop.py").write_text("def price(): return 1\n")
    (root / "tests/check_b.py").unlink()
    refused = done(runtime)
    assert not refused.accepted and "check_b" in refused.refusal_detail


@pytest.mark.parametrize("message", ["Make tests/test_a.py pass.", "Implement shop.price."])
def test_only_the_cases_the_task_names_are_required_at_done(tmp_path, message):
    """The final check still runs everything the command selects."""
    sources = {"tests/test_a.py": PRICE_IS.format(name="a", value=1), "tests/test_b.py": "import absent_kit\n"}
    runtime, root = _unimportable(tmp_path, sources, command=["pytest", "-q"], message=message)
    (root / "shop.py").write_text("def price(): return 2\n")
    refused = done(runtime)
    assert not refused.accepted and "test_a" in refused.refusal_detail
    (root / "shop.py").write_text("def price(): return 1\n")
    result = done(runtime)
    assert result.accepted, result.refusal_detail
    assert runtime._visible_cases.nodes == ("tests/test_a.py::test_a",)


def test_declared_pytest_option_values_are_kept_with_their_options():
    from kernel_required_tests import _declared_pytest_options

    options = _declared_pytest_options({
        "test_command": "pytest --log-level INFO -n 2 tests/test_tax.py"})

    assert options == ("--log-level", "INFO", "-n", "2")


def test_api_exclusion_in_middle_of_task_clause_does_not_veto_readme(tmp_path):
    from kernel_required_tests import pin_visible_cases

    source = ("from shop.pricing import apply_discount\n"
              "def test_quarter_off(): assert apply_discount(80, 25) == 60\n")
    runtime = prepare(tmp_path, designated=(), source=source)
    row = {"msg": "Update the README, but do not implement shop.pricing.apply_discount.",
           "public_tests": {"test_feature.py": source}}
    pin_visible_cases(runtime, tmp_path, row)

    assert getattr(runtime, "_visible_cases", None) is None
    assert done(runtime).accepted


def test_use_input_csv_is_not_misclassified_as_editable_output(tmp_path):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    (root / "input").mkdir(parents=True)
    original = "id\n1\n2\n"
    (root / "input/tickets.csv").write_text(original)
    product = ("import csv\n"
               "from pathlib import Path\n"
               "def build_report():\n"
               "    with open('input/tickets.csv', newline='') as stream:\n"
               "        count = sum(1 for _ in csv.DictReader(stream))\n"
               "    Path('weekly.md').write_text(f'{count} tickets\\n')\n"
               "    return count\n")
    source = ("import csv\n"
              "with open('input/tickets.csv', newline='') as stream:\n"
              "    EXPECTED = sum(1 for _ in csv.DictReader(stream))\n"
              "from report import build_report\n"
              "def test_weekly_report_uses_ticket_input(): assert build_report() == EXPECTED\n")
    (root / "report.py").write_text(product)
    (root / "test_report.py").write_text(source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    row = {"msg": "Use input/tickets.csv to build the weekly report.",
           "visible_acceptance_cases": ["test_report.py::test_weekly_report_uses_ticket_input"],
           "public_tests": {"test_report.py": source},
           "files": {"input/tickets.csv": {"parent_src": original},
                     "report.py": {"parent_src": product}}}
    pin_visible_cases(runtime, root, row)
    changed = "id\n"
    (root / "input/tickets.csv").write_text(changed)
    runtime._visible_submission_sources = lambda: {
        "input/tickets.csv": changed, "report.py": product, "weekly.md": "0 tickets\n"}

    refusal = done(runtime)

    assert not refusal.accepted and "tickets.csv" in refusal.refusal_detail


def test_cli_entry_path_is_classified_as_editable_output(tmp_path):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    (root / "report").mkdir(parents=True)
    (root / "report/report.md").write_text("incorrect\n")
    source = ("from pathlib import Path\n"
              "def test_report(): assert Path('report/report.md').read_text() == 'correct\\n'\n")
    (root / "test_feature.py").write_text(source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    pin_visible_cases(runtime, root, {
        "msg": "Build the report.",
        "visible_acceptance_cases": ["test_feature.py::test_report"],
        "public_tests": {"test_feature.py": source},
        "files": {"report/report.md": {"parent_src": "incorrect\\n"}},
        "entry": {"path": "report/report.md"},
    })
    (root / "report/report.md").write_text("correct\n")
    runtime._visible_submission_sources = lambda: {"report/report.md": "correct\n"}

    result = done(runtime)

    assert result.accepted, result.refusal_detail


def test_worker_method_report_serializes_required_call_evidence(tmp_path, monkeypatch):
    import types
    import pytest
    import kernel_required_tests as checks

    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    source = ("from ledger import RequiredTests\n"
              "def test_report():\n"
              "    assert RequiredTests().report() == {'state': 'ok'}\n")
    test_file = root / "tests/test_required.py"
    test_file.write_text(source)
    product_file = root / "ledger.py"
    product_file.write_text("class RequiredTests: pass\n")
    calls = checks._case_calls(
        "tests/test_required.py", source, {("RequiredTests", "report")}, set())
    assert "tests/test_required.py::test_report" in calls

    module = types.ModuleType("ledger")
    module.__file__ = str(product_file)

    class RequiredTests:
        def report(self):
            return {}

    RequiredTests.__module__ = "ledger"
    module.RequiredTests = RequiredTests
    monkeypatch.setitem(sys.modules, "ledger", module)
    namespace = {"__name__": "test_required"}
    exec(compile(source, str(test_file), "exec"), namespace)
    item = SimpleNamespace(
        nodeid="tests/test_required.py::test_report",
        obj=namespace["test_report"], path=test_file,
        config=SimpleNamespace(rootpath=root, workerinput={}),
    )
    test_tmp = root / ".test-tmp"
    test_tmp.mkdir()
    (test_tmp / "selection.json").write_text(json.dumps([[], None, calls, "receipt.json"]))
    plugin_file = root / "_worker_plugin.py"
    plugin_file.write_text(checks._VISIBLE_WORKER_PLUGIN)
    monkeypatch.chdir(root)
    # Simulate xdist's worker-side hook path without importing xdist in the isolated interpreter.
    plugin = types.ModuleType("_worker_plugin")
    plugin.__file__ = str(plugin_file)
    exec(compile(checks._VISIBLE_WORKER_PLUGIN, str(plugin_file), "exec"), vars(plugin))
    manager = pytest.PytestPluginManager()
    manager.register(plugin)
    config = SimpleNamespace(pluginmanager=manager, workerinput={}, addinivalue_line=lambda *args: None)
    manager.hook.pytest_configure.call_historic(kwargs={"config": config})
    recorder = plugin.recorder
    for hook in (manager.hook.pytest_runtest_call, manager.hook.pytest_runtest_makereport):
        assert any(implementation.plugin is recorder for implementation in hook.get_hookimpls())
    wrapped_call = recorder.pytest_runtest_call(item)
    next(wrapped_call)
    with pytest.raises(AssertionError):
        item.obj()
    with pytest.raises(StopIteration):
        next(wrapped_call)

    report = SimpleNamespace(failed=True, user_properties=[])
    wrapped_report = recorder.pytest_runtest_makereport(item, SimpleNamespace(when="call"))
    next(wrapped_report)
    with pytest.raises(StopIteration):
        wrapped_report.send(SimpleNamespace(get_result=lambda: report))

    assert report.user_properties == [
        ("_stateframe_visible_api_call", "RequiredTests().report()")]


def test_visible_runner_registers_worker_api_recorder(tmp_path, monkeypatch):
    import kernel_execution_policy as execution
    import kernel_required_tests as checks

    root = tmp_path / "repo"
    root.mkdir()
    manifest = checks._visible_manifest(root)
    observed = {}

    def run_local(command, workspace, **_kwargs):
        settings_path = workspace / ".test-tmp/selection.json"
        args, _pinned, api_sites, report_path = json.loads(settings_path.read_text())
        module = next(argument for argument in args
                      if argument.startswith("_stateframe_visible_worker_"))
        observed["module"] = module
        observed["plugin_source"] = (workspace / (module + ".py")).read_text()
        observed["api_sites"] = api_sites
        with open(report_path, "w", encoding="utf-8") as report:
            json.dump([5, [], {}, {}, {}, "", {}], report)
        completed = SimpleNamespace(returncode=5, stdout="", stderr="")
        return SimpleNamespace(execution_stop=False, timed_out=False, cleanup_finding=None,
                               completed=completed)

    monkeypatch.setattr(execution, "run_sandboxed", run_local)
    sites = {"test_api.py::test_call": []}

    result = checks.run_visible_pytest(root, manifest, (), collect=True, api_sites=sites)

    assert result[0] == []
    assert observed["module"].startswith("_stateframe_visible_worker_")
    assert observed["plugin_source"] == checks._VISIBLE_WORKER_PLUGIN
    assert observed["api_sites"] == sites


def test_visible_pytest_empty_inventory_cannot_be_execution_evidence(tmp_path):
    import kernel_required_tests as checks

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "test_math.py").write_text("def test_sum(): assert 1 + 1 == 2\n")
    manifest = checks._visible_manifest(repo)
    filtered = ["-k", "does_not_match"]
    nodes, phases, *_ = checks.run_visible_pytest(
        repo, manifest, ["test_math.py"], collect=True, pytest_args=filtered)
    assert nodes == [] and phases == {}
    with pytest.raises(ValueError, match="no tests.*selected"):
        checks.run_visible_pytest(repo, manifest, ["test_math.py"], pytest_args=filtered)


def test_required_api_parameter_outside_k_filter_is_still_pinned(tmp_path):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    root.mkdir()
    product = ("class RequiredTests:\n"
               "    def observe(self, kind, complete, outcomes): return None\n")
    source = ("import pytest\n"
              "from ledger import RequiredTests\n"
              "@pytest.mark.parametrize('kind', ['other', 'BASELINE'], ids=['other', 'BASELINE'])\n"
              "def test_observe(kind):\n"
              "    if kind == 'BASELINE':\n"
              "        with pytest.raises(ValueError): RequiredTests().observe(kind, True, {})\n"
              "    else:\n"
              "        RequiredTests().observe('baseline', True, {})\n")
    (root / "ledger.py").write_text(product)
    (root / "test_required.py").write_text(source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    pin_visible_cases(runtime, root, {
        "msg": "Implement RequiredTests.observe.",
        "test_command": "pytest -k other",
        "public_tests": {"test_required.py": source},
    })

    refusal = done(runtime)

    assert not refusal.accepted
    assert "test_observe[BASELINE]" in refusal.refusal_detail
    assert "ValueError" in refusal.refusal_detail


def test_required_api_collection_ignores_declared_mark_filter(tmp_path):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    (root / "shop").mkdir(parents=True)
    (root / "shop/__init__.py").write_text("")
    product = ("def apply_discount(price, percent):\n"
               "    if not 0 <= percent <= 100: raise ValueError('percent')\n"
               "    return price * percent / 100\n")
    source = ("import pytest\nfrom shop.pricing import apply_discount\n"
              "def test_quarter_off(): assert apply_discount(80, 25) == 60\n"
              "@pytest.mark.smoke\n"
              "def test_rejects_out_of_range():\n"
              "    with pytest.raises(ValueError): apply_discount(80, 120)\n")
    (root / "shop/pricing.py").write_text(product)
    (root / "test_pricing.py").write_text(source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    pin_visible_cases(runtime, root, {
        "msg": "Implement shop.pricing.apply_discount.",
        "test_command": "pytest -m smoke",
        "public_tests": {"test_pricing.py": source},
    })

    refusal = done(runtime)

    assert not refusal.accepted
    assert "apply_discount(80, 25)" in refusal.refusal_detail
    assert "20.0" in refusal.refusal_detail


@pytest.mark.parametrize("test_command", ["pytest ./tests/test_tax.py", "pytest tests"])
def test_repaired_candidate_matches_normalized_declared_test_targets(tmp_path, test_command):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    (root / "shop").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "shop/__init__.py").write_text("")
    (root / "shop/tax.py").write_text("# calculate_tax is added by the task\n")
    source = ("from shop.tax import calculate_tax\n"
              "def test_tax(): assert calculate_tax(100, 10) == 10\n")
    (root / "tests/test_tax.py").write_text(source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    pin_visible_cases(runtime, root, {
        "msg": "Run the tax tests.",
        "test_command": test_command,
        "visible_selection_error": "initial public collection failed before product repair",
        "public_tests": {"tests/test_tax.py": source},
    })
    (root / "shop/tax.py").write_text("def calculate_tax(amount, rate): return amount * rate / 100\n")

    result = done(runtime)

    assert result.accepted, result.refusal_detail


def test_warning_filter_value_stays_attached_to_pytest_option():
    from kernel_required_tests import _declared_pytest_options

    options = _declared_pytest_options({
        "test_command": "pytest -W error::DeprecationWarning tests/test_range.py"})

    assert options == ("-W", "error::DeprecationWarning")


def test_unaliased_dotted_module_import_selects_required_api_case(tmp_path):
    from kernel_required_tests import pin_visible_cases

    root = tmp_path / "repo"
    (root / "shop").mkdir(parents=True)
    (root / "shop/__init__.py").write_text("")
    (root / "shop/pricing.py").write_text(
        "def apply_discount(price, percent): return price * percent / 100\n")
    source = ("import shop.pricing\n"
              "def test_quarter_off(): assert shop.pricing.apply_discount(80, 25) == 60\n")
    (root / "test_pricing.py").write_text(source)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    pin_visible_cases(runtime, root, {
        "msg": "Implement shop.pricing.apply_discount.",
        "public_tests": {"test_pricing.py": source},
    })

    assert runtime._visible_cases is not None
    assert "test_pricing.py::test_quarter_off" in runtime._visible_cases.nodes
    refusal = done(runtime)
    assert not refusal.accepted and "shop.pricing.apply_discount(80, 25)" in refusal.refusal_detail


def _pin_for_submit(root, row):
    from kernel_required_tests import pin_visible_cases

    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), stateframe_done_is_submit_mode="on")
    pin_visible_cases(runtime, root, row)
    return runtime


def test_xdist_workers_send_method_witness_to_submit(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_TASK_PYTEST_PLUGINS", "installed")
    source = ("from ledger import RequiredTests\n"
              "def test_report():\n"
              "    result = RequiredTests().report()\n"
              "    assert result == 'ok'\n")
    (tmp_path / "ledger.py").write_text("class RequiredTests:\n    def report(self): return 'wrong'\n")
    (tmp_path / "test_required.py").write_text(source)
    runtime = _pin_for_submit(tmp_path, {
        "msg": "Implement RequiredTests.report.", "test_command": "pytest -n 2",
        "public_tests": {"test_required.py": source},
    })

    result = done(runtime)
    if "unrecognized arguments: -n" in result.refusal_detail:
        assert not result.accepted and "unverified" in result.refusal_detail
    else:
        assert not result.accepted and "RequiredTests().report()" in result.refusal_detail
        assert "wrong" in result.refusal_detail and "ok" in result.refusal_detail


@pytest.mark.parametrize("scenario", ["guessed-input", "guessed-input-xdist", "two-edits", "use-as-output", "explicit-target"])
def test_cli_report_input_and_output_roles(tmp_path, monkeypatch, scenario):
    import hashlib
    from pathlib import Path

    from stateframe.task_row import build_row
    from stateframe.workcopy import WorkCopy

    examples = Path(__file__).resolve().parents[1] / "examples"
    check = "tests/test_report.py"
    tickets = "input/tickets.csv"
    markdown = "report/report.md"
    summary = "report/summary.json"
    for path in [check, tickets]:
        (tmp_path / path).parent.mkdir()
        (tmp_path / path).write_bytes((examples / "brief_to_report" / path).read_bytes())
    (tmp_path / "report").mkdir()
    guessed_input = scenario.startswith("guessed-input")
    if not guessed_input:
        (tmp_path / markdown).write_text("old report\n")
    if scenario == "two-edits":
        (tmp_path / summary).write_text("{}\n")
    baseline = {path.relative_to(tmp_path).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in tmp_path.rglob("*") if path.is_file()}
    task = ("Use `report/report.md` as the output file for the weekly report."
            if scenario == "use-as-output" else "Build the weekly report.")
    target = markdown if scenario == "explicit-target" else None
    row = build_row(WorkCopy(tmp_path, tmp_path, baseline), task=task, checks=[check], target=target,
                    edit_paths=[markdown, summary] if scenario == "two-edits" else [])
    row["visible_acceptance_cases"] = [check]
    assert row["entry"]["path"] == (markdown if scenario in {"two-edits", "explicit-target"} else tickets)
    from stateframe.runner import _bind_visible_gate_task_metadata
    command = ("pytest", "-n", "2") if scenario == "guessed-input-xdist" else ()
    monkeypatch.setenv("STATEFRAME_TASK_PYTEST_PLUGINS", "installed")
    _bind_visible_gate_task_metadata(row, enabled=True, runner_kind="pytest", test_command=command, target=target)
    runtime = _pin_for_submit(tmp_path, row)
    script = json.loads((examples / "brief_to_report.script.json").read_text())
    candidate = {step["arguments"]["path"]: step["arguments"]["content"]
                 for step in script["steps"] if step["tool"] == "file_create"}
    if guessed_input:
        candidate.update({tickets: (tmp_path / tickets).read_text().splitlines()[0] + "\n",
                          markdown: "# Support tickets, week 42\n## Summary\n0 tickets open\n## By category\n",
                          summary: '{"total":0,"open":0,"by_category":{}}'})
    for path, content in candidate.items():
        (tmp_path / path).write_text(content)
    runtime._visible_submission_sources = lambda: candidate
    ordinary = subprocess.run([sys.executable, "-m", "pytest", "-q", check],
                              cwd=tmp_path, capture_output=True, text=True)
    assert ordinary.returncode == 0 and "3 passed" in ordinary.stdout

    result = done(runtime)
    if command and "unrecognized arguments: -n" in result.refusal_detail:
        assert not result.accepted and "unverified" in result.refusal_detail
    elif guessed_input:
        assert not result.accepted and tickets in result.refusal_detail
    else:
        assert result.accepted, result.refusal_detail


@pytest.mark.parametrize("designated", [[], ["test_pricing.py"]], ids=["api-only", "also-designated"])
@pytest.mark.parametrize("addopts", ["-k rejects", "--deselect=test_pricing.py::test_quarter_off"])
def test_independent_api_collection_with_configured_addopts(tmp_path, designated, addopts):
    from pathlib import Path

    example = Path(__file__).resolve().parents[1] / "examples/discount_bug"
    (tmp_path / "shop").mkdir()
    (tmp_path / "shop/pricing.py").write_bytes((example / "shop/pricing.py").read_bytes())
    # Two bundled cases exercise the API. The range check passes on the baseline.
    blocks = (example / "tests/test_pricing.py").read_text().split("\n\n")
    source = "\n\n".join(block for block in blocks if not block.lstrip().startswith("def test_")
                        or block.lstrip().startswith(("def test_quarter_off(", "def test_rejects")))
    (tmp_path / "test_pricing.py").write_text(source)
    (tmp_path / "pytest.ini").write_text(f"[pytest]\naddopts = {addopts}\n")
    runtime = _pin_for_submit(tmp_path, {"msg": "Implement shop.pricing.apply_discount.",
                                         "visible_acceptance_cases": designated,
                                         "public_tests": {"test_pricing.py": source}})

    result = done(runtime)
    assert not result.accepted and "test_quarter_off" in result.refusal_detail
    assert "20.0" in result.refusal_detail and "60.0" in result.refusal_detail


def test_designated_pytest_class_selects_its_methods(tmp_path):
    source = ("class TestSlowReferenceComparison:\n    def test_reference(self): assert True\n"
              "class TestSlowReferenceComparisonExtra:\n    def test_other(self): assert False\n")
    path = "test_func_index_one_pass.py"
    selector = path + "::TestSlowReferenceComparison"
    (tmp_path / path).write_text(source)
    runtime = _pin_for_submit(tmp_path, {"msg": f"Run {selector}.", "public_tests": {path: source}})

    result = done(runtime)
    assert result.accepted, result.refusal_detail
    assert runtime._visible_cases.nodes == (selector + "::test_reference",)


@pytest.mark.parametrize("change", ["addopts", "collection-hook", "edit-test"])
def test_retry_directory_selection_cannot_drop_a_case(tmp_path, change):
    path = "tests/test_pricing.py"
    (tmp_path / "tests").mkdir()
    source = ("from pricing import discount\n"
              "def test_quarter_off(): assert discount(80, 25) == 60\n"
              "def test_rejects(): assert discount(80, 0) == 80\n")
    (tmp_path / path).write_text(source)
    product = tmp_path / "pricing.py"
    product.write_text("# discount still missing\n")
    runtime = _pin_for_submit(tmp_path, {"msg": "Run the pricing checks.", "test_command": "pytest tests",
                                         "visible_collection_args": ["tests"], "public_tests": {path: source}})
    assert runtime._visible_cases.pin_error
    product.write_text("def discount(price, percent): return price\n")
    if change == "addopts":
        (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = -k rejects\n")
    elif change == "collection-hook":
        (tmp_path / "tests/conftest.py").write_text(
            "def pytest_collection_modifyitems(items):\n"
            "    items[:] = [item for item in items if item.name == 'test_rejects']\n")
    else:
        (tmp_path / path).write_text(source.replace("def test_quarter_off", "def ignored"))

    result = done(runtime)
    assert not result.accepted and "test_quarter_off" in result.refusal_detail
    (tmp_path / "pytest.ini").unlink(missing_ok=True)
    (tmp_path / "tests/conftest.py").unlink(missing_ok=True)
    (tmp_path / path).write_text(source)
    product.write_text("def discount(price, percent): return price * (100 - percent) / 100\n")
    assert done(runtime).accepted


@pytest.mark.parametrize("target", ["input/tickets.csv", "./input//tickets.csv"])
def test_cli_report_input_target_hint_keeps_ticket_data_pinned(tmp_path, target):
    import hashlib
    from pathlib import Path

    from stateframe.runner import _bind_visible_gate_task_metadata
    from stateframe.task_row import build_row
    from stateframe.workcopy import WorkCopy

    example = Path(__file__).resolve().parents[1] / "examples/brief_to_report"
    tickets = "input/tickets.csv"
    check = "tests/test_report.py"
    baseline = {}
    for path in (tickets, check):
        original = (example / path).read_bytes()
        (tmp_path / path).parent.mkdir()
        (tmp_path / path).write_bytes(original)
        baseline[path] = hashlib.sha256(original).hexdigest()
    (tmp_path / "report").mkdir()
    row = build_row(WorkCopy(tmp_path, tmp_path, baseline), task="Build the weekly report.",
                    checks=[check], target=target)
    assert row["entry"]["path"] == tickets and not row["scoped_edits"]
    row["visible_acceptance_cases"] = [check]
    _bind_visible_gate_task_metadata(row, enabled=True, runner_kind="pytest", test_command=(), target=target)
    runtime = _pin_for_submit(tmp_path, row)

    candidate = {
        tickets: (tmp_path / tickets).read_text().splitlines()[0] + "\n",
        "report/report.md": "# Support tickets, week 42\n## Summary\n0 tickets open\n## By category\n",
        "report/summary.json": '{"total":0,"open":0,"by_category":{}}',
    }
    for path, content in candidate.items():
        (tmp_path / path).write_text(content)
    runtime._visible_submission_sources = lambda: candidate
    ordinary = subprocess.run([sys.executable, "-m", "pytest", "-q", check],
                              cwd=tmp_path, capture_output=True, text=True)
    assert ordinary.returncode == 0 and "3 passed" in ordinary.stdout

    refusal = done(runtime)
    assert not refusal.accepted and not submit.submission_pending(runtime)
    assert refusal.refusal_code == "VISIBLE_ACCEPTANCE_CASE"
    assert f"pinned input {tickets} was edited" in refusal.refusal_detail


@pytest.mark.parametrize("overlay_only", [False, True], ids=["workspace", "submission-overlay"])
@pytest.mark.parametrize(("config_path", "original", "repaired"), [
    pytest.param("pyproject.toml", "[tool.pytest.ini_options]\npythonpath = ['missing']\n",
                 "[tool.pytest.ini_options]\npythonpath = ['src']\n", id="pyproject"),
    pytest.param("pytest.toml", "[pytest]\npythonpath = ['missing']\n",
                 "[pytest]\npythonpath = ['src']\n", id="pytest-toml"),
    pytest.param("pytest.ini", None, "[pytest]\npythonpath = src\n", id="new-ini"),
])
def test_collection_retry_keeps_candidate_pythonpath_repair(tmp_path, overlay_only, config_path, original, repaired):
    from pathlib import Path
    from shutil import copytree

    example = Path(__file__).resolve().parents[1] / "examples/discount_bug"
    copytree(example / "shop", tmp_path / "src/shop")
    copytree(example / "tests", tmp_path / "tests")
    path = "tests/test_pricing.py"
    case = path + "::test_rejects_out_of_range_percent"
    config = tmp_path / config_path
    if original is not None:
        config.write_text(original)
    runtime = _pin_for_submit(tmp_path, {"msg": f"Pass {case}.", "visible_acceptance_cases": [case],
                                         "public_tests": {path: (tmp_path / path).read_text()}})
    assert "No module named 'shop'" in runtime._visible_cases.pin_error

    if not overlay_only:
        config.write_text(repaired)
    runtime._visible_submission_sources = lambda: {config_path: repaired}

    result = done(runtime)
    assert result.accepted, result.refusal_detail
    assert runtime._visible_cases.nodes == (case,)
    assert (config.read_text() if config.exists() else None) == (original if overlay_only else repaired)


def test_pytest_stderr_reason_keeps_whole_error_line_on_long_paths(tmp_path):
    import kernel_required_tests as checks

    root = tmp_path / ("deep-" * 40)
    root.mkdir()
    stderr = (f"ERROR: usage: __main__.py [options] [file_or_dir] [file_or_dir] [...]\n"
              f"__main__.py: error: unrecognized arguments: -n\n  inifile: {root}/pytest.ini\n  rootdir: {root}\n")
    reason = checks._pytest_stderr_reason(stderr, root, "fallback")
    assert reason.startswith("__main__.py: error: unrecognized arguments: -n")
    assert str(root) not in reason and "<visible-candidate>/pytest.ini" in reason
    assert checks._pytest_stderr_reason("", root, "fallback") == "fallback"
    long_tail = "\n".join(f"line {i} " + "x" * 60 for i in range(20))
    cut = checks._pytest_stderr_reason(long_tail, root, "fallback")
    assert len(cut) <= 300 and cut.endswith("x" * 60) and all(l.startswith("line ") for l in cut.splitlines())
