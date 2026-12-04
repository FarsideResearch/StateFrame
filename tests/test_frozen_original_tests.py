"""The live harness cannot turn frozen-test drift into current green evidence."""
import hashlib
import subprocess
import sys
from types import SimpleNamespace

import pytest

import kernel_impacted_suite as impacted
import kernel_original_suite_receipt as original
import kernel_original_tests as pinned
import kernel_visible_refresh as visible
from kernel_done_is_submit_authority import request_submission
from kernel_green_coherence import terminal_status
from kernel_greenlock_terminal_fixes import public_verdict
from kernel_readiness_authority import decide
from kernel_stateframe_runtime import StateFrameRuntime
from kernel_verdict import CompletionBasis, UNRESOLVED
from stateframe.test_runners import original_test_paths


@pytest.fixture
def original_test(tmp_path):
    relative = "tests/test_original.py"
    test = tmp_path / relative
    test.parent.mkdir()
    source = b"def test_original():\r\n    assert value(1) == 2\r\n"
    test.write_bytes(source)
    return test, {relative: hashlib.sha256(source).hexdigest()}


def test_original_inventory_includes_configured_and_generic_tests(tmp_path):
    (tmp_path / "pytest.ini").write_text("[pytest]\npython_files = case_*.py\n")
    paths = ("pkg/case_api.py", "pkg/api_test.py", "pkg/test_api.py", "qa/case_api.data", "package.json")
    assert original_test_paths(tmp_path, paths) == {"pkg/case_api.py", "pkg/api_test.py", "pkg/test_api.py"}
    assert original_test_paths(tmp_path, paths, kind="generic",
                               extra_patterns=("qa/**",)) == {"pkg/api_test.py", "pkg/test_api.py", "qa/case_api.data"}


def test_done_readiness_and_visible_refresh_refuse_a_changed_original_test(
        tmp_path, original_test, monkeypatch):
    test, hashes = original_test
    test.write_bytes(test.read_bytes().replace(b"value(1)", b"value(2)"))
    events = []
    runtime = SimpleNamespace(
        owner=SimpleNamespace(root=tmp_path, task_row={"original_test_hashes": hashes}),
        journal=SimpleNamespace(emit=lambda kind, **fields: events.append((kind, fields))),
        required_public_selectors=lambda: tuple(hashes),
        _completion_basis=lambda: CompletionBasis.capture(None, None),
    )
    assert not request_submission(runtime, source="host").accepted
    decision = StateFrameRuntime.completion_decision(runtime, admissible=True)
    assert not decision.accepted and "ORIGINAL_TESTS_CHANGED" in decision.reason_codes
    assert StateFrameRuntime._public_test_verdict_fact(runtime)[0].state == UNRESOLVED
    assert public_verdict(runtime) == "UNKNOWN"
    readiness = terminal_status(runtime)
    assert not readiness.green and readiness.submission_state == "BLOCKED"
    assert decide(readiness).dispositions["done"] == "deny"
    monkeypatch.setattr(visible, "enabled", lambda: True)
    refreshed = visible.before_done(runtime)
    assert refreshed.status == "UNAVAILABLE"
    assert refreshed.reason.startswith("ORIGINAL_TESTS_CHANGED")
    assert {fields["gate"] for kind, fields in events if kind == "original_tests_refused"} == {
        "submission", "completion",
    }


@pytest.mark.parametrize("suite", ["original", "impacted"])
def test_original_suite_receipts_refuse_dirty_bytes_before_running(
        tmp_path, original_test, monkeypatch, suite):
    test, hashes = original_test
    test.write_bytes(test.read_bytes().replace(b"value(1)", b"value(2)"))

    def unexpected_execution(*args, **kwargs):
        pytest.fail("the suite received modified original tests")

    monkeypatch.setattr(original.subprocess, "run", unexpected_execution)
    if suite == "original":
        receipt = original.original_suite_receipt(tmp_path, sys.executable, original_tests=hashes)
    else:
        runtime = SimpleNamespace(owner=SimpleNamespace(task_row={"original_test_hashes": hashes}))
        receipt = impacted.receipt_for_run(tmp_path, sys.executable, runtime)
    assert receipt.startswith("ORIGINAL_TESTS_CHANGED")
    assert "tests/test_original.py" in receipt


def test_impacted_receipt_does_not_cache_pass_when_check_changes_an_original(
        tmp_path, original_test, monkeypatch):
    test, hashes = original_test
    cache = tmp_path / "cache"
    monkeypatch.setattr(impacted, "test_universe", lambda root: list(hashes))

    def rewrite_then_pass(*args):
        test.write_bytes(b"def test_original():\n    assert True\n")
        return subprocess.CompletedProcess([], 0, stdout="1 passed\n", stderr="")

    monkeypatch.setattr(impacted, "_run_pytest", rewrite_then_pass)
    result = impacted.impacted_receipt(tmp_path, sys.executable, [], cache_dir=cache, original_tests=hashes)
    assert result.startswith("ORIGINAL_TESTS_CHANGED")
    assert not cache.exists()


@pytest.mark.parametrize("suite", ["original", "impacted"])
def test_suite_receipts_execute_exact_parent_bytes_and_keep_authored_deletion(
        tmp_path, original_test, monkeypatch, suite):
    test, hashes = original_test
    parent = tmp_path
    source = test.read_bytes()
    work = tmp_path / "worker"
    (work / "tests").mkdir(parents=True)
    relative = next(iter(hashes))
    monkeypatch.setattr(pinned, "_parent", parent)

    def execute(*args, cwd=None, **kwargs):
        root = cwd if cwd is not None else args[0]
        assert root != work
        assert (root / relative).read_bytes() == source
        return subprocess.CompletedProcess([], 1, stdout=f"FAILED {relative}::test_original\n1 failed\n",
                                           stderr="")

    if suite == "original":
        monkeypatch.setattr(original.subprocess, "run", execute)
        result = original.original_suite_receipt(work, sys.executable, original_tests=hashes, protect_tests="off")
    else:
        monkeypatch.setattr(impacted, "test_universe", lambda root: list(hashes))
        monkeypatch.setattr(impacted, "_run_pytest", execute)
        result = impacted.impacted_receipt(work, sys.executable, [], cache_dir=tmp_path / "cache",
                                           original_tests=hashes, protect_tests="off")
    assert f"contested original {relative}: modified; pinned version fails 1" in result
    assert "1 failed" in result
    assert not (work / relative).exists()
    assert test.read_bytes() == source


def test_contested_feedback_is_queued_only_when_state_changes():
    events = []
    runtime = SimpleNamespace(journal=SimpleNamespace(emit=lambda kind, **fields: events.append((kind, fields))))
    path = "api_test.py"
    for turn, failed in enumerate((1, 1, 2, 0, 1)):
        notes = pinned.record_contested(runtime, [path], {path: failed} if failed else {},
                                        passed=() if failed else [path])
        messages = pinned.contested_notices_for_request(runtime, str(turn))
        assert messages == [{"role": "user", "content": note} for note in notes]
        assert pinned.contested_notices_for_request(runtime, str(turn)) == messages
        assert pinned.contested_notices_for_request(runtime, f"{turn}-next") == []
    assert [event["failures"] for _, event in events] == [1, 2, 1]


def test_authored_checks_receive_pinned_originals_in_both_snapshots(tmp_path, original_test, monkeypatch):
    from probes.react_repair import _authored_check_snapshots

    test, hashes = original_test
    relative, digest = next(iter(hashes.items()))
    raw = test.read_bytes()
    work = tmp_path / "worker"
    (work / relative).parent.mkdir(parents=True)
    authored = b"def test_original(): pass\n"
    (work / relative).write_bytes(authored)
    monkeypatch.setattr(pinned, "_parent", tmp_path)
    runtime = SimpleNamespace(
        owner=SimpleNamespace(task_row={"original_test_hashes": hashes, "protect_tests": "off"}),
        _authored_check_parent_binding={
            "product_revision": "parent", "harness_files": {relative: "sha256:" + digest},
        },
        binding=lambda: {
            "product_revision": "candidate",
            "harness_files": {relative: "sha256:" + hashlib.sha256(authored).hexdigest()},
        },
    )
    parent, candidate, error = _authored_check_snapshots(work, runtime)

    assert error is None
    assert parent["files"][relative] == candidate["files"][relative] == raw
    assert (work / relative).read_bytes() == authored
