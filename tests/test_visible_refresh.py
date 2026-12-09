from __future__ import annotations

import hashlib
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import kernel_completion_owner
import kernel_done_is_submit_authority
import kernel_greenfact
import kernel_release_switch_registry
import kernel_visible_refresh


def _runtime(root: Path, *, observation: str, exit_code: int = 1):
    owner = SimpleNamespace(
        root=root,
        fn="visible-refresh-test",
        rel="task.py",
        task_row={},
        f2p_ids=("tests/test_refunds.py::test_refund_quota",),
        current_step=1,
    )
    calls: list[tuple[str, ...]] = []
    outputs = [(exit_code, observation)]

    def run(selectors):
        calls.append(tuple(selectors))
        code, output = outputs.pop(0) if outputs else (exit_code, observation)
        return {"exit_code": code, "observation": output}

    runtime = SimpleNamespace(
        owner=owner,
        binding=lambda: {"product_revision": "rev-1"},
        required_public_selectors=lambda: owner.f2p_ids,
        _visible_refresh_runner=run,
        test_receipts=[],
        auto_verify_mode="off",
    )
    runtime.calls = calls
    runtime.outputs = outputs
    return runtime


def _pytest_failure(root: Path, *, test_id: str = "test_refund_quota", observed: int = 3,
                    expected: int = 1) -> str:
    return (
        f"FAILED tests/test_refunds.py::{test_id} - AssertionError\n"
        f"File \"{root / 'tests' / 'test_refunds.py'}\", line 14, in {test_id}\n"
        f"File \"{root / 'src' / 'shop' / 'refunds.py'}\", line 42, in apply_refund\n"
        "File \"/usr/lib/python3.12/pathlib.py\", line 1, in open\n"
        f"E       assert {observed} == {expected}\n"
    )


def test_failure_cue_names_test_owner_observed_and_expected(tmp_path):
    failure = kernel_visible_refresh.failure_from_output(
        _pytest_failure(tmp_path), repo_root=tmp_path,
        selectors=("tests/test_refunds.py::test_refund_quota",),
    )

    assert failure.test_id == "tests/test_refunds.py::test_refund_quota"
    assert failure.owner == kernel_visible_refresh.ProductFrame("src/shop/refunds.py", 42)
    assert failure.observed == "3"
    assert failure.expected == "1"
    assert "Visible test tests/test_refunds.py::test_refund_quota failed" in failure.cue
    assert "Observed 3; expected 1" in failure.cue
    assert "Product owner: src/shop/refunds.py:42" in failure.cue


def test_assertion_error_prefix_does_not_leak_into_observed_value(tmp_path):
    failure = kernel_visible_refresh.failure_from_output(
        "FAILED tests/test_refunds.py::test_refund_quota - AssertionError: assert 3 == 1\n"
        f"File \"{tmp_path / 'src' / 'shop' / 'refunds.py'}\", line 42, in apply_refund\n",
        repo_root=tmp_path,
        selectors=("tests/test_refunds.py::test_refund_quota",),
    )

    assert failure.observed == "3"
    assert failure.expected == "1"


def test_failure_cue_uses_the_first_tests_own_traceback_and_assertion(tmp_path):
    output = (
        "=================================== FAILURES ===================================\n"
        "_______________________ test_first_refund ________________________\n"
        f"File \"{tmp_path / 'src' / 'shop' / 'first.py'}\", line 11, refund\n"
        "E       assert 3 == 1\n"
        "______________________ test_second_refund _______________________\n"
        f"File \"{tmp_path / 'src' / 'shop' / 'second.py'}\", line 22, refund\n"
        "E       assert 8 == 2\n"
        "=========================== short test summary info ===========================\n"
        "FAILED tests/test_refunds.py::test_first_refund - assert 3 == 1\n"
        "FAILED tests/test_refunds.py::test_second_refund - assert 8 == 2\n"
    )

    failure = kernel_visible_refresh.failure_from_output(
        output, repo_root=tmp_path,
        selectors=("tests/test_refunds.py::test_first_refund",
                   "tests/test_refunds.py::test_second_refund"),
    )

    assert failure.test_id == "tests/test_refunds.py::test_first_refund"
    assert failure.owner == kernel_visible_refresh.ProductFrame("src/shop/first.py", 11)
    assert (failure.observed, failure.expected) == ("3", "1")


def test_owner_frame_skips_test_tree_and_stdlib(tmp_path):
    output = (
        f"File \"{tmp_path / 'tests' / 'test_refunds.py'}\", line 8, in test_refund\n"
        f"File \"{tmp_path / 'src' / 'shop' / 'refunds.py'}\", line 21, in refund\n"
        "File \"/usr/lib/python3.12/pathlib.py\", line 2, in open\n"
        f"> {tmp_path / 'tests' / 'test_helpers.py'}:90: in assert_quota\n"
    )

    assert kernel_visible_refresh.deepest_product_frame(output, tmp_path) == (
        kernel_visible_refresh.ProductFrame("src/shop/refunds.py", 21)
    )


def test_failed_visible_check_suppresses_notice_and_appends_one_user_message(
        tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, observation=_pytest_failure(tmp_path))
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")
    monkeypatch.setenv("STATEFRAME_GREENFACT", "on")
    monkeypatch.setattr(kernel_greenfact, "_green_revision", lambda _runtime: ("rev-1", None))
    messages = [{"role": "user", "content": "Implement refund accounting."}]

    assert kernel_greenfact.maybe_append_greenfact(messages, runtime) is False
    assert kernel_greenfact.GREENFACT_TEXT not in messages[0]["content"]
    assert len(messages) == 2
    assert messages[1]["role"] == "user"
    assert "Observed 3; expected 1" in messages[1]["content"]
    assert runtime.calls == [runtime.owner.f2p_ids]


def test_completion_route_notice_is_suppressed_and_delivers_the_queued_cue(
        tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, observation=_pytest_failure(tmp_path))
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")
    monkeypatch.setenv("STATEFRAME_GREENFACT", "off")
    monkeypatch.setattr(kernel_done_is_submit_authority, "enabled", lambda _runtime: True)
    monkeypatch.setattr(
        kernel_completion_owner, "_done_submit_next_actions_line",
        lambda _runtime, _decision: "[host] Available now: done().\n")

    assert kernel_completion_owner.completion_route_notice(runtime) == ""
    messages: list[dict[str, object]] = [{"role": "user", "content": "Task."}]
    assert kernel_greenfact.maybe_append_greenfact(messages, runtime) is False

    assert len(messages) == 2
    assert messages[1]["role"] == "user"
    assert "test_refund_quota" in str(messages[1]["content"])
    assert "Observed 3; expected 1" in str(messages[1]["content"])
    assert "src/shop/refunds.py:42" in str(messages[1]["content"])
    assert runtime.calls == [runtime.owner.f2p_ids]
    assert runtime._visible_refresh_pending_cues == []


def test_disabled_visible_refresh_preserves_completion_notice_bytes(monkeypatch):
    monkeypatch.delenv("STATEFRAME_VISIBLE_REFRESH", raising=False)
    monkeypatch.setattr(kernel_done_is_submit_authority, "enabled", lambda _runtime: True)
    monkeypatch.setattr(
        kernel_completion_owner, "_done_submit_next_actions_line",
        lambda _runtime, _decision: "[host] Available now: done().\n")

    notice = kernel_completion_owner.completion_route_notice(SimpleNamespace())

    assert notice.encode("utf-8") == (
        b"[host] Available now: done().\n"
        b"[host] Calling done now captures and submits the current candidate, then ends the run. "
        b"Readiness, certification, evidence currency, open items, counterexamples, coverage, "
        b"and catalog status are recorded as labels for the grader."
    )


def test_completion_owner_terminal_offer_suppresses_other_done_invites(monkeypatch):
    cue = "Visible test tests/test_refunds.py::test_refund_quota failed. Observed 3; expected 1."
    runtime = SimpleNamespace(_visible_refresh_pending_cues=[cue])
    monkeypatch.setattr(kernel_completion_owner, "enabled", lambda _runtime: True)
    monkeypatch.setattr(kernel_completion_owner, "_visible_refresh_status", lambda _runtime: "FAIL")
    prepared = [{
        "role": "user",
        "content": "Final step: call done now to submit this revision.",
        kernel_completion_owner.OWNER_MESSAGE_BLOCK_KEY: "terminal:revision",
    }]

    outgoing = kernel_completion_owner.offer_terminal_choice(runtime, prepared)

    assert outgoing == []
    assert runtime._visible_refresh_pending_cues == [cue]
    assert runtime._completion_owner_state["final_submit_reserved"] is False
    assert runtime._completion_owner_state["final_submit_request_pending"] is False
    assert runtime._completion_owner_actionable is True


def test_passed_visible_check_keeps_notice_and_reuses_edit_result(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, observation="pytest: 2 passed\n", exit_code=0)
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")
    monkeypatch.setenv("STATEFRAME_GREENFACT", "on")
    monkeypatch.setattr(kernel_greenfact, "_green_revision", lambda _runtime: ("rev-1", None))
    result = kernel_visible_refresh.after_product_edit(
        runtime, {"kind": "edit", "result_class": "APPLIED", "receipt_id": "edit-1"})
    messages = [{"role": "user", "content": "Implement refund accounting."}]

    assert result.status == "PASS"
    assert kernel_greenfact.maybe_append_greenfact(messages, runtime) is True
    assert messages[0]["content"].endswith(kernel_greenfact.GREENFACT_TEXT)
    assert runtime.calls == [runtime.owner.f2p_ids]


def test_same_failure_is_cued_once_and_new_failure_gets_its_own_message(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, observation=_pytest_failure(tmp_path))
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")

    first = kernel_visible_refresh.refresh(runtime)
    assert kernel_visible_refresh.refresh(runtime) is first
    runtime.binding = lambda: {"product_revision": "rev-2"}
    runtime.outputs.append((1, _pytest_failure(tmp_path, observed=4)))
    second = kernel_visible_refresh.refresh(runtime)

    messages: list[dict[str, str]] = []
    assert kernel_visible_refresh.append_pending_cues(messages, runtime) is True
    assert kernel_visible_refresh.append_pending_cues(messages, runtime) is False
    assert len(messages) == 2
    assert "Observed 3; expected 1" in messages[0]["content"]
    assert "Observed 4; expected 1" in messages[1]["content"]
    assert first.failure is not None and second.failure is not None
    assert first.failure.identity != second.failure.identity


def test_edit_result_is_reused_for_done_on_the_same_candidate(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, observation="pytest: 2 passed\n", exit_code=0)
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")
    edit = {"kind": "edit", "result_class": "APPLIED", "receipt_id": "edit-1"}

    after_edit = kernel_visible_refresh.after_product_edit(runtime, edit)
    before_done = kernel_visible_refresh.before_done(runtime)

    assert after_edit.status == "PASS"
    assert before_done is after_edit
    assert runtime.calls == [runtime.owner.f2p_ids]


def test_off_mode_keeps_request_and_notice_bytes_unchanged(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, observation=_pytest_failure(tmp_path))
    monkeypatch.setenv("STATEFRAME_GREENFACT", "on")
    monkeypatch.delenv("STATEFRAME_VISIBLE_REFRESH", raising=False)
    monkeypatch.setattr(kernel_greenfact, "_green_revision", lambda _runtime: ("rev-1", None))

    def request():
        return {
            "model": "stateframe-test-model",
            "temperature": 0,
            "messages": [
                {"role": "system", "content": "Solve the task."},
                {"role": "user", "content": "Task."},
            ],
            "tools": [{"type": "function", "function": {"name": "done"}}],
        }

    implicit = request()
    explicit = request()

    edit = {"kind": "edit", "result_class": "APPLIED", "receipt_id": "edit-1"}
    assert kernel_visible_refresh.refresh(runtime).status == "OFF"
    assert kernel_visible_refresh.after_product_edit(runtime, edit).status == "OFF"
    assert kernel_visible_refresh.before_done(runtime).status == "OFF"
    assert kernel_greenfact.maybe_append_greenfact(
        implicit["messages"], runtime, request_id="implicit") is True
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "off")
    assert kernel_greenfact.maybe_append_greenfact(
        explicit["messages"], runtime, request_id="explicit") is True

    expected = request()
    expected["messages"][-1]["content"] += kernel_greenfact.GREENFACT_TEXT
    expected_bytes = json.dumps(expected, ensure_ascii=False).encode()
    assert json.dumps(implicit, ensure_ascii=False).encode() == expected_bytes
    assert json.dumps(explicit, ensure_ascii=False).encode() == expected_bytes
    assert runtime.calls == []


def test_invalid_switch_value_raises_value_error():
    with pytest.raises(ValueError, match="STATEFRAME_VISIBLE_REFRESH must be off or on"):
        kernel_visible_refresh.enabled({"STATEFRAME_VISIBLE_REFRESH": "enabled"})


def test_completion_decision_refuses_a_current_visible_failure(monkeypatch):
    from kernel_stateframe_runtime import StateFrameRuntime

    failure = kernel_visible_refresh.VisibleFailure(
        "tests/test_refunds.py::test_refund_quota",
        kernel_visible_refresh.ProductFrame("src/shop/refunds.py", 42), "3", "1")
    result = kernel_visible_refresh.VisibleRefreshResult(
        "FAIL", "rev-1", ("tests/test_refunds.py::test_refund_quota",),
        failure=failure)
    journal = SimpleNamespace(emit=lambda *args, **kwargs: None)
    runtime = SimpleNamespace(
        completion_accepted=False,
        v2_accepted_done=False,
        journal=journal,
        _completion_basis=lambda **kwargs: kwargs,
        _record_completion_diagnosis=lambda _decision: None,
        _tokens_row6_observe_done=lambda _decision: None,
    )
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")
    monkeypatch.setattr(kernel_done_is_submit_authority, "done_sealed", lambda _runtime: None)
    monkeypatch.setattr(kernel_visible_refresh, "before_done", lambda _runtime: result)

    decision = StateFrameRuntime.completion_decision(runtime, admissible=True)

    assert decision.accepted is False
    assert decision.reason_codes == ("VISIBLE_TEST_FAILED",)
    assert decision.detail == failure.cue


def test_missing_current_delivery_does_not_reuse_an_older_test_receipt(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, observation="", exit_code=0)
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")
    runner_calls = []

    def auto_verify_runner(selectors):
        runner_calls.append(tuple(selectors))
        return {"exit_code": None, "observation": ""}

    runtime.auto_verify_runner = auto_verify_runner
    runtime._run_auto_verify = lambda _receipt, expected_selectors: (
        runtime.auto_verify_runner(expected_selectors))
    runtime.test_receipts.append({
        "receipt_id": "previous-check",
        "exit_code": 0,
        "selector_scope": runtime.owner.f2p_ids,
    })

    result = kernel_visible_refresh.before_done(runtime)

    assert result.status == "UNAVAILABLE"
    assert runner_calls == [runtime.owner.f2p_ids]


@pytest.mark.parametrize("stable,revision,selectors,cached", [
    (True, "harness-1", ("tests/test_refunds.py::test_refund_quota",), True),
    (False, "harness-1", ("tests/test_refunds.py::test_refund_quota",), False),
    (True, "harness-2", ("tests/test_refunds.py::test_refund_quota",), False),
    (True, "harness-1", ("tests/test_other.py",), False),
])
def test_intake_reuse_requires_current_harness_and_exact_scope(
        tmp_path, monkeypatch, stable, revision, selectors, cached):
    monkeypatch.setattr(kernel_visible_refresh, "enabled", lambda: True)
    runtime = _runtime(tmp_path, observation="passed", exit_code=0)
    runtime.binding = lambda: {"product_revision": "rev-1", "test_harness_revision": "harness-1"}
    remember = kernel_visible_refresh.remember_intake_check
    remember(runtime, runtime.owner.f2p_ids, "passed", [{
        "binding_stable": stable, "exit_code": 0, "selector_scope": selectors,
        "after_binding": {"product_revision": "rev-1", "test_harness_revision": revision},
    }])
    result = kernel_visible_refresh.cached_result(runtime)
    assert (result.status == "PASS" if result is not None else False) is cached


def test_refresh_cache_key_includes_test_harness_revision(tmp_path, monkeypatch):
    runtime = _runtime(
        tmp_path,
        observation="pytest: 2 passed\n",
        exit_code=0,
    )
    binding = {"product_revision": "rev-1", "test_harness_revision": "harness-1"}
    runtime.binding = lambda: dict(binding)
    runtime.outputs.append((1, _pytest_failure(tmp_path, observed=3, expected=1)))
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")

    first = kernel_visible_refresh.before_done(runtime)
    binding["test_harness_revision"] = "harness-2"
    second = kernel_visible_refresh.before_done(runtime)

    assert first.status == "PASS"
    assert second.status == "FAIL"
    assert runtime.calls == [runtime.owner.f2p_ids, runtime.owner.f2p_ids]


def test_mutating_check_stays_unverified_until_fresh_evidence(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")
    runtime = _runtime(tmp_path, observation="passed", exit_code=0)
    selectors = runtime.owner.f2p_ids
    after = {"product_revision": "changed", "test_harness_revision": "harness"}
    runtime.binding = lambda: dict(after)
    mutation = {"binding": {**after, "product_revision": "before"}, "after_binding": dict(after),
                "binding_stable": False, "selector_scope": list(selectors), "exit_code": 0}
    runtime.test_receipts.append(mutation)
    for _ in range(2):
        result = kernel_visible_refresh.before_done(runtime)
        assert result.status == "UNAVAILABLE" and result.candidate == "changed"
    assert not runtime.calls
    # A new explicit check supersedes the mutation receipt.
    runtime.test_receipts.append({**mutation, "binding": dict(after), "binding_stable": True})
    assert kernel_visible_refresh.before_done(runtime).status == "PASS"
    assert runtime.calls == [selectors]


@pytest.mark.parametrize("changed", ["product_revision", "test_harness_revision", "selector_scope"])
def test_mutating_check_of_another_candidate_or_scope_does_not_block_refresh(tmp_path, monkeypatch, changed):
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")
    runtime = _runtime(tmp_path, observation="passed", exit_code=0)
    current = {"product_revision": "current", "test_harness_revision": "harness"}
    runtime.binding = lambda: dict(current)
    observed = dict(current)
    scope = list(runtime.owner.f2p_ids)
    if changed == "selector_scope":
        scope = ["tests/test_other.py"]
    else:
        observed[changed] = "older"
    runtime.test_receipts.append({"binding": {**observed, "product_revision": "before"},
                                  "after_binding": observed, "binding_stable": False,
                                  "selector_scope": scope})
    assert kernel_visible_refresh.before_done(runtime).status == "PASS"
    assert runtime.calls == [runtime.owner.f2p_ids]


def test_unavailable_refresh_is_retried_on_the_unchanged_candidate(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, observation="pytest: 2 passed\n", exit_code=0)
    attempts = 0

    def run(selectors):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TimeoutError("visible check timed out")
        runtime.calls.append(tuple(selectors))
        return {"exit_code": 0, "observation": "pytest: 2 passed\n"}

    runtime._visible_refresh_runner = run
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")

    unavailable = kernel_visible_refresh.before_done(runtime)
    recovered = kernel_visible_refresh.before_done(runtime)

    assert unavailable.status == "UNAVAILABLE"
    assert recovered.status == "PASS"
    assert attempts == 2


def test_timeout_does_not_leave_an_older_pass_for_a_reverted_candidate(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, observation="pytest: 2 passed\n", exit_code=0)
    revision = "rev-1"
    runtime.binding = lambda: {"product_revision": revision}
    attempts = []

    def run(selectors):
        attempts.append(tuple(selectors))
        if len(attempts) == 2:
            raise TimeoutError("visible check timed out")
        return {"exit_code": 0, "observation": "pytest: 2 passed\n"}

    runtime._visible_refresh_runner = run
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")

    original = kernel_visible_refresh.before_done(runtime)
    revision = "rev-2"
    revision = "rev-1"  # The edit reverted the candidate to its earlier revision.
    timed_out = kernel_visible_refresh.after_product_edit(
        runtime, {"kind": "edit", "result_class": "APPLIED", "receipt_id": "revert"})
    retried = kernel_visible_refresh.before_done(runtime)

    assert original.status == "PASS"
    assert timed_out.status == "UNAVAILABLE"
    assert retried.status == "PASS"
    assert len(attempts) == 3


def test_visible_refresh_release_manifest_records_current_module_hash():
    engine = Path(kernel_visible_refresh.__file__).resolve().parent
    manifest_path = engine / "release-manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    source_record = json.loads((engine / "ENGINE_SOURCE.json").read_text(encoding="utf-8"))
    module_hash = hashlib.sha256((engine / "kernel_visible_refresh.py").read_bytes()).hexdigest()

    assert manifest["files"]["kernel_visible_refresh.py"] == module_hash
    assert source_record["files"]["kernel_visible_refresh.py"] == module_hash
    assert source_record["files"]["release-manifest.json"] == hashlib.sha256(
        manifest_bytes).hexdigest()


def test_visible_refresh_switch_registry_matches_current_engine_sources():
    engine = Path(kernel_visible_refresh.__file__).resolve().parent
    shipped = json.loads((engine / "switch-registry.json").read_text(encoding="utf-8"))

    assert shipped == kernel_release_switch_registry.build_registry_document(engine)
def test_compact_receipt_parses_only_its_quoted_pytest_context(tmp_path):
    test_path = tmp_path / "tests" / "test_quota_feature.py"
    test_path.parent.mkdir()
    test_path.write_text(
        "from quota_core.ledger import Ledger\n"
        "def test_refund_uses_original_quota():\n"
        "    ledger = Ledger()\n"
        "    ledger.refund()\n"
        "    assert ledger.remaining == 1\n",
        encoding="utf-8",
    )
    product_path = tmp_path / "quota_core" / "ledger.py"
    product_path.parent.mkdir()
    product_path.write_text(
        "class Ledger:\n"
        "    def refund(self):\n"
        "        self.remaining = 3\n",
        encoding="utf-8",
    )
    context = (
        f'File "{test_path}", line 5, in test_refund_uses_original_quota\n'
        "E       assert 3 == 1\n"
    )
    output = (
        "pytest exit 1 — TESTS FAILED\n"
        "CHECK_FAILURE_SUMMARY execution_id=private-id status=FAIL "
        "assertion_context=" + repr(context)
        + " runner_tail='1 failed' stdout_bytes=999 "
        "wrapper_parse_error='assert remaining == 1'"
    )

    failure = kernel_visible_refresh.failure_from_output(
        output, repo_root=tmp_path,
        selectors=("tests/test_quota_feature.py::test_refund_uses_original_quota",),
    )

    assert failure.test_id == "tests/test_quota_feature.py::test_refund_uses_original_quota"
    assert (failure.observed, failure.expected) == ("3", "1")
    assert "execution_id" not in failure.cue
    assert "\\n" not in failure.cue


def test_product_owner_is_resolved_from_test_call_when_traceback_has_only_test_frame(
        tmp_path):
    test_path = tmp_path / "tests" / "test_quota_feature.py"
    test_path.parent.mkdir()
    test_path.write_text(
        "from quota_core.ledger import Ledger\n"
        "def test_refund_uses_original_quota():\n"
        "    ledger = Ledger()\n"
        "    ledger.refund()\n"
        "    assert ledger.remaining == 1\n",
        encoding="utf-8",
    )
    product_path = tmp_path / "quota_core" / "ledger.py"
    product_path.parent.mkdir()
    product_path.write_text(
        "class Ledger:\n"
        "    def refund(self):\n"
        "        self.remaining = 3\n",
        encoding="utf-8",
    )
    output = (
        "FAILED tests/test_quota_feature.py::test_refund_uses_original_quota - AssertionError\n"
        f'File "{test_path}", line 5, in test_refund_uses_original_quota\n'
        "E       assert 3 == 1\n"
    )

    failure = kernel_visible_refresh.failure_from_output(
        output, repo_root=tmp_path,
        selectors=("tests/test_quota_feature.py::test_refund_uses_original_quota",),
    )

    assert failure.owner == kernel_visible_refresh.ProductFrame("quota_core/ledger.py", 2)
    assert "Product owner: quota_core/ledger.py:2" in failure.cue


def test_pending_cues_are_filtered_by_candidate_revision(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, observation=_pytest_failure(tmp_path))
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")

    first = kernel_visible_refresh.refresh(runtime)
    assert runtime._visible_refresh_pending_cues[0]["candidate_revision"] == "rev-1"
    runtime.binding = lambda: {"product_revision": "rev-fixed"}
    runtime.outputs.append((0, "pytest: 2 passed\n"))
    fixed = kernel_visible_refresh.refresh(runtime)
    runtime.binding = lambda: {"product_revision": "rev-later"}
    runtime.outputs.append((1, _pytest_failure(tmp_path, observed=4)))
    later = kernel_visible_refresh.refresh(runtime)

    messages: list[dict[str, str]] = []
    assert first.status == "FAIL"
    assert fixed.status == "PASS"
    assert later.status == "FAIL"
    assert kernel_visible_refresh.append_pending_cues(messages, runtime) is True
    assert len(messages) == 1
    assert "Observed 4; expected 1" in messages[0]["content"]
    assert "Observed 3; expected 1" not in messages[0]["content"]


def test_detached_request_consumes_pending_cues_from_live_runtime(tmp_path, monkeypatch):
    from kernel_pilot import ACTIVE_RUNTIME

    runtime = _runtime(tmp_path, observation=_pytest_failure(tmp_path))
    runtime.journal = object()
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")
    kernel_visible_refresh.refresh(runtime)
    detached = copy.copy(runtime)
    token = ACTIVE_RUNTIME.set(runtime)
    try:
        messages: list[dict[str, str]] = []
        assert kernel_visible_refresh.append_pending_cues(messages, detached) is True
        assert len(messages) == 1
        assert runtime._visible_refresh_pending_cues == []

        second_messages: list[dict[str, str]] = []
        assert kernel_visible_refresh.append_pending_cues(
            second_messages, copy.copy(runtime)) is False
        assert second_messages == []
    finally:
        ACTIVE_RUNTIME.reset(token)


def test_compact_receipt_prefers_evaluated_assertion_values(tmp_path):
    test_path = tmp_path / "tests" / "test_quota_feature.py"
    test_path.parent.mkdir()
    context = (
        f'File "{test_path}", line 5, in test_refund_uses_original_quota\n'
        ">     assert remaining == 1\n"
        "E       assert 3 == 1\n"
    )
    output = (
        "pytest exit 1 — TESTS FAILED "
        "CHECK_FAILURE_SUMMARY execution_id=private-id status=FAIL "
        "assertion_context=" + repr(context)
        + " runner_tail='1 failed' stdout_bytes=999 "
        "wrapper_parse_error='assert remaining == 1'"
    )

    failure = kernel_visible_refresh.failure_from_output(
        output, repo_root=tmp_path,
        selectors=("tests/test_quota_feature.py::test_refund_uses_original_quota",),
    )

    assert (failure.observed, failure.expected) == ("3", "1")
    assert "Observed 3; expected 1" in failure.cue


def test_owner_is_resolved_from_unittest_setup_through_package_reexport(tmp_path):
    test_path = tmp_path / "tests" / "test_quota_feature.py"
    test_path.parent.mkdir()
    test_path.write_text(
        "from unittest import TestCase\n"
        "from quota_core import Ledger\n"
        "class TestRefund(TestCase):\n"
        "    def setUp(self):\n"
        "        self.ledger = Ledger()\n"
        "    def test_refund_uses_original_quota(self):\n"
        "        self.ledger.refund()\n"
        "        self.assertEqual(self.ledger.remaining, 1)\n",
        encoding="utf-8",
    )
    package = tmp_path / "quota_core"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from .ledger import Ledger\n",
        encoding="utf-8",
    )
    (package / "ledger.py").write_text(
        "class Ledger:\n"
        "    def refund(self):\n"
        "        self.remaining = 3\n",
        encoding="utf-8",
    )
    output = (
        "FAILED tests/test_quota_feature.py::TestRefund::test_refund_uses_original_quota "
        "- AssertionError\n"
        f'File "{test_path}", line 8, in test_refund_uses_original_quota\n'
        "E       AssertionError: 3 != 1\n"
    )

    failure = kernel_visible_refresh.failure_from_output(
        output, repo_root=tmp_path,
        selectors=("tests/test_quota_feature.py::TestRefund::test_refund_uses_original_quota",),
    )

    assert failure.owner == kernel_visible_refresh.ProductFrame("quota_core/ledger.py", 2)
    assert "Product owner: quota_core/ledger.py:2" in failure.cue


def test_pending_cues_drop_failures_from_older_candidate_revisions(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, observation=_pytest_failure(tmp_path, observed=3))
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")

    first = kernel_visible_refresh.refresh(runtime)
    runtime.binding = lambda: {"product_revision": "rev-2"}
    runtime.outputs.append((
        1, _pytest_failure(tmp_path, test_id="test_different_refund", observed=4)))
    second = kernel_visible_refresh.refresh(runtime)

    messages: list[dict[str, str]] = []
    delivered = kernel_visible_refresh.append_pending_cues(messages, runtime)

    assert first.status == second.status == "FAIL"
    assert delivered is True
    assert len(messages) == 1
    assert "test_different_refund" in messages[0]["content"]
    assert "Observed 4; expected 1" in messages[0]["content"]
    assert "test_refund_quota" not in messages[0]["content"]


def test_mixed_compact_receipts_use_the_first_failing_selector(tmp_path, monkeypatch):
    from kernel_check_receipts import compact_observation

    good = "tests/test_reserve.py"
    bad = "visible_tests/test_quota_feature.py"
    node = f"{bad}::test_refund_quota"
    passed = compact_observation({
        "status": "PASS", "selector": good, "runner_tail": "1 passed",
    })
    failed = compact_observation({
        "status": "FAIL", "selector": bad, "runner_tail": "1 failed",
        "assertion_context_preview": (
            ">     assert remaining == 1\n"
            "E     assert 3 == 1\n"
            f"FAILED {node} - assert 3 == 1"
        ),
    })
    runtime = _runtime(tmp_path, observation=(
        "pytest exit 1 — multi-selector oracle (2 selectors)\n"
        f"[{good}]\npytest exit 0\n{passed}\n\n"
        f"[{bad}]\npytest exit 1\n{failed}"
    ))
    runtime.owner.f2p_ids = (good, bad)
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")

    result = kernel_visible_refresh.refresh(runtime)

    assert result.status == "FAIL"
    assert result.failure is not None
    assert result.failure.test_id == node
    assert (result.failure.observed, result.failure.expected) == ("3", "1")


@pytest.mark.parametrize("layout", ["external", "staged", "compact"])
def test_recorded_refund_owner_is_the_product_action(tmp_path, monkeypatch, layout):
    from kernel_check_receipts import compact_observation

    root = tmp_path / "candidate"
    root.mkdir()
    product = root / "quota_core"
    product.mkdir()
    (product / "__init__.py").write_text("from .ledger import QuotaLedger\n")
    (product / "ledger.py").write_text(
        "class QuotaLedger:\n"
        "    def snapshot(self, account):\n"
        "        return self\n"
        "    def commit(self, account, reservation, key):\n"
        "        return self\n"
        "    def refund(self, account, reservation, amount, key):\n"
        "        pass\n"
    )
    name = "test_commit_retry_is_stable_and_refund_restores_original_window"
    test_body = (
        f"    def {name}(self):\n"
        '        reserve = getattr(self.ledger, "reserve", None)\n'
        '        self.assertTrue(callable(reserve), "QuotaLedger.reserve is required")\n'
        '        reservation = reserve("acct", 3, "request-2")\n'
        '        first = self.ledger.commit("acct", reservation.reservation_id, "commit-2")\n'
        '        self.assertEqual(\n'
        '            self.ledger.commit("acct", reservation.reservation_id, "commit-2"), first\n'
        '        )\n'
        '        self.ledger.refund("acct", reservation.reservation_id, 2, "refund-1")\n'
    )
    assertion = 'self.assertEqual(self.ledger.snapshot("acct").committed, 1)'
    test_file = "visible_tests/test_quota_feature.py"
    assertion_line = 34
    if layout == "staged":
        path = root / test_file
        path.parent.mkdir()
        prefix = (
            "from unittest import TestCase\n"
            "from quota_core import QuotaLedger\n"
            "class QuotaFeatureShapeTests(TestCase):\n"
            "    def setUp(self):\n"
            "        self.ledger = QuotaLedger()\n"
        )
        path.write_text(prefix + test_body + f"        {assertion}\n")
        assertion_line = len((prefix + test_body).splitlines()) + 1
    else:
        test_file = f"../external/{test_file}"
    node = f"{test_file}::QuotaFeatureShapeTests::{name}"
    traceback = (
        f"_ QuotaFeatureShapeTests.{name} _\n\n"
        + test_body
        + f">       {assertion}\n"
        + "E       AssertionError: 3 != 1\n\n"
        + f"{test_file}:{assertion_line}: AssertionError\n"
        + "=========================== short test summary info ============================\n"
        + f"FAILED {node}\n1 failed, 1 passed in 0.19s\n"
    )
    runtime = _runtime(root, observation=traceback)
    if layout == "compact":
        from kernel_check_receipts import record_check_output

        runtime.prepared_binding = {"product_revision": "rev-0"}
        receipt = record_check_output(
            runtime, selector=test_file, status="FAIL", exit_code=1, revision="rev-1",
            stdout=traceback,
            assertion_context=(
                f">       {assertion}\nE       AssertionError: 3 != 1\nFAILED {node}"
            ),
        )
        runtime.outputs[:] = [(1, compact_observation(receipt))]
    runtime.owner.f2p_ids = (test_file,)
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")

    result = kernel_visible_refresh.refresh(runtime)

    assert result.failure is not None
    assert result.failure.test_id == node
    assert (result.failure.observed, result.failure.expected) == ("3", "1")
    assert result.failure.owner == kernel_visible_refresh.ProductFrame("quota_core/ledger.py", 6)


@pytest.mark.parametrize("batched", [False, True])
def test_unchanged_failure_is_cued_once_across_product_revisions(tmp_path, monkeypatch, batched):
    runtime = _runtime(tmp_path, observation=_pytest_failure(tmp_path))
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")

    first = kernel_visible_refresh.refresh(runtime)
    messages: list[dict[str, str]] = []
    if not batched:
        assert kernel_visible_refresh.append_pending_cues(messages, runtime) is True
    runtime.binding = lambda: {"product_revision": "rev-2"}
    second = kernel_visible_refresh.refresh(runtime)
    next_messages: list[dict[str, str]] = []
    kernel_visible_refresh.append_pending_cues(next_messages, runtime)

    assert first.status == second.status == "FAIL"
    assert first.failure == second.failure
    assert len(runtime.calls) == 2
    assert messages + next_messages == [{"role": "user", "content": first.cue}]


def test_detached_rebuild_from_original_draft_keeps_the_request_cue(tmp_path, monkeypatch):
    from kernel_pilot import ACTIVE_RUNTIME

    runtime = _runtime(tmp_path, observation=_pytest_failure(tmp_path))
    runtime.journal = object()
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")
    monkeypatch.setenv("STATEFRAME_GREENFACT", "off")
    result = kernel_visible_refresh.refresh(runtime)
    draft = [{"role": "user", "content": "Task."}]
    token = ACTIVE_RUNTIME.set(runtime)
    try:
        first = copy.deepcopy(draft)
        kernel_greenfact.maybe_append_greenfact(first, copy.copy(runtime), request_id="request-1")
        rebuilt = copy.deepcopy(draft)
        kernel_greenfact.maybe_append_greenfact(rebuilt, copy.copy(runtime), request_id="request-1")
        kernel_greenfact.maybe_append_greenfact(rebuilt, copy.copy(runtime), request_id="request-1")
        next_request = copy.deepcopy(draft)
        kernel_greenfact.maybe_append_greenfact(
            next_request, copy.copy(runtime), request_id="request-2")
    finally:
        ACTIVE_RUNTIME.reset(token)

    assert first == rebuilt == [*draft, {"role": "user", "content": result.cue}]
    assert next_request == draft


def test_batch_drops_resolved_assertion_in_same_test(tmp_path, monkeypatch):
    first_output = (
        _pytest_failure(tmp_path, observed=3, expected=1)
        + ">     assert committed == 1\n"
    )
    later_output = (
        _pytest_failure(tmp_path, observed=4, expected=2)
        + ">     assert remaining == 2\n"
    )
    runtime = _runtime(tmp_path, observation=first_output)
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")

    first = kernel_visible_refresh.refresh(runtime)
    runtime.binding = lambda: {"product_revision": "rev-2"}
    runtime.outputs.append((1, later_output))
    later = kernel_visible_refresh.refresh(runtime)
    messages: list[dict[str, str]] = []
    assert kernel_visible_refresh.append_pending_cues(messages, runtime)

    assert first.status == later.status == "FAIL"
    assert messages == [{"role": "user", "content": later.cue}]


@pytest.fixture
def queued_cue_request(tmp_path, monkeypatch):
    from test_read_admission_qualification import seal_fixture

    capture, runtime, body, *_ = seal_fixture(tmp_path, monkeypatch)
    observation = _pytest_failure(tmp_path)
    runtime.required_public_selectors = lambda: ("tests/test_refunds.py::test_refund_quota",)
    runtime._visible_refresh_runner = lambda _selectors: {"exit_code": 1, "observation": observation}
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")
    monkeypatch.setenv("STATEFRAME_GREENFACT", "off")
    result = kernel_visible_refresh.refresh(runtime)
    assert result.status == "FAIL"
    return capture, runtime, body, {"role": "user", "content": result.cue}


@pytest.mark.parametrize("with_exchange", [False, True])
def test_qualified_request_places_cue_before_opaque_user_suffix(queued_cue_request, with_exchange):
    from kernel_final_wire_allocation import build_qualified_request
    from kernel_request_evidence_closure import SpanNeed
    from kernel_request_source_window import source_revision
    from kernel_working_set_proof import verify_certificate

    capture, runtime, body, cue = queued_cue_request
    path, source = "sample.py", "VALUE = 1\n"
    (runtime.owner.root / path).write_text(source)
    unit = SpanNeed(path, 1, 1, "target", "owned source", 0).as_dict()
    unit["unit_handle"] = "sample:1"
    runtime._request_source_closure.update(
        paths=[path], units=[unit], source_contents={path: source},
        revisions={path: source_revision(source)},
    )
    suffix = [
        {"role": "user", "content": "Keep the original input."},
        {"role": "user", "content": [{"type": "text", "text": "Continue."}]},
    ]
    exchange = []
    if with_exchange:
        exchange = [
            {"role": "assistant", "tool_calls": [{
                "id": "list-1", "type": "function",
                "function": {"name": "list_files", "arguments": "{}"},
            }]},
            {"role": "tool", "tool_call_id": "list-1", "content": "sample.py"},
        ]
    capture._framefit5_semantic_messages = [*body["messages"][:2], *exchange, *suffix]
    capture._framefit5_newest_user_suffix = tuple(copy.deepcopy(suffix))
    body["messages"][-1:-1] = [*suffix, *exchange]

    record = build_qualified_request(capture, runtime, body, endpoint="http://local/v1", key="")
    rows = json.loads(record.wire)["messages"]
    protected = [*suffix, *exchange]
    suffix_start = len(rows) - len(protected) - 1
    assert rows.count(cue) == 1
    assert rows.index(cue) < suffix_start
    assert rows[suffix_start:-1] == protected
    assert rows[-1]["content"].startswith("[WIRE VOLATILE TAIL]")
    assert verify_certificate(record.wire, capture._working_set_certificate)
    record.validate(capture, runtime)
    assert not getattr(runtime, "_visible_refresh_cued_failures", ())


def test_visible_cue_round_trips_final_cache_layout(queued_cue_request):
    from kernel_cache_layout_candidate import _checked_final_cache_projection
    from kernel_cache_layout_view import is_cache_layout, semantic_messages
    from test_final_cache_layout import _body

    capture, runtime, _, cue = queued_cue_request
    body = _body(exchange=True)
    rows = body["messages"]
    suffix = [{"role": "user", "content": "Latest input."}]
    rows[-3:-3] = suffix
    capture._framefit5_newest_user_suffix = tuple(suffix)

    projected = _checked_final_cache_projection(body)["messages"]
    assert is_cache_layout(projected)
    assert not kernel_visible_refresh.append_pending_cues(
        projected, runtime, request_id=capture.request_id)
    assert cue not in projected
    assert semantic_messages(projected) == rows

    assert kernel_visible_refresh.append_pending_cues(rows, runtime, request_id=capture.request_id)
    assert rows[-5:-3] == [cue, *suffix]
    projected = _checked_final_cache_projection(body)["messages"]
    assert projected.count(cue) == 1
    assert semantic_messages(projected) == rows


def test_visible_cue_is_placed_after_the_frame_tail(queued_cue_request):
    from test_final_cache_layout import _body

    capture, runtime, _, cue = queued_cue_request
    rows = _body(exchange=True)["messages"]
    suffix = [{"role": "user", "content": "Latest input."}]
    rows[-3:-3] = suffix
    capture._framefit5_newest_user_suffix = tuple(suffix)
    before = list(rows)

    assert kernel_visible_refresh.append_pending_cues(rows, runtime, request_id=capture.request_id)
    # The cue is appended at the very end, after the frame tail, never in
    # front of the newest user turn.
    assert rows == [*before, cue]
    assert rows.index(cue) > rows.index(suffix[0])
    assert rows[-2] == before[-1]


@pytest.mark.parametrize("stale", ["changed", "missing", "missing-cue-shaped"])
def test_visible_cue_cannot_fill_a_stale_captured_suffix(queued_cue_request, stale):
    from kernel_final_wire_allocation import build_qualified_request
    from kernel_working_set_stop import ReasonCode, WorkingSetSuspended

    capture, runtime, body, cue = queued_cue_request
    first = {"role": "user", "content": "Original first row."}
    second = {"role": "user", "content": "Original second row."}
    capture._framefit5_newest_user_suffix = (first, cue if stale == "missing-cue-shaped" else second)
    actual = [first]
    if stale == "changed":
        actual.append({**second, "content": "Changed second row."})
    body["messages"][-1:-1] = actual
    capture._framefit5_semantic_messages = [*body["messages"][:2], *actual]
    assert not kernel_visible_refresh.append_pending_cues(
        body["messages"], runtime, request_id=capture.request_id)
    assert cue not in body["messages"]

    with pytest.raises(WorkingSetSuspended) as stopped:
        build_qualified_request(capture, runtime, body, endpoint="http://local/v1", key="")
    assert stopped.value.suspension.reason_code is ReasonCode.SOURCE_SNAPSHOT_UNSTABLE
    assert capture.qualified_request is None
    assert not getattr(runtime, "_visible_refresh_cued_failures", ())


def test_wire_truth_replacement_keeps_the_unsent_cue(tmp_path, monkeypatch):
    import kernel_measurement
    import kernel_wire_truth_gate as truth
    from kernel_final_wire_allocation import build_qualified_request
    from kernel_pilot import ACTIVE_RUNTIME
    from kernel_request_reprepare import PreparationInput, prepare_replacement
    from test_read_admission_qualification import seal_fixture

    capture, runtime, body, plan, *_ = seal_fixture(
        tmp_path, monkeypatch, identity_content={"task": "refund accounting"})
    plan["new_output_target"] = "result.txt"
    capture._qualified_adapter = "test"
    capture._qualified_request_gate = lambda *_args: None
    capture._qualified_host_text_preparer = lambda messages, **_kwargs: (messages, {})
    observation = _pytest_failure(tmp_path)
    runtime.required_public_selectors = lambda: ("tests/test_refunds.py::test_refund_quota",)
    runtime._visible_refresh_runner = lambda _selectors: {"exit_code": 1, "observation": observation}
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")
    monkeypatch.setenv("STATEFRAME_GREENFACT", "off")
    token = ACTIVE_RUNTIME.set(runtime)
    try:
        result = kernel_visible_refresh.refresh(runtime)
        message = {"role": "user", "content": result.cue}
        old_id = capture.request_id
        preparation = PreparationInput.capture(capture, runtime, body)
        check_wire = truth.check_wire
        rejected = []

        def reject_original(wire, context, *, capture, **kwargs):
            if capture.request_id == old_id:
                rejected.append(wire)
                raise truth.WireTruthBlocked(("test_rejected_draft",))
            return check_wire(wire, context, capture=capture, **kwargs)

        monkeypatch.setattr(truth, "check_wire", reject_original)
        endpoint = "http://local/v1"
        with pytest.raises(truth.WireTruthBlocked):
            build_qualified_request(capture, runtime, body, endpoint=endpoint, key="")
        prepared = prepare_replacement(runtime, capture, preparation, body,
                                       deadline=None, endpoint=endpoint, key="")

        record = prepared.capture.qualified_request
        assert record.body["messages"].count(message) == 1
        assert result.failure.identity not in getattr(runtime, "_visible_refresh_cued_failures", ())

        def provider_reply(_capture, wire, *_args, **_kwargs):
            assert json.loads(wire)["messages"].count(message) == 1
            return b'{"choices": [{"message": {"role": "assistant", "content": "Repairing."}}]}'

        monkeypatch.setattr(kernel_measurement, "_request_bytes_for_capture", provider_reply)
        prepared.capture._send_transport_with_retries(
            record.body, record.wire, endpoint, "", admission=None, socket_timeout=1,
            deadline=None, wall_timeout=1, backend_identity={}, request_extensions={})
        assert result.failure.identity in runtime._visible_refresh_cued_failures
        following = copy.deepcopy(body["messages"])
        kernel_greenfact.maybe_append_greenfact(following, copy.copy(runtime), request_id="next")
        assert message not in following
    finally:
        ACTIVE_RUNTIME.reset(token)

    (original_wire,) = rejected
    assert json.loads(original_wire)["messages"].count(message) == 1
    assert prepared.capture.request_id != old_id
    assert prepared.messages.count(message) == 1


def test_batch_uses_latest_observed_value_for_same_assertion(tmp_path, monkeypatch):
    assertion = ">     assert remaining == 1\n"
    runtime = _runtime(tmp_path, observation=_pytest_failure(tmp_path) + assertion)
    monkeypatch.setenv("STATEFRAME_VISIBLE_REFRESH", "on")

    first = kernel_visible_refresh.refresh(runtime)
    runtime.binding = lambda: {"product_revision": "rev-2"}
    runtime.outputs.append((1, _pytest_failure(tmp_path, observed=2) + assertion))
    latest = kernel_visible_refresh.refresh(runtime)
    messages = []
    assert kernel_visible_refresh.append_pending_cues(messages, runtime)

    assert first.failure.observed == "3"
    assert latest.failure.observed == "2"
    assert messages == [{"role": "user", "content": latest.cue}]
