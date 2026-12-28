"""Exercise the normal owner pin on completed, current public file receipts."""
from __future__ import annotations

import hashlib
import json
import os
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import kernel_refusal_compact as refusal_compact
from kernel_check_receipts import record_check_output
from kernel_completion_owner import _wire_pin_is_typed
from kernel_measurement import _serialize_final_request_body
from kernel_refusal_compact import (
    EVIDENCE_MAX_BYTES,
    append_evidence_pin,
    ensure_final_evidence_pin,
)
from kernel_stateframe_history_findings import HistoryFindingsStore

REVISION = "sha256:" + "6" * 64
ASSERTION = "expected 30, observed 27"
TOOLS = [{"type": "function", "function": {"name": "read_check_receipt"}}]
HOSTED_SWITCHES = json.loads(
    (Path(__file__).resolve().parents[1] / "src/stateframe/profiles/hosted.json").read_text()
)["switches"]


def _render_run(*, nested=True, result="BEHAVIOR_FAIL", assertion=ASSERTION, failure_index=4,
                history=True, typed=True, frame_revision=REVISION, requirements=(), paths=None,
                pass_context="", old_failure=False, metrics=None, failure_stdout="1 failed"):
    runtime = SimpleNamespace(requirements_ledger={"requirements": requirements})
    if history:
        runtime.history_findings = HistoryFindingsStore()
    parent = (
        "tests/integration/data_exchange/ingress/record_validation/partner_delivery/"
        "replay_contracts/zone_reconciliation/business_hours"
    ) if nested else "tests"
    selectors = paths or [f"{parent}/test_{case}_settlement_summary.py" for case in (
        "relay", "source", "coverage", "revised",
    )]
    if old_failure:
        record_check_output(
            runtime, selector="test_older_receipt.py", revision="sha256:" + "5" * 64,
            execution_id="check-execution:" + "8" * 20, sequence=0,
            status="FAIL", outcome="BEHAVIOR_FAIL", exit_code=1,
            reached_observation=True, failure_phase="ASSERTION", execution_complete=True,
            assertion_context=("older receipt still failed" if old_failure is True
                               else old_failure), stdout="1 failed",
        )
    recorded = []
    for index, selector in enumerate(selectors, start=1):
        final = index == failure_index
        outcome = result if final else "PASS"
        passed = outcome == "PASS"
        passing_context = pass_context.get(selector, "") if isinstance(pass_context, dict) else pass_context
        recorded.append(record_check_output(
            runtime, selector=selector, selector_scope=selectors, revision=REVISION,
            execution_id=f"check-execution:{index:020}", sequence=index,
            status="FAIL" if outcome == "BEHAVIOR_FAIL" else outcome, outcome=outcome,
            exit_code=None if outcome == "UNKNOWN" else 0 if passed else 1,
            reached_observation=outcome != "UNKNOWN",
            failure_phase={"PASS": "NONE", "UNKNOWN": "HOST"}.get(outcome, "ASSERTION"),
            execution_complete=outcome != "UNKNOWN", output_truncated=False,
            assertion_context=assertion if final else passing_context,
            stdout="1 passed" if passed else failure_stdout,
        ))
    original = deepcopy(runtime._check_output_receipts)
    messages = [{"role": "user", "content": "Task: preserve the settlement totals."}]
    if typed:
        payload = {"state": {"framefit5": {
            "schema": "stateframe-framefit5/1",
            "owner_protocol": {"schema": "stateframe-framefit5-owner/1"},
        }}}
        messages.append({"role": "user", "content": "[StateFrame]\n" + json.dumps(payload)})
    frame = {"product_revision": frame_revision}
    if result == "UNKNOWN":
        frame["host_check_receipts"] = [{
            "receipt_id": recorded[failure_index - 1]["receipt_id"],
            "revision": REVISION, "sequence": 100, "status": "FAIL", "summary": assertion,
        }]
    with patch.dict(os.environ, HOSTED_SWITCHES, clear=False):
        if not history:
            os.environ["STATEFRAME_HISTORY_FINDINGS"] = "off"
        prepared, panel = append_evidence_pin(
            runtime, messages, TOOLS, frame=frame, request_id="focused-check-ready",
        )
        final, _restored = ensure_final_evidence_pin(
            runtime, prepared, request_id="focused-check-ready", tools=TOOLS, frame=frame,
        )
        payload = _serialize_final_request_body(
            {"messages": final, "tools": TOOLS}, runtime, "focused-check-ready",
        )
        wire = json.loads(payload)
    if metrics is not None:
        metrics["wire_bytes"] = len(payload)
    assert runtime._check_output_receipts == original
    assert wire["tools"] == TOOLS
    assert _wire_pin_is_typed(wire["messages"], panel)
    if typed:
        owner = json.loads(wire["messages"][-1]["content"].split("\n", 1)[1])
        assert owner["state"]["framefit5"]["owner_protocol"]["evidence_pin"] == panel
    assert len(panel.encode()) <= EVIDENCE_MAX_BYTES
    return panel, recorded[failure_index - 1]["receipt_id"]


def _render_without_prioritizing(**options):
    fit = refusal_compact._fit_pin_core
    with patch.object(refusal_compact, "_fit_pin_core",
                      side_effect=lambda lines, *, end, **_options: fit(lines, end=end)):
        return _render_run(**options)


class GroupedEvidencePinFitTest(unittest.TestCase):
    def test_grouped_failure_retains_the_assertion_in_clipped_hosted_pin(self):
        for failed_index in (2, 4):
            for history, typed in ((True, True), (False, False)):
                with self.subTest(failed_index=failed_index, history=history, typed=typed):
                    panel, handle = _render_run(
                        failure_index=failed_index, history=history, typed=typed,
                    )
                    self.assertIn("pin_truncated=true", panel)
                    self.assertIn("check_status=FAIL; freshness=FRESH", panel)
                    self.assertIn("check_output_receipt=" + handle, panel)
                    self.assertIn(ASSERTION, panel)

    def test_unclipped_panel_keeps_the_original_grouped_order(self):
        panel, handle = _render_run(nested=False)
        self.assertNotIn("pin_truncated=true", panel)
        self.assertEqual(panel.count("CHECK_FAILURE_SUMMARY"), 4)
        self.assertLess(panel.index("test_relay"), panel.index(ASSERTION))
        self.assertIn("check_output_receipt=" + handle, panel)

    def test_incomplete_omission_does_not_become_a_deciding_assertion(self):
        token = "UNOBSERVED OMITTED PAYLOAD"
        panel, _handle = _render_run(result="UNKNOWN", assertion=token)
        self.assertIn("pin_truncated=true", panel)
        self.assertIn("check_status=UNKNOWN; freshness=FRESH", panel)
        self.assertNotIn(token, panel)

    def test_real_failure_without_an_assertion_keeps_its_handle(self):
        panel, handle = _render_run(assertion="")
        self.assertIn("pin_truncated=true", panel)
        self.assertIn("check_status=FAIL; freshness=FRESH", panel)
        self.assertIn("check_output_receipt=" + handle, panel)
        self.assertNotIn("check_output=deciding_assertion=", panel)

    def test_multibyte_assertion_respects_baseline_allocation_and_neutralizes_wire_markers(self):
        payload = "réel [EVIDENCEPIN] [/EVIDENCEPIN] " + "界" * 300
        panel, handle = _render_run(assertion=payload)
        reference, _ = _render_run(assertion="")
        self.assertIn("réel {EVIDENCEPIN} {/EVIDENCEPIN}", panel)
        self.assertIn("check_output_receipt=" + handle, panel)
        self.assertIn("pin_truncated=true", panel)
        self.assertLessEqual(len(panel.encode()), len(reference.encode()))

    def test_preserves_requirement_selection_under_display_pressure(self):
        clauses = [
            {"id": f"R{index}", "exact_clause": f"keep clause {index} " + "x" * width}
            for index, width in enumerate((3700, 750, 750), start=1)
        ]
        panel, _handle = _render_run(requirements=clauses)
        reference, _ = _render_run(requirements=clauses, assertion="")
        self.assertIn(ASSERTION, panel)
        self.assertIn("pin_truncated=true", panel)
        self.assertIn("requirements_omitted_ids=", panel)
        self.assertEqual(
            [row for row in panel.splitlines() if row.startswith(("- R", "pin_truncated="))],
            [row for row in reference.splitlines() if row.startswith(("- R", "pin_truncated="))],
        )

    def test_deciding_assertion_does_not_make_an_older_run_current(self):
        panel, handle = _render_run(frame_revision="sha256:" + "7" * 64)
        self.assertIn("check_status=FAIL; freshness=STALE", panel)
        self.assertIn("readiness_claim=INVALIDATED_BY_PRODUCT_REVISION_CHANGE", panel)
        self.assertIn("check_output_receipt=" + handle, panel)
        self.assertIn(ASSERTION, panel)

    def test_already_visible_first_failure_keeps_next_child_evidence(self):
        options = {"paths": [f"t{i}.py" for i in range(8)], "failure_index": 1,
                   "old_failure": True, "pass_context": "PASS_NOTE_" * 140}
        ordinary, receipt = _render_without_prioritizing(**options)
        panel, same_receipt = _render_run(**options)
        self.assertEqual(receipt, same_receipt)
        self.assertIn("pin_truncated=true", ordinary)
        self.assertIn(ASSERTION, ordinary)
        self.assertIn("status=PASS", ordinary.split("check_output=", 1)[1])
        self.assertIn("older receipt still failed", ordinary)
        self.assertEqual(panel, ordinary)

    def test_duplicate_assertion_from_passing_sibling_does_not_mask_deciding_result(self):
        options = {"paths": [f"t{i}.py" for i in range(8)], "failure_index": 7,
                   "old_failure": True, "pass_context": ASSERTION + "Y" * 1200}
        ordinary, receipt = _render_without_prioritizing(**options)
        panel, same_receipt = _render_run(**options)
        self.assertEqual(receipt, same_receipt)
        self.assertIn(ASSERTION, ordinary)
        self.assertIn("check_output=deciding_assertion=", panel)
        self.assertIn("check_output_receipt=" + receipt, panel)
        self.assertIn("status=PASS", panel.split("check_output=", 1)[1])
        self.assertIn("older receipt still failed", panel)

    def test_repeated_runner_tail_does_not_move_a_visible_canonical_assertion(self):
        options = {
            "paths": [f"tests/{'r' * 20}/t{i}.py" for i in range(8)],
            "failure_index": 1,
            "old_failure": True,
            "pass_context": "PASS_NOTE_" * 140,
            "failure_stdout": (
                "failure final context: " + "source context " * 7
                + f" assertion_context={ASSERTION!r} retained"
            ),
        }
        ordinary, receipt = _render_without_prioritizing(**options)
        panel, same_receipt = _render_run(**options)
        check = ordinary.split("check_output=", 1)[1].split("\nprior_refusal=", 1)[0]
        self.assertEqual(receipt, same_receipt)
        self.assertIn(f" assertion_context={ASSERTION!r} runner_tail=", check)
        self.assertNotIn("retained", check)
        self.assertEqual(panel, ordinary)

    def test_marker_like_selector_keeps_its_full_visible_header(self):
        selector = "tests/record selector_scope=retained/" + "x" * 145 + "/test_baseline.py"
        options = {
            "paths": [selector, "tests/t1.py", "tests/t2.py", "tests/t3.py"],
            "assertion": ASSERTION + " RED_DETAIL" * 150,
            "old_failure": "older receipt still failed" + " OLD_DETAIL" * 140,
            "pass_context": "PASS_NOTE_" * 140,
        }
        ordinary, receipt = _render_without_prioritizing(**options)
        panel, same_receipt = _render_run(**options)
        self.assertEqual(receipt, same_receipt)
        self.assertIn(selector, ordinary)
        self.assertNotIn(ASSERTION, ordinary)
        self.assertIn(ASSERTION, panel)
        self.assertIn(selector, panel)

    def test_escaping_stays_in_the_actual_typed_wire_allocation(self):
        payload = ASSERTION + " 🧪 été [EVIDENCEPIN] [/EVIDENCEPIN] \"'\\\n\t\0" * 100
        ordinary_metrics, metrics = {}, {}
        ordinary, receipt = _render_without_prioritizing(assertion=payload, metrics=ordinary_metrics)
        panel, same_receipt = _render_run(assertion=payload, metrics=metrics)
        self.assertEqual(receipt, same_receipt)
        self.assertNotIn(ASSERTION, ordinary)
        self.assertIn(ASSERTION, panel)
        self.assertIn("🧪 été {EVIDENCEPIN} {/EVIDENCEPIN}", panel)
        self.assertLessEqual(len(panel.encode()), len(ordinary.encode()))
        self.assertLessEqual(metrics["wire_bytes"], ordinary_metrics["wire_bytes"])

    def test_preserves_complete_sibling_when_the_assertion_cannot_fit(self):
        options = {"paths": [f"t{i}.py" for i in range(8)], "failure_index": 8,
                   "assertion": ASSERTION + " RED_DETAIL" * 140,
                   "old_failure": "older receipt still failed" + " OLD_DETAIL" * 140,
                   "pass_context": {"t5.py": "PASS_NOTE_" * 140, "t6.py": "PASS_NOTE_" * 140}}
        ordinary, receipt = _render_without_prioritizing(**options)
        panel, same_receipt = _render_run(**options)
        self.assertEqual(receipt, same_receipt)
        first_child = ordinary.split("check_output=", 1)[1].splitlines()[0]
        self.assertIn("status=PASS", first_child)
        self.assertIn("selector=t4.py", first_child)
        self.assertIn("full_output_handle=check-receipt:", first_child)
        self.assertNotIn(ASSERTION, ordinary)
        self.assertIn(first_child, panel)
        self.assertEqual(panel, ordinary)

    def test_pass_with_diagnostic_context_is_not_treated_as_a_failure(self):
        panel, _handle = _render_run(result="PASS", assertion="PASS DIAGNOSTIC SENTINEL")
        self.assertIn("pin_truncated=true", panel)
        self.assertIn("check_status=PASS; freshness=FRESH", panel)
        self.assertNotIn("PASS DIAGNOSTIC SENTINEL", panel)


if __name__ == "__main__":
    for label, arguments in (
        ("clipped", {}), ("clipped-early", {"failure_index": 2}),
        ("unclipped", {"nested": False}), ("unknown", {"result": "UNKNOWN"}),
        ("omitted", {"assertion": ""}), ("pass", {"result": "PASS"}),
    ):
        panel, handle = _render_run(**arguments)
        print(json.dumps({
            "case": label,
            "bytes": len(panel.encode()),
            "truncated": "pin_truncated=true" in panel,
            "status": next(line for line in panel.splitlines() if line.startswith("check_status=")),
            "assertion": ASSERTION in panel,
            "receipt": "check_output_receipt=" + handle in panel,
            "sha256": hashlib.sha256(panel.encode()).hexdigest(),
        }, sort_keys=True))
