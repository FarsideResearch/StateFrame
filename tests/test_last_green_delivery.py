"""Budget stops export the last workspace that passed the full public check."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from _journal import journal_events, measurement_events
from kernel_plain_host import CheckOutcome, run_plain

from stateframe import best_checkpoint, cli
from stateframe.runner import final_candidate
from stateframe.scripted_endpoint import Script, serve

PRODUCT = "value.py"
PUBLIC = "tests/test_value.py"


@pytest.mark.host_sandbox
def test_composed_budget_stop_exports_the_green_tree(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("STATEFRAME_BEST_CHECKPOINT", "off")
    monkeypatch.setenv("STATEFRAME_CHECKPOINT", "off")
    examples = Path(__file__).resolve().parents[1] / "examples"
    repo = tmp_path / "repo"
    shutil.copytree(examples / "discount_bug", repo)
    script = json.loads((examples / "discount_bug.script.json").read_text(encoding="utf-8"))
    green_edit = script["steps"][1]["arguments"]
    script["steps"][3:] = [
        {
            "tool": "str_replace",
            "required": True,
            "arguments": {"path": green_edit["path"], "old_str": green_edit["new_str"],
                          "new_str": "    return 0.0"},
        },
        script["steps"][2],
    ]
    run = tmp_path / "run"
    endpoint = serve(Script(script))
    try:
        cli.main([
            "run", "--repo", str(repo), "--task", "Fix the pricing code so the tests pass.",
            "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{endpoint.server_port}/v1", "--model", "scripted",
            "--run-dir", str(run), "--python", sys.executable, "--test-python", sys.executable,
            "--max-turns", "5", "--quiet",
        ])
    finally:
        endpoint.shutdown()
        endpoint.server_close()

    events = measurement_events(run)
    receipts = [event for event in events if event["kind"] == "check_receipt"]
    first_pass = next(event for event in receipts if event.get("outcome") == "PASS")
    failed = next(event for event in receipts if event.get("outcome") == "BEHAVIOR_FAIL"
                  and event["sequence"] > first_pass["sequence"])
    green = [event for event in receipts if event.get("outcome") == "PASS"
             and event["sequence"] < failed["sequence"]][-1]
    stopped, = [event for event in events if event["kind"] == "final_product_no_candidate"]
    assert stopped["sequence"] > failed["sequence"]
    assert stopped["salvage_gradable"]
    assert json.loads((run / "spec.json").read_text())["best_checkpoint"] == "off"
    exported = final_candidate(run)[green_edit["path"]]
    assert green_edit["new_str"].encode() in exported
    assert (run / "workspace" / green_edit["path"]).read_bytes() == exported
    assert stopped["delivered"] == "last_green"
    assert stopped["receipt_id"] == green["receipt_id"]


@pytest.mark.parametrize(("trees", "expected", "receipt_index"), [
    pytest.param((("A", 0), ("B", 1)), "A", 0, id="pass-then-behavior-fail"),
    pytest.param((("A", 1), ("B", 1)), "B", None, id="never-green"),
    pytest.param((("A", 1), ("B", 0)), "B", 1, id="current-tree-green"),
    pytest.param((("A", 0), ("B", 0)), "B", 1, id="latest-green-wins"),
])
def test_budget_stop_delivers_last_public_green(tmp_path, trees, expected, receipt_index):
    worker = tmp_path / "worker"
    (worker / "scratch").mkdir(parents=True)
    row = {
        "_bridge_capture": str(worker / "candidates"),
        "path": PRODUCT,
        "parent_src": "VALUE = 'parent'\n",
        "files": {PRODUCT: {"parent_src": "VALUE = 'parent'\n"}},
        "public_tests": {PUBLIC: "def test_value(): assert True\n"},
        "public_check_paths": [PUBLIC],
    }
    actions = []
    for tree, _ in trees:
        actions.extend([
            ("write_file", {"path": PRODUCT, "content": f"VALUE = {tree!r}\n"}),
            ("run_tests", {"args": PUBLIC}),
        ])
    replies = iter(enumerate(actions))

    def provide(_body, _timeout):
        index, (name, arguments) = next(replies)
        return {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [{
            "id": str(index), "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }]}}]}

    exit_codes = dict(trees)

    def check(_argv, root, _env):
        candidate = (root / PRODUCT).read_text().split("'")[1]
        exit_code = exit_codes[candidate]
        return CheckOutcome(exit_code=exit_code, output="1 failed" if exit_code else "1 passed")

    outcome = run_plain(row, worker, provider=provide, check_runner=check, environ={
        "DS_MODEL": "scripted", "STATEFRAME_PLAIN_MAX_REQUESTS": str(len(actions)),
    })

    assert outcome["end"] == "request_cap"
    assert outcome["settlement"]["status"] == "NO_CANDIDATE"
    events = journal_events(worker / "plain")
    checks = [event for event in events if event["kind"] == "check_receipt"]
    assert [event["receipt"]["exit_code"] for event in checks] == [code for _, code in trees]
    assert all(event["receipt"]["selectors"] == [PUBLIC] for event in checks)
    expected_bytes = f"VALUE = {expected!r}\n".encode()
    assert final_candidate(tmp_path)[PRODUCT] == expected_bytes
    stopped, = [event for event in events if event["kind"] == "final_product_no_candidate"]
    assert stopped["salvage_gradable"]
    if receipt_index is None:
        assert stopped["delivered"] == "latest"
        assert stopped["receipt_id"] is None
    else:
        assert stopped["delivered"] == "last_green"
        assert stopped["receipt_id"] == f"plain-check:{checks[receipt_index]['sequence']}"

        def unexpected_rescore(_root):
            pytest.fail("receipt-backed delivery should bypass checkpoint rescoring")

        parent = tmp_path / "parent"
        parent.mkdir()
        _, files, report = best_checkpoint.choose(tmp_path, parent, test_runner=unexpected_rescore)
        assert files[PRODUCT] == expected_bytes
        assert report["receipt_id"] == stopped["receipt_id"]


def test_workspace_objects_publish_the_retained_green_proposal(tmp_path, monkeypatch):
    import kernel_bridge_evidence as evidence
    from kernel_workspace_candidate import ProposalCapture
    from test_workspace_record_migration import _bind

    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    monkeypatch.setenv("STATEFRAME_HOME", str(home))
    monkeypatch.setenv("STATEFRAME_WORKSPACE_OBJECTS", "on")
    run = tmp_path / "run"
    parent = run / "parent"
    parent.mkdir(parents=True)
    (parent / PRODUCT).write_bytes(b"parent")
    root = tmp_path / "workspace"
    root.mkdir()
    (root / PRODUCT).write_bytes(b"green")
    # The host-controlled run directory check rejects group/other-writable dirs; pin modes so the
    # test does not depend on the caller's umask (0002 hosts made mkdir produce 0775).
    for directory in (run, parent, root):
        directory.chmod(0o755)
    consumers = _bind(run, root, monkeypatch)
    assert consumers is not None
    monkeypatch.setattr(evidence, "capture_candidate", ProposalCapture(run, parent, compact=True))
    dest = run / "worker" / "candidates"
    row = {"path": PRODUCT, "files": {PRODUCT: {}}}
    delivery = evidence.CandidateDelivery(str(dest), row)
    delivery.remember(root, ("passing-receipt",), 1)
    checkpoint = json.loads(json.dumps(delivery.snapshot()))
    (root / PRODUCT).write_bytes(b"regression")

    restored = evidence.CandidateDelivery(str(dest), row)
    restored.restore(checkpoint)
    restored.capture_latest(root, 1)
    restored.publish(root, 0, accepted=False)

    assert (root / PRODUCT).read_bytes() == b"regression"
    assert final_candidate(run)[PRODUCT] == b"green"
    assert restored.fields["receipt_id"] == "passing-receipt"


@pytest.mark.usefixtures("isolated_pilot_context")
@pytest.mark.parametrize(("last_outcome", "prior_failure", "expanded_suite"), [
    pytest.param("BEHAVIOR_FAIL", False, False, id="post-green-regression"),
    pytest.param("PASS", False, False, id="completion-blocked-by-witness"),
    pytest.param("PASS", True, False, id="full-pass-after-failure-at-same-revision"),
    pytest.param("BEHAVIOR_FAIL", False, True, id="newly-released-public-check"),
])
def test_composed_delivery_uses_settled_native_checks_for_the_full_public_suite(
        tmp_path, monkeypatch, last_outcome, prior_failure, expanded_suite):
    from kernel_bridge_evidence import CandidateDelivery
    from kernel_check_truth_adapter import (
        begin_check_execution,
        record_native_observation,
    )
    from kernel_verdict import UNRESOLVED, Verdict
    from test_rp3_completion_evidence_work import SELECTOR, _runtime

    from stateframe.engine.probes.react_repair import _record_final_product_no_candidate

    runtime = _runtime(tmp_path, monkeypatch)
    runtime.test_receipts.clear()
    root = runtime.owner.root
    product = runtime.target
    base_binding = runtime.binding()
    runtime.binding = lambda **_: dict(base_binding, product_revision=product.read_text())
    required = (SELECTOR, "test_other.py")
    (root / required[1]).write_text("def test_other(): assert True\n")
    runtime.owner.f2p_ids = required[:1] if expanded_suite else required
    candidate_dir = tmp_path / "worker" / "candidates"
    row = {"path": product.name, "files": {product.name: {}}, "parent_src": product.read_text()}
    delivery = CandidateDelivery(str(candidate_dir), row)
    runtime._capture_public_green_for_delivery = lambda ids: delivery.remember(root, ids, 1)

    def observe(selectors, *, outcome):
        binding = runtime.binding()
        execution = begin_check_execution(runtime, selector=", ".join(selectors),
                                          binding=binding, selector_scope=selectors)
        pending = record_native_observation(
            runtime, execution_id=execution, selector=", ".join(selectors), selector_scope=selectors,
            status="UNKNOWN", finalize=False,
        )
        exit_code = int(outcome != "PASS")
        event = runtime.journal.emit(
            "test_subprocess_completed", producer="test_subprocess", selectors=list(selectors),
            binding=binding, after_binding=binding, binding_stable=True, exit_code=exit_code,
        )
        runtime._record_test_completion_receipt(event, (pending,))
        return record_native_observation(
            runtime, execution_id=execution, selector=", ".join(selectors), selector_scope=selectors,
            status="PASS" if exit_code == 0 else "FAIL", outcome=outcome, exit_code=exit_code,
            reached_observation=True, execution_complete=True,
        )

    product.write_text("VALUE = 'A'\n")
    green = observe(runtime.owner.f2p_ids, outcome="PASS")
    runtime.owner.f2p_ids = required
    product.write_text("VALUE = 'B'\n")
    if prior_failure:
        observe(required, outcome="BEHAVIOR_FAIL")
    observe(required[:1], outcome="PASS")
    if last_outcome == "PASS" and not prior_failure:
        # Completion can remain blocked after a host archives an authored witness.
        reason = "TASK_OWNED_PUBLIC_HARNESS_CHANGED"
        runtime.live_projection = SimpleNamespace(frame={"world": {
            "completion_verdict": Verdict(UNRESOLVED, [], [reason]).to_dict(),
        }})
    latest = observe(required, outcome=last_outcome)
    assert latest["outcome"] == last_outcome
    if prior_failure:
        assert runtime.public_test_verdict().state == "CONFLICT"
    if last_outcome == "PASS":
        if not prior_failure:
            assert runtime.public_test_verdict().reason_codes == [reason]
        green = latest
    delivery.publish(root, 0, accepted=False)
    expected = "B" if last_outcome == "PASS" else "A"
    assert final_candidate(tmp_path)[product.name] == f"VALUE = {expected!r}\n".encode()
    assert _record_final_product_no_candidate(
        runtime, result="BLOCKED", product_files_changed=1, manifest_written=False,
        delivery=delivery.fields,
    )
    events = map(json.loads, runtime.journal.path.read_text().splitlines())
    stopped = next(event for event in events if event["kind"] == "final_product_no_candidate")
    assert stopped["delivered"] == "last_green"
    assert stopped["receipt_id"] == green["receipt_id"]
