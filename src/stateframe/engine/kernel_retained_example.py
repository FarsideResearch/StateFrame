"""Keep an executed counterexample distinct from a later test with the same name.

Only a new test explicitly exercised in this run can arm the observation. Recheck
the still-live file at most once after a product edit. Never run retired source,
modify the worktree, grant coverage, change a verdict or hold submission.
"""
from __future__ import annotations

import hashlib
import logging
import re
import time
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace

_LOG = logging.getLogger(__name__)
_NODE = re.compile(r"(?:[\w.-]+/)*test_[\w.-]+\.py(?:::[A-Za-z_]\w*)+")
_SHA = re.compile(r"sha256:[a-f0-9]{64}")
_HEADER = "Changed test coverage (advisory)"
_TIMEOUT = 8.0
_DELIVERY_LIMIT = 1
_MAX_AGE_STEPS = 8
CHECKPOINT_KEY = "retained_example"
SUBMISSION_KEY = "retained_example_wire"


@dataclass(frozen=True)
class Example:
    node: str
    source: str
    revision: str
    context: str
    observation: str
    origin_revision: str
    execution_id: str
    receipt_id: str
    recheck_event_id: str | None = None

    @property
    def path(self) -> str:
        return self.node.partition("::")[0]


def _context(binding: Mapping, path: str) -> str:
    from kernel_measurement import digest

    rest = tuple(sorted((name, value) for name, value in binding["harness_files"].items()
                        if name != path))
    return digest((rest, *(binding.get(k) for k in (
        "environment_revision", "policy_identity", "authorization_scope", "tenant_identity"))))


def _exact_completion(row: Mapping, *, node: str, source: str, revision: str, context: str,
                      execution_id: str, receipt_id: str, exit_code: int) -> bool:
    bound = row.get("binding")
    path = node.partition("::")[0]
    return (row.get("binding_stable") is True and row.get("selector_scope") == [node]
            and not row.get("replay_green_injected")
            and type(row.get("exit_code")) is int and row["exit_code"] == exit_code
            and row.get("canonical_check_execution_ids") == [execution_id]
            and row.get("canonical_check_receipt_ids") == [receipt_id]
            and isinstance(bound, Mapping) and bound.get("product_revision") == revision
            and bound.get("harness_files", {}).get(path) == source and _context(bound, path) == context)


def _completion(runtime, execution_id: str) -> Mapping | None:
    """Resolve canonical execution ownership independently of completion order."""
    match = None
    for row in runtime.test_receipts:
        if not isinstance(row, Mapping) or execution_id not in row.get("canonical_check_execution_ids", ()):
            continue
        if match is not None:
            return None
        match = row
    return match


def _origin(runtime, pending: Example) -> Mapping | None:
    row = _completion(runtime, pending.execution_id)
    if row is not None and _exact_completion(
        row, node=pending.node, source=pending.source, revision=pending.origin_revision,
        context=pending.context, execution_id=pending.execution_id, receipt_id=pending.receipt_id,
        exit_code=1,
    ):
        return row
    return None


def _fresh(runtime, pending: Example, binding: Mapping) -> bool:
    origin = _origin(runtime, pending)
    step = getattr(getattr(runtime, "owner", None), "current_step", 0)
    observed_step = origin.get("step") if origin is not None else None
    return (type(step) is int and type(observed_step) is int and observed_step >= 0
            and 0 <= step - observed_step <= _MAX_AGE_STEPS
            and pending.context == _context(binding, pending.path))


def _eligible(runtime, node: str, binding: Mapping) -> bool:
    if not _NODE.fullmatch(node) or len(node) > 240:
        return False
    path = node.partition("::")[0]
    if any(part.startswith((".", "-")) for part in path.split("/")):
        return False
    parent = getattr(runtime, "_row_role_parent_binding", None)
    if not isinstance(parent, Mapping) or not parent.get("product_files"):
        return False
    if any(path in parent.get(section, {}) for section in ("product_files", "harness_files")):
        return False
    current = binding.get("harness_files", {}).get(path)
    return bool(isinstance(current, str) and _SHA.fullmatch(current)
                and binding.get("product_revision"))


def _failure(report, node: str) -> str:
    from kernel_visible_regression import read_failures

    if (not report or report.get("complete") is not True
            or report.get("outcomes") != {node: "failed"}):
        return ""
    message, _ = read_failures(report).get(node, ("", ""))
    return message if message.startswith(("AssertionError", "assert ")) else ""


def observe(runtime, node, binding, report, receipt) -> None:
    """Accept only a settled, complete execution of the exact named test."""
    if (not isinstance(node, str) or not isinstance(binding, Mapping)
            or not report or report.get("complete") is not True):
        return
    from kernel_check_receipts import _execution_receipt_id

    execution_id, receipt_id = receipt.get("execution_id"), receipt.get("receipt_id")
    revision = binding.get("product_revision")
    if (not _identifier(execution_id) or not isinstance(revision, str) or not _SHA.fullmatch(revision)
            or _execution_receipt_id(execution_id) != receipt_id
            or receipt.get("selector_scope") != [node] or receipt.get("revision") != revision
            or receipt.get("execution_complete") is not True):
        return
    path = node.partition("::")[0]
    source = binding.get("harness_files", {}).get(path)
    if not isinstance(source, str) or not _SHA.fullmatch(source):
        return
    context = _context(binding, path)
    completion = _completion(runtime, execution_id)
    outcome = receipt.get("outcome")
    if (outcome not in ("PASS", "BEHAVIOR_FAIL") or completion is None
            or not _exact_completion(completion, node=node, source=source, revision=revision, context=context,
                                     execution_id=execution_id, receipt_id=receipt_id,
                                     exit_code=0 if outcome == "PASS" else 1)):
        return
    pending = getattr(runtime, "_retained_example", None)
    same_check = bool(pending and (pending.node, pending.source, pending.context) == (node, source, context))
    if outcome == "PASS":
        if same_check and report.get("outcomes") == {node: "passed"}:
            runtime._retained_example = None
            runtime._example_deliveries = ()
        return
    # A resumed run may include the authored file in its refreshed parent
    # inventory. Only that exact known check can keep its existing authority.
    if not same_check and not _eligible(runtime, node, binding):
        return
    if pending and (pending.execution_id == execution_id
                    or (same_check and pending.revision == revision)
                    or (not same_check and _fresh(runtime, pending, binding)
                        and not getattr(runtime, "_example_deliveries", ()))):
        return
    if (receipt.get("reached_observation") is not True or receipt.get("failure_phase") != "OBSERVATION"
            or receipt.get("failure_phases", ["CALL"]) != ["CALL"]):
        return
    detail = _failure(report, node)
    if not detail:
        return
    runtime._retained_example = Example(
        node, source, revision, context, detail, revision, execution_id, receipt_id)
    runtime._example_deliveries = ()
    runtime.journal.emit("retained_example_observed", node=node, source=source,
                         revision=revision, context=context, observation=detail,
                         execution_id=execution_id, receipt_id=receipt_id, dispatch=False)


def _headroom(parent, now: float) -> bool:
    if parent is None:
        return True
    if parent.deadline is not None and parent.deadline - now < _TIMEOUT + 30:
        return False
    for kind, reserve in (("tool_work", 4), ("tests", 2), ("total", 8)):
        limit = parent.limits[kind]
        if limit is not None and limit - parent.used[kind] <= reserve:
            return False
    return True


def _has_capacity(budget, now: float) -> bool:
    if budget is None or not budget.qualify_admission(
            model_decisions=1, tool_attempts=1, automatic_checks=3, terminal_reserves=1):
        return False
    remaining = budget._sandbox_seconds_remaining(now)
    return remaining is None or remaining >= _TIMEOUT + 30


def _funded(budget, node: str, now: float) -> bool:
    """Use the ordinary automatic check allowance and leave room for closure."""
    return _has_capacity(budget, now) and budget.charge_automatic_check(selector=node)


def _covers_node(root: Path, selectors: object, node: str) -> bool:
    """Match only unfiltered native pytest selections inside the workspace."""
    if not isinstance(selectors, (list, tuple)):
        return False
    relative, _, name = node.partition("::")
    source = root / relative
    if source.resolve() != source or not source.is_file():
        return False
    for selector in selectors:
        if not isinstance(selector, str) or not selector or selector.startswith("-"):
            continue
        path, separator, chosen = selector.partition("::")
        if not path:
            continue
        target = root / path
        if target.resolve() != target or not target.is_relative_to(root):
            continue
        if target == source and (not separator or chosen and (
                name == chosen or name.startswith(chosen + "::"))):
            return True
        if not separator and target.is_dir() and source.is_relative_to(target):
            return True
    return False


def _authorized(runtime, row: Mapping, root: Path, node: str) -> bool:
    # The private runner cannot carry a caller's custom argv or selection filters.
    if row.get("runner_kind") == "generic" or row.get("test_command"):
        return False
    if not _covers_node(root, getattr(runtime.owner, "f2p_ids", ()), node):
        return False
    if not _covers_node(root, runtime.required_public_selectors(), node):
        return False
    return all(_covers_node(root, row[key], node)
               for key in ("public_check_paths", "visible_acceptance_cases") if key in row)


def _already_checked(runtime, root: Path, current: Mapping, pending: Example) -> bool:
    # A file or directory check may have reached this node. Without the exact
    # node report it is insufficient evidence, but still defeats a speculative retry.
    for row in reversed(runtime.test_receipts):
        bound = row.get("binding")
        if (isinstance(bound, Mapping)
                and bound.get("product_revision") == current.get("product_revision")
                and bound.get("harness_files", {}).get(pending.path) == pending.source
                and _context(bound, pending.path) == pending.context
                and not row.get("replay_green_injected")
                and _covers_node(root, row.get("selector_scope"), pending.node)):
            return True
    return False


@dataclass
class Recheck:
    node: str
    binding: Mapping
    deadline: float
    root: Path
    admitted: bool = False

    def source_matches(self) -> bool:
        from kernel_original_tests import changed_original_tests

        relative = self.node.partition("::")[0]
        digest = self.binding["harness_files"][relative].removeprefix("sha256:")
        return not changed_original_tests(self.root, {relative: digest})


def admit_recheck(runtime, root: Path, targets: Sequence[str]) -> bool:
    """Charge one optional unit at the subprocess boundary, after effect admission."""
    from kernel_pilot import ACTIVE_PARENT, ParentBudgetExhausted, charge

    recheck = runtime._example_recheck
    row = runtime.owner.task_row
    now = time.monotonic()
    if (recheck.admitted or tuple(targets) != (recheck.node,)
            or runtime.binding() != recheck.binding or now >= recheck.deadline
            or root.resolve() != recheck.root or not recheck.source_matches()
            or not _authorized(runtime, row, root.resolve(), recheck.node)
            or not _headroom(ACTIVE_PARENT.get(), now)):
        return False
    try:
        if not _funded(runtime.decision_budget, recheck.node, now):
            return False
        charge("tool_work", "retained example test subprocess")
    except ParentBudgetExhausted:
        return False
    recheck.admitted = True
    runtime._example_attempted = True
    return True


def capture(runtime, report, binding, *, code, child, execution_id) -> None:
    """Settle only a complete report from this exact live read-only check."""
    recheck = runtime._example_recheck
    node = recheck.node
    if (not recheck.admitted or not isinstance(report, Mapping)
            or report.get("complete") is not True or recheck.binding != binding
            or runtime.binding() != binding or not recheck.source_matches()
            or not isinstance(child, Mapping)
            or child.get("execution_id") != execution_id or child.get("pytest_exit_code") != code
            or child.get("selected_count") != 1 or child.get("finished_count") != 1
            or child.get("pytest_calls") != 1
            or child.get("selected_nodeids_sha256") != hashlib.sha256(node.encode()).hexdigest()):
        return
    if code not in (0, 1):
        return
    outcome = "passed" if code == 0 else "failed"
    counts = child.get("counts")
    if (report.get("outcomes") != {node: outcome}
            or child.get("outcomes_sha256") != hashlib.sha256(
                (node + "\0" + outcome.upper()).encode()).hexdigest()
            or child.get("failure_phases") != ([] if code == 0 else ["CALL"])
            or not isinstance(counts, Mapping) or counts.get(outcome) != 1
            or counts.get("deselected") != child.get("deselected_count")
            or not isinstance(counts.get("deselected"), int)
            or counts.get("collected") != 1 + counts["deselected"]
            or any(counts.get(name) != 0 for name in
                   {"passed", "failed", "errored", "skipped", "xfailed", "xpassed"} - {outcome})):
        return
    detail = _failure(report, node) if code == 1 else ""
    if code == 0 or detail:
        runtime._example_result = (outcome, detail)


def after_edit(runtime, receipt) -> None:
    pending = getattr(runtime, "_retained_example", None)
    if (not pending or getattr(runtime, "_example_attempted", False)
            or not runtime._is_product_edit(receipt)
            or getattr(runtime, "_unit_policy", None) is not None
            or getattr(runtime, "_auto_verify_pending_edit", None) is not None
            or getattr(runtime, "_auto_verify_deferred_edit", None) is not None
            or getattr(getattr(runtime, "native_batch", None), "pending", ())):
        return
    from kernel_effect_application import Mode, mode
    from kernel_original_tests import edited_check_paths, original_test_integrity
    from kernel_pilot import ACTIVE_PARENT, ACTIVE_RUNTIME, ParentBudgetExhausted
    from kernel_safe_paths import container_active

    now = time.monotonic()
    if (ACTIVE_RUNTIME.get() is not runtime or container_active() or mode() is Mode.SHADOW
            or not _headroom(ACTIVE_PARENT.get(), now)
            or not _has_capacity(getattr(runtime, "decision_budget", None), now)):
        return
    owner = runtime.owner
    row = getattr(owner, "task_row", None)
    if not isinstance(row, Mapping) or not row.get("rel"):
        return
    root = Path(owner.root).resolve()
    current = runtime.binding()
    revision = current.get("product_revision")
    if (not revision or pending.revision == revision
            or current.get("harness_files", {}).get(pending.path) != pending.source
            or not _fresh(runtime, pending, current)
            or not _authorized(runtime, row, root, pending.node)
            or _already_checked(runtime, root, current, pending)
            or edited_check_paths(root) or original_test_integrity(root, row)):
        return
    from probes.react_repair import _run_visible_node_batches

    recheck = Recheck(pending.node, deepcopy(current), now + _TIMEOUT, root)
    runtime._example_result = ("unavailable", "no_complete_assertion")
    runtime._example_recheck = recheck
    try:
        _run_visible_node_batches(root, owner.fn, row, [pending.node], recheck.deadline)
        status, detail = runtime._example_result
    except ParentBudgetExhausted:
        # This advisory is outside the edit's required work. Losing its final
        # admission race cannot make the already applied edit fail.
        return
    finally:
        runtime._example_recheck = None
        runtime._example_result = None
    if not recheck.admitted:
        return
    event = runtime.journal.emit(
        "retained_example_rechecked", node=pending.node, source=pending.source, revision=revision,
        context=pending.context, receipt_id=pending.receipt_id, status=status,
        observation=detail if status == "failed" else "",
        reason=detail if status == "unavailable" else "", dispatch=False)
    if status == "passed":
        runtime._retained_example = None
        runtime._example_deliveries = ()
    elif status == "failed":
        event_id = event.get("event_id") if isinstance(event, Mapping) else None
        if isinstance(event_id, str) and event_id:
            runtime._retained_example = replace(
                pending, revision=revision, observation=detail, recheck_event_id=event_id)
            runtime._example_deliveries = ()


def _offer(runtime) -> tuple[Example, str] | None:
    pending = getattr(runtime, "_retained_example", None)
    if not pending or len(getattr(runtime, "_example_deliveries", ())) >= _DELIVERY_LIMIT:
        return None
    current = runtime.binding()
    current_hash = current.get("harness_files", {}).get(pending.path)
    revision = current.get("product_revision")
    if (current_hash == pending.source or not isinstance(revision, str) or not _SHA.fullmatch(revision)
            or not _fresh(runtime, pending, current)):
        return None
    return pending, _notice(pending, historical=revision != pending.revision, removed=current_hash is None)


def _notice(pending: Example, *, historical: bool = False, removed: bool = False) -> str:
    if historical or removed:
        revision = (f"an earlier product revision ({pending.revision})" if historical
                    else "the current product revision")
        change = ("The test file is absent from the current test inventory." if removed
                  else "The test file has changed.")
        status = ("The original assertion's result on the current product is unknown."
                  if historical else "The earlier result applies to the original test source.")
        return (f"{_HEADER}\nThe earlier example in {pending.node} failed on {revision}. "
                f"Its observed comparison was {pending.observation!r}. {change} {status} "
                "Use this observation only if the original expectation matches the task.")
    return (f"{_HEADER}\nThe earlier example in {pending.node} failed on this product "
            f"before the test changed. Its observed comparison was {pending.observation!r}. "
            "A pass of the revised test covers different source. Check the original example "
            "against the request. Correct the product if required. An invented expectation "
            "does not block delivery.")


def queue(runtime, request_id) -> None:
    if request_id and (offer := _offer(runtime)) is not None:
        from kernel_wire_delivery import carry

        carry(CHECKPOINT_KEY, offer[1], marker=_HEADER, request_id=request_id, settle_at_submission=False)


def mark_submission(runtime, request_id: str, wire: bytes) -> dict[str, str] | None:
    """Stamp only a host-fitted offer still present on the exact attempt wire."""
    from kernel_measurement import digest
    from kernel_wire_delivery import response_owned_block_present

    offer = _offer(runtime)
    if offer is None or not response_owned_block_present(CHECKPOINT_KEY, offer[1], wire, request_id=request_id):
        return None
    return {"example": digest(asdict(offer[0])), "payload_hash": "sha256:" + hashlib.sha256(wire).hexdigest()}


def accept_response(runtime, submitted: Mapping, response: Mapping) -> None:
    """Spend one delivery only for the durable response to its exact submitted attempt."""
    from kernel_measurement import digest

    pending = getattr(runtime, "_retained_example", None)
    deliveries = getattr(runtime, "_example_deliveries", ())
    request_id = submitted.get("request_id")
    attempt_id = submitted.get("event_id")
    mark, payload_hash = submitted.get(SUBMISSION_KEY), submitted.get("payload_hash")
    if (pending is None or len(deliveries) >= _DELIVERY_LIMIT or not _identifier(request_id)
            or request_id in deliveries or not _identifier(attempt_id)
            or submitted.get("kind") != "request_submitted" or response.get("kind") != "response_received"
            or response.get("retained_example_accepted") is not True
            or response.get("request_id") != request_id or response.get("transport_attempt_id") != attempt_id
            or not isinstance(payload_hash, str) or not _SHA.fullmatch(payload_hash)
            or mark != {"example": digest(asdict(pending)), "payload_hash": payload_hash}):
        return
    runtime._example_deliveries = (*deliveries, request_id)


def _identifier(value: object) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 128 and value.isprintable()


def checkpoint(runtime) -> dict | None:
    pending = getattr(runtime, "_retained_example", None)
    attempted = getattr(runtime, "_example_attempted", False)
    if not pending and not attempted:
        return None
    return {"schema": 1, "pending": asdict(pending) if pending else None,
            "attempted": attempted, "delivered": list(getattr(runtime, "_example_deliveries", ()))}


def restore(runtime, state: Mapping, records, checkpoint_sequence: int) -> None:
    """Validate checkpoint evidence, then fold only matched acknowledged tail attempts."""
    from kernel_check_receipts import _execution_receipt_id
    from kernel_continuation_state import ContinuationError
    from kernel_native_prefix_delivery import submitted_payload

    if (not isinstance(state, dict) or state.keys() != {"schema", "pending", "attempted", "delivered"}
            or type(state["schema"]) is not int or state["schema"] != 1 or type(state["attempted"]) is not bool):
        raise ValueError("invalid retained example checkpoint")
    deliveries = state["delivered"]
    if (not isinstance(deliveries, list) or len(deliveries) > _DELIVERY_LIMIT
            or not all(map(_identifier, deliveries)) or len(set(deliveries)) != len(deliveries)):
        raise ValueError("invalid retained example deliveries")
    pending = Example(**state["pending"]) if isinstance(state["pending"], dict) else None
    if pending is None:
        if state["pending"] is not None or deliveries or not state["attempted"]:
            raise ValueError("invalid empty retained example")
    elif (not isinstance(pending.node, str) or not _NODE.fullmatch(pending.node) or len(pending.node) > 240
          or any(part.startswith((".", "-")) for part in pending.path.split("/"))
          or not all(isinstance(value, str) and _SHA.fullmatch(value)
                     for value in (pending.source, pending.context, pending.revision, pending.origin_revision))
          or not _identifier(pending.execution_id) or pending.receipt_id != _execution_receipt_id(pending.execution_id)
          or not isinstance(pending.observation, str) or not 0 < len(pending.observation) <= 200
          or not pending.observation.startswith(("AssertionError", "assert "))):
        raise ValueError("invalid retained example evidence")
    if pending is not None and _origin(runtime, pending) is None:
        # Old receipts can be compacted away. Keep the spent attempt but no cue.
        pending = None
    if pending is not None and not any(
        row.get("kind") == "retained_example_observed" and row["sequence"] <= checkpoint_sequence
        and all(row.get(key) == getattr(pending, key)
                for key in ("node", "source", "context", "execution_id", "receipt_id"))
        and row.get("revision") == pending.origin_revision
        and (pending.recheck_event_id is not None or row.get("observation") == pending.observation)
        for row in records
    ):
        raise ValueError("invalid retained example observation receipt")
    if pending is not None and pending.recheck_event_id is not None:
        if not state["attempted"] or not any(
            row.get("kind") == "retained_example_rechecked" and row.get("event_id") == pending.recheck_event_id
            and row["sequence"] <= checkpoint_sequence and row.get("status") == "failed"
            and all(row.get(key) == getattr(pending, key)
                    for key in ("node", "source", "revision", "context", "receipt_id", "observation"))
            for row in records
        ):
            raise ValueError("invalid retained example recheck receipt")
    elif pending is not None and pending.revision != pending.origin_revision:
        raise ValueError("missing retained example recheck receipt")
    runtime._retained_example = pending
    runtime._example_attempted = state["attempted"]
    runtime._example_deliveries = ()
    runtime._example_recheck = None
    runtime._example_result = None
    if pending is None:
        return
    submitted = {}
    evidence = SimpleNamespace(event=lambda event_id, _kind: submitted[event_id])
    notices = tuple(_notice(pending, historical=historical, removed=removed)
                    for historical in (False, True) for removed in (False, True))
    committed_deliveries = ()
    for row in records:
        if row.get("kind") == "request_submitted":
            submitted[row["event_id"]] = row
        elif row.get("kind") == "response_received":
            attempt = submitted.get(row.get("transport_attempt_id"))
            if attempt is None or SUBMISSION_KEY not in attempt:
                continue
            try:
                messages = submitted_payload(evidence, attempt).get("messages", ())
            except (ContinuationError, KeyError):
                continue
            if not isinstance(messages, list) or not any(
                isinstance(message, Mapping) and message.get("role") == "user"
                and isinstance(message.get("content"), str)
                and any(notice in message["content"] for notice in notices)
                for message in messages
            ):
                continue
            accept_response(runtime, attempt, row)
            if row["sequence"] <= checkpoint_sequence:
                committed_deliveries = runtime._example_deliveries
    if not set(deliveries).issubset(committed_deliveries):
        raise ValueError("retained example delivery has no accepted response in the checkpoint prefix")


def advisory(action, *args, **kwargs):
    """Optional evidence cannot swallow parent budget exhaustion or alter a normal result."""
    from kernel_pilot import ParentBudgetExhausted

    try:
        return action(*args, **kwargs)
    except ParentBudgetExhausted:
        raise
    except (AttributeError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        _LOG.warning("Retained example unavailable (%s, %s)", action.__name__, type(error).__name__)
        return None
