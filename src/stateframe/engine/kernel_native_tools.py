"""Opt-in native tool proposals with ordered, audited batch execution.

Each queued tool still consumes one worker decision and uses the existing dispatch
boundary. History normalizes a batch to assistant/tool pairs; it is not a byte-for-
byte replay of the provider's original assistant message.
"""
from __future__ import annotations

import kernel_frame_routes as _frame_routes

import copy
import json
import os
import sys
from collections import Counter
from collections.abc import Mapping
from types import SimpleNamespace

from kernel_read_receipts import refused_calls, finish_pending, enabled as read_audit_enabled

from kernel_tool_reply import Outcome, tool_reply

MAX_BATCH_CALLS = 16
CREATED_CHECK_HINT = (
    "For this test created in this worker, a two-action proposal may edit product code first "
    "and end with one exact str_replace here. The request must show the complete current test "
    "source, and the product edit must apply first. Original tests stay protected."
)
_CHECK_RECEIPT_DETAIL_CHARS = 1024
RESTORE_CANDIDATE = "restore_candidate"
_MENU_REPLAN_SIBLING = (
    "An earlier queued call stopped the batch. Use its refusal and the current menu to choose the next action."
)
_SKIP_REASONS = {
    "binding_changed_before_selection": "the workspace changed outside this batch's action chain",
    "binding_changed_without_execution": "the workspace changed without a matching execution receipt",
    "parallel_batch_discarded": "the parallel call handed control to its child tasks",
    "repeat_query_suppressed": "this query repeats an observation already made",
    "restart_binding_changed": "the workspace changed since the batch was recorded",
}


def restore_candidate_schema() -> dict[str, object]:
    """Return the native factual restore contract owned by completion surface."""
    return {
        "type": "object",
        "properties": {
            "checkpoint_id": {"type": "string"},
            "expected_current_revision": {"type": "string"},
            "why": {"type": "string"},
        },
        "required": ["checkpoint_id", "expected_current_revision"],
        "additionalProperties": True,
    }


def restore_candidate_call(checkpoint_id: object, expected_current_revision: object) -> dict[str, object]:
    """Build a typed native call; execution remains at the shared dispatcher."""
    return {
        "type": "function",
        "function": {
            "name": RESTORE_CANDIDATE,
            "arguments": {
                "checkpoint_id": str(checkpoint_id or ""),
                "expected_current_revision": str(expected_current_revision or ""),
            },
        },
    }


def enabled() -> bool:
    value = os.environ.get('REACT_NATIVE_TOOL_BATCHES', '0')
    if value not in {'0', '1'}:
        raise ValueError('REACT_NATIVE_TOOL_BATCHES must be 0 or 1')
    return value == '1'


def validate_configuration() -> bool:
    active = enabled()
    from kernel_step_contract import action_schema_enabled
    if active and (os.environ.get('REACT_STEP_CONTRACT', '0') != '0'
                   or action_schema_enabled()
                   or os.environ.get('REACT_TOOLCALL', '1') != '1'):
        raise ValueError('native tool batches require tool-call mode without a visible action schema')
    return active



# Receipt label vocabulary, by what actually happened to the call:
#   APPLIED  executed and succeeded (edit landed, read/lookup answered, tests passed)
#   RED      executed; the check ran and reported failing tests (a valid outcome)
#   ERROR    executed but errored before a verdict (bad selector, harness, timeout)
#   REJECTED refused before dispatch, or an edit the host would not apply
#   UNKNOWN  no execution receipt
_RECEIPT_APPLIED = frozenset({
    "APPLIED", "OK", "ACCEPTED", "PASS", "PASSED", "GREEN", "SUCCESS", "CERTIFIED",
    "REUSED_VERIFICATION", "NO_OP",
    # A scoped exit-0 run executed and applied; its coverage truth is in the result.
    "PARTIAL_PASS",
})
# Extra success codes of read-only lookups and observations (never edits).
_RECEIPT_APPLIED_LOOKUP = frozenset({"HOST_OBSERVED", "HITS", "NO_HITS",
                                     "ALREADY_PRESENT", "ENV_READY"})
_RECEIPT_RED = frozenset({"RED", "FAIL", "FAILED", "BEHAVIOR_FAIL", "PUBLIC_RED",
                          "COUNTEREXAMPLE"})
_RECEIPT_ERROR = frozenset({"ERROR", "SELECTOR_ERROR", "HARNESS_ERROR", "TIMEOUT"})
_RECEIPT_UNRESOLVED = frozenset({"UNKNOWN", "NO_EXECUTION_RECEIPT"})
# Check tools run a verdict-producing command; only they can report RED.
_CHECK_TOOLS = frozenset({"run_tests", "authored_check"})


def closed_receipt_status(tool: str, result: object) -> str:
    """Label a closed call's receipt from its tool kind and typed result class.

    Edit tools never leave REJECTED for a non-success result (a mutation that
    did not land is a rejection whatever the code says). RED is only for check
    tools. MALFORMED/ENV_BLOCKED/ENVIRONMENT are refusals, so they stay REJECTED.
    """
    from kernel_bounded_locate_code import EDIT_TOOLS as locate_edit_tools
    from kernel_continuation_menu_authority import EDIT_TOOLS
    name = str(tool).strip().lower()
    code = str(result).strip().upper().split(":", 1)[0]
    if code.startswith("RESULT_"):
        code = code[len("RESULT_"):]
    if code in _RECEIPT_UNRESOLVED:
        return "UNKNOWN"
    if code in _RECEIPT_APPLIED:
        return "APPLIED"
    if name in EDIT_TOOLS or name in locate_edit_tools:
        return "REJECTED"
    if code in _RECEIPT_APPLIED_LOOKUP:
        return "APPLIED"
    if code in _RECEIPT_RED and name in _CHECK_TOOLS:
        return "RED"
    if code in _RECEIPT_ERROR:
        return "ERROR"
    return "REJECTED"


def check_stop_receipt_status(tool: str, record: Mapping[str, object], status: str) -> str:
    """UNKNOWN for a check the engine stopped before it completed: no verdict, not a refusal."""
    from kernel_check_bound import stop_line
    if str(tool).strip().lower() in _CHECK_TOOLS and stop_line(str(record.get("observation") or "")) is not None:
        return "UNKNOWN"
    return status


def _authority_schemas(tools: object) -> dict[str, dict]:
    """Index the callable argument schemas independently of menu order and tool prose."""
    schemas = {}
    for tool in tools if isinstance(tools, (list, tuple)) else ():
        function = tool.get("function") if isinstance(tool, Mapping) else None
        if isinstance(function, Mapping) and isinstance(function.get("name"), str):
            parameters = function.get("parameters")
            schemas.setdefault(function["name"], parameters if isinstance(parameters, dict) else {})
    return schemas


def _authority_precondition(lock: object, name: str, raw_arguments: str, schema: dict) -> str | None:
    from kernel_completion_owner import validate_json_schema
    from kernel_greenlock_menu_authority import decide, refresh

    try:
        arguments = json.loads(raw_arguments)
    except (ValueError, RecursionError):
        arguments = None
    if not isinstance(arguments, dict):
        return "the arguments must be a JSON object"
    if name == "parallel":
        from kernel_parallel import normalize_goal_aliases

        arguments, _ = normalize_goal_aliases(arguments)
    errors = validate_json_schema(schema, arguments)
    if errors:
        return "the arguments no longer meet the current schema (" + " ".join(errors)[:280] + ")"
    # Terminal readiness and submission have their own dispatch-time authority.
    # The queue checks the current offered schema and leaves that verdict to its owner.
    if name == "done":
        return None
    refresh(lock)
    decision = decide(lock, name, arguments)
    if not decision.allowed:
        return decision.message or f"the current policy precondition failed ({decision.rule.replace('_', ' ')})"
    return None


class NativeToolBatch:
    """Never ask the model again while a returned batch still has pending calls."""

    def __init__(self):
        self.pending: list[dict] = []
        self.origin: str | None = None
        self.origin_snapshot: str | None = None
        self.index = 0
        self.size = 0
        self.journal = None
        self.inflight: dict | None = None
        self.finalized = False
        self.origin_response_event_id = None
        self.expected_binding = None
        self.selected_ref = None
        self.frozen_tools: list[dict] | None = None
        self._live_authority_tools: list[dict] | None = None
        self._origin_authority_schemas: dict[str, dict] | None = None
        self._selected_menu_change: tuple[str, str] | None = None
        self._frame_integrity_receipts: list[dict] = []
        self._pending_tool_result_messages: list[dict] = []
        # Rejected edits of the current batch (STATEFRAME_BATCH_INDEPENDENT_EDITS only).
        self._rejected_edits: list[dict] = []
        # Files that shell calls of the current batch changed, and their text for later edits, by revision.
        self._shell_changed: set[str] = set()
        self._shell_sources: dict[str, str] = {}
        self._solver_created_checks = {}
        self._created_check_target: str | None = None

    def _lineage(self) -> dict:
        return ({"origin_response_event_id": self.origin_response_event_id}
                if self.origin_response_event_id is not None else {})

    def bind_origin_menu(self, tools: object) -> None:
        """Bind the argument schemas from the request that produced the batch."""
        self._origin_authority_schemas = (
            _authority_schemas(tools) if isinstance(tools, (list, tuple)) else None
        )

    def next(self, ask, messages, *, authority_tools=None, created_paths=None, **kwargs):
        before_commit = kwargs.pop("before_commit", None) if _frame_routes.ROUTES_ACTIVE else None
        from kernel_measurement import ACTIVE_REQUEST
        capture = ACTIVE_REQUEST.get()
        if capture is None:
            raise ValueError('native batches require captured requests')
        if self.inflight is not None and not self.finalized:
            # earlier run B2 (A3B earlier run 442 reviewer event sequence-2505 and 5 more runs): a queued call rejected before the
            # step ledger opened a step (e.g. a garbled str_replace path, REJECTED at claim grounding) never reaches
            # close_step's action_closed(), so the next selection crashed the run.  Close it as not executed and
            # drop the rest of the batch (it was built on a decision whose action never ran), then continue.
            journal = self.journal if self.journal is not None else capture.journal
            journal.emit('native_batch_action_force_closed', origin_request_id=self.origin,
                         tool_call_id=self.inflight.get('id'), batch_index=self.index - 1,
                         result='NO_EXECUTION_RECEIPT', reason='unclosed_before_next_selection',
                         **self._lineage())
            call = copy.deepcopy(self.inflight)
            self._audit_unexecuted_reads([call], selected=True)
            if not any(message.get("role") == "tool" and message.get("tool_call_id") == call.get("id")
                       for message in messages):
                self._pending_tool_result_messages.extend([
                    {"role": "assistant", "content": None, "tool_calls": [{
                        "id": call["id"], "type": call.get("type", "function"),
                        "function": call["function"],
                    }]},
                    tool_reply(call["id"], call["function"]["name"], Outcome.ERROR,
                        "OUTCOME UNKNOWN: no execution receipt; inspect current state before re-issuing this call.",
                        receipt={"code": "host_no_result"}),
                ])
            if self._integrity_enabled():
                self._record_receipt(call, "UNKNOWN", "ACTION_UNRESOLVED: no execution receipt")
            self.inflight = None
            self.journal = journal
            self.discard_pending(
                'previous action closed without an execution receipt',
                unclosed_call_index=self.index,
            )
            # This capture was prepared before the missing-result discovery.
            # The worker must render these facts at a fresh request boundary.
            return "Previous execution outcome is unknown; prepare a fresh decision with its receipts.", []
        if self.inflight is not None or self.finalized:
            raise RuntimeError('previous native action must close before another selection')
        self.journal = capture.journal
        from kernel_pilot import ACTIVE_RUNTIME
        runtime = ACTIVE_RUNTIME.get()
        lock = getattr(runtime, "green_lock", None)
        self._selected_menu_change = None
        if read_audit_enabled():
            self._read_audit_runtime = (runtime if runtime is not None else
                getattr(self, "_read_audit_runtime", SimpleNamespace(journal=self.journal)))
        content = ''
        if not self.pending:
            content, calls = ask(messages, **kwargs)
            if before_commit is None:
                # Preserve the original unrouted ordering, including malformed batches.
                from kernel_native_prefix import enabled as prefix_enabled
                if prefix_enabled():
                    self._consume_model_receipts()
            response_ref = getattr(capture, "selected_response_event_id", None)
            response_lineage = ({"origin_response_event_id": response_ref}
                                if response_ref is not None else {})
            if not calls:
                return content, []
            if not isinstance(calls, list) or len(calls) > MAX_BATCH_CALLS or any(
                    not isinstance(call, dict) or not isinstance(call.get('function'), dict)
                    or not isinstance(call['function'].get('name'), str)
                    or not isinstance(call['function'].get('arguments'), str)
                    for call in calls):
                if self._integrity_enabled() and isinstance(calls, list):
                    for call in calls:
                        self._record_receipt(
                            call if isinstance(call, dict) else {},
                            "NOT_RUN",
                            "BATCH_REJECTED: malformed or oversized tool batch",
                        )
                self._audit_unexecuted_reads(calls)
                self.journal.emit('native_batch_rejected', request_id=capture.request_id,
                                  reason='batch exceeds 16 calls or lacks function name and serialized arguments', dispatch=False, **response_lineage)
                return 'Invalid tool-call batch. Return named tools with JSON arguments.', []
            unit_policy = getattr(runtime, "_unit_policy", None)
            if unit_policy is not None:
                forbidden = tuple(call["function"]["name"] for call in calls
                                  if unit_policy.authorize_tool(call["function"]["name"]) is not None)
                if forbidden:
                    for name in forbidden:
                        self.journal.emit("unit_tool_refused", tool=name,
                                          reason="SCOPE_VIOLATION")
                    return ("REFUSED SCOPE_VIOLATION: native batch includes a forbidden subframe tool", [])
            terminal_names = {"done", "subframe_blocked"} if unit_policy is not None else {"done"}
            done_positions = [index for index, call in enumerate(calls)
                              if call["function"]["name"] in terminal_names]
            if done_positions and done_positions != [len(calls) - 1]:
                if self._integrity_enabled():
                    for call in calls:
                        self._record_receipt(
                            call,
                            "NOT_RUN",
                            "BATCH_REJECTED: done must be the unique final call",
                        )
                self._audit_unexecuted_reads(calls)
                self.journal.emit("native_batch_rejected", request_id=capture.request_id,
                                  reason="done_must_be_unique_final", calls=calls,
                                  dispatch=False, **response_lineage)
                return ("Invalid tool-call batch: done must appear at most once, as the final call. "
                        "No calls from this batch were executed; submit a corrected batch."), []
            if before_commit is not None and callable(before_commit):
                try:
                    committed = before_commit(calls)
                except _frame_routes.RouteEscalation:
                    # The route owner handles this uncommitted proposal. Its reads
                    # were never admitted to this batch's execution ledger.
                    raise
                except BaseException:
                    self._audit_unexecuted_reads(calls)
                    raise
                # Routing v2 may return the subset that runs now; escalating calls stay withheld.
                if isinstance(committed, list) and committed:
                    calls = committed
            # Selection and feedback consumption commit only after routing accepts the full batch.
            from kernel_native_prefix import enabled as prefix_enabled
            if before_commit is not None and prefix_enabled():
                self._consume_model_receipts()
            self.origin_response_event_id = response_ref
            self.pending = copy.deepcopy(calls)
            self._rejected_edits, self._shell_changed, self._shell_sources = [], set(), {}
            self.origin, self.index, self.size = capture.request_id, 0, len(calls)
            self.origin_snapshot = capture.snapshot_id
            self.expected_binding = copy.deepcopy(getattr(runtime, "prepared_binding", None))
            # Journal host authority separately from workspace identity and wire schemas.
            # Capacity retries may remove all mode-discriminating tool prose.
            edit_contract = getattr(runtime, "edit_contract", None)
            edit_mode = edit_contract.get("mode") if isinstance(edit_contract, dict) else None
            edit_mode = edit_mode if isinstance(edit_mode, str) else "definition"
            self.frozen_tools = (copy.deepcopy(kwargs.get("tools"))
                                 if os.environ.get("STATEFRAME_EMPIRICAL_FIXES", "off") == "on"
                                 else None)
            self._live_authority_tools = None
            self._origin_authority_schemas = None
            if self.size > 1 and lock is not None:
                from kernel_greenlock_menu_authority import applies

                if applies(lock):
                    wire_tools = getattr(capture, "native_batch_wire_tools", None)
                    self.bind_origin_menu(
                        kwargs.get("tools") if wire_tools is None else wire_tools)
            for index, item in enumerate(self.pending):
                item['provider_call_id'] = item.get('id')
                item['id'] = f'native_{self.origin}_{index}'
            check_proof = {}
            if self._solver_created_checks and prefix_enabled():
                from kernel_native_created_check import attest
                check_proof = attest(runtime, self._solver_created_checks, created_paths,
                                     calls, self.expected_binding)
            self._created_check_target = check_proof.get("created_check", {}).get("path")
            self.journal.emit('native_batch_received', request_id=self.origin,
                              origin_snapshot_id=self.origin_snapshot,
                              origin_binding=self.expected_binding,
                              edit_authority_mode=edit_mode,
                              **check_proof,
                              calls=calls, batch_size=self.size,
                              execution='ordered', history='normalized_assistant_tool_pairs', **self._lineage())
        if self.expected_binding is not None:
            if runtime is None:
                raise RuntimeError("bound native queue lost its runtime")
            if runtime.binding() != self.expected_binding:
                self.discard_pending("binding_changed_before_selection")
                return ("Queued proposals discarded because the workspace changed outside "
                        "their recorded action chain. Request a fresh decision.", [])
        if self.index > 0 and lock is not None:
            from kernel_greenlock_menu_authority import applies

            if applies(lock):
                current_tools = self._live_authority_tools
                if current_tools is None:
                    current_tools = authority_tools if authority_tools is not None else kwargs.get("tools")
                refusal = self._revalidate_queued_call(lock, current_tools)
                if refusal is not None:
                    self.discard_pending("authority_menu_changed", menu_refusal=refusal)
                    return " ".join(refusal), []
        if self._solver_created_checks:
            from kernel_native_created_check import forget_stale_ownership
            stale = forget_stale_ownership(runtime, self._solver_created_checks, self.pending[0])
            if stale is not None and stale == self._created_check_target:
                self.discard_pending("binding_changed_before_selection")
                return "Queued test edit discarded because its file identity changed.", []
        call = self.pending.pop(0)
        self.inflight = call
        if self._rejected_edits:
            # Held siblings leave gaps in the queue; keep the proposal position as the batch index.
            self.index = self._call_index(call, self.index)
        selected = self.journal.emit('native_batch_action_selected', request_id=capture.request_id,
                          origin_request_id=self.origin, batch_index=self.index,
                          origin_snapshot_id=self.origin_snapshot,
                          dispatch_snapshot_id=capture.snapshot_id,
                          batch_size=self.size, remaining=len(self.pending),
                          tool_call=call, new_model_request=self.index == 0, **self._lineage())
        self.selected_ref = selected.get("event_id") if isinstance(selected, dict) else None
        self.index += 1
        return content, [call]

    def _revalidate_queued_call(
            self, lock: object, current_tools: object,
    ) -> tuple[str, str] | None:
        """Return the stop reason and recovery instruction if the first sibling is blocked."""
        from kernel_measurement import digest
        from kernel_stable_tool_head import menu_availability_tail_enabled

        availability_tail = menu_availability_tail_enabled()
        offered = self._origin_authority_schemas
        current = _authority_schemas(current_tools)
        function = self.pending[0]["function"]
        name = function["name"]
        if name == "done" and name not in current and offered is not None and name in offered:
            from kernel_done_is_submit_authority import project_candidate_tools

            # Queued calls skip final wire preparation, which restores done for a changed candidate.
            submission = _authority_schemas(project_candidate_tools(lock.runtime, current_tools))
            if name in submission:
                current[name] = submission[name]
        if offered is not None and name not in offered:
            problem = f"`{name}` was absent from the originating request menu."
        elif name not in current:
            problem = (f"`{name}` was unavailable under the authority in effect at batch recheck."
                       if availability_tail else f"`{name}` was removed from the current menu.")
        else:
            precondition = _authority_precondition(lock, name, function["arguments"], current[name])
            if precondition is None:
                if offered is not None and offered != current:
                    self._selected_menu_change = digest(offered), digest(current)
                return None
            detail = " ".join(precondition.split())[:300].rstrip(".")
            problem = f"`{name}` cannot run because {detail}."
        alternatives = ", ".join(f"`{item}`" for item in current if item != name)
        if alternatives:
            if availability_tail:
                return problem, f"Alternatives available at batch recheck: {alternatives}."
            return problem, f"Choose a currently offered alternative: {alternatives}."
        if name in current:
            return problem, f"Use the current arguments for `{name}` when its precondition is met."
        return problem, "The current menu has no callable alternatives."

    def action_closed(self, record: dict, receipts: object = ()) -> None:
        if self.finalized:
            return
        if self.inflight is None:
            return
        if self.expected_binding is not None and not isinstance(record.get("after_binding"), dict):
            raise ValueError("bound native action closure requires its resulting binding")
        if self._integrity_enabled():
            result = record.get("result", record.get("result_class", "UNKNOWN"))
        else:
            result = record["result"]
        closed = self.journal.emit('native_batch_action_closed', origin_request_id=self.origin,
                          tool_call_id=self.inflight['id'], batch_index=self.index - 1,
                          step_record_id=record['step_record_id'], result=result, **self._lineage())
        tool = self.inflight["function"]["name"]
        if self._selected_menu_change is not None and (
                record.get("execution_receipt_ids") or closed_receipt_status(tool, result) in {"APPLIED", "RED"}):
            old_digest, new_digest = self._selected_menu_change
            self.journal.emit(
                "authority_menu_changed_executed", origin_request_id=self.origin,
                batch_index=self.index - 1, tool=tool, tool_call_id=self.inflight["id"],
                step_record_id=record["step_record_id"], old_digest=old_digest,
                new_digest=new_digest, dispatch=False, **self._lineage(),
            )
        self._selected_menu_change = None
        self._note_same_file_edit(record, result, closed)
        from kernel_native_prefix import enabled as prefix_enabled
        from kernel_continuation_menu_authority import EDIT_TOOLS
        created_check = None
        if prefix_enabled() and result == "APPLIED" and (
                tool == "file_create" or (tool == "str_replace" and self._solver_created_checks)):
            from kernel_native_created_check import record_file_effect
            from kernel_pilot import ACTIVE_RUNTIME
            created_check = record_file_effect(ACTIVE_RUNTIME.get(), self._solver_created_checks,
                                               self.inflight, record)
        if self._integrity_enabled():
            self._record_closed_receipt(record, result, created_check=created_check)
        if self.inflight["function"]["name"] == "parallel" and self.pending:
            count = len(self.pending)
            self.discard_pending("parallel_batch_discarded", receipt_prefix="PARALLEL_BATCH_DISCARDED")
            self.journal.emit("parallel_batch_discarded", count=count)
        shell_hold = None
        if tool == "shell" and prefix_enabled():
            from kernel_native_shell_calls import changed_paths, hold_reason, shell_receipt
            before, after = record.get("before_binding"), record.get("after_binding")
            if isinstance(before, dict) and isinstance(after, dict):
                self._shell_changed |= changed_paths(before, after)
            shell_hold = hold_reason(result, record.get("observation"), shell_receipt(receipts, result))
        if shell_hold is not None:
            self._hold_after_shell(record, result, shell_hold)
        elif prefix_enabled() and self.inflight["function"]["name"] in EDIT_TOOLS and result != "APPLIED":
            from kernel_batch_independent_edits import enabled as independent_enabled
            if independent_enabled():
                # An edit that settles as a success without the exact APPLIED code (NO_OP)
                # changed nothing and failed nothing: the receipt says APPLIED, so the batch goes on.
                if closed_receipt_status(tool, result) != "APPLIED":
                    self._hold_after_rejection(record, result)
            else:
                self.discard_pending(
                    "mutation failed; request a fresh model decision",
                    refused_call_index=self.index,
                    refusal_reason=self._failure_reason(record, result),
                )
        self.inflight = None
        if (self.expected_binding is not None
                and result in {"NO_EXECUTION_RECEIPT", "REJECTED_CONTRACT",
                                         "DENIED_PATH", "REFUSED_PREDISPATCH"}
                and self.expected_binding != record.get("after_binding")):
            # A refused call cannot make an external mutation part of this batch.
            self.discard_pending(
                "binding_changed_without_execution",
                refused_call_index=self.index,
                refusal_reason=self._failure_reason(record, result),
            )

        if isinstance(record.get("after_binding"), dict):
            self.expected_binding = copy.deepcopy(record["after_binding"])

    def _hold_after_rejection(self, record: dict, result: object) -> None:
        """Keep provably independent siblings queued; hold and receipt the rest.

        Runs after a rejected edit closes. Kept calls still pass the normal dispatch
        and native-prefix checks against the current workspace; held calls never run.
        """
        from kernel_batch_independent_edits import (
            classify,
            failed_edit_row,
            held_message,
            held_reason,
            workspace_root,
        )
        from kernel_continuation_evidence import READ_ONLY
        from kernel_pilot import ACTIVE_RUNTIME

        root = workspace_root(ACTIVE_RUNTIME.get())
        # Numbered like the receipt block: the zero-based position in the proposed batch.
        row = failed_edit_row(
            self.inflight, self._failure_reason(record, result), self._call_index(self.inflight, self.index - 1),
            root)
        before, after = record.get("before_binding"), record.get("after_binding")
        if isinstance(before, dict) and isinstance(after, dict) and before != after:
            # Not applied, yet the workspace moved: no later edit can be proven independent.
            row["path"], row["unproven"] = None, "that edit changed the workspace anyway"
        elif closed_receipt_status(self.inflight["function"]["name"], result) == "UNKNOWN":
            # No settled outcome: the edit may or may not have landed.
            row["path"], row["unproven"] = None, "the outcome of that edit is unknown"
        self._rejected_edits.append(row)
        if not self.pending:
            return
        kept: list[dict] = []
        held: list[tuple[dict, str, str]] = []
        for call in self.pending:
            run_now, why, blocker = classify(call, self._rejected_edits, read_only=READ_ONLY, root=root)
            if run_now:
                kept.append(call)
            else:
                # The receipt block shows the rejected call's cause right above; the
                # tool result stands alone, so only it repeats the cause.
                held.append((call, held_reason(why, blocker, cause=False),
                             held_message(call, held_reason(why, blocker))))
        if held:
            self._hold_calls(held)
        self.pending = kept
        if not kept:
            self.frozen_tools = None
            self._live_authority_tools = None

    def sources_after_shell(self, path: object, root: object, binding: object) -> dict[str, str]:
        """Recorded text, by revision, of files that shell calls changed and later edits name."""
        if path in self._shell_changed:
            from kernel_native_shell_calls import current_source
            self._shell_sources.update(current_source(root, path, binding))
        return dict(self._shell_sources)

    def _hold_after_shell(self, record: dict, result: object, why: str) -> None:
        """Hold the calls that count on the files a failed shell call should have left.

        Like a rejected edit, a refused command holds everything but lookups. A command that
        ran and failed holds shell calls and edits; checks and ``done`` judge the files as they are.
        """
        from kernel_batch_independent_edits import NO_TARGET, target_label
        from kernel_batch_independent_edits import enabled as independent_enabled
        from kernel_continuation_evidence import READ_ONLY
        from kernel_continuation_menu_authority import EDIT_TOOLS
        from kernel_native_shell_calls import HELD_CODE, held_texts

        ran = closed_receipt_status("shell", result) == "APPLIED"
        if not ran and not independent_enabled():
            self.discard_pending("mutation failed; request a fresh model decision",
                                 refused_call_index=self.index,
                                 refusal_reason=self._failure_reason(record, result))
            return
        number = self._call_index(self.inflight, self.index - 1)
        # Held siblings leave gaps in the queue, as after a rejected edit.
        self._rejected_edits.append({"number": number, "tool": "shell", "path": None, "key": None,
                                     "tokens": (), "label": NO_TARGET, "reason": why, "unproven": why})
        reason, advice = held_texts(number, why)
        kept, held = [], []
        for call in self.pending:
            name = call["function"]["name"]
            if name in EDIT_TOOLS if ran else name not in READ_ONLY:
                label = target_label(call)
                action = name if label == NO_TARGET else f"{name} {label}"
                held.append((call, reason, f"{action} was not run: {reason}. {advice}"))
            else:
                kept.append(call)
        if held:
            self._hold_calls(held, code=HELD_CODE, cause="held after a failed shell call")
        self.pending = kept
        if not kept:
            self.frozen_tools = None
            self._live_authority_tools = None

    def _hold_calls(self, held: list[tuple[dict, str, str]], *, code: str = "HELD_AFTER_REJECTION",
                    cause: str = "held after rejected edit") -> None:
        """Journal, receipt and answer queued calls that will not run in this batch."""
        from kernel_batch_independent_edits import HELD_EVENT, NO_TARGET, target_label
        if self.journal is None:
            raise RuntimeError("queued native calls lack their journal")
        calls = [copy.deepcopy(call) for call, _reason, _message in held]
        reasons = {call["id"]: reason for call, reason, _message in held if isinstance(call.get("id"), str)}
        details = {call["id"]: message for call, _reason, message in held if isinstance(call.get("id"), str)}
        self._audit_unexecuted_reads(calls)
        self.journal.emit(HELD_EVENT, origin_request_id=self.origin, calls=calls,
                          reason=cause, dispatch=False, **self._lineage())
        if self._integrity_enabled():
            for call in calls:
                self._record_receipt(
                    call, "NOT_RUN", f"NOT EXECUTED: {code}: {reasons.get(call.get('id'), '')}",
                    target="" if target_label(call) == NO_TARGET else target_label(call))
        self._pending_tool_result_messages.extend(self._unexecuted_tool_results(
            calls, reason=cause, details=details))

    def _note_same_file_edit(self, record: dict, result: object, closed: object) -> None:
        """Report repeated-path execution only from changed, bound APPLIED closures."""
        if result != "APPLIED" or not isinstance(closed, dict) or not closed.get("event_id"):
            return
        function = self.inflight.get("function", {}) if isinstance(self.inflight, dict) else {}
        if function.get("name") != "str_replace":
            return
        try:
            arguments = json.loads(function.get("arguments", "{}"))
        except (TypeError, ValueError):
            return
        path = arguments.get("path") if isinstance(arguments, dict) else None
        before_binding = record.get("before_binding")
        after_binding = record.get("after_binding")
        before = before_binding.get("product_files", {}) if isinstance(before_binding, dict) else {}
        after = after_binding.get("product_files", {}) if isinstance(after_binding, dict) else {}
        if (not isinstance(self.origin, str) or not isinstance(path, str)
                or not isinstance(before, dict) or not isinstance(after, dict)
                or not isinstance(before.get(path), str) or not isinstance(after.get(path), str)
                or before[path] == after[path]):
            return
        if getattr(self, "_same_file_edit_origin", None) != self.origin:
            self._same_file_edit_origin = self.origin
            self._same_file_edit_proofs = {}
        prior = self._same_file_edit_proofs.get(path)
        if prior is not None and prior["after"] == before[path]:
            self.journal.emit("same_file_multi_edit_applied", producer="kernel_native_tools",
                              dispatch=False, origin_request_id=self.origin, path=path,
                              previous_closure_ref=prior["event_id"], closure_ref=closed["event_id"],
                              before_revision=before[path], after_revision=after[path],
                              proof_boundary="completed_native_effect", on_wire=False)
        self._same_file_edit_proofs[path] = {"event_id": closed["event_id"], "after": after[path]}

    def force_close(self, reason: str, *, result: str = "REFUSED_PREDISPATCH") -> dict | None:
        """Close the selected call before a host-owned menu transition.

        A transition can invalidate the menu that selected ``inflight``.  The
        normal worker close path cannot be used because no tool execution took
        place, so emit an explicit refusal receipt and replan all siblings.
        """
        if self.inflight is None:
            return None
        if self.journal is None:
            raise RuntimeError("in-flight native call lacks its journal")
        call = copy.deepcopy(self.inflight)
        self._audit_unexecuted_reads([call], selected=True)
        self.journal.emit(
            "native_batch_action_force_closed",
            origin_request_id=self.origin,
            tool_call_id=call.get("id"),
            batch_index=self.index - 1,
            result=result,
            reason=reason,
            **self._lineage(),
        )
        if self._integrity_enabled():
            self._record_receipt(call, "REJECTED", reason)
        self.inflight = None
        self.discard_pending(
            reason,
            receipt_status="REJECTED",
            receipt_prefix="STAGE_TRANSITION_REPLAN",
            refused_call_index=self.index,
            refusal_reason=reason,
        )
        return call

    def skip_inflight(self, reason: str, *, keep_pending: bool = False) -> dict | None:
        """Close a selected call that the host skips before dispatch."""
        if self.inflight is None:
            return None
        if self.journal is None:
            raise RuntimeError("in-flight native call lacks its journal")
        call = copy.deepcopy(self.inflight)
        self._audit_unexecuted_reads([call], selected=True)
        self.journal.emit(
            "native_batch_action_force_closed",
            origin_request_id=self.origin,
            tool_call_id=call.get("id"),
            batch_index=self.index - 1,
            result="NO_EXECUTION_RECEIPT",
            reason=reason,
            **self._lineage(),
        )
        if self._integrity_enabled():
            self._record_receipt(call, "NOT_RUN", reason)
        self.inflight = None
        self._queue_unexecuted_tool_results([call], reason=reason)
        if not keep_pending:
            self.discard_pending(reason)
        return call

    def _audit_unexecuted_reads(self, calls: list[dict], *, selected: bool = False) -> None:
        if not read_audit_enabled():
            return
        runtime = getattr(self, "_read_audit_runtime", None)
        if runtime is None:
            from kernel_pilot import ACTIVE_RUNTIME
            runtime = ACTIVE_RUNTIME.get()
        if runtime is None:
            runtime = self._read_audit_runtime = SimpleNamespace(journal=self.journal)
        # A terminal transcript may close a selected read after its worker
        # scope already settled. Reuse that attempt instead of inventing a
        # second read for the same call, including on exception cleanup.
        if selected and len(calls) == 1:
            call = calls[0]
            if (call.get("function", {}).get("name") == "read"
                    and call.get("id") is not None
                    and call.get("id") == getattr(runtime, "_read_last_attempt_call_id", None)):
                scope = getattr(runtime, "_read_attempt_scope", None)
                if scope is not None and scope.call_id == call.get("id"):
                    finish_pending(runtime, error=sys.exc_info()[1])
                return
        refused_calls(runtime, calls)

    def discard_pending(
            self,
            reason: str,
            *,
            receipt_status: str = "NOT_RUN",
            receipt_prefix: str = "BATCH_STOPPED_AFTER_REJECTION",
            refused_call_index: int | None = None,
            refusal_reason: str | None = None,
            unclosed_call_index: int | None = None,
            menu_refusal: tuple[str, str] | None = None,
    ) -> None:
        if self.pending:
            if self.journal is None:
                raise RuntimeError("queued native calls lack their journal")
            calls = copy.deepcopy(self.pending)
            self._audit_unexecuted_reads(calls)
            menu_change = {"menu_change": menu_refusal[0]} if menu_refusal is not None else {}
            self.journal.emit("native_batch_discarded", origin_request_id=self.origin, calls=calls,
                              reason=reason, **menu_change, **self._lineage())
            if self._integrity_enabled():
                for index, call in enumerate(calls):
                    detail = reason
                    if menu_refusal is not None:
                        detail = " ".join(menu_refusal) if index == 0 else _MENU_REPLAN_SIBLING
                    self._record_receipt(
                        call, receipt_status,
                        f"NOT EXECUTED: {receipt_prefix}: {detail}",
                    )
            self._queue_unexecuted_tool_results(
                calls,
                reason=reason,
                refused_call_index=refused_call_index,
                refusal_reason=refusal_reason,
                unclosed_call_index=unclosed_call_index,
                menu_refusal=menu_refusal,
            )
            self.pending = []
            self.frozen_tools = None
            self._live_authority_tools = None

    def _queue_unexecuted_tool_results(
            self,
            calls: list[dict],
            *,
            reason: str,
            refused_call_index: int | None = None,
            refusal_reason: str | None = None,
            unclosed_call_index: int | None = None,
            menu_refusal: tuple[str, str] | None = None,
    ) -> None:
        self._pending_tool_result_messages.extend(self._unexecuted_tool_results(
            calls, reason=reason, refused_call_index=refused_call_index,
            refusal_reason=refusal_reason, unclosed_call_index=unclosed_call_index,
            menu_refusal=menu_refusal))

    def pending_replan_replies(self, reason: str) -> dict[str, str]:
        """Price the actual unexecuted receipts before changing the queue."""
        return {row["tool_call_id"]: row["content"] for row in
                self._unexecuted_tool_results(self.pending, reason=reason) if row["role"] == "tool"}

    @staticmethod
    def _unexecuted_tool_results(
            calls: list[dict],
            *,
            reason: str,
            refused_call_index: int | None = None,
            refusal_reason: str | None = None,
            unclosed_call_index: int | None = None,
            menu_refusal: tuple[str, str] | None = None,
            details: Mapping[str, str] | None = None,
    ) -> list[dict]:
        if not calls:
            return []
        assistant_calls = []
        tool_results = []
        safe_reason = " ".join(str(reason or "unspecified").split())[:240] or "unspecified"
        safe_reason = _SKIP_REASONS.get(safe_reason, safe_reason)
        safe_refusal = " ".join(str(refusal_reason or "").split())[:240]
        for call in calls:
            if not isinstance(call, dict):
                continue
            call_id = call.get("id")
            if not isinstance(call_id, str) or not call_id:
                continue
            function = call.get("function")
            function = function if isinstance(function, dict) else {}
            name = function.get("name")
            arguments = function.get("arguments")
            if not isinstance(name, str) or not name:
                name = "unknown"
            if not isinstance(arguments, str):
                arguments = "{}"
            assistant_calls.append({
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            })
            if details is not None and call_id in details:
                content = f"NOT EXECUTED: {details[call_id]}"
            elif menu_refusal is not None:
                detail = _MENU_REPLAN_SIBLING if tool_results else " ".join(menu_refusal)
                content = f"NOT EXECUTED: {detail}"
            elif refused_call_index is not None and safe_refusal:
                content = (
                    f"NOT EXECUTED: call {refused_call_index} was refused ({safe_refusal}). "
                    "Address that refusal before choosing the next action from the current menu."
                )
            elif unclosed_call_index is not None:
                content = (
                    f"NOT EXECUTED: skipped after call {unclosed_call_index} had no execution "
                    f"receipt ({safe_reason}). Inspect the current state before proposing a dependent action."
                )
            else:
                content = (
                    f"NOT EXECUTED: skipped because {safe_reason}. "
                    "Use the latest results and current menu to choose the next action."
                )
            tool_results.append(tool_reply(
                call_id, name, Outcome.REFUSED if menu_refusal is not None else Outcome.ERROR, content,
                receipt={"code": "authority_menu_changed" if menu_refusal is not None else "tool_not_executed"},
            ))
        if assistant_calls:
            return [{
                "role": "assistant", "content": None, "tool_calls": assistant_calls,
            }, *tool_results]
        return []

    def append_unexecuted_tool_results(self, messages: list[dict]) -> int:
        """Close queued calls beside their assistant turn exactly once."""
        if not self._pending_tool_result_messages:
            return 0
        pending = self._pending_tool_result_messages

        def call_signature(message: dict) -> tuple[tuple[str, str, str], ...] | None:
            calls = message.get("tool_calls")
            if not isinstance(calls, (list, tuple)) or not calls:
                return None
            signature = []
            for call in calls:
                if not isinstance(call, dict):
                    return None
                function = call.get("function")
                if not isinstance(function, dict):
                    return None
                call_id = call.get("id")
                name = function.get("name")
                arguments = function.get("arguments")
                if (not isinstance(call_id, str) or not call_id
                        or not isinstance(name, str) or not name
                        or not isinstance(arguments, str)):
                    return None
                signature.append((call_id, name, arguments))
            return tuple(signature)

        def call_ids(message: dict) -> set[str]:
            return {
                call["id"] for call in message.get("tool_calls", ())
                if isinstance(call, dict) and isinstance(call.get("id"), str)
            }

        # Match queued assistant records by their call contents, not by IDs alone:
        # local providers may reuse an ID in a later turn. A queued subset can still
        # belong to an assistant message that contains the original full batch.
        pending_counts: Counter[tuple[tuple[str, str, str], ...]] = Counter(
            signature
            for message in pending
            if message.get("role") == "assistant"
            for signature in (call_signature(message),)
            if signature is not None
        )
        candidates_by_signature: dict[tuple[tuple[str, str, str], ...], list[dict]] = {
            signature: [] for signature in pending_counts
        }
        for index, assistant in enumerate(messages):
            if assistant.get("role") != "assistant":
                continue
            existing_signature = call_signature(assistant)
            if existing_signature is None:
                continue
            existing_counts = Counter(existing_signature)
            for signature, candidates in candidates_by_signature.items():
                required_counts = Counter(signature)
                if all(existing_counts[call] >= count
                       for call, count in required_counts.items()):
                    candidates.append(assistant)

        active_assistant: dict | None = None
        active_call_ids: set[str] = set()
        inserted_results = 0
        for message in pending:
            if message.get("role") == "assistant":
                signature = call_signature(message)
                target = None
                if signature is not None:
                    candidates = candidates_by_signature.get(signature, [])
                    remaining = pending_counts[signature]
                    if candidates:
                        # A single queued closure belongs to the newest matching
                        # assistant. Repeated identical groups consume matching turns
                        # in transcript order, one by one.
                        offset = max(0, len(candidates) - remaining)
                        target = candidates.pop(offset)
                    pending_counts[signature] -= 1
                if target is None:
                    target = message
                    messages.append(target)
                active_assistant = target
                active_call_ids = call_ids(target)
                continue

            if message.get("role") != "tool":
                messages.append(message)
                continue

            call_id = message.get("tool_call_id")
            target = (active_assistant
                      if isinstance(call_id, str) and call_id in active_call_ids else None)
            if target is None and isinstance(call_id, str) and call_id:
                target = next((assistant for assistant in reversed(messages)
                               if assistant.get("role") == "assistant"
                               and call_id in call_ids(assistant)), None)
            if target is None or not isinstance(call_id, str) or not call_id:
                messages.append(message)
                inserted_results += 1
                continue

            target_index = next(index for index, assistant in enumerate(messages)
                                if assistant is target)
            cursor = target_index + 1
            already_present = False
            while cursor < len(messages) and messages[cursor].get("role") != "assistant":
                if (messages[cursor].get("role") == "tool"
                        and messages[cursor].get("tool_call_id") == call_id):
                    already_present = True
                    break
                cursor += 1
            if already_present:
                continue

            assistant_call_ids = call_ids(target)
            cursor = target_index + 1
            while (cursor < len(messages)
                   and messages[cursor].get("role") == "tool"
                   and messages[cursor].get("tool_call_id") in assistant_call_ids):
                cursor += 1
            messages.insert(cursor, message)
            inserted_results += 1

        self._pending_tool_result_messages = []
        return inserted_results

    def finish(self):
        if self.finalized:
            return
        self.finalized = True
        if self.inflight is not None and self.journal is not None:
            self.journal.emit('native_batch_action_unresolved', origin_request_id=self.origin,
                              origin_snapshot_id=self.origin_snapshot, batch_index=self.index - 1,
                              call=self.inflight, effect_status='UNKNOWN',
                              reason='worker terminated without closing selected action', **self._lineage())
            if self._integrity_enabled():
                self._record_receipt(
                    self.inflight, "UNKNOWN", "ACTION_UNRESOLVED: worker terminated",
                )
            call_id = self.inflight.get("id")
            if isinstance(call_id, str) and call_id:
                function = self.inflight.get("function")
                name = function.get("name") if isinstance(function, dict) else "unknown"
                if not isinstance(name, str) or not name:
                    name = "unknown"
                self._pending_tool_result_messages.append(tool_reply(
                    call_id, name, Outcome.ERROR,
                    (
                        "OUTCOME UNKNOWN: worker terminated without an execution receipt; "
                        "inspect current state before re-issuing this call."
                    ),
                    receipt={"code": "host_no_result"},
                ))
        self.inflight = None
        if self.pending and self.journal is not None:
            calls = copy.deepcopy(self.pending)
            next_index = self._call_index(calls[0], self.index) if self._rejected_edits else self.index
            self.journal.emit('native_batch_unexecuted', origin_request_id=self.origin,
                              origin_snapshot_id=self.origin_snapshot,
                              next_index=next_index, calls=calls,
                              reason='worker ended before pending batch exhausted', **self._lineage())
            if self._integrity_enabled():
                for call in calls:
                    self._record_receipt(
                        call, "NOT_RUN", "BATCH_UNEXECUTED: worker ended before selection",
                    )
            self._queue_unexecuted_tool_results(
                calls, reason="worker ended before pending batch exhausted",
            )
            self.pending = []
        self.frozen_tools = None
        self._live_authority_tools = None

    def _integrity_enabled(self) -> bool:
        from kernel_frame_edit_integrity import enabled as integrity_enabled
        from kernel_native_prefix import enabled as prefix_enabled
        return integrity_enabled() or prefix_enabled()

    @staticmethod
    def _call_index(call: dict, fallback: int = 0) -> int:
        value = call.get("id") if isinstance(call, dict) else None
        try:
            return int(str(value).rsplit("_", 1)[1])
        except (IndexError, TypeError, ValueError):
            return int(fallback)

    @staticmethod
    def _failure_reason(record: dict, result: object) -> str:
        detail = str(record.get("observation") or record.get("detail") or result or "unknown")
        if "complete target source was not delivered" in detail:
            return "TARGET_SOURCE_NOT_DELIVERED: " + detail
        from kernel_check_bound import stop_line
        if (stopped := stop_line(detail)) is not None:
            return "CHECK_STOPPED_BY_ENGINE: " + stopped
        normalized = "_".join(str(result).upper().split()) or "UNKNOWN_RESULT"
        return f"RESULT_{normalized}: {detail}"

    def _record_closed_receipt(self, record: dict, result: object, *,
                               created_check: str | None = None) -> None:
        tool = str(self.inflight.get("function", {}).get("name", "")) if isinstance(
            self.inflight, dict) else ""
        status = check_stop_receipt_status(tool, record, closed_receipt_status(tool, result))
        detail = CREATED_CHECK_HINT if created_check is not None else ""
        if tool == "parallel" and status == "APPLIED":
            observation = record.get("observation")
            if isinstance(observation, str):
                detail = next((line for line in observation.splitlines()
                               if line.startswith("subframe_request_cap=") and
                               line.removeprefix("subframe_request_cap=").isdecimal()), "")
        target = created_check or ""
        if status != "APPLIED":
            from kernel_batch_independent_edits import (
                FILE_EDIT_TOOLS,
                target_label,
            )
            from kernel_batch_independent_edits import (
                enabled as independent_enabled,
            )

            if independent_enabled() and tool in FILE_EDIT_TOOLS:
                target = target_label(self.inflight)
        self._record_receipt(
            self.inflight, status,
            "" if status == "APPLIED" else self._failure_reason(record, result),
            detail=detail, target=target,
        )

    def _record_receipt(self, call: dict, status: str, reason: str, *, detail: str = "",
                        target: str = "") -> None:
        if not self._integrity_enabled():
            return
        call = call if isinstance(call, dict) else {}
        function = call.get("function", {}) if isinstance(call.get("function"), dict) else {}
        receipt = {
            "call_id": str(call.get("id", "unknown")),
            "batch_index": self._call_index(call),
            "tool": str(function.get("name", "unknown")),
            "status": str(status),
            "reason": str(reason),
        }
        if detail:
            receipt["detail"] = detail
        if target:
            receipt["target"] = target
        self._frame_integrity_receipts.append(receipt)
        if self.journal is not None:
            self.journal.emit(
                "native_batch_call_receipt",
                origin_request_id=self.origin,
                tool_call_id=receipt["call_id"],
                batch_index=receipt["batch_index"],
                tool=receipt["tool"],
                receipt_status=receipt["status"],
                receipt_reason=receipt["reason"],
                **({"receipt_target": target} if target else {}),
                **self._lineage(),
            )

    def take_model_receipts(self) -> list[dict]:
        """Render pending receipts; prefix mode acknowledges only a completed send."""
        if not self._integrity_enabled() or not self._frame_integrity_receipts:
            return []
        from kernel_native_prefix import enabled as prefix_enabled
        if prefix_enabled():
            return copy.deepcopy(self._frame_integrity_receipts)
        return self._consume_model_receipts()

    def _consume_model_receipts(self) -> list[dict]:
        if not self._frame_integrity_receipts:
            return []
        rows = copy.deepcopy(self._frame_integrity_receipts)
        self._frame_integrity_receipts.clear()
        if self.journal is not None:
            self.journal.emit(
                "native_batch_receipts_delivered",
                origin_request_id=self.origin,
                receipt_count=len(rows),
                receipts=copy.deepcopy(rows),
                **self._lineage(),
            )
        return rows

    @staticmethod
    def render_model_receipts(receipts: list[dict]) -> str:
        lines = ["[NATIVE BATCH RECEIPTS]", "Every queued call has an explicit host receipt."]
        compact_checks = os.environ.get("STATEFRAME_COMPACT_BATCH_CHECK_RECEIPTS", "off") == "on"
        for receipt in receipts:
            status = str(receipt.get("status", "UNKNOWN"))
            reason = str(receipt.get("reason", ""))
            if compact_checks and receipt.get("tool") == "run_tests" and status == "RED":
                # The journal keeps the full reason. A check batch can otherwise
                # repeat a multi-selector traceback once per call in this panel.
                summary, _, output = reason.partition("\n")
                if len(output) > _CHECK_RECEIPT_DETAIL_CHARS:
                    reason = f"{summary} [{len(output)} characters of check output omitted]"
            suffix = f"(reason={reason})" if reason else ""
            detail = receipt.get("detail", "")
            if detail:
                suffix += f"; {detail}"
            target = f" {receipt['target']}" if receipt.get("target") else ""
            lines.append(
                f"call {receipt.get('batch_index', '?')} {receipt.get('tool', 'unknown')}{target}: "
                f"{status}{suffix}"
            )
        return "\n".join(lines)

    def model_receipt_message(self) -> dict | None:
        receipts = self.take_model_receipts()
        from kernel_read_receipts import source_first_enabled
        if source_first_enabled():
            receipts = [row for row in receipts if row.get("status") != "APPLIED"
                        or row.get("reason") or row.get("detail")]
        if not receipts:
            return None
        return {"role": "user", "content": self.render_model_receipts(receipts)}

    def menu_for_pending(self, tools):
        """Keep the provider's menu stable until an ordered batch is exhausted.

        Green-lock/applicability changes still guard each dispatched action, but
        a sibling proposed under the old menu is parsed as that old tool rather
        than misreported as an unknown tool on the next request.
        """
        if os.environ.get("STATEFRAME_EMPIRICAL_FIXES", "off") != "on":
            return tools
        if not self.pending or self.frozen_tools is None:
            return tools
        # Preserve the current policy surface even when preparation keeps the
        # originating request's schemas for provenance and source grounding.
        self._live_authority_tools = tools
        current_names = [item.get("function", {}).get("name") for item in tools]
        frozen_names = [item.get("function", {}).get("name") for item in self.frozen_tools]
        if current_names != frozen_names and self.journal is not None:
            self.journal.emit(
                "native_batch_menu_frozen",
                origin_request_id=self.origin,
                current_tools=current_names,
                frozen_tools=frozen_names,
                reason="menu frozen for batch duration",
                dispatch=False,
                **self._lineage(),
            )
        return copy.deepcopy(self.frozen_tools)


def instructions(base: str) -> str:
    return base.replace('Choose one tool per decision.',
        'You may return up to 16 tool calls in one response. They execute in the order '
        'returned, without another model turn between them. Each tool consumes one decision. '
        'Wait for results before choosing actions that depend on unknown results. '
        'Use done only as the final call when your work is complete.')


def frame_instructions(base: str) -> str:
    return base.replace('each request is a fresh decision',
                        'each model request receives a fresh view of state').replace(
        'select one useful action.', 'select useful tool calls. A returned batch executes in order; '
        'the next model request receives the resulting state, without conversation history.')
