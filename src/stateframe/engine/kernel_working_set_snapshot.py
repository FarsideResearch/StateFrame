"""Immutable inputs for a detached, replayable complete-candidate transaction.

Only snapshot construction may hydrate blobs. Rendering never consults a live
runtime, workspace, environment, journal, clock or residency index.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Literal

if __package__:
    from .kernel_edit_tool_names import PROTOCOL_EDIT_TOOL_NAMES
    from .kernel_execution_reply_budget import ShellDelivery, freeze_shell_deliveries
    from .kernel_read_receipts import ReceiptIdentity, DecodedSpan, line_digests_with_numbers
else:
    from kernel_edit_tool_names import PROTOCOL_EDIT_TOOL_NAMES
    from kernel_execution_reply_budget import ShellDelivery, freeze_shell_deliveries
    from kernel_read_receipts import ReceiptIdentity, DecodedSpan, line_digests_with_numbers

if TYPE_CHECKING:
    if __package__:
        from .kernel_working_set_paging import PageWitness, SourcePage, TaskPage
    else:
        from kernel_working_set_paging import PageWitness, SourcePage, TaskPage


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class SnapshotConstructionError(ValueError):
    """Typed incomplete-authority diagnostic, never a live suspension."""
    def __init__(self, reason: str, *, detail: str = "") -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(reason)


@dataclass(frozen=True)
class SourceSlot:
    key: str
    obligation_ids: tuple[str, ...]
    identity: ReceiptIdentity
    payload: str
    page: str
    line_digests: tuple[str, ...]
    line_numbers: tuple[int, ...]
    recovery_arguments: bytes
    admission_ordinal: int
    last_use_ordinal: int
    state: str
    recovery_pin: bool = False
    kind: str = "product"
    # Each carrier contains exactly one captured interval; never merge pages.
    capture_ids: tuple[str, ...] = ()
    payload_start: int | None = None
    # Anchor-independent model-window rendering used only when another source
    # in the same request is degraded; excluded from ordinary repr digests.
    degraded_page: str | None = field(default=None, repr=False)
    degraded_payload_start: int | None = field(default=None, repr=False)
    previous_mode: str | None = None
    # An identical closure interval can supply its existing user-role grammar
    # when the captured native tool result is no longer in the newest exchange.
    standalone_page: str | None = None
    standalone_payload_start: int | None = None
    # Plan-only proposals were absent from the source panels at freeze time.
    # Their omission can share a path notice; capture debt never can.
    plan_only: bool = False

    def __post_init__(self) -> None:
        for name in ("obligation_ids", "capture_ids", "line_digests", "line_numbers"):
            value = getattr(self, name)
            if not isinstance(value, (list, tuple)):
                raise ValueError("source slot sequence must be finite")
            object.__setattr__(self, name, tuple(value))
        if (not isinstance(self.key, str) or not self.key or not self.obligation_ids
                or not all(isinstance(k, str) and k for k in self.obligation_ids)
                or not isinstance(self.identity, ReceiptIdentity)
                or not isinstance(self.payload, str) or not isinstance(self.page, str)
                or self.payload not in self.page
                or not isinstance(self.recovery_arguments, bytes)
                or type(self.admission_ordinal) is not int or self.admission_ordinal < 1
                or type(self.last_use_ordinal) is not int or self.last_use_ordinal < 0
                or self.previous_mode not in {None, "F", "D", "O"}
                or type(self.recovery_pin) is not bool
                or type(self.plan_only) is not bool
                or self.state not in {"DUE", "RESIDENT", "DEGRADED", "RETIRING",
                                      "DISCHARGED", "SUPERSEDED", "CLOSURE", "PLAN", "OPTIONAL"}):
            raise ValueError("source slot lacks immutable source authority")
        if digest(self.payload.encode()) != self.identity.payload_sha256:
            raise ValueError("capture payload digest differs")
        if line_digests_with_numbers(self.payload, self.identity.first_line) != (
                self.line_digests, self.line_numbers):
            raise ValueError("capture line digests differ")
        if not isinstance(json.loads(self.recovery_arguments), dict):
            raise ValueError("invalid recovery arguments")
        if self.payload_start is not None:
            raw, payload = self.page.encode(), self.payload.encode()
            if (type(self.payload_start) is not int or self.payload_start < 0
                    or raw[self.payload_start:self.payload_start + len(payload)] != payload):
                raise ValueError("source payload interval differs")
        if self.degraded_page is None:
            if self.degraded_payload_start is not None:
                raise ValueError("degraded payload offset lacks a carrier")
        else:
            if not isinstance(self.degraded_page, str):
                raise ValueError("degraded carrier must be text")
            raw, payload = self.degraded_page.encode(), self.payload.encode()
            if (type(self.degraded_payload_start) is not int or self.degraded_payload_start < 0
                    or raw[self.degraded_payload_start:
                        self.degraded_payload_start + len(payload)] != payload):
                raise ValueError("degraded source payload interval differs")
        if self.standalone_page is None:
            if self.standalone_payload_start is not None:
                raise ValueError("standalone payload lacks a carrier")
        elif (not isinstance(self.standalone_page, str)
              or type(self.standalone_payload_start) is not int
              or self.standalone_payload_start < 0
              or self.standalone_page.encode()[self.standalone_payload_start:
                  self.standalone_payload_start + len(self.payload.encode())] != self.payload.encode()):
            raise ValueError("standalone payload interval differs")


@dataclass(frozen=True)
class PreparationSnapshot:
    fixed_body: bytes
    sources: tuple[SourceSlot, ...]
    request_id: str
    due_ordinal: int
    byte_cap: int
    protected_paths: tuple[str, ...] = ()
    current_revisions: tuple[tuple[str, str], ...] = ()
    deferred_paths: tuple[str, ...] = ()
    prompt_limit: int = 33_344
    frame_limit: int | None = None
    context_limit: int | None = None
    output_tokens: int | None = None
    layouts: tuple[Literal["plain", "final_cache", "stable_first"], ...] = ("plain",)
    # Position in fixed messages before the opaque newest user suffix/exchange.
    insertion_index: int | None = None
    dialect: str = "llama.cpp"
    reasoning_mode: str = "on"
    bytes_per_token: float = 2.46
    output_reserve: int = 0
    safety_reserve: int = 0
    tokenizer_identity: str = ""
    recovery_allowed: bool = True
    recovery_schema: bytes = b""
    recovery_owner_allowed: bool = True
    # Fixed-message coordinates, explicitly owned by assignment-derived truth.
    # Other fixed messages remain opaque regardless of host-looking contents.
    truth_message_indexes: tuple[int, ...] | None = None
    # Complete native grep pages have no continuation footer to carry this.
    grep_result_digests: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    # Fresh reads reserve overlapping source ranges during admission.
    protected_ranges: tuple[tuple[str, int, int], ...] = field(default=(), repr=False)
    # Provider environment authority is frozen at construction. Keep the unset
    # default out of repr/digests so the llama.cpp default path stays identical.
    provider_reasoning_effort: str | None = field(default=None, repr=False)
    truthful_read_panels: bool = field(default=False, repr=False)
    page_witnesses: tuple[PageWitness, ...] = field(default=(), repr=False)
    paging_active: bool = field(default=False, repr=False)
    source_pages: tuple[SourcePage, ...] = field(default=(), repr=False)
    task_page: TaskPage | None = field(default=None, repr=False)
    # Fresh captures may use an exact prefix page only under the explicit byte-wall switch.
    byte_wall_degraded_slots: tuple[str, ...] = field(default=(), repr=False)
    # Sources that may page under pressure, including capture debt and
    # closure windows. Keep the historical field name for snapshot digests.
    degrade_due_keys: tuple[str, ...] = field(default=(), repr=False)
    # Selected prefix lengths in Unicode code points, bound by the certificate.
    degrade_excerpts: tuple[tuple[str, int], ...] = field(default=(), repr=False)
    guaranteed_floor: bool = field(default=False, repr=False)
    omission_notice: bool = field(default=False, repr=False)
    recent_source_keys: tuple[str, ...] = field(default=(), repr=False)
    source_first: bool = field(default=False, repr=False)
    public_check_output: str = field(default="", repr=False)
    # The host's own list of files this request leaves out, shown right after the check output.
    source_index: str = field(default="", repr=False)
    # A wish for fitting only: seat loaded skills before the newest pages take the room. The
    # finished request never carries it.
    skills_first: bool = field(default=False, repr=False)
    hero_source_evidence: bool = field(default=False, repr=False)
    expected_output_tokens: int | None = field(default=None, repr=False)
    omitted_wire_facts: bool = field(default=False, repr=False)
    # Exact host-owned shell partitions, detached before any envelope shortening.
    shell_deliveries: tuple[ShellDelivery, ...] = field(default=(), repr=False)

    @property
    def slots(self) -> tuple[SourceSlot, ...]:
        return self.sources

    @property
    def logical_ordinal(self) -> int:
        return self.due_ordinal

    def __getstate__(self):
        state = vars(self).copy()
        if not self.degrade_excerpts:
            state.pop("degrade_excerpts", None)
        if not self.degrade_due_keys:
            state.pop("degrade_due_keys", None)
        if not self.guaranteed_floor:
            state.pop("guaranteed_floor", None)
        if not self.omission_notice:
            state.pop("omission_notice", None)
        if not self.recent_source_keys:
            state.pop("recent_source_keys", None)
        if not self.source_first:
            state.pop("source_first", None)
        if not self.public_check_output:
            state.pop("public_check_output", None)
        if not self.source_index:
            state.pop("source_index", None)
        if not self.skills_first:
            state.pop("skills_first", None)
        if not self.hero_source_evidence:
            state.pop("hero_source_evidence", None)
        if self.expected_output_tokens is None:
            state.pop("expected_output_tokens", None)
        if not self.omitted_wire_facts:
            state.pop("omitted_wire_facts", None)
        if not self.shell_deliveries:
            state.pop("shell_deliveries", None)
        return state

    def __post_init__(self) -> None:
        for name in ("sources", "protected_paths", "deferred_paths", "layouts",
                     "degrade_due_keys"):
            value = getattr(self, name)
            if not isinstance(value, (list, tuple)):
                raise ValueError("snapshot sequence must be finite")
            object.__setattr__(self, name, tuple(value))
        if not isinstance(self.current_revisions, (list, tuple)):
            raise ValueError("current revisions must be finite")
        object.__setattr__(self, "current_revisions", tuple(tuple(row) for row in self.current_revisions))
        if not isinstance(self.protected_ranges, (list, tuple)):
            raise ValueError("protected ranges must be finite")
        ranges = tuple(tuple(row) if isinstance(row, (list, tuple)) else ()
                       for row in self.protected_ranges)
        if any(len(row) != 3 or not isinstance(row[0], str) or not row[0]
               or any(type(line) is not int or line < 1 for line in row[1:])
               or row[1] > row[2] for row in ranges):
            raise ValueError("invalid protected ranges")
        object.__setattr__(self, "protected_ranges", ranges)
        if not isinstance(self.grep_result_digests, (list, tuple)):
            raise TypeError("grep result-set bindings must be a list or tuple")
        grep_digests = tuple(tuple(row) if isinstance(row, (list, tuple)) else ()
                             for row in self.grep_result_digests)
        if (any(len(row) != 2 or not isinstance(row[0], str) or not row[0]
                or not isinstance(row[1], str) or not re.fullmatch(r"[0-9a-f]{24}", row[1])
                for row in grep_digests) or len(dict(grep_digests)) != len(grep_digests)):
            raise ValueError("invalid grep result-set bindings")
        object.__setattr__(self, "grep_result_digests", grep_digests)
        if not isinstance(self.shell_deliveries, (list, tuple)):
            raise TypeError("shell delivery bindings must be finite")
        deliveries = tuple(self.shell_deliveries)
        if (not all(isinstance(delivery, ShellDelivery) for delivery in deliveries)
                or len({delivery.call_id for delivery in deliveries}) != len(deliveries)):
            raise ValueError("invalid shell delivery bindings")
        object.__setattr__(self, "shell_deliveries", deliveries)
        effort = self.provider_reasoning_effort
        if (effort is not None and
                (not isinstance(effort, str) or not effort or effort != effort.strip().lower())):
            raise ValueError("invalid frozen provider reasoning effort")
        if not isinstance(self.fixed_body, bytes):
            raise ValueError("snapshot provider body must be immutable bytes")
        body = json.loads(self.fixed_body)
        if (not isinstance(body, dict) or not isinstance(body.get("messages"), list)
                or not all(isinstance(row, dict) for row in body["messages"])
                or not all(isinstance(slot, SourceSlot) for slot in self.sources)
                or not isinstance(self.request_id, str) or not self.request_id
                or type(self.byte_cap) is not int or self.byte_cap < 0
                or type(self.due_ordinal) is not int or self.due_ordinal < 1
                or type(self.prompt_limit) is not int or self.prompt_limit < 0
                or len({slot.key for slot in self.sources}) != len(self.sources)
                or not self.layouts or not set(self.layouts) <= {"plain", "final_cache", "stable_first"}
                or self.dialect not in {"llama.cpp", "openai-strict", "openai-compatible"}
                or self.reasoning_mode not in {"on", "off", "passthrough"}
                or not isinstance(self.recovery_schema, bytes)
                or type(self.recovery_allowed) is not bool
                or type(self.recovery_owner_allowed) is not bool
                or type(self.guaranteed_floor) is not bool):
            raise ValueError("invalid preparation snapshot")
        if (len(set(self.degrade_due_keys)) != len(self.degrade_due_keys)
                or not set(self.degrade_due_keys) <= {
                    slot.key for slot in self.sources
                    if slot.state in {"DUE", "RESIDENT", "DEGRADED", "CLOSURE", "PLAN"}}):
            raise ValueError("degradation must name unique pageable slots")
        excerpts = tuple(tuple(row) for row in self.degrade_excerpts)
        if excerpts:
            lengths = {slot.key: len(slot.payload) for slot in self.sources
                       if slot.key in self.degrade_due_keys}
            if (any(len(row) != 2 or row[0] not in lengths or type(row[1]) is not int
                    or not 0 < row[1] < lengths[row[0]] for row in excerpts)
                    or len(dict(excerpts)) != len(excerpts)):
                raise ValueError("degraded excerpts must be strict captured prefixes")
        object.__setattr__(self, "degrade_excerpts", excerpts)
        indexes = self.truth_message_indexes
        if indexes is None:
            # Direct snapshot callers have no captured suffix ownership. Only
            # the canonical StateFrame position is unambiguous in that case.
            indexes = _canonical_truth_indexes(body["messages"])
        if (not isinstance(indexes, (tuple, list)) or len(set(indexes)) != len(indexes)
                or any(type(i) is not int or not 0 <= i < len(body["messages"]) for i in indexes)):
            raise ValueError("invalid delivery-truth ownership")
        object.__setattr__(self, "truth_message_indexes", tuple(indexes))
        for name in ("frame_limit", "context_limit", "output_tokens", "insertion_index",
                     "expected_output_tokens"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("invalid snapshot optional limit")
        for name in ("output_reserve", "safety_reserve"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError("invalid snapshot reserve")
        if (not isinstance(self.bytes_per_token, (int, float))
                or isinstance(self.bytes_per_token, bool)
                or not 0 < self.bytes_per_token < float("inf")):
            raise ValueError("invalid frozen byte calibration")
        if (any(len(row) != 2 or not all(isinstance(v, str) and v for v in row)
                for row in self.current_revisions)
                or len(dict(self.current_revisions)) != len(self.current_revisions)):
            raise ValueError("invalid current revision bindings")
        if (type(self.paging_active) is not bool
                or not isinstance(self.page_witnesses, tuple)
                or not isinstance(self.source_pages, tuple)
                or not isinstance(self.byte_wall_degraded_slots, tuple)
                or len(set(self.byte_wall_degraded_slots)) != len(self.byte_wall_degraded_slots)
                or not all(isinstance(key, str) and key for key in self.byte_wall_degraded_slots)
                or (not self.paging_active and
                    (self.page_witnesses or self.source_pages or self.task_page is not None
                     or self.byte_wall_degraded_slots))):
            raise ValueError("invalid frozen paging authority")
        if self.paging_active:
            if __package__:
                from .kernel_working_set_paging import PageWitness, SourcePage, TaskPage
            else:
                from kernel_working_set_paging import PageWitness, SourcePage, TaskPage
            if (any(type(page) is not SourcePage for page in self.source_pages)
                    or any(type(witness) is not PageWitness for witness in self.page_witnesses)
                    or self.page_witnesses != tuple(page.witness for page in self.source_pages)
                    or len({w.parent_slot_id for w in self.page_witnesses}) != len(self.page_witnesses)
                    or not {w.parent_slot_id for w in self.page_witnesses} <=
                    {slot.key for slot in self.sources}
                    or not set(self.byte_wall_degraded_slots) <=
                    {w.parent_slot_id for w in self.page_witnesses}
                    or any((slot := next(s for s in self.sources if s.key == key)).state != "DUE"
                           or slot.recovery_pin for key in self.byte_wall_degraded_slots)
                    or (self.task_page is not None and type(self.task_page) is not TaskPage)):
                raise ValueError("invalid page witness inventory")

    @property
    def snapshot_digest(self) -> str:
        extra = f"grep_result_digests={self.grep_result_digests!r}" if self.grep_result_digests else ""
        if self.protected_ranges:
            extra += f"protected_ranges={self.protected_ranges!r}"
        if self.truthful_read_panels:
            extra += "truthful_read_panels=True"
        if self.paging_active:
            if __package__:
                from .kernel_working_set_render import snapshot_digest
            else:
                from kernel_working_set_render import snapshot_digest
            extra += snapshot_digest(self)
        if self.degrade_excerpts:
            extra += f"degrade_excerpts={self.degrade_excerpts!r}"
        if self.guaranteed_floor:
            extra += "guaranteed_floor=True"
        if self.public_check_output:
            extra += f"public_check_output={self.public_check_output!r}"
        if self.source_index:
            extra += f"source_index={self.source_index!r}"
        if self.expected_output_tokens is not None:
            extra += f"expected_output_tokens={self.expected_output_tokens}"
        if self.omitted_wire_facts:
            extra += "omitted_wire_facts=True"
        if self.degrade_due_keys:
            extra += "degraded_pages=" + repr(tuple(
                (slot.key, slot.degraded_page, slot.degraded_payload_start)
                for slot in self.sources if slot.degraded_page is not None))
        return digest((repr(self) + extra).encode())

    @property
    def ledger_digest(self) -> str:
        return digest(json.dumps([asdict(s) for s in self.sources],
                    default=lambda value: value.decode(), sort_keys=True).encode())


def _canonical_truth_indexes(messages):
    """The host StateFrame follows the leading system messages and task."""
    # Snapshot-only host projections can contain just the StateFrame. Live
    # suffix ownership is still checked before admitting this coordinate.
    if (len(messages) == 1 and messages[0].get("role") == "user"
            and str(messages[0].get("content", "")).startswith("[StateFrame]\n")):
        return (0,)
    task = next((i for i, m in enumerate(messages) if m.get("role") != "system"), len(messages))
    state = task + 1
    if (state < len(messages) and messages[task].get("role") == "user"
            and str(messages[task].get("content", "")).startswith("Task:")
            and messages[state].get("role") == "user"
            and str(messages[state].get("content", "")).startswith("[StateFrame]\n")):
        return (state,)
    return ()


def _merge_source(sources, proposed):
    """Keep read lifecycle authority while retaining identical closure grammar."""
    for index, slot in enumerate(sources):
        if slot.capture_ids and proposed.kind == "task_source":
            continue
        if (slot.identity.path == proposed.identity.path
                and slot.identity.revision == proposed.identity.revision
                and slot.identity.first_line == proposed.identity.first_line
                and slot.identity.last_line == proposed.identity.last_line
                and slot.payload == proposed.payload
                and (slot.identity.lossy_span is None or
                     slot.identity.lossy_span.presentation_version == "model-source-window/1")):
            if slot.capture_ids:
                sources[index] = replace(slot, standalone_page=proposed.page,
                                         standalone_payload_start=proposed.payload_start)
            elif proposed.kind == "task_source":
                sources[index] = proposed
            return
    sources.append(proposed)


def _replaceable_read_panel(message, sources, fresh_revisions):
    """Match an owned standalone read panel to an exact captured subrange."""
    if __package__:
        from .kernel_read_exec import _visible_read_page
    else:
        from kernel_read_exec import _visible_read_page

    content = message.get("content")
    page = _visible_read_page(content)
    if page is None:
        return False
    if page["path"] in fresh_revisions and fresh_revisions[page["path"]] != page["revision"]:
        return True
    start, end = page["start_line"], page["end_line"]
    if page["start_column"] != 0:
        return False
    payload = content.split("\n", 2)[2].splitlines(keepends=True)
    if len(payload) < end - start + 1:
        return False
    payload = payload[:end - start + 1]
    if page["end_column"] is not None:
        payload[-1] = payload[-1][:page["end_column"]]
    return any(
        slot.identity.path == page["path"] and slot.identity.revision == page["revision"]
        and slot.identity.first_line <= start <= end <= slot.identity.last_line
        and slot.payload.splitlines(keepends=True)[
            start - slot.identity.first_line:end - slot.identity.first_line + 1] == payload
        for slot in sources if (slot.capture_ids or slot.kind == "task_source")
        and slot.identity.lossy_span is None)


def _check_output_paths(output: str, runtime: object, editable: set[str]) -> set[str]:
    """Map diagnostic locations to safe, editable workspace identities."""
    from kernel_request_source_window import _safe_framefit_path

    root_value = getattr(getattr(runtime, "owner", None), "root", None)
    root = None
    if root_value is not None:
        try:
            root = Path(root_value).resolve()
        except (OSError, TypeError, ValueError):
            return set()
    paths = set()
    # Keep quoted traceback names whole; never recover a relative suffix from
    # an unsafe absolute, traversal or Windows-drive diagnostic location.
    locations = re.finditer(
        r'File "([^"\r\n]+)", line [0-9]+|'
        r'(?<!\S)((?:[A-Za-z]:)?[\w./\\-]+\.[\w]+):[0-9]+', output)
    for match in locations:
        value = (match.group(1) or match.group(2)).replace("\\", "/")
        try:
            if value.startswith("/"):
                if root is None:
                    continue
                value = Path(value).relative_to(root).as_posix()
            path = _safe_framefit_path(value)
            if path is None:
                continue
            if root is not None:
                path = _safe_framefit_path((root / path).resolve().relative_to(root).as_posix())
        except (OSError, ValueError):
            continue
        if path is not None and (not editable or path in editable):
            paths.add(path)
    return paths


def _freeze_grep_digests(exchange, owner) -> tuple[tuple[str, str], ...]:
    """Match host page receipts to native result rows before detaching."""
    if not exchange:
        return ()
    grep_calls = {call["id"] for call in exchange[0]["tool_calls"]
                  if isinstance(call.get("function"), dict) and call["function"].get("name") == "grep"}
    pending = {}
    for row in exchange[1:]:
        call_id, content = row["tool_call_id"], row.get("content")
        if call_id not in grep_calls or row.get("name", "grep") != "grep" or not isinstance(content, str):
            continue
        header = content.partition("\n")[0]
        if (header.startswith("[search page] shown=") and " complete=true" in header
                and not header.startswith(("[search page] shown=0 ", "[search page] shown=1 "))):
            pending[call_id] = content
    if not pending:
        return ()
    bindings = []
    for receipt in reversed(getattr(owner, "_receipts", ())):
        page = receipt.get("grep_page") if isinstance(receipt, dict) and receipt.get("kind") == "grep" else None
        if not isinstance(page, dict):
            continue
        call_id = page.get("provider_call_id")
        if not isinstance(call_id, str) or call_id not in pending:
            continue
        content = pending.pop(call_id)
        chars, result = page.get("chars"), receipt.get("result_set_digest")
        if (type(chars) is int and 0 < chars <= len(content)
                and (chars == len(content) or content[chars] == "\n")
                and isinstance(result, str) and re.fullmatch(r"[0-9a-f]{24}", result)
                and digest(content[:chars].encode()) == page.get("sha256")):
            bindings.append((call_id, result))
        if not pending:
            break
    return tuple(sorted(bindings))



def _split_task_scaffolding(messages, task_index, frame_index, runtime):
    """Move host-added orientation out of the task's protected goal row."""
    row = getattr(runtime.owner, "task_row", None)
    goal = row.get("msg") if isinstance(row, Mapping) else None
    content = messages[task_index].get("content")
    if not isinstance(goal, str) or not goal or not isinstance(content, str):
        return False
    goal_text = "Task: " + goal
    if not content.startswith(goal_text + "\n"):
        return False
    if __package__:
        from .kernel_stateframe_framefit5 import _state_payload, _serialize_state_message
    else:
        from kernel_stateframe_framefit5 import _state_payload, _serialize_state_message

    if frame_index is not None:
        payload, state = _state_payload(messages[frame_index])
        identity = state["framefit5"].get("task")
        if isinstance(identity, dict):
            identity["sha256"] = digest(goal_text.encode())
            messages[frame_index] = {
                **messages[frame_index], "content": _serialize_state_message(payload)}
    messages[task_index] = {**messages[task_index], "content": goal_text}
    messages.insert(task_index + 1, {"role": "user", "content": content[len(goal_text):].lstrip("\n")})
    return True


def freeze_preparation(body, runtime, *, request_id: str, byte_cap: int,
                       prompt_limit: int = 33_344, frame_limit: int | None = None,
                       layouts=("plain",), dialect="llama.cpp",
                       reasoning_mode="on", source_first=False, read_reservation=False) -> PreparationSnapshot:
    """Detach authoritative captures and canonical closure windows once.

    Existing source parsers identify host-owned windows. User/tool prose is
    opaque and never classified by a path substring. Missing blobs fail closed.
    """
    from kernel_launch_identity_cost import normalized_reasoning_effort

    provider_effort = (normalized_reasoning_effort()
                       if dialect == "openai-strict" else None)
    from kernel_measurement import _read_journal_blob
    if __package__:
        from .kernel_read_receipts import hero_source_evidence_enabled
    else:
        from kernel_read_receipts import hero_source_evidence_enabled
    from kernel_read_reuse_visibility import editable_read_paths
    from kernel_request_source_window import (parse_model_source_window, parse_window,
                                              _model_window_segments, _window_segments)
    from kernel_stateframe_framefit5 import (_validated_exchange_and_volatile_tail,
                                             FrameFit5Error)

    frozen = json.loads(json.dumps(body))
    from kernel_working_set_snapshot_compat import snapshot_semantic_messages
    messages = snapshot_semantic_messages(frozen["messages"])
    sources = []
    state = getattr(runtime, "working_set_state", None)
    # An index past the live limit is complete (no capture is ever dropped);
    # its overshoot is retired by the O carriers the allocator must select.
    ledger = getattr(runtime, "read_capture_ledger", None)
    captures = {c.capture_id: c for c in ledger.all()} if ledger is not None else {}
    for obligation in state.active_obligations() if state is not None else ():
        owned = [captures[key] for key in obligation.capture_ids]
        if not owned or any(c.identity != obligation.identity for c in owned):
            raise ValueError("obligation capture identity differs")
        capture = owned[-1]
        payload = json.loads(_read_journal_blob(runtime.journal.path, capture.payload_blob_ref))
        page = json.loads(_read_journal_blob(runtime.journal.path, capture.original_page_blob_ref))
        recovery = json.loads(capture.recovery_arguments)
        # Canonical identity is the resolved authority for an admitted alias,
        # including absolute workspace paths; keep original coordinates intact.
        recovery["path"] = obligation.identity.path
        sources.append(SourceSlot(obligation.obligation_id, (obligation.obligation_id,),
            obligation.identity, payload, page, capture.line_digests, capture.line_numbers,
            json.dumps(recovery).encode(), obligation.admission_ordinal,
            obligation.last_use_ordinal, obligation.state, obligation.recovery_pin,
            "tests" if obligation.identity.path.startswith("tests/") else "product",
            tuple(c.capture_id for c in owned),
            payload_start=(len(page.encode()) - len(payload.encode())
                           if page.endswith(payload) else page.encode().find(payload.encode())),
            previous_mode=obligation.previous_mode))

    # Only assembler-owned user windows before the suffix can be optional.
    try:
        exchange, boundary, _tail = _validated_exchange_and_volatile_tail(messages)
    except (ValueError, FrameFit5Error):
        exchange = ()
        default_boundary = len(messages)
        if messages and str(messages[-1].get("content", "")).startswith("[WIRE VOLATILE TAIL]"):
            default_boundary -= 1
        boundary = next((i for i, m in enumerate(messages)
                         if m.get("role") in {"assistant", "tool"}), default_boundary)
    suffix = list(getattr(getattr(runtime, "_active_capture", None),
                          "_framefit5_newest_user_suffix", ()))
    # Visible-check cues are appended after the newest user turn is recorded, so they
    # sit between that turn and the exchange. They are not part of the suffix.
    suffix_end = boundary
    if suffix:
        if __package__:
            from .kernel_visible_refresh import is_cue_message
        else:
            from kernel_visible_refresh import is_cue_message
        while (suffix_end > 0 and is_cue_message(messages[suffix_end - 1])
               and messages[suffix_end - 1] != suffix[-1]):
            suffix_end -= 1
    suffix_start = suffix_end - len(suffix)
    if suffix and not exchange and boundary == len(messages) and (
            suffix_start < 0 or messages[suffix_start:suffix_end] != suffix):
        # Without an exchange a cue can also follow the volatile tail: a continued run starts with
        # applied edits and a failing check before the model's first turn.
        tail = boundary
        while tail > 0 and is_cue_message(messages[tail - 1]):
            tail -= 1
        if (0 < tail < boundary
                and str(messages[tail - 1].get("content", "")).startswith("[WIRE VOLATILE TAIL]")):
            suffix_end = tail - 1
            suffix_start = suffix_end - len(suffix)
    if suffix and (suffix_start < 0 or messages[suffix_start:suffix_end] != suffix):
        raise SnapshotConstructionError("SOURCE_SNAPSHOT_UNSTABLE")
    fixed = []
    truth_indexes = []
    owned_truth = {i for i in _canonical_truth_indexes(messages) if i < suffix_start}
    if not owned_truth:
        if __package__:
            from .kernel_stable_wire_ownership import request_frame_index
        else:
            from kernel_stable_wire_ownership import request_frame_index
        try:
            owned_truth.add(request_frame_index(messages,
                capture=getattr(runtime, "_active_capture", None), exchange_start=boundary))
        except ValueError:
            pass
    read_contract = getattr(getattr(runtime, "_active_capture", None),
                            "read_contract_wire_capsule", None)
    if isinstance(read_contract, str):
        owned_truth.update(i for i in range(suffix_start)
                           if messages[i] == {"role": "user", "content": read_contract})
    # Tail ownership is positional, after the newest exchange. A suffix can
    # quote the same marker and must not hide or acquire the real tail owner.
    if (messages and len(messages) - 1 >= boundary
            and messages[-1].get("role") == "user"
            and str(messages[-1].get("content", "")).startswith("[WIRE VOLATILE TAIL]")):
        owned_truth.add(len(messages) - 1)
    revisions = {}
    fresh_revisions = (
        {slot.identity.path: slot.identity.revision for slot in sources if slot.state == "DUE"}
        if source_first else {}
    )
    # Typed current revision observations survive even when their source body
    # was not selected into the legacy source panel.
    owner_actions = None
    pending_site_paths = set()
    reserved_site_ranges = set()
    due_read_revisions = {slot.identity.path: slot.identity.revision for slot in sources
                          if slot.state == "DUE" and slot.capture_ids}
    recent_paths = set()
    edited_paths = set()
    applied_edits = []
    turn = getattr(getattr(runtime, "_active_capture", None), "step", None)
    for index in sorted(owned_truth):
        message = messages[index]
        content = str(message.get("content", ""))
        if not content.startswith("[StateFrame]\n"):
            continue
        frame = json.loads(content.split("\n", 1)[1]).get("state", {}).get("framefit5", {})
        edited_paths.update(row["file"] for row in frame.get("applied_edits", ())
                            if isinstance(row, dict) and isinstance(row.get("file"), str))
        applied_edits.extend(frame.get("applied_edits", ()))
        if type(turn) is int:
            recent_paths.update(row["file"] for row in frame.get("applied_edits", ())
                if isinstance(row, dict) and isinstance(row.get("file"), str)
                and type(row.get("turn")) is int and turn - 3 <= row["turn"] < turn)
        for fact in frame.get("read_facts", ()):
            if isinstance(fact, dict) and isinstance(fact.get("current_revision"), str):
                revisions[fact.get("path")] = fact["current_revision"]
        sites = list(frame.get("open_sites", ()))
        if isinstance(frame.get("next_site"), dict):
            sites.append(frame["next_site"])
        for site in sites:
            if not isinstance(site, dict) or not isinstance(path := site.get("path"), str):
                continue
            bounds = site.get("lines")
            # A last-read hint locates a source window. It does not reserve
            # the rest of that file against the next read. Explicit edit
            # inventory, queued edits and failing checks still protect paths.
            # The actual send must honor the same range as the admission
            # quote once a matching read was committed at this revision.
            captured_site = path in due_read_revisions and due_read_revisions[path] == site.get("revision")
            if ((read_reservation or captured_site) and site.get("source") == "last_read_or_edit_region"
                    and isinstance(bounds, dict) and type(low := bounds.get("start")) is int
                    and type(high := bounds.get("end")) is int and 1 <= low <= high):
                reserved_site_ranges.add((path, low, high))
            else:
                pending_site_paths.add(path)
        actions = frame.get("owner_protocol", {}).get("admitted_actions")
        if isinstance(actions, list):
            owner_actions = tuple(actions)
    plan = getattr(runtime, "_request_source_closure", None)
    for path, revision in fresh_revisions.items():
        if path not in edited_paths:
            revisions[path] = revision
    deferred = set(plan.get("deferred_paths", ())) if isinstance(plan, dict) else set()
    check_output = ""
    whole_revisions = {}
    hero_source_evidence = source_first and hero_source_evidence_enabled()
    if hero_source_evidence:
        if __package__:
            from .kernel_scoped_required import changed_files
            from .kernel_visible_refresh import public_check_evidence, public_check_output
            from .kernel_working_set_windows import whole_task_windows
        else:
            from kernel_scoped_required import changed_files
            from kernel_visible_refresh import public_check_evidence, public_check_output
            from kernel_working_set_windows import whole_task_windows

        test_paths, check = public_check_evidence(runtime, prefer_required_failure=True)
        check_output = public_check_output(runtime, check)
        runtime._scoped_required_changed = changed_files(
            runtime, applied_edits, frozenset(capture.identity.path for capture in captures.values()))
        for slot in whole_task_windows(runtime, test_paths, edited_paths, sources):
            whole_revisions[slot.identity.path] = slot.identity.revision
            _merge_source(sources, slot)
        revisions.update(whole_revisions)
    from kernel_request_diet import truthful_read_panels_enabled
    from kernel_request_source_window import (
        DEFERRED_SOURCE_NOTICE_HEADER, DEFERRED_SOURCE_RANGES_LABEL, _DEFERRED_SOURCE_PATHS_LABEL,
    )

    insertion = None
    ownership = None
    reserved_pages = {slot.page for slot in sources if slot.capture_ids} if read_reservation else set()
    if source_first or read_reservation:
        if __package__:
            from .kernel_stable_wire_ownership import request_frame_index, request_ownership
        else:
            from kernel_stable_wire_ownership import request_frame_index, request_ownership
        active = getattr(runtime, "_active_capture", None)
        try:
            frame_index = request_frame_index(messages, capture=active, exchange_start=boundary)
            ownership = request_ownership(messages, frame_index, capture=active, exchange_start=boundary)
        except ValueError:
            pass
    for index, message in enumerate(messages):
        content = message.get("content")
        if suffix_start <= index < boundary and suffix:
            fixed.append(message)
            continue  # opaque user ownership outranks every host/source grammar
        if ownership is not None and ownership.host_owned(index) and message.get("role") == "user":
            if (reserved_pages and set(message) == {"role", "content"}
                    and isinstance(content, str) and content in reserved_pages):
                continue  # The corresponding frozen slot owns this entire reserved carrier.
            if source_first and _replaceable_read_panel(message, sources, fresh_revisions | whole_revisions):
                continue
        metadata = ((parse_model_source_window(content) or parse_window(content))
                    if message.get("role") == "user" and index < boundary else None)
        if isinstance(metadata, dict) and metadata.get("ranges"):
            path, revision = metadata["path"], metadata["revision"]
            observed = whole_revisions.get(path, fresh_revisions.get(path, revision))
            if observed != revision:
                continue
            if path in revisions and revisions[path] != revision:
                raise ValueError("source window differs from current revision observation")
            revisions[path] = revision
            # Parse owned bodies using the existing grammar, excluding its end
            # marker and restoring the exact trailing-newline declaration.
            segments = (_model_window_segments(content, metadata)
                        if parse_model_source_window(content) is not None
                        else _window_segments(content, metadata))
            if not segments:
                raise ValueError("source window lacks exact interval carriers")
            for descriptor, payload in segments:
                first, last = descriptor["start_line"], descriptor["end_line"]
                if descriptor.get("trailing_newline") is False and payload.endswith("\n"):
                    payload = payload[:-1]
                # These are decoded source-window coordinates. A closure body
                # alone cannot authenticate its offset in the raw whole file.
                last_column = len(payload.splitlines(keepends=True)[-1]) if payload else 0
                identity = ReceiptIdentity(path, revision, first, last, None, None,
                    digest(payload.encode()), DecodedSpan(0, last_column, "model-source-window/1"))
                key = "closure:" + digest((path + revision + str(first) + str(last) + payload).encode())
                from kernel_working_set_windows import render_frozen_span
                page, payload_start = render_frozen_span(metadata, descriptor, payload)
                degraded_page, degraded_payload_start = render_frozen_span(
                    metadata, descriptor, payload, stable_handle=True)
                digests, numbers = line_digests_with_numbers(payload, first)
                ordinal = max((s.admission_ordinal for s in sources), default=0) + 1
                _merge_source(sources, SourceSlot(key, (key,), identity, payload, page, digests, numbers,
                    json.dumps({"path": path, "start_line": first, "end_line": last}).encode(),
                    ordinal, 0, "CLOSURE", kind="tests" if path.startswith("tests/") else "context",
                    payload_start=payload_start, degraded_page=degraded_page,
                    degraded_payload_start=degraded_payload_start))
            continue
        if index < boundary and message.get("role") == "user" and isinstance(content, str):
            if content.startswith(DEFERRED_SOURCE_NOTICE_HEADER):
                for label in (_DEFERRED_SOURCE_PATHS_LABEL, DEFERRED_SOURCE_RANGES_LABEL):
                    if label in content:
                        deferred.update(line[2:] for line in content.split(label, 1)[1].splitlines()
                                        if line.startswith("- "))
                        break
                continue
            if content.startswith(("[Host fact]\n", "[Source page deferred]\n",
                                   "[Source read degraded for request size]\n",
                                   "[Source coverage]\n")) or content.startswith("kept "):
                continue
        if index == boundary:
            # Source follows StateFrame and precedes the opaque user suffix/exchange.
            insertion = next((i + 1 for i in truth_indexes
                if str(fixed[i].get("content", "")).startswith("[StateFrame]\n")), len(fixed))
        if index in owned_truth:
            truth_indexes.append(len(fixed))
        fixed.append(message)
    if insertion is None:
        insertion = next((i + 1 for i in truth_indexes
            if str(fixed[i].get("content", "")).startswith("[StateFrame]\n")), len(fixed))
    if __package__:
        from .kernel_working_set_windows import (
            disk_revision, frozen_plan_windows, frozen_embedded_windows, refreshed_read_windows,
        )
    else:
        from kernel_working_set_windows import (
            disk_revision, frozen_plan_windows, frozen_embedded_windows, refreshed_read_windows,
        )
    # Include capture duplicates as presentation proposals. _merge_source keeps
    # the retained obligation's mode/domain; a closure cannot promote it.
    proposed, plan_revisions = frozen_plan_windows(runtime,
        tuple(s for s in sources if not s.capture_ids), revisions)
    for proposal in proposed:
        _merge_source(sources, replace(proposal,
            admission_ordinal=max((s.admission_ordinal for s in sources), default=0) + 1))
    revisions.update(plan_revisions)
    if getattr(runtime, "owner", None) is not None:
        embedded, embedded_revisions = frozen_embedded_windows(runtime,
            [messages[i] for i in sorted(owned_truth)], tuple(sources), revisions)
        sources.extend(embedded)
        revisions.update(embedded_revisions)
    if hero_source_evidence and any(slot.kind == "task_source" for slot in sources):
        # System and task remain the preface. Whole-file evidence precedes the
        # frame, other host panels and the native exchange.
        task_index = next((i for i, row in enumerate(fixed) if row.get("role") == "user"), None)
        if task_index is not None:
            frame_index = insertion - 1 if insertion - 1 in truth_indexes else None
            insertion = task_index + 1
            if _split_task_scaffolding(fixed, task_index, frame_index, runtime):
                truth_indexes = [index + (index >= insertion) for index in truth_indexes]
    frozen["messages"] = fixed
    # Protection follows the pending edit surface, rather than every file the
    # workspace-wide edit authority would permit modifying.
    from kernel_request_source_window import _safe_framefit_path
    editable = editable_read_paths(runtime)
    protected = {path for path in pending_site_paths
                 if _safe_framefit_path(path) == path and (not editable or path in editable)}
    batch = getattr(runtime, "native_batch", None)
    for call in getattr(batch, "pending", ()):
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict) or function.get("name") not in {
                "edit", "str_replace", "insert_before", "file_create", "file_delete", "file_move", *PROTOCOL_EDIT_TOOL_NAMES}:
            continue
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                continue
        if not isinstance(arguments, dict):
            continue
        for key in ("path", "source_path", "destination_path"):
            path = _safe_framefit_path(arguments.get(key))
            if path is not None and (not editable or path in editable):
                protected.add(path)
    # Check receipts keep bounded, private stdout/stderr in insertion order.
    # Protect traceback paths from the newest failing check, not older failures.
    private = getattr(runtime, "_check_output_receipts", {})
    if isinstance(private, dict):
        for check in reversed(tuple(private.values())):
            if isinstance(check, dict) and check.get("exit_code") not in {None, 0}:
                output = str(check.get("stdout", "")) + "\n" + str(check.get("stderr", ""))
                protected.update(_check_output_paths(output, runtime, editable))
                break
    recent = set()
    if state is not None:
        recent = {entry.obligation_id for entry in state.active_obligations()
                  if state.next_due_ordinal - 3 <= entry.due_ordinal}
    recent.update(slot.key for slot in sources if slot.identity.path in recent_paths)
    if source_first:
        refreshed = refreshed_read_windows(runtime, captures.values(), edited_paths, sources, revisions)
        sources.extend(refreshed)
        recent.update(slot.key for slot in refreshed)
        recent.update(slot.key for slot in sources if slot.kind == "task_source")
        for slot in sources:
            path = slot.identity.path
            if slot.capture_ids and path not in revisions:
                # Nothing else observed this file. A shell command may have changed or removed
                # it since the read, and then the old page is not its current text.
                revisions[path] = disk_revision(runtime, path) or slot.identity.revision
    return PreparationSnapshot(json.dumps(frozen).encode(), tuple(sources), request_id,
        state.next_due_ordinal if state is not None else 1, byte_cap,
        tuple(sorted(protected)), tuple(sorted(revisions.items())), tuple(sorted(deferred)),
        prompt_limit, frame_limit, layouts=tuple(layouts), insertion_index=insertion,
        dialect=dialect, reasoning_mode=reasoning_mode,
        protected_ranges=tuple(sorted((path, low, high) for path, low, high in reserved_site_ranges
                                      if _safe_framefit_path(path) == path and (not editable or path in editable))),
        truth_message_indexes=tuple(truth_indexes),
        grep_result_digests=_freeze_grep_digests(exchange, getattr(runtime, "owner", None)),
        recovery_allowed=any(isinstance(t, dict) and isinstance(t.get("function"), dict)
            and t["function"].get("name") == "read" for t in frozen.get("tools", ())),
        recovery_owner_allowed=owner_actions is not None and "read" in owner_actions,
        recovery_schema=next((json.dumps(t["function"].get("parameters", {})).encode()
            for t in frozen.get("tools", ()) if isinstance(t, dict)
            and isinstance(t.get("function"), dict) and t["function"].get("name") == "read"), b""),
        provider_reasoning_effort=provider_effort,
        truthful_read_panels=truthful_read_panels_enabled(),
        recent_source_keys=tuple(sorted(recent)), source_first=source_first,
        public_check_output=check_output, hero_source_evidence=hero_source_evidence,
        shell_deliveries=freeze_shell_deliveries(messages))
