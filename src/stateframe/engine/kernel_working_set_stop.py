"""Durable, typed suspension at the certified preparation boundary.

Every preparation refusal is resumable BLOCKED. Only mandatory-envelope
overflow carries an impossibility proof; search exhaustion never does.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
import hashlib

if __package__:
    from .kernel_read_receipts import enabled
    from .kernel_working_set_state import emit_event, state_for
else:
    from kernel_read_receipts import enabled
    from kernel_working_set_state import emit_event, state_for


class ReasonCode(str, Enum):
    SYSTEM_TOOL_SURFACE_OVER_CAP = "SYSTEM_TOOL_SURFACE_OVER_CAP"
    HERO_REQUIRED_SOURCE_OVER_CAP = "HERO_REQUIRED_SOURCE_OVER_CAP"
    MANDATORY_ENVELOPE_OVER_CAP = "MANDATORY_ENVELOPE_OVER_CAP"
    # The mandatory floor itself (fixed + protected + pins) cannot fit the cap:
    # the same measured proof, reported when no candidate below the floor exists.
    FLOOR_INFEASIBLE = "FLOOR_INFEASIBLE"
    # Retained for compatibility with earlier journals.
    BYTE_POLICY_DOMAIN_EXHAUSTED = "BYTE_POLICY_DOMAIN_EXHAUSTED"
    NO_PROGRESS = "NO_PROGRESS"
    TOKEN_ADMISSION_SEARCH_EXHAUSTED = "TOKEN_ADMISSION_SEARCH_EXHAUSTED"
    ACTIVE_OBLIGATION_LIMIT = "ACTIVE_OBLIGATION_LIMIT"
    RECOVERY_ROUTE_UNAVAILABLE = "RECOVERY_ROUTE_UNAVAILABLE"
    SOURCE_SNAPSHOT_UNSTABLE = "SOURCE_SNAPSHOT_UNSTABLE"
    CAPTURE_BLOB_UNAVAILABLE = "CAPTURE_BLOB_UNAVAILABLE"
    PREPARATION_CONTRACT_FAILURE = "PREPARATION_CONTRACT_FAILURE"


BLOCKING_REASONS = frozenset(ReasonCode)
SUSPENSION_REASON_OVERRIDES = {
    ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED: ReasonCode.PREPARATION_CONTRACT_FAILURE,
    ReasonCode.MANDATORY_ENVELOPE_OVER_CAP: ReasonCode.NO_PROGRESS,
    ReasonCode.FLOOR_INFEASIBLE: ReasonCode.NO_PROGRESS,
}
MANDATORY_ENVELOPE_REASONS = frozenset({
    ReasonCode.MANDATORY_ENVELOPE_OVER_CAP, ReasonCode.FLOOR_INFEASIBLE,
    ReasonCode.SYSTEM_TOOL_SURFACE_OVER_CAP, ReasonCode.HERO_REQUIRED_SOURCE_OVER_CAP})
_VIOLATED_LIMITS = frozenset({"serialized_bytes", "token_count_unavailable", "prompt_tokens",
    "frame_tokens", "output_allocation", "context_tokens", "protected_capacity"})


@dataclass(frozen=True)
class MandatoryEnvelopeEvidence:
    """Measured evidence restored from the authenticated journal, never a new proof."""
    mandatory_bytes: int
    byte_cap: int
    body_sha256: str
    breakdown: tuple[tuple[str, int], ...]
    measurement_method: str = "serialized_bytes"
    measured_tokens: int | None = None
    token_cap: int | None = None

    def validate(self) -> None:
        if (type(self.mandatory_bytes) is not int or type(self.byte_cap) is not int
                or self.byte_cap < 0 or self.mandatory_bytes <= 0):
            raise ValueError("invalid mandatory envelope capacity")
        if self.measurement_method == "serialized_bytes":
            if (self.mandatory_bytes <= self.byte_cap
                    or self.measured_tokens is not None or self.token_cap is not None):
                raise ValueError("mandatory envelope must exceed the byte cap")
        elif (self.measurement_method != "tokenize"
                or type(self.measured_tokens) is not int or type(self.token_cap) is not int
                or not 0 <= self.token_cap < self.measured_tokens):
            raise ValueError("mandatory envelope must exceed the exact token cap")
        if (len(self.body_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.body_sha256)):
            raise ValueError("invalid mandatory envelope measurement")
        names = [name for name, _ in self.breakdown]
        if (not names or len(names) != len(set(names))
                or not set(names) <= {"fixed", "protected", "pins"}
                or any(type(n) is not int or n < 0 for _, n in self.breakdown)
                or sum(n for _, n in self.breakdown) != self.mandatory_bytes):
            raise ValueError("mandatory envelope breakdown must cover exact bytes")

    def document(self) -> dict[str, object]:
        tokens = ({"measured_tokens": self.measured_tokens, "token_cap": self.token_cap}
                  if self.measurement_method == "tokenize" else {})
        return {"mandatory_bytes": self.mandatory_bytes, "byte_cap": self.byte_cap,
                "body_sha256": self.body_sha256, "breakdown": dict(self.breakdown),
                "measurement_method": self.measurement_method,
                "verified": True, "mandatory_only": True, **tokens}


@dataclass(frozen=True)
class MandatoryEnvelopeProof:
    mandatory_wire: bytes = field(repr=False)
    byte_cap: int
    breakdown: tuple[tuple[str, int], ...]
    measured_tokens: int | None = None
    token_cap: int | None = None

    def evidence(self) -> MandatoryEnvelopeEvidence:
        if not isinstance(self.mandatory_wire, bytes):
            raise ValueError("mandatory envelope requires exact serialized bytes")
        return MandatoryEnvelopeEvidence(len(self.mandatory_wire), self.byte_cap,
            hashlib.sha256(self.mandatory_wire).hexdigest(), self.breakdown,
            "tokenize" if self.measured_tokens is not None else "serialized_bytes",
            self.measured_tokens, self.token_cap)

    def validate(self) -> None:
        self.evidence().validate()

    def document(self) -> dict[str, object]:
        return self.evidence().document()


_CAP_PROVENANCE_ORDER = ("calibrated", "transport", "provider_retry", "caller")


@dataclass(frozen=True)
class PromptLimitDiagnostic:
    measured_tokens: int
    token_limit: int
    method: str

    def __post_init__(self) -> None:
        if (type(self.measured_tokens) is not int or type(self.token_limit) is not int
                or not 0 < self.token_limit < self.measured_tokens <= (1 << 53) - 1
                or self.method not in ("calibrated_bytes", "tokenize")):
            raise ValueError("invalid prompt limit diagnostic")

    def document(self) -> dict[str, object]:
        return {"measured_tokens": self.measured_tokens, "token_limit": self.token_limit,
                "method": self.method}


@dataclass(frozen=True)
class Suspension:
    reason_code: ReasonCode
    logical_request_id: str
    due_ordinal: int
    snapshot_digest: str
    active_obligation_digest: str
    violated_limits: tuple[str, ...]
    proof: MandatoryEnvelopeProof | MandatoryEnvelopeEvidence | None
    minimum_policy_candidate_ref: str | None
    trials_ref: str
    recovery_condition: str
    floor_bytes: int = 0
    cap: int = 0
    section_breakdown: tuple[tuple[str, int], ...] = ()
    detail: str = ""
    cap_provenance: tuple[str, ...] = ()
    preparation_reason: ReasonCode | None = None
    prompt_limit_diagnostic: PromptLimitDiagnostic | None = None

    def validate(self) -> None:
        if (type(self.floor_bytes) is not int or self.floor_bytes < 0
                or type(self.cap) is not int or self.cap < 0
                or not isinstance(self.detail, str)
                or not isinstance(self.section_breakdown, tuple)
                or any(not isinstance(row, tuple) or len(row) != 2
                       or not isinstance(row[0], str) or not row[0]
                       or type(row[1]) is not int or row[1] < 0
                       for row in self.section_breakdown)
                or len(dict(self.section_breakdown)) != len(self.section_breakdown)):
            raise ValueError("invalid suspension byte diagnostics")
        if (not isinstance(self.cap_provenance, tuple)
                or self.cap_provenance != tuple(source for source in _CAP_PROVENANCE_ORDER
                                               if source in self.cap_provenance)):
            raise ValueError("invalid suspension cap provenance")
        if (not isinstance(self.reason_code, ReasonCode)
                or self.reason_code not in BLOCKING_REASONS):
            raise ValueError("BLOCKED requires a typed preparation reason")
        if self.preparation_reason is not None and (
            not isinstance(self.preparation_reason, ReasonCode)
            or SUSPENSION_REASON_OVERRIDES.get(self.preparation_reason) is not self.reason_code
        ):
            raise ValueError("invalid allocator reason for suspension")
        if (type(self.due_ordinal) is not int or self.due_ordinal < 1
                or not all(isinstance(value, str) and value for value in (
                    self.logical_request_id, self.trials_ref, self.recovery_condition))
                or (self.minimum_policy_candidate_ref is not None and (
                    not isinstance(self.minimum_policy_candidate_ref, str)
                    or not self.minimum_policy_candidate_ref))):
            raise ValueError("invalid suspension boundary or evidence references")
        if (not isinstance(self.violated_limits, tuple)
                or not all(isinstance(limit, str) and limit in _VIOLATED_LIMITS
                           for limit in self.violated_limits)
                or len(set(self.violated_limits)) != len(self.violated_limits)):
            raise ValueError("invalid suspension violated limits")
        if self.prompt_limit_diagnostic is not None and (
            not isinstance(self.prompt_limit_diagnostic, PromptLimitDiagnostic)
            or "prompt_tokens" not in self.violated_limits
        ):
            raise ValueError("invalid suspension prompt limit diagnostic")
        for digest in (self.snapshot_digest, self.active_obligation_digest):
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(c not in "0123456789abcdef" for c in digest)):
                raise ValueError("invalid suspension digest")
        proof_required = self.reason_code in MANDATORY_ENVELOPE_REASONS | {ReasonCode.NO_PROGRESS}
        if proof_required or self.proof is not None:
            if (self.reason_code not in MANDATORY_ENVELOPE_REASONS | {ReasonCode.NO_PROGRESS}
                    or not isinstance(self.proof, (MandatoryEnvelopeProof, MandatoryEnvelopeEvidence))
                    or not self.minimum_policy_candidate_ref
                    or self.violated_limits != (("prompt_tokens",) if self.proof.token_cap is not None
                                                else ("serialized_bytes",))):
                raise ValueError("suspension requires typed mandatory-envelope evidence")
            self.proof.validate()

    def document(self) -> dict[str, object]:
        self.validate()
        return {"reason_code": self.reason_code.value,
                "logical_request_id": self.logical_request_id, "due_ordinal": self.due_ordinal,
                "snapshot_digest": self.snapshot_digest,
                "active_obligation_digest": self.active_obligation_digest,
                "violated_limits": list(self.violated_limits),
                "proof": self.proof.document() if self.proof is not None else None,
                "minimum_policy_candidate_ref": self.minimum_policy_candidate_ref,
                "trials_ref": self.trials_ref, "recovery_condition": self.recovery_condition,
                "floor_bytes": self.floor_bytes, "cap": self.cap,
                "section_breakdown": dict(self.section_breakdown), "detail": self.detail,
                **({"preparation_reason": self.preparation_reason.value} if self.preparation_reason else {}),
                **({"cap_provenance": list(self.cap_provenance)} if self.cap_provenance else {}),
                **({"prompt_limit_diagnostic": self.prompt_limit_diagnostic.document()}
                   if self.prompt_limit_diagnostic is not None else {})}

    @classmethod
    def from_document(cls, value: Mapping[str, object]) -> Suspension:
        fields = dict(value)
        fields["reason_code"] = ReasonCode(fields["reason_code"])
        if "preparation_reason" in fields:
            fields["preparation_reason"] = ReasonCode(fields["preparation_reason"])
        fields["violated_limits"] = tuple(fields["violated_limits"])
        diagnostic = fields.pop("prompt_limit_diagnostic", None)
        if "prompt_tokens" in fields["violated_limits"] and isinstance(diagnostic, dict):
            try:
                fields["prompt_limit_diagnostic"] = PromptLimitDiagnostic(**diagnostic)
            except (TypeError, ValueError):
                pass  # The optional report cannot invalidate the durable stop.
        fields["section_breakdown"] = tuple(dict(fields.get("section_breakdown", {})).items())
        if "cap_provenance" in fields:
            provenance = fields["cap_provenance"]
            if not isinstance(provenance, list):
                raise ValueError("invalid suspension cap provenance document")
            fields["cap_provenance"] = tuple(provenance)
        if fields["proof"] is not None:
            proof = dict(fields["proof"])
            if proof.pop("verified", None) is not True or proof.pop("mandatory_only", None) is not True:
                raise ValueError("unverified mandatory envelope evidence")
            proof["breakdown"] = tuple(proof["breakdown"].items())
            fields["proof"] = MandatoryEnvelopeEvidence(**proof)
        suspension = cls(**fields)
        suspension.validate()
        return suspension


class WorkingSetSuspended(Exception):
    """Internal orderly stop signal, caught before all generic request failures."""
    def __init__(self, suspension: Suspension, *, counts: Mapping[str, int] | None = None):
        suspension.validate()
        self.suspension = suspension
        self.counts = dict(counts or {})
        super().__init__(suspension.reason_code.value)

    def outcome(self) -> dict[str, object]:
        document = self.suspension.document()
        reason = _terminal_reason(self.suspension)
        problem = {**self.counts, "reason_code": reason,
                   "suspension": document}
        return {"result": "BLOCKED", "reason_code": reason,
                "allocation_reason_code": (self.suspension.preparation_reason or self.suspension.reason_code).value,
                "accepted": False, "certified": False, "resumable": True,
                "suspension": document, "problems": [problem]}


def _terminal_reason(suspension: Suspension) -> str:
    if suspension.reason_code in {ReasonCode.SYSTEM_TOOL_SURFACE_OVER_CAP,
                                  ReasonCode.HERO_REQUIRED_SOURCE_OVER_CAP}:
        return suspension.reason_code.value
    if suspension.proof is not None:
        return "WORKING_SET_ALLOCATION_BLOCKED"
    if suspension.reason_code is ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED:
        return ReasonCode.PREPARATION_CONTRACT_FAILURE.value
    return suspension.reason_code.value


def is_suspended_result(result: Mapping[str, object]) -> bool:
    if (not enabled() or result.get("result") != "BLOCKED"
            or result.get("resumable") is not True):
        return False
    try:
        suspension = Suspension.from_document(result["suspension"])
    except (KeyError, TypeError, ValueError, AttributeError):
        return False
    # Old engine results used the umbrella reason for every durable suspension.
    return result.get("reason_code") in (_terminal_reason(suspension), "WORKING_SET_ALLOCATION_BLOCKED")


def record_problem(runtime: object, problem: Mapping[str, object]) -> None:
    """Bounded local diagnostics; the outcome always carries its own problem too."""
    problems = getattr(runtime, "_working_set_problems", None)
    if problems is None:
        problems = runtime._working_set_problems = []
    if len(problems) < 32:
        problems.append(dict(problem))


def suspend(runtime: object, suspension: Suspension) -> None:
    if not enabled():
        return
    suspension.validate()
    evidence_refs = {}
    if suspension.proof is not None:
        if not isinstance(suspension.proof, MandatoryEnvelopeProof):
            raise ValueError("a new suspension requires freshly verified mandatory bytes")
        if __package__:
            from .kernel_read_receipts import _blob
        else:
            from kernel_read_receipts import _blob
        # Only proven floor overflow has exact mandatory bytes to persist.
        evidence_refs["mandatory_envelope_blob_ref"] = _blob(
            runtime, suspension.proof.mandatory_wire.decode("utf-8"))
    state = state_for(runtime)
    # capture_read writes blobs and its lifecycle event synchronously before
    # returning a successful page. There are no deferred capture writes to flush.
    counts = {"active_count": len(state.active_obligations()),
              "due_count": sum(o.state == "DUE" for o in state.active_obligations()),
              "pinned_count": sum(o.recovery_pin for o in state.active_obligations())}
    signal = WorkingSetSuspended(suspension, counts=counts)
    emit_event(runtime, "working_set_blocked", suspension=suspension.document(),
               active_index=state.checkpoint(), **evidence_refs, **counts)
    # emit_event sets state.suspension only AFTER the event has been fsynced.
    record_problem(runtime, signal.outcome()["problems"][0])
    raise signal


def inject_suspension_for_test(runtime: object, suspension: Suspension) -> None:
    """In-process injection only. No environment/configuration activation path."""
    runtime._working_set_test_injection = suspension


def check_test_injection(runtime: object) -> None:
    if not enabled():
        return
    suspension = getattr(runtime, "_working_set_test_injection", None)
    if suspension is not None:
        del runtime._working_set_test_injection
        suspend(runtime, suspension)
