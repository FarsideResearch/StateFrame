"""Immutable evidence produced by the meter, consumed by final reconciliation.

This value does not admit requests. The existing budget reconciler and request
seal own admission and validate the value against their final body and limits.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import hashlib
import json

PROJECTION_VERSION = "provider-prompt-json/1"
PROMPT_FIELDS = (
    "messages", "tools", "functions", "tool_choice", "function_call",
    "response_format", "chat_template", "chat_template_kwargs",
    "add_generation_prompt", "continue_final_message", "parallel_tool_calls",
    "reasoning_effort", "reasoning_mode", "reasoning_budget_tokens",
)


def prompt_projection_body(body: Mapping[str, object]) -> dict[str, object]:
    """Return the exact body fields included in tokenizer projection."""
    return {key: body[key] for key in PROMPT_FIELDS if key in body}


def prompt_projection(body: Mapping[str, object]) -> str:
    # JSON preserves roles, message partitions, tools, call IDs/arguments and
    # provider template options. Output allocation and sampling are not prompt
    # text; their changes still require fresh body-bound admission evidence.
    return json.dumps(prompt_projection_body(body),
                      sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value: bytes) -> str:
    return "sha256:" + hashlib.sha256(value).hexdigest()


def prompt_capacity_failed(tokens: int | None, limit: int, method: str) -> bool:
    """Use the checked byte envelope when the tokenizer is unavailable."""
    return (method == "verified_byte_bound" or type(tokens) is not int or tokens < 0
            or (method != "calibrated_bytes" and tokens > limit))


def prompt_estimate_over_limit(tokens: int | None, limit: int, method: str) -> bool:
    """Flag a calibrated estimate overage so the final candidate can be trimmed."""
    return method == "calibrated_bytes" and type(tokens) is int and tokens > limit


def _hero_endpoint_size():
    from kernel_request_budget import ENDPOINT_SIZE
    from kernel_read_receipts import hero_source_evidence_enabled, source_first_enabled

    if (ENDPOINT_SIZE.expected_output_tokens is not None
            and source_first_enabled() and hero_source_evidence_enabled()):
        return ENDPOINT_SIZE
    return None


@dataclass(frozen=True, slots=True)
class RequestMeasurement:
    body_sha256: str
    request_bytes: int
    projection_sha256: str
    projection_version: str
    tokenizer_identity: str
    request_id: str
    logical_request_id: str
    prompt_tokens: int | None
    rejection_bound: int | None
    method: str
    output_tokens: int
    thinking_tokens: int
    safety_tokens: int
    template_overhead_tokens: int
    max_prompt_tokens: int
    max_request_bytes: int

    @classmethod
    def bind(cls, body: Mapping[str, object], *, tokenizer_identity: str,
             request_id: str, logical_request_id: str, tokens: int, method: str,
             template_overhead_tokens: int, max_prompt_tokens: int,
             max_request_bytes: int, wire: bytes | None = None) -> RequestMeasurement:
        from kernel_request_budget import (
            ENDPOINT_OUTPUT_BUDGET_TOKENS, ENDPOINT_THINKING_BUDGET_TOKENS,
            ENDPOINT_SAFETY_HEADROOM_TOKENS,
        )
        if wire is None:
            wire = json.dumps(body).encode()
            wire_body = body
        elif not isinstance(wire, bytes):
            raise TypeError("prepared request wire must be bytes")
        else:
            wire_body = json.loads(wire)
            if not isinstance(wire_body, dict):
                raise TypeError("prepared request wire must encode an object")
        output = body.get("max_completion_tokens", body.get("max_tokens"))
        if type(output) is not int or output <= 0:
            output = ENDPOINT_OUTPUT_BUDGET_TOKENS
        hero = _hero_endpoint_size()
        thinking = hero.thinking_tokens if hero is not None else ENDPOINT_THINKING_BUDGET_TOKENS
        safety = hero.safety_tokens if hero is not None else ENDPOINT_SAFETY_HEADROOM_TOKENS
        return cls(
            digest(wire), len(wire), digest(prompt_projection(wire_body).encode()),
            PROJECTION_VERSION, tokenizer_identity, request_id, logical_request_id,
            None if method == "verified_byte_bound" else tokens,
            tokens if method == "verified_byte_bound" else None, method,
            output, thinking, safety,
            template_overhead_tokens if method == "tokenize" else 0,
            max_prompt_tokens, max_request_bytes,
        )

    def matches(self, body: Mapping[str, object], *, tokenizer_identity: str,
                request_id: str, logical_request_id: str) -> bool:
        return (self.body_sha256 == digest(json.dumps(body).encode())
                and self.projection_sha256 == digest(prompt_projection(body).encode())
                and self.projection_version == PROJECTION_VERSION
                and self.tokenizer_identity == tokenizer_identity
                and self.request_id == request_id
                and self.logical_request_id == logical_request_id)

    def receipt_fields(self) -> dict[str, object]:
        return {"measurement": asdict(self), "measurement_body_sha256": self.body_sha256,
                "measured_prompt_tokens": self.prompt_tokens, "measure_method": self.method,
                "tokenizer_identity": self.tokenizer_identity,
                "template_overhead_tokens": self.template_overhead_tokens,
                "max_prompt_tokens": self.max_prompt_tokens, "max_request_bytes": self.max_request_bytes}

    def validate(self, body: Mapping[str, object], receipt: Mapping[str, object], *,
                 request_id: str, logical_request_id: str, tokenizer_identity: str,
                 capture: object | None = None) -> None:
        from kernel_request_seal import RequestSealError, log_seal_violation
        if not self.matches(body, tokenizer_identity=tokenizer_identity,
                            request_id=request_id, logical_request_id=logical_request_id):
            log_seal_violation("measurement body/projection/provider identity changed")
            raise RequestSealError("measurement body/projection/provider identity changed")
        if (self.request_bytes != len(json.dumps(body).encode())
                or receipt.get("body_sha256") != self.body_sha256
                or receipt.get("request_bytes") != self.request_bytes
                or any(receipt.get(key) != value for key, value in self.receipt_fields().items())):
            log_seal_violation("measurement and final budget receipt disagree")
            raise RequestSealError("measurement and final budget receipt disagree")
        if (self.method not in {"tokenize", "calibrated_bytes"}
                or prompt_capacity_failed(self.prompt_tokens, self.max_prompt_tokens, self.method)
                or self.request_bytes > self.max_request_bytes):
            log_seal_violation("measurement does not establish request capacity")
            raise RequestSealError("measurement does not establish request capacity")
        from kernel_request_budget import (
            ENDPOINT_CONTEXT_TOKENS, ENDPOINT_OUTPUT_BUDGET_TOKENS,
            ENDPOINT_SAFETY_HEADROOM_TOKENS, ENDPOINT_THINKING_BUDGET_TOKENS,
        )
        output = body.get("max_completion_tokens", body.get("max_tokens"))
        if type(output) is not int or output <= 0:
            output = ENDPOINT_OUTPUT_BUDGET_TOKENS
        hero = _hero_endpoint_size()
        thinking = hero.thinking_tokens if hero is not None else ENDPOINT_THINKING_BUDGET_TOKENS
        safety = hero.safety_tokens if hero is not None else ENDPOINT_SAFETY_HEADROOM_TOKENS
        prompt_limit = (hero.prompt_budget if hero is not None
                        else max(0, ENDPOINT_CONTEXT_TOKENS - output - thinking - safety))
        if hero is not None and capture is not None:
            from kernel_working_set_live import hero_send_prompt_limit

            prompt_limit = hero_send_prompt_limit(
                capture, prompt_limit, self.max_prompt_tokens, output_tokens=output,
                marker=receipt.get("output_reserve_reduced"), require_marker=True,
            )
        if (output != self.output_tokens or self.thinking_tokens != thinking
                or self.safety_tokens != safety or self.max_prompt_tokens > prompt_limit):
            log_seal_violation("measurement output/thinking/safety reserves disagree")
            raise RequestSealError("measurement output/thinking/safety reserves disagree")
