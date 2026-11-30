"""Deterministic, explicitly ordered tool-menu composition."""
from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache


# Stages describe the complete per-request menu pipeline.  A stage may be
# omitted for an arm, but an installed stage always runs at this fixed point.
MENU_STAGE_ORDER = (
    "work_record_seed",
    "continuation",
    "generated",
    "decision_state",
    "tool_applicability",
    "repeat_guard",
    "work_record_restore",
    "terminal_green_lock",
    "closure_reserve",
)
_MENU_STAGES = frozenset(MENU_STAGE_ORDER)
_MAX_MEMO_BYTES = 256 * 1024


@lru_cache(maxsize=1)
def _reuse_switch() -> Callable[[], bool] | None:
    try:
        from stateframe import _startup_optimization_enabled as enabled
    except ModuleNotFoundError as error:
        if error.name != "stateframe":
            raise
        return None
    return enabled


def schema_reuse_enabled() -> bool:
    enabled = _reuse_switch()
    return enabled is not None and enabled()


def _canonical_menu_digest(payload: dict) -> str:
    canonical = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(canonical).hexdigest()


@lru_cache(maxsize=4)
def _menu_digest_for_bytes(ordered: bytes) -> str:
    return _canonical_menu_digest(json.loads(ordered))


def freeze_menu_payload(payload: dict, *, reuse: bool) -> dict:
    """Detach a wire menu and bind it to its canonical digest."""
    if reuse:
        try:
            ordered = json.dumps(
                payload, ensure_ascii=False, separators=(",", ":"),
            ).encode("utf-8")
            snapshot = json.loads(ordered) if len(ordered) <= _MAX_MEMO_BYTES else None
        except (TypeError, ValueError, RecursionError):
            snapshot = None
        # The ordered bytes include the effective schemas, schema version,
        # allow-set and optional done decision key. Use the eager copy if the
        # JSON round trip would coerce values such as tuples or object keys.
        if snapshot == payload:
            snapshot["digest"] = _menu_digest_for_bytes(ordered)
            return snapshot
    snapshot = copy.deepcopy(payload)
    snapshot["digest"] = _canonical_menu_digest(snapshot)
    return snapshot


def compose_menu(
    tools: Sequence[dict],
    stages: Mapping[str, Callable[[list[dict]], Sequence[dict]]],
) -> list[dict]:
    """Apply declared stages in the one canonical order.

    Registration order is intentionally irrelevant. Unknown stages are an
    error so a new mutator cannot silently bypass the declared pipeline.
    """
    unknown = sorted(set(stages) - _MENU_STAGES)
    if unknown:
        raise ValueError(f"unknown menu stages: {unknown}")
    current = list(tools)
    for name in MENU_STAGE_ORDER:
        apply = stages.get(name)
        if apply is None:
            continue
        result = apply(current)
        if result is None:
            raise TypeError(f"menu stage {name!r} returned None")
        current = list(result)
    return current


PLAN_OBSERVATION_PROPOSAL_LIMIT = 8192
PLAN_OBSERVATION_READ_LINES = 32
PLAN_OBSERVATION_READ_CHARS = 2048


@dataclass(frozen=True)
class PlanObservationChoice:
    fork: str
    proceed: str
    path: str | None = None
    first: int = 0
    last: int = 0
    net_value: int = 0  # In thousandths of the proposal's common loss unit.


def _plan_text(value: object) -> bool:
    return (isinstance(value, str) and 0 < len(value) <= 160
            and value == value.strip() and value.isprintable())


def _plan_losses(value: object, count: int) -> bool:
    return (isinstance(value, list) and len(value) == count
            and all(type(loss) is int and 0 <= loss <= 10000 for loss in value))


def rank_plan_observations(
        content: object, feasible: Callable[[str, int, int], bool],
) -> PlanObservationChoice | None:
    """Choose from a bounded common loss table, including the zero-cost prior decision."""
    if not isinstance(content, str) or len(content) > PLAN_OBSERVATION_PROPOSAL_LIMIT:
        return None
    if len(content.encode("utf-8", errors="surrogatepass")) > PLAN_OBSERVATION_PROPOSAL_LIMIT:
        return None

    def unique_keys(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate proposal key")
        return result

    try:
        proposal = json.loads(content, object_pairs_hook=unique_keys)
    except (ValueError, RecursionError):
        return None
    if not isinstance(proposal, dict) or set(proposal) != {
            "fork", "decisions", "prior_losses", "observations"}:
        return None
    fork, decisions, prior, observations = (
        proposal[field] for field in ("fork", "decisions", "prior_losses", "observations"))
    if (not _plan_text(fork) or not isinstance(decisions, list)
            or not 2 <= len(decisions) <= 4 or not all(map(_plan_text, decisions))
            or len(set(decisions)) != len(decisions)
            or not _plan_losses(prior, len(decisions))
            or not isinstance(observations, list) or len(observations) > 4):
        return None
    default = prior.index(min(prior))
    choices = [PlanObservationChoice(fork, decisions[default])]
    for row in observations:
        if not isinstance(row, dict) or set(row) != {"path", "first", "last", "cost", "outcomes"}:
            return None
        path, first, last, cost, outcomes = (
            row[field] for field in ("path", "first", "last", "cost", "outcomes"))
        if (not _plan_text(path) or type(first) is not int or type(last) is not int
                or not 1 <= first <= last or last - first >= PLAN_OBSERVATION_READ_LINES
                or type(cost) is not int or not 0 <= cost <= 10000
                or not isinstance(outcomes, list) or not 2 <= len(outcomes) <= 4):
            return None

        total_probability = posterior_loss = 0
        expected_losses = [0] * len(decisions)
        labels = set()
        changes_decision = False
        for outcome in outcomes:
            if not isinstance(outcome, dict) or set(outcome) != {
                    "result", "probability", "decision", "losses"}:
                return None
            label, probability, decision, losses = (
                outcome[field] for field in ("result", "probability", "decision", "losses"))
            if (not _plan_text(label) or label in labels or type(probability) is not int
                    or not 1 <= probability <= 1000 or type(decision) is not int
                    or not 0 <= decision < len(decisions) or not _plan_losses(losses, len(decisions))):
                return None
            best = min(range(len(decisions)), key=lambda index: (losses[index], index != default, index))
            if decision != best:
                return None
            labels.add(label)
            total_probability += probability
            posterior_loss += probability * losses[best]
            changes_decision |= best != default
            for index, loss in enumerate(losses):
                expected_losses[index] += probability * loss
        # A proposal cannot create value by using a different prior for each read.
        if (total_probability != 1000
                or any(abs(loss - 1000 * prior[index]) > 500
                       for index, loss in enumerate(expected_losses))):
            return None
        net = expected_losses[default] - posterior_loss - cost * 1000
        if changes_decision and net > 0 and feasible(path, first, last):
            choices.append(PlanObservationChoice(fork, decisions[default], path, first, last, net))
    return min(choices, key=lambda choice: (-choice.net_value, choice.path or "",
                                             choice.first, choice.last))


__all__ = ["MENU_STAGE_ORDER", "compose_menu"]
