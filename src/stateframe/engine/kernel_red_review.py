"""Review a generated check when it first fails, not when it is written.

Generated checks can be wrong, so each one is compared with the task documents
(kernel_check_validator). Most generated checks never fail, and a passing check
costs the solver nothing, so reviewing every check up front spends one model call
per check for little. With ``STATEFRAME_CHECK_VALIDATOR_TIMING=first_failure`` a
check is written unreviewed and reviewed once, right before its first failure
would be shown. The reviewer then also sees the failure and the source from
before the task, which lets it recompute the asserted value.

The validator's invariant holds: a review can only withdraw one generated check.
It never clears another failure, passes anything or accepts a finish, and every
doubt keeps the check. A failure is left out of review when the check already
passed on an earlier revision, while the project's own checks fail, when it is bound to an accepted requirement, or
when it is one of the project's own tests.

A withdrawn check gets the same status as one withheld at authoring time, so the
gates treat both alike. Its file stays in the generated-check directory, outside the
result and outside the project's own test run. The verdict is cached by check digest in the
checkpointed validator state, so a resumed run does not ask again.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, MutableMapping

_LOGGER = logging.getLogger(__name__)
MAX_ORIGINAL_BYTES = 48 * 1024
_OBSERVATION_CHARS = 1200
EVENT = "failing_check_review"
STATE_KEY = "failing_checks_reviewed"


def enabled() -> bool:
    """On only with decoupled witnesses, whose failures reach the solver through this step.

    Without them a failing check can refuse done directly, so it keeps its review before it is written.
    """
    import kernel_check_validator as validator
    import kernel_witness_execution as producer

    return validator.enabled() and validator.timing() == "first_failure" and producer._decoupled_active()


def original_source(initial: object) -> str:
    """The product files from before the task, whole files only, within the byte limit."""
    if not isinstance(initial, Mapping):
        return ""
    parts: list[str] = []
    left = MAX_ORIGINAL_BYTES
    for path in sorted(path for path, text in initial.items() if isinstance(path, str) and isinstance(text, str)):
        part = f"--- {path} ---\n{initial[path]}"
        size = len(part.encode("utf-8", errors="replace")) + 1
        if size <= left:
            left -= size
            parts.append(part)
    return "\n".join(parts)


def _candidates(runtime: object, state: Mapping) -> list[tuple[str, str, str]]:
    """(obligation, check code, failure) for each failing check that was never put to review."""
    import kernel_focused_red as focus
    import kernel_witness_execution as producer
    from kernel_requirement_recheck import _green_now

    if (state.get("hold_proactive_reds") or not producer.reds_are_current(runtime)
            or not _green_now(runtime)):
        return []
    sources = state.get("witness_execution", {}).get("sources", {})
    atoms = producer.atom_checks(state)
    regressed = producer.own_regressions(state)
    asked = state.get(STATE_KEY, ())
    found: dict[str, tuple[str, str, str]] = {}
    skipped = set()
    for red in producer.scheduled_product_reds(state):
        ident = red.obligation_id
        if red.receipt_id in regressed:
            skipped.add(ident)
        if red.source == producer._VISIBLE_SOURCE or ident in atoms or ident in found:
            continue
        digest = sources.get(ident, {}).get("sha256")
        if not isinstance(digest, str) or digest in asked:
            continue
        if focus.validator_outcome(state, ident, digest) != "unreviewed":
            continue
        data = focus._frozen_source(state, ident, digest)
        if data is None:
            continue
        observation = " ".join(str(red.observation).split())[:_OBSERVATION_CHARS]
        found[ident] = (ident, data.decode("utf-8", errors="replace"), observation)
    return [row for ident, row in found.items() if ident not in skipped]


def _withdraw(state: MutableMapping, ident: str) -> None:
    """Record the check as withheld and drop its result from the current execution."""
    from kernel_blind_witness import RETIRED_HOST_FAULT, WITNESS_STATE_KEY

    records = state.get(WITNESS_STATE_KEY)
    if isinstance(records, MutableMapping):
        # The path and digest stay: they keep the file out of the project's own test collection.
        records[ident] = {**records[ident], "status": "missing", "host_fault": RETIRED_HOST_FAULT}
    execution = state.get("witness_execution")
    if isinstance(execution, MutableMapping):
        execution["receipts"] = [row for row in execution["receipts"] if row["obligation_id"] != ident]
        for name in ("sources", "frozen_available"):
            if isinstance(execution.get(name), Mapping):
                execution[name] = {key: value for key, value in execution[name].items() if key != ident}


def review_failing_checks(
    runtime: object, state: MutableMapping, journal: object, *,
    validator: Callable[[], object | None], initial_sources: object = None,
) -> tuple[str, ...]:
    """Review every newly failing generated check once. Returns the withdrawn obligations."""
    if not enabled():
        return ()
    try:
        rows = _candidates(runtime, state)
        reviewer = validator() if rows else None
        if reviewer is None:
            return ()
        # One request per check: a lost answer keeps the check and is not asked for again.
        sources = state["witness_execution"]["sources"]
        state[STATE_KEY] = sorted({*state.get(STATE_KEY, ()), *(sources[row[0]]["sha256"] for row in rows)})
        from kernel_check_validator import Failure

        original = original_source(initial_sources)
        withdrawn = []
        # One at a time, in a stable order: a resumed run replays its model calls in the order they were made.
        for ident, code, observation in rows:
            try:
                verdict = reviewer.review(ident, code, attempt="first_failure",
                                          failure=Failure(observation, original))
            except Exception as error:  # noqa: BLE001 - a failed review keeps the check
                _LOGGER.warning("failing check review failed; check kept",
                                extra={"error_type": type(error).__name__})
                continue
            if verdict.retire is True:
                _withdraw(state, ident)
                withdrawn.append(ident)
    except Exception as error:  # noqa: BLE001 - an optional review cannot interrupt the run
        _LOGGER.warning("failing check review unavailable", extra={"error_type": type(error).__name__})
        return ()
    emit = getattr(journal, "emit", None)
    if callable(emit):
        emit(EVENT, reviewed=[row[0] for row in rows], withdrawn=withdrawn, dispatch=False)
    return tuple(withdrawn)


__all__ = ["EVENT", "enabled", "original_source", "review_failing_checks"]
