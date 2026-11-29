"""ONE accessor for "has this run's done been accepted" (earlier run).

Two authorities record acceptance on the runtime/measurement: the completion reducer sets
``completion_accepted``, the legacy disposition-v2 path sets ``v2_accepted_done``. Readers that consulted
only one of them dropped a sealed, accepted done (earlier run: reducer ACCEPTED+sealed, terminal relabelled it
"step limit without accepted done"). Every reader goes through done_accepted(); the source scan
done_acceptance_scan.py (guard probes/test_done_acceptance_single_accessor_unittest.py) fails on any raw read
elsewhere. Writers keep setting their own flag; withdrawal (repair_blocks_done) clears both.
"""
from __future__ import annotations


def visible_refusal(runtime: object) -> str:
    gate = getattr(runtime, "_visible_cases", None)
    if gate is None:
        return ""
    try:
        detail = gate.verify(runtime)
    except (OSError, ValueError) as error:
        detail = f"unverified — {gate.nodes[0]}: {error}"
    if detail:
        runtime._done_submit_pending = None
        runtime.completion_accepted = False
        runtime.v2_accepted_done = False
    return detail


def done_accepted(runtime: object) -> bool:
    """True when the immutable done seal or a legacy authority accepted this run."""
    from kernel_done_is_submit_authority import done_sealed, enabled as done_submit_enabled

    if done_sealed(runtime) is not None:
        return True
    accepted = (getattr(runtime, "completion_accepted", False)
                or getattr(runtime, "v2_accepted_done", False))
    if accepted:
        return _visible_current(runtime)
    # Under STATEFRAME_DONE_IS_SUBMIT the seal is written in finish (after pending mutations settle),
    # but the v2 terminal is decided before that, so a MODEL done read as "step limit without accepted done"
    # (earlier run DONE-env smoke: done_submit_requested model event sequence, v2_terminal event sequence, done_sealed event sequence).
    # An accepted, pending MODEL submission is an accepted done. Host-sourced pending never counts.
    try:
        if not done_submit_enabled(runtime):
            return False
    except ValueError:
        return False
    pending = getattr(runtime, "_done_submit_pending", None)
    return bool(pending is not None
                and getattr(pending, "source", None) == "model"
                and getattr(pending, "accepted", False) and _visible_current(runtime))


def _visible_current(runtime: object) -> bool:
    gate = getattr(runtime, "_visible_cases", None)
    try:
        return gate is None or gate.checked(runtime)
    except (OSError, ValueError):
        return False


__all__ = ["done_accepted", "visible_refusal"]
