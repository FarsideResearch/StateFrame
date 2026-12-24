"""With done-is-submit on (the shipped setting), done comes from the model: the host never submits."""
import kernel_green_then_exhaust as green
import pytest
from types import SimpleNamespace


@pytest.mark.parametrize("done_is_submit", ["on", "off"])
@pytest.mark.parametrize("boundary", green.BOUNDARIES)
def test_host_does_not_submit_at_a_boundary_even_when_everything_looks_ready(boundary, done_is_submit, monkeypatch):
    # Every other gate says yes, so only the design rule stands between the host and a submission.
    monkeypatch.setattr(green, "_readiness", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(green, "_host_submittable", lambda _decision: True)
    monkeypatch.setattr(green, "_continuation_ready", lambda _runtime: True)
    monkeypatch.setattr(green, "_decision_payload", lambda _decision: {})
    submissions = []

    def completion_decision(**fields):
        submissions.append(fields["reason_codes"])
        return SimpleNamespace(accepted=True)

    events = []
    runtime = SimpleNamespace(
        stateframe_done_is_submit_mode=done_is_submit, completion_decision=completion_decision,
        journal=SimpleNamespace(emit=lambda kind, **fields: events.append(kind)))

    decision = green.submit_if_ready(runtime, boundary=boundary)
    if done_is_submit == "off":
        # Control: with the rule off, the same boundary does submit, so nothing else held it back.
        assert decision.accepted and len(submissions) == 1 and runtime.completion_accepted
        assert "green_then_exhaust_submission" in events
        return
    assert decision is None and submissions == []
    assert events == ["green_then_exhaust_host_submit_suppressed"]
    assert not getattr(runtime, "completion_accepted", False)
