from __future__ import annotations

from tests.otel.test_phases import _project, write_phase_run
from tests.otel.test_sources import _event


def test_malformed_provider_boundary_closes_submission_without_step(private_root):
    root = write_phase_run(private_root / "run", [
        _event(1, "request_submitted", request_id="request", step=0),
        _event(2, "provider_malformed_response", request_id="request",
               transport_attempt_id="journal-opaque:1", step=None,
               error_type="ProviderMalformedResponseError", detail="invalid_json",
               response_bytes=12, response_digest="sha256:" + "a" * 64,
               outcome="provider_error", failure_origin="provider", dispatch=True),
    ])

    _, (wait,) = _project(root)

    assert (wait.name, wait.start_ns, wait.end_ns, wait.error) == (
        "stateframe.phase.request_wait",
        _event(1)["timestamp_ns"],
        _event(2)["timestamp_ns"],
        True,
    )
