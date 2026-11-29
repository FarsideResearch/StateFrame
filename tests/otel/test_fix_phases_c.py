from __future__ import annotations

from stateframe.otel.phases import FRAME_BUILD
from tests.otel.test_phases import _project, write_phase_run
from tests.otel.test_sources import _event


def test_frame_build_includes_draft_assembly_before_request_prepared(private_root):
    start = 1_730_000_000_000_000_000
    rows = [
        _event(1, "rich_state_committed", timestamp_ns=start, state={},
               state_hash="sha256:44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"),
        _event(2, "snapshot_committed", timestamp_ns=start + 50, snapshot_id="snapshot"),
        _event(3, "request_prepared", timestamp_ns=start + 500,
               request_id="request", snapshot_id="snapshot",
               body_artifact="prewire_draft", dispatch=False),
        _event(4, "request_final_wire_prepared", timestamp_ns=start + 700,
               request_id="request", step=0,
               body_artifact="final_wire_pre_dispatch", provider_request=True,
               transport_attempt=1, dispatch=False),
    ]

    _, (span,) = _project(write_phase_run(private_root / "run", rows))

    assert (span.name, span.start_ns, span.end_ns) == (FRAME_BUILD, start, start + 700)
