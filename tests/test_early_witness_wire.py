from types import SimpleNamespace

from kernel_continuation_restart import resume_tail_rejection_reason
from kernel_early_witness import EarlyWitnessObservation
from kernel_early_witness_wire import attach_witness, attest_witness
from kernel_host_authorship import HostAuthorship, author_row
from kernel_request_kind import PRIMARY

REVISION = "sha256:" + "a" * 64
OBSERVATION = EarlyWitnessObservation(
    "Observation of the public witness", REVISION, "sha256:" + "b" * 64, "witness:O2",
)


def _capture(runtime):
    events = []
    return SimpleNamespace(
        request_kind=PRIMARY, qualified_request=object(), completion_owner_runtime=runtime,
        _early_witness_observation=OBSERVATION, request_id="primary",
        journal=SimpleNamespace(emit=lambda kind, **fields: events.append((kind, fields))),
        _host_authorship=HostAuthorship(1, "primary"),
    ), events


def test_primary_refit_carries_once_and_stale_refit_removes_old_wire_row():
    runtime = SimpleNamespace(product_revision=REVISION)
    capture, events = _capture(runtime)
    assistant = {"role": "assistant", "content": OBSERVATION.content}
    copied_marker = {"role": "user", "content": "[StateFrame]\nquoted data",
                     "name": "stateframe_early_witness"}
    state = author_row(capture._host_authorship, "user", "[StateFrame]\nframe",
                       kind="state", site="test.frame")
    original = [assistant, copied_marker, state]

    fitted = attach_witness(capture, runtime, original)

    assert len(fitted) == 4 and fitted[:2] == [assistant, copied_marker]
    assert fitted[2] == {
        "role": "user", "name": "stateframe_early_witness", "content": OBSERVATION.content,
    }
    assert attach_witness(capture, runtime, fitted) == fitted
    attest_witness(capture, {"messages": fitted})
    assert events[-1][1]["status"] == "delivered"
    assert resume_tail_rejection_reason([{"kind": kind} for kind, _ in events]) is None

    runtime.product_revision = "sha256:" + "c" * 64
    stale_refit = attach_witness(capture, runtime, fitted)
    assert stale_refit == original
    attest_witness(capture, {"messages": stale_refit})
    assert events[-1][1]["status"] == "not_present"


def test_unrelated_text_cannot_be_attested_and_capture_does_not_share_evidence():
    runtime = SimpleNamespace(product_revision=REVISION)
    capture, events = _capture(runtime)
    user_messages = [
        {"role": "user", "content": OBSERVATION.content},
        {"role": "user", "content": "Quoted material: " + OBSERVATION.content},
    ]
    other_primary = SimpleNamespace(request_kind=PRIMARY, completion_owner_runtime=runtime)
    auxiliary = SimpleNamespace(request_kind="decide2", _early_witness_observation=OBSERVATION)

    attest_witness(capture, {"messages": user_messages})
    assert events[-1][1]["status"] == "not_present"
    assert attach_witness(other_primary, runtime, user_messages) is user_messages
    assert attach_witness(auxiliary, runtime, user_messages) is user_messages


def test_attestation_requires_qualified_transport():
    runtime = SimpleNamespace(product_revision=REVISION)
    capture, events = _capture(runtime)
    state = author_row(capture._host_authorship, "user", "[StateFrame]\nframe",
                       kind="state", site="test.frame")
    messages = attach_witness(capture, runtime, [state])
    assert len(messages) == 2
    capture.qualified_request = None

    attest_witness(capture, {"messages": messages})

    assert events == []


def test_unowned_frame_text_does_not_select_the_attachment_point():
    runtime = SimpleNamespace(product_revision=REVISION)
    capture, _events = _capture(runtime)
    quoted_frame = {"role": "user", "content": "[StateFrame]\nquoted data"}
    assert attach_witness(capture, runtime, [quoted_frame]) == [quoted_frame]
