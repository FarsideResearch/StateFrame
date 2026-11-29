from __future__ import annotations

import json
import lzma

import pytest

from stateframe.otel.config import Settings, resolve
from stateframe.otel.identity import from_seed
from stateframe.otel.projection import Projector
from stateframe.otel.sources import Reader
from stateframe.otel.types import AttrKey, Coverage
from tests.otel.test_sources import KEY, SEED, _event, _journal, _write_json, _write_run


def write_phase_run(root, rows, *, archived=False):
    _write_json(root / "spec.json", {
        "schema": "stateframe-run/1", "profile": "restricted",
        "created": "2024-10-27T03:33:19+00:00", "run_identity_seed": SEED,
        "repo": str(root.parent / "fixture-repo"),
    }, root=root)
    _write_json(root / "summary.json", {"runtime_outcome": "completed"}, root=root)
    if archived:
        journal = root / "worker/measurement-runs/one/events.jsonl.xz"
        journal.parent.mkdir(mode=0o700, parents=True)
        data = b"".join(json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n"
                        for row in rows)
        journal.write_bytes(lzma.compress(data))
        journal.chmod(0o600)
    else:
        _journal(root, rows)
    return root


def _project(root, *, enabled=True):
    run, trace = from_seed(KEY, bytes.fromhex(SEED))
    reader = Reader(root, KEY, phase_spans=enabled)
    try:
        rows, coverage = reader.poll()
    finally:
        reader.close()
    assert coverage == Coverage(True, ())
    projector = Projector(KEY, run, trace)
    spans = [span for row in rows for result in projector.consume(row) for span in result.spans]
    for space in dict.fromkeys(row.space for row in rows):
        spans.extend(span for result in projector.seal(space, coverage) for span in result.spans)
    return spans, projector.finish_phases()


def test_recorded_phases_use_exact_journal_times_and_existing_context(private_root, phase_journal):
    loose = write_phase_run(private_root / "loose", phase_journal)
    archive = write_phase_run(private_root / "archive", phase_journal, archived=True)
    ordinary, phases = _project(loose)
    assert _project(archive) == (ordinary, phases)
    assert _project(loose, enabled=False) == (ordinary, [])
    attempt = next(span for span in ordinary if span.name == "stateframe.attempt.context")
    assert {(span.trace_id, span.parent_id) for span in phases} == {(attempt.trace_id, attempt.span_id)}
    times = {row["sequence"]: row["timestamp_ns"] for row in phase_journal}
    assert [(span.name, span.start_ns, span.end_ns) for span in phases] == [
        ("stateframe.phase.frame_build", times[58], times[151]),
        ("stateframe.phase.request_wait", times[152], times[158]),
        ("stateframe.phase.tool_execution", times[172], times[193]),
        ("stateframe.phase.review_check", times[557], times[563]),
    ]
    wait = phases[1]
    response = next(row for row in phase_journal if row["kind"] == "response_received")
    assert wait.end_ns - wait.start_ns != response["elapsed_ns"]


def test_missing_or_incompatible_boundaries_are_omitted_and_counted(private_root, phase_journal):
    rows = [row for row in phase_journal if row["sequence"] not in {120, 158}]
    dispatch = next(row for row in rows if row["sequence"] == 172)
    dispatch["clock_id"] = "dispatch-clock"
    next(row for row in rows if row["sequence"] == 193)["clock_id"] = "closure-clock"
    next(row for row in rows if row["sequence"] == 563).pop("timestamp_ns")
    ordinary, phases = _project(write_phase_run(private_root / "run", rows, archived=True))
    attempt = next(span for span in ordinary if span.name == "stateframe.attempt.context")
    count, = phases
    assert count.name == "stateframe.phase.coverage"
    assert count.parent_id == attempt.span_id
    attrs = {attr.key: attr.value for attr in count.attrs}
    assert attrs[AttrKey.PHASE_MISSING_COUNT] == 4
    assert attrs[AttrKey.COMPLETE] is False


def test_provider_wait_uses_transport_reference_and_ignores_replay(private_root):
    root = write_phase_run(private_root / "run", [
        _event(1, request_id="same", step=1),
        _event(2, request_id="same", step=1),
        _event(3, "transport_error", request_id="same", step=1, transport_attempt_id="journal-opaque:1"),
        _event(4, "response_received", request_id="same", step=1, transport_attempt_id="journal-opaque:2"),
        _event(5, "response_received", request_id="same", step=1, transport_attempt_id="journal-opaque:2", replayed=True),
    ])
    _, phases = _project(root)
    assert [span.name for span in phases] == ["stateframe.phase.request_wait"] * 2
    assert [span.end_ns - span.start_ns for span in phases] == [2, 2]
    assert [span.error for span in phases] == [True, False]


def test_http_500_and_malformed_diagnostic_close_one_wait_span(private_root):
    root = write_phase_run(private_root / "run", [
        _event(1, "request_submitted", request_id="same", step=0),
        _event(2, "transport_error", request_id="same", step=0,
               transport_attempt_id="journal-opaque:1", http_status=500,
               error_type="HTTPError", failure_origin="harness"),
        _event(3, "provider_malformed_response", request_id="same", step=0,
               transport_attempt_id="journal-opaque:1",
               error_type="ProviderMalformedResponseError",
               detail="tool_call_parse_failure", failure_origin="provider"),
    ])
    _, (wait,) = _project(root)
    assert (wait.name, wait.start_ns, wait.end_ns, wait.error) == (
        "stateframe.phase.request_wait",
        _event(1)["timestamp_ns"],
        _event(3)["timestamp_ns"],
        True,
    )


def test_repeated_same_wait_error_remains_ambiguous_and_counted(private_root):
    root = write_phase_run(private_root / "run", [
        _event(1, "request_submitted", request_id="same", step=0),
        _event(2, "transport_error", request_id="same", step=0,
               transport_attempt_id="journal-opaque:1", http_status=500),
        _event(3, "transport_error", request_id="same", step=0,
               transport_attempt_id="journal-opaque:1", http_status=500),
    ])
    _, (coverage,) = _project(root)
    assert coverage.name == "stateframe.phase.coverage"
    assert {attr.key: attr.value for attr in coverage.attrs}[AttrKey.PHASE_MISSING_COUNT] == 1


def test_replayed_send_suppresses_wait_even_when_the_next_wire_is_identical(private_root):
    digest = "a" * 64
    root = write_phase_run(private_root / "run", [
        _event(1, request_id="replayed", step=1, request_body_digest="sha256:" + digest),
        _event(2, "response_received", request_id="replayed", step=1,
               transport_attempt_id="journal-opaque:1"),
        _event(3, request_id="fresh", step=2, request_body_digest="sha256:" + digest),
        _event(4, "response_received", request_id="fresh", step=2,
               transport_attempt_id="journal-opaque:3"),
    ])
    sends = root / "sends.jsonl"
    sends.write_text("".join(json.dumps(row) + "\n" for row in (
        {"send": 1, "request_sha256": digest, "replayed": True},
        {"send": 2, "request_sha256": digest},
    )), encoding="utf-8")
    sends.chmod(0o600)
    _, phases = _project(root)
    assert [(span.name, span.start_ns, span.end_ns) for span in phases] == [
        ("stateframe.phase.request_wait", _event(3)["timestamp_ns"], _event(4)["timestamp_ns"]),
    ]


def test_malformed_provider_response_closes_its_submission(private_root):
    from kernel_measurement import (AuditJournal, ProviderMalformedResponseError, RequestCapture)

    root = private_root / "run"
    _write_run(root)
    # Exercise the producer's event shape, including its exact transport reference.
    journal = AuditJournal(root / "worker/measurement-runs", "fixture", {})
    capture = RequestCapture(journal, 0, "fixture")
    submission = journal.emit("request_submitted", request_id=capture.request_id, step=0)
    with pytest.raises(ProviderMalformedResponseError):
        capture._raise_malformed_provider_response(
            b"invalid JSON", "invalid_json", transport_attempt_id=submission["event_id"],
        )
    rejected, = (row for row in map(json.loads, journal.path.read_text(encoding="utf-8").splitlines())
                 if row["kind"] == "provider_malformed_response")
    # The reader requires the same private directory and file modes as the CLI.
    for path in (root / "worker", journal.path.parent.parent, journal.path.parent):
        path.chmod(0o700)
    journal.path.chmod(0o600)
    _, phases = _project(root)
    assert [(span.name, span.start_ns, span.end_ns, span.error) for span in phases] == [
        ("stateframe.phase.request_wait", submission["timestamp_ns"], rejected["timestamp_ns"], True),
    ]


@pytest.mark.parametrize("snapshot", ["matching", "different", "absent", "duplicate", "late"])
def test_frame_build_requires_the_bound_snapshot_before_the_draft(private_root, snapshot):
    rows = [
        _event(1, "rich_state_committed", state={},
               state_hash="sha256:44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"),
        _event(4, "request_prepared", request_id="request", snapshot_id="matching",
               body_artifact="prewire_draft", dispatch=False),
        _event(6, "request_final_wire_prepared", request_id="request", step=0,
               body_artifact="final_wire_pre_dispatch", provider_request=True,
               transport_attempt=1, dispatch=False),
    ]
    if snapshot in {"matching", "different", "duplicate"}:
        rows.append(_event(2, "snapshot_committed",
                           snapshot_id="different" if snapshot == "different" else "matching"))
    if snapshot == "duplicate":
        rows.append(_event(3, "snapshot_committed", snapshot_id="matching"))
    if snapshot == "late":
        rows.append(_event(5, "snapshot_committed", snapshot_id="matching"))
    rows.sort(key=lambda row: row["sequence"])
    _, (span,) = _project(write_phase_run(private_root / "run", rows))
    if snapshot == "matching":
        assert (span.name, span.start_ns, span.end_ns) == (
            "stateframe.phase.frame_build", _event(1)["timestamp_ns"], _event(6)["timestamp_ns"],
        )
    else:
        assert span.name == "stateframe.phase.coverage"
        assert {attr.key: attr.value for attr in span.attrs}[AttrKey.PHASE_MISSING_COUNT] == 1


def test_frame_build_without_a_prebuild_boundary_is_omitted_and_counted(private_root):
    rows = [
        _event(1, "snapshot_committed", snapshot_id="matching"),
        _event(3, "request_prepared", request_id="request", snapshot_id="matching",
               body_artifact="prewire_draft", dispatch=False),
        _event(5, "request_final_wire_prepared", request_id="request", step=0,
               body_artifact="final_wire_pre_dispatch", provider_request=True,
               transport_attempt=1, dispatch=False),
    ]
    _, (coverage,) = _project(write_phase_run(private_root / "run", rows))
    assert coverage.name == "stateframe.phase.coverage"
    assert {attr.key: attr.value for attr in coverage.attrs}[AttrKey.PHASE_MISSING_COUNT] == 1


def test_review_uses_terminal_assessment_of_the_same_episode(private_root):
    root = write_phase_run(private_root / "run", [
        _event(1, "clause_review_episode_started", episode_id="episode"),
        _event(2, "clause_review_assessed", episode_id="episode", disposition="REPAIR_REQUIRED"),
        _event(3, "clause_review_assessed", episode_id="episode", disposition="REVIEW_COMPLETE"),
    ])
    _, (review,) = _project(root)
    assert review.name == "stateframe.phase.review_check"
    assert review.end_ns - review.start_ns == 2


def test_checks_without_their_own_dispatch_are_counted_once_per_execution(private_root):
    root = write_phase_run(private_root / "run", [
        _event(1, "step_dispatch_binding", request_id="edit-request", accepted=True,
               step=1, tool="str_replace", continuation_effect_id="edit-effect"),
        _event(2, "test_subprocess_completed", request_id="edit-request",
               continuation_dispatch_ref="journal-opaque:1", continuation_effect_id="edit-effect",
               canonical_check_execution_ids=["check-execution:one"], exit_code=0),
        _event(3, "test_subprocess_completed", request_id="edit-request",
               continuation_dispatch_ref="journal-opaque:1", continuation_effect_id="edit-effect",
               canonical_check_execution_ids=["check-execution:one"], exit_code=0),
        _event(4, "test_subprocess_completed", request_id="edit-request",
               continuation_dispatch_ref="journal-opaque:1", continuation_effect_id="edit-effect",
               canonical_check_execution_ids=["check-execution:two"], exit_code=0),
        _event(5, "action_outcome_closed", record={
            "tool": "str_replace", "step": 1,
            "continuation_dispatch_ref": "journal-opaque:1", "continuation_effect_id": "edit-effect",
        }),
    ])
    _, (tool, coverage) = _project(root)
    assert tool.name == "stateframe.phase.tool_execution"
    assert tool.end_ns - tool.start_ns == 4
    assert {attr.key: attr.value for attr in coverage.attrs}[AttrKey.PHASE_MISSING_COUNT] == 2


def test_plain_wait_requires_adjacent_recorded_boundaries(private_root):
    root = private_root / "run"
    _write_run(root)
    journal = root / "worker/plain/events.jsonl"
    journal.parent.mkdir(mode=0o700, parents=True)
    rows = [
        _event(1, request=1),
        _event(2, "transport_error"),
        _event(4, request=1),
        _event(5, "response", request=1),
        _event(9, request=2),
        _event(11, "response", request=2),
    ]
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    journal.chmod(0o600)
    _, (failed, retried, coverage) = _project(root)
    assert failed.name == retried.name == "stateframe.phase.request_wait"
    assert failed.error and not retried.error
    assert failed.end_ns - failed.start_ns == retried.end_ns - retried.start_ns == 1
    assert {attr.key: attr.value for attr in coverage.attrs}[AttrKey.PHASE_MISSING_COUNT] == 2


def test_plain_run_tests_receipts_count_missing_check_starts(private_root):
    from kernel_plain_contracts import EditAuthority, PlainJournal
    from kernel_plain_hooks import HookSettings, PlainHooks
    from kernel_plain_host import CheckOutcome, PlainHost
    from kernel_plain_loop import Limits, run_loop

    root = private_root / "run"
    _write_run(root)
    (root / "worker").mkdir(mode=0o700)
    journal = PlainJournal(root / "worker/plain")
    journal.directory.chmod(0o700)
    workspace = private_root / "workspace"
    workspace.mkdir()
    (workspace / "test_fixture.py").write_text("def test_fixture():\n    assert True\n", encoding="utf-8")
    declared = ("test_fixture.py",)
    checks = []

    def check_runner(argv, *_):
        checks.append(argv)
        return CheckOutcome(exit_code=0, output="1 passed")

    host = PlainHost(EditAuthority(workspace, declared), check_runner=check_runner, journal=journal,
                     hooks=PlainHooks(HookSettings(), declared, journal, out_cap=1024))
    calls = [
        {"id": str(number), "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}
        for number, (tool, args) in enumerate((
            ("run_tests", {"args": "test_fixture.py"}),
            ("run_tests", {"args": "test_fixture.py"}),
            ("done", {}),
        ), 1)
    ]
    response = {"choices": [{"message": {"content": "", "tool_calls": calls}, "finish_reason": "tool_calls"}]}
    result = run_loop("Verify the fixture.", provider=lambda *_: response, execute=host.execute,
                      limits=Limits(model="fixture"), journal=journal)
    assert result.end == "done"
    assert len(checks) == 2
    journal.path.chmod(0o600)
    _, phases = _project(root)
    assert [span.name for span in phases] == ["stateframe.phase.request_wait", "stateframe.phase.coverage"]
    assert {attr.key: attr.value for attr in phases[-1].attrs}[AttrKey.PHASE_MISSING_COUNT] == 2


@pytest.mark.parametrize("environment,enabled,diagnostic", [
    ({}, False, ()),
    ({"OTEL_STATEFRAME_PHASE_SPANS": "false"}, False, ()),
    ({"OTEL_STATEFRAME_PHASE_SPANS": "true"}, True, ()),
    ({"OTEL_STATEFRAME_PHASE_SPANS": "invalid"}, False, ("invalid_config",)),
    ({"OTEL_STATEFRAME_PHASE_SPANS": "true", "OTEL_SDK_DISABLED": "true"}, False, ()),
    ({"OTEL_STATEFRAME_PHASE_SPANS": "true", "OTEL_TRACES_EXPORTER": "none"}, False, ()),
])
def test_phase_setting_defaults_off_and_respects_the_export_switch(environment, enabled, diagnostic):
    resolved = resolve(Settings(), environment)
    assert resolved.phase_spans is enabled
    assert resolved.diagnostics == diagnostic
