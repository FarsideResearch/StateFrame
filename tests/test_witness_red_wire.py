"""Witness verdicts must survive the same fit and serialization as the solver prompt."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from _journal import measurement_events
from engine_run import run_monitored
from fixtures import witness_execution_fake
from test_jit_wire_delivery_e2e import (
    EDIT,
    FIX,
    ROOT,
    TASK,
    _profile,
    _repo,
    _step,
    scripted_http_server,
)
from tools.compare_no_mcp_requests import write_launcher
from tools.greenfact_reference import rewrite_reference_wires
from tools.pinned_tree import pinned_tree

from stateframe.scripted_endpoint import Script, make_handler

# Release integration with execution off (02c6b32b), the obligations-off menu (6560b9f1),
# live-dispatch-only tools (899f84bc) and stable context-scope text (fc1bc76f).
BASE = "899f84bcc4256069c75afd07897f80a7c738ff62"
FAKE = Path(__file__).parent / "fixtures/witness_execution_fake.py"
RED_SENTENCE = "This check fails on the current tree: "
OBSERVATIONS = ('Expected "saved", got "pending" for café.', "The batch included a cancelled item.")

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"),
                                reason="engine sandboxing is exercised on Linux")


def _verdict(index, outcome):
    return (f"obligation-{index}", f"tests/test_store.py::test_witness_{index}",
            "revision-a91", outcome, OBSERVATIONS[index], f"receipt-{index}")


def test_fake_separates_pending_verdicts_from_proactive_delivery():
    scheduled = witness_execution_fake.WitnessVerdict(*_verdict(0, "product_red"))
    held = witness_execution_fake.WitnessVerdict(*_verdict(1, "product_red"), scheduled=False)
    runtime = SimpleNamespace(_test_witness_verdicts=(held, scheduled))

    assert witness_execution_fake.pending_product_reds(runtime) == (held, scheduled)
    assert witness_execution_fake.pending_product_reds(runtime, scheduled=True) == (scheduled,)
    assert witness_execution_fake.proactive_product_reds(runtime) == (scheduled,)


def _drive(tmp_path, repo, source, outcomes, *, mode="on", shed=False, allocator="off",
           profile_source=None, front_door=True):
    package_root = tmp_path / "engine"
    engine = package_root / "stateframe" / "engine"
    shutil.copytree(source / "src" / "stateframe", package_root / "stateframe",
                    ignore=shutil.ignore_patterns("__pycache__"))
    verdicts = tuple(_verdict(index, outcome) for index, outcome in enumerate(outcomes))
    if verdicts:
        # f69a20cc added a freshness gate. Stub it for the synthetic verdicts
        # and keep the producer module for every unrelated engine call.
        with (engine / "kernel_final_wire_allocation.py").open("a") as stream:
            stream.write(f"""

def _install_test_witness_producer():
    import sys
    from types import ModuleType
    import kernel_witness_execution as producer

    fake = ModuleType("test_witness_execution_producer")
    sys.modules[fake.__name__] = fake
    exec({FAKE.read_text()!r}, vars(fake))
    assert producer.mode() == {(mode or 'off')!r}
    producer.reds_are_current = lambda runtime: True
    producer.pending_product_reds = fake.pending_product_reds
    producer.mark_delivered = fake.mark_delivered
    return fake

_test_witness_producer = _install_test_witness_producer()
_real_build_qualified_request = build_qualified_request

def build_qualified_request(capture, runtime, body, **options):
    if capture.step == 1 and not hasattr(runtime, "_test_witness_verdicts"):
        runtime._test_witness_verdicts = tuple(
            _test_witness_producer.WitnessVerdict(*row) for row in {verdicts!r})
        capture.journal.emit("test_witness_seeded",
                             receipts=[row.receipt_id for row in runtime._test_witness_verdicts],
                             dispatch=False)
    return _real_build_qualified_request(capture, runtime, body, **options)
""")
    if shed:
        with (engine / "kernel_frame_allocation_capture.py").open("a") as stream:
            stream.write(f"""

_real_finalize_frame_candidate = finalize_frame_candidate

def finalize_frame_candidate(runtime, capture, body, **options):
    if capture.step == 1:
        import json
        before = len(json.dumps(body).encode())
        fixture_ceiling = before - 1
        for row in body["messages"]:
            content = row.get("content")
            if isinstance(content, str) and {RED_SENTENCE!r} in content:
                # Preserve the identifiers and sentence prefix so only a
                # whole-block wire check can detect the missing observation.
                fit = content.replace({OBSERVATIONS[0]!r}, "…")
                if fit != content:
                    row["content"] = fit
                    after = len(json.dumps(body).encode())
                    assert after <= fixture_ceiling < before
                    capture.journal.emit("test_witness_fit_trimmed", before=before,
                                         after=after, ceiling=fixture_ceiling, dispatch=False)
    return _real_finalize_frame_candidate(runtime, capture, body, **options)
""")

    profile = _profile(tmp_path, source=profile_source or source)
    document = json.loads(profile.read_text())
    document["switches"].update({
        "STATEFRAME_DESIGN_CALL": "off",
        "STATEFRAME_FIRST_GREEN_DISCLOSURE": "off",
        "STATEFRAME_JIT_CLAUSES": "off",
        "STATEFRAME_JIT_CLEARING_LINES": "off",
        "STATEFRAME_WORKING_SET_ALLOCATOR": allocator,
    })
    # 02c6b32b shipped execution off, and 9cfb6e0c enabled the decoupled rail.
    document["switches"].update({
        "STATEFRAME_WITNESS_DECOUPLED": "off",
        "STATEFRAME_DECOMP_ATOMS": "off",
        "STATEFRAME_DONE_DEFERRAL": "off",
    })
    execution = "STATEFRAME_WITNESS_EXECUTION"
    if mode == "on":
        document["switches"][execution] = "on"
    elif mode == "off":
        document["switches"].pop(execution, None)
    elif profile_source is not None:
        # Match the older profile except for the setting whose shipped default we exercise.
        shipped = json.loads((source / "src/stateframe/profiles/r2hc3.json").read_text())["switches"]
        document["switches"].pop(execution, None)
        if execution in shipped:
            document["switches"][execution] = shipped[execution]
    if not front_door:
        document["switches"]["STATEFRAME_DETREASON_FRONT_DOOR"] = "off"
    if source == ROOT:
        # This fixture replaces the witness producer and exercises its wire contract.
        document["switches"]["STATEFRAME_VISIBLE_NO_BREAK"] = "off"
    if source == ROOT:
        # A pinned older profile may still list switches removed from this engine.
        for removed in ("FAILURE_CARDS", "GUIDANCE_MODELS", "HYPOTHESIS_GUIDANCE",
                        "NAVIGATION", "SURFACE_COVERAGE"):
            document["switches"].pop(f"STATEFRAME_GAPS_{removed}", None)
    profile.write_text(json.dumps(document))
    launcher = tmp_path / "fixed-seed-run.py"
    write_launcher(launcher)
    script = Script({"model": "scripted", "tokenize": {"mode": "ok"}, "steps": [
        _step("str_replace", **EDIT), _step("str_replace", **FIX), _step("done", summary="Done."),
    ]})
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("STATEFRAME_", "REACT_"))}
    environment.update(PYTHONPATH=str(package_root), PYTHONDONTWRITEBYTECODE="1",
                       PYTHONHASHSEED="0", STATEFRAME_HOME=str(tmp_path / "state-home"))
    environment["STATEFRAME_REQUIRED_TEST_LEDGER"] = "off"
    if mode == "off":
        environment[execution] = "off"
    run = tmp_path / "run"
    with scripted_http_server(make_handler(script)) as server:
        result = run_monitored(
            [sys.executable, str(launcher), "run", "--repo", str(repo), "--task", TASK,
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", "10",
             "--profile", str(profile), "--quiet"],
            env=environment, expected_seconds=240, run_dir=run, step="Witness red final-wire run",
        )
    assert result.returncode == 0, result.stdout + result.stderr
    script.assert_consumed()
    return script.request_bytes, measurement_events(run)


def _events(events, kind):
    return [event for event in events if event["kind"] == kind]


def _wire_text(text):
    return json.dumps(text)[1:-1].encode()


def _assert_delivery(wire, events, step, expected):
    submitted, = [event for event in _events(events, "request_submitted") if event["step"] == step]
    request_id = submitted["request_id"]
    delivered = [event for event in _events(events, "witness_red_delivered")
                 if event["wire_request_id"] == request_id]
    assert {event["receipt_id"] for event in delivered} == {f"receipt-{index}" for index in expected}
    assert len(delivered) == len(expected)
    messages = json.loads(wire)["messages"]
    for index in expected:
        obligation, node, _, _, observation, receipt = _verdict(index, "product_red")
        sentence = RED_SENTENCE + observation
        assert _wire_text(sentence) in wire
        carrier, = [row for row in messages if sentence in str(row.get("content"))]
        assert carrier["role"] == "user"
        assert carrier is messages[-1]
        # 87f35267 omitted the witness revision. Public check receipts sharing
        # this carrier can still include their own revisions (c10dfb44).
        block = f"[generated check, failing] obligation={obligation} node={node}\n{sentence}"
        assert block in carrier["content"]
        event, = [item for item in delivered if item["receipt_id"] == receipt]
        assert event["obligation_id"] == obligation
        assert event["node_id"] == node
        encoded = _wire_text(block)
        assert encoded in wire
        assert event["bytes"] == len(encoded)
    return request_id


@pytest.mark.parametrize(("outcomes", "allocator"), [
    (("product_red",), "off"),
    (("product_red", "product_red"), "on"),
    (("pass", "product_red"), "on"),
    (("setup_error",), "on"),
])
def test_next_solver_wire_carries_only_product_reds(tmp_path, outcomes, allocator):
    bodies, events = _drive(tmp_path, _repo(tmp_path), ROOT, outcomes, allocator=allocator)
    expected = [index for index, outcome in enumerate(outcomes) if outcome == "product_red"]
    assert RED_SENTENCE.encode() not in bodies[0]
    for index, outcome in enumerate(outcomes):
        if outcome == "product_red":
            assert _wire_text(RED_SENTENCE + OBSERVATIONS[index]) in bodies[1]
        else:
            assert all(_wire_text(OBSERVATIONS[index]) not in wire for wire in bodies)
    request_id = _assert_delivery(bodies[1], events, 1, expected)
    marks = _events(events, "test_witness_marked")
    assert [mark["wire_request_id"] for mark in marks] == [request_id] * bool(expected)
    assert [receipt for event in marks for receipt in event["receipts"]] == [
        f"receipt-{index}" for index in expected
    ]
    assert all(RED_SENTENCE.encode() not in wire for wire in bodies[2:])


def test_partial_red_sheds_and_retries_on_next_wire(tmp_path):
    bodies, events = _drive(tmp_path, _repo(tmp_path), ROOT, ("product_red", "product_red"), shed=True)
    shed, = _events(events, "witness_red_shed")
    fit, = _events(events, "test_witness_fit_trimmed")
    assert fit["after"] <= fit["ceiling"] < fit["before"]
    assert shed["level"] == "ERROR"
    assert shed["receipt_id"] == "receipt-0"
    assert shed["obligation_id"] == "obligation-0"
    assert shed["node_id"] == "tests/test_store.py::test_witness_0"
    assert shed["bytes"] > 0
    assert shed["wire_bytes"] == len(bodies[1])
    assert _wire_text(RED_SENTENCE + OBSERVATIONS[0]) not in bodies[1]
    assert shed["wire_request_id"] == _assert_delivery(bodies[1], events, 1, [1])
    retry_id = _assert_delivery(bodies[2], events, 2, [0])
    assert [(mark["wire_request_id"], mark["receipts"]) for mark in _events(events, "test_witness_marked")] == [
        (shed["wire_request_id"], ["receipt-1"]), (retry_id, ["receipt-0"]),
    ]


def test_witness_execution_off_preserves_base_wire(tmp_path, tmp_path_factory):
    repo = _repo(tmp_path)
    reference = pinned_tree(BASE, tmp_path_factory)
    # Match the profiles with the independent front-door notice disabled.
    # 62fb5c54 changed its wording; the historical green claim still has its exact guard.
    base, _ = _drive(tmp_path / "base", repo, reference, (), mode=None, front_door=False)
    default, default_events = _drive(tmp_path / "default", repo, ROOT, ("product_red",),
                                     mode=None, profile_source=reference, front_door=False)
    off, off_events = _drive(tmp_path / "off", repo, ROOT, ("product_red",), mode="off",
                             profile_source=reference, front_door=False)
    assert off == default
    assert off == rewrite_reference_wires(base, off)
    for events in (default_events, off_events):
        seeded, = _events(events, "test_witness_seeded")
        assert seeded["receipts"] == ["receipt-0"]
        assert not _events(events, "witness_red_delivered")
        assert not _events(events, "witness_red_shed")
        assert not _events(events, "test_witness_marked")
