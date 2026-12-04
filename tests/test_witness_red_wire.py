"""Witness verdicts must survive the same fit and serialization as the solver prompt."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest
from _journal import measurement_events
from engine_run import run_monitored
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
from tools.pinned_tree import pinned_tree

from stateframe.scripted_endpoint import Script, make_handler

BASE = "972b9f9cf511054c2e91d48cf70110e9f13b26d1"
FAKE = Path(__file__).parent / "fixtures/witness_execution_fake.py"
RED_SENTENCE = "This check fails on the current tree: "
OBSERVATIONS = ('Expected "saved", got "pending" for café.', "The batch included a cancelled item.")

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"),
                                reason="engine sandboxing is exercised on Linux")


def _verdict(index, outcome):
    return (f"obligation-{index}", f"tests/test_store.py::test_witness_{index}",
            "revision-a91", outcome, OBSERVATIONS[index], f"receipt-{index}")


def _drive(tmp_path, repo, source, outcomes, *, mode="on", shed=False, allocator="off"):
    package_root = tmp_path / "engine"
    engine = package_root / "stateframe" / "engine"
    shutil.copytree(source / "src" / "stateframe", package_root / "stateframe",
                    ignore=shutil.ignore_patterns("__pycache__"))
    verdicts = tuple(_verdict(index, outcome) for index, outcome in enumerate(outcomes))
    if verdicts:
        # The child imports its engine by bare module name. Register the fake
        # there at runtime, without placing a producer module in the package.
        with (engine / "kernel_final_wire_allocation.py").open("a") as stream:
            stream.write(f"""

def _install_test_witness_producer():
    import os
    import sys
    from types import ModuleType
    name = "kernel_witness_execution"
    module = ModuleType(name)
    sys.modules[name] = module
    exec({FAKE.read_text()!r}, vars(module))
    assert os.environ.get("STATEFRAME_WITNESS_EXECUTION", "on") == {mode!r}
    return module

_test_witness_producer = _install_test_witness_producer()
_real_build_qualified_request = build_qualified_request

def build_qualified_request(capture, runtime, body, **options):
    if capture.step == 1 and not hasattr(runtime, "_test_witness_verdicts"):
        runtime._test_witness_verdicts = tuple(
            _test_witness_producer.WitnessVerdict(*row) for row in {verdicts!r})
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

    profile = _profile(tmp_path)
    document = json.loads(profile.read_text())
    document["switches"].update({
        "STATEFRAME_DESIGN_CALL": "off",
        "STATEFRAME_FIRST_GREEN_DISCLOSURE": "off",
        "STATEFRAME_JIT_CLAUSES": "off",
        "STATEFRAME_JIT_CLEARING_LINES": "off",
        "STATEFRAME_WORKING_SET_ALLOCATOR": allocator,
    })
    if mode == "off":
        # The producer's CLI registration lives in the other unit. The custom
        # profile passes the switch through this unit's normal child bootstrap.
        document["switches"]["STATEFRAME_WITNESS_EXECUTION"] = mode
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
        obligation, node, revision, _, observation, receipt = _verdict(index, "product_red")
        sentence = RED_SENTENCE + observation
        assert _wire_text(sentence) in wire
        carrier, = [row for row in messages if sentence in str(row.get("content"))]
        assert carrier["role"] == "user"
        assert carrier is messages[-1]
        assert all(field in str(carrier["content"]) for field in (obligation, node, revision))
        event, = [item for item in delivered if item["receipt_id"] == receipt]
        assert event["obligation_id"] == obligation
        assert event["node_id"] == node
        block = f"[generated check, failing] obligation={obligation} node={node} revision={revision}\n{sentence}"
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
    base_dir, off_dir = tmp_path / "base", tmp_path / "off"
    base_dir.mkdir()
    off_dir.mkdir()
    base, _ = _drive(base_dir, repo, pinned_tree(BASE, tmp_path_factory), ())
    off, events = _drive(off_dir, repo, ROOT, ("product_red",), mode="off")
    assert off == base
    assert not _events(events, "witness_red_delivered")
    assert not _events(events, "witness_red_shed")
    assert not _events(events, "test_witness_marked")
