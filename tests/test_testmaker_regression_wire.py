"""A released TESTMAKER check can regress on a later solver edit."""
from __future__ import annotations

import gzip
import hashlib
import io
import json

import enginecheck
import pytest
from kernel_decomp_atoms import atom_witness_path
from test_done_deferral import _child_tree
from test_jit_wire_delivery_e2e import _profile, _step
from test_witness_decoupled_loop import _events

from stateframe import scripted_endpoint

PRODUCT = "counter.py"
PUBLIC_TEST = "tests/test_counter.py"
GENERATED_TEST = "test_o1_positive"
ISSUE = ("Revise the counter.\n\n"
         "1. `counter.py` must increment positive integers, returning 3 for input 2.\n")
PUBLIC_SOURCE = "from counter import increment\n\ndef test_zero():\n    assert increment(0) == 0\n"
GENERATED_SOURCE = f"from counter import increment\n\ndef {GENERATED_TEST}():\n    assert increment(2) == 3\n"
STARTER = "return value or 1"
PUBLIC_FIX = "return value"
FIRST_REPAIR = "return value + (1 if value > 0 else 0)"
REGRESSION = "return value + (2 if value > 0 else 0)"
FINAL_REPAIR = "return 1 + value if value > 0 else value"

# Wait only for the initial asynchronous authoring batch in the copied engine.
# The real worker still publishes its reports to the real solver boundary.
WAIT_FOR_AUTHOR = """
_start_testmaker_worker = Worker.start


def _start_and_wait_for_fixture_author(self, *args, **kwargs):
    _start_testmaker_worker(self, *args, **kwargs)
    self.thread.join(timeout=60)
    assert not self.thread.is_alive(), "fixture TESTMAKER author did not finish"


Worker.start = _start_and_wait_for_fixture_author
"""


def _serve_testmaker_replies(monkeypatch):
    """Supply the schema replies beside the unmodified solver tool script."""
    replies = [
        ("obligations", {"obligations": [{"behavior": "Increment positive integers",
                                         "entry": "increment", "inputs": "2", "expected": "3"}]}),
        ("test", {"filename": "test_tm_positive.py", "code": GENERATED_SOURCE}),
        ("test", {"filename": "test_tm_public.py", "code": PUBLIC_SOURCE.replace("test_zero", "test_o1_zero")}),
        ("consistency", {"contradicts": []}),
    ]
    scripts = []
    schemas = []
    make_handler = scripted_endpoint.make_handler

    def handler_for(script):
        scripts.append(script)
        base = make_handler(script)

        class Handler(base):
            def do_POST(self):  # noqa: N802
                if self.path.rstrip("/") != "/v1/chat/completions":
                    return super().do_POST()
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                body = json.loads(gzip.decompress(raw) if self.headers.get("Content-Encoding") == "gzip" else raw)
                schema = (body.get("response_format") or {}).get("json_schema", {}).get("name")
                if body.get("tools") or not schema:
                    self.rfile = io.BytesIO(raw)
                    return super().do_POST()
                index = len(schemas)
                schemas.append(schema)
                if index >= len(replies) or schema != replies[index][0]:
                    return self._send(409, {"error": {"message": "unexpected authoring request"}})
                return self._send(200, {
                    "id": f"chatcmpl-author-{index}", "object": "chat.completion", "model": script.model,
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": json.dumps(replies[index][1])}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                })

        return Handler

    monkeypatch.setattr(scripted_endpoint, "make_handler", handler_for)
    return scripts, schemas


def _scenario(tmp_path, *, testmaker, deferral):
    profile = _profile(tmp_path)
    document = json.loads(profile.read_text())
    document["switches"].update({
        "STATEFRAME_AUTO_VERIFY": "off",
        "STATEFRAME_DECOMP_ATOMS": "on",
        "STATEFRAME_DESIGN_CALL": "off",
        "STATEFRAME_DONE_DEFERRAL": deferral,
        "STATEFRAME_DONE_IS_SUBMIT": "on",
        "STATEFRAME_FIRST_GREEN_DISCLOSURE": "off",
        "STATEFRAME_GET_SURE": "off",
        "STATEFRAME_GREEN_LOCK": "off",
        "STATEFRAME_GREEN_LOCK_REPAIR": "off",
        "STATEFRAME_GREEN_THEN_EXHAUST": "off",
        "STATEFRAME_HOST_AUTOPILOT": "off",
        "STATEFRAME_JIT_CLAUSES": "off",
        "STATEFRAME_JIT_CLEARING_LINES": "off",
        "STATEFRAME_SPEC_WITNESSES": "off",
        "STATEFRAME_TESTMAKER": testmaker,
        "STATEFRAME_TESTMAKER_FILTER": "lenient",
        "STATEFRAME_TESTMAKER_GROUNDING": "on",
        "STATEFRAME_VISIBLE_NO_BREAK": "on",
        "STATEFRAME_VISIBLE_REFRESH": "off",
        "STATEFRAME_WITNESS_DECOUPLED": "off",
        "STATEFRAME_WITNESS_EXECUTION": "off",
    })
    profile.write_text(json.dumps(document))

    def edit(old, new):
        return _step("str_replace", path=PRODUCT, old_str=old, new_str=new)

    check = _step("run_tests", target=PUBLIC_TEST)
    read = _step("read", path=PRODUCT)
    steps = [read, edit(STARTER, PUBLIC_FIX), check, read, edit(PUBLIC_FIX, FIRST_REPAIR),
             edit(FIRST_REPAIR, REGRESSION), check, _step("done", summary="The public check passed.")]
    if testmaker == deferral == "on":
        # A premature submission must reach the wire assertions below on the base.
        steps.extend({**step, "required": False} for step in (
            edit(REGRESSION, FINAL_REPAIR), check, _step("done", summary="Repaired increment and verified it."),
        ))
    return enginecheck.Scenario(
        files={PRODUCT: f"def increment(value):\n    {STARTER}\n".encode(), PUBLIC_TEST: PUBLIC_SOURCE.encode()},
        task=ISSUE, steps=steps, max_turns=15,
        cli_args=("--profile", str(profile), "--no-run-environment", "--target", PRODUCT, "--check", PUBLIC_TEST),
    )


def _next_solver_wire(trace, script, after):
    # Join the very next transport attempt to bytes captured at the provider.
    request = next(row for row in _events(trace, "request_submitted") if row["sequence"] > after["sequence"])
    raw, = (raw for raw in script.request_bytes
            if "sha256:" + hashlib.sha256(raw).hexdigest() == request["payload_hash"])
    body = json.loads(raw)
    tools = {tool["function"]["name"] for tool in body["tools"]}
    assert "str_replace" in tools and len(tools) > 1
    assert body.get("tool_choice") in (None, "auto", "required")
    return request, body


def _assert_delivered(trace, script, verdict, failure):
    request, body = _next_solver_wire(trace, script, verdict)
    assert failure in verdict["observation"]
    node_marker = f"node={verdict['node_id']}\n"
    assert any(
        "[generated check, failing" in message["content"] and node_marker in message["content"]
        and failure in message["content"].split(node_marker, 1)[1].split("\n", 1)[0]
        for message in body["messages"] if message["role"] == "user" and isinstance(message.get("content"), str)
    ), (
        f"next solver request did not carry {verdict['node_id']} with {failure}"
    )
    delivered, = [row for row in _events(trace, "witness_red_delivered")
                  if row["receipt_id"] == verdict["receipt_id"]]
    assert delivered["wire_request_id"] == request["request_id"]
    assert delivered["node_id"] == verdict["node_id"]
    assert delivered["obligation_id"] == verdict["obligation_id"]
    return delivered


def _assert_model_submission(trace):
    submitted, = _events(trace, "done_submit_requested")
    stored, = _events(trace, "done_submission_stored")
    assert stored["source"] == "model" and stored["stored"]
    assert submitted["sequence"] < stored["sequence"]
    assert json.loads((trace.run_dir / "engine-result.json").read_text())["result"]["result"] == "SUBMITTED"
    return submitted


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("testmaker", "deferral"), [
    pytest.param("on", "on", id="deferral-on"),
    pytest.param("on", "off", id="deferral-off"),
    pytest.param("off", "on", id="testmaker-off"),
])
def test_released_testmaker_regression_reaches_solver_and_done(tmp_path, monkeypatch, testmaker, deferral):
    if testmaker == "on":
        _child_tree(monkeypatch, enginecheck.ROOT, tmp_path / "fixture", module="kernel_testmaker_worker",
                    extra=WAIT_FOR_AUTHOR)
    scripts, schemas = _serve_testmaker_replies(monkeypatch)
    scenario = _scenario(tmp_path, testmaker=testmaker, deferral=deferral)
    trace = enginecheck.run(scenario, tmp_path / "regression")
    assert trace.exit_code == 0, trace.output
    script, = scripts
    deferred = _events(trace, "done_deferred")
    if testmaker == "off":
        assert not schemas and not deferred
        assert not any(row["kind"].startswith("testmaker_") for row in trace.events)
        assert not _events(trace, "witness_red_delivered")
        assert all(b"[generated check, failing" not in raw for raw in script.request_bytes)
        _assert_model_submission(trace)
        return

    assert schemas == ["obligations", "test", "test", "consistency"]
    admitted, = _events(trace, "testmaker_clause_admitted")
    assert admitted["clause"] == admitted["n"] == 1
    atom, = admitted["atom_ids"]
    executions = [row for row in _events(trace, "witness_executed") if row["obligation_id"] == atom]
    red, passed, regressed = executions[:3]
    assert [row["outcome"] for row in (red, passed, regressed)] == ["product_red", "pass", "product_red"]
    node, = {row["node_id"] for row in executions}
    digest, = {row["source_digest"] for row in executions}
    assert node == f"{atom_witness_path(atom)}::{GENERATED_TEST}"
    frozen, = trace.run_dir.rglob(f"witness_frozen/{digest}.py")
    source = frozen.read_bytes()
    assert hashlib.sha256(source).hexdigest() == digest
    assert b"assert increment(2) == 3" in source
    assert len({row["revision"] for row in executions}) == len(executions)
    assert len({row["receipt_id"] for row in executions}) == len(executions)

    first_delivery = _assert_delivered(trace, script, red, "assert 2 == 3")
    release = next(row for row in _events(trace, "testmaker_clause_released") if row["clause"] == 1)
    assert release["reason"] == "green"
    assert first_delivery["sequence"] < passed["sequence"] < release["sequence"] < regressed["sequence"]
    regression, = [row for row in _events(trace, "witness_regressed") if row["node_id"] == node]
    assert regression["prev_receipt"] == passed["receipt_id"]
    assert regression["new_receipt"] == regressed["receipt_id"]
    delivery = _assert_delivered(trace, script, regressed, "assert 4 == 3")
    if deferral == "off":
        assert not deferred
        assert len(executions) == 3
        submitted = _assert_model_submission(trace)
        assert regressed["sequence"] < submitted["sequence"]
        return

    refusal, = deferred
    assert refusal["reds"] == [regressed["receipt_id"]] and refusal["clauses"] == []
    _, _, _, recovered = executions
    assert recovered["outcome"] == "pass"
    assert delivery["sequence"] < refusal["sequence"] < recovered["sequence"]
    repair, = [row for row in _events(trace, "witness_repair_verified") if row["red_receipt"] == regressed["receipt_id"]]
    assert repair["pass_receipt"] == recovered["receipt_id"]
    assert repair["visible_passed"] is True
    submitted = _assert_model_submission(trace)
    assert repair["sequence"] < submitted["sequence"]
