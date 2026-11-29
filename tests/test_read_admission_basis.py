"""A read batch prices the same optional closure and tool surface that can reach the wire."""
from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace

import pytest

from kernel_source_delivery import deliver_source
from kernel_working_set_live import read_admission_floor, read_admission_slot
from kernel_working_set_proof import verify_certificate
from test_working_set_render import snapshot, source


def wide_closure():
    text = "context\n" * 2000
    revision = "sha256:" + hashlib.sha256(text.encode()).hexdigest()
    slot = source("wide", text, state="CLOSURE", revision=revision)
    header = "[Current source: a.py]\n"
    return replace(slot, page=header + text, payload_start=len(header),
                   recovery_arguments=b'{"path":"a.py","start_line":1,"end_line":2000}')


def batch_basis(monkeypatch, frozen):
    from kernel_read_admission import _state

    monkeypatch.setattr("kernel_working_set_live.read_admission_snapshot", lambda *a, **k: frozen)
    state = _state(SimpleNamespace(), None)
    return state.snapshot, state.floor_bytes


def test_oversized_uncaptured_closure_allows_a_full_native_read(monkeypatch):
    wide = wide_closure()
    raw = b"some source\nnext bytes\n"
    args = {"path": "requested.py", "cursor": f"read1:{hashlib.sha256(raw).hexdigest()}:2:1:2"}
    page = deliver_source(raw, "requested.py", 0, args=args)
    new = read_admission_slot(page, path="requested.py", arguments=args, ordinal=2)
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "Review the requested page."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": name, "type": "function", "function": {"name": name, "arguments": "{}"}}
            for name in ("read", "checks")]},
        {"role": "tool", "tool_call_id": "read", "content": "reserved read"},
        {"role": "tool", "tool_call_id": "checks", "content": "reserved check reply"},
    ]
    frozen = snapshot(wide, cap=4000, body={"messages": messages, "model": "local"})
    assert len(read_admission_floor(frozen).wire) > frozen.byte_cap
    basis, floor_bytes = batch_basis(monkeypatch, frozen)
    assert floor_bytes < basis.byte_cap
    priced = read_admission_floor(basis, ((new, "read"),), require_feasible=True)
    assert priced is not None and verify_certificate(priced.wire, priced.certificate)
    assert dict(priced.certificate.assignment) == {wide.key: "DEFERRED", new.key: "FULL"}
    rows = json.loads(priced.wire)["messages"]
    assert {row["tool_call_id"]: row["content"] for row in rows if row["role"] == "tool"} == {
        "read": new.page, "checks": "reserved check reply"}
    route = json.loads(next(w for w in priced.certificate.witnesses if w.slot_id == wide.key
                            ).recovery_arguments)
    assert route["cursor"].endswith(":1:0:2000")
    recovered = deliver_source(wide.payload.encode(), wide.identity.path, 0, args=route)
    assert recovered.content == wide.payload[:len(recovered.content)] and recovered.metadata["next_cursor"]
    assert any("Retrieve current bytes with:" in row.get("content", "")
               for row in rows if isinstance(row.get("content"), str))


@pytest.mark.parametrize("constraint", ["edit", "pin", "captured", "required-source", "missing-route"])
def test_ordinary_read_reserve_keeps_existing_source_authority(monkeypatch, constraint):
    wide = wide_closure()
    options = {}
    if constraint == "edit":
        options["protected_paths"] = ("a.py",)
    elif constraint == "pin":
        wide = replace(wide, recovery_pin=True)
    elif constraint == "captured":
        wide = replace(wide, state="DUE", capture_ids=("old",))
    elif constraint == "required-source":
        wide = replace(wide, kind="task_source")
    else:
        options["recovery_schema"] = b'{"type":"object","additionalProperties":false}'
    frozen = snapshot(wide, cap=4000, **options)
    basis, floor_bytes = batch_basis(monkeypatch, frozen)
    assert floor_bytes > basis.byte_cap
    assert dict(read_admission_floor(basis).certificate.assignment) == {"wide": "FULL"}


def test_only_over_capacity_batches_compact_callable_tool_prose(monkeypatch):
    schema = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
    tool = {"type": "function", "function": {
        "name": "read", "parameters": schema, "description": "Optional inventory prose. " * 350}}
    frozen = snapshot(body={"messages": [{"role": "user", "content": "Review the next page."}],
                            "tools": [tool]}, cap=4000)
    roomy = replace(frozen, byte_cap=40_000)
    assert batch_basis(monkeypatch, roomy)[0] is roomy
    basis, floor_bytes = batch_basis(monkeypatch, frozen)
    assert floor_bytes < basis.byte_cap
    offered, = json.loads(basis.fixed_body)["tools"]
    assert offered["function"]["name"] == "read"
    assert offered["function"]["parameters"] == schema


@pytest.mark.parametrize("scenario", ["pending", "accepted", "none", "line-cursor", "column-cursor", "route-only"])
def test_compact_menu_preserves_a_fitting_batch_prefix(tmp_path, monkeypatch, scenario):
    from kernel_completion_owner import _registry_schemas
    from kernel_native_tools import NativeToolBatch
    from kernel_read_admission import admit
    from kernel_source_delivery import normalize_read_request
    from kernel_working_set_state import WorkingSetState

    schema = dict(_registry_schemas())["read"]
    paths = {"pending": ["wide.py", "short.py"], "accepted": ["short.py", "wide.py"]}.get(
        scenario, ["wide.py"])
    raw = b"# source row abcdefghijklmnopqrstuvwxyz\n" * 300
    if scenario == "column-cursor":
        raw = b"x" * 777 + b"\n" + raw
    if scenario == "route-only":
        # No whole line fits. The degraded route remains available.
        raw = b"0123456789" * 1_200
        monkeypatch.setenv("STATEFRAME_BYTE_WALL_DEGRADE", "off")
    arguments = {path: {"path": path, "max_chars": 64_000, "max_lines": 1000} for path in paths}
    if scenario in {"line-cursor", "column-cursor", "route-only"}:
        first = deliver_source(raw, "wide.py", 0, args={"max_lines": 1,
                               "max_chars": 64_000 if scenario == "line-cursor" else 512})
        arguments["wide.py"]["cursor"] = first.metadata["next_cursor"]
    calls = [{"id": path, "type": "function", "function": {
        "name": "read", "arguments": json.dumps(arguments[path])}} for path in paths]
    messages = [{"role": "user", "content": "Task: review the requested source."},
                {"role": "assistant", "tool_calls": calls},
                *({"role": "tool", "tool_call_id": path, "content": "reserved reply"} for path in paths)]
    frozen = snapshot(cap=5_000, body={"messages": messages, "tools": [
        {"type": "function", "function": {"name": "read", "parameters": schema}}]},
        recovery_schema=json.dumps(schema).encode())
    monkeypatch.setattr("kernel_working_set_live.read_admission_snapshot", lambda *a, **k: frozen)
    state = WorkingSetState()
    state.accepted_exposure_id = "submitted"
    state.compact_tool_prose = True
    batch = NativeToolBatch()
    batch.origin = "submitted"
    runtime = SimpleNamespace(owner=SimpleNamespace(root=tmp_path), working_set_state=state,
                              native_batch=batch)
    (tmp_path / "wide.py").write_bytes(raw)
    (tmp_path / "short.py").write_bytes(b"x = 1\n")
    for index, path in enumerate(paths):
        data = (tmp_path / path).read_bytes()
        batch.inflight, batch.pending = calls[index], calls[index + 1:]
        runtime._read_attempt_scope = SimpleNamespace(call_id=path)
        request = normalize_read_request(arguments[path])
        full = deliver_source(data, path, 0, args=request)
        delivered = admit(runtime, raw=data, display=path, start=0, request=request,
                          source=full, visible_messages=messages)
        assert delivered.result_class == "OK"
        offset = full.metadata["byte_start"]
        if path == "short.py" or scenario in {"none", "route-only"}:
            assert delivered.content.encode() == data[offset:]
            if scenario == "route-only":
                assert offset > 0 and len(delivered.content.encode()) > frozen.byte_cap
        else:
            prefix = delivered.content.encode()
            assert 0 < len(prefix) < len(data) - offset
            assert delivered.metadata["byte_start"] == offset and data.startswith(prefix, offset)
            if scenario in {"line-cursor", "column-cursor"}:
                assert offset > 0 and delivered.metadata["revision"] == first.metadata["revision"]
            following = deliver_source(data, path, 0, args={"path": path,
                                       "cursor": delivered.metadata["next_cursor"]})
            assert following.result_class == "OK" and following.metadata["byte_start"] == offset + len(prefix)
            assert following.metadata["revision"] == delivered.metadata["revision"]
            assert data.startswith(following.content.encode(), offset + len(prefix))


@pytest.mark.parametrize("condition", ["exact", "no-exact-count", "token-pressure", "wrong-body",
                                        "wrong-request", "transport", "custom-cap"])
def test_above_proxy_basis_requires_sealed_limits_and_its_own_exact_count(monkeypatch, condition):
    from kernel_request_measurement import RequestMeasurement
    from kernel_request_seal import RequestSealError
    from kernel_working_set_live import read_admission_basis
    from kernel_working_set_prepare import Measurement

    monkeypatch.setattr("kernel_request_budget.HARD_MAX_REQUEST_BYTES", 4000)
    monkeypatch.setattr("kernel_request_budget.ENDPOINT_MAX_REQUEST_BYTES",
                        70_000 if condition == "custom-cap" else 4000)
    frozen = snapshot(cap=4000, body={"messages": [{"role": "user", "content": "next" * 1200}]})
    previous = {"model": "local", "messages": [{"role": "user", "content": "previous" * 700}]}
    wire = json.dumps(previous).encode()
    digest = hashlib.sha256(wire).hexdigest()
    measurement = RequestMeasurement.bind(previous, wire=wire, tokenizer_identity="meter-a",
        request_id="prior", logical_request_id="prior", tokens=1400, method="tokenize",
        template_overhead_tokens=0, max_prompt_tokens=2000, max_request_bytes=8000)
    record = SimpleNamespace(wire=wire, body_digest=digest, request_id="prior", measurement=measurement)
    certificate = SimpleNamespace(body_sha256=digest, snapshot=replace(frozen, guaranteed_floor=True, byte_cap=9000))
    capture = SimpleNamespace(qualified_request=record, _working_set_certificate=certificate)
    if condition == "wrong-body":
        certificate.body_sha256 = "0" * 64
    elif condition == "wrong-request":
        record.request_id = "another"
    elif condition == "transport":
        capture._transport_byte_ceiling = 4100
    runtime = SimpleNamespace(_active_capture=capture)
    quoted = []

    def live_meter(_runtime, *, exact_above, tokenizer_identity):
        assert _runtime is runtime and exact_above == 0 and tokenizer_identity == "meter-a"
        def measure(wire):
            quoted.append(wire)
            if condition == "no-exact-count":
                raise RequestSealError("exact tokenizer is unavailable")
            return Measurement(2100 if condition == "token-pressure" else 1500, 0,
                               "tokenize", tokenizer_identity)
        return measure

    monkeypatch.setattr("kernel_working_set_live.read_admission_measure", live_meter)
    basis, cost = read_admission_basis(frozen, runtime=runtime)
    if condition == "exact":
        assert basis.byte_cap == 8000 and basis.prompt_limit == 2000
        assert basis.tokenizer_identity == "meter-a" and 4000 < cost < 8000
        assert len(quoted) == 1 and b"nextnext" in quoted[0] and b"previousprevious" not in quoted[0]
    else:
        assert basis.byte_cap == 4000 and cost > basis.byte_cap


@pytest.mark.parametrize("constraint", [
    "generated-proxy", "unsealed-first-batch", "native-siblings", "caller-ceiling", "unavailable-tokenizer"])
def test_second_read_reprices_accepted_native_sibling_before_expanding(monkeypatch, constraint):
    from kernel_read_admission import _state, admit
    from kernel_request_measurement import RequestMeasurement
    from kernel_request_seal import RequestSealError
    from kernel_source_delivery import normalize_read_request
    from kernel_working_set_prepare import Measurement

    cap = 4000
    monkeypatch.setattr("kernel_request_budget.HARD_MAX_REQUEST_BYTES", cap)
    monkeypatch.setattr("kernel_request_budget.ENDPOINT_MAX_REQUEST_BYTES", cap)
    monkeypatch.setattr("kernel_request_budget._lean_request_limits",
                        lambda body, stage, *, exact_tokenizer=False, **options:
                        (16_000 if exact_tokenizer else cap, 4000))
    messages = [{"role": "user", "content": "Read both sources."}]
    calls = ("first.py", "second.py")
    for path in calls:
        messages.extend((
            {"role": "assistant", "content": None, "tool_calls": [{"id": path, "type": "function",
              "function": {"name": "read", "arguments": json.dumps({"path": path})}}]},
            {"role": "tool", "tool_call_id": path, "content": " " * 192}))
    frozen = snapshot(cap=cap, body={"messages": messages})
    monkeypatch.setattr("kernel_working_set_live.read_admission_snapshot", lambda *a, **k: frozen)
    body = {"messages": [{"role": "user", "content": "read both"}]}
    wire = json.dumps(body).encode()
    previous = RequestMeasurement.bind(body, wire=wire, tokenizer_identity="stable", request_id="prior",
        logical_request_id="prior", tokens=10, method="tokenize", template_overhead_tokens=0,
        max_prompt_tokens=4000, max_request_bytes=cap)
    record = SimpleNamespace(wire=wire, body_digest=hashlib.sha256(wire).hexdigest(),
                             request_id="prior", measurement=previous)
    certificate = SimpleNamespace(snapshot=frozen, body_sha256=record.body_digest)
    capture = SimpleNamespace(qualified_request=record, _working_set_certificate=certificate)
    if constraint == "caller-ceiling":
        capture._caller_byte_ceiling = cap
    if constraint == "unsealed-first-batch":
        capture = None
        meter = SimpleNamespace(tokenizer_identity=lambda _: "stable")
        monkeypatch.setattr("kernel_request_budget._request_token_meter", lambda *_: meter)
    runtime = SimpleNamespace(_active_capture=capture)

    def live_meter(_runtime, *, exact_above=None, tokenizer_identity=None):
        def measure(value):
            if exact_above is not None and len(value) > exact_above:
                assert tokenizer_identity == "stable"
                if constraint == "unavailable-tokenizer":
                    raise RequestSealError("exact count unavailable")
            return Measurement(len(value) // 4, 0, "tokenize", "stable")
        return measure

    monkeypatch.setattr("kernel_working_set_live.read_admission_measure", live_meter)
    if constraint == "native-siblings":
        from kernel_native_tools import NativeToolBatch

        runtime.native_batch = NativeToolBatch()
        runtime.native_batch.origin = "provider"
    replies = []
    for index, path in enumerate(calls):
        if constraint == "native-siblings":
            runtime.native_batch.inflight = {"id": path}
            runtime.native_batch.pending = [{"id": other, "function": {"name": "read"}}
                                            for other in calls[index + 1:]]
        text = (path + " " + "x" * 80 + "\n") * 60
        raw = text.encode()
        request = normalize_read_request({"path": path, "max_lines": 60})
        page = deliver_source(raw, path, 0, args=request)
        runtime._read_attempt_scope = SimpleNamespace(call_id=path)
        replies.append(admit(runtime, raw=raw, display=path, start=0, request=request,
                             source=page, visible_messages=None))
    state = _state(runtime, None)
    assert replies[0].result_class == "OK" and replies[0].content
    if constraint in {"generated-proxy", "unsealed-first-batch", "native-siblings"}:
        assert replies[1].result_class == "OK" and replies[1].content
        assert len(state.pages) == 2
        if constraint == "native-siblings":
            assert all(len(reply.content.splitlines()) == 60 for reply in replies)
        final = read_admission_floor(state.snapshot, state.pages, require_feasible=True, measure=state.measure)
        assert final is not None and cap < len(final.wire) <= 16_000
        assert verify_certificate(final.wire, final.certificate)
        carriers = {row["tool_call_id"]: row["content"] for row in json.loads(final.wire)["messages"]
                    if row["role"] == "tool"}
        assert carriers == {path: reply.text for path, reply in zip(calls, replies, strict=True)}
    else:
        assert replies[1].result_class == "REFUSED_ADMISSION"
        assert len(state.pages) == 1 and state.pages[0][0].payload == replies[0].content


@pytest.mark.parametrize("case", ["two-pending", "last-read", "identity-changed", "meter-unavailable"])
def test_batch_share_reserves_only_verified_remaining_bytes_and_tokens(monkeypatch, case):
    from kernel_read_admission import _shared_read_quote
    from kernel_request_seal import RequestSealError
    from kernel_working_set_prepare import Measurement

    earlier = b"already admitted native source\n"
    args = {"path": "prior.py"}
    page = deliver_source(earlier, args["path"], 0, args=args)
    slot = read_admission_slot(page, path=args["path"], arguments=args, ordinal=1)
    frozen = replace(snapshot(cap=24_000), prompt_limit=2_700, tokenizer_identity="same")
    state = SimpleNamespace(snapshot=frozen, pages=[(slot, "prior")])
    base = read_admission_floor(frozen, state.pages)
    assert earlier.rstrip() in base.wire
    measured_wires = []

    def meter(_runtime, *, exact_above, tokenizer_identity):
        assert exact_above == 0 and tokenizer_identity == "same"

        def measure(wire):
            measured_wires.append(wire)
            if case == "meter-unavailable":
                raise RequestSealError("tokenizer unavailable")
            return Measurement(1_000, 0, "tokenize", "changed" if case == "identity-changed" else "same")
        return measure

    monkeypatch.setattr("kernel_read_admission.request_byte_cap", lambda: 4_000)
    monkeypatch.setattr("kernel_working_set_live.read_admission_measure", meter)
    quote = _shared_read_quote(None, state, 0 if case == "last-read" else 2)
    if case == "last-read":
        assert quote is frozen and not measured_wires
    elif case in {"identity-changed", "meter-unavailable"}:
        assert quote.byte_cap == 4_000 and quote.prompt_limit == frozen.prompt_limit
    else:
        assert measured_wires == [base.wire]
        assert quote.byte_cap == len(base.wire) + (frozen.byte_cap - len(base.wire)) // 3
        assert quote.prompt_limit == 1_000 + (frozen.prompt_limit - 1_000) // 3
    assert state.snapshot is frozen and state.pages == [(slot, "prior")]
