"""Replay HERO provider bodies through requested-source recovery and edit dispatch."""
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from kernel_cache_layout_view import semantic_messages
from kernel_capacity_retry import RetryLimits
from kernel_completion_owner import dispatch_tool_call
from kernel_jq_finish import validated_str_replace
from kernel_read_exec import dispatch_live_read
from kernel_read_receipts import begin_read_attempt, capture_read
from kernel_request_diet import RequestTokenMeter
from kernel_request_source_window import reconcile_owner_source_delivery
from kernel_working_set_live import prepare_live
from kernel_working_set_state import observe_response, observe_submission
from kernel_working_set_stop import WorkingSetSuspended
from stateframe.scripted_endpoint import Script
from test_read_receipts import runtime as receipt_runtime
from _separate_runs import separate_runs  # noqa: F401

FIXTURES = Path(__file__).with_name("fixtures") / "hero_fail_open"
BLOCKED = (
    "fx-bis2-a9-quota-def",
    "fx-bis2-a9-webhook-1024",
    "fx-bis2-v0100-quota-1024",
    "fx-bis2-v0100-quota-def",
    "fx-bis2-v0100-webhook-1024",
)
DELIVERY_LOST = (
    "c30-webhook-3",
    "fx-bis3-bw96ref-quota-def",
    "fx-bis4-bw96ref-quota-def",
    "fx-bw96r2-quota-1024",
    "fx-c27-rph-st-a6cf30d1-webhook-1024",
    "fx-ctl1-8163-perms-1024",
    "fx-ctl1-8163-webhook-1024",
)
NOTICE = "Some request context was omitted"
MIGRATION = "fx-ctl1-8162-migrate-1024"


def _request(run, send=None, *, output=1024):
    paths = sorted((FIXTURES / run / "requests").glob("*.json"))
    recorded = json.loads((paths[-1] if send is None else paths[send - 1]).read_text())
    return {"model": "scripted", "messages": semantic_messages(recorded["messages"]),
            "tools": recorded["tools"], "max_tokens": output}


@pytest.fixture
def replay(tmp_path, monkeypatch):
    switches = json.loads((FIXTURES / "profile-bw96-1024.json").read_text())["switches"]
    switches.update(STATEFRAME_VISIBLE_REFRESH="off", STATEFRAME_HONEST_SUBMIT_VISIBLE_GATE="on",
                    STATEFRAME_GREEN_PARTIAL_DONE="on", STATEFRAME_PROMPT_CACHE_UNPINNED="on")
    for name, value in switches.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("LLAMA_CPP_TOKENIZE_URL", raising=False)
    meter = RequestTokenMeter(disabled=True)
    meter.bind_request("hero", "hero")
    monkeypatch.setattr("kernel_request_budget._request_token_meter", lambda *_: meter)
    runtime = receipt_runtime(tmp_path)
    runtime.owner = SimpleNamespace(root=tmp_path)
    # The tapes contain provider windows, rather than the workspace used to
    # derive optional embedded windows. Replay only the recorded carriers.
    monkeypatch.setattr("kernel_working_set_windows.frozen_embedded_windows",
                        lambda *_: ((), {}))
    events = []
    original_emit = runtime.journal.emit

    def emit(kind, **fields):
        events.append((kind, fields))
        return original_emit(kind, **fields)

    runtime.journal.emit = emit
    plan = {"paths": [], "units": [], "source_contents": {}, "revisions": {},
            "workspace_authorization": {"scope": "hero", "generation": "hero"},
            "scope_source": "discovery", "read_only_empty_scope": True, "read_source_receipts": {}}
    runtime._request_source_closure = plan
    capture = SimpleNamespace(request_id="hero", step=1, journal=runtime.journal,
                              _request_source_closure_override=plan)
    runtime._active_capture = capture

    def prepare(body, cap=None, *, detected_context=None, recovery=None):
        capture._capacity_retry_limits = RetryLimits(cap, 65_536, None) if cap else None
        _, prepared = prepare_live(capture, runtime, body, dialect="llama.cpp", reasoning_mode="on",
                                   detected_context_tokens=detected_context, recovery=recovery)
        assert cap is None or len(prepared.wire) <= cap
        assert all(kind != "working_set_blocked" for kind, _ in events)
        return json.loads(prepared.wire)

    return prepare, runtime, capture, events


def _wire_source(capture, wire, path):
    witnesses = [w for w in capture._working_set_certificate.witnesses
                 if w.receipt_identity.path == path and w.mode == "FULL"]
    assert witnesses, f"{path} missing from the provider request"
    assert len({w.message_index for w in witnesses}) == 1
    widest = max(witnesses, key=lambda w: w.payload_end - w.payload_start)
    index, first, last = widest.message_index, widest.payload_start, widest.payload_end
    return wire["messages"][index]["content"].encode()[first:last].decode()


def _advance(runtime, capture, wire):
    observe_submission(runtime, capture, json.dumps(wire).encode())
    observe_response(runtime, capture, disposition="accepted", response_id=capture.request_id)
    capture.step += 1
    capture.request_id = f"hero-send-{capture.step}"


def _exchange(body, calls, replies):
    messages = body["messages"]
    start = next((i for i, row in enumerate(messages) if row["role"] == "assistant"), len(messages) - 1)
    end = start
    while end < len(messages) and messages[end]["role"] in {"assistant", "tool"}:
        end += 1
    return {**body, "messages": [*messages[:start],
        {"role": "assistant", "content": None, "tool_calls": calls},
        *replies, *messages[end:]]}


def _read(runtime, request, arguments, call_id):
    path = arguments["path"]
    root = runtime.owner.root
    begin_read_attempt(runtime, arguments, call_id=call_id)
    status, observation, _, _ = dispatch_live_read(
        root, root / path, path, path, 0, args=arguments, measurement=runtime,
        step=runtime._active_capture.step, bolt=SimpleNamespace(receipt=lambda *args, **kwargs: None),
        policy=None, resolved_path=path, visible_messages=semantic_messages(request["messages"]),
        page_byte_limit=1024,
    )
    assert status == "OK", observation
    return ({"id": call_id, "type": "function", "function": {
                 "name": "read", "arguments": json.dumps(arguments)}},
            {"role": "tool", "tool_call_id": call_id, "content": observation})


def _recover(replay, body, starting_request, path, *, cap=None, bounds=None, legacy=False):
    prepare, runtime, capture, events = replay
    source = "".join(f"line_{number:03} = {number}\n" for number in range(1, 173))
    workspace_file = runtime.owner.root / path
    workspace_file.parent.mkdir(parents=True, exist_ok=True)
    workspace_file.write_text(source)
    arguments = {"path": path, **(bounds or {})}
    first, last = ((bounds["start_line"], bounds["end_line"]) if bounds else (1, 172))
    requested = "".join(source.splitlines(keepends=True)[first - 1:last])
    old = source.splitlines(keepends=True)[first - 1]
    new = old.rstrip() + " + 1\n"
    script = Script({"steps": [
        {"tool": "read", "arguments": arguments},
        {"tool": "str_replace", "arguments": {"path": path, "old_str": old, "new_str": new}},
    ]})
    _advance(runtime, capture, starting_request)
    start_step = capture.step
    read = script.next_call([tool["function"]["name"] for tool in starting_request["tools"]])
    dispatched = dispatch_tool_call(starting_request["tools"], read["tool"], read["arguments"])
    call, reply = _read(runtime, starting_request, dispatched.arguments, "recovery-read")
    wire = prepare(_exchange(body, [call], [reply]), cap=cap)
    assert _wire_source(capture, wire, path) == requested
    assert sum((row.get("content") or "").count(requested) for row in wire["messages"]) == 1
    _advance(runtime, capture, wire)
    assert capture.step - start_step <= 2
    edit = script.next_call([tool["function"]["name"] for tool in wire["tools"]])
    dispatched = dispatch_tool_call(wire["tools"], edit["tool"], edit["arguments"])
    assert dispatched.name == "str_replace"
    outcome = validated_str_replace(runtime.owner.root / dispatched.arguments["path"],
                                    dispatched.arguments["old_str"], dispatched.arguments["new_str"],
                                    root=runtime.owner.root, journal=runtime.journal)
    assert " applied." in outcome
    assert workspace_file.read_text() == source.replace(old, new, 1)
    script.assert_consumed()
    audit = {kind: row for kind, row in events if kind in {"read_attempt", "read_result"}}
    assert audit["read_attempt"]["original_arguments"] == arguments
    assert audit["read_result"]["identity"]["last_line"] == last
    delivery = [row for kind, row in events if kind == "working_set_submission"][-1]
    if legacy:
        capture_id = audit["read_result"]["capture_id"]
        slot, = [s for s in capture._working_set_certificate.snapshot.sources if capture_id in s.capture_ids]
        assert slot.obligation_ids and all(delivery["modes"][oid] == "F" for oid in slot.obligation_ids)
        assert "delivered_reads" not in delivery
        return
    delivered, = delivery["delivered_reads"]
    assert delivered["range"] == {"start_line": first, "end_line": last}
    assert delivered["capture_ids"] == [audit["read_result"]["capture_id"]]


@pytest.mark.parametrize("run", BLOCKED)
def test_recorded_blocked_body_recovers_at_next_send(replay, run):
    prepare, _, _, events = replay
    terminal = json.loads((FIXTURES / run / "engine-result.json").read_text())["result"]
    assert terminal["result"] == "BLOCKED"
    body = _request(run)
    wire = prepare(body, terminal["suspension"]["cap"])
    assert wire["messages"][0] == body["messages"][0]
    # The tape ends before the failing draft. A second replay of the same
    # provider body with tighter capacity exercises the actual omission path.
    events.clear()
    wire = prepare(body, terminal["suspension"]["cap"] - 12_000)
    omissions, = [row for kind, row in events if kind == "working_set_omission"]
    assert omissions["slots"]
    assert any(NOTICE in (row.get("content") or "") for row in wire["messages"])
    # These ranges are named by the tape's deferred-source panels. The
    # recorded requests do not contain their complete workspace files.
    path = "webhook/signing.py" if "webhook" in run else "quota_core/ledger.py"
    _recover(replay, body, wire, path, cap=terminal["suspension"]["cap"] - 12_000)


@pytest.mark.parametrize("run,hero", [(run, "on") for run in DELIVERY_LOST] +
                         [(DELIVERY_LOST[0], "off")])
def test_recorded_owner_loss_recovers_at_next_send(replay, monkeypatch, run, hero):
    monkeypatch.setenv("STATEFRAME_HERO_SOURCE_EVIDENCE", hero)
    prepare, runtime, capture, events = replay
    body = _request(run)
    terminal = json.loads((FIXTURES / run / "engine-result.json").read_text())["result"]
    assert terminal["result"] == "ENGINE_ERROR"
    path = terminal["error_message"].split("request: ", 1)[1].removesuffix(")")
    previous = {"status": "COMPLETE", "proof_status": "VERIFIED",
                "paths": {path: {"status": "COMPLETE", "proof_status": "VERIFIED"}}}
    final = {"status": "PARTIAL", "proof_status": "FAILED", "paths": {}}
    reconcile_owner_source_delivery(runtime, capture, previous, final, tools=body["tools"])
    wire = prepare(body)
    assert any(NOTICE in (row.get("content") or "") for row in wire["messages"])
    omissions, = [row for kind, row in events if kind == "working_set_omission"]
    assert "FINAL_SOURCE_DELIVERY_LOST" in omissions["reasons"]
    del capture.request_source_delivery_regression
    bounds = {"start_line": 3, "end_line": 6} if "webhook" in run else None
    _recover(replay, body, wire, path, bounds=bounds, legacy=hero == "off")


def _read_then_unrelated_exchange(replay, root, after_the_read):
    """Record one page of a file that is on disk, let the file change, prepare the next request."""
    prepare, runtime, capture, _ = replay
    turn, following = _request("fx-f1w1t1-webhook-1024", 2), _request("fx-f1w1t1-webhook-1024", 3)
    reply = next(row["content"] for row in turn["messages"] if row["role"] == "tool")
    header, cursor, payload = reply.split("\n", 2)
    fields = dict(field.split("=", 1) for field in header.split()[2:])
    path = fields["path"]
    assert path == "tests/test_delivery.py"
    # The tape holds one page, not the workspace. Put that page on disk under its own revision.
    file = root / path
    file.parent.mkdir(parents=True)
    file.write_text(payload, encoding="utf-8")
    revision = "sha256:" + hashlib.sha256(payload.encode()).hexdigest()
    turn, following, reply = (json.loads(json.dumps(value).replace(fields["revision"], revision))
                              for value in (turn, following, reply))
    first, last = map(int, fields["lines"].split("/")[0].split("-"))
    metadata = {"result_class": "OK", "revision": revision,
                "effective_range": {"start_line": first, "end_line": last},
                "byte_start": 0, "byte_end": len(payload.encode()),
                "next_cursor": cursor.split("cursor=", 1)[1]}
    capture_read(runtime, path=path, metadata=metadata, payload=payload, original_page=reply,
                 source="disk", arguments={"path": path})
    sent = prepare(turn)
    observe_submission(runtime, capture, json.dumps(sent).encode())
    observe_response(runtime, capture, disposition="accepted", response_id="hero-send-2")
    capture.request_id = "hero-send-3"
    capture.step = 2
    # The next exchange can be unrelated. Remove the recorded repeated read
    # from both the exchange and the already projected source panels.
    following["messages"] = [row for row in following["messages"]
        if row["role"] not in {"assistant", "tool"} and
        not (row["role"] == "user" and row["content"].startswith("[read page] path=" + path + " "))]
    after_the_read(file)
    wire = prepare(following, cap=49_000)
    return path, payload, wire, capture._working_set_certificate


def test_recorded_read_survives_in_the_following_frame(replay, tmp_path):
    _prepare, runtime, capture, _ = replay
    path, payload, wire, certificate = _read_then_unrelated_exchange(replay, tmp_path, lambda file: None)
    witness, = [w for w in certificate.witnesses if w.receipt_identity.path == path]
    carrier = wire["messages"][witness.message_index]["content"].encode()
    # The same page and the same request size as in release 0.12.52.
    assert witness.mode == "FULL"
    assert carrier[witness.payload_start:witness.payload_end] == payload.encode()
    assert len(json.dumps(wire).encode()) == 48_920
    observe_submission(runtime, capture, json.dumps(wire).encode())


@pytest.mark.parametrize("change", ["changed", "deleted"])
def test_a_recorded_page_goes_when_its_file_changed_or_is_gone(replay, tmp_path, change):
    def apply(file):
        if change == "deleted":
            file.unlink()
        else:
            file.write_text(file.read_text(encoding="utf-8") + "# changed\n", encoding="utf-8")

    path, payload, wire, certificate = _read_then_unrelated_exchange(replay, tmp_path, apply)
    assert not [w for w in certificate.witnesses if w.receipt_identity.path == path]
    lines = [line for line in payload.splitlines() if len(line) > 40]
    text = "\n".join(str(row["content"]) for row in wire["messages"])
    assert lines and sum(line in text for line in lines) < len(lines) / 4, "the old page is still sent"


def _recorded_file(path, pages):
    payloads = []
    revision = None
    for send, first_line in pages:
        for message in _request(MIGRATION, send)["messages"]:
            header, _, rest = (message.get("content") or "").partition("\n")
            if header.startswith(f"[read page] path={path} ") and f" lines={first_line}-" in header:
                fields = dict(field.split("=", 1) for field in header.split()[2:])
                revision = fields["revision"]
                payloads.append(rest.split("\n", 1)[1][:int(fields["chars"])])
                break
        else:
            pytest.fail(f"recorded page {path}:{first_line} missing in send {send}")
    source = "".join(payloads)
    assert revision == "sha256:" + hashlib.sha256(source.encode()).hexdigest()
    return source


@pytest.mark.parametrize(("output", "detected_window"), [(1024, 61_440), (24_000, 65_536)])
def test_migration_send_19_carries_whole_store_and_types(replay, monkeypatch, output, detected_window):
    prepare, runtime, capture, events = replay
    # A deterministic tokenizer for replay. The same RequestTokenMeter counts
    # the complete prompt projection, including the tool schemas and layout.
    meter = RequestTokenMeter(tokenizer=lambda prompt: len(re.findall(r"\w+|[^\w\s]", prompt)))
    meter.bind_request(capture.request_id, capture.request_id)
    monkeypatch.setattr("kernel_request_budget._request_token_meter", lambda *_: meter)
    body = _request(MIGRATION, 19, output=output)
    sources = {
        "migration/store.py": _recorded_file("migration/store.py", [(19, 1), (8, 3), (8, 95)]),
        "migration/types.py": _recorded_file("migration/types.py", [(18, 1)]),
    }
    for path, source in sources.items():
        target = runtime.owner.root / path
        target.parent.mkdir(exist_ok=True)
        target.write_text(source)
        _read(runtime, body, {"path": path}, path)
    wire = prepare(body, detected_context=detected_window)
    for path, source in sources.items():
        assert _wire_source(capture, wire, path) == source
        assert sum((row.get("content") or "").count(source) for row in wire["messages"]) == 1
    capacity, = [row for kind, row in events if kind == "working_set_capacity"]
    assert wire["max_tokens"] == capacity["output_tokens"] == output
    assert capacity["measurement_method"] == "tokenize"
    assert capacity["window_tokens"] == capacity["detected_window_tokens"] == detected_window
    assert capacity["prompt_limit"] == detected_window - output - capacity["margin_tokens"]
    assert capacity["active_limit"] == "prompt_tokens"
    assert meter.measure(wire)[0] == capacity["prompt_tokens"] <= capacity["prompt_limit"]
    assert len(json.dumps(wire).encode()) <= capacity["byte_limit"]


def test_exact_prompt_count_can_qualify_a_wire_above_the_fallback_bytes(replay, monkeypatch):
    prepare, _, capture, events = replay
    body = _request(MIGRATION, 19, output=24_000)
    body["messages"][0]["content"] += "\n" + "x" * 40_000
    meter = RequestTokenMeter(tokenizer=lambda prompt: len(re.findall(r"\w+|[^\w\s]", prompt)))
    meter.bind_request(capture.request_id, capture.request_id)
    monkeypatch.setattr("kernel_request_budget._request_token_meter", lambda *_: meter)
    wire = prepare(body)
    capacity, = [row for kind, row in events if kind == "working_set_capacity"]
    assert len(json.dumps(wire).encode()) > 82_026
    assert capacity["prompt_tokens"] <= capacity["prompt_limit"] == 33_344
    assert capacity["active_limit"] == "prompt_tokens"


def test_repeated_reads_share_one_current_copy_and_refresh_after_edit(replay):
    prepare, runtime, capture, _ = replay
    path = "webhook/signing.py"
    body = _request("fx-ctl1-8163-webhook-1024", 4)
    target = runtime.owner.root / path
    target.parent.mkdir()
    source = "def sign(value):\n    return value\n"
    target.write_text(source)
    requests = [{"path": path}, {"path": "./" + path},
                {"path": path, "start_line": 1, "end_line": 2}]
    calls, replies = zip(*[_read(runtime, body, args, f"read-{index}")
                           for index, args in enumerate(requests)])
    wire = prepare(_exchange(body, calls, replies))
    assert _wire_source(capture, wire, path) == source
    assert sum((row.get("content") or "").count(source) for row in wire["messages"]) == 1
    _advance(runtime, capture, wire)

    # Test carryover beyond the old recent-read priority window.
    for _ in range(4):
        wire = prepare(body)
        assert _wire_source(capture, wire, path) == source
        _advance(runtime, capture, wire)

    new_source = source.replace("return value", "return value.strip()")
    outcome = validated_str_replace(target, source, new_source, root=runtime.owner.root)
    assert " applied." in outcome
    for row in body["messages"]:
        content = row.get("content") or ""
        if content.startswith("[StateFrame]\n"):
            header, _, payload = content.partition("\n")
            frame = json.loads(payload)
            frame["state"]["framefit5"]["applied_edits"] = [
                {"file": path, "turn": capture.step - 1, "result_class": "APPLIED",
                 "edit_receipt": "scripted-edit", "action_kind": "edit"}
            ]
            row["content"] = header + "\n" + json.dumps(frame)
            break
    for _ in range(2):
        wire = prepare(body)
        assert _wire_source(capture, wire, path) == new_source
        assert all(source not in (row.get("content") or "") for row in wire["messages"])
        _advance(runtime, capture, wire)


@pytest.mark.host_sandbox
def test_scripted_cli_reads_edits_and_carries_the_new_revision(tmp_path):
    from enginecheck import Scenario, run

    source = "".join(f"entry_{number:03} = {number}\n" for number in range(1, 173))
    old, new = "entry_165 = 165\n", "entry_165 = 166\n"
    clause = "Set entry_165 in sample.py to 166."
    trace = run(Scenario(
        files={"sample.py": source.encode(), "other.py": b"enabled = True\n"},
        task=clause + " Keep the other values.",
        steps=[
            {"tool": "read", "arguments": {"path": "sample.py"}},
            {"tool": "str_replace", "arguments": {
                "path": "sample.py", "old_str": old, "new_str": new}},
            {"tool": "read", "arguments": {"path": "other.py"}},
        ],
        switches={"STATEFRAME_PROMPT_CACHE_UNPINNED": "on", "STATEFRAME_VISIBLE_REFRESH": "off"},
        cli_args=("--parallel", "off"), max_turns=3,
    ), tmp_path)
    submissions = [event for event in trace.events if event["kind"] == "working_set_submission"]
    assert len(submissions) >= 3
    wires = {hashlib.sha256(raw).hexdigest(): wire for raw, wire in
             zip(trace.requests, trace.request_json, strict=True)}
    sent = [wires[event["body_sha256"]]["messages"] for event in submissions]
    assert all("the reporter directly saw or felt" not in str(messages) for messages in sent)
    assert all(sum((row.get("content") or "").count(clause)
                   for row in messages) == 1 for messages in sent[:3])
    assert sum((row.get("content") or "").count(source) for row in sent[1]) == 1
    updated = source.replace(old, new)
    assert sum((row.get("content") or "").count(updated) for row in sent[2]) == 1
    assert any(event["kind"] == "action_receipt"
               and event["receipt"].get("kind") == "edit"
               and event["receipt"].get("result_class") == "APPLIED" for event in trace.events)


def test_over_cap_required_history_is_cut_before_latest_exchange(replay):
    prepare, _, capture, events = replay
    body = _request("fx-f1w1t1-webhook-1024", 2)
    exchange = next(i for i, row in enumerate(body["messages"]) if row["role"] == "assistant")
    history = {"role": "user", "content": "old " * 30_000}
    newest = {"role": "user", "content": "Keep investigating this delivery behavior."}
    capture._framefit5_newest_user_suffix = (history, newest)
    body["messages"][exchange:exchange] = [history, newest]
    wire = prepare(body, cap=82_026)
    last_tool = next(row for row in body["messages"] if row["role"] == "tool")
    assert last_tool in wire["messages"]
    assert newest in wire["messages"] and history not in wire["messages"]
    assert any(NOTICE in (row.get("content") or "") for row in wire["messages"])
    omissions, = [row for kind, row in events if kind == "working_set_omission"]
    assert any(row["original_bytes"] > row["retained_bytes"] for row in omissions["slots"])


def test_oversize_volatile_history_keeps_current_facts_and_latest_tool(replay):
    from kernel_wire_stability import VOLATILE_TAIL_MARKER

    prepare, _, _, events = replay
    body = _request("fx-f1w1t1-webhook-1024", 2)
    previous_tail = body["messages"][-1]["content"]
    marker_end = len(VOLATILE_TAIL_MARKER)
    body["messages"][-1]["content"] = (VOLATILE_TAIL_MARKER + "\n\n" +
        ("older observation " * 10_000) + previous_tail[marker_end:])
    wire = prepare(body, cap=82_026)
    latest_tool = next(row for row in body["messages"] if row["role"] == "tool")
    assert latest_tool in wire["messages"]
    tail = wire["messages"][-1]["content"]
    assert "older observation" not in tail
    for fact in previous_tail.splitlines():
        if fact.startswith("[WIRE_TRUTH_FACT "):
            assert fact in tail
    omission, = [row for kind, row in events if kind == "working_set_omission"]
    assert any(row.get("role") == "user" and row["retained_bytes"] > 0
               for row in omission["slots"])


def test_only_oversize_system_and_tool_surface_stops_with_typed_reason(replay):
    prepare, _, _, _ = replay
    body = _request("fx-f1w1t1-webhook-1024", 2)
    body["messages"][0]["content"] *= 30
    with pytest.raises(WorkingSetSuspended) as stopped:
        prepare(body, cap=82_026)
    assert stopped.value.outcome()["reason_code"] == "SYSTEM_TOOL_SURFACE_OVER_CAP"


@pytest.mark.parametrize("output", [40_000, 48_000])
def test_migration_send_19_prioritizes_whole_product_and_visible_failure(replay, monkeypatch, output):
    from kernel_check_receipts import record_check_output
    from kernel_endpoint_size import resolve_endpoint_size
    from kernel_harness_card import HARNESS_CARD

    prepare, runtime, capture, events = replay
    size = resolve_endpoint_size({"STATEFRAME_HERO_OUTPUT_TOKENS": str(output)})
    monkeypatch.setattr("kernel_request_budget.ENDPOINT_SIZE", size)
    monkeypatch.setattr("kernel_request_budget.ENDPOINT_THINKING_BUDGET_TOKENS", size.thinking_tokens)
    monkeypatch.setattr("kernel_request_budget.ENDPOINT_SAFETY_HEADROOM_TOKENS", size.safety_tokens)
    meter = RequestTokenMeter(tokenizer=lambda prompt: len(re.findall(r"\w+|[^\w\s]", prompt)))
    meter.bind_request(capture.request_id, capture.request_id)
    monkeypatch.setattr("kernel_request_budget._request_token_meter", lambda *_: meter)
    sources = {
        "migration/__init__.py": _recorded_file("migration/__init__.py", [(9, 1)]),
        "migration/codec.py": _recorded_file("migration/codec.py", [(19, 1)]),
        "migration/repository.py": _recorded_file("migration/repository.py", [(19, 1)]),
        "migration/runner.py": _recorded_file("migration/runner.py", [(19, 1)]),
        "migration/schema.py": _recorded_file("migration/schema.py", [(2, 1)]),
        "migration/store.py": _recorded_file("migration/store.py", [(19, 1), (8, 3), (8, 95)]),
        "migration/types.py": _recorded_file("migration/types.py", [(18, 1)]),
    }
    # The tape names the visible selector but contains neither its source nor
    # a run result. Recreate a check of the recorded public interface.
    visible = "tests/visible/test_feature_shape.py"
    test_source = "def test_exports_online_migration():\n    from migration import OnlineMigration\n"
    for path, source in {**sources, visible: test_source}.items():
        target = runtime.owner.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source)
    runtime.owner.task_row = {"files": list(sources)}
    runtime.owner.f2p_ids = [visible]
    body = _request(MIGRATION, 19, output=size.output_tokens)
    new_sentence = "Make the code changes the task requires."
    old_sentence = "Repair demonstrated failures; do not edit merely to satisfy uncertainty."
    archived_card = HARNESS_CARD.replace(new_sentence, old_sentence)
    assert body["messages"][0]["content"].startswith(archived_card)
    body["messages"][0]["content"] = HARNESS_CARD + body["messages"][0]["content"][len(archived_card):]
    for path in ("migration/store.py", "migration/types.py"):
        _read(runtime, body, {"path": path}, path)
    failure = "E   ImportError: cannot import name 'OnlineMigration' from 'migration'\n"
    earlier = "An older result from the same public test.\n"
    record_check_output(runtime, selector=visible, status="FAIL", stdout=earlier,
                        revision="older-migrate", exit_code=1, producer="run_tests")
    record_check_output(runtime, selector=visible, status="FAIL", stdout=failure,
                        revision="recorded-migrate", exit_code=1, producer="run_tests")
    wire = prepare(body, detected_context=65_536)
    messages = [row.get("content") or "" for row in wire["messages"]]
    assert messages[0].startswith(HARNESS_CARD)
    assert sum(content.count(test_source) for content in messages) == 1
    source_counts = {path: sum(content.count(source) for content in messages)
                     for path, source in sources.items()}
    assert all(count <= 1 for count in source_counts.values()), source_counts
    assert all(source_counts.values()), source_counts
    assert any("[Public check output]" in content and failure in content for content in messages)
    assert all(earlier not in content for content in messages)
    capacity, = [row for kind, row in events if kind == "working_set_capacity"]
    assert meter.measure(wire)[0] == capacity["prompt_tokens"] <= capacity["prompt_limit"]
    assert capacity["prompt_limit"] == 65_536 - 36_000 - capacity["margin_tokens"]


def test_harness_card_directs_required_edits():
    from kernel_harness_card import HARNESS_CARD

    assert "do not edit merely" not in HARNESS_CARD
    assert "Make the code changes the task requires." in HARNESS_CARD


def test_hero_profile_reserves_output_in_endpoint_size():
    from kernel_endpoint_size import resolve_endpoint_size

    from stateframe import profiles, runner

    switches = profiles.load(profiles.LOCAL)
    assert switches["STATEFRAME_HERO_OUTPUT_TOKENS"] == "24000"
    context, prompt, _, sizing_env = runner.resolve_context(switches, environment={})
    size = resolve_endpoint_size(sizing_env)
    assert context == size.context_tokens == 65_536
    assert size.output_tokens == 24_000
    assert size.expected_output_tokens == 16_000
    assert size.prompt_budget == 65_536 - 16_000 - 1_024
    assert prompt == min(size.prompt_budget, 40_000)


def test_hero_output_remains_pinned_when_capacity_retry_can_fit(replay, monkeypatch):
    from kernel_capacity_retry import learned_request_limits, retry_limits

    from kernel_endpoint_size import resolve_endpoint_size

    size = resolve_endpoint_size({"STATEFRAME_HERO_OUTPUT_TOKENS": "40000"})
    monkeypatch.setattr("kernel_endpoint_size.ENDPOINT_SIZE", size)
    assert retry_limits(80_000, 20_000, 65_536, 40_000).max_output_tokens == 40_000
    assert learned_request_limits(65_536, 40_000).max_output_tokens == 40_000
    assert retry_limits(80_000, 20_000, 16_384, 40_000).max_output_tokens == 40_000


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("switches", "reservation", "prompt_limit"), [
    ({}, 24_000, 40_000),
    ({"STATEFRAME_HERO_OUTPUT_TOKENS": "40000"}, 40_000, 40_000),
    ({"STATEFRAME_PROMPT_BUDGET": "33344"}, 24_000, 33_344),
], ids=["default", "explicit-output", "explicit-prompt"])
@pytest.mark.parametrize("generic", [False, True], ids=["pytest", "generic"])
def test_hero_wire_and_run_spec_pin_output_and_run_visible_check_at_intake(
        tmp_path, switches, reservation, prompt_limit, generic):
    from enginecheck import Scenario, run

    product = b"def is_enabled():\r\n    return False\r\n"
    path = "tests/visible/test_feature_shape.py"
    source = (b"from feature import is_enabled\r\n\r\n"
              b"def test_feature_shape():\r\n    assert is_enabled(), 'initial feature failure'\r\n")
    import shlex

    cli_args = ("--parallel", "off", "--check", path)
    if generic:
        # The runner resolves this to the same private test interpreter used for pytest.
        cli_args += ("--test-cmd", shlex.join(("python", "-c", "raise AssertionError('initial feature failure')")))
    trace = run(Scenario(
        files={"feature.py": product, path: source},
        task="Implement the feature in feature.py.",
        steps=[{"tool": "read", "arguments": {"path": "feature.py"}}],
        switches=switches,
        cli_args=cli_args, max_turns=1,
    ), tmp_path)
    spec = json.loads((trace.run_dir / "spec.json").read_text())
    assert int(spec["environment"]["STATEFRAME_HERO_OUTPUT_TOKENS"]) == reservation
    first = trace.request_json[0]
    assert first["max_tokens"] == reservation
    messages = [row.get("content") or "" for row in first["messages"]]
    assert "Make the code changes the task requires." in messages[0]
    assert sum(content.count(product.decode()) for content in messages) == 1
    assert sum(content.count(source.decode()) for content in messages) == 1
    assert any("[Public check output]" in content and
               "AssertionError: initial feature failure" in content for content in messages)
    submitted = next(i for i, row in enumerate(trace.events) if row["kind"] == "working_set_submission")
    capacity = next(row for row in trace.events if row["kind"] == "working_set_capacity")
    intake_checks = [row for row in trace.events[:submitted]
                     if row["kind"] == "test_subprocess_completed"
                     and ("@check" if generic else path) in row["selectors"]]
    assert len(intake_checks) == 1
    assert capacity["prompt_tokens"] <= capacity["prompt_limit"] == prompt_limit
    assert first["reasoning_budget_tokens"] == 4096
    assert spec["environment"]["STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS"] == "16000"


def test_public_check_output_retains_verbatim_utf8_tail():
    from kernel_visible_refresh import public_check_output

    stdout = "α" * 2500
    stderr = "\nfailed in 0.17s\n"
    block = public_check_output(SimpleNamespace(), {"stdout": stdout, "stderr": stderr, "exit_code": 1})
    title, omission, retained = block.split("\n", 2)
    assert title == "[Public check output] exit=1"
    assert omission == f"[Omitted {len((stdout + stderr).encode()) - len(retained.encode())} earlier output bytes]"
    assert (stdout + stderr).endswith(retained)
    assert 4095 <= len(retained.encode()) <= 4096


def test_hero_honors_explicit_33344_prompt_budget(monkeypatch):
    from stateframe import profiles, runner

    for name in runner.CONTEXT_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STATEFRAME_PROMPT_BUDGET", "33344")
    assert runner.resolve_context(profiles.load("r2hc3"))[:2] == (65_536, 33_344)


def test_hero_parent_sizing_preserves_the_subframe_source_floor(monkeypatch):
    import kernel_request_budget as budget
    from kernel_endpoint_size import resolve_endpoint_size

    size = resolve_endpoint_size({"STATEFRAME_HERO_OUTPUT_TOKENS": "40000"})
    ceiling = int(size.prompt_budget * budget.ENDPOINT_REQUEST_BYTES_PER_TOKEN)
    monkeypatch.setattr(budget, "ENDPOINT_SIZE", size)
    monkeypatch.setattr(budget, "ENDPOINT_MAX_REQUEST_BYTES", ceiling)
    monkeypatch.setattr(budget, "HARD_MAX_REQUEST_BYTES", ceiling)
    monkeypatch.setattr(budget, "DEFAULT_MAX_REQUEST_BYTES", ceiling)
    monkeypatch.setattr("kernel_unit_policy.active", lambda: object())
    source_floor = 68_089
    byte_limit, _ = budget._lean_request_limits({"max_tokens": 24_000}, budget.FREE_STAGE)
    assert source_floor <= byte_limit == 82_026


FIRST_SENDS = {
    "quota": ("fx-w2b-8162-quota-o48/0001.request.json", "quota_core", 9),
    "webhook": ("fx-ctl1-8163-webhook-1024/requests/0001.json", "webhook", 8),
    "migrate": ("fx-ctl1-8162-migrate-1024/requests/0001.json", "migration", 7),
    "perms": ("fx-ctl1-8163-perms-1024/requests/0001.json", "vaultdocs", 9),
    "sync": ("fx-ctl1-8163-sync-1024/requests/0001.json", "fieldrelay", 9),
}


def _write_sources(root, sources):
    for path, source in sources.items():
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(source.encode())


@pytest.mark.parametrize("task", FIRST_SENDS)
def test_hero_first_send_keeps_all_product_and_visible_test_bytes(replay, monkeypatch, task):
    from kernel_check_receipts import record_check_output
    from kernel_endpoint_size import resolve_endpoint_size
    from kernel_request_source_window import parse_model_source_window, _model_window_segments

    prepare, runtime, capture, events = replay
    filename, package, count = FIRST_SENDS[task]
    tape = json.loads((FIXTURES / filename).read_text())
    paths = sorted(set(re.findall(rf"{package}/\w+\.py", str(tape))))
    assert len(paths) == count
    visible, = set(re.findall(r"tests/visible/\w+\.py", str(tape)))
    # Use exact recorded files where possible. The tapes only store selected
    # windows for other paths, so supply complete workspace stand-ins for those.
    sources = {path: "".join(f"# {path} source line {n}\n" for n in range(55))
               for path in paths}
    for message in tape["messages"]:
        content = message.get("content") or ""
        metadata = parse_model_source_window(content)
        if metadata and metadata["path"] in sources and metadata["status"] == "COMPLETE":
            ((descriptor, payload),) = _model_window_segments(content, metadata)
            sources[metadata["path"]] = payload if descriptor["trailing_newline"] else payload[:-1]
    if task == "quota":
        assert sum(map(len, sources.values())) >= 19_990
    test_source = f"# {visible}\r\ndef test_shape():\r\n    assert False, 'λ fixture failure'"
    _write_sources(runtime.owner.root, {**sources, visible: test_source})
    goal = tape["messages"][1]["content"].split("\n\n[NAVBASICS intake orientation]", 1)[0]
    runtime.owner.task_row = {"files": paths, "msg": goal.removeprefix("Task: ")}
    runtime.owner.f2p_ids = [visible]
    failure = "AssertionError: recorded public check failed\n"
    record_check_output(runtime, selector=visible, status="FAIL", stdout=failure,
                        revision="first-send", exit_code=1, producer="run_tests")
    size = resolve_endpoint_size({"STATEFRAME_HERO_OUTPUT_TOKENS": "48000"})
    monkeypatch.setattr("kernel_request_budget.ENDPOINT_SIZE", size)
    monkeypatch.setattr("kernel_request_budget.ENDPOINT_THINKING_BUDGET_TOKENS", size.thinking_tokens)
    monkeypatch.setattr("kernel_request_budget.ENDPOINT_SAFETY_HEADROOM_TOKENS", size.safety_tokens)
    meter = RequestTokenMeter(tokenizer=lambda prompt: len(re.findall(r"\w+|[^\w\s]", prompt)))
    meter.bind_request(capture.request_id, capture.request_id)
    monkeypatch.setattr("kernel_request_budget._request_token_meter", lambda *_: meter)
    draft = {"model": "scripted", "messages": semantic_messages(tape["messages"]),
             "tools": tape["tools"], "max_tokens": 48_000}
    wire = prepare(draft, detected_context=65_536)
    messages = [(row.get("content") or "").encode() for row in wire["messages"]]
    assert all(sum(content.count(source.encode()) for content in messages) == 1
               for source in sources.values())
    test_index = next(i for i, content in enumerate(messages) if test_source.encode() in content)
    failure_index = next(i for i, content in enumerate(messages) if failure.encode() in content)
    assert all(test_index < next(i for i, content in enumerate(messages) if source.encode() in content)
               < failure_index for source in sources.values())
    capacity, = [row for kind, row in events if kind == "working_set_capacity"]
    assert wire["max_tokens"] == 48_000
    assert capacity["prompt_tokens"] <= capacity["prompt_limit"] == 28_512


@pytest.mark.parametrize("recovery", [None, "floor"], ids=["normal", "floor"])
def test_migration_40000_byte_fitting_grows_source_before_frame(replay, monkeypatch, recovery):
    from kernel_endpoint_size import resolve_endpoint_size

    size = resolve_endpoint_size({"STATEFRAME_HERO_OUTPUT_TOKENS": "48000"})
    monkeypatch.setattr("kernel_request_budget.ENDPOINT_SIZE", size)
    prepare, runtime, capture, _ = replay
    sources = {
        "migration/store.py": _recorded_file("migration/store.py", [(19, 1), (8, 3), (8, 95)]),
        "migration/types.py": _recorded_file("migration/types.py", [(18, 1)]),
    }
    _write_sources(runtime.owner.root, sources)
    body = _request(MIGRATION, 19, output=48_000)
    goal = body["messages"][1]["content"].split("\n\n[NAVBASICS intake orientation]", 1)[0]
    runtime.owner.task_row = {"files": list(sources), "msg": goal.removeprefix("Task: ")}
    for path in sources:
        _read(runtime, body, {"path": path}, path)
    old_frame = next(row["content"] for row in body["messages"]
                     if row["content"] and row["content"].startswith("[StateFrame]\n"))
    facts = [line for row in body["messages"] for line in (row.get("content") or "").splitlines()
             if line.startswith("[WIRE_TRUTH_FACT ")]
    assert facts
    wire = prepare(body, cap=40_000, recovery=recovery)
    messages = [row.get("content") or "" for row in wire["messages"]]
    for path, source in sources.items():
        assert _wire_source(capture, wire, path) == source
        assert sum(content.count(source) for content in messages) == 1
    assert any(len(content) < len(old_frame) for content in messages
               if content.startswith("[StateFrame]\n"))
    assert all(any(fact in content.splitlines() for content in messages) for fact in facts)


def test_hero_oversize_whole_source_stops_with_measured_bytes(replay):
    prepare, runtime, _, events = replay
    path = "migration/store.py"
    source = "value = 999999999\n" * 5000
    _write_sources(runtime.owner.root, {path: source})
    runtime.owner.task_row = {"files": [path]}
    with pytest.raises(WorkingSetSuspended) as error:
        prepare(_request(MIGRATION, 1, output=48_000), cap=40_000)
    outcome = error.value.outcome()
    assert outcome["reason_code"] == "HERO_REQUIRED_SOURCE_OVER_CAP"
    proof = outcome["suspension"]["proof"]
    assert proof["mandatory_bytes"] >= len(source.encode()) > proof["byte_cap"]
    assert any(kind == "working_set_blocked" for kind, _ in events)
