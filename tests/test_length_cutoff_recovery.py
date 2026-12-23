from __future__ import annotations

import copy
import json
import shutil
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from _hero_workspace import copy_workspace
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled

REPLAY_DIR = Path(__file__).parent / "fixtures/hero_fail_open/fx-r4t2-8163-quota-o48"
FACT = (
    "your last turn hit the output limit while planning; make the first edit for the "
    "next 2-3 requirements now, with tool calls."
)
NO_ACTION_FACT = (
    "your last turn planned without acting; make the first edit for the next 2-3 "
    "requirements now, with tool calls."
)


def _length_replay(sequence: int = 5) -> tuple[dict[str, object], dict[str, object]]:
    request_path = REPLAY_DIR / f"{sequence:04d}.request.json"
    response_path = REPLAY_DIR / f"{sequence:04d}.response.json"
    return (json.loads(request_path.read_bytes()), json.loads(response_path.read_bytes()))


def _response_parts(response: dict[str, object]) -> tuple[str, list[object], str]:
    choice = response["choices"][0]
    message = choice["message"]
    return (str(choice.get("finish_reason") or ""),
            list(message.get("tool_calls") or []),
            str(message.get("reasoning_content") or ""))


def test_recorded_length_cutoff_changes_next_wire_and_carries_bounded_notes():
    from kernel_length_cutoff import (
        MAX_WORKING_NOTE_BYTES,
        append_length_cutoff_recovery,
    )
    from kernel_request_diet import section_name

    request, response = _length_replay()
    original_wire = json.dumps(request, ensure_ascii=False).encode("utf-8")
    original_messages = copy.deepcopy(request["messages"])
    next_request = copy.deepcopy(request)
    messages = next_request["messages"]
    finish_reason, calls, reasoning = _response_parts(response)

    assert finish_reason == "length"
    assert calls == []
    assert append_length_cutoff_recovery(
        messages,
        finish_reason=finish_reason,
        tool_calls=calls,
        reasoning_content=reasoning,
    ) is True

    next_wire = json.dumps(next_request, ensure_ascii=False).encode("utf-8")
    assert next_wire != original_wire
    note = next((message for message in messages
                 if message.get("_request_budget_section") == "history_ledger"), None)
    fact = next((message for message in messages if message.get("content") == FACT), None)
    assert note is not None
    assert note.get("role") == "user"
    assert note.get("content", "").startswith("[Model-authored working notes")
    assert len(note["content"].encode("utf-8")) <= MAX_WORKING_NOTE_BYTES
    assert section_name(note) == "history_ledger"
    from kernel_request_diet import _DROP_ORDER
    source = next(message for message in original_messages
                  if "[Current source:" in str(message.get("content") or ""))
    assert section_name(source) == "file_excerpts"
    assert "history_ledger" in _DROP_ORDER
    assert "file_excerpts" not in _DROP_ORDER
    assert fact is not None


def test_large_stop_without_tool_call_carries_notes_and_changes_next_frame():
    from kernel_length_cutoff import (
        MAX_WORKING_NOTE_BYTES,
        WORKING_NOTE_HEADER,
    )
    from probes.react_repair import _carry_length_cutoff_recovery

    reasoning = "planning the first edit " * 900
    capture = SimpleNamespace(
        finish_reason="stop",
        response_reasoning_content=reasoning,
        response_content="",
        accounting={"raw_usage": {"completion_tokens": 38_600}},
        step=9,
    )
    messages = [{"role": "user", "content": "original frame"}]
    original_wire = json.dumps(messages, ensure_ascii=False).encode("utf-8")

    assert _carry_length_cutoff_recovery(messages, capture, ()) is True

    next_wire = json.dumps(messages, ensure_ascii=False).encode("utf-8")
    assert next_wire != original_wire
    note = next(message for message in messages
                if message.get("_stateframe_model_working_note") is True)
    assert note["content"].startswith(WORKING_NOTE_HEADER)
    assert note["content"].endswith(reasoning[-250:])
    assert len(note["content"].encode("utf-8")) <= MAX_WORKING_NOTE_BYTES
    assert messages[-1]["content"] == f"{NO_ACTION_FACT} The no-action response occurred on turn 9."
    assert "output limit" not in messages[-1]["content"]


@pytest.mark.parametrize(
    ("finish_reason", "completion_tokens", "reasoning_content", "content", "expected"),
    [
        ("stop", 8_000, "", "planned first edit", True),
        ("stop", 7_999, "thinking", "", True),
        ("stop", 7_999, "", "brief reply", False),
        ("content_filter", 8_000, "", "", True),
    ],
)
def test_non_length_recovery_requires_large_completion_or_reasoning_only(
    finish_reason, completion_tokens, reasoning_content, content, expected,
):
    from kernel_length_cutoff import append_length_cutoff_recovery

    messages = [{"role": "user", "content": "original frame"}]
    changed = append_length_cutoff_recovery(
        messages,
        finish_reason=finish_reason,
        tool_calls=(),
        reasoning_content=reasoning_content,
        completion_tokens=completion_tokens,
        content=content,
    )

    assert changed is expected
    if expected:
        assert messages[-1]["content"] == NO_ACTION_FACT
        assert "output limit" not in messages[-1]["content"]
    else:
        assert messages == [{"role": "user", "content": "original frame"}]


def test_reduced_reserve_length_without_tool_call_uses_length_recovery():
    from probes.react_repair import (
        _carry_length_cutoff_recovery,
        _record_no_tool_text_action,
    )

    capture = SimpleNamespace(
        finish_reason="length",
        response_reasoning_content="short partial reasoning",
        response_content="",
        accounting={"raw_usage": {"completion_tokens": 120}},
    )
    messages = [{"role": "user", "content": "original frame"}]
    original_wire = json.dumps(messages, ensure_ascii=False).encode("utf-8")
    recovered = _carry_length_cutoff_recovery(messages, capture, ())
    assert recovered is True
    assert json.dumps(messages, ensure_ascii=False).encode("utf-8") != original_wire
    assert messages[-1]["content"] == FACT
    assert any(message.get("_stateframe_model_working_note") is True
               for message in messages)

    class Measurement:
        stateframe_completion_owner_mode = "off"

        def __init__(self):
            self.started = []

        def start_action(self, kind, arguments):
            self.started.append((kind, arguments))

    measurement = Measurement()
    assert _record_no_tool_text_action(
        measurement, "", cutoff_recovered=recovered,
    ) is False
    assert measurement.started == []


@pytest.mark.parametrize(
    ("finish_reason", "tool_calls"),
    [
        ("stop", []),
        ("tool_calls", [{"id": "call_1", "type": "function"}]),
        ("length", [{"id": "call_2", "type": "function"}]),
    ],
)
def test_non_cutoff_and_action_sends_add_no_recovery_messages(finish_reason, tool_calls):
    from kernel_length_cutoff import append_length_cutoff_recovery

    messages = [{"role": "user", "content": "original frame"}]
    original = copy.deepcopy(messages)
    assert append_length_cutoff_recovery(
        messages,
        finish_reason=finish_reason,
        tool_calls=tool_calls,
        reasoning_content="model reasoning that must not be carried",
        content="short response",
    ) is False
    assert messages == original


def test_consecutive_cutoffs_change_the_fact_even_without_working_notes():
    from kernel_length_cutoff import append_length_cutoff_recovery

    frames = []
    for turn in (5, 6):
        messages = [{"role": "user", "content": "original frame"}]
        assert append_length_cutoff_recovery(
            messages, finish_reason="length", tool_calls=(), reasoning_content="", turn=turn)
        assert messages[-1]["content"] == f"{FACT} The cutoff occurred on turn {turn}."
        frames.append(json.dumps(messages).encode())
    assert frames[0] != frames[1]


@pytest.mark.parametrize("protect_user_suffix", [False, True])
def test_request_diet_drops_cutoff_notes_before_source(
    monkeypatch: pytest.MonkeyPatch, protect_user_suffix: bool,
):
    import kernel_read_receipts
    from kernel_length_cutoff import append_length_cutoff_recovery
    from kernel_request_diet import apply_diet, section_name

    monkeypatch.setattr(kernel_read_receipts, "enabled", lambda: False)

    class FixedTokenMeter:
        _deadline = None

        def begin_request(self, _request_id):
            pass

        def measure(self, _body):
            return 1, "fixed"

        def journal_fields(self, _method):
            return {"tokenizer_method": "fixed"}

    source = {
        "role": "user",
        "content": "[Current source: quota/ledger.py]\n" + ("class QuotaLedger: pass\n" * 200),
    }
    messages = [
        {"role": "system", "content": "StateFrame task."},
        {"role": "user", "content": "Task: implement quota reservations."},
        source,
    ]
    append_length_cutoff_recovery(
        messages,
        finish_reason="length",
        tool_calls=(),
        reasoning_content="working through requirements " * 2000,
    )
    body = {"model": "test", "messages": messages}
    source_and_fact = copy.deepcopy(body)
    source_and_fact["messages"] = [
        message for message in messages
        if section_name(message) != "history_ledger"
    ]
    max_bytes = 20_500
    assert len(json.dumps(source_and_fact).encode("utf-8")) <= max_bytes
    assert len(json.dumps(body).encode("utf-8")) > max_bytes

    protected = (source,)
    if protect_user_suffix:
        from kernel_stateframe_framefit5 import _task_and_latest_turn

        protected += _task_and_latest_turn(messages)[1]

    apply_diet(
        body,
        stage="FREE",
        max_request_bytes=max_bytes,
        token_budget=100_000,
        protected_messages=protected,
        token_meter=FixedTokenMeter(),
    )

    assert source in body["messages"]
    assert any(message.get("content") == FACT for message in body["messages"])
    assert not any(section_name(message) == "history_ledger"
                   for message in body["messages"])


@pytest.mark.host_sandbox
def test_recorded_cutoffs_reach_the_next_provider_wire(tmp_path, monkeypatch, capsys):
    from kernel_length_cutoff import MAX_WORKING_NOTE_BYTES, WORKING_NOTE_HEADER
    from stateframe import cli
    from stateframe.scripted_endpoint import Script, make_handler

    saved_request, _ = _length_replay()
    second_saved_request, second_saved_response = _length_replay(6)
    responses = [(REPLAY_DIR / f"{turn:04d}.response.json").read_bytes() for turn in (5, 6)]
    script = Script({"tokenize": {"mode": "ok"}, "slots": [65536], "steps": [{
        "tool": "read", "arguments": {"path": "tests/visible/test_quota_feature.py"},
    }]})
    sent = []
    root = Path(__file__).resolve().parents[1]
    profile = json.loads((root / "src/stateframe/profiles/r2hc3.json").read_bytes())
    profile["switches"]["STATEFRAME_SPEC_WITNESSES"] = "off"
    profile_path = tmp_path / "cutoff-only-profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")

    class Provider(make_handler(script)):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return super().do_POST()
            # The first turn uses the real scripted handler to open a native read
            # exchange. Subsequent turns receive the recorded provider bytes.
            if not script.requests:
                return super().do_POST()
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            sent.append(raw)
            if len(sent) > len(responses):
                self._send(200, {"choices": [{"finish_reason": "stop",
                                            "message": {"role": "assistant", "content": ""}}]})
                return
            response = responses[len(sent) - 1]
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_ENDPOINT_REQUEST_FORMAT", "llama.cpp")
    monkeypatch.setenv("STATEFRAME_HERO_OUTPUT_TOKENS", str(saved_request["max_tokens"]))
    monkeypatch.setenv("STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS", "24000")
    workspace = tmp_path / "quota"
    quota = REPLAY_DIR.parent / "fx-sd1-8162-quota-sd-liveness90" / "workspace"
    shutil.copytree(quota / "quota_core", workspace / "quota_core")
    copy_workspace(quota / "tests/visible", workspace / "tests/visible")
    shutil.copyfile(quota / "README.md", workspace / "README.md")
    task = (workspace / "README.md").read_text().strip()
    run = tmp_path / "run"
    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cli.main([
            "run", "--repo", str(workspace), "--task", task,
            "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
            "--profile", str(profile_path),
            "--run-dir", str(run), "--test-python", sys.executable,
            # No run wall deadline: this test asserts wire bytes, not deadlines, and a
            # wall budget that also covers copy and the before-check expires under
            # host load. The scripted provider answers every turn and --max-turns
            # bounds the run.
            "--max-turns", "4", "--quiet",
        ])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive(), "quota replay provider did not shut down"

    output = capsys.readouterr()
    spec = json.loads((run / "spec.json").read_bytes())
    assert spec["environment"]["STATEFRAME_SPEC_WITNESSES"] == "off"
    assert len(sent) == 3, output.out + output.err
    assert len(set(sent)) == 3
    assert sent[1] != (REPLAY_DIR / "0005.request.json").read_bytes()
    original, first_recovery, second_recovery = map(json.loads, sent)
    output_ceiling = saved_request["max_tokens"]
    assert output_ceiling == second_saved_request["max_tokens"]
    # Fitting may lower the cap for a larger live frame, but never below the 16,000-token
    # reply room the engine reserves: a tiny cap would cut every recovery reply again.
    assert 16_000 <= original["max_tokens"] <= output_ceiling
    assert 16_000 <= first_recovery["max_tokens"] <= output_ceiling
    assert 16_000 <= second_recovery["max_tokens"] <= output_ceiling
    for sequence, raw in enumerate(sent, start=2):
        assert raw == (run / "wire" / f"{sequence:04d}.request.json").read_bytes()
    for request, sequence in ((first_recovery, 5), (second_recovery, 6)):
        messages = request["messages"]
        notes = [m for m in messages if str(m.get("content") or "").startswith(WORKING_NOTE_HEADER)]
        assert len(notes) == 1
        assert notes[0]["role"] == "user"
        assert len(notes[0]["content"].encode()) <= MAX_WORKING_NOTE_BYTES
        assert notes[0]["content"].endswith(_response_parts(_length_replay(sequence)[1])[2][-250:])
        assert any(str(m.get("content") or "").startswith(FACT) for m in messages)
    assert second_saved_response["usage"]["completion_tokens"] == 40000


def test_reasoning_cutoff_latch_survives_interleaved_bounded_author_calls(tmp_path, monkeypatch):
    from kernel_blind_witness import author_witnesses
    from kernel_length_cutoff import (
        prepare_reasoning_recovery,
        reasoning_cutoff_source,
        reasoning_recovery_submission,
        remember_reasoning_cutoff,
    )
    from kernel_provider_dialect import LLAMA_CPP

    class Journal(dict):
        pass

    capture, body, response = _reasoning_case()
    journal = Journal()
    capture.journal = journal
    origin = "http://127.0.0.1:8162/v1"
    source = reasoning_cutoff_source(
        capture, body, response, dialect=LLAMA_CPP, origin=origin,
    )
    assert source is not None
    remember_reasoning_cutoff(journal, {
        "event_id": "response-public-length-cutoff",
        "primary_reasoning_cutoff": source,
    })

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "counter.py").write_text("COUNT = 2\nSTATUS = 'ready'\n", encoding="utf-8")
    obligations = [
        {"id": "O1", "clause": "count", "obligation": "Return the public count as 2.",
         "check": "Check the public count.", "files": ["counter.py"],
         "source": {"clause": "count", "quote": "Return the public count as 2."}},
        {"id": "O2", "clause": "status", "obligation": "Preserve the separate status as ready.",
         "check": "Check the public status.", "files": ["counter.py"],
         "source": {"clause": "status", "quote": "Preserve the separate status as ready."}},
    ]
    sources = {
        "O1": "from counter import COUNT\n\ndef test_O1_behavior():\n    assert COUNT == 2\n",
        "O2": (
            "from counter import STATUS\n\n"
            "def test_O2_behavior():\n    assert STATUS == 'ready'\n"
        ),
    }
    author_limits = []
    author_lock = threading.Lock()

    def author_call(prompt, limit):
        with author_lock:
            author_limits.append(limit)
        obligation_id = next(item for item in sources if f"OBLIGATION ID:\n{item}\n" in prompt)
        return sources[obligation_id]

    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    authored = author_witnesses(
        obligations,
        spec_text="Return count 2 and preserve status ready.",
        repo_root=repo,
        call=author_call,
        window=65_536,
        cap=48_000,
        journal=journal,
        api_signatures="",
    )
    assert set(authored) == {"O1", "O2"}
    assert author_limits == [8_192, 8_192]

    next_capture = SimpleNamespace(request_kind=capture.request_kind, journal=journal)
    next_primary = prepare_reasoning_recovery(
        next_capture, body, dialect=LLAMA_CPP, origin=origin,
    )
    assert next_primary["reasoning_budget_tokens"] == 4_096
    assert reasoning_recovery_submission(next_capture, next_primary) == {
        "source_response_id": "response-public-length-cutoff",
        "reasoning_budget_tokens": 4_096,
        "applied": True,
    }


def test_recorded_length_fixture_loads_with_no_machine_paths(monkeypatch):
    original_is_file = Path.is_file

    def checkout_only(path):
        return path.is_relative_to(Path(__file__).resolve().parent) and original_is_file(path)

    monkeypatch.setattr(Path, "is_file", checkout_only)
    request, response = _length_replay()
    assert request["reasoning_budget_tokens"] == -1
    assert request["max_tokens"] == 40000
    assert response["usage"]["completion_tokens"] == 40000
    assert _response_parts(response)[2].endswith(
        "Hmm wait, I think there's another issue. What if the request_id was used for a reservation")


def test_native_thinking_length_bounds_exactly_one_next_primary(tmp_path, monkeypatch, capsys):
    from _journal import measurement_events

    from stateframe import cli, profiles
    from stateframe.scripted_endpoint import Script, make_handler

    root = Path(__file__).resolve().parents[1]
    workspace = tmp_path / "repo"
    shutil.copytree(root / "examples" / "discount_bug", workspace)
    script = Script({"tokenize": {"mode": "ok"}, "slots": [65536], "steps": [{
        "tool": "read", "arguments": {"path": "shop/pricing.py"},
    }]})
    responses = [(REPLAY_DIR / f"{turn:04d}.response.json").read_bytes() for turn in (5, 6)]
    following_bodies = []

    class Provider(make_handler(script)):
        def do_POST(self):
            if self.path != "/v1/chat/completions" or not script.requests:
                return super().do_POST()
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            index = len(following_bodies)
            following_bodies.append(raw)
            if index >= len(responses):
                self._send(200, {"choices": [{"finish_reason": "stop",
                                            "message": {"role": "assistant", "content": ""}}]})
                return
            response = responses[index]
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_ENDPOINT_REQUEST_FORMAT", "llama.cpp")
    monkeypatch.setenv("REACT_REASONING_BUDGET_TOKENS", "-1")
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "off")
    profile = json.loads(profiles.profile_path(profiles.LOCAL).read_bytes())
    # Exercise cutoff recovery with an unbounded request before the reserve can cap it.
    profile["switches"]["STATEFRAME_ANSWER_RESERVE"] = "off"
    profile_path = tmp_path / "unbounded-profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    run = tmp_path / "run"
    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cli.main([
            "run", "--repo", str(workspace), "--task", "Fix the discount calculation in shop/pricing.py.",
            "--check", "tests/test_pricing.py", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
            "--model", "scripted", "--profile", str(profile_path), "--run-dir", str(run),
            "--test-python", sys.executable,
            "--max-turns", "4", "--run-timeout-seconds", str(scaled(180)), "--no-run-environment", "--quiet",
        ])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    output = capsys.readouterr()
    assert len(following_bodies) == 3, output.out + output.err
    cases = [json.loads(raw) for raw in following_bodies]
    assert [body["reasoning_budget_tokens"] for body in cases] == [-1, 4096, -1]
    assert all(body["max_tokens"] > 4096 for body in cases)
    for ordinal, raw in enumerate(following_bodies, start=2):
        assert raw == (run / "wire" / f"{ordinal:04d}.request.json").read_bytes()
    rows = measurement_events(run)
    (source,) = [row for row in rows if "primary_reasoning_cutoff" in row]
    (submitted,) = [row for row in rows if "primary_reasoning_recovery" in row]
    assert submitted["primary_reasoning_recovery"] == {
        "source_response_id": source["event_id"], "reasoning_budget_tokens": 4096, "applied": True,
    }


def _reasoning_case():
    from kernel_request_kind import PRIMARY

    _, response = _length_replay()
    body = {"model": "scripted", "max_tokens": 40000, "reasoning_budget_tokens": -1,
            "tools": [{"type": "function", "function": {"name": "read"}}], "tool_choice": "auto"}
    return SimpleNamespace(request_kind=PRIMARY, journal=SimpleNamespace()), body, response


@pytest.mark.parametrize("overrides", [
    {"reasoning_content": ""}, {"content": "Visible reply"}, {"tool_calls": [{"id": "tool"}]},
    {"function_call": {"name": "read"}}, {"refusal": "Cannot respond"},
])
def test_only_a_verified_thinking_length_reply_arms_reasoning_recovery(overrides):
    from kernel_length_cutoff import reasoning_cutoff_source

    capture, body, response = _reasoning_case()
    (choice,) = response["choices"]
    choice["message"].update(overrides)
    assert reasoning_cutoff_source(capture, body, response, dialect="llama.cpp", origin="local") is None


def test_stop_and_multi_choice_replies_do_not_arm_reasoning_recovery():
    from kernel_length_cutoff import reasoning_cutoff_source

    capture, body, response = _reasoning_case()
    route = {"dialect": "llama.cpp", "origin": "local"}
    (choice,) = response["choices"]
    assert reasoning_cutoff_source(
        capture, body, {"choices": [{**choice, "finish_reason": "stop"}]}, **route,
    ) is None
    assert reasoning_cutoff_source(capture, body, {"choices": [choice, choice]}, **route) is None


@pytest.mark.parametrize(("field", "value"), [
    ("reasoning_budget_tokens", 0), ("reasoning_budget_tokens", 64),
    ("reasoning_budget_tokens", 4096), ("reasoning_effort", "minimal"),
    ("max_tokens", 4096), ("continue_final_message", True),
    ("chat_template_kwargs", {"enable_thinking": False}),
    ("tool_choice", {"type": "function", "function": {"name": "done"}}),
])
def test_reasoning_recovery_respects_explicit_or_insufficient_successor_settings(field, value):
    from kernel_length_cutoff import (
        REASONING_CUTOFF_SOURCE,
        prepare_reasoning_recovery,
        reasoning_cutoff_source,
        remember_reasoning_cutoff,
    )

    capture, body, response = _reasoning_case()
    source = reasoning_cutoff_source(capture, body, response, dialect="llama.cpp", origin="local")
    assert source is not None
    remember_reasoning_cutoff(capture.journal, {
        REASONING_CUTOFF_SOURCE: source, "event_id": "cutoff",
    })
    original = {**body, field: value}
    assert prepare_reasoning_recovery(capture, original, dialect="llama.cpp", origin="local") is original


def test_reasoning_recovery_replays_only_an_unconsumed_primary_cutoff():
    from kernel_length_cutoff import (
        REASONING_CUTOFF_SOURCE,
        REASONING_RECOVERY_SUBMISSION,
        consume_reasoning_recovery,
        prepare_reasoning_recovery,
        reasoning_cutoff_source,
        reasoning_recovery_submission,
    )

    capture, body, response = _reasoning_case()
    route = {"dialect": "llama.cpp", "origin": "local"}
    source = reasoning_cutoff_source(capture, body, response, **route)
    assert source is not None
    records = [{"kind": "response_received", REASONING_CUTOFF_SOURCE: source, "event_id": "cutoff"}]
    capture.journal.cached_records = lambda: records
    auxiliary = SimpleNamespace(request_kind="decide2", journal=capture.journal)
    assert prepare_reasoning_recovery(auxiliary, body, **route) is body
    assert reasoning_recovery_submission(auxiliary, body) is None
    assert prepare_reasoning_recovery(capture, body, dialect="openai-strict", origin="local") is body
    assert prepare_reasoning_recovery(capture, body, dialect="llama.cpp", origin="other") is body
    prepared = prepare_reasoning_recovery(capture, body, **route)
    assert prepared == {**body, "reasoning_budget_tokens": 4096}
    assert prepare_reasoning_recovery(capture, body, **route) == prepared
    delivery = reasoning_recovery_submission(capture, prepared)
    assert delivery == {
        "source_response_id": "cutoff", "reasoning_budget_tokens": 4096, "applied": True,
    }
    records.append({"kind": "request_submitted", REASONING_RECOVERY_SUBMISSION: delivery})
    consume_reasoning_recovery(capture.journal)
    assert prepare_reasoning_recovery(capture, body, **route) is body
    capture.journal = SimpleNamespace(cached_records=lambda: records)
    assert prepare_reasoning_recovery(capture, body, **route) is body
    assert reasoning_cutoff_source(capture, prepared, response, **route) is None


def test_an_explicit_next_primary_budget_consumes_the_pending_recovery():
    from kernel_length_cutoff import (
        REASONING_CUTOFF_SOURCE,
        consume_reasoning_recovery,
        prepare_reasoning_recovery,
        reasoning_cutoff_source,
        reasoning_recovery_submission,
        remember_reasoning_cutoff,
    )

    capture, body, response = _reasoning_case()
    route = {"dialect": "llama.cpp", "origin": "local"}
    remember_reasoning_cutoff(capture.journal, {
        REASONING_CUTOFF_SOURCE: reasoning_cutoff_source(capture, body, response, **route),
        "event_id": "cutoff",
    })
    bounded = {**body, "reasoning_budget_tokens": 64}
    assert prepare_reasoning_recovery(capture, bounded, **route) is bounded
    assert reasoning_recovery_submission(capture, bounded) == {
        "source_response_id": "cutoff", "reasoning_budget_tokens": 64, "applied": False,
    }
    consume_reasoning_recovery(capture.journal)
    assert prepare_reasoning_recovery(capture, body, **route) is body
