"""STATEFRAME_LENGTH_STOP_BUDGET: a main turn cut at the length limit without acting gets room and its tail."""
from __future__ import annotations

import json
import shutil
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import kernel_length_stop_budget as lsb
import pytest
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from kernel_request_kind import PRIMARY

REPLAY_DIR = Path(__file__).parent / "fixtures/hero_fail_open/fx-r4t2-8163-quota-o48"


class Journal:
    """Event sink with the two journal surfaces the module touches."""

    def __init__(self, records=None):
        self.events: list[dict] = []
        self._records = records
        if records is not None:
            self.cached_records = lambda: tuple(self._records)

    def emit(self, kind, **fields):
        self.events.append({"kind": kind, **fields})
        return {"event_id": f"e{len(self.events)}"}


def _capture(journal=None, kind=PRIMARY, request_id="req-1"):
    return SimpleNamespace(request_kind=kind, journal=journal or Journal(), request_id=request_id,
                           _working_set_certificate=None)


def _response(finish="length", reasoning="thinking about the fix " * 300, tool_calls=None, content=None):
    message = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {"choices": [{"finish_reason": finish, "message": message}]}


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(lsb.MODE_ENV, "on")
    monkeypatch.delenv(lsb.FACTOR_ENV, raising=False)
    monkeypatch.delenv(lsb.TAIL_ENV, raising=False)


# --- trigger detection -------------------------------------------------------------------------

def test_length_without_tool_call_on_a_main_turn_starts_a_streak(on):
    capture = _capture()
    source = lsb.response_source(capture, _response())
    assert source["consecutive"] == 1
    assert source["tail"] == ("thinking about the fix " * 300)[-lsb.DEFAULT_TAIL_CHARS:]
    assert len(source["tail"]) == lsb.DEFAULT_TAIL_CHARS


@pytest.mark.parametrize("response", [
    _response(finish="stop"),
    _response(finish="length", tool_calls=[{"id": "t", "function": {"name": "read"}}]),
    {"choices": [{"finish_reason": "length", "message": {"function_call": {"name": "read"}}}]},
    {"choices": []},
    {"choices": [_response()["choices"][0], _response()["choices"][0]]},
    {},
])
def test_other_replies_do_not_start_a_streak(on, response):
    assert lsb.response_source(_capture(), response) is None


@pytest.mark.parametrize("kind", ["decide2", "design_call", "self_plan", None])
def test_side_calls_never_count(on, kind):
    assert lsb.response_source(_capture(kind=kind), _response()) is None


def test_off_never_records(monkeypatch):
    monkeypatch.delenv(lsb.MODE_ENV, raising=False)
    assert lsb.response_source(_capture(), _response()) is None
    monkeypatch.setenv(lsb.MODE_ENV, "off")
    assert lsb.response_source(_capture(), _response()) is None


def test_missing_reasoning_gives_an_empty_tail(on):
    assert lsb.response_source(_capture(), _response(reasoning=None))["tail"] == ""


def test_streak_grows_and_a_tool_call_resets_it(on):
    capture = _capture()
    first = lsb.response_source(capture, _response())
    lsb.remember(capture.journal, {lsb.SOURCE_KEY: first})
    second = lsb.response_source(capture, _response(reasoning="second"))
    assert second == {"consecutive": 2, "tail": "second"}
    lsb.remember(capture.journal, {lsb.SOURCE_KEY: second})
    acted = lsb.response_source(capture, _response(finish="tool_calls", tool_calls=[{"id": "t"}]))
    assert acted == {"consecutive": 0, "tail": ""}
    lsb.remember(capture.journal, {lsb.SOURCE_KEY: acted})
    assert lsb.state(capture.journal) == {"consecutive": 0, "tail": ""}
    # With no streak running there is nothing to record for an ordinary reply.
    assert lsb.response_source(capture, _response(finish="stop")) is None


def test_a_plain_stop_also_ends_a_streak(on):
    capture = _capture()
    lsb.remember(capture.journal, {lsb.SOURCE_KEY: {"consecutive": 1, "tail": "x"}})
    assert lsb.response_source(capture, _response(finish="stop")) == {"consecutive": 0, "tail": ""}


def test_tail_chars_bounds_and_zero_drops_the_tail(on, monkeypatch):
    monkeypatch.setenv(lsb.TAIL_ENV, "10")
    assert lsb.response_source(_capture(), _response(reasoning="0123456789abcdef"))["tail"] == "6789abcdef"
    monkeypatch.setenv(lsb.TAIL_ENV, "0")
    assert lsb.response_source(_capture(), _response())["tail"] == ""


@pytest.mark.parametrize(("name", "value"), [
    (lsb.MODE_ENV, "maybe"), (lsb.FACTOR_ENV, "0"), (lsb.FACTOR_ENV, "5"), (lsb.FACTOR_ENV, "two"),
    (lsb.TAIL_ENV, "8001"), (lsb.TAIL_ENV, "-1"), (lsb.TAIL_ENV, "1.5"),
])
def test_invalid_settings_are_refused(monkeypatch, name, value):
    monkeypatch.setenv(lsb.MODE_ENV, "on")
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        lsb.mode()
        lsb.factor()
        lsb.tail_chars()


# --- budget arithmetic -------------------------------------------------------------------------

def test_budget_doubles_and_clamps_to_room():
    plan = lsb.planned_budget(24_000, configured=24_000, scale=2, consecutive=1, room=None)
    assert plan == (24_000, 48_000)
    assert lsb.planned_budget(24_000, configured=24_000, scale=2, consecutive=1, room=40_000) == (24_000, 40_000)
    assert lsb.planned_budget(24_000, configured=24_000, scale=4, consecutive=1, room=None) == (24_000, 96_000)


def test_consecutive_stops_climb_to_the_ceiling_and_never_above():
    # Body below the configured budget: the ceiling is configured x factor.
    steps = [lsb.planned_budget(8_000, configured=24_000, scale=2, consecutive=n, room=None) for n in (1, 2, 3, 4)]
    assert steps == [(8_000, 16_000), (16_000, 32_000), (32_000, 48_000), (48_000, 48_000)]
    assert all(to <= 48_000 for _, to in steps)


@pytest.mark.parametrize("kwargs", [
    {"current": 24_000, "scale": 1}, {"current": 24_000, "consecutive": 0},
    {"current": 24_000, "room": 24_000}, {"current": 24_000, "room": 0}, {"current": 0},
])
def test_no_raise_when_nothing_can_grow(kwargs):
    args = {"current": 24_000, "configured": 24_000, "scale": 2, "consecutive": 1, "room": None}
    args.update(kwargs)
    current = args.pop("current")
    assert lsb.planned_budget(current, **args) is None


def _arm(journal, consecutive=1, tail="cut thought"):
    lsb.remember(journal, {lsb.SOURCE_KEY: {"consecutive": consecutive, "tail": tail}})


def test_apply_budget_raises_output_and_scales_a_finite_reasoning_budget(on, monkeypatch):
    monkeypatch.setattr(lsb, "_output_room", lambda capture, body: 200_000)
    capture = _capture()
    _arm(capture.journal)
    body = {"model": "m", "max_tokens": 10_000, "reasoning_budget_tokens": 4_000, "messages": []}
    out = lsb.apply_budget(capture, body)
    assert out["max_tokens"] == 20_000 and out["reasoning_budget_tokens"] == 8_000
    assert body["max_tokens"] == 10_000, "the caller's body is never mutated"
    (event,) = capture.journal.events
    assert event["kind"] == lsb.RAISED_EVENT
    assert (event["from_tokens"], event["to_tokens"], event["consecutive"]) == (10_000, 20_000, 1)
    assert event["tail_chars"] == len("cut thought")
    # An unbounded thinking budget is left to its own owners.
    unbounded = lsb.apply_budget(capture, {**body, "reasoning_budget_tokens": -1})
    assert unbounded["reasoning_budget_tokens"] == -1 and unbounded["max_tokens"] == 20_000


def test_apply_budget_uses_the_completion_key_the_request_carries(on, monkeypatch):
    monkeypatch.setattr(lsb, "_output_room", lambda capture, body: None)
    capture = _capture()
    _arm(capture.journal)
    out = lsb.apply_budget(capture, {"max_completion_tokens": 5_000, "messages": []})
    assert out["max_completion_tokens"] == 10_000 and "max_tokens" not in out


def test_apply_budget_is_idempotent_per_request_and_journals_once(on, monkeypatch):
    monkeypatch.setattr(lsb, "_output_room", lambda capture, body: None)
    capture = _capture()
    _arm(capture.journal)
    body = {"max_tokens": 6_000, "messages": []}
    assert lsb.apply_budget(capture, body) == lsb.apply_budget(capture, body)
    assert len(capture.journal.events) == 1
    capture.request_id = "req-2"
    lsb.apply_budget(capture, body)
    assert len(capture.journal.events) == 2


def test_apply_budget_consecutive_raise_and_reset(on, monkeypatch):
    monkeypatch.setattr(lsb, "_output_room", lambda capture, body: None)
    monkeypatch.setattr("kernel_endpoint_size.ENDPOINT_SIZE", SimpleNamespace(output_tokens=24_000))
    capture = _capture()
    body = {"max_tokens": 24_000, "messages": []}
    _arm(capture.journal, consecutive=1)
    first = lsb.apply_budget(capture, body)["max_tokens"]
    capture.request_id = "req-2"
    _arm(capture.journal, consecutive=2)
    second = lsb.apply_budget(capture, body)["max_tokens"]
    assert first == 48_000 and second == 48_000, "the ceiling is the configured budget times the factor"
    capture.request_id = "req-3"
    _arm(capture.journal, consecutive=0, tail="")
    assert lsb.apply_budget(capture, body) is body


def test_apply_budget_respects_off_side_calls_and_missing_output(monkeypatch):
    capture = _capture()
    _arm(capture.journal)
    body = {"max_tokens": 6_000, "messages": []}
    monkeypatch.delenv(lsb.MODE_ENV, raising=False)
    assert lsb.apply_budget(capture, body) is body
    monkeypatch.setenv(lsb.MODE_ENV, "on")
    assert lsb.apply_budget(_capture(kind="decide2", journal=capture.journal), body) is body
    assert lsb.apply_budget(capture, {"messages": []}) == {"messages": []}
    assert capture.journal.events == []


def test_output_room_never_goes_below_zero_and_uses_the_sealed_window(on, monkeypatch):
    from kernel_request_budget import ENDPOINT_SIZE

    capture = _capture()
    body = {"messages": [{"role": "user", "content": "hello"}], "tools": []}
    room = lsb._output_room(capture, body)
    assert 0 <= room < ENDPOINT_SIZE.context_tokens
    huge = {"messages": [{"role": "user", "content": "x" * 4_000_000}], "tools": []}
    assert lsb._output_room(capture, huge) >= 0


# --- note placement ----------------------------------------------------------------------------

@pytest.fixture
def wire():
    from kernel_wire_delivery import reset

    reset()
    yield
    reset()


def _frame():
    suffix = [{"role": "user", "content": "newest user turn A"}, {"role": "user", "content": "newest user turn B"}]
    head = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"},
            {"role": "assistant", "content": "earlier"}]
    return head, suffix


def test_note_is_carried_before_the_newest_user_suffix(on, wire):
    from kernel_wire_delivery import append_carried

    journal = Journal()
    _arm(journal, tail="the unfinished thought")
    assert lsb.queue_note(journal, request_id="r1") is True
    head, suffix = _frame()
    messages = [*head, *suffix]
    assert append_carried(messages, request_id="r1", call_purpose=None, newest_suffix=suffix)
    note = messages[len(head)]
    assert note["role"] == "user"
    assert note["content"] == (f"{lsb.NOTE_HEADER} the unfinished thought {lsb.NOTE_FOOTER}")
    assert messages[len(head) + 1:] == suffix, "the captured suffix stays contiguous and last"
    assert messages[:len(head)] == head


def test_note_without_reasoning_keeps_header_and_footer_only(on, wire):
    from kernel_wire_delivery import append_carried

    journal = Journal()
    _arm(journal, tail="")
    lsb.queue_note(journal, request_id="r1")
    messages = [{"role": "user", "content": "task"}]
    append_carried(messages, request_id="r1", call_purpose=None)
    assert messages[-1]["content"] == f"{lsb.NOTE_HEADER} {lsb.NOTE_FOOTER}"


def test_a_cue_style_carried_block_and_the_note_both_arrive_before_the_suffix(on, wire):
    from kernel_wire_delivery import append_carried, carry

    journal = Journal()
    _arm(journal)
    carry("visible_cue", "Visible test t failed. Repair it.", request_id="r1")
    lsb.queue_note(journal, request_id="r1")
    head, suffix = _frame()
    messages = [*head, *suffix]
    append_carried(messages, request_id="r1", call_purpose=None, newest_suffix=suffix)
    carrier = messages[len(head)]["content"]
    assert "Visible test t failed" in carrier and lsb.NOTE_HEADER in carrier
    assert messages[-len(suffix):] == suffix


def test_note_is_delivered_only_to_solver_purposes(on, wire):
    from kernel_wire_delivery import append_carried

    journal = Journal()
    _arm(journal)
    lsb.queue_note(journal, request_id="r1")
    messages = [{"role": "user", "content": "task"}]
    assert append_carried(messages, request_id="r1", call_purpose="decide2") is False
    assert messages == [{"role": "user", "content": "task"}]


def test_no_note_without_a_streak_or_when_off(on, wire, monkeypatch):
    from kernel_wire_delivery import carried_pending

    journal = Journal()
    assert lsb.queue_note(journal, request_id="r1") is False
    _arm(journal, consecutive=0, tail="")
    assert lsb.queue_note(journal, request_id="r1") is False
    _arm(journal)
    monkeypatch.setenv(lsb.MODE_ENV, "off")
    assert lsb.queue_note(journal, request_id="r1") is False
    assert carried_pending("r1") == ()


# --- resume ------------------------------------------------------------------------------------

def test_state_survives_a_reopened_journal(on):
    records = [
        {"kind": "response_received", lsb.SOURCE_KEY: {"consecutive": 1, "tail": "old"}},
        {"kind": "request_submitted"},
        {"kind": "response_received", lsb.SOURCE_KEY: {"consecutive": 2, "tail": "newest tail"}},
        {"kind": "request_submitted"},
    ]
    reopened = Journal(records=records)
    assert lsb.state(reopened) == {"consecutive": 2, "tail": "newest tail"}
    # The restored streak produces the same next-request plan an uninterrupted run would.
    assert lsb.queue_note(reopened, request_id="r9") is True


def test_a_reset_record_wins_over_an_earlier_streak_on_reopen(on):
    records = [
        {"kind": "response_received", lsb.SOURCE_KEY: {"consecutive": 3, "tail": "old"}},
        {"kind": "response_received", lsb.SOURCE_KEY: {"consecutive": 0, "tail": ""}},
    ]
    assert lsb.state(Journal(records=records)) == {"consecutive": 0, "tail": ""}


@pytest.mark.parametrize("bad", [
    None, "x", {"consecutive": "1"}, {"consecutive": -1, "tail": ""}, {"consecutive": 1, "tail": 5},
    {"consecutive": True, "tail": ""},
])
def test_malformed_recorded_state_is_ignored(on, bad):
    journal = Journal(records=[{"kind": "response_received", lsb.SOURCE_KEY: bad}])
    assert lsb.state(journal) == {"consecutive": 0, "tail": ""}
    lsb.remember(journal, {lsb.SOURCE_KEY: bad})
    assert lsb.state(journal) == {"consecutive": 0, "tail": ""}


def test_state_without_a_journal_is_empty(on):
    assert lsb.state(None) == {"consecutive": 0, "tail": ""}


def test_restart_classification_covers_the_event():
    from kernel_continuation_restart import DOCUMENTED_REJECT, SAFE_TAIL

    assert lsb.RAISED_EVENT in SAFE_TAIL
    assert lsb.RAISED_EVENT not in DOCUMENTED_REJECT


# --- live wiring: scripted provider ------------------------------------------------------------

def _scripted_run(tmp_path, monkeypatch, capsys, *, switch, responses, max_turns=6):
    from _journal import measurement_events

    from stateframe import cli, profiles
    from stateframe.scripted_endpoint import Script, make_handler

    root = Path(__file__).resolve().parents[1]
    workspace = tmp_path / "repo"
    shutil.copytree(root / "examples" / "discount_bug", workspace)
    script = Script({"tokenize": {"mode": "ok"}, "slots": [65536], "steps": [{
        "tool": "read", "arguments": {"path": "shop/pricing.py"},
    }]})
    bodies: list[bytes] = []

    class Provider(make_handler(script)):
        def do_POST(self):
            if self.path != "/v1/chat/completions" or not script.requests:
                return super().do_POST()
            bodies.append(self.rfile.read(int(self.headers["Content-Length"])))
            index = len(bodies) - 1
            if index < len(responses):
                payload = responses[index]
            else:
                payload = json.dumps({"choices": [{"finish_reason": "stop", "message": {
                    "role": "assistant", "content": ""}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_ENDPOINT_REQUEST_FORMAT", "llama.cpp")
    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "off")
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "off")
    profile = json.loads(profiles.profile_path(profiles.DEFAULT).read_bytes())
    profile["switches"][lsb.MODE_ENV] = switch
    profile_path = tmp_path / "profile.json"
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
            "--max-turns", str(max_turns), "--run-timeout-seconds", str(scaled(180)),
            "--no-run-environment", "--quiet",
        ])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    output = capsys.readouterr()
    return bodies, measurement_events(run), output


def _length(sequence):
    return (REPLAY_DIR / f"{sequence:04d}.response.json").read_bytes()


def _tool_reply():
    return json.dumps({"choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None, "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "read", "arguments": json.dumps({"path": "shop/pricing.py"})}}]}}]}).encode()


def _note_rows(request):
    return [m for m in request["messages"] if lsb.NOTE_HEADER in str(m.get("content") or "")]


def test_live_length_stop_raises_the_next_request_then_resets(tmp_path, monkeypatch, capsys):
    responses = [_length(5), _length(6), _tool_reply()]
    bodies, rows, output = _scripted_run(tmp_path, monkeypatch, capsys, switch="on", responses=responses)
    requests = [json.loads(raw) for raw in bodies]
    assert len(requests) >= 5, output.out + output.err
    first, after_one, after_two, after_tool, later = (r["max_tokens"] for r in requests[:5])
    assert after_one == min(first * 2, after_one) and after_one > first
    # The context clamp can shave the second raise: the prompt now carries the first note.
    assert first < after_two <= first * 2
    assert after_tool == first and later == first, "a tool call resets to the normal budget"
    assert not _note_rows(requests[0])
    tail_one = json.loads(_length(5))["choices"][0]["message"]["reasoning_content"][-lsb.DEFAULT_TAIL_CHARS:]
    (note_one,) = _note_rows(requests[1])
    assert tail_one in note_one["content"] and lsb.NOTE_FOOTER in note_one["content"]
    assert requests[1]["messages"][-1] != note_one, "the note is never the newest user turn"
    assert _note_rows(requests[2]) and not _note_rows(requests[3])
    raised = [row for row in rows if row.get("kind") == lsb.RAISED_EVENT]
    assert [row["consecutive"] for row in raised] == [1, 2]
    assert raised[0]["from_tokens"] == first and raised[0]["to_tokens"] == after_one
    for ordinal, raw in enumerate(bodies, start=2):
        assert raw == (tmp_path / "run" / "wire" / f"{ordinal:04d}.request.json").read_bytes()
    recorded = [row[lsb.SOURCE_KEY] for row in rows if lsb.SOURCE_KEY in row]
    assert [item["consecutive"] for item in recorded] == [1, 2, 0]


def test_live_off_leaves_requests_and_journal_untouched(tmp_path, monkeypatch, capsys):
    responses = [_length(5), _length(6), _tool_reply()]
    bodies, rows, output = _scripted_run(tmp_path, monkeypatch, capsys, switch="off", responses=responses)
    requests = [json.loads(raw) for raw in bodies]
    assert len(requests) >= 4, output.out + output.err
    assert len({r["max_tokens"] for r in requests}) == 1
    assert not any(_note_rows(r) for r in requests)
    assert not any(lsb.SOURCE_KEY in row or row.get("kind") == lsb.RAISED_EVENT for row in rows)
    assert not any("length_stop" in json.dumps(row) for row in rows)


@pytest.mark.parametrize(("name", "value"), [
    (lsb.FACTOR_ENV, "0"), (lsb.FACTOR_ENV, "5"), (lsb.FACTOR_ENV, "x"),
    (lsb.TAIL_ENV, "8001"), (lsb.TAIL_ENV, "-1"),
])
def test_runner_refuses_out_of_range_settings(monkeypatch, name, value):
    from stateframe import runner

    for other in runner.OPT_IN_SWITCHES:
        monkeypatch.delenv(other, raising=False)
    monkeypatch.setenv(name, value)
    with pytest.raises(runner.RunError, match=name):
        runner.resolve_opt_in_switches()


@pytest.mark.parametrize(("name", "value"), [
    (lsb.FACTOR_ENV, "4"), (lsb.FACTOR_ENV, "1"), (lsb.TAIL_ENV, "0"), (lsb.TAIL_ENV, "8000"),
])
def test_runner_accepts_in_range_settings(monkeypatch, name, value):
    from stateframe import runner

    for other in runner.OPT_IN_SWITCHES:
        monkeypatch.delenv(other, raising=False)
    monkeypatch.setenv(name, value)
    assert runner.resolve_opt_in_switches()[name] == value


def test_shipped_profile_turns_the_switch_on_with_the_documented_defaults():
    from stateframe import profiles

    switches = json.loads(profiles.profile_path(profiles.DEFAULT).read_bytes())["switches"]
    assert switches[lsb.MODE_ENV] == "on"
    assert switches[lsb.FACTOR_ENV] == str(lsb.DEFAULT_FACTOR)
    assert switches[lsb.TAIL_ENV] == str(lsb.DEFAULT_TAIL_CHARS)
