"""Fresh eyes: the first-done advisory review, its fail-open behavior, and its one-time wire carry."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/stateframe/engine"))

import kernel_fresh_eyes as fresh  # noqa: E402
import kernel_wire_delivery as delivery  # noqa: E402

TASK = ("Add a deadline to the client. Reject zero, negative values and booleans before sending. "
        "Keep every existing call shape working.")
ON = {fresh.SWITCH: "on"}
OFF = {fresh.SWITCH: "off"}
ROW = {"msg": TASK}


class _Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def emit(self, kind: str, **payload: object) -> None:
        self.events.append((kind, payload))

    def kinds(self) -> list[str]:
        return [kind for kind, _ in self.events]


class _Measurement:
    snapshot_id = "snap-1"

    def __init__(self) -> None:
        self.journal = _Journal()


def _sources(tmp_path: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)


def _closing(measurement, *, root, initial, environ=ON, row=ROW):
    return fresh.closing_refusal(measurement, row, root=root, initial_sources=initial, step=3,
                                 endpoint="http://model", key="k", model="m", environ=environ)


@pytest.fixture
def ask_calls(monkeypatch):
    calls: list[str] = []
    state = {"answer": "NONE", "error": None}

    def fake_ask(measurement, step, text, *, endpoint, key, model):
        calls.append(text)
        if state["error"] is not None:
            raise state["error"]
        return state["answer"]

    monkeypatch.setattr(fresh, "_ask", fake_ask)
    return calls, state


# mode

def test_mode_defaults_off_and_rejects_unknown():
    assert fresh.mode({}) == "off"
    assert fresh.mode({fresh.SWITCH: " ON "}) == "on"
    with pytest.raises(ValueError):
        fresh.mode({fresh.SWITCH: "maybe"})


# parse_items

@pytest.mark.parametrize("answer", ["NONE", "**NONE**", "None.", "- NONE", "none", "  NONE\n", "# NONE"])
def test_parse_items_none_variants_return_none(answer):
    assert fresh.parse_items(answer) is None


@pytest.mark.parametrize("answer", ["", "   ", None, 7])
def test_parse_items_empty_or_non_text_returns_none(answer):
    assert fresh.parse_items(answer) is None


def test_parse_items_keeps_real_items_and_does_not_treat_nonexistent_as_none():
    items = "1. Reject booleans in src/client.py"
    assert fresh.parse_items(items) == items
    assert fresh.parse_items("NONEXISTENT deadline handling in client.py") is not None


def test_parse_items_truncates_to_max_chars():
    answer = "x" * (fresh.MAX_ITEMS_CHARS + 500)
    assert fresh.parse_items(answer) == "x" * fresh.MAX_ITEMS_CHARS


# prompt and request text

def test_prompt_is_domain_agnostic():
    lowered = fresh.PROMPT.lower()
    assert "test" not in lowered
    assert "code" not in lowered


def test_request_text_carries_task_work_and_prompt_verbatim():
    work = "=== a.py ===\nx = 1\n"
    text = fresh.request_text(TASK, work)
    assert text == f"Request:\n{TASK}\n\nThe work:\n{work}\n\n{fresh.PROMPT}"
    assert fresh.PROMPT in text


def test_render_names_the_items_and_runs_once():
    text = fresh.render("1. Reject booleans")
    assert text.startswith("REFUSED FRESH_EYES: not done yet.")
    assert "1. Reject booleans" in text
    assert "This review runs once per run." in text


# work_text

def test_work_text_names_created_and_modified_and_deleted(tmp_path):
    _sources(tmp_path, {"pkg/a.py": "a = 2\n", "pkg/new.py": "n = 1\n"})
    initial = {"pkg/a.py": "a = 1\n", "pkg/gone.py": "g = 0\n"}
    text = fresh.work_text(tmp_path, initial)
    assert "=== pkg/a.py ===\na = 2\n" in text
    assert "=== pkg/new.py ===\nn = 1\n" in text
    assert "=== pkg/gone.py === (deleted)" in text


def test_work_text_empty_when_nothing_changed(tmp_path):
    _sources(tmp_path, {"pkg/a.py": "a = 1\n"})
    assert fresh.work_text(tmp_path, {"pkg/a.py": "a = 1\n"}) == ""


def test_work_text_empty_without_root_or_snapshot(tmp_path):
    assert fresh.work_text(None, {"a.py": "x"}) == ""
    assert fresh.work_text(tmp_path, None) == ""


def test_work_text_falls_back_to_diff_when_huge(tmp_path, monkeypatch):
    monkeypatch.setattr(fresh, "MAX_WORK_CHARS", 200)
    _sources(tmp_path, {"big.py": "line\n" * 500})
    text = fresh.work_text(tmp_path, {"big.py": "old\n"})
    assert text.startswith("(the work, as a diff against the starting state)\n")
    assert len(text.encode("utf-8")) <= 200 + len("(the work, as a diff against the starting state)\n")


# closing_refusal

def test_off_returns_none_and_never_asks(tmp_path, ask_calls):
    calls, _ = ask_calls
    measurement = _Measurement()
    _sources(tmp_path, {"a.py": "x = 2\n"})
    assert _closing(measurement, root=tmp_path, initial={"a.py": "x = 1\n"}, environ=OFF) is None
    assert calls == []
    assert measurement.journal.events == []


def test_on_none_answer_accepts_and_journals(tmp_path, ask_calls):
    calls, state = ask_calls
    state["answer"] = "NONE"
    measurement = _Measurement()
    _sources(tmp_path, {"a.py": "x = 2\n"})
    assert _closing(measurement, root=tmp_path, initial={"a.py": "x = 1\n"}) is None
    assert len(calls) == 1
    answered = [payload for kind, payload in measurement.journal.events if kind == "fresh_eyes_answered"]
    assert answered and answered[0]["none"] is True
    assert not hasattr(measurement, fresh.WIRE_TEXT)


def test_on_items_refuses_once_and_sets_wire_text(tmp_path, ask_calls):
    _, state = ask_calls
    state["answer"] = "1. Reject booleans in client.py"
    measurement = _Measurement()
    _sources(tmp_path, {"a.py": "x = 2\n"})
    refusal = _closing(measurement, root=tmp_path, initial={"a.py": "x = 1\n"})
    assert refusal is not None
    assert refusal.startswith("REFUSED FRESH_EYES")
    assert "1. Reject booleans in client.py" in refusal
    wire = getattr(measurement, fresh.WIRE_TEXT)
    assert wire == delivery.RepeatedNotice(refusal, fresh.WIRE_REQUESTS)


def test_second_done_in_same_run_is_accepted_without_asking(tmp_path, ask_calls):
    calls, state = ask_calls
    state["answer"] = "1. Something missing"
    measurement = _Measurement()
    _sources(tmp_path, {"a.py": "x = 2\n"})
    initial = {"a.py": "x = 1\n"}
    assert _closing(measurement, root=tmp_path, initial=initial) is not None
    assert _closing(measurement, root=tmp_path, initial=initial) is None
    assert len(calls) == 1


def test_ask_error_accepts_journals_and_still_marks_used(tmp_path, ask_calls):
    calls, state = ask_calls
    state["error"] = RuntimeError("provider down")
    measurement = _Measurement()
    _sources(tmp_path, {"a.py": "x = 2\n"})
    initial = {"a.py": "x = 1\n"}
    assert _closing(measurement, root=tmp_path, initial=initial) is None
    failed = [payload for kind, payload in measurement.journal.events if kind == "fresh_eyes_failed"]
    assert failed == [{"error": "RuntimeError", "dispatch": False}]
    state["error"] = None
    assert _closing(measurement, root=tmp_path, initial=initial) is None
    assert len(calls) == 1


def test_truncated_review_journals_length_failure_not_none(tmp_path, ask_calls):
    calls, state = ask_calls
    state["error"] = fresh.ReviewTruncated()
    measurement = _Measurement()
    _sources(tmp_path, {"a.py": "x = 2\n"})
    initial = {"a.py": "x = 1\n"}
    assert _closing(measurement, root=tmp_path, initial=initial) is None
    kinds = [kind for kind, _ in measurement.journal.events]
    assert "fresh_eyes_answered" not in kinds
    failed = [payload for kind, payload in measurement.journal.events if kind == "fresh_eyes_failed"]
    assert failed == [{"error": "ReviewTruncated", "reason": "length_no_answer", "dispatch": False}]
    assert len(calls) == 1


@pytest.mark.parametrize("choice", [
    {"message": {"content": "", "reasoning_content": "long thinking"}, "finish_reason": "length"},
    {"message": {"content": None}, "finish_reason": "length"},
    {"message": {"content": "  \n"}, "finish_reason": "length"},
])
def test_answer_text_empty_at_length_limit_raises(choice):
    with pytest.raises(fresh.ReviewTruncated):
        fresh.answer_text(choice)


@pytest.mark.parametrize("choice, expected", [
    ({"message": {"content": "NONE"}, "finish_reason": "stop"}, "NONE"),
    ({"message": {"content": "1. item"}, "finish_reason": "length"}, "1. item"),
    ({"message": {"content": ""}, "finish_reason": "stop"}, ""),
    (None, ""),
])
def test_answer_text_returns_content_otherwise(choice, expected):
    assert fresh.answer_text(choice) == expected


def test_answer_budget_leaves_room_for_reasoning_before_the_answer():
    # A measured review on a real task spent ~6.8k tokens (mostly reasoning) before answering.
    assert fresh.MAX_ANSWER_TOKENS >= 12000


def test_nothing_changed_skips_with_no_work(tmp_path, ask_calls):
    calls, _ = ask_calls
    measurement = _Measurement()
    _sources(tmp_path, {"a.py": "x = 1\n"})
    assert _closing(measurement, root=tmp_path, initial={"a.py": "x = 1\n"}) is None
    assert calls == []
    assert measurement.journal.events == [
        ("fresh_eyes_skipped", {"reason": "no_work", "dispatch": False})]


def test_blank_task_skips_with_no_task(tmp_path, ask_calls):
    calls, _ = ask_calls
    measurement = _Measurement()
    assert _closing(measurement, root=tmp_path, initial={"a.py": "x"}, row={"msg": "  "}) is None
    assert calls == []
    assert measurement.journal.events == [
        ("fresh_eyes_skipped", {"reason": "no_task", "dispatch": False})]


def test_fresh_eyes_carries_two_complete_notices_without_duplication(tmp_path, ask_calls, monkeypatch):
    monkeypatch.setattr(delivery, "_CARRIED", {})
    monkeypatch.setattr(delivery, "_CARRY", [])
    monkeypatch.setattr(delivery, "_REQUEST_CONTENT", {})
    _, state = ask_calls
    state["answer"] = "1. Reject booleans in client.py"
    measurement = _Measurement()
    _sources(tmp_path, {"a.py": "x = 2\n"})
    text = _closing(measurement, root=tmp_path, initial={"a.py": "x = 1\n"})
    assert text is not None
    notice = getattr(measurement, fresh.WIRE_TEXT)
    suffix = {"role": "user", "content": "Newest user turn"}

    def submit(request_id, *, existing=(), shed=0):
        notice.queue("fresh_eyes", request_id=request_id, journal=measurement.journal)
        messages = [suffix, *existing]
        delivery.append_carried(messages, request_id=request_id, call_purpose="ORDINARY",
                                newest_suffix=[suffix], shed=shed)
        wire = json.dumps({"messages": messages}).encode()
        delivery.settle(wire, request_id=request_id, call_purpose="ORDINARY",
                        journal=measurement.journal, submitted=True)
        return messages

    assert submit("shed", shed=1) == [suffix]
    assert notice.remaining == fresh.WIRE_REQUESTS
    assert submit("r1") == [{"role": "user", "content": text}, suffix]
    # The complete refusal can already be in the latest tool exchange.
    reply = {"role": "tool", "content": "Receipt:\n" + text}
    assert submit("r2", existing=[reply]) == [suffix, reply]
    assert submit("r3") == [suffix]
    assert notice.remaining == 0
    on_wire = [payload for kind, payload in measurement.journal.events if kind == "fresh_eyes_on_wire"]
    assert [(event["request_id"], event["remaining"]) for event in on_wire] == [("r1", 1), ("r2", 0)]


# wiring

def test_react_repair_calls_closing_refusal_on_done():
    source = (ROOT / "src/stateframe/engine/probes/react_repair.py").read_text()
    assert "kernel_fresh_eyes import closing_refusal" in source


def test_final_wire_allocation_carries_fresh_eyes():
    source = (ROOT / "src/stateframe/engine/kernel_final_wire_allocation.py").read_text()
    assert "kernel_fresh_eyes" in source


def test_fresh_eyes_is_auxiliary_request_kind():
    import kernel_request_kind

    assert "fresh_eyes" in kernel_request_kind.AUXILIARY
