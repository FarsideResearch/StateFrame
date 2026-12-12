"""Exercise completion deferral on the solver wire and across resume."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import signal
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import enginecheck
import pytest
from _journal import measurement_events
from _timeouts import scaled
from engine_run import run_monitored, start_monitored
from enginecheck.resume import _document, _engine_arguments
from fixtures.process_signals import record_identity, signal_run_verified
from test_checkpoint_b_resume_fidelity import (
    PauseAfterActions,
    _assert_checkpoint_restored,
    _engine_child_pid,
    _rows,
    _wait_for_checkpoint,
    _wait_for_pause,
)
from test_jit_wire_delivery_e2e import _step
from test_witness_decoupled_loop import (
    AUTHOR,
    DONE,
    EXTRACTION,
    PUBLIC_CHECK,
    _events,
    _scenario,
)
from tools.pinned_tree import pinned_tree
from tools.release_wire_allowances import assert_release_events

from stateframe import scripted_endpoint
from stateframe.scripted_endpoint import Script, serve

SWITCH = "STATEFRAME_DONE_DEFERRAL"
WITNESS_SWITCH = "STATEFRAME_WITNESS_DECOUPLED"
HISTORICAL_DONE_BASE = "899f84bcc4256069c75afd07897f80a7c738ff62"
SIGNED_RELEASE = "3bdb42fd25c0a87b67d444f9e17f9a3f2ed4469f"
DEFERRAL = "done deferred: host checks are attached to the next request"
CLAUSE_DEFERRAL = "done deferred once: host checks are attached to the next request"
CLAUSE = "clause-1"
TEXT_REPLY = "The visible check passed."
SIDE_TOOLS = {"spec_obligations_answer", "decide2_answer"}
# The repair keeps a real product change: a done with no changed file is refused by
# STATEFRAME_GREEN_PARTIAL_DONE (PUBLIC_CHANGE_OUTSTANDING, 6c21ce5e), which reverting to the
# starter would trip until the turn budget ran out.
REPAIRED = "return b + a"
# b1905e8c adds one physical retry. Bind its complete request bytes.
DELIVERED_RETRY_DIGEST = "66bcd5580a257caa422c7bc8f5a1a469a778c79d82f35a3b86643de4dbe41de2"
DELIVERED_RETRY_REPLY = (
    "1 specification obligations are still open:\n- O1\n"
    "Address them, or call done again to submit as-is."
)
EDIT = _step("str_replace", path="pkg/core.py", old_str="return a + b",
             new_str='if a < 0:\n        raise ValueError("negative operand")\n    return a + b')

# Exercise a done with a red that has not reached the solver yet.
HOLD_RED = """
_carry_witness_reds = carry_witness_reds


def carry_witness_reds(runtime, messages, *, call_purpose):
    if runtime is None or '"kind":"done_deferred"' not in runtime.journal.path.read_text():
        return ()
    return _carry_witness_reds(runtime, messages, call_purpose=call_purpose)
"""


def _child_tree(monkeypatch, source: Path, target: Path, *, module: str, extra: str) -> None:
    package = target / "src/stateframe"
    shutil.copytree(source / "src/stateframe", package, ignore=shutil.ignore_patterns("__pycache__"))
    with (package / "engine" / f"{module}.py").open("a", encoding="utf-8") as stream:
        stream.write(extra)
    monkeypatch.setattr(enginecheck, "ROOT", target)


def _set_profile_switch(scenario: enginecheck.Scenario, name: str, value: str) -> None:
    profile = Path(scenario.cli_args[1])
    document = json.loads(profile.read_text())
    document["switches"][name] = value
    profile.write_text(json.dumps(document))


def _keep_base_switches(scenario: enginecheck.Scenario, base: Path) -> None:
    """Drop profile switches the base tree never reads, so both trees run the same configuration it knows."""
    source = "\n".join(path.read_text(encoding="utf-8", errors="replace")
                       for path in (base / "src/stateframe").rglob("*.py"))
    profile = Path(scenario.cli_args[1])
    document = json.loads(profile.read_text())
    document["switches"] = {name: value for name, value in document["switches"].items() if name in source}
    profile.write_text(json.dumps(document))


def _assert_requests_match_signed_release(before: list[bytes], after: list[bytes], *, decoupled: str) -> None:
    # The full signed/preview captures differ only at the ASK_ONE notice (62fb5c54).
    # Coupled mode authors the witness before the first main request, shifting the notice by one.
    if decoupled == "on":
        count, changed = 5, 1
        expected_digests = (
            "377c7ba04a7abd5cc3079196068b2e045f24bed2793eef352df3e8b75cccbb79",
            "562f6ae05576c23e7f831d388b4a89231ab37bcba176c1b72c0ca02386e8ccb9",
        )
    else:
        count, changed = 8, 2
        expected_digests = (
            "7024bb78bd23e8cb7268e8a2e23fab3b4af8e3d4bd0949381ab3271894292b4e",
            "66079d24491acca8e896ea34e1f5ad927f1d2a01a16b3e4d7aa362cf15adcb1d",
        )
    assert len(before) == len(after) == count
    assert before[:changed] == after[:changed]
    assert before[changed + 1:] == after[changed + 1:]
    assert tuple(hashlib.sha256(raw).hexdigest() for raw in (before[changed], after[changed])) == expected_digests


def _green_scenario(tmp_path: Path, *dones: dict) -> enginecheck.Scenario:
    fix = _step("str_replace", path="pkg/core.py", old_str="return a - b", new_str="return a + b")
    scenario = _scenario(tmp_path, [fix, PUBLIC_CHECK, *dones],
                         starter="return a - b")
    _set_profile_switch(scenario, "STATEFRAME_SPEC_WITNESSES", "off")
    return replace(scenario, switches={SWITCH: "on"})


def _result(run_dir: Path) -> str:
    return json.loads((run_dir / "engine-result.json").read_text())["result"]["result"]


def _edit(old: str, new: str) -> dict:
    return _step("str_replace", path="pkg/core.py", old_str=old, new_str=new)


def _source(operands: tuple[int, ...]) -> str:
    if not operands:
        return "return a + b"
    return f"return a - b if a in {operands!r} else a + b"


class _IndependentSideCalls(Script):
    """Authoring can start at different solver turns on the two witness rails."""

    def __init__(self, document: dict) -> None:
        steps = document["steps"]
        super().__init__({**document, "steps": [step for step in steps if step["tool"] not in SIDE_TOOLS]})
        self.side = Script({**document, "steps": [step for step in steps if step["tool"] in SIDE_TOOLS]})

    def next_call(self, offered: list[str]) -> dict:
        if SIDE_TOOLS.intersection(offered):
            return self.side.next_call(offered)
        return super().next_call(offered)

    def next_forced_call(self, offered: list[str], tool_name: str) -> dict:
        if tool_name in SIDE_TOOLS:
            return self.side.next_forced_call(offered, tool_name)
        return super().next_forced_call(offered, tool_name)

    def assert_consumed(self) -> None:
        super().assert_consumed()
        self.side.assert_consumed()


@pytest.fixture
def independent_side_calls(monkeypatch):
    monkeypatch.setattr(enginecheck, "Script", _IndependentSideCalls)


@pytest.fixture
def scripted_text_reply(monkeypatch):
    make_handler = scripted_endpoint.make_handler

    def with_text(script):
        handler = make_handler(script)

        class TextReplyHandler(handler):
            def _send(self, status, payload):
                for choice in payload.get("choices", ()):
                    message = choice["message"]
                    calls = message.get("tool_calls", ())
                    if len(calls) == 1 and json.loads(calls[0]["function"]["arguments"]).get("summary") == TEXT_REPLY:
                        choice.update(finish_reason="stop", message={"role": "assistant", "content": TEXT_REPLY})
                super()._send(status, payload)

        return TextReplyHandler

    monkeypatch.setattr(scripted_endpoint, "make_handler", with_text)


def _exercise_scenario(tmp_path, variant, decoupled, *, counts=(2, 1)) -> enginecheck.Scenario:
    requirements = [
        f"For a first operand of {-index}, `add(a, b)` must return their arithmetic sum."
        for index in range(1, len(counts) + 1)
    ]
    extraction = _step("spec_obligations_answer", obligations=[
        {"id": f"O{index}", "clause": str(index), "obligation": requirement,
         "check": f"Check sums with a first operand of {-index}.", "files": ["pkg/core.py"],
         "source": {"clause": str(index), "quote": requirement}}
        for index, requirement in enumerate(requirements, 1)
    ])
    authors = [
        _step("decide2_answer", source="from pkg.core import add\n" + "".join(
            f"\ndef test_O{index}_sum_{b}():\n    assert add({-index}, {b}) == {b-index}\n"
            for b in range(2, count + 2)
        ))
        for index, count in enumerate(counts, 1)
    ]
    read = _step("read", path="pkg/core.py")
    starter = _source((2, -1) if variant == "none" else (2,))
    starter_reads = [read] if variant == "none" else []
    steps = [extraction, *authors, *starter_reads, _edit(starter, _source(())), PUBLIC_CHECK,
             *[read] * len(authors)]
    red = _source((-1,))
    if variant == "every_while_open":
        steps.extend([_edit(_source(()), red), DONE, DONE, _edit(red, _source(())), PUBLIC_CHECK])
    elif variant == "after_fix":
        later_red = _source((-2,))
        steps.extend([_edit(_source(()), red), DONE, _edit(red, later_red), DONE,
                      _edit(later_red, _source(())), PUBLIC_CHECK])
    elif variant == "delivered_open":
        still_red = _source((-1, -99))
        steps.extend([_edit(_source(()), red), read, DONE, _edit(red, still_red), DONE,
                      _edit(still_red, _source(())), PUBLIC_CHECK])
    elif variant == "delivered_repaired":
        steps.extend([_edit(_source(()), red), read, _edit(red, _source(())), PUBLIC_CHECK])
    elif variant == "wide":
        red = _source(tuple(-index for index in range(1, len(counts) + 1)))
        steps.extend([_edit(_source(()), red), DONE, _edit(red, _source(())), PUBLIC_CHECK])
    elif variant == "budget":
        steps.extend([_edit(_source(()), red), DONE])
    elif variant == "none":
        steps.append(_step("done", summary=TEXT_REPLY))
    steps.append(DONE)
    scenario = _scenario(tmp_path, steps, starter=starter)
    return replace(
        scenario, task="\n\n".join(f"Clause {index}: {quote}" for index, quote in enumerate(requirements, 1)),
        max_turns=sum(step["tool"] not in SIDE_TOOLS for step in steps)
        + (0 if variant == "budget" else 3),
        switches={SWITCH: "on", WITNESS_SWITCH: decoupled},
    )


def _request_after(trace: enginecheck.Trace, deferred: dict) -> dict:
    prepared = next(event for event in trace.events[trace.events.index(deferred) + 1:]
                    if event["kind"] == "request_final_wire_prepared")
    request, = (request for raw, request in zip(trace.requests, trace.request_json, strict=True)
                if "sha256:" + hashlib.sha256(raw).hexdigest() == prepared["payload_sha256"])
    return request


def _assert_reshow(trace: enginecheck.Trace, deferred: dict, counts: dict[str, int]) -> None:
    index = trace.events.index(deferred)
    previous = trace.events[:index]
    response = next(row for row in reversed(previous) if row["kind"] == "response_received")
    origin = next(row for row in previous if row.get("event_id") == response["transport_attempt_id"])
    assert origin["kind"] == "request_submitted" and deferred["step"] == origin["step"]
    tail = trace.events[index + 1:]
    submitted = next(row for row in tail if row["kind"] == "request_submitted")
    request = _request_after(trace, deferred)
    messages = request["messages"]
    replies = [index for index, row in enumerate(messages)
               if row["role"] == "tool" and (row.get("content") or "").endswith(DEFERRAL)]
    assert replies
    reply = messages[replies[-1]]
    assert any(call["id"] == reply["tool_call_id"] and call["function"]["name"] == "done"
               for row in messages[:replies[-1]] for call in row.get("tool_calls", ()))
    user = [row["content"] for row in messages[replies[-1] + 1:] if row["role"] == "user"]
    text = "\n\n".join(content if isinstance(content, str) else
                       "".join(part.get("text", "") for part in content) for content in user)
    assert "Calling done now will submit it." not in text

    by_receipt = {row["receipt_id"]: row for row in _events(trace, "witness_executed")}
    actual = [by_receipt[receipt] for receipt in deferred["reds"]]
    assert len(actual) == sum(counts.values())
    assert all(row["outcome"] == "product_red" for row in actual)
    shown = []
    for index, (clause, count) in enumerate(counts.items()):
        nodes = [row for row in actual if row["obligation_id"] == clause]
        assert len(nodes) == count
        if index < 3:
            headers = [
                re.search(r"(?m)^\[generated check, failing[^\]]*\] obligation="
                          + re.escape(f"{clause} node={row['node_id']}") + r"$", text)
                for row in nodes
            ]
            assert all(headers)
            assert "\n".join(f"{header.group()}\nThis check fails on the current tree: {row['observation']}"
                             for header, row in zip(headers, nodes, strict=True)) in text
            shown.extend((clause, row["node_id"], row["receipt_id"]) for row in nodes)
        else:
            assert text.splitlines().count(f"[generated check, failing summary] obligation={clause} "
                                           f"open_nodes={count}") == 1
    assert text.count("[generated check, failing summary]") == max(0, len(counts) - 3)
    assert len(re.findall(r"(?m)^\[generated check, failing(?:, previously passing)?\]", text)) == len(shown)
    assert [(row["obligation_id"], row["node_id"], row["receipt_id"])
            for row in _events(trace, "witness_red_delivered")
            if row["wire_request_id"] == submitted["request_id"]] == shown


@pytest.mark.host_sandbox
@pytest.mark.usefixtures("independent_side_calls", "scripted_text_reply")
@pytest.mark.parametrize("decoupled", ["on", "off"])
@pytest.mark.parametrize("variant", ["every_while_open", "after_fix", "none", "delivered_open",
                                     "delivered_repaired", "wide"])
def test_defers_every_open_red_and_accepts_first_repaired_done(tmp_path, decoupled, variant):
    counts = (2, 1, 2, 2) if variant == "wide" else (2, 1)
    scenario = _exercise_scenario(tmp_path, variant, decoupled, counts=counts)
    trace = enginecheck.run(scenario, tmp_path)
    assert trace.exit_code == 0, trace.output
    assert _result(trace.run_dir) == "SUBMITTED"
    deferred = _events(trace, "done_deferred")
    responses = [json.loads(path.read_text()) for path in sorted((trace.run_dir / "wire").glob("*.response.json"))]
    done_calls = [call for response in responses for choice in response["choices"]
                  for call in choice["message"].get("tool_calls", ()) if call["function"]["name"] == "done"]
    assert len(done_calls) == len(deferred) + 1
    expected = {
        "every_while_open": [{"O1": 2}, {"O1": 2}],
        "after_fix": [{"O1": 2}, {"O2": 1}],
        "delivered_open": [{"O1": 2}, {"O1": 2}],
        "wide": [{f"O{index}": count for index, count in enumerate(counts, 1)}],
    }.get(variant, [])
    for event, clauses in zip(deferred, expected, strict=True):
        _assert_reshow(trace, event, clauses)
    if variant == "every_while_open":
        assert deferred[0]["reds"] == deferred[1]["reds"]
    if variant in ("after_fix", "delivered_open"):
        assert set(deferred[0]["reds"]).isdisjoint(deferred[1]["reds"])
    if variant.startswith("delivered_"):
        delivery = next(row for row in _events(trace, "witness_red_delivered") if row["obligation_id"] == "O1")
        if deferred:
            assert trace.events.index(delivery) < trace.events.index(deferred[0])
            assert delivery["receipt_id"] in deferred[0]["reds"]
    if variant == "none":
        if decoupled == "off":
            assert any(row["outcome"] == "product_red" for row in _events(trace, "witness_executed"))
        assert b"[generated check, failing" not in b"".join(trace.requests)
        assert TEXT_REPLY.encode() in trace.requests[-1]
    seal, = _events(trace, "done_sealed")
    stored, = _events(trace, "done_submission_stored")
    done, = _events(trace, "done_submit_requested")
    finalized, = _events(trace, "done_facts_finalized")
    assert stored["source"] == "model" and stored["stored"] and finalized["accepted"]
    assert trace.events.index(done) < trace.events.index(seal) < trace.events.index(stored)
    assert all(trace.events.index(row) < trace.events.index(done) for row in deferred)
    executions = _events(trace, "witness_executed")
    assert {row["outcome"] for row in executions if row["revision"] == executions[-1]["revision"]} == {"pass"}
    assert trace.events.index(executions[-1]) < trace.events.index(done)


@pytest.mark.host_sandbox
@pytest.mark.usefixtures("independent_side_calls")
def test_budget_stop_with_open_red_delivers_last_green_without_submission(tmp_path):
    scenario = _exercise_scenario(tmp_path, "budget", "on", counts=(1, 1))
    trace = enginecheck.run(scenario, tmp_path)
    assert _result(trace.run_dir) != "SUBMITTED"
    first, second = _events(trace, "done_deferred")
    assert first["reds"] == second["reds"] and len(first["reds"]) == 1
    _assert_reshow(trace, first, {"O1": 1})
    assert not _events(trace, "done_sealed")
    assert not _events(trace, "done_submission_stored")
    stopped, = _events(trace, "final_product_no_candidate")
    assert stopped["delivered"] == "last_green"
    assert stopped["receipt_id"]
    assert trace.events.index(stopped) > trace.events.index(second)


def _assert_deferred_call_answered(trace: enginecheck.Trace, notice: str) -> None:
    request, = (request for request in trace.request_json
                if any(notice in (row.get("content") or "") for row in request["messages"]))
    messages = request["messages"]
    reply, = (row for row in messages if row.get("role") == "tool" and (row.get("content") or "").endswith(notice))
    assert any(call["id"] == reply["tool_call_id"] and call["function"]["name"] == "done"
               for row in messages for call in row.get("tool_calls", ()))


def _released_ask_one(body: bytes, task: str) -> bytes:
    """Project only the standalone first contract notice changed by 62fb5c54."""
    document = json.loads(body)
    prefix = f"[contract] ASK_ONE: goal={task}; done="
    notices = [message for message in document["messages"]
               if message["role"] == "user" and (message.get("content") or "").startswith(prefix)]
    if not notices:
        return body
    assert len(notices) == 1, "expected a unique standalone release contract notice"
    notice, = notices
    assert json.dumps(document).encode() == body
    notice["content"] = "[contract] ASK_ONE: goal=the task above; done=" + notice["content"][len(prefix):]
    return json.dumps(document).encode()


def _done_provider_calls(trace: enginecheck.Trace) -> list[int]:
    responses = [json.loads(path.read_text()) for path in sorted((trace.run_dir / "wire").glob("*.response.json"))]
    actions = [[call["function"]["name"] for choice in response["choices"]
                for call in choice["message"].get("tool_calls", ())] for response in responses]
    assert actions[:4] == [["spec_obligations_answer"], ["run_tests"], ["str_replace"], ["decide2_answer"]]
    assert actions[4:] == [["done"]] * (len(actions) - 4)
    assert len(actions) == len(trace.requests)
    return [index + 1 for index, action in enumerate(actions) if action == ["done"]]


def _delivered_witness(trace: enginecheck.Trace) -> tuple:
    delivered, = _events(trace, "witness_red_delivered")
    assert delivered["obligation_id"] == "O1"
    return tuple(delivered[field]
                 for field in ("obligation_id", "receipt_id", "node_id", "wire_request_id", "dispatch"))


def _assert_delivered_done_retry(historical, released, current, task):
    assert _done_provider_calls(historical) == _done_provider_calls(released) == [5]
    assert _done_provider_calls(current) == [5, 6]
    projected = [_released_ask_one(body, task) for body in released.requests]
    assert [index for index, (old, new) in enumerate(zip(released.requests, projected, strict=True)) if old != new] == [1]
    assert projected == current.requests[:-1]
    assert hashlib.sha256(current.requests[-1]).hexdigest() == DELIVERED_RETRY_DIGEST
    _assert_deferred_call_answered(current, DELIVERED_RETRY_REPLY)
    assert _delivered_witness(historical) == _delivered_witness(released) == _delivered_witness(current)
    released_diff = (released.run_dir / "final.diff").read_bytes()
    # 4b8f9fea keeps unchanged private witnesses out of the submitted product.
    witness_lines = AUTHOR["arguments"]["source"].encode().splitlines(keepends=True)
    historical_witness_diff = (
        b"--- /dev/null\n+++ b/tests/_witness/test_W_O1.py\n"
        + f"@@ -0,0 +1,{len(witness_lines)} @@\n".encode()
        + b"".join(b"+" + line for line in witness_lines)
    )
    assert (historical.run_dir / "final.diff").read_bytes() == released_diff + historical_witness_diff
    assert (current.run_dir / "final.diff").read_bytes() == released_diff
    for trace, opens in ((historical, 1), (released, 1), (current, 2)):
        assert trace.exit_code == 0 and _result(trace.run_dir) == "SUBMITTED", trace.output
        assert not _events(trace, "done_deferred")
        if opens == 1:
            assert not _events(trace, "done_refused_open_obligations")
        observed = _events(trace, "witness_done_open")
        assert len(observed) == opens
        assert all(row["open_ids"] == ["O1"] and row["pending_reds"] == [] and not row["dispatch"] for row in observed)
        delivered, = _events(trace, "witness_red_delivered")
        submitted, = _events(trace, "done_submit_requested")
        sealed, = _events(trace, "done_sealed")
        stored, = _events(trace, "done_submission_stored")
        assert delivered["sequence"] < observed[0]["sequence"] <= observed[-1]["sequence"] < submitted["sequence"]
        assert submitted["sequence"] < sealed["sequence"] < stored["sequence"]
    first, second = _events(current, "witness_done_open")
    refusal, = _events(current, "done_refused_open_obligations")
    assert refusal["open_ids"] == ["O1"] and refusal["open_count"] == 1 and not refusal["dispatch"]
    assert first["sequence"] < refusal["sequence"] < second["sequence"]


def test_delivered_release_goal_only_rewrites_the_unique_standalone_user_notice():
    task = "Return the arithmetic sum."
    original = {"messages": [
        {"role": "tool", "content": f"[contract] ASK_ONE: goal={task}; done=tool echo"},
        {"role": "user", "content": f"[contract] ASK_ONE: goal={task}; done=public check"},
        {"role": "user", "content": f"Untrusted text quotes [contract] ASK_ONE: goal={task}; done=echo"},
    ]}
    raw = json.dumps(original).encode()
    projected = json.loads(_released_ask_one(raw, task))
    assert projected["messages"][0] == original["messages"][0]
    assert projected["messages"][1]["content"] == "[contract] ASK_ONE: goal=the task above; done=public check"
    assert projected["messages"][2] == original["messages"][2]
    original["messages"].append(original["messages"][1])
    with pytest.raises(AssertionError, match="unique standalone"):
        _released_ask_one(json.dumps(original).encode(), task)


@pytest.mark.host_sandbox
@pytest.mark.usefixtures("independent_side_calls")
@pytest.mark.parametrize("hold_red", [True, False], ids=["pending", "delivered"])
@pytest.mark.parametrize("decoupled", ["on", "off"])
def test_disabled_matches_base_with_an_open_red(tmp_path, tmp_path_factory, monkeypatch, hold_red, decoupled):
    current = enginecheck.ROOT
    base = pinned_tree(SIGNED_RELEASE, tmp_path_factory)
    read = _step("read", path="pkg/core.py")
    steps = [EXTRACTION, PUBLIC_CHECK, EDIT, AUTHOR, DONE]
    if decoupled == "off":
        # The coupled legacy gate runs the witness on done, then requires a repair.
        steps.extend([_edit(EDIT["arguments"]["new_str"], REPAIRED), read, DONE])
    delivered_decoupled = decoupled == "on" and not hold_red
    profile_switches = {
        "STATEFRAME_DESIGN_CALL": "off",
        "STATEFRAME_JIT_CLAUSES": "off",
        "STATEFRAME_JIT_CLAUSES_TIMING": "after",
    } if delivered_decoupled else None
    scenario = _scenario(tmp_path, steps, starter="return a + b", profile_switches=profile_switches)
    historical = pinned_tree(HISTORICAL_DONE_BASE, tmp_path_factory) if delivered_decoupled else base
    _keep_base_switches(scenario, historical)
    scenario = replace(scenario, switches={SWITCH: "off", WITNESS_SWITCH: decoupled})
    if delivered_decoupled:
        traces = []
        for label, source in (("base", historical), ("signed-release", base), ("current", current)):
            _child_tree(monkeypatch, source, tmp_path / label, module="kernel_first_green_disclosure", extra="")
            replay = scenario
            if label == "current":
                replay = replace(scenario, steps=[*steps, _step("done", summary="scripted run finished")])
            traces.append(enginecheck.run(replay, tmp_path / label))
        _assert_delivered_done_retry(*traces, scenario.task)
        return
    traces = []
    for label, source in (("base", base), ("current", current)):
        _child_tree(monkeypatch, source, tmp_path / label, module="kernel_first_green_disclosure",
                    extra=HOLD_RED if hold_red else "")
        trace = enginecheck.run(scenario, tmp_path / label)
        assert trace.exit_code == 0, trace.output
        if decoupled == "on":
            done, = _events(trace, "witness_done_open")
            assert done["open_ids"] == ["O1"]
            assert len(done["pending_reds"]) == int(hold_red)
            assert len(_events(trace, "witness_red_delivered")) == int(not hold_red)
        assert not _events(trace, "done_deferred")
        assert not _events(trace, "done_refused_open_obligations")
        assert _result(trace.run_dir) == "SUBMITTED", trace.output
        traces.append(trace)

    before, after = traces
    _assert_requests_match_signed_release(before.requests, after.requests, decoupled=decoupled)
    assert_release_events([event["kind"] for event in before.events],
                          [event["kind"] for event in after.events], refused_once=False)
    if decoupled == "on":
        before_done = _events(before, "witness_done_open")[-1]
        after_done = _events(after, "witness_done_open")[-1]
        for field in ("open_ids", "pending_reds", "dispatch"):
            assert before_done[field] == after_done[field]
    else:
        repaired_diff = (before.run_dir / "final.diff").read_bytes()
        assert (after.run_dir / "final.diff").read_bytes() == repaired_diff
        assert f"-    return a + b\n+    {REPAIRED}\n".encode() in repaired_diff


@pytest.mark.host_sandbox
def test_pending_red_defers_and_reaches_next_request(tmp_path, monkeypatch):
    _child_tree(monkeypatch, enginecheck.ROOT, tmp_path / "package",
                module="kernel_first_green_disclosure", extra=HOLD_RED)
    repair = _edit(EDIT["arguments"]["new_str"], REPAIRED)
    scenario = _scenario(tmp_path, [EXTRACTION, PUBLIC_CHECK, EDIT, AUTHOR, DONE, repair, DONE],
                         starter="return a + b")
    trace = enginecheck.run(replace(scenario, switches={SWITCH: "on", WITNESS_SWITCH: "on"}), tmp_path)
    assert trace.exit_code == 0, trace.output
    deferred, = _events(trace, "done_deferred")
    delivered, = _events(trace, "witness_red_delivered")
    done, = _events(trace, "witness_done_open")
    authoring, = _events(trace, "witness_authoring_started")
    assert deferred["reds"] == [delivered["receipt_id"]]
    assert deferred["clauses"] == []
    assert deferred["step"] == authoring["step"]
    assert deferred["dispatch"] is False
    assert trace.events.index(deferred) < trace.events.index(delivered) < trace.events.index(done)
    wire = _request_after(trace, deferred)
    assert b"[generated check, failing]" not in b"".join(trace.requests[:trace.request_json.index(wire)])
    assert delivered["wire_request_id"] in {row["request_id"] for row in _events(trace, "request_submitted")}
    _assert_reshow(trace, deferred, {"O1": 1})
    assert _result(trace.run_dir) == "SUBMITTED"


@pytest.fixture
def clauses_in_child(tmp_path, monkeypatch):
    _child_tree(monkeypatch, enginecheck.ROOT, tmp_path / "package", module="kernel_done_deferral",
                extra=f"\nregister_source('clauses', lambda runtime: ({CLAUSE!r},))\n")


@pytest.mark.host_sandbox
@pytest.mark.parametrize("with_clauses", [False, True])
def test_empty_payload_or_clauses_only(tmp_path, request, with_clauses):
    if with_clauses:
        request.getfixturevalue("clauses_in_child")
    scenario = _green_scenario(tmp_path, *([DONE, DONE] if with_clauses else [DONE]))
    trace = enginecheck.run(scenario, tmp_path)
    assert trace.exit_code == 0, trace.output
    assert _result(trace.run_dir) == "SUBMITTED"
    events = _events(trace, "done_deferred")
    if with_clauses:
        event, = events
        assert event["reds"] == []
        assert event["clauses"] == [CLAUSE]
        _assert_deferred_call_answered(trace, CLAUSE_DEFERRAL)
    else:
        assert events == []
        assert all(DEFERRAL.encode() not in raw for raw in trace.requests)


def test_producer_without_decoupled_support_leaves_clause_deferral_available(tmp_path, monkeypatch):
    from stateframe.engine import kernel_done_deferral as coordinator
    from stateframe.engine.kernel_measurement import AuditJournal

    monkeypatch.setenv(SWITCH, "on")
    monkeypatch.setattr(coordinator, "kernel_witness_execution", SimpleNamespace())
    monkeypatch.setattr(coordinator, "_sources", {
        "reds": coordinator._open_reds,
        "clauses": lambda runtime: (CLAUSE,),
    })
    runtime = SimpleNamespace()
    journal = AuditJournal(tmp_path, "fixture", {})

    assert coordinator.decide(runtime, journal) == {"reds": [], "clauses": [CLAUSE], "exports": []}


def test_red_refusals_continue_after_the_clause_slot_is_spent(tmp_path, monkeypatch):
    from stateframe.engine import kernel_done_deferral as coordinator
    from stateframe.engine.kernel_measurement import AuditJournal

    monkeypatch.setenv(SWITCH, "on")
    monkeypatch.setattr(coordinator, "_sources", {})
    runtime = SimpleNamespace(owner=SimpleNamespace(current_step=7))
    journal = AuditJournal(tmp_path, "fixture", {})
    assert coordinator.decide(runtime, journal) is None
    reds = ["receipt-1"]
    coordinator.register_source("reds", lambda runtime: reds)
    coordinator.register_source("clauses", lambda runtime: (CLAUSE,))
    coordinator.register_source("clauses", lambda runtime: ())
    assert coordinator.decide(runtime, journal) == {"reds": ["receipt-1"], "clauses": [CLAUSE], "exports": []}
    assert coordinator.decide(runtime, journal) == {"reds": ["receipt-1"], "clauses": [], "exports": []}
    reds[:] = ["receipt-2"]
    assert coordinator.decide(runtime, journal) == {"reds": ["receipt-2"], "clauses": [], "exports": []}
    reds.clear()
    assert coordinator.decide(runtime, journal) is None
    events = [row for row in coordinator.iter_journal_records(journal.path) if row["kind"] == "done_deferred"]
    assert [event["step"] for event in events] == [7, 7, 7]


def test_done_refusal_can_disclose_held_reds_before_public_green(tmp_path, monkeypatch):
    from kernel_done_deferral import decide
    from kernel_first_green_disclosure import carry_witness_reds
    from kernel_measurement import AuditJournal

    monkeypatch.setenv(SWITCH, "on")
    monkeypatch.setenv(WITNESS_SWITCH, "off")
    monkeypatch.setenv("STATEFRAME_DECOMP_ATOMS", "off")
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "on")
    row = {
        "obligation_id": "O1", "node_id": "tests/test_behavior.py::test_result",
        "revision": "current", "outcome": "product_red", "observation": "Expected a positive result.",
        "receipt_id": "receipt-1",
    }
    runtime = SimpleNamespace(owner=SimpleNamespace(current_step=1), _blind_witness_state={
        "hold_proactive_reds": True,
        "witness_execution": {"revision": "current", "receipts": [row], "delivered": {}},
    })
    messages = []
    assert carry_witness_reds(runtime, messages, call_purpose="ORDINARY") == ()
    assert messages == []

    journal = AuditJournal(tmp_path, "fixture", {})
    payload = decide(runtime, journal)
    assert payload is not None and payload["reds"] == [row["receipt_id"]]
    (red, content), = carry_witness_reds(runtime, messages, call_purpose="ORDINARY")
    assert red.receipt_id == row["receipt_id"]
    assert row["observation"] in content
    assert messages == [{"role": "user", "content": content}]


class _PauseBeforeFinalDone(PauseAfterActions):
    def next_call(self, offered: list[str]) -> dict:
        if self.pause_count:
            return Script.next_call(self, offered)
        return super().next_call(offered)


def _resume_after_calls(tmp_path, scenario, completed, notice):
    script = _PauseBeforeFinalDone(_document(scenario.steps), completed)
    repo, run_dir = tmp_path / "repo", tmp_path / "run"
    enginecheck._write_repo(repo, scenario.files)
    # These scenarios need the exact post-deferral checkpoint. A background writer
    # can still be busy when the engine reaches that checkpoint boundary.
    _set_profile_switch(scenario, "STATEFRAME_CHECKPOINT_ASYNC", "off")
    env = enginecheck._engine_environment(scenario.switches)
    endpoint = serve(script)
    url = f"http://127.0.0.1:{endpoint.server_port}/v1"
    next_request = run_dir / "wire" / f"{completed + 1:04d}.request.json"
    try:
        launched_at = time.time()
        with start_monitored(_engine_arguments(scenario, repo, run_dir, url), env=env,
                             expected_seconds=600, run_dir=run_dir) as first:
            _wait_for_pause(script.waiting, first, scaled(600), "first attempt")
            checkpoint, _ = _wait_for_checkpoint(run_dir, first, completed)
            assert any(
                row["event"] == "checkpoint_saved" and row["dir"] == checkpoint.name
                and row.get("background", False) is False
                for row in _rows(run_dir / "checkpoints" / "events.jsonl")
            ), "the exact deferral checkpoint must have been saved synchronously"
            pending = next_request.read_bytes()
            after_deferral = run_dir / "wire" / f"{completed:04d}.request.json"
            assert notice.encode() in after_deferral.read_bytes()
            # Keep the in-flight request free of transport errors and resume on the same endpoint.
            pid = _engine_child_pid(first.pid)
            identity = record_identity(pid, launched_after=launched_at, command_fragment="_child.py")
            signal_run_verified(run_dir, pid, identity, signal.SIGKILL,
                                deadline=time.monotonic() + scaled(180), what="interrupt after deferral")
            first.wait(timeout=scaled(90))
        script.release.set()
        assert script.interrupted.wait(scaled(10))
        resumed = run_monitored(
            [sys.executable, "-m", "stateframe", "resume", str(run_dir), "--endpoint", url,
             "--keep-checkpoints", "--quiet"],
            env=env, expected_seconds=600, run_dir=run_dir,
        )
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        script.assert_consumed()
    finally:
        script.release.set()
        endpoint.shutdown()
        endpoint.server_close()

    _assert_checkpoint_restored(run_dir, completed)
    assert next_request.read_bytes() == pending
    assert _result(run_dir) == "SUBMITTED"
    return run_dir


@pytest.mark.host_sandbox
@pytest.mark.usefixtures("clauses_in_child")
def test_checkpoint_resume_preserves_the_clause_only_slot(tmp_path):
    scenario = _green_scenario(tmp_path, DONE, PUBLIC_CHECK, DONE)
    run_dir = _resume_after_calls(tmp_path, scenario, len(scenario.steps) - 1, CLAUSE_DEFERRAL)
    deferred, = [event for event in measurement_events(run_dir) if event["kind"] == "done_deferred"]
    assert deferred["clauses"] == [CLAUSE]


@pytest.mark.host_sandbox
def test_checkpoint_resume_refuses_the_same_still_open_red_again(tmp_path):
    prior = [EXTRACTION, PUBLIC_CHECK, EDIT, AUTHOR, DONE, PUBLIC_CHECK]
    repair = _edit(EDIT["arguments"]["new_str"], REPAIRED)
    scenario = _scenario(tmp_path, [*prior, DONE, repair, DONE], starter="return a + b")
    scenario = replace(scenario, switches={SWITCH: "on", WITNESS_SWITCH: "on"})
    run_dir = _resume_after_calls(tmp_path, scenario, len(prior), DEFERRAL)
    events = measurement_events(run_dir)
    first, second = (row for row in events if row["kind"] == "done_deferred")
    assert first["step"] < second["step"]
    assert first["reds"] == second["reds"] and len(second["reds"]) == 1
    delivered = [row for row in events[events.index(second) + 1:] if row["kind"] == "witness_red_delivered"]
    assert [row["receipt_id"] for row in delivered] == second["reds"]
    stored, = (row for row in events if row["kind"] == "done_submission_stored")
    assert events.index(stored) > events.index(delivered[0])
