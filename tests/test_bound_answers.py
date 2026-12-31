"""Scripted answers reach the request they belong to, in any order of arrival."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest
from tools.bound_answers import BoundAnswers

from stateframe.scripted_endpoint import Script, serve


def _step(source: str, **extra: str) -> dict:
    return {"tool": "write", "arguments": {"source": source}, **extra}


def _ask(url: str, text: str, *, forced: bool) -> str:
    tool = {"type": "function", "function": {"name": "write", "parameters": {"type": "object"}}}
    body = {"model": "scripted", "messages": [{"role": "user", "content": text}], "tools": [tool]}
    if forced:
        body["tool_choice"] = {"type": "function", "function": {"name": "write"}}
    request = urllib.request.Request(f"{url}/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as reply:
        call, = json.load(reply)["choices"][0]["message"]["tool_calls"]
    return json.loads(call["function"]["arguments"])["source"]


@pytest.fixture
def start():
    servers = []

    def run(script: Script) -> str:
        servers.append(serve(script))
        return f"http://127.0.0.1:{servers[-1].server_port}/v1"

    yield run
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("forced", [True, False])
@pytest.mark.parametrize("order", [("ID: O1\n", "ID: O2\n"), ("ID: O2\n", "ID: O1\n")])
def test_each_request_gets_its_own_answer(start, order, forced):
    script = BoundAnswers({"steps": [_step("O1", when="ID: O1\n"), _step("O2", when="ID: O2\n")]})
    url = start(script)
    assert [_ask(url, f"all of O1 and O2\n{text}", forced=forced) for text in order] == [text[4:6] for text in order]
    script.assert_consumed()


def test_requests_in_flight_together_keep_their_answers(start):
    both = threading.Barrier(2, timeout=30)

    class Together(BoundAnswers):
        def next_forced_call(self, offered, tool_name):
            both.wait()
            return super().next_forced_call(offered, tool_name)

    url, got = start(Together({"steps": [_step("O1", when="ID: O1\n"), _step("O2", when="ID: O2\n")]})), {}
    threads = [threading.Thread(target=lambda name=name: got.update({name: _ask(url, f"ID: {name}\n", forced=True)})) for name in ("O2", "O1")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert got == {"O1": "O1", "O2": "O2"}


def test_steps_without_a_text_are_served_in_order(start):
    steps = [_step("first"), _step("second")]
    for script_class in (Script, BoundAnswers):
        url = start(script_class({"steps": steps}))
        assert [_ask(url, "ID: O2\n", forced=True) for _ in steps] == ["first", "second"]
    url = start(BoundAnswers({"steps": [_step("first"), _step("bound", when="ID: O1\n"), _step("second")]}))
    assert [_ask(url, text, forced=True) for text in ("x", "y", "ID: O1\n")] == ["first", "second", "bound"]


def test_an_answer_nobody_asked_for_is_reported(start):
    script = BoundAnswers({"steps": [_step("O1", when="ID: O1\n")]})
    url = start(script)
    with pytest.raises(urllib.error.HTTPError) as refused:
        _ask(url, "ID: O2\n", forced=True)
    assert refused.value.code == 409
    with pytest.raises(AssertionError, match="ID: O1"):
        script.assert_consumed()


def test_two_answers_for_one_request_are_refused(start):
    url = start(BoundAnswers({"steps": [_step("a", when="ID"), _step("b", when="O1")]}))
    with pytest.raises(urllib.error.HTTPError) as refused:
        _ask(url, "ID: O1\n", forced=True)
    assert refused.value.code == 409


@pytest.mark.parametrize("text", ["", 1, None])
def test_an_empty_text_is_refused(text):
    with pytest.raises(ValueError):
        BoundAnswers({"steps": [{**_step("a"), "when": text}]})
