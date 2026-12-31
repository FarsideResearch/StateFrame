"""Scripted answers that belong to one request, whatever order the requests arrive in.

StateFrame can send several side requests at the same time. A plain ``Script`` answers in order of arrival, so on a
busy machine two answers can be swapped. A step with ``"when": "<text>"`` answers only a request that contains the text.
Steps without ``when`` are served in order, as before.
"""
from __future__ import annotations

import threading

from stateframe.scripted_endpoint import Script, ScriptStepUnavailable


class _Requests(list):
    """The endpoint's request list. Each connection has its own thread, which records its request before it asks for a step."""

    def __init__(self) -> None:
        super().__init__()
        self._thread = threading.local()

    def append(self, body: dict) -> None:
        self._thread.body = body
        super().append(body)

    def text(self) -> str:
        """The message text of the request that the calling thread is answering."""
        messages = self._thread.body.get("messages") or []
        return "\n".join(message["content"] for message in messages if isinstance(message.get("content"), str))


class BoundAnswers(Script):
    def __init__(self, document: dict, *, requests: _Requests | None = None) -> None:
        steps = document.get("steps") or []
        self._bound = [dict(step) for step in steps if "when" in step]
        for step in self._bound:
            if not isinstance(step["when"], str) or not step["when"]:
                raise ValueError("a step's when must be the text of its request")
        super().__init__({**document, "steps": [step for step in steps if "when" not in step]})
        # A script that hands some requests on to another one shares its list with it.
        self.requests = _Requests() if requests is None else requests

    def _take_bound(self, tool_names: list[str]) -> dict | None:
        with self.lock:
            if not self._bound:
                return None
            text = self.requests.text()
            found = [step for step in self._bound if step["when"] in text and step["tool"] in tool_names]
            if len(found) > 1:
                raise ScriptStepUnavailable(f"{len(found)} scripted answers belong to one request")
            if not found:
                return None
            self._bound.remove(found[0])
            return found[0]

    def next_call(self, offered: list[str]) -> dict:
        return self._take_bound(offered) or super().next_call(offered)

    def next_forced_call(self, offered: list[str], tool_name: str) -> dict:
        return self._take_bound([tool_name]) or super().next_forced_call(offered, tool_name)

    def assert_consumed(self) -> None:
        super().assert_consumed()
        missing = [f"{step['tool']!r} for a request with {step['when']!r}" for step in self._bound if step.get("required", True)]
        if missing:
            raise AssertionError("required scripted steps were not consumed: " + "; ".join(missing))
