"""Assemble an OpenAI-style SSE chat stream into the non-streamed reply object.

Stdlib-only: the bounded HTTP child imports this module by path. The assembled reply has
the shape a non-streamed ``chat.completion`` response has, so nothing downstream of the
transport (decode, truth gate, accounting, replay) can tell the two apart.
"""
from __future__ import annotations

import json

SSE_CONTENT_TYPE = "text/event-stream"
_DONE = "[DONE]"
_REASONING_KEYS = ("reasoning_content", "reasoning")


class SseProtocolError(ValueError):
    """A data frame was not a JSON object, or the stream ended without a terminal frame."""


def iter_sse_events(raw: bytes) -> tuple[list[str], bool]:
    """Split raw SSE bytes into complete event payloads; return (payloads, ends_mid_event).

    Lines end in LF, CRLF or CR. ``:`` lines are comments (keepalives). Several ``data:``
    lines in one event join with LF. A trailing event without its blank line is incomplete.
    """
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    events: list[str] = []
    data_lines: list[str] = []
    complete = text.endswith("\n")
    lines = text.split("\n")
    if complete:
        lines.pop()
    pending_line = None if complete else lines.pop()
    for line in lines:
        if line == "":
            if data_lines:
                events.append("\n".join(data_lines))
                data_lines = []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "data":
            data_lines.append(value)
    return events, bool(data_lines) or bool(pending_line)


def has_data_frame(raw: bytes) -> bool:
    """True once at least one complete non-terminal data frame arrived (content has started)."""
    events, _ = iter_sse_events(raw)
    return any(event.strip() != _DONE for event in events)


class _Choice:
    __slots__ = ("content", "finish_reason", "index", "reasoning", "role", "tool_calls")

    def __init__(self, index: int) -> None:
        self.index = index
        self.role: str | None = None
        self.content: list[str] | None = None
        self.reasoning: dict[str, list[str]] = {}
        self.tool_calls: dict[int, dict[str, object]] = {}
        self.finish_reason: object = None

    def feed(self, choice: dict[str, object]) -> None:
        delta = choice.get("delta")
        if isinstance(delta, dict):
            if isinstance(delta.get("role"), str):
                self.role = delta["role"]
            if isinstance(delta.get("content"), str):
                self.content = (self.content or []) + [delta["content"]]
            for name in _REASONING_KEYS:
                if isinstance(delta.get(name), str):
                    self.reasoning.setdefault(name, []).append(delta[name])
            calls = delta.get("tool_calls")
            if isinstance(calls, list):
                for position, call in enumerate(calls):
                    if isinstance(call, dict):
                        self._feed_tool_call(position, call)
        if choice.get("finish_reason") is not None:
            self.finish_reason = choice["finish_reason"]

    def _feed_tool_call(self, position: int, call: dict[str, object]) -> None:
        index = call["index"] if type(call.get("index")) is int else position
        slot = self.tool_calls.get(index)
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        if slot is None:
            # id, type and name come from the first delta that carries them.
            slot = {"id": None, "type": None, "name": None, "arguments": []}
            self.tool_calls[index] = slot
        if slot["id"] is None and isinstance(call.get("id"), str):
            slot["id"] = call["id"]
        if slot["type"] is None and isinstance(call.get("type"), str):
            slot["type"] = call["type"]
        if slot["name"] is None and isinstance(function.get("name"), str):
            slot["name"] = function["name"]
        if isinstance(function.get("arguments"), str):
            slot["arguments"].append(function["arguments"])

    def message(self) -> dict[str, object]:
        message: dict[str, object] = {
            "role": self.role or "assistant",
            "content": None if self.content is None else "".join(self.content),
        }
        for name in _REASONING_KEYS:
            if name in self.reasoning:
                message[name] = "".join(self.reasoning[name])
        if self.tool_calls:
            message["tool_calls"] = [
                {"id": slot["id"], "type": slot["type"] or "function",
                 "function": {"name": slot["name"], "arguments": "".join(slot["arguments"])}}
                for _, slot in sorted(self.tool_calls.items())]
        return message


class SseReplyAssembler:
    """Fold ``chat.completion.chunk`` frames into one ``chat.completion`` reply."""

    def __init__(self) -> None:
        self.header: dict[str, object] = {}
        self.choices: dict[int, _Choice] = {}
        self.usage: dict[str, object] | None = None
        self.done = False
        self.frames = 0

    def feed_event(self, payload: str) -> None:
        if payload.strip() == _DONE:
            self.done = True
            return
        try:
            chunk = json.loads(payload)
        except ValueError as error:
            raise SseProtocolError("SSE data frame is not JSON") from error
        if not isinstance(chunk, dict):
            raise SseProtocolError("SSE data frame is not a JSON object")
        if isinstance(chunk.get("error"), dict):
            raise SseProtocolError("provider reported an error inside the stream")
        self.frames += 1
        # The reply identity comes from the first chunk; providers vary ids between chunks.
        for name in ("id", "created", "model", "system_fingerprint"):
            if name not in self.header and chunk.get(name) is not None:
                self.header[name] = chunk[name]
        if isinstance(chunk.get("usage"), dict):
            self.usage = chunk["usage"]
        choices = chunk.get("choices")
        if isinstance(choices, list):
            for position, choice in enumerate(choices):
                if not isinstance(choice, dict):
                    continue
                index = choice["index"] if type(choice.get("index")) is int else position
                self.choices.setdefault(index, _Choice(index)).feed(choice)

    def reply(self) -> dict[str, object]:
        """The non-streamed reply. Missing usage stays absent (usage-unknown), never zero."""
        if not self.done and not any(c.finish_reason is not None for c in self.choices.values()):
            raise SseProtocolError("SSE stream ended before a finish_reason or [DONE]")
        reply: dict[str, object] = {}
        if "id" in self.header:
            reply["id"] = self.header["id"]
        reply["object"] = "chat.completion"
        for name in ("created", "model", "system_fingerprint"):
            if name in self.header:
                reply[name] = self.header[name]
        reply["choices"] = [
            {"index": index, "message": choice.message(), "finish_reason": choice.finish_reason}
            for index, choice in sorted(self.choices.items())]
        if self.usage is not None:
            reply["usage"] = self.usage
        return reply


def assemble_sse_reply(raw: bytes) -> dict[str, object]:
    """Assemble a complete SSE body into the reply dict a non-streamed request returns."""
    assembler = SseReplyAssembler()
    # The body is complete at EOF: a last event without its blank line still counts.
    events, _ = iter_sse_events(bytes(raw) + b"\n\n")
    for payload in events:
        assembler.feed_event(payload)
    return assembler.reply()
