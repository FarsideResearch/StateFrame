"""What must hold for a request that leaves a too-large required file out."""
from __future__ import annotations

import json
from hashlib import sha256

from kernel_scoped_required import INDEX_HEADER


def message_texts(body) -> list[str]:
    return [row["content"] for row in body["messages"] if isinstance(row.get("content"), str)]


def solver_bodies(requests) -> list[dict]:
    """Requests that carry the solver frame, without the host's own side calls."""
    return [body for body in requests
            if any(text.startswith("[StateFrame]\n") for text in message_texts(body))]


def assert_within_measured_cap(wire: bytes, events) -> None:
    """The engine's own final measure of exactly these bytes is inside its token and byte limits."""
    digest = sha256(wire).hexdigest()
    rows = [row for row in events if row["kind"] == "working_set_capacity" and row["body_sha256"] == digest]
    assert rows, "the engine recorded no measure of the request it sent"
    for row in rows:
        assert 0 < row["prompt_tokens"] <= row["prompt_limit"]
        assert len(wire) <= row["byte_limit"]


def listed_as_left_out(body, path: str) -> bool:
    return any(INDEX_HEADER in text and f"\n- {path} (" in text for text in message_texts(body))


def assert_left_out_and_readable(body, path: str) -> None:
    """The file is named as left out and can be read. The callers replace one unseen, and fail."""
    assert listed_as_left_out(body, path)
    assert "read" in {tool["function"]["name"] for tool in body["tools"]}


def tool_replies(body) -> str:
    return "\n".join(json.dumps(row["content"]) if not isinstance(row["content"], str) else row["content"]
                     for row in body["messages"] if row["role"] == "tool")
