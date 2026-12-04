"""A read page header must never promise bytes the message no longer carries."""
from __future__ import annotations

import json
import re

import pytest

from kernel_working_set_omission import prepare_omission
from kernel_working_set_prepare import Measurement, PreparedCandidate
from kernel_working_set_snapshot import PreparationSnapshot

HEADER = re.compile(
    r"^\[read page\] path=(?P<path>\S+) revision=\S+ lines=(?P<a>\d+)-(?P<b>\d+)/\d+ "
    r".*? chars=(?P<chars>\d+) .*?\n[^\n]*complete=(?P<complete>true|false)\n", re.S)


def _page(lines: int = 141) -> str:
    body = "".join(f"value_{n} = {n}  # padding padding padding\n" for n in range(lines))
    head = (f"[read page] path=pkg/types.py revision=sha256:{'ab' * 32} lines=1-{lines}/{lines} "
            f"requested=lines:1-{lines} effective=lines:1-{lines}@0:18 clip=none "
            f"chars={len(body)} bytes={len(body)} truncated=false decoded_with_replacement=false\n"
            "0 more; complete=true\n")
    return head + body


def _assert_header_truth(content: str) -> None:
    match = HEADER.match(content)
    assert match, content[:200]
    body = content[match.end():]
    first, last, chars = int(match["a"]), int(match["b"]), int(match["chars"])
    if match["complete"] == "true":
        assert len(body) == chars, f"header claims chars={chars} complete=true, body has {len(body)}"
        assert body.count("\n") == last - first + 1
    # otherwise the header was rewritten to say the page was elided


@pytest.mark.parametrize("budget_fraction", [0.45, 0.2])
def test_over_budget_native_read_reply_header_matches_body(budget_fraction):
    page = _page()
    call = {"id": "read-call", "type": "function",
            "function": {"name": "read", "arguments": '{"path":"pkg/types.py"}'}}
    body = {"model": "scripted", "tools": [], "messages": [
        {"role": "system", "content": "Read the requested files."},
        {"role": "user", "content": "Task: " + "review the declared settings. " * 20},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "read-call", "name": "read", "content": page},
    ]}
    full = len(json.dumps(body).encode())
    frozen = PreparationSnapshot(json.dumps(body).encode(), (), "request", 1,
                                 int(full * budget_fraction))
    result, _, _ = prepare_omission(
        frozen, measure=lambda wire: Measurement(len(wire) // 4, 0, "tokenize"),
        frame_index=None, original_task=None, newest_suffix=())
    assert isinstance(result, PreparedCandidate), result
    wire = json.loads(result.wire)
    replies = [m for m in wire["messages"] if m.get("role") == "tool" and m.get("tool_call_id") == "read-call"]
    assert len(replies) == 1, "the read reply stays paired with its call"
    content = replies[0]["content"]
    if content.startswith("[read page] "):
        _assert_header_truth(content)
    else:
        # cut for room: the reply names what was elided and never claims a complete page
        assert content.startswith("[read page elided for request room] path=pkg/types.py lines=")
        assert "complete=true" not in content
