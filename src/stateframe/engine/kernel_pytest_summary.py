"""Read complete pytest node IDs for diagnostics from short summary lines."""
from __future__ import annotations

import re

_ITEM = re.compile(r"(?:[A-Za-z]:)?[^:\r\n]+\.py::[^\s\[]+")
_END = re.compile(r" - |[ \t]*\r?$", re.MULTILINE)


def summary_node(text: str, start: int) -> str | None:
    """Read the node after FAILED or ERROR, leaving unfamiliar rows to the caller."""
    item = _ITEM.match(text, start)
    # A path-like fragment after the summary separator is diagnostic text.
    if item is None or " - " in item.group():
        return None
    end = item.end()
    if text.startswith("[", end):
        # A parameter ID can contain spaces, nested brackets and even pytest's
        # " - " separator. Only the outer closing bracket ends the selector.
        depth = 0
        while end < len(text):
            char = text[end]
            end += 1
            if char in "\r\n":
                return None
            if char == "[":
                depth += 1
            elif char == "]":
                depth -= 1
                if depth == 0:
                    break
        if depth:
            return None
    return text[start:end] if _END.match(text, end) else None
