"""Project the release 0.12.8 task notice onto the wording introduced by 62fb5c54."""

import json
import re


def expected_current_request(released_body: bytes, task: str) -> bytes:
    """Change only an identified host notice on the old side of a byte comparison."""
    goal = task.replace("\n", " ").strip()
    if len(goal) > 130:
        goal = goal[:129] + "…"
    notice = re.compile(r"(\n\n\[contract\] [A-Z_]+: goal=)" + re.escape(goal) + r"(?=; done=)")
    request = json.loads(released_body)
    targets = []
    for message in request["messages"]:
        text = message.get("content")
        if (message.get("role") != "user" or not isinstance(text, str)
                or not text.startswith("[host] Available now:")):
            continue
        targets.extend((message, match) for match in notice.finditer(text))
    if not targets:
        return released_body
    assert len(targets) == 1, "the released request contains ambiguous host notices"
    assert json.dumps(request).encode("utf-8") == released_body, "unexpected reference wire encoding"
    message, match = targets[0]
    text = message["content"]
    message["content"] = text[:match.start()] + match[1] + "the task above" + text[match.end():]
    return json.dumps(request).encode("utf-8")
