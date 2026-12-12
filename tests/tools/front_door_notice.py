"""Project the release 0.12.8 task notice onto the wording introduced by 62fb5c54."""

import json
import re

_CHECK_RECEIPT_HOST_MENU = re.compile(
    r"\AReceipt [0-9a-f]{20} records test_subprocess_completed/PASS for sha256:[0-9a-f]{64}; "
    r"cite this receipt for that observation, not as proof of other requirements\.\n\n"
    r"\[host\] Available now: [^\r\n]+\n"
    r"\[host\] Calling done now captures and submits the current candidate, then ends the run\. "
    r"Readiness, certification, evidence currency, open items, counterexamples, coverage, and catalog status "
    r"are recorded as labels for the grader\."
    r"(?=\n\n\[contract\] ASK_ONE: goal=)"
)


def expected_current_request(released_body: bytes, task: str, *, allow_check_receipt_prefix: bool = False) -> bytes:
    """Change only an identified host notice on the old side of a byte comparison."""
    goal = task.replace("\n", " ").strip()
    if len(goal) > 130:
        goal = goal[:129] + "…"
    notice = re.compile(r"(\n\n\[contract\] [A-Z_]+: goal=)" + re.escape(goal) + r"(?=; done=)")
    request = json.loads(released_body)
    targets = []
    for message in request["messages"]:
        text = message.get("content")
        if message.get("role") != "user" or not isinstance(text, str):
            continue
        if text.startswith("[host] Available now:"):
            host_start = 0
        elif allow_check_receipt_prefix and (receipt_menu := _CHECK_RECEIPT_HOST_MENU.match(text)):
            host_start = receipt_menu.end()
            if notice.match(text, host_start) is None:
                continue
        else:
            continue
        targets.extend((message, match) for match in notice.finditer(text, host_start))
    if not targets:
        return released_body
    assert len(targets) == 1, "the released request contains ambiguous host notices"
    assert json.dumps(request).encode("utf-8") == released_body, "unexpected reference wire encoding"
    message, match = targets[0]
    text = message["content"]
    message["content"] = text[:match.start()] + match[1] + "the task above" + text[match.end():]
    return json.dumps(request).encode("utf-8")
