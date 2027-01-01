"""Show the results of calls that the outgoing request would otherwise leave out.

A frame-only request carries the typed state and the newest tool exchange, not a chat
history. The calls of one reply run one by one and each is stored as its own exchange,
so only the last of them keeps its tool result. Edits, checks and file reads reach the
solver through the current source and the check receipts. The output of a command, a
search or a folder listing has no such second place, and was lost.

``add_results`` puts those outputs into the evidence block. It uses only the room the
block has left below its own limit, so it never displaces other evidence. The text comes
from the step ledger, so a resumed run writes the same lines.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence

from kernel_edit_tool_names import is_edit_tool

PREFIX = "call_result="
LEFT_OUT = "call_results_left_out="
NOTE = ("call_result_note=before_edit marks output from before a later call of the same reply changed files. "
        "Current source is newer.")
RESULT_BYTES = 1200
TOTAL_BYTES = 2400
LINE_CHARS = 200
_LEFT_OUT_BYTES = len(LEFT_OUT) + 4
_CALL = re.compile(r"native_[0-9a-f]+_")
# These results travel as check receipts or host notices, and an edit's as current source.
_SHOWN_IN_STATE = frozenset({"authored_check", "done", "invalid_proposal", "parallel", "run_tests", "text"})
# The search never ran, and its notice goes out as a message or a receipt of its own.
_STOPPED_REPEAT = "REPEAT_SUPPRESSED"
# A command that changed a file or the environment has the same result as an edit that did.
_CHANGED = "APPLIED"
_EDITED = frozenset({_CHANGED, "OK", "SUCCESS"})
_RED = frozenset({"RED", "FAILED", "PUBLIC_RED"})
# StateFrame adds this to the result before a call that it holds back. The held call has its own receipt.
_HELD_BACK = re.compile(r"\n\[(?:continuation|guarded-effects)\] Dispatch refused: .*\Z", re.DOTALL)
_RECEIPTS = "[NATIVE BATCH RECEIPTS]\n"
_RECEIPT = re.compile(r"^call (\d+) [^\n:]*: ", re.MULTILINE)
# The tool, the target with its test ids, and the outcome of one receipt.
_OUTCOME = re.compile(r"^call (\d+) (\S+)[^\n]*?: ([A-Z_]+)", re.MULTILINE)
_LAST_REFUSAL = re.compile(r"^prior_refusal=(.*)$", re.MULTILINE)
# What StateFrame writes around the answer of a search it has answered before.
_REPEAT_HEAD = re.compile(r"\[kernel\] \(repeat #\d+\) You already ran `[^\n]*` and got:\n")
_REPEAT_TAIL = re.compile(
    r"\n(?:\[kernel\] \(repeat #\d+\) )?(?:Try a different command\.|You have now issued this identical query [^\n]*)\Z")


# A ledger row and the ids of the equal calls it stands for.
_Row = tuple[dict[str, object], list[object]]


def _reply_of(row: Mapping[str, object]) -> str | None:
    ident = row.get("tool_call_id")
    match = _CALL.match(ident) if isinstance(ident, str) else None
    return match[0] if match else None


def _place(ident: object) -> str:
    """The place of a call in its reply, as its receipt counts it."""
    return _CALL.sub("", str(ident), count=1)


def _answered(messages: Sequence[Mapping[str, object]]) -> set[object]:
    return {message.get("tool_call_id") for message in messages
            if message.get("role") == "tool" and message.get("content")}


def _plain(text: str) -> str:
    return " ".join(text.split())


def _clean(value: object, journal: object) -> str:
    """Output as the final request would show it, without random ids, host folders or bytes that are not UTF-8."""
    from kernel_wire_identity import public_wire_value
    from kernel_wire_string_hygiene import sanitize_text

    return sanitize_text(public_wire_value(str(value or ""), journal))[0].strip()


def _receipts(messages: Sequence[Mapping[str, object]]) -> dict[str, str]:
    """The receipt of each call of the newest reply, by its place in the reply."""
    for message in reversed(messages):
        content = message.get("content")
        if message.get("role") == "user" and isinstance(content, str) and _RECEIPTS in content:
            text = content.partition(_RECEIPTS)[2]
            starts = [*_RECEIPT.finditer(text)]
            ends = [*(match.start() for match in starts[1:]), len(text)]
            return {match[1]: _plain(text[match.end():end]) for match, end in zip(starts, ends, strict=True)}
    return {}


def receipts_left_out(content: str, messages: Sequence[Mapping[str, object]]) -> str | None:
    """What stands in for the receipts of a reply that do not fit: how many results are missing.

    None when every receipt belongs to a call whose result is in ``messages`` anyway.
    """
    shown = {_place(ident) for ident in _answered(messages)}
    missing = [(tool, outcome) for place, tool, outcome in _OUTCOME.findall(content) if place not in shown]
    if not missing:
        return None
    failed = sum(tool == "run_tests" and outcome in _RED for tool, outcome in missing)
    return (f"{_RECEIPTS}{LEFT_OUT}{len(missing)}" + (f" failed_checks={failed}" if failed else "")
            + "\nNo room for the text of these results. Repeat a call to see its result.")


def _unshown(panel: str, runtime: object, messages: Sequence[Mapping[str, object]],
             conversation: Sequence[Mapping[str, object]] | None) -> list[_Row]:
    """Full ledger rows of the newest reply's calls whose output is not in the request, newest first."""
    from kernel_frame_source_snapshot import allocation_semantic_messages
    from kernel_stateframe_f4 import latest_complete_tool_exchange

    ledger = getattr(runtime, "step_ledger", None)
    records = getattr(ledger, "records", None)
    if not isinstance(records, Sequence) or not callable(getattr(ledger, "full_record", None)) or not records:
        return []
    reply = _reply_of(records[-1])
    if reply is None:
        return []
    first = len(records) - 1
    while first and _reply_of(records[first - 1]) == reply:
        first -= 1
    # ``held`` is the conversation, ``sent`` the exchange that the final request takes from it. The prepared
    # messages can end with an exchange of StateFrame's own, such as an automatic check, which does not go out.
    # Without that conversation nobody can tell which answers a repeat notice removed, so none is left out.
    known = conversation is not None
    conversation = messages if conversation is None else conversation
    held = _answered(conversation)
    sent = _answered(latest_complete_tool_exchange(allocation_semantic_messages(conversation)) or ()
                     if getattr(runtime, "stateframe_framefit_mode", "off") == "on" else messages)
    cut = known and any(records[index].get("result") == _STOPPED_REPEAT for index in range(first, len(records)))
    receipts = _receipts(messages)
    refusal = _plain(match[1]) if (match := _LAST_REFUSAL.search(panel)) else ""
    journal = getattr(runtime, "journal", None)
    rows: list[_Row] = []
    # Equal calls that directly follow each other take one line, or none when the newest is in the request.
    newer: tuple[str, _Row | None] | None = None
    # The state explains the newest failed check. An earlier one of the reply is explained nowhere, and
    # a check before the reply's last edit is out of date.
    newest_red_seen = changed_later = False
    for index in range(len(records) - 1, first - 1, -1):
        row = records[index]
        tool, ident = row.get("tool"), row.get("tool_call_id")
        before_edit = changed_later
        changed_later = changed_later or row.get("result") == _CHANGED or is_edit_tool(tool) and row.get("result") in _EDITED
        earlier_red = tool == "run_tests" and row.get("result") in _RED and newest_red_seen and not before_edit
        newest_red_seen = newest_red_seen or tool == "run_tests" and row.get("result") in _RED
        if (tool in _SHOWN_IN_STATE and not earlier_red or is_edit_tool(tool) or "read_evidence" in row
                or row.get("result") == _STOPPED_REPEAT):
            newer = None
            continue
        if cut and ident not in held:
            # The notice about the repeated search removed this answer from the conversation on purpose.
            continue
        full = {**ledger.full_record(index)}
        text = _HELD_BACK.sub("", _clean(full.get("observation"), journal))
        answer = _REPEAT_TAIL.sub("", _REPEAT_HEAD.sub("", text, count=1))
        key = json.dumps([tool, full.get("action_parameters"), answer], sort_keys=True, default=str)
        if newer is not None and newer[0] == key:
            if (kept := newer[1]) is not None:
                merged, idents = kept
                idents.append(ident)
                merged.update(times=len(idents), observation=answer)
            continue
        # Its own receipt or the refusal line can hold the text of a refusal or an error, but may cut a long one.
        plain = _plain(text)
        if ident in sent or plain and (plain in receipts.get(_place(ident), "") or refusal.startswith(plain)):
            newer = (key, None)
            continue
        full["observation"] = text
        if before_edit:
            full["before_edit"] = True
        entry: _Row = (full, [ident])
        newer = (key, entry)
        rows.append(entry)
    return rows


def _short_line(line: str) -> tuple[str, int]:
    if len(line) <= LINE_CHARS:
        return line, 0
    tail = LINE_CHARS // 4
    return f"{line[:LINE_CHARS - tail]} [...] {line[-tail:]}", len(line) - LINE_CHARS


def _line(row: Mapping[str, object], limit: int, journal: object) -> str | None:
    """One line of at most ``limit`` bytes, cut inside the output, or None when too little fits."""
    from kernel_evidence_pin import neutralize_pin_body
    from kernel_wire_identity import public_wire_value
    from kernel_wire_string_hygiene import sanitize_value

    # The tool may have shortened a very long output before the ledger saw it, so the count is a minimum.
    text = str(row["observation"]) or "(no output)"
    head: dict[str, object] = {"tool": row.get("tool")}
    if row.get("action_parameters"):
        head["parameters"] = sanitize_value(public_wire_value(row["action_parameters"], journal))[0]

    head.update({key: row[key] for key in ("times", "before_edit") if key in row})

    def write(output: str, left: int) -> str:
        value = {**head, "output": output, **({"left_out": f"at least {left} characters"} if left else {})}
        return neutralize_pin_body(PREFIX + json.dumps(value, ensure_ascii=False))

    before = row.get("observation_omitted_chars")
    before = before if type(before) is int else 0
    whole = write(text, before)
    if len(whole.encode("utf-8")) <= limit:
        return whole
    # One very long line, such as a list of paths, must not take the place of the lines around it.
    short = [_short_line(line) for line in text.splitlines()]
    text = "\n".join(line for line, _ in short)
    before += sum(left for _, left in short)

    def render(size: int) -> str:
        if size == len(text):
            return write(text, before)
        # Most of the room goes to the end, where a test run or a build reports what failed.
        first = size // 3
        return write(text[:first] + "\n[...]\n" + text[len(text) - (size - first):], len(text) - size + before)

    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        low, high = (middle, high) if len(render(middle).encode("utf-8")) <= limit else (low, middle - 1)
    return render(low) if low >= min(len(text), 80) else None


def add_results(panel: str, runtime: object, messages: Sequence[Mapping[str, object]],
                *, end: str, max_bytes: int,
                conversation: Sequence[Mapping[str, object]] | None = None) -> str:
    """``panel`` with a line for each result the request leaves out, inside ``max_bytes``.

    ``messages`` is the request so far, ``conversation`` the list from which it takes its tool exchange.
    """
    runtime._call_result_ids = frozenset()
    rows = _unshown(panel, runtime, messages, conversation)
    if not rows or not panel.endswith(end):
        return panel
    room = min(TOTAL_BYTES, max_bytes - len(panel.encode("utf-8")) - _LEFT_OUT_BYTES)
    lines: list[str] = []
    written: set[object] = set()
    explained = False
    for row, idents in rows:
        # The first marked result brings the line that explains the mark.
        note = len(NOTE) + 1 if "before_edit" in row and not explained else 0
        line = _line(row, min(RESULT_BYTES, room - note - 1), getattr(runtime, "journal", None))
        if line is None:
            continue
        lines.append(line)
        written.update(idents)
        explained = explained or "before_edit" in row
        room -= len(line.encode("utf-8")) + 1 + note
    # The block of recent commands leaves these out. A result that found no room here still appears there.
    runtime._call_result_ids = frozenset(written)
    left = len(rows) - len(lines)
    lines.reverse()
    if explained:
        lines.insert(0, NOTE)
    if left and room >= 0:
        lines.append(f"{LEFT_OUT}{left}")
    return panel[:-len(end)] + "".join(line + "\n" for line in lines) + end


__all__ = ["LEFT_OUT", "PREFIX", "add_results", "receipts_left_out"]
