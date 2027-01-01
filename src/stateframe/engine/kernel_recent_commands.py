"""Keep the results of commands already run on the current code in the request.

Each request is rebuilt from state and carries only the newest command's result.
Older results were dropped one turn after they arrived, so the solver ran the same
probes again to see them. With ``STATEFRAME_RECENT_COMMANDS`` on, each main request
also carries a bounded block with the commands run since the product last changed:
the command, its exit code and its output, shortened in the middle.

The action history repeated the full text of every command and edit ever made, and a
cut-off reply's planning notes stayed whole for the rest of the run. That growth could
push a long run into the reduced request that drops this block, the status panel and
part of the task. Calls older than the last two replies keep only the start of each
long argument there (the current source already shows what an edit wrote), and planning
notes keep only their end once two later replies have acted.

A result is kept only while the product and test files are as they were when the command
started. A command that changed them itself, a background job and a command sent in the
same reply as an edit are left out: the first saw the old files, the second is not
finished, and the third cannot be ordered from the outside. StateFrame does not follow
other files, such as ignored ones or its own generated checks, and the block says so. The text comes from the run's tool tape. The call ids and
their revisions live in the checkpointed witness state, so a resumed run rebuilds
the same block and never shows a result its saved step had not seen.
"""
from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping, MutableMapping, Sequence

SWITCH = "STATEFRAME_RECENT_COMMANDS"
STATE_KEY = "recent_commands"
HEADER = "[Recent command results]"
FOOTER = "[End of recent command results]"
TOTAL_BYTES = 5000
COMMAND_CHARS = 360
OUTPUT_CHARS = 1200
MAX_KEPT = 12
HISTORY_CHARS = 200
OLD_NOTE_BYTES = 4096
_FULL_TURNS = 2
_TOOL = "shell"
_ECHO_CHARS = 200
_STATUS = re.compile(r"^exit (\S+) \| .*$", re.MULTILINE)
# Checks that StateFrame writes itself. They come and go without a change by the model.
_OWN_CHECKS = "tests/_witness/"
# Calls that never change the product, so a command beside them keeps its place.
_READ_ONLY = frozenset({"shell", "read", "grep", "list_files", "run_tests", "read_check_receipt", "git", "done"})


def enabled() -> bool:
    return os.environ.get(SWITCH, "off").strip().lower() == "on"


def _revision(runtime: object) -> str | None:
    """One value for the product files and the test files, or None when the product's is unknown."""
    try:
        binding = runtime.binding()
        product, tests = binding.get("product_revision"), binding.get("harness_files")
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None
    if not isinstance(product, str) or not product:
        return None
    if isinstance(tests, Mapping):
        rows = sorted(f"{path}\0{value}" for path, value in tests.items() if not str(path).startswith(_OWN_CHECKS))
        tests = hashlib.sha256("\0\0".join(rows).encode("utf-8", "surrogatepass")).hexdigest()
    else:
        tests = binding.get("test_harness_revision")
    return f"{product} tests:{tests}"


def _last_reply(messages: Sequence[object]) -> list[tuple[str, str]]:
    """(call id, tool) for each call in the newest reply that has calls."""
    for message in reversed(messages):
        calls = message.get("tool_calls") if isinstance(message, Mapping) else None
        if calls:
            return [(call.get("id"), call["function"].get("name")) for call in calls
                    if isinstance(call, Mapping) and isinstance(call.get("function"), Mapping)]
    return []


def _reply_of(ident: str) -> str:
    """The part that the calls of one reply share: their ids are ``native_<reply>_<number>``."""
    reply, _, number = ident.rpartition("_")
    return reply if reply.startswith("native_") and number.isdecimal() else ident


def note(runtime: object, messages: Sequence[object]) -> None:
    """Record the newest reply's commands if the files are as they were before it. Called once per step."""
    state = getattr(runtime, "_blind_witness_state", None)
    if not enabled() or not isinstance(state, MutableMapping):
        return
    revision = _revision(runtime)
    if revision is None:
        return
    held = state.get(STATE_KEY)
    unchanged = isinstance(held, Mapping) and held.get("revision") == revision
    calls = _last_reply(messages)
    ids = list(held.get("ids", ())) if unchanged else []
    if unchanged and all(tool in _READ_ONLY for _, tool in calls):
        ids += [ident for ident, tool in calls if tool == _TOOL and isinstance(ident, str) and ident not in ids]
    state[STATE_KEY] = {"revision": revision, "ids": ids[-MAX_KEPT:],
                        "newest": [ident for ident, _ in calls if isinstance(ident, str)]}


def shorten_history(rows: Sequence[MutableMapping]) -> None:
    """Keep only the start of long arguments in older action ledger rows, in place."""
    if not enabled():
        return
    newest = max((row["turn_index"] for row in rows if type(row.get("turn_index")) is int), default=0)
    for row in rows:
        if row.get("kind") == "unclassified_tool_action" and newest - row["turn_index"] >= _FULL_TURNS:
            row["arguments"] = _shortened(row["arguments"])


def _shortened(value: object) -> object:
    if isinstance(value, str) and len(value) > HISTORY_CHARS:
        return f"{value[:HISTORY_CHARS]} ...[{len(value) - HISTORY_CHARS} characters left out]"
    if isinstance(value, Mapping):
        return {key: _shortened(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_shortened(item) for item in value]
    return value


def shorten_old_note(message: Mapping, later: Sequence[Mapping]) -> Mapping:
    """``message``, or its bounded end when it is a planning note that later replies have acted on."""
    if not enabled() or sum(1 for row in later if row.get("tool_calls")) < _FULL_TURNS:
        return message
    from kernel_length_cutoff import working_note_with_tail_bytes

    return working_note_with_tail_bytes(message, OLD_NOTE_BYTES) or message


def _middle_cut(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit // 3
    return f"{text[:head]} ...[{len(text) - limit} characters left out]... {text[head - limit:]}"


def _result(record: object, journal: object) -> tuple[str, str, str] | None:
    """(command, exit status, output) of a finished foreground command."""
    if record is None or not record.completed:
        return None
    args = record.args if isinstance(record.args, Mapping) else {}
    command = args.get("command")
    if not isinstance(command, str) or not isinstance(record.observation, str) or args.get("background"):
        return None
    from kernel_wire_identity import public_wire_value

    # The result repeats the start of the command, then a status line, then the output. The command's own
    # lines can look like a status line, so the search starts behind them.
    observation = record.observation
    head = f"$ {command[:_ECHO_CHARS]}\n"
    start = observation.find(head)
    line = _STATUS.search(observation, start + len(head) if start >= 0 else 0)
    # It names a time limit; the recorded code is then only that of the signal.
    status = line[1] if line else "" if record.exit_code is None else str(record.exit_code)
    # Random ids and the host's own folders are replaced: a resumed run works in another folder.
    command, output = public_wire_value((command, observation[line.end():] if line else observation), journal)
    return (_own_text(" ".join(command.split())), status,
            _own_text("\n".join(text for text in output.splitlines() if text.strip())))


def _own_text(text: str) -> str:
    """``text`` without the lines that open and close this block."""
    for marker in (HEADER, FOOTER):
        text = text.replace(marker, f"({marker[1:-1]})")
    return text


def _entry(command: str, status: str, output: str) -> str:
    return (f"$ {_middle_cut(command, COMMAND_CHARS)}" + (f"\nexit {status}" if status else "")
            + f"\n{_middle_cut(output, OUTPUT_CHARS) or '(no output)'}")


def build(runtime: object) -> str:
    """The block for this request, or "" when no earlier result still applies."""
    state = getattr(runtime, "_blind_witness_state", None)
    held = state.get(STATE_KEY) if enabled() and isinstance(state, Mapping) else None
    if not isinstance(held, Mapping) or held.get("revision") != _revision(runtime):
        return ""
    from kernel_tool_tape import ToolTapeError, tape_for_run
    from kernel_wire_string_hygiene import sanitize_text

    try:
        tape = tape_for_run()
    except ToolTapeError:
        return ""
    newest = set(held["newest"])
    # The evidence block carries results of the newest reply (``kernel_unshown_results``). The ids that it
    # took count for that reply only: it is written again for every request.
    reply = {_reply_of(ident) for ident in newest}
    elsewhere = newest | {ident for ident in getattr(runtime, "_call_result_ids", ()) if _reply_of(ident) in reply}
    kept: list[str] = []
    left = TOTAL_BYTES
    # Newest first while the budget lasts. The newest call's own result is in its tool message.
    # An equal command with an equal result stands once, at its newest place.
    seen: set[tuple[str, str, str]] = set()
    for ident in reversed(held["ids"]):
        result = _result(tape.lookup(ident), getattr(runtime, "journal", None))
        if result is None or result in seen:
            continue
        seen.add(result)
        if ident in elsewhere:
            continue
        text = _entry(*result)
        left -= len(text.encode("utf-8")) + 1
        if left < 0:
            break
        kept.append(text)
    if not kept:
        return ""
    return sanitize_text("\n".join([
        HEADER,
        "Your source and test files have not changed since these commands ran, as far as StateFrame has seen. "
        "Other files, checks that StateFrame wrote, installed packages and background jobs are not followed, so run "
        "a command again if it depends on them. The result of your latest call is in its own tool message.",
        *reversed(kept), FOOTER]))[0]


__all__ = ["FOOTER", "HEADER", "STATE_KEY", "SWITCH", "build", "enabled", "note",
           "shorten_history", "shorten_old_note"]
