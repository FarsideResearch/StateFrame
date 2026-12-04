"""Turn-1 read-first phase (stateframe-read-first/1).

Before the first solver request the host attaches the change's product modules in import
order, the public tests, and one run of the public tests on the unchanged starter, as one
user message placed right after the task. It is rendered once and never re-rendered, so it
joins the stable request prefix. Default off: STATEFRAME_READ_FIRST_PHASE.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from pathlib import Path

SWITCH = "STATEFRAME_READ_FIRST_PHASE"
BUDGET_ENV = "STATEFRAME_READ_FIRST_BYTES"
FORM_ENV = "STATEFRAME_READ_FIRST_FORM"
FORMS = ("tools", "attach", "instruction")
INSTRUCTION_FORM = ("Before any edit: read every product module and every test file, in import order "
                    "(dependencies first), then run the full test suite once.")
TOOL_RESULT_CHARS = 12_000
_READ_CAP = 20_000
DEFAULT_BUDGET = 64_000
SHARE_ENV = "STATEFRAME_READ_FIRST_REQUEST_SHARE"
DEFAULT_SHARE = 0.15          # of the request byte ceiling; 0.25 overflowed turn 1 live with a design note (84.7 > 82.0 KB)
MARKER = "[READ FIRST | stateframe-read-first/1 |"
END_MARKER = "[/READ FIRST]"
TASK_JOIN = "\n\n"


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    if environ is None:
        value = os.environ.get("STATEFRAME_READ_FIRST_PHASE", "off")
    else:
        value = env.get(SWITCH, "off")
    return str(value).strip().lower() in {"on", "1", "true"}


def form(environ: Mapping[str, str] | None = None) -> str:
    """attach (default): one block after the task; tools: host-run read/run_tests turns;
    instruction: one line in the task, the model does the reading itself.

    attach is the default because the tools form puts assistant/tool turns before later host
    user sections (design note), which the framefit5 working-set snapshot refuses
    (SOURCE_SNAPSHOT_UNSTABLE: BLOCKED with 0 requests)."""
    env = os.environ if environ is None else environ
    if environ is None:
        value = os.environ.get("STATEFRAME_READ_FIRST_FORM", "attach")
    else:
        value = env.get(FORM_ENV, "attach")
    value = str(value).strip().lower()
    return value if value in FORMS else "attach"


def budget(environ: Mapping[str, str] | None = None) -> int:
    raw = (os.environ.get("STATEFRAME_READ_FIRST_BYTES") if environ is None
           else environ.get(BUDGET_ENV))
    try:
        value = int(str(raw)) if raw is not None else DEFAULT_BUDGET
    except ValueError:
        return DEFAULT_BUDGET
    return value if value > 0 else DEFAULT_BUDGET


def share(environ: Mapping[str, str] | None = None) -> float:
    raw = (os.environ.get("STATEFRAME_READ_FIRST_REQUEST_SHARE") if environ is None
           else environ.get(SHARE_ENV))
    try:
        value = float(str(raw)) if raw is not None else DEFAULT_SHARE
    except ValueError:
        return DEFAULT_SHARE
    return value if 0 < value <= 1 else DEFAULT_SHARE


def block_cap(environ: Mapping[str, str] | None = None, request_ceiling: int | None = None) -> int:
    """Largest block the turn-1 request can carry. Every user message is a protected request
    section, so a block past this would make the request unsendable (rf3: 96114 > 82026 B)."""
    if request_ceiling is None:
        from kernel_request_budget import HARD_MAX_REQUEST_BYTES as request_ceiling
    return int(request_ceiling * share(environ))


def _subframe_child(d: Mapping[str, object]) -> bool:
    """Children run a 3-send unit; the parent already holds the read-first context."""
    module = sys.modules.get("kernel_unit_policy")
    active = getattr(module, "active", None) if module is not None else None
    if callable(active) and active() is not None:
        return True
    return bool(d.get("unit_spec") or d.get("subframe_scope"))


_SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "env", "node_modules", ".tox",
              ".pytest_cache", "site-packages", "_witness"}
_MAX_TESTS = 200


def _public_tests(d: Mapping[str, object], root: Path | None = None) -> list[str]:
    """Spec public checks plus every test file already in the starter workspace, path order.

    Hidden tests never live in the workspace; engine-written tests/_witness files are skipped.
    """
    raw = d.get("public_check_paths")
    if not isinstance(raw, (list, tuple)):
        raw = (d.get("test_path"),)
    found = {path for path in raw if isinstance(path, str) and path}
    if root is not None:
        for directory, names, files in os.walk(root):
            names[:] = sorted(name for name in names if name not in _SKIP_DIRS)
            for name in files:
                if name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py")):
                    found.add(Path(directory, name).relative_to(root).as_posix())
                    if len(found) >= _MAX_TESTS:
                        return sorted(found)
    return sorted(found)


def build(d: Mapping[str, object], root: str | Path, issue: str, journal: object = None,
          *, environ: Mapping[str, str] | None = None, python: str | None = None,
          request_ceiling: int | None = None) -> "Phase | None":
    """Build the read-first phase, or None when off, not applicable, or failing (fail open)."""
    if not enabled(environ) or _subframe_child(d):
        return None
    chosen = form(environ)
    if chosen == "instruction":
        _emit(journal, "read_first_phase", form=chosen)
        return Phase(chosen, INSTRUCTION_FORM, ())
    try:
        from kernel_read_first_order import plan as make_plan
        from kernel_read_first_render import render
        from kernel_read_first_suite import run_once

        root_path = Path(root)
        tests = _public_tests(d, root_path)
        cap = block_cap(environ, request_ceiling)
        file_budget = min(budget(environ), cap)
        planned = make_plan(root_path, issue, tests, file_budget)
        if not planned.entries:
            _emit(journal, "read_first_skipped", reason="NO_FILES")
            return None
        if python is None:
            from kernel_test_python import selected_test_python
            python = selected_test_python()
        kept = [entry.path for entry in planned.entries if entry.role == "public test"]
        suite = run_once(root_path, kept, python) if kept else None
        block = render(planned, suite)
        # Outlines, headers and the suite tail ride on top of the file budget. The planner fills
        # whole files by relevance (issue-named modules, their imports, importers, tests) and
        # outlines the rest; outlines that still overflow are dropped largest-first (one read away).
        # Search for the LARGEST file budget whose block fits: full text carried the measured lift.
        dropped: list[str] = []
        if len(block.encode("utf-8")) > cap:
            fitted = _fit(root_path, issue, tests, suite, render, make_plan, cap, file_budget)
            if fitted is not None:
                planned, block, dropped = fitted
            if dropped:
                _emit(journal, "read_first_outlines_dropped", paths=dropped[:200], count=len(dropped))
        if len(block.encode("utf-8")) > cap:
            _emit(journal, "read_first_skipped", reason="REQUEST_ROOM",
                  block_bytes=len(block.encode("utf-8")), cap=cap)
            return None
        turns = tool_turns(planned, suite, kept) if chosen == "tools" else ()
        if turns:
            _register_tool_ladder(planned, turns)
        sizes: list[int] = []
        if chosen == "attach":
            if request_ceiling is None:
                from kernel_request_budget import HARD_MAX_REQUEST_BYTES as request_ceiling
            sizes = _build_ladder(block, root_path, issue, tests, suite, render, make_plan,
                                  request_ceiling, file_budget)
    except Exception as error:  # noqa: BLE001 - an optional context organ must never stop the run
        _emit(journal, "read_first_failed", error_type=type(error).__name__)
        return None
    outlined = sum(1 for entry in planned.entries if entry.text is None)
    _emit(journal, "read_first_phase", form=chosen, scope=planned.scope, files=len(planned.entries) - outlined,
          outlined=outlined, file_bytes=planned.file_bytes, budget=planned.budget,
          block_bytes=len(block.encode("utf-8")), cap=cap,
          suite_exit=getattr(suite, "exit", None) if suite is not None else None)
    if planned.over_budget:
        _emit(journal, "read_first_over_budget", file_bytes=planned.file_bytes, budget=planned.budget,
              outlined_paths=[entry.path for entry in planned.entries if entry.text is None][:200])
    if sizes:
        _emit(journal, "read_first_ladder", rung_bytes=sizes)
    return Phase(chosen, block, turns)


LADDER_SHARES = (0.08, 0.04)
_LADDER: dict[str, str | None] = {}


def _fit(root_path: Path, issue: str, tests: Sequence[str], suite: object, render: object,
         make_plan: object, cap: int, file_budget: int):
    """Largest file budget whose block fits cap (outlines dropped largest-first); None if none fits."""
    def attempt(file_bytes: int):
        trial, trial_block, trial_dropped = _drop_outlines(
            make_plan(root_path, issue, tests, file_bytes), suite, render, cap)
        return (trial, trial_block, trial_dropped) if len(trial_block.encode("utf-8")) <= cap else None

    low, high, best = 0, file_budget - 1, None
    while low <= high:
        middle = (low + high) // 2
        found = attempt(middle)
        if found is not None:
            best, low = found, middle + 1
        else:
            high = middle - 1
    return best


def _build_ladder(block: str, root_path: Path, issue: str, tests: Sequence[str], suite: object,
                  render: object, make_plan: object, ceiling: int, file_budget: int) -> list[int]:
    """Smaller rungs of the attach block for the request budget's last-resort degrader."""
    rungs = [block]
    for fraction in LADDER_SHARES:
        cap = int(ceiling * fraction)
        if len(rungs[-1].encode("utf-8")) <= cap:
            continue
        fitted = _fit(root_path, issue, tests, suite, render, make_plan, cap, min(file_budget, cap))
        if fitted is None:
            continue
        text = fitted[1]
        if len(text.encode("utf-8")) < len(rungs[-1].encode("utf-8")) and text != rungs[-1]:
            rungs.append(text)
    for current, following in zip(rungs, [*rungs[1:], None]):
        _LADDER[current] = following
    _register_degrader()
    return [len(text.encode("utf-8")) for text in rungs]


TOOL_STUB = "[read-first body omitted for request room: call read on this path for its text]"
SUITE_TAIL_CHARS = 1_500
_TOOL_LADDER: dict[str, str] = {}


def _register_tool_ladder(planned: object, turns: Sequence[Mapping[str, object]]) -> None:
    """Tools form rungs per injected result: full text -> outline -> stub; suite output -> its tail.
    A tool result is never dropped (its call would dangle); it only shrinks."""
    results = [turn for turn in turns if turn.get("role") == "tool"]
    for entry, turn in zip(planned.entries, results):
        content = str(turn.get("content") or "")
        header = f"[{entry.path} "
        outline = _read_result(type("Outlined", (), {"path": entry.path, "text": None,
                                                     "source": getattr(entry, "source", "")})())
        stub = f"{header.rstrip()}] {TOOL_STUB}"
        if getattr(entry, "text", None) is not None and len(outline) < len(content):
            _TOOL_LADDER[content] = outline
            _TOOL_LADDER[outline] = stub
        elif len(stub) < len(content):
            _TOOL_LADDER[content] = stub
    for turn in results[len(planned.entries):]:
        content = str(turn.get("content") or "")
        if len(content) > SUITE_TAIL_CHARS + 200:
            head = content.split("\n", 1)[0]
            _TOOL_LADDER[content] = f"{head}\n[... earlier output omitted for request room ...]\n" + content[-SUITE_TAIL_CHARS:]
    _register_degrader()


def degrade(message: Mapping[str, object]) -> Mapping[str, object] | None:
    """Request-budget degrader: step a read-first block to its next smaller rung, then drop it.
    The block may stand alone or sit inside the task message (attach form folds it there).
    Tools form: shrink an injected read/suite result one rung (never dropped)."""
    content = message.get("content")
    if (message.get("role") == "tool" and str(message.get("tool_call_id", "")).startswith("inj_")
            and isinstance(content, str)):
        smaller = _TOOL_LADDER.get(content)
        return {**message, "content": smaller} if smaller is not None else message
    if not isinstance(content, str) or MARKER not in content:
        return message
    start = content.index(MARKER)
    end = content.find(END_MARKER, start)
    end = len(content) if end < 0 else end + len(END_MARKER)
    block = content[start:end]
    following = _LADDER.get(block)
    if following:
        return {**message, "content": content[:start] + following + content[end:]}
    if start == 0 and end == len(content):
        return None
    head = content[:start]
    if head.endswith(TASK_JOIN):
        head = head[:-len(TASK_JOIN)]
    return {**message, "content": head + content[end:]}


def _register_degrader() -> None:
    from kernel_request_budget import register_degrader
    register_degrader("read_first", 10, degrade)


def _drop_outlines(planned: object, suite: object, render: object, cap: int):
    """Last resort when even outlines overflow: drop the largest outlined module entries (they
    stay one read away) until the block fits. Full-text files and tests are never dropped here."""
    import dataclasses

    from kernel_read_first_render import outline

    entries = list(planned.entries)
    block = render(planned, suite)
    dropped: list[str] = []
    candidates = sorted((e for e in entries if e.text is None and e.role != "public test"),
                        key=lambda e: len(outline(e.source or "")), reverse=True)
    for entry in candidates:
        if len(block.encode("utf-8")) <= cap:
            break
        entries.remove(entry)
        dropped.append(entry.path)
        planned = dataclasses.replace(planned, entries=tuple(entries))
        block = render(planned, suite)
    return planned, block, dropped


@dataclass(frozen=True)
class Phase:
    form: str
    block: str                                  # attach block, or the instruction line
    turns: tuple[dict[str, object], ...]        # tools form: assistant calls + tool results


def _read_result(entry: object) -> str:
    text = getattr(entry, "text", None)
    body = text if isinstance(text, str) else _outline(getattr(entry, "source", ""))
    lines = body.splitlines()
    rendered = f"[{entry.path} lines 1-{len(lines)} of {len(lines)}]\n" + "".join(
        f"{number:5d}  {line}\n" for number, line in enumerate(lines, 1))
    return rendered[:_READ_CAP][:TOOL_RESULT_CHARS]


def _outline(source: str) -> str:
    from kernel_read_first_render import outline
    return outline(source)


def tool_turns(planned: object, suite: object, tests: Sequence[str]) -> tuple[dict[str, object], ...]:
    """One assistant message with every host call, then one tool result per call, in order."""
    calls: list[dict[str, object]] = []
    results: list[str] = []
    for entry in planned.entries:
        calls.append({"name": "read", "arguments": json.dumps({"path": entry.path})})
        results.append(_read_result(entry))
    if suite is not None:
        calls.append({"name": "run_tests", "arguments": json.dumps({"why": "full suite before any edit"})})
        results.append((f"pytest rc={suite.exit}\n" + str(getattr(suite, "output", "") or suite.tail))
                       [:TOOL_RESULT_CHARS])
    if not calls:
        return ()
    assistant = {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"inj_{index}", "type": "function", "function": call}
        for index, call in enumerate(calls)]}
    tools = [{"role": "tool", "tool_call_id": f"inj_{index}", "content": result}
             for index, result in enumerate(results)]
    return (assistant, *tools)


def insert(msgs: list[dict[str, object]], phase: "Phase | None") -> list[dict[str, object]]:
    """Place the phase once: tools at the end of the turn-1 prefix, attach after the task,
    instruction appended to the task message."""
    if phase is None or not phase.block:
        return msgs
    if any(isinstance(m, Mapping) and (MARKER in str(m.get("content") or "")
                                       or INSTRUCTION_FORM in str(m.get("content") or "")
                                       or any(isinstance(c, Mapping) and str(c.get("id", "")).startswith("inj_")
                                              for c in (m.get("tool_calls") or ())))
           for m in msgs):
        return msgs
    task = next((i for i, m in enumerate(msgs) if isinstance(m, Mapping) and m.get("role") == "user"), None)
    if phase.form == "instruction":
        if task is not None:
            msgs[task]["content"] = f"{msgs[task]['content']}\n\n{phase.block}"
        return msgs
    if phase.form == "tools" and phase.turns:
        msgs.extend(dict(turn) for turn in phase.turns)
        return msgs
    if task is not None and isinstance(msgs[task].get("content"), str):
        # Fold into the task: a separate user row after the task is the framefit5 newest-user
        # suffix at turn 1, which the working-set snapshot refuses (SOURCE_SNAPSHOT_UNSTABLE).
        msgs[task] = {**msgs[task], "content": f"{msgs[task]['content']}{TASK_JOIN}{phase.block}"}
        return msgs
    msgs.insert(len(msgs), {"role": "user", "content": phase.block})
    return msgs


def _emit(journal: object, kind: str, **fields: object) -> None:
    emit = getattr(journal, "emit", None)
    if callable(emit):
        emit(kind, **fields)


__all__: Sequence[str] = ("SWITCH", "BUDGET_ENV", "FORM_ENV", "Phase", "enabled", "form", "budget",
                          "build", "insert", "tool_turns", "share", "block_cap", "degrade")
