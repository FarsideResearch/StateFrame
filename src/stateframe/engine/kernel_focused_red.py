"""Focused failing check: one validated, executed, failing host check shown in full.

Opt-in (``STATEFRAME_FOCUSED_RED``, off by default) on top of decoupled witnesses.
While at least one eligible host check fails on the current tree, each solver
request carries exactly one of them in full: its source (extracted mechanically
from the host's frozen copy) with the failing line marked from the real
traceback, and the observed-versus-expected text of a verbose execution. Every
other failing host check is reduced to a count. Public regressions keep their
own blocks.

Eligibility: only a host-written witness whose CURRENT code the check validator
rated ``consistent`` may take focus. Unreviewed, cannot-tell, unanchored, skipped
and retired checks are never promoted; with no eligible check the request is
exactly what it was without this switch. There is no multi-sample confirmation:
the validator's single cached verdict decides.

Lifecycle (state in the checkpointed witness rail under ``STATE_KEY``):
- EMPTY -> FOCUS(F): F is the first eligible failing check, regressions first
  (the existing order of the red budget), then the obligation's position in the
  extracted list (the order of the spec text), then the numeric id.
- FOCUS(F) stays while F fails at the current revision; after an edit that still
  fails, the fresh output is shown and, when it changed, one line quotes the
  failure seen before the edit.
- FOCUS(F) moves on only when F passes at a later revision or stops being
  eligible (retired, no longer consistent, withdrawn, no longer a product
  failure, unrenderable), or a renderable regression needs attention.
  Repeated requests alone never cause a change.
- F not executed at the current revision (bounded execution skipped it, or the
  tree changed since the last execution): reserve the focus and use ordinary disclosure.
Nothing here removes, requires or caps a solver action, and no rule about
accepting or deferring done changes. Every focus change is journaled.
"""
from __future__ import annotations

import ast
import hashlib
import os
import re
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from pathlib import Path

SWITCH = "STATEFRAME_FOCUSED_RED"
STATE_KEY = "focused_check"
LINES_KEY = "witness_lines"
UNFIT_KEY = "focused_check_unfit"
SOURCE_HEADER = 'check source (host-written; the line marked "# <== fails here" is the failing line):'
MARKER = "  # <== fails here"
ELISION = "# ..."
# Whole block, UTF-8 bytes. The ladder below trims setup, then the test body, then the observation.
BLOCK_BYTES = 4096
OBSERVATION_BYTES = 600
SHORT_OBSERVATION_BYTES = 300
BEFORE_LINE_BYTES = 160
WINDOW_LINES = 24
# Module-level names followed from the test into shared setup (imports always resolve).
SETUP_DEPTH = 2

EVENT_SELECTED = "focused_check_selected"
EVENT_SHOWN = "focused_check_shown"
EVENT_PASSED = "focused_check_passed"
EVENT_RELEASED = "focused_check_released"
EVENT_STALE = "focused_check_stale"
EVENT_UNFIT = "focused_check_unfit"
EVENT_DEFERRAL = "focused_check_deferral"

_VISIBLE_SOURCE = "visible_regression"
_VALIDATOR_KEY = "check_validator"
_CONSISTENT = "consistent"


def enabled() -> bool:
    """On only with the switch and decoupled witnesses (the rail that executes frozen copies)."""
    if os.environ.get(SWITCH, "off").strip().lower() != "on":
        return False
    import kernel_witness_execution as producer

    return producer._decoupled_active()


@dataclass(frozen=True)
class Focus:
    """The check in focus for this request and its rendered block."""

    verdict: object
    block: str
    ladder_step: int
    source_bytes: int


# Focus is held but its check has no failure to show at this revision (not run yet, or it
# stopped before its own assertion): no host check is shown in full and focus does not move.
HOLD = Focus(None, "", -1, 0)


def _rail(runtime: object) -> MutableMapping | None:
    rail = runtime if isinstance(runtime, MutableMapping) else getattr(runtime, "_blind_witness_state", None)
    return rail if isinstance(rail, MutableMapping) else None


def _emit(journal: object, kind: str, **fields: object) -> None:
    emit = getattr(journal, "emit", None)
    if callable(emit):
        emit(kind, **fields)


def _short(revision: object) -> str:
    text = str(revision or "")
    return text.partition(":")[2][:8] if ":" in text else text[:8]


def focused_id(rail: object) -> str | None:
    """The obligation in focus, read from checkpointed state (None when off or empty)."""
    rail = _rail(rail)
    if rail is None or not enabled():
        return None
    state = rail.get(STATE_KEY)
    ident = state.get("id") if isinstance(state, Mapping) else None
    return ident if isinstance(ident, str) and ident else None


# ---------------------------------------------------------------------------
# Eligibility


def validator_outcome(rail: Mapping, ident: str, digest: str) -> str:
    """The validator's verdict for this exact check code; anything but ``consistent`` is held back."""
    import kernel_check_validator as validator

    book = rail.get(_VALIDATOR_KEY)
    if not isinstance(book, Mapping) or not validator.enabled():
        return "unreviewed"
    try:
        if validator.settings().effort is None:
            return "unreviewed"
    except ValueError:
        return "unreviewed"
    for row in book.get("retired") or ():
        if isinstance(row, Mapping) and row.get("id") == ident and row.get("check_sha256") == digest:
            return "retired"
    cache = book.get("cache")
    spec = book.get("spec_sha256")
    if not isinstance(spec, str) or not re.fullmatch(r"[0-9a-f]{64}", spec) or not isinstance(cache, Mapping):
        return "unreviewed"
    entry = cache.get(f"{spec}:{digest}")
    if not isinstance(entry, Mapping) or entry.get("retire") is not False:
        return "retired" if isinstance(entry, Mapping) and entry.get("retire") is True else "unreviewed"
    outcome = entry.get("outcome")
    return outcome if isinstance(outcome, str) else "unreviewed"


def _witness_source(execution: Mapping, ident: str) -> Mapping | None:
    source = execution.get("sources", {}).get(ident)
    # Atom bindings carry a node and are never validated: they cannot take focus.
    if not isinstance(source, Mapping) or "node" in source or not isinstance(source.get("sha256"), str):
        return None
    return source


def _ineligible(rail: Mapping, execution: Mapping, ident: str) -> str | None:
    """None when the check may hold focus, else the reason it may not."""
    import kernel_witness_execution as producer

    source = _witness_source(execution, ident)
    if source is None or ident in producer.atom_checks(rail):
        return "withdrawn"
    outcome = validator_outcome(rail, ident, source["sha256"])
    if outcome == "retired":
        return "retired"
    if outcome != _CONSISTENT:
        return f"not_validated:{outcome}"
    return None


def _regression(execution: Mapping, reds: Sequence) -> bool:
    regressed = execution.get("regressed", {})
    return any(red.receipt_id in regressed for red in reds)


def _order_key(rail: Mapping, execution: Mapping, ident: str, reds: Sequence[object]) -> tuple:
    rows = rail.get("spec_obligations", {}).get("obligations") if isinstance(
        rail.get("spec_obligations"), Mapping) else ()
    position = next((index for index, row in enumerate(rows or ())
                     if isinstance(row, Mapping) and row.get("id") == ident), len(rows or ()))
    is_regressed = _regression(execution, reds)
    number = int(ident[1:]) if re.fullmatch(r"O[0-9]+", ident) else 1 << 30
    return (not is_regressed, position, number, ident)


# ---------------------------------------------------------------------------
# Source extraction and rendering


def _frozen_source(rail: Mapping, ident: str, digest: str) -> bytes | None:
    """The host's own frozen copy; the workspace file is never read (a solver edit cannot count)."""
    record = rail.get("witness_frozen", {}).get(ident)
    if not isinstance(record, Mapping) or record.get("sha256") != digest:
        return None
    path = Path(str(record.get("frozen") or ""))
    try:
        data = path.read_bytes() if path.is_absolute() else None
    except OSError:
        return None
    return data if data is not None and hashlib.sha256(data).hexdigest() == digest else None


def _names(node: ast.AST) -> set[str]:
    return {item.id for item in ast.walk(node) if isinstance(item, ast.Name)}


def _bound(node: ast.stmt) -> set[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {(alias.asname or alias.name).partition(".")[0] for alias in node.names}
    targets = node.targets if isinstance(node, ast.Assign) else (
        [node.target] if isinstance(node, (ast.AnnAssign, ast.AugAssign)) else [])
    return {item.id for target in targets for item in ast.walk(target) if isinstance(item, ast.Name)}


def _start(node: ast.stmt) -> int:
    decorators = getattr(node, "decorator_list", None) or ()
    return min([node.lineno, *(item.lineno for item in decorators)])


def _find_test(module: ast.Module, node_id: str) -> tuple[ast.stmt, ast.stmt | None] | None:
    """The test function named by the pytest node id, and its class when it has one."""
    parts = node_id.partition("::")[2].partition("[")[0].split("::")
    if not parts or not parts[-1]:
        return None
    scope: Sequence[ast.stmt] = module.body
    owner = None
    for name in parts[:-1]:
        owner = next((item for item in scope if isinstance(item, ast.ClassDef) and item.name == name), None)
        if owner is None:
            return None
        scope = owner.body
    test = next((item for item in scope if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and item.name == parts[-1]), None)
    return (test, owner) if test is not None else None


@dataclass(frozen=True)
class _Segment:
    start: int  # 1-based, inclusive (decorators included)
    end: int
    setup: bool
    header_end: int  # last line of the "def ...:" / "class ...:" header, else ``end``


def _header_end(statement: ast.stmt) -> int:
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and statement.body:
        return max(_start(statement), statement.body[0].lineno - 1)
    return statement.end_lineno or statement.lineno


def _segments(source: str, node_id: str) -> list[_Segment] | None:
    """Imports, shared setup the test reaches (depth-bounded) and the test itself, in file order."""
    module = ast.parse(source)
    found = _find_test(module, node_id)
    if found is None:
        return None
    test, owner = found
    anchor = owner if owner is not None else test
    wanted = _names(anchor) | {arg.arg for arg in test.args.args}
    chosen: dict[int, ast.stmt] = {}
    frontier = wanted
    for _depth in range(SETUP_DEPTH + 1):
        added: set[str] = set()
        for statement in module.body:
            if statement is anchor or id(statement) in chosen or not _bound(statement) & frontier:
                continue
            chosen[id(statement)] = statement
            if not isinstance(statement, (ast.Import, ast.ImportFrom)):
                added |= _names(statement)
        frontier = added
        if not frontier:
            break
    # Imports used by any rendered statement resolve too.
    used = wanted | {name for statement in chosen.values() for name in _names(statement)}
    for statement in module.body:
        if isinstance(statement, (ast.Import, ast.ImportFrom)) and _bound(statement) & used:
            chosen[id(statement)] = statement
    segments = [_Segment(_start(item), item.end_lineno or item.lineno, True, _header_end(item))
                for item in chosen.values()]
    segments.append(_Segment(_start(anchor), anchor.end_lineno or anchor.lineno, False, _header_end(anchor)))
    return sorted(segments, key=lambda segment: segment.start)


def _span(segment: _Segment, marker: int, *, signatures_only: bool, window: bool) -> list[int | None]:
    """Line numbers to print for one segment; None marks an elision."""
    holds_marker = segment.start <= marker <= segment.end
    if segment.setup and signatures_only and not holds_marker:
        return [*range(segment.start, segment.header_end + 1), *([None] if segment.header_end < segment.end else [])]
    if window and holds_marker:
        low = max(segment.header_end + 1, marker - WINDOW_LINES // 2)
        high = min(segment.end, marker + WINDOW_LINES // 2)
        return [*range(segment.start, segment.header_end + 1),
                *([None] if low > segment.header_end + 1 else []), *range(low, high + 1),
                *([None] if high < segment.end else [])]
    return list(range(segment.start, segment.end + 1))


def _render_lines(lines: Sequence[str], segments: Sequence[_Segment], marker: int, *,
                  signatures_only: bool, window: bool) -> list[str] | None:
    """Source lines with the failing line marked; None when the marker would not be printed."""
    out: list[str] = []
    marked = False
    for segment in segments:
        last = segment.start
        for number in _span(segment, marker, signatures_only=signatures_only, window=window):
            if number is None:
                # Indent the elision like the first hidden line.
                hidden = next((text for text in lines[last:segment.end] if text.strip()), "")
                indent = re.match(r"\s*", hidden).group(0)
                if not out or out[-1] != indent + ELISION:
                    out.append(indent + ELISION)
                continue
            last = number
            text = lines[number - 1].rstrip()
            if not text.strip():
                # A blank line would split the block when the volatile tail is cut into chunks.
                continue
            if number == marker:
                text += MARKER
                marked = True
            out.append(text)
    return out if marked else None


def _cut(text: str, limit: int) -> str:
    data = text.encode("utf-8")
    return text if len(data) <= limit else data[:limit].decode("utf-8", errors="ignore")


def render_block(label: str, verdict: object, source: bytes, witness_line: int, *,
                 others: int, before: Mapping | None) -> tuple[str, int, int] | None:
    """(block, ladder_step, source_bytes) or None when no faithful block fits the budget."""
    try:
        text = source.decode("utf-8")
        segments = _segments(text, verdict.node_id)
    except (UnicodeDecodeError, SyntaxError, ValueError, RecursionError):
        return None
    if segments is None:
        return None
    lines = text.splitlines()
    marker = witness_line if 0 < witness_line <= len(lines) else 0
    if not marker:
        return None
    node = verdict.node_id
    instance = node.partition("[")[2][:-1] if node.endswith("]") and "[" in node else ""
    observation = " ".join(str(verdict.observation).split())
    tail_lines = []
    if instance:
        tail_lines.append(f"failing instance: {instance}")
    for step, (signatures_only, window, limit) in enumerate((
            (False, False, OBSERVATION_BYTES), (True, False, OBSERVATION_BYTES),
            (True, True, OBSERVATION_BYTES), (True, True, SHORT_OBSERVATION_BYTES))):
        rendered = _render_lines(lines, segments, marker, signatures_only=signatures_only, window=window)
        if rendered is None:
            return None
        body = [
            f"[{label}] obligation={verdict.obligation_id} node={node}",
            SOURCE_HEADER, *rendered, *tail_lines,
            f"This check fails on the current tree: {_cut(observation, limit)}",
        ]
        if before:
            body.append(f"observed before your edit (revision {before['revision']}): "
                        f"{_cut(str(before['line']), BEFORE_LINE_BYTES)}")
        if others:
            body.append(f"{others} other generated check{'s' if others != 1 else ''} also "
                        f"fail{'' if others != 1 else 's'}.")
        from kernel_wire_string_hygiene import sanitize_text

        block = sanitize_text("\n".join(body))[0]
        if len(block.encode("utf-8")) <= BLOCK_BYTES:
            return block, step, len("\n".join(rendered).encode("utf-8"))
    return None


def is_block(text: object) -> bool:
    """True for a focused block (it is the only red block that carries check source)."""
    return (isinstance(text, str) and text.startswith("[generated check, failing")
            and f"\n{SOURCE_HEADER}\n" in text)


# ---------------------------------------------------------------------------
# Lifecycle


def _failure_line(observation: str) -> str:
    from kernel_red_group import failure_line

    return failure_line(observation)


def _obs_sha(observation: str) -> str:
    return hashlib.sha256(observation.encode("utf-8")).hexdigest()[:16]


def _candidate_rows(rail: Mapping, runtime: object) -> dict[str, list]:
    import kernel_witness_execution as producer

    groups: dict[str, list] = {}
    atoms = producer.atom_checks(rail)
    for red in producer.open_product_reds(runtime):
        if (red.outcome == "product_red" and red.source != _VISIBLE_SOURCE
                and red.obligation_id not in atoms):
            groups.setdefault(red.obligation_id, []).append(red)
    return groups


def _render_for(runtime: object, rail: Mapping, execution: Mapping, ident: str, reds: Sequence,
                state: Mapping, others: int) -> tuple[Focus | None, str | None]:
    import kernel_witness_execution as producer

    red = next((item for item in reds if item.node_id == state.get("node")), reds[0])
    source = _witness_source(execution, ident)
    data = _frozen_source(rail, ident, source["sha256"]) if source else None
    if data is None:
        return None, "source_unavailable"
    line = execution.get(LINES_KEY, {}).get(red.receipt_id, 0)
    if type(line) is not int or line <= 0:
        return None, "no_failing_line"
    rendered = render_block(producer.red_label(runtime, red), red, data, line,
                            others=others, before=state.get("before"))
    if rendered is None:
        return None, "unrenderable"
    block, step, size = rendered
    return Focus(red, block, step, size), None


def _new_state(ident: str, red: object, revision: str, digest: str) -> dict[str, object]:
    observation = str(red.observation)
    return {"id": ident, "check_sha256": digest, "since": revision, "revision": revision, "node": red.node_id,
            "obs": _obs_sha(observation), "line": _failure_line(observation)[:BEFORE_LINE_BYTES],
            "before": None, "shown": 0}


def _advance(state: MutableMapping, reds: Sequence, revision: str, digest: str) -> None:
    """New revision with the focused check still failing: record what changed since the last one."""
    red = next((item for item in reds if item.node_id == state.get("node")), reds[0])
    observation = str(red.observation)
    same_check = state.get("check_sha256") == digest and state.get("node") == red.node_id
    if same_check and state.get("revision") == revision:
        return
    changed = same_check and state.get("obs") != _obs_sha(observation)
    state["before"] = ({"revision": _short(state.get("revision")), "line": str(state.get("line", ""))}
                       if changed else None)
    state.update(revision=revision, node=red.node_id, check_sha256=digest, obs=_obs_sha(observation),
                 line=_failure_line(observation)[:BEFORE_LINE_BYTES])
    state.pop("stale", None)


def refresh(runtime: object, journal: object | None = None) -> Focus | None:
    """Advance the focus state machine on the current host data and return the block to show.

    Idempotent for unchanged inputs, so both request builders and the done gate may call it.
    """
    if not enabled():
        return None
    rail = _rail(runtime)
    if rail is None or rail.get("hold_proactive_reds"):
        return None
    import kernel_witness_execution as producer

    journal = journal if journal is not None else getattr(runtime, "journal", None)
    execution = rail.get("witness_execution")
    if not isinstance(execution, Mapping) or not execution.get("revision"):
        return None
    revision = str(execution["revision"])
    state = rail.get(STATE_KEY)
    state = state if isinstance(state, MutableMapping) and state.get("id") else None
    if not producer.reds_are_current(runtime):
        if state is None:
            return None
        return _hold(state, journal, revision, "tree_changed")
    groups = _candidate_rows(rail, runtime)
    reason = "first"
    if state is not None:
        ident = str(state["id"])
        released = _ineligible(rail, execution, ident)
        if released is None and ident in groups:
            # Interrupt only for a renderable regression. Never alternate between
            # checks of equal priority or give up a useful failure for an empty one.
            if execution.get("regressed") and not _regression(execution, groups[ident]):
                priority = _promote(runtime, rail, execution, groups, revision,
                                    "regression", journal, preempt=state)
                if priority is not None:
                    return priority
            _advance(state, groups[ident], revision, execution["sources"][ident]["sha256"])
            focus, unfit = _render_for(runtime, rail, execution, ident, groups[ident], state, len(groups) - 1)
            if focus is not None:
                state.update(ladder_step=focus.ladder_step, source_bytes=focus.source_bytes)
                return focus
            released = f"unfit:{unfit}"
        elif released is None:
            rows = [row for row in producer.current_verdicts(runtime) if row.obligation_id == ident]
            if not rows:
                # Not executed at this revision. Reserve its place without hiding other failures.
                return _hold(state, journal, revision, "not_executed")
            if all(row.outcome == "pass" for row in rows):
                _emit(journal, EVENT_PASSED, id=ident, revision=revision, since_revision=state.get("since"),
                      requests_shown=int(state.get("shown", 0)))
                reason = "passed"
            elif any(row.outcome == "product_red" for row in rows):
                # Still red but no longer an open failure (advisory or outside the delivery scope).
                released = "not_open"
            else:
                # The check stopped before its own assertion (for example the product no longer
                # imports). That is not a pass: keep focus and show it again once it fails again.
                return _hold(state, journal, revision, "no_assertion_reached")
        if released is not None:
            _emit(journal, EVENT_RELEASED, id=ident, revision=revision, reason=released,
                  requests_shown=int(state.get("shown", 0)))
            reason = "released"
        rail.pop(STATE_KEY, None)
    return _promote(runtime, rail, execution, groups, revision, reason, journal)


def _hold(state: MutableMapping, journal: object, revision: str, reason: str) -> Focus:
    if state.get("stale") != revision:
        state["stale"] = revision
        _emit(journal, EVENT_STALE, id=state["id"], revision=revision, reason=reason)
    return HOLD


def _promote(runtime: object, rail: MutableMapping, execution: Mapping, groups: Mapping,
             revision: str, reason: str, journal: object, *, preempt: Mapping | None = None) -> Focus | None:
    held: dict[str, list[str]] = {}
    candidates = []
    for ident, reds in groups.items():
        if preempt is not None and not _regression(execution, reds):
            continue
        why = _ineligible(rail, execution, ident)
        if why is None:
            candidates.append((_order_key(rail, execution, ident, reds), ident))
        else:
            held.setdefault(why, []).append(ident)
    for _key, ident in sorted(candidates):
        reds = groups[ident]
        state = _new_state(ident, reds[0], revision, execution["sources"][ident]["sha256"])
        focus, unfit = _render_for(runtime, rail, execution, ident, reds, state, len(groups) - 1)
        if focus is None:
            # Journaled once per check code and reason; the check simply cannot take focus.
            memo = rail.setdefault(UNFIT_KEY, {})
            key = f"{ident}:{execution['sources'][ident]['sha256']}:{unfit}"
            if key not in memo:
                memo[key] = revision
                _emit(journal, EVENT_UNFIT, id=ident, revision=revision, reason=unfit)
            continue
        state.update(ladder_step=focus.ladder_step, source_bytes=focus.source_bytes)
        if preempt is not None:
            _emit(journal, EVENT_RELEASED, id=preempt["id"], revision=revision,
                  reason="preempted_by_regression", requests_shown=int(preempt.get("shown", 0)))
        rail[STATE_KEY] = state
        _emit(journal, EVENT_SELECTED, id=ident, node=focus.verdict.node_id, revision=revision,
              receipt=focus.verdict.receipt_id, reason=reason, eligible_n=len(candidates),
              held={why: sorted(ids) for why, ids in sorted(held.items())},
              other_failing_n=len(groups) - 1, validator_outcome=_CONSISTENT)
        return focus
    return None


def note_shown(runtime: object, journal: object, focus_block: str, *, request_id: str, revision: object) -> None:
    """Journal a focused block that reached the exact wire and count it in the focus state."""
    rail = _rail(runtime)
    state = rail.get(STATE_KEY) if rail is not None else None
    if not isinstance(state, MutableMapping) or not state.get("id"):
        return
    state["shown"] = int(state.get("shown", 0)) + 1
    _emit(journal, EVENT_SHOWN, id=state["id"], node=state.get("node"), revision=revision,
          request_id=request_id, bytes=len(focus_block.encode("utf-8")),
          source_bytes=state.get("source_bytes"), ladder_step=state.get("ladder_step"),
          before_line=bool(state.get("before")), requests_shown=state["shown"])


def deferral_notice(runtime: object, journal: object | None = None) -> str | None:
    """Solver-facing text for a done deferral while a focused check fails, else None."""
    focus = refresh(runtime, journal)
    if focus is None or focus.verdict is None:
        return None
    rail = _rail(runtime)
    revision = rail["witness_execution"]["revision"] if rail is not None else ""
    ident = focus.verdict.obligation_id
    _emit(journal if journal is not None else getattr(runtime, "journal", None), EVENT_DEFERRAL,
          id=ident, revision=revision)
    return f"done deferred: generated check {ident} still fails at revision {_short(revision)}"


__all__ = [
    "BLOCK_BYTES",
    "EVENT_DEFERRAL",
    "EVENT_PASSED",
    "EVENT_RELEASED",
    "EVENT_SELECTED",
    "EVENT_SHOWN",
    "EVENT_STALE",
    "EVENT_UNFIT",
    "HOLD",
    "LINES_KEY",
    "MARKER",
    "SOURCE_HEADER",
    "STATE_KEY",
    "SWITCH",
    "Focus",
    "deferral_notice",
    "enabled",
    "focused_id",
    "is_block",
    "note_shown",
    "refresh",
    "render_block",
    "validator_outcome",
]
