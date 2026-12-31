"""Finish panel: one block that tells the solver what it changed and whether it may finish.

Opt-in (``STATEFRAME_FINISH_PANEL``, off by default) on top of decoupled witnesses.

Why it exists. Recorded runs kept working long after their last edit for three reasons the
request itself caused: only one failing host-written check was shown and the others were a
bare count, so the solver went looking for the files; the source windows sit above the edit
history, so the solver took them for the starting code and read them again; and ``done`` was
refused without limit while any host-written check failed, even a wrong one.

What the panel carries, once the product differs from the starting code:
- the solver's own cumulative diff, with a statement that the source windows already contain it;
- once the project's checks are green, EVERY open host-written failure with its requirement,
  code and observed result, and what ``done`` will do.

Policy (``open_blockers`` is the single answer used by the text and by the done gate):
- HARD failures always hold ``done``: the project's own checks and registered exact-node checks.
- SOFT failures are the remaining host-written checks. They hold ``done`` until the exact
  failure reached the solver on an accepted request. A check that passed earlier in the run is
  listed first and says so. It can still be wrong, and a hold without an end left runs with
  finished work and no way to submit it. After delivery an explicit ``done`` submits
  and the failures stay listed as unresolved. ``done`` is deferred for soft failures at most
  once per product revision, so a block that cannot fit never holds a run open.

Nothing here marks a check passed, removes a check, ends a run or submits by itself.
State lives in the checkpointed witness rail under ``STATE_KEY``.
"""
from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

SWITCH = "STATEFRAME_FINISH_PANEL"
STATE_KEY = "finish_panel"
SOURCES_ATTR = "_finish_panel_sources"
HEADER = "[Your changes and finish status]"
FOOTER = "[End of finish status]"
_SOURCE_NOTE = "The source shown in this request is the code on disk now and already contains these changes."
_CHECKS_NOTE = "A model wrote extra checks from the task text."
_REGRESSED_NOTE = " (passed on your earlier code)"
_BRIEF_NOTE = ("The diff and the checks' code and results were left out of this request for space. If one of those "
               "failures was never shown in full, the first done call shows it instead of submitting.")
EVENT_SHOWN = "finish_panel_shown"
EVENT_RELEASED = "finish_panel_released_done"

DIFF_BYTES = 16000
CHECKS_BYTES = 8000
CHECK_BODY_BYTES = 1400
RESULT_BYTES = 300
REQUIREMENT_BYTES = 240
SHORT_RESULT_BYTES = 120

_VISIBLE_SOURCE = "visible_regression"


def enabled() -> bool:
    """On only with the switch and decoupled witnesses (the rail that executes frozen copies)."""
    if os.environ.get(SWITCH, "off").strip().lower() != "on":
        return False
    import kernel_witness_execution as producer

    return producer._decoupled_active()


def _rail(runtime: object) -> MutableMapping | None:
    rail = runtime if isinstance(runtime, MutableMapping) else getattr(runtime, "_blind_witness_state", None)
    return rail if isinstance(rail, MutableMapping) else None


def _execution(rail: Mapping | None) -> Mapping:
    value = rail.get("witness_execution") if rail is not None else None
    return value if isinstance(value, Mapping) else {}


def _emit(journal: object, kind: str, **fields: object) -> None:
    emit = getattr(journal, "emit", None)
    if callable(emit):
        emit(kind, dispatch=False, **fields)


def _cut(text: str, limit: int) -> str:
    data = text.encode("utf-8")
    return text if len(data) <= limit else data[:limit].decode("utf-8", errors="ignore") + "..."


# ---------------------------------------------------------------------------
# Policy


def split_reds(runtime: object, reds: Sequence) -> tuple[tuple, tuple]:
    """(hard, soft) for open failures at the current revision."""
    import kernel_witness_execution as producer

    atoms = producer.atom_checks(runtime)
    hard = tuple(red for red in reds if red.source == _VISIBLE_SOURCE or red.obligation_id in atoms)
    held = {red.receipt_id for red in hard}
    return hard, tuple(red for red in reds if red.receipt_id not in held)


def open_blockers(runtime: object, reds: Sequence) -> tuple:
    """The open failures that hold an explicit ``done`` now. Read-only."""
    if not enabled():
        return tuple(reds)
    rail = _rail(runtime)
    hard, soft = split_reds(runtime, reds)
    if rail is None or not soft:
        return (*hard, *soft)
    execution = _execution(rail)
    state = rail.get(STATE_KEY)
    if isinstance(state, Mapping) and state.get("deferred") == execution.get("revision"):
        return hard
    delivered = execution.get("delivered", {})
    return (*hard, *(red for red in soft if red.receipt_id not in delivered))


def note_deferral(runtime: object) -> None:
    """Record that ``done`` was deferred at this product revision."""
    rail = _rail(runtime)
    if not enabled() or rail is None:
        return
    rail[STATE_KEY] = {**dict(rail.get(STATE_KEY) or {}), "deferred": _execution(rail).get("revision")}


def note_release(runtime: object, journal: object, reds: Sequence) -> None:
    """Journal the open soft failures an accepted ``done`` leaves unresolved."""
    if enabled() and reds:
        _emit(journal, EVENT_RELEASED, ids=sorted({red.obligation_id for red in reds}),
              receipts=sorted(red.receipt_id for red in reds), revision=reds[0].revision)


def shown_at_current_revision(runtime: object) -> bool:
    """True when the solver already received this revision's complete finish status."""
    rail = _rail(runtime)
    if not enabled() or rail is None:
        return False
    state = rail.get(STATE_KEY)
    revision = _execution(rail).get("revision")
    return isinstance(state, Mapping) and revision is not None and state.get("shown") == revision


# ---------------------------------------------------------------------------
# Rendering


@dataclass(frozen=True)
class Panel:
    text: str
    listed: tuple  # soft failures whose result is in ``text``
    complete: bool  # finish status included and no open failure left out


def _requirement(rail: Mapping, ident: str) -> str:
    spec = rail.get("spec_obligations")
    rows = spec.get("obligations") if isinstance(spec, Mapping) else None
    row = next((item for item in rows or () if isinstance(item, Mapping) and item.get("id") == ident), None)
    if row is None:
        return ""
    source = row.get("source")
    quote = source.get("quote") if isinstance(source, Mapping) else None
    return _cut(" ".join(str(quote or row.get("obligation") or "").split()), REQUIREMENT_BYTES)


def _check_body(rail: Mapping, execution: Mapping, red: object) -> str:
    """The check's own code without imports or blank lines, the failing line marked when known."""
    import kernel_focused_red as focus

    source = execution.get("sources", {}).get(red.obligation_id)
    digest = source.get("sha256") if isinstance(source, Mapping) else None
    data = focus._frozen_source(rail, red.obligation_id, digest) if isinstance(digest, str) else None
    if data is None:
        return ""
    try:
        text = data.decode("utf-8")
        segments = focus._segments(text, red.node_id)
    except (UnicodeDecodeError, SyntaxError, ValueError, RecursionError):
        return ""
    if segments is None:
        return ""
    lines = text.splitlines()
    marker = execution.get(focus.LINES_KEY, {}).get(red.receipt_id, 0)
    if type(marker) is not int or not 0 < marker <= len(lines):
        marker = 0
    for window in (False, True) if marker else (False,):
        out = []
        for segment in segments:
            for number in focus._span(segment, marker, signatures_only=window, window=window):
                row = focus.ELISION if number is None else lines[number - 1].rstrip()
                if row.strip() and not row.startswith(("import ", "from ")):
                    out.append(row + (focus.MARKER if number == marker and marker else ""))
        body = "\n".join(out)
        if len(body.encode("utf-8")) <= CHECK_BODY_BYTES:
            return body
    return ""


def _order(rail: Mapping, reds: Sequence, regressed: frozenset) -> list:
    """Task order, with the checks the solver's own later change broke in front."""
    spec = rail.get("spec_obligations")
    rows = spec.get("obligations") if isinstance(spec, Mapping) else None
    place = {row.get("id"): index for index, row in enumerate(rows or ()) if isinstance(row, Mapping)}
    return sorted(reds, key=lambda red: (red.receipt_id not in regressed,
                                         place.get(red.obligation_id, len(place)), red.obligation_id, red.node_id))


def _check_lines(rail: Mapping, execution: Mapping, reds: Sequence,
                 regressed: frozenset) -> tuple[list[str], tuple]:
    """One entry per failure: full while the budget lasts, then one line each."""
    entries: list[str] = []
    listed: list = []
    short = []
    for red in reds:
        requirement = _requirement(rail, red.obligation_id)
        result = " ".join(str(red.observation).split())
        name = red.obligation_id + ("[" + red.node_id.partition("[")[2] if "[" in red.node_id else "")
        name += _REGRESSED_NOTE if red.receipt_id in regressed else ""
        short.append(f"- {name} for \"{_cut(requirement, SHORT_RESULT_BYTES)}\": {_cut(result, SHORT_RESULT_BYTES)}")
    budget = CHECKS_BYTES - sum(len(line.encode("utf-8")) + 1 for line in short)
    for red, line in zip(reds, short, strict=True):
        body = _check_body(rail, execution, red)
        full = (f"- {line[2:].partition(' for ')[0]} for \"{_requirement(rail, red.obligation_id)}\"\n{body}\n"
                f"result: {_cut(' '.join(str(red.observation).split()), RESULT_BYTES)}") if body else line
        extra = len(full.encode("utf-8")) - len(line.encode("utf-8"))
        if body and extra <= budget:
            budget -= extra
            entries.append(full)
        else:
            entries.append(line)
        listed.append(red)
    return entries, tuple(listed)


def own_diff(runtime: object) -> str:
    """The solver's product changes since the run started, or "" when there are none or no snapshot."""
    held = getattr(runtime, SOURCES_ATTR, None)
    if not isinstance(held, tuple) or len(held) != 3 or not isinstance(held[1], Mapping) or held[0] is None:
        return ""
    from kernel_own_diff import render_own_diff

    root, initial, created = Path(held[0]), held[1], held[2]
    # Only the run's own creations: the starting snapshot can be scoped, so an unlisted file is not new.
    paths = {path: root / path for path in initial}
    for item in sorted(map(str, created)):
        path = Path(item)
        with suppress(ValueError):
            relative = (path.relative_to(root) if path.is_absolute() else path).as_posix()
            if not relative.startswith("tests/") and "/tests/" not in relative:
                paths.setdefault(relative, root / relative)
    current: dict[str, str | None] = {}
    for relative, path in paths.items():
        try:
            current[relative] = path.read_text(errors="ignore") if path.is_file() else None
        except OSError:
            current[relative] = None
    return render_own_diff(initial, current, max_bytes=DIFF_BYTES, context=1)


def build(runtime: object) -> Panel | None:
    """The panel for the current state, or None while the product is unchanged. Pure for equal inputs."""
    if not enabled():
        return None
    diff = own_diff(runtime)
    if not diff:
        return None
    import kernel_witness_execution as producer
    from kernel_requirement_recheck import _green_now
    from kernel_wire_string_hygiene import sanitize_text

    # A blank line would split the block when the volatile tail is cut into chunks.
    rows = [HEADER, "Diff from the starting code to the files on disk now:",
            *(line for line in diff.splitlines() if line.strip()),
            _SOURCE_NOTE]
    rail = _rail(runtime)
    listed: tuple = ()
    complete = False
    if rail is not None and not rail.get("hold_proactive_reds") and _green_now(runtime):
        current = producer.reds_are_current(runtime)
        # Scheduled failures include the ones that are only reported and never hold done.
        hard, soft = split_reds(runtime, producer.scheduled_product_reds(runtime) if current else ())
        # A failure waiting for its turn on the wire is not listed, and it still refuses done.
        known = {red.receipt_id for red in (*hard, *soft)}
        hard += tuple(red for red in open_blockers(runtime, producer.open_product_reds(runtime) if current else ())
                      if red.receipt_id not in known)
        rows.append("The project's own checks pass on this code.")
        if soft:
            regressed = producer.own_regressions(runtime)
            entries, listed = _check_lines(rail, _execution(rail), _order(rail, soft, regressed), regressed)
            rows += [f"{_CHECKS_NOTE} {len(soft)} fail on this code. This is every "
                     "failure the host has found on it:", *entries,
                     "These are not the project's checks and can be wrong. Compare each one with the task. If the "
                     "task asks for that behavior, fix the product. If the check contradicts the task or tests "
                     "something the task does not ask for, leave the product as it is."]
        if hard:
            names = ", ".join(sorted({red.obligation_id if red.source != _VISIBLE_SOURCE else red.node_id
                                      for red in hard}))
            rows.append(f"done is refused while these fail: {_cut(names, RESULT_BYTES)}.")
        elif soft:
            rows.append("done is available now. It submits this code and reports the checks above as unresolved. "
                        "Call it when none of them needs a product change and the task is complete.")
        else:
            rows.append("done is available now and submits this code. Call it when the task is complete.")
        complete = current and not hard
    rows.append(FOOTER)
    return Panel(sanitize_text("\n".join(rows))[0], listed, complete)


@dataclass(frozen=True)
class SubmissionView:
    """The parts of a done decision the frame's permission fields read."""

    specifics: tuple[str, ...]
    decision: str = "ACCEPTED_UNCERTIFIED"
    blocker_ids: tuple[str, ...] = ()
    open_obligation_ids: tuple[str, ...] = ()


def submission_view(runtime: object) -> SubmissionView | None:
    """What the frame may say about done: the same answer the panel gives, or None when it does not decide."""
    panel = build(runtime)
    if panel is None or not panel.complete:
        return None
    return SubmissionView(tuple(dict.fromkeys(red.obligation_id for red in panel.listed)))


def project(projection: object, view: SubmissionView) -> object:
    """The frame's submission fields for ``view``. No attempt was made yet, so no completion verdict is shown."""
    from kernel_done_readiness_authority import project_f4_submission_state

    projected = project_f4_submission_state(projection, view)
    state = projected.get("state") if isinstance(projected, Mapping) else None
    if not isinstance(state, Mapping) or "completion" not in state:
        return projected
    return {**projected, "state": {key: value for key, value in state.items() if key != "completion"}}


def refresh_public_result(runtime: object, *, was_green: bool) -> None:
    """Rerun the project's checks after the host wrote generated checks beside passing code.

    New files in the test tree make the last pass stale. The request would rerun the checks itself, but only after
    its permission fields were written, so those would deny a finish the panel allows. The result is cached.
    """
    if not enabled() or not was_green:
        return
    from kernel_gate_switches import visible_refresh_enabled

    if visible_refresh_enabled():
        from kernel_visible_refresh import refresh

        refresh(runtime)


def is_block(text: object) -> bool:
    return isinstance(text, str) and text.startswith(HEADER + "\n") and text.endswith("\n" + FOOTER)


def brief(text: str) -> str:
    """The panel without its diff, check code and results, for a request that cannot hold all of it.

    What the source shows, which checks fail and what ``done`` will do stay: without them the solver
    reads its files again and cannot tell whether it is finished.
    """
    head, noted, rest = text.partition("\n" + _SOURCE_NOTE + "\n")
    if not noted or _BRIEF_NOTE in text:
        return text
    body, _, after = rest.partition("\n" + FOOTER)
    rows = [HEADER, *[line for line in head.splitlines() if line.startswith("Changed files:")][:1],
            _SOURCE_NOTE, _BRIEF_NOTE]
    names = [line[2:].partition(" for ")[0] for line in body.splitlines() if line.startswith("- ") and " for " in line]
    for line in body.splitlines():
        if line.startswith(_CHECKS_NOTE):
            rows.append(f"{_CHECKS_NOTE} {len(names)} fail on this code: {_cut(', '.join(names), RESULT_BYTES)}.")
        elif line.startswith(("The project's own checks pass", "These are not the project's checks", "done is ")):
            rows.append(line)
    return "\n".join([*rows, FOOTER]) + after


def apply(runtime: object, reds: Sequence[tuple], blocks: Sequence[str]) -> tuple[tuple, list[str]]:
    """Replace the generated-check blocks with the panel. Hard failures keep their own blocks."""
    panel = build(runtime)
    if panel is None:
        return tuple(reds), list(blocks)
    if not panel.listed:
        return tuple(reds), [*blocks, panel.text]
    replaced = {red.receipt_id for red in panel.listed}
    kept = tuple((red, text) for red, text in reds if red.receipt_id not in replaced)
    # Every soft failure is in the panel, so a grouped or summary block for one is a duplicate.
    return ((*kept, *((red, panel.text) for red in panel.listed)),
            [*dict.fromkeys(text for _, text in kept), panel.text])


def note_shown(runtime: object, journal: object, *, wire: bytes, user_text: Sequence[str],
               request_id: str) -> None:
    """Record the panel only when its exact bytes are on the accepted request."""
    if not enabled():
        return
    text = next((part[part.index(HEADER + "\n"):part.index("\n" + FOOTER) + len(FOOTER) + 1]
                 for part in user_text if HEADER + "\n" in part and "\n" + FOOTER in part), None)
    if text is None:
        return
    panel = build(runtime)
    if panel is None or panel.text != text:
        return
    rail = _rail(runtime)
    if rail is None:
        return
    revision = _execution(rail).get("revision")
    state = dict(rail.get(STATE_KEY) or {})
    first = panel.complete and state.get("shown") != revision
    if panel.complete:
        state["shown"] = revision
        rail[STATE_KEY] = state
    if first:
        _emit(journal, EVENT_SHOWN, request_id=request_id, revision=revision, bytes=len(text.encode("utf-8")),
              listed=sorted({red.obligation_id for red in panel.listed}))


__all__ = [
    "EVENT_RELEASED", "EVENT_SHOWN", "FOOTER", "HEADER", "Panel", "SOURCES_ATTR", "STATE_KEY", "SWITCH", "apply",
    "brief", "build", "enabled", "is_block", "note_deferral", "note_release", "note_shown", "open_blockers", "own_diff",
    "project", "refresh_public_result", "shown_at_current_revision", "split_reds", "submission_view",
]
