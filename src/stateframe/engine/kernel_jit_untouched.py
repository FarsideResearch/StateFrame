"""Surface design clauses by module ownership at green, closing, or the turn limit."""
from __future__ import annotations

import ast
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from kernel_wire_delivery import Expectation

SWITCH = "STATEFRAME_JIT_UNTOUCHED"
COVERAGE_SWITCH = "STATEFRAME_JIT_COVERAGE"
MODES = ("off", "on")
MAX_MODULES = 3
MAX_FILES = 2000
EDGE = "owner→untouched@green"
HEADER = ("[UNTOUCHED {path}] You have not changed this module yet. "
          "The parts of your design it must satisfy:")
COVERAGE_HEADER = ("[CLAUSES NOT YET COVERED: {path}] "
                   "Review these parts of your design against the current code:")
_USED = "_jit_untouched_checked"
_DELIVERED = "_jit_untouched_delivered"
_COVERAGE = "_jit_coverage"
_SKIP_DIRS = {"tests", "test", "backups", "_witness"}
_Trigger = Literal["green", "done", "limit"]
_Hit = tuple[int, bool, str]
_Owner = tuple[bool, int, str, list[_Hit]]


@dataclass
class _Coverage:
    checked: set[_Trigger] = field(default_factory=set)
    receipts: dict[bytes, tuple[Expectation, tuple[str, ...]]] = field(default_factory=dict)
    offered: bool = False


def mode(environ: Mapping[str, str] | None = None) -> str:
    values = os.environ if environ is None else environ
    value = values.get(SWITCH, "off").strip().lower()
    if value not in MODES:
        raise ValueError(f"{SWITCH} must be one of {', '.join(MODES)}")
    return value


def used(measurement: object) -> bool:
    """Whether the first green or closing boundary has already checked the note."""
    return bool(getattr(measurement, _USED, False))


def coverage_enabled() -> bool:
    return os.environ.get(COVERAGE_SWITCH, "off").strip().lower() == "on"


def _coverage(measurement: object) -> _Coverage:
    state = getattr(measurement, _COVERAGE, None)
    if state is None:
        state = _Coverage()
        setattr(measurement, _COVERAGE, state)
    return state


def track_receipt(measurement: object, receipt: Expectation | None, paragraphs: Sequence[str]) -> None:
    """Remember a queued marker and its paragraphs. Only settle() marks it delivered."""
    if receipt is None or not paragraphs:
        return
    try:
        receipts = _coverage(measurement).receipts
        prior = receipts.get(receipt.marker)
        if prior is None or not prior[0].delivered:
            receipts[receipt.marker] = (receipt, tuple(paragraphs))
    except Exception as error:  # noqa: BLE001 - coverage bookkeeping must not interrupt an edit
        _coverage_failed(measurement, "receipt", error)


def _product_modules(root: Path) -> Iterator[str]:
    from kernel_jit_clauses import eligible
    from stateframe.workcopy import _ignored

    for directory, dirs, files in os.walk(root):
        dirs[:] = sorted(name for name in dirs if name.casefold() not in _SKIP_DIRS
                         and not name.startswith(".") and not _ignored(name, True, Path(directory).name))
        for name in sorted(files):
            if name.startswith((".", "test_")) or name.endswith("_test.py") or name == "conftest.py":
                continue
            path = (Path(directory) / name).relative_to(root).as_posix()
            if path.isprintable() and eligible("edit", path) and not _ignored(name, False):
                yield path


def _clause_numbers(paragraph: str) -> set[str]:
    from kernel_jit_clauses import _CLAUSE_HEAD

    head = _CLAUSE_HEAD.match(paragraph)
    if head is not None:
        return {head.group(1)}
    return set(_CLAUSE_HEAD.findall(paragraph))


def _read_source(root: Path, path: str) -> str | None:
    from kernel_host_done_facts import _open_regular_nofollow

    try:
        with os.fdopen(_open_regular_nofollow(root, path), encoding="utf-8", errors="replace") as source:
            return source.read()
    except OSError:
        return None


def _alternation(patterns: Sequence[str]) -> str:
    return "|".join(f"(?:{pattern})" for pattern in patterns) or r"(?!)"


def _source_patterns(source: str) -> tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str]]:
    """Recognize declared identifiers separately from incidental prose matches."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError):
        tree = ast.Module(body=[], type_ignores=[])

    function_types = (ast.FunctionDef, ast.AsyncFunctionDef)
    # An unqualified word like "queue" could be a method name or ordinary prose.
    # A qualified, quoted, or called name makes the method reference specific.
    direct = set()
    functions = set()
    classes = set()
    top_level = set(tree.body)
    for node in ast.walk(tree):
        if not isinstance(node, (*function_types, ast.ClassDef)):
            continue
        name = node.name
        if name.startswith("_") or len(name) < 5:
            continue
        if isinstance(node, ast.ClassDef):
            classes.add(name)
            direct.add(name)
        else:
            functions.add(name)
            if node in top_level or "_" in name:
                direct.add(name)

    def names(symbols: set[str]) -> str:
        return rf"\b(?:{_alternation(sorted(map(re.escape, symbols)))})\b"

    methods = names(functions - direct)
    return (re.compile(rf"{names(direct)}|(?<=[.`]){methods}|{methods}(?=\()"),
            re.compile(names(functions), re.IGNORECASE), re.compile(names(classes), re.IGNORECASE))


def untouched_modules(root: str | os.PathLike[str], fired: set[str], note: str, issue: str, *,
                      delivered: set[tuple[str, str]] | None = None) -> list[tuple[str, list[str]]]:
    """Rank owners and fit whole paragraphs within the shared UTF-8 budget."""
    owners = _ranked_owners(Path(root).resolve(), fired, note, issue, delivered=delivered)
    return _fit_owners(owners, HEADER)


def _ranked_owners(workspace: Path, fired: set[str], note: str, issue: str, *,
                   delivered: set[tuple[str, str]] | None = None,
                   covered: set[str] | None = None) -> list[_Owner]:
    from kernel_jit_clauses import (
        _text_for,
        clause_texts,
        eligible,
        matched,
        module_patterns,
        paragraphs,
    )

    clauses = clause_texts(issue)
    texts = {paragraph: _text_for(paragraph, clauses) for paragraph in paragraphs(note)
             if covered is None or paragraph not in covered}
    if not texts:
        return []
    written = sorted(path for path in fired if eligible("edit", path))
    written_stems = re.compile(rf"\b(?:{_alternation([module_patterns(path, '', '')[0] for path in written])})\b",
                               re.IGNORECASE)
    written_matches = {path: set(matched(note, issue, path, "", _read_source(workspace, path) or ""))
                       for path in written}
    prior_numbers = {number for matches in written_matches.values() for paragraph in matches
                     for number in _clause_numbers(paragraph)}
    ranked_texts = []
    for paragraph, body in texts.items():
        numbers = _clause_numbers(paragraph)
        ranked_texts.append((paragraph, body, bool(written_stems.search(body)),
                             bool(numbers and numbers <= prior_numbers)))

    candidates: list[_Owner] = []
    paths = _product_modules(workspace)
    if covered is None:
        paths = islice(paths, MAX_FILES)
    for path in paths:
        if covered is None and path in fired:
            continue
        source = _read_source(workspace, path)
        if source is None:
            continue
        matches = None
        if covered is not None:
            matches = written_matches.get(path)
            if matches is None:
                matches = set(matched(note, issue, path, "", source))
        if matches is not None and texts.keys().isdisjoint(matches):
            continue
        stem_pattern = module_patterns(path, "", "")[0]
        stem = re.compile(rf"\b(?:{stem_pattern})\b", re.IGNORECASE)
        loose_stem = re.compile(stem_pattern, re.IGNORECASE)
        direct, functions, classes = _source_patterns(source)
        hits = []
        for paragraph, body, written_stem, previously_matched in ranked_texts:
            if matches is not None and paragraph not in matches:
                continue
            if delivered is not None and (path, paragraph) in delivered:
                continue
            if stem.search(body) or direct.search(body):
                tier = 2 if written_stem else 1
            elif loose_stem.search(body) or functions.search(body):
                tier = 2
            elif classes.search(body):
                tier = 3
            elif matches is None:
                continue
            else:
                tier = 4  # matched() also recognizes names the advisory ranker ignores.
            hits.append((tier, previously_matched, paragraph))
        if hits:
            candidates.append((path in fired, -sum(tier == 1 for tier, _, _ in hits), path, hits))
    return sorted(candidates)


def _fit_owners(candidates: Sequence[_Owner], header: str, *,
                deduplicate: bool = False) -> list[tuple[str, list[str]]]:
    from kernel_jit_clauses import budget

    items: list[tuple[str, list[str]]] = []
    remaining = budget()
    selected: set[str] = set()
    for _, _, path, hits in candidates:
        size = len(header.format(path=path).encode("utf-8")) + (2 if items else 0)
        kept = []
        for _, _, paragraph in sorted(hits, key=lambda hit: hit[:2]):
            if paragraph in selected:
                continue
            cost = 2 + len(paragraph.encode("utf-8"))
            if size + cost > remaining:
                continue
            size += cost
            kept.append(paragraph)
        if kept:
            items.append((path, kept))
            remaining -= size
            if deduplicate:
                selected.update(kept)
            if len(items) == MAX_MODULES:
                break
    return items


def render(items: Sequence[tuple[str, list[str]]], *, header: str = HEADER) -> str:
    return "\n\n".join("\n\n".join((header.format(path=path), *paragraphs)) for path, paragraphs in items)


def _applied_paths(measurement: object, root: Path) -> set[str]:
    """Reuse host write receipts so exclusion works with first-write clauses disabled too."""
    from kernel_post_edit_refresh import _changed_paths, _EDIT_KINDS

    paths: set[str] = set()
    for receipt in getattr(getattr(measurement, "owner", None), "_receipts", ()):
        if (isinstance(receipt, Mapping) and receipt.get("kind") in _EDIT_KINDS
                and receipt.get("result_class") == "APPLIED"):
            paths.update(_changed_paths(root, receipt, ()))
    return paths


def _deliver(measurement: object, items: list[tuple[str, list[str]]], trigger: _Trigger, *,
             coverage: bool = False) -> None:
    import kernel_wire_delivery as delivery

    try:
        import kernel_mg_slot as slot
    except ImportError:
        slot = None

    name = "jit_coverage" if coverage else "jit_untouched"
    slot_name = "coverage" if coverage else "untouched"
    header = COVERAGE_HEADER if coverage else HEADER
    track = coverage or coverage_enabled()
    for path, paragraphs in items:
        block = render([(path, paragraphs)], header=header)
        if slot is None:
            # carry() also registers the final serialized-wire delivery expectation.
            receipt = delivery.carry(name, block, marker=block if track else header.format(path=path),
                                     path=path, trigger=trigger)
        else:
            marker = slot.wire_marker(block)
            body = block.encode("utf-8")
            slot.offer(name=f"mg_{slot_name}", block=block, marker=marker, priority=4,
                       node_key=f"{slot_name}:{path}", node_hash=sha256(body).hexdigest(), measurement=measurement)
            receipt = delivery.expect(name, block if track else marker, content_bytes=len(body),
                                      path=path, trigger=trigger)
        if track:
            track_receipt(measurement, receipt, paragraphs)


def _journal(measurement: object, kind: str, **fields: object) -> None:
    emit = getattr(getattr(measurement, "journal", None), "emit", None)
    if callable(emit):
        emit(kind, dispatch=False, **fields)


def _coverage_failed(measurement: object, trigger: str, error: Exception) -> None:
    with suppress(Exception):  # a broken journal must not block the run either
        _journal(measurement, "jit_coverage_failed", trigger=trigger, error_type=type(error).__name__, edge=EDGE)


def fire_coverage(measurement: object, d: Mapping[str, object], brief: str, root: str | os.PathLike[str], *,
                  trigger: _Trigger, another_turn: bool = True) -> str | None:
    """Offer the still-uncovered paragraphs once per boundary."""
    state = None
    try:
        if not coverage_enabled():
            return None
        state = _coverage(measurement)
        # The limit trigger fires whenever uncovered paragraphs remain (an offered block that was cut
        # or folded never settles, so its paragraphs are still uncovered); "checked" keeps it to once.
        if trigger in state.checked:
            return None
        if trigger == "green":
            from kernel_requirement_recheck import _green_now

            if not _green_now(measurement):
                return None
        state.checked.add(trigger)
        note = getattr(measurement, "design_note", None)
        if not note:
            _journal(measurement, "jit_coverage_skipped", trigger=trigger, reason="no_note", edge=EDGE)
            return None
        from kernel_jit_clauses import timing

        workspace = Path(root).resolve()
        written = _applied_paths(measurement, workspace)
        jit = getattr(measurement, "jit_clause_state", None)
        if jit is not None and timing() == "after":
            # Before-write JIT records that a module was held, even without an applied edit.
            written.update(jit._fired)
        covered = {paragraph for receipt, paragraphs in state.receipts.values() if receipt.delivered
                   for paragraph in paragraphs}
        issue = str(d.get("_bridge_ordinary_brief") or d.get("msg") or brief or "")
        owners = _ranked_owners(workspace, written, str(note), issue, covered=covered)
        items = _fit_owners(owners, COVERAGE_HEADER, deduplicate=True)
        if not items or (trigger == "done" and not another_turn):
            reason = "none" if not owners else "budget" if not items else "no_turn"
            _journal(measurement, "jit_coverage_skipped", trigger=trigger, reason=reason, edge=EDGE)
            return None
        block = render(items, header=COVERAGE_HEADER)
        _deliver(measurement, items, trigger, coverage=True)
        state.offered = True
        _journal(measurement, "jit_coverage_fired", trigger=trigger, modules=[path for path, _ in items],
                 paragraphs=sum(len(paragraphs) for _, paragraphs in items), bytes=len(block.encode("utf-8")),
                 edge=EDGE)
        if trigger == "done":
            _journal(measurement, "jit_coverage_refused_done", trigger=trigger, edge=EDGE)
        return block
    except Exception as error:  # noqa: BLE001 - coverage is advisory even when inspection or delivery fails
        if state is not None:
            state.checked.add(trigger)
        _coverage_failed(measurement, trigger, error)
        return None


def fire(measurement: object, d: Mapping[str, object], brief: str, root: str | os.PathLike[str], *,
         trigger: Literal["green", "done"]) -> str | None:
    """Queue the advisory at the first eligible boundary and return its text."""
    try:
        if mode() == "off" or used(measurement):
            return None
        note = getattr(measurement, "design_note", None)
        if not note:
            _journal(measurement, "jit_untouched_skipped", reason="no_note", trigger=trigger)
            return None

        state = getattr(measurement, "jit_clause_state", None)
        fired = set() if state is None else state._fired
        delivered: set[tuple[str, str]] = getattr(measurement, _DELIVERED, set())
        issue = str(d.get("_bridge_ordinary_brief") or d.get("msg") or brief or "")
        workspace = Path(root).resolve()
        written = fired | _applied_paths(measurement, workspace)
        try:
            items = untouched_modules(workspace, written, str(note), issue, delivered=delivered)
        finally:
            setattr(measurement, _USED, True)
        if not items:
            _journal(measurement, "jit_untouched_skipped", reason="none", trigger=trigger)
            return None
        block = render(items)
        _deliver(measurement, items, trigger)
        delivered.update((path, paragraph) for path, paragraphs in items for paragraph in paragraphs)
        setattr(measurement, _DELIVERED, delivered)
        _journal(measurement, "jit_untouched_fired", trigger=trigger, modules=[path for path, _ in items],
                 bytes=len(block.encode("utf-8")), edge=EDGE)
        return block
    except Exception as error:  # noqa: BLE001 - repository inspection and delivery are advisory
        with suppress(Exception):  # a broken journal must not block the run either
            _journal(measurement, "jit_untouched_failed", trigger=trigger, error_type=type(error).__name__)
        return None
