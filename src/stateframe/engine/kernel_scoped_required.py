"""Scoped required working set: keep the relevant editable files whole when the scope cannot all fit.

A scoped edit scope can hold files whose whole bytes exceed every request budget. Treating each as
required source then stops the run before the first send. This module ranks the editable files by
host facts only, admits them whole in rank order while the request fits, and leaves the rest
editable and navigable (path, size and the read tool). The edit scope itself is never changed.
"""
from __future__ import annotations

import ast
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import PurePosixPath

SCOPED_REQUIRED_ENV = "STATEFRAME_SCOPED_REQUIRED"
SELECTED_EVENT = "scoped_required_selected"
UNFIT_EVENT = "scoped_required_unfit"
INDEX_HEADER = "[Scoped source index]"
INDEX_LIMIT = 40
# Ranking parses only sources a person could plausibly read; bundles and minified files are skipped.
MAX_PARSE_CHARS = 1_000_000

# Rank tiers, best first. The letters are journaled as the reason for each file.
TIER_CHECK_IMPORT = "a"
TIER_TASK_NAMED = "b"
TIER_DIRECT_IMPORT = "c"
TIER_SCOPE_ORDER = "d"

_WORD = re.compile(r"[\w./-]+")


def scoped_required_mode() -> str:
    value = str(os.environ.get(SCOPED_REQUIRED_ENV, "off") or "off").strip().lower()
    if value not in {"off", "on"}:
        raise ValueError(f"{SCOPED_REQUIRED_ENV} must be off or on")
    return value


def enabled() -> bool:
    return scoped_required_mode() == "on"


@dataclass(frozen=True)
class RankInputs:
    """Host facts a ranker may use. Paths are in scope order; sources map path to text."""

    paths: tuple[str, ...]
    sources: Mapping[str, str]
    check_sources: Mapping[str, str]
    task_text: str


# A ranker returns (path, tier) for a subset of inputs.paths, best first. Paths it omits are
# appended in scope order. Injectable so a better relevance signal can replace the default.
Ranker = Callable[[RankInputs], Sequence[tuple[str, str]]]


def _imported_modules(source: str) -> list[tuple[str, tuple[str, ...]]]:
    """(module, names imported from it) per import statement."""
    if len(source) > MAX_PARSE_CHARS:
        return []
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return []
    found: list[tuple[str, tuple[str, ...]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.append((node.module, tuple(alias.name for alias in node.names)))
        elif isinstance(node, ast.Import):
            found.extend((alias.name, ()) for alias in node.names)
    return found


def _module_index(paths: Sequence[str]) -> dict[str, str]:
    """Dotted module name to path, also with leading directories stripped. First path wins."""
    index: dict[str, str] = {}
    for path in paths:
        if not path.endswith(".py"):
            continue
        parts = list(PurePosixPath(path).with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        for start in range(len(parts)):
            index.setdefault(".".join(parts[start:]), path)
    return index


def _module_path(module: str, index: Mapping[str, str]) -> str | None:
    path = index.get(module)
    if path is not None:
        return path
    head = index.get(module.split(".")[0])
    return head if head is not None and not head.endswith("__init__.py") else None


def _imported_paths(source: str, index: Mapping[str, str]) -> list[str]:
    found: list[str] = []
    for module, names in _imported_modules(source):
        submodules = [path for name in names if (path := index.get(f"{module}.{name}"))]
        # `from pkg import mod` imports pkg/mod.py; the package file only when a name is not a module.
        resolved = list(submodules)
        if len(submodules) < len(names) or not names:
            package = _module_path(module, index)
            if package is not None:
                resolved.append(package)
        found.extend(path for path in resolved if path not in found)
    return found


def _named_in_task(path: str, task: str, words: frozenset[str]) -> bool:
    if not task:
        return False
    pure = PurePosixPath(path)
    module = ".".join(pure.with_suffix("").parts)
    candidates = {path, module, pure.name}
    return any(item in words for item in candidates) or path in task


def default_ranker(inputs: RankInputs) -> list[tuple[str, str]]:
    """Check imports, then task-named files, then their direct imports, then scope order."""
    index = _module_index(inputs.paths)
    words = frozenset(item.strip(".,;:()'\"`") for item in _WORD.findall(inputs.task_text))
    chosen: dict[str, str] = {}
    for check in sorted(inputs.check_sources):
        for path in _imported_paths(inputs.check_sources[check], index):
            chosen.setdefault(path, TIER_CHECK_IMPORT)
    for path in inputs.paths:
        if path not in chosen and _named_in_task(path, inputs.task_text, words):
            chosen[path] = TIER_TASK_NAMED
    for path in list(chosen):
        for nested in _imported_paths(inputs.sources.get(path, ""), index):
            chosen.setdefault(nested, TIER_DIRECT_IMPORT)
    order = {tier: position for position, tier in enumerate(
        (TIER_CHECK_IMPORT, TIER_TASK_NAMED, TIER_DIRECT_IMPORT))}
    position = {path: number for number, path in enumerate(inputs.paths)}
    ranked = sorted((path for path in chosen if path in position),
                    key=lambda path: (order[chosen[path]], position[path]))
    return [(path, chosen[path]) for path in ranked]


def ranked_order(inputs: RankInputs, ranker: Ranker = default_ranker) -> list[tuple[str, str]]:
    """The full deterministic order: ranker output, then every other path in scope order."""
    known = set(inputs.paths)
    order: list[tuple[str, str]] = []
    for path, tier in ranker(inputs):
        if path in known and all(path != seen for seen, _ in order):
            order.append((path, tier))
    seen = {path for path, _ in order}
    order.extend((path, TIER_SCOPE_ORDER) for path in inputs.paths if path not in seen)
    return order


@dataclass(frozen=True)
class Selection:
    admitted: tuple[str, ...]
    navigable: tuple[str, ...]
    reasons: Mapping[str, str]
    floor_bytes_before: int
    floor_bytes_after: int
    cap: int
    skipped: Mapping[str, str]
    sizes: Mapping[str, int]

    def event(self) -> dict[str, object]:
        return {
            "admitted": list(self.admitted), "navigable": list(self.navigable), "paged": [],
            "reasons": dict(self.reasons), "skipped": dict(self.skipped),
            "floor_bytes_before": self.floor_bytes_before,
            "floor_bytes_after": self.floor_bytes_after, "cap": self.cap,
        }


def _page_bytes(slot: object) -> int:
    return len(slot.page.encode())


def split_slots(snapshot, check_paths: frozenset[str]) -> tuple[list, list]:
    """(check slots, scoped product slots) among the whole-file required sources."""
    required = [slot for slot in snapshot.sources if slot.kind == "task_source"]
    checks = [slot for slot in required if slot.identity.path in check_paths]
    products = [slot for slot in required if slot.identity.path not in check_paths]
    return checks, products


def with_slots(snapshot, drop: frozenset[str]):
    """The snapshot without the whole-file required slots of the given paths."""
    kept = tuple(slot for slot in snapshot.sources
                 if not (slot.kind == "task_source" and slot.identity.path in drop))
    return replace(snapshot, sources=kept)


def navigable_index(entries: Sequence[tuple[str, int]]) -> str:
    """One bounded host block listing editable files that are not shown whole."""
    if not entries:
        return ""
    lines = [INDEX_HEADER, (
        "These files are editable but not shown in full here. Read one with the read tool "
        "before editing it:")]
    lines.extend(f"- {path} ({size} bytes)" for path, size in entries[:INDEX_LIMIT])
    if len(entries) > INDEX_LIMIT:
        lines.append(f"- and {len(entries) - INDEX_LIMIT} more editable files")
    return "\n".join(lines)


def _without_index(text: str) -> str:
    """The text with any earlier scoped index block removed, so applying one twice is stable."""
    position = text.find(INDEX_HEADER)
    return text if position < 0 else text[:position].rstrip("\n")


def with_index(snapshot, entries: Sequence[tuple[str, int]]):
    base = _without_index(snapshot.public_check_output)
    block = navigable_index(entries)
    text = (base + "\n" if base else "") + block if block else base
    if text == snapshot.public_check_output:
        return snapshot
    return replace(snapshot, public_check_output=text)


def select(snapshot, check_paths: frozenset[str], task_text: str, *,
           trial: Callable[[object], object], ranker: Ranker = default_ranker,
           skipped: Mapping[str, str] | None = None):
    """Admit scoped files whole in rank order while the request fits.

    ``trial(snapshot)`` prices one candidate snapshot and returns a result that is falsy-safe
    for a block (callers pass a function returning ``None`` when it does not fit). Returns
    ``(selection, snapshot, result)`` for the richest fitting set, or ``(selection, None, None)``
    when the checks alone, or the top-ranked file together with them, do not fit.
    """
    checks, products = split_slots(snapshot, check_paths)
    pages = {slot.identity.path: _page_bytes(slot) for slot in products}
    check_bytes = sum(_page_bytes(slot) for slot in checks)
    before = check_bytes + sum(pages.values())
    inputs = RankInputs(
        tuple(slot.identity.path for slot in sorted(products, key=lambda s: s.admission_ordinal)),
        {slot.identity.path: slot.payload for slot in products},
        {slot.identity.path: slot.payload for slot in checks}, task_text)
    order = ranked_order(inputs, ranker)
    reasons = {path: tier for path, tier in order}
    sizes = {slot.identity.path: len(slot.payload.encode()) for slot in products}
    every = frozenset(pages)
    base = with_slots(snapshot, every)
    best = trial(base)
    if best is None:
        selection = Selection((), tuple(path for path, _ in order), reasons, before, check_bytes,
                              snapshot.byte_cap, dict(skipped or {}), sizes)
        return selection, None, None
    admitted: list[str] = []
    best_snapshot = base
    used = check_bytes
    for path, _tier in order:
        if not admitted and order[0][0] != path:
            break
        # The serialized wire holds at least every required page, so this bound never rejects
        # a set that fits. It only avoids pricing candidates that cannot.
        if used + pages[path] > snapshot.byte_cap:
            continue
        candidate = with_slots(snapshot, every - set(admitted) - {path})
        result = trial(candidate)
        if result is not None:
            admitted.append(path)
            used += pages[path]
            best, best_snapshot = result, candidate
    if order and not admitted:
        # Fail closed: not even the top-ranked file plus the checks fits (paging is not available).
        selection = Selection((), tuple(path for path, _ in order), reasons, before, check_bytes,
                              snapshot.byte_cap, dict(skipped or {}), sizes)
        return selection, None, None
    navigable = tuple(path for path, _ in order if path not in admitted)
    chosen = tuple(path for path, _ in order if path in admitted)
    selection = Selection(chosen, navigable, reasons, before, used, snapshot.byte_cap,
                          dict(skipped or {}), sizes)
    return selection, best_snapshot, best


def fits_selection(snapshot, check_paths: frozenset[str]) -> Selection:
    """Selection record for a request whose whole scoped floor fits unchanged."""
    checks, products = split_slots(snapshot, check_paths)
    total = sum(_page_bytes(slot) for slot in checks + products)
    ordered = sorted(products, key=lambda slot: slot.admission_ordinal)
    return Selection(tuple(slot.identity.path for slot in ordered), (),
                     {slot.identity.path: "fits" for slot in ordered}, total, total,
                     snapshot.byte_cap, {}, {slot.identity.path: len(slot.payload.encode())
                                              for slot in ordered})


MEMO_ATTR = "_scoped_required_memo"
LAST_ATTR = "_scoped_required_last"


def _skipped(runtime) -> dict[str, tuple[str, int]]:
    value = getattr(runtime, "_scoped_required_skipped", None)
    return dict(value) if isinstance(value, dict) else {}


def _index_entries(selection_sizes: Mapping[str, int], navigable: Sequence[str],
                   skipped: Mapping[str, tuple[str, int]]) -> list[tuple[str, int]]:
    entries = {path: selection_sizes.get(path, 0) for path in navigable}
    entries.update({path: size for path, (_reason, size) in skipped.items()})
    return sorted(entries.items())


def emit_selected(runtime, capture, selection: Selection) -> None:
    """Journal the required set once per change of selection."""
    signature = (selection.admitted, selection.navigable, tuple(sorted(selection.skipped.items())))
    if getattr(runtime, LAST_ATTR, None) == signature:
        return
    journal = getattr(capture, "journal", None)
    if journal is None:
        return
    try:
        setattr(runtime, LAST_ATTR, signature)
    except (AttributeError, TypeError):
        pass
    journal.emit(SELECTED_EVENT, request_id=getattr(capture, "request_id", None),
                 dispatch=False, **selection.event())


def not_selected_paths(plan: object) -> frozenset[str]:
    """Paths the engine's own source closure marks NOT_SELECTED and that carry no selected unit."""
    if not isinstance(plan, Mapping):
        return frozenset()
    selected = {str(unit.get("path")) for unit in plan.get("units", ()) if isinstance(unit, Mapping)}
    return frozenset(
        str(row.get("path")) for row in plan.get("omissions", ())
        if isinstance(row, Mapping) and str(row.get("status", "")).upper() == "NOT_SELECTED"
        and row.get("path") and str(row.get("path")) not in selected)


def apply_memo(runtime, snapshot, capture=None, plan: object = None):
    """Apply closure NOT_SELECTED facts and an earlier selection before any block.

    Files the closure marks NOT_SELECTED are never required: they stay navigable. Later turns
    start from the selection an earlier block produced. Files that can never be shown whole
    (huge, not text) are listed even when everything else fits.
    """
    memo = getattr(runtime, MEMO_ATTR, None)
    remembered = frozenset(memo["navigable"]) if isinstance(memo, dict) else frozenset()
    skipped = _skipped(runtime)
    checks = getattr(runtime, "_scoped_required_checks", frozenset())
    _checks, products = split_slots(snapshot, checks)
    sizes = {slot.identity.path: len(slot.payload.encode()) for slot in products}
    forced = not_selected_paths(plan) & frozenset(sizes)
    if not remembered and not skipped and not forced:
        return snapshot
    drop = frozenset(sizes) & (remembered | forced)
    if forced - remembered:
        try:
            setattr(runtime, MEMO_ATTR, {"navigable": tuple(sorted(drop)),
                                         "sizes": {path: sizes[path] for path in sorted(drop)}})
        except (AttributeError, TypeError):
            pass
        if capture is not None:
            kept = tuple(slot.identity.path for slot in sorted(
                products, key=lambda item: item.admission_ordinal) if slot.identity.path not in drop)
            before = sum(_page_bytes(slot) for slot in snapshot.sources if slot.kind == "task_source")
            after = sum(_page_bytes(slot) for slot in with_slots(snapshot, drop).sources
                        if slot.kind == "task_source")
            reasons = {path: ("not_selected" if path in forced else "ranked") for path in sorted(drop)}
            reasons.update({path: "closure" for path in kept})
            emit_selected(runtime, capture, Selection(
                kept, tuple(sorted(drop)), reasons, before, after, snapshot.byte_cap,
                {path: reason for path, (reason, _size) in skipped.items()}, sizes))
    narrowed = with_slots(snapshot, drop) if drop else snapshot
    return with_index(narrowed, _index_entries(sizes, sorted(drop), skipped))


def narrow(runtime, capture, snapshot, omission_snapshot, omission_trial, *, is_blocked,
           task_text: str | None, ranker: Ranker | None = None, ordinary_trial=None):
    """Rebuild the required set after a whole-scope block.

    Ordering contract with the frame-ceiling floor exception: the caller only narrows when the
    whole floor was refused even WITH the exception (``omission_trial``). The narrowed set is
    then priced inside the ordinary ceiling first (``ordinary_trial``, no exception), because
    the exception admits one floor that cannot be shrunk, not a floor we are free to choose.
    Only when not even the top-ranked file fits the ordinary room does the narrowed set go
    through the same exception check as any other required floor.

    Returns ``(snapshot, omission_result)`` for the richest fitting set, or ``None`` when the
    scope is not narrowed (no scoped files, or the top-ranked file plus the public checks do
    not fit), in which case the caller stops exactly as before.
    """
    checks = getattr(runtime, "_scoped_required_checks", frozenset())
    skipped = _skipped(runtime)
    _checks, products = split_slots(omission_snapshot, checks)
    if not products:
        return None
    sizes = {slot.identity.path: len(slot.payload.encode()) for slot in products}
    every = frozenset(sizes)
    # Files already moved to navigable (closure NOT_SELECTED, an earlier selection) are not in
    # this snapshot any more. They stay navigable and listed, whatever this narrowing picks.
    memo = getattr(runtime, MEMO_ATTR, None)
    earlier = {path: int(size) for path, size in (memo.get("sizes") or {}).items()
               if path not in sizes} if isinstance(memo, dict) else {}
    skipped_reasons = {path: reason for path, (reason, _size) in skipped.items()}
    chosen_ranker = ranker or getattr(runtime, "scoped_required_ranker", None) or default_ranker

    def attempt(price):
        def trial(candidate):
            missing = sorted(every - {slot.identity.path for slot in candidate.sources
                                      if slot.kind == "task_source"})
            outcome = price(with_index(candidate, _index_entries(sizes, missing, skipped)))
            return None if is_blocked(outcome[0]) else outcome

        return select(omission_snapshot, checks, task_text or "", trial=trial,
                      ranker=chosen_ranker, skipped=skipped_reasons)

    selection, best, outcome = (attempt(ordinary_trial) if ordinary_trial is not None
                                else (None, None, None))
    if best is None:
        selection, best, outcome = attempt(omission_trial)
    journal = getattr(capture, "journal", None)
    if best is None:
        if journal is not None:
            journal.emit(UNFIT_EVENT, request_id=getattr(capture, "request_id", None),
                         dispatch=False, scope_files=sorted(every),
                         required_bytes=selection.floor_bytes_before, cap=selection.cap)
        return None
    navigable = tuple(selection.navigable) + tuple(sorted(earlier))
    if earlier:
        selection = replace(selection, navigable=navigable, reasons={
            **selection.reasons, **{path: "not_selected" for path in earlier}})
    drop = frozenset(navigable)
    entries = _index_entries({**earlier, **sizes}, navigable, skipped)
    narrowed = with_index(with_slots(snapshot, drop), entries)
    try:
        setattr(runtime, MEMO_ATTR, {"navigable": navigable,
                                     "sizes": {**earlier, **{p: sizes[p] for p in selection.navigable if p in sizes}}})
    except (AttributeError, TypeError):
        pass
    emit_selected(runtime, capture, selection)
    return narrowed, outcome


def emit_fitting(runtime, capture, snapshot) -> None:
    """Journal the selection of a request whose whole scoped floor fit (nothing narrowed)."""
    if not enabled() or not getattr(snapshot, "hero_source_evidence", False):
        return
    checks = getattr(runtime, "_scoped_required_checks", frozenset())
    memo = getattr(runtime, MEMO_ATTR, None)
    if isinstance(memo, dict) and memo.get("navigable"):
        return
    selection = fits_selection(snapshot, checks)
    skipped = _skipped(runtime)
    if skipped:
        selection = replace(selection, skipped={path: reason for path, (reason, _s) in skipped.items()})
    emit_selected(runtime, capture, selection)


__all__ = [
    "INDEX_HEADER",
    "SCOPED_REQUIRED_ENV",
    "SELECTED_EVENT",
    "UNFIT_EVENT",
    "RankInputs",
    "Selection",
    "apply_memo",
    "default_ranker",
    "emit_fitting",
    "emit_selected",
    "enabled",
    "fits_selection",
    "narrow",
    "navigable_index",
    "ranked_order",
    "scoped_required_mode",
    "select",
    "split_slots",
    "with_index",
    "with_slots",
]
