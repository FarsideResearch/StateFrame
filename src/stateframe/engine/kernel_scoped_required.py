"""Scoped required working set: keep the relevant editable files whole when the scope cannot all fit.

A scoped edit scope can hold files whose whole bytes exceed every request budget. Treating each as
required source then stops the run before the first send. This module ranks the editable files by
host facts only, admits them whole in rank order while the request fits, and leaves the rest
editable and navigable (path, size and the read tool). The edit scope itself is never changed.

What gives way when not everything fits, in this order of precedence:

1. The user's task comes first. No file shortens it.
2. Small changed files, then small files the user named (the target, and paths in the task), then
   small public check files go in even if the newest tool reply gets shorter. Small are the smallest
   of them that together need at most a tenth of an ordinary request.
3. Larger changed and named files go in while the newest reply keeps at least as much text as they
   take together.
4. Every other file, by relevance, only takes room that the newest reply, which the model has not
   seen, leaves.
5. A page an earlier request already showed gives way to every file, but keeps at least 2,000
   bytes (or all of it, when it is shorter).

Old history and other optional host text may also give way to changed, named and small check files.
Loaded skills and a page of the user's task that no request has shown yet never give way to a file. A large public check file is
ranked with the product files. Files left out beside a large reply are offered again once the newest
replies are smaller.
"""
from __future__ import annotations

import ast
import json
import os
import re
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import PurePosixPath

SCOPED_REQUIRED_ENV = "STATEFRAME_SCOPED_REQUIRED"
SELECTED_EVENT = "scoped_required_selected"
UNFIT_EVENT = "scoped_required_unfit"
INDEX_HEADER = "[Scoped source index]"
INDEX_LIMIT = 40
# Stop pricing after this many files in a row did not fit. Each price renders a whole request.
MAX_CONSECUTIVE_MISSES = 12
# Changed, named and check files that together need at most this part of an ordinary request are
# shown even beside a reply that is cut.
SMALL_SHARE = 10
# Ranking parses only sources a person could plausibly read; bundles and minified files are skipped.
MAX_PARSE_CHARS = 1_000_000

# Rank tiers, best first. The letters are journaled as the reason for each file.
TIER_CHECK_IMPORT = "a"
TIER_TASK_NAMED = "b"
TIER_DIRECT_IMPORT = "c"
TIER_SCOPE_ORDER = "d"
TIER_CHECK_FILE = "check"
TIER_CHANGED = "changed"

_WORD = re.compile(r"[\w./-]+")
_NAME = re.compile(r"[^\W\d]\w{3,}")
_QUOTED = re.compile(r"`([^`\n]+)`")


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
    changed: tuple[str, ...] = ()
    named: tuple[str, ...] = ()


# A ranker returns (path, tier) for a subset of inputs.paths, best first. Paths it omits are
# appended in scope order. Injectable so a better relevance signal can replace the default.
Ranker = Callable[[RankInputs], Sequence[tuple[str, str]]]


@lru_cache(maxsize=512)
def _imported_modules(source: str, path: str = "") -> tuple[tuple[str, tuple[str, ...]], ...]:
    """(module, names imported from it) per import statement. Relative ones resolve from path."""
    if len(source) > MAX_PARSE_CHARS:
        return ()
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return ()
    package = PurePosixPath(path).parent.parts if path else ()
    found: list[tuple[str, tuple[str, ...]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            parts = [node.module] if node.module else []
            if node.level:
                if node.level > len(package):
                    continue
                parts = [*package[:len(package) - node.level + 1], *parts]
            if parts:
                found.append((".".join(parts), tuple(alias.name for alias in node.names)))
        elif isinstance(node, ast.Import):
            found.extend((alias.name, ()) for alias in node.names)
    return tuple(found)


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


def _imported_paths(source: str, index: Mapping[str, str], importer: str = "") -> list[str]:
    found: list[str] = []
    for module, names in _imported_modules(source, importer):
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


@lru_cache(maxsize=512)
def _names(source: str) -> frozenset[str]:
    return frozenset(_NAME.findall(source)) if len(source) <= MAX_PARSE_CHARS else frozenset()


def _task_names(task: str) -> frozenset[str]:
    """Identifiers the task writes as code; every longer word when it writes none."""
    quoted = {name for span in _QUOTED.findall(task) for name in _NAME.findall(span)}
    words = set(_NAME.findall(task))
    code = {word for word in words if "_" in word.strip("_") or not word[1:].islower() and not word.isupper()}
    return frozenset(quoted | code or words)


def relevance(sources: Mapping[str, str], task: str) -> dict[str, int]:
    """Weight of the task's identifiers each file uses. A name few files use counts for more."""
    wanted = _task_names(task)
    used = {path: _names(text) & wanted for path, text in sources.items()}
    spread: dict[str, int] = {}
    for names in used.values():
        for name in names:
            spread[name] = spread.get(name, 0) + 1
    return {path: sum(1_000 * len(sources) // spread[name] for name in names)
            for path, names in used.items()}


def named_files(paths: Iterable[str], task: str, target: str = "") -> tuple[str, ...]:
    """Files the user named: the target, then those the task names by path, in its order.

    A bare file name counts when only one file has it. A word that is a module name does not count.
    """
    words = [item.rstrip(".").removeprefix("./") for item in _WORD.findall(task)]
    known = set(paths)
    by_name: dict[str, list[str]] = {}
    for path in known:
        by_name.setdefault(PurePosixPath(path).name, []).append(path)
    named = [target] if target in known else []
    for word in words:
        owners = [word] if word in known else by_name.get(word, [])
        named.extend(owners if len(owners) == 1 else [])
    return tuple(dict.fromkeys(named))


def default_ranker(inputs: RankInputs) -> list[tuple[str, str]]:
    """Check imports, then task-named files, then their direct imports, then the rest.

    Files of one tier are ordered by how many of the task's identifiers they use, then by scope.
    """
    index = _module_index(inputs.paths)
    words = frozenset(item.strip(".,;:()'\"`") for item in _WORD.findall(inputs.task_text))
    chosen: dict[str, str] = {}
    for check in sorted(inputs.check_sources):
        for path in _imported_paths(inputs.check_sources[check], index, check):
            chosen.setdefault(path, TIER_CHECK_IMPORT)
    for path in inputs.paths:
        if path not in chosen and _named_in_task(path, inputs.task_text, words):
            chosen[path] = TIER_TASK_NAMED
    for path in list(chosen):
        for nested in _imported_paths(inputs.sources.get(path, ""), index, path):
            chosen.setdefault(nested, TIER_DIRECT_IMPORT)
    weight = relevance(inputs.sources, inputs.task_text)
    for path in inputs.paths:
        if weight.get(path):
            chosen.setdefault(path, TIER_SCOPE_ORDER)
    order = {tier: position for position, tier in enumerate(
        (TIER_CHECK_IMPORT, TIER_TASK_NAMED, TIER_DIRECT_IMPORT, TIER_SCOPE_ORDER))}
    position = {path: number for number, path in enumerate(inputs.paths)}
    ranked = sorted((path for path in chosen if path in position),
                    key=lambda path: (order[chosen[path]], -weight.get(path, 0), position[path]))
    return [(path, chosen[path]) for path in ranked]


def ranked_order(inputs: RankInputs, ranker: Ranker = default_ranker) -> list[tuple[str, str]]:
    """The full deterministic order: ranker output, then every other path in scope order.

    Files changed in this run come first, the latest change first. What the model read of them is
    out of date, so without their current text it would have to read them again. The files the user
    named follow.
    """
    known = set(inputs.paths)
    order: list[tuple[str, str]] = []
    for path, tier in ranker(inputs):
        if path in known and all(path != seen for seen, _ in order):
            order.append((path, tier))
    seen = {path for path, _ in order}
    order.extend((path, TIER_SCOPE_ORDER) for path in inputs.paths if path not in seen)
    changed = [path for path in inputs.changed if path in known]
    tiers = dict(order)
    named = [path for path in inputs.named if path in known and path not in changed]
    return [*((path, TIER_CHANGED) for path in changed),
            *((path, TIER_TASK_NAMED if tiers[path] == TIER_SCOPE_ORDER else tiers[path]) for path in named),
            *(row for row in order if row[0] not in changed and row[0] not in named)]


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
    checks_not_shown: Mapping[str, int] = field(default_factory=dict)

    def event(self) -> dict[str, object]:
        return {
            "admitted": list(self.admitted), "navigable": list(self.navigable), "paged": [],
            "reasons": dict(self.reasons), "skipped": dict(self.skipped),
            "floor_bytes_before": self.floor_bytes_before,
            "floor_bytes_after": self.floor_bytes_after, "cap": self.cap,
            **({"checks_not_shown": sorted(self.checks_not_shown)} if self.checks_not_shown else {}),
        }


def _page_bytes(slot: object) -> int:
    return len(slot.page.encode())


def split_slots(snapshot, check_paths: frozenset[str]) -> tuple[list, list]:
    """(check slots, scoped product slots) among the whole-file required sources."""
    required = [slot for slot in snapshot.sources if slot.kind == "task_source"]
    checks = [slot for slot in required if slot.identity.path in check_paths]
    products = [slot for slot in required if slot.identity.path not in check_paths]
    return checks, products


def without_optional_sources(snapshot):
    """The snapshot with only whole-file sources and pages the model fetched.

    Optional source windows only ever use room that is left over, and growing them renders the
    request many times. Pricing a file against the rest of the request does not need them.
    """
    kept = tuple(slot for slot in snapshot.sources if slot.kind == "task_source" or slot.capture_ids)
    return snapshot if len(kept) == len(snapshot.sources) else replace(snapshot, sources=kept)


def with_slots(snapshot, drop: frozenset[str]):
    """The snapshot without the whole-file required slots of the given paths."""
    kept = tuple(slot for slot in snapshot.sources
                 if not (slot.kind == "task_source" and slot.identity.path in drop))
    return replace(snapshot, sources=kept)


def navigable_index(entries: Sequence[tuple[str, int]], checks: Sequence[tuple[str, int]] = (),
                    changed: Sequence[str] = ()) -> str:
    """One bounded host block listing files that are not shown whole."""
    lines = []
    editable = ("These files are editable but not shown in full here. Read one with the read tool "
                "before editing it:")
    required = ("These test files are part of the public checks but not shown in full here. "
                "Read the parts you need with the read tool:")
    for rows, intro, more in ((entries, editable, "more editable files"),
                              (checks, required, "more test files")):
        if not rows:
            continue
        lines.append(intro)
        lines.extend(f"- {path} ({size} bytes{', changed in this run' if path in changed else ''})"
                     for path, size in rows[:INDEX_LIMIT])
        if len(rows) > INDEX_LIMIT:
            lines.append(f"- and {len(rows) - INDEX_LIMIT} {more} "
                         f"({sum(size for _, size in rows[INDEX_LIMIT:])} bytes); search to find them")
    return "\n".join([INDEX_HEADER, *lines]) if lines else ""


def with_index(snapshot, entries: Sequence[tuple[str, int]], checks: Sequence[tuple[str, int]] = (),
               changed: Sequence[str] = ()):
    """The snapshot with this list of files it leaves out, in place of any earlier list."""
    index = navigable_index(entries, checks, changed)
    return snapshot if index == snapshot.source_index else replace(snapshot, source_index=index)


def small_files(preferred: Mapping[str, int], checks: Mapping[str, int], byte_cap: int) -> frozenset[str]:
    """The changed, named and check files that together need only a small part of a request.

    The smallest come first, so that one larger file never uses up the share of the others.
    """
    chosen: dict[str, int] = {}
    for sizes in (preferred, checks):
        for path in sorted(sizes, key=sizes.__getitem__):
            if path not in chosen and sum(chosen.values()) + sizes[path] <= byte_cap // SMALL_SHARE:
                chosen[path] = sizes[path]
    return frozenset(chosen)


def select(snapshot, check_paths: frozenset[str], task_text: str, *,
           trial: Callable[[object], object], ranker: Ranker = default_ranker,
           skipped: Mapping[str, str] | None = None, byte_cap: int | None = None,
           costs_more: Callable[[object, object], bool] | None = None, changed: tuple[str, ...] = (),
           named: tuple[str, ...] = (), small: frozenset[str] = frozenset()):
    """Admit scoped files whole in rank order while the request fits.

    ``trial(snapshot)`` prices one candidate snapshot and returns a result that is falsy-safe
    for a block (callers pass a function returning ``None`` when it does not fit). Returns
    ``(selection, snapshot, result)`` for the richest fitting set, or ``(selection, None, None)``
    when the checks alone, or the top-ranked file together with them, do not fit.

    ``byte_cap`` is the room ``trial`` prices against when it is not the snapshot's own.
    ``costs_more(result, first)`` refuses a further file that takes room from the rest of the
    request, compared with the result that held only the first files.
    ``changed`` files go first and are left out one by one when they do not fit. They and the files
    the user ``named`` may take room from older parts of the request. The ``small`` ones among them
    go before all others; they never stand in for the top-ranked file.
    """
    room = snapshot.byte_cap if byte_cap is None else byte_cap
    checks, products = split_slots(snapshot, check_paths)
    pages = {slot.identity.path: _page_bytes(slot) for slot in products}
    check_bytes = sum(_page_bytes(slot) for slot in checks)
    before = check_bytes + sum(pages.values())
    inputs = RankInputs(
        tuple(slot.identity.path for slot in sorted(products, key=lambda s: s.admission_ordinal)),
        {slot.identity.path: slot.payload for slot in products},
        {slot.identity.path: slot.payload for slot in checks}, task_text, changed, named)
    order = ranked_order(inputs, ranker)
    top_path = next((path for path, tier in order if tier != TIER_CHANGED), None)
    order.sort(key=lambda row: row[0] not in small)
    early = small - set(changed)
    reasons = {path: tier for path, tier in order}
    sizes = {slot.identity.path: len(slot.payload.encode()) for slot in products}
    every = frozenset(pages)
    preferred = {*changed, *named}
    base = with_slots(snapshot, every)
    best = trial(base)
    if best is None:
        selection = Selection((), tuple(path for path, _ in order), reasons, before, check_bytes,
                              snapshot.byte_cap, dict(skipped or {}), sizes)
        return selection, None, None
    admitted: list[str] = []
    best_snapshot = base
    used = check_bytes
    first = None
    misses = 0
    for path, tier in order:
        if (top_path not in admitted and early.issuperset(admitted)
                and tier != TIER_CHANGED and path != top_path and path not in early):
            break
        # The serialized wire holds at least every required page, so this bound never rejects
        # a set that fits. It only avoids pricing candidates that cannot.
        if used + pages[path] > room:
            continue
        if misses >= MAX_CONSECUTIVE_MISSES:
            continue
        candidate = with_slots(snapshot, every - set(admitted) - {path})
        result = trial(candidate)
        if (result is not None and first is not None and path not in preferred
                and costs_more is not None and costs_more(result, first)):
            result = None
        if result is None:
            misses += 1
            continue
        misses = 0
        first = result if first is None or path in preferred else first
        admitted.append(path)
        used += pages[path]
        best, best_snapshot = result, candidate
    if order and top_path not in admitted and early.issuperset(admitted):
        # Fail closed: not even the top-ranked file plus the checks fits (paging is not available).
        selection = Selection((), tuple(path for path, _ in order), reasons, before, check_bytes,
                              snapshot.byte_cap, dict(skipped or {}), sizes)
        return selection, None, None
    navigable = tuple(path for path, _ in order if path not in admitted)
    chosen = tuple(path for path, _ in order if path in admitted)
    selection = Selection(chosen, navigable, reasons, before, used, snapshot.byte_cap,
                          dict(skipped or {}), sizes)
    return selection, best_snapshot, best


def shrink(snapshot, check_paths: frozenset[str], task_text: str, *, trial, top_trial=None,
           costs_more, ranker: Ranker = default_ranker, skipped: Mapping[str, str] | None = None,
           need_top: bool, changed: tuple[str, ...] = (),
           named: tuple[str, ...] = (), small: frozenset[str] = frozenset()):
    """Rank check files with the product files and admit whole files while the request fits.

    With ``need_top`` the top-ranked product file must be shown whole (``top_trial`` prices it when
    ``trial`` refuses it). Without it, a request that shows no whole file at all is still offered:
    every file is then listed for reading. Returns the same triple as ``select``.
    """
    checks, products = split_slots(snapshot, check_paths)
    inputs = RankInputs(
        tuple(slot.identity.path for slot in sorted(products, key=lambda s: s.admission_ordinal)),
        {slot.identity.path: slot.payload for slot in products},
        {slot.identity.path: slot.payload for slot in checks}, task_text, changed, named)
    ranked = ranked_order(inputs, ranker)
    top_path = next((path for path, tier in ranked if tier != TIER_CHANGED), None)
    ranked.sort(key=lambda row: row[0] not in small)
    early = small - set(changed)
    weight = relevance(inputs.check_sources, task_text)
    ranked_checks = [(slot.identity.path, TIER_CHECK_FILE) for slot in sorted(
        checks, key=lambda s: (-weight[s.identity.path], s.admission_ordinal))]
    split = next((number for number, (_path, tier) in enumerate(ranked) if tier == TIER_SCOPE_ORDER),
                 len(ranked))
    if split == sum(tier == TIER_CHANGED for _path, tier in ranked) < len(ranked):
        split += 1
    # Small check files count like files the user named, so they follow the small ones of those.
    lead = sum(path in small for path, _tier in ranked)
    close = [row for row in ranked_checks if row[0] in small]
    order = [*ranked[:lead], *close, *ranked[lead:split],
             *(row for row in ranked_checks if row[0] not in small), *ranked[split:]]
    pages = {slot.identity.path: _page_bytes(slot) for slot in (*checks, *products)}
    sizes = {slot.identity.path: len(slot.payload.encode()) for slot in (*checks, *products)}
    every = frozenset(pages)
    preferred = {*changed, *named, *small}
    best_snapshot = with_slots(snapshot, every)
    best = first = None if need_top else trial(best_snapshot)
    admitted: list[str] = []
    used = misses = 0
    for path, _tier in order:
        top = need_top and path == top_path and early.issuperset(admitted)
        if misses >= MAX_CONSECUTIVE_MISSES:
            continue
        if used + pages[path] > snapshot.byte_cap and not (top and top_trial is not None):
            if top:
                break
            continue
        candidate = with_slots(snapshot, every - set(admitted) - {path})
        result = trial(candidate) if used + pages[path] <= snapshot.byte_cap else None
        only_top = False
        if result is None and top and top_trial is not None:
            result, only_top = top_trial(candidate), True
        if result is not None and first is not None and path not in preferred and costs_more(result, first):
            result = None
        if result is None:
            if top:
                break
            misses += 1
            continue
        misses = 0
        # A check file alone does not decide what the first product file may cost.
        if path in small and path in check_paths:
            first = first and result
        elif first is None or path in preferred:
            first = result
        admitted.append(path)
        used += pages[path]
        best, best_snapshot = result, candidate
        if only_top:
            break
    left = {path: sizes[path] for path, tier in order if tier == TIER_CHECK_FILE and path not in admitted}
    selection = Selection(
        tuple(path for path, _ in ranked if path in admitted),
        tuple(path for path, _ in ranked if path not in admitted), dict(order),
        sum(pages.values()), used, snapshot.byte_cap, dict(skipped or {}),
        {path: sizes[path] for path, _ in ranked}, left)
    return selection, best_snapshot if best is not None else None, best


def fits_selection(snapshot, check_paths: frozenset[str]) -> Selection:
    """Selection record for a request whose whole scoped floor fits unchanged."""
    checks, products = split_slots(snapshot, check_paths)
    total = sum(_page_bytes(slot) for slot in checks + products)
    ordered = sorted(products, key=lambda slot: slot.admission_ordinal)
    return Selection(tuple(slot.identity.path for slot in ordered), (),
                     {slot.identity.path: "fits" for slot in ordered}, total, total,
                     snapshot.byte_cap, {}, {slot.identity.path: len(slot.payload.encode())
                                              for slot in ordered})


# Choices already made in this process, by everything that decided them. One request is prepared
# several times before it is sent, and pricing the same files again gives the same answer.
_CHOICES: OrderedDict[object, tuple[Selection, tuple]] = OrderedDict()
_MAX_CHOICES = 4

MEMO_ATTR = "_scoped_required_memo"
LEFT_OUT_ATTR = "_scoped_required_left_out"
LAST_ATTR = "_scoped_required_last"


def changed_files(runtime, applied_edits: Iterable[object] = (),
                  read_paths: frozenset[str] = frozenset()) -> tuple[str, ...]:
    """Files the model works with that changed in this run, the latest change first.

    ``applied_edits`` are the edits the frame reports. What a command changed is in the host's
    receipts of its effects. It counts only for files the model has edited or read, so a command
    that touches the whole tree does not push out the files the model is working with.
    """
    edits = [(row["file"], row.get("turn")) for row in applied_edits
             if isinstance(row, Mapping) and isinstance(row.get("file"), str)]
    known = read_paths | {path for path, _turn in edits}
    receipts = getattr(getattr(runtime, "owner", None), "_receipts", ())
    effects = [(row.get("path"), receipt.get("turn")) for receipt in receipts if isinstance(receipt, Mapping)
               for row in receipt.get("changed_files") or () if isinstance(row, Mapping)]
    last: dict[str, int] = {}
    for path, turn in [*edits, *(row for row in effects if row[0] in known)]:
        last[path] = max(last.get(path, 0), turn if type(turn) is int else 0)
    return tuple(sorted(last, key=lambda path: (-last[path], path)))


def _changed(runtime) -> tuple[str, ...]:
    """Files changed since the run started, the latest change first."""
    value = getattr(runtime, "_scoped_required_changed", None)
    return value if isinstance(value, tuple) else ()


def _skipped(runtime) -> dict[str, tuple[str, int]]:
    value = getattr(runtime, "_scoped_required_skipped", None)
    return dict(value) if isinstance(value, dict) else {}


def _index_entries(selection_sizes: Mapping[str, int], navigable: Sequence[str],
                   skipped: Mapping[str, tuple[str, int]]) -> list[tuple[str, int]]:
    entries = {path: selection_sizes.get(path, 0) for path in navigable}
    entries.update({path: size for path, (_reason, size) in skipped.items()})
    if len(entries) <= INDEX_LIMIT:
        return sorted(entries.items())
    # Only the first INDEX_LIMIT paths are named, so the best-ranked ones come first.
    ranked = [*navigable, *sorted(path for path in entries if path not in set(navigable))]
    return [(path, entries[path]) for path in (*sorted(ranked[:INDEX_LIMIT]), *ranked[INDEX_LIMIT:])]


def emit_selected(runtime, capture, selection: Selection) -> None:
    """Journal the required set once per change of selection."""
    signature = (selection.admitted, selection.navigable, tuple(sorted(selection.skipped.items())),
                 tuple(sorted(selection.checks_not_shown)))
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


def _record_left_out(capture, paths: Iterable[str]) -> None:
    """Remember on the request which files it does not show in full."""
    if capture is None:
        return
    try:
        setattr(capture, LEFT_OUT_ATTR, frozenset(paths))
    except (AttributeError, TypeError):
        pass


def costs_held_text(snapshot, loss, *, wider_room: bool = False) -> bool:
    """Whether files take the room of the newest reply's results, a loaded skill or a new task page.

    For skills and task pages a project whose files all fit is sent whole first, so they only ask for
    a new selection when some files are already left out. The results of a reply are shown once. With a
    wider room for them no file has to give way to the block of earlier commands.
    """
    return loss.results_missing or loss.commands_missing and not wider_room or bool(snapshot.source_index) and loss.held_bytes > 0


def reply_results_bytes(snapshot) -> int:
    """Size of the receipts that hold results of the newest reply, before anything is cut."""
    from kernel_working_set_omission import receipt_notices

    messages = json.loads(snapshot.fixed_body).get("messages", ())
    return sum(len(messages[index]["content"].encode()) for index in receipt_notices(messages))


def newest_reply_bytes(snapshot) -> int:
    """Size of the replies to the latest tool calls, before anything is cut."""
    messages = json.loads(snapshot.fixed_body).get("messages", ())
    last = max((i for i, row in enumerate(messages) if row.get("role") == "assistant"), default=-1)
    return (sum(_page_bytes(slot) for slot in snapshot.sources if slot.capture_ids and slot.state == "DUE")
            + sum(len(str(row.get("content") or "").encode()) for row in messages[last + 1:]
                  if row.get("role") == "tool"))


def _memo_for(runtime, snapshot):
    """The earlier selection, without what only larger replies or results than the present ones forced."""
    memo = getattr(runtime, MEMO_ATTR, None)
    if not isinstance(memo, dict) or not (memo.get("replies") or memo.get("results")):
        return memo
    replies = newest_reply_bytes(snapshot)
    results = reply_results_bytes(snapshot)
    while isinstance(memo, dict) and (memo.get("replies", 0) > replies or memo.get("results", 0) > results):
        memo = memo.get("before") or None
    try:
        setattr(runtime, MEMO_ATTR, memo)
    except (AttributeError, TypeError):
        pass
    return memo


def apply_memo(runtime, snapshot, capture=None, plan: object = None):
    """Apply closure NOT_SELECTED facts and an earlier selection before any block.

    Files the closure marks NOT_SELECTED are never required: they stay navigable. Later turns
    start from the selection an earlier block produced. Files that can never be shown whole
    (huge, not text) are listed even when everything else fits. Files left out beside a large
    reply are offered again once the newest replies are smaller.
    """
    memo = _memo_for(runtime, snapshot)
    # A file changed since the earlier selection is offered again, whatever that selection said.
    changed = frozenset(_changed(runtime))
    remembered = (frozenset(memo["navigable"]) if isinstance(memo, dict) else frozenset()) - changed
    listed_checks = {path: size for path, size in (memo.get("checks") or {}).items()
                     if path not in changed} if isinstance(memo, dict) else {}
    skipped = _skipped(runtime)
    checks = getattr(runtime, "_scoped_required_checks", frozenset())
    _checks, products = split_slots(snapshot, checks)
    sizes = {slot.identity.path: len(slot.payload.encode()) for slot in products}
    forced = (not_selected_paths(plan) & frozenset(sizes)) - changed
    _record_left_out(capture, {*remembered, *forced, *skipped, *listed_checks})
    if not remembered and not skipped and not forced and not listed_checks:
        return snapshot
    drop = frozenset(sizes) & (remembered | forced)
    if forced - remembered:
        try:
            setattr(runtime, MEMO_ATTR, {**(memo if isinstance(memo, dict) else {}),
                                         "navigable": tuple(sorted(drop)), "checks": listed_checks,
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
    absent = drop | (frozenset(listed_checks) & checks)
    narrowed = with_slots(snapshot, absent) if absent else snapshot
    order = [path for path in (memo["navigable"] if remembered else ()) if path in drop]
    order.extend(sorted(drop - set(order)))
    return with_index(narrowed, _index_entries(sizes, order, skipped),
                      sorted(listed_checks.items()))


def narrow(runtime, capture, snapshot, omission_snapshot, omission_trial, *, is_blocked,
           task_text: str | None, ranker: Ranker | None = None, ordinary_trial=None,
           exception_byte_cap: int | None = None, price_key: object = None, loss_of=None,
           ordinary_bytes: int | None = None, for_results: bool = False):
    """Rebuild the required set after a whole-scope block.

    Ordering contract with the frame-ceiling floor exception: the caller only narrows when the
    whole floor was refused even WITH the exception (``omission_trial``). The narrowed set is
    then priced inside the ordinary ceiling first (``ordinary_trial``, no exception), because
    the exception admits one floor that cannot be shrunk, not a floor we are free to choose.

    The first of these that fits is sent:

    1. every check file and the top-ranked product file, ordinary room;
    2. the top-ranked product file, with check files ranked like the rest, ordinary room;
    3. as 1, in the exception room (``exception_byte_cap`` bytes);
    4. the top-ranked product file alone, in the exception room;
    5. whatever fits the ordinary room, possibly no whole file. Everything else is listed to read.

    ``price_key`` names every limit the trials price against besides the snapshot itself. With
    it, preparing the same request again reuses the finished choice.

    None of them may cut the user's task, a new page of it, a loaded skill or the newest tool replies more
    than a request without any scoped file has to, except as the module's rules allow for the newest
    replies. ``loss_of(snapshot, dropped)`` measures that. ``ordinary_bytes`` is the size of an
    ordinary request; the snapshot's own cap when not given. ``for_results`` says that the files took the
    room of the newest reply's results, so a later request without those results tries every file again.

    Returns ``(snapshot, omission_result)`` for the richest fitting set, or ``None`` when the
    scope is not narrowed (no scoped files, or not even a request without them fits), in which
    case the caller stops exactly as before.
    """
    ordinary_bytes = omission_snapshot.byte_cap if ordinary_bytes is None else ordinary_bytes
    checks = getattr(runtime, "_scoped_required_checks", frozenset())
    skipped = _skipped(runtime)
    check_slots, products = split_slots(omission_snapshot, checks)
    if not products and not check_slots:
        return None
    sizes = {slot.identity.path: len(slot.payload.encode()) for slot in products}
    check_sizes = {slot.identity.path: len(slot.payload.encode()) for slot in check_slots}
    every = frozenset(sizes)
    scope = every | frozenset(check_sizes)
    # Files already moved to navigable (closure NOT_SELECTED, an earlier selection) are not in
    # this snapshot any more. They stay navigable and listed, whatever this narrowing picks.
    memo = getattr(runtime, MEMO_ATTR, None)
    memo = memo if isinstance(memo, dict) else {}
    earlier = {path: int(size) for path, size in (memo.get("sizes") or {}).items()
               if path not in sizes}
    earlier_checks = {path: int(size) for path, size in (memo.get("checks") or {}).items()
                      if path not in check_sizes}
    changed = _changed(runtime)
    named = tuple(getattr(runtime, "_scoped_required_named", ()))
    skipped_reasons = {path: reason for path, (reason, _size) in skipped.items()}
    options = {"ranker": ranker or getattr(runtime, "scoped_required_ranker", None) or default_ranker,
               "skipped": skipped_reasons, "changed": changed, "named": named,
               "small": small_files({path: sizes[path] for path in (*changed, *named) if path in sizes},
                                    check_sizes, ordinary_bytes)}
    task = task_text or ""
    ranking = [path for path, _tier in ranked_order(RankInputs(
        tuple(slot.identity.path for slot in sorted(products, key=lambda s: s.admission_ordinal)),
        {slot.identity.path: slot.payload for slot in products},
        {slot.identity.path: slot.payload for slot in check_slots}, task, changed, named), options["ranker"])]

    if loss_of is None:
        from kernel_working_set_omission import request_loss as loss_of

    def lost(outcome):
        return loss_of(omission_snapshot, outcome[1])

    def indexed(candidate):
        """The candidate with every file it leaves out named, or counted, in its index."""
        shown = {slot.identity.path for slot in candidate.sources if slot.kind == "task_source"}
        return with_index(
            candidate,
            _index_entries({**earlier, **sizes}, [*(path for path in ranking if path not in shown),
                                                  *sorted(earlier)], skipped),
            sorted({**earlier_checks, **{path: size for path, size in check_sizes.items()
                                         if path not in shown}}.items()), changed)

    def priced(price, *, optional=False):
        def trial(candidate):
            outcome = price(indexed(candidate if optional else without_optional_sources(candidate)))
            return None if is_blocked(outcome[0]) else outcome
        return trial

    ordinary_price = ordinary_trial or omission_trial
    ordinary = priced(ordinary_price)
    bare = ordinary(with_slots(omission_snapshot, scope))
    allowed = lost(bare) if bare is not None else None

    preferred = frozenset({*(path for path in (*changed, *named) if path in sizes),
                           *options["small"]})
    small = options["small"]

    # Sets of preferred files beside which loaded skills must be seated before the newest page.
    skills_first: set[frozenset[str]] = set()

    def keeps_replies(trial):
        # What the newest replies lose beside the preferred files alone, by the files shown.
        beside: dict[frozenset[str], object] = {}

        def checked(candidate):
            shown = scope & {slot.identity.path for slot in candidate.sources
                             if slot.kind == "task_source"}
            first = shown & preferred
            if first in skills_first:
                candidate = replace(candidate, skills_first=True)
            outcome = trial(candidate)
            if outcome is None or allowed is None:
                return outcome
            loss = lost(outcome)
            if (loss.held_bytes > allowed.held_bytes and first and shown == first
                    and first not in skills_first):
                # Beside these files the newest page took the room of a loaded skill. Seat the
                # skill first, so that the page gives way instead.
                again = trial(replace(candidate, skills_first=True))
                if again is not None and lost(again).held_bytes <= allowed.held_bytes:
                    skills_first.add(first)
                    outcome, loss = again, lost(again)
            base = beside.get(first, allowed)
            extra = shown - first
            # Pages an earlier request already showed give way, but each keeps a useful part.
            fits = loss.reply_bytes <= base.reply_bytes and loss.starved <= base.starved
            empties = loss.reply_bytes > base.reply_bytes and not loss.reply_kept
            if not fits and shown and not extra and not empties:
                # Room is short, so what the preferred files take is what the replies lose. The
                # replies keep at least as much of it as those files get. Files that need only a
                # small part of an ordinary request stay beside a shorter reply too.
                fits = first <= small or (
                    loss.reply_kept >= sum(sizes[path] for path in first - small)
                    and loss.starved <= allowed.starved)
            if not fits or loss.task_cut > allowed.task_cut or loss.held_bytes > allowed.held_bytes:
                return None
            if first and shown == first:
                beside[first] = loss
            return outcome
        return checked

    ordinary = keeps_replies(ordinary)
    exception = keeps_replies(priced(omission_trial)) if ordinary_trial is not None else None
    options["costs_more"] = lambda outcome, first: lost(outcome).other_bytes > lost(first).other_bytes

    def attempts():
        """(needs the exception, selection triple) in the order documented above."""
        if products:
            yield False, select(omission_snapshot, checks, task, trial=ordinary, **options)
            yield False, shrink(omission_snapshot, checks, task, trial=ordinary,
                                need_top=True, **options)
            if exception is not None:
                yield True, select(omission_snapshot, checks, task, trial=exception,
                                   byte_cap=exception_byte_cap, **options)
                yield True, shrink(omission_snapshot, checks, task, trial=ordinary,
                                   top_trial=exception, need_top=True, **options)
        yield False, shrink(omission_snapshot, checks, task, trial=ordinary,
                            need_top=False, **options)

    def finished(widened, chosen):
        # Price the chosen set once more with the optional source windows that fill leftover room.
        price = omission_trial if widened else ordinary_price
        candidate = with_slots(omission_snapshot, scope - chosen)
        if chosen & preferred in skills_first:
            candidate = replace(candidate, skills_first=True)
        return priced(price, optional=True)(candidate)

    key = None
    if price_key is not None and bare is not None and options["ranker"] is default_ranker:
        from kernel_working_set_render import snapshot_digest

        key = (snapshot_digest(omission_snapshot), bare[0].wire, bare[0].measurement, task,
               checks, tuple(sorted(skipped.items())), repr(memo), changed, named, price_key)
    known = _CHOICES.get(key) if key is not None else None
    outcome = None
    if known is not None:
        selection, (prepared, dropped, suffix) = known
        outcome = prepared, list(dropped), suffix
    else:
        for widened, (selection, chosen_snapshot, _outcome) in attempts():
            if chosen_snapshot is None:
                continue
            chosen = scope & {slot.identity.path for slot in chosen_snapshot.sources
                              if slot.kind == "task_source"}
            outcome = finished(widened, chosen)
            if outcome is not None:
                if key is not None:
                    _CHOICES[key] = (selection, (outcome[0], tuple(outcome[1]), outcome[2]))
                    while len(_CHOICES) > _MAX_CHOICES:
                        _CHOICES.popitem(last=False)
                break
    journal = getattr(capture, "journal", None)
    if outcome is None:
        if journal is not None:
            journal.emit(UNFIT_EVENT, request_id=getattr(capture, "request_id", None),
                         dispatch=False, scope_files=sorted(every),
                         required_bytes=selection.floor_bytes_before, cap=selection.cap)
        return None
    navigable = tuple(selection.navigable) + tuple(sorted(earlier))
    if earlier:
        selection = replace(selection, navigable=navigable, reasons={
            **selection.reasons, **{path: "not_selected" for path in earlier}})
    left_checks = {**earlier_checks, **selection.checks_not_shown}
    selection = replace(selection, checks_not_shown=left_checks)
    drop = frozenset(navigable) | frozenset(left_checks)
    narrowed = indexed(with_slots(snapshot, drop))
    _record_left_out(capture, {*drop, *skipped})
    try:
        replies = newest_reply_bytes(omission_snapshot)
        results = reply_results_bytes(omission_snapshot) if for_results else 0
        larger = replies > memo.get("replies", 0) or results > memo.get("results", 0)
        setattr(runtime, MEMO_ATTR, {
            "navigable": navigable, "checks": left_checks,
            "sizes": {**earlier, **{p: sizes[p] for p in selection.navigable if p in sizes}},
            "replies": replies, **({"results": results} if results else {}),
            "before": memo if larger else memo.get("before")})
    except (AttributeError, TypeError):
        pass
    emit_selected(runtime, capture, selection)
    return narrowed, outcome


def unshown_replacement_refusal(capture, path: str, *, read: bool) -> str | None:
    """Refuse to replace a whole file that the host left out of this request and nobody read.

    The host records what it leaves out when it builds the request. The words of the request
    decide nothing, because a task, a file or a test may contain the same words.
    """
    if read:
        return None
    if path not in getattr(capture, LEFT_OUT_ATTR, frozenset()):
        return None
    return (f"edit REJECTED: {path} was not shown in full in this request, and edit replaces the "
            f"whole file. Read it first with `read {path}`, or use str_replace for an exact "
            "change. Nothing was changed.")


def emit_fitting(runtime, capture, snapshot) -> None:
    """Journal the selection of a request whose whole scoped floor fit (nothing narrowed)."""
    if not enabled() or not getattr(snapshot, "hero_source_evidence", False):
        return
    checks = getattr(runtime, "_scoped_required_checks", frozenset())
    memo = getattr(runtime, MEMO_ATTR, None)
    if isinstance(memo, dict) and (memo.get("navigable") or memo.get("checks")):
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
    "changed_files",
    "default_ranker",
    "emit_fitting",
    "emit_selected",
    "enabled",
    "fits_selection",
    "narrow",
    "navigable_index",
    "ranked_order",
    "relevance",
    "scoped_required_mode",
    "select",
    "shrink",
    "split_slots",
    "unshown_replacement_refusal",
    "with_index",
    "with_slots",
]
