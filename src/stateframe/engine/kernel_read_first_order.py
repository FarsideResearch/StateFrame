"""Selects and orders the product modules and public tests for one READ FIRST attach.

plan() decides what enters the attach and in which order. Modules come
dependencies first, public tests follow, and the byte budget decides which
texts ship whole and which ship as outlines. Rendering (headers, outlines,
suite block) belongs to the caller; this module only decides the content.
"""

from __future__ import annotations

import ast
import heapq
import os
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

__all__ = ["FileEntry", "Plan", "plan", "product_files"]

_EXCLUDED_DIRS = frozenset({
    ".git", "__pycache__", ".venv", "venv", "env", "node_modules",
    ".tox", ".pytest_cache", "site-packages",
})
_TEST_DIRS = frozenset({"tests", "test"})
# Larger files are skipped entirely: they are never read and never planned.
_MAX_READ_BYTES = 1_000_000
_STDLIB_NAMES = frozenset(sys.stdlib_module_names)
_DEF_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_ROLE_MODULE = "module"
_ROLE_TEST = "public test"


@dataclass(frozen=True)
class FileEntry:
    path: str
    role: str
    text: str | None  # None means render as an outline (over budget)
    source: str  # verbatim text, always present; outlines are built from it


@dataclass(frozen=True)
class Plan:
    scope: str  # "whole_repo" or "neighbourhood"
    entries: tuple[FileEntry, ...]
    file_bytes: int
    budget: int
    over_budget: bool


@dataclass(frozen=True)
class _Source:
    path: str
    name: str  # dotted module name, "" for a root-level __init__.py
    is_package: bool
    text: str
    size: int  # utf-8 bytes of text
    tree: ast.Module | None  # None when the file does not parse
    top_names: frozenset[str]  # top-level def/class names


def product_files(root: str | os.PathLike[str], public_tests: Iterable[str],
                  *, max_files: int = 20000) -> list[str]:
    """Sorted repo-relative posix paths of product modules, capped at max_files.

    The whole tree is walked and sorted before the cap, so the result does not
    depend on filesystem walk order.
    """
    root_path = Path(root).resolve()
    public = set(_public_rel_paths(root_path, public_tests))
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = [d for d in dirnames if d not in _EXCLUDED_DIRS and d not in _TEST_DIRS]
        for name in filenames:
            if not name.endswith(".py") or _is_test_file_name(name):
                continue
            full = Path(dirpath) / name
            rel = full.relative_to(root_path).as_posix()
            if rel in public:
                continue
            if full.is_symlink() and not _inside(full.resolve(), root_path):
                continue
            found.append(rel)
    found.sort()
    return found[:max_files]


def plan(root: str | os.PathLike[str], issue: str, public_tests: Iterable[str],
         budget: int) -> Plan:
    """Choose, order and budget the files for one READ FIRST attach."""
    if budget < 0:
        raise ValueError("budget must be >= 0")
    root_path = Path(root).resolve()
    public_rels = _public_rel_paths(root_path, public_tests)
    modules = _load(root_path, product_files(root_path, public_rels))
    publics = _load(root_path, public_rels)

    by_path = {m.path: m for m in modules}
    names = _name_index(modules)
    deps = {m.path: _edges(m, names) for m in modules}
    importers: dict[str, set[str]] = defaultdict(set)
    for importer, targets in deps.items():
        for target in targets:
            importers[target].add(importer)
    public_edges = {p.path: _edges(p, names) for p in publics}

    all_paths = [m.path for m in modules]
    public_total = sum(p.size for p in publics)
    if sum(m.size for m in modules) + public_total <= budget:
        scope = "whole_repo"
        priority = all_paths
    else:
        scope = "neighbourhood"
        seeds = sorted(_seeds(modules, issue or "", public_edges))
        priority = _priority(seeds, deps, importers) if seeds else all_paths

    # Full text by relevance: issue-named modules, their imports, importers, then each public
    # test whole while it fits. In-scope files that do not fit are outlined, never dropped.
    used = 0
    whole: set[str] = set()
    for path in priority:
        size = by_path[path].size
        if used + size <= budget:
            whole.add(path)
            used += size
    whole_tests: set[str] = set()
    for p in publics:
        if used + p.size <= budget:
            whole_tests.add(p.path)
            used += p.size

    ordered = _topo(sorted(set(priority)), deps)  # neighbourhood only; the rest stays one read away
    entries = [
        FileEntry(path, _ROLE_MODULE, by_path[path].text if path in whole else None,
                  by_path[path].text)
        for path in ordered
    ]
    entries.extend(
        FileEntry(p.path, _ROLE_TEST, p.text if p.path in whole_tests else None, p.text)
        for p in publics
    )
    return Plan(
        scope=scope,
        entries=tuple(entries),
        file_bytes=used,
        budget=budget,
        over_budget=any(e.text is None for e in entries),
    )


def _is_test_file_name(name: str) -> bool:
    return (name == "conftest.py" or name.endswith("_test.py")
            or (name.startswith("test_") and name.endswith(".py")))


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _public_rel_paths(root: Path, public_tests: Iterable[str]) -> list[str]:
    """Keep declared public tests that are existing files inside root (no absolute, no '..')."""
    kept: list[str] = []
    seen: set[str] = set()
    for raw in public_tests:
        if not raw or "\x00" in raw:
            continue
        posix = PurePosixPath(raw)
        if posix.is_absolute() or Path(raw).is_absolute() or ".." in posix.parts:
            continue
        rel = posix.as_posix()
        if rel in seen:
            continue
        candidate = root / rel
        if not candidate.is_file() or not _inside(candidate.resolve(), root):
            continue
        seen.add(rel)
        kept.append(rel)
    return kept


def _read_text(path: Path) -> str | None:
    """Read utf-8 text; None for unreadable, oversized or undecodable files."""
    try:
        with path.open("rb") as handle:
            raw = handle.read(_MAX_READ_BYTES + 1)
    except OSError:
        return None
    if len(raw) > _MAX_READ_BYTES:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _parse(text: str) -> ast.Module | None:
    try:
        return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return None


def _dotted(rel: str) -> str:
    """'a/b/c.py' -> 'a.b.c'; 'a/b/__init__.py' -> 'a.b'; root '__init__.py' -> ''."""
    parts = rel[: -len(".py")].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _top_names(tree: ast.Module | None) -> frozenset[str]:
    if tree is None:
        return frozenset()
    return frozenset(node.name for node in tree.body if isinstance(node, _DEF_TYPES))


def _load(root: Path, rels: Sequence[str]) -> list[_Source]:
    sources: list[_Source] = []
    for rel in rels:
        text = _read_text(root / rel)
        if text is None:
            continue
        tree = _parse(text)
        sources.append(_Source(
            path=rel,
            name=_dotted(rel),
            is_package=rel.rsplit("/", 1)[-1] == "__init__.py",
            text=text,
            size=len(text.encode("utf-8")),
            tree=tree,
            top_names=_top_names(tree),
        ))
    return sources


def _name_index(sources: Sequence[_Source]) -> dict[str, str]:
    """Dotted name -> path. Exact names first; then unique suffix aliases.

    Suffix aliases let flat imports (e.g. a sys.path-root engine dir) resolve.
    Stdlib top-level names are never aliased so they cannot bind to product files.
    """
    index: dict[str, str] = {}
    for src in sources:
        if src.name and src.name not in index:
            index[src.name] = src.path
    owners: dict[str, set[str]] = defaultdict(set)
    for src in sources:
        parts = src.name.split(".") if src.name else []
        for i in range(1, len(parts)):
            owners[".".join(parts[i:])].add(src.path)
    for alias, paths in owners.items():
        if alias in index or len(paths) != 1 or alias in _STDLIB_NAMES:
            continue
        index[alias] = next(iter(paths))
    return index


def _edges(src: _Source, names: Mapping[str, str]) -> frozenset[str]:
    """In-scope modules this file imports, including package __init__ prefixes."""
    if src.tree is None:
        return frozenset()
    found: set[str] = set()

    def add_chain(dotted: str) -> None:
        parts = dotted.split(".")
        for i in range(1, len(parts) + 1):
            target = names.get(".".join(parts[:i]))
            if target is not None:
                found.add(target)

    name_parts = src.name.split(".") if src.name else []
    pkg_parts = name_parts if src.is_package else name_parts[:-1]
    for node in ast.walk(src.tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                add_chain(alias.name)
        elif isinstance(node, ast.ImportFrom):
            up = node.level - 1
            if node.level and up > len(pkg_parts):
                continue
            base = pkg_parts[: len(pkg_parts) - up] if node.level else []
            mod_parts = base + (node.module.split(".") if node.module else [])
            if mod_parts:
                add_chain(".".join(mod_parts))
            for alias in node.names:
                if alias.name != "*":
                    add_chain(".".join([*mod_parts, alias.name]))
    found.discard(src.path)
    return frozenset(found)


def _seeds(modules: Sequence[_Source], issue: str,
           public_edges: Mapping[str, frozenset[str]]) -> set[str]:
    """Modules named by the issue, plus modules the public tests import directly."""
    tokens = set(re.findall(r"\w+", issue))
    seeds: set[str] = set()
    for src in modules:
        if src.path in issue or (src.name and src.name in issue) or not src.top_names.isdisjoint(tokens):
            seeds.add(src.path)
    for targets in public_edges.values():
        seeds.update(targets)
    return seeds


def _priority(seeds: Sequence[str], deps: Mapping[str, frozenset[str]],
              importers: Mapping[str, set[str]]) -> list[str]:
    """Seeds, then depth-1 imports of seeds, then depth-1 importers of seeds."""
    order: list[str] = []
    seen: set[str] = set()

    def push(path: str) -> None:
        if path not in seen:
            seen.add(path)
            order.append(path)

    for seed in seeds:
        push(seed)
    for seed in seeds:
        for target in sorted(deps.get(seed, ())):
            push(target)
    for seed in seeds:
        for importer in sorted(importers.get(seed, ())):
            push(importer)
    return order


def _topo(nodes: Sequence[str], deps: Mapping[str, frozenset[str]]) -> list[str]:
    """Dependencies first. Ready ties and cycle breaks go to the smallest path."""
    node_set = set(nodes)
    pending = {n: 0 for n in node_set}
    dependents: dict[str, list[str]] = {n: [] for n in node_set}
    for node in node_set:
        for dep in deps.get(node, ()):
            if dep in node_set and dep != node:
                pending[node] += 1
                dependents[dep].append(node)
    ready = [n for n in node_set if pending[n] == 0]
    heapq.heapify(ready)
    remaining = sorted(node_set)
    cursor = 0
    emitted: set[str] = set()
    order: list[str] = []
    while len(order) < len(node_set):
        if ready:
            node = heapq.heappop(ready)
        else:
            while remaining[cursor] in emitted:
                cursor += 1
            node = remaining[cursor]  # cycle: emit the smallest remaining path
        if node in emitted:
            continue
        emitted.add(node)
        order.append(node)
        for dependent in dependents[node]:
            if dependent not in emitted:
                pending[dependent] -= 1
                if pending[dependent] == 0:
                    heapq.heappush(ready, dependent)
    return order
