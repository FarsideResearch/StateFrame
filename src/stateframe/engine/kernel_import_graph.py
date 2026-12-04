"""Static import graph over a repository's Python files, used to find impacted tests.

Every fact here comes from parsing source bytes with ``ast``. Analyzed modules are never
imported or executed, so a module with side effects at import time is safe to scan.
Bad input (missing root, unreadable or unparsable files, a corrupt cache) degrades to a
smaller or approximate result; nothing in this module raises for it.

Known limits: dynamic imports (``importlib.import_module``, ``__import__`` with a computed
name) are invisible, and bare-name imports that only resolve because a directory is put on
``sys.path`` (for example ``import kernel_x`` from an engine folder) do not match a module.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import logging
import os
import tempfile
import warnings
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_SKIP_DIRS = frozenset(
    {".git", "__pycache__", ".venv", "venv", "env", "node_modules", "site-packages", ".tox"}
)
_SCHEMA_VERSION = 2  # v2: suffix (bare-name) resolution; v1 caches hold edges built without it
_CACHE_PREFIX = "import-graph-"
_CACHE_TMP_PREFIX = ".import-graph-"
_UNREADABLE = "unreadable"
_SRC_DIR = "src"
_PY_SUFFIX = ".py"
_INIT_FILE = "__init__.py"

# A raw import record: (base dotted module, imported names). Empty names mean ``import base``
# or ``from base import *``; otherwise ``from base import <names>``.
_RawImport = tuple[str, tuple[str, ...]]


@dataclass(frozen=True)
class ImportGraph:
    """Repo-wide module graph. ``edges[m]`` holds the in-repo modules that ``m`` depends on."""

    modules: dict[str, str]
    edges: dict[str, frozenset[str]]
    tree_hash: str
    unparsable: frozenset[str]


def _as_root(root: Path | str) -> Path:
    """Resolve the repo root; a value that cannot be resolved is used as given."""
    try:
        return Path(root).resolve()
    except (OSError, RuntimeError, TypeError, ValueError):
        return Path(str(root))


def _norm_rel(path: str) -> str:
    """Normalize a caller-supplied relpath to posix form. Empty means unusable (e.g. escapes root)."""
    parts = [part for part in str(path).replace("\\", "/").split("/") if part not in ("", ".")]
    if ".." in parts:
        return ""
    return "/".join(parts)


def _module_for_relpath(rel: str) -> tuple[str, bool]:
    """Return (dotted module name, is_package) for a repo-relative posix path.

    ``src/`` is dropped as a layout prefix, ``__init__`` names the package itself, and a
    root-level ``__init__.py`` maps to the empty name (not a module).
    """
    parts = rel.split("/")
    if len(parts) > 1 and parts[0] == _SRC_DIR:
        parts = parts[1:]
    is_pkg = parts[-1] == _INIT_FILE
    stem = parts[-1][: -len(_PY_SUFFIX)]
    segments = parts[:-1] if is_pkg else parts[:-1] + [stem]
    return ".".join(segments), is_pkg


def _package_for(name: str, is_pkg: bool) -> str:
    """Package that relative imports in this module resolve against."""
    if is_pkg:
        return name
    return name.rpartition(".")[0]


def _resolve_relative_base(level: int, module: str | None, package: str) -> str | None:
    """Absolute base for a relative ``from`` import, or None when it climbs above the top."""
    parts = package.split(".") if package else []
    up = level - 1
    if up > len(parts):
        return None
    base = parts[: len(parts) - up]
    if module:
        base = base + module.split(".")
    return ".".join(base)


def _raw_imports(tree: ast.AST, package: str) -> frozenset[_RawImport]:
    """Collect every import in the tree, including ones nested in functions and try blocks."""
    raw: set[_RawImport] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                raw.add((alias.name, ()))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base: str | None = node.module or ""
            else:
                base = _resolve_relative_base(node.level, node.module, package)
            if base is None:
                continue
            names = tuple(sorted(alias.name for alias in node.names if alias.name != "*"))
            raw.add((base, names))
    return frozenset(raw)


def _parse_file(
    path: Path, rel: str, name: str, is_pkg: bool
) -> frozenset[_RawImport] | None:
    """Parse one file into raw imports, or None when it cannot be read or parsed."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        logger.warning("import graph: cannot read %s (%s)", rel, type(exc).__name__)
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(data, filename=rel)
    except (SyntaxError, ValueError, RecursionError) as exc:
        logger.warning("import graph: cannot parse %s (%s)", rel, type(exc).__name__)
        return None
    return _raw_imports(tree, _package_for(name, is_pkg))


def _build_suffix_index(modules: dict[str, str]) -> dict[str, set[str]]:
    """Map every dotted suffix of every module name to the modules carrying it.

    ``stateframe.engine.kernel_x`` is indexed under itself, ``engine.kernel_x`` and ``kernel_x``.
    Built once per graph so bare-name (sys.path style) imports resolve without a scan.
    """
    index: dict[str, set[str]] = {}
    for name in modules:
        parts = name.split(".")
        for start in range(len(parts)):
            index.setdefault(".".join(parts[start:]), set()).add(name)
    return index


def _add_target(
    target: str,
    package: str,
    modules: dict[str, str],
    index: dict[str, set[str]],
    found: set[str],
) -> None:
    """Add in-repo modules for a dotted import target.

    Exact dotted prefixes are always added (importing a.b.c loads a and a.b too). When no
    prefix is an exact module (the sys.path-root case, e.g. ``import kernel_x`` or
    ``import pkg.mod`` with the package under ``src_root/``), the full target is matched by
    dotted suffix. The importer's own package wins when it has a match; otherwise every match
    is added, so ambiguity over-includes rather than drops an edge.
    """
    if not target:
        return
    parts = target.split(".")
    exact = False
    for end in range(1, len(parts) + 1):
        prefix = ".".join(parts[:end])
        if prefix in modules:
            found.add(prefix)
            exact = True
    if exact:
        return
    matches = index.get(target)
    if not matches:
        return
    own = {m for m in matches if package and m.startswith(package + ".")}
    found.update(own or matches)


def _resolve(
    raw: frozenset[_RawImport],
    modules: dict[str, str],
    index: dict[str, set[str]],
    self_name: str,
    package: str,
) -> frozenset[str]:
    """Turn raw import records into in-repo module edges (self-edges removed)."""
    found: set[str] = set()
    for base, names in raw:
        if not names:
            _add_target(base, package, modules, index, found)
            continue
        for name in names:
            candidate = f"{base}.{name}" if base else name
            if candidate in modules:
                _add_target(candidate, package, modules, index, found)
            else:
                _add_target(base, package, modules, index, found)
    found.discard(self_name)
    return frozenset(found)


def _iter_py_rels(root: Path) -> list[str]:
    """Sorted posix relpaths of every .py file under root, skipping vendor/cache dirs and symlinks."""
    rels: list[str] = []
    root_str = str(root)
    for dirpath, dirnames, filenames in os.walk(root_str):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        rel_dir = os.path.relpath(dirpath, root_str)
        prefix = "" if rel_dir == os.curdir else rel_dir.replace(os.sep, "/") + "/"
        for fname in filenames:
            if not fname.endswith(_PY_SUFFIX):
                continue
            if os.path.islink(os.path.join(dirpath, fname)):
                continue
            rels.append(prefix + fname)
    rels.sort()
    return rels


def _digest_pairs(root: Path) -> list[tuple[str, str]]:
    """Sorted (relpath, sha256 hex of bytes) for every scanned .py file."""
    pairs: list[tuple[str, str]] = []
    root_str = str(root)
    for rel in _iter_py_rels(root):
        try:
            with open(os.path.join(root_str, rel), "rb") as handle:
                digest = hashlib.sha256(handle.read()).hexdigest()
        except OSError:
            digest = _UNREADABLE
        pairs.append((rel, digest))
    return pairs


def _hash_pairs(pairs: list[tuple[str, str]]) -> str:
    """Stable sha256 over the sorted (relpath, digest) pairs."""
    hasher = hashlib.sha256()
    for rel, digest in pairs:
        hasher.update(f"{rel}\0{digest}\n".encode("utf-8", "surrogateescape"))
    return hasher.hexdigest()


def _module_map(pairs: list[tuple[str, str]]) -> dict[str, str]:
    """Dotted module name -> relpath. On a name clash the first sorted relpath wins."""
    modules: dict[str, str] = {}
    for rel, _digest in pairs:
        name, _is_pkg = _module_for_relpath(rel)
        if name and name not in modules:
            modules[name] = rel
    return modules


def _graph_from_files(root: Path, pairs: list[tuple[str, str]], thash: str) -> ImportGraph:
    """Parse every module file and resolve edges (the cold path)."""
    modules = _module_map(pairs)
    raws: dict[str, frozenset[_RawImport]] = {}
    unparsable: set[str] = set()
    for name, rel in modules.items():
        _name, is_pkg = _module_for_relpath(rel)
        raw = _parse_file(root / rel, rel, name, is_pkg)
        if raw is None:
            unparsable.add(rel)
        else:
            raws[name] = raw
    index = _build_suffix_index(modules)
    edges: dict[str, frozenset[str]] = {}
    for name, rel in modules.items():
        _name, is_pkg = _module_for_relpath(rel)
        edges[name] = _resolve(
            raws.get(name, frozenset()), modules, index, name, _package_for(name, is_pkg)
        )
    return ImportGraph(
        modules=modules,
        edges=edges,
        tree_hash=thash,
        unparsable=frozenset(unparsable),
    )


def tree_hash(root: Path | str) -> str:
    """sha256 over sorted (relpath, file sha256) of every scanned .py file under root."""
    return _hash_pairs(_digest_pairs(_as_root(root)))


def _cache_file(cache_dir: Path, thash: str) -> Path:
    return cache_dir / f"{_CACHE_PREFIX}{thash}.json"


def _graph_from_payload(payload: object, thash: str) -> ImportGraph:
    """Validate a cached payload and rebuild the graph. Raises ValueError on any bad shape."""
    if not isinstance(payload, dict):
        raise ValueError("payload is not an object")
    if payload.get("schema") != _SCHEMA_VERSION or payload.get("tree_hash") != thash:
        raise ValueError("schema or tree hash mismatch")
    raw_modules = payload.get("modules")
    raw_edges = payload.get("edges")
    raw_unparsable = payload.get("unparsable")
    if (
        not isinstance(raw_modules, dict)
        or not isinstance(raw_edges, dict)
        or not isinstance(raw_unparsable, list)
    ):
        raise ValueError("bad section types")
    modules: dict[str, str] = {}
    for name, rel in raw_modules.items():
        if not isinstance(name, str) or not isinstance(rel, str):
            raise ValueError("bad module entry")
        modules[name] = rel
    edges: dict[str, frozenset[str]] = {}
    for name, targets in raw_edges.items():
        if name not in modules or not isinstance(targets, list):
            raise ValueError("bad edge source")
        for target in targets:
            if not isinstance(target, str) or target not in modules:
                raise ValueError("bad edge target")
        edges[name] = frozenset(targets)
    if set(edges) != set(modules):
        raise ValueError("edges do not cover modules")
    rels = set(modules.values())
    for rel in raw_unparsable:
        if not isinstance(rel, str) or rel not in rels:
            raise ValueError("bad unparsable entry")
    return ImportGraph(
        modules=modules,
        edges=edges,
        tree_hash=thash,
        unparsable=frozenset(raw_unparsable),
    )


def _load_cache(cache_dir: Path, thash: str) -> ImportGraph | None:
    """Return the cached graph for this tree hash, or None when absent or unusable."""
    path = _cache_file(cache_dir, thash)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return _graph_from_payload(payload, thash)
    except (OSError, ValueError) as exc:
        logger.warning("import graph: ignoring unusable cache %s (%s)", path.name, type(exc).__name__)
        return None


def _store_cache(cache_dir: Path, graph: ImportGraph) -> None:
    """Write the graph cache atomically (temp file, then os.replace). Failures only log."""
    payload = {
        "schema": _SCHEMA_VERSION,
        "tree_hash": graph.tree_hash,
        "modules": graph.modules,
        "edges": {name: sorted(targets) for name, targets in graph.edges.items()},
        "unparsable": sorted(graph.unparsable),
    }
    tmp_name: str | None = None
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=cache_dir, prefix=_CACHE_TMP_PREFIX, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
        os.replace(tmp_name, _cache_file(cache_dir, graph.tree_hash))
        tmp_name = None
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("import graph: cache write failed (%s)", type(exc).__name__)
    finally:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)


def build_graph(root: Path | str, cache_dir: Path | str | None = None) -> ImportGraph:
    """Build the import graph for root, reusing ``cache_dir`` when the tree hash matches."""
    root_path = _as_root(root)
    pairs = _digest_pairs(root_path)
    thash = _hash_pairs(pairs)
    cache_path = None if cache_dir is None else Path(cache_dir)
    if cache_path is not None:
        cached = _load_cache(cache_path, thash)
        if cached is not None:
            return cached
    graph = _graph_from_files(root_path, pairs, thash)
    if cache_path is not None:
        _store_cache(cache_path, graph)
    return graph


def update_graph(
    graph: ImportGraph, root: Path | str, changed_relpaths: Iterable[str]
) -> ImportGraph:
    """Refresh the graph after edits to ``changed_relpaths`` (added, modified or deleted).

    Only changed modules are reparsed. If the set of module names changed (a file was
    added, deleted or renamed), other modules' edges may resolve differently, so this falls
    back to a full rebuild. The tree hash is always recomputed from disk.
    """
    root_path = _as_root(root)
    changed = {rel for rel in (_norm_rel(p) for p in changed_relpaths) if rel}
    pairs = _digest_pairs(root_path)
    thash = _hash_pairs(pairs)
    modules = _module_map(pairs)
    if modules != graph.modules:
        logger.info("import graph: module set changed, rebuilding")
        return _graph_from_files(root_path, pairs, thash)

    rel_to_name = {rel: name for name, rel in modules.items()}
    index = _build_suffix_index(modules)
    edges = dict(graph.edges)
    unparsable = set(graph.unparsable)
    for rel in changed:
        name = rel_to_name.get(rel)
        if name is None:
            continue
        _name, is_pkg = _module_for_relpath(rel)
        raw = _parse_file(root_path / rel, rel, name, is_pkg)
        if raw is None:
            unparsable.add(rel)
            edges[name] = frozenset()
        else:
            unparsable.discard(rel)
            edges[name] = _resolve(raw, modules, index, name, _package_for(name, is_pkg))
    return ImportGraph(
        modules=dict(modules),
        edges=edges,
        tree_hash=thash,
        unparsable=frozenset(unparsable),
    )


def _fallback_name(rel: str) -> str:
    """Name hint for a file that is not a known module: its basename without extension."""
    basename = rel.rsplit("/", 1)[-1]
    return os.path.splitext(basename)[0]


def _path_mentions(rel: str, name: str) -> bool:
    """True when a path component equals ``name`` or the file is ``test_<name>.py``."""
    if not name:
        return False
    parts = rel.split("/")
    components = [p[: -len(_PY_SUFFIX)] if p.endswith(_PY_SUFFIX) else p for p in parts]
    return name in components or parts[-1] == f"test_{name}{_PY_SUFFIX}"


def _reverse_edges(edges: dict[str, frozenset[str]]) -> dict[str, set[str]]:
    """Map each module to the modules that import it."""
    reverse: dict[str, set[str]] = {}
    for source, targets in edges.items():
        for target in targets:
            reverse.setdefault(target, set()).add(source)
    return reverse


def _bfs(seeds: Iterable[str], adjacency: Mapping[str, Iterable[str]]) -> set[str]:
    """Iterative BFS (no recursion, cycle-safe): seeds plus everything they reach via adjacency."""
    seen = set(seeds)
    queue: deque[str] = deque(seen)
    while queue:
        current = queue.popleft()
        for nxt in adjacency.get(current, ()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return seen


def _reaches_unparsable(starts: set[str], graph: ImportGraph) -> bool:
    """True when any unparsable product module is in the forward import closure of ``starts``."""
    if not starts:
        return False
    bad = {name for name, rel in graph.modules.items() if rel in graph.unparsable}
    if not bad:
        return False
    return not bad.isdisjoint(_bfs(starts, graph.edges))


def impacted_tests(
    graph: ImportGraph,
    test_relpaths: Iterable[str],
    touched_relpaths: Iterable[str],
) -> tuple[frozenset[str], bool]:
    """Return (test relpaths whose import closure reaches a touched file, approximate).

    ``approximate`` is True when a touched file is not a known module, or when a test file
    failed to parse; in those cases tests whose path mentions a touched name are added too.
    """
    tests = {rel for rel in (_norm_rel(p) for p in test_relpaths) if rel}
    touched = {rel for rel in (_norm_rel(p) for p in touched_relpaths) if rel}
    if not touched:
        return frozenset(), False

    rel_to_name = {rel: name for name, rel in graph.modules.items()}
    approximate = False
    seeds: set[str] = set()
    hints: set[str] = set()
    for rel in touched:
        name = rel_to_name.get(rel)
        if name is None:
            approximate = True
            hints.add(_fallback_name(rel))
        else:
            seeds.add(name)
            hints.add(name.rpartition(".")[2])
    # Unparsable files hide their imports, so any test or touched file that is unparsable, or
    # that can reach an unparsable product module, makes the result approximate.
    if any(rel in graph.unparsable for rel in tests | touched):
        approximate = True
    test_names = {rel_to_name[rel] for rel in tests if rel in rel_to_name}
    if _reaches_unparsable(test_names, graph):
        approximate = True

    impacted: set[str] = touched & tests
    reached = _bfs(seeds, _reverse_edges(graph.edges))
    for rel in tests:
        name = rel_to_name.get(rel)
        if name is not None and name in reached:
            impacted.add(rel)

    if approximate:
        for rel in tests:
            if any(_path_mentions(rel, hint) for hint in hints):
                impacted.add(rel)
    return frozenset(impacted), approximate
