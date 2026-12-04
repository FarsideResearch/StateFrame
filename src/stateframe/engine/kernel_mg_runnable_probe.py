"""Offer an interruption probe once per owner module, re-armed by a dependency hash change.

STATEFRAME_MG_PROBE_MAX sets the per-run allowance from zero to two, defaulting to two.
"""

from __future__ import annotations

import ast
import hashlib
import json
import keyword
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Protocol

from kernel_mg_text import byte_len, clause_room, clip, fit_clause, path_label

SWITCH: Final = "STATEFRAME_MG_RUNNABLE_PROBE"
MAX_BLOCK_BYTES: Final = 400
_MAX_ENV: Final = "STATEFRAME_MG_PROBE_MAX"
_MAX_FIRES: Final = 2
_NAME: Final = "runnable_probe"
_PRIORITY: Final = 3
_STATE_ATTR: Final = "_mg_runnable_probe_state"
_IMPORT_OK: Final = "stateframe:runnable-import-ok"
_ON: Final = frozenset({"on", "1", "true"})
_NON_PRODUCT: Final = frozenset({"test", "tests", "_witness", "backups"})
_CLAUSE: Final = re.compile(
    r"^[ \t]*(\d+)[.)][ \t]+(.*?)(?=^[ \t]*\d+[.)][ \t]+|^[ \t]*#|\Z)",
    re.MULTILINE | re.DOTALL,
)
_CAMEL: Final = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_INTERRUPTION: Final = re.compile(
    r"(?<![^\W_])(?:crash(?:es|ed|ing)?|interrupt(?:s|ed|ing|ions?)?|restart(?:s|ed|ing)?"
    r"|fail(?:s|ed|ures?|ing)?[\s_-]+between|before_commit|after_commit|partial(?:ly)?"
    r"|retr(?:y|ies|ied|ying)|lease(?:s|d)?|expir(?:e[sd]?|ing|ation|y)"
    r"|recover(?:s|ed|ing|y|ies)?)(?![^\W_])",
    re.IGNORECASE,
)
_SANDBOX_LAUNCHER: Final = "/tmp/sf_launch.py"
_IMPORT_CHECK: Final = f"""\
import importlib
import json
import runpy
import site
import sys
from pathlib import Path

launcher, module_name, source_path, operations, receipt, *roots = sys.argv[1:]
if sys.platform == "linux":
    if launcher != {_SANDBOX_LAUNCHER!r} or Path(launcher).is_symlink():
        raise SystemExit("unexpected sandbox launcher")
    install_filter = runpy.run_path(launcher)["install_syscall_filter"]
    install_filter(network_none=True)
site.main()
sys.path[:0] = roots
module = importlib.import_module(module_name)
if Path(module.__file__).resolve() != Path(source_path).resolve():
    raise SystemExit(1)
for index, operation in enumerate(json.loads(operations)):
    value = module
    for name in operation.split("."):
        value = getattr(value, name, None)
    if callable(value):
        print(f"\\n{{receipt}} {{index}}")
        break
else:
    raise SystemExit(1)
"""

_Offer = tuple[str, str, str, str]


class _Journal(Protocol):
    def emit(self, kind: str, **fields: object) -> object: ...


class _Measurement(Protocol):
    journal: _Journal


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Read the opt-in switch without changing the supplied environment."""
    source = os.environ if environ is None else environ
    return source.get(SWITCH, "off").strip().lower() in _ON


def wire_marker(block: str) -> str:
    """Return the full header line that identifies this owner on the wire."""
    return block.partition("\n")[0]


def _module_parts(path: Path) -> tuple[str, ...]:
    parts = path.with_suffix("").parts
    if parts[:1] == ("src",) and len(parts) > 1:
        parts = parts[1:]
    return parts[:-1] if parts[-1:] == ("__init__",) else parts


def _product_path(root: Path, path: str) -> Path | None:
    relative = Path(path)
    if relative.is_absolute():
        if not relative.is_relative_to(root):
            return None
        relative = relative.relative_to(root)
    if relative.suffix != ".py" or _NON_PRODUCT.intersection(relative.parts):
        return None
    if relative.stem.startswith("test_") or relative.stem.endswith("_test") or relative.stem == "conftest":
        return None
    parts = _module_parts(relative)
    if not parts or any(not part.isidentifier() or keyword.iskeyword(part) for part in parts):
        return None
    # Use a single owner key even if the caller supplies an absolute path. Symlink
    # aliases can have a different import name and would create a second key.
    return relative if (root / relative).resolve() == root / relative else None


def _read(root: Path, path: Path) -> bytes | None:
    target = root / path
    resolved = target.resolve()
    if (not resolved.is_relative_to(root) or _NON_PRODUCT.intersection(resolved.relative_to(root).parts)
            or not resolved.is_file()):
        return None
    return resolved.read_bytes()


def _parse(source: str | bytes, path: Path) -> ast.Module | None:
    try:
        return ast.parse(source, filename=path.as_posix())
    except (SyntaxError, ValueError, RecursionError):
        return None


def _operations(node: ast.AST, classes: tuple[str, ...] = ()) -> Iterator[tuple[str, str]]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if not node.name.startswith("_"):
            yield ".".join((*classes, node.name)), node.name
        return
    if isinstance(node, ast.ClassDef):
        if node.name.startswith("_"):
            return
        classes = (*classes, node.name)
    for child in ast.iter_child_nodes(node):
        yield from _operations(child, classes)


def _spellings(name: str, *, unqualified: bool = False) -> re.Pattern[str]:
    words = re.split(r"[_.]", _CAMEL.sub("_", name))
    spelling = r"[\s_.-]*".join(re.escape(word) for word in words if word)
    left = r"(?<![\w.])" if unqualified else r"(?<!\w)"
    return re.compile(rf"{left}{spelling}(?!\w)", re.IGNORECASE)


def _directives(path: Path, tree: ast.Module, issue: str) -> dict[str, str]:
    operations = [(name, _spellings(name), _spellings(short, unqualified="." in name))
                  for name, short in _operations(tree)]
    directives: dict[str, str] = {}
    for number, clause in _CLAUSE.findall(issue):
        if not _INTERRUPTION.search(_CAMEL.sub("_", clause)):
            continue
        clause = clause.rstrip("\r\n")
        # Prefer an explicitly qualified method when several classes share a short name.
        matches = [name for name, spelling, _ in operations if "." in name and spelling.search(clause)]
        matches.extend(name for name, _, short in operations if short.search(clause))
        for name in matches:
            if name not in directives:
                directives[name] = _block(path, name, number, clause)
    return directives


def _block(path: Path, operation: str, number: str, clause: str) -> str:
    number = clip(number, 24)
    header = "[RUNNABLE {}] {} now imports and runs."
    clause_prefix = f"\nIssue clause {number}: "
    directive = (
        " Before continuing, write a small test that interrupts the operation and run it. "
        "Interrupt {} at that point, restart from the stored state, "
        "and assert that the stored fields the clause names match it."
    )
    room = MAX_BLOCK_BYTES - byte_len(header.format("", "") + clause_prefix + directive.format(""))
    label = path.as_posix()
    evidence_room = room - clause_room(number)
    operation = clip(operation, (evidence_room - min(40, byte_len(label))) // 2)
    label = path_label(label, evidence_room - 2 * byte_len(operation))
    excerpt = fit_clause(clause, number, room - byte_len(label) - 2 * byte_len(operation))
    return header.format(label, operation) + clause_prefix + excerpt + directive.format(operation)


def _import_roots(path: Path) -> tuple[Path, Path]:
    return (Path("src"), Path(".")) if path.parts[0] == "src" else (Path("."), Path("src"))


class _Imports:
    """Snapshot local imports, including implicit package initializers."""

    def __init__(self, root: Path, owner: Path, tree: ast.Module) -> None:
        self.root = root
        self.owner = owner
        self.hashes: dict[Path, str | None] = {}
        self.valid = True
        package = _module_parts(owner)
        self._resolve(_import_roots(owner), package if owner.name == "__init__.py" else package[:-1])
        self._walk(owner, tree)

    def _visit(self, path: Path) -> bool:
        if path == self.owner:
            return True
        if path in self.hashes:
            return self.hashes[path] is not None
        source = _read(self.root, path)
        self.hashes[path] = None if source is None else hashlib.sha256(source).hexdigest()
        if source is None:
            return False
        tree = _parse(source, path)
        if tree is None:
            self.valid = False
        else:
            self._walk(path, tree)
        return True

    def _resolve(self, bases: tuple[Path, ...], parts: tuple[str, ...]) -> tuple[Path, ...]:
        for part in parts:
            stems = tuple(base / part for base in bases)
            for stem in stems:
                if self._visit(stem / "__init__.py"):
                    bases = (stem,)
                    break
                if self._visit(stem.with_suffix(".py")):
                    return ()
            else:
                bases = stems  # Namespace package, possibly still being created.
        return bases

    def _walk(self, path: Path, tree: ast.Module) -> None:
        roots = _import_roots(path)
        package = _module_parts(path)
        if path.name != "__init__.py":
            package = package[:-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self._resolve(roots, tuple(alias.name.split(".")))
            elif isinstance(node, ast.ImportFrom) and node.level <= len(package):
                parts = tuple(node.module.split(".")) if node.module else ()
                if node.level:
                    parts = (*package[:len(package) - node.level + 1], *parts)
                bases = self._resolve(roots, parts)
                for alias in node.names:
                    if alias.name != "*" and bases:
                        self._resolve(bases, (alias.name,))


@dataclass(frozen=True)
class _Candidate:
    directives: dict[str, str]
    imports: _Imports


def _inspect(root: Path, path: Path, source: str | bytes, issue: str) -> _Candidate | None:
    tree = _parse(source, path)
    if tree is not None and (directives := _directives(path, tree, issue)):
        return _Candidate(directives, _Imports(root, path, tree))
    return None


def render(
    root: str | os.PathLike[str],
    path: str,
    new_source: str | bytes,
    issue: str,
    test_receipt: str = "",
    *,
    _inspected: _Candidate | None = None,
    _operation: str | None = None,
) -> _Offer | None:
    """Render a static candidate from the issue and source snapshot, without running imports."""
    del test_receipt  # Test results do not establish whether an operation can be imported.
    repo = Path(root).resolve()
    relative = _product_path(repo, path)
    if relative is None:
        return None
    candidate = _inspected if _inspected is not None else _inspect(repo, relative, new_source, issue)
    if candidate is None or not candidate.imports.valid:
        return None
    dependencies = sorted((dep.as_posix(), digest) for dep, digest in candidate.imports.hashes.items() if digest)
    node_hash = hashlib.sha256(json.dumps(dependencies, separators=(",", ":")).encode()).hexdigest()
    operation = next(iter(candidate.directives)) if _operation is None else _operation
    block = candidate.directives[operation]
    return block, wire_marker(block), f"runnable:{relative.as_posix()}", node_hash


def _imported_operation(root: Path, path: Path, operations: tuple[str, ...]) -> str | None:
    if __package__:
        from .kernel_execution_policy import capability_report, run_sandboxed
        from .kernel_test_python import selected_test_python
    else:
        from kernel_execution_policy import capability_report, run_sandboxed
        from kernel_test_python import selected_test_python

    if not capability_report().path_contained:
        return None
    roots = [str(root / base) for base in _import_roots(path)]
    result = run_sandboxed(
        [selected_test_python(), "-I", "-S", "-B", "-X", "pycache_prefix=/dev/null", "-c", _IMPORT_CHECK,
         _SANDBOX_LAUNCHER, ".".join(_module_parts(path)), str(root / path), json.dumps(operations),
         _IMPORT_OK, *roots],
        root, env={"PATH": os.defpath}, timeout=10, cpu_seconds=10, output_limit=4096, readonly_workspace=True,
    )
    if result.timed_out or result.completed.returncode != 0:
        return None
    lines = set(result.completed.stdout.splitlines())
    return next((op for i, op in enumerate(operations) if f"{_IMPORT_OK} {i}" in lines), None)


@dataclass
class _Owner:
    imports: dict[Path, str | None] = field(default_factory=dict)
    armed: bool = True

    def update(self, imports: dict[Path, str | None]) -> None:
        if any(dep in self.imports and self.imports[dep] != digest for dep, digest in imports.items()):
            self.armed = True
        self.imports = imports


def _probe_limit() -> int:
    try:
        value = int(os.environ.get(_MAX_ENV, str(_MAX_FIRES)))
    except ValueError:
        return _MAX_FIRES
    return min(value, _MAX_FIRES) if value >= 0 else _MAX_FIRES


@dataclass
class _ProbeState:
    owners: dict[Path, _Owner] = field(default_factory=dict)
    limit: int = field(default_factory=_probe_limit)
    fires: int = 0


def _after_edit(measurement: _Measurement, root: Path, edited: Path, issue: str) -> None:
    state: _ProbeState | None = getattr(measurement, _STATE_ATTR, None)
    if state is None:
        state = _ProbeState()
        setattr(measurement, _STATE_ATTR, state)
    if state.fires >= state.limit:
        return
    affected = [edited, *(path for path, owner in state.owners.items() if edited in owner.imports)]
    for path in affected:
        if state.fires >= state.limit:
            break
        source = _read(root, path)
        if source is None:
            continue
        candidate = _inspect(root, path, source, issue)
        if candidate is None:
            continue
        owner = state.owners.setdefault(path, _Owner())
        owner.update(candidate.imports.hashes)
        if not owner.armed or not candidate.imports.valid:
            continue
        operation = _imported_operation(root, path, tuple(candidate.directives))
        if operation is None:
            continue
        offer = render(root, path.as_posix(), source, issue, _inspected=candidate, _operation=operation)
        if offer is None:
            continue

        if __package__:
            from .kernel_mg_slot import offer as slot_offer
        else:
            from kernel_mg_slot import offer as slot_offer

        block, marker, node_key, node_hash = offer
        slot_offer(_NAME, block, marker, _PRIORITY, node_key, node_hash, measurement)
        owner.armed = False
        state.fires += 1
        measurement.journal.emit(f"mg_{_NAME}_offered", path=path.as_posix(), block_bytes=byte_len(block))


def hook_runnable(
    measurement: _Measurement, d: Mapping[str, object], brief: str, root: str | os.PathLike[str], path: str,
) -> None:
    """Inspect the applied edit and offer eligible directives through the shared slot."""
    if not enabled():
        return
    try:
        issue = str(d.get("_bridge_ordinary_brief") or d.get("msg") or brief or "")
        repo = Path(root).resolve()
        edited = _product_path(repo, path)
        if edited is not None and _CLAUSE.search(issue):
            _after_edit(measurement, repo, edited, issue)
    except Exception as error:  # noqa: BLE001 - advisory probes fail open
        try:
            measurement.journal.emit(f"mg_{_NAME}_failed", error_type=type(error).__name__)
        except Exception:  # noqa: BLE001 - journal failures also fail open
            return
