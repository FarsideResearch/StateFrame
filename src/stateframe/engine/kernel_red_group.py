"""Identify related failures by their deepest product frame or local owner."""
from __future__ import annotations

import ast
import re
from importlib.util import resolve_name
from pathlib import Path
from typing import TypedDict

if __package__:
    from .kernel_testmaker_source import product_path, test_function
    from .kernel_testmaker_symbols import (
        Declaration,
        Missing,
        Module,
        Symbols,
        bindings,
        dotted,
    )
else:
    from kernel_testmaker_source import product_path, test_function
    from kernel_testmaker_symbols import (
        Declaration,
        Missing,
        Module,
        Symbols,
        bindings,
        dotted,
    )

_LOCATION = re.compile(r"(.+):[1-9][0-9]*(?::? in (\S+))?\Z")
_FAILURE = re.compile(r"E\s+")
_IMPORTS = (ast.Import, ast.ImportFrom)


class RedEvidence(TypedDict):
    node: str
    failure: str
    group: str
    owner: str


def frame_group(location: str) -> str:
    """Ignore the line number so edits within a function preserve its identity."""
    match = _LOCATION.fullmatch(location)
    if match is None:
        return ""
    path = Path(match[1])
    if path.is_absolute() or ".." in path.parts or not product_path(path.as_posix()):
        return ""
    return f"frame:{path.as_posix()}::{match[2]}" if match[2] else f"module:{path.as_posix()}"


def trace_group(observation: str, location: str) -> str:
    """Accept either an explicit location or the exact-node runner's frame suffix."""
    _, separator, suffix = observation.rpartition(" [")
    embedded = frame_group(suffix[:-1]) if separator and suffix.endswith("]") else ""
    explicit = frame_group(location)
    return explicit if explicit.startswith("frame:") else embedded or explicit


def failure_line(observation: str) -> str:
    lines = observation.strip().splitlines()
    for line in lines:
        if _FAILURE.match(line.lstrip()):
            return line.lstrip()
    return lines[0].strip() if lines else "failed"


def _import_owners(
    symbols: Symbols, path: str, node: ast.Import | ast.ImportFrom, references: set[str],
) -> set[str]:
    owners = set()
    for alias in node.names:
        if isinstance(node, ast.Import):
            name = alias.asname or alias.name
            if name in references and (module := symbols.module(alias.name)):
                owners.add(module.source.path)
        elif (alias.asname or alias.name) in references:
            base = node.module or ""
            if node.level:
                package = ".".join(Path(path.removeprefix("src/")).parts[:-1])
                try:
                    base = resolve_name("." * node.level + base, package)
                except ImportError:
                    continue
            module = symbols.module(base)
            member = symbols.member(module, alias.name) if module is not None else None
            if isinstance(member, (Declaration, Missing, Module)):
                owners.add(member.source.path)
            elif target := symbols.module(f"{base}.{alias.name}") or module:
                owners.add(target.source.path)
    return owners


def owner_group(symbols: Symbols, path: str, code: str, selector: str) -> str:
    """Resolve imports referenced by the isolated check when no product frame survived."""
    try:
        module = ast.parse(code)
        function = test_function(module, selector.split("[", 1)[0])
        if function is None:
            return ""
        nodes = tuple(ast.walk(function))
        references = {
            dotted(node) for node in nodes
            if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load)
        }
        rebound = {node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))}
        rebound.update(node.arg for node in nodes if isinstance(node, ast.arg))
        local_imports = [node for node in nodes if isinstance(node, _IMPORTS)]
        local_names, _ = bindings(local_imports)
        global_names, _ = bindings(module.body)
        shadowed = rebound | local_names.keys() | {
            name for name, node in global_names.items() if not isinstance(node, _IMPORTS)
        }
        owners = set()
        global_refs = {name for name in references if name.split(".", 1)[0] not in shadowed}
        local_refs = {name for name in references if name.split(".", 1)[0] not in rebound}
        for node in module.body:
            if isinstance(node, _IMPORTS):
                owners.update(_import_owners(symbols, path, node, global_refs))
        for node in local_imports:
            owners.update(_import_owners(symbols, path, node, local_refs))
        owners.discard(path)
    except (SyntaxError, ValueError, RecursionError):
        return ""
    return f"module:{next(iter(owners))}" if len(owners) == 1 else ""
