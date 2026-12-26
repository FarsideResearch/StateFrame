"""Build a copy of today's tree with one feature's code taken out.

"Switched off, the feature changes nothing" is a promise about one release: today's engine with the
switch off must send what today's engine would send if the feature did not exist. Comparing with an
old release cannot say that, because every later deliberate change shows up as a difference too.

``tree_without`` copies this tree and makes each named function write its name to a record and raise
as its first step. The old body stays below, unreachable: the engine reads its own source to learn
which settings it knows, so a setting must not vanish with the body. A parity test runs its off arm
on this tree and on the copy.
Equal requests plus an empty record show that the off path never needs the feature. The record
matters because some engine callers catch every exception, so a stub alone could go unnoticed.

Both trees carry always-on changes. Callers that also guard release bytes must
compare those requests with a separately pinned source tree.
"""
from __future__ import annotations

import ast
import shutil
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECORD = "removed-feature-calls.txt"
_COPIED = ("src", "tests", "examples", "pyproject.toml")
_SKIPPED = shutil.ignore_patterns("__pycache__", ".pytest_cache")


def _definition(module: ast.Module, dotted: str, source: Path) -> ast.FunctionDef | ast.AsyncFunctionDef:
    body, found = module.body, None
    for name in dotted.split("."):
        matches = [node for node in body if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name]
        # A renamed or moved function must fail here. A stub that no longer covers the feature
        # would make every comparison pass.
        assert len(matches) == 1, f"{source.name} defines {dotted!r} {len(matches)} times"
        found = matches[0]
        body = found.body
    assert isinstance(found, (ast.FunctionDef, ast.AsyncFunctionDef)), f"{dotted!r} is not a function"
    return found


def _stubbed(source: Path, names: Iterable[str], results: dict[str, str], record: Path) -> str:
    text = source.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    module = ast.parse(text)
    # Replace from the bottom up so earlier line numbers stay valid.
    found = sorted(((_definition(module, name, source), name) for name in names),
                   key=lambda item: item[0].lineno, reverse=True)
    for node, name in found:
        first = node.body[0]
        assert first.lineno > node.lineno, f"{name!r} keeps its body on the def line"
        indent = " " * first.col_offset
        label = f"{source.name}:{name}"
        if name in results:
            lines[first.lineno - 1:first.lineno - 1] = [f"{indent}return {results[name]}\n"]
            continue
        lines[first.lineno - 1:first.lineno - 1] = [
            f"{indent}with __import__('io').open({str(record)!r}, 'a', encoding='utf-8') as removed_calls:\n",
            f"{indent}    removed_calls.write({label + chr(10)!r})\n",
            f"{indent}raise RuntimeError({'removed from this tree: ' + label!r})\n",
        ]
    result = "".join(lines)
    compile(result, str(source), "exec")
    return result


def tree_without(functions: dict[str, tuple[str, ...]], destination: Path, *, root: Path = ROOT,
                 returning: dict[str, dict[str, str]] | None = None) -> Path:
    """Copy ``root`` and stub ``{path below src/stateframe: (function or Class.method, ...)}``.

    ``returning`` is for a function that also runs with the feature off, such as the one that looks
    for it. It maps the function to the expression it would return if the feature did not exist.
    """
    returning = returning or {}
    assert functions or returning, "name at least one function to remove"
    assert all(functions.values()) and all(returning.values()), "a file is listed without a function"
    destination.mkdir(parents=True)
    for name in _COPIED:
        source = root / name
        if source.is_dir():
            shutil.copytree(source, destination / name, symlinks=True, ignore=_SKIPPED)
        else:
            shutil.copy2(source, destination / name)
    for relative in sorted({*functions, *returning}):
        target = destination / "src/stateframe" / relative
        results = returning.get(relative, {})
        stubbed = _stubbed(target, (*functions.get(relative, ()), *results), results, destination / RECORD)
        target.chmod(0o644)
        target.write_text(stubbed, encoding="utf-8")
    return destination


def removed_calls(tree: Path) -> list[str]:
    """Return the removed functions a run on ``tree`` tried to call, in order."""
    record = tree / RECORD
    return record.read_text(encoding="utf-8").splitlines() if record.exists() else []
