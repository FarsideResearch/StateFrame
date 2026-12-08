"""Existing tests the task itself orders updated or removed become editable.

Test protection locks every existing test file. A task that explicitly orders specific tests
updated or removed would otherwise be unsatisfiable. A locked file is unlocked only when one
paragraph of the task holds all of: a path resolving to that file, the name of a test function
defined in it, and an instruction verb. The unlock covers the named tests only: every other test
function in the file, and every module-level definition those tests depend on, must stay
byte-identical or the delivery is refused.
"""
from __future__ import annotations

import ast
import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
import re

RECORD_KEY = "task_authorized_test_edits"
SPAN_LIMIT = 300
_VERBS = re.compile(
    r"\b(?:updat|remov|delet|replac|rewrit|retir)(?:e|es|ed|ing)?\b", re.IGNORECASE)
_PATH = re.compile(r"[\w.\-/]+\.py\b")
_IDENT = re.compile(r"[A-Za-z_]\w*")
_PARAGRAPH = re.compile(r"\n\s*\n")


def _normalize(raw: str, known: Iterable[str]) -> str | None:
    """Resolve a mentioned path to a known repository-relative path, tolerating repo/ and ./."""
    known = set(known)
    value = raw.strip().replace("\\", "/")
    while value.startswith("./"):
        value = value[2:]
    if value in known:
        return value
    if value.startswith("repo/") and value[5:] in known:
        return value[5:]
    return None


def _segment(source: str, lines: list[str], node: ast.AST) -> str:
    start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", ())])
    return "\n".join(lines[start - 1:node.end_lineno])


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_test_function(node: ast.AST) -> bool:
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test")


def snapshot(source: str) -> tuple[dict[str, str], dict[str, str], dict[str, ast.AST]] | None:
    """Digest each test function and each module-level binding; None when unparsable.

    Returns (tests by qualified name, bindings by name, test nodes by qualified name). A class
    binding digests everything except its test methods, so setup code is covered.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    lines = source.splitlines()
    tests: dict[str, str] = {}
    nodes: dict[str, ast.AST] = {}
    bindings: dict[str, str] = {}

    def bind(name: str, text: str) -> None:
        bindings[name] = _digest(bindings.get(name, "") + text)

    for statement in tree.body:
        if _is_test_function(statement):
            tests[statement.name] = _digest(_segment(source, lines, statement))
            nodes[statement.name] = statement
        elif isinstance(statement, ast.ClassDef):
            rest = []
            for member in statement.body:
                if _is_test_function(member):
                    qualified = f"{statement.name}.{member.name}"
                    tests[qualified] = _digest(_segment(source, lines, member))
                    nodes[qualified] = member
                else:
                    rest.append(_segment(source, lines, member))
            header = "\n".join(
                [ast.dump(base) for base in statement.bases]
                + [ast.dump(item) for item in statement.decorator_list])
            bind(statement.name, header + "\n" + "\n".join(rest))
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            bind(statement.name, _segment(source, lines, statement))
        elif isinstance(statement, (ast.Import, ast.ImportFrom)):
            module = getattr(statement, "module", None) or ""
            for alias in statement.names:
                bind(alias.asname or alias.name.split(".")[0],
                     f"import {'.' * getattr(statement, 'level', 0)}{module}:{alias.name}")
        elif isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            text = _segment(source, lines, statement)
            for target in targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name):
                        bind(name.id, text)
    return tests, bindings, nodes


def _dependencies(source: str, unnamed: set[str], nodes: Mapping[str, ast.AST],
                  bindings: Mapping[str, str]) -> dict[str, str]:
    """Module-level bindings the unnamed tests rely on, transitively (including fixtures)."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return {}
    by_name: dict[str, list[ast.AST]] = {}
    for statement in tree.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            by_name.setdefault(statement.name, []).append(statement)
    wanted: set[str] = {"pytestmark"} & set(bindings)

    def uses(node: ast.AST) -> set[str]:
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.update(a.arg for a in (*node.args.posonlyargs, *node.args.args,
                                         *node.args.kwonlyargs))
        return names & set(bindings)

    pending = [node for qualified, node in nodes.items() if qualified in unnamed]
    for qualified in unnamed:
        if "." in qualified:
            wanted.add(qualified.split(".", 1)[0])
    while pending:
        for name in uses(pending.pop()):
            if name not in wanted:
                wanted.add(name)
                pending.extend(by_name.get(name, ()))
    # Fixtures defined for a class are reached through the class binding digest above.
    return {name: bindings[name] for name in sorted(wanted)}


def authorize(task: str, files: Mapping[str, str]) -> list[dict[str, object]]:
    """Find test files the task orders updated or removed.

    ``files`` maps repository-relative path to source text for the candidate locked test files.
    """
    records: dict[str, dict[str, object]] = {}
    for paragraph in _PARAGRAPH.split(task or ""):
        verb = _VERBS.search(paragraph)
        if verb is None:
            continue
        mentioned = {path for raw in _PATH.findall(paragraph)
                     if (path := _normalize(raw, files)) is not None}
        words = set(_IDENT.findall(paragraph))
        for path in sorted(mentioned):
            snap = snapshot(files[path])
            if snap is None:
                continue
            tests, bindings, nodes = snap
            simple = {qualified.rsplit(".", 1)[-1] for qualified in tests}
            names = sorted(words & simple)
            if not names:
                continue
            existing = records.setdefault(path, {
                "file": path, "names": [], "quoted_span": "", "_snap": snap})
            existing["names"] = sorted(set(existing["names"]) | set(names))
            if not existing["quoted_span"]:
                existing["quoted_span"] = " ".join(paragraph.split())[:SPAN_LIMIT]
    result = []
    for path in sorted(records):
        record = records[path]
        tests, bindings, nodes = record.pop("_snap")
        named = set(record["names"])
        unnamed = {qualified for qualified in tests if qualified.rsplit(".", 1)[-1] not in named}
        record["unnamed_tests"] = {qualified: tests[qualified] for qualified in sorted(unnamed)}
        record["dependencies"] = _dependencies(files[path], unnamed, nodes, bindings)
        result.append(record)
    return result


def authorized_paths(records: object) -> set[str]:
    if not isinstance(records, list):
        return set()
    return {str(item["file"]) for item in records if isinstance(item, Mapping) and "file" in item}


def receipt(records: object) -> list[dict[str, object]]:
    """The delivery-receipt view: file, names and quoted span only."""
    if not isinstance(records, list):
        return []
    return [{"file": item["file"], "names": list(item.get("names", ())),
             "quoted_span": item.get("quoted_span", "")}
            for item in records if isinstance(item, Mapping) and "file" in item]


def violations(root: Path, records: object) -> list[str]:
    """Unnamed tests, or what they depend on, that changed in an unlocked file."""
    if not isinstance(records, list):
        return []
    problems = []
    for record in records:
        if not isinstance(record, Mapping) or not isinstance(record.get("file"), str):
            continue
        relative = record["file"]
        expected_tests = record.get("unnamed_tests") or {}
        expected_deps = record.get("dependencies") or {}
        try:
            path = PurePosixPath(relative)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(relative)
            source = (root / relative).read_text(encoding="utf-8")
        except (OSError, UnicodeError, ValueError):
            source = None
        snap = snapshot(source) if source is not None else None
        if snap is None:
            if expected_tests:
                problems.append(f"{relative}: unnamed tests cannot be verified "
                                "(file missing or unparsable)")
            continue
        tests, bindings, _ = snap
        changed = sorted(name for name, digest in expected_tests.items()
                         if tests.get(name) != digest)
        changed += sorted(f"{name} (used by an unnamed test)"
                          for name, digest in expected_deps.items()
                          if bindings.get(name) != digest)
        if changed:
            problems.append(f"{relative}: " + ", ".join(changed))
    return problems


def integrity_message(root: Path, records: object) -> str:
    problems = violations(root, records)
    if not problems:
        return ""
    return ("ORIGINAL_TESTS_CHANGED: the task authorizes only the named tests; these other tests "
            "were removed or changed and must be restored: " + "; ".join(problems))


class RefusalFacts:
    """One neutral read-only fact per protected path, after the first refusal on it."""

    def __init__(self) -> None:
        self._paths: dict[str, list[str]] = {}
        self._noted: dict[str, set[str]] = {}

    def bind(self, root: Path, protected: Iterable[str]) -> None:
        key = str(root)
        self._paths[key] = sorted(set(protected))
        self._noted[key] = set()

    def note(self, root: Path | None, relative: str) -> str:
        if root is None:
            return ""
        key = str(root)
        paths = self._paths.get(key)
        if not paths or relative not in paths or relative in self._noted[key]:
            return ""
        self._noted[key].add(relative)
        shown = ", ".join(paths[:20]) + (f" (+{len(paths) - 20} more)" if len(paths) > 20 else "")
        return f"Read-only existing test paths in this run: {shown}."


FACTS = RefusalFacts()
