"""Append-only planning ledger for model-owned spec obligations.

This ledger records the model's obligations, splits, dependencies and evidence.
It owns no requirement content or ordering policy: those remain model decisions.
Every projection is rebuilt from the hash-chained event tape so prose cannot
rewrite the state that appears in a later frame.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import hmac
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Callable


SCHEMA = "stateframe-spec-obligation-ledger/1"
GENESIS_HASH = "0" * 64
MAX_OBLIGATION_CHARS = 2000
MAX_CHECK_CHARS = 1000
MAX_NOTE_CHARS = 2000
MAX_SPLIT_CHILDREN = 16
MAX_DEPENDENCIES = 64
_EVENTS = frozenset({
    "extracted", "add", "split", "depend", "note", "dispute", "link", "discharge", "regress",
    "supersede",
})
_TOOL_OPS = ("add", "split", "depend", "note", "dispute", "link", "list", "source", "supersede")
_ID_RE = re.compile(r"^O[1-9][0-9]*$")
_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])"
    r"(?P<path>(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+|[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,12})"
    r"(?![A-Za-z0-9_-])"
)
_OBLIGATION_IMPORT_IGNORES = frozenset({
    "pytest", "unittest", "hypothesis", "mock", "typing_extensions", "pluggy",
    "_pytest", "tests", "test", "conftest",
})
_NON_PRODUCT_CALLS = frozenset({
    "abs", "all", "any", "ascii", "bin", "bool", "breakpoint", "bytearray", "bytes",
    "callable", "chr", "classmethod", "compile", "complex", "dict", "dir", "divmod",
    "enumerate", "eval", "exec", "filter", "float", "format", "frozenset", "getattr",
    "globals", "hasattr", "hash", "help", "hex", "id", "input", "int", "isinstance",
    "issubclass", "iter", "len", "list", "locals", "map", "max", "memoryview", "min",
    "next", "object", "oct", "open", "ord", "pow", "print", "property", "range", "repr",
    "reversed", "round", "set", "setattr", "slice", "sorted", "staticmethod", "str", "sum",
    "super", "tuple", "type", "vars", "zip", "__import__",
})

_TEST_SHRINK_BASE_GUARD: Callable[..., str | None] | None = None
_TEST_SHRINK_WRAPPER: Callable[..., str | None] | None = None
_TEST_SHRINK_LEDGER: object | None = None


class LedgerJournalError(RuntimeError):
    """The event is in memory but could not be appended to the run journal."""


def _canonical(value: object) -> object:
    """Convert event data to deterministic JSON-compatible values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {
            str(key): _canonical(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_canonical(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_canonical(item) for item in value), key=lambda item: str(item))
    raise TypeError(f"ledger event contains unsupported value: {type(value).__name__}")


def _digest(value: object) -> str:
    payload = json.dumps(_canonical(value), sort_keys=True, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _text(value: object, *, field: str, maximum: int, required: bool = False) -> str:
    if value is None:
        text = ""
    elif isinstance(value, str):
        text = value.strip()
    else:
        raise ValueError(f"{field} must be text")
    if required and not text:
        raise ValueError(f"{field} must be nonempty text")
    if len(text) > maximum:
        raise ValueError(f"{field} exceeds {maximum} characters")
    return text


def _string_tuple(value: object, *, field: str, maximum_items: int) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        values: Sequence[object] = (value,)
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        values = value
    else:
        raise ValueError(f"{field} must be text or a list of text")
    result: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field} entries must be nonempty text")
        normalized = item.strip()
        if normalized not in result:
            result.append(normalized)
    if len(result) > maximum_items:
        raise ValueError(f"{field} has more than {maximum_items} entries")
    return tuple(result)


def _mapping(value: object, *, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return value


def _obligation_mapping(value: object, *, assigned_id: str | None = None) -> dict[str, object]:
    if isinstance(value, Mapping):
        raw = value
    else:
        converter = getattr(value, "to_dict", None)
        converted = converter() if callable(converter) else None
        if isinstance(converted, Mapping):
            raw = converted
        else:
            raise ValueError("obligation must be an object")
    obligation_id = assigned_id if assigned_id is not None else raw.get("id")
    if not isinstance(obligation_id, str) or not _ID_RE.fullmatch(obligation_id):
        raise ValueError("obligation id must use the O1, O2, ... form")
    depends_on = _string_tuple(raw.get("depends_on", ()), field="depends_on",
                               maximum_items=MAX_DEPENDENCIES)
    files = _string_tuple(raw.get("files", ()), field="files", maximum_items=MAX_DEPENDENCIES)
    result: dict[str, object] = {
        "id": obligation_id,
        "clause": _text(raw.get("clause", ""), field="clause", maximum=200),
        "obligation": _text(raw.get("obligation"), field="obligation",
                            maximum=MAX_OBLIGATION_CHARS, required=True),
        "check": _text(raw.get("check", ""), field="check", maximum=MAX_CHECK_CHARS),
        "depends_on": list(depends_on),
        "files": list(files),
    }
    if "source" in raw:
        source = raw.get("source")
        if source is not None:
            source = _mapping(source, field="source")
            quote = _text(source.get("quote"), field="source quote", maximum=MAX_NOTE_CHARS,
                          required=True)
            clause = _text(source.get("clause", result["clause"]), field="source clause",
                           maximum=200, required=True)
            normalized_source: dict[str, object] = {"quote": quote, "clause": clause}
            has_start, has_end = "start" in source, "end" in source
            if has_start != has_end:
                raise ValueError("source offsets must include both start and end")
            if has_start:
                start, end = source.get("start"), source.get("end")
                if type(start) is not int or type(end) is not int or start < 0 or end < start:
                    raise ValueError("source offsets must be non-negative character offsets")
                if end - start != len(quote):
                    raise ValueError("source offsets must match the exact quote length")
                normalized_source.update({"start": start, "end": end})
            source = normalized_source
        result["source"] = source
    if "why" in raw:
        result["why"] = _text(raw.get("why"), field="why", maximum=MAX_NOTE_CHARS)
    if "kind" in raw:
        kind = _text(raw.get("kind"), field="kind", maximum=40, required=True)
        if kind not in {"behavior", "error", "atomicity", "idempotency", "concurrency",
                        "time", "persistence", "validation", "compat", "api"}:
            raise ValueError("kind must be one of the supported obligation kinds")
        result["kind"] = kind
    return result


def _normalized_clause_label(value: object) -> str:
    text = value.strip() if isinstance(value, str) else ""
    match = re.fullmatch(
        r"(?:clause\s+)?(?P<number>\d+(?:\.\d+)*)(?:[.)]|\s*[:\-])?",
        text,
        flags=re.IGNORECASE,
    )
    return match.group("number") if match is not None else text.casefold()


def _source_clause_at_offset(spec_text: str, offset: int) -> str:
    """Resolve the numbered clause at a character offset with the extractor's parser."""
    from kernel_spec_obligations import _NUMBERED_LINE

    clause = ""
    char_offset = 0
    for line in spec_text.splitlines(keepends=True):
        match = _NUMBERED_LINE.match(line.rstrip("\r\n"))
        if match is not None and char_offset <= offset:
            clause = match.group("number")
        char_offset += len(line)
    return clause or "intro"


def _validate_source_record(record: Mapping[str, object], spec_text: str) -> None:
    source = record.get("source")
    if not isinstance(source, Mapping):
        return
    source_clause = _normalized_clause_label(source.get("clause"))
    record_clause = _normalized_clause_label(record.get("clause"))
    if source_clause != record_clause:
        raise ValueError("obligation clause label does not match its source quote")
    if not spec_text:
        # Extraction records are applied before the run binds its authoritative
        # text. bind_spec_text performs the full offset and containment check.
        return
    quote = source.get("quote")
    start, end = source.get("start"), source.get("end")
    if (not isinstance(quote, str) or type(start) is not int or type(end) is not int
            or start < 0 or end < start or end - start != len(quote)
            or spec_text[start:end] != quote):
        raise ValueError("obligation source quote does not match the stored spec")
    expected_clause = _source_clause_at_offset(spec_text, start)
    if (_normalized_clause_label(source.get("clause")) != expected_clause
            or _normalized_clause_label(record.get("clause")) != expected_clause):
        raise ValueError("obligation clause label does not match its source quote offset")


def _op_schema(op: str, properties: Mapping[str, object], required: Sequence[str]) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {"op": {"const": op}, **dict(properties)},
        "required": ["op", *required],
        "additionalProperties": False,
    }


_ID_SCHEMA = {"type": "string", "pattern": "^O[1-9][0-9]*$"}
_TEXT_SCHEMA = {"type": "string", "minLength": 1}
_LIST_CURSOR_SCHEMA = {"type": "string", "maxLength": 32}
_CHILD_SCHEMA = {
    "oneOf": [
        _TEXT_SCHEMA,
        {"type": "object", "properties": {
            "obligation": _TEXT_SCHEMA,
            "check": {"type": "string"},
            "depends_on": {"type": "array", "items": _ID_SCHEMA, "maxItems": MAX_DEPENDENCIES},
            "files": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_DEPENDENCIES},
        }, "required": ["obligation"], "additionalProperties": False},
    ]
}
_OBLIGATION_OP_SCHEMAS = (
    _op_schema("add", {
        "obligation": {**_TEXT_SCHEMA, "maxLength": MAX_OBLIGATION_CHARS},
        "check": {"type": "string", "maxLength": MAX_CHECK_CHARS},
        "depends_on": {"type": "array", "items": _ID_SCHEMA, "maxItems": MAX_DEPENDENCIES},
        "files": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_DEPENDENCIES},
    }, ("obligation",)),
    _op_schema("split", {
        "id": _ID_SCHEMA,
        "children": {"type": "array", "minItems": 2, "maxItems": MAX_SPLIT_CHILDREN,
                     "items": _CHILD_SCHEMA},
    }, ("id", "children")),
    _op_schema("depend", {
        "id": _ID_SCHEMA,
        "on": {"oneOf": [_ID_SCHEMA, {"type": "array", "items": _ID_SCHEMA,
                                         "maxItems": MAX_DEPENDENCIES}]},
    }, ("id", "on")),
    _op_schema("note", {
        "id": _ID_SCHEMA,
        "text": {**_TEXT_SCHEMA, "maxLength": MAX_NOTE_CHARS},
    }, ("text",)),
    _op_schema("dispute", {
        "id": _ID_SCHEMA,
        "reason": {**_TEXT_SCHEMA, "maxLength": MAX_NOTE_CHARS},
        "evidence": {"oneOf": [_TEXT_SCHEMA, {"type": "array", "items": _TEXT_SCHEMA,
                                                "maxItems": MAX_DEPENDENCIES}]},
    }, ("id", "reason", "evidence")),
    _op_schema("link", {
        "id": _ID_SCHEMA,
        "path": {**_TEXT_SCHEMA, "maxLength": 512},
        "why": {"type": "string", "maxLength": 1000},
    }, ("id", "path")),
    _op_schema("list", {"cursor": _LIST_CURSOR_SCHEMA}, ()),
    _op_schema("source", {"id": _ID_SCHEMA}, ("id",)),
    _op_schema("supersede", {
        "id": _ID_SCHEMA,
        "obligation": {**_TEXT_SCHEMA, "maxLength": MAX_OBLIGATION_CHARS},
        "reason": {**_TEXT_SCHEMA, "maxLength": MAX_NOTE_CHARS},
        "quote": {**_TEXT_SCHEMA, "maxLength": MAX_NOTE_CHARS},
        "check": {"type": "string", "maxLength": MAX_CHECK_CHARS},
    }, ("id", "obligation", "reason", "quote")),
)
OBLIGATIONS_TOOL: dict[str, object] = {
    "type": "function",
    "function": {
        "name": "obligations",
        "description": (
            "Record or refine the implementation plan as append-only obligations. Use add, split, depend, note, "
            "dispute, link, list, source, or supersede. Depend records the complete current dependency set, "
            "with an empty list to clear it. There is no edit or delete operation; split an obligation to refine it. "
            "Supersede must include a verbatim source quote and a reason. "
            "Call with no arguments to list open obligations. For later pages, use list with next_cursor as cursor."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": list(_TOOL_OPS)},
                "id": _ID_SCHEMA,
                "obligation": {"type": "string", "maxLength": MAX_OBLIGATION_CHARS},
                "check": {"type": "string", "maxLength": MAX_CHECK_CHARS},
                "depends_on": {"type": "array", "items": _ID_SCHEMA, "maxItems": MAX_DEPENDENCIES},
                "files": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_DEPENDENCIES},
                "children": {"type": "array", "minItems": 2, "maxItems": MAX_SPLIT_CHILDREN,
                             "items": _CHILD_SCHEMA},
                "on": {"oneOf": [_ID_SCHEMA, {"type": "array", "items": _ID_SCHEMA,
                                                "maxItems": MAX_DEPENDENCIES}]},
                "text": {"type": "string", "maxLength": MAX_NOTE_CHARS},
                "reason": {"type": "string", "maxLength": MAX_NOTE_CHARS},
                "quote": {"type": "string", "maxLength": MAX_NOTE_CHARS},
                "evidence": {"oneOf": [_TEXT_SCHEMA, {"type": "array", "items": _TEXT_SCHEMA,
                                                        "maxItems": MAX_DEPENDENCIES}]},
                "path": {"type": "string", "maxLength": 512},
                "why": {"type": "string", "maxLength": 1000},
                "cursor": _LIST_CURSOR_SCHEMA,
            },
            "additionalProperties": False,
            "oneOf": [*_OBLIGATION_OP_SCHEMAS, {"type": "object", "properties": {}, "additionalProperties": False}],
        },
    },
}


def _event_hash(event: Mapping[str, object]) -> str:
    return _digest({key: value for key, value in event.items() if key != "sha256"})


def _verify_events(events: object) -> bool:
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes, bytearray)):
        return False
    previous = GENESIS_HASH
    for index, raw_event in enumerate(events, 1):
        if not isinstance(raw_event, Mapping):
            return False
        event = dict(raw_event)
        if (type(event.get("seq")) is not int or event["seq"] != index
                or event.get("prev_hash") != previous
                or event.get("op") not in _EVENTS
                or not isinstance(event.get("sha256"), str)):
            return False
        try:
            digest = _event_hash(event)
        except (TypeError, ValueError):
            return False
        if not hmac.compare_digest(digest, event["sha256"]):
            return False
        previous = digest
    return True


def _id_number(value: str) -> int:
    match = _ID_RE.fullmatch(value)
    return int(value[1:]) if match else 0


def _id_token(test_name: str, test_source: str) -> str | None:
    match = re.search(r"(?:^|_)(O[1-9][0-9]*)(?:_|$)", test_name)
    if match is None:
        match = re.search(r"\b(O[1-9][0-9]*)\b", test_source)
    return match.group(1) if match is not None else None


def _is_assertion_call(node: ast.Call) -> bool:
    function = node.func
    if isinstance(function, ast.Attribute):
        if function.attr == "raises" and isinstance(function.value, ast.Name) and function.value.id == "pytest":
            return True
        if (function.attr.startswith("assert") and isinstance(function.value, ast.Name)
                and function.value.id == "self"):
            return True
    return False


def _product_imports(tree: ast.AST) -> bool:
    stdlib = getattr(sys, "stdlib_module_names", frozenset())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name.split(".", 1)[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                continue
            names = [(node.module or "").split(".", 1)[0]]
        else:
            continue
        if any(name and name not in stdlib and name not in _OBLIGATION_IMPORT_IGNORES
               and not name.startswith("_") for name in names):
            return True
    return False


def _stdlib_imported_names(tree: ast.AST) -> tuple[set[str], set[str], bool]:
    stdlib = getattr(sys, "stdlib_module_names", frozenset())
    names: set[str] = set()
    modules: set[str] = set()
    imported_every_name = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in stdlib:
                    names.add(alias.asname or root)
                    modules.add(alias.asname or root)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            module = node.module or ""
            root = module.split(".", 1)[0]
            if root in stdlib:
                modules.add(root)
                if any(alias.name == "*" for alias in node.names):
                    imported_every_name = True
                names.update(alias.asname or alias.name for alias in node.names if alias.name != "*")
    return names, modules, imported_every_name


def _product_calls(tree: ast.AST) -> bool:
    standard_names, standard_modules, imported_every_name = _stdlib_imported_names(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _is_assertion_call(node):
            continue
        function = node.func
        if isinstance(function, ast.Name):
            if (function.id not in _NON_PRODUCT_CALLS and function.id not in standard_names
                    and not imported_every_name):
                return True
        elif isinstance(function, ast.Attribute):
            if isinstance(function.value, ast.Name):
                root = function.value.id
                if (root not in _OBLIGATION_IMPORT_IGNORES and root not in {"self", "cls"}
                        and root not in standard_modules and root not in standard_names):
                    return True
            elif isinstance(function.value, ast.Attribute):
                root: ast.expr = function.value
                while isinstance(root, ast.Attribute):
                    root = root.value
                if (isinstance(root, ast.Name) and root.id not in _OBLIGATION_IMPORT_IGNORES | {"self", "cls"}
                        and root.id not in standard_modules and root.id not in standard_names):
                    return True
    return False


def _test_function_tree(tree: ast.Module, test_name: str) -> tuple[ast.Module, ast.AST] | None:
    """Return module imports plus the one test function named by a receipt."""
    if "::" in test_name:
        class_name, function_name = test_name.rsplit("::", 1)
    else:
        class_name, function_name = "", test_name

    top_level = [node for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name == function_name]
    methods = [member for node in tree.body if isinstance(node, ast.ClassDef)
               and (not class_name or node.name == class_name)
               for member in node.body
               if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
               and member.name == function_name]
    if class_name:
        candidates = methods
    elif top_level:
        candidates = top_level
    else:
        candidates = methods
    if len(candidates) != 1:
        return None

    imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    scoped = ast.Module(body=[*imports, candidates[0]], type_ignores=[])
    return scoped, candidates[0]


def vacuous_reason(test_source: str, test_name: str) -> str | None:
    """Warn unless the cited test function itself exercises code and asserts."""
    try:
        tree = ast.parse(test_source)
    except (SyntaxError, TypeError, ValueError):
        obligation_id = _id_token(test_name, test_source)
        label = f"{obligation_id}'s test" if obligation_id else "test"
        return f"{label} asserts nothing about product behavior"

    selected = _test_function_tree(tree, test_name)
    if selected is None:
        obligation_id = _id_token(test_name, "")
        label = f"{obligation_id}'s test" if obligation_id else "test"
        return f"{label} asserts nothing about product behavior"
    scoped_tree, function = selected
    function_source = ast.get_source_segment(test_source, function) or ""
    obligation_id = _id_token(test_name, function_source)
    label = f"{obligation_id}'s test" if obligation_id else "test"
    has_assertion = any(isinstance(node, ast.Assert)
                        or isinstance(node, ast.Call) and _is_assertion_call(node)
                        for node in ast.walk(function))
    has_product_code = _product_imports(scoped_tree) or _product_calls(scoped_tree)
    if has_assertion and has_product_code:
        return None
    return f"{label} asserts nothing about product behavior"


def _spec_obligations_enabled() -> bool:
    from kernel_spec_obligations import enabled

    return enabled()


def _test_shrink_ids(ledger: object, path: object, source: str,
                     root: Path | None) -> tuple[str, ...]:
    """Find open or satisfied obligations cited by an existing repository test."""
    target = path if isinstance(path, Path) else Path(str(path))
    repository = Path(root).resolve() if root is not None else getattr(ledger, "_repo_root", None)
    try:
        resolved = target.resolve(strict=True)
        relative = resolved.relative_to(repository).as_posix() if isinstance(repository, Path) else target.as_posix()
    except (OSError, RuntimeError, ValueError):
        return ()
    parts = Path(relative).parts
    path_name = Path(relative).name
    test_tree = "tests" in parts or "test" in parts
    root_pytest_file = (len(parts) == 1
                        and (path_name.startswith("test_") or path_name.endswith("_test.py")))
    if not relative.endswith(".py") or not (test_tree or root_pytest_file):
        return ()

    projection = ledger._projection()
    obligations = projection["obligations"]
    order = projection["order"]
    disputed = projection["disputed"]
    superseded = projection["superseded"]
    children = projection["children"]
    results = projection["test_results"]
    if not all(isinstance(value, Mapping) for value in
               (obligations, disputed, superseded, children, results)) or not isinstance(order, list):
        return ()

    def satisfied(identifier: str, visiting: frozenset[str] = frozenset()) -> bool:
        if identifier in visiting or identifier in disputed or identifier in superseded:
            return False
        descendants = children.get(identifier, ())
        if descendants:
            return all(satisfied(str(child), visiting | {identifier}) for child in descendants)
        status = results.get(identifier, {})
        return (isinstance(status, Mapping) and bool(status)
                and all(bool(result[0]) for result in status.values()))

    cited_text = f"{relative}\n{source}"
    matched: list[str] = []
    for raw_identifier in order:
        identifier = str(raw_identifier)
        if identifier not in obligations or identifier in disputed or identifier in superseded:
            continue
        if not re.search(rf"(?<![A-Za-z0-9]){re.escape(identifier)}(?![A-Za-z0-9])", cited_text):
            continue
        if not ledger._resolved(identifier, projection) or satisfied(identifier):
            matched.append(identifier)
    return tuple(matched)


def _install_test_shrink_guard(ledger: object) -> None:
    """Add the obligation-specific check at the engine's shared writer seam.

    Every normal edit tool passes through ``guard_write``. Keeping this hook
    beside the run-scoped ledger lets the feature stay switch-gated without
    changing the legacy writer modules or their switch-off request path.
    """
    global _TEST_SHRINK_BASE_GUARD, _TEST_SHRINK_LEDGER, _TEST_SHRINK_WRAPPER
    if not _spec_obligations_enabled():
        return
    import kernel_destructive_edit_guard

    _TEST_SHRINK_LEDGER = ledger
    if _TEST_SHRINK_WRAPPER is None:
        original = kernel_destructive_edit_guard.guard_write
        _TEST_SHRINK_BASE_GUARD = original

        def guard_write(path: object, after_source: str, *, root: Path | None = None,
                        public_brief: object = None) -> str | None:
            if not _spec_obligations_enabled():
                return original(path, after_source, root=root, public_brief=public_brief)
            active = _TEST_SHRINK_LEDGER
            if active is not None and isinstance(after_source, str):
                target = path if isinstance(path, Path) else Path(str(path))
                try:
                    before_source = (target.read_text(encoding="utf-8", errors="replace")
                                     if target.is_file() else None)
                except OSError:
                    before_source = None
                if before_source is not None:
                    before_lines = len(before_source.splitlines())
                    after_lines = len(after_source.splitlines())
                    identifiers = _test_shrink_ids(active, target, before_source, root)
                    if identifiers and 2 * after_lines < before_lines:
                        repository = (
                            Path(root).resolve() if root is not None
                            else Path(getattr(active, "_repo_root", Path.cwd())).resolve()
                        )
                        relative = target.resolve(strict=True).relative_to(repository).as_posix()
                        refusal = (
                            f"OBLIGATION_TEST_SHRINK_REFUSED {relative} "
                            f"{before_lines} {after_lines}; obligations "
                            f"{', '.join(identifiers)} are cited by this test file. Nothing was changed."
                        )
                        journal = getattr(active, "_journal", None)
                        emit = getattr(journal, "emit", None)
                        if not callable(emit):
                            return (f"{refusal} Audit event could not be recorded; "
                                    "the write remains refused.")
                        try:
                            emit(
                                "obligation_test_shrink",
                                producer="kernel_obligation_ledger",
                                path=relative,
                                before_lines=before_lines,
                                after_lines=after_lines,
                                obligation_ids=list(identifiers),
                                refusal=refusal,
                            )
                        except Exception:
                            return (f"{refusal} Audit event could not be recorded; "
                                    "the write remains refused.")
                        return refusal
            if _TEST_SHRINK_BASE_GUARD is None:
                raise RuntimeError("obligation test-shrink writer guard is not initialized")
            return _TEST_SHRINK_BASE_GUARD(
                path, after_source, root=root, public_brief=public_brief)

        _TEST_SHRINK_WRAPPER = guard_write

    wrapper = _TEST_SHRINK_WRAPPER
    base = _TEST_SHRINK_BASE_GUARD
    assert wrapper is not None and base is not None
    kernel_destructive_edit_guard.guard_write = wrapper
    # This tool imports the shared guard once at module load; other writers
    # resolve it dynamically and see the replacement above.
    edit_source_tool = sys.modules.get("kernel_edit_source_tool")
    namespace = getattr(edit_source_tool, "__dict__", None)
    if isinstance(namespace, dict) and namespace.get("guard_write") is base:
        namespace["guard_write"] = wrapper


class Ledger:
    """Append-only obligation events with a verifiable SHA-256 hash chain."""

    def __init__(self, obligations: Sequence[object] = (), *, journal: object | None = None,
                 repo_root: str | Path | None = None, spec_text: str = ""):
        self._events: list[dict[str, object]] = []
        self._journal = journal
        self._repo_root = Path(repo_root or Path.cwd()).resolve()
        self._spec_text = spec_text if isinstance(spec_text, str) else ""
        if obligations:
            result = self.apply({"op": "extracted", "obligations": list(obligations)})
            if result.get("ok") is not True:
                raise ValueError(str(result.get("error", "could not record extracted obligations")))

    @property
    def events(self) -> list[dict[str, object]]:
        """A detached view; callers cannot edit the authoritative event tape."""
        return copy.deepcopy(self._events)

    @classmethod
    def from_state(cls, state: Mapping[str, object], *, journal: object | None = None,
                   repo_root: str | Path | None = None,
                   spec_text: str = "") -> "Ledger":
        if not isinstance(state, Mapping) or state.get("schema") != SCHEMA:
            raise ValueError("invalid obligation ledger state schema")
        events = state.get("events")
        if not _verify_events(events):
            raise ValueError("obligation ledger hash chain integrity check failed")
        ledger = cls(journal=journal, repo_root=repo_root, spec_text=spec_text)
        ledger._events = copy.deepcopy([dict(event) for event in events])
        projection = ledger._projection()  # Reject structurally invalid but correctly hashed state.
        if any(isinstance(record, Mapping) and isinstance(record.get("source"), Mapping)
               for record in projection["obligations"].values()) and not spec_text:
            raise ValueError("stored spec text is required to restore obligation provenance")
        if spec_text:
            for record in projection["obligations"].values():
                if not isinstance(record, Mapping) or not isinstance(record.get("source"), Mapping):
                    continue
                _validate_source_record(record, spec_text)
        return ledger

    def to_state(self) -> dict[str, object]:
        return {"schema": SCHEMA, "events": copy.deepcopy(self._events)}

    def bind_spec_text(self, spec_text: str) -> None:
        """Bind the authoritative run spec without duplicating it in the ledger event tape."""
        if not isinstance(spec_text, str):
            raise TypeError("spec_text must be text")
        projection = self._projection()
        for record in projection["obligations"].values():
            if isinstance(record, Mapping) and isinstance(record.get("source"), Mapping):
                if not spec_text:
                    raise ValueError("stored spec text is required to validate obligation provenance")
                _validate_source_record(record, spec_text)
        self._spec_text = spec_text
        _install_test_shrink_guard(self)

    def verify_chain(self) -> bool:
        return _verify_events(self._events)

    def _append_event(self, op: str, **fields: object) -> dict[str, object]:
        if op not in _EVENTS:
            raise ValueError(f"unknown ledger event: {op}")
        previous = self._events[-1]["sha256"] if self._events else GENESIS_HASH
        event: dict[str, object] = {
            "seq": len(self._events) + 1,
            "op": op,
            **copy.deepcopy(fields),
            "prev_hash": previous,
        }
        event["sha256"] = _event_hash(event)
        self._events.append(event)
        emit = getattr(self._journal, "emit", None)
        if callable(emit):
            try:
                emit("spec_obligation_ledger_event", producer="kernel_obligation_ledger",
                     sequence=event["seq"], event=copy.deepcopy(event),
                     prev_hash=event["prev_hash"], sha256=event["sha256"])
            except Exception as error:
                raise LedgerJournalError("could not append obligation event to run journal") from error
        return event

    def _projection(self) -> dict[str, object]:
        obligations: dict[str, dict[str, object]] = {}
        order: list[str] = []
        children: dict[str, list[str]] = {}
        disputed: dict[str, list[dict[str, object]]] = {}
        superseded: dict[str, dict[str, object]] = {}
        notes: dict[str, list[dict[str, object]]] = {}
        link_events: list[dict[str, object]] = []
        test_results: dict[str, dict[str, tuple[bool, int]]] = {}
        regressions: dict[str, dict[str, dict[str, object]]] = {}
        for event in self._events:
            op = event["op"]
            if op == "extracted":
                records = event.get("obligations", ())
                if not isinstance(records, Sequence) or isinstance(records, (str, bytes, bytearray)):
                    raise ValueError("invalid extracted obligations event")
                for raw in records:
                    record = _obligation_mapping(raw)
                    obligation_id = str(record["id"])
                    if obligation_id in obligations:
                        raise ValueError(f"duplicate obligation id: {obligation_id}")
                    obligations[obligation_id] = record
                    order.append(obligation_id)
            elif op == "add":
                record = _obligation_mapping(event)
                obligation_id = str(record["id"])
                if obligation_id in obligations:
                    raise ValueError(f"duplicate obligation id: {obligation_id}")
                obligations[obligation_id] = record
                order.append(obligation_id)
            elif op == "split":
                parent = str(event.get("id", ""))
                if parent not in obligations or parent in children:
                    raise ValueError("invalid split parent in ledger state")
                raw_children = event.get("children", ())
                if not isinstance(raw_children, Sequence) or isinstance(raw_children, (str, bytes, bytearray)):
                    raise ValueError("invalid split children in ledger state")
                children[parent] = []
                for raw_child in raw_children:
                    record = _obligation_mapping(raw_child)
                    child_id = str(record["id"])
                    if child_id in obligations:
                        raise ValueError(f"duplicate obligation id: {child_id}")
                    obligations[child_id] = record
                    order.append(child_id)
                    children[parent].append(child_id)
            elif op == "depend":
                obligation_id = str(event.get("id", ""))
                on = event.get("on")
                if obligation_id not in obligations:
                    raise ValueError("invalid dependency event in ledger state")
                if isinstance(on, str) and on:
                    dependencies = [on]
                elif isinstance(on, Sequence) and not isinstance(on, (str, bytes, bytearray)):
                    dependencies = list(_string_tuple(on, field="on", maximum_items=MAX_DEPENDENCIES))
                else:
                    raise ValueError("invalid dependency event in ledger state")
                obligations[obligation_id]["depends_on"] = dependencies
            elif op == "dispute":
                obligation_id = str(event.get("id", ""))
                if obligation_id not in obligations:
                    raise ValueError("invalid dispute id in ledger state")
                disputed.setdefault(obligation_id, []).append(copy.deepcopy(dict(event)))
            elif op == "supersede":
                obligation_id = str(event.get("id", ""))
                raw_new = event.get("new_obligation")
                if obligation_id not in obligations or obligation_id in superseded:
                    raise ValueError("invalid superseded obligation in ledger state")
                record = _obligation_mapping(raw_new)
                new_id = str(record["id"])
                if new_id in obligations:
                    raise ValueError(f"duplicate obligation id: {new_id}")
                reason = _text(event.get("reason"), field="reason", maximum=MAX_NOTE_CHARS,
                               required=True)
                quote = _text(event.get("quote"), field="quote", maximum=MAX_NOTE_CHARS,
                              required=True)
                obligations[new_id] = record
                order.append(new_id)
                superseded[obligation_id] = {
                    "new_id": new_id, "reason": reason, "quote": quote,
                    "sequence": int(event["seq"]),
                }
            elif op == "link":
                obligation_id = str(event.get("id", ""))
                if obligation_id not in obligations:
                    raise ValueError("invalid link id in ledger state")
                link_events.append(copy.deepcopy(dict(event)))
            elif op == "note":
                note_id = event.get("id")
                if note_id is not None and str(note_id) not in obligations:
                    raise ValueError("invalid note id in ledger state")
                if note_id is not None:
                    notes.setdefault(str(note_id), []).append(copy.deepcopy(dict(event)))
            elif op == "discharge":
                obligation_id = str(event.get("id", ""))
                test = str(event.get("test", ""))
                if obligation_id not in obligations or not test or type(event.get("green")) is not bool:
                    raise ValueError("invalid discharge event in ledger state")
                test_results.setdefault(obligation_id, {})[test] = (bool(event["green"]), int(event["seq"]))
                if event["green"]:
                    regressions.get(obligation_id, {}).pop(test, None)
            elif op == "regress":
                obligation_id = str(event.get("id", ""))
                test = str(event.get("test", ""))
                if obligation_id not in obligations or not test:
                    raise ValueError("invalid regression event in ledger state")
                test_results.setdefault(obligation_id, {})[test] = (False, int(event["seq"]))
                regressions.setdefault(obligation_id, {})[test] = copy.deepcopy(dict(event))
        return {
            "obligations": obligations,
            "order": order,
            "children": children,
            "disputed": disputed,
            "superseded": superseded,
            "notes": notes,
            "links": link_events,
            "test_results": test_results,
            "regressions": regressions,
        }

    def _next_id(self, projection: Mapping[str, object] | None = None) -> str:
        projected = projection if projection is not None else self._projection()
        obligations = projected["obligations"]
        assert isinstance(obligations, Mapping)
        largest = max((_id_number(str(item)) for item in obligations), default=0)
        return f"O{largest + 1}"

    def _path_candidates(self, record: Mapping[str, object]) -> tuple[str, ...]:
        values: list[str] = []
        files = record.get("files", ())
        if isinstance(files, Sequence) and not isinstance(files, (str, bytes, bytearray)):
            values.extend(str(item) for item in files if isinstance(item, str))
        obligation = str(record.get("obligation", ""))
        values.extend(match.group("path").rstrip(".") for match in _PATH_RE.finditer(obligation))
        result: list[str] = []
        for path in values:
            if path not in result:
                result.append(path)
        return tuple(result)

    def _path_problem(self, raw_path: str) -> tuple[str | None, str | None]:
        normalized = raw_path.replace("\\", "/")
        candidate = PurePosixPath(normalized)
        if (not normalized or candidate.is_absolute() or normalized.startswith("~")
                or any(part in {"", ".", ".."} for part in candidate.parts)
                or candidate.as_posix() != normalized):
            return None, "path must be a canonical repository-relative path"
        try:
            resolved = (self._repo_root / Path(*candidate.parts)).resolve(strict=True)
        except (OSError, RuntimeError):
            return None, "path does not exist"
        if not resolved.is_relative_to(self._repo_root):
            return None, "path resolves outside the repository"
        if not resolved.is_file():
            return None, "path is not a file"
        try:
            from kernel_execution_policy import run_sandboxed

            ignored = run_sandboxed(
                ("git", "check-ignore", "--quiet", "--no-index", "--", normalized),
                self._repo_root,
                timeout=1.5,
                env={**os.environ, "LC_ALL": "C"},
                output_limit=1024,
                readonly_workspace=True,
            )
        except (OSError, RuntimeError, ValueError):
            return None, "could not verify whether path is ignored"
        if ignored.timed_out:
            return None, "could not verify whether path is ignored"
        if ignored.completed.returncode == 0:
            return None, "path is ignored by Git"
        if ignored.completed.returncode == 1:
            if ignored.completed.stdout or ignored.completed.stderr:
                return None, "could not verify whether path is ignored"
            return normalized, None
        if ignored.completed.returncode == 128 and not ignored.completed.stdout:
            lines = ignored.completed.stderr.splitlines()
            boundary = "Stopping at filesystem boundary (GIT_DISCOVERY_ACROSS_FILESYSTEM not set)."
            missing_repo = (
                bool(lines) and lines[0].startswith("fatal: not a git repository (or any ")
                and lines[1:] in ([], [boundary])
            )
            # An exported source tree may end at the sandbox mount boundary.
            # Other diagnostics, including launcher failures, cannot verify a link.
            if missing_repo and not os.path.lexists(self._repo_root / ".git"):
                return normalized, None
        return None, "could not verify whether path is ignored"

    def _link_path(self, obligation_id: str, raw_path: str, why: str,
                   *, source: str = "tool") -> dict[str, object]:
        normalized, problem = self._path_problem(raw_path)
        if problem is not None:
            message = f"Not linked: {raw_path}: {problem}."
            self._append_event("note", id=obligation_id, text=message, source="link-validation")
            return {"path": raw_path, "linked": False, "message": message}
        self._append_event("link", id=obligation_id, path=normalized,
                           why=why or "linked by the model", source=source)
        return {"path": normalized, "linked": True}

    def _auto_link(self, record: Mapping[str, object]) -> tuple[list[str], list[str]]:
        obligation_id = str(record["id"])
        linked: list[str] = []
        notes: list[str] = []
        for path in self._path_candidates(record):
            outcome = self._link_path(obligation_id, path, "named in the obligation", source="file-hint")
            if outcome["linked"] is True:
                linked.append(str(outcome["path"]))
            else:
                notes.append(str(outcome["message"]))
        return linked, notes

    def apply_tool_with_receipt(self, arguments: dict[str, object]) -> tuple[dict[str, object], str]:
        """Classify the requested operation from its public reply and the events it committed."""
        kind = arguments.get("op") if isinstance(arguments, Mapping) else None
        if isinstance(kind, str) and kind in _EVENTS and kind not in _TOOL_OPS:
            return {"ok": False, "error": f"unsupported obligation operation: {kind}"}, "REJECTED_CONTRACT"

        start = len(self._events)
        result = self.apply(arguments)
        if kind not in _TOOL_OPS:
            return result, "REJECTED_CONTRACT"
        if kind in ("list", "source"):
            return result, "OK" if result.get("ok") is True else "SELECTOR_ERROR"
        if result.get("ok") is not True:
            return result, "REJECTED"
        # A refused link can successfully append a validation note. Only the
        # requested ledger event establishes that the intended write landed.
        if any(event["op"] == kind for event in self._events[start:]):
            return result, "ACCEPTED"
        return result, "REJECTED"

    def apply(self, op: dict[str, object]) -> dict[str, object]:
        """Apply one model or host operation without editing prior events."""
        if not isinstance(op, Mapping):
            return {"ok": False, "error": "operation must be an object"}
        kind = op.get("op")
        if not isinstance(kind, str):
            return {"ok": False, "error": "operation requires a text op"}
        try:
            projection = self._projection()
            obligations = projection["obligations"]
            children = projection["children"]
            disputed = projection["disputed"]
            assert isinstance(obligations, Mapping)
            assert isinstance(children, Mapping)
            assert isinstance(disputed, Mapping)

            if kind == "list":
                return {"ok": True, "items": self.open_items()}

            if kind == "source":
                obligation_id = _text(op.get("id"), field="id", maximum=32, required=True)
                record = obligations.get(obligation_id)
                if not isinstance(record, Mapping):
                    raise ValueError(f"unknown obligation: {obligation_id}")
                source = record.get("source")
                fallback_quote = source.get("quote", "") if isinstance(source, Mapping) else ""
                source_clause = (source.get("clause", record.get("clause", ""))
                                 if isinstance(source, Mapping) else record.get("clause", ""))
                try:
                    from kernel_spec_obligations import source_clause_text
                except ImportError:
                    source_clause_text = None
                text = (source_clause_text(self._spec_text, str(source_clause), str(fallback_quote))
                        if callable(source_clause_text) else "")
                if not text:
                    raise ValueError(f"source clause is unavailable for {obligation_id}")
                return {"ok": True, "id": obligation_id, "clause": text}

            if kind == "extracted":
                if self._events:
                    raise ValueError("extracted obligations can only be recorded once, before planning changes")
                raw_items = op.get("obligations")
                if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes, bytearray)):
                    raise ValueError("extracted obligations must be a list")
                if not raw_items:
                    raise ValueError("extraction cannot be silently empty")
                normalized = [_obligation_mapping(item) for item in raw_items]
                for record in normalized:
                    _validate_source_record(record, self._spec_text)
                ids = [str(item["id"]) for item in normalized]
                if len(set(ids)) != len(ids):
                    raise ValueError("extracted obligation ids must be unique")
                expected = [f"O{index}" for index in range(1, len(normalized) + 1)]
                if ids != expected:
                    raise ValueError("extracted obligation ids must be sequential from O1")
                self._append_event("extracted", obligations=normalized)
                linked: list[str] = []
                notes: list[str] = []
                for item in normalized:
                    item_links, item_notes = self._auto_link(item)
                    linked.extend(item_links)
                    notes.extend(item_notes)
                return {"ok": True, "count": len(normalized), "ids": ids,
                        "links": linked, "notes": notes}

            if kind == "add":
                obligation_id = self._next_id(projection)
                raw = dict(op)
                raw["id"] = obligation_id
                raw.setdefault("clause", "")
                raw.setdefault("depends_on", ())
                raw.setdefault("files", ())
                record = _obligation_mapping(raw)
                _validate_source_record(record, self._spec_text)
                self._append_event("add", **record)
                linked, notes = self._auto_link(record)
                return {"ok": True, "id": obligation_id, "links": linked, "notes": notes}

            if kind == "split":
                parent_id = _text(op.get("id"), field="id", maximum=32, required=True)
                if parent_id not in obligations:
                    raise ValueError(f"unknown obligation: {parent_id}")
                if parent_id in children:
                    raise ValueError(f"{parent_id} has already been split")
                raw_children = op.get("children")
                if (not isinstance(raw_children, Sequence) or isinstance(raw_children, (str, bytes, bytearray))
                        or not 2 <= len(raw_children) <= MAX_SPLIT_CHILDREN):
                    raise ValueError(f"split requires 2 to {MAX_SPLIT_CHILDREN} children")
                next_id = self._next_id(projection)
                child_records: list[dict[str, object]] = []
                for offset, raw_child in enumerate(raw_children):
                    if isinstance(raw_child, str):
                        raw_child = {"obligation": raw_child}
                    child = _mapping(raw_child, field="split child")
                    child_record = _obligation_mapping(child, assigned_id=f"O{_id_number(next_id) + offset}")
                    if not child_record.get("clause"):
                        child_record["clause"] = str(obligations[parent_id].get("clause", ""))
                    for field_name in ("source", "why", "kind"):
                        if field_name not in child_record and field_name in obligations[parent_id]:
                            child_record[field_name] = copy.deepcopy(obligations[parent_id][field_name])
                    _validate_source_record(child_record, self._spec_text)
                    child_records.append(child_record)
                self._append_event("split", id=parent_id, children=child_records)
                linked: list[str] = []
                notes: list[str] = []
                for child_record in child_records:
                    item_links, item_notes = self._auto_link(child_record)
                    linked.extend(item_links)
                    notes.extend(item_notes)
                return {"ok": True, "id": parent_id,
                        "children": [item["id"] for item in child_records],
                        "links": linked, "notes": notes}

            if kind == "depend":
                obligation_id = _text(op.get("id"), field="id", maximum=32, required=True)
                if obligation_id not in obligations:
                    raise ValueError(f"unknown obligation: {obligation_id}")
                if "on" not in op:
                    raise ValueError("depend requires on, using an empty list to clear dependencies")
                dependencies = _string_tuple(op.get("on"), field="on", maximum_items=MAX_DEPENDENCIES)
                if any(not _ID_RE.fullmatch(dependency_id) for dependency_id in dependencies):
                    raise ValueError("dependency ids must use the O1, O2, ... form")
                next_id = self._next_id(projection)
                if any(dependency_id not in obligations and dependency_id != next_id
                       for dependency_id in dependencies):
                    raise ValueError("dependencies must name an existing obligation or the next id to be added")
                event_value: str | list[str] = (
                    dependencies[0] if len(dependencies) == 1 else list(dependencies)
                )
                self._append_event("depend", id=obligation_id, on=event_value)
                warnings = self.cycles()
                return {"ok": True, "id": obligation_id, "depends_on": list(dependencies),
                        "warnings": warnings,
                        "message": ("dependencies cleared" if not dependencies
                                    else "dependency set recorded")}

            if kind == "note":
                note_id = op.get("id")
                if note_id is not None:
                    note_id = _text(note_id, field="id", maximum=32, required=True)
                    if note_id not in obligations:
                        raise ValueError(f"unknown obligation: {note_id}")
                text = _text(op.get("text"), field="text", maximum=MAX_NOTE_CHARS, required=True)
                self._append_event("note", **({"id": note_id} if note_id is not None else {}), text=text)
                return {"ok": True, "id": note_id, "message": text}

            if kind == "dispute":
                obligation_id = _text(op.get("id"), field="id", maximum=32, required=True)
                if obligation_id not in obligations:
                    raise ValueError(f"unknown obligation: {obligation_id}")
                if obligation_id in disputed:
                    raise ValueError(f"{obligation_id} is already disputed")
                reason = _text(op.get("reason"), field="reason", maximum=MAX_NOTE_CHARS, required=True)
                evidence_value = op.get("evidence")
                if isinstance(evidence_value, str):
                    evidence: object = _text(evidence_value, field="evidence", maximum=MAX_NOTE_CHARS, required=True)
                else:
                    evidence_items = _string_tuple(evidence_value, field="evidence", maximum_items=MAX_DEPENDENCIES)
                    if not evidence_items:
                        raise ValueError("evidence must be nonempty text or a list of text")
                    evidence = list(evidence_items)
                self._append_event("dispute", id=obligation_id, reason=reason, evidence=evidence)
                return {"ok": True, "id": obligation_id, "status": "DISPUTED"}

            if kind == "link":
                obligation_id = _text(op.get("id"), field="id", maximum=32, required=True)
                if obligation_id not in obligations:
                    raise ValueError(f"unknown obligation: {obligation_id}")
                path = _text(op.get("path"), field="path", maximum=512, required=True)
                why = _text(op.get("why", ""), field="why", maximum=1000)
                outcome = self._link_path(obligation_id, path, why)
                return {"ok": True, "id": obligation_id, **outcome}

            if kind == "supersede":
                parent_id = _text(op.get("id"), field="id", maximum=32, required=True)
                parent = obligations.get(parent_id)
                if not isinstance(parent, Mapping):
                    raise ValueError(f"unknown obligation: {parent_id}")
                if parent_id in projection["superseded"]:
                    raise ValueError(f"{parent_id} has already been superseded")
                if parent_id in children:
                    raise ValueError(f"{parent_id} has already been split")
                quote = _text(op.get("quote"), field="quote", maximum=MAX_NOTE_CHARS, required=True)
                if not self._spec_text:
                    raise ValueError("supersede requires the stored spec text")
                try:
                    from kernel_spec_obligations import source_for_quote
                except ImportError as error:
                    raise ValueError("source validation is unavailable") from error
                source = source_for_quote(
                    self._spec_text, quote, fallback_clause=str(parent.get("clause", "")))
                if source is None:
                    raise ValueError("supersede quote must be an exact substring of the stored spec")
                new_id = self._next_id(projection)
                raw_new: dict[str, object] = {
                    "id": new_id,
                    "clause": source["clause"],
                    "obligation": op.get("obligation"),
                    "check": op.get("check", parent.get("check", "")),
                    "depends_on": parent.get("depends_on", ()),
                    "files": parent.get("files", ()),
                    "source": source,
                    "why": parent.get("why", ""),
                    "kind": parent.get("kind", "behavior"),
                }
                new_record = _obligation_mapping(raw_new)
                _validate_source_record(new_record, self._spec_text)
                reason = _text(op.get("reason"), field="reason", maximum=MAX_NOTE_CHARS,
                               required=True)
                self._append_event("supersede", id=parent_id, new_obligation=new_record,
                                   reason=reason, quote=quote)
                linked, notes = self._auto_link(new_record)
                return {"ok": True, "id": parent_id, "superseded_by": new_id,
                        "quote": quote, "links": linked, "notes": notes}

            if kind == "discharge":
                obligation_id = _text(op.get("id"), field="id", maximum=32, required=True)
                if obligation_id not in obligations:
                    raise ValueError(f"unknown obligation: {obligation_id}")
                test = _text(op.get("test"), field="test", maximum=1000, required=True)
                green = op.get("green")
                if type(green) is not bool:
                    raise ValueError("green must be a boolean")
                self._append_event("discharge", id=obligation_id, test=test, green=green)
                return {"ok": True, "id": obligation_id, "test": test, "green": green}

            if kind == "regress":
                obligation_id = _text(op.get("id"), field="id", maximum=32, required=True)
                if obligation_id not in obligations:
                    raise ValueError(f"unknown obligation: {obligation_id}")
                test = _text(op.get("test"), field="test", maximum=1000, required=True)
                edit = _text(op.get("edit"), field="edit", maximum=1000, required=True)
                self._append_event("regress", id=obligation_id, test=test, edit=edit)
                return {"ok": True, "id": obligation_id, "test": test, "edit": edit}

            if kind in {"edit", "delete"}:
                raise ValueError("obligations are append-only; use split to refine wording")
            raise ValueError(f"unsupported obligation operation: {kind}")
        except (TypeError, ValueError) as error:
            from kernel_reason_log import emit_refusal

            emit_refusal("obligations", what=f"refused {kind} operation",
                         why=str(error), journal=False)
            return {"ok": False, "error": str(error)}

    def _resolved(self, obligation_id: str, projection: Mapping[str, object],
                  visiting: frozenset[str] = frozenset()) -> bool:
        obligations = projection["obligations"]
        children = projection["children"]
        disputed = projection["disputed"]
        superseded = projection["superseded"]
        results = projection["test_results"]
        assert isinstance(obligations, Mapping) and isinstance(children, Mapping)
        assert isinstance(disputed, Mapping) and isinstance(superseded, Mapping)
        assert isinstance(results, Mapping)
        if obligation_id not in obligations:
            return False
        if obligation_id in disputed:
            return True
        if obligation_id in superseded:
            return True
        if obligation_id in visiting:
            return False
        descendants = children.get(obligation_id, ())
        if descendants:
            return all(self._resolved(str(child), projection, visiting | {obligation_id})
                       for child in descendants)
        status = results.get(obligation_id, {})
        if not isinstance(status, Mapping) or not status:
            return False
        return all(bool(result[0]) for result in status.values())

    def closed(self, obligation_id: str) -> bool:
        """Return whether an obligation is terminal for the completion gate."""
        return self._resolved(str(obligation_id), self._projection())

    def _creation_order(self, projection: Mapping[str, object]) -> list[str]:
        order = projection["order"]
        assert isinstance(order, list)
        return list(order)

    def open_items(self) -> list[dict[str, object]]:
        """Return unresolved items in creation order, with READY items first."""
        projection = self._projection()
        obligations = projection["obligations"]
        children = projection["children"]
        regressions = projection["regressions"]
        notes = projection["notes"]
        assert isinstance(obligations, Mapping) and isinstance(children, Mapping)
        assert isinstance(regressions, Mapping) and isinstance(notes, Mapping)
        ready: list[dict[str, object]] = []
        blocked: list[dict[str, object]] = []
        for obligation_id in self._creation_order(projection):
            if self._resolved(obligation_id, projection):
                continue
            record = obligations[obligation_id]
            dependencies = record.get("depends_on", ())
            assert isinstance(dependencies, list)
            blocking = [str(dependency) for dependency in dependencies
                        if not self._resolved(str(dependency), projection)]
            nested = children.get(obligation_id, ())
            if nested:
                blocking.extend(str(child) for child in nested if not self._resolved(str(child), projection))
            row = {
                "id": obligation_id,
                "clause": str(record.get("clause", "")),
                "obligation": str(record["obligation"]),
                "check": str(record.get("check", "")),
                "depends_on": list(dependencies),
                "files": list(record.get("files", ())),
                **({"source": copy.deepcopy(record["source"])} if "source" in record else {}),
                **({"why": str(record["why"])} if "why" in record else {}),
                **({"kind": str(record["kind"])} if "kind" in record else {}),
                "status": "BLOCKED" if blocking else "READY",
                "blocking_ids": list(dict.fromkeys(blocking)),
                "notes": [str(event.get("text", "")) for event in notes.get(obligation_id, ())
                          if isinstance(event, Mapping) and event.get("text")],
                "regressions": [
                    {"test": str(test), "edit": str(event.get("edit", "")),
                     "sequence": event.get("seq")}
                    for test, event in regressions.get(obligation_id, {}).items()
                ],
            }
            (blocked if blocking else ready).append(row)
        return ready + blocked

    def cycles(self) -> list[str]:
        """Report each depends_on strongly-connected component as a repair hint."""
        projection = self._projection()
        obligations = projection["obligations"]
        assert isinstance(obligations, Mapping)
        graph: dict[str, list[str]] = {}
        for obligation_id, record in obligations.items():
            dependencies = record.get("depends_on", ())
            assert isinstance(dependencies, list)
            graph[str(obligation_id)] = [str(dep) for dep in dependencies if str(dep) in obligations]

        index = 0
        stack: list[str] = []
        on_stack: set[str] = set()
        indices: dict[str, int] = {}
        lowlinks: dict[str, int] = {}
        components: list[list[str]] = []

        def visit(node: str) -> None:
            nonlocal index
            indices[node] = index
            lowlinks[node] = index
            index += 1
            stack.append(node)
            on_stack.add(node)
            for dependency in graph[node]:
                if dependency not in indices:
                    visit(dependency)
                    lowlinks[node] = min(lowlinks[node], lowlinks[dependency])
                elif dependency in on_stack:
                    lowlinks[node] = min(lowlinks[node], indices[dependency])
            if lowlinks[node] == indices[node]:
                component: list[str] = []
                while stack:
                    member = stack.pop()
                    on_stack.remove(member)
                    component.append(member)
                    if member == node:
                        break
                if len(component) > 1 or node in graph[node]:
                    components.append(component)

        for obligation_id in graph:
            if obligation_id not in indices:
                visit(obligation_id)
        components.sort(key=lambda component: min(_id_number(value) for value in component))
        return [" <-> ".join(sorted(component, key=_id_number)) + " cycle; pick one with depend"
                for component in components]

    def links_for_open(self) -> tuple[str, ...]:
        """Return linked paths ordered READY first, then by most recent link."""
        projection = self._projection()
        open_items = self.open_items()
        ready_ids = {str(item["id"]) for item in open_items if item["status"] == "READY"}
        open_ids = {str(item["id"]) for item in open_items}
        ranked: dict[str, tuple[int, int]] = {}
        links = projection["links"]
        assert isinstance(links, list)
        for event in links:
            obligation_id = str(event["id"])
            if obligation_id not in open_ids:
                continue
            path = str(event["path"])
            rank = (0 if obligation_id in ready_ids else 1, -int(event["seq"]))
            if path not in ranked or rank < ranked[path]:
                ranked[path] = rank
        return tuple(sorted(ranked, key=lambda path: (*ranked[path], path)))

    def progress_marker(self) -> str:
        """Stable marker changed by new plan, dispute, closure, or green evidence."""
        progress: list[str] = []
        test_status: dict[tuple[str, str], bool] = {}
        for event in self._events:
            op = event["op"]
            if op in {"add", "split", "dispute", "supersede"}:
                progress.append(str(event["sha256"]))
            elif op == "discharge" and event.get("green") is True:
                key = (str(event["id"]), str(event["test"]))
                if test_status.get(key) is not True:
                    progress.append(str(event["sha256"]))
                    test_status[key] = True
            elif op == "regress":
                test_status[(str(event["id"]), str(event["test"]))] = False
        return _digest(progress)

    def final_report(self, witness_result: Mapping[str, object] | None = None) -> dict[str, object]:
        """Summarize obligations and, when supplied, copy in blind-witness triage rows."""
        projection = self._projection()
        obligations = projection["obligations"]
        disputed = projection["disputed"]
        superseded = projection["superseded"]
        assert isinstance(obligations, Mapping) and isinstance(disputed, Mapping)
        assert isinstance(superseded, Mapping)
        unmet = self.open_items()
        disputed_rows: list[dict[str, object]] = []
        for obligation_id, records in disputed.items():
            source = obligations[obligation_id]
            assert isinstance(records, list)
            disputed_rows.append({
                "id": obligation_id,
                "clause": source.get("clause", ""),
                "obligation": source["obligation"],
                "disputes": [{"reason": event.get("reason", ""),
                              "evidence": copy.deepcopy(event.get("evidence"))} for event in records],
            })
        superseded_rows: list[dict[str, object]] = []
        for obligation_id, record in superseded.items():
            source = obligations[obligation_id]
            assert isinstance(record, Mapping)
            superseded_rows.append({
                "id": obligation_id,
                "clause": source.get("clause", ""),
                "obligation": source["obligation"],
                "superseded_by": record.get("new_id", ""),
                "reason": record.get("reason", ""),
                "quote": record.get("quote", ""),
            })
        latest_red: dict[tuple[str, str], dict[str, object]] = {}
        strong: list[dict[str, object]] = []
        for event in self._events:
            if event["op"] == "regress":
                latest_red[(str(event["id"]), str(event["test"]))] = event
            elif event["op"] == "discharge" and event.get("green") is True:
                key = (str(event["id"]), str(event["test"]))
                red = latest_red.get(key)
                if red is not None:
                    strong.append({
                        "id": key[0], "test": key[1], "edit": str(red.get("edit", "")),
                        "regressed_at": red["seq"], "green_at": event["seq"],
                    })
                    latest_red.pop(key, None)
        report: dict[str, object] = {
            "UNMET": unmet,
            "DISPUTED": disputed_rows,
            "SUPERSEDED": superseded_rows,
            "STRONG_EVIDENCE": strong,
        }
        triage_report = (
            witness_result.get("final_report")
            if isinstance(witness_result, Mapping) else None
        )
        if isinstance(triage_report, Mapping):
            witnesses = triage_report.get("witnesses")
            if isinstance(witnesses, Mapping):
                report["witnesses"] = copy.deepcopy(dict(witnesses))
        return report

    def current_clause(self) -> str:
        """Keep an active clause when work touched it, otherwise start at the first ready item."""
        projection = self._projection()
        obligations = projection["obligations"]
        assert isinstance(obligations, Mapping)
        ready = [str(item.get("clause", "")) for item in self.open_items()
                 if item.get("status") == "READY"]
        ready_clauses = set(ready)
        for event in reversed(self._events):
            source = event.get("source")
            if event["op"] == "note" and source == "link-validation":
                continue
            # Older checkpoints stored the host's automatic link reason without its origin.
            if event["op"] == "link" and (source == "file-hint" or
                    (source is None and event.get("why") == "named in the obligation")):
                continue
            ident = event.get("id")
            record = obligations.get(str(ident)) if ident is not None else None
            if isinstance(record, Mapping):
                clause = str(record.get("clause", ""))
                if clause and clause in ready_clauses:
                    return clause
        return ready[0] if ready else ""

    def ids_for_clause(self, clause: str) -> tuple[str, ...]:
        """Return active obligation IDs tied to a source clause, oldest first."""
        projection = self._projection()
        obligations = projection["obligations"]
        assert isinstance(obligations, Mapping)
        return tuple(ident for ident in self._creation_order(projection)
                     if isinstance(obligations.get(ident), Mapping)
                     and (ident == str(clause)
                          or str(obligations[ident].get("clause", "")) == str(clause)))

    def satisfied_ids_for_clause(self, clause: str) -> tuple[str, ...]:
        """Return terminal non-disputed/non-superseded IDs for clause witness discharge."""
        projection = self._projection()
        obligations = projection["obligations"]
        disputed = projection["disputed"]
        superseded = projection["superseded"]
        children = projection["children"]
        results = projection["test_results"]
        assert isinstance(obligations, Mapping) and isinstance(children, Mapping)
        assert isinstance(disputed, Mapping) and isinstance(superseded, Mapping)
        assert isinstance(results, Mapping)
        return tuple(ident for ident in self._creation_order(projection)
                     if isinstance(obligations.get(ident), Mapping)
                     and (ident == str(clause)
                          or str(obligations[ident].get("clause", "")) == str(clause))
                     and ident not in disputed and ident not in superseded
                     and not children.get(ident)
                     and isinstance(results.get(ident), Mapping)
                     and bool(results[ident])
                      and all(bool(result[0]) for result in results[ident].values()))


def handle_obligations_tool(ledger: Ledger, arguments: Mapping[str, object]) -> dict[str, object]:
    """Dispatch the single model-visible schema to its run-scoped ledger."""
    if not isinstance(ledger, Ledger):
        return {"ok": False, "error": "obligation ledger is unavailable"}
    if not isinstance(arguments, Mapping):
        return {"ok": False, "error": "obligations arguments must be an object"}
    return ledger.apply(dict(arguments) if arguments else {"op": "list"})


def make_obligations_handler(ledger: Ledger) -> Callable[[Mapping[str, object]], dict[str, object]]:
    """Bind the schema handler to a run-scoped ledger without adding another tool."""
    return lambda arguments: handle_obligations_tool(ledger, arguments)


OBLIGATIONS_TOOL_HANDLER = handle_obligations_tool
