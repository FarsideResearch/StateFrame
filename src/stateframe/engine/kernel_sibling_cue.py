"""Default-off sibling convention evidence after repeated no-edit rounds."""
from __future__ import annotations

import ast
import json
import re
import tokenize
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from kernel_edit_tool_names import EDIT_TOOL_NAMES
from kernel_gate_switches import SIBLING_CUE_ENV as MODE_ENV
from kernel_gate_switches import sibling_cue_enabled as enabled
from kernel_gate_switches import sibling_cue_mode as mode

MAX_METHOD_LINES = 60
_MAX_SOURCE_BYTES = 4 * 1024 * 1024
_FRAME_RE = re.compile(r'File "(?P<path>[^"]+)", line (?P<line>\d+), in (?P<function>[^\r\n]+)')
_PYTEST_FRAME_RE = re.compile(
    r"(?m)^(?:E\s+)?(?P<path>.+?\.py):(?P<line>\d+):\s+in\s+(?P<function>[^\r\n]+)$"
)
_PYTEST_ERROR_LOCATION_RE = re.compile(
    r"(?m)^(?:E\s+)?(?P<path>.+?\.py):(?P<line>\d+):\s+"
    r"(?P<error>[A-Za-z_][A-Za-z0-9_.]*)\b(?::[^\r\n]*)?$"
)
_READ_PAGE_RE = re.compile(
    r"(?m)^\[read page\]\s+path=(?P<path>.+?)\s+revision=\S+"
)
_READ_PAGE_RANGE_RE = re.compile(
    r"\beffective=lines:(?P<start>\d+)-(?P<end>\d+)@"
)
_READ_PAGE_LINES_RE = re.compile(r"\blines=(?P<start>\d+)-(?P<end>\d+)/\d+")
_SOURCE_PAGE_RE = re.compile(
    r"(?m)^\[(?:Current|Working) source: (?P<path>[^\]\r\n]+)\]"
)
_SOURCE_WINDOW_RANGE_RE = re.compile(
    r"(?m)^--- source lines (?P<start>\d+)-(?P<end>\d+) ---\s*$"
)
_MISSING_ATTRIBUTE_RE = re.compile(
    r"AttributeError:\s*(?:'(?P<object_class>[^']+)' object|type object '(?P<type_class>[^']+)')"
    r" has no attribute ['\"](?P<method>[^'\"]+)['\"]",
    re.IGNORECASE,
)
_MISSING_METHOD_RE = re.compile(
    r"\b(?P<class>[A-Za-z_][A-Za-z0-9_]*)\.(?P<method>[A-Za-z_][A-Za-z0-9_]*)"
    r"\s+(?:is|was)\s+missing\b",
    re.IGNORECASE,
)
_EDIT_KINDS = EDIT_TOOL_NAMES | {"shell_effect", "mutate"}


@dataclass(frozen=True)
class OwnerClass:
    """The class implicated by the newest visible failure."""

    name: str
    path: str
    target_method: str | None = None


@dataclass(frozen=True)
class SiblingMethod:
    """One public method copied verbatim from the current source file."""

    name: str
    line: int
    source: str


def _message_text(message: Mapping[str, object]) -> str:
    value = message.get("content")
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return "\n".join(
            str(part.get("text", "")) if isinstance(part, Mapping) else str(part)
            for part in value
        )
    return ""


def _arguments(value: object) -> Mapping[str, object]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            return {}
        return decoded if isinstance(decoded, Mapping) else {}
    return {}


def _tool_name(call: Mapping[str, object]) -> str:
    function = call.get("function")
    if isinstance(function, Mapping):
        return str(function.get("name", "")).strip().lower()
    return str(call.get("name", "")).strip().lower()


def _tool_arguments(call: Mapping[str, object]) -> Mapping[str, object]:
    function = call.get("function")
    value = function.get("arguments") if isinstance(function, Mapping) else call.get("arguments")
    return _arguments(value)


def _root_path(root: object) -> Path | None:
    if not isinstance(root, (str, Path)) or not str(root).strip():
        return None
    try:
        return Path(root).resolve()
    except (OSError, RuntimeError, TypeError, ValueError):
        return None


def _product_relative_path(root: Path, raw: object) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    value = raw.strip().strip("\"'").replace("\\", "/")
    try:
        raw_path = Path(value)
        candidate = raw_path if raw_path.is_absolute() else root / raw_path
        resolved = candidate.resolve()
        relative = resolved.relative_to(root).as_posix()
    except (OSError, RuntimeError, TypeError, ValueError):
        return None
    parts = tuple(part.lower() for part in Path(relative).parts)
    filename = parts[-1] if parts else ""
    if (not relative or any(part in {"test", "tests", "site-packages", "dist-packages",
                                    "__pycache__", "stdlib"}
                            for part in parts)
            or filename.startswith("test_") or filename.endswith("_test.py")
            or filename == "conftest.py"
            or any(part == "lib" and index + 1 < len(parts)
                   and re.fullmatch(r"python\d+(?:\.\d+)*", parts[index + 1])
                   for index, part in enumerate(parts))):
        return None
    return relative


def _source(root: Path, relative: str) -> str | None:
    try:
        path = (root / relative).resolve()
        path.relative_to(root)
        if not path.is_file() or path.stat().st_size > _MAX_SOURCE_BYTES:
            return None
        with tokenize.open(path) as source:
            return source.read()
    except (OSError, RuntimeError, TypeError, UnicodeError, ValueError, LookupError, SyntaxError):
        return None


def _class_nodes(source: str, name: str) -> list[ast.ClassDef]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []
    return [node for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and node.name == name]


def _class_at_line(source: str, line: int) -> ast.ClassDef | None:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return None
    candidates = [node for node in ast.walk(tree)
                  if isinstance(node, ast.ClassDef)
                  and node.lineno <= line <= (node.end_lineno or node.lineno)]
    return min(candidates, key=lambda node: (node.end_lineno or node.lineno) - node.lineno) \
        if candidates else None


def _method_at_line(node: ast.ClassDef, line: int) -> str | None:
    candidates = [item for item in node.body
                  if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and item.lineno <= line <= (item.end_lineno or item.lineno)]
    if not candidates:
        return None
    return min(candidates, key=lambda item: (item.end_lineno or item.lineno) - item.lineno).name


def _read_pages(messages: Sequence[Mapping[str, object]], root: Path) -> tuple[str, ...]:
    calls: dict[str, tuple[str, Mapping[str, object]]] = {}
    pages: list[str] = []
    for message in messages:
        if message.get("role") == "assistant":
            raw_calls = message.get("tool_calls")
            for call in raw_calls if isinstance(raw_calls, list) else ():
                if not isinstance(call, Mapping):
                    continue
                call_id = str(call.get("id", ""))
                if call_id:
                    calls[call_id] = (_tool_name(call), _tool_arguments(call))
        elif message.get("role") == "tool":
            call = calls.pop(str(message.get("tool_call_id", "")), None)
            if call is None:
                continue
            name, arguments = call
            if name not in {"read", "read_file", "read_page", "source_read", "cat"}:
                continue
            content = _message_text(message)
            first_line = content.splitlines()[0] if content.splitlines() else ""
            if not content or re.match(r"(?i)^(?:REFUSED|ERROR|NOT FOUND)(?:\b|:)", first_line):
                continue
            match = _READ_PAGE_RE.search(content) or _SOURCE_PAGE_RE.search(content)
            raw_path = match.group("path") if match else next(
                (arguments.get(key) for key in ("path", "file", "target_path")
                 if isinstance(arguments.get(key), str)), None)
            relative = _product_relative_path(root, raw_path)
            if relative:
                pages.append(relative)
    # Some prepared requests carry a host source page without its original tool call.
    for message in messages:
        content = _message_text(message)
        for pattern in (_READ_PAGE_RE, _SOURCE_PAGE_RE):
            for match in pattern.finditer(content):
                relative = _product_relative_path(root, match.group("path"))
                if relative:
                    pages.append(relative)
    return tuple(dict.fromkeys(pages))


def _missing_method(text: str) -> tuple[str, str] | None:
    matches = list(_MISSING_ATTRIBUTE_RE.finditer(text))
    if matches:
        match = matches[-1]
        class_name = match.group("object_class") or match.group("type_class")
        method = match.group("method")
        if class_name and method:
            return class_name, method
    matches = list(_MISSING_METHOD_RE.finditer(text))
    if matches:
        match = matches[-1]
        return match.group("class"), match.group("method")
    return None


def _traceback_owner(text: str, root: Path) -> OwnerClass | None:
    starts = [match.start() for match in re.finditer(
        r"(?m)^Traceback \(most recent call last\):", text)]
    stack = text[starts[-1]:] if starts else text
    frames = [
        (frame.start(), frame.group("path"), frame.group("line"), frame.group("function"))
        for pattern in (_FRAME_RE, _PYTEST_FRAME_RE)
        for frame in pattern.finditer(stack)
    ]
    frames.extend(
        (frame.start(), frame.group("path"), frame.group("line"), None)
        for frame in _PYTEST_ERROR_LOCATION_RE.finditer(stack)
    )
    for _offset, raw_path, raw_line, function in sorted(frames, reverse=True):
        relative = _product_relative_path(root, raw_path)
        if not relative:
            continue
        source = _source(root, relative)
        if source is None:
            continue
        line = int(raw_line)
        class_node = _class_at_line(source, line)
        if class_node is None:
            continue
        return OwnerClass(class_node.name, relative,
                          _method_at_line(class_node, line) or function)
    return None


def _missing_owner_candidates(
        messages: Sequence[Mapping[str, object]], root: Path, class_name: str,
) -> tuple[list[str], bool]:
    """Find read, visible definitions for a missing-method class and flag ambiguity."""
    candidates: list[str] = []
    ambiguous = False
    for relative in _read_pages(messages, root):
        source = _source(root, relative)
        if source is None:
            continue
        classes = _class_nodes(source, class_name)
        if not classes:
            continue
        visible = [
            node for node in classes
            if any(
                _read_page_path(message, root) == relative
                and _class_source_visible(_message_text(message), source, node)
                for message in messages
            )
        ]
        if len(classes) != 1:
            ambiguous = ambiguous or bool(visible)
        elif visible:
            candidates.append(relative)
    candidates = list(dict.fromkeys(candidates))
    return candidates, ambiguous or len(candidates) > 1


def _has_failure_location(text: str) -> bool:
    return (
        "Traceback (most recent call last):" in text
        or _missing_method(text) is not None
        or _PYTEST_FRAME_RE.search(text) is not None
        or _PYTEST_ERROR_LOCATION_RE.search(text) is not None
    )


def _has_visible_failure(messages: Sequence[Mapping[str, object]]) -> bool:
    return any(_has_failure_location(_message_text(message)) for message in messages)


def _latest_missing_method(messages: Sequence[Mapping[str, object]]) -> tuple[str, str] | None:
    """Read the missing-method identity only from the newest visible failure."""
    for message in reversed(messages):
        text = _message_text(message)
        if _has_failure_location(text):
            return _missing_method(text)
    return None


def _class_source_visible(content: str, source: str, node: ast.ClassDef) -> bool:
    """Check whether a delivered source page overlaps the owner's current class body."""
    class_start = node.lineno
    class_end = node.end_lineno or node.lineno
    source_lines = source.splitlines()
    delivered_lines = set(content.splitlines())

    def shows_class_source(first: int, end: int) -> bool:
        return any(
            source_lines[number - 1].strip()
            and source_lines[number - 1] in delivered_lines
            for number in range(max(first, class_start), min(end, class_end + 1))
            if 1 <= number <= len(source_lines)
        )

    read_header = next((line for line in content.splitlines()
                        if line.startswith("[read page]")), "")
    match = _READ_PAGE_RANGE_RE.search(read_header)
    if match is not None:
        # Read-page line ranges use an exclusive end, matching Python source spans.
        first, end = int(match.group("start")), int(match.group("end"))
        return first <= class_end and class_start < end and shows_class_source(first, end)
    match = _READ_PAGE_LINES_RE.search(read_header)
    if match is not None:
        first, end = int(match.group("start")), int(match.group("end"))
        return first <= class_end and class_start < end and shows_class_source(first, end)

    ranges = list(_SOURCE_WINDOW_RANGE_RE.finditer(content))
    if ranges:
        return any(
            int(match.group("start")) <= class_end
            and class_start <= int(match.group("end"))
            and shows_class_source(
                int(match.group("start")), int(match.group("end")) + 1,
            )
            for match in ranges
        )

    declaration = source_lines[node.lineno - 1] if node.lineno <= len(source_lines) else ""
    # Plain current/working source panels have no range metadata. Credit them only
    # when the class declaration itself, or the full current file, is present.
    return bool(declaration and declaration in content.splitlines()) or source in content


def resolve_owner(messages: Sequence[Mapping[str, object]], root: object) -> OwnerClass | None:
    """Resolve the owner from the newest visible failure; ambiguity suppresses cues."""
    project_root = _root_path(root)
    if project_root is None:
        return None
    for message in reversed(messages):
        text = _message_text(message)
        if not _has_failure_location(text):
            continue
        owner = _traceback_owner(text, project_root)
        if owner is not None:
            return owner
        missing = _missing_method(text)
        if missing is None:
            return None
        class_name, method = missing
        candidates, ambiguous = _missing_owner_candidates(
            messages, project_root, class_name,
        )
        if ambiguous or len(candidates) != 1:
            return None
        return OwnerClass(class_name, candidates[0], method)
    return None


def _read_page_path(message: Mapping[str, object], root: Path) -> str | None:
    content = _message_text(message)
    match = _READ_PAGE_RE.search(content) or _SOURCE_PAGE_RE.search(content)
    return _product_relative_path(root, match.group("path")) if match else None


def _class_source_was_read(
        messages: Sequence[Mapping[str, object]], root: Path, owner: OwnerClass,
) -> bool:
    source = _source(root, owner.path)
    if source is None:
        return False
    classes = _class_nodes(source, owner.name)
    if len(classes) != 1:
        return False
    return any(
        _read_page_path(message, root) == owner.path
        and _class_source_visible(_message_text(message), source, classes[0])
        for message in messages
    )


def _owner_record(owner: OwnerClass) -> dict[str, object]:
    return {"name": owner.name, "path": owner.path, "target_method": owner.target_method}


def _owner_from_record(value: object) -> OwnerClass | None:
    if not isinstance(value, Mapping):
        return None
    name, path, method = value.get("name"), value.get("path"), value.get("target_method")
    if not isinstance(name, str) or not name or not isinstance(path, str) or not path:
        return None
    return OwnerClass(name, path, method if isinstance(method, str) else None)


def _pending_missing_owner(value: object) -> tuple[str, str] | None:
    """Read an unresolved class/method hint retained across a fitted request."""
    if not isinstance(value, Mapping) or value.get("path") is not None:
        return None
    name, method = value.get("name"), value.get("target_method")
    if isinstance(name, str) and name and isinstance(method, str) and method:
        return name, method
    return None


def select_sibling(source: str, class_name: str, target_method: str | None = None) -> SiblingMethod | None:
    """Pick the first public, bounded method beside the failed method."""
    classes = _class_nodes(source, class_name)
    if len(classes) != 1:
        return None
    class_node = classes[0]
    lines = source.splitlines(keepends=True)
    methods = sorted(
        (item for item in class_node.body
         if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))),
        key=lambda item: item.lineno,
    )
    for method in methods:
        if method.name.startswith("_") or method.name == target_method:
            continue
        start = min((decorator.lineno for decorator in method.decorator_list),
                    default=method.lineno)
        end = method.end_lineno or method.lineno
        if end - start + 1 > MAX_METHOD_LINES:
            continue
        excerpt = "".join(lines[start - 1:end])
        if excerpt:
            return SiblingMethod(method.name, start, excerpt)
    return None


def _product_edit_count(runtime: object) -> int | None:
    owner = getattr(runtime, "owner", None)
    for candidate in (owner, runtime):
        value = getattr(candidate, "product_edits", None)
        if type(value) is int and value >= 0:
            return value
    receipts = getattr(owner, "_receipts", None)
    if isinstance(receipts, Sequence) and not isinstance(receipts, (str, bytes, bytearray)):
        count = 0
        for receipt in receipts:
            if not isinstance(receipt, Mapping):
                continue
            kind = str(receipt.get("kind", receipt.get("tool", ""))).lower()
            result = str(receipt.get("result_class", receipt.get("status", ""))).upper()
            scope = str(receipt.get("scope", "product")).lower()
            target = receipt.get("target_path", receipt.get("target", receipt.get("path", "")))
            if (kind in _EDIT_KINDS and result == "APPLIED" and scope == "product"
                    and not _looks_like_test_path(target)):
                count += 1
        return count
    return None


def _looks_like_test_path(value: object) -> bool:
    if not isinstance(value, str):
        return False
    parts = tuple(part.lower() for part in value.replace("\\", "/").lstrip("./").split("/"))
    filename = parts[-1] if parts else ""
    return (bool(parts) and parts[0] in {"test", "tests"}) or any(
        part in {"test", "tests"} for part in parts
    ) or filename.startswith("test_") or filename.endswith("_test.py") or filename == "conftest.py"


def _state(runtime: object) -> dict[str, object] | None:
    state = getattr(runtime, "_sibling_cue_state", None)
    if not isinstance(state, dict):
        state = {"classes": {}, "pending_owner": None}
        try:
            setattr(runtime, "_sibling_cue_state", state)
        except (AttributeError, TypeError):
            return None
    classes = state.get("classes")
    if not isinstance(classes, dict):
        classes = {}
        state["classes"] = classes
    return state


def _insert_index(
        runtime: object, messages: Sequence[Mapping[str, object]], *,
        before_exchange: bool = False,
) -> int:
    if before_exchange:
        # FrameFit5's product validator requires the newest complete tool
        # exchange to be immediately before the volatile tail. A host cue is a
        # current user fact, so put it before that exchange.
        return next(
            (index for index, message in enumerate(messages)
             if message.get("role") in {"assistant", "tool"}),
            max(0, len(messages) - 1),
        )
    continuation = getattr(runtime, "frame_continuation", None)
    continuation = continuation if isinstance(continuation, Mapping) else {}
    tail = (int(continuation.get("state_placement") == "end")
            + int(continuation.get("think_prefill") == "on"))
    return max(0, len(messages) - tail)


def append_cue(
    runtime: object,
    messages: Sequence[Mapping[str, object]],
    tools: object,
    *,
    token_counter,
    ceiling: object,
    enabled_value: bool | None = None,
    before_exchange: bool = False,
) -> tuple[Sequence[Mapping[str, object]], bool]:
    """Append one fitted convention message after two no-edit rounds."""
    active = enabled(runtime) if enabled_value is None else bool(enabled_value)
    if not active:
        return messages, False
    owner = getattr(runtime, "owner", None)
    root = getattr(owner, "root", None)
    step = getattr(owner, "current_step", None)
    if type(step) is not int or step < 0:
        return messages, False
    project_root = _root_path(root)
    if project_root is None:
        return messages, False
    resolved = resolve_owner(messages, project_root)
    state = _state(runtime)
    if state is None:
        return messages, False
    classes = state["classes"]
    edit_count = _product_edit_count(runtime)
    visible_failure = _has_visible_failure(messages)
    if visible_failure:
        if resolved is None:
            hint = _latest_missing_method(messages)
            ambiguous = False
            if hint is not None:
                candidates, ambiguous = _missing_owner_candidates(
                    messages, project_root, hint[0],
                )
                if not candidates and not ambiguous:
                    state["pending_owner"] = {
                        "name": hint[0], "path": None, "target_method": hint[1],
                    }
                else:
                    state["pending_owner"] = None
            else:
                state["pending_owner"] = None
            for record in classes.values():
                if isinstance(record, dict):
                    record["no_edit_rounds"] = 0
                    record["last_step"] = step
                    record["product_edits"] = edit_count
            return messages, False
        state["pending_owner"] = _owner_record(resolved)
    else:
        resolved = _owner_from_record(state.get("pending_owner"))
        if resolved is None:
            hint = _pending_missing_owner(state.get("pending_owner"))
            if hint is not None:
                candidates, ambiguous = _missing_owner_candidates(
                    messages, project_root, hint[0],
                )
                if not ambiguous and len(candidates) == 1:
                    resolved = OwnerClass(hint[0], candidates[0], hint[1])
                    state["pending_owner"] = _owner_record(resolved)
                elif ambiguous:
                    state["pending_owner"] = None

    if resolved is None:
        for record in classes.values():
            if isinstance(record, dict):
                record["no_edit_rounds"] = 0
                record["last_step"] = step
                record["product_edits"] = edit_count
        return messages, False

    class_key = f"{resolved.path}::{resolved.name}"
    record = classes.get(class_key)
    if not isinstance(record, dict):
        record = {"last_step": step, "no_edit_rounds": 0,
                  "product_edits": edit_count, "fired": False, "engaged": False}
        classes[class_key] = record
    if record.get("fired") is True:
        return messages, False

    source_read = _class_source_was_read(messages, project_root, resolved)
    if record.get("engaged") is not True:
        record["last_step"] = step
        record["product_edits"] = edit_count
        record["no_edit_rounds"] = 0
        if not source_read:
            return messages, False
        record["engaged"] = True
        return messages, False

    if isinstance(record, dict):
        prior_edits = record.get("product_edits")
        if (type(edit_count) is int and type(prior_edits) is int
                and edit_count != prior_edits):
            record["no_edit_rounds"] = 0
            record["last_step"] = step
        elif step > int(record.get("last_step", step)):
            record["no_edit_rounds"] = int(record.get("no_edit_rounds", 0)) + (
                step - int(record.get("last_step", step)))
            record["last_step"] = step
        elif step < int(record.get("last_step", step)):
            record["no_edit_rounds"] = 0
            record["last_step"] = step
        record["product_edits"] = edit_count

    source = _source(project_root, resolved.path)
    if source is None:
        return messages, False
    sibling = select_sibling(source, resolved.name, resolved.target_method)
    if sibling is None or int(record.get("no_edit_rounds", 0)) < 2:
        return messages, False
    body = (f"Convention evidence from {resolved.name}.{sibling.name} at "
            f"{resolved.path}:{sibling.line}:\n{sibling.source}")
    identity = f" at {resolved.path}:"
    if any(identity in _message_text(message) and
           _message_text(message).startswith(f"Convention evidence from {resolved.name}.")
           for message in messages):
        record["fired"] = True
        return messages, False

    candidate = [dict(message) for message in messages]
    candidate.insert(
        _insert_index(runtime, candidate, before_exchange=before_exchange),
        {"role": "user", "content": body, "_request_budget_section": "optional"},
    )
    try:
        if type(ceiling) is not int or ceiling < 1:
            return messages, False
        measured = token_counter({"messages": candidate, "tools": tools})
        if type(measured) is not int or measured > ceiling:
            return messages, False
    except Exception:  # optional guidance must not interrupt request preparation
        return messages, False
    record["fired"] = True
    return candidate, True


__all__ = [
    "MODE_ENV", "MAX_METHOD_LINES", "OwnerClass", "SiblingMethod", "append_cue",
    "enabled", "mode", "resolve_owner", "select_sibling",
]
