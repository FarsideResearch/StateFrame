"""Offer product traceback owners from the current pytest receipt."""

from __future__ import annotations

import ast
import hashlib
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from kernel_mg_text import byte_len, clip
from kernel_wire_identity import public_wire_text

SWITCH: Final = "STATEFRAME_MG_RED_OWNER"
_ROW_BYTES: Final = 300
_MAX_ROWS: Final = 3
_SOURCE_BYTES: Final = 1 << 20
_ON: Final = frozenset({"on", "1", "true"})
_EXTERNAL: Final = frozenset({"venv", "virtualenv", "site-packages", "dist-packages"})
_TEST_DIRS: Final = frozenset({"test", "tests", "testing", "visible_tests"})

_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_EXIT = re.compile(r"(?m)^pytest exit (\d+)\b[^\n]*$")
_AGGREGATE = re.compile(r"multi-selector oracle \((\d+) selectors\)$")
_SESSION = re.compile(r"(?m)^={3,}\s+test session starts\s+={3,}$")
_PATH = r"[^:\r\n<>\"']+?\.py"
_NODE = rf"{_PATH}::[^\s\[]+(?:\[.*?\])?"
_SUMMARY = re.compile(rf"^(?:FAILED|ERROR) ({_NODE})(?: - (.*))?$")
_VERBOSE = re.compile(rf"^({_NODE}) (?:FAILED|ERROR)(?:\s+\[\s*\d+%\])?$")
_COLLECTION = re.compile(rf"^ERROR (?:collecting )?({_PATH})(?: - (.*))?$")
_HEADING = re.compile(r"^_{3,}\s+(.+?)\s+_{3,}$")
_SETUP = re.compile(r"^ERROR at (?:setup|teardown) of ")
_CAPTURE = re.compile(r"^(?:={3,}|-{3,}\s+Captured\b)")
_TRACE_SECTION = re.compile(r"^={3,}\s+(?:ERRORS|FAILURES)\s+={3,}$")
_LOCATION = re.compile(rf"^\s*({_PATH}):(\d+):(?:\s+in (\S+))?(?:\s|$)")
_PY_FRAME = re.compile(r"""^\s*(?:E\s+)?File ["'](.+?)["'], line (\d+)(?:, in (\S+))?""")
_ERROR = re.compile(
    r"^\s*(?:E\s+)?((?:[\w.]+(?:Error|Exception|Exit|Interrupt|Warning)|"
    r"Error|Exception|Failed|Skipped|KeyboardInterrupt)(?::.*)?)\s*$"
)
_SYNTAX_ERRORS = ("SyntaxError:", "IndentationError:", "TabError:")
_MARKED_ERROR = re.compile(r"^\s*E[ \t]+(\S.*)$")
_COMPACT = re.compile(r"^CHECK_FAILURE_SUMMARY execution_id=\S+ status=(FAIL|ERROR)\b")
_SELECTOR = re.compile(r"\bselector=(.*?)\s+selector_scope=")
_FIELD = r"""(?:'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")"""
_CONTEXT = re.compile(rf"\bassertion_context=({_FIELD})\s+runner_tail=({_FIELD})")


@dataclass(frozen=True)
class _Frame:
    path: Path
    line: int
    symbol: str | None
    product: bool


@dataclass(frozen=True)
class _Trace:
    offset: int
    heading: str
    frames: list[_Frame]
    error: str


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Read the opt-in switch, defaulting to off."""
    source = os.environ if environ is None else environ
    return source.get(SWITCH, "off").strip().lower() in _ON


def _repo_paths(root: Path, value: str) -> tuple[Path, Path] | None:
    path = Path(value)
    if path.suffix != ".py" or ".." in path.parts:
        return None
    target = root / path
    try:
        resolved = target.resolve().relative_to(root)
    except (OSError, RuntimeError, ValueError):
        return None
    relative = target.relative_to(root) if target.is_relative_to(root) else resolved
    return relative, resolved


def _test_path(path: Path) -> bool:
    return (bool(_TEST_DIRS.intersection(part.lower() for part in path.parts[:-1]))
            or path.name.lower().startswith("test_")
            or path.name.lower().endswith("_test.py")
            or path.name.lower() == "conftest.py")


def _product_path(path: Path) -> bool:
    return (path.suffix == ".py" and not _test_path(path) and not _EXTERNAL.intersection(path.parts)
            and not any(part.startswith(".") for part in path.parts))


def _node_id(root: Path, value: str) -> str | None:
    path, sep, name = value.partition("::")
    paths = _repo_paths(root, path)
    return paths[0].as_posix() + sep + name if paths is not None else None


def _receipt_outputs(text: str) -> Iterable[tuple[str, str]]:
    """Keep each compact selector's assertion excerpt and runner tail together."""
    raw: list[str] = []
    for line in text.splitlines():
        if not line.startswith("CHECK_FAILURE_SUMMARY "):
            raw.append(line)
            continue
        if raw:
            yield "\n".join(raw), ""
            raw.clear()
        if _COMPACT.match(line) and (fields := _CONTEXT.search(line)):
            decoded: list[str] = []
            for literal in fields.groups():
                try:
                    decoded.append(_ANSI.sub("", ast.literal_eval(literal)))
                except (SyntaxError, ValueError):
                    continue
            selector = _SELECTOR.search(line, 0, fields.start())
            yield "\n".join(decoded), selector[1].strip() if selector else ""
    if raw:
        yield "\n".join(raw), ""


def _current_outputs(text: str) -> Iterable[tuple[str, str]]:
    exits = list(_EXIT.finditer(text))
    if not exits:
        session_start = max((match.end() for match in _SESSION.finditer(text)), default=0)
        yield from _receipt_outputs(text[session_start:])
        return
    # The aggregate envelope and its children together are one receipt.
    for index in range(len(exits) - 1, -1, -1):
        aggregate = _AGGREGATE.search(exits[index][0])
        if aggregate and aggregate[1] == str(len(exits) - index - 1):
            children = exits[index + 1:]
            for child, following in zip(children, [*children[1:], None], strict=True):
                if child[1] in {"1", "2"}:
                    yield from _receipt_outputs(text[child.end():following.start() if following else len(text)])
            return
    latest = exits[-1]
    if latest[1] in {"1", "2"}:
        yield from _receipt_outputs(text[latest.end():])


def _trace(root: Path, offset: int, heading: str, lines: list[str]) -> _Trace:
    frames: list[_Frame] = []
    for line in lines:
        match = _LOCATION.match(line) or _PY_FRAME.match(line)
        if match and (paths := _repo_paths(root, match[1])) is not None:
            number = int(match[2])
            if number > 0:
                frames.append(_Frame(paths[0], number, match[3], all(map(_product_path, paths))))
    # Exception chains put the final exception last. Pytest's subsequent "E" lines
    # can be diff details, so prefer the actual exception line when available.
    error = next((match[1] for line in reversed(lines) if (match := _ERROR.match(line))), "")
    if not error:
        error = next((match[1] for line in lines if (match := _MARKED_ERROR.match(line))), "")
    return _Trace(offset, heading, frames, error)


def _report(root: Path, text: str) -> tuple[dict[str, tuple[int, str]], list[_Trace]]:
    failures: dict[str, tuple[int, str]] = {}
    traces: list[_Trace] = []
    heading, body, collecting = "", [], True
    lines = text.splitlines()

    def record(status: re.Match[str], offset: int, detail: str = "") -> None:
        if node := _node_id(root, status[1]):
            failures[node] = offset, detail or failures.get(node, (0, ""))[1]

    for offset, raw in enumerate(lines):
        line = raw.strip()
        if match := _HEADING.match(line):
            traces.append(_trace(root, offset, heading, body))
            heading, body, collecting = _SETUP.sub("", match[1]), [], True
            if collection := _COLLECTION.match(heading):
                record(collection, offset)
        elif _CAPTURE.match(line):
            traces.append(_trace(root, offset, heading, body))
            heading, body, collecting = "", [], bool(_TRACE_SECTION.match(line))
        elif status := _SUMMARY.match(line) or _COLLECTION.match(line):
            record(status, offset, status[2] or "")
        elif status := _VERBOSE.match(line):
            record(status, offset)
        elif collecting:
            body.append(raw)
    traces.append(_trace(root, len(lines), heading, body))
    return failures, [trace for trace in traces if trace.frames]


def _test_names(node: str) -> tuple[str, str, str]:
    name, bracket, parameter = node.partition("::")[2].partition("[")
    leaf = name.rsplit("::", 1)[-1]
    return name.replace("::", ".") + bracket + parameter, leaf + bracket + parameter, leaf


def _trace_node(root: Path, trace: _Trace, candidates: set[str], observed: set[str]) -> str | None:
    heading = trace.heading
    if collection := _COLLECTION.match(heading):
        return _node_id(root, collection[1])
    test_frames = [frame for frame in trace.frames
                   if _test_path(frame.path) and frame.path.name != "conftest.py"]
    locations = {frame.path.as_posix() for frame in test_frames}
    if heading:
        exact = _node_id(root, heading) if "::" in heading.split("[", 1)[0] else None
        if exact:
            return exact
        matching = {node for node in candidates if heading in _test_names(node)[:2]}
        local = {node for node in matching if node.partition("::")[0] in locations}
        if locations:
            matching = local
        if not matching and len(locations) == 1:
            name, bracket, parameter = heading.partition("[")
            if re.fullmatch(r"(?:\w+\.)*test_\w+", name):
                return next(iter(locations)) + "::" + name.replace(".", "::") + bracket + parameter
    else:
        # Clipped receipts may retain just the final frame. A single named failure
        # can own it, but competing IDs need a test frame to disambiguate.
        matching = observed or candidates
        if locations:
            matching = {node for node in matching if node.partition("::")[0] in locations}
        named = {node for node in matching if any(
            frame.path.as_posix() == node.partition("::")[0]
            and frame.symbol == _test_names(node)[2]
            for frame in test_frames
        )}
        matching = named or matching
    return next(iter(matching)) if len(matching) == 1 else None


def _scope(tree: ast.AST, line: int) -> str:
    """Follow the containing AST nodes so scopes under if/try are included."""
    for child in ast.iter_child_nodes(tree):
        start = getattr(child, "lineno", None)
        end = getattr(child, "end_lineno", None)
        if start is not None and end is not None and not start <= line <= end:
            continue
        nested = _scope(child, line)
        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            return f"{child.name}.{nested}" if nested else child.name
        if nested:
            return nested
    return ""


def _owner(root: Path, frames: list[_Frame], error: str) -> _Frame | None:
    for frame in reversed(frames):
        if not frame.product:
            continue
        symbol = frame.symbol or next(
            (earlier.symbol for earlier in reversed(frames)
             if (earlier.path, earlier.line) == (frame.path, frame.line) and earlier.symbol),
            None,
        )
        source_path = root / frame.path
        source = b""
        try:
            if source_path.is_file():
                with source_path.open("rb") as handle:
                    source = handle.read(_SOURCE_BYTES + 1)
            if 0 < len(source) <= _SOURCE_BYTES and frame.line <= source.count(b"\n") + 1:
                qualified = _scope(ast.parse(source), frame.line) or "<module>"
                if not symbol or qualified.rsplit(".", 1)[-1] == symbol:
                    symbol = qualified
        except (OSError, SyntaxError, ValueError):
            pass
        if not symbol and error.startswith(_SYNTAX_ERRORS):
            symbol = "<module>"
        # A large module can still be located by the traceback's path and line.
        return _Frame(frame.path, frame.line, symbol, True) if symbol or len(source) > _SOURCE_BYTES else None
    return None


def _row(test: str, error: str, owner: _Frame) -> str:
    prefix, between, suffix = "[RED OWNER] ", ". Owner: ", f" (line {owner.line})."
    target = owner.path.as_posix()
    if owner.symbol:
        target += f"::{owner.symbol}"
    target = " ".join(target.split())
    room = _ROW_BYTES - byte_len(prefix + ": " + between + suffix)
    test = clip(" ".join(test.split()), max((room - 3) // 2, room - 3 - byte_len(target)))
    target = clip(target, room - 3 - byte_len(test))
    error = clip(" ".join(error.split()).rstrip("."), room - byte_len(test + target))
    return f"{prefix}{test}: {error}{between}{target}{suffix}"


def render(
    root: str | os.PathLike[str], receipt_text: str, red_ids: Iterable[str] = (),
    *, journal: object = None,
) -> tuple[str, str, str, str] | None:
    """Return a slot offer for up to three evidenced owners from the current receipt."""
    text = _ANSI.sub("", receipt_text)
    repo = Path(root).resolve()
    hinted = {node for value in red_ids if (node := _node_id(repo, value))}
    evidence: dict[str, tuple[tuple[int, int], _Trace, str]] = {}
    for index, (output, selector) in enumerate(_current_outputs(text)):
        failures, traces = _report(repo, output)
        observed = set(failures)
        if selected := _node_id(repo, selector):
            candidates = {selected} if "::" in selected else {
                node for node in hinted if node.partition("::")[0] == selected
            }
        else:
            candidates = hinted
        for trace in traces:
            test = _trace_node(repo, trace, observed | candidates, observed)
            if test:
                offset, detail = failures.get(test, (trace.offset, ""))
                if error := trace.error or detail:
                    evidence[test] = (index, offset), trace, error

    rows: list[tuple[str, str]] = []
    for test in sorted(evidence, key=lambda item: evidence[item][0], reverse=True):
        _, trace, error = evidence[test]
        if owner := _owner(repo, trace.frames, error):
            # Resolve ownership using real paths, then normalize visible evidence
            # before clipping or hashing it, as the native receipt does.
            public_test = public_wire_text(test, journal)
            rows.append((public_test, _row(public_test, public_wire_text(error, journal), owner)))
            if len(rows) == _MAX_ROWS:
                break
    if not rows:
        return None
    payload = "\n".join(row for _, row in rows)
    test_ids = "\0".join(sorted(test for test, _ in rows))
    node_key = "red_owner:" + hashlib.sha256(test_ids.encode("utf-8")).hexdigest()
    node_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    marker = f"[RED OWNERS {hashlib.sha256((node_key + node_hash).encode('ascii')).hexdigest()}]"
    return f"{marker}\n{payload}", marker, node_key, node_hash


def hook_red_owner(
    measurement: object, root: str | os.PathLike[str], receipt_text: str, red_ids: Iterable[str],
) -> None:
    """Queue advisory ownership through the slot at the failure receipt boundary."""
    try:
        if not enabled():
            return
        rendered = render(root, receipt_text, red_ids, journal=getattr(measurement, "journal", None))
        if rendered is None:
            return
        from kernel_mg_slot import offer

        block, marker, node_key, node_hash = rendered
        offer("red_owner", block, marker, 2, node_key, node_hash, measurement)
        measurement.journal.emit("mg_red_owner_offered", block_bytes=len(block.encode("utf-8")))
    except Exception as error:  # noqa: BLE001 - advisory evidence must fail open
        try:
            measurement.journal.emit("mg_red_owner_failed", error_type=type(error).__name__)
        except Exception:  # noqa: BLE001 - the journal is advisory here too
            return
