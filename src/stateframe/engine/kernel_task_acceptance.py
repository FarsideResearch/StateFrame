"""Deterministic acceptance items for tasks that have no check.

When a run has no tests, no --check/--check-cmd and no discovered build check, the
brief is the only statement of done. This module turns the brief's own text into a
small list of acceptance items. It has no model path and imports only the standard
library and depends on nothing but the brief, so host and engine derive identical items:

- host items are checked by the host against the candidate: ``file_exists``,
  ``contains``, ``absent``, ``parses`` and ``command_ok``;
- attested items are clauses the host cannot check; the model reviews them once and
  they are always reported as "attested (model self-review, not host-verified)".

Nothing is invented. Paths, literals and commands come only from the brief's text, and
a command is admitted only when the brief puts it in backticks with a must-pass clause.
``verify_host`` never executes a command itself: ``command_ok`` items run only through
the ``run_command`` callable the caller supplies (the runner routes it through the same
sandboxed generic check executor that ``--check-cmd`` uses). With no executor the item
fails as unverified; it is never run unsandboxed.

Spans are UTF-8 byte offsets into the brief.
"""
from __future__ import annotations

import ast
import json
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

SWITCH = "STATEFRAME_TASK_ACCEPTANCE"
SCHEMA = "stateframe-task-acceptance/1"
HOST_LABEL = "host-verified"
ATTESTED_LABEL = "attested (model self-review, not host-verified)"
FALLBACK_TEXT = "the brief's request is satisfied"
MAX_ITEMS = 64
MAX_LITERAL = 200
MAX_READ_BYTES = 4 << 20
COVERAGE_SCHEMA = "stateframe-task-acceptance-coverage/1"
HOST_COVERAGE_LIMIT = "acceptance_host_item_limit"

# Same path shape task_row.TASK_PATH accepts for named outputs.
_PATH = re.compile(r"(?<![\w./-])(?:(?:[\w.-]+/)+[\w.-]*|[\w.-]+\.[\w-]+)")
_QUOTED = re.compile(r'"([^"\n]{1,200})"|`([^`\n]{1,200})`|\u201c([^\u201d\n]{1,200})\u201d')
_CREATE = re.compile(r"\b(?:create|write|add|generate|produce|save|make)\b", re.IGNORECASE)
_INPUT = re.compile(r"\b(?:read|reads|reading|load|loads|use|uses|using|from)\b", re.IGNORECASE)
_MUST_SAY = re.compile(
    r"\b(?:must|should|shall|needs?\s+to|has\s+to)\s+(?:say|contain|include|mention|state|read|show)\b"
    r"|\bcontain(?:s|ing)?\b", re.IGNORECASE)
_REPLACE = re.compile(r"\b(?:replace|change|rename|update|swap)\b", re.IGNORECASE)
_REPLACE_JOIN = re.compile(r"\s*(?:with|to|by|into|->|\u2192)\s*", re.IGNORECASE)
_REMOVE = re.compile(r"\b(?:remove|delete|drop|get\s+rid\s+of|fix\s+the\s+typo)\b", re.IGNORECASE)
_COMMAND = re.compile(
    r"`([^`\n]{1,200})`\s*(?:command\s+)?(?:must|should|has\s+to|needs?\s+to)\s+"
    r"(?:pass|succeed|exit\s+(?:with\s+)?(?:0|zero|cleanly)|run\s+(?:cleanly|successfully|without\s+errors?))\b",
    re.IGNORECASE)
_SEGMENT = re.compile(r"[^\n;.!?]+(?:[.!?](?=\S)[^\n;.!?]*)*")
_TEXT_EXT = {".md", ".markdown", ".txt", ".rst"}


@dataclass(frozen=True)
class AcceptanceItem:
    id: str
    text: str
    verify: str  # "host" | "attested"
    kind: str  # file_exists | contains | absent | parses | command_ok | attested
    path: str | None
    literal: str | None
    command: str | None
    span: tuple[int, int]

    def as_dict(self) -> dict[str, object]:
        record = asdict(self)
        record["span"] = list(self.span)
        record["label"] = HOST_LABEL if self.verify == "host" else ATTESTED_LABEL
        return record


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    value = (environ if environ is not None else os.environ).get(SWITCH, "off")
    return str(value).strip().lower() == "on"


# --- extraction -------------------------------------------------------------------------------


def _byte(text: str, index: int) -> int:
    return len(text[:index].encode("utf-8"))


def _segments(brief: str) -> list[tuple[int, int]]:
    """Character spans of clause-sized segments (sentences, semicolons, lines)."""
    spans = []
    for match in _SEGMENT.finditer(brief):
        start, end = match.start(), match.end()
        while start < end and brief[start].isspace():
            start += 1
        while end > start and brief[end - 1].isspace():
            end -= 1
        if end > start:
            spans.append((start, end))
    return spans


def _quoted_spans(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), next(g for g in m.groups() if g is not None))
            for m in _QUOTED.finditer(text)]


def _is_path(token: str) -> bool:
    token = token.rstrip(".,;:")
    if not token or token.startswith(("/", "-")) or ".." in PurePosixPath(token).parts:
        return False
    name = PurePosixPath(token.rstrip("/")).name
    if "/" in token.rstrip("/"):
        return bool(name)
    stem, _, ext = name.rpartition(".")
    # "e.g"/"i.e" are not files: a one-letter stem needs an extension of two or more letters.
    return (bool(stem) and 1 <= len(ext) <= 8 and ext[0].isalpha() and ext.isalnum()
            and (len(stem) >= 2 or len(ext) >= 2))


def _paths(text: str, quoted: list[tuple[int, int, str]]) -> list[tuple[int, str]]:
    found = []
    for match in _PATH.finditer(text):
        if any(start <= match.start() < end for start, end, _ in quoted):
            continue
        token = match.group().rstrip(".,;:")
        if _is_path(token):
            found.append((match.start(), token))
    return found


def _nearest_path(paths: list[tuple[int, str]], before: int, default: str | None) -> str | None:
    prior = [path for index, path in paths if index < before]
    if prior:
        return prior[-1]
    if paths:
        return paths[0][1]
    return default


class _Builder:
    def __init__(self, brief: str) -> None:
        self.brief = brief
        self.items: list[AcceptanceItem] = []
        self._seen: set[tuple[object, ...]] = set()
        self.first_omitted: dict[str, object] | None = None

    def add(self, kind: str, verify: str, text: str, span: tuple[int, int], *,
            path: str | None = None, literal: str | None = None, command: str | None = None) -> None:
        key = (kind, path, literal, command) if verify == "host" else (kind, span)
        if key in self._seen:
            return
        if len(self.items) >= MAX_ITEMS:
            if verify == "host" and self.first_omitted is None:
                self.first_omitted = {"kind": kind, "path": path, "literal": literal,
                                      "command": command, "span": list(span)}
            return
        self._seen.add(key)
        self.items.append(AcceptanceItem(
            id=f"acc-{len(self.items) + 1}", text=text, verify=verify, kind=kind, path=path,
            literal=literal, command=command, span=span))


def _clause_items(builder: _Builder, start: int, end: int, default_path: str | None) -> bool:
    """Add host items for one clause; return whether any was added."""
    brief = builder.brief
    text = brief[start:end]
    span = (_byte(brief, start), _byte(brief, end))
    before = len(builder.items)
    quoted = _quoted_spans(text)
    paths = _paths(text, quoted)
    commands = {m.start(1) - 1 for m in _COMMAND.finditer(text)}
    for match in _COMMAND.finditer(text):
        builder.add("command_ok", "host", text, span, command=match.group(1).strip())
    create = _CREATE.search(text)
    remove = _REMOVE.search(text)
    if create:
        for index, path in paths:
            if remove and remove.start() > index:
                continue  # "create X and remove it again": the clause does not want X to exist at the end
            # Like task_row._output_hint: a path the brief reads from is an input, not an output.
            if index <= create.start() or path.endswith("/") or _INPUT.search(text, create.end(), index):
                continue
            builder.add("file_exists", "host", text, span, path=path)
            builder.add("parses", "host", text, span, path=path)
    literals = [(s, e, value) for s, e, value in quoted if s not in commands]
    replace = _REPLACE.search(text)
    if replace and len(literals) >= 2:
        old, new = literals[0], literals[1]
        if old[0] > replace.start() and _REPLACE_JOIN.fullmatch(text[old[1]:new[0]]):
            path = _nearest_path(paths, len(text), default_path)
            if path:
                builder.add("absent", "host", text, span, path=path, literal=old[2])
                builder.add("contains", "host", text, span, path=path, literal=new[2])
            literals = literals[2:]
    say = _MUST_SAY.search(text)
    for s, _e, value in literals:
        if remove and s > remove.start() and not (say and say.start() < s and say.start() > remove.start()):
            path = _nearest_path(paths, len(text), default_path)
            if path:
                builder.add("absent", "host", text, span, path=path, literal=value)
        elif say and s > say.start():
            path = _nearest_path(paths, say.start(), default_path)
            if path:
                builder.add("contains", "host", text, span, path=path, literal=value)
    return len(builder.items) > before


def extract_acceptance_with_coverage(brief: str, mentioned_files: Iterable[str]
                                     ) -> tuple[list[AcceptanceItem], dict[str, object] | None]:
    """Retained signed-parser items and the first distinct host predicate omitted by the fixed cap."""
    if not isinstance(brief, str):
        raise TypeError("brief must be a string")
    files = sorted({str(path) for path in mentioned_files or ()})
    default_path = files[0] if len(files) == 1 else None
    builder = _Builder(brief)
    checked: list[tuple[int, int]] = []
    segments = _segments(brief)
    for start, end in segments:
        if _clause_items(builder, start, end, default_path):
            checked.append((start, end))
        if builder.first_omitted is not None:
            break  # capacity is full; no subsequent row can be retained
    # Clauses come from this module's own segmenter, not the obligation seed: the seed's output
    # depends on engine switches, and the host (settle) and the engine (self-review) must derive
    # byte-identical items and ids from the same brief.
    for start, end in segments:
        if len(builder.items) >= MAX_ITEMS:
            break
        covered = any(cs < end and start < ce for cs, ce in checked)
        if not covered:
            text = brief[start:end].strip()
            if text:
                builder.add("attested", "attested", text, (_byte(brief, start), _byte(brief, end)))
    if not any(item.verify == "attested" for item in builder.items) and not any(
            item.verify == "host" for item in builder.items):
        stripped = brief.strip()
        offset = brief.find(stripped) if stripped else 0
        builder.add("attested", "attested", FALLBACK_TEXT,
                    (_byte(brief, offset), _byte(brief, offset + len(stripped))))
    coverage = None if builder.first_omitted is None else {
        "schema": COVERAGE_SCHEMA, "status": "incomplete", "reason": HOST_COVERAGE_LIMIT,
        "limit": MAX_ITEMS, "first_omitted": builder.first_omitted,
    }
    return builder.items, coverage


def extract_acceptance(brief: str, mentioned_files: Iterable[str]) -> list[AcceptanceItem]:
    """Deterministic acceptance items from the brief's own text."""
    return extract_acceptance_with_coverage(brief, mentioned_files)[0]


def coverage_incomplete(summary: Mapping[str, object]) -> bool:
    coverage = summary.get("host_coverage")
    return (isinstance(coverage, Mapping) and coverage.get("schema") == COVERAGE_SCHEMA
            and coverage.get("status") == "incomplete" and coverage.get("reason") == HOST_COVERAGE_LIMIT)


# --- host verification ------------------------------------------------------------------------


def _inside(root: Path, relative: str) -> Path | None:
    pure = PurePosixPath(relative)
    if pure.is_absolute() or not pure.parts or any(part in {"..", "."} for part in pure.parts):
        return None
    candidate = root.joinpath(*pure.parts)
    try:
        candidate.resolve(strict=False).relative_to(root.resolve())
    except ValueError:
        return None
    return candidate


def _read(root: Path, relative: str) -> tuple[bytes | None, str]:
    path = _inside(root, relative)
    if path is None:
        return None, "path outside the workspace"
    if not path.is_file():
        return None, "file missing"
    try:
        if path.stat().st_size > MAX_READ_BYTES:
            return None, "file too large to check"
        return path.read_bytes(), ""
    except OSError as error:
        return None, f"unreadable: {type(error).__name__}"


def _yaml_ok(text: str) -> tuple[bool, str]:
    try:
        import yaml  # optional; the standard library has no YAML parser
    except ImportError:
        depth = 0
        for char in text:
            depth += {"[": 1, "{": 1, "]": -1, "}": -1}.get(char, 0)
            if depth < 0:
                return False, "unbalanced brackets"
        return (depth == 0, "structural check only (no YAML parser installed)")
    try:
        list(yaml.safe_load_all(text))
    except yaml.YAMLError as error:
        return False, " ".join(str(error).split())[:200]
    return True, ""


_SHELL_OPENERS = {"if": "fi", "case": "esac", "do": "done", "{": "}", "(": ")"}
_SHELL_CLOSERS = {"fi", "esac", "done", "}", ")"}
_SHELL_HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")


def _shell_words(text: str) -> tuple[list[str], str]:
    """Split shell text into command words and operators, honouring quotes, escapes, comments and
    here-documents. Returns the words and an error string ("" when the quoting is balanced)."""
    words: list[str] = []
    lines = text.split("\n")
    pending: list[tuple[str, bool]] = []  # here-doc terminators still to consume
    quote = ""
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if pending and not quote:
            tag, strip = pending[0]
            if (line.lstrip("\t") if strip else line) == tag:
                pending.pop(0)
            continue
        for match in _SHELL_HEREDOC.finditer(line if not quote else ""):
            pending.append((match.group(2), match.group(0).startswith("<<-")))
        word = ""
        depth = 0
        pos = 0
        while pos < len(line):
            char = line[pos]
            if quote:
                if char == "\\" and quote != "'" and pos + 1 < len(line):
                    pos += 2
                    continue
                if char == quote:
                    quote = ""
                pos += 1
                continue
            if char == "\\":
                word += line[pos:pos + 2]
                pos += 2
                continue
            if char in "'\"`":
                quote = char
                word += char
            elif char == "#" and not word:
                break
            elif char in " \t;&|":
                if word:
                    words.append(word)
                word = ";" if char in ";&|" else ""
                if word:
                    words.append(word)
                    word = ""
            elif char in "(){}" and not word:
                words.append(char)
            elif char == "(" and (word.endswith("$") or depth):
                depth += 1  # $( ... ) command substitution stays inside the word
                word += char
            elif char == ")" and depth:
                depth -= 1
                word += char
            elif char == ")" and "(" not in word:
                words.append(word)
                words.append(")")
                word = ""
            else:
                word += char
            pos += 1
        if word:
            words.append(word)
        if not quote:
            words.append(";")
    if quote:
        return words, f"unterminated {quote} quote"
    # bash -n only warns about a here-document left open at end of file, so it is not an error here.
    return words, ""


def _shell_ok(text: str) -> tuple[bool, str]:
    """Structural shell syntax check in pure Python (no process is started): balanced quotes and
    here-documents, and matched if/fi, case/esac, do/done, braces and parentheses in command position."""
    words, error = _shell_words(text)
    if error:
        return False, error
    stack: list[str] = []
    command_start = True
    in_case_patterns = 0
    previous = ""
    for word in words:
        if word == "{" and previous.endswith("()"):
            command_start = True  # a function body: name() {
        previous = word
        if word == ";":
            command_start = True
            continue
        if in_case_patterns and stack and stack[-1] == "esac" and word == ")":
            command_start = True  # the end of a case pattern such as foo) or *)
            continue
        if word in {"(", ")"} or command_start:
            if word in _SHELL_OPENERS:
                stack.append(_SHELL_OPENERS[word])
                if word == "case":
                    in_case_patterns += 1
                command_start = word != "case"
                continue
            if word in _SHELL_CLOSERS:
                if not stack or stack[-1] != word:
                    return False, f"unexpected '{word}'"
                stack.pop()
                if word == "esac":
                    in_case_patterns -= 1
                command_start = False
                continue
            if word == "then" and (not stack or stack[-1] != "fi"):
                return False, "unexpected 'then'"
            command_start = word in {"then", "else", "elif", "!", "in"} or word == "do"
            if word in {"then", "else", "elif"}:
                continue
        else:
            command_start = False
    if stack:
        return False, f"missing '{stack[-1]}'"
    return True, "structural check (quotes, here-documents and block keywords)"


def parses(root: Path, relative: str) -> tuple[bool, str]:
    """Check that a file is well formed for its extension."""
    target = _inside(root, relative)
    try:
        if target is not None and target.is_file() and target.stat().st_size > MAX_READ_BYTES:
            return True, "not parsed: larger than the 4 MiB check limit"
    except OSError:
        pass
    data, why = _read(root, relative)
    if data is None:
        return False, why
    suffix = PurePosixPath(relative).suffix.lower()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return (suffix not in _TEXT_EXT | {".json", ".toml", ".yaml", ".yml", ".py", ".sh"},
                "not UTF-8 text")
    try:
        if suffix == ".json":
            json.loads(text)
        elif suffix == ".toml":
            import tomllib
            tomllib.loads(text)
        elif suffix in {".yaml", ".yml"}:
            return _yaml_ok(text)
        elif suffix == ".py":
            ast.parse(text, filename=relative)
        elif suffix == ".sh":
            return _shell_ok(text)
        elif suffix in _TEXT_EXT and not text.strip():
            return False, "empty file"
    except (ValueError, SyntaxError) as error:
        return False, " ".join(str(error).split())[:200]
    return True, ""


def _result(item_id: str, kind: str, passed: bool | None, detail: str, **extra: object) -> dict[str, object]:
    return {"id": item_id, "kind": kind, "passed": passed, "detail": detail, **extra}


CommandRunner = Callable[[str], Mapping[str, object]]


def _command(item: AcceptanceItem, run_command: CommandRunner | None) -> tuple[bool, str]:
    if run_command is None:
        return False, "unverified: no sandboxed check executor"
    try:
        outcome = run_command(str(item.command))
    except Exception as error:  # noqa: BLE001 - any executor failure is a failed, unverified item
        return False, f"unverified: {type(error).__name__}: {str(error)[:200]}"
    passed = outcome.get("passed") is True and outcome.get("exit_code") == 0
    return passed, "" if passed else str(outcome.get("detail") or f"exit {outcome.get('exit_code')}")


def _check(item: AcceptanceItem, root: Path, run_command: CommandRunner | None) -> tuple[bool, str]:
    if item.kind == "command_ok":
        return _command(item, run_command)
    path = str(item.path or "")
    if item.kind == "parses":
        return parses(root, path)
    data, why = _read(root, path)
    if item.kind == "file_exists":
        return data is not None, why
    if data is None:
        # A missing file trivially lacks a forbidden literal.
        return (item.kind == "absent" and why == "file missing"), why
    text = data.decode("utf-8", "replace")
    literal = str(item.literal or "")
    if item.kind == "contains":
        return literal in text, "" if literal in text else "literal not found"
    if item.kind == "absent":
        return literal not in text, "" if literal not in text else "literal still present"
    return False, f"unknown item kind {item.kind!r}"


def verify_host(items: Sequence[AcceptanceItem], root: Path, changed_paths: Iterable[str], *,
                run_command: CommandRunner | None = None) -> list[dict[str, object]]:
    """Check host items against ``root``; attested items get ``passed`` None.

    Every changed file is also checked with ``parses`` so a broken file never ships,
    whether or not the brief names it. Deleted files are skipped.
    """
    root = Path(root)
    results = []
    parsed = set()
    for item in items:
        if item.verify != "host":
            results.append(_result(item.id, item.kind, None, ATTESTED_LABEL))
            continue
        passed, detail = _check(item, root, run_command)
        if item.kind == "parses":
            parsed.add(item.path)
        results.append(_result(item.id, item.kind, passed, detail))
    for path in sorted({str(p) for p in changed_paths}):
        if path in parsed:
            continue
        target = _inside(root, path)
        if target is None or not target.is_file():
            continue
        passed, detail = parses(root, path)
        results.append(_result(f"parses:{path}", "parses", passed, detail, path=path))
    return results


def summarize(results: Sequence[Mapping[str, object]]) -> dict[str, int]:
    host = [row for row in results if row.get("passed") is not None]
    return {"host_total": len(host),
            "host_passed": sum(1 for row in host if row.get("passed") is True),
            "attested": sum(1 for row in results if row.get("passed") is None)}


def verification_text(summary: Mapping[str, object]) -> str:
    """The one human line; attested items never read as host-verified."""
    total, passed = int(summary.get("host_total") or 0), int(summary.get("host_passed") or 0)
    attested = int(summary.get("attested") or 0)
    host = f"host-verified {passed}/{total}" if total else "no host-verifiable items"
    text = f"{host}; attested {attested} (model self-review, not host-verified)"
    if coverage_incomplete(summary):
        text += "; host coverage incomplete (acceptance item limit)"
    return text


__all__ = [
    "ATTESTED_LABEL", "COVERAGE_SCHEMA", "HOST_COVERAGE_LIMIT", "HOST_LABEL", "SCHEMA", "SWITCH",
    "AcceptanceItem", "coverage_incomplete", "enabled", "extract_acceptance",
    "extract_acceptance_with_coverage", "parses", "summarize", "verification_text", "verify_host",
]
