"""Coverage of explicitly required public file operations at submission."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from kernel_obligation_seed import MAX_OBLIGATION_TEXT, SourceSpan, extract_obligations
from kernel_sentence_boundaries import sentence_ranges

from stateframe.workcopy import _ignored, frame_source_path_allowed

if TYPE_CHECKING:
    from kernel_check_writes import CheckWrites

SWITCH = "STATEFRAME_GREEN_PARTIAL_DONE"
REASON = "PUBLIC_CHANGE_OUTSTANDING"

_PATH = r"[\w.-]+(?:/[\w.-]+)*"
_LITERAL = rf"(?:`(?P<quoted>{_PATH})`|(?P<bare>{_PATH}))"
_LIST_MARKER = r"(?:[-+*]|\d+[.)])"
_LIST_ITEM = re.compile(rf"^{_LIST_MARKER}\s+")
_DIRECTIVE = re.compile(
    rf"(?:{_LIST_MARKER}\s+)?(?:please\s+|you must\s+)?"
    r"(?P<verb>update|modify|fix|create)"
    rf"\s+(?P<both>both\s+)?(?P<file>(?:(?:a|an|the)\s+)?(?:new\s+)?file\s+)?"
    rf"{_LITERAL}(?=$|[\s,;:])", re.IGNORECASE,
)
_ADDITIONAL_PATH = re.compile(rf"^(?:\s*,\s*(?:and\s+)?|\s+and\s+){_LITERAL}(?=$|[\s,;:])", re.I)
_PATH_OPTION = re.compile(rf"^{_LITERAL}(?=$|[\s,;:])")
_PATH_MENTION = re.compile(_PATH)
_CONFLICTING_ACTION = re.compile(
    r"(?<![\w./-])(?:(?:renam|mov|delet|remov|ignor)(?:e[sd]?|ing)"
    r"|add(?:s|ed|ing|-to)?)(?![\w/-]|\.\w)", re.I,
)
_CONFLICTING_TARGET = re.compile(rf"\s+(?:(?:the\s+)?file\s+)?{_LITERAL}(?=$|[\s,;:.!?])", re.I)
_FILE_PURPOSE = re.compile(r"\s+(?:to|with)\s+", re.I)
_PURPOSE = re.compile(r"\s+to\s+", re.I)
_AND = re.compile(r"(?:,\s*|\s+)and\s+(?:then\s+|also\s+)?", re.IGNORECASE)
_CODE_PURPOSE = re.compile(r"\s+to\s+(?:return|raise)\b", re.I)
_SYMBOL_EDIT = re.compile(
    r"(?:update|modify|fix|change)\s+(?P<label>(?:the\s+)?function\s+)?"
    r"(?P<target>`[^\W\d]\w*`|[^\W\d]\w*)(?=\s)", re.IGNORECASE,
)
_BEHAVIOR_PURPOSE = re.compile(
    r"\s+to\s+(?:accept|allow|apply|combine|compute|convert|emit|filter|format|handle|include|keep|"
    r"merge|normalize|parse|preserve|raise|reject|require|retain|return|sort|split|strip|support|validate)"
    # A scalar or short noun phrase can specify the behavior directly. An
    # adjunct can qualify either command, so it supplies no independence proof.
    r"(?P<object>\s+(?:[0-9]+|(?:(?:the|a|an)\s+)?[a-z]+(?:\s+[a-z]+)?))",
    re.IGNORECASE,
)
_QUALIFIED_PURPOSE = re.compile(
    r"\b(?:and|or|not|no|never|only|without|instead|if|unless|when|whenever|where|as|depending|"
    r"provided|assuming|given|subject|pending|approval|permission|except|optional|optionally|maybe|"
    r"should|would|could|must|might|may|otherwise|whether|once|contingent|conditionally|"
    # Uncertainty and provisional intent.
    r"perhaps|possibly|tentatively|provisionally|"
    # Preferences and alternatives.
    r"ideally|preferably|hopefully|alternatively|"
    r"before|after|during|until|then|on|upon|at|in|of|to|with|by|for|from|under|via|"
    r"examples?|docs?|documentation|docstrings?|comments?|files?|behaviou?r|intact|unchanged)\b",
    re.IGNORECASE,
)
_RETURN_VALUE = re.compile(r"\s+to\s+return\s+(?:[-+]?\d+(?:\.\d+)?|\0+)\s*", re.I)
_ALTERNATIVE = re.compile(r"\bor\b", re.I)
_SEMICOLON_ALTERNATIVE = re.compile(r";\s*(?:or|alternatively)\b", re.I)
_SENTENCE_ALTERNATIVE = re.compile(rf"\s*(?:{_LIST_MARKER}\s+)?(?:or|alternatively|instead)\b", re.I)
_QUOTED_TEXT = re.compile(r"`[^`]*`|\"(?:\\.|[^\"\\])*\"|(?<!\w)'(?:\\.|[^'\\])*'")
_OPTIONAL_OR_EXAMPLE = re.compile(
    r"\b(?:optional(?:ly)?|(?:as|where)\s+(?:needed|necessary)|for example|such as)\b|\be\.g\.", re.I,
)
_CONDITIONAL = re.compile(r"\b(?:if|unless|when)\b", re.I)
_READ_ONLY = re.compile(
    r"(?:please\s+)?(?:"
    r"(?:do\s+not|don't)\s+(?:change|edit|modify)\s+"
    r"(?:any\s+|the\s+)?(?:repository\s+)?files|"
    r"(?:analy[sz]e|describe|explain|find|inspect|list|locate|read|report|review|search|summarize|trace)"
    r"\b.*\bwithout\s+(?:changing|editing|modifying)\s+"
    r"(?:any\s+|the\s+)?(?:repository\s+)?files|"
    r"(?:do\s+not|don't)\s+make\s+(?:any\s+)?(?:file\s+)?changes?"
    r")[.!]?", re.I,
)
_NEXT_ACTION = r"(?:\s*[;.,]\s*(?:then\s+)?|\s+and\s+(?:then\s+)?)"
_QUALIFIED_SYMBOL = r"[A-Za-z_]\w*(?:(?:::|\.)[A-Za-z_]\w*)*"
_REPORT_SYMBOL = rf"(?:{_QUALIFIED_SYMBOL}|`{_QUALIFIED_SYMBOL}`)"
_SYMBOL_LOOKUP = re.compile(
    rf"(?:please\s+)?(?:look\s+up|locate|find)\s+(?:the\s+)?"
    rf"(?:symbol|class|method|function|constant)\s+(?:{_QUALIFIED_SYMBOL}|`{_QUALIFIED_SYMBOL}`)"
    r"(?:\s+in\s+(?:this|the)\s+(?:project|repository|codebase))?[.!]?", re.I,
)
_REPORT_QUESTION = (
    r"whether\s+(?:it|they|(?:its|their|the)\s+[a-z][\w-]*)"
    r"\s+(?:is|are)\s+(?:not\s+)?[a-z][\w-]*"
)
_REPORT = (
    rf"(?:report|summari[sz]e|describe)\s+(?:(?:its|their|the)\s+(?:values?|results?|contents?)"
    rf"|what\s+(?:it\s+contains|they\s+contain)"
    rf"|(?:the\s+)?(?:value|result|return\s+(?:value|type)|signature)\s+of\s+{_REPORT_SYMBOL}"
    rf"|{_REPORT_QUESTION}|{_REPORT_SYMBOL})"
)
_DELEGATION = (
    r"(?:with|using|via)\s+(?:(?:an?|one|two|three|four|five|six|several|multiple|[1-9]\d*)\s+)?"
    r"(?:parallel\s+)?subframes?"
)
_INSPECTION = re.compile(
    rf"(?:please\s+)?(?:read|inspect|review)\s+(?P<sources>.+?)(?:\s+(?:completely|in\s+full))?"
    rf"(?:\s+(?P<delegation>{_DELEGATION}))?"
    rf"(?:{_NEXT_ACTION}(?:run\s+(?:the\s+)?tests?{_NEXT_ACTION})?(?P<report>{_REPORT}))?[.!]?", re.I,
)
_DECLARED_SOURCES = re.compile(r"(?:the\s+)?(?:owned|declared)\s+(?:sources?|files?)", re.I)
_READ_INPUT = re.compile(
    rf"{_LITERAL}(?:\s+(?:with|using|via)\s+(?P<reader>"
    r"`[\w-]+`|[a-z]\w*_[\w]+|(?:(?:a|an|the)\s+)?(?:[\w-]+\s+){0,3}"
    r"(?:reader|viewer|parser|probe)))?", re.I,
)
_CHANGE_REQUEST = re.compile(
    rf"(?:^|{_AND.pattern})(?:please\s+)?"
    r"(?:add|change|create|delete|edit|fix|modify|move|remove|rename|replace|set|update)\b", re.I,
)
_RUNTIME_CONDITION = re.compile(
    r"\s+(?:the\s+)?(?:(?:required\s+)?fields?|inputs?|arguments?|parameters?|values?)"
    r"\s+(?:is|are)\s+(?:empty|missing|invalid|blank|null)\s*", re.I,
)
_EXAMPLE_HEADING = re.compile(r"(?:examples?|samples?|references?|editable scope|tests?)\s*:?$", re.I)
_EXAMPLE_LABEL = r"(?:for example|examples?|e\.g\.|such as|references?)"
_EXAMPLE_PREFIX = re.compile(rf"{_EXAMPLE_LABEL}\s*[:,]\s*", re.I)
_EXAMPLE_BLOCK = re.compile(rf"{_EXAMPLE_LABEL}\s*:", re.I)
_HTML_CODE_START = re.compile(r"<(pre|code)(?=[\s>])[^>]*>", re.I)
_INLINE_HTML_PATH = re.compile(rf"<code(?=[\s>])[^>]*>\s*({_PATH})\s*</code\s*>", re.I)
_RUNTIME = re.compile(r"\b(?:at|during)\s+run[ -]?time\b", re.I)
_RUNTIME_WRITE = re.compile(r"\b(?:writ(?:e[sd]?|ing|ten)|updat(?:e[sd]?|ing)|creat(?:e[sd]?|ing))\b", re.I)
_FILE_LABEL = re.compile(r"\s+(?:the|a|an)\s+(?P<label>[\w-]+)\s+file\b", re.I)
_EXCLUDED_PARTS = {".git", "test", "tests", "__tests__", "testdata", "fixtures",
                   "hidden_tests", "probes", "scratch", "__pycache__"}
# For names that also have the shape of a qualified identifier. Exact paths
# from the parent and explicitly identified files can use any extension.
_FILE_SUFFIXES = frozenset({
    "c", "cc", "cfg", "conf", "cpp", "cs", "css", "csv", "go", "h", "hpp", "html",
    "ini", "java", "js", "json", "jsx", "md", "php", "py", "pyi", "rb", "rs", "rst",
    "sh", "sql", "svg", "toml", "ts", "tsx", "txt", "vue", "xml", "yaml", "yml",
})

SourceMap = Mapping[str, str | bytes | None]


def enabled() -> bool:
    value = os.environ.get(SWITCH, "off").strip().lower()
    if value not in {"on", "off"}:
        raise ValueError(f"{SWITCH} must be on or off")
    return value == "on"


@dataclass(frozen=True, slots=True)
class Change:
    id: str
    span: SourceSpan
    operation: str
    path: str
    destination: str = ""

    def description(self) -> str:
        return f"{self.operation} {self.path}" + (f" to {self.destination}" if self.destination else "")


def _digest(value: object) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(data).hexdigest()


@dataclass(frozen=True, slots=True)
class Contract:
    source_digest: str
    changes: tuple[Change, ...]
    behavior_clauses: tuple[tuple[str, str], ...]

    @property
    def digest(self) -> str:
        return _digest({"schema": "stateframe-public-change-contract/1", "source": self.source_digest,
                        "changes": [(c.id, c.span.id, c.operation, c.path, c.destination)
                                    for c in self.changes], "behavior": self.behavior_clauses})


def _eligible_offsets(brief: str, encoded: bytes) -> tuple[tuple[int, int], ...]:
    """Find prose sentences, including wrapped lines, outside examples and code."""
    blocks: list[tuple[int, int]] = []
    offset = 0
    fence = ""
    html_end: re.Pattern[str] | None = None
    in_example_section = False
    in_example_list = False
    in_list = False
    previous_line = ""
    for raw in brief.splitlines(keepends=True):
        start, offset = offset, offset + len(raw.encode())
        line = raw.strip()
        if html_end is not None:
            if html_end.search(line):
                html_end = None
            continue
        marker = re.match(r"(`{3,}|~{3,})", line)
        if marker:
            if not fence:
                fence = marker[0]
            elif marker[0].startswith(fence) and line == marker[0]:
                fence = ""
            continue
        if fence or line.startswith(">"):
            continue
        adjacent = bool(blocks and blocks[-1][1] == start)
        list_item = _LIST_ITEM.match(line)
        # Nested bullets can describe conflicting actions even after a full sentence.
        if (raw.startswith(("    ", "\t")) and not (in_list and list_item)
                and (not adjacent or previous_line.endswith((".", "!", "?")))):
            continue
        # A path marked up as inline code can be the object of a prose directive.
        without_inline_paths = _INLINE_HTML_PATH.sub(lambda match: " " * len(match[0]), line)
        if opener := _HTML_CODE_START.search(_prose(without_inline_paths)):
            closer = re.compile(rf"</{opener[1]}\s*>", re.I)
            if not closer.search(line, opener.end()):
                html_end = closer
            continue
        if line.startswith("#") or _EXAMPLE_HEADING.fullmatch(line):
            heading = line.lstrip("# ")
            in_example_section = bool(_EXAMPLE_HEADING.fullmatch(heading) or _EXAMPLE_BLOCK.fullmatch(heading))
            in_example_list = False
            in_list = False
            continue
        if _EXAMPLE_BLOCK.fullmatch(line):
            in_example_list = True
            continue
        if not line or (in_example_list and (list_item or raw[0].isspace())):
            continue
        in_example_list = False
        if in_example_section or _EXAMPLE_PREFIX.match(line):
            continue
        if adjacent and not list_item:
            blocks[-1] = (blocks[-1][0], offset)
        else:
            blocks.append((start, offset))
        if list_item or not raw[0].isspace():
            in_list = bool(list_item)
        previous_line = line

    ranges = []
    for start, end in blocks:
        block = encoded[start:end].decode()
        char_offset, byte_offset = 0, start
        for left, right in sentence_ranges(block):
            byte_start = byte_offset + len(block[char_offset:left].encode())
            byte_offset = byte_start + len(block[left:right].encode())
            ranges.append((byte_start, byte_offset))
            char_offset = right
    return tuple(ranges)


def _looks_like_file(path: str, known_paths: frozenset[str]) -> bool:
    if "/" in path or path.startswith(".") or path in known_paths:
        return True
    suffix = PurePosixPath(path).suffix
    return bool(suffix) and (suffix[1:].lower() in _FILE_SUFFIXES
                             or not all(part.isidentifier() for part in path.split(".")))


def _product_literal(match: re.Match[str], excluded: frozenset[str], known_paths: frozenset[str],
                     *, explicit_file: bool = False) -> str:
    path = match["quoted"] or match["bare"]
    parts = path.split("/")
    leaf = parts[-1].lower()
    if (not frame_source_path_allowed(path) or any(part.lower() in _EXCLUDED_PARTS for part in parts)
            or leaf in {"conftest.py", "task.md"} or leaf.startswith(("test_", "test."))
            or re.search(r"(?:[_.-](?:test|spec))\.[^.]+$", leaf) or path in excluded):
        return ""
    if not explicit_file and not _looks_like_file(path, known_paths):
        return ""
    return path


def _prose(text: str) -> str:
    """Mask literals while preserving offsets into the directive."""
    return _QUOTED_TEXT.sub(lambda match: "\0" * len(match[0]), text)


def explicitly_read_only(brief: str, known_paths: Collection[str] = ()) -> bool:
    """Recognize a no-edit instruction or a complete request to inspect and report."""
    instruction = " ".join(brief.split())
    if _SYMBOL_LOOKUP.fullmatch(instruction):
        return True
    inspection = _INSPECTION.fullmatch(instruction)
    if inspection:
        # A delegation qualifier describes how to inspect its declared inputs.
        # Free-form action text and report destinations cannot supply an input.
        if inspection["delegation"] and known_paths and _DECLARED_SOURCES.fullmatch(inspection["sources"]):
            return True
        sources = re.split(r"\s*,\s*(?:(?:and|then)\s+)?|\s+(?:and|then)\s+",
                           inspection["sources"], flags=re.I)
        paths = [_READ_INPUT.fullmatch(source) for source in sources]
        if (all(path and (path["quoted"] or path["bare"]) in known_paths for path in paths)
                and (inspection["delegation"] or inspection["report"] or all(path["reader"] for path in paths))):
            return True
    encoded = brief.encode()
    read_only = False
    for start, end in _eligible_offsets(brief, encoded):
        prose = " ".join(_prose(encoded[start:end].decode()).split())
        prose = _LIST_ITEM.sub("", prose, count=1)
        if _CHANGE_REQUEST.search(prose):
            return False
        if (_READ_ONLY.fullmatch(prose) and not _CONDITIONAL.search(prose)
                and not _OPTIONAL_OR_EXAMPLE.search(prose)):
            read_only = True
    return read_only


def unchanged_after_verification(brief: str, known_paths: Collection[str]) -> bool:
    """Recognize inspection and optional repair briefs whose verification requires current receipts."""
    clauses = re.split(r"(?:\s*[,;]\s*(?:(?:and|then)\s+)?|\s+(?:and|then)\s+|[.!?]\s+)",
                       brief.strip().rstrip(".!?"), flags=re.I)
    inspection_seen = conditional = verification = False
    for clause in clauses:
        clause = re.sub(r"^please\s+", "", clause.strip(), flags=re.I)
        if re.fullmatch(r"(?:fix|repair|correct|update|change)\s+(?:`[\w./-]+`|[\w./-]+)"
                        r"\s+(?:if|as)\s+(?:needed|necessary|required)", clause, re.I):
            conditional = True
        elif re.fullmatch(r"(?:(?:(?:verify|check)\s+(?:with|using)\s+|run\s+)"
                          r"(?:the\s+)?(?:public\s+|visible\s+)?(?:tests?|checks?|run_tests|pytest)"
                          r"|(?:verify|check)\s+(?:its|their|the)\s+"
                          r"(?:assertions?|conditions?|invariants?|results?|values?|outputs?))", clause, re.I):
            verification = True
        else:
            inspection = re.fullmatch(r"(?:inspect|read|review|examine)\s+(.+)", clause, re.I)
            if not inspection:
                return False
            subject = inspection[1]
            if subject not in known_paths and not re.fullmatch(
                    r"(?:the\s+)?(?:requested\s+)?(?:shell\s+|test\s+|check\s+)?"
                    r"(?:inputs?|outputs?|results?|files?|sources?)", subject, re.I):
                literal = _READ_INPUT.fullmatch(subject)
                if not literal or (literal["quoted"] or literal["bare"]) not in known_paths:
                    return False
            inspection_seen = True
    return (inspection_seen or conditional) and verification


def _path_mentions(text: str) -> set[str]:
    literals = {match[0] for match in _PATH_MENTION.finditer(text)}
    return {str(PurePosixPath(path)) for path in literals | {name.rstrip(".") for name in literals}
            if path.strip(".")}


def _conflicting_paths(sentences: Sequence[str], known: frozenset[str]) -> set[str] | None:
    """Find paths mentioned with conflicting actions, including in later sentences."""
    paths = set()
    for sentence in sentences:
        prose = _prose(sentence)
        actions = tuple(_CONFLICTING_ACTION.finditer(prose))
        if not actions:
            continue
        # A missing or indirect object could refer to any previously named file.
        for action in actions:
            target = _CONFLICTING_TARGET.match(sentence, action.end())
            if not target or not _looks_like_file((target["quoted"] or target["bare"]).rstrip("."), known):
                return None
        paths.update(_path_mentions(sentence))
    return paths


def _conflicts(path: str, mentions: set[str]) -> bool:
    literal = PurePosixPath(path)
    return (path in mentions or literal.name in mentions
            or any(str(parent) in mentions for parent in literal.parents))


def _runtime_outputs(sentences: Sequence[str], changes: Sequence[Change], known: frozenset[str]) -> set[str]:
    """Exclude paths that may be written by the program during execution."""
    paths = {change.path for change in changes}
    outputs = set()
    for sentence in sentences:
        sentence = sentence.lstrip()
        prose = _prose(sentence)
        if not _RUNTIME.search(prose):
            continue
        actions = tuple(_RUNTIME_WRITE.finditer(prose))
        directive = _DIRECTIVE.match(sentence)
        if (len(actions) > 1 and directive and actions[0].start() == directive.start("verb")
                and _FILE_PURPOSE.match(sentence, directive.end())):
            # The leading edit changes the writer. Its purpose names the output.
            actions = actions[1:]
        for action in actions:
            target = _CONFLICTING_TARGET.match(sentence, action.end())
            if target and _looks_like_file((target["quoted"] or target["bare"]).rstrip("."), known):
                mentions = _path_mentions(sentence[action.end():])
                outputs.update(path for path in paths if _conflicts(path, mentions))
                continue
            label = _FILE_LABEL.match(prose, action.end())
            if label:
                matches = {path for path in known | paths
                           if PurePosixPath(path).stem.lower() == label["label"].lower()}
                if matches:
                    outputs.update(matches)
                    continue
            # An indirect or unresolved target could refer to any bound output.
            return paths
    return outputs


def _has_alternative_target(tail: str, known_paths: frozenset[str]) -> bool:
    prose = _prose(tail)
    purpose = _PURPOSE.search(prose)
    for alternative in _ALTERNATIVE.finditer(prose):
        if purpose is None or alternative.start() < purpose.end():
            return True
        option = tail[alternative.end():].lstrip()
        path = _PATH_OPTION.match(option)
        if _DIRECTIVE.match(option) or (path and _looks_like_file(path["quoted"] or path["bare"], known_paths)):
            return True
    return False


def _optional_directive(tail: str) -> bool:
    prose = _prose(tail)
    condition = _CONDITIONAL.search(prose)
    purpose = _PURPOSE.search(prose)
    # An explicit input predicate can constrain the new behavior. Other
    # conditions may make the edit itself optional.
    return bool(_OPTIONAL_OR_EXAMPLE.search(prose) or (condition and (
        purpose is None or condition.start() < purpose.end()
        or not _RUNTIME_CONDITION.fullmatch(prose[condition.end():])
    )))


def _directives(text: str, known: frozenset[str]) -> tuple[str, ...]:
    """Split conjunctions that introduce another explicit file directive."""
    start = 0
    directives = []
    for conjunction in _AND.finditer(_prose(text)):
        next_directive = _DIRECTIVE.match(text, conjunction.end())
        if next_directive is None:
            continue
        literal = next_directive["quoted"] or next_directive["bare"]
        if not next_directive["file"] and not _looks_like_file(literal, known):
            continue
        preceding = text[start:conjunction.start()]
        match = _DIRECTIVE.match(preceding)
        if match is None:
            break
        tail = preceding[match.end():]
        if _optional_directive(tail) or _has_alternative_target(tail, known):
            break
        if _FILE_PURPOSE.match(tail):
            # A coordinated creation inside a purpose may describe runtime output.
            # Otherwise require a separate code behavior and a boundary to split it.
            if (next_directive["verb"].lower() == "create"
                    or not _CODE_PURPOSE.match(text, next_directive.end())
                    or not (conjunction[0].startswith(",") or _RETURN_VALUE.fullmatch(_prose(tail)))):
                continue
        directives.append(preceding)
        start = conjunction.end()
    return (*directives, text[start:])


def _bind_directive(text: str, clause_id: str, span: SourceSpan, excluded: frozenset[str],
                    known: frozenset[str]) -> tuple[Change, ...] | None:
    """Bind file operations, with None denoting a behavior clause."""
    match = _DIRECTIVE.match(text)
    if match is None:
        return None
    operation = "create" if match["verb"].lower() == "create" else "modify"
    path = _product_literal(match, excluded, known, explicit_file=bool(match["file"]))
    if not path:
        literal = match["quoted"] or match["bare"]
        return None if not match["file"] and "." in literal and not _looks_like_file(literal, known) else ()
    tail = text[match.end():]
    paths = [path]
    while extra := _ADDITIONAL_PATH.match(tail):
        extra_path = _product_literal(extra, excluded, known)
        if not match["both"] or not extra_path:
            return None
        paths.append(extra_path)
        tail = tail[extra.end():]
    # A path followed by a noun can qualify the object instead of naming it.
    if (tail.strip() and not _FILE_PURPOSE.match(tail)
            or _optional_directive(tail) or _has_alternative_target(tail, known)):
        return None
    return tuple(Change(clause_id, span, operation, path) for path in dict.fromkeys(paths))


def _leading_edit(text: str, known: frozenset[str], confirm: Callable[[str, str, bool], bool]) -> str:
    """A complete file command can precede an independent behavior, even without a second file."""
    first = _DIRECTIVE.match(text)
    if not first or first["both"] or first["verb"].lower() == "create":
        return ""
    path = first["quoted"] or first["bare"]
    if path not in known or not _looks_like_file(path, frozenset()) or "new" in (first["file"] or "").lower():
        return ""
    join = _AND.match(text, first.end())
    second = _SYMBOL_EDIT.match(text, join.end()) if join else None
    if not second:
        return ""
    target = second["target"]
    name = target.strip("`")
    purpose = _BEHAVIOR_PURPOSE.fullmatch(text, second.end())
    if (not name.isidentifier() or name.startswith("_") or name in known
            or not purpose or _RUNTIME.search(purpose["object"]) or _QUALIFIED_PURPOSE.search(purpose["object"])
            or not confirm(path, name, target.startswith("`") and not second["label"])):
        return ""
    return text[:first.end()]


def compile_contract(brief: str, *, excluded_paths: Sequence[str] = (),
                     known_paths: Sequence[str] = (),
                     independent_edit: Callable[[str, str, bool], bool] | None = None) -> Contract:
    """Bind literal operations using exact parent paths to disambiguate names."""
    encoded = brief.encode()
    changes, behavior = [], []
    prose = _eligible_offsets(brief, encoded)
    excluded = frozenset(excluded_paths)
    known = frozenset(known_paths)
    sentences = [_INLINE_HTML_PATH.sub(r"`\1`", encoded[start:end].decode()) for start, end in prose]
    conflicting = _conflicting_paths(sentences, known)
    # A separate alternative can replace more than one preceding directive.
    alternative_end = max((end for (_, end), sentence in zip(prose, sentences)
                           if _SENTENCE_ALTERNATIVE.match(sentence)), default=0)
    for clause in extract_obligations(brief, require_source_spans=True):
        if clause.unmappable or len(clause.source_spans) != 1:
            continue
        span = clause.source_spans[0]
        # Indented continuation text can name a conflicting path. It may
        # also contain verbatim examples, so it cannot introduce a binding.
        line_start = max(encoded.rfind(b"\n", 0, span.start_byte), encoded.rfind(b"\r", 0, span.start_byte)) + 1
        if encoded.startswith((b"    ", b"\t"), line_start):
            continue
        sentence = next(((start, end) for start, end in prose if start <= span.start_byte < span.end_byte <= end), None)
        if sentence is None:
            continue
        sentence_start, sentence_end = sentence
        text = " ".join(encoded[span.start_byte:span.end_byte].decode().split())
        if text != clause.text or _EXAMPLE_PREFIX.match(text):
            continue
        # A split fragment can be subordinate to an example or a condition.
        previous, _, prefix = encoded[sentence_start:span.start_byte].decode().rpartition(";")
        previous = _prose(previous)
        if (_CONDITIONAL.search(previous) or _OPTIONAL_OR_EXAMPLE.search(previous)
                or _ALTERNATIVE.search(previous)
                or not re.fullmatch(rf"\s*(?:{_LIST_MARKER}\s*)?", prefix)):
            continue
        # The obligation extractor works line by line. A wrapped suffix can
        # qualify the edit, so bind only complete clauses.
        suffix = encoded[span.end_byte:sentence_end].lstrip()
        if not suffix.startswith(b";") and suffix.rstrip(b" \t\r\n.!?"):
            continue
        has_behavior = False
        question = suffix.rstrip().endswith(b"?")
        alternative = _SEMICOLON_ALTERNATIVE.search(_prose(suffix.decode()))
        for directive in _directives(text, known):
            bound = _bind_directive(directive, clause.id, span, excluded, known)
            if bound is None:
                has_behavior = True
                # Only submission coverage has the original editable sources. Keep the
                # complete behavior and its identity, and never split subordinate prose.
                if (independent_edit is None or directive != text or len(brief) > MAX_OBLIGATION_TEXT
                        or encoded[:span.start_byte].strip() or encoded[span.end_byte:].strip() not in (b"", b".")):
                    continue
                original_text = encoded[span.start_byte:span.end_byte].decode()
                if "\n" in original_text or "\r" in original_text:
                    continue
                first = _leading_edit(original_text, known, independent_edit)
                if not first:
                    continue
                first_span = replace(span, end_byte=span.start_byte + len(first.encode()))
                bound = _bind_directive(first, clause.id, first_span, excluded, known)
            if bound and conflicting is not None and not (question or alternative or sentence_start < alternative_end):
                changes.extend(change for change in bound if not _conflicts(change.path, conflicting))
        if has_behavior:
            behavior.append((clause.id, text))
    outputs = _runtime_outputs(sentences, changes, known)
    changes = [change for change in changes if change.path not in outputs]
    return Contract("sha256:" + hashlib.sha256(encoded).hexdigest(), tuple(changes), tuple(behavior))


def normalized_sources(sources: SourceMap) -> dict[str, str | bytes | None]:
    """Canonicalize UTF-8 representation while keeping every byte and tombstone."""
    result = dict(sources)
    for path, source in result.items():
        if isinstance(source, bytes):
            try:
                result[path] = source.decode("utf-8")
            except UnicodeDecodeError:
                pass
    return result


@dataclass(frozen=True, slots=True)
class Assessment:
    contract_digest: str
    parent_digest: str
    candidate_digest: str
    covered: tuple[str, ...]
    outstanding: tuple[Change, ...]
    unchanged: tuple[Change, ...]
    files_changed: bool
    check_only_changes: bool = False

    @property
    def binding(self) -> tuple[str, str, str]:
        return self.contract_digest, self.parent_digest, self.candidate_digest

    def evidence(self) -> dict[str, object]:
        return {"contract_digest": self.contract_digest, "parent_digest": self.parent_digest,
                "candidate_digest": self.candidate_digest, "covered_ids": self.covered,
                "outstanding_ids": tuple(dict.fromkeys(change.id for change in self.outstanding))}


def assess(contract: Contract, parent: SourceMap, candidate: SourceMap, *,
           check_outputs: Mapping[str, str | None] | None = None) -> Assessment:
    """Compare the net file operations. A footprint says nothing about behavior."""
    from kernel_done_is_submit_authority import artifact_digest

    before, after = normalized_sources(parent), normalized_sources(candidate)
    changed_paths = {path for path in before.keys() | after.keys() if before.get(path) != after.get(path)}
    has_delta = bool(changed_paths)
    # The seal binds the real candidate, including delivered check outputs.
    # Only its change credits depend on which bytes came from the check.
    if check_outputs:
        for path in changed_paths.intersection(check_outputs):
            value = after.get(path)
            data = value.encode("utf-8") if isinstance(value, str) else value
            if (hashlib.sha256(data).hexdigest() if data is not None else None) == check_outputs[path]:
                changed_paths.remove(path)
    covered, outstanding = [], []
    for change in contract.changes:
        old, new = before.get(change.path), after.get(change.path)
        if change.operation == "modify":
            satisfied = new is not None and old != new
        elif change.operation == "create":
            satisfied = old is None and new is not None
        else:
            continue
        if satisfied and change.path in changed_paths:
            covered.append(change.id)
        else:
            outstanding.append(change)
    open_ids = {change.id for change in outstanding}
    return Assessment(
        contract.digest, artifact_digest(before), artifact_digest(after),
        tuple(clause for clause in dict.fromkeys(covered) if clause not in open_ids), tuple(outstanding),
        tuple(change for change in outstanding if change.path not in changed_paths),
        bool(changed_paths), has_delta and not changed_paths,
    )


def describe_changes(changes: Sequence[Change]) -> str:
    return "\n".join(f"- {change.id} {change.description()} "
                     f"({change.span.source_id} bytes {change.span.start_byte}:{change.span.end_byte})"
                     for change in changes)


def source_paths(root: Path) -> set[str]:
    """Inventory ordinary workspace files using the workcopy exclusions."""
    def fail(error: OSError) -> None:
        raise error

    paths = set()
    for directory, dirs, files in os.walk(root, onerror=fail):
        here = Path(directory)
        dirs[:] = [name for name in dirs if name != ".test-tmp" and not _ignored(name, True, here.name)]
        for name in files:
            path = here / name
            if not _ignored(name, False) and not path.is_symlink() and path.is_file():
                paths.add(path.relative_to(root).as_posix())
    return paths


def read_sources(root: Path, paths: Sequence[str]) -> dict[str, bytes | None]:
    result = {}
    resolved = root.resolve(strict=True)
    for relative in paths:
        path = resolved / relative
        if not path.resolve().is_relative_to(resolved) or path.is_symlink():
            raise ValueError("candidate path is not an ordinary repository file")
        try:
            result[relative] = path.read_bytes() if stat.S_ISREG(path.stat().st_mode) else None
        except FileNotFoundError:
            result[relative] = None
    return result


@dataclass(frozen=True, slots=True)
class CoverageContext:
    contract: Contract
    parent_root: Path
    parent_paths: tuple[str, ...]
    snapshot: Callable[[], SourceMap]
    materialized_parent: Mapping[str, str] = field(default_factory=dict)
    allow_unchanged: bool = False
    unchanged_if_public_checks_pass: bool = False
    check_writes: CheckWrites | None = None
    private_paths: Callable[[], Collection[str]] | None = None

    def parent(self, candidate: SourceMap) -> SourceMap:
        paths = tuple(sorted(set(self.parent_paths) | candidate.keys()))
        original = read_sources(self.parent_root, paths)
        private = self.private_paths() if self.private_paths is not None else ()
        return {path: source if path in private else self.materialized_parent.get(path, source)
                for path, source in original.items()
                if source is not None or (path not in private and path in self.materialized_parent)}

    def assess(self, candidate: SourceMap | None = None, *, parent: SourceMap | None = None) -> Assessment:
        if self.check_writes is not None and self.check_writes.state.observation_lost:
            raise OSError("workspace changes from the declared check could not be verified")
        if candidate is None:
            candidate = self.snapshot()
        if parent is None:
            parent = self.parent(candidate)
        return assess(self.contract, parent, candidate,
                      check_outputs=self.check_writes.state.digests if self.check_writes is not None else None)


def witness_status(runtime: object) -> str:
    """Use only current host-executed witnesses for path-independent clauses."""
    from kernel_behavior_witness import current_case_results

    context = getattr(runtime, "_partial_done_coverage", None)
    clauses = context.contract.behavior_clauses if context is not None else ()
    if not clauses:
        return "not_applicable"
    results = current_case_results(runtime, (text for _, text in clauses))
    if "FAIL" in results:
        return "current_case_failed"
    if "PASS" in results:
        return "current_case_passed"
    return "unverified"
