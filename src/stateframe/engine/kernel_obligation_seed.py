"""Deterministic host-owned obligations extracted from a public task brief.

This module deliberately accepts only host material: the brief and the public
manifest's product-file entries.  It never inspects model output, private task
material, or the workspace.  The extractor is intentionally conservative about
problem-report prose and emits only bounded requirement clauses.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from heapq import merge
from itertools import chain
from keyword import iskeyword
from pathlib import PurePosixPath
from typing import Literal

from kernel_sentence_boundaries import sentence_ranges


MODE_ENV = "STATEFRAME_OBLIGATION_SEED"
LOSSLESS_MODE_ENV = "STATEFRAME_OBLIGATION_SEED_LOSSLESS"
OUTCOME_MILESTONES_ENV = "STATEFRAME_OUTCOME_MILESTONES"
SCHEMA = "stateframe-obligation/1"
PROVENANCE = "HOST_BRIEF"
MAX_OBLIGATION_TEXT = 400
MAX_OBLIGATIONS = 256
# Work records hold 512 steps; reserve one step for an explicit overflow record.
MAX_EXTRACTED_OCCURRENCES = 511
MAX_MENTIONED = 24
KINDS = ("behaviour", "constraint", "compat", "rename", "interface")
ObligationKind = Literal["behaviour", "constraint", "compat", "rename", "interface"]

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PATH = re.compile(r"(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.py")
_BACKTICK = re.compile(r"`([^`]+)`")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SOURCE_WORD = re.compile(r"\w+")
_BOUNDARY_RUN = re.compile(r"\w+|\W+")
_NAME_WORD = re.compile(r"[a-z0-9]+")
_LEGACY_TASK_METADATA_LABEL = re.compile(
    r"(?<![A-Za-z0-9_])(?:#{1,6}\s*)?(Title|Symptom|Focus)\s*:", re.IGNORECASE
)
_SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?]+|$)", re.MULTILINE)
_DIAGNOSTIC_LINE = re.compile(r"(?:^|\s)(?:at\s+)?[A-Za-z0-9_./-]+:\d+(?:\s+in\s+\w+)?\s*$",
                               re.IGNORECASE)
_REQUIREMENT = re.compile(
    r"\b(?:also|please|add(?:s|ed|ing)?|allow(?:s|ed|ing)?|accept(?:s|ed|ing)?|"
    r"apply|carry|change|continue|compute|copy|do\s+not|don't|ensure|expose|forward|"
    r"gain(?:s|ed|ing)?|handle|include(?:s|d|ing)?|keep|"
    r"leave|make|must|need(?:s|ed)?|preserve|promis(?:e|es|ed|ing)|reject|remain(?:s|ed)?|"
    r"restore|retain|return(?:s|ed|ing)?|should|still|sum|support|thread(?:s|ed|ing)?|"
    r"update|valid|without|work|default|normalize|own|rename|use|replace|avoid)\b",
    re.IGNORECASE,
)
_FILE_OPERATION = re.compile(r"\b(?:create|modify|edit|delete|remove|move|fix|set)\b", re.I)
_CLAUSE_BOUNDARY = re.compile(
    r"(?:;\s*|:\s+(?=(?:[`A-Za-z]|\d))|\s+(?=(?:without|while|still)\b)|"
    r",\s+(?=(?:while|without|still|also|so|reject|preserve|carry|accept|"
    r"include|allow|make|leave|remain|restore|rename|replace)\b)|"
    r"\s+(?=and\s+(?:keep|preserve|carry|reject|accept|include|allow|make|"
    r"leave|remain|restore|rename|replace|apply|expose|handle|retain|support|"
                    r"thread\w*|update|promis\w*|the\s+(?:cli|caller)|"
                    r"unknown|rows?\s+that|unsubscribed|should|must|do\s+not)\b))",
    re.IGNORECASE,
)
_SHIPPED_CLAUSE_BOUNDARY = re.compile(
    r"(?:;\s*|:\s*(?=(?:[`A-Za-z]|\d))|\s+(?=(?:without|while|still)\b)|"
    r",\s+(?=(?:while|without|still|also|so|reject|preserve|carry|accept|"
    r"include|allow|make|leave|remain|restore|rename|replace)\b)|"
    r"\s+(?=and\s+(?:keep|preserve|carry|reject|accept|include|allow|make|"
    r"leave|remain|restore|rename|replace|apply|expose|handle|retain|support|"
    r"thread\w*|update|promis\w*|the\s+(?:cli|caller)|"
    r"unknown|rows?\s+that|unsubscribed|should|must|do\s+not)\b))",
    re.IGNORECASE,
)
_LEGACY_CLAUSE_BOUNDARY = re.compile(
    r"(?:;\s*|:\s+(?=(?:[`A-Za-z]|\d))|"
    r",\s+(?=(?:while|without|still|also|reject|preserve|carry|accept|"
    r"include|allow|make|leave|remain|restore|rename|replace)\b)|"
    r"\s+(?=and\s+(?:keep|preserve|carry|reject|accept|include|allow|make|"
    r"leave|remain|restore|rename|replace|apply|expose|handle|retain|support|"
    r"thread\w*|update|promis\w*|the\s+(?:cli|caller)|unknown)\b)|"
    r"\s+(?=without\b)|\s+(?=still\b))",
    re.IGNORECASE,
)
_SHIPPED_LEGACY_CLAUSE_BOUNDARY = re.compile(
    r"(?:;\s*|:\s*(?=(?:[`A-Za-z]|\d))|"
    r",\s+(?=(?:while|without|still|also|reject|preserve|carry|accept|"
    r"include|allow|make|leave|remain|restore|rename|replace)\b)|"
    r"\s+(?=and\s+(?:keep|preserve|carry|reject|accept|include|allow|make|"
    r"leave|remain|restore|rename|replace|apply|expose|handle|retain|support|"
    r"thread\w*|update|promis\w*|the\s+(?:cli|caller)|unknown)\b)|"
    r"\s+(?=without\b)|\s+(?=still\b))",
    re.IGNORECASE,
)

_COMMON_WORDS = {
    "a", "an", "and", "as", "at", "be", "but", "by", "code", "current", "customer",
    "do", "existing", "for", "from", "has", "have", "in", "is", "it", "list", "make",
    "normal", "of", "on", "or", "out", "people", "request", "row", "same", "selected",
    "should", "must", "the", "their", "this", "to", "use", "was", "were", "when", "with", "work",
}
_FILE_ALIASES = {
    "model": "models.py", "models": "models.py", "api": "api.py", "service": "service.py",
    "parser": "parser.py", "merge": "merge.py", "cli": "cli.py", "caller": "cli.py",
    "delivery": "delivery.py", "pricing": "pricing.py", "discount": "discounts.py",
    "digest": "digest.py", "activity": "activity.py", "import": "importer.py",
    "importer": "importer.py", "validation": "validation.py", "stock": "stock.py",
    "signing": "signing.py", "response": "api.py", "responses": "api.py",
}
_SEMANTIC_FILES = {
    "request": ("api.py", "models.py", "service.py", "delivery.py"),
    "payload": ("models.py", "service.py", "delivery.py"),
    "retry": ("models.py", "service.py", "delivery.py"),
    "logging": ("api.py", "service.py", "delivery.py"),
    "response": ("api.py", "service.py"),
    "call": ("cli.py", "api.py", "service.py"),
}


def mode() -> str:
    """Return the strict host obligation-seed mode."""
    value = os.environ.get(MODE_ENV, "off").lower()
    if value not in {"off", "on"}:
        raise ValueError(f"{MODE_ENV} must be off or on")
    return value


def enabled() -> bool:
    return mode() == "on"


def lossless_mode() -> str:
    """Return the strict default-off source-identity seed mode."""
    value = os.environ.get(LOSSLESS_MODE_ENV, "off").lower()
    if value not in {"off", "on"}:
        raise ValueError(f"{LOSSLESS_MODE_ENV} must be off or on")
    return value


def lossless_enabled() -> bool:
    return lossless_mode() == "on"


def outcome_milestones_enabled() -> bool:
    return os.environ.get(OUTCOME_MILESTONES_ENV, "off").strip() == "on"


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def display_text(text: str) -> str:
    """Bound text for model-facing or report output.  Never use this for authority."""
    if len(text) <= MAX_OBLIGATION_TEXT:
        return text
    return text[: MAX_OBLIGATION_TEXT - 3] + "..."


# Compatibility name for any caller that still imports the old helper.
_bounded_text = display_text


def display_obligations(obligations: Sequence["Obligation"]) -> tuple[tuple["Obligation", ...], int]:
    """Return the first MAX_OBLIGATIONS obligations for display and the hidden count."""
    shown = tuple(obligations[:MAX_OBLIGATIONS])
    return shown, len(obligations) - len(shown)


def _bounded_list(values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, str):
        values = (values,)
    if not isinstance(values, Sequence):
        return ()
    result: list[str] = []
    for value in values:
        value = str(value).strip()
        if value and value not in result:
            result.append(value)
    return tuple(result[:MAX_MENTIONED])


@dataclass(frozen=True, slots=True)
class SourceSpan:
    """An immutable occurrence in an identified, hash-bound UTF-8 public source."""

    source_id: str
    source_sha256: str
    start_byte: int
    end_byte: int

    def __post_init__(self) -> None:
        if not isinstance(self.source_id, str) or not self.source_id.strip() or len(self.source_id) > 128:
            raise ValueError("source id must be nonempty and at most 128 characters")
        if not isinstance(self.source_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.source_sha256):
            raise ValueError("source hash must be a SHA-256 hex digest")
        if (type(self.start_byte) is not int or type(self.end_byte) is not int
                or not 0 <= self.start_byte < self.end_byte):
            raise ValueError("source span must have nonempty, nonnegative integer byte bounds")

    @property
    def id(self) -> str:
        identity = json.dumps([self.source_id, self.source_sha256, self.start_byte, self.end_byte],
                              ensure_ascii=False, separators=(",", ":"))
        return "span-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, object]:
        return {"id": self.id, "source_id": self.source_id, "source_sha256": self.source_sha256,
                "start_byte": self.start_byte, "end_byte": self.end_byte}


@dataclass(frozen=True, slots=True)
class Obligation:
    """One host-authored, still-open requirement from the public brief."""

    id: str
    text: str
    kind: ObligationKind
    mentioned_symbols: tuple[str, ...] = ()
    mentioned_files: tuple[str, ...] = ()
    status: str = "open"
    unmappable: bool = False
    source_label: str = ""
    source_spans: tuple[SourceSpan, ...] = ()
    overflow: bool = False

    def __post_init__(self) -> None:
        if not re.fullmatch(r"obl-[0-9]{1,4}", self.id):
            raise ValueError("obligation id must be a bounded host id")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("obligation text must be nonempty")
        if self.kind not in KINDS:
            raise ValueError("unknown obligation kind")
        if self.status != "open":
            raise ValueError("new obligations must be open")
        if type(self.unmappable) is not bool:
            raise ValueError("unmappable must be a boolean")
        if self.unmappable and self.source_label.lower() not in {"title", "symptom", "focus"}:
            raise ValueError("unmappable task metadata needs a Title, Symptom, or Focus source label")
        if lossless_enabled():
            if type(self.overflow) is not bool:
                raise ValueError("overflow must be a boolean")
            if (not isinstance(self.source_spans, tuple) or len(self.source_spans) > 1
                    or any(not isinstance(span, SourceSpan) for span in self.source_spans)):
                raise ValueError(
                    "an obligation carries at most one exact occurrence; repeated occurrences stay separate"
                )

    def to_dict(self) -> dict[str, object]:
        result = {
            "id": self.id,
            "text": self.text,
            "kind": self.kind,
            "mentioned_symbols": list(self.mentioned_symbols),
            "mentioned_files": list(self.mentioned_files),
            "status": self.status,
        }
        if self.unmappable:
            result.update({
                "unmappable": True,
                "source_label": self.source_label.lower(),
                "source_disposition": "advisory_unmappable",
            })
        if self.source_spans and lossless_enabled():
            result["source_span_ids"] = [span.id for span in self.source_spans]
            result["source_spans"] = [span.to_dict() for span in self.source_spans]
        if self.overflow and lossless_enabled():
            result["overflow"] = True
        return result

    as_dict = to_dict


def _overflow_obligation(used_ids: set[str]) -> Obligation:
    """Keep the dropped tail visible as unresolved, bounded host work."""
    for number in range(10_000):
        obligation_id = f"obl-{number:03d}"
        if obligation_id not in used_ids:
            break
    else:
        raise ValueError("unable to allocate a bounded overflow obligation id")
    text = (f"Unresolved extraction overflow: additional requirement occurrences were omitted after the "
            f"{MAX_EXTRACTED_OCCURRENCES} occurrence limit. Review the remaining brief before marking work complete.")
    return Obligation(
        id=obligation_id, text=text, kind="behaviour",
        overflow=True,
    )


class PublicBrief(str):
    """A string-compatible brief carrying only its public manifest context."""

    def __new__(cls, text: str, manifest: Mapping[str, object] | None = None):
        value = super().__new__(cls, text)
        value.manifest = public_manifest(manifest)
        return value

    manifest: dict[str, object]


def _manifest_files(manifest: object) -> list[tuple[str, str]]:
    if manifest is None:
        return []
    if hasattr(manifest, "to_dict") and callable(manifest.to_dict):
        try:
            manifest = manifest.to_dict()
        except (TypeError, ValueError):
            return []
    if not isinstance(manifest, Mapping):
        return []
    raw = manifest.get("files", ())
    entries: list[tuple[str, str]] = []
    if isinstance(raw, Mapping):
        raw = [{"path": path, **(payload if isinstance(payload, Mapping)
                                  else {"source": payload})}
               for path, payload in raw.items()]
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        path = item.get("path")
        source = item.get("source", item.get("src", ""))
        if isinstance(path, str) and path.strip():
            entries.append((path.replace("\\", "/"), source if isinstance(source, str) else ""))
    return entries


def public_manifest(manifest: object) -> dict[str, object]:
    """Copy only public manifest fields used by the extractor."""
    files = _manifest_files(manifest)
    if isinstance(manifest, _DeclaredManifest) and manifest.vocabulary.entries == tuple(files):
        return _DeclaredManifest(manifest.vocabulary)
    return {"files": [{"path": path, "source": source} for path, source in files]}


def public_manifest_for_owner(owner: object) -> dict[str, object]:
    """Project an owner's public task row without consulting private fields."""
    row = getattr(owner, "task_row", {})
    if not isinstance(row, Mapping):
        return {"files": []}
    vocabulary = DeclaredVocabulary(_manifest_files(row))
    try:
        owner._declared_intake_vocabulary = vocabulary
    except AttributeError:
        pass  # Standalone callers may have a slotted or immutable owner.
    return _DeclaredManifest(vocabulary)


def _normalized_brief(text: str) -> str:
    """Join wrapped public brief lines before clause analysis."""
    return re.sub(r"\s+", " ", text).strip()


def _sentence_chunks(text: str) -> list[str]:
    """Split prose while keeping references and their exact source text whole."""
    if not lossless_enabled():
        return _shipped_sentence_chunks(text)
    return [text[start:end] for start, end in sentence_ranges(text)]


def _shipped_sentence_chunks(text: str) -> list[str]:
    """Retain the shipped punctuation splitter while lossless mode is off."""
    chunks: list[str] = []
    start = 0
    in_backticks = False
    index = 0
    while index < len(text):
        char = text[index]
        if char == "`":
            in_backticks = not in_backticks
        elif not in_backticks and char in ".!?":
            if (char == "." and index > 0 and index + 1 < len(text)
                    and text[index - 1].isdigit() and text[index + 1].isdigit()):
                index += 1
                continue
            end = index + 1
            while end < len(text) and text[end] in ".!?":
                end += 1
            chunks.append(text[start:end])
            start = end
            index = end
            continue
        index += 1
    if text[start:].strip():
        chunks.append(text[start:])
    return chunks


def _clean_clause(value: str) -> str:
    # A punctuation boundary is not itself an obligation.  Remove the
    # boundary marker and the coordinating ``and`` while retaining meaningful
    # subordinate words such as ``while`` and ``without``.
    clause = value.strip()
    clause = re.sub(r"^[\s,:;]+", "", clause)
    clause = re.sub(r"^and\s+", "", clause, flags=re.IGNORECASE)
    return clause.rstrip(" \t,;.!?").strip()


def _surface_splits(clause: str) -> list[str]:
    """Split one shared predicate over a concrete model/parser/API/CLI list."""
    marker = re.search(r"\s+should\s+", clause, flags=re.IGNORECASE)
    if marker is None:
        return [clause]
    subjects = clause[:marker.start()].strip()
    body = clause[marker.end():].strip()
    subjects = re.sub(r"^the\s+", "", subjects, flags=re.IGNORECASE)
    if "," not in subjects or not body:
        return [clause]
    parts = [re.sub(r"^and\s+", "", item.strip(), flags=re.IGNORECASE)
             for item in re.split(r",\s*(?:and\s+)?|\s+and\s+", subjects)
             if item.strip()]
    known = {"model", "parser", "merge service", "normal api response", "api", "cli",
             "caller", "service"}
    if len(parts) < 3 or not all(item.lower() in known for item in parts):
        return [clause]
    return [f"{item} should {body}" for item in parts]


def _is_preamble(clause: str) -> bool:
    lower = clause.lower()
    if not re.search(r"\bneeds?\b", lower):
        return False
    action_words = ("add", "accept", "allow", "carry", "keep", "preserve", "reject",
                    "return", "thread", "remain", "must", "should", "without")
    return not any(re.search(r"\b" + word + r"\b", lower) for word in action_words)


def _candidate_clauses(text: str, *, exact_source: bool = False) -> list[str]:
    normalized = _normalized_brief(text)
    candidates: list[str] = []
    boundary_pattern = _CLAUSE_BOUNDARY if lossless_enabled() else _SHIPPED_CLAUSE_BOUNDARY
    sentences = ([normalized[start:end] for start, end in sentence_ranges(normalized, split_semicolons=True)]
                 if exact_source else _sentence_chunks(normalized))
    for raw in sentences:
        if (_DIAGNOSTIC_LINE.search(raw.strip())
                or raw.strip().lower().startswith(("at ", "keyerror"))):
            continue
        local_boundaries = [] if exact_source else [match.start() for match in boundary_pattern.finditer(raw)]
        points = [0, *local_boundaries, len(raw)]
        merged: list[str] = []
        raw_parts = [raw[left:right] for left, right in zip(points, points[1:])]
        for raw_part in raw_parts:
            clause = _clean_clause(raw_part)
            if not clause or not (_REQUIREMENT.search(clause) or exact_source and _FILE_OPERATION.search(clause)):
                continue
            lower = clause.lower()
            previous = merged[-1] if merged else ""
            previous_lower = previous.lower()
            # Colon fragments that complete the preceding request belong to
            # that clause.  A surface list remains independently splittable.
            if (previous and raw_part.lstrip().startswith(":")
                    and _surface_splits(clause) == [clause]):
                merged[-1] = previous.rstrip() + ": " + clause
            elif (previous and raw_part.lstrip().lower().startswith("and ")
                  and (("express" in previous_lower and lower.startswith("promis"))
                       or ("cli" in previous_lower and lower.startswith("without")))):
                merged[-1] = previous.rstrip() + " and " + clause
            elif (previous and lower.startswith("without ")
                  and "cli" in previous_lower):
                merged[-1] = previous.rstrip() + " " + clause
            elif (previous and lower.startswith("so keep ")
                  and ("still send" in previous_lower or "owner" in previous_lower)):
                merged[-1] = previous.rstrip() + ", " + clause
            elif (previous and lower.startswith(("so changing ", "without changing ",
                                                "also rounded "))):
                merged[-1] = previous.rstrip() + ", " + clause
            else:
                merged.append(clause)
        candidates.extend(item for clause in merged for item in _surface_splits(clause))
    if len(candidates) > 1:
        candidates = [item for item in candidates if not _is_preamble(item)]
    return [item for item in candidates if item.strip()]


def _legacy_candidate_clauses(text: str) -> list[str]:
    """Keep the pre-seed punctuation-boundary extraction outside the opt-in lane."""
    normalized = _normalized_brief(text)
    result: list[str] = []
    if lossless_enabled():
        sentence_chunks = [normalized[start:end] for start, end in sentence_ranges(normalized)]
        boundary_pattern = _LEGACY_CLAUSE_BOUNDARY
    else:
        sentence_chunks = [match.group(0) for match in _SENTENCE.finditer(normalized)]
        boundary_pattern = _SHIPPED_LEGACY_CLAUSE_BOUNDARY
    for sentence in sentence_chunks:
        raw = sentence.strip()
        if (_DIAGNOSTIC_LINE.search(raw)
                or raw.lower().startswith(("at ", "keyerror"))):
            continue
        points = [0, *[item.start() for item in boundary_pattern.finditer(raw)], len(raw)]
        for left, right in zip(points, points[1:]):
            clause = raw[left:right].strip()
            if clause and _REQUIREMENT.search(clause):
                result.append(clause)
    return result


def _candidate_spans(text: str) -> list[tuple[int, int]]:
    """Compatibility view with real character offsets, including repeated clauses."""
    if not lossless_enabled():
        return [(0, len(clause)) for clause in _candidate_clauses(text)]
    return [(start, end) for _clause, start, end in _clause_occurrences(text, _candidate_clauses(text))]


def _clause_occurrences(text: str, clauses: Sequence[str]) -> list[tuple[str, int, int]]:
    """Map normalized clauses back to source; derived clauses retain their parent.

    Surface projections can synthesize text (e.g. a shared predicate over a
    subject list). Such a clause cites the whole exact parent span rather than
    pretending its generated words were contiguous in the source.
    """
    chars: list[str] = []
    locations: list[int] = []
    for index, char in enumerate(text):
        if char.isspace():
            if not chars or chars[-1] == " ":
                continue
            char = " "
        chars.append(char)
        locations.append(index)
    normalized = "".join(chars)
    result: list[tuple[str, int, int]] = []
    cursor = 0
    for clause in clauses:
        start = normalized.find(clause, cursor)
        if start < 0:
            result.append((clause, 0, len(text)))
        else:
            end = start + len(clause)
            result.append((clause, locations[start], locations[end - 1] + 1))
            cursor = end
    return result


def name_words(text: str) -> list[str]:
    """The front door's word projection for names and referents."""
    return _NAME_WORD.findall(text.lower())


class DeclaredVocabulary:
    """The immutable declaration basis shared by the two intake consumers."""

    def __init__(self, entries: Sequence[tuple[str, str]]) -> None:
        self.entries = tuple(entries)
        self._names: dict[str, tuple[str, str]] = {}

    def name(self, path: str) -> tuple[str, str]:
        """Return the declared basename and stem, preserving their case."""
        if path not in self._names:
            parsed = PurePosixPath(path)
            self._names[path] = parsed.name, parsed.stem
        return self._names[path]


class _DeclaredManifest(dict):
    def __init__(self, vocabulary: DeclaredVocabulary) -> None:
        super().__init__(files=[{"path": path, "source": source}
                                for path, source in vocabulary.entries])
        self.vocabulary = vocabulary


def _manifest_vocabulary(manifest: object) -> DeclaredVocabulary:
    files = _manifest_files(manifest)
    if isinstance(manifest, _DeclaredManifest) and manifest.vocabulary.entries == tuple(files):
        return manifest.vocabulary
    return DeclaredVocabulary(files)


@dataclass(frozen=True, slots=True)
class _Clause:
    text: str
    label: str | None
    quoted: tuple[str, ...]
    words: tuple[str, ...]

    @classmethod
    def read(cls, text: str, label: str | None) -> _Clause:
        quoted = tuple(chain.from_iterable(_WORD.findall(raw) for raw in _BACKTICK.findall(text)))
        words = tuple(token.lower() for token in _WORD.findall(text)
                      if token.lower() not in _COMMON_WORDS and not iskeyword(token))
        return cls(text, label, quoted, words)


# Postings retain the first MAX_MENTIONED distinct display paths. Any later
# path would already be preceded by a full result from that posting alone.
_Posting = dict[str, int]


def _post(posting: _Posting, path: str, position: int) -> None:
    if len(posting) < MAX_MENTIONED:
        posting.setdefault(path, position)


class _AliasIndex:
    """Index aliases by word/nonword runs, including punctuated file names."""

    def __init__(self) -> None:
        self.children: dict[str, _AliasIndex] = {}
        self.posting: _Posting = {}

    def add(self, alias: str, path: str, position: int) -> None:
        node = self
        for run in _BOUNDARY_RUN.findall(alias):
            child = node.children.get(run)
            if child is None:
                child = node.children[run] = _AliasIndex()
            node = child
        _post(node.posting, path, position)

    def matches(self, runs: Sequence[str]) -> list[_Posting]:
        result = []
        for start, run in enumerate(runs):
            if start == 0 and not (run[0].isalnum() or run[0] == "_"):
                continue  # No leading word boundary.
            node = self
            for end in range(start, len(runs)):
                part = runs[end]
                node = node.children.get(part)
                if node is None:
                    break
                if node.posting and (end < len(runs) - 1 or part[-1].isalnum() or part[-1] == "_"):
                    result.append(node.posting)
        if self.posting and any(run[0].isalnum() or run[0] == "_" for run in runs):
            result.append(self.posting)  # An empty pathlib stem matches \b\b.
        return result


class _ObligationVocabulary:
    def __init__(self, files: DeclaredVocabulary, clauses: Sequence[_Clause]) -> None:
        self.paths: list[str] = []
        self.aliases = _AliasIndex()
        self.explicit: dict[str, _Posting] = {}
        self.basenames: dict[str, _Posting] = {}
        self.members: dict[str, _Posting] = {}
        self.variants: dict[str, dict[str, None]] = {}
        terms = {token for clause in clauses for token in clause.words}
        membership = terms | {token.lower() for clause in clauses for token in clause.quoted}
        special: dict[str, set[str]] = {}
        for alias, name in _FILE_ALIASES.items():
            special.setdefault(name, set()).add(alias)
        for position, (path, source) in enumerate(files.entries):
            basename, stem = files.name(path)
            has_suffix = stem != basename
            basename = basename.lower()
            # Lowercase before removing the suffix, as pathlib did when given
            # the lowercased path. A Greek sigma can depend on the extension.
            stem = basename.rpartition(".")[0] if has_suffix else basename
            display = path.strip()
            self.paths.append(display)
            for alias in {stem, basename} | special.get(basename, set()):
                self.aliases.add(alias, display, position)
            _post(self.explicit.setdefault(path.lower(), {}), display, position)
            _post(self.basenames.setdefault(basename, {}), display, position)
            self._index_source(source, terms, membership, display, position)

    def _index_source(self, source: str, terms: set[str], membership: set[str],
                      path: str, position: int) -> None:
        for word in _SOURCE_WORD.findall(source):
            lowered = word.lower()
            if word.isascii():
                tokens = (word.lstrip("0123456789"),)
                members = (lowered,)
            else:
                # Legacy symbol discovery used ASCII identifiers, while file
                # matching used Unicode word boundaries on the lowercased text.
                tokens = _WORD.findall(word)
                members = _SOURCE_WORD.findall(lowered)
            for token in tokens:
                if len(token) >= 2 and not iskeyword(token) and token.lower() in terms:
                    variants = self.variants.setdefault(token.lower(), {})
                    if len(variants) < MAX_MENTIONED:
                        variants[token] = None
            for member in members:
                if member in membership:
                    _post(self.members.setdefault(member, {}), path, position)

    def symbols(self, clause: _Clause) -> tuple[str, ...]:
        found: dict[str, None] = {}
        variants = chain.from_iterable(self.variants.get(word, ()) for word in clause.words)
        for symbol in chain(clause.quoted, variants):
            found[symbol] = None
            if len(found) >= MAX_MENTIONED:
                break
        return tuple(found)

    def files(self, clause: _Clause, symbols: Sequence[str]) -> tuple[str, ...]:
        lower = clause.text.lower()
        runs = _BOUNDARY_RUN.findall(lower)
        hits = self.aliases.matches(runs)
        hits.extend(self.explicit.get(path.lower(), {}) for path in _PATH.findall(clause.text))
        hits.extend(self.members.get(symbol.lower(), {}) for symbol in symbols)
        primary = merge(*(posting.values() for posting in hits))
        clause_terms = set(runs)
        semantic = (
            merge(*(self.basenames.get(target, {}).values() for target in targets))
            for term, targets in _SEMANTIC_FILES.items() if term in clause_terms
        )
        tail = range(len(self.paths)) if "end-to-end" in lower else ()
        selected: dict[str, None] = {}
        for position in chain(primary, *semantic, tail):
            selected[self.paths[position]] = None
            if len(selected) >= MAX_MENTIONED:
                break
        return tuple(selected)


def _kind(clause: str) -> ObligationKind:
    lower = clause.lower()
    if ("rename" in lower or "moving from" in lower or "end-to-end" in lower
            or "word \"owner\"" in lower):
        return "rename"
    if ("compat" in lower or "existing integration" in lower or "old name" in lower
            or "still send" in lower or "alias" in lower or "without breaking" in lower):
        return "compat"
    if ("without " in lower or "keep " in lower or "preserve" in lower
            or "remain" in lower or "do not" in lower or "don't" in lower
            or "leave " in lower or "erase" in lower or "default" in lower):
        return "constraint"
    if ("response" in lower or "request" in lower or "field" in lower
            or "api" in lower or "cli" in lower or "input" in lower
            or "call" in lower or "option" in lower):
        return "interface"
    return "behaviour"


def _public_test_runner_clause(clause: str) -> bool:
    """Keep public commands about tests distinct from implementation test work."""
    if re.match(
            r"\s*(?:add|write|create|include|provide|implement|extend)\s+"
            r"(?:(?:a|an|the)\s+)?"
            r"(?:(?:unit|integration|regression|acceptance|smoke|automated)\s+)*"
            r"tests?\b", clause, re.IGNORECASE):
        return False
    return bool(re.search(
        r"\b(?:cli|command|option|endpoint|api)\b.{0,80}"
        r"\b(?:run|execute|launch|start|list|show|display|view|inspect|search|filter|find|"
        r"export|report)\w*\b.{0,40}\b(?:tests?|pytest|test\s+suite)\b",
        clause, re.IGNORECASE,
    ))


def extract_obligations(brief: str, manifest: object = None, *,
                        source_id: str = "brief",
                        require_source_spans: bool = False) -> tuple[Obligation, ...]:
    """Extract stable obligations from host-provided public text and files."""
    if not isinstance(brief, str):
        raise TypeError("brief must be a string")
    if not (require_source_spans or lossless_enabled()):
        return _extract_legacy_obligations(brief, manifest)
    result: list[Obligation] = []
    # TASK.md labels describe the task, but cannot be mapped to a concrete
    # observable by themselves. Preserve them as advisory work IDs so terminal
    # submissions can disclose them without turning them into host blockers.
    tagged_candidates: list[tuple[str, str | None, SourceSpan]] = []
    extract = _candidate_clauses if require_source_spans or enabled() else _legacy_candidate_clauses
    from kernel_requirements_ledger import (
        _MetadataPrefixState, _TASK_METADATA_MENTION, _task_metadata_label, _ticket_segments,
    )
    encoded = brief.encode("utf-8")
    source_hash = hashlib.sha256(encoded).hexdigest()
    prefix_state = _MetadataPrefixState()
    previous_field = False
    previous_end = 0
    overflow_found = False
    segments = _source_lines(brief) if require_source_spans else _ticket_segments(brief)
    for start_byte, end_byte, text in segments:
        raw_gap = encoded[previous_end:start_byte].decode("utf-8")
        gap = raw_gap.replace("\r\n", "\n").replace("\r", "\n")
        prefix_state.advance(raw_gap)
        label = _task_metadata_label(text, prefix_state=prefix_state)
        mentioned = bool(_TASK_METADATA_MENTION.search(text))
        continuation = previous_field and not re.search(r"\n\s*\n", gap)
        previous_field = mentioned or continuation
        previous_end = end_byte
        if mentioned or continuation:
            clauses = [" ".join(text.split())]
        else:
            clauses = _candidate_clauses(text, exact_source=True) if require_source_spans else extract(text)
        for clause, left, right in _clause_occurrences(text, clauses):
            if len(tagged_candidates) >= MAX_EXTRACTED_OCCURRENCES:
                overflow_found = True
                break
            origin = SourceSpan(source_id, source_hash,
                                start_byte + len(text[:left].encode("utf-8")),
                                start_byte + len(text[:right].encode("utf-8")))
            tagged_candidates.append((clause, label, origin))
        if overflow_found:
            break
        prefix_state.advance(text)
    clauses = [_Clause.read(text, label) for text, label, _ in tagged_candidates]
    vocabulary = _ObligationVocabulary(_manifest_vocabulary(manifest), clauses)
    for parsed, (clause, source_label, origin) in zip(clauses, tagged_candidates):
        symbols = vocabulary.symbols(parsed)
        mentioned_files = vocabulary.files(parsed, symbols)
        result.append(Obligation(
            id=f"obl-{len(result):03d}", text=clause, kind=_kind(clause),
            mentioned_symbols=symbols, mentioned_files=mentioned_files,
            unmappable=source_label is not None,
            source_label=source_label or "",
            source_spans=(origin,),
        ))
    if overflow_found:
        result.append(_overflow_obligation({item.id for item in result}))
    return tuple(result)


def _source_lines(brief: str):
    offset = 0
    for line in brief.splitlines(keepends=True):
        end = offset + len(line.encode("utf-8"))
        if line.strip():
            yield offset, end, line
        offset = end


def _extract_legacy_obligations(brief: str, manifest: object = None) -> tuple[Obligation, ...]:
    """Preserve the shipped seed's exact clauses until lossless mode is enabled."""
    result: list[Obligation] = []
    seen: set[str] = set()
    tagged_candidates: list[tuple[str, str | None]] = []
    extract = _candidate_clauses if enabled() else _legacy_candidate_clauses
    for line in brief.splitlines() or [brief]:
        label = _LEGACY_TASK_METADATA_LABEL.search(line)
        if label:
            clause = " ".join(line.split())
            if clause:
                tagged_candidates.append((clause, label.group(1).lower()))
            continue
        tagged_candidates.extend((clause, None) for clause in extract(line))
    clauses = []
    for clause, source_label in tagged_candidates:
        if not clause or clause in seen:
            continue
        seen.add(clause)
        clauses.append(_Clause.read(clause, source_label))
    if not clauses:
        return ()
    vocabulary = _ObligationVocabulary(_manifest_vocabulary(manifest), clauses)
    for clause in clauses:
        symbols = vocabulary.symbols(clause)
        result.append(Obligation(
            id=f"obl-{len(result):03d}", text=clause.text, kind=_kind(clause.text),
            mentioned_symbols=symbols, mentioned_files=vocabulary.files(clause, symbols),
            unmappable=clause.label is not None,
            source_label=clause.label or "",
        ))
    return tuple(result)


def outcome_milestone_sources(brief: str) -> dict[str, str]:
    """Project a small, complete clause index from an eligible public brief."""
    if not brief or len(brief.encode("utf-8")) > 8192:
        return {}
    clauses = [row for row in extract_obligations(brief)
               if not row.unmappable]
    if not 2 <= len(clauses) <= 12:
        return {}
    normalized = " ".join(brief.split())
    if any(row.overflow or len(row.text) > MAX_OBLIGATION_TEXT
           or " ".join(row.text.split()) not in normalized for row in clauses):
        return {}
    # Check-only clauses and constraints support outcomes but do not qualify a
    # brief by themselves. Repeated occurrences count as one requested outcome.
    outcomes = {
        row.text for row in clauses
        if row.kind in {"behaviour", "interface", "rename"}
        # Test work is verification, even when it mentions a CLI/API. Count it
        # only when the clause explicitly asks for a user-callable test runner.
        and (not re.search(r"\b(?:tests?|lint|pytest)\b", row.text, re.IGNORECASE)
             or row.kind == "interface" and _public_test_runner_clause(row.text))
        and not re.match(r"\s*checks?\b", row.text, re.IGNORECASE)
    }
    return {row.id: row.text for row in clauses} if len(outcomes) >= 2 else {}


def _coerce_obligation(value: Obligation | Mapping[str, object]) -> Obligation:
    if isinstance(value, Obligation):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("obligations must contain Obligation values or mappings")
    origins: tuple[SourceSpan, ...] = ()
    overflow = False
    if lossless_enabled():
        origins = _coerce_source_spans(value.get("source_spans", ()))
        if "source_span_ids" in value and value["source_span_ids"] != [span.id for span in origins]:
            raise ValueError("source span references must match their exact origins")
        overflow = value.get("overflow", False)
        if type(overflow) is not bool:
            raise ValueError("overflow must be a boolean")
    return Obligation(
        id=str(value.get("id", "")), text=str(value.get("text", "")),
        kind=value.get("kind", "behaviour"),
        mentioned_symbols=_bounded_list(value.get("mentioned_symbols", ())),
        mentioned_files=_bounded_list(value.get("mentioned_files", ())),
        status=str(value.get("status", "open")),
        unmappable=value.get("unmappable", False) is True,
        source_label=str(value.get("source_label", "")),
        source_spans=origins,
        overflow=overflow,
    )


def _coerce_source_spans(value: object) -> tuple[SourceSpan, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)) or len(value) > 1:
        raise ValueError("source spans must contain at most one exact occurrence")
    result: list[SourceSpan] = []
    for row in value:
        if not isinstance(row, Mapping):
            raise ValueError("source spans must be mappings")
        span = SourceSpan(row.get("source_id"), row.get("source_sha256"),
                          row.get("start_byte"), row.get("end_byte"))
        if row.get("id") != span.id:
            raise ValueError("source span identity does not match its origin")
        result.append(span)
    return tuple(result)


def obligation_step_fields(obligation: Obligation | Mapping[str, object]) -> dict[str, object]:
    """Return host-owned metadata stored on the corresponding work step."""
    item = _coerce_obligation(obligation)
    fields = {
        "obligation_id": item.id,
        "provenance": PROVENANCE,
        "kind": item.kind,
        "mentioned_symbols": list(item.mentioned_symbols),
        "mentioned_files": list(item.mentioned_files),
        "source_text": display_text(item.text),
    }
    if len(item.text) > MAX_OBLIGATION_TEXT:
        fields["source_text_bounded"] = True
    if item.source_spans and lossless_enabled():
        # A compact, lossless reference keeps 32 ordinary open steps within the
        # existing render budget. Text already lives on the step; empty target
        # lists carry no information. Do not duplicate the hash or derived id.
        span = item.source_spans[0]
        digest = base64.urlsafe_b64encode(bytes.fromhex(span.source_sha256)).decode("ascii").rstrip("=")
        fields["origin"] = [span.source_id, digest, span.start_byte, span.end_byte]
        fields.pop("source_text")
        for key in ("mentioned_symbols", "mentioned_files"):
            if not fields[key]:
                fields.pop(key)
    if item.unmappable:
        fields.update({
            "source_label": item.source_label.lower(),
            "source_disposition": "advisory_unmappable",
        })
    if item.overflow and lossless_enabled():
        fields["overflow"] = True
    return fields


def source_span_from_fields(fields: Mapping[str, object]) -> SourceSpan | None:
    """Recover an exact origin from a serialized work step's compact reference."""
    if not lossless_enabled():
        return None
    value = fields.get("origin")
    if value is None:
        return None
    if (not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray))
            or len(value) != 4 or not isinstance(value[1], str)):
        raise ValueError("invalid compact source span")
    try:
        digest = base64.b64decode(value[1] + "=", altchars=b"-_", validate=True).hex()
    except ValueError as error:
        raise ValueError("invalid compact source hash") from error
    return SourceSpan(value[0], digest, value[2], value[3])


def host_seed_operations(obligations: Sequence[Obligation | Mapping[str, object]],
                         *, goal_id: str = "goal-0") -> list[dict[str, object]]:
    """Build the typed host operations used to add obligation steps."""
    if not lossless_enabled():
        result = []
        for value in obligations:
            item = _coerce_obligation(value)
            result.append({"op": "add_step", "goal_id": goal_id, "text": display_text(item.text),
                           "fields": obligation_step_fields(item)})
        return result

    selected: list[Obligation] = []
    overflow_item: Obligation | None = None
    for value in obligations:
        item = _coerce_obligation(value)
        if item.overflow:
            overflow_item = item
            if len(selected) >= MAX_EXTRACTED_OCCURRENCES:
                break
            continue
        if len(selected) >= MAX_EXTRACTED_OCCURRENCES:
            overflow_item = _overflow_obligation({selected_item.id for selected_item in selected})
            break
        selected.append(item)

    if overflow_item is not None:
        overflow_item = _overflow_obligation({item.id for item in selected})

    result = []
    for item in selected:
        # Work-record steps cap text at MAX_STEP_TEXT (== MAX_OBLIGATION_TEXT).
        # The full clause stays on the Obligation; the step carries a bounded copy.
        result.append({"op": "add_step", "goal_id": goal_id, "text": display_text(item.text),
                       "fields": obligation_step_fields(item)})
    if overflow_item is not None:
        result.append({"op": "add_step", "goal_id": goal_id, "text": display_text(overflow_item.text),
                       "fields": obligation_step_fields(overflow_item)})
    return result


def _state_mapping(state: object) -> Mapping[str, object] | None:
    if hasattr(state, "snapshot") and callable(state.snapshot):
        try:
            state = state.snapshot()
        except (TypeError, ValueError):
            return None
    if isinstance(state, Mapping) and isinstance(state.get("work_record"), Mapping):
        state = state["work_record"]
    return state if isinstance(state, Mapping) else None


def open_obligations(state: object) -> list[str]:
    """Return unresolved host obligation ids from a work-record state."""
    mapping = _state_mapping(state)
    if mapping is None:
        return []
    if "open_obligations" in mapping:
        values = mapping["open_obligations"]
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, Sequence) or isinstance(values, (bytes, bytearray)):
            return []
        return [ident for ident in _bounded_list(values)
                if ident not in {"done", "dropped", "closed"}]
    direct = mapping.get("obligations")
    if isinstance(direct, Mapping):
        result = []
        for ident, item in direct.items():
            status = item.get("status", "open") if isinstance(item, Mapping) else item
            if str(status).lower() in {"done", "dropped", "closed"}:
                continue
            if isinstance(ident, str) and ident not in result:
                result.append(ident)
        return result
    if isinstance(direct, Sequence) and not isinstance(direct, (str, bytes, bytearray)):
        result = []
        for item in direct:
            if not isinstance(item, Mapping):
                continue
            if item.get("status", "open") in {"done", "dropped", "closed"}:
                continue
            ident = item.get("id")
            if isinstance(ident, str) and ident not in result:
                result.append(ident)
        return result
    result: list[str] = []
    rows = mapping.get("steps", ())
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
        return result
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        fields = row.get("fields", {})
        if not isinstance(fields, Mapping) or fields.get("provenance") != PROVENANCE:
            continue
        if row.get("status") not in {"todo", "doing", "blocked"}:
            continue
        ident = fields.get("obligation_id")
        if isinstance(ident, str) and ident not in result:
            result.append(ident)
    return result


def _evidence_mapping(value: object) -> Mapping[str, object] | None:
    if isinstance(value, Mapping):
        return value
    return None


def evidence_ref_satisfies(row: Mapping[str, object], evidence_ref: object,
                           evidence: object = None) -> bool:
    """Check the bounded evidence convention for a HOST_BRIEF step.

    Runtime receipt registries can pass a mapping in ``evidence``.  The string
    form remains useful for the existing work tool: test receipts use a test /
    receipt marker, and edit receipts must name one of the obligation's files or
    symbols.  A bare arbitrary note is intentionally not accepted.
    """
    if not isinstance(evidence_ref, str) or not evidence_ref.strip():
        return False
    fields = row.get("fields", {})
    fields = fields if isinstance(fields, Mapping) else {}
    reference = evidence_ref.strip().replace("\\", "/").lower()
    record = _evidence_mapping(evidence)
    if record is not None:
        kind = str(record.get("kind", record.get("type", ""))).lower()
        if "test" in kind or "pytest" in kind or "check" in kind:
            return True
        targets = []
        for key in ("path", "target_path", "symbol", "target_symbol"):
            if isinstance(record.get(key), str):
                targets.append(record[key])
        for key in ("changed_files", "files", "symbols"):
            value = record.get(key)
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
                targets.extend(str(item) for item in value)
        mentioned = [str(item).replace("\\", "/").lower() for key in (
            "mentioned_files", "mentioned_symbols")
                     for item in fields.get(key, ())
                     if isinstance(item, str)]
        if "edit" in kind or "patch" in kind or "write" in kind:
            return bool(set(mentioned) & {str(item).replace("\\", "/").lower()
                                          for item in targets})
    if re.search(r"(?:^|[-_:/.])(?:test|pytest|check)(?:[-_:/.]|$)", reference):
        return True
    if "receipt" in reference and not any(marker in reference
                                          for marker in ("edit", "patch", "write")):
        return True
    mentioned_files = [str(item).replace("\\", "/").lower()
                       for item in fields.get("mentioned_files", ())
                       if isinstance(item, str)]
    mentioned_symbols = [str(item).lower() for item in fields.get("mentioned_symbols", ())
                         if isinstance(item, str)]
    edit_marker = any(marker in reference for marker in ("edit", "patch", "write", "changed"))
    return edit_marker and any(target and target in reference
                               for target in (*mentioned_files, *mentioned_symbols))


def seed_fingerprint(obligations: Sequence[Obligation]) -> str:
    """Stable audit identity for a host seed, without exposing source secrets."""
    payload = [item.to_dict() for item in obligations]
    return "sha256:" + hashlib.sha256(_canonical(payload).encode()).hexdigest()


__all__ = [
    "KINDS", "LOSSLESS_MODE_ENV", "MAX_EXTRACTED_OCCURRENCES", "MAX_OBLIGATION_TEXT",
    "MAX_OBLIGATIONS", "MODE_ENV",
    "Obligation", "PROVENANCE",
    "PublicBrief", "SCHEMA", "SourceSpan", "display_obligations", "display_text", "enabled",
    "evidence_ref_satisfies", "extract_obligations", "host_seed_operations",
    "lossless_enabled", "lossless_mode", "mode", "obligation_step_fields", "open_obligations", "public_manifest",
    "public_manifest_for_owner", "seed_fingerprint", "source_span_from_fields",
]
