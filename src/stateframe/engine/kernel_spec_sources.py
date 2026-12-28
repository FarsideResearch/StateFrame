"""Deterministic selection of the public documents a task points at.

A task message is often a short request that says where the real rules live
("the product rules are in the README", "see docs/limits.md", "the card under
support/"). Requirement extraction and witness authoring both read one spec
string. With ``STATEFRAME_SPEC_SOURCES=on`` that string is the task message plus
the repository documents it names, rendered verbatim with byte counts so the
text alone can be parsed again on resume.

Selection is mechanical and bounded:

* hop 1: the top-level README, then every document the task message names by
  path, by basename, by the bare word README, or as a ``dir/`` token (the
  documentation files directly inside that directory), in order of mention;
* hop 2: documents named the same way by a hop-1 document; nothing further;
* never test files, hidden or ignored paths, binaries, symlink escapes or
  anything outside the workspace;
* per-file and total byte budgets; files cut by the budget are listed by path.

No model is involved and no file is written.
"""
from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise
from pathlib import Path, PurePosixPath

ENABLE_ENV = "STATEFRAME_SPEC_SOURCES"
FILE_BYTES_ENV = "STATEFRAME_SPEC_SOURCES_FILE_BYTES"
TOTAL_BYTES_ENV = "STATEFRAME_SPEC_SOURCES_TOTAL_BYTES"
SECTION_BYTES_ENV = "STATEFRAME_SPEC_SOURCES_SECTION_BYTES"
MAX_SECTIONS_ENV = "STATEFRAME_SPEC_SOURCES_MAX_SECTIONS"
GUARDS_ENV = "STATEFRAME_SPEC_EXTRACTION_GUARDS"
DEFAULT_FILE_BYTES = 12 * 1024
DEFAULT_TOTAL_BYTES = 16 * 1024
DEFAULT_SECTION_BYTES = 2 * 1024
DEFAULT_MAX_SECTIONS = 4

JOURNAL_EVENT = "spec_sources_selected"
DOCUMENTS_MARKER = "--- Referenced documents (repository files, verbatim) ---"
OMITTED_PREFIX = "--- Not included (size budget): "
OMITTED_SUFFIX = " ---"
MAX_HOPS = 2
# A partial file shorter than this is listed by path instead of being shown.
MIN_PARTIAL_BYTES = 256
MAX_SELECTED_FILES = 32
MAX_LISTED_OMISSIONS = 20
MAX_INDEXED_ENTRIES = 50_000
MAX_HASHED_BYTES = 8 * 1024 * 1024
MAX_JOURNALED_CUTS = 100
MAX_LABEL_CHARS = 80
_BINARY_PROBE_BYTES = 8192

DOC_SUFFIXES = frozenset({".md", ".markdown", ".rst", ".txt", ".adoc"})
# Path-segment words that mark test, fixture or held-out material. A segment is split into
# words at every non-alphanumeric character. A directory with any listed word, or a word
# starting with "test", excludes everything under it (``__tests__``, ``test_data``,
# ``grader-keys``, ``e2e``). A file name is excluded for the test words only, so a document
# such as ``scoring.md`` stays readable.
_TEST_FILE_WORDS = frozenset({"conftest", "witness", "e2e"})
_TEST_WORDS = _TEST_FILE_WORDS | frozenset({
    "testdata", "testcases", "fixture", "fixtures", "hidden", "grader", "graders", "grading",
    "holdout", "holdouts", "score", "scores", "scoring", "golden", "snapshot", "snapshots",
    "expected",
})
# Conventional repository metadata: history, legal, community, dependency pins and CI.
# A document reached at hop 2 (named only by another document) is never one of these;
# the task message may still name one explicitly.
_METADATA_PREFIXES = (
    "changelog", "changes", "history", "news", "release", "license", "licence", "copying",
    "notice", "patents", "authors", "contributors", "contributing", "maintainers",
    "codeowners", "code_of_conduct", "code-of-conduct", "conduct", "security", "governance",
    "funding", "requirements", "constraints", "dependencies",
)
_METADATA_DIRS = frozenset({"ci", "workflows", "licenses", "licences", "changelogs", "changes"})
MAX_DIRECTORY_ENTRIES = 200
_SKIP_DIRS = frozenset({
    "node_modules", "venv", "env", "__pycache__", "site-packages", "build", "dist",
    "htmlcov", "egg-info",
})
_README_ORDER = ("readme.md", "readme.rst", "readme.txt", "readme.adoc", "readme.markdown", "readme")
_HEADER = re.compile(r"=== (?P<path>[^\n]+) \((?P<size>\d+) bytes\) ===\n")
_CUT_NOTICE = re.compile(r"\[truncated: showing \d+ of \d+ bytes\]\n?\Z")
_TRUNCATION_NOTE = "[truncated: showing {shown} of {size} bytes]\n"
# Path-like words; filtered to existing documentation files after matching.
_REFERENCE = re.compile(r"(?<![\w.~/:@-])(?:\./)?[\w][\w.-]*(?:/[\w][\w.-]*)*/?")
_ATX = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t#]*$")
_FENCE = re.compile(r"^ {0,3}(```|~~~)")


@dataclass(frozen=True)
class SelectedSource:
    path: str
    hop: int
    sha256: str
    size: int
    included: int
    truncated: bool
    hashed: int | None = None

    def to_dict(self) -> dict[str, object]:
        row: dict[str, object] = {"path": self.path, "hop": self.hop, "sha256": self.sha256,
                                  "bytes": self.size, "included_bytes": self.included,
                                  "truncated": self.truncated}
        if self.hashed is not None and self.hashed < self.size:
            row["hashed_bytes"] = self.hashed
        return row


@dataclass(frozen=True)
class SpecSources:
    """The rendered spec string and an audit record of how it was built."""

    task_text: str
    text: str
    selected: tuple[SelectedSource, ...] = ()
    cut: tuple[dict[str, object], ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)

    def journal_fields(self) -> dict[str, object]:
        return {
            "task_bytes": len(self.task_text.encode("utf-8")),
            "spec_bytes": len(self.text.encode("utf-8")),
            "spec_sha256": hashlib.sha256(self.text.encode("utf-8")).hexdigest(),
            "selected": [row.to_dict() for row in self.selected],
            "cut": [dict(row) for row in self.cut],
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class DocumentBlock:
    """One rendered document: its path and the character span of its verbatim content."""

    path: str
    header_start: int
    start: int
    end: int


# ---------------------------------------------------------------------------
# Switches


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Return whether requirement extraction and witnesses read the referenced documents."""
    source = os.environ if environ is None else environ
    return source.get(ENABLE_ENV, "off").strip().lower() in {"on", "1", "true"}


def guards_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Return whether cap-reaching and empty extraction answers are treated as failures."""
    source = os.environ if environ is None else environ
    return source.get(GUARDS_ENV, "off").strip().lower() in {"on", "1", "true"}


def _parse_positive(name: str, raw: str) -> int:
    text = raw.strip()
    if not text.isascii() or not text.isdigit() or int(text) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return int(text)


def file_bytes(environ: Mapping[str, str] | None = None) -> int:
    """Largest number of bytes shown from one document."""
    source = os.environ if environ is None else environ
    return _parse_positive(FILE_BYTES_ENV, source.get(FILE_BYTES_ENV, str(DEFAULT_FILE_BYTES)))


def total_bytes(environ: Mapping[str, str] | None = None) -> int:
    """Largest number of document bytes shown in one spec string."""
    source = os.environ if environ is None else environ
    return _parse_positive(TOTAL_BYTES_ENV, source.get(TOTAL_BYTES_ENV, str(DEFAULT_TOTAL_BYTES)))


def section_bytes(environ: Mapping[str, str] | None = None) -> int:
    """Document bytes above which extraction asks once per document section group."""
    source = os.environ if environ is None else environ
    return _parse_positive(SECTION_BYTES_ENV,
                           source.get(SECTION_BYTES_ENV, str(DEFAULT_SECTION_BYTES)))


def max_sections(environ: Mapping[str, str] | None = None) -> int:
    """Upper bound on per-section extraction asks for one spec string."""
    source = os.environ if environ is None else environ
    return _parse_positive(MAX_SECTIONS_ENV,
                           source.get(MAX_SECTIONS_ENV, str(DEFAULT_MAX_SECTIONS)))


# ---------------------------------------------------------------------------
# Path rules


def _is_doc_name(name: str) -> bool:
    lowered = name.casefold()
    if lowered.startswith("readme"):
        suffix = PurePosixPath(lowered).suffix
        return suffix == "" or suffix in DOC_SUFFIXES
    return PurePosixPath(lowered).suffix in DOC_SUFFIXES


def _words(segment: str) -> list[str]:
    return [word for word in re.split(r"[^0-9a-z]+", segment.casefold()) if word]


def _is_test_path(parts: Sequence[str]) -> bool:
    """Test, fixture or held-out material, matched by the words of every path segment."""
    if not parts:
        return False
    if any(word in _TEST_WORDS or word.startswith("test")
           for segment in parts[:-1] for word in _words(segment)):
        return True
    return any(word in _TEST_FILE_WORDS or word.startswith("test")
               for word in _words(PurePosixPath(parts[-1]).stem))


def is_project_metadata(relative: str) -> bool:
    """History, legal, community, dependency-pin or CI files: not a product specification."""
    parts = PurePosixPath(relative).parts
    if not parts:
        return False
    stem = PurePosixPath(parts[-1]).stem.casefold()
    return (stem.startswith(_METADATA_PREFIXES) or "lock" in _words(stem)
            or any(part.casefold() in _METADATA_DIRS for part in parts[:-1]))


def _skipped_part(part: str) -> bool:
    lowered = part.casefold()
    return (part.startswith(".") or lowered in _SKIP_DIRS or lowered.endswith(".egg-info"))


class _IgnoreRules:
    """A conservative reading of the top-level ``.gitignore``.

    Negations are not honoured, so a path is never selected when any pattern
    matches it or one of its parent directories.
    """

    def __init__(self, root: Path) -> None:
        self.anchored: list[tuple[str, bool]] = []
        self.named: list[tuple[str, bool]] = []
        try:
            raw = (root / ".gitignore").read_bytes()[:65_536].decode("utf-8", "replace")
        except OSError:
            return
        for line in raw.splitlines():
            pattern = line.strip()
            if not pattern or pattern.startswith(("#", "!")):
                continue
            directory = pattern.endswith("/")
            pattern = pattern.strip("/")
            if not pattern:
                continue
            target = self.anchored if "/" in pattern else self.named
            target.append((pattern, directory))

    def ignored(self, parts: Sequence[str], *, directory_last: bool = False) -> bool:
        for index in range(len(parts)):
            prefix = "/".join(parts[:index + 1])
            name = parts[index]
            is_dir = directory_last or index < len(parts) - 1
            for pattern, directory in self.named:
                if (is_dir or not directory) and fnmatch.fnmatchcase(name, pattern):
                    return True
            for pattern, directory in self.anchored:
                if (is_dir or not directory) and fnmatch.fnmatchcase(prefix, pattern):
                    return True
        return False


class _Workspace:
    """Safe, read-only path resolution inside one repository root."""

    def __init__(self, root: Path) -> None:
        self.root = Path(os.path.realpath(root))
        self.rules = _IgnoreRules(self.root)
        self._basenames: dict[str, list[str]] | None = None
        self.index_truncated = False
        self.unencodable = 0

    def admissible(self, relative: str) -> bool:
        try:
            relative.encode("utf-8")
        except UnicodeEncodeError:
            # A file name that is not valid UTF-8 cannot be named in the spec text.
            self.unencodable += 1
            return False
        parts = PurePosixPath(relative).parts
        return (bool(parts) and not any(_skipped_part(part) for part in parts)
                and not any(ord(char) < 32 or char == "\x7f" for char in relative)
                and not _is_test_path(parts) and not self.rules.ignored(parts))

    def resolve(self, relative: str) -> str | None:
        """Return the normalized relative path of a regular file or directory, else None."""
        candidate = PurePosixPath(relative)
        if candidate.is_absolute() or not candidate.parts or ".." in candidate.parts:
            return None
        if not self.admissible(candidate.as_posix()):
            return None
        real = os.path.realpath(self.root / Path(*candidate.parts))
        try:
            if os.path.commonpath([str(self.root), real]) != str(self.root):
                return None
        except ValueError:
            return None
        resolved = PurePosixPath(Path(real).relative_to(self.root).as_posix())
        if not resolved.parts or not self.admissible(resolved.as_posix()):
            return None
        return resolved.as_posix()

    def is_file(self, relative: str) -> bool:
        try:
            return stat.S_ISREG(os.stat(self.root / relative).st_mode)
        except OSError:
            return False

    def is_dir(self, relative: str) -> bool:
        try:
            return stat.S_ISDIR(os.stat(self.root / relative).st_mode)
        except OSError:
            return False

    def doc_file(self, relative: str) -> str | None:
        resolved = self.resolve(relative)
        if resolved is None or not _is_doc_name(PurePosixPath(resolved).name):
            return None
        return resolved if self.is_file(resolved) else None

    def docs_in(self, relative: str) -> list[str]:
        resolved = self.resolve(relative.rstrip("/"))
        if resolved is None or not self.is_dir(resolved):
            return []
        try:
            names = sorted(os.listdir(self.root / resolved))
        except OSError:
            return []
        found = []
        for name in names[:MAX_DIRECTORY_ENTRIES]:
            doc = self.doc_file(f"{resolved}/{name}")
            if doc is not None and doc not in found:
                found.append(doc)
        return found

    def top_readme(self) -> str | None:
        try:
            names = sorted(os.listdir(self.root))
        except OSError:
            return None
        readmes = [name for name in names if name.casefold().startswith("readme")
                   and _is_doc_name(name)]
        readmes.sort(key=lambda name: (_README_ORDER.index(name.casefold())
                                       if name.casefold() in _README_ORDER else len(_README_ORDER),
                                       name))
        for name in readmes:
            doc = self.doc_file(name)
            if doc is not None:
                return doc
        return None

    def by_basename(self, name: str) -> list[str]:
        """Documents with this basename: the top-level one, else the shallowest matches."""
        index = self._index()
        matches = index.get(name, [])
        if not matches:
            return []
        depth = min(len(PurePosixPath(path).parts) for path in matches)
        return [path for path in matches if len(PurePosixPath(path).parts) == depth]

    def _index(self) -> dict[str, list[str]]:
        if self._basenames is not None:
            return self._basenames
        index: dict[str, list[str]] = {}
        seen = 0
        for directory, dirnames, filenames in os.walk(self.root, followlinks=False):
            relative_dir = Path(directory).relative_to(self.root)
            dirnames[:] = sorted(
                name for name in dirnames
                if not _skipped_part(name) and not _is_test_path((name, "_"))
                and not self.rules.ignored((*relative_dir.parts, name), directory_last=True))
            for name in sorted(filenames):
                seen += 1
                if seen > MAX_INDEXED_ENTRIES:
                    self.index_truncated = True
                    self._basenames = index
                    return index
                if not _is_doc_name(name):
                    continue
                relative = (relative_dir / name).as_posix()
                if self.doc_file(relative) == relative:
                    index.setdefault(name, []).append(relative)
        self._basenames = index
        return index


def _references(text: str, workspace: _Workspace, base_dir: str) -> list[tuple[str, str]]:
    """Documents named in ``text``, in order of first mention, as (path, how) pairs."""
    found: list[tuple[str, str]] = []

    def add(path: str | None, how: str) -> None:
        if path is not None and all(path != existing for existing, _ in found):
            found.append((path, how))

    for match in _REFERENCE.finditer(text):
        token = match.group(0).removeprefix("./").rstrip(".-")
        if not token:
            continue
        if token.endswith("/") or match.group(0).endswith("/"):
            directory = token.rstrip("/")
            for root_relative in ((f"{base_dir}/{directory}" if base_dir else None), directory):
                if root_relative is None:
                    continue
                docs = workspace.docs_in(root_relative)
                if docs:
                    for doc in docs:
                        add(doc, "directory")
                    break
            continue
        if "/" in token:
            for candidate in ((f"{base_dir}/{token}" if base_dir else None), token):
                if candidate is not None and (doc := workspace.doc_file(candidate)) is not None:
                    add(doc, "path")
                    break
            continue
        if token.casefold() == "readme":
            local = None
            if base_dir:
                local = next((doc for doc in workspace.docs_in(base_dir)
                              if PurePosixPath(doc).name.casefold().startswith("readme")), None)
            add(local or workspace.top_readme(), "readme")
            continue
        if _is_doc_name(token) and PurePosixPath(token).suffix:
            if base_dir and (doc := workspace.doc_file(f"{base_dir}/{token}")) is not None:
                add(doc, "basename")
                continue
            if (doc := workspace.doc_file(token)) is not None:
                add(doc, "basename")
                continue
            for doc in workspace.by_basename(token):
                add(doc, "basename")
    return found


# ---------------------------------------------------------------------------
# Reading and rendering


@dataclass(frozen=True)
class _Read:
    head: bytes
    size: int
    sha256: str
    hashed: int
    identity: tuple[int, int]


def _read(workspace: _Workspace, relative: str, limit: int) -> _Read | None:
    """The first ``limit`` bytes, size and digest of a regular text file, else None.

    The digest covers at most ``MAX_HASHED_BYTES``; ``hashed`` says how much it covers.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(workspace.root / relative, flags)
    except OSError:
        return None
    digest = hashlib.sha256()
    head = bytearray()
    hashed = 0
    with os.fdopen(descriptor, "rb") as stream:
        status = os.fstat(stream.fileno())
        if not stat.S_ISREG(status.st_mode):
            return None
        try:
            while hashed < MAX_HASHED_BYTES and (chunk := stream.read(min(65_536, MAX_HASHED_BYTES - hashed))):
                if hashed == 0 and b"\x00" in chunk[:_BINARY_PROBE_BYTES]:
                    return None
                digest.update(chunk)
                if len(head) < limit:
                    head.extend(chunk[:limit - len(head)])
                hashed += len(chunk)
        except OSError:
            return None
    size = max(status.st_size, hashed)
    return _Read(bytes(head), size, digest.hexdigest(), hashed, (status.st_dev, status.st_ino))


def _cut_utf8(data: bytes, limit: int, size: int) -> bytes:
    """At most ``limit`` bytes of a ``size``-byte file, ending at a line break when one is
    near, never mid-character. ``data`` is the head of the file."""
    if size <= limit:
        return data[:size]
    cut = data[:limit]
    newline = cut.rfind(b"\n")
    if newline >= limit // 2:
        return cut[:newline + 1]
    while cut and (cut[-1] & 0xC0) == 0x80:
        cut = cut[:-1]
    if cut and cut[-1] >= 0xC0:
        cut = cut[:-1]
    return cut


def _block_header(path: str, content: str) -> str:
    return f"=== {path} ({len(content.encode('utf-8'))} bytes) ===\n"


def _block(path: str, content: str) -> str:
    if content and not content.endswith("\n"):
        content += "\n"
    return _block_header(path, content) + content


def render(task_text: str, documents: Sequence[tuple[str, str]], omitted: Sequence[str] = ()) -> str:
    """The task message followed by verbatim document blocks; the task alone when none."""
    if not documents and not omitted:
        return task_text
    parts = [task_text, "\n\n", DOCUMENTS_MARKER, "\n"]
    parts.extend(_block(path, content) for path, content in documents)
    if omitted:
        shown = list(omitted[:MAX_LISTED_OMISSIONS])
        if len(omitted) > len(shown):
            shown.append(f"+{len(omitted) - len(shown)} more")
        parts.append(OMITTED_PREFIX + ", ".join(shown) + OMITTED_SUFFIX + "\n")
    return "".join(parts)


def select(task_text: str, root: str | Path, *, per_file: int | None = None,
           total: int | None = None) -> SpecSources:
    """Select and render the spec sources for one task in one workspace."""
    if not isinstance(task_text, str):
        raise TypeError("task_text must be a string")
    per_file = file_bytes() if per_file is None else per_file
    total = total_bytes() if total is None else total
    if per_file <= 0 or total <= 0:
        raise ValueError("spec source budgets must be positive")
    try:
        workspace = _Workspace(Path(root))
    except (OSError, ValueError):
        return SpecSources(task_text, task_text, notes=("workspace unavailable",))
    if not workspace.root.is_dir():
        return SpecSources(task_text, task_text, notes=("workspace unavailable",))

    order: list[tuple[str, int]] = []
    seen: set[str] = set()

    def enqueue(path: str, hop: int) -> None:
        if path not in seen:
            seen.add(path)
            order.append((path, hop))

    # Documents the task message names come first: they get the budget before the README.
    for path, _how in _references(task_text, workspace, ""):
        enqueue(path, 1)
    readme = workspace.top_readme()
    if readme is not None:
        enqueue(readme, 1)

    documents: list[tuple[str, str]] = []
    selected: list[SelectedSource] = []
    cut: list[dict[str, object]] = []
    omitted: list[str] = []
    remaining = total
    cursor = 0
    identities: set[tuple[int, int]] = set()
    while cursor < len(order):
        path, hop = order[cursor]
        cursor += 1
        if len(selected) >= MAX_SELECTED_FILES or remaining < MIN_PARTIAL_BYTES:
            # Past the budget only the path is listed; the file is not opened.
            cut.append({"path": path, "reason": "file_count" if len(selected) >= MAX_SELECTED_FILES
                        else "total_budget"})
            omitted.append(path)
            continue
        read = _read(workspace, path, per_file)
        if read is None:
            cut.append({"path": path, "reason": "unreadable_or_binary"})
            continue
        if read.identity in identities:
            # The same file under another spelling (a link, or a case-insensitive file system).
            continue
        head, size, digest = read.head, read.size, read.sha256
        limit = min(per_file, remaining)
        if limit < min(size, MIN_PARTIAL_BYTES):
            cut.append({"path": path, "bytes": size, "sha256": digest, "reason": "total_budget"})
            omitted.append(path)
            continue
        identities.add(read.identity)
        shown = _cut_utf8(head, limit, size)
        text = shown.decode("utf-8", "replace")
        truncated = len(shown) < size
        if truncated:
            if text and not text.endswith("\n"):
                text += "\n"
            text += _TRUNCATION_NOTE.format(shown=len(shown), size=size)
        documents.append((path, text))
        selected.append(SelectedSource(path, hop, digest, size, len(shown), truncated, read.hashed))
        remaining -= len(shown)
        if hop < MAX_HOPS:
            base_dir = PurePosixPath(path).parent.as_posix()
            for reference, _how in _references(text, workspace, "" if base_dir == "." else base_dir):
                if is_project_metadata(reference) and reference not in seen:
                    seen.add(reference)
                    cut.append({"path": reference, "reason": "project_metadata"})
                    continue
                enqueue(reference, hop + 1)
    notes = ["basename index truncated"] if workspace.index_truncated else []
    if workspace.unencodable:
        notes.append(f"{workspace.unencodable} file names skipped: not valid UTF-8")
    if len(cut) > MAX_JOURNALED_CUTS:
        notes.append(f"{len(cut) - MAX_JOURNALED_CUTS} more cut paths not journaled")
        cut = cut[:MAX_JOURNALED_CUTS]
    return SpecSources(task_text, render(task_text, documents, omitted),
                       tuple(selected), tuple(cut), tuple(notes))


# ---------------------------------------------------------------------------
# Parsing the rendered text (the only form that survives a checkpoint)


def _parse_blocks(text: str, start: int) -> tuple[DocumentBlock, ...] | None:
    blocks: list[DocumentBlock] = []
    cursor = start
    length = len(text)
    while cursor < length:
        if text.startswith(OMITTED_PREFIX, cursor):
            end = text.find("\n", cursor)
            if end < 0 or end + 1 != length or not text[cursor:end].endswith(OMITTED_SUFFIX):
                return None
            return tuple(blocks)
        match = _HEADER.match(text, cursor)
        if match is None:
            return None
        size = int(match.group("size"))
        content_start = match.end()
        content_end = content_start + size
        if (content_end > length
                or len(text[content_start:content_end].encode("utf-8")) != size):
            # Multi-byte characters: walk forward until the byte count is reached.
            content_end = content_start
            used = 0
            while content_end < length and used < size:
                used += len(text[content_end].encode("utf-8"))
                content_end += 1
            if used != size:
                return None
        blocks.append(DocumentBlock(match.group("path"), cursor, content_start, content_end))
        cursor = content_end
    return tuple(blocks)


def split_spec(text: str) -> tuple[str, tuple[DocumentBlock, ...]]:
    """Return (task message, document blocks); the whole text and () when not rendered here."""
    if not isinstance(text, str):
        return "", ()
    return _split_spec(text)


@lru_cache(maxsize=16)
def _split_spec(text: str) -> tuple[str, tuple[DocumentBlock, ...]]:
    needle = "\n\n" + DOCUMENTS_MARKER + "\n"
    position = text.find(needle)
    while position >= 0:
        blocks = _parse_blocks(text, position + len(needle))
        if blocks is not None:
            return text[:position], blocks
        position = text.find(needle, position + 1)
    return text, ()


def task_region_end(text: str) -> int:
    """Character offset where the task message ends inside a rendered spec string."""
    task, blocks = split_spec(text)
    return len(task) if blocks or task != text else len(text)


def _sections(text: str, block: DocumentBlock) -> list[tuple[int, str]]:
    """(start offset, label) of each top-level section of one document block."""
    headings: list[tuple[int, int, str]] = []
    fenced = False
    offset = block.start
    for line in text[block.start:block.end].splitlines(keepends=True):
        content = line.rstrip("\r\n")
        if _FENCE.match(content):
            fenced = not fenced
        elif not fenced and (match := _ATX.match(content)) is not None:
            title = " ".join(match.group(2).split())
            if title:
                headings.append((offset, len(match.group(1)), title))
        offset += len(line)
    sections = [(block.start, block.path)]
    if not headings:
        return sections
    levels = [level for _offset, level, _title in headings]
    repeated = [level for level in sorted(set(levels)) if levels.count(level) > 1]
    level = repeated[0] if repeated else min(levels)
    for start, heading_level, title in headings:
        if heading_level == level:
            label = f"{block.path} § {title}"
            if len(label) > MAX_LABEL_CHARS:
                label = label[:MAX_LABEL_CHARS - 3].rstrip() + "..."
            if start == block.start:
                sections[0] = (start, label)
            else:
                sections.append((start, label))
    return sections


def document_label_at(text: str, offset: int) -> str | None:
    """The document section label for a character offset, or None inside the task message."""
    _task, blocks = split_spec(text)
    for block in blocks:
        if block.header_start <= offset < block.end:
            label = block.path
            for start, name in _sections(text, block):
                if start <= offset:
                    label = name
            return label
    return None


def _pieces(text: str, block: DocumentBlock, target: int) -> list[tuple[int, int]]:
    """Section spans of one block, re-split at blank lines, then lines, to fit ``target``."""
    bounds = [start for start, _label in _sections(text, block)] + [block.end]
    pieces: list[tuple[int, int]] = []
    for start, end in pairwise(bounds):
        pieces.extend(_fit(text, start, end, target))
    return pieces


def _fit(text: str, start: int, end: int, target: int) -> list[tuple[int, int]]:
    if len(text[start:end].encode("utf-8")) <= target:
        return [(start, end)] if end > start else []
    for separator in ("\n\n", "\n"):
        cuts = [start]
        position = text.find(separator, start, end)
        while position >= 0:
            cuts.append(position + len(separator))
            position = text.find(separator, position + len(separator), end)
        cuts.append(end)
        spans = [(a, b) for a, b in pairwise(cuts) if b > a]
        if len(spans) > 1:
            packed: list[tuple[int, int]] = []
            for span in spans:
                if packed and len(text[packed[-1][0]:span[1]].encode("utf-8")) <= target:
                    packed[-1] = (packed[-1][0], span[1])
                else:
                    packed.append(span)
            result: list[tuple[int, int]] = []
            for a, b in packed:
                result.extend(_fit(text, a, b, target) if (a, b) != (start, end) else [(a, b)])
            return result
    # One very long line: cut by characters, never splitting a character.
    result = []
    cursor = start
    while cursor < end:
        stop = cursor
        used = 0
        while stop < end and used + len(text[stop].encode("utf-8")) <= target:
            used += len(text[stop].encode("utf-8"))
            stop += 1
        stop = max(stop, cursor + 1)
        result.append((cursor, stop))
        cursor = stop
    return result


@dataclass(frozen=True)
class ExtractionUnit:
    """Rendered documents and their original, half-open character spans in the spec."""

    text: str
    # (start in rendered unit, start in spec, exclusive end in spec), excluding headers.
    spans: tuple[tuple[int, int, int], ...]
    has_fragments: bool = False


def extraction_units(text: str, *, target: int | None = None,
                     limit: int | None = None) -> tuple[str, ...]:
    """Document text for each per-section extraction ask; () when one ask covers the spec.

    Sections are packed in document order up to ``target`` bytes; the target grows
    until at most ``limit`` units remain. Every unit is a run of verbatim
    substrings of ``text``, so quotes taken from a unit validate against it.
    """
    return tuple(unit.text for unit in extraction_groups(text, target=target, limit=limit))


def extraction_groups(text: str, *, target: int | None = None,
                      limit: int | None = None) -> tuple[ExtractionUnit, ...]:
    """Retain the packer's spans alongside the exact text sent for each ask."""
    target = section_bytes() if target is None else target
    limit = max_sections() if limit is None else limit
    _task, blocks = split_spec(text)
    if not blocks:
        return ()
    document_bytes = sum(len(text[block.start:block.end].encode("utf-8")) for block in blocks)
    if document_bytes <= target or limit <= 1:
        return ()
    size = target
    while True:
        units = _pack(text, blocks, size)
        if len(units) <= limit:
            break
        size *= 2
    if len(units) <= 1:
        return ()
    return tuple(_render_unit(text, blocks, unit) for unit in units)


def document_quote_start(text: str, quote: str, unit: ExtractionUnit | None = None) -> int | None:
    """A unique literal in this ask, wholly inside one original document segment."""
    task, blocks = split_spec(text)
    if not blocks or not quote.strip() or quote in task:
        return None
    if unit is not None and unit.has_fragments:
        # A generated length header can itself spell a quote from the file.
        # Only the immutable source spans can supply or duplicate that quote.
        start = None
        for offset, low, high in unit.spans:
            stop = offset + high - low
            first = unit.text.find(quote, offset, stop)
            if first < 0:
                continue
            if start is not None or unit.text.find(quote, first + 1, stop) >= 0:
                return None
            start = low + first - offset
        if start is None:
            return None
    else:
        visible = unit_spec(text, unit.text) if unit is not None else text
        first = visible.find(quote)
        if first < 0 or visible.find(quote, first + 1) >= 0:
            return None
        start = first
        if unit is not None:
            local = first - (len(visible) - len(unit.text))
            for offset, low, high in unit.spans:
                start = low + local - offset
                if low <= start and start + len(quote) <= high:
                    break
            else:
                return None
    end = start + len(quote)
    for block in blocks:
        if block.start <= start and end <= block.end:
            # The host's truncation notice is visible but is not document text.
            note = _CUT_NOTICE.search(text, block.start, block.end)
            if (note is None or end <= note.start()) and text[start:end] == quote:
                return start
            break
    return None


def _pack(text: str, blocks: Sequence[DocumentBlock], target: int) -> list[list[tuple[int, int, int]]]:
    units: list[list[tuple[int, int, int]]] = []
    used = 0
    for index, block in enumerate(blocks):
        for start, end in _pieces(text, block, target):
            size = len(text[start:end].encode("utf-8"))
            if units and used + size <= target:
                last = units[-1][-1]
                if last[0] == index and last[2] == start:
                    units[-1][-1] = (index, last[1], end)
                else:
                    units[-1].append((index, start, end))
                used += size
            else:
                units.append([(index, start, end)])
                used = size
    return units


def _render_unit(text: str, blocks: Sequence[DocumentBlock],
                 unit: Sequence[tuple[int, int, int]]) -> ExtractionUnit:
    parts: list[str] = []
    spans: list[tuple[int, int, int]] = []
    cursor = 0
    has_fragments = False
    for index, start, end in unit:
        block = blocks[index]
        content = text[start:end]
        if start == block.start and end == block.end:
            header = text[block.header_start:block.start]
        else:
            header = _block_header(block.path, content)
            has_fragments = True
        parts.extend((header, content))
        cursor += len(header)
        spans.append((cursor, start, end))
        cursor += end - start
    return ExtractionUnit("".join(parts), tuple(spans), has_fragments=has_fragments)


def unit_spec(text: str, unit: str) -> str:
    """The spec string one per-section ask reads: the task message plus one unit."""
    task, _blocks = split_spec(text)
    return f"{task}\n\n{DOCUMENTS_MARKER}\n{unit}"


def journal_selection(journal: object, sources: SpecSources) -> None:
    """Record the selected and cut sources without document contents."""
    fields = sources.journal_fields()
    emit = getattr(journal, "emit", None)
    if callable(emit):
        emit(JOURNAL_EVENT, dispatch=False, **fields)
        return
    append = getattr(journal, "append", None)
    if callable(append):
        append(JOURNAL_EVENT, **fields)


__all__ = [
    "DOCUMENTS_MARKER", "DocumentBlock", "ExtractionUnit", "SelectedSource", "SpecSources",
    "document_label_at", "document_quote_start", "enabled", "extraction_groups",
    "extraction_units", "file_bytes", "guards_enabled", "journal_selection",
    "max_sections", "render", "section_bytes", "select", "split_spec", "task_region_end",
    "total_bytes", "unit_spec",
]
