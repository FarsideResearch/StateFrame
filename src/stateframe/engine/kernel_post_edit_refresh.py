"""Refresh model-facing read and check evidence after an applied product edit."""
from __future__ import annotations

import copy
import hashlib
import json
import posixpath
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from kernel_edit_tool_names import PROTOCOL_EDIT_TOOL_NAMES
from kernel_source_delivery import MAX_READ_CHARS

_EDIT_KINDS = frozenset({"edit", "str_replace", "file_create", "file_delete", "file_move", "shell_effect", "replace_module", "write", "replace", *PROTOCOL_EDIT_TOOL_NAMES})
_CHECK_KINDS = frozenset({"test", "run_tests", "pytest", "check", "verification"})


def _relative(root: Path, value: object) -> str | None:
    from kernel_request_source_window import _safe_framefit_path

    if not isinstance(value, str) or not value:
        return None
    try:
        path = Path(value)
        if path.is_absolute():
            value = path.relative_to(root).as_posix()
    except (OSError, TypeError, ValueError):
        return None
    return _safe_framefit_path(value)


def _changed_paths(root: Path, receipt: Mapping[str, object], changed_paths: object) -> set[str]:
    values: list[object] = [receipt.get("target_path")]
    changed = receipt.get("changed_files")
    if isinstance(changed, Sequence) and not isinstance(changed, (str, bytes, bytearray)):
        values.extend(row.get("path") if isinstance(row, Mapping) else row for row in changed)
    if isinstance(changed_paths, Sequence) and not isinstance(changed_paths, (str, bytes, bytearray)):
        values.extend(changed_paths)
    elif isinstance(changed_paths, str):
        values.append(changed_paths)
    return {relative for value in values if (relative := _relative(root, value)) is not None}


def rebind_after_file_operation(runtime: object, source: str,
                                destination: str | None) -> Path | None:
    """Retire old source proof and move or retire an affected bound target."""
    target = getattr(runtime, "target", None)
    root = Path(runtime.owner.root).resolve()
    # A closure selected before the operation still names the old file. It
    # cannot be used as source proof for the next request.
    runtime._request_source_closure = None
    runtime._request_source_closure_cache = {}
    reports = getattr(runtime, "_proposition_footnotes", None)
    if reports is not None:
        reports.pop(source, None)
    if not isinstance(target, Path) or _relative(root, str(target)) != source:
        return target
    runtime.target = root / destination if destination is not None else None
    refresh_target = getattr(runtime, "_refresh_bound_edit_target", None)
    if callable(refresh_target):
        refresh_target()
    return runtime.target


def _current_source(root: Path, path: str, binding: Mapping[str, object]) -> tuple[str, str] | None:
    from kernel_stateframe_headcarry import _read_optional_source

    raw = _read_optional_source(root, path)
    if raw is None:
        return None
    revision = "sha256:" + hashlib.sha256(raw).hexdigest()
    files = binding.get("product_files")
    if isinstance(files, Mapping) and files.get(path) != revision:
        return None
    try:
        return raw.decode("utf-8"), revision
    except UnicodeError:
        return None


_FOOTNOTE_MARKER = re.compile(r"(?<!\\)\[\^([\w-]{1,40})\]")
_FOOTNOTE_DEFINITION = re.compile(r" {0,3}\[\^([\w-]{1,40})\]:[ \t]*(.*)")
_LOCAL_PASSAGE = re.compile(r"\[[^\[\]]+\]\(([\w./-]+)#L([1-9][0-9]{0,6})(?:-L([1-9][0-9]{0,6}))?\)")
_CLAUSE_JOIN = r"(?:and|or|but|while|whereas|although|because|which)\b"
_CLAUSE_BOUNDARY = re.compile(r"(?:[.;!?,]+(?:\s+|$)|\s+(?=" + _CLAUSE_JOIN + r")|$)", re.IGNORECASE)
_AMBIGUOUS_CLAUSE = re.compile(r"[.;!?,:\[\]`<>]|\b" + _CLAUSE_JOIN, re.IGNORECASE)
_NO_EVIDENCE_THAT = re.compile(r"\bno\s+evidence\s+that\b", re.IGNORECASE)
_NEGATION_SCOPE = re.compile(
    r"\b(?:no|not|never|without|absence(?:\s+of)?|lack(?:s|ed)?(?:\s+of)?|"
    r"fail(?:s|ed)?\s+to)\b", re.IGNORECASE,
)
# A period inside a decimal is not a sentence boundary.
_SENTENCE_END = re.compile(r"[!?;]+|\.(?=\s|$)")
_MARKER_SENTENCE_END = re.compile(r"[!?]+|\.(?=\s|$|\[\^[\w-]{1,40}\])")
_MARKDOWN_EMPHASIS = re.compile(r"(?<!\\)(\*{1,3}|_{1,2})(?=\S)(.+?)(?<=\S)\1(?!\w)")
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")
_MAX_FOOTNOTE_PROJECTION_BYTES = 2048
FOOTNOTE_PROJECTION_PREFIX = "Proposition footnotes (keep markers beside their original clauses): "


def _normalized_clause(value: str) -> str:
    """Compare rendered prose while ignoring Markdown emphasis delimiters."""
    rendered = _MARKDOWN_EMPHASIS.sub(r"\2", value)
    return " ".join(rendered.casefold().split())


def _alignment_paragraphs(text: str) -> tuple[str, list[dict[str, object]]]:
    """Return visible prose paragraphs with callout offsets."""
    visible = list(text)
    offset = 0
    fence = ""
    in_comment = False

    def hide(start: int, end: int) -> None:
        for index in range(start, end):
            if visible[index] not in "\r\n":
                visible[index] = " "

    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        delimiter = _FENCE.match(content)
        if fence:
            if (delimiter and delimiter[1].startswith(fence)
                    and not content[delimiter.end():].strip()):
                fence = ""
            hide(offset, offset + len(line))
        elif in_comment or "<!--" in content:
            in_comment = content.rfind("<!--") > content.rfind("-->") or (
                in_comment and "-->" not in content)
            hide(offset, offset + len(line))
        elif delimiter:
            fence = delimiter[1]
            hide(offset, offset + len(line))
        elif _FOOTNOTE_DEFINITION.fullmatch(content):
            hide(offset, offset + len(line))
        offset += len(line)

    prose = "".join(visible)
    paragraphs: list[dict[str, object]] = []
    start = 0
    separators = list(re.finditer(r"\n[ \t]*\n+", prose))
    for separator in [*separators, None]:
        end = separator.start() if separator is not None else len(prose)
        block = prose[start:end]
        lines = [line for line in block.splitlines() if line.strip()]
        if (lines and not any(line.startswith(("    ", "\t"))
                              or not line.lstrip()[0].isalpha() for line in lines)
                and "`" not in block and "<" not in block):
            markers = [
                {"label": match[1], "start": start + match.start(),
                 "end": start + match.end()}
                for match in _FOOTNOTE_MARKER.finditer(block)
            ]
            paragraphs.append({"start": start, "end": end, "markers": markers})
        start = separator.end() if separator is not None else len(prose)
    return prose, paragraphs


def _marker_sentence_identity(value: str, marker_start: int,
                              marker_end: int) -> str:
    """Normalize the one sentence containing a footnote marker."""
    boundaries = []
    for boundary in _MARKER_SENTENCE_END.finditer(value):
        if boundary[0] == "." and re.search(
                r"\b(?:[A-Za-z]\.)+[A-Za-z]$", value[:boundary.start()]):
            continue
        boundaries.append(boundary)

    before = [boundary for boundary in boundaries
              if boundary.end() <= marker_start]
    after = [boundary for boundary in boundaries
             if boundary.start() >= marker_end]
    sentence_start = 0
    sentence_end = len(value)
    if before:
        previous = before[-1]
        between_boundary_and_marker = value[previous.end():marker_start]
        trailing_callouts_only = (
            not between_boundary_and_marker.strip()
            or not _FOOTNOTE_MARKER.sub("", between_boundary_and_marker).strip()
        )
        if trailing_callouts_only:
            # A marker after terminal punctuation belongs to the sentence it
            # ends. Earlier adjacent markers are part of the same callout
            # group, even when another sentence follows them.
            earlier = [boundary for boundary in boundaries
                       if boundary.end() <= previous.start()]
            sentence_start = earlier[-1].end() if earlier else 0
            sentence_end = previous.start()
        else:
            sentence_start = previous.end()
            if after:
                sentence_end = after[0].start()
    elif after:
        sentence_end = after[0].start()
    # A footnote after terminal punctuation belongs to the sentence it ends.
    # Skip such callouts when they precede the sentence containing this marker,
    # including when that sentence's own marker comes before its punctuation.
    while True:
        whitespace = re.match(r"\s*", value[sentence_start:])
        marker = _FOOTNOTE_MARKER.match(
            value, sentence_start + (len(whitespace[0]) if whitespace else 0))
        if marker is None:
            break
        sentence_start = marker.end()
    sentence = value[sentence_start:marker_start] + value[marker_end:sentence_end]
    normalized = " ".join(sentence.casefold().split())
    while normalized and unicodedata.category(normalized[-1]).startswith("P"):
        normalized = normalized[:-1].rstrip()
    return normalized


def _marker_sentence_identities(text: str) -> dict[str, list[str]]:
    """Collect normalized sentence identities for each prose footnote marker."""
    visible, paragraphs = _alignment_paragraphs(text)
    identities: dict[str, list[str]] = defaultdict(list)
    for paragraph in paragraphs:
        start = paragraph["start"]
        prose = visible[start:paragraph["end"]]
        for marker in paragraph["markers"]:
            label = marker["label"]
            identities[label].append(_marker_sentence_identity(
                prose, marker["start"] - start, marker["end"] - start))
    return identities


def _aligned_report_rows(old_text: str, text: str,
                         prior: Sequence[Mapping[str, object]]) -> dict[str, dict[str, object]]:
    """Keep a binding only when its marker sentence is unchanged."""
    old_identities = _marker_sentence_identities(old_text)
    new_identities = _marker_sentence_identities(text)
    alignments: dict[str, dict[str, object]] = {}
    for row in prior:
        marker = row.get("marker")
        row_id = row.get("id")
        if not isinstance(marker, str) or not isinstance(row_id, str):
            continue
        old_matches = old_identities.get(marker, ())
        new_matches = new_identities.get(marker, ())
        unchanged = (len(old_matches) == len(new_matches) == 1
                     and old_matches[0] == new_matches[0])
        alignments[row_id] = {
            "invalidated": not unchanged,
            "marker_labels": [marker] if unchanged else [],
        }
    return alignments


def _sentence_parts(value: str) -> list[str]:
    """Split sentence endings without changing source text."""
    parts = []
    start = 0
    for boundary in _SENTENCE_END.finditer(value):
        parts.append(value[start:boundary.start()])
        start = boundary.end()
    parts.append(value[start:])
    return parts


def _negation_may_span_join(join: str, preceding: str) -> bool:
    return join.casefold() in {"and", "or"} and bool(
        _NEGATION_SCOPE.search(_sentence_parts(preceding)[-1]))


_Passage = tuple[str, int, int]


def _confirmed_comma_clause(clause: str, location: _Passage,
                            prior_clauses: Mapping[_Passage, set[str]],
                            definitions: Mapping[str, _Passage | None]) -> str | None:
    """A comma can delimit a known, still-cited claim without seeding a new one."""
    left, comma, right = clause.rpartition(",")
    if not comma:
        return None
    right = right.strip()
    join = re.match(r"(and|or)\s+", right, re.IGNORECASE)
    candidate = right[join.end():] if join else right
    if _normalized_clause(candidate) not in prior_clauses.get(location, ()):
        return None
    if _NEGATION_SCOPE.search(_SENTENCE_END.split(left)[-1]):
        # Only split a negative left side at ", and" when that entire clause
        # still carries its own independently established citation.
        if not join or join[1].casefold() != "and":
            return None
        marker = _FOOTNOTE_MARKER.search(left)
        if marker is None or marker.end() != len(left):
            return None
        left_claim = _normalized_clause(left[:marker.start()])
        left_location = definitions.get(marker[1])
        if left_location is None or left_claim not in prior_clauses.get(left_location, ()):
            return None
    return candidate


def _report_has_clause(text: str, expected: str) -> bool:
    """Find an exact surviving clause, without treating a paraphrase as a move."""
    target = _normalized_clause(expected)
    if not target:
        return False
    paragraphs = []
    fence = ""
    in_comment = False
    for line in text.splitlines():
        delimiter = _FENCE.match(line)
        if fence:
            if (delimiter and delimiter[1].startswith(fence)
                    and not line[delimiter.end():].strip()):
                fence = ""
            paragraphs.append("")
            continue
        if in_comment or "<!--" in line:
            in_comment = line.rfind("<!--") > line.rfind("-->") or (in_comment and "-->" not in line)
            paragraphs.append("")
            continue
        if delimiter:
            fence = delimiter[1]
            paragraphs.append("")
            continue
        if _FOOTNOTE_DEFINITION.fullmatch(line):
            paragraphs.append("")
            continue
        paragraphs.append(line)
    for block in re.split(r"\n[ \t]*\n", "\n".join(paragraphs)):
        prose_lines = [line for line in block.splitlines() if line.strip()]
        if (not prose_lines or any(line.startswith(("    ", "\t"))
                                   or not line.lstrip()[0].isalpha()
                                   for line in prose_lines)):
            continue
        prose = " ".join(block.split())
        if "`" in prose or "<" in prose:
            continue
        prose = _FOOTNOTE_MARKER.sub("", prose)
        # A conjunction is not a safe ownership boundary: "no evidence that A
        # or B" must not make B look like an independently asserted claim.
        for sentence in _sentence_parts(prose):
            normalized = _normalized_clause(sentence).strip(" \t,:")
            for match in re.finditer(r"(?<!\w)" + re.escape(target) + r"(?!\w)", normalized):
                before = normalized[:match.start()].rstrip()
                after = normalized[match.end():].lstrip()
                if before:
                    join = re.search(r"\b(" + _CLAUSE_JOIN + r")$", before)
                    if not join or _negation_may_span_join(join[1], before[:join.start()]):
                        continue
                if not after or re.match(r",?\s*" + _CLAUSE_JOIN, after):
                    return True
    return False


def _report_footnote_rows(
        path: str, text: str, prior_clauses: Mapping[_Passage, set[str]] | None = None,
) -> tuple[list[tuple[str, str | None, tuple[str, int, int]]],
           dict[str, tuple[str, int, int] | None]]:
    """Recognize prose markers and return all resolvable note definitions."""
    from kernel_request_source_window import _safe_framefit_path

    definitions = {}
    paragraphs = []
    fence = ""
    in_comment = False
    lines = text.splitlines()
    for index, line in enumerate(lines):
        delimiter = _FENCE.match(line)
        if fence:
            if (delimiter and delimiter[1].startswith(fence)
                    and not line[delimiter.end():].strip()):
                fence = ""
            continue
        if in_comment or "<!--" in line:
            in_comment = line.rfind("<!--") > line.rfind("-->") or (in_comment and "-->" not in line)
            paragraphs.append("")
            continue
        if delimiter:
            fence = delimiter[1]
            paragraphs.append("")
            continue
        definition = _FOOTNOTE_DEFINITION.fullmatch(line)
        if definition is None:
            paragraphs.append(line)
            continue
        paragraphs.append("")
        label, target = definition.groups()
        link = _LOCAL_PASSAGE.fullmatch(target.strip())
        place = None
        if (link and label not in definitions and not (
                index + 1 < len(lines) and lines[index + 1].startswith(("    ", "\t")))):
            address, first, last = link.groups()
            address_path = posixpath.normpath(posixpath.join(posixpath.dirname(path), address))
            source = _safe_framefit_path(address_path)
            start, end = int(first), int(last or first)
            if (source and source != path and not address.startswith("/")
                    and not any(part.casefold() in {".git", "backups"} for part in address.split("/"))
                    and start <= end):
                place = (source, start, end)
        definitions[label] = place
    found = []
    for block in re.split(r"\n[ \t]*\n", "\n".join(paragraphs)):
        prose_lines = [line for line in block.splitlines() if line.strip()]
        if any(line.startswith(("    ", "\t")) or not line.lstrip()[0].isalpha()
               for line in prose_lines):
            continue
        prose = " ".join(block.split())
        if "`" in prose or "<" in prose:
            continue
        previous_end = 0
        markers = list(_FOOTNOTE_MARKER.finditer(prose))
        cursor = 0
        while cursor < len(markers):
            group_end = cursor + 1
            while (group_end < len(markers)
                   and not prose[markers[group_end - 1].end():markers[group_end].start()].strip()):
                group_end += 1
            group = markers[cursor:group_end]
            first, last = group[0], group[-1]
            raw_clause = prose[previous_end:first.start()].strip()
            punctuation_before = re.search(r"[.;!?]+[ \t]*$", raw_clause) is not None
            clause = raw_clause.rstrip(".!?; ").strip()
            boundary = _CLAUSE_BOUNDARY.match(prose, last.end())
            if boundary is not None or punctuation_before:
                original = clause if clause and not _AMBIGUOUS_CLAUSE.search(clause) else None
                scoped_negation = False
                join = None
                if boundary is not None:
                    join = re.match(_CLAUSE_JOIN, prose[boundary.end():], re.IGNORECASE)
                    scoped_negation = bool(join and (
                        _negation_may_span_join(join[0], raw_clause + boundary[0])
                        or (join[0].casefold() == "or"
                            and _NO_EVIDENCE_THAT.search(raw_clause))))
                if scoped_negation:
                    # The leading negation may govern both clauses. Preserve
                    # the unresolved span so a later marker cannot seed from
                    # the apparently positive second half.
                    original = None
                for marker in group:
                    location = definitions.get(marker[1])
                    if location is not None:
                        confirmed = original
                        if confirmed is None and prior_clauses and not scoped_negation:
                            confirmed = _confirmed_comma_clause(
                                clause, location, prior_clauses, definitions)
                        found.append((marker[1], confirmed, location))
                if not scoped_negation:
                    if boundary is not None:
                        previous_end = boundary.end() + (join.end() if join else 0)
                    else:
                        following = re.match(r"\s+", prose[last.end():])
                        previous_end = last.end() + (following.end() if following else 0)
            cursor = group_end
    counts = Counter(label for label, _, _ in found)
    return [row for row in found if counts[row[0]] == 1], definitions


def _report_footnotes(path: str, text: str) -> list[tuple[str, str | None, tuple[str, int, int]]]:
    """Recognize plain prose markers and standalone Markdown line-link definitions."""
    return _report_footnote_rows(path, text)[0]


def _report_source(root: Path, path: str, binding: Mapping[str, object]) -> tuple[str, str] | None:
    files = binding.get("product_files")
    if not isinstance(files, Mapping) or path not in files:
        return None
    return _current_source(root, path, binding)


def _passage_digest(source: str, start: int, end: int) -> str | None:
    lines = source.splitlines(keepends=True)
    if end > len(lines):
        return None
    passage = "".join(lines[start - 1:end])
    return hashlib.sha256(passage.encode()).hexdigest() if passage.strip() else None


def _refresh_report_footnotes(runtime: object, root: Path, path: str,
                              binding: Mapping[str, object], report: tuple[str, str]) -> None:
    text, revision = report
    reports = getattr(runtime, "_proposition_footnotes", {})
    if len(text.encode()) > MAX_READ_CHARS:
        reports.pop(path, None)
        return
    prior = reports.get(path, {}).get("rows", ())
    sources = {}

    def current_passage(row: Mapping[str, object]) -> tuple[str, str] | None:
        location = row.get("passage")
        if (not isinstance(location, (tuple, list)) or len(location) != 3
                or not isinstance(location[0], str)
                or type(location[1]) is not int or type(location[2]) is not int):
            return None
        source_path, start, end = location
        if source_path not in sources:
            sources[source_path] = _report_source(root, source_path, binding)
        source = sources[source_path]
        if (source is None
                or _passage_digest(source[0], start, end) != row.get("passage_sha256")):
            return None
        # A whole source file can change outside this passage. Its current
        # digest is rechecked here, while the passage digest protects the edge.
        return source

    validated_prior = []
    for row in prior:
        if not isinstance(row, Mapping):
            continue
        source = current_passage(row)
        if source is not None:
            validated_prior.append({**row, "source_revision": source[1]})
    prior = validated_prior
    prior_clauses = defaultdict(set)
    for row in prior:
        prior_clauses[tuple(row["passage"])].add(_normalized_clause(row["original_clause"]))
    previous_text = reports.get(path, {}).get("text")
    alignments = (_aligned_report_rows(previous_text, text, prior)
                  if isinstance(previous_text, str) else {})
    markers, definitions = _report_footnote_rows(path, text, prior_clauses)
    by_passage = defaultdict(list)
    by_clause = defaultdict(list)
    for item in markers:
        by_passage[item[2]].append(item)
        if item[1] is not None:
            by_clause[_normalized_clause(item[1])].append(item)
    rows = []
    claimed = set()
    retained_clauses = set()
    for row in prior:
        original_clause = _normalized_clause(row["original_clause"])
        alignment = alignments.get(row["id"])
        if alignment is not None and alignment["invalidated"]:
            continue
        # A reused passage identifies evidence, but only a surviving clause
        # can keep its old binding. Marked clauses include comma-merged prose.
        if (alignment is None and original_clause not in by_clause
                and not _report_has_clause(text, row["original_clause"])):
            continue
        passage = tuple(row["passage"])
        if alignment is not None:
            aligned_matches = [label for label in alignment["marker_labels"]
                               if label not in claimed and definitions.get(label) == passage]
            marker = aligned_matches[0] if len(aligned_matches) == 1 else None
            if marker is None:
                continue
        else:
            marker = None
            matches = [item for item in by_clause.get(original_clause, ())
                       if item[0] not in claimed and item[2] == passage]
            marker = matches[0][0] if len(matches) == 1 else None
            if marker is None and len(matches) > 1:
                same_label = [item for item in matches if item[0] == row.get("marker")]
                marker = same_label[0][0] if len(same_label) == 1 else None
            if marker is None:
                # A label may have been left beside another claim during a
                # reorder. Its resolved passage can recover an unaligned row.
                same_passage = [item for item in by_passage.get(passage, ())
                                if item[0] not in claimed]
                if len(same_passage) == 1:
                    marker = same_passage[0][0]
            if marker is None:
                # Keep an uncalled label only while its definition still
                # resolves to the seed passage.
                original_marker = row.get("marker")
                if (isinstance(original_marker, str)
                        and definitions.get(original_marker) == passage):
                    marker = original_marker
        projected_row = {**row, "marker": marker}
        if alignment is not None:
            aligned_clauses = {
                _normalized_clause(clause): clause
                for label, clause, _ in markers
                if label in alignment["marker_labels"] and clause is not None
            }
            if len(aligned_clauses) == 1:
                aligned_clause = next(iter(aligned_clauses.values()))
                if _normalized_clause(aligned_clause) != original_clause:
                    projected_row["original_clause"] = aligned_clause
        rows.append(projected_row)
        retained_clauses.add(_normalized_clause(projected_row["original_clause"]))
        if marker is not None:
            claimed.add(marker)
    # A revised report can retain only exact prior bindings. New markers and
    # rewritten claims have no established identity to inherit evidence from.
    if not isinstance(previous_text, str):
        seen = {row["id"] for row in rows}
        for label, clause, location in markers:
            if label in claimed or clause is None or _normalized_clause(clause) in retained_clauses:
                continue
            source_path, start, end = location
            if source_path not in sources:
                sources[source_path] = _report_source(root, source_path, binding)
            source = sources[source_path]
            passage_hash = _passage_digest(source[0], start, end) if source else None
            if passage_hash is None:
                continue
            key = json.dumps([path, clause, location, source[1], passage_hash]).encode()
            footnote_id = hashlib.sha256(key).hexdigest()[:24]
            if footnote_id not in seen:
                seen.add(footnote_id)
                rows.append({"id": footnote_id, "original_clause": clause, "marker": label,
                             "passage": location, "source_revision": source[1],
                             "passage_sha256": passage_hash})
    if rows or markers:
        reports[path] = {"revision": revision, "rows": rows, "text": text}
        runtime._proposition_footnotes = reports
    else:
        reports.pop(path, None)


def seed_report_footnotes(runtime: object, receipt: Mapping[str, object]) -> None:
    delivery = receipt.get("delivery")
    if (receipt.get("kind") != "read" or receipt.get("result_class") != "OK"
            or not isinstance(delivery, Mapping)
            or delivery.get("delivery_status") not in {"DELIVERED", "REUSED_PROVEN"}
            or getattr(runtime, "_unit_policy", None) is not None):
        return
    root = Path(runtime.owner.root).resolve()
    path = _relative(root, receipt.get("target_path"))
    if path is None or Path(path).suffix.lower() not in {".md", ".markdown"}:
        return
    if delivery.get("revision") != delivery.get("page_bytes_sha256"):
        return  # A clipped read does not establish paragraph or definition ownership.
    binding = runtime.binding()
    report = _report_source(root, path, binding)
    if report is not None and report[1] == delivery.get("revision"):
        _refresh_report_footnotes(runtime, root, path, binding, report)


def report_footnote_projection(runtime: object) -> str | None:
    reports = getattr(runtime, "_proposition_footnotes", {})
    if not reports or getattr(runtime, "_unit_policy", None) is not None:
        return None
    root = Path(runtime.owner.root).resolve()
    binding = runtime.binding()
    sources = {}
    records = []
    projection = None
    for path, report in sorted(reports.items()):
        current = _report_source(root, path, binding)
        if current is None or current[1] != report["revision"]:
            continue
        for row in report["rows"]:
            source_path, start, end = row["passage"]
            if source_path not in sources:
                sources[source_path] = _report_source(root, source_path, binding)
            source = sources[source_path]
            if (source is None or source[1] != row["source_revision"]
                    or _passage_digest(source[0], start, end) != row["passage_sha256"]):
                continue
            record = {**row, "report": path, "passage": [source_path, start, end]}
            candidate = FOOTNOTE_PROJECTION_PREFIX + json.dumps([*records, record], ensure_ascii=True)
            if len(candidate.encode()) <= _MAX_FOOTNOTE_PROJECTION_BYTES:
                records.append(record)
                projection = candidate
    return projection


def _refresh_window(row: Mapping[str, object], source: str, revision: str) -> dict[str, object] | None:
    start, end = row.get("start_line"), row.get("end_line")
    lines = source.splitlines(keepends=True)
    if (type(start) is not int or type(end) is not int or start < 1
            or end < start or start > len(lines)):
        return None
    end = min(end, len(lines))
    content = "".join(lines[start - 1:end])
    return {**dict(row), "revision": revision, "start_line": start, "end_line": end,
            "start_column": 0, "end_column": None, "clip_reason": None,
            "content": content, "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
            "byte_length": len(content.encode())}


def stage_post_edit_windows(runtime: object, path: object) -> None:
    """Remember read ranges before low-level edit callbacks invalidate pins."""
    owner = getattr(runtime, "owner", None)
    root_value = getattr(owner, "root", None)
    if root_value is None:
        return
    try:
        relative = _relative(Path(root_value).resolve(), path)
    except (OSError, RuntimeError, TypeError, ValueError):
        return
    if relative is None:
        return
    rows = getattr(runtime, "_read_reuse_visibility_candidates", None)
    if not isinstance(rows, list):
        return
    pending = getattr(runtime, "_post_edit_pending_windows", None)
    pending = dict(pending) if isinstance(pending, Mapping) else {}
    existing = list(pending.get(relative, ()))
    existing.extend(copy.deepcopy(row) for row in rows
                    if isinstance(row, Mapping) and row.get("path") == relative)
    if existing:
        pending[relative] = existing[-64:]
        runtime._post_edit_pending_windows = pending


def refresh_after_applied_edit(
        runtime: object, receipt: Mapping[str, object], binding: Mapping[str, object],
        changed_paths: object = (),
) -> dict[str, str]:
    """Replace old read candidates on edited paths with current, bound source bytes.

    An unavailable or raced file retires its old windows; it can never leave
    pre-edit content labelled current in the next request.
    """
    if receipt.get("kind") not in _EDIT_KINDS or receipt.get("result_class") != "APPLIED":
        return {}
    root = Path(runtime.owner.root).resolve()
    paths = _changed_paths(root, receipt, changed_paths)
    current = {path: _current_source(root, path, binding) for path in paths}
    reports = getattr(runtime, "_proposition_footnotes", None)
    if reports:
        for path in sorted(paths & reports.keys()):
            source = current[path]
            if source is None or not isinstance(binding.get("product_files"), Mapping):
                reports.pop(path, None)
            else:
                _refresh_report_footnotes(runtime, root, path, binding, source)
    targets = [runtime]
    capture = getattr(runtime, "_active_capture", None)
    if capture is not None and capture is not runtime:
        targets.append(capture)
    pending = getattr(runtime, "_post_edit_pending_windows", None)
    pending = dict(pending) if isinstance(pending, Mapping) else {}
    for target in targets:
        for attribute in ("_read_reuse_visibility_candidates", "_read_reuse_visibility_dropped"):
            rows = getattr(target, attribute, None)
            if not isinstance(rows, list):
                continue
            if attribute.endswith("_candidates") and target is runtime:
                rows = [*rows, *(row for path in paths for row in pending.get(path, ()))]
            refreshed = []
            seen = set()
            for row in rows:
                if (not isinstance(row, Mapping) or not isinstance(row.get("path"), str)
                        or row["path"] not in paths):
                    refreshed.append(row)
                    continue
                if attribute.endswith("_dropped"):
                    continue
                source = current.get(str(row["path"]))
                replacement = _refresh_window(row, *source) if source is not None else None
                if replacement is None:
                    continue
                key = (replacement["path"], replacement["revision"],
                       replacement["start_line"], replacement["end_line"],
                       replacement["content_sha256"])
                if key not in seen:
                    refreshed.append(replacement)
                    seen.add(key)
            setattr(target, attribute, refreshed)
    # A detached request must read its new closure from the bound workspace,
    # never an optional empirical cache populated by an earlier frame.
    for attribute in ("_empirical_frame_sources", "_empirical_current_revisions"):
        cache = getattr(runtime, attribute, None)
        if isinstance(cache, dict):
            for path in paths:
                cache.pop(path, None)
    for path in paths:
        pending.pop(path, None)
    runtime._post_edit_pending_windows = pending
    revisions = {path: source[1] for path, source in current.items() if source is not None}
    previous = getattr(runtime, "_post_edit_refresh", {})
    prior_paths = previous.get("paths", {}) if isinstance(previous, Mapping) else {}
    runtime._post_edit_refresh = {
        "paths": {**prior_paths, **{path: revisions.get(path, "UNAVAILABLE") for path in paths}},
        "product_revision": binding.get("product_revision", binding.get("artifact")),
        "turn": receipt.get("turn"),
    }
    return revisions


def _check_revision(row: Mapping[str, object]) -> str | None:
    for key in ("checked_revision", "product_revision", "revision"):
        value = row.get(key)
        if isinstance(value, str) and value:
            return value
    for key in ("binding", "after_binding"):
        value = row.get(key)
        if isinstance(value, Mapping):
            revision = value.get("product_revision", value.get("artifact"))
            if isinstance(revision, str) and revision:
                return revision
    return None


def _stale_check(row: Mapping[str, object], revision: str | None, edit_turn: object) -> dict:
    if row.get("status") == "STALE":
        return dict(row)
    checked = _check_revision(row)
    if checked == revision and revision is not None:
        return dict(row)
    turn = row.get("turn", row.get("step"))
    if checked is None and type(turn) is int and type(edit_turn) is int and turn > edit_turn:
        return dict(row)
    result = dict(row)
    result.update(status="STALE", relevance="historical_workspace_revision",
                  checked_revision=checked or "UNKNOWN")
    for key in ("result", "result_class", "outcome", "verdict"):
        if key in result:
            result[key] = "STALE"
    for key in ("feedback", "detail", "observation", "summary", "output"):
        if key in result:
            result[key] = "Earlier check predates the applied edit; run it on the current revision."
    return result


def retire_pre_edit_source_windows(
        body: Mapping[str, object], refreshed_paths: Mapping[str, str],
        *, protected_messages: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    """Remove superseded generated source windows before fresh ones are pinned.

    The canonical source-window parser identifies host rendered pages. The
    newest original user suffix remains immutable even if it resembles one.
    """
    from kernel_request_source_window import parse_model_source_window

    result = copy.deepcopy(dict(body))
    messages = result.get("messages")
    if not isinstance(messages, list):
        return result
    protected = (protected_messages if isinstance(protected_messages, Sequence)
                 and not isinstance(protected_messages, (str, bytes, bytearray)) else ())
    retained = []
    for message in messages:
        if (not isinstance(message, Mapping) or message.get("role") != "user"
                or message in protected):
            retained.append(message)
            continue
        metadata = parse_model_source_window(message.get("content"))
        path = metadata.get("path") if isinstance(metadata, Mapping) else None
        if (not isinstance(metadata, Mapping)
                or not isinstance(path, str) or path not in refreshed_paths
                or metadata.get("revision") == refreshed_paths[path]):
            retained.append(message)
    result["messages"] = retained
    return result


def project_post_edit_frame(
        frame: Mapping[str, object], refreshed_paths: Mapping[str, str], *,
        current_product_revision: str | None = None, edit_turn: object = None,
        candidates: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    """Project refreshed windows and revision-labelled checks without altering audit rows."""
    if not refreshed_paths:
        return dict(frame)
    result = copy.deepcopy(dict(frame))
    current = current_product_revision or next(iter(refreshed_paths.values()))
    by_range = {(row["path"], row.get("start_line"), row.get("end_line")): row
                for row in candidates if isinstance(row, Mapping)
                and isinstance(row.get("path"), str)}
    reads = result.get("recent_reads")
    if isinstance(reads, list):
        for row in reads:
            if (not isinstance(row, dict) or not isinstance(row.get("path"), str)
                    or row["path"] not in refreshed_paths):
                continue
            if row.get("file_revision", row.get("revision")) == refreshed_paths[row["path"]]:
                continue
            key = (row.get("path"), row.get("start_line"), row.get("end_line",
                   row.get("selected_end_line")))
            window = by_range.get(key)
            if window is None:
                row.update(content="", status="post_edit_source_unavailable",
                           revision_relevance="historical_file_revision")
            else:
                row.update(content=window["content"], file_revision=window["revision"],
                           omitted_chars=0, status="post_edit_refreshed_source_range",
                           revision_relevance="same_file_revision")
    for key in ("recent_test_feedback", "test_receipts"):
        rows = result.get(key)
        if isinstance(rows, list):
            result[key] = [_stale_check(row, current, edit_turn)
                           if isinstance(row, Mapping) else row for row in rows]
    negatives = result.get("recent_negative_actions")
    if isinstance(negatives, list):
        result["recent_negative_actions"] = [
            _stale_check(row, current, edit_turn)
            if isinstance(row, Mapping) and row.get("tool", row.get("kind")) in _CHECK_KINDS
            else row for row in negatives
        ]
    latest = result.get("latest_receipts")
    if isinstance(latest, dict):
        for key, row in latest.items():
            if isinstance(row, Mapping) and row.get("kind", key) in _CHECK_KINDS:
                latest[key] = _stale_check(row, current, edit_turn)
    return result


__all__ = ["project_post_edit_frame", "refresh_after_applied_edit",
           "retire_pre_edit_source_windows", "stage_post_edit_windows"]
