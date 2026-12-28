"""Task requirement sentences with a per-item accounting request before product code changes.

The spec stage extracts the task's requirements once, before the first model
turn, and keeps each item's verbatim task (or referenced-document) quote. The
main request otherwise shows those requirements only as unknown ids. Until
product code first changes, this module renders the extracted quotes next to
the ``open_requirement_ids`` wire fact and asks the model to account for each
one in its plan before editing.

The list shows verbatim quotes and, when supported, their source headings.
The block provides information and a request. It does not check the model's
answer or delay edits.

The block is the lowest-priority content of a request. Each request offers a
ladder of forms ("rungs"), largest first; ``kernel_requirement_budget`` picks
the first rung whose request needs no capacity response at all, ending with no
block, which is the request without this feature.
"""
from __future__ import annotations

import json
import os
import re
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache

if __package__:
    from .kernel_requirement_heading_scope import HeadingRegion, heading_regions
else:
    from kernel_requirement_heading_scope import HeadingRegion, heading_regions

BLOCK_OPEN = "[TASK REQUIREMENT SENTENCES]"
BLOCK_CLOSE = "[/TASK REQUIREMENT SENTENCES]"
TASK_HEADER = (
    "These are sentences from the task text that the engine's requirement extraction "
    "selected, each quoted verbatim. The list is the engine's extraction and may be "
    "incomplete; the task text itself is authoritative."
)
DOCUMENT_HEADER = (
    "These are sentences from the task text and the documents it references that the "
    "engine's requirement extraction selected, each quoted verbatim. The list is the "
    "engine's extraction and may be incomplete; the task text and its documents are "
    "authoritative."
)
_DOCUMENT_CONTEXT_HEADER = (
    "Verbatim task and document sentences. The originals are authoritative. "
    "The list may be incomplete. Headings give context only."
)
ACCOUNTING_LINE = (
    "Before making edits, account for every item above by its T number in your plan, "
    "one short line per item: say where your planned change handles it, or why the task "
    "does not require it. Then make your edits."
)
GAP_PREFIX = "No extracted item quotes a sentence from these parts, so read them in the task text: "
EMPTY_TEXT = (
    "The engine's requirement extraction produced no items for this task; "
    "the task text itself is authoritative."
)
FAILED_TEXT = (
    "The engine's requirement extraction did not produce a list for this run; "
    "the task text itself is authoritative."
)
PENDING_TEXT = (
    "The engine's requirement extraction has not finished yet, so this list is not ready; "
    "the task text itself is authoritative."
)
NOT_SHOWN_TEXT = (
    "The engine's requirement list ({count}) did not fit in this request and is not shown; "
    "the task text itself is authoritative."
)

CARRY_OPEN = "[YOUR PREVIOUS TURN]"
CARRY_CLOSE = "[/YOUR PREVIOUS TURN]"
CARRY_INTRO = {
    "length": ("Your previous turn hit the output limit before it made a tool call. These parts "
               "of it are repeated here because your accounting may be in them."),
    "no_action": ("Your previous turn ended without a tool call. These parts of it are repeated "
                  "here because your accounting may be in them."),
}
REASONING_LABEL = "[That turn's reasoning, complete]"
OPENING_LABEL = "[Start of that turn's reasoning: its first {shown} of {total} bytes]"
REPLY_LABEL = "[That turn's reply text, complete]"
REPLY_CUT_LABEL = "[Start of that turn's reply text: its first {shown} of {total} bytes]"

MAX_ITEM_BYTES = 16 * 1024
MAX_ITEMS = 128
MAX_QUOTE_CHARS = 1_200
MAX_GAP_LABELS = 12
MAX_OPENING_BYTES = 4 * 1024
MAX_REPLY_BYTES = 4 * 1024
_MAX_OCCURRENCES = 64
MAX_SENTENCE_CHARS = 600
# Inline markup the extractor is known to drop from its quotes.
_DROPPED_MARKUP = frozenset("`*")
_ITEM_LINE = re.compile(r"[ \t]*(?:[-*+]|\d+(?:\.\d+)*[.)]|\|)[ \t]+")
_HEADING_LINE = re.compile(r"[ \t]*#{1,6}[ \t]+")

SPEC_STATE_ATTR = "_spec_obligation_extraction_state"
SPEC_STATE_KEY = "spec_obligations"
CARRY_KEY = "requirement_accounting_carry"
# Off in the engine and on in the shipped profiles; off keeps every request, the capped-turn
# carry and the checkpointed extraction state exactly as before this feature.
SWITCH = "STATEFRAME_REQUIREMENT_ACCOUNTING"
STAGE_ATTR = "_spec_obligation_stage"
STAGE_PENDING = "pending"
FAILED_ATTR = "_blind_witness_initialization_failed"

# JSON keeps these raw; line-anchored parsers (str.splitlines) treat them as breaks.
_LINE_BREAK_ESCAPES = {"\u0085": "\\u0085", "\u2028": "\\u2028", "\u2029": "\\u2029"}
# The host appends this note to a cut document; it is not document text.
_TRUNCATION_NOTE = re.compile(r"\[truncated: showing \d+ of \d+ bytes\]\n?\Z")


# --- extraction ------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Placement:
    """A distinct enclosing sentence in the assembled spec, before display grouping."""

    start: int
    end: int
    in_document: bool
    part: int | None


@dataclass(frozen=True, slots=True)
class Item:
    quote: str
    start: int
    in_document: bool
    placements: tuple[Placement, ...] = ()
    headings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _Spans:
    task_end: int
    documents: tuple[tuple[int, int], ...]
    parts: tuple[tuple[int, int, str], ...]
    heading_regions: tuple[HeadingRegion, ...]


@dataclass(frozen=True, slots=True)
class Extraction:
    """The verbatim items of one extraction, in extraction order, duplicates collapsed."""

    items: tuple[Item, ...]
    unquoted: int
    gaps: tuple[str, ...]
    parts: tuple[tuple[int, int, str], ...] = ()
    ambiguous: int = 0


def _escaped_quote(text: str) -> str:
    """The quote as one JSON string literal on one line (verbatim once decoded)."""
    rendered = json.dumps(text, ensure_ascii=False)
    for raw, escaped in _LINE_BREAK_ESCAPES.items():
        rendered = rendered.replace(raw, escaped)
    return rendered


def _clause_parts(task: str) -> list[tuple[int, int, str]]:
    from kernel_spec_obligations import _NUMBERED_LINE

    starts: list[tuple[int, str]] = []
    offset = 0
    for line in task.splitlines(keepends=True):
        match = _NUMBERED_LINE.match(line.rstrip("\r\n"))
        if match is not None:
            starts.append((offset, "clause " + match.group("number")))
        offset += len(line)
    return [(start, starts[index + 1][0] if index + 1 < len(starts) else len(task), label)
            for index, (start, label) in enumerate(starts)]


def _spans(spec_text: str) -> _Spans:
    """Task end, each document's verbatim content span, and the labelled parts."""
    from kernel_spec_sources import _sections, split_spec

    task, blocks = split_spec(spec_text)
    task_end = len(task) if blocks or task != spec_text else len(spec_text)
    documents: list[tuple[int, int]] = []
    heading_context: list[HeadingRegion] = []
    parts = _clause_parts(spec_text[:task_end])
    for block in blocks:
        start, end = int(block.start), int(block.end)
        note = _TRUNCATION_NOTE.search(spec_text, start, end)
        if note is not None:
            end = note.start()
        elif block.path.lower().endswith((".md", ".markdown")):
            heading_context.extend(heading_regions(spec_text, start, end))
        documents.append((start, end))
        sections = _sections(spec_text, block)
        for index, (section_start, label) in enumerate(sections):
            stop = min(sections[index + 1][0] if index + 1 < len(sections) else end, end)
            text = spec_text[section_start:stop]
            if " § " in label:
                # A heading section's own text starts after its heading line.
                text = text.split("\n", 1)[1] if "\n" in text else ""
            if text.strip():
                parts.append((section_start, stop, label))
    return _Spans(task_end, tuple(documents), tuple(parts), tuple(heading_context))


def _region(spans: _Spans, start: int, end: int) -> tuple[int, int, bool] | None:
    """The task or document content span holding [start, end), and whether it is a document."""
    if end <= spans.task_end:
        return 0, spans.task_end, False
    for low, high in spans.documents:
        if low <= start and end <= high:
            return low, high, True
    return None


def _tolerant_index(text: str) -> tuple[str, tuple[int, ...]]:
    """``text`` without the markup extractors drop, whitespace runs as one space, with source offsets."""
    kept: list[str] = []
    offsets: list[int] = []
    previous_space = False
    for index, char in enumerate(text):
        if char in _DROPPED_MARKUP:
            continue
        if char.isspace():
            if previous_space:
                continue
            char = " "
        previous_space = char == " "
        kept.append(char)
        offsets.append(index)
    return "".join(kept), tuple(offsets)


@lru_cache(maxsize=8)
def _tolerant_text(text: str) -> tuple[str, tuple[int, ...]]:
    return _tolerant_index(text)


def _occurrences(spec_text: str, quote: str, *, tolerant: bool) -> list[tuple[int, int]]:
    found: list[tuple[int, int]] = []
    if not tolerant:
        cursor = 0
        while len(found) < _MAX_OCCURRENCES and (start := spec_text.find(quote, cursor)) >= 0:
            found.append((start, start + len(quote)))
            cursor = start + 1
        return found
    stripped, offsets = _tolerant_text(spec_text)
    needle = _tolerant_index(quote)[0].strip()
    if not needle:
        return found
    cursor = 0
    while len(found) < _MAX_OCCURRENCES and (start := stripped.find(needle, cursor)) >= 0:
        found.append((offsets[start], offsets[start + len(needle) - 1] + 1))
        cursor = start + 1
    return found


def _locations(spec_text: str, spans: _Spans, source: object) -> list[tuple[int, int, int, int, bool]]:
    """Source spans (start, end, region low, region high, in document) that verbatim match the quote.

    An exact match is preferred, at the spec record's own position when that is
    one; otherwise the match ignores only inline markup the extractor drops
    (backticks, emphasis asterisks) and line wrapping, and the span is always
    the source's own text.
    """
    if not isinstance(source, Mapping):
        return []
    quote = source.get("quote")
    if not isinstance(quote, str) or not quote.strip():
        return []
    recorded = source.get("start")
    if type(recorded) is int and recorded >= 0:
        end = recorded + len(quote)
        supplied = source.get("end", end)
        if type(supplied) is int and supplied == end and spec_text[recorded:end] == quote:
            region = _region(spans, recorded, end)
            if region is not None:
                return [(recorded, end, *region)]
    for tolerant in (False, True):
        placed = [(start, end, *region) for start, end in _occurrences(spec_text, quote, tolerant=tolerant)
                  if (region := _region(spans, start, end)) is not None]
        if placed:
            return placed
    return []


def _line_bounds(text: str, low: int, high: int, index: int) -> tuple[int, int]:
    start = max(low, text.rfind("\n", low, index) + 1)
    end = text.find("\n", index, high)
    return start, high if end < 0 else end


def _is_block_line(line: str) -> bool:
    return bool(_ITEM_LINE.match(line) or _HEADING_LINE.match(line))


def _initial_before(text: str, boundary: int, low: int) -> bool:
    """Whether a sentence boundary follows a one-letter word and a period (an initial, unclear)."""
    head = text[low:boundary].rstrip()
    return re.search(r"(?:^|[^A-Za-z])[A-Za-z]\.$", head) is not None


def _enclosing(text: str, low: int, high: int, start: int, end: int) -> tuple[int, int] | None:
    """The sentence, list item, table row or heading that holds [start, end); None when unclear."""
    line_start, line_end = _line_bounds(text, low, high, start)
    line = text[line_start:line_end]
    probe_start = line_start
    while (line[:1].isspace() and line.strip() and not _is_block_line(line)
           and probe_start > low):
        # An indented line may continue the list item above it.
        previous_start, previous_end = _line_bounds(text, low, high, probe_start - 1)
        previous = text[previous_start:previous_end]
        if not previous.strip():
            break
        if _ITEM_LINE.match(previous) and not previous.lstrip().startswith("|"):
            line_start, line_end, line = previous_start, previous_end, previous
            break
        if not previous[:1].isspace():
            break
        probe_start = previous_start
    marker = _ITEM_LINE.match(line) or _HEADING_LINE.match(line)
    if marker is not None:
        unit_start, unit_end = min(start, line_start + marker.end()), line_end
        if _ITEM_LINE.match(line) and not line.lstrip().startswith("|"):
            while unit_end < high:
                next_start, next_end = _line_bounds(text, low, high, unit_end + 1)
                following = text[next_start:next_end]
                if (not following.strip() or not following[:1].isspace()
                        or _is_block_line(following)):
                    break
                unit_end = next_end
        if end > unit_end:
            return None
    else:
        paragraph_start = line_start
        while paragraph_start > low:
            previous_start, previous_end = _line_bounds(text, low, high, paragraph_start - 1)
            previous = text[previous_start:previous_end]
            if not previous.strip() or _is_block_line(previous):
                break
            paragraph_start = previous_start
        paragraph_end = _line_bounds(text, low, high, max(start, end - 1))[1]
        while paragraph_end < high:
            next_start, next_end = _line_bounds(text, low, high, paragraph_end + 1)
            following = text[next_start:next_end]
            if not following.strip() or _is_block_line(following):
                break
            paragraph_end = next_end
        from kernel_sentence_boundaries import sentence_ranges

        ranges = [(paragraph_start + left, paragraph_start + right)
                  for left, right in sentence_ranges(text[paragraph_start:paragraph_end])]
        covering = [(left, right) for left, right in ranges if left < end and right > start]
        if not covering:
            return None
        unit_start, unit_end = covering[0][0], covering[-1][1]
        if _initial_before(text, unit_start, paragraph_start) or _initial_before(
                text, unit_end, paragraph_start):
            return None
    while unit_end > unit_start and text[unit_end - 1].isspace():
        unit_end -= 1
    while unit_start < unit_end and text[unit_start].isspace():
        unit_start += 1
    if not (unit_start <= start and end <= unit_end) or unit_end - unit_start > MAX_SENTENCE_CHARS:
        return None
    return unit_start, unit_end


def _shown_spans(spec_text: str, spans: _Spans, source: object) -> list[tuple[int, int, bool]]:
    """What to show for one item: each distinct enclosing sentence (or the bare match), verbatim."""
    shown: list[tuple[int, int, bool]] = []
    for start, end, low, high, in_document in _locations(spec_text, spans, source):
        unit = _enclosing(spec_text, low, high, start, end) or (start, end)
        if all(unit != (left, right) for left, right, _ in shown):
            shown.append((*unit, in_document))
    return shown


def _row_source(row: object) -> object:
    return row.get("source") if isinstance(row, Mapping) else getattr(row, "source", None)


def _has_independent_source(text: str, source: object, low: int, high: int) -> bool:
    """Require one recorded literal inside the displayed interval."""
    if not isinstance(source, Mapping):
        return False
    quote, start, end = (source.get(key) for key in ("quote", "start", "end"))
    return (
        isinstance(quote, str) and bool(quote.strip())
        and type(start) is int and type(end) is int
        and low <= start < end <= high and end - start == len(quote)
        and text.find(quote) == start and text.find(quote, start + 1) < 0
    )


def extraction(spec_text: str, rows: Sequence[object]) -> Extraction:
    spans = _spans(spec_text)
    starts = [part[0] for part in spans.parts]
    first: dict[str, tuple[int, bool]] = {}
    placed: dict[str, dict[int, Placement]] = {}
    unscoped: set[str] = set()
    covered: set[int] = set()
    ambiguous = 0
    unquoted = 0
    for row in rows:
        source = _row_source(row)
        shown = _shown_spans(spec_text, spans, source)
        if not shown:
            unquoted += 1
            continue
        # Search can find several sentences for a single fragment. Keep showing
        # the alternatives, but do not assign an extraction to every candidate.
        if len(shown) > 1:
            ambiguous += 1
        for start, end, in_document in shown:
            text = spec_text[start:end]
            first.setdefault(text, (start, in_document))
            if (len(shown) > 1 or not in_document
                    or not _has_independent_source(spec_text, source, start, end)):
                unscoped.add(text)
            if len(shown) > 1:
                continue
            index = bisect_right(starts, start) - 1
            part = index if index >= 0 and end <= spans.parts[index][1] else None
            if part is not None:
                covered.add(part)
            placed.setdefault(text, {})[start] = Placement(start, end, in_document, part)
    items: list[Item] = []
    for text, (start, in_document) in first.items():
        matches = tuple(placed.get(text, {}).values())
        headings: tuple[str, ...] = ()
        if len(matches) == 1 and text not in unscoped and len(text) <= MAX_QUOTE_CHARS:
            (match,) = matches
            headings = next((chain for low, high, chain in spans.heading_regions
                             if low <= match.start < match.end <= high), ())
        items.append(Item(text, start, in_document or any(p.in_document for p in matches),
                          matches, headings))
    gaps = tuple(label for index, (_, _, label) in enumerate(spans.parts) if index not in covered)
    return Extraction(tuple(items), unquoted, gaps, spans.parts, ambiguous)


# --- rendering -------------------------------------------------------------

def _plural(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def _wrap(lines: Sequence[str]) -> str:
    return "\n".join((BLOCK_OPEN, *lines, BLOCK_CLOSE))


def _item_line(number: int, quote: str) -> str:
    suffix = ""
    if len(quote) > MAX_QUOTE_CHARS:
        suffix = f" [quote cut: first {MAX_QUOTE_CHARS} of {len(quote)} characters shown]"
        quote = quote[:MAX_QUOTE_CHARS]
    return f"- T{number}: {_escaped_quote(quote)}{suffix}"


def _gap_line(gaps: Sequence[str], *, ambiguous: bool = False) -> str:
    shown = list(gaps[:MAX_GAP_LABELS])
    rest = len(gaps) - len(shown)
    tail = f"; and {_plural(rest, 'more part', 'more parts')}" if rest else ""
    prefix = "Check these parts without a confirmed source match: " if ambiguous else GAP_PREFIX
    return prefix + "; ".join(shown) + tail + "."


def _source_offsets(item: Item) -> dict[int | None, int] | None:
    """One position per owner when the sentence has several independent contexts."""
    if len(item.placements) < 2:
        return None
    owners: dict[int | None, int] = {}
    for match in item.placements:
        owners.setdefault(match.part, match.start)
    return owners if len(owners) > 1 else None


def _sources(number: int, item: Item, found: Extraction) -> str | None:
    """Show independent contexts, not a second copy of a sentence or a claim of completion."""
    owners = _source_offsets(item)
    if owners is None:
        return None
    labels = []
    for index, offset in list(owners.items())[:3]:
        if index is None:
            labels.append(f"source at character {offset}")
        else:
            label = found.parts[index][2]
            labels.append(f"{_escaped_quote(label)} at character {offset}")
    rest = len(owners) - len(labels)
    suffix = f" (+{rest} more)" if rest else ""
    return f"  T{number} occurs in " + ", ".join(labels) + suffix


def item_lines(found: Extraction) -> list[str]:
    """Every renderable item line under the byte and item caps, in order."""
    lines: list[str] = []
    used = 0
    for number, item in enumerate(found.items, start=1):
        line = _item_line(number, item.quote)
        size = len(line.encode("utf-8")) + 1
        if len(lines) >= MAX_ITEMS or (lines and used + size > MAX_ITEM_BYTES):
            break
        lines.append(line)
        used += size
    return lines


def _add_heading_context(body: list[str], contexts: Mapping[int, tuple[int, tuple[str, ...]]],
                         remaining: int) -> list[str]:
    """Spend only bytes saved from the original document preamble and spare item space."""
    budget = len(DOCUMENT_HEADER) - len(_DOCUMENT_CONTEXT_HEADER)
    accepted: dict[int, str] = {}
    for index, (number, headings) in contexts.items():
        if sum(map(len, headings)) > min(remaining, budget):
            continue
        labels = ", ".join(_escaped_quote(heading) for heading in headings)
        line = f"  T{number} source headings: {labels}"
        size = len(line.encode("utf-8")) + 1
        # JSON adds a two-byte line break. The quotes around the string are shared.
        wire_size = len(json.dumps(line, ensure_ascii=True))
        if max(size, wire_size) <= budget and size <= remaining:
            budget -= max(size, wire_size)
            remaining -= size
            accepted[index] = line
    if not accepted:
        return body
    scoped = [_DOCUMENT_CONTEXT_HEADER]
    for index, line in enumerate(body[1:], start=1):
        scoped.append(line)
        if index in accepted:
            scoped.append(accepted[index])
    return scoped


def render(found: Extraction, *, limit: int | None = None, show_sources: bool = True) -> str:
    """The block showing at most ``limit`` items (None: as many as the caps allow)."""
    unquoted_line = (
        f"{_plural(found.unquoted, 'extracted item has', 'extracted items have')} no verbatim "
        f"task sentence and {'is' if found.unquoted == 1 else 'are'} not listed."
    ) if found.unquoted else None
    if not found.items:
        if not found.unquoted:
            return _wrap((EMPTY_TEXT,))
        lines = [(f"The engine extracted {_plural(found.unquoted, 'item', 'items')}, but none has a "
                  "verbatim task sentence, so none is listed; the task text itself is authoritative.")]
        if found.gaps:
            lines.append(_gap_line(found.gaps))
        return _wrap(lines)
    lines = item_lines(found)
    if limit is not None:
        lines = lines[:max(1, limit)]
    shown = found.items[:len(lines)]
    header = DOCUMENT_HEADER if any(item.in_document for item in shown) else TASK_HEADER
    body = [header]
    contexts: dict[int, tuple[int, tuple[str, ...]]] = {}
    omitted_sources = 0
    remaining = MAX_ITEM_BYTES - sum(len(line.encode("utf-8")) + 1 for line in lines)
    for number, (line, item) in enumerate(zip(lines, shown, strict=True), start=1):
        body.append(line)
        if item.headings:
            contexts[len(body) - 1] = (number, item.headings)
        locations = _sources(number, item, found) if show_sources else None
        if locations:
            size = len(locations.encode("utf-8")) + 1
            if size <= remaining:
                body.append(locations)
                remaining -= size
            else:
                omitted_sources += 1
    if omitted_sources:
        body.append(f"Repeated sentences with source locations omitted for space: {omitted_sources}.")
    hidden = len(found.items) - len(lines)
    if hidden:
        body.append(
            f"The list was cut to fit the request: {_plural(hidden, 'more item is', 'more items are')}"
            " not shown."
        )
    if unquoted_line is not None:
        body.append(unquoted_line)
    if found.ambiguous:
        body.append(f"Source placement is ambiguous for {found.ambiguous} extracted "
                    f"{'item' if found.ambiguous == 1 else 'items'}. Check the alternatives against the original text.")
    if found.gaps:
        body.append(_gap_line(found.gaps, ambiguous=bool(found.ambiguous)))
    body.append(ACCOUNTING_LINE)
    if contexts and header == DOCUMENT_HEADER:
        body = _add_heading_context(body, contexts, remaining)
    return _wrap(body)


def not_shown(found: Extraction) -> str:
    """One truthful line for a list that does not fit at all."""
    return _wrap((NOT_SHOWN_TEXT.format(count=_plural(len(found.items), "item", "items")),))


# --- carry: the newest no-action turn's own accounting ---------------------

def _utf8(text: str) -> int:
    return len(text.encode("utf-8"))


def _head(value: str, limit: int) -> str:
    return value.encode("utf-8", "replace")[:max(0, limit)].decode("utf-8", "ignore")


def carry_record(*, cause: str, reasoning: str, note_tail_bytes: int, reply: str) -> dict[str, object] | None:
    """The parts of a no-action turn its working note does not hold, bounded.

    ``note_tail_bytes`` is how much of the reasoning's end the base working note
    already carries; the opening kept here never overlaps it.
    """
    total = _utf8(reasoning)
    opening = _head(reasoning, min(MAX_OPENING_BYTES, max(0, total - max(0, note_tail_bytes))))
    shown_reply = _head(reply, MAX_REPLY_BYTES)
    if not opening.strip() and not shown_reply.strip():
        return None
    return {
        "cause": "length" if cause == "length" else "no_action",
        "opening": opening if opening.strip() else "",
        "reasoning_bytes": total,
        "reply": shown_reply if shown_reply.strip() else "",
        "reply_bytes": _utf8(reply),
    }


def render_carry(carry: Mapping[str, object]) -> str | None:
    """The carried parts with labels that state exactly what is shown."""
    opening = carry.get("opening")
    reply = carry.get("reply")
    total = carry.get("reasoning_bytes")
    reply_total = carry.get("reply_bytes")
    if (not isinstance(opening, str) or not isinstance(reply, str) or type(total) is not int
            or type(reply_total) is not int or not (opening or reply)):
        return None
    lines = [CARRY_OPEN, CARRY_INTRO["length" if carry.get("cause") == "length" else "no_action"]]
    if opening:
        shown = _utf8(opening)
        lines += [REASONING_LABEL if shown >= total else
                  OPENING_LABEL.format(shown=shown, total=total), opening]
    if reply:
        shown = _utf8(reply)
        lines += [REPLY_LABEL if shown >= reply_total else
                  REPLY_CUT_LABEL.format(shown=shown, total=reply_total), reply]
    lines.append(CARRY_CLOSE)
    return "\n".join(lines)


def stored_carry(runtime: object) -> Mapping[str, object] | None:
    holder = getattr(runtime, SPEC_STATE_ATTR, None)
    carry = holder.get(CARRY_KEY) if isinstance(holder, Mapping) else None
    return carry if isinstance(carry, Mapping) else None


def store_carry(runtime: object, carry: Mapping[str, object] | None) -> None:
    """Replace the carry; only the newest no-action turn ever has one."""
    if not enabled():
        return
    holder = getattr(runtime, SPEC_STATE_ATTR, None)
    if not isinstance(holder, dict):
        return
    if carry is None:
        holder.pop(CARRY_KEY, None)
    else:
        holder[CARRY_KEY] = dict(carry)


# --- lifetime: product code changed by any means ---------------------------

def _row_result(row: Mapping[str, object]) -> str:
    for key in ("result_class", "result", "observed_result"):
        value = str(row.get(key, "") or "").strip().upper()
        if value:
            return value
    return ""


def _row_paths(row: Mapping[str, object]) -> list[str]:
    paths: list[str] = []
    for key in ("target_path", "path"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            paths.append(value)
    for key in ("changed_files", "effects"):
        rows = row.get(key)
        if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
            paths.extend(str(item["path"]) for item in rows
                         if isinstance(item, Mapping) and isinstance(item.get("path"), str))
    attempt = row.get("attempt")
    if isinstance(attempt, Mapping) and isinstance(attempt.get("path"), str):
        paths.append(str(attempt["path"]))
    return paths


def product_changed(runtime: object) -> bool:
    """Whether product code has changed by any means since the run started.

    Durable evidence only: an applied action receipt (any edit tool, file
    creation, or a shell command's recorded file effects) naming a product
    path, or the green lock's applied-product-edit record. Test files are not
    product code.
    """
    from kernel_green_lock import is_product_path

    owner = getattr(runtime, "owner", None)
    receipts = getattr(owner, "_receipts", ()) if owner is not None else ()
    if isinstance(receipts, Sequence):
        for row in receipts:
            if (isinstance(row, Mapping) and _row_result(row) == "APPLIED"
                    and any(is_product_path(path) for path in _row_paths(row))):
                return True
    return getattr(getattr(runtime, "green_lock", None), "_product_edit_applied", False) is True


# --- the ladder of forms one request may carry ------------------------------

Rung = tuple[object, ...]
NONE_RUNG: Rung = ("none",)
SOURCE_LIST = "list_with_sources"


def _spec_state(runtime: object) -> tuple[str, Sequence[object]] | None:
    holder = getattr(runtime, SPEC_STATE_ATTR, None)
    state = holder.get(SPEC_STATE_KEY) if isinstance(holder, Mapping) else None
    if state is None:
        return None
    if isinstance(state, Mapping):
        record = state.get("spec")
        text = record.get("text") if isinstance(record, Mapping) else None
        rows = state.get("obligations")
    else:
        text = getattr(state, "task_text", None)
        rows = getattr(state, "obligations", None)
    if not isinstance(text, str) or not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return None
    return text, rows


@dataclass(frozen=True, slots=True)
class Plan:
    """Every form this request may carry, largest first, ending with no block."""

    rungs: tuple[Rung, ...]
    found: Extraction | None
    text: str | None
    carry: str | None

    def render(self, rung: Rung) -> str | None:
        kind = rung[0] if rung else "none"
        if kind == "text":
            return self.text
        if kind == "note" and self.found is not None:
            return not_shown(self.found)
        if kind in ("list", SOURCE_LIST) and self.found is not None:
            limit = rung[1] if type(rung[1]) is int else None
            block = render(self.found, limit=limit, show_sources=kind == SOURCE_LIST)
            if rung[2] is True and self.carry is not None:
                block += "\n" + self.carry
            return block
        return None


def enabled() -> bool:
    """Only the exact value "on" shows the requirement list; anything else keeps the old requests."""
    return os.environ.get(SWITCH, "off") == "on"


def plan(runtime: object) -> Plan:
    """The ladder for a main request built now; only ``NONE_RUNG`` once product code changed."""
    none = Plan((NONE_RUNG,), None, None, None)
    if runtime is None or not enabled() or product_changed(runtime):
        return none
    extracted = _spec_state(runtime)
    if extracted is not None:
        found = extraction(*extracted)
        if not found.items:
            return Plan((("text",), NONE_RUNG), found, render(found), None)
        carry_value = stored_carry(runtime)
        carry = render_carry(carry_value) if carry_value is not None else None
        count = len(item_lines(found))
        rungs: list[Rung] = []
        # Locations get one attempt. Shed them before the plain list or its carry.
        if any(_source_offsets(item) for item in found.items[:count]):
            rungs.append((SOURCE_LIST, None, carry is not None))
        if carry is not None:
            rungs.append(("list", None, True))
        rungs.append(("list", None, False))
        for limit in (count // 2, count // 4):
            if 1 <= limit < int(rungs[-1][1] or count):
                rungs.append(("list", limit, False))
        rungs += [("note",), NONE_RUNG]
        return Plan(tuple(rungs), found, None, carry)
    if getattr(runtime, FAILED_ATTR, None) is True:
        text = _wrap((FAILED_TEXT,))
    elif getattr(runtime, STAGE_ATTR, None) == STAGE_PENDING:
        text = _wrap((PENDING_TEXT,))
    elif getattr(runtime, STAGE_ATTR, None) is not None:
        # The stage finished without a stored extraction: say so, never "pending".
        text = _wrap((FAILED_TEXT,))
    else:
        return none
    return Plan((("text",), NONE_RUNG), None, text, None)


def asks_accounting(block: object) -> bool:
    return isinstance(block, str) and ACCOUNTING_LINE in block


__all__ = [
    "ACCOUNTING_LINE",
    "BLOCK_CLOSE",
    "BLOCK_OPEN",
    "CARRY_CLOSE",
    "CARRY_INTRO",
    "CARRY_KEY",
    "CARRY_OPEN",
    "DOCUMENT_HEADER",
    "EMPTY_TEXT",
    "FAILED_TEXT",
    "GAP_PREFIX",
    "MAX_GAP_LABELS",
    "MAX_ITEMS",
    "MAX_ITEM_BYTES",
    "MAX_OPENING_BYTES",
    "MAX_QUOTE_CHARS",
    "MAX_REPLY_BYTES",
    "NONE_RUNG",
    "NOT_SHOWN_TEXT",
    "OPENING_LABEL",
    "PENDING_TEXT",
    "REASONING_LABEL",
    "REPLY_CUT_LABEL",
    "REPLY_LABEL",
    "SOURCE_LIST",
    "STAGE_ATTR",
    "STAGE_PENDING",
    "TASK_HEADER",
    "Extraction",
    "Item",
    "Plan",
    "asks_accounting",
    "carry_record",
    "extraction",
    "item_lines",
    "not_shown",
    "plan",
    "product_changed",
    "render",
    "render_carry",
    "store_carry",
    "stored_carry",
]
