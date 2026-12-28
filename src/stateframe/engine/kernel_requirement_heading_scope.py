"""Verbatim heading context for a deliberately small subset of Markdown."""
from __future__ import annotations

import re

HeadingRegion = tuple[int, int, tuple[str, ...]]
_HEADING = re.compile(r"(#{1,6})[ \t]+(.+)")
_FENCE = re.compile(r"(`{3,}|~{3,})(.*)")
_FENCE_CLOSE = re.compile(r" {0,3}(`{3,}|~{3,})[ \t]*")
_SETEXT = re.compile(r"(?:=+|-+)[ \t]*")
_NESTED = re.compile(r"(?:[-+*]|\d+[.)])[ \t]+(?:#|`{3,}|~{3,}|>|<)")


def heading_regions(text: str, start: int, end: int) -> tuple[HeadingRegion, ...]:
    """Find body spans under exact top-level ATX outlines, omitting fenced blocks.

    Decline outlines with unsupported containers or heading syntax. The caller
    can still show the original quote using its normal accounting behavior.
    """
    headings: list[tuple[int, str]] = []
    regions: list[HeadingRegion] = []
    position = content_start = start
    fence = ""
    for raw in text[start:end].splitlines(keepends=True):
        line = raw.rstrip("\r\n")
        stop = position + len(raw)
        if not raw.endswith("\n") and stop < end:
            return ()
        marker = (_FENCE_CLOSE if fence else _FENCE).fullmatch(line)
        if fence:
            if marker and marker[1].startswith(fence):
                fence = ""
                content_start = stop
        elif marker:
            if marker[1][0] == "`" and "`" in marker[2]:
                return ()
            if headings and content_start < position:
                regions.append((content_start, position, tuple(title for _, title in headings)))
            fence = marker[1]
        elif (
            line.startswith((">", "<", ":::", "\ufeff"))
            or "<!--" in line
            or _SETEXT.fullmatch(line)
            or _NESTED.match(line)
            or (line.lstrip(" \t") != line and line.strip())
        ):
            return ()
        elif line.startswith("#"):
            heading = _HEADING.fullmatch(line)
            if heading is None or not heading[2].strip(" \t#"):
                return ()
            if headings and content_start < position:
                regions.append((content_start, position, tuple(title for _, title in headings)))
            level = len(heading[1])
            while headings and level <= headings[-1][0]:
                headings.pop()
            headings.append((level, line))
            content_start = stop
        position = stop
    if fence:
        return ()
    if headings and content_start < end:
        regions.append((content_start, end, tuple(title for _, title in headings)))
    return tuple(regions)
