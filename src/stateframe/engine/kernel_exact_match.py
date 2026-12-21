"""Exact edit anchors count starting positions, including overlapping matches."""

from __future__ import annotations

from array import array
from typing import TypeVar

Text = TypeVar("Text", str, bytes)


def first_two_starts(source: Text, needle: Text, start: int = 0,
                     end: int | None = None) -> tuple[int, int]:
    """Return the first and next complete match in the specified interval, or -1."""
    if not needle:
        return -1, -1
    lower, upper, _ = slice(start, end).indices(len(source))
    first = source.find(needle, lower, upper)
    if first < 0:
        return -1, -1
    return first, source.find(needle, first + 1, upper)


def unique_exact_match(source: Text, needle: Text, start: int = 0,
                       end: int | None = None) -> bool:
    first, second = first_two_starts(source, needle, start, end)
    return first >= 0 and second < 0


def _linear_count(source: Text, needle: Text, start: int, end: int) -> int:
    """Count overlapping starts in a dense suffix in linear time (KMP)."""
    width = len(needle)
    prefix = array("Q", [0]) * width
    matched = 0
    for index in range(1, width):
        while matched and needle[index] != needle[matched]:
            matched = prefix[matched - 1]
        if needle[index] == needle[matched]:
            matched += 1
        prefix[index] = matched

    total = 0
    matched = 0
    for index in range(start, end):
        while matched and source[index] != needle[matched]:
            matched = prefix[matched - 1]
        if source[index] == needle[matched]:
            matched += 1
        if matched == width:
            total += 1
            matched = prefix[matched - 1]
    return total


def count_exact_matches(source: Text, needle: Text, start: int = 0,
                        end: int | None = None) -> int:
    """Exact diagnostic count without a list of match locations.

    Use native searches for sparse matches. A dense, periodic key can make
    repeated searches recheck long matching prefixes; once their cumulative
    matched length exceeds the interval, count the remaining starts in one
    linear pass using memory proportional to the key, never the match count.
    """
    if not needle:
        return 0
    lower, upper, _ = slice(start, end).indices(len(source))
    width = len(needle)
    if width == 1:
        return source.count(needle, lower, upper)
    cursor = lower
    total = 0
    while True:
        found = source.find(needle, cursor, upper)
        if found < 0:
            return total
        total += 1
        cursor = found + 1
        if cursor + width > upper:
            return total
        if total * width > upper - lower:
            return total + _linear_count(source, needle, cursor, upper)
