"""Byte-bounded output retention and streaming literal readiness detection."""
from __future__ import annotations

import codecs
import os
import stat
from pathlib import Path


class LiteralMatcher:
    """Retain at most len(text)-1 characters, including one-character patterns."""

    def __init__(self, text: str):
        if not isinstance(text, str) or not text or len(text.encode("utf-8")) > 65536:
            raise ValueError("literal text must contain 1..65536 UTF-8 bytes")
        self.text = text
        self.matched = False
        self._tail = ""

    def feed(self, text: str) -> bool:
        if not self.matched:
            candidate = self._tail + text
            self.matched = self.text in candidate
            keep = len(self.text) - 1
            self._tail = candidate[-keep:] if keep else ""
        return self.matched


class JobOutputCollector:
    """Ring on disk and in memory. Disk size never exceeds capacity bytes.

    The spool is circular, not a chronological log; use snapshot() to read it.
    read_since() exposes loss explicitly for consumers with independent cursors.
    """

    def __init__(self, path: Path, capacity: int = 1 << 20):
        if type(capacity) is not int or not 0 < capacity <= 4 << 20:
            raise ValueError("output capacity must be 1..4194304 bytes")
        self.path = Path(path)
        self.capacity = capacity
        self.total_bytes = 0
        self.lost_bytes = 0
        self._ring = bytearray()
        self._clipped = 0
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._matchers: list[LiteralMatcher] = []
        self._finished = False
        self._sealed = False
        self._file = self.path.open("xb", buffering=0)
        info = os.fstat(self._file.fileno())
        self._identity = (info.st_dev, info.st_ino)

    def watch(self, text: str) -> LiteralMatcher:
        if len(self._matchers) >= 16:
            raise ValueError("at most 16 active literal matchers")
        matcher = LiteralMatcher(text)
        # feed() or finish() will emit any incomplete character. Decoding
        # those bytes here as final would insert a spurious replacement.
        retained = self.snapshot()[self._clipped:]
        pending, _ = self._decoder.getstate()
        if pending:
            retained = retained[:-len(pending)]
        matcher.feed(retained.decode("utf-8", "replace"))
        self._matchers.append(matcher)
        return matcher

    def unwatch(self, matcher: LiteralMatcher) -> None:
        self._matchers.remove(matcher)

    def _clipped_prefix(self, chunk: bytes) -> int:
        """Count retained bytes of a character whose start fell out of the ring."""
        edge = len(chunk) - self.capacity
        removed = len(self._ring) + edge
        if removed <= 0:
            return 0
        pending, _ = self._decoder.getstate()
        if edge > -len(pending):
            # The new edge is in the arriving data or the live decoder's
            # unfinished sequence. A tiny ring might lack its first byte.
            data = pending + chunk
            pos = len(pending) + edge
        else:
            if removed < self._clipped:
                return self._clipped - removed
            data, pos = self._ring, removed
        if pos == len(data) or not 0x80 <= data[pos] <= 0xBF:
            return 0
        # A UTF-8 scalar spans at most four bytes. Splitting it introduces
        # one extra replacement per orphaned continuation. Count only those
        # extras, preserving genuinely malformed bytes and literal U+FFFD.
        left = data[max(0, pos - 3):pos]
        right = data[pos:pos + 3]
        return (len(left.decode("utf-8", "replace")) + len(right.decode("utf-8", "replace"))
                - len((left + right).decode("utf-8", "replace")))

    def feed(self, data: bytes) -> None:
        if self._finished:
            raise ValueError("output collector already finished")
        # Bound temporary decode/matcher state even for a large caller-provided chunk.
        for offset in range(0, len(data), 65536):
            chunk = data[offset:offset + 65536]
            self._clipped = self._clipped_prefix(chunk)
            text = self._decoder.decode(chunk)
            for matcher in self._matchers:
                matcher.feed(text)
            start = self.total_bytes % self.capacity
            self.total_bytes += len(chunk)
            retained = chunk[-self.capacity:]
            if len(chunk) >= self.capacity:
                start = (self.total_bytes - len(retained)) % self.capacity
            first = min(len(retained), self.capacity - start)
            self._file.seek(start)
            self._file.write(retained[:first])
            if first < len(retained):
                self._file.seek(0)
                self._file.write(retained[first:])
            self._ring.extend(retained)
            if len(self._ring) > self.capacity:
                del self._ring[:-self.capacity]
            self.lost_bytes = max(0, self.total_bytes - self.capacity)

    def drain(self, fd: int, *, budget: int = 256 << 10) -> bool:
        """Drain available bytes with bounded work; return True on EOF only."""
        os.set_blocking(fd, False)
        remaining = budget
        while remaining > 0:
            try:
                data = os.read(fd, min(65536, remaining))
            except BlockingIOError:
                return False
            if not data:
                self.finish()
                return True
            self.feed(data)
            remaining -= len(data)
        return False

    def finish(self) -> None:
        if not self._finished:
            text = self._decoder.decode(b"", final=True)
            for matcher in self._matchers:
                matcher.feed(text)
            self._finished = True

    def snapshot(self) -> bytes:
        if not self._sealed:
            return bytes(self._ring)
        fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            info = os.fstat(fd)
            expected = min(self.total_bytes, self.capacity)
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or (info.st_dev, info.st_ino) != self._identity
                    or info.st_size != expected):
                raise ValueError("job output spool identity or size changed")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(self.capacity + 1)
            if len(data) != expected:
                raise ValueError("job output spool changed during read")
        finally:
            os.close(fd)
        if self.total_bytes >= self.capacity:
            start = self.total_bytes % self.capacity
            return data[start:] + data[:start]
        return data

    def seal(self) -> None:
        """Release memory and the descriptor; historical reads use the disk ring."""
        self.finish()
        self._file.close()
        self._ring.clear()
        self._sealed = True

    def read_since(self, cursor: int) -> tuple[bytes, int, int]:
        if type(cursor) is not int or cursor < 0 or cursor > self.total_bytes:
            raise ValueError("output cursor outside stream")
        data = self.snapshot()
        first = self.total_bytes - len(data)
        lost = max(0, first - cursor)
        return data[max(0, cursor - first):], self.total_bytes, lost

    def close(self) -> None:
        self.seal()
