"""Keep compiled matching for the small-buffer and many-pattern paths."""

import pytest
from kernel_secret_scan import SecretScanner


class PatternCounter:
    def __init__(self, original):
        self.original = original
        self.calls = []

    def search(self, data):
        self.calls.append(len(data))
        return self.original.search(data)


@pytest.mark.parametrize(
    ("size", "extras", "expected"),
    [
        (4095, 0, [4095]),
        (4096, 0, []),
        (4097, 2, []),
        (4096, 3, []),
        (4096, 6, []),
        (4096, 7, [4096]),
    ],
)
def test_literal_dispatch_by_complete_size_and_term_count(size, extras, expected):
    marker = b"sample input"
    scanner = SecretScanner(
        [marker, marker.hex().encode()]
        + [f"extra-{i}".encode() for i in range(extras)],
        stages=0,
    )
    raw = PatternCounter(scanner._secret_pattern)
    folded = PatternCounter(scanner._hex_pattern)
    scanner._secret_pattern, scanner._hex_pattern = raw, folded
    assert not scanner.feed(b"x" * size)
    assert raw.calls == folded.calls == expected
    assert scanner.feed(b"x" * size + marker.hex().upper().encode())
    assert scanner.finish()


def test_no_hex_preserves_compiled_matching_for_long_buffers():
    scanner = SecretScanner([b"first sample", b"second"], stages=0)
    raw = PatternCounter(scanner._secret_pattern)
    scanner._secret_pattern = raw
    assert not scanner.feed(b"x" * 6000)
    assert raw.calls == [6000]
