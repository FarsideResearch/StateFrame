"""Use the plain implementation as an independent oracle for every decoder boundary."""

import json
import random

import kernel_secret_scan
import pytest
from kernel_secret_scan import SecretScanner
from test_secret_scan_matching import _BaseSecretScanner, _state


class TrackedScanner(SecretScanner):
    def __init__(self, terms, *, stages=8):
        super().__init__(terms, stages=stages)
        self.visited = []

    def _match(self, data, stage):
        self.visited.append((stage, len(data), len(self.tails[stage])))
        return super()._match(data, stage)


def compare(terms, parts, *, stages=8):
    reference = _BaseSecretScanner(terms, stages=stages)
    candidate = TrackedScanner(terms, stages=stages)
    for part in parts:
        assert candidate.feed(part) == reference.feed(part)
        assert _state(candidate) == _state(reference)
        assert candidate.retained_bytes == sum(len(t) for t in reference.tails) + sum(
            len(d.pending) for d in reference.decoders
        )
    assert candidate.finish() == reference.finish()
    assert _state(candidate) == _state(reference)
    assert candidate.finish() == reference.finish()
    with pytest.raises(ValueError, match="already finished"):
        candidate.feed(b"")
    return candidate


VALUE = b"ALPHA: ordinary example"
HEX = VALUE.hex().encode()


@pytest.mark.parametrize("size", [4095, 4096, 4097, 65535, 65536, 65537, 131072])
@pytest.mark.parametrize("extra_count", [0, 1, 2, 3, 6, 7])
def test_entire_input_scanned_in_every_stage(size, extra_count):
    terms = [VALUE, HEX] + [f"term-{i}".encode() for i in range(extra_count)]
    scanner = compare(terms, [b"M" * size])
    assert not scanner.found
    for stream in range(9):
        visits = [
            (count, overlap)
            for index, count, overlap in scanner.visited
            if index == stream and count
        ]
        assert sum(count for count, _ in visits) == size
        assert visits[0][1] == 0
        assert all(overlap == scanner.keep for _, overlap in visits[1:])


@pytest.mark.parametrize(
    "target",
    [
        VALUE,
        HEX,
        HEX.upper(),
        b"".join(
            bytes([c]).upper() if i % 2 else bytes([c]) for i, c in enumerate(HEX)
        ),
    ],
)
@pytest.mark.parametrize("start", [0, 4094, 4096, 65534, 65535, 65536])
def test_literal_and_hex_at_chunk_edges(target, start):
    scanner = compare([VALUE, HEX], [b"x" * start + target + b"x" * 5000])
    assert scanner.found


@pytest.mark.parametrize("depth", range(1, 9))
def test_match_through_nested_escape_crosses_writes(depth):
    escaped = "\n"
    for _ in range(depth):
        escaped = json.dumps(escaped)[1:-1]
    value = b"uncommon\nvalue"
    payload = b"." * 5000 + b"uncommon" + escaped.encode()
    parts = [payload[:-1], payload[-1:] + b"value" + b"." * 5000]
    assert compare([value, value.hex().encode()], parts).found
    assert not compare([value, value.hex().encode()], parts, stages=depth - 1).found


@pytest.mark.parametrize("final", [b"\\ud800", b"\\ud800\\udc35"])
def test_surrogate_continuation_and_finish(final):
    target = json.loads(b'"' + final + b'"').encode("utf-8", "surrogatepass")
    assert compare(
        [target, target.hex().encode()], [b"g" * 5000 + final[:-2], final[-2:]]
    ).found


def test_no_pattern_and_fallback(monkeypatch):
    assert not compare([], [b"q" * 8000]).found
    monkeypatch.setattr(kernel_secret_scan, "_literal_pattern", lambda *_: None)
    assert compare([VALUE, HEX], [b"q" * 8000 + HEX.upper()]).found


def test_binary_metacharacters_and_overlapping_prefixes():
    rng = random.Random(1381)
    for value in [bytes(range(256)), b".*[]()|?{.}", b"a" * 70] + [
        rng.randbytes(14) for _ in range(12)
    ]:
        terms = [value, value.hex().encode(), value + b"!"]
        prefix = rng.randbytes(5000)
        assert compare(terms, [prefix, value[:5], value[5:] + prefix]).found
        assert compare(terms, [prefix + value.hex().upper().encode()]).found
        assert not compare(terms, [prefix + b"ordinary"]).found


@pytest.mark.parametrize("count", range(1, 11))
def test_complete_stage_records_for_mixed_terms(count):
    second = b"\x00\x00\x00message\x00"
    markers = [VALUE, HEX, b"other marker", second, second.hex().encode()]
    markers.extend([VALUE, b"other", b"third", b"fourth", b"fifth"])
    terms = markers[:count]
    random.Random(count).shuffle(terms)
    for marker in terms:
        for representation in (marker, marker.upper()):
            expected = any(item in representation for item in terms) or any(
                item in representation.lower()
                for item in set(terms) & {term.hex().encode() for term in terms}
            )
            assert (
                compare(
                    terms,
                    [
                        b"g" * 65520 + representation[:4],
                        representation[4:] + b"g" * 4200,
                    ],
                ).found
                == expected
            )


def test_nonstandard_bytes_keep_original_pattern_semantics():
    class Special(bytes):
        def hex(self):
            return "ABCDEF"

    scanner = SecretScanner([Special(b"example marker"), b"ABCDEF"])
    assert scanner.feed(b"x" * 8100 + b"abcdef")


def test_reassigned_match_inputs_use_scalar_fallback_for_large_buffers():
    scanner = SecretScanner([VALUE, HEX])
    scanner.secrets = [b"second"]
    assert scanner.feed(b"g" * 10000 + b"second")
    scanner = SecretScanner([VALUE, HEX])
    scanner.hex_secrets = [b"third"]
    assert scanner.feed(b"g" * 10000 + b"THIRD")
