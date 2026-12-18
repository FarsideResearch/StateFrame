"""The density scan is a C-speed rewrite of the original per-character loop.

`_original_density_weighted` below is a frozen copy of the loop body from 0.12.36
(`_density_floor_tokens`, before the rewrite). It must never be edited.
"""
from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path

import pytest

import kernel_request_diet as diet
from kernel_request_diet import RequestTokenMeter, _density_floor_tokens, _density_weighted

FIXTURE = Path(__file__).parent / "fixtures" / "context_setting_llama_8cdbb401.request.json"


def _original_density_weighted(content: str) -> int:
    weighted = 0
    index = 0
    length = len(content)
    while index < length:
        char = content[index]
        if char.isascii() and (char.isalnum() or char in "+/="):
            end = index + 1
            while end < length and content[end].isascii() and (
                    content[end].isalnum() or content[end] in "+/="):
                end += 1
            run = content[index:end]
            if (len(run) >= 32 and any(c.isdigit() for c in run)
                    and any(c.isalpha() for c in run)):
                weighted += 95 * len(run)
            else:
                cursor = index
                while cursor < end:
                    first = content[cursor]
                    if first.isalpha():
                        stop = cursor + 1
                        while stop < end and content[stop].isascii() and content[stop].isalpha():
                            stop += 1
                        weighted += (100 if stop - cursor <= 2 else 15) * (stop - cursor)
                    elif first.isdigit():
                        stop = cursor + 1
                        while stop < end and content[stop].isascii() and content[stop].isdigit():
                            stop += 1
                        weighted += 115 * (stop - cursor)
                    else:
                        stop = cursor + 1
                        weighted += 70
                    cursor = stop
            index = end
        else:
            weighted += 5 if char.isspace() else (70 if char.isascii() else 100)
            index += 1
    return weighted


def _same(text: str) -> None:
    assert diet._density_weighted_uncached(text) == _original_density_weighted(text), repr(text[:80])


def test_every_code_point_alone_and_in_context() -> None:
    for cp in range(sys.maxunicode + 1):
        ch = chr(cp)
        _same(ch)
        _same("a" + ch + "1")
        _same("ab" + ch + "cde")


def test_every_ascii_pair_and_boundary_runs() -> None:
    for a in range(128):
        for b in range(128):
            _same(chr(a) + chr(b))
            _same("x1" + chr(a) + "9y" + chr(b))


ALPHABETS = [
    "abcXYZ", "0123456789", "+/=", " \t\n\r\x0b\x0c\x1c\x1d\x1e\x1f\x85\xa0       　",
    "𐀀\udfff", "é̀‍", "\U0001f600\U00010400\U0010ffff", "é日本語", "{}[]\":,\\.-_",
    "\x00\x7f", "ǅİß", "²³½٣",  # str.isdigit-only and non-ASCII digits stay non-ASCII
]


def test_random_adversarial_strings() -> None:
    rng = random.Random(8085)
    pool = "".join(ALPHABETS)
    for _ in range(4000):
        n = rng.choice([0, 1, 2, 3, 31, 32, 33, 64, rng.randint(0, 200)])
        mode = rng.random()
        if mode < 0.4:
            text = "".join(rng.choice(pool) for _ in range(n))
        elif mode < 0.8:
            alpha = "".join(rng.sample(ALPHABETS, rng.randint(1, 4)))
            text = "".join(rng.choice(alpha) for _ in range(n))
        else:
            core = "".join(rng.choice("aZ09+/=") for _ in range(rng.choice([30, 31, 32, 33, 40])))
            text = rng.choice(["", " ", "é", "-"]) + core + rng.choice(["", " ", "é", "="])
        _same(text)


def test_long_run_threshold_and_mixed_requirement() -> None:
    for size in (30, 31, 32, 33):
        for body in ("a" * size, "1" * size, "+" * size, "a" * (size - 1) + "1", "1" * (size - 1) + "a",
                     "a1" * (size // 2), ("ab+" * 20)[:size], "=" * (size - 2) + "a1"):
            _same(body)
            _same(" " + body + " ")
            _same(body + "é" + body)
            _same(body + body)


def test_empty_huge_single_line_and_structured_text() -> None:
    _same("")
    _same("x" * 300_000)
    _same("é" * 100_000)
    _same(" " * 50_000 + "a1" * 50_000)
    _same(("0123456789abcdefghijklmnopqrstuvwxyz+/=" * 40) + " " + "tail")
    _same(json.dumps(json.loads(FIXTURE.read_text()), sort_keys=True, separators=(",", ":"), ensure_ascii=False))


def test_memo_returns_same_values_and_is_bounded() -> None:
    diet._DENSITY_MEMO.clear()
    texts = [f"text {i} " * 5 + "é" for i in range(30)]
    first = [_density_weighted(t) for t in texts]
    assert len(diet._DENSITY_MEMO) <= diet._DENSITY_MEMO_SLOTS
    assert first == [_original_density_weighted(t) for t in texts]
    assert [_density_weighted(t) for t in texts] == first


def test_memo_cannot_serve_a_different_text(monkeypatch) -> None:
    calls = []
    real = diet._density_weighted_uncached
    monkeypatch.setattr(diet, "_density_weighted_uncached", lambda t: calls.append(t) or real(t))
    diet._DENSITY_MEMO.clear()
    a = "abc 123"
    b = "abc 124 "  # same length class, different content
    assert _density_weighted(a) != _density_weighted(b)
    assert _density_weighted(a) == _original_density_weighted(a)
    assert calls == [a, b]


def _big_body() -> dict:
    body = json.loads(FIXTURE.read_text())
    msgs = body["messages"]
    for i in range(40):
        msgs.append({"role": "user", "content": f"turn {i} " + json.dumps(msgs[0]) * 3 + "tok_9f8a7c" * 9})
    return body


def test_repeat_scans_of_one_request_do_one_scan(monkeypatch) -> None:
    """Instrumented real path: measure, estimate_fallback and calibrated_estimate on one body."""
    import kernel_frame_allocation_capture as capture

    calls = []
    real = diet._density_weighted_uncached
    monkeypatch.setattr(diet, "_density_weighted_uncached", lambda t: calls.append(len(t)) or real(t))
    diet._DENSITY_MEMO.clear()
    body = _big_body()
    meter = RequestTokenMeter(disabled=True, template_overhead_tokens=1_148)
    first = meter.measure(body)
    for _ in range(4):
        assert meter.measure(copy.deepcopy(body)) == first
    capture.calibrated_estimate(copy.deepcopy(body), meter)
    assert len(calls) == 1, calls


def test_floor_tokens_matches_original_formula() -> None:
    body = _big_body()
    content = diet._tokenization_content(body)
    expected = (_original_density_weighted(content) + 99) // 100 + 1_148
    assert _density_floor_tokens(body, 1_148) == expected


def test_request_bytes_unchanged_by_estimation(monkeypatch) -> None:
    """Estimation reads the body only: wire bytes and the projected text are byte-identical."""
    import kernel_frame_allocation_capture as capture

    body = _big_body()
    wire_before = json.dumps(body).encode()
    projection_before = diet._tokenization_content(body)
    meter = RequestTokenMeter(disabled=True, template_overhead_tokens=1_148)
    meter.measure(body)
    meter.estimate_fallback(body, 2.4)
    capture.calibrated_estimate(body, meter)
    assert json.dumps(body).encode() == wire_before
    assert diet._tokenization_content(body) == projection_before
    # Estimates are the same integers the frozen original loop yields on the same text.
    assert meter.estimate_fallback(body, 2.4) == max(
        __import__("math").ceil(len(wire_before) / 2.4) + 1_148,
        (_original_density_weighted(projection_before) + 99) // 100 + 1_148)
