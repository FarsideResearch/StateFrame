"""The reference rewrite for the GREENFACT wording change accepts exactly one substitution and nothing else."""
from __future__ import annotations

import pytest

from tools.greenfact_reference import NEW_CLAIM, OLD_CLAIM, rewrite_reference_wires

HEAD, TAIL = b'{"content": "[host] ', b' Calling done now will submit it."}'


def _wire(claim: bytes, extra: bytes = b"") -> bytes:
    return HEAD + claim + TAIL + extra


def test_a_single_old_sentence_is_rewritten_and_matches_the_actual_wire():
    reference, actual = [_wire(OLD_CLAIM)], [_wire(NEW_CLAIM)]
    assert rewrite_reference_wires(reference, actual) == actual


def test_requests_without_a_difference_pass_through():
    plain = [b"same"]
    assert rewrite_reference_wires(plain, [b"same"]) == plain


def test_the_actual_bytes_are_never_touched():
    actual = [_wire(NEW_CLAIM)]
    snapshot = list(actual)
    rewrite_reference_wires([_wire(OLD_CLAIM)], actual)
    assert actual == snapshot


def test_an_extra_byte_change_is_rejected():
    with pytest.raises(AssertionError, match="beyond the claim sentence"):
        rewrite_reference_wires([_wire(OLD_CLAIM)], [_wire(NEW_CLAIM, b"!")])


def test_a_missing_sentence_is_rejected():
    with pytest.raises(AssertionError, match="0 times"):
        rewrite_reference_wires([b"no claim here"], [_wire(NEW_CLAIM)])


def test_a_doubled_sentence_is_rejected():
    doubled = HEAD + OLD_CLAIM + b" " + OLD_CLAIM + TAIL
    with pytest.raises(AssertionError, match="2 times"):
        rewrite_reference_wires([doubled], [HEAD + NEW_CLAIM + b" " + NEW_CLAIM + TAIL])


def test_a_request_count_mismatch_is_rejected():
    with pytest.raises(AssertionError, match="requests"):
        rewrite_reference_wires([_wire(OLD_CLAIM)], [])


def test_tolerant_mode_still_needs_one_rewrite_and_rejects_doubles():
    drifted = _wire(NEW_CLAIM, b" id-drift")
    assert rewrite_reference_wires([_wire(OLD_CLAIM)], [drifted], exact=False) == [_wire(NEW_CLAIM)]
    with pytest.raises(AssertionError, match="no reference request"):
        rewrite_reference_wires([b"a"], [b"b"], exact=False)
    with pytest.raises(AssertionError, match="2 times"):
        rewrite_reference_wires([HEAD + OLD_CLAIM + OLD_CLAIM + TAIL], [b"x"], exact=False)
