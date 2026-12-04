"""Assertion evidence for the contested-original apply exception."""

import textwrap

import pytest

from stateframe.contested_apply import assertion_changed


@pytest.mark.parametrize(("source", "old", "new", "changed"), [
    ("assert actual == 1", "== 1", "== 2", True),
    ("assert actual == 1", "actual == 1", "(actual == 1)  # formatting", False),
    ("assert pick(1) == 1", "pick(1)", "pick(2)", False),
    ("expected = 1\nassert pick(expected) == 1", "expected = 1", "expected = 2", False),
    ("expected = 1\nassert actual == expected", "expected = 1", "expected = 2", True),
    ("assert actual == pt.approx(1)", "approx(1)", "approx(2)", True),
    ("with raises(ValueError, match='old'):\n    pick()", "'old'", "'new'", True),
    ("raises(ValueError, pick, 1)", "pick, 1", "other, 2", False),
    ("with pt.raises(ValueError):\n    pick(1)", "pick(1)", "pick(2)", False),
    ("def helper():\n    assert actual == 1\nassert real()", "== 1", "== 2", False),
    ("assert actual == 1", "assert actual == 1", "pass", False),
])
def test_assertion_changed_measures_expectation_edits(source, old, new, changed):
    preamble = "import pytest as pt\nfrom pytest import raises\n\nclass TestValue:\n    def test_value(self):\n"
    original = (preamble + textwrap.indent(source, " " * 8)).encode()
    revised = (preamble + textwrap.indent(source.replace(old, new), " " * 8)).encode()
    assert assertion_changed(original, revised, {"TestValue::test_value"}) is changed
    assert not assertion_changed(original, revised, {"TestOther::test_value"})
