"""Bounded edits: the str_replace guard refuses oversized rewrites of Python code when STATEFRAME_BOUNDED_EDITS=on."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/stateframe/engine"))

import kernel_bounded_edits as bounded  # noqa: E402

ON = {bounded.SWITCH: "on"}
SMALL_FUNCTION = "def add(a, b):\n    return a + b\n"


class _Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def emit(self, kind: str, **payload: object) -> None:
        self.events.append((kind, payload))


class _Measurement:
    def __init__(self) -> None:
        self.journal = _Journal()


def _big_text(nbytes: int) -> str:
    """One block of bytes with no definitions, so only the size rule can trip."""
    return ("x = 1  # filler\n" * (nbytes // 16 + 1))[:nbytes]


def _defs_text(defs: int, nbytes: int) -> str:
    """``defs`` definition headers padded to ``nbytes`` total."""
    head = "".join(f"def f{index}():\n    return {index}\n\n" for index in range(defs))
    return head + "# pad\n" * max(0, (nbytes - len(head)) // 6)


def test_mode_defaults_to_off_and_rejects_unknown_values():
    assert bounded.mode({}) == "off"
    assert bounded.mode({bounded.SWITCH: "ON"}) == "on"
    with pytest.raises(ValueError):
        bounded.mode({bounded.SWITCH: "clauses"})


def test_off_never_refuses_or_emits():
    measurement = _Measurement()
    assert bounded.refusal(measurement, _big_text(5000), "pkg/a.py", environ={}) is None
    assert measurement.journal.events == []


def test_on_refuses_a_5000_byte_rewrite_once_and_journals_it():
    measurement = _Measurement()
    text = bounded.refusal(measurement, _big_text(5000), "pkg/a.py", environ=ON)
    assert text is not None
    assert text.startswith("str_replace REJECTED BOUNDED_EDIT:")
    assert "replaces 5000 bytes" in text
    assert "pkg/a.py" in text
    assert "Nothing was changed." in text
    assert measurement.journal.events == [
        ("bounded_edit_refused", {"path": "pkg/a.py", "old_bytes": 5000, "defs": 0, "refusals": 1,
                                  "dispatch": False})]


def test_small_single_function_edit_is_allowed():
    measurement = _Measurement()
    assert bounded.refusal(measurement, SMALL_FUNCTION, "pkg/a.py", environ=ON) is None
    assert measurement.journal.events == []


def test_three_definitions_over_1500_bytes_are_refused():
    measurement = _Measurement()
    old = _defs_text(3, 1600)
    assert len(old.encode("utf-8")) > bounded.REWRITE_MIN_DEF_BYTES
    text = bounded.refusal(measurement, old, "pkg/a.py", environ=ON)
    assert text is not None
    assert "spanning 3 existing definitions" in text


def test_two_definitions_under_the_size_cap_are_allowed():
    measurement = _Measurement()
    assert bounded.refusal(measurement, _defs_text(2, 1600), "pkg/a.py", environ=ON) is None


def test_non_python_paths_are_never_refused():
    measurement = _Measurement()
    assert bounded.refusal(measurement, _big_text(5000), "docs/readme.md", environ=ON) is None
    assert measurement.journal.events == []


def test_non_string_old_str_is_not_refused():
    assert bounded.refusal(_Measurement(), None, "pkg/a.py", environ=ON) is None  # type: ignore[arg-type]


def test_cap_refuses_three_times_then_lets_the_fourth_through():
    measurement = _Measurement()
    results = [bounded.refusal(measurement, _big_text(5000), "pkg/a.py", environ=ON) for _ in range(4)]
    assert [result is not None for result in results] == [True, True, True, False]
    assert [event[1]["refusals"] for event in measurement.journal.events] == [1, 2, 3]


def test_refusal_survives_a_measurement_that_rejects_attributes():
    class _Frozen:
        journal = None

        def __setattr__(self, name: str, value: object) -> None:
            raise AttributeError(name)

    assert bounded.refusal(_Frozen(), _big_text(5000), "pkg/a.py", environ=ON) is None


def _function(name: str, body: str = "return x") -> str:
    """Eight lines, about 500 bytes: header, body, five filler comments, trailing blank line."""
    filler = "".join(f"    # filler line {index} {'x' * 80}\n" for index in range(5))
    return f"def {name}(x):\n    {body}\n{filler}\n"


def _four_functions() -> str:
    return "".join(_function(f"f{index}") for index in range(4))


def test_skeleton_lists_each_definition_old_str_touches_with_line_ranges():
    source = _four_functions()
    old = _function("f0") + _function("f1") + _function("f2")
    assert len(old.encode("utf-8")) > bounded.REWRITE_MIN_DEF_BYTES
    text = bounded.refusal(_Measurement(), old, "pkg/a.py", environ=ON, source=source)
    assert text is not None
    assert "Target these one at a time" in text
    assert "- lines 1-8: def f0(x):\n- lines 9-16: def f1(x):\n- lines 17-24: def f2(x):\n" in text
    assert "f3" not in text.split("Target these")[1]
    assert text.endswith("Nothing was changed.")


def test_skeleton_is_absent_without_source_and_text_is_otherwise_unchanged():
    old = _function("f0") + _function("f1") + _function("f2")
    without = bounded.refusal(_Measurement(), old, "pkg/a.py", environ=ON)
    explicit_none = bounded.refusal(_Measurement(), old, "pkg/a.py", environ=ON, source=None)
    assert without == explicit_none
    assert "Target these" not in without
    assert without.endswith("per-function edits. Nothing was changed.")


def test_skeleton_caps_at_twelve_entries_and_counts_the_rest():
    source = "".join(_function(f"g{index}") for index in range(14))
    text = bounded.refusal(_Measurement(), source, "pkg/a.py", environ=ON, source=source)
    assert text is not None
    entries = [line for line in text.splitlines() if line.startswith("- lines ")]
    assert len(entries) == 12
    assert text.count("- lines 1-8: def g0(x):") == 1
    assert "- ... and 2 more\n" in text
    assert text.endswith("Nothing was changed.")


def test_skeleton_searches_whole_source_when_old_str_is_not_in_source():
    source = _four_functions()
    old = _function("f0", body="return x + 1") + _function("f1") + _function("f2")
    assert old not in source
    text = bounded.refusal(_Measurement(), old, "pkg/a.py", environ=ON, source=source)
    assert text is not None
    assert "- lines 1-8: def f0(x):" in text
    assert "- lines 9-16: def f1(x):" in text
    assert "- lines 17-24: def f2(x):" in text


def test_skeleton_omits_definitions_that_cannot_be_located():
    source = _function("f0") + _function("f1")
    old = _function("f0") + _function("missing") + _function("f1")
    text = bounded.refusal(_Measurement(), old, "pkg/a.py", environ=ON, source=source)
    assert text is not None
    assert "- lines 1-8: def f0(x):" in text
    assert "- lines 9-16: def f1(x):" in text
    assert "missing" not in text


def test_skeleton_is_omitted_when_no_definition_is_located():
    old = _big_text(5000)
    text = bounded.refusal(_Measurement(), old, "pkg/a.py", environ=ON, source=_four_functions())
    assert text is not None
    assert "Target these" not in text
    assert text.endswith("Nothing was changed.")
