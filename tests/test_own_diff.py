"""Own-change diff: what the model changed since the run started, rendered under a byte cap."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/stateframe/engine"))

import kernel_own_diff as own_diff  # noqa: E402


def _size(text: str) -> int:
    return len(text.encode("utf-8"))


def test_no_changes_returns_empty():
    assert own_diff.render_own_diff({"a.py": "x\n"}, {"a.py": "x\n"}) == ""
    assert own_diff.render_own_diff({}, {}) == ""


def test_none_and_missing_are_both_absent():
    assert own_diff.own_changes({"a.py": None}, {}) == {}
    assert own_diff.own_changes({}, {"a.py": None}) == {}
    assert own_diff.own_changes({"a.py": "x"}, {"a.py": None}) == {"a.py": "deleted"}


def test_unchanged_files_are_not_listed():
    initial = {"same.py": "a\n", "moved.py": "b\n"}
    current = {"same.py": "a\n", "moved.py": "b\n", "added.py": "c\n"}
    assert own_diff.own_changes(initial, current) == {"added.py": "created"}
    assert "same.py" not in own_diff.render_own_diff(initial, current)


def test_created_modified_and_deleted_render_in_order():
    initial = {"edit.py": "one\ntwo\nthree\n", "gone.py": "bye\n", "keep.py": "same\n"}
    current = {"edit.py": "one\n2\nthree\n", "new.py": "a\nb\n", "keep.py": "same\n"}
    assert own_diff.own_changes(initial, current) == {
        "edit.py": "modified",
        "gone.py": "deleted",
        "new.py": "created",
    }
    expected = (
        "Changed files: 3 (created 1, modified 1, deleted 1)\n"
        "created new.py (2 lines)\n"
        "deleted gone.py\n"
        "--- a/edit.py\n"
        "+++ b/edit.py\n"
        "@@ -1,3 +1,3 @@\n"
        " one\n"
        "-two\n"
        "+2\n"
        " three\n"
    )
    assert own_diff.render_own_diff(initial, current) == expected


def test_modified_diff_exceeding_cap_is_summarized():
    initial = {"big.txt": "".join(f"old line {i}\n" for i in range(200))}
    current = {"big.txt": "".join(f"new line {i}\n" for i in range(200))}
    out = own_diff.render_own_diff(initial, current, max_bytes=300)
    assert out == (
        "Changed files: 1 (created 0, modified 1, deleted 0)\n"
        "modified big.txt (+200 -200 lines; diff omitted for size)\n"
    )
    assert _size(out) <= 300


def test_small_diffs_fit_and_the_big_one_is_summarized_deterministically():
    initial = {
        "small.py": "one\n",
        "big.py": "".join(f"old line {i}\n" for i in range(100)),
    }
    current = {
        "small.py": "uno\n",
        "big.py": "".join(f"new line {i}\n" for i in range(100)),
    }
    out = own_diff.render_own_diff(initial, current, max_bytes=300)
    assert out == own_diff.render_own_diff(initial, current, max_bytes=300)
    assert "modified big.py (+100 -100 lines; diff omitted for size)\n" in out
    assert "--- a/small.py\n+++ b/small.py\n@@ -1 +1 @@\n-one\n+uno\n" in out
    assert "a/big.py" not in out
    assert _size(out) <= 300


def test_500_created_files_under_a_small_cap_end_with_the_omitted_count():
    current = {f"pkg/module_{index:03d}.py": "x = 1\n" for index in range(500)}
    out = own_diff.render_own_diff({}, current, max_bytes=400)
    assert _size(out) <= 400
    match = re.search(r"\.\.\. \((\d+) more changed files\)\n$", out)
    assert match is not None
    shown = out.count("created pkg/")
    assert shown + int(match.group(1)) == 500
    assert out.startswith("Changed files: 500 (created 500, modified 0, deleted 0)\n")


def test_tiny_caps_never_exceed_max_bytes():
    initial = {"a.txt": "é\n", "b.txt": "naïve ✓ line\n"}
    current = {"a.txt": "ê\n", "c.txt": "✓✓✓\n"}
    for max_bytes in (0, 1, 7, 40, 90):
        out = own_diff.render_own_diff(initial, current, max_bytes=max_bytes)
        assert _size(out) <= max_bytes


def test_default_cap_is_the_module_constant():
    assert own_diff.MAX_DIFF_BYTES == 8000
    big = {f"f{index}.txt": "x\n" for index in range(3000)}
    assert _size(own_diff.render_own_diff({}, big)) <= own_diff.MAX_DIFF_BYTES


def test_rejects_negative_arguments():
    try:
        own_diff.render_own_diff({}, {"a": "x\n"}, max_bytes=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("negative max_bytes must raise")
    try:
        own_diff.render_own_diff({"a": "x\n"}, {"a": "y\n"}, context=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("negative context must raise")
