"""Readback contract for final.diff. Git patch lines end with LF only."""
from hashlib import sha256

from stateframe.workcopy import WorkCopy, unified_diff


def _render(tmp_path, before, after):
    original = tmp_path / "original"
    current = tmp_path / "current"
    original.mkdir()
    current.mkdir()
    baseline = {}
    if before is not None:
        with (original / "message.txt").open("xb") as stream:
            stream.write(before)
        baseline["message.txt"] = sha256(before).hexdigest()
    with (current / "message.txt").open("xb") as stream:
        stream.write(after)
    seen = []
    result = unified_diff(WorkCopy(original, current, baseline=baseline), scan_bytes=seen.append)
    assert seen == [b"message.txt", before or b"", after]
    return result


def test_interior_cr_is_content(tmp_path):
    text = _render(tmp_path, None, b"turn 1\rturn 2\n")
    assert text == "--- /dev/null\n+++ b/message.txt\n@@ -0,0 +1 @@\n+turn 1\rturn 2\n"


def test_final_cr_needs_a_missing_newline_marker(tmp_path):
    text = _render(tmp_path, b"old\r", b"new\r")
    assert text == (
        "--- a/message.txt\n+++ b/message.txt\n@@ -1 +1 @@\n"
        "-old\r\n\\ No newline at end of file\n"
        "+new\r\n\\ No newline at end of file\n"
    )


def test_unicode_and_page_breaks_are_inside_one_hunk_line(tmp_path):
    content = "left\u2028middle\x85right\fpage\u2029after\vbottom\n"
    text = _render(tmp_path, None, content.encode())
    assert text == "--- /dev/null\n+++ b/message.txt\n@@ -0,0 +1 @@\n+" + content


def test_preserve_mixed_endings_and_existing_context(tmp_path):
    before = b"one\r\ntwo\nold\n"
    after = b"one\r\ntwo\nnew"
    text = _render(tmp_path, before, after)
    assert text == (
        "--- a/message.txt\n+++ b/message.txt\n@@ -1,3 +1,3 @@\n"
        " one\r\n two\n-old\n+new\n\\ No newline at end of file\n"
    )


def test_keep_binary_omission(tmp_path):
    text = _render(tmp_path, b"hello", b"hello\x00world")
    assert text == "binary/line-ending change: message.txt (text diff omitted; byte-level change recorded).\n"


def test_keep_simple_empty_addition(tmp_path):
    assert _render(tmp_path, None, b"") == (
        "diff --git a/message.txt b/message.txt\nnew file mode 100644\n\n"
    )
