"""The copy of an old release leaves out one false notice and nothing else."""
import json
import subprocess
import sys

import pytest
from tools.adjacent_release import ADJACENT_RELEASE
from tools.pinned_tree import pinned_tree
from tools.stale_notice import WRITER, notices_left_out, without_stale_notice

START, END = "[STATEFRAME compact refusal]", "[/STATEFRAME compact refusal]"
CHECK = "tests/test_core.py"
NOTICE = f"{START}\ncode=STALE_EVIDENCE; stale item={CHECK}; available refresh action=read {CHECK}\n{END}"
# Runs the copy's own writer on a given text and test state.
_DRIVER = """
import json, sys
from types import SimpleNamespace
import kernel_refusal_compact as writer
text, state = json.loads(sys.argv[1])
writer._released_render = lambda runtime, decision, tools: text
runtime = SimpleNamespace(public_test_verdict=lambda: SimpleNamespace(state=state))
print(json.dumps(writer.render(runtime, None, ())))
"""


@pytest.mark.parametrize(("text", "state", "left_out"), [
    pytest.param(NOTICE, "SATISFIED", True, id="current-pass"),
    pytest.param(NOTICE, "VIOLATED", False, id="current-failure"),
    pytest.param(NOTICE, "UNKNOWN", False, id="no-current-result"),
    pytest.param(NOTICE.replace("STALE_EVIDENCE", "TESTS_RED"), "SATISFIED", False, id="other-code"),
    pytest.param(NOTICE.replace(f"read {CHECK}", "read other.py"), "SATISFIED", False, id="other-action"),
    pytest.param(NOTICE + "\nMore.", "SATISFIED", False, id="more-text"),
    pytest.param("", "SATISFIED", False, id="no-notice"),
])
def test_only_the_false_notice_is_left_out(tmp_path, tmp_path_factory, text, state, left_out):
    released = pinned_tree(ADJACENT_RELEASE, tmp_path_factory)
    copy = without_stale_notice(released, tmp_path / "copy")
    result = subprocess.run([sys.executable, "-B", "-c", _DRIVER, json.dumps([text, state])], text=True,
                            cwd=(copy / WRITER).parent, capture_output=True, check=True, timeout=120)
    assert json.loads(result.stdout) == ("" if left_out else text)
    assert len(notices_left_out(copy)) == int(left_out)


def test_the_copy_differs_from_the_release_in_one_file(tmp_path, tmp_path_factory):
    released = pinned_tree(ADJACENT_RELEASE, tmp_path_factory)
    copy = without_stale_notice(released, tmp_path / "copy")
    files = {path.relative_to(released) for path in released.rglob("*")
             if path.is_file() and "__pycache__" not in path.parts}
    assert files == {path.relative_to(copy) for path in copy.rglob("*") if path.is_file()}
    assert [path for path in files if (released / path).read_bytes() != (copy / path).read_bytes()] == [WRITER]
    assert (copy / WRITER).read_bytes().startswith((released / WRITER).read_bytes())
