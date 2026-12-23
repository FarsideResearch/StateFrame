"""Work a resumed attempt rebuilt and then undid on purpose is not delivered again or reported as left behind.

The line naming the earlier copy is only for an attempt that never got back through the recorded exchanges.
"""
from __future__ import annotations

import json

import pytest
import test_resume_keeps_saved_work as stopped
from _server_outage import outage_after, run_until_outage
from test_jit_wire_delivery_e2e import _step

from stateframe import runner

# The project starts green, so undoing the bad edit and re-running the tests is a verified return to
# the start. (An unverified undo is different: the host then delivers the best edited capture.)
GREEN = stopped.STARTER.replace(b"a - b", b"a + b").replace(b"def mul(a, b):\n    return a + b",
                                                          b"def mul(a, b):\n    return a * b")
BAD_EDIT = _step("str_replace", path="pkg/core.py", old_str="return a + b", new_str="return a * 0")
UNDO = _step("str_replace", path="pkg/core.py", old_str="return a * 0", new_str="return a + b")


@pytest.mark.host_sandbox
def test_work_rebuilt_by_replay_and_then_undone_stays_undone(tmp_path, monkeypatch):
    trace = run_until_outage(tmp_path, monkeypatch, files={**stopped.FILES, "pkg/core.py": GREEN},
                             task="Change add in pkg/core.py and keep the tests passing.", steps=[BAD_EDIT])
    assert b"return a * 0" in (trace.run_dir / "workspace/pkg/core.py").read_bytes()
    monkeypatch.setattr(stopped, "make_handler", outage_after(2))
    output = stopped.resume(trace, [UNDO, _step("run_tests")], 0)
    summary = json.loads((trace.run_dir / "summary.json").read_text())
    assert "resume" in summary, output[-3000:]
    assert summary["resume"]["replayed"] == 1, output[-3000:]
    assert "was not delivered" not in output, output[-3000:]
    assert (trace.run_dir / "workspace/pkg/core.py").read_bytes() == GREEN, output[-3000:]
    assert not summary["files_changed"], output[-3000:]


@pytest.mark.parametrize("replayed,complete", [(0, False), (1, False), (2, True)],
                         ids=["nothing", "partway", "everything"])
def test_replay_is_complete_only_after_every_recorded_exchange(tmp_path, replayed, complete):
    sends = [{"replayed": True}] * replayed + [{"replayed": False}]
    (tmp_path / "sends.jsonl").write_text("".join(json.dumps(row) + "\n" for row in sends))
    assert runner._replay_complete(tmp_path, {"tape": ["first", "second"]}) is complete


@pytest.mark.parametrize("resume", [None, {}, {"tape": []}], ids=["fresh-run", "no-tape", "empty-tape"])
def test_an_attempt_with_nothing_to_replay_rebuilt_nothing(tmp_path, resume):
    assert runner._replay_complete(tmp_path, resume) is False
