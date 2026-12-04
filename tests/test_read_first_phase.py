"""D11 read-first phase: switch, placement, child skip, fail-open, and engine wiring."""
from __future__ import annotations

import json
import pathlib
import sys
import types

import kernel_read_first_phase as phase

ROOT = pathlib.Path(__file__).resolve().parents[1]


class Journal:
    def __init__(self):
        self.events = []

    def emit(self, kind, **fields):
        self.events.append((kind, fields))


def _repo(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/__init__.py").write_text("")
    (tmp_path / "pkg/core.py").write_text("def add(a, b):\n    return a + b\n")
    (tmp_path / "pkg/api.py").write_text("from pkg.core import add\n\ndef total(x):\n    return add(x, 1)\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_api.py").write_text(
        "from pkg.api import total\n\ndef test_total():\n    assert total(1) == 3\n")
    (tmp_path / "tests/_witness").mkdir()
    (tmp_path / "tests/_witness/test_w.py").write_text("def test_w():\n    assert True\n")
    (tmp_path / "tests/test_hidden.py").write_text("def test_h():\n    assert True\n")
    return tmp_path


def test_off_by_default_returns_none(tmp_path):
    assert phase.build({"public_check_paths": ["tests/test_api.py"]}, _repo(tmp_path), "x",
                       environ={}) is None


def test_budget_parsing():
    assert phase.budget({}) == 64_000
    assert phase.budget({phase.BUDGET_ENV: "1000"}) == 1000
    assert phase.budget({phase.BUDGET_ENV: "junk"}) == 64_000
    assert phase.budget({phase.BUDGET_ENV: "-5"}) == 64_000


def test_on_builds_ordered_block_with_suite(tmp_path):
    journal = Journal()
    built = phase.build({"public_check_paths": ["tests/test_api.py"]}, _repo(tmp_path),
                        "Fix total in pkg/api.py", journal,
                        environ={phase.SWITCH: "on", phase.FORM_ENV: "attach"}, python=sys.executable)
    assert built is not None and built.form == "attach" and built.turns == ()
    block = built.block
    assert block.startswith(phase.MARKER)
    assert block.index("=== pkg/core.py") < block.index("=== pkg/api.py") < block.index("=== tests/test_api.py")
    assert "_witness" not in block
    assert "[READ FIRST SUITE |" in block and "exit=1" in block and "failed=1" in block
    assert block.endswith("[/READ FIRST]")
    assert [kind for kind, _ in journal.events if kind != "read_first_ladder"] == ["read_first_phase"]
    assert not (tmp_path / ".pytest_cache").exists()


def test_subframe_child_is_skipped(tmp_path):
    assert phase.build({"public_check_paths": ["tests/test_api.py"], "unit_spec": {"x": 1}},
                       _repo(tmp_path), "x", environ={phase.SWITCH: "on"}) is None


def test_failure_fails_open(tmp_path, monkeypatch):
    broken = types.ModuleType("kernel_read_first_order")

    def boom(*args, **kwargs):
        raise RuntimeError("broken")

    broken.plan = boom
    monkeypatch.setitem(sys.modules, "kernel_read_first_order", broken)
    journal = Journal()
    assert phase.build({"public_check_paths": ["tests/test_api.py"]}, _repo(tmp_path), "x",
                       journal, environ={phase.SWITCH: "on"}) is None
    assert journal.events == [("read_first_failed", {"error_type": "RuntimeError"})]


def test_attach_folds_into_the_task_once():
    """12-02 smokes: a separate user row after the task became the framefit5 newest-user suffix
    at turn 1 and the working-set snapshot refused the request (SOURCE_SNAPSHOT_UNSTABLE)."""
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "Task: t"},
            {"role": "user", "content": "later"}]
    block = phase.MARKER + " scope=whole_repo]\n[/READ FIRST]"
    built = phase.Phase("attach", block, ())
    phase.insert(msgs, built)
    phase.insert(msgs, built)
    assert [m["content"] for m in msgs] == ["s", "Task: t\n\n" + block, "later"]
    assert phase.insert(msgs, None) is msgs


def test_attach_leaves_no_turn_one_user_suffix():
    from kernel_stateframe_framefit5 import _task_and_latest_turn
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "Task: t"}]
    phase.insert(msgs, phase.Phase("attach", phase.MARKER + " x]\n[/READ FIRST]", ()))
    task, latest, _, _ = _task_and_latest_turn(msgs)
    assert latest == () and phase.MARKER in task["content"]


def test_degrade_steps_a_block_inside_the_task(monkeypatch):
    block, smaller = phase.MARKER + " a]\nBIG\n[/READ FIRST]", phase.MARKER + " b]\n[/READ FIRST]"
    monkeypatch.setitem(phase._LADDER, block, smaller)
    monkeypatch.setitem(phase._LADDER, smaller, None)
    message = {"role": "user", "content": "Task: t\n\n" + block + "\n\n[DESIGN NOTES] n"}
    once = phase.degrade(message)
    assert once["content"] == "Task: t\n\n" + smaller + "\n\n[DESIGN NOTES] n"
    assert phase.degrade(once)["content"] == "Task: t\n\n[DESIGN NOTES] n"
    assert phase.degrade({"role": "user", "content": "Task: t"}) == {"role": "user", "content": "Task: t"}


def test_tools_form_matches_the_splice_shape(tmp_path):
    built = phase.build({"public_check_paths": ["tests/test_api.py"]}, _repo(tmp_path), "Fix total",
                        environ={phase.SWITCH: "on", phase.FORM_ENV: "tools"}, python=sys.executable)
    assert built.form == "tools"
    assistant, *tools = built.turns
    assert assistant["role"] == "assistant" and assistant["content"] is None
    calls = assistant["tool_calls"]
    names = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls]
    assert names == [("read", {"path": "pkg/__init__.py"}), ("read", {"path": "pkg/core.py"}),
                     ("read", {"path": "pkg/api.py"}), ("read", {"path": "tests/test_api.py"}),
                     ("read", {"path": "tests/test_hidden.py"}),
                     ("run_tests", {"why": "full suite before any edit"})]
    assert [c["id"] for c in calls] == [f"inj_{i}" for i in range(6)]
    assert [t["tool_call_id"] for t in tools] == [f"inj_{i}" for i in range(6)]
    assert tools[1]["content"] == ("[pkg/core.py lines 1-2 of 2]\n"
                                   "    1  def add(a, b):\n    2      return a + b\n")
    assert tools[5]["content"].startswith("pytest rc=1\n")
    assert all(len(t["content"]) <= phase.TOOL_RESULT_CHARS for t in tools)
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "Task: t"}]
    phase.insert(msgs, built)
    phase.insert(msgs, built)
    assert len(msgs) == 2 + 1 + 6 and msgs[2] is not assistant and msgs[2]["role"] == "assistant"


def test_instruction_form_appends_to_task_once():
    built = phase.build({"public_check_paths": ["t.py"]}, ".", "x",
                        environ={phase.SWITCH: "on", phase.FORM_ENV: "instruction"})
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "Task: t"}]
    phase.insert(msgs, built)
    phase.insert(msgs, built)
    assert msgs[1]["content"] == "Task: t\n\n" + phase.INSTRUCTION_FORM
    assert len(msgs) == 2


def test_unknown_form_falls_back_to_attach():
    """attach is the default: the tools form is refused by the framefit5 snapshot."""
    assert phase.form({phase.FORM_ENV: "weird"}) == "attach"
    assert phase.form({}) == "attach"
    assert phase.form({phase.FORM_ENV: "tools"}) == "tools"


def test_switch_reaches_engine():
    """The registry lists the switch and react_repair builds the block at turn 1."""
    source = (ROOT / "src/stateframe/engine/probes/react_repair.py").read_text()
    assert "_read_first.insert(msgs, _read_first.build(" in source
    registry = ROOT / "src/stateframe/engine/switch-registry.json"
    assert phase.SWITCH in registry.read_text()
    module_source = (ROOT / "src/stateframe/engine/kernel_read_first_phase.py").read_text()
    assert 'os.environ.get("STATEFRAME_READ_FIRST_PHASE"' in module_source
    assert 'os.environ.get("STATEFRAME_READ_FIRST_FORM"' in module_source
    assert phase.FORM_ENV in registry.read_text()
    json.dumps(phase.SWITCH)


def test_all_starter_tests_attached_but_never_witness(tmp_path):
    root = _repo(tmp_path)
    (root / "tests/test_more.py").write_text("def test_m():\n    assert True\n")
    tests = phase._public_tests({"public_check_paths": ["tests/test_api.py"]}, root)
    assert tests == ["tests/test_api.py", "tests/test_hidden.py", "tests/test_more.py"]
    assert not any("_witness" in path for path in tests)


def test_share_parsing():
    assert phase.share({}) == phase.DEFAULT_SHARE
    assert phase.share({phase.SHARE_ENV: "0.5"}) == 0.5
    assert phase.share({phase.SHARE_ENV: "0"}) == phase.DEFAULT_SHARE
    assert phase.share({phase.SHARE_ENV: "junk"}) == phase.DEFAULT_SHARE
    assert phase.block_cap({}, request_ceiling=82026) == int(82026 * phase.DEFAULT_SHARE)


def test_default_cap_is_the_engine_request_ceiling():
    from kernel_request_budget import HARD_MAX_REQUEST_BYTES
    assert phase.block_cap({}) == int(HARD_MAX_REQUEST_BYTES * phase.DEFAULT_SHARE)


def _big_repo(tmp_path, modules=30, lines=120):
    root = _repo(tmp_path)
    for i in range(modules):
        (root / f"pkg/m{i}.py").write_text("".join(f"def f{i}_{j}(x):\n    return x + {j}\n" for j in range(lines)))
    return root


def test_block_never_exceeds_request_room(tmp_path):
    """rf3 regression: a 40 KB block in a 82 KB request made turn 1 unsendable (BLOCKED, no edit)."""
    journal = Journal()
    built = phase.build({"public_check_paths": ["tests/test_api.py"]}, _big_repo(tmp_path), "Fix total", journal,
                        environ={phase.SWITCH: "on", phase.FORM_ENV: "attach"}, python=sys.executable,
                        request_ceiling=82026)
    cap = int(82026 * phase.DEFAULT_SHARE)
    assert built is not None and len(built.block.encode("utf-8")) <= cap
    event = dict(journal.events)["read_first_phase"]
    assert event["cap"] == cap and event["block_bytes"] <= cap
    assert event["scope"] == "neighbourhood" and event["files"] < 33


def test_no_room_skips_instead_of_overflowing(tmp_path):
    journal = Journal()
    built = phase.build({"public_check_paths": ["tests/test_api.py"]}, _big_repo(tmp_path), "Fix total", journal,
                        environ={phase.SWITCH: "on", phase.FORM_ENV: "attach"}, python=sys.executable,
                        request_ceiling=1000)
    assert built is None
    assert journal.events[-1][0] == "read_first_skipped" and journal.events[-1][1]["reason"] == "REQUEST_ROOM"


def test_attach_ladder_rungs_decrease_and_end_in_drop(tmp_path):
    journal = Journal()
    built = phase.build({"public_check_paths": ["tests/test_api.py"]}, _big_repo(tmp_path), "Fix total", journal,
                        environ={phase.SWITCH: "on", phase.FORM_ENV: "attach"}, python=sys.executable,
                        request_ceiling=82026)
    sizes = dict(journal.events)["read_first_ladder"]["rung_bytes"]
    assert sizes[0] == len(built.block.encode("utf-8"))
    assert sizes == sorted(set(sizes), reverse=True)
    text, steps = built.block, 0
    while True:
        stepped = phase.degrade({"role": "user", "content": text})
        if stepped is None:
            break
        assert len(stepped["content"].encode("utf-8")) < len(text.encode("utf-8"))
        text, steps = stepped["content"], steps + 1
        assert text.startswith(phase.MARKER)
    assert steps == len(sizes) - 1
    other = {"role": "user", "content": "not read-first"}
    assert phase.degrade(other) is other
