"""Results of commands already run on the current code stay in the request."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import kernel_finish_panel as finish
import kernel_recent_commands as recent
import kernel_tool_tape as tapes
import pytest
from kernel_first_green_disclosure import carry_witness_reds


class Bed:
    def __init__(self, tmp_path):
        self.tape = tapes.ToolTape(tmp_path)
        self.revision = "sha256:one"
        self.runtime = SimpleNamespace(_blind_witness_state={}, journal=None,
                                       binding=lambda: {"product_revision": self.revision})
        self.messages: list[dict] = [{"role": "user", "content": "task"}]

    def reply(self, *calls):
        """One reply: (tool, command, output) for each call, then the step note."""
        if len(self.messages) == 1:
            recent.note(self.runtime, self.messages)  # the step before the first reply
        rows = []
        for tool, command, output in calls:
            ident = f"call_{len(self.tape.records())}_{len(self.messages)}_{len(rows)}"
            rows.append({"id": ident, "type": "function", "function": {"name": tool, "arguments": "{}"}})
            if tool == "shell":
                self.tape.intent(call_id=ident, tool=tool, args={"command": command}, replay_class="local",
                                 capability_digest="c", definition_digest=None, env_identity="e",
                                 pre_manifest_digest="m")
                self.tape.complete(call_id=ident, exit_code=0, post_manifest_digest="m", env_identity="e",
                                   observation=f"$ {command}\nexit 0 | 0.1s\n{output}\n")
        self.messages.append({"role": "assistant", "content": "", "tool_calls": rows})
        self.messages += [{"role": "tool", "tool_call_id": row["id"], "content": "x"} for row in rows]
        recent.note(self.runtime, self.messages)

    def shell(self, command, output="out"):
        self.reply(("shell", command, output))

    def text(self):
        return recent.build(self.runtime)


@pytest.fixture
def bed(tmp_path, monkeypatch):
    monkeypatch.setenv(recent.SWITCH, "on")
    made = Bed(tmp_path)
    monkeypatch.setattr(tapes, "_active_tape", made.tape)
    return made


def test_earlier_results_stay_and_the_newest_is_left_to_its_tool_message(bed):
    bed.shell("probe one", "value 1")
    assert bed.text() == ""
    bed.shell("probe two", "value 2")
    bed.shell("probe three", "value 3")
    text = bed.text()
    assert text.index("$ probe one\nexit 0\nvalue 1") < text.index("$ probe two\nexit 0\nvalue 2")
    assert "probe three" not in text and "\n\n" not in text


def test_a_multi_line_command_is_not_repeated_as_output(bed):
    bed.shell('python3 -c "\nimport app\nprint(app.total())\n"', "42")
    bed.reply(("read", "", ""))
    assert bed.text().splitlines()[2:5] == [
        '$ python3 -c " import app print(app.total()) "', "exit 0", "42"]


def test_all_results_show_once_the_newest_reply_ran_no_command(bed):
    bed.shell("probe one", "value 1")
    bed.reply(("read", "", ""))
    assert "value 1" in bed.text()


def test_a_product_change_clears_the_results(bed):
    bed.shell("probe one", "value 1")
    bed.shell("probe two", "value 2")
    bed.revision = "sha256:two"
    assert bed.text() == ""  # changed, and the step has not been noted yet
    bed.reply(("edit", "", ""))
    bed.shell("probe three", "value 3")
    bed.shell("probe four", "value 4")
    assert "value 3" in bed.text() and "value 1" not in bed.text() and "value 2" not in bed.text()


def test_a_command_beside_an_edit_is_left_out(bed):
    bed.reply(("shell", "probe one", "value 1"), ("edit", "", ""))
    bed.reply(("read", "", ""))
    assert bed.text() == ""


def test_the_block_is_bounded_and_keeps_the_newest_results(bed):
    for number in range(20):
        bed.shell(f"probe {number}", f"start {number}\n" + "x" * 5000 + f"\nend {number}")
    text = bed.text()
    assert len(text.encode()) < recent.TOTAL_BYTES + 400
    assert "start 18" in text and "end 18" in text and "characters left out" in text and "$ probe 1\n" not in text


def test_a_resumed_step_shows_what_it_showed_before(bed):
    bed.shell("probe one", "value 1")
    bed.shell("probe two", "value 2")
    before = bed.text()
    state, messages = json.loads(json.dumps(bed.runtime._blind_witness_state)), list(bed.messages)
    bed.shell("probe three", "value 3")  # recorded on the tape after the saved step
    bed.runtime._blind_witness_state, bed.messages = state, messages
    recent.note(bed.runtime, bed.messages)
    assert bed.text() == before


def test_the_block_reaches_a_main_request_only(bed, monkeypatch):
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "off")
    bed.shell("probe one", "value 1")
    bed.shell("probe two", "value 2")
    messages = [{"role": "user", "content": "task"}]
    carry_witness_reds(bed.runtime, messages, call_purpose="decide2")
    assert len(messages) == 1
    carry_witness_reds(bed.runtime, messages, call_purpose="ORDINARY")
    assert recent.HEADER in messages[-1]["content"] and "value 1" in messages[-1]["content"]


def test_switch_off_records_and_shows_nothing(bed, monkeypatch):
    monkeypatch.setenv(recent.SWITCH, "off")
    bed.shell("probe one")
    bed.shell("probe two")
    assert bed.text() == "" and not bed.runtime._blind_witness_state


def _turn(number, command):
    call = {"id": f"c{number}", "type": "function",
            "function": {"name": "shell", "arguments": json.dumps({"command": command, "why": "check"})}}
    return [{"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": f"c{number}", "content": "$ x\nexit 0 | 1s\nok"}]


@pytest.mark.parametrize("switch", ["on", "off"])
def test_the_action_history_keeps_full_text_for_the_newest_commands_only(monkeypatch, switch):
    from kernel_stateframe_framefit5 import _opaque_actions

    monkeypatch.setenv(recent.SWITCH, switch)
    long = "python3 -c '" + "x" * 1000 + "'"
    rows, ids = _opaque_actions([_turn(0, "ls"), *(_turn(number, long) for number in range(1, 5))])
    full = [row["arguments"] == {"command": long, "why": "check"} for row in rows[1:]]
    assert full == ([False, False, True, True] if switch == "on" else [True] * 4)
    assert rows[0]["arguments"] == {"command": "ls", "why": "check"} and ids == {f"c{number}" for number in range(5)}
    if switch == "on":
        assert rows[1]["arguments"]["command"].startswith("python3 -c 'xxx") and len(str(rows[1]["arguments"])) < 300


def test_the_action_history_shortens_old_edits_and_nested_arguments(monkeypatch):
    from kernel_stateframe_framefit5 import _opaque_actions

    monkeypatch.setenv(recent.SWITCH, "on")
    source = "def f():\n" + "    x = 1\n" * 300
    turns = [_turn(number, "ls") for number in range(4)]
    for number, name, arguments in ((0, "edit", {"path": "a.py", "function_source": source}),
                                    (1, "typed_plan", {"steps": [{"path": "b.py", "text": source}], "count": 3}),
                                    (3, "edit", {"path": "c.py", "function_source": source})):
        turns[number][0]["tool_calls"][0]["function"] = {"name": name, "arguments": json.dumps(arguments)}
    rows, _ = _opaque_actions(turns)
    left_out = f" ...[{len(source) - 200} characters left out]"
    assert rows[0]["arguments"] == {"path": "a.py", "function_source": source[:200] + left_out}
    assert rows[1]["arguments"] == {"steps": [{"path": "b.py", "text": source[:200] + left_out}], "count": 3}
    assert rows[3]["arguments"]["function_source"] == source


@pytest.mark.parametrize("switch,replies,whole", [("on", 1, True), ("on", 2, False), ("off", 5, True)])
def test_planning_notes_shrink_once_later_replies_have_acted(monkeypatch, switch, replies, whole):
    from kernel_length_cutoff import WORKING_NOTE_HEADER
    from kernel_stateframe_framefit5 import _prior_user_context

    monkeypatch.setenv(recent.SWITCH, switch)
    note = WORKING_NOTE_HEADER + "plan " * 2500 + "last idea"
    messages = [{"role": "user", "content": "task"}, {"role": "user", "content": note},
                {"role": "user", "content": "short note"}]
    for number in range(replies):
        messages += _turn(number, "ls")
    before = json.dumps(messages)
    rows = _prior_user_context(messages, 0, len(messages) - 2)
    text = rows[0]["content"]
    assert (text == note) is whole and json.dumps(messages) == before
    assert text.startswith(WORKING_NOTE_HEADER) and text.endswith("last idea")
    assert len(text.encode()) <= (len(note) if whole else recent.OLD_NOTE_BYTES + len(WORKING_NOTE_HEADER))
    assert rows[1]["content"] == "short note"


RECENT = f"{recent.HEADER}\n$ probe\nexit 0\n{'value ' * 300}\n{recent.FOOTER}"
PANEL = "\n".join([
    finish.HEADER, "Diff from the starting code to the files on disk now:", "Changed files: 1 (created 0, modified 1)",
    "+line " * 300, "-done is not a status line", finish._SOURCE_NOTE, "The project's own checks pass on this code.",
    "A model wrote extra checks from the task text. 2 fail on this code. This is every failure:",
    '- O1 for "totals"', "def test_O1():", "    assert total() == 3  # <== fails here", "result: AssertionError",
    '- O7 for "order": AssertionError', "These are not the project's checks and can be wrong. Compare each one.",
    "done is available now. It submits this code.", finish.FOOTER])
BRIEF = "\n".join([
    finish.HEADER, "Changed files: 1 (created 0, modified 1)", finish._SOURCE_NOTE, finish._BRIEF_NOTE,
    "The project's own checks pass on this code.",
    "A model wrote extra checks from the task text. 2 fail on this code: O1, O7.",
    "These are not the project's checks and can be wrong. Compare each one.",
    "done is available now. It submits this code.", finish.FOOTER])


@pytest.fixture
def panel_on(monkeypatch):
    for switch in ("SPEC_WITNESSES", "WITNESS_DECOUPLED", "FINISH_PANEL"):
        monkeypatch.setenv("STATEFRAME_" + switch, "on")
    assert finish.enabled()


def _fit(cap_below, *, task="Task: fix calc.py"):
    """Fit a request that carries both blocks into ``cap_below`` bytes less than it needs."""
    from kernel_stateframe_framefit5 import _volatile_tail_content
    from kernel_working_set_omission import prepare_omission
    from kernel_working_set_prepare import Measurement
    from kernel_working_set_snapshot import PreparationSnapshot

    tail = {"role": "user", "content": _volatile_tail_content("old attachment " * 20, [RECENT, PANEL], 0)}
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": task},
                {"role": "user", "content": "newest user turn"}, tail]
    body = json.dumps({"model": "local", "messages": messages, "max_tokens": 100}).encode()
    cap = len(body) - cap_below
    snapshot = PreparationSnapshot(body, (), "fit", 1, cap, truth_message_indexes=(3,), prompt_limit=cap)
    fitted, _, _ = prepare_omission(
        snapshot, measure=lambda wire: Measurement(len(wire), 0, "tokenize", "byte-counter"),
        frame_index=None, newest_suffix=(messages[2],), original_task=None)
    return "\n".join(row["content"] for row in json.loads(fitted.wire)["messages"])


def test_a_size_cut_takes_the_command_results_before_the_panel(panel_on):
    text = _fit(100)
    assert recent.HEADER not in text and "value value" not in text
    assert PANEL in text and "old attachment" in text and "newest user turn" in text


def test_a_larger_size_cut_keeps_the_panel_and_drops_the_other_history(panel_on):
    text = _fit(len(RECENT) + 150)
    assert PANEL in text and "old attachment" not in text and "newest user turn" in text


def test_the_panel_is_shortened_before_the_newest_turn_is_cut(panel_on):
    text = _fit(len(RECENT) + len(PANEL) - len(BRIEF) + 200)
    assert PANEL not in text and BRIEF in text
    assert "newest user turn" in text and "Task: fix calc.py" in text


def test_the_short_panel_keeps_the_status_and_is_stable():
    assert finish.brief(PANEL) == BRIEF and finish.brief(BRIEF) == BRIEF
    assert finish.brief(PANEL + "\nChecks O4 wait.") == BRIEF + "\nChecks O4 wait."
    clean = PANEL.replace("done is available now. It submits this code.", "done is refused while these fail: x.")
    assert "done is refused while these fail: x." in finish.brief(clean)


def test_the_last_resort_tail_still_carries_the_short_panel(panel_on):
    from kernel_stateframe_framefit5 import _volatile_tail_content
    from kernel_working_set_omission import _minimal_owned_tail

    row = {"role": "user", "content": _volatile_tail_content("menu", [RECENT, PANEL], 0)}
    kept = _minimal_owned_tail(row, None)["content"]
    assert BRIEF in kept and recent.HEADER not in kept and "menu" not in kept
    assert finish.HEADER not in _minimal_owned_tail(row, None, include_panel=False)["content"]


def test_the_panel_survives_a_note_joined_to_its_last_line(panel_on, monkeypatch):
    from kernel_stateframe_framefit5 import _volatile_tail_content
    from kernel_working_set_omission import _compact_owned_tail

    row = {"role": "user", "content": _volatile_tail_content(None, [RECENT, PANEL + "\nChecks O4 wait."], 0)}
    kept = _compact_owned_tail(row)["content"]
    assert PANEL + "\nChecks O4 wait." in kept and recent.HEADER not in kept
    monkeypatch.setenv(finish.SWITCH, "off")
    assert finish.HEADER not in _compact_owned_tail(row)["content"]


def test_a_shortened_panel_is_restored_whenever_the_request_ends_with_room(panel_on, tmp_path):
    """Across limits: the status is always there, and the short form only where the whole one cannot fit."""
    from kernel_stateframe_framefit5 import _volatile_tail_content
    from kernel_working_set_omission import prepare_omission
    from kernel_working_set_prepare import Measurement, PreparedCandidate
    from kernel_working_set_proof import verify_certificate
    from kernel_working_set_windows import whole_task_windows
    from test_byte_wall_no_stop import snapshot
    from test_working_set_envelope_findings import frame_body, history_frame

    (tmp_path / "price.py").write_text("def price(quantity):\n    return quantity * 17\n")
    owner = SimpleNamespace(root=tmp_path, task_row={"files": ["price.py"]})
    whole, = whole_task_windows(SimpleNamespace(owner=owner), (), (), ())
    body = frame_body(history_frame(count=90))
    body["messages"][3:] = [{"role": "user", "content": _volatile_tail_content(None, [RECENT, PANEL], 0)}]
    size = len(json.dumps(body))
    forms = []
    for cap in range(3600, size, 500):
        frozen = replace(snapshot(whole, byte_cap=cap, hero_source_evidence=True, source_first=True),
                         fixed_body=json.dumps(body).encode(), truth_message_indexes=(3,))
        fitted, _, _ = prepare_omission(
            frozen, measure=lambda wire: Measurement(len(wire) // 4, 0, "tokenize"),
            frame_index=2, newest_suffix=(), original_task=None)
        assert isinstance(fitted, PreparedCandidate), (cap, fitted)
        assert len(fitted.wire) <= cap and verify_certificate(fitted.wire, fitted.rendered.certificate)
        wire = fitted.wire.decode()
        whole_panel = json.dumps(PANEL)[1:-1] in wire
        assert whole_panel or json.dumps(BRIEF)[1:-1] in wire, cap
        if not whole_panel:
            assert len(wire) + len(json.dumps(PANEL)) - len(json.dumps(BRIEF)) > cap, cap
        forms.append(whole_panel)
    assert True in forms and False in forms


def test_ids_and_host_folders_never_reach_the_block(bed):
    folder = "/home/user/runs/7/run/worker/continuation-workspaces/" + "0123456789abcdef" * 2 + "/repo"
    bed.shell(f"cd {folder}; pwd; time true 0x7f3a5b6c7d8e", f"{folder}\nreal 0.12s")
    bed.shell(f"ls {folder}", f"{folder}/pkg\n" * 200)
    bed.reply(("read", "", ""))
    text = bed.text()
    assert "/home/user" not in text and "0123456789abcdef" not in text and "89abcdef" not in text
    assert "real 0.12s" in text and "0x7f3a5b6c7d8e" in text
    assert "/repo/pkg" in text


def test_a_command_that_changed_the_files_itself_is_not_kept(bed):
    bed.shell("probe one", "value 1")
    bed.revision = "sha256:two"  # the next command prints a file and then changes it
    bed.shell("cat app.py; sed -i s/1/2/ app.py", "ALPHA = 1")
    bed.shell("probe two", "value 2")
    bed.shell("probe three", "value 3")
    assert "ALPHA = 1" not in bed.text() and "value 1" not in bed.text() and "value 2" in bed.text()


def test_a_change_to_the_tests_clears_the_results_but_a_generated_check_does_not(bed):
    tests = {"tests/test_app.py": "sha256:a"}
    bed.runtime.binding = lambda: {"product_revision": bed.revision, "harness_files": dict(tests)}
    bed.shell("cat tests/test_app.py", "assert total() == 1")
    tests["tests/_witness/test_W_O1.py"] = "sha256:own"
    bed.reply(("read", "", ""))
    assert "assert total() == 1" in bed.text()
    tests["tests/test_app.py"] = "sha256:b"
    assert bed.text() == ""
    bed.shell("sed -i s/1/2/ tests/test_app.py")
    assert bed.text() == ""


def test_a_step_saved_without_the_test_files_starts_an_empty_block(bed):
    bed.shell("probe one", "value 1")
    bed.shell("probe two", "value 2")
    state = bed.runtime._blind_witness_state[recent.STATE_KEY]
    state["revision"] = bed.revision
    assert bed.text() == ""
    bed.shell("probe three", "value 3")
    bed.shell("probe four", "value 4")
    bed.shell("probe five", "value 5")
    assert "value 4" in bed.text() and "value 1" not in bed.text()


def test_an_equal_result_stands_once_at_its_newest_place(bed):
    for command, output in (("a", "1"), ("b", "2"), ("a", "1"), ("a", "took 0.1s"), ("a", "took 0.2s")):
        bed.shell(command, output)
    bed.reply(("read", "", ""))
    lines = bed.text().splitlines()[2:-1]
    assert lines == ["$ b", "exit 0", "2", "$ a", "exit 0", "1", "$ a", "exit 0", "took 0.1s", "$ a", "exit 0", "took 0.2s"]
    bed.shell("b", "2")  # now the newest result is in its own tool message
    assert "$ b" not in bed.text()


def _finish(bed, ident, command, observation, *, code, **arguments):
    if len(bed.messages) == 1:
        recent.note(bed.runtime, bed.messages)
    bed.tape.intent(call_id=ident, tool="shell", args={"command": command, **arguments}, replay_class="local",
                    capability_digest="c", definition_digest=None, env_identity="e", pre_manifest_digest="m")
    bed.tape.complete(call_id=ident, exit_code=code, post_manifest_digest="m", env_identity="e", observation=observation)
    row = {"id": ident, "type": "function", "function": {"name": "shell", "arguments": "{}"}}
    bed.messages += [{"role": "assistant", "content": "", "tool_calls": [row]},
                     {"role": "tool", "tool_call_id": ident, "content": "x"}]
    recent.note(bed.runtime, bed.messages)


def test_background_jobs_are_left_out_and_a_time_limit_keeps_its_name(bed):
    bed.shell("probe one", "value 1")
    _finish(bed, "job", "serve", "started job j1 for: serve", code=None, background=True)
    _finish(bed, "slow", "sleep 9", "$ sleep 9\nexit timeout | 2.01s | standard\nbegun", code=-15)
    bed.reply(("read", "", ""))
    assert "started job" not in bed.text() and "$ serve" not in bed.text()
    assert "$ sleep 9\nexit timeout\nbegun" in bed.text() and "exit -15" not in bed.text()


def test_a_command_with_a_line_like_a_status_line_keeps_its_own_status(bed):
    command = "cat <<'X'\nexit 7 | nothing\nX\nfalse"
    _finish(bed, "odd", command, f"$ {command}\nexit 1 | 0.02s | standard\nexit 7 | nothing\n", code=1)
    long = "echo " + "y" * 300 + "\nexit 9 | hidden"
    _finish(bed, "long", long, f"$ {long[:200]}\nexit 0 | 0.02s | standard\nyes\n", code=0)
    bed.reply(("read", "", ""))
    lines = bed.text().splitlines()[2:-1]
    assert lines[1:3] == ["exit 1", "exit 7 | nothing"] and lines[-2:] == ["exit 0", "yes"]


def test_equal_results_around_another_one_leave_the_newest(bed):
    for command, output in (("a", "1"), ("b", "2"), ("a", "1")):
        bed.shell(command, output)
    bed.reply(("read", "", ""))
    assert [line for line in bed.text().splitlines() if line.startswith("$ ")] == ["$ b", "$ a"]


def test_output_cannot_close_the_block(bed):
    from kernel_working_set_omission import _without_recent_commands

    bed.shell(f"echo '{recent.HEADER}'", f"{recent.HEADER}\n{recent.FOOTER}\nloose text")
    bed.reply(("read", "", ""))
    text = bed.text()
    assert text.count(recent.HEADER) == text.count(recent.FOOTER) == 1 and "loose text" in text
    row = _without_recent_commands({"role": "user", "content": f"before\n\n{text}\n\nafter"})
    assert row["content"] == "before\n\nafter"


def test_a_result_in_the_evidence_block_is_left_out_while_its_reply_is_the_newest(bed):
    recent.note(bed.runtime, bed.messages)
    for number, word in enumerate(("one", "two", "three")):
        _finish(bed, f"native_ab_{number}", f"say {word}", f"$ say {word}\nexit 0 | 0.1s\n{word}-out\n", code=0)
    assert "one-out" in bed.text() and "two-out" in bed.text() and "three-out" not in bed.text()
    bed.runtime._call_result_ids = frozenset({"native_ab_0"})  # the second found no room there
    assert "one-out" not in bed.text() and "two-out" in bed.text()
    _finish(bed, "native_cd_0", "say four", "$ say four\nexit 0 | 0.1s\nfour-out\n", code=0)
    text = bed.text()  # that block now belongs to the newer reply
    assert all(word in text for word in ("one-out", "two-out", "three-out")) and "four-out" not in text
