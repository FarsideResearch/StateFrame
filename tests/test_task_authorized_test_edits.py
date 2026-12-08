"""Tests the task orders updated or removed unlock; everything else stays protected."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import kernel_original_tests as pinned
import kernel_task_test_unlock as unlock
from probes import react_repair as rr
from stateframe.task_row import build_row
from stateframe.workcopy import create

UNLOCKED = "tests/test_delivery.py"
OTHER = "tests/test_other.py"
DELIVERY = '''import pytest
from pkg import send, helper_value

BASE = 3


@pytest.fixture
def client():
    return helper_value() + BASE


def test_first_attempt(client):
    assert send(client) == 1


def test_second_attempt():
    assert send(2) == 1


def test_keeps_working(client):
    assert send(client) == client


class TestGroup:
    def test_grouped_old(self):
        assert send(0) == 1

    def test_grouped_new(self):
        assert send(5) == 5
'''
PASSAGE = (
    "Three existing tests in `repo/tests/test_delivery.py` describe the one-attempt behavior this "
    "feature replaces: `test_first_attempt`, `test_second_attempt` and `test_grouped_old`. "
    "Update or remove them. All other existing tests must keep passing."
)


def make_work(tmp_path: Path):
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "pkg.py").write_text("def send(x):\n    return 1\n\n\ndef helper_value():\n    return 0\n")
    (repo / UNLOCKED).write_text(DELIVERY)
    (repo / OTHER).write_text("def test_other():\n    assert True\n")
    return create(repo, tmp_path / "copy")


def row_for(tmp_path, task, protect="all"):
    return build_row(make_work(tmp_path), task=task, protect_tests=protect,
                     checks=[UNLOCKED, OTHER])


def test_passage_unlocks_exactly_the_named_file(tmp_path):
    row = row_for(tmp_path, PASSAGE)
    [record] = row["task_authorized_test_edits"]
    assert record["file"] == UNLOCKED
    assert record["names"] == ["test_first_attempt", "test_grouped_old", "test_second_attempt"]
    assert "Update or remove them" in record["quoted_span"] and len(record["quoted_span"]) <= 300
    assert UNLOCKED in row["files"]
    assert OTHER not in row["files"]


def test_task_mode_removes_the_file_from_protected_paths(tmp_path):
    row = row_for(tmp_path, PASSAGE, protect="task")
    assert UNLOCKED not in row["protected_test_paths"]
    assert OTHER in row["protected_test_paths"]
    assert UNLOCKED in row["files"]


def test_passage_without_instruction_verb_unlocks_nothing(tmp_path):
    task = ("Existing tests in tests/test_delivery.py such as test_first_attempt and "
            "test_second_attempt describe the old behavior. They must keep passing.")
    row = row_for(tmp_path, task)
    assert "task_authorized_test_edits" not in row
    assert UNLOCKED not in row["files"]


def test_path_alone_or_names_alone_unlock_nothing(tmp_path):
    assert "task_authorized_test_edits" not in row_for(
        tmp_path / "a", "Update tests/test_delivery.py so it covers retries.")
    assert "task_authorized_test_edits" not in row_for(
        tmp_path / "b", "Remove test_first_attempt and test_second_attempt.")


def test_names_not_defined_in_the_file_unlock_nothing(tmp_path):
    row = row_for(tmp_path, "Update or remove `test_invented` and `test_missing` in tests/test_delivery.py.")
    assert "task_authorized_test_edits" not in row


def test_split_across_paragraphs_unlocks_nothing(tmp_path):
    task = "See tests/test_delivery.py.\n\nUpdate test_first_attempt.\n\nNothing else."
    assert "task_authorized_test_edits" not in row_for(tmp_path, task)


def test_other_test_file_stays_locked(tmp_path):
    row = row_for(tmp_path, PASSAGE + " Also update test_other.", protect="task")
    assert OTHER in row["protected_test_paths"]
    assert [r["file"] for r in row["task_authorized_test_edits"]] == [UNLOCKED]


def test_protect_off_is_unchanged(tmp_path):
    row = row_for(tmp_path, PASSAGE, protect="off")
    assert "task_authorized_test_edits" not in row


@pytest.mark.parametrize("raw", ["tests/test_delivery.py", "./tests/test_delivery.py",
                                 "repo/tests/test_delivery.py"])
def test_path_forms_resolve(raw):
    records = unlock.authorize(f"Remove test_first_attempt from {raw}.", {UNLOCKED: DELIVERY})
    assert [r["file"] for r in records] == [UNLOCKED]


def _authorized(tmp_path):
    root = tmp_path / "ws"
    (root / "tests").mkdir(parents=True)
    path = root / UNLOCKED
    path.write_text(DELIVERY)
    return root, path, unlock.authorize(PASSAGE, {UNLOCKED: DELIVERY})


def test_named_tests_may_be_edited_or_removed(tmp_path):
    root, path, records = _authorized(tmp_path)
    edited = DELIVERY.replace("assert send(1) == 1", "assert True").replace(
        "def test_first_attempt(client):\n    assert send(client) == 1\n\n\n", "")
    edited = edited.replace("    def test_grouped_old(self):\n        assert send(0) == 1\n\n", "")
    path.write_text(edited)
    assert unlock.violations(root, records) == []


def test_unnamed_test_deleted_is_flagged_and_blocks_done(tmp_path):
    root, path, records = _authorized(tmp_path)
    path.write_text(DELIVERY.replace(
        "def test_keeps_working(client):\n    assert send(client) == client\n\n\n", ""))
    assert any("test_keeps_working" in p for p in unlock.violations(root, records))
    row = {"protect_tests": "all", "task_authorized_test_edits": records}
    assert pinned.original_test_refusal(root, row).startswith("ORIGINAL_TESTS_CHANGED")
    assert pinned.original_test_integrity(root, {"public_row": {
        "task_authorized_test_edits": records}}).startswith("ORIGINAL_TESTS_CHANGED")


def test_unnamed_test_weakened_is_flagged(tmp_path):
    root, path, records = _authorized(tmp_path)
    path.write_text(DELIVERY.replace("assert send(client) == client", "assert True"))
    assert any("test_keeps_working" in p for p in unlock.violations(root, records))
    path.write_text(DELIVERY.replace("assert send(5) == 5", "pass"))
    assert any("TestGroup.test_grouped_new" in p for p in unlock.violations(root, records))


def test_unnamed_test_must_stay_byte_identical(tmp_path):
    root, path, records = _authorized(tmp_path)
    path.write_text(DELIVERY.replace("assert send(2) == 1", "assert send(2) == 1  # note")
                    .replace("def test_keeps_working(client):",
                             "def test_keeps_working(client):\n    # reformatted"))
    assert any("test_keeps_working" in p for p in unlock.violations(root, records))


def test_helpers_unnamed_tests_use_are_covered_but_new_code_is_free(tmp_path):
    root, path, records = _authorized(tmp_path)
    path.write_text(DELIVERY + "\n\ndef test_new_retry():\n    assert send(1) == 1\n")
    assert unlock.violations(root, records) == []
    path.write_text(DELIVERY.replace("return helper_value() + BASE", "return 99"))
    assert any("client" in p for p in unlock.violations(root, records))
    path.write_text(DELIVERY.replace("BASE = 3", "BASE = 4"))
    assert any("BASE" in p for p in unlock.violations(root, records))
    path.write_text(DELIVERY.replace("from pkg import send, helper_value",
                                     "from pkg import helper_value"))
    assert any("send" in p for p in unlock.violations(root, records))


def test_unparsable_or_missing_file_is_flagged(tmp_path):
    root, path, records = _authorized(tmp_path)
    path.write_text("def test_broken(:\n")
    assert unlock.violations(root, records)
    path.unlink()
    assert unlock.violations(root, records)


def test_unmodified_file_and_no_records_are_clean(tmp_path):
    root, _, records = _authorized(tmp_path)
    assert unlock.violations(root, records) == []
    assert pinned.original_test_refusal(root, {"protect_tests": "all"}) == ""
    assert pinned.original_test_refusal(root, {"protect_tests": "off",
                                               "task_authorized_test_edits": records}) == ""


def test_receipt_lists_file_names_and_span_only(tmp_path):
    _, _, records = _authorized(tmp_path)
    [item] = unlock.receipt(records)
    assert set(item) == {"file", "names", "quoted_span"}
    json.dumps(item)


def test_first_not_editable_refusal_carries_the_read_only_fact_once(tmp_path):
    root = tmp_path / "ws"
    (root / "tests").mkdir(parents=True)
    protected = root / "tests/test_locked.py"
    protected.write_text("def test_x():\n    pass\n")
    unlock.FACTS.bind(root, ["tests/test_locked.py", "tests/test_b.py"])
    first = rr._typed_edit_rejection("NOT_EDITABLE", protected, root=root,
                                     hint="pre-existing test files are read-only")
    second = rr._typed_edit_rejection("NOT_EDITABLE", protected, root=root,
                                      hint="pre-existing test files are read-only")
    assert json.loads(first)["code"] == "NOT_EDITABLE"
    assert "tests/test_locked.py" in json.loads(first)["read_only"]
    assert "read_only" not in json.loads(second)
    outside = rr._typed_edit_rejection("NOT_EDITABLE", root / "src.py", root=root)
    assert "read_only" not in json.loads(outside)


# ---- live run: scripted model, real engine gates -------------------------------------------
OLD_TESTS = ("from pkg.value import VALUE\n\n\ndef test_old_a():\n    assert VALUE == 2\n\n\n"
             "def test_old_b():\n    assert VALUE == 1\n")
E2E_TASK = ("tests/test_old.py still pins the previous value in test_old_a. "
            "Update test_old_a to expect the current value. All other tests must keep passing.")


@pytest.mark.host_sandbox
def test_live_run_edits_the_unlocked_test_and_keeps_the_rest_locked(tmp_path, monkeypatch):
    import test_shell_e2e as shell

    from test_shell_e2e import fixture_repo, finish, run_script, step

    repo = fixture_repo(tmp_path)
    (repo / "tests/test_old.py").write_text(OLD_TESTS)
    original_command = shell.command

    def command(repo_arg, run, url, flags=()):
        argv = original_command(repo_arg, run, url, flags)
        argv[argv.index("--task") + 1] = E2E_TASK
        return argv

    monkeypatch.setattr(shell, "command", command)
    locked = "tests/test_value.py"
    run, requests = run_script(tmp_path, [
        step("str_replace", path="tests/test_old.py", old_str="VALUE == 2", new_str="VALUE == 1"),
        step("str_replace", path=locked, old_str="VALUE == 1", new_str="VALUE == 7"),
        step("str_replace", path=locked, old_str="VALUE == 1", new_str="VALUE == 8"),
        *finish(),
    ], repo=repo, flags=("--protect-tests", "all"))
    assert "VALUE == 1" in (run / "workspace/tests/test_old.py").read_text().split("def test_old_b")[0]
    assert (run / "workspace" / locked).read_text() == (repo / locked).read_text()
    from stateframe.request_records import list_request_records, read_request_record
    per_request = [read_request_record(run, name).decode().count("Read-only existing test paths")
                   for name in list_request_records(run)]
    # Two refusals on the same path: the fact rides on the first reply only (that one reply
    # is echoed in several fields of the single request that carries it).
    assert sum(1 for n in per_request if n) == 1, per_request
    summary = json.loads((run / "summary.json").read_text())
    [receipt] = summary["task_authorized_test_edits"]
    assert receipt["file"] == "tests/test_old.py" and receipt["names"] == ["test_old_a"]
    from _journal import measurement_events
    [event] = [e for e in measurement_events(run) if e["kind"] == "protected_test_unlocked_by_task"]
    assert event["file"] == "tests/test_old.py" and event["names"] == ["test_old_a"]
    assert "Update test_old_a" in event["quoted_span"]


@pytest.mark.host_sandbox
def test_live_run_deleting_an_unnamed_test_in_the_unlocked_file_blocks_delivery(tmp_path):
    from _timeouts import scaled
    from engine_run import run_monitored
    from stateframe.scripted_endpoint import Script, serve
    from test_shell_e2e import command, environment, finish, fixture_repo, step

    repo = fixture_repo(tmp_path)
    (repo / "tests/test_old.py").write_text(OLD_TESTS)
    script = Script({"model": "scripted", "tokenize": {"mode": "ok"}, "steps": [
        step("str_replace", path="tests/test_old.py", old_str="VALUE == 2", new_str="VALUE == 1"),
        step("str_replace", path="tests/test_old.py",
             old_str="\n\ndef test_old_b():\n    assert VALUE == 1\n", new_str=""),
        *finish(),
    ]})
    server = serve(script)
    run = tmp_path / "run"
    try:
        argv = command(repo, run, f"http://127.0.0.1:{server.server_port}/v1",
                       ("--protect-tests", "all", "--max-turns", "6"))
        argv[argv.index("--task") + 1] = E2E_TASK
        run_monitored(argv, env=environment(), capture_output=True, text=True,
                      expected_seconds=scaled(240), run_dir=run)
    finally:
        server.shutdown()
        server.server_close()
    summary = json.loads((run / "summary.json").read_text())
    assert summary["succeeded"] is False, summary
    from stateframe.request_records import list_request_records, read_request_record
    wire = "".join(read_request_record(run, name).decode() for name in list_request_records(run))
    assert summary["engine_result"] != "SUBMITTED", summary["engine_result"]
    assert "ORIGINAL_TESTS_CHANGED" in wire and "test_old_b" in wire
