"""Exercise original-test integrity through the CLI, scripted model and host checks."""

import json
from pathlib import Path

import pytest

from _journal import measurement_events
from _timeouts import scaled
from engine_run import run_monitored
from stateframe.scripted_endpoint import Script, serve
from stateframe.request_records import list_request_records, read_request_record
from test_shell_e2e import command, environment, finish, fixture_repo, run_script, step


pytestmark = pytest.mark.host_sandbox
SCRIPTS = Path(__file__).parent / "e2e"


def _run_script(tmp_path, repo, steps, flags, *, max_turns=8):
    run = tmp_path / "run"
    script = Script({"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"}})
    server = serve(script)
    try:
        result = run_monitored(
            command(repo, run, f"http://127.0.0.1:{server.server_port}/v1",
                    (*flags, "--max-turns", str(max_turns))),
            env=environment(), capture_output=True, text=True,
            expected_seconds=scaled(240), run_dir=run,
        )
    finally:
        server.shutdown()
        server.server_close()
    summary = json.loads((run / "summary.json").read_text())
    assert summary["engine_result"] != "ENGINE_ERROR", result.stdout + result.stderr + str(summary)
    script.assert_consumed()
    requests = [json.loads(read_request_record(run, name)) for name in list_request_records(run)]
    return run, summary, requests, result


def _assert_contested(run, summary, requests, path):
    note = f"contested original {path}: modified; pinned version fails 1"
    assert summary["contested_originals"] == [note]
    assert summary["tests_after"]["contested_originals"] == [note]
    assert note in (run / "tests-after.txt").read_text()
    events = measurement_events(run)
    assert [event["note"] for event in events if event["kind"] == "contested_original"] == [note]
    assert any(note in json.dumps(event) for event in events
               if event["kind"] != "contested_original")
    assert any(note in str(message.get("content")) for request in requests
               for message in request["messages"] if message.get("role") == "user")


def test_all_protection_covers_undeclared_suffix_test_and_shell_restore(tmp_path):
    repo = fixture_repo(tmp_path)
    path = "pkg/value_test.py"
    original = "def test_original():\n    assert True\n"
    (repo / path).write_text(original)
    run, requests = run_script(
        tmp_path,
        [
            step("str_replace", path=path, old_str="assert True", new_str="assert False"),
            step("edit", path=path, function_source="def test_original():\n    assert False\n"),
            step("file_create", path=path, content=""),
            step("file_move", source=path, destination="pkg/moved.py"),
            step("file_delete", path=path),
            step("shell", command=f"printf '# changed\\n' > {path}"),
            *finish(),
        ],
        repo=repo,
        flags=("--protect-tests", "all", "--check", "tests/test_value.py", "--in-place"),
    )
    assert (run / "workspace" / path).read_text() == original
    assert (repo / path).read_text() == original
    assert not (run / "workspace/pkg/moved.py").exists()
    assert f"{path} (protected test or inode alias)" in requests
    journal = json.dumps(measurement_events(run))
    assert "workspace write was restored" in journal


def test_declared_suffix_check_runs_with_its_original_bytes(tmp_path):
    repo = fixture_repo(tmp_path)
    path = "pkg/value_test.py"
    original = b"from pkg.value import VALUE\r\ndef test_original():\r\n    assert VALUE == 1\r\n"
    (repo / path).write_bytes(original)
    run, _ = run_script(
        tmp_path,
        [step("run_tests", target=path), step("done", summary="Verified the original check.")],
        repo=repo, flags=("--protect-tests", "all", "--check", path),
    )
    summary = json.loads((run / "summary.json").read_text())
    assert summary["tests_before"]["passed"] is True and summary["tests_after"]["passed"] is True
    assert (run / "workspace" / path).read_bytes() == original


@pytest.mark.parametrize("flags", [(), ("--protect-tests", "all")], ids=["default", "all"])
def test_done_cannot_go_green_by_changing_an_original_call_site(tmp_path, flags):
    repo = fixture_repo(tmp_path)
    (repo / "pkg/value.py").write_text("def pick(value):\n    return value\n")
    original = "from pkg.value import pick\ndef test_original():\n    assert pick(1) == 2\n"
    path = "tests/test_value.py"
    (repo / path).write_text(original)
    steps = json.loads((SCRIPTS / "pinned_call_site.script.json").read_text())["steps"]
    run, summary, requests, _ = _run_script(tmp_path, repo, steps, (*flags, "--check", path), max_turns=4)
    assert summary["protect_tests"] == ("all" if flags else "off"), summary
    assert summary["tests_before"]["passed"] is False, summary
    assert summary["succeeded"] is False, summary
    assert summary["tests_after"]["passed"] is not True, summary
    assert (repo / path).read_text() == original
    events = measurement_events(run)
    if flags:
        assert f"restored (not allowed): {path}" in json.dumps(events)
        assert (run / "workspace" / path).read_text() == original
        assert "contested_originals" not in summary
    else:
        assert (run / "workspace" / path).read_text() == original.replace("pick(1)", "pick(2)")
        assert not any(event["kind"] == "original_tests_refused" for event in events)
        assert summary["check_outcome"] == "fail"
        _assert_contested(run, summary, requests, path)


def test_behavior_change_submits_with_pinned_failure(tmp_path):
    repo = fixture_repo(tmp_path)
    path = "tests/test_value.py"
    steps = json.loads((SCRIPTS / "pinned_behavior_change.script.json").read_text())["steps"]
    run, summary, requests, _ = _run_script(
        tmp_path, repo, steps, ("--check", path, "--task",
                               "Change VALUE in pkg/value.py from 1 to 2 and update its test to expect 2."))
    assert summary["engine_result"] == "SUBMITTED", summary
    assert summary["artifact"] == "saved" and summary["check_outcome"] == "fail", summary
    assert summary["tests_after"]["exit_code"] == 1
    assert (run / "workspace/pkg/value.py").read_text() == "VALUE = 2\n"
    assert "assert VALUE == 2" in (run / "workspace" / path).read_text()
    _assert_contested(run, summary, requests, path)


def test_default_grades_undeclared_suffix_against_parent_bytes(tmp_path):
    repo = fixture_repo(tmp_path)
    path = "pkg/value_test.py"
    (repo / path).write_text("def test_original():\n    assert True\n")
    run, requests = run_script(
        tmp_path,
        [step("str_replace", path=path, old_str="assert True", new_str="assert False"),
         step("run_tests", target=path), *finish()],
        repo=repo, flags=("--check", "tests/test_value.py"),
    )
    assert "assert False" in (run / "workspace" / path).read_text()
    assert "pytest exit 0" in requests
    spec = json.loads((run / "spec.json").read_text())
    assert path in spec["original_test_hashes"] and path not in spec["public_row"]["public_check_paths"]


@pytest.mark.parametrize(("flag", "json_output"), [("--in-place", False), ("--apply-changes", True)])
def test_contested_original_applies_and_leads_every_summary(tmp_path, flag, json_output):
    repo = fixture_repo(tmp_path)
    path = "tests/test_value.py"
    steps = json.loads((SCRIPTS / "pinned_behavior_change.script.json").read_text())["steps"]
    flags = (flag, "--check", path, "--task", "Change VALUE to 2 and update the test to expect 2.")
    if json_output:
        flags += ("--json",)
    run, summary, _, result = _run_script(tmp_path, repo, steps, flags)
    header = f"APPLIED WITH CONTESTED ORIGINALS: {path} (pinned fails 1, edited passes)"
    assert result.returncode == 0 and summary["succeeded"], result.stdout + result.stderr
    assert summary["tests_after"]["passed"] is False
    assert summary["applied_in_place"] == ["pkg/value.py", path]
    assert (repo / "pkg/value.py").read_text() == "VALUE = 2\n"
    assert "assert VALUE == 2" in (repo / path).read_text()
    assert next(iter(summary)) == "applied_with_contested_originals"
    assert summary["applied_with_contested_originals"] == [header]
    assert (run / "tests-after.txt").read_text().splitlines()[0] == header
    if json_output:
        output = json.loads(result.stdout)
        assert next(iter(output)) == "applied_with_contested_originals"
        assert output["applied_with_contested_originals"] == [header]
    else:
        assert result.stdout.index(header) < result.stdout.index("=== final diff ===")


@pytest.mark.parametrize(("guard", "detail"), [
    ("G1", "unrelated pinned check failed: tests/test_other.py::test_unrelated"),
    ("G2", "edited suite test did not pass: tests/test_value.py::test_value"),
    ("G3", "original test IDs changed: tests/test_value.py::test_stable"),
    ("G4", "new test failed: tests/test_new.py::test_candidate"),
    ("G5", "contested original tests/test_value.py edits no assertion"),
])
def test_contested_original_refuses_each_failed_guard(tmp_path, guard, detail):
    repo = fixture_repo(tmp_path)
    path = "tests/test_value.py"
    steps = json.loads((SCRIPTS / "pinned_behavior_change.script.json").read_text())["steps"]
    if guard == "G1":
        (repo / "tests/test_other.py").write_text(
            "from pkg.value import VALUE\ndef test_unrelated():\n    assert VALUE == 1\n")
    elif guard == "G2":
        steps[1]["arguments"]["new_str"] = "assert VALUE == 3"
    elif guard == "G3":
        with (repo / path).open("a") as file:
            file.write("\ndef test_stable():\n    assert True\n")
        steps.insert(2, step("str_replace", path=path, old_str="def test_stable", new_str="def test_z_renamed"))
    elif guard == "G4":
        steps.insert(2, step("file_create", path="tests/test_new.py",
                             content="def test_candidate():\n    assert False\n"))
    else:
        (repo / "pkg/value.py").write_text("def pick(value):\n    return value\n")
        (repo / path).write_text("from pkg.value import pick\ndef test_value():\n    argument = 1\n    assert pick(argument) == 1\n")
        steps[:2] = [step("str_replace", path="pkg/value.py", old_str="return value", new_str="return value + 1"),
                     step("str_replace", path=path, old_str="argument = 1", new_str="argument = 0")]
    source = (repo / path).read_bytes()
    product = (repo / "pkg/value.py").read_bytes()
    run, summary, _, result = _run_script(
        tmp_path, repo, steps, ("--in-place", "--check", path, "--task",
                               "Implement the requested product and test updates."))
    refusal = f"not applied: {detail} ({guard})"
    assert summary["in_place_skipped"] == refusal, summary
    assert result.returncode == 1 and refusal in result.stdout
    assert summary["check_outcome"] == "fail" and not summary["succeeded"]
    assert summary["applied_in_place"] == [] and "applied_with_contested_originals" not in summary
    assert (repo / path).read_bytes() == source
    assert (repo / "pkg/value.py").read_bytes() == product
    assert not (repo / "tests/test_new.py").exists()
    assert (run / "final.diff").read_text()
    assert (run / "tests-after.txt").read_text().splitlines()[0] == refusal
