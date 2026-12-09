"""Full replay must reuse stable, recorded intake-check output."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
import kernel_visible_refresh as visible_refresh
from kernel_visible_refresh import public_check_output


def _volatile_pytest_summary(repo: Path) -> None:
    (repo / "conftest.py").write_text(
        "import os\n"
        "def pytest_terminal_summary(terminalreporter, exitstatus, config):\n"
        "    pid = os.getpid()\n"
        "    terminalreporter.write_line(\n"
        "        f'pytest volatile marker in {pid}.23s at '\n"
        "        f'/tmp/pytest-of-x/pytest-{pid}/marker.txt')\n",
        encoding="utf-8",
    )


def _workspace_file_fixture(repo: Path) -> None:
    with (repo / "conftest.py").open("a", encoding="utf-8") as stream:
        stream.write(
            "\nfrom pathlib import Path\n"
            "import pytest\n"
            "@pytest.fixture(scope='session', autouse=True)\n"
            "def generate_workspace_file(request):\n"
            "    generated = Path(request.config.rootpath) / 'fixture-generated.txt'\n"
            "    generated.write_text('created by pytest fixture\\n', encoding='utf-8')\n"
        )


def test_check_output_normalizer_removes_timing_and_temp_paths():
    raw = (
        "FAILED tests/test_pricing.py::test_discount - AssertionError: "
        "assert actual == expected\n"
        "E       expected 80.0, got 20.0\n"
        "=========================== short test summary info ===========================\n"
        "====================== 1 failed in 1.23s ======================\n"
        "====================== slowest 2 durations ======================\n"
        "0.71s call     tests/test_pricing.py::test_discount\n"
        "(1 durations < 0.005s hidden.  Use -vv to show these durations.)\n"
        "E   details at /tmp/pytest-of-x/pytest-8/test_discount0/output.txt\n"
    )

    normalized = public_check_output(None, {"exit_code": 1, "stdout": raw, "stderr": ""})

    assert "=== 1 failed ===" in normalized
    assert "AssertionError" in normalized
    assert "expected 80.0, got 20.0" in normalized
    assert "in 1.23s" not in normalized
    assert "in <duration>" not in normalized
    assert "0.71s" not in normalized
    assert "0.005s" not in normalized
    assert "/tmp/pytest-of-x/pytest-8/test_discount0/output.txt" not in normalized
    assert "<TEMP_PATH>" in normalized


def test_intake_replay_does_not_use_check_text_from_wire_messages(tmp_path, monkeypatch):
    from kernel_tool_tape import configure_replay

    panel = "[Public check output] exit=1\nFAILED test_price.py::test_price\n"
    request = tmp_path / "attempts/1/wire/0001.request.json"
    request.parent.mkdir(parents=True)
    request.write_text(json.dumps({"messages": [{"role": "user", "content": panel}]}),
                       encoding="utf-8")
    configure_replay(tmp_path, active=True)
    runtime = SimpleNamespace()
    monkeypatch.setattr(visible_refresh, "public_check_evidence",
                        lambda runtime: (("tests/test_price.py",), None))
    try:
        assert visible_refresh.intake_check_required(runtime)
        assert not visible_refresh.replay_intake_check_results(runtime, ("tests/test_price.py",))
        assert public_check_output(runtime, None) == ""
    finally:
        configure_replay(tmp_path, active=False)


@pytest.mark.parametrize("replaying", [False, True], ids=["live", "full-replay"])
def test_intake_requires_a_materialized_public_check_without_a_receipt(tmp_path, replaying):
    from kernel_tool_tape import configure_replay

    repo = tmp_path / "repo"
    repo.mkdir()
    owner = SimpleNamespace(root=repo, f2p_ids=("@check",))
    runtime = SimpleNamespace(owner=owner, _check_output_receipts={})
    configure_replay(tmp_path, active=replaying)
    try:
        assert not visible_refresh.intake_check_required(runtime)
        owner.f2p_ids = ("test_app.py::test_value",)
        (repo / "test_app.py").write_text("def test_value(): pass\n", encoding="utf-8")
        assert visible_refresh.intake_check_required(runtime)
        runtime._check_output_receipts["result"] = {
            "exit_code": 1, "selector_scope": owner.f2p_ids,
        }
        assert not visible_refresh.intake_check_required(runtime)
    finally:
        configure_replay(tmp_path, active=False)


def test_two_full_replays_match_the_recorded_discount_request(tmp_path, monkeypatch, capsys):
    from stateframe import cli
    from stateframe.scripted_endpoint import Script, serve

    repository = Path(__file__).resolve().parents[1]
    repo = tmp_path / "discount_bug"
    shutil.copytree(repository / "examples/discount_bug", repo)
    _volatile_pytest_summary(repo)
    run = tmp_path / "run"
    monkeypatch.setenv("STATEFRAME_CHECKPOINT", "off")
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())

    def request_bytes(attempt):
        return [path.read_bytes() for path in sorted((attempt / "wire").glob("*.request.json"))]

    server = serve(Script(json.loads(
        (repository / "examples/discount_bug.script.json").read_text(encoding="utf-8"))))
    try:
        assert cli.main([
            "run", "--repo", str(repo), "--task", "Fix the pricing code so the tests pass.",
            "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
            "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", "2", "--quiet",
        ]) == 1
        capsys.readouterr()
        original = request_bytes(run)
        assert len(original) == 2
        assert b"[Public check output]" in original[0]
        assert b"pytest volatile marker" in original[0]

        replayed = []
        for _ in range(2):
            # Mark the partial attempt as interrupted so resume performs a full replay
            # at the same request limit rather than restarting live.
            result_path = run / "engine-result.json"
            result = json.loads(result_path.read_text(encoding="utf-8"))
            result["result"] = {"result": "CANCELLED"}
            result_path.write_text(json.dumps(result), encoding="utf-8")

            status = cli.main(["resume", str(run), "--quiet"])
            output = capsys.readouterr()
            assert status == 1, output.out + output.err
            assert not (run / "resume-divergence.json").exists(), output.out + output.err
            replayed.append(request_bytes(run))

        assert replayed == [original, original]

        second_repo = tmp_path / "discount_bug_second"
        shutil.copytree(repository / "examples/discount_bug", second_repo)
        _volatile_pytest_summary(second_repo)
        second_run = tmp_path / "second-run"
        second_server = serve(Script(json.loads(
            (repository / "examples/discount_bug.script.json").read_text(encoding="utf-8"))))
        try:
            assert cli.main([
                "run", "--repo", str(second_repo),
                "--task", "Fix the pricing code so the tests pass.",
                "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{second_server.server_port}/v1",
                "--model", "scripted", "--run-dir", str(second_run),
                "--test-python", sys.executable, "--max-turns", "2", "--quiet",
            ]) == 1
            capsys.readouterr()
            assert request_bytes(second_run)[0] == original[0]
        finally:
            second_server.shutdown()
            second_server.server_close()
    finally:
        server.shutdown()
        server.server_close()


def test_full_replay_reruns_intake_fixture_that_generates_workspace_file(
        tmp_path, monkeypatch, capsys):
    from stateframe import cli
    from stateframe.scripted_endpoint import Script, serve

    repository = Path(__file__).resolve().parents[1]
    repo = tmp_path / "discount_bug"
    shutil.copytree(repository / "examples/discount_bug", repo)
    _workspace_file_fixture(repo)
    run = tmp_path / "run"
    monkeypatch.setenv("STATEFRAME_CHECKPOINT", "off")
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())

    def request_bytes():
        return [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]

    server = serve(Script(json.loads(
        (repository / "examples/discount_bug.script.json").read_text(encoding="utf-8"))))
    try:
        assert cli.main([
            "run", "--repo", str(repo), "--task", "Fix the pricing code so the tests pass.",
            "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
            "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", "2", "--quiet",
        ]) == 1
        capsys.readouterr()
        generated = run / "workspace" / "fixture-generated.txt"
        assert generated.read_text(encoding="utf-8") == "created by pytest fixture\n"
        original = request_bytes()

        result_path = run / "engine-result.json"
        result = json.loads(result_path.read_text(encoding="utf-8"))
        result["result"] = {"result": "CANCELLED"}
        result_path.write_text(json.dumps(result), encoding="utf-8")
        # Exercise the failed archive-lookup arm: replay must still execute the
        # check so its fixture recreates the workspace artifact.
        (run / "checks/0001.json.z").unlink()

        status = cli.main(["resume", str(run), "--quiet"])
        output = capsys.readouterr()
        assert generated.is_file(), (
            "full replay skipped the default HERO intake check that creates this workspace file\n"
            + output.out + output.err)
        assert generated.read_text(encoding="utf-8") == "created by pytest fixture\n"
        assert status == 1, output.out + output.err
        assert not (run / "resume-divergence.json").exists(), output.out + output.err
        assert request_bytes() == original, "rerunning intake changed the rebuilt request bytes"

        events = measurement_events(run)
        lookup_failures = [event for event in events
                           if event.get("kind") == "check_replay_archive_lookup_failed"]
        assert lookup_failures, "failed intake archive lookup was not journaled before rerunning"
        assert all(event.get("event_schema") == "stateframe-check-replay-archive-lookup-failed/1"
                   and event.get("rerun") is True for event in lookup_failures)
    finally:
        server.shutdown()
        server.server_close()


def _plant_intake_archive(archive, fixture):
    import zlib

    from _journal import write_journal_bytes

    checks = archive / "checks"
    checks.mkdir(parents=True)
    for artifact in fixture["checks"]:
        (checks / f'{artifact["check"]:04d}.json.z').write_bytes(
            zlib.compress(json.dumps(artifact).encode()))
    journal = archive / "worker/measurement-runs/intake/events.jsonl"
    journal.parent.mkdir(parents=True)
    write_journal_bytes(journal, b"".join(json.dumps(row).encode() + b"\n"
                                          for row in fixture["events"]))
    return checks


def _intake_fixture(name):
    path = Path(__file__).parent / "fixtures" / "hero_fail_open" / name / "intake.json"
    return json.loads(path.read_bytes())


@pytest.mark.parametrize("name", [
    "fx-sd1-8162-quota-sd-liveness90",
    "fx-sd1-8163-migrate-sd-liveness90",
])
def test_recorded_intake_follows_its_execution_past_setup_artifact(tmp_path, name):
    fixture = _intake_fixture(name)
    _plant_intake_archive(tmp_path, fixture)
    event = next(row for row in fixture["events"] if row["kind"] == "test_subprocess_completed")
    rows = visible_refresh._recorded_intake_check_rows(tmp_path, event["selectors"])

    assert len(rows) == 1, "the recorded intake execution was lost"
    assert rows[0]["artifact"] == fixture["checks"][1]
    assert rows[0]["receipt"]["execution_id"] in event["canonical_check_execution_ids"]


def test_replayed_intake_keeps_later_check_recorder_on_the_right_artifact(tmp_path, monkeypatch):
    import subprocess
    from dataclasses import dataclass

    import kernel_execution_policy as policy
    from kernel_check_receipts import retrieve_check_output
    from kernel_check_truth_adapter import record_native_observation
    from kernel_tool_tape import configure_replay
    from stateframe import _child
    from test_read_receipts import Journal

    @dataclass
    class CheckResult:
        completed: subprocess.CompletedProcess

    fixture = _intake_fixture("fx-sd1-8162-quota-sd-liveness90")
    intake = dict(fixture["checks"][1], check=1)
    later = dict(intake, check=2, argv=["pytest", "test_later.py"], stdout="1 failed in 1.23s\n")
    archive = tmp_path / "attempts/1"
    previous = _plant_intake_archive(archive, {**fixture, "checks": [intake, later]})

    def run_check(command, root, **kwargs):
        assert command == later["argv"], "the intake check was executed again"
        return CheckResult(subprocess.CompletedProcess(command, 1, "1 failed in 9.87s\n", ""))

    monkeypatch.setattr(policy, "run_sandboxed", run_check)
    monkeypatch.setattr(_child, "HOST_STATE", {})
    _child.install_check_recorder(tmp_path, SimpleNamespace(active=True), previous)
    runtime = SimpleNamespace(test_observation=lambda *args, **kwargs: None,
                              journal=Journal(tmp_path / "audit/events.jsonl"))
    selectors = tuple(fixture["events"][0]["selector_scope"])
    configure_replay(tmp_path, active=True)
    try:
        assert visible_refresh.replay_intake_check_results(runtime, selectors)
        result = policy.run_sandboxed(later["argv"], tmp_path)
        assert result.completed.stdout == later["stdout"]
        receipt = record_native_observation(
            runtime, execution_id="later-check", selector="test_later.py",
            status="FAIL", exit_code=result.completed.returncode,
            stdout=result.completed.stdout, stderr=result.completed.stderr)
        page = retrieve_check_output(runtime, receipt["full_output_handle"], stream="stdout")
        assert page["status"] == "OK"
        assert page["content"] == "1 failed in <duration>\n"
        assert (tmp_path / "checks/0001.json.z").is_file()
        assert (tmp_path / "checks/0002.json.z").is_file()
    finally:
        configure_replay(tmp_path, active=False)
