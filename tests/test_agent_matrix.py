"""Composed capabilities execute; unsupported lean runs refuse before requests."""
import json
import subprocess

import pytest
from acceptance._support import (
    FIXTURES,
    GENERATED_CONTENTS,
    GENERATED_FILE,
    GENERATION_CHECK,
    add_generation_check,
    copy_repo,
    read_measurement_events,
    run_case,
)

from stateframe.profiles import load

pytestmark = pytest.mark.host_sandbox


@pytest.mark.parametrize(("loop", "name", "generator_output"), [
    pytest.param(loop, name, GENERATED_CONTENTS, id=f"{name}-{loop}")
    for name in ("job_wait", "job_output", "job_stop", "git", "web_fetch", "sample_tool", "generate_tool")
    for loop in ("composed", "lean")
] + [
    pytest.param("composed", "generate_tool", 'GENERATED = "wrong"\n', id="generate_tool-invalid-output"),
    pytest.param("composed", "generate_tool", None, id="generate_tool-no-output"),
])
def test_capability_matrix(tmp_path, loop, name, generator_output):
    repo = copy_repo(tmp_path)
    profile = tmp_path / "profile.json"
    switches = load("r2hc3")
    switches["STATEFRAME_LEAN"] = "on" if loop == "lean" else "off"
    profile.write_text(json.dumps({"schema": "stateframe-product-profile/1", "switches": switches}))
    flags = ["--profile", str(profile), "--no-run-env"]
    setup = []
    checks = []
    valid_generation = generator_output == GENERATED_CONTENTS
    if name.startswith("job_"):
        setup = [{"tool": "shell", "arguments": {"command": "printf ready; sleep 30", "background": True}}]
        arguments = {"job": "j1"}
        if name == "job_wait":
            arguments.update(until="output", text="ready", timeout_seconds=5)
        expected = "job j1"
    elif name == "git":
        for argv in (("init", "-q"), ("config", "user.name", "Fixture"),
                     ("config", "user.email", "fixture@example.invalid"), ("add", "app.py"),
                     ("commit", "-qm", "matrix history")):
            subprocess.run(["git", *argv], cwd=repo, check=True, capture_output=True)
        arguments, expected = {"action": "log", "max_count": 1}, "matrix history"
    elif name == "web_fetch":
        flags += ["--web"]
        arguments, expected = {"url": "http://127.0.0.1/"}, "REFUSED WEB_REFUSED_ADDRESS:"
    else:
        flags += ["--tools", str(FIXTURES / "tools.json")]
        arguments = {"value": "accepted"} if name == "sample_tool" else {}
        expected = "accepted"
    if name == "generate_tool":
        # The default suite must exercise this task. A preflight whose tests
        # are already green can correctly enter the read-only repair menu.
        add_generation_check(repo)
        if not valid_generation:
            # The same success message can accompany either bad bytes or no effect.
            generator = 'print("GENERATED_OK")\n'
            if generator_output is not None:
                generator += ("from pathlib import Path\n\n"
                              f"Path({GENERATED_FILE!r}).write_text({generator_output!r})\n")
            (repo / "scripts/generate.py").write_text(generator)
            flags += ["--max-turns", "7"]
        setup = [{"tool": "read", "arguments": {"path": "scripts/generate.py"}}]
        checks = [{"tool": "run_tests", "arguments": {"target": GENERATION_CHECK}}]
        expected = ("GENERATED_OK" if generator_output is None else
                    f"files changed by this command: created: {GENERATED_FILE}")
    script = tmp_path / "matrix.json"
    script.write_text(json.dumps({"model": "scripted", "tokenize": {"mode": "ok"}, "steps": [
        *setup, {"tool": name, "arguments": arguments},
        {"tool": "shell", "arguments": {"command": "printf matrix-next-frame"}},
        *checks,
        {"tool": "done", "arguments": {"summary": "Inspected the tool result."}}]}))
    task = ("Run the file generator and verify its output." if name == "generate_tool" else
            "Inspect the requested tool result without changing any files.")
    case = run_case(tmp_path, str(script), repo=repo, flags=tuple(flags), task=task)
    if loop == "lean":
        assert case.process.returncode != 0
        assert "REFUSED LEAN_UNSUPPORTED:" in case.process.stderr
        assert not case.requests
        assert not (case.run_dir / "tool-tape.jsonl").exists()
        assert not (case.run_dir / "worker").exists()
        return
    assert case.summary is not None and case.summary["succeeded"] is valid_generation, (
        case.summary, case.process.stdout, case.process.stderr)
    assert len(case.requests) > len(setup), case.summary
    case.assert_offered(name, request=len(setup))
    case.assert_reply(expected)
    case.assert_reply("matrix-next-frame")
    receipts = [record.get("receipt", record.get("data", {}).get("receipt", {}))
                for record in read_measurement_events(case.run_dir)
                if record.get("kind") == "action_receipt"]
    assert any(receipt.get("kind") in {name, "shell_effect"} for receipt in receipts), (
        f"missing typed receipt for {name}")
    tape = [json.loads(line) for line in (case.run_dir / "tool-tape.jsonl").read_text().splitlines()]
    assert any(row.get("tool") == name for row in tape)
    if name == "generate_tool":
        call, = [row for row in tape if row.get("kind") == "intent" and row.get("tool") == name]
        completion, = [row for row in tape if row.get("kind") == "complete"
                       and row["call_id"] == call["call_id"]]
        assert completion["exit_code"] == 0 and expected in completion["observation"]
        verdict = "GREEN" if valid_generation else "RED"
        assert any(receipt.get("kind") == "test" and receipt.get("intent") == GENERATION_CHECK
                   and receipt.get("result_class") == verdict for receipt in receipts)
        output = case.run_dir / "workspace" / GENERATED_FILE
        if generator_output is None:
            assert any(receipt.get("kind") == name and receipt.get("result_class") == "NO_OP"
                       for receipt in receipts)
            assert not output.exists() and not case.diff
            case.assert_reply("PUBLIC_CHANGE_OUTSTANDING")
            assert case.summary["engine_result"] != "SUBMITTED"
            return
        assert any(receipt.get("kind") == "shell_effect" and receipt.get("intent") == name
                   and receipt.get("result_class") == "APPLIED"
                   and {"path": GENERATED_FILE, "change": "created"} in receipt.get("effects", [])
                   for receipt in receipts)
        assert output.read_text() == generator_output
        assert GENERATED_FILE in case.diff
        if valid_generation:
            assert case.summary["engine_result"] == "SUBMITTED"
        else:
            assert case.summary["check_outcome"] == "fail"
            assert case.summary["engine_terminal"]["done_facts"]["accepted"] is False
            assert "FAIL: test_generated_output" in (case.run_dir / "tests-after.txt").read_text()
