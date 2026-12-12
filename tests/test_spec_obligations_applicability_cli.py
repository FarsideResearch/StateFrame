"""Native applicability controls for the default spec checks."""
from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from _journal import measurement_events
from _timeouts import scaled
from engine_run import run_monitored

from stateframe.scripted_endpoint import Script, serve

# Each scripted run spends 10-30 s of host CPU per request on a loaded suite host, so the
# run deadline is a hang bound, not a speed claim; 180 s expired on healthy runs.
RUN_DEADLINE_SECONDS = 600
ROOT = Path(__file__).resolve().parents[1]
DISCOUNT_TASK = "Fix apply_discount in shop/pricing.py to return the discounted price."
INSPECTION_TASK = (
    "Inspect the current execution environment. Report the Python version, "
    "disk filesystem, and kernel version. Do not change any files."
)
REQUIREMENTS = (
    "Return retry delays as whole milliseconds.",
    "Reject negative delays with ValueError.",
)
RETRY_TASK = " ".join(REQUIREMENTS)
OLD_RETURN = "    return seconds"
NEW_RETURN = (
    "    if seconds < 0:\n"
    "        raise ValueError('negative delay')\n"
    "    return int(seconds * 1000)"
)


@pytest.mark.parametrize(("brief", "expected"), [
    (DISCOUNT_TASK, False),
    (DISCOUNT_TASK + " Run tests/test_pricing.py to verify it.", False),
    (INSPECTION_TASK, False),
    ("Do not edit any files. Preserve existing identifiers. Reject duplicate identifiers.", False),
    ("Reject negative delays. Reject negative delays.", False),
    ("Fix the invalid delay.\n\nExamples:\n```text\nRetain unrelated state.\nReject nodes.\n```", False),
    (RETRY_TASK, True),
    ("Handle whitespace in names. Preserve punctuation in stored names.", True),
    ("1. Preserve existing identifiers.\n2. Reject duplicate identifiers.", True),
])
def test_spec_applicability_uses_distinct_public_requirements(brief, expected):
    from kernel_spec_obligations import applicable

    options = {"product_paths": ("shop/pricing.py",), "check_paths": ("tests/test_pricing.py",)}
    assert applicable(brief, runner_kind="pytest", **options) is expected
    assert not applicable(brief, runner_kind="generic", **options)
    assert not applicable(brief, runner_kind="pytest", product_paths=("shop/pricing.py",),
                          check_paths=())


def test_restore_preserves_an_admitted_ledger_without_a_new_sidecall(tmp_path):
    from kernel_obligation_ledger import Ledger

    from stateframe.engine.probes import react_repair

    original = Ledger(obligations=[
        {"id": f"O{number}", "clause": "intro", "obligation": requirement,
         "check": f"Run test_O{number}.", "files": [], "depends_on": []}
        for number, requirement in enumerate(REQUIREMENTS, 1)
    ], spec_text=RETRY_TASK)
    runtime = SimpleNamespace(spec_obligations=original.to_state())

    def unexpected_sidecall(*_args, **_kwargs):
        pytest.fail("restoring a verified ledger must not re-extract its requirements")

    restored = react_repair._initialize_spec_obligations(
        {"_bridge_ordinary_brief": RETRY_TASK}, tmp_path, runtime,
        unexpected_sidecall,
    )

    assert runtime.spec_obligations is restored
    assert restored.to_state() == original.to_state()


def _run(tmp_path: Path, repo: Path, task: str, script: Script, *flags: str,
         expected_success: bool = True, max_turns: int = 12):
    home = tmp_path / "home"
    home.mkdir()
    run_dir = tmp_path / "run"
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("STATEFRAME_", "LLAMA_CPP_TOKENIZE_"))}
    environment.update(
        HOME=str(home), STATEFRAME_HOME=str(home / "stateframe"),
        PYTHONPATH=os.pathsep.join((str(ROOT / "src"), str(ROOT / "src/stateframe/engine"))),
    )
    server = serve(script)
    try:
        result = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", task, "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
             "--model", "scripted", "--test-python", sys.executable, "--run-dir", str(run_dir),
             # No run wall deadline: under host load it fires before a healthy run ends.
             # run_monitored below is the liveness check (no-progress watchdog).
             "--max-turns", str(max_turns), "--no-run-environment",
             "--quiet", "--json", *flags],
            env=environment, run_dir=run_dir, expected_seconds=scaled(RUN_DEADLINE_SECONDS),
        )
        assert (result.returncode == 0) is expected_success, result.stdout + result.stderr
    finally:
        server.shutdown()
        server.server_close()
    summary = json.loads((run_dir / "summary.json").read_bytes())
    assert summary["succeeded"] is expected_success, summary
    if expected_success:
        script.assert_consumed()
        assert summary["check_outcome"] == "pass", summary
    return run_dir, summary


def _eager_witness_profile(tmp_path: Path, **switches: str) -> Path:
    """Shipped profile on the eager blind-witness path (no decoupled or executed witnesses)."""
    profile = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_bytes())
    profile["switches"]["STATEFRAME_WITNESS_DECOUPLED"] = "off"
    profile["switches"]["STATEFRAME_WITNESS_EXECUTION"] = "off"
    profile["switches"]["STATEFRAME_DECOMP_ATOMS"] = "off"
    profile["switches"].update(switches)
    path = tmp_path / "eager-witness.json"
    path.write_text(json.dumps(profile))
    return path


def _sidecalls(script: Script) -> list[str]:
    return [
        body["tool_choice"]["function"]["name"] for body in script.requests
        if isinstance(body.get("tool_choice"), dict)
        and body["tool_choice"].get("type") == "function"
        and body["tool_choice"]["function"]["name"] in {"spec_obligations_answer", "decide2_answer"}
    ]


def _spec_tool_offered(script: Script) -> bool:
    """The model never sees a requirement-ledger tool; requirements feed host witnesses only."""
    return any(tool.get("function", {}).get("name") == "obligations"
               for body in script.requests for tool in body.get("tools", []))


@pytest.mark.host_sandbox
@pytest.mark.parametrize("task", ("discount", "inspection"))
def test_default_cli_preserves_the_original_everyday_script(tmp_path, task):
    repo = tmp_path / "repo"
    if task == "discount":
        shutil.copytree(ROOT / "examples/discount_bug", repo)
        fixture = ROOT / "examples/discount_bug.script.json"
        brief = DISCOUNT_TASK
        flags = ("--apply-changes", "--check", "tests/test_pricing.py")
    else:
        fixtures = ROOT / "tests/acceptance/fixtures"
        shutil.copytree(fixtures / "simple_repo", repo)
        fixture = fixtures / "scripts/inspection.script.json"
        brief = INSPECTION_TASK
        # Hosts without a bare `python` on PATH would record a red check, so name the interpreter.
        flags = ("--shell", "read-only", "--test-command",
                 f"{shlex.quote(sys.executable)} -m unittest discover -s tests -q")
    script = Script(json.loads(fixture.read_bytes()))

    _, summary = _run(tmp_path, repo, brief, script, *flags)

    assert _sidecalls(script) == []
    assert not _spec_tool_offered(script)
    assert len(script.requests) == len(script.steps) == 4
    if task == "discount":
        assert summary["applied_in_place"] == ["shop/pricing.py"]
        assert "price * (100 - percent)" in (repo / "shop/pricing.py").read_text()
    else:
        assert summary["files_changed"] == []


def _retry_project(repo: Path, *, pytest_checks: bool) -> None:
    repo.mkdir()
    (repo / "retry.py").write_text(f"def retry_delay(seconds):\n{OLD_RETURN}\n")
    if pytest_checks:
        (repo / "tests").mkdir()
        (repo / "tests/test_retry.py").write_text(
            "import pytest\nfrom retry import retry_delay\n\n"
            "def test_O1_delay():\n    assert retry_delay(1.5) == 1500\n\n"
            "def test_O2_negative():\n    with pytest.raises(ValueError):\n        retry_delay(-1)\n"
        )


def _retry_script(*, spec: bool, read_first: tuple[str, ...] = ()) -> Script:
    steps = []
    if spec:
        witness = (
            "import pytest\nfrom retry import retry_delay\n\n"
            "def test_O1_witness():\n    assert retry_delay(3.25) == 3250\n\n"
            "def test_O2_witness():\n    with pytest.raises(ValueError):\n        retry_delay(-0.25)\n"
        )
        steps.append({"tool": "spec_obligations_answer", "arguments": {"obligations": [
            {"id": f"O{number}", "clause": "intro", "obligation": requirement,
             "check": f"Run test_O{number} in tests/test_retry.py.", "files": ["retry.py"],
             "depends_on": [], "source": {"quote": requirement, "clause": "intro"}}
            for number, requirement in enumerate(REQUIREMENTS, 1)
        ]}})
        steps.append({"tool": "decide2_answer", "arguments": {"source": witness}})
    steps.extend({"tool": "read", "arguments": {"path": path}} for path in read_first)
    steps.extend((
        {"tool": "read", "arguments": {"path": "retry.py"}},
        {"tool": "str_replace", "arguments": {
            "path": "retry.py", "old_str": OLD_RETURN, "new_str": NEW_RETURN,
        }},
        {"tool": "run_tests", "arguments": {}},
        {"tool": "done", "arguments": {"summary": "Updated retry delay conversion and validation."}},
    ))
    return Script({"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"}})


@pytest.mark.host_sandbox
def test_history_trim_preserves_task_after_spec_system_message(tmp_path):
    repo = tmp_path / "project"
    _retry_project(repo, pytest_checks=True)
    profile_path = _eager_witness_profile(tmp_path, REACT_TRIM="6")
    script = _retry_script(spec=True, read_first=("retry.py", "tests/test_retry.py"))

    _, summary = _run(tmp_path, repo, RETRY_TASK, script, "--profile", str(profile_path),
                      "--apply-changes")

    assert summary["engine_result"] == "SUBMITTED"
    assert NEW_RETURN in (repo / "retry.py").read_text()
    primary = [request for request in script.requests if request.get("tool_choice") == "auto"]
    assert len(primary) >= 5
    for request in primary:
        first_user = next(row for row in request["messages"] if row["role"] == "user")
        assert first_user["content"].startswith(f"Task: {RETRY_TASK}")


@pytest.mark.host_sandbox
def test_witness_authoring_cannot_rebind_changed_product_source(tmp_path):
    repo = tmp_path / "repo"
    _retry_project(repo, pytest_checks=True)
    original = (repo / "retry.py").read_text()

    class SourceDriftScript(Script):
        def next_forced_call(self, offered: list[str], tool_name: str) -> dict:
            step = super().next_forced_call(offered, tool_name)
            if tool_name == "decide2_answer":
                (source,) = (tmp_path / "run/worker/continuation-workspaces").glob("*/repo/retry.py")
                assert source.read_text() == original
                source.write_text(original + "\n# External change during witness authoring.\n")
            return step

    script = SourceDriftScript({
        "model": "scripted", "steps": _retry_script(spec=True).steps, "tokenize": {"mode": "ok"},
    })
    run_dir, summary = _run(
        tmp_path, repo, RETRY_TASK, script, "--apply-changes",
        "--profile", str(_eager_witness_profile(tmp_path)), expected_success=False,
    )

    assert summary["engine_terminal"]["error_message"] == "workspace changed during witness authoring"
    assert _sidecalls(script) == ["spec_obligations_answer", "decide2_answer"]
    assert len(script.requests) == 2, "source drift must refuse the next solver dispatch"
    assert any(event.get("kind") == "blind_witness_authored" for event in measurement_events(run_dir))
    assert (repo / "retry.py").read_text() == original


@pytest.mark.host_sandbox
@pytest.mark.parametrize("done_is_submit", ["on", "off"], ids=["submit", "legacy"])
def test_rejected_done_after_witness_quarantine_dispatches_a_new_request(tmp_path, done_is_submit):
    repo = tmp_path / "repo"
    _retry_project(repo, pytest_checks=True)
    first_return = NEW_RETURN.replace("int(seconds * 1000)", "1500")
    steps = _retry_script(spec=True).steps
    steps[1]["arguments"]["source"] = (
        "import pytest\nfrom retry import retry_delay\n\n"
        "def test_O1_witness():\n    assert retry_delay(3.25) == 3250\n\n"
        "@pytest.fixture\ndef broken_fixture():\n    return len(1)\n\n"
        "def test_O2_witness(broken_fixture):\n"
        "    with pytest.raises(ValueError):\n        retry_delay(-0.25)\n"
    )
    steps[3]["arguments"]["new_str"] = first_return
    steps.extend((
        {"tool": "read", "arguments": {"path": "retry.py"}},
        {"tool": "str_replace", "arguments": {
            "path": "retry.py", "old_str": first_return, "new_str": NEW_RETURN,
        }},
        {"tool": "run_tests", "arguments": {}},
    ))
    submit = done_is_submit == "on"
    if submit:
        steps.append({"tool": "done", "arguments": {
            "summary": "Correct conversion for all nonnegative delays.",
        }})
    script = Script({"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"}})
    switches = {"STATEFRAME_DONE_IS_SUBMIT": "off"} if done_is_submit == "off" else {}
    flags = ["--apply-changes", "--profile", str(_eager_witness_profile(tmp_path, **switches))]

    # The legacy control ends after the recovery edit and recheck. It does not
    # need a second completion attempt to prove the first refusal can continue.
    run_dir, summary = _run(
        tmp_path, repo, RETRY_TASK, script, *flags,
        expected_success=submit, max_turns=12 if submit else 7,
    )
    script.assert_consumed()

    spec = json.loads((run_dir / "spec.json").read_text())
    assert spec["environment"]["STATEFRAME_DONE_IS_SUBMIT"] == done_is_submit
    assert summary["check_outcome"] == "pass"
    if submit:
        assert NEW_RETURN in (repo / "retry.py").read_text()
    else:
        assert summary["engine_result"] == "RESPONSE_BUDGET_EXHAUSTED"
        assert "+    return int(seconds * 1000)" in (run_dir / "final.diff").read_text()
    events = measurement_events(run_dir)
    (drop_index,) = [index for index, event in enumerate(events)
                     if event.get("kind") == "blind_witness_dropped" and event.get("id") == "O2"]
    assert events[drop_index]["reason"] == "setup"
    assert events[drop_index]["detail"] == "TypeError"
    assert events[drop_index]["archive_path"] == "tests/_witness/dropped_test_W_O2.py"
    authored = next(event for event in events[:drop_index]
                    if event.get("kind") == "blind_witness_authored" and event.get("id") == "O2")
    assert authored["sha256"] == events[drop_index]["sha256"]
    assert not any(event.get("kind") == "boundary_failure" for event in events)
    refusal = "DONE REFUSED" if submit else "normative clause coverage is incomplete"
    assert refusal in json.dumps(script.requests[6]["messages"])


@pytest.mark.host_sandbox
def test_author_wire_uses_property_labels(tmp_path):
    repo = tmp_path / "repo"
    _retry_project(repo, pytest_checks=True)
    (repo / "catalog.py").write_text(
        "class SchemaCatalog:\n"
        "    @property\n"
        "    def version(self) -> int:\n"
        "        return 9172  # private implementation sentinel\n"
        "    @property\n"
        "    def columns(self) -> tuple[str, ...]:\n"
        "        return ('internal_column',)\n"
        "    def set_version(self, version: int) -> None:\n"
        "        pass\n",
        encoding="utf-8",
    )
    script = _retry_script(spec=True)

    _run(tmp_path, repo, RETRY_TASK, script, "--apply-changes",
         "--profile", str(_eager_witness_profile(tmp_path)))

    (author_request,) = (
        request for request in script.requests
        if isinstance(request.get("tool_choice"), dict)
        and request["tool_choice"].get("function", {}).get("name") == "decide2_answer"
    )
    (prompt,) = (
        message["content"] for message in author_request["messages"]
        if message["role"] == "user"
        and "You are an independent acceptance-test author." in message["content"]
    )
    assert "property catalog.SchemaCatalog.version: int" in prompt
    assert "property catalog.SchemaCatalog.columns: tuple[str, ...]" in prompt
    assert "def catalog.SchemaCatalog.set_version(self, version: int) -> None" in prompt
    assert "def catalog.SchemaCatalog.version(" not in prompt
    assert "def catalog.SchemaCatalog.columns(" not in prompt
    assert "private implementation sentinel" not in prompt
    assert "internal_column" not in prompt


@pytest.mark.host_sandbox
@pytest.mark.parametrize("explicit_on", [False, True], ids=["default", "operator-on"])
def test_multiple_public_requirements_use_automatically_discovered_pytest(tmp_path, explicit_on):
    repo = tmp_path / "repo"
    _retry_project(repo, pytest_checks=True)
    script = _retry_script(spec=True)
    flags = ["--apply-changes", "--profile", str(_eager_witness_profile(tmp_path))]
    if explicit_on:
        config = tmp_path / "user.toml"
        config.write_text("[checks]\nspec_witnesses = true\n")
        config.chmod(0o600)
        flags.extend(("--config", str(config)))

    run_dir, summary = _run(tmp_path, repo, RETRY_TASK, script, *flags)

    assert _sidecalls(script) == ["spec_obligations_answer", "decide2_answer"]
    assert not _spec_tool_offered(script)
    assert "retry.py" in summary["applied_in_place"]
    assert summary["product_files_changed"] == ["retry.py"]
    assert NEW_RETURN in (repo / "retry.py").read_text()
    events = measurement_events(run_dir)
    assert any(event.get("kind") == "spec_obligations_extract" for event in events)
    authored = [event for event in events if event.get("kind") == "blind_witness_authored"]
    assert {event["id"]: event["path"] for event in authored} == {
        "O1": "tests/_witness/test_W_O1.py",
        "O2": "tests/_witness/test_W_O2.py",
    }
    assert all(len(event["sha256"]) == 64 for event in authored)


@pytest.mark.host_sandbox
def test_generic_python_command_keeps_ordinary_multi_requirement_work(tmp_path):
    repo = tmp_path / "repo"
    _retry_project(repo, pytest_checks=False)
    script = _retry_script(spec=False)
    check = (
        "from retry import retry_delay\n"
        "assert retry_delay(1.5) == 1500\n"
        "try:\n    retry_delay(-1)\n"
        "except ValueError:\n    pass\n"
        "else:\n    raise AssertionError('negative delay accepted')\n"
    )

    run_dir, summary = _run(tmp_path, repo, RETRY_TASK, script, "--apply-changes",
                            "--runner-kind", "generic", "--test-command",
                            shlex.join(("python", "-c", check)))

    assert _sidecalls(script) == []
    assert not _spec_tool_offered(script)
    assert summary["applied_in_place"] == ["retry.py"]
    assert NEW_RETURN in (repo / "retry.py").read_text()
    assert not (repo / "tests").exists()
    assert not any(event.get("kind") in {"spec_obligations_extract", "blind_witness_authored"}
                   for event in measurement_events(run_dir))
