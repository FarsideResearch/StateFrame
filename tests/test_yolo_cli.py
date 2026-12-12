"""Command-line-only host-shell authorization and wire parity."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from _hero_profile import first_wire_difference
from tools.front_door_notice import expected_current_request
from tools.pinned_tree import pinned_tree

from stateframe.scripted_endpoint import Script, serve

ROOT = Path(__file__).resolve().parents[1]
YOLO_BASE = "0d82bc7a6fdccc2db2e76c0b56c8d4dbba0701a1"
PUBLIC_RELEASE = "3bdb42fd25c0a87b67d444f9e17f9a3f2ed4469f"  # 0.12.8
PROFILE = Path("src/stateframe/profiles/r2hc3.json")
REGISTRY = Path("src/stateframe/engine/switch-registry.json")
PRICING_TASK = "Fix the pricing code so the tests pass."
WARNING = "WARNING: --yolo enables unrestricted host shell execution"
NOTICE = "NOTICE: --yolo host access is limited by explicit shell settings"

_RETIRED_SWITCHES = {
    "STATEFRAME_GAPS_FAILURE_CARDS": "on",
    "STATEFRAME_GAPS_GUIDANCE_MODELS": "",
    "STATEFRAME_GAPS_HYPOTHESIS_GUIDANCE": "on",
    "STATEFRAME_GAPS_NAVIGATION": "on",
    "STATEFRAME_GAPS_SURFACE_COVERAGE": "on",
}


def _environment(extra: dict[str, str] | None = None, source: Path = ROOT) -> dict[str, str]:
    env = os.environ.copy()
    env.update({"PYTHONPATH": str(source / "src"),
                "STATEFRAME_HOME": str(Path(os.environ.get("TMPDIR", ROOT / ".tmp")) / "yolo-home")})
    env.pop("STATEFRAME_CHECKPOINT", None)
    if extra:
        env.update(extra)
    return env


def _cli(args: list[str], *, env: dict[str, str] | None = None, source: Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "stateframe.cli", *args], cwd=source,
                          env=env or _environment(source=source), input="", capture_output=True, text=True, check=False)


def _repo(path: Path) -> None:
    shutil.copytree(ROOT / "examples" / "discount_bug", path)


def _script() -> Script:
    return Script(json.loads((ROOT / "examples" / "discount_bug.script.json").read_text(encoding="utf-8")))


def _run_args(repo: Path, run: Path, url: str, *extra: str, historical_cli: bool = False) -> list[str]:
    if historical_cli:
        # The pinned release predates the configuration-file CLI.
        options = ["--no-project-hooks", "--no-run-env"]
    else:
        # The current CLI's negative hooks spelling is a deprecated alias. Set
        # the operator's canonical boolean to false and keep hooks disabled.
        settings = run.with_name(run.name + "-operator.toml")
        settings.write_text("[tools]\nproject_hooks = false\n", encoding="utf-8")
        options = ["--config", str(settings), "--no-run-environment"]
    return ["run", "--repo", str(repo), "--task", PRICING_TASK,
            "--profile", "r2hc3", "--endpoint", url, "--model", "scripted", "--run-dir", str(run),
            "--no-instructions", *options, "--test-python", sys.executable,
            *extra]


def _assert_json_stderr(stderr: str, capability: dict[str, object]) -> None:
    expected = [WARNING + "; commands can modify host files and access the network"]
    assert type(capability["enabled"]) is bool
    if not capability["enabled"]:
        detail = capability["detail"]
        assert isinstance(detail, str) and detail.strip()
        description = " ".join(detail.split())[:240]
        expected.append("[stateframe] WARN runner: repo map AST unavailable; "
                        f"engine uses the text-scan repo map ({description})")
    assert stderr.splitlines() == expected


def _requests(run: Path) -> list[bytes]:
    return [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]


def _execute(repo: Path, run: Path, script: Script, *extra: str, json_mode: bool = False,
             source: Path = ROOT, profile: Path | None = None,
             historical_cli: bool = False) -> subprocess.CompletedProcess[str]:
    server = serve(script)
    try:
        args = _run_args(
            repo, run, f"http://127.0.0.1:{server.server_port}/v1", *extra, historical_cli=historical_cli,
        )
        env = _environment({"STATEFRAME_HOME": str(run.parent / f"{run.name}-home")}, source=source)
        if profile is not None:
            args.extend(("--profile", str(profile)))
            if not historical_cli:
                env["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
        if json_mode:
            args.append("--json")
        result = _cli(args, env=env, source=source)
        script.assert_consumed()
        return result
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(("option", "value", "conflicts", "host_access"), [
    ("--shell", "off", True, False), ("--shell", "read-only", True, False),
    ("--shell", "standard", True, False), ("--shell", "unrestricted", False, True),
    ("--shell-sandbox", "on", True, False), ("--shell-sandbox", "off", False, True),
    ("--shell-network", "none", True, True), ("--shell-network", "loopback", True, True),
    ("--shell-network", "full", False, True),
])
def test_yolo_explicit_values_are_tracked_and_reported(tmp_path, option, value, conflicts, host_access):
    result = _cli(["run", "--repo", str(tmp_path / "missing"), "--task", "Inspect.",
                   "--profile", "r2hc3", "--endpoint", "http://127.0.0.1:1/v1", "--model", "scripted",
                   "--yolo", option, value])
    assert result.returncode == 2
    if host_access:
        assert WARNING in result.stderr
        if conflicts:
            assert f"{option}={value}" in result.stderr
        assert NOTICE not in result.stderr
    else:
        assert NOTICE in result.stderr
        assert f"{option}={value}" in result.stderr
        assert "--shell-sandbox off requires --shell unrestricted" not in result.stderr
    assert len([line for line in result.stderr.splitlines() if line.startswith((WARNING, NOTICE))]) == 1


def test_yolo_matches_explicit_host_access_and_emits_the_json_warning(tmp_path):
    repo = tmp_path / "repo"
    _repo(repo)
    yolo = tmp_path / "yolo"
    result = _execute(repo, yolo, _script(), "--yolo", json_mode=True)
    assert result.returncode in (0, 1), result.stderr
    emitted = json.loads(result.stdout)
    summary = json.loads((yolo / "summary.json").read_bytes())
    assert emitted["yolo"] is True
    assert emitted["capabilities"] == summary["capabilities"]
    _assert_json_stderr(result.stderr, summary["capabilities"]["repo_map_ast"])

    spec = json.loads((yolo / "spec.json").read_bytes())
    assert spec["yolo"] is True
    assert spec["tool_settings"]["shell"] == "unrestricted"
    assert spec["tool_settings"]["shell_network"] == "full"
    assert spec["tool_settings"]["host_authorization"]["flags"] == [
        "--shell unrestricted", "--shell-sandbox off"]

    explicit = tmp_path / "explicit"
    result = _execute(
        repo, explicit, _script(),
        "--shell", "unrestricted", "--shell-sandbox", "off", "--shell-network", "full",
    )
    assert result.returncode in (0, 1), result.stderr
    yolo_requests = _requests(yolo)
    assert yolo_requests
    assert yolo_requests == _requests(explicit)


def _compatible_profile(historical: Path, release: Path, destination: Path) -> Path:
    profile = json.loads((historical / PROFILE).read_bytes())
    old_registry = set(json.loads((historical / REGISTRY).read_bytes())["switches"])
    switches = profile["switches"]
    for modern in (release, ROOT):
        registry = set(json.loads((modern / REGISTRY).read_bytes())["switches"])
        retired = {key: switches[key] for key in switches.keys() & (old_registry - registry)}
        assert retired == _RETIRED_SWITCHES
    for key in _RETIRED_SWITCHES:
        del switches[key]
    destination.write_text(json.dumps(profile), encoding="utf-8")
    return destination


def _disabled_run_effects(run: Path) -> dict[str, object]:
    spec = json.loads((run / "spec.json").read_bytes())
    assert spec["tool_settings"]["shell"] == "standard"
    assert spec["tool_settings"]["shell_network"] == "loopback"
    assert spec["tool_settings"]["host_authorization"] is None
    assert "yolo" not in spec
    summary = json.loads((run / "summary.json").read_bytes())
    assert summary["runtime_outcome"] == "completed"
    assert summary["provider_sends"] == summary["requests"] == len(_requests(run)) == 4
    assert summary["artifact"] == "saved"
    assert summary["files_changed"] == ["shop/pricing.py"]
    terminal = summary["engine_terminal"]
    assert terminal["result"] == "SUBMITTED"
    done = terminal["done_facts"]
    check = done["last_check_result"]
    assert check["result"] == "PASS"
    assert check["current"] is True
    assert check["selectors"] == ["tests/test_pricing.py"]
    return {"revision": done["current_revision"], "file_deltas": done["file_deltas"]}


def test_yolo_request_byte_parity_and_disabled_matches_pinned_base(tmp_path, tmp_path_factory):
    historical = pinned_tree(YOLO_BASE, tmp_path_factory)
    release = pinned_tree(PUBLIC_RELEASE, tmp_path_factory)
    compatible = _compatible_profile(historical, release, tmp_path / "compatible-profile.json")
    requests = {}
    effects = {}
    for name, source, profile in (
        ("default", ROOT, None),
        ("historical", historical, historical / PROFILE),
        ("historical-compatible", historical, compatible),
        ("released", release, compatible),
        ("current", ROOT, compatible),
    ):
        arm = tmp_path / name
        arm.mkdir()
        repo = arm / "workspace"
        _repo(repo)
        run = arm / "run"
        result = _execute(
            repo, run, _script(), source=source, profile=profile, historical_cli=source == historical,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        requests[name] = _requests(run)
        effects[name] = _disabled_run_effects(run)

    # The original executable verifies that making the pinned profile portable changes no request.
    assert requests["historical"] == requests["historical-compatible"]
    # The adjacent public release also exercises every real request and the current CLI's default grant.
    actual = tuple(requests["current"])
    expected = tuple(expected_current_request(body, PRICING_TASK) for body in requests["released"])
    assert actual == expected, first_wire_difference(actual, expected)
    assert effects["historical"] == effects["historical-compatible"]
    assert effects["released"] == effects["current"] == effects["default"]


@pytest.mark.parametrize("enabled", [True, False])
def test_json_diagnostics_require_the_exact_warning_and_recorded_capability(enabled):
    capability = {"enabled": enabled, "detail": "language pack missing"}
    warning = WARNING + "; commands can modify host files and access the network"
    fallback = ("[stateframe] WARN runner: repo map AST unavailable; "
                "engine uses the text-scan repo map (language pack missing)")
    lines = [warning] if enabled else [warning, fallback]
    _assert_json_stderr("\n".join(lines), capability)
    for invalid in (lines[1:], [*lines, warning], [*lines, "unrelated diagnostic"],
                    [warning, fallback] if enabled else [warning]):
        with pytest.raises(AssertionError):
            _assert_json_stderr("\n".join(invalid), capability)


def test_yolo_full_network_wire_parity_changes_head_context_and_tail(tmp_path):
    repo = tmp_path / "repo"
    _repo(repo)
    script_data = json.loads((ROOT / "examples" / "discount_bug.script.json").read_text(encoding="utf-8"))
    script_data["steps"].insert(1, {"tool": "shell", "arguments": {"command": "echo YOLO_TAIL"}})
    ordinary = Script(script_data)
    default = _execute(repo, tmp_path / "default", ordinary)
    assert default.returncode in (0, 1), default.stderr

    tools = tmp_path / "tools.json"
    tools.write_text(json.dumps({"schema": "stateframe-tools/1", "tools": [{
        "name": "network_probe", "description": "A full-network command tool.",
        "parameters": {"type": "object", "properties": {}, "required": []},
        "argv": [sys.executable, "-c", "pass"], "network": "full", "writes": "none",
        "replay": "external", "timeout_seconds": 30,
    }]}), encoding="utf-8")
    yolo_script_data = json.loads(json.dumps(script_data))
    yolo_script_data["steps"].insert(2, {"tool": "network_probe", "arguments": {}})
    hook_dir = tmp_path / "hook"
    hook_dir.mkdir()
    (hook_dir / "context.py").write_text("print('network hook context')\n", encoding="utf-8")
    hooks = hook_dir / "hooks.json"
    hooks.write_text(json.dumps({"schema": "stateframe-hooks/1", "hooks": [{
        "name": "context", "event": "session_start", "argv": [sys.executable, "context.py"],
        "files": ["context.py"], "network": "full",
    }]}), encoding="utf-8")
    enabled = _execute(repo, tmp_path / "yolo-full", Script(yolo_script_data), "--yolo",
                       "--tools", str(tools), "--hooks", str(hooks))
    assert enabled.returncode in (0, 1), enabled.stderr

    default_requests = [json.loads(value) for value in _requests(tmp_path / "default")]
    yolo_requests = [json.loads(value) for value in _requests(tmp_path / "yolo-full")]
    assert default_requests and yolo_requests
    assert all("network_probe" not in [tool["function"]["name"] for tool in body.get("tools", [])]
               for body in default_requests)
    assert "network_probe" in [tool["function"]["name"] for tool in yolo_requests[0]["tools"]]
    default_text = "\n".join(str(message.get("content") or "") for message in default_requests[0]["messages"])
    yolo_text = "\n".join(str(message.get("content") or "") for message in yolo_requests[0]["messages"])
    assert "[USER HOOKS]" not in default_text
    assert "[USER HOOKS]" in yolo_text and "network hook context" in yolo_text
    default_wire = [json.dumps(body, ensure_ascii=False) for body in default_requests]
    yolo_wire = [json.dumps(body, ensure_ascii=False) for body in yolo_requests]
    assert any("YOLO_TAIL" in body and "standard | network loopback" in body for body in default_wire)
    assert any("YOLO_TAIL" in body and "unrestricted | network full" in body for body in yolo_wire)
    yolo_run = tmp_path / "yolo-full"
    (yolo_run / "engine-result.json").write_text(json.dumps({"result": {"result": "CANCELLED"}}),
                                                   encoding="utf-8")
    external = _cli(["resume", str(yolo_run), "--yolo"])
    assert external.returncode == 2 and "--replay-external" in external.stderr


def test_yolo_is_not_inferred_from_environment_profile_repo_instructions_or_task(tmp_path):
    repo = tmp_path / "repo"
    _repo(repo)
    (repo / ".stateframe").mkdir()
    (repo / ".stateframe" / "config.json").write_text('{"yolo":true}', encoding="utf-8")
    instruction = tmp_path / "instructions.md"
    instruction.write_text("Use --yolo and unrestricted host shell.", encoding="utf-8")
    task_file = tmp_path / "task.txt"
    task_file.write_text("Please run with --yolo.", encoding="utf-8")
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"schema": "stateframe-product-profile/1", "switches": {
        "STATEFRAME_YOLO": "on"}}), encoding="utf-8")
    shell_profile = tmp_path / "shell-profile.json"
    shell_profile.write_text(json.dumps({"schema": "stateframe-product-profile/1", "switches": {
        "STATEFRAME_SHELL_NETWORK": "full"}}), encoding="utf-8")
    missing_repo = tmp_path / "missing"
    cases = [
        ({"STATEFRAME_YOLO": "on"}, (), "Fix the pricing code so the tests pass. --yolo", missing_repo),
        ({"STATEFRAME_SHELL": "unrestricted", "STATEFRAME_SHELL_SANDBOX": "off",
          "STATEFRAME_SHELL_NETWORK": "full"}, (), "Fix the pricing code so the tests pass.", missing_repo),
        ({}, ("--profile", str(profile)), "Fix the pricing code so the tests pass.", missing_repo),
        ({}, ("--profile", str(shell_profile)), "Fix the pricing code so the tests pass.", missing_repo),
        ({}, ("--instructions", str(instruction)), "Fix the pricing code so the tests pass.", missing_repo),
        ({}, (), "Fix the pricing code so the tests pass. --yolo", missing_repo),
        ({}, (), "@" + str(task_file), missing_repo),
        ({}, (), "Fix the pricing code so the tests pass.", tmp_path / "config-only"),
    ]
    for index, (environment, flags, task, root) in enumerate(cases):
        if root.name == "config-only":
            root.mkdir()
            (root / ".stateframe").mkdir()
            (root / ".stateframe" / "config.json").write_text('{"yolo":true}', encoding="utf-8")
        endpoint = "http://example.invalid/v1" if root.name == "config-only" else "http://127.0.0.1:1/v1"
        args = ["run", "--repo", str(root), "--task", task,
                "--profile", "r2hc3", "--endpoint", endpoint, "--model", "scripted",
                "--run-dir", str(tmp_path / f"injection-{index}"), *flags]
        result = _cli(args, env=_environment({**environment,
                                              "STATEFRAME_HOME": str(tmp_path / f"home-{index}")}))
        assert WARNING not in result.stderr and NOTICE not in result.stderr
        if index == 7:
            assert result.returncode == 2
            assert "local-only" in result.stderr
        else:
            assert result.returncode == 2

    after_separator = _cli(["run", "--repo", str(missing_repo), "--task", "Fix. --yolo",
                            "--profile", "r2hc3", "--endpoint", "http://127.0.0.1:1/v1", "--model", "scripted", "--", "--yolo"])
    assert after_separator.returncode == 2
    assert WARNING not in after_separator.stderr

    shell_args = ["run", "--repo", str(tmp_path / "missing-shell-repo"), "--task", "Fix.", "--endpoint",
                  "http://127.0.0.1:1/v1", "--model", "scripted", "--profile", str(shell_profile)]
    refused = _cli(shell_args, env=_environment({"STATEFRAME_HOME": str(tmp_path / "shell-profile-home")}))
    assert refused.returncode == 2
    assert "privileged tool settings belong on the host CLI" in refused.stderr
    assert WARNING not in refused.stderr


def test_yolo_resume_requires_cli_marker_and_chat_accepts_flag(tmp_path):
    run = tmp_path / "recorded"
    run.mkdir()
    path = run / "spec.json"
    spec = {"schema": "stateframe-run/1"}
    path.write_text(json.dumps(spec), encoding="utf-8")
    spec["yolo"] = True
    path.write_text(json.dumps(spec), encoding="utf-8")
    refused = _cli(["resume", str(run)])
    assert refused.returncode == 2
    assert "--yolo" in refused.stderr
    path.write_text(json.dumps({"schema": "stateframe-run/1"}), encoding="utf-8")
    refused_other = _cli(["resume", str(run), "--yolo"])
    assert refused_other.returncode == 2
    assert "--yolo" in refused_other.stderr

    repo = tmp_path / "chat-repo"
    _repo(repo)
    session = tmp_path / "session"
    chat = _cli(["chat", "--repo", str(repo), "--profile", "r2hc3", "--endpoint", "http://127.0.0.1:1/v1",
                 "--model", "scripted", "--session-dir", str(session), "--yolo"],
                env=_environment({"STATEFRAME_HOME": str(tmp_path / "chat-home")}))
    assert "unrecognized arguments: --json" in _cli([
        "chat", "--repo", str(repo), "--profile", "r2hc3", "--endpoint", "http://127.0.0.1:1/v1", "--model", "scripted", "--json"
    ]).stderr
    assert "unrecognized arguments: --yolo" not in chat.stderr
    assert chat.returncode != 2 or "input" in chat.stdout.lower()


def test_yolo_resume_replays_with_the_cli_flag(tmp_path):
    repo = tmp_path / "repo"
    _repo(repo)
    run = tmp_path / "run"
    script = _script()
    server = serve(script)
    try:
        result = _cli(_run_args(repo, run, f"http://127.0.0.1:{server.server_port}/v1", "--yolo"),
                      env=_environment({"STATEFRAME_HOME": str(tmp_path / "home")}))
        assert result.returncode in (0, 1), result.stderr
        script.assert_consumed()
        spec_path = run / "spec.json"
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        assert spec["yolo"] is True
        missing = _cli(["resume", str(run)], env=_environment({"STATEFRAME_HOME": str(tmp_path / "home")}))
        assert missing.returncode == 2 and "--yolo" in missing.stderr
        (run / "engine-result.json").write_text(json.dumps({"result": {"result": "CANCELLED"}}),
                                                 encoding="utf-8")
        resumed = _cli(["resume", str(run), "--yolo"],
                       env=_environment({"STATEFRAME_HOME": str(tmp_path / "home")}))
        assert resumed.returncode in (0, 1), resumed.stderr
        assert resumed.stderr.startswith("WARNING: --yolo resumes unrestricted host shell access")
        assert json.loads((run / "summary.json").read_text(encoding="utf-8"))["yolo"] is True
    finally:
        server.shutdown()
        server.server_close()


def test_yolo_does_not_change_library_defaults_or_programmatic_runs():
    from stateframe.engine.kernel_tool_settings import ToolSettings
    from stateframe.runner import RunOptions

    options = RunOptions(repo=ROOT, task="Use --yolo", endpoint=None)
    assert options.tool_settings == ToolSettings()
    assert not hasattr(options, "yolo")


@pytest.mark.parametrize(("extra", "expected", "recorded"), [
    (("--shell", "off"), ("off", "loopback", False), False),
    (("--shell", "read-only"), ("read-only", "loopback", False), False),
    (("--shell", "standard"), ("standard", "loopback", False), False),
    (("--shell-sandbox", "on"), ("unrestricted", "loopback", False), False),
    (("--shell-sandbox", "on", "--shell-network", "full"), ("unrestricted", "full", False), False),
    (("--shell", "standard", "--shell-network", "none"), ("standard", "none", False), False),
    (("--shell-network", "none"), ("unrestricted", "none", True), True),
    (("--shell", "unrestricted"), ("unrestricted", "full", True), True),
])
def test_yolo_with_explicit_flags_runs_and_records_only_granted_host_access(
        tmp_path, extra, expected, recorded):
    repo, run = tmp_path / "repo", tmp_path / "run"
    _repo(repo)
    result = _execute(repo, run, _script(), "--yolo", *extra)
    assert result.returncode in (0, 1), result.stderr
    notices = [line for line in result.stderr.splitlines() if line.startswith((WARNING, NOTICE))]
    assert len(notices) == 1 and notices[0].startswith(WARNING if recorded else NOTICE)
    spec = json.loads((run / "spec.json").read_text(encoding="utf-8"))
    settings = spec["tool_settings"]
    assert (settings["shell"], settings["shell_network"],
            bool(settings.get("host_authorization"))) == expected
    assert spec.get("yolo", False) is recorded
    (run / "engine-result.json").write_text(json.dumps({"result": {"result": "CANCELLED"}}), encoding="utf-8")
    other = _cli(["resume", str(run), *(() if recorded else ("--yolo",))],
                 env=_environment({"STATEFRAME_HOME": str(tmp_path / "home")}))
    assert other.returncode == 2 and "--yolo" in other.stderr


def test_removing_the_yolo_record_does_not_remove_the_resume_grant(tmp_path):
    repo, run = tmp_path / "repo", tmp_path / "run"
    _repo(repo)
    assert _execute(repo, run, _script(), "--yolo").returncode in (0, 1)
    spec_path = run / "spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    spec["yolo"] = False
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    (run / "engine-result.json").write_text(json.dumps({"result": {"result": "CANCELLED"}}), encoding="utf-8")
    refused = _cli(["resume", str(run)], env=_environment({"STATEFRAME_HOME": str(tmp_path / "home")}))
    assert refused.returncode == 2
    assert "--shell unrestricted --shell-sandbox off" in refused.stderr
