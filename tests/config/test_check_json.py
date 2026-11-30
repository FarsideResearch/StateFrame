"""Configuration validation is a stable CLI and desktop integration contract."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from stateframe import cli
from stateframe.config import catalog, resolver


@pytest.mark.parametrize(("rule", "body", "key", "line", "suggestion"), [
    ("unknown_key", "[limits]\nmax_turnz = 4\n", "limits.max_turnz", 2, "max_turns"),
    ("wrong_section", "[context]\nmax_turns = 4\n", "context.max_turns", 2, "limits.max_turns"),
    ("duplicate_key", "[limits]\nmax_turns = 4\nmax_turns = 5\n", "limits.max_turns", 3, None),
    ("wrong_type", '[limits]\nmax_turns = "four"\n', "limits.max_turns", 2, None),
    ("out_of_range", "[limits]\nmax_turns = 501\n", "limits.max_turns", 2, None),
    ("bad_choice", '[tools]\nshell = "unsafe"\n', "tools.shell", 2, None),
    ("malformed_toml", "[limits]\nmax_turns = @\n", "limits.max_turns", 2, None),
    ("internal_key", "", None, 1, None),
    ("not_project_safe", '[model]\nendpoint = "http://localhost:8080/v1"\n', "model.endpoint", 2, None),
    ("world_readable", "", None, 1, None),
    ("cli_only_value", "[tools]\nweb = true\n", "tools.web", 2, None),
    ("legacy_name", "[parallel]\nparallel_max_concurrency = 2\n", "parallel.parallel_max_concurrency", 2,
     "parallel.parallel_max_concurrent_subframes"),
])
def test_check_json_rule(tmp_path, monkeypatch, capsys, rule, body, key, line, suggestion):
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / "operator.toml"
    if rule == "not_project_safe":
        path = tmp_path / "stateframe.toml"
    elif rule == "world_readable":
        path = tmp_path / ".config/stateframe/config.toml"
        path.parent.mkdir(parents=True)
    elif rule == "internal_key":
        entry = next(entry for entry in catalog.load() if entry.class_ == "internal")
        key, body = entry.key, f"{entry.key} = true\n"
    path.write_text(body)
    path.chmod(0o644 if rule == "world_readable" else 0o600)

    assert cli.main(["config", "check", str(path)]) == 2
    human = capsys.readouterr()
    assert not human.out
    assert cli.main(["config", "check", str(path), "--json"]) == 2
    result = capsys.readouterr()
    assert not result.err
    report = json.loads(result.out)
    assert report == {
        "file": str(path), "valid": False,
        "problems": [{"key": key, "line": line, "rule": rule,
                      "message": human.err.removeprefix("stateframe: config check: ").rstrip("\n"),
                      "suggestion": suggestion}],
    }


@pytest.mark.parametrize("setting", [
    '[model]\nendpoint = "https://user:test-placeholder@provider.example.invalid/v1"',
    '[model]\nmodel = "open-model api_key=test-placeholder"',
    '[model]\nmodel = {x = "test-placeholder", x = 2}',
])
def test_both_check_outputs_redact_source_values(tmp_path, capsys, setting):
    path = tmp_path / "operator.toml"
    path.write_text(setting + "\n")
    for flags in ([], ["--json"]):
        assert cli.main(["config", "check", str(path), *flags]) == 2
        output = capsys.readouterr()
        assert "test-placeholder" not in output.err + output.out
        if flags:
            assert json.loads(output.out)["valid"] is False


def test_profile_routes_cannot_put_credentials_in_a_run_record(tmp_path, capsys):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({
        "schema": "stateframe-product-profile/1", "switches": {},
        "routes": {"roles": {"read": {"endpoint": "https://account:test-placeholder@server.invalid/v1"}}},
    }))
    config = tmp_path / "operator.toml"
    config.write_text(f"[model]\nswitch_profile = {json.dumps(str(profile))}\n")
    assert cli.main(["config", "check", str(config), "--json"]) == 2
    output = capsys.readouterr()
    assert "test-placeholder" not in output.err + output.out
    problem, = json.loads(output.out)["problems"]
    assert (problem["key"], problem["line"], problem["rule"]) == ("model.switch_profile", 2, "wrong_type")


def test_coupled_context_settings_report_the_budget_line(tmp_path, capsys):
    file = tmp_path / "operator.toml"
    file.write_text("[context]\ncontext_tokens = 40000\nprompt_budget_tokens = 35000\n")
    assert cli.main(["config", "check", str(file), "--json"]) == 2
    problem, = json.loads(capsys.readouterr().out)["problems"]
    assert (problem["key"], problem["line"], problem["rule"]) == ("context.prompt_budget_tokens", 3, "out_of_range")


def test_check_json_returns_an_object_for_an_unresolvable_home(monkeypatch, capsys):
    monkeypatch.setenv("HOME", "")
    assert cli.main(["config", "check", "~/config.toml", "--json"]) == 2
    captured = capsys.readouterr()
    assert not captured.err
    report = json.loads(captured.out)
    assert report["file"] == "~/config.toml" and report["valid"] is False
    problem, = report["problems"]
    assert problem["rule"] == "malformed_toml" and problem["line"] is None


@pytest.mark.parametrize(("key", "value", "flag"), [
    ("web", "true", "--web"),
    ("shell", '"unrestricted"', "--shell"),
    ("shell_network", '"full"', "--shell-network"),
    ("shell_ask", "false", "--shell-ask"),
])
def test_run_warns_once_and_keeps_cli_grants_closed(tmp_path, capsys, key, value, flag):
    home = tmp_path / "home"
    user = home / ".config/stateframe/config.toml"
    user.parent.mkdir(parents=True)
    explicit = tmp_path / "operator.toml"
    for path in (user, explicit):
        path.write_text(f"[tools]\n{key} = {value}\n")
        path.chmod(0o600)

    result = resolver.resolve_for_run({}, {}, tmp_path, home, explicit, library=False)
    assert result.sources[key] == "default"
    warning = capsys.readouterr().err.splitlines()
    assert len(warning) == 1
    assert key in warning[0] and flag in warning[0]


def test_desktop_writer_output(tmp_path):
    source = Path(__file__).resolve().parents[2] / "src"
    fixture = Path(__file__).with_name("fixtures") / "writer_sample.toml"
    file = tmp_path / "writer.toml"
    shutil.copyfile(fixture, file)
    file.chmod(0o600)
    env = {"PATH": os.defpath, "PYTHONPATH": str(source)}

    def invoke(*args):
        return subprocess.run([sys.executable, "-m", "stateframe", "config", *args],
                              capture_output=True, check=True, cwd=tmp_path, env=env, text=True, timeout=30)

    assert invoke("check", str(file)).stdout == f"{file}: valid configuration\n"
    report = invoke("check", "--json", str(file))
    assert not report.stderr
    assert json.loads(report.stdout) == {"file": str(file), "valid": True, "problems": []}
    rows = json.loads(invoke("show", "--config", str(file), "--json").stdout)["settings"]
    found = {row["key"]: (row["value"], row["source"]) for row in rows}
    assert {key: found[key] for key in ("model", "context_tokens", "allow_remote_endpoint", "prompt_cache")} == {
        "model": ("contract-model", "config"), "context_tokens": (4096, "config"),
        "allow_remote_endpoint": (False, "config"), "prompt_cache": ("on", "config"),
    }
