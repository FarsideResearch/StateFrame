"""Configuration commands and reproducible public references."""
from __future__ import annotations

import json
import sys
import tomllib
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from stateframe import cli
from stateframe.config import cli as config_cli

ROOT = Path(__file__).resolve().parents[2]


def _entry(key, section, **fields):
    attributes = {
        "key": key, "section": section, "class_": "user", "status": "on",
        "env": f"STATEFRAME_{key.upper()}", "cli": None, "type": "integer",
        "default": 0, "choices": (), "needs": (), "project_safe": True,
        "meaning": f"Controls {key.replace('_', ' ')}.",
        "help": "Change this to suit the task.", "reason": "", "cost_note": "",
    }
    attributes.update(fields)
    return SimpleNamespace(**attributes)


@pytest.fixture
def entries(monkeypatch):
    entries = [
        _entry("private_setting", 1, class_="internal"),
        _entry("z_common", 1, default=1),
        _entry("a_detail", 1, class_="advanced"),
        _entry("extra_limit", 2, class_="advanced", needs=("limit_switch",)),
        _entry("a_common", 1, default=2),
        _entry("limit_switch", 2, type="boolean", default=False, status="opt-in"),
        _entry("max_turns", 2, choices=(0, 5, 10), cli="--max-turns"),
        _entry("trial", 14, class_="experimental", type="boolean", default=False),
    ]
    catalog = ModuleType("stateframe.config.catalog")
    catalog.load = lambda: entries
    catalog.key_aliases = lambda: {}
    monkeypatch.setitem(sys.modules, catalog.__name__, catalog)
    return entries


@pytest.fixture
def resolver(monkeypatch):
    calls = []
    module = ModuleType("stateframe.config.resolver")

    class ConfigError(Exception):
        pass

    def resolve(cli, env, cwd, home, config_path, library=False):
        calls.append((cli, dict(env), cwd, home, config_path, library))
        if config_path and config_path.name == "bad.toml":
            raise ConfigError(f"{config_path}:2: unknown setting max_trns. Did you mean max_turns?")
        return SimpleNamespace(
            values={"private_setting": 0, "z_common": 1, "a_common": 3, "max_turns": 5},
            sources={"private_setting": "default", "z_common": "default",
                     "a_common": "env", "max_turns": "project"},
        )

    module.ConfigError = ConfigError
    module.resolve = resolve
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return calls


def test_init_creates_inactive_ordered_example_without_clobbering(monkeypatch, tmp_path, entries, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / ".config/stateframe/config.toml"
    assert cli.main(["config", "init"]) == 0
    template = path.read_text(encoding="utf-8")
    assert template == config_cli.render_template(entries)
    assert tomllib.loads(template) == {}
    assert all(line.startswith("#") for line in template.splitlines())
    assert [line.split("]")[0] for line in template.splitlines() if line.startswith("# [")] == [
        "# [" + name for name, _, _ in config_cli.SECTIONS
    ]
    assert template.index("# a_common =") < template.index("# z_common =") < template.index("# a_detail =")
    assert template.index("# limit_switch =") < template.index("# extra_limit =") < template.index("# max_turns =")
    assert "Choices: 0, 5, 10" in template
    assert "Default: false" in template
    assert "When to change: Change this to suit the task." in template
    assert "Experimental." in template and "Compare task results" in template
    assert "private_setting" not in template

    original = b"# user file\n"
    path.write_bytes(original)
    assert cli.main(["config", "init"]) == 2
    assert path.read_bytes() == original
    assert "exists" in capsys.readouterr().err


def test_init_routes_option_creates_the_per_step_example(monkeypatch, tmp_path):
    from stateframe import routes

    monkeypatch.setenv("HOME", str(tmp_path))
    assert cli.main(["config", "init", "--routes"]) == 0
    assert (tmp_path / ".stateframe/routes.toml").read_text() == routes.example()


def test_show_and_diff_follow_resolved_values_sources_and_section_order(
    monkeypatch, tmp_path, entries, resolver, capsys,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("STATEFRAME_A_COMMON", "3")
    assert cli.main(["config", "show", "--config", "custom.toml"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "[model]", "a_common = 3  (env)", "z_common = 1  (default)",
        "[limits]", "max_turns = 5  (project)",
    ]
    cli_flags, env, cwd, home, path, library = resolver[-1]
    assert (cli_flags, cwd, home, path, library) == ({}, tmp_path, tmp_path / "home", Path("custom.toml"), False)
    assert env["STATEFRAME_A_COMMON"] == "3"

    assert cli.main(["config", "diff"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "[model]", "a_common = 3  (env)", "[limits]", "max_turns = 5  (project)",
    ]


def test_config_explain_can_run_without_the_resolver(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "stateframe.config.resolver", None)

    assert cli.main(["config", "explain", "max_turns"]) == 0
    assert capsys.readouterr().out.splitlines()[0] == "max_turns (Run limits and stopping)"


@pytest.mark.parametrize("command", ["show", "diff"])
def test_config_reports_the_resolved_reasoning_budget_as_an_engine_switch(
    monkeypatch, tmp_path, capsys, command,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    env = "REACT_DESIGN_REASONING_BUDGET_TOKENS"
    key = "design_reasoning_budget_tokens"
    monkeypatch.setenv(env, "1536")
    path = tmp_path / "settings.toml"
    path.write_text(f"[model]\n{key} = 512\n", encoding="utf-8")

    assert cli.main(["config", command, "--config", str(path), "--json"]) == 0
    output = json.loads(capsys.readouterr().out)
    setting = next(row for row in output["settings"] if row["key"] == key)
    switch = next(row for row in output["switches"] if row["env"] == env)
    assert (setting["value"], setting["source"]) == (1536, "env")
    assert (switch["value"], switch["source"]) == (1536, "env")


@pytest.mark.parametrize(("legacy_value", "positive_value", "enabled", "source", "warns"), [
    ("true", None, "false", "env", True),
    ("false", None, "true", "env", True),
    (" true ", None, "true", "env", True),
    (" ", None, "true", "default", False),
    ("true", "", "false", "env", True),
])
def test_config_show_warns_that_the_telemetry_alias_inverts_the_value(
    monkeypatch, tmp_path, capsys, legacy_value, positive_value, enabled, source, warns,
):
    from stateframe.config import names

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OTEL_SDK_DISABLED", legacy_value)
    if positive_value is None:
        monkeypatch.delenv("STATEFRAME_TELEMETRY_EXPORT_ENABLED", raising=False)
    else:
        monkeypatch.setenv("STATEFRAME_TELEMETRY_EXPORT_ENABLED", positive_value)
    monkeypatch.setattr(names, "_warned", set())

    assert cli.main(["config", "show"]) == 0
    captured = capsys.readouterr()
    assert f"telemetry_export_enabled = {enabled}  ({source})" in captured.out
    warning = (
        "OTEL_SDK_DISABLED is deprecated. "
        "Use STATEFRAME_TELEMETRY_EXPORT_ENABLED=false to disable trace export "
        "or STATEFRAME_TELEMETRY_EXPORT_ENABLED=true to enable it.\n"
    )
    assert captured.err == (warning if warns else "")


def test_explain_uses_catalog_and_suggests_nearby_key(entries, capsys):
    assert cli.main(["config", "explain", "max_turns"]) == 0
    text = capsys.readouterr().out
    for expected in ("max_turns (Run limits and stopping)", "Controls max turns.", "Choices: 0, 5, 10",
                     "Default: 0", "When to change:", "STATEFRAME_MAX_TURNS", "--max-turns"):
        assert expected in text
    assert cli.main(["config", "explain", "max_trns"]) == 2
    assert "Did you mean max_turns?" in capsys.readouterr().err


@pytest.mark.parametrize(("legacy_key", "canonical_key"), [
    ("parallel_max_concurrency", "parallel_max_concurrent_subframes"),
    ("telemetry_disabled", "telemetry_export_enabled"),
])
def test_explain_accepts_legacy_public_key_aliases(legacy_key, canonical_key, capsys):
    pytest.importorskip("stateframe.config.catalog")

    assert cli.main(["config", "explain", legacy_key]) == 0
    assert capsys.readouterr().out.splitlines()[0].startswith(f"{canonical_key} (")


def test_check_validates_chosen_file_without_environment_overrides(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("STATEFRAME_MAX_TURNS", "bad")
    (tmp_path / "stateframe.toml").write_text("[limits]\nmax_turns = 501\n")
    (tmp_path / "local.toml").write_text("[limits]\nmax_turns = 5\n")
    (tmp_path / "bad.toml").write_text("[limits]\nmax_trns = 5\n")
    (tmp_path / "subproject").mkdir()
    (tmp_path / "subproject/stateframe.toml").touch()
    assert cli.main(["config", "check", "local.toml"]) == 0
    assert "valid configuration" in capsys.readouterr().out

    assert cli.main(["config", "check", "subproject/stateframe.toml"]) == 0
    assert cli.main(["config", "check", "bad.toml"]) == 2
    assert "bad.toml:2: limits.max_trns: unknown setting (did you mean max_turns?)" in capsys.readouterr().err


def test_update_refreshes_reference_and_preserves_bytes(monkeypatch, tmp_path, entries):
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / "custom.toml"
    assert cli.main(["config", "init", "--path", str(path)]) == 0
    content = path.read_bytes().replace(b"\n", b"\r\n")
    leading_comment = b"# Run settings from the team\r\n"
    table = b"[limits] # chosen section  \r\n"
    assignment = b"max_turns = 5  # keep this spacing \t\r\n"
    final_comment = "# Note café".encode()
    content = content.replace(b"# [limits] # Reference example\r\n",
                              b"# [limits] # Reference example\r\n" + table)
    content = content.replace(b"# max_turns = 0 # Reference example\r\n", assignment)
    content = leading_comment + content + final_comment
    path.write_bytes(content)
    path.chmod(0o640)
    next(item for item in entries if item.key == "max_turns").meaning = "Updated description."

    assert cli.main(["config", "update", "--path", str(path)]) == 0
    refreshed = path.read_bytes()
    assert b"# | Updated description.\r\n" in refreshed
    assert b"# | Controls max turns." not in refreshed
    assert refreshed.endswith(leading_comment + table + assignment + final_comment)
    assert tomllib.loads(refreshed.decode()) == {"limits": {"max_turns": 5}}
    assert path.stat().st_mode & 0o777 == 0o640

    unchanged = path.stat()
    assert cli.main(["config", "update", "--path", str(path)]) == 0
    assert path.read_bytes() == refreshed
    assert path.stat().st_ino == unchanged.st_ino


def test_update_refreshes_legacy_reference_with_multiline_setting(tmp_path):
    from stateframe.config import catalog

    entries = catalog.load()
    legacy_entries = [replace(entry, key="parallel_max_concurrency")
                      if entry.key == "parallel_max_concurrent_subframes" else entry
                      for entry in entries]
    legacy_reference = config_cli.render_template(legacy_entries).encode()
    shell_deny = b'shell_deny = [\n  "curl",  # Keep this comment\n]\n'
    parallel_limit = b"parallel_max_concurrency = 2\n"
    original = legacy_reference.replace(
        b"# [tools] # Reference example\n", b"[tools]\n",
    ).replace(b"# shell_deny = [] # Reference example\n", shell_deny).replace(
        b"# [parallel] # Reference example\n", b"[parallel]\n",
    ).replace(b"# parallel_max_concurrency = 4 # Reference example\n", parallel_limit)
    path = tmp_path / "config.toml"
    path.write_bytes(original)

    assert cli.main(["config", "check", str(path)]) == 2
    assert cli.main(["config", "show", "--config", str(path)]) == 0
    assert cli.main(["config", "update", "--path", str(path)]) == 0

    refreshed = path.read_bytes()
    assert refreshed.count(b"# >>> StateFrame configuration reference\n") == 1
    assert refreshed == config_cli.render_template(entries).encode() + (
        b"[tools]\n" + shell_deny + b"[parallel]\n" + parallel_limit
    )
    assert cli.main(["config", "update", "--path", str(path)]) == 0
    assert path.read_bytes() == refreshed


def test_update_keeps_existing_bytes_in_multiline_values_and_plain_files(tmp_path, entries):
    path = tmp_path / "stateframe.toml"
    source = b'notes = """A string.\r\n# | Keep me\r\n"""\r\n# Last line'
    path.write_bytes(source)
    assert cli.main(["config", "update", "--path", str(path)]) == 0
    assert path.read_bytes().endswith(source)
    assert tomllib.loads(path.read_text())["notes"] == "A string.\n# | Keep me\n"

    original = path.read_bytes()
    link = tmp_path / "link.toml"
    link.symlink_to(path)
    assert cli.main(["config", "update", "--path", str(link)]) == 2
    assert path.read_bytes() == original
    assert link.is_symlink()


def test_update_preserves_reference_like_text_inside_user_values(tmp_path, entries):
    path = tmp_path / "stateframe.toml"
    assert cli.main(["config", "init", "--path", str(path)]) == 0
    original = path.read_bytes().replace(
        b"# [limits] # Reference example\n", b'notes = """\n# | Keep me\n"""\n',
    )
    path.write_bytes(original)
    next(item for item in entries if item.key == "max_turns").meaning = "Updated description."
    assert cli.main(["config", "update", "--path", str(path)]) == 0
    refreshed = path.read_bytes()
    assert refreshed.endswith(original)
    assert tomllib.loads(refreshed.decode()) == {"notes": "# | Keep me\n"}
    assert cli.main(["config", "update", "--path", str(path)]) == 0
    assert path.read_bytes() == refreshed


def test_checked_in_guide_and_example_match_catalog():
    catalog = pytest.importorskip("stateframe.config.catalog")
    entries = catalog.load()
    assert (ROOT / "docs/guide/configuration.md").read_bytes() == config_cli.render_guide(entries).encode()
    example = (ROOT / "examples/stateframe.toml").read_bytes()
    assert example == config_cli.render_template(entries).encode()
    assert tomllib.loads(example.decode()) == {}


def test_commands_resolve_the_shipped_profile(monkeypatch, tmp_path, capsys):
    catalog = pytest.importorskip("stateframe.config.catalog")
    pytest.importorskip("stateframe.config.names")
    pytest.importorskip("stateframe.config.resolver")
    for entry in catalog.load():
        for name in (entry.env, *entry.old_env):
            if name:
                monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    setting = catalog.by_env("STATEFRAME_CONTEXT_TOKENS")
    assert setting is not None
    key = setting.key
    path = tmp_path / "settings.toml"
    path.write_text(f"[context]\n{key} = 40000\n")
    assert cli.main(["config", "check", str(path)]) == 0
    assert cli.main(["config", "show", "--config", str(path)]) == 0
    assert f"{key} = 40000  (config)" in capsys.readouterr().out
    assert cli.main(["config", "diff", "--config", str(path)]) == 0
    assert f"{key} = 40000  (config)" in capsys.readouterr().out


@pytest.mark.parametrize("key,value", [
    ("route_read_context_tokens", "-1"),
    ("route_read_temperature", "2.1"),
    ("route_read_timeout_seconds", "0"),
])
def test_config_check_rejects_invalid_route_values_at_the_file_line(tmp_path, capsys, key, value):
    path = tmp_path / "settings.toml"
    path.write_text(f"[model]\n{key} = {value}\n")

    assert cli.main(["config", "check", str(path)]) == 2
    assert f"{path}:2: {key}:" in capsys.readouterr().err


def test_show_and_diff_report_the_runner_derived_prompt_budget(monkeypatch, tmp_path, capsys):
    from stateframe import runner

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "safe_home", lambda: tmp_path)
    for name in ("STATEFRAME_CONTEXT_TOKENS", "STATEFRAME_PROMPT_BUDGET", "STATEFRAME_PROMPT_BUDGET_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "settings.toml"
    path.write_text("[context]\ncontext_tokens = 40000\n")
    from stateframe import profiles

    profile = profiles.load(profiles.LOCAL)
    budget = runner.resolve_context({**profile, "STATEFRAME_CONTEXT_TOKENS": "40000"}, environment={})[1]
    assert budget == 20352
    for command in ("show", "diff"):
        assert cli.main(["config", command, "--config", str(path)]) == 0
        assert f"prompt_budget_tokens = {budget}  (derived from context_tokens)" in capsys.readouterr().out


@pytest.mark.parametrize(("source", "ambient", "flags", "expected"), [
    ("user", None, [], True),
    ("user", "", [], True),
    ("user", "false", [], False),
    ("user", "false", ["--include-cost", "true"], True),
    ("explicit", None, [], True),
    ("project", None, [], None),
])
def test_telemetry_export_uses_operator_configuration(
    monkeypatch, tmp_path, source, ambient, flags, expected,
):
    from dataclasses import replace

    from stateframe.otel import authority, cli as telemetry_cli, companion
    from stateframe.otel.config import resolve

    user = tmp_path / ".config/stateframe/config.toml"
    user.parent.mkdir(parents=True)
    path = {"user": user, "explicit": tmp_path / "operator.toml",
            "project": tmp_path / "stateframe.toml"}[source]
    path.write_text("[observability]\ntelemetry_include_cost = true\n")
    path.chmod(0o600)
    if source == "explicit":
        flags = ["--stateframe-config", str(path), *flags]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    monkeypatch.delenv("OTEL_STATEFRAME_INCLUDE_COST", raising=False)
    if ambient is not None:
        monkeypatch.setenv("OTEL_STATEFRAME_INCLUDE_COST", ambient)
    run = tmp_path / "run"
    run.mkdir(mode=0o700)
    monkeypatch.setattr(telemetry_cli, "_explain_source_mode", lambda root, *, operation: False)
    monkeypatch.setattr(companion, "protect_process", lambda: None)
    monkeypatch.setattr(companion, "policy_view", lambda root: SimpleNamespace(seed="test", grants=()))
    monkeypatch.setattr(companion, "_source_busy", lambda root: False)
    monkeypatch.setattr(companion, "admit", lambda root, view: SimpleNamespace(complete=True))
    monkeypatch.setattr(authority, "config_path_allowed", lambda path, root, grants: True)
    monkeypatch.setattr(authority, "_read_record", lambda path: {"runtime_outcome": "completed"})
    seen = []

    def resolve_and_stop(settings, env, credentials, **kwargs):
        effective = resolve(settings, env, credentials, **kwargs)
        seen.append(effective.levels.include_cost)
        # Stop before creating export state or opening a network connection.
        return replace(effective, traces=None)

    monkeypatch.setattr(companion, "resolve", resolve_and_stop)
    assert telemetry_cli.main(["export", str(run), *flags]) == 2
    assert seen == ([] if expected is None else [expected])


def test_chat_can_start_from_user_config(monkeypatch, tmp_path):
    from stateframe import chat

    for name in ("STATEFRAME_ENDPOINT", "STATEFRAME_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cli, "safe_home", lambda: tmp_path)
    user = tmp_path / ".config/stateframe/config.toml"
    user.parent.mkdir(parents=True)
    user.write_text('endpoint = "http://127.0.0.1:9090/v1"\nmodel = "test"\n')
    user.chmod(0o600)
    seen = []
    monkeypatch.setattr(chat, "repl", lambda session, **kwargs: seen.append(session.base.endpoint) or 0)
    assert cli.main(["chat", "--repo", str(tmp_path)]) == 0
    assert [(endpoint.base_url, endpoint.model) for endpoint in seen] == [
        ("http://127.0.0.1:9090/v1", "test"),
    ]


@pytest.mark.parametrize(("value", "expected"), [("--keep-checkpoints", True), ("false", False), ("true", True)])
def test_keep_checkpoints_uses_boolean_for_cleanup(monkeypatch, tmp_path, value, expected):
    from stateframe import profiles, runner

    monkeypatch.setattr(profiles, "load", lambda name: {})
    path = tmp_path / "settings.toml"
    path.write_text("" if value.startswith("--") else f"keep_checkpoints = {value}\n")
    seen = []
    monkeypatch.setattr(runner, "_start_run", lambda options, printer:
                        seen.append(options.keep_checkpoints) or {"exit_code": 0})
    args = ["run", "--repo", str(tmp_path), "--task", "check", "--config", str(path),
            "--profile", "r2hc3", "--endpoint", "http://localhost/v1", "--model", "test", "--json"]
    assert cli.main(args + ([value] if value.startswith("--") else [])) == 0
    assert seen[0] is expected


def test_update_keeps_reference_style_user_comments(tmp_path, entries):
    path = tmp_path / "settings.toml"
    assert cli.main(["config", "init", "--path", str(path)]) == 0
    note = b"# | My own note with trailing space  \t\n"
    original = path.read_bytes().replace(b"# [limits] # Reference example\n",
                                        b"# [limits] # Reference example\n" + note)
    path.write_bytes(original)
    next(item for item in entries if item.key == "max_turns").meaning = "Updated description."
    assert cli.main(["config", "update", "--path", str(path)]) == 0
    updated = path.read_bytes()
    assert updated.count(note) == 1
    assert b"# | Updated description.\n" in updated


def test_canonical_check_command_spelling_is_accepted():
    args = cli.build_parser(defer_run_model=True).parse_args(
        ["run", "--repo", ".", "--task", "check", "--check-command", "make check"]
    )
    assert args.check_cmd == "make check"


def test_cli_aliases_conflict_at_the_same_precedence(monkeypatch, tmp_path, capsys):
    from stateframe import runner
    from stateframe.config import names

    monkeypatch.setattr(names, "_warned", set())
    monkeypatch.setattr(cli, "safe_home", lambda: tmp_path)
    seen = []
    monkeypatch.setattr(runner, "_start_run", lambda options, printer:
                        seen.append(options.check_cmd) or {"exit_code": 0})
    args = ["run", "--repo", str(tmp_path), "--task", "check",
            "--profile", "r2hc3", "--endpoint", "http://localhost/v1", "--model", "test", "--json"]
    assert cli.main([*args, "--check-cmd", "make", "--check-command", "ninja"]) == 2
    failure = capsys.readouterr()
    assert "--check-command and --check-cmd" in failure.err
    assert not seen
    assert cli.main([*args, "--check-cmd=make", "--check-command=make"]) == 0
    assert cli.main([*args, "--check-cmd=make"]) == 0
    assert seen == ["make", "make"]
    assert capsys.readouterr().err.count("--check-cmd is deprecated. Use --check-command.") == 1


def test_file_supplies_cli_only_timeout_and_credential_reference(monkeypatch, tmp_path):
    from stateframe import runner

    monkeypatch.setenv("CONFIG_TEST_CREDENTIAL", "private-test-value")
    path = tmp_path / "settings.toml"
    path.write_text('max_turns = 5\nrun_timeout_seconds = 12\n'
                    'endpoint_key_environment_variable = "CONFIG_TEST_CREDENTIAL"\n')

    def start(options, printer):
        assert options.max_turns == 5
        assert options.timeout_s == 12
        assert options.endpoint.api_key_env == "CONFIG_TEST_CREDENTIAL"
        assert "private-test-value" not in str(options._configuration)
        return {"exit_code": 0}

    monkeypatch.setattr(runner, "_start_run", start)
    assert cli.main(["run", "--repo", str(tmp_path), "--task", "check", "--config", str(path),
                     "--profile", "r2hc3", "--endpoint", "http://localhost/v1", "--model", "test", "--json"]) == 0


def test_default_init_preserves_an_existing_routes_file(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    routes = tmp_path / ".stateframe/routes.toml"
    routes.parent.mkdir()
    contents = b'[read]\nmodel = "custom"\n'
    routes.write_bytes(contents)
    assert cli.main(["config", "init"]) == 0
    assert (tmp_path / ".config/stateframe/config.toml").is_file()
    assert routes.read_bytes() == contents


def test_concurrent_cli_parses_endpoint_after_other_run_restores_environment(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from stateframe import runner

    monkeypatch.setenv("STATEFRAME_ENDPOINT", "http://localhost:8000/v1")
    monkeypatch.setattr(cli, "safe_home", lambda: tmp_path)
    config = tmp_path / "settings.toml"
    config.write_text("")
    entered, second_called, finish = Event(), Event(), Event()
    endpoints = {}

    def start(options, printer):
        endpoints[options.task] = options.endpoint.base_url
        if options.task == "first":
            entered.set()
            assert finish.wait(5)
        return {"exit_code": 0}

    monkeypatch.setattr(runner, "_start_run", start)
    args = ["run", "--repo", str(tmp_path), "--model", "test", "--json"]

    def second():
        second_called.set()
        return cli.main([*args, "--task", "second"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        one = pool.submit(cli.main, [*args, "--task", "first", "--config", str(config),
                                     "--endpoint", "http://localhost:8001/v1"])
        try:
            assert entered.wait(2)
            two = pool.submit(second)
            assert second_called.wait(2)
            # Let the second call reach the environment or wait on the run lock.
            assert not finish.wait(0.2)
        finally:
            finish.set()
        assert one.result() == two.result() == 0
    assert endpoints == {"first": "http://localhost:8001/v1", "second": "http://localhost:8000/v1"}


@pytest.mark.parametrize(("source", "diagnostic"), [
    ('stable_wire = "on"\nsource_window_retention_tokens = 5999\n',
     r":2: source_window_retention_tokens:.*6000"),
    ('# endpoint\nendpoint = "localhost:8080"\n', r":2: endpoint:.*http\(s\)"),
    ('# test command\ntest_command = ""\n', r":2: test_command:.*must contain an executable"),
    ("# upload timeout\nupload_stall_timeout_seconds = 1\n", r":2: upload_stall_timeout_seconds:.*at least 10"),
    ("# upload timeout\nupload_stall_timeout_seconds = 601\n", r":2: upload_stall_timeout_seconds:.*at most 600"),
    ('# checkpoint retention\nkeep_checkpoints = "on"\n', r":2: keep_checkpoints: expected bool"),
    ('# environment retention\nkeep_run_environment = "off"\n', r":2: keep_run_environment: expected bool"),
    ("queue_wait_max_seconds = 0\n", r":1: queue_wait_max_seconds:.*positive"),
    ("transport_retry_delay_seconds = 61\n", r":1: transport_retry_delay_seconds:.*at most 60"),
    ("startup_probe_timeout_seconds = 301\n", r":1: startup_probe_timeout_seconds:.*at most 300"),
    ("parallel_token_estimate_headroom_percent = 51\n", r":1: parallel_token_estimate_headroom_percent:.*at most 50"),
    ('parallel_slots = "1,1"\n', r":1: parallel_slots.*must not contain duplicate slot ids"),
    ('endpoint_request_format = "unknown"\n', r":1: endpoint_request_format:.*llama\.cpp"),
    ("# probe limit\nendpoint_probe_max_bytes = 0\n", r":2: endpoint_probe_max_bytes:.*positive|:2: endpoint_probe_max_bytes:.*at least 1"),
    ("context_tokens = 4096\nprompt_budget_tokens = 8192\n", r":2: prompt_budget_tokens:.*exceeds the maximum"),
    ("prompt_budget_tokens = 8192\ncontext_tokens = 4096\n", r":1: prompt_budget_tokens:.*exceeds the maximum"),
    ("context_tokens = 4096\nprompt_budget_tokens = 3000\n", r":2: prompt_budget_tokens:.*exceeds the maximum"),
    ("context_tokens = 1\n", r":1: context_tokens:.*below the minimum"),
])
def test_check_reports_invalid_runtime_limits_at_the_toml_line(tmp_path, capsys, source, diagnostic):
    import re

    path = tmp_path / "operator.toml"
    path.write_text(source)
    assert cli.main(["config", "check", str(path)]) == 2
    assert re.search(diagnostic, capsys.readouterr().err)


@pytest.mark.parametrize(("mode", "tokens"), [("on", 6000), ("off", 5999)])
def test_check_accepts_source_retention_for_selected_wire_mode(tmp_path, mode, tokens):
    path = tmp_path / "operator.toml"
    path.write_text(f'stable_wire = "{mode}"\nsource_window_retention_tokens = {tokens}\n')
    assert cli.main(["config", "check", str(path)]) == 0


def test_chat_reloads_project_config_for_each_task(monkeypatch, tmp_path):
    from stateframe import chat, runner

    repo = tmp_path / "repo"
    repo.mkdir()
    path = repo / "stateframe.toml"
    path.write_text("max_turns = 2\n")
    seen = []

    def start(options, _printer):
        seen.append(options.max_turns)
        options.run_dir.mkdir(parents=True)
        (options.run_dir / "final.diff").write_text("")
        return {"exit_code": 0, "engine_result": "done"}

    def repl(session, **kwargs):
        session.run_task("first")
        path.write_text("max_turns = 4\n")
        session.run_task("second")
        return 0

    monkeypatch.setattr(cli, "safe_home", lambda: tmp_path)
    monkeypatch.setattr(chat, "repl", repl)
    monkeypatch.setattr(runner, "_start_run", start)
    assert cli.main(["chat", "--repo", str(repo), "--profile", "r2hc3", "--endpoint", "http://localhost", "--model", "test",
                     "--session-dir", str(tmp_path / "session")]) == 0
    assert seen == [2, 4]


@pytest.mark.parametrize("delimiter", [b'"""', b"'''"])
def test_update_removes_stale_reference_around_active_multiline_command(monkeypatch, tmp_path, delimiter):
    from dataclasses import replace

    from stateframe.config.catalog import load

    path = tmp_path / "operator.toml"
    assert cli.main(["config", "init", "--path", str(path)]) == 0
    original = path.read_bytes()
    example = next(line for line in original.splitlines(keepends=True) if line.startswith(b"# test_command ="))
    # Include a reference marker and a generated comment inside the string itself.
    active = (b"test_command = " + delimiter + b"python -m pytest\n# <<< StateFrame configuration reference\n"
              + original.splitlines(keepends=True)[-2]
              + (b"literal\\" if delimiter == b"'''" else b"") + delimiter + b"  # chosen command\n")
    path.write_bytes(original.replace(example, active))
    entries = [replace(entry, default="python -m unittest") if entry.key == "test_command" else entry
               for entry in load()]
    monkeypatch.setattr(config_cli, "_catalog", lambda: entries)
    assert cli.main(["config", "update", "--path", str(path)]) == 0
    refreshed = path.read_bytes()
    assert refreshed.count(b"# >>> StateFrame configuration reference\n") == 1
    assert b'# test_command = "python -m unittest" # Reference example\n' in refreshed
    assert refreshed.endswith(active)
    assert tomllib.loads(refreshed.decode()) == tomllib.loads(active.decode())


def test_diff_omits_empty_hook_list(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "safe_home", lambda: tmp_path)
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "operator.toml"
    path.write_text("hooks = []\n")
    assert cli.main(["config", "diff", "--config", str(path)]) == 0
    assert "hooks =" not in capsys.readouterr().out
