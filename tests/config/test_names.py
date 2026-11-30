import csv
import json
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from stateframe.config import names

_RENAME_FILE = Path(names.__file__).with_name("renames.tsv")
with _RENAME_FILE.open(encoding="utf-8", newline="") as _table:
    _RENAMES = list(csv.DictReader(_table, delimiter="\t"))

_FORBIDDEN_WORDS = {
    "api", "async", "cmd", "decide2", "editready", "env", "evictfix", "fl", "gb", "git",
    "mcp", "ms", "mtok", "pct", "pytest", "rpc", "s", "send1", "yolo",
}


def test_public_names_follow_the_glossary():
    keys = {row["new_key"] for row in _RENAMES}
    assert len(keys) == len(_RENAMES)
    for old_field, new_field in (("old_env", "new_env"), ("old_cli", "new_cli")):
        spellings = [
            spelling for row in _RENAMES for spelling in {row[old_field], row[new_field]} if spelling
        ]
        assert len(spellings) == len(set(spellings)), new_field

    for row in _RENAMES:
        assert set(row) == {"old_env", "old_cli", "new_key", "new_env", "new_cli", "reason"}
        key = row["new_key"]
        assert re.fullmatch(r"[a-z]+(?:_[a-z]+)*", key), key
        assert not (_FORBIDDEN_WORDS & set(key.split("_"))), key
        for prefix in ("no_", "disable_"):
            assert prefix + key not in keys, key
            assert not key.startswith(prefix), key
        assert bool(row["old_env"]) == bool(row["new_env"])
        assert bool(row["old_cli"]) == bool(row["new_cli"])
        if row["new_env"]:
            assert row["new_env"] == "STATEFRAME_" + key.upper()
        if row["new_cli"]:
            assert row["new_cli"] == "--" + key.replace("_", "-")
        assert row["reason"].strip()
        assert (row["old_env"], row["old_cli"]) != (row["new_env"], row["new_cli"])


@pytest.fixture
def alias_catalog(monkeypatch):
    entries = [
        SimpleNamespace(
            env=row["new_env"], cli=row["new_cli"], key=row["new_key"],
            old_env=(row["old_env"],) if row["old_env"] != row["new_env"] else (),
            old_cli=(row["old_cli"],) if row["old_cli"] != row["new_cli"] else (),
        )
        for row in _RENAMES
    ]
    entries.append(SimpleNamespace(env="STATEFRAME_MODEL", cli="--model", key="model",
                                   old_env=(), old_cli=()))
    by_env = {name: entry for entry in entries for name in (entry.env, *entry.old_env) if name}
    catalog = ModuleType("stateframe.config.catalog")
    catalog.load = lambda: entries
    catalog.by_env = by_env.get
    monkeypatch.setitem(sys.modules, catalog.__name__, catalog)
    monkeypatch.setattr(names, "_warned", set())
    return entries


@pytest.fixture
def config_error(monkeypatch):
    try:
        from stateframe.config.resolver import ConfigError
    except ModuleNotFoundError as error:
        if error.name != "stateframe.config.resolver":
            raise

        class ConfigError(ValueError):
            pass

        resolver = ModuleType("stateframe.config.resolver")
        resolver.ConfigError = ConfigError
        monkeypatch.setitem(sys.modules, resolver.__name__, resolver)
    return ConfigError


def test_canonical_lookup_does_not_warn(alias_catalog, capsys):
    for entry in alias_catalog:
        if entry.env:
            assert names.canonical_env(entry.env) == (entry.env, False)
        if entry.cli:
            assert names.canonical_cli(entry.cli) == (entry.cli, False)
        for alias in entry.old_env:
            assert names.canonical_env(alias) == (entry.env, True)
        for alias in entry.old_cli:
            assert names.canonical_cli(alias) == (entry.cli, True)
    assert names.canonical_env("UNRELATED_SETTING") == ("UNRELATED_SETTING", False)
    assert names.canonical_cli("--unrelated-flag") == ("--unrelated-flag", False)
    assert capsys.readouterr() == ("", "")


def test_equal_spellings_warn_once_on_stderr_without_changing_inputs(alias_catalog, capsys):
    env = {"STATEFRAME_PER_REQUEST_TIMEOUT_S": "30", "STATEFRAME_REQUEST_TIMEOUT_SECONDS": "30"}
    cli = {"--timeout": 10.0, "--run-timeout-seconds": 10.0}
    original = env.copy(), cli.copy()
    for _ in range(2):
        names.check_aliases(env, cli)
    print(json.dumps({"succeeded": True}))

    stdout, stderr = capsys.readouterr()
    assert json.loads(stdout) == {"succeeded": True}
    assert set(stderr.splitlines()) == {
        "STATEFRAME_PER_REQUEST_TIMEOUT_S is deprecated. Use STATEFRAME_REQUEST_TIMEOUT_SECONDS.",
        "--timeout is deprecated. Use --run-timeout-seconds.",
    }
    assert len(stderr.splitlines()) == 2
    assert (env, cli) == original


def test_precedence_between_environment_and_cli_still_applies(alias_catalog, capsys):
    names.check_aliases({"STATEFRAME_KEEP_RUN_ENV": "off"}, {"--keep-run-environment": True})
    assert capsys.readouterr() == (
        "", "STATEFRAME_KEEP_RUN_ENV is deprecated. Use STATEFRAME_KEEP_RUN_ENVIRONMENT.\n",
    )


def test_legacy_off_flag_and_replacement_share_polarity(alias_catalog, capsys):
    names.check_aliases({}, {"--no-project-hooks": False, "--project-hooks": False})
    assert capsys.readouterr() == ("", "--no-project-hooks is deprecated. Use --project-hooks.\n")


@pytest.mark.parametrize(
    ("env", "cli", "old", "current"),
    [
        (
            {"STATEFRAME_PER_REQUEST_TIMEOUT_S": "30", "STATEFRAME_REQUEST_TIMEOUT_SECONDS": "60"},
            {}, "STATEFRAME_PER_REQUEST_TIMEOUT_S", "STATEFRAME_REQUEST_TIMEOUT_SECONDS",
        ),
        ({}, {"--timeout": 30.0, "--run-timeout-seconds": 60.0}, "--timeout", "--run-timeout-seconds"),
        ({}, {"--timeout": 30.0, "run_timeout_seconds": 60.0}, "--timeout", "--run-timeout-seconds"),
        ({}, {"--no-project-hooks": False, "--project-hooks": True}, "--no-project-hooks", "--project-hooks"),
    ],
)
def test_alias_conflict_names_both_spellings_without_printing(
    alias_catalog, config_error, capsys, env, cli, old, current,
):
    with pytest.raises(config_error) as raised:
        names.check_aliases(env, {"--yolo": True, **cli})
    assert str(raised.value) == f"Conflicting settings {current} and {old}."
    assert capsys.readouterr() == ("", "")


def test_empty_legacy_route_timeout_alias_does_not_block_dispatch(monkeypatch, tmp_path):
    import os

    from stateframe import routes, runner

    current = "STATEFRAME_ROUTE_READ_TIMEOUT_SECONDS"
    legacy = "STATEFRAME_ROUTE_READ_TIMEOUT_S"
    monkeypatch.setenv("STATEFRAME_ROUTE_READ_ENDPOINT", "http://127.0.0.1:8081/v1")
    monkeypatch.setenv(current, "60")
    monkeypatch.setenv(legacy, "")

    filtered, removed = names._without_blank_env_aliases(os.environ)
    assert current in filtered
    assert legacy not in filtered
    assert legacy in removed

    reached_dispatch = []

    def start(options, printer):
        table = routes.resolve(
            {"endpoint": "http://127.0.0.1:8080/v1", "model": "base", "allow_remote": False},
            environ=os.environ,
        )
        reached_dispatch.append(table.roles["read"]["timeout_s"])
        return {"exit_code": 0}

    monkeypatch.setattr(runner, "_start_run", start)
    options = runner.RunOptions(
        tmp_path, "timeout alias", runner.Endpoint("http://127.0.0.1:8080/v1", "test-model"),
    )
    assert runner.run(options) == {"exit_code": 0}
    assert reached_dispatch == [60.0]


def test_standalone_empty_legacy_route_timeout_uses_default(monkeypatch, tmp_path):
    import os

    from stateframe import routes, runner

    monkeypatch.setenv("STATEFRAME_ROUTE_READ_ENDPOINT", "http://127.0.0.1:8081/v1")
    monkeypatch.delenv("STATEFRAME_ROUTE_READ_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setenv("STATEFRAME_ROUTE_READ_TIMEOUT_S", "")
    reached_dispatch = []

    def start(options, printer):
        default = runner._route_defaults(options)
        table = routes.resolve(default, environ=os.environ)
        reached_dispatch.append(table.sources["read"]["timeout_s"])
        assert table.roles["read"]["timeout_s"] == default["timeout_s"]
        return {"exit_code": 0}

    monkeypatch.setattr(runner, "_start_run", start)
    options = runner.RunOptions(
        tmp_path, "timeout alias", runner.Endpoint("http://127.0.0.1:8080/v1", "test-model"),
    )
    assert runner.run(options) == {"exit_code": 0}
    assert reached_dispatch == ["default"]


def test_blank_legacy_route_top_k_matches_unset(tmp_path):
    from stateframe import routes, runner
    from stateframe.config.resolver import alias_carriers

    endpoint = runner.Endpoint("http://127.0.0.1:8080/v1", "test-model")
    options = runner.RunOptions(tmp_path, "inspect route defaults", endpoint)
    default = runner._route_defaults(options)
    baseline = {"STATEFRAME_ROUTE_READ_ENDPOINT": "http://127.0.0.1:8081/v1"}
    expected = routes.resolve(default, environ=baseline)
    env = {**baseline, "STATEFRAME_ROUTE_READ_TOP_K": ""}
    applied = {name: value for name, value in {**env, **alias_carriers(env, {})}.items()
               if value is not None}
    assert routes.resolve(default, environ=applied) == expected


def test_shipped_catalog_integrates_public_alias_inventory():
    from stateframe.config import catalog

    entries = catalog.by_key()
    for rename in _RENAMES:
        entry = entries[rename["new_key"]]
        for field in ("env", "cli"):
            if current := rename["new_" + field]:
                assert getattr(entry, field) == current
                old = rename["old_" + field]
                assert old == current or old in getattr(entry, "old_" + field)
    entry = catalog.by_env("STATEFRAME_PROMPT_BUDGET_TOKENS")
    assert entry is catalog.by_env("STATEFRAME_PROMPT_BUDGET")
    assert entry.env == "STATEFRAME_PROMPT_BUDGET_TOKENS"


def test_shipped_public_keys_follow_the_glossary():
    from stateframe.config import catalog

    public = [entry.key for entry in catalog.load() if entry.class_ in {"user", "advanced"}]
    assert len(public) == len(set(public))
    bad = [key for key in public if not re.fullmatch(r"[a-z]+(?:_[a-z]+)*", key)
           or _FORBIDDEN_WORDS.intersection(key.split("_")) or key.startswith(("no_", "disable_"))]
    assert not bad


# Prompts and answer key. The reader receives only the prompts and the public guide.
_READER_TASKS = [
    ("Connect to a server on a different port", "endpoint"),
    ("Select a model served under a specific name", "model"),
    ("Name the variable that already holds the model credential", "endpoint_key_environment_variable"),
    ("Stop after a fixed number of model decisions", "max_turns"),
    ("Stop the entire run after fifteen minutes", "run_timeout_seconds"),
    ("Limit how long one model request can take", "request_timeout_seconds"),
    ("Fit instructions and context within a smaller input budget", "prompt_budget_tokens"),
    ("Keep recently read source available in context", "keep_read_source"),
    ("Reorder stable and changing prompt content for cache reuse", "place_changing_prompt_content_last"),
    ("Run a build as the non-test verification step", "check_command"),
    ("Use a custom command for the project's tests", "test_command"),
    ("Prevent edits to all existing tests", "protect_tests"),
    ("Run no more than four parallel work units at once", "parallel_max_concurrent_subframes"),
    ("Limit how many checks can run concurrently across work units", "parallel_check_concurrency"),
    ("Keep the checkpoints after the run exits", "keep_checkpoints"),
    ("Choose how many steps pass between checkpoint saves", "checkpoint_interval_steps"),
    ("Keep the isolated run environment for inspection", "keep_run_environment"),
    ("Route advisory decisions to a different model", "route_advisory_decision_model"),
    ("Limit how large a capability probe response can be", "endpoint_probe_max_bytes"),
    ("Include estimated model spending in trace exports", "telemetry_include_cost"),
]

# Original blind choices in prompt order, preserved across public key renames.
_BLIND_READER_CHOICES = (
    "endpoint",
    "model",
    "endpoint_key_environment_variable",
    "max_turns",
    "run_timeout_seconds",
    "request_timeout_seconds",
    "prompt_budget_tokens",
    "keep_read_source",
    "place_changing_prompt_content_last",
    "check_command",
    "test_command",
    "protect_tests",
    "parallel_max_concurrency",
    "parallel_check_concurrency",
    "keep_checkpoints",
    "checkpoint_interval_steps",
    "keep_run_environment",
    "route_advisory_decision_model",
    "endpoint_probe_max_bytes",
    "telemetry_include_cost",
)


def test_blind_reader_finds_at_least_eighteen_settings():
    assert len(_BLIND_READER_CHOICES) == len(_READER_TASKS) == 20
    misses = [(need, picked, expected)
              for (need, expected), picked in zip(_READER_TASKS, _BLIND_READER_CHOICES, strict=True)
              if picked != expected]
    assert len(misses) <= 2, misses


@pytest.mark.parametrize(("need", "key"), _READER_TASKS)
def test_reader_needs_are_addressable_in_the_public_catalog(need, key):
    from stateframe.config import catalog
    from stateframe.config.cli import _ordered

    public = [entry for section in _ordered(catalog.load()) for entry in section]
    matches = [entry for entry in public if entry.key == key]
    assert len(matches) == 1, need
    assert matches[0].meaning and matches[0].help


def test_equivalent_environment_boolean_aliases(monkeypatch, capsys):
    monkeypatch.setattr(names, "_warned", set())
    names.check_aliases({"STATEFRAME_KEEP_RUN_ENV": "on", "STATEFRAME_KEEP_RUN_ENVIRONMENT": "true"}, {})
    assert capsys.readouterr().err == (
        "STATEFRAME_KEEP_RUN_ENV is deprecated. Use STATEFRAME_KEEP_RUN_ENVIRONMENT.\n"
    )


def test_negative_run_environment_alias_warns_with_negative_replacement(monkeypatch, capsys):
    from stateframe import cli, runner

    monkeypatch.setattr(names, "_warned", set())
    parser = cli.build_parser(defer_run_model=True)
    parsed = parser.parse_args(["run", "--no-run-env", "--task", "check", "--repo", "."])
    names.check_aliases({}, parsed._config_flags)
    assert capsys.readouterr().err == "--no-run-env is deprecated. Use --no-run-environment.\n"
    replacement = parser.parse_args(["run", "--no-run-environment", "--task", "check", "--repo", "."])
    assert not cli._run_options(replacement, runner.Endpoint("http://localhost", "test")).tool_settings.run_env


@pytest.mark.parametrize("command", ["run", "chat"])
def test_parallel_limit_help_lists_each_spelling_once(command, capsys):
    from stateframe import cli

    with pytest.raises(SystemExit) as exited:
        cli.build_parser().parse_args([command, "--help"])
    assert exited.value.code == 0
    options = capsys.readouterr().out.split("options:\n", 1)[1]
    for flag in ("--parallel-max", "--parallel-max-concurrency", "--parallel-max-concurrent-subframes"):
        assert len(re.findall(rf"{flag}(?![\w-])", options)) == 1


def test_negative_alias_conflicts_name_both_flags_and_repeated_aliases_are_last_wins(monkeypatch):
    from stateframe import cli
    from stateframe.config.resolver import ConfigError

    monkeypatch.setattr(names, "_warned", set())
    parser = cli.build_parser(defer_run_model=True)
    arguments = ["run", "--task", "check", "--repo", "."]
    parsed = parser.parse_args([*arguments, "--run-env", "--no-run-environment"])
    with pytest.raises(ConfigError, match="--no-run-environment and --run-env"):
        names.check_aliases({}, parsed._config_flags)
    parsed = parser.parse_args([*arguments, "--run-env", "--no-run-env"])
    names.check_aliases({}, parsed._config_flags)
    assert parsed.run_env is False
