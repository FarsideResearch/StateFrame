"""Keep engine-read switches cataloged and visible in effective configuration output."""
from __future__ import annotations

import ast
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import pytest

from stateframe import cli, profiles, runner
from stateframe.config import catalog
from stateframe.config.resolver import alias_carriers, carrier_scope, resolve_for_run
from stateframe.engine import kernel_gap_switches

ROOT = Path(__file__).resolve().parents[2]
SWITCH_READ_EXCLUSIONS = {
    "STATEFRAME_HOOK_EVENT": "Hook event context is passed to a hook process; it is not a runtime switch.",
}
_ENV_NAME = re.compile(r"(?:STATEFRAME|REACT)_[A-Z0-9]+(?:_[A-Z0-9]+)*\Z")


@lru_cache(maxsize=1)
def _source_inventory():
    """Reuse the catalog generator's AST reader graph and table-derived readers."""
    from tools import gen_config_catalog

    readers, modules = gen_config_catalog.source_readers()
    gen_config_catalog._table_readers(readers, modules)
    return gen_config_catalog, readers, modules


def _environment_reads() -> set[str]:
    """Use the catalog generator's AST read graph, including constant and table-derived names."""
    _, readers, _ = _source_inventory()
    return {name for name in readers if isinstance(name, str) and _ENV_NAME.fullmatch(name)}


@lru_cache(maxsize=1)
def _catalog_by_env():
    return {
        name: entry
        for entry in catalog.load()
        for name in filter(None, (entry.env, *entry.old_env))
    }


def _registry_profile_only() -> set[str]:
    """Read PROFILE_ONLY from the existing documented-switch registry source."""
    path = ROOT / "tests/test_documented_switches.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "PROFILE_ONLY" for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            assert isinstance(value, set)
            return value
    raise AssertionError("PROFILE_ONLY was not found in tests/test_documented_switches.py")


@lru_cache(maxsize=1)
def _engine_switch_names() -> frozenset[str]:
    profile_path = profiles.profile_path(profiles.LOCAL)
    profile = json.loads(profile_path.read_text(encoding="utf-8"))["switches"]
    gap_switches = {
        *kernel_gap_switches.TRUTH_SWITCHES.values(),
        kernel_gap_switches.GUIDANCE_SWITCH,
        kernel_gap_switches.GUIDANCE_MODELS,
    }
    profile_switches = {name for name in profile if name.startswith(("STATEFRAME_", "REACT_"))}
    names = {
        *runner.OPT_IN_SWITCHES,
        *runner.engine_switches(),
        *_registry_profile_only(),
        *profile_switches,
        *gap_switches,
        *_environment_reads(),
    }
    return frozenset(name for name in names
                     if isinstance(name, str) and _ENV_NAME.fullmatch(name))


def _registered_switch_names() -> frozenset[str]:
    """The actual run-switch registries, excluding unrelated environment metadata reads."""
    profile_path = profiles.profile_path(profiles.LOCAL)
    profile = json.loads(profile_path.read_text(encoding="utf-8"))["switches"]
    gap_switches = {
        *kernel_gap_switches.TRUTH_SWITCHES.values(),
        kernel_gap_switches.GUIDANCE_SWITCH,
        kernel_gap_switches.GUIDANCE_MODELS,
    }
    names = {
        *runner.OPT_IN_SWITCHES,
        *runner.engine_switches(),
        *_registry_profile_only(),
        *profile,
        *gap_switches,
    }
    return frozenset(name for name in names
                     if isinstance(name, str) and _ENV_NAME.fullmatch(name))


def _profile_switch_is_on(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"on", "true", "yes", "1"}


def _assert_shipped_on_switches(profile: dict, switches: dict[str, dict[str, object]]) -> None:
    from stateframe.config.cli import _display_value

    entries_by_env = _catalog_by_env()
    for name, profile_value in profile.items():
        if not name.startswith(("STATEFRAME_", "REACT_")) or not _profile_switch_is_on(profile_value):
            continue
        entry = entries_by_env.get(name)
        assert entry is not None, f"{name} has no catalog row"
        row = switches.get(name)
        assert row is not None, f"shipped-on switch {name} is missing from config show"
        assert row["value"] == _display_value(entry, entry.default), (
            f"{name} does not show its shipped default"
        )
        assert row["source"] == "default", f"{name} does not show source default"


def test_every_engine_read_switch_has_a_catalog_row_and_meaning():
    entries_by_env = _catalog_by_env()
    missing = sorted(name for name in _engine_switch_names()
                     if name not in entries_by_env and name not in SWITCH_READ_EXCLUSIONS)
    assert missing == [], f"engine-read switches missing catalog rows: {missing}"
    assert all(reason.strip() for reason in SWITCH_READ_EXCLUSIONS.values())
    for name in sorted(_engine_switch_names() - SWITCH_READ_EXCLUSIONS.keys()):
        entry = entries_by_env.get(name)
        assert entry is not None
        assert entry.meaning.strip(), f"{name} has no one-line catalog meaning"


def test_micrograph_probe_limit_is_cataloged_as_profile_only():
    from stateframe.config.cli import render_template

    entry = catalog.by_env("STATEFRAME_MG_PROBE_MAX")

    assert entry is not None
    assert entry.class_ == "internal"
    assert entry.type == "int"
    assert entry.default == 2
    assert f"{entry.key} =" not in render_template()


def test_catalog_defaults_match_source_and_shipped_profile():
    gen_config_catalog, readers, modules = _source_inventory()
    engine, telemetry = gen_config_catalog._registries()
    computed = gen_config_catalog._effective_defaults(modules)
    cli_actions = gen_config_catalog._cli_actions()
    rows = json.loads((ROOT / "src/stateframe/config/catalog.json").read_text(encoding="utf-8"))
    errors = gen_config_catalog.validate(
        rows, readers, engine, telemetry, computed, cli_actions=cli_actions,
    )
    assert errors == []


def test_shipped_profile_on_switches_appear_in_config_show_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in _engine_switch_names():
        monkeypatch.delenv(name, raising=False)

    profile_path = profiles.profile_path(profiles.LOCAL)
    profile = json.loads(profile_path.read_text(encoding="utf-8"))["switches"]
    assert cli.main(["config", "show", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    switches = {row["env"]: row for row in shown["switches"]}

    missing_from_show = sorted((_registered_switch_names() - SWITCH_READ_EXCLUSIONS.keys()) - switches.keys())
    assert missing_from_show == [], f"registered engine switches missing from config show: {missing_from_show}"

    _assert_shipped_on_switches(profile, switches)


def test_config_show_and_diff_json_report_shell_override_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in _engine_switch_names():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STATEFRAME_QGATES", "on")

    assert cli.main(["config", "show", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    state = next(row for row in shown["switches"] if row["env"] == "STATEFRAME_QGATES")
    assert (state["value"], state["source"]) == ("on", "env")

    assert cli.main(["config", "diff", "--json"]) == 0
    diffed = json.loads(capsys.readouterr().out)
    state = next(row for row in diffed["switches"] if row["env"] == "STATEFRAME_QGATES")
    assert (state["value"], state["source"]) == ("on", "env")


def test_config_switch_rows_use_explicit_toml_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in _engine_switch_names():
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "settings.toml"
    path.write_text('[checks]\nrequirement_recheck = "on"\n', encoding="utf-8")

    assert cli.main(["config", "show", "--config", str(path), "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    setting = next(row for row in shown["settings"] if row["key"] == "requirement_recheck")
    switch = next(row for row in shown["switches"] if row["env"] == "STATEFRAME_REQUIREMENT_RECHECK")
    assert (setting["value"], setting["source"]) == ("on", "config")
    assert (switch["value"], switch["source"]) == ("on", "config")

    assert cli.main(["config", "diff", "--config", str(path), "--json"]) == 0
    diffed = json.loads(capsys.readouterr().out)
    switch = next(row for row in diffed["switches"] if row["env"] == "STATEFRAME_REQUIREMENT_RECHECK")
    assert (switch["value"], switch["source"]) == ("on", "config")


def test_config_switch_json_reports_documented_environment_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in _engine_switch_names():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STATEFRAME_EXEC_RPC_SECONDS", "60")
    monkeypatch.setenv("REACT_REASONING_EFFORT", "high")
    monkeypatch.setenv("REACT_SIDE_CALL_REASONING_EFFORT", "none")

    assert cli.main(["config", "show", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    switches = {row["env"]: row for row in shown["switches"]}
    assert (switches["STATEFRAME_EXEC_RPC_SECONDS"]["value"],
            switches["STATEFRAME_EXEC_RPC_SECONDS"]["source"]) == (60.0, "env")
    # The default (hosted) profile sets both efforts, and a profile value outranks the ambient one.
    assert (switches["REACT_REASONING_EFFORT"]["value"],
            switches["REACT_REASONING_EFFORT"]["source"]) == ("low", "default")
    assert (switches["REACT_SIDE_CALL_REASONING_EFFORT"]["value"],
            switches["REACT_SIDE_CALL_REASONING_EFFORT"]["source"]) == ("none", "default")

    assert cli.main(["config", "diff", "--json"]) == 0
    diffed = json.loads(capsys.readouterr().out)
    switches = {row["env"]: row for row in diffed["switches"]}
    assert (switches["STATEFRAME_EXEC_RPC_SECONDS"]["value"],
            switches["STATEFRAME_EXEC_RPC_SECONDS"]["source"]) == (60.0, "env")
    # Both efforts equal the default profile's values, so the diff omits them.
    assert "REACT_REASONING_EFFORT" not in switches
    assert "REACT_SIDE_CALL_REASONING_EFFORT" not in switches


@pytest.mark.parametrize("command", ("show", "diff"))
def test_config_reports_canonical_supervisor_timeout_override(command, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("STATEFRAME_EXEC_RPC_SECONDS", raising=False)
    monkeypatch.setenv("STATEFRAME_COMMAND_SUPERVISOR_TIMEOUT_SECONDS", "60")
    with carrier_scope(alias_carriers(os.environ)):
        timeout = runner.resolve_exec_rpc_env()["STATEFRAME_EXEC_RPC_SECONDS"]
    assert timeout == "60"

    assert cli.main(["config", command, "--json"]) == 0
    switches = {row["env"]: row for row in json.loads(capsys.readouterr().out)["switches"]}
    row = switches["STATEFRAME_EXEC_RPC_SECONDS"]
    assert (row["value"], row["source"]) == (float(timeout), "env")


@pytest.mark.parametrize("command", ("show", "diff"))
def test_config_reports_profile_reasoning_effort_over_ambient(command, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("REACT_REASONING_EFFORT", "none")
    monkeypatch.setenv("REACT_SIDE_CALL_REASONING_EFFORT", "high")
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({
        "schema": "stateframe-product-profile/1",
        "switches": {"REACT_REASONING_EFFORT": "high", "REACT_SIDE_CALL_REASONING_EFFORT": "medium"},
    }), encoding="utf-8")
    config = tmp_path / "settings.toml"
    config.write_text(f"[model]\nswitch_profile = {json.dumps(str(profile))}\n", encoding="utf-8")
    resolved = resolve_for_run({}, os.environ, tmp_path, home, config, library=False)
    assert resolved is not None
    options = runner.RunOptions(tmp_path, "test reasoning effort", None)
    options._configuration = runner._configuration_record(resolved)
    environment = runner._configured_profile(options)
    runner._apply_operator_reasoning_effort(environment)
    assert environment["REACT_REASONING_EFFORT"] == "high"
    assert environment["REACT_SIDE_CALL_REASONING_EFFORT"] == "medium"
    assert "REACT_SIDE_CALL_REASONING_EFFORT" in runner.engine_switches()

    assert cli.main(["config", command, "--config", str(config), "--json"]) == 0
    switches = {row["env"]: row for row in json.loads(capsys.readouterr().out)["switches"]}
    row = switches["REACT_REASONING_EFFORT"]
    assert (row["value"], row["source"]) == (environment["REACT_REASONING_EFFORT"], "profile")
    row = switches["REACT_SIDE_CALL_REASONING_EFFORT"]
    assert (row["value"], row["source"]) == ("medium", "profile")


def test_config_show_text_includes_shipped_on_switches(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("REACT_TOOLCALL", raising=False)
    monkeypatch.delenv("STATEFRAME_CODE_BOOKMARKS", raising=False)

    assert cli.main(["config", "show"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "[engine switches]" not in lines
    switch_heading = lines.index("Engine switches")
    assert switch_heading > lines.index("[experimental]")
    assert 'REACT_TOOLCALL = "1"  (default)' in lines[switch_heading:]
    assert 'STATEFRAME_CODE_BOOKMARKS = "on"  (default)' in lines[switch_heading:]


def test_documented_switch_sources_match_json_output(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    for entry in catalog.load():
        for name in filter(None, (entry.env, *entry.old_env)):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STATEFRAME_QGATES", "on")

    user_config = home / ".config/stateframe/config.toml"
    user_config.parent.mkdir(parents=True)
    user_config.write_text('[caching]\nkeep_tool_definitions = "off"\n', encoding="utf-8")
    user_config.chmod(0o600)
    (tmp_path / "stateframe.toml").write_text(
        '[caching]\nexact_token_count_cache = "on"\n', encoding="utf-8",
    )
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({
        "schema": "stateframe-product-profile/1",
        "switches": {"REACT_REASONING_EFFORT": "high"},
    }), encoding="utf-8")
    config = tmp_path / "settings.toml"
    config.write_text(
        f'[model]\nswitch_profile = {json.dumps(str(profile))}\n[checks]\nrequirement_recheck = "on"\n',
        encoding="utf-8",
    )

    assert cli.main(["config", "show", "--config", str(config), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["switches"]
    guide = (ROOT / "docs/guide/configuration.md").read_text(encoding="utf-8")
    switch_description = next(paragraph for paragraph in guide.split("\n\n")
                              if paragraph.startswith("`stateframe config show --json`"))
    sources = re.search(r"\bsource \(([^)]*)\)", switch_description)
    assert sources is not None, "the configuration guide is missing the switch source list"
    assert set(re.findall(r"`([^`]+)`", sources[1])) == {row["source"] for row in rows}


def test_shipped_numeric_on_assertion_rejects_an_environment_override():
    with pytest.raises(AssertionError, match="REACT_TOOLCALL"):
        _assert_shipped_on_switches(
            {"REACT_TOOLCALL": "1"},
            {"REACT_TOOLCALL": {"value": "0", "source": "env"}},
        )


def test_catalog_scan_finds_keyword_getenv_reads():
    from tools.gen_config_catalog import SourceFile

    source = SourceFile(
        Path("keyword_getenv.py"),
        'import os\nSWITCH = os.getenv(key="REACT_NEW_SWITCH", default="off")\n',
    )
    readers = dict(source.readers())
    assert readers["REACT_NEW_SWITCH"].default == "off"


def test_config_show_normalizes_aliases_and_does_not_label_invalid_switches_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in _engine_switch_names():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STATEFRAME_EXCEPTION_CAUSE_EXCERPT", "false")
    monkeypatch.setenv("STATEFRAME_QGATES", "not-a-choice")

    assert cli.main(["config", "show"]) == 0
    assert "STATEFRAME_QGATES =" not in capsys.readouterr().out

    assert cli.main(["config", "show", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    switches = {row["env"]: row for row in shown["switches"]}
    alias = switches["STATEFRAME_EXCEPTION_CAUSE_EXCERPT"]
    invalid = switches["STATEFRAME_QGATES"]
    assert (alias["value"], alias["source"]) == ("off", "env")
    assert (invalid["value"], invalid["source"]) == ("not-a-choice", "env")
