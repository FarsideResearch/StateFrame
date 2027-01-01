"""Configuration precedence, trust boundaries, and run compatibility."""
from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from fixtures.process_signals import signal_run_owned
from tools.pinned_tree import pinned_tree

from stateframe import cli, config, profiles, routes, runner
from stateframe.config.catalog import load as load_config_catalog
from stateframe.config.resolver import (
    REASONING_BUDGET_SETTINGS, ConfigError, alias_carriers, resolve, resolve_for_run, run_record,
)
from stateframe.scripted_endpoint import Script, serve

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).with_name("fixtures")
# Outcomes captured on the 0.10.5-based migration branches before this port.
# The fixture makes those historical controls available in a fresh public checkout.
_LEGACY_BEHAVIOR = json.loads(gzip.decompress((FIXTURES / "legacy_alias_matrix.json.gz").read_bytes()))

_BOOLEAN_ENV_NAMES = (
    "STATEFRAME_ALLOW_REMOTE_ENDPOINT",
    "STATEFRAME_KEEP_CHECKPOINTS",
    "STATEFRAME_KEEP_RUN_ENVIRONMENT",
    "STATEFRAME_KEEP_RUN_ENV",
    "OTEL_STATEFRAME_INCLUDE_COST",
)
_BOOLEAN_ENV_INPUTS = ("", " \t", "TRUE", "True", " true ", "invalid")
_ROUTE_VETOES = (
    ("STATEFRAME_ROUTE_READ_API_KEY_ENV", "read"),
    ("STATEFRAME_ROUTE_READ_TIMEOUT_S", "read"),
    ("STATEFRAME_ROUTE_READ_ALLOW_REMOTE", "read"),
    ("STATEFRAME_ROUTE_PLAN_ALLOW_REMOTE", "plan"),
    ("STATEFRAME_ROUTE_EDIT_ALLOW_REMOTE", "edit"),
    ("STATEFRAME_ROUTE_FINISH_ALLOW_REMOTE", "finish"),
    ("STATEFRAME_ROUTE_DECIDE2_ALLOW_REMOTE", "decide2"),
    ("STATEFRAME_ROUTE_ADVISORY_DECISION_ALLOW_REMOTE", "decide2"),
    ("STATEFRAME_ROUTE_UNIT_ALLOW_REMOTE", "unit"),
    ("STATEFRAME_ROUTE_UNIT_DEFAULT_ALLOW_REMOTE", "unit.default"),
)
_LEGACY_ROUTE_BLANK_SETTINGS = frozenset({
    ("STATEFRAME_ROUTE_READ_API_KEY_ENV", "read"),
    ("STATEFRAME_ROUTE_READ_TIMEOUT_S", "read"),
    ("STATEFRAME_ROUTE_DECIDE2_ALLOW_REMOTE", "decide2"),
})


def _route_veto_outcome(name, role, value, cwd):
    endpoint_name = f"STATEFRAME_ROUTE_{role.upper().replace('.', '_')}_ENDPOINT"
    env = {endpoint_name: "https://route.example.invalid/v1"}
    if value is not None:
        env[name] = value
    resolved = resolve({}, env, cwd, cwd, None, library=True)
    record = runner._configuration_record(resolved)
    effective = {**env, **alias_carriers(env), **record["environment"]}
    effective = {name: value for name, value in effective.items() if value is not None}
    default = {"endpoint": "http://127.0.0.1:8080/v1", "model": "base", "allow_remote": False}
    try:
        table = routes.resolve(default, environ=effective)
    except routes.RouteError as error:
        return {"error": str(error)}
    return {"allow_remote": table.roles[role]["allow_remote"],
            "source": table.sources[role]["allow_remote"]}


@pytest.fixture(scope="module")
def base_boolean_settings():
    return _LEGACY_BEHAVIOR["boolean_settings"]


@pytest.mark.parametrize("name", _BOOLEAN_ENV_NAMES)
@pytest.mark.parametrize("value", _BOOLEAN_ENV_INPUTS)
def test_boolean_environment_resolution_matches_base(tmp_path, base_boolean_settings, name, value):
    from stateframe.config.catalog import by_env

    entry = by_env(name)
    assert entry is not None
    key = entry.key
    result = resolve({}, {name: value}, tmp_path, tmp_path, None, library=True)
    if entry.old_env and not value.strip():
        assert result.values[key] == entry.default
        assert result.sources[key] == "default"
        return
    assert result.values[key] == base_boolean_settings[name][value]
    assert result.sources[key] == "env"


@pytest.mark.parametrize(("name", "role"), _ROUTE_VETOES)
@pytest.mark.parametrize("value", _BOOLEAN_ENV_INPUTS)
def test_route_environment_veto_matches_base(tmp_path, base_boolean_settings, name, role, value):
    from stateframe.config.catalog import by_env

    entry = by_env(name)
    if (entry is not None and entry.old_env and not value.strip()
            and (name, role) not in _LEGACY_ROUTE_BLANK_SETTINGS):
        expected = _route_veto_outcome(name, role, None, tmp_path)
    else:
        expected = base_boolean_settings[name][value]
    actual = _route_veto_outcome(name, role, value, tmp_path)
    if (name, role) in _LEGACY_ROUTE_BLANK_SETTINGS and not value.strip():
        assert "error" in expected, f"0.10.5 accepted blank {name}"
    if name == "STATEFRAME_ROUTE_READ_TIMEOUT_S" and not value.strip():
        assert actual == _route_veto_outcome(name, role, None, tmp_path)
    else:
        assert actual == expected


def test_blank_legacy_route_key_does_not_inherit_primary_credential(
    tmp_path, base_boolean_settings,
):
    from stateframe.config.resolver import alias_carriers

    name = "STATEFRAME_ROUTE_READ_API_KEY_ENV"
    environment = {
        "STATEFRAME_ROUTE_READ_ENDPOINT": "http://127.0.0.1:8081/v1",
        name: "",
        "PRIMARY_API_KEY": "route-credential-sentinel",
    }
    resolved = resolve({}, environment, tmp_path, tmp_path, None, library=True)
    record = runner._configuration_record(resolved)
    effective = {**environment, **alias_carriers(environment), **record["environment"]}
    effective = {key: value for key, value in effective.items() if value is not None}
    default = {
        "endpoint": "http://127.0.0.1:8080/v1",
        "model": "base",
        "api_key_env": "PRIMARY_API_KEY",
        "allow_remote": False,
    }

    with pytest.raises(routes.RouteError) as raised:
        routes.resolve(default, environ=effective)
    assert str(raised.value) == base_boolean_settings[name][""]["error"]


@pytest.mark.parametrize("legacy_value", [None, "true"])
def test_empty_positive_telemetry_alias_leaves_legacy_carrier_alone(legacy_value):
    env = {"STATEFRAME_TELEMETRY_EXPORT_ENABLED": ""}
    if legacy_value is not None:
        env["OTEL_SDK_DISABLED"] = legacy_value
    assert alias_carriers(env, {}) == {"STATEFRAME_TELEMETRY_EXPORT_ENABLED": None}


_ENV_ALIAS_VALUES = (None, "", "  ", "true", "false", "TRUE", "1", "0", "garbage")
_ENV_ALIAS_PAIRS = tuple(
    (entry.key, entry.env, old_env)
    for entry in load_config_catalog()
    if entry.env and entry.old_env
    # Route and budget aliases have their own resolvers and regression tests.
    and not entry.env.startswith("STATEFRAME_ROUTE_")
    and entry.key not in REASONING_BUDGET_SETTINGS
    for old_env in entry.old_env
)
_LEGACY_ROUTE_ALIASES = tuple(
    old_env
    for entry in load_config_catalog()
    if entry.env and entry.env.startswith("STATEFRAME_ROUTE_")
    for old_env in entry.old_env
)


@pytest.mark.parametrize("name", _LEGACY_ROUTE_ALIASES)
def test_blank_legacy_route_aliases_inherit_timeout_or_reach_validation(name):
    from stateframe.config import names

    filtered, removed = names._without_blank_env_aliases({name: ""})
    if name.endswith(("_TIMEOUT_S", "_TOP_K")):
        assert filtered == {}
        assert removed == {name}
        assert routes._env_blocks(filtered) == {}
        return
    assert filtered == {name: ""}
    assert name not in removed
    with pytest.raises(routes.RouteError):
        routes._env_blocks(filtered)


def _single_environment_alias_outcome(pairs, side, value, root, *, omit_blank=False):
    """Probe one carrier spelling across the catalog through both resolver paths."""
    from pathlib import Path
    from unittest.mock import patch

    from stateframe.config.resolver import ConfigError, resolve, resolve_for_run

    root = Path(root)
    project, home = root / "project", root / "home"
    settings = project / "settings.toml"
    environment = {"HOME": str(home), "STATEFRAME_HOME": str(home)}
    for _, current_env, legacy_env in pairs:
        name = current_env if side == "current" else legacy_env
        if value is not None and not (omit_blank and isinstance(value, str) and not value.strip()):
            environment[name] = value

    def result_for(resolve_config):
        try:
            result = resolve_config()
        except ConfigError as error:
            return {
                key: {"accepted": False, "error": str(error)}
                for key in {pair[0] for pair in pairs}
            }
        return {
            key: {"accepted": True, "value": result.values[key], "source": result.sources[key]}
            for key in {pair[0] for pair in pairs}
        }

    project.mkdir(exist_ok=True)
    home.mkdir(exist_ok=True)
    settings.write_text("", encoding="utf-8")
    with patch.dict(os.environ, environment, clear=True):
        show = result_for(lambda: resolve({}, os.environ, project, home, None, library=False))

        def resolve_run_start():
            result = resolve_for_run({}, os.environ, project, home, settings, library=False)
            assert result is not None
            return result

        run_start = result_for(resolve_run_start)
    return {"show": show, "run_start": run_start}


def _environment_alias_pair_outcome(key, current_env, legacy_env, current_value, legacy_value,
                                    *, omit_blank=False):
    """Check pair acceptance and its no-config carrier mapping."""
    from unittest.mock import patch

    from stateframe.config import catalog
    from stateframe.config.resolver import ConfigError, alias_carriers

    entry = catalog.by_key()[key]
    environment = {}
    for name, value in ((current_env, current_value), (legacy_env, legacy_value)):
        if value is not None and not (omit_blank and isinstance(value, str) and not value.strip()):
            environment[name] = value
    try:
        with patch.object(catalog, "load", return_value=[entry]):
            carriers = alias_carriers(environment, {})
    except ConfigError as error:
        return {"accepted": False, "error": str(error)}
    effective = {**environment, **carriers}
    return {
        "accepted": True,
        "run_carriers": {
            name: effective[name]
            for name in (current_env, legacy_env)
            if name in effective and effective[name] is not None
        },
    }


def _environment_alias_resolver_outcome(key, current_env, legacy_env, current_value, legacy_value,
                                        root, *, omit_blank=False):
    """Resolve one two-carrier case through config show and run-start paths."""
    from pathlib import Path
    from unittest.mock import patch

    from stateframe.config.resolver import ConfigError, resolve, resolve_for_run

    root = Path(root)
    project, home = root / "project", root / "home"
    settings = project / "settings.toml"
    environment = {"HOME": str(home), "STATEFRAME_HOME": str(home)}
    for name, value in ((current_env, current_value), (legacy_env, legacy_value)):
        if value is not None and not (omit_blank and isinstance(value, str) and not value.strip()):
            environment[name] = value

    project.mkdir(exist_ok=True)
    home.mkdir(exist_ok=True)
    settings.write_text("", encoding="utf-8")

    def resolution(resolve_config):
        try:
            result = resolve_config()
        except ConfigError as error:
            return {"accepted": False, "error": str(error)}
        return {"accepted": True, "value": result.values[key], "source": result.sources[key]}

    with patch.dict(os.environ, environment, clear=True):
        show = resolution(lambda: resolve({}, os.environ, project, home, None, library=False))

        def resolve_run_start():
            result = resolve_for_run({}, os.environ, project, home, settings, library=False)
            assert result is not None
            return result

        run_start = resolution(resolve_run_start)
    return {"show": show, "run_start": run_start}


def _all_blank_environment_alias_resolver_outcome(value, root):
    """Resolve all renamed pairs with both carriers blank in both config paths."""
    from pathlib import Path
    from unittest.mock import patch

    from stateframe.config.resolver import ConfigError, resolve, resolve_for_run

    root = Path(root)
    project, home = root / "project", root / "home"
    settings = project / "settings.toml"
    environment = {"HOME": str(home), "STATEFRAME_HOME": str(home)}
    for _, current_env, legacy_env in _ENV_ALIAS_PAIRS:
        environment[current_env] = value
        environment[legacy_env] = value

    project.mkdir(exist_ok=True)
    home.mkdir(exist_ok=True)
    settings.write_text("", encoding="utf-8")
    keys = {key for key, _, _ in _ENV_ALIAS_PAIRS}

    def resolution(resolve_config):
        try:
            result = resolve_config()
        except ConfigError as error:
            return {key: {"accepted": False, "error": str(error)} for key in keys}
        return {
            key: {"accepted": True, "value": result.values[key], "source": result.sources[key]}
            for key in keys
        }

    with patch.dict(os.environ, environment, clear=True):
        show = resolution(lambda: resolve({}, os.environ, project, home, None, library=False))

        def resolve_run_start():
            result = resolve_for_run({}, os.environ, project, home, settings, library=False)
            assert result is not None
            return result

        run_start = resolution(resolve_run_start)
    return {"show": show, "run_start": run_start}


def _requested_environment_alias_pairs(request):
    includes_all_blank_pair_test = any(
        item.function.__name__ == "test_all_blank_environment_alias_pairs_match_0105_in_both_resolvers"
        for item in request.session.items
    )
    if includes_all_blank_pair_test:
        return _ENV_ALIAS_PAIRS
    selected = {
        item.callspec.params["alias_pair"][2]
        for item in request.session.items
        if item.function.__name__ == "test_environment_alias_matrix_matches_0105"
        and "alias_pair" in item.callspec.params
    }
    if any(
        item.function.__name__ == "test_whitespace_telemetry_pair_resolves_like_0105_in_both_resolvers"
        for item in request.session.items
    ):
        selected.update(
            legacy_env for key, _, legacy_env in _ENV_ALIAS_PAIRS
            if key == "telemetry_export_enabled"
        )
    if any(
        item.function.__name__ == "test_checkpoint_whitespace_current_and_zero_legacy_match_0105_in_both_resolvers"
        for item in request.session.items
    ):
        selected.update(
            legacy_env for key, _, legacy_env in _ENV_ALIAS_PAIRS
            if key == "checkpoint_interval_steps"
        )
    return tuple(pair for pair in _ENV_ALIAS_PAIRS if not selected or pair[2] in selected)


@pytest.fixture(scope="module")
def current_environment_alias_matrix(tmp_path_factory, request):
    pairs = _requested_environment_alias_pairs(request)
    root = tmp_path_factory.mktemp("current-environment-alias-matrix")
    return {
        side: {
            str(index): _single_environment_alias_outcome(pairs, side, value, root)
            for index, value in enumerate(_ENV_ALIAS_VALUES)
        }
        for side in ("current", "legacy")
    }


@pytest.fixture(scope="module")
def base_environment_alias_matrix():
    assert _LEGACY_BEHAVIOR["inputs"]["alias_values"] == list(_ENV_ALIAS_VALUES)
    assert set(map(tuple, _LEGACY_BEHAVIOR["inputs"]["alias_pairs"])) == set(_ENV_ALIAS_PAIRS)
    return _LEGACY_BEHAVIOR["environment_alias_matrix"]


def _current_profile_outcome(key, old):
    """The 0.10.10 shipped profile changed these two limits independently of aliases.

    0.11.12 ships the best clean HERO profile (expected output 16000, was 36000), which
    leaves more of the slot for the prompt, so the derived default prompt budget rises again.
    """
    if not old["accepted"]:
        return old
    if key == "prompt_budget_tokens" and old["source"] == "default":
        assert old["value"] == 33344
        return {**old, "value": 40000}
    if key == "preserve_requirement_occurrences" and old["source"] == "default":
        # The shipped profile turns exact requirement occurrences on (ship-everything-on decision).
        assert old["value"] == "off"
        return {**old, "source": "profile", "value": "on"}
    if key == "request_timeout_seconds":
        # Ambient request caps are not forwarded by the public 0.10.11 runner.
        return {**old, "source": "profile", "value": 5400.0}
    return old


@pytest.mark.parametrize("blank", ["", "  "])
def test_all_blank_environment_alias_pairs_match_0105_in_both_resolvers(
    tmp_path, base_environment_alias_matrix, blank,
):
    actual = _all_blank_environment_alias_resolver_outcome(blank, tmp_path)
    baseline = base_environment_alias_matrix["single"]["current"]["0"]
    for path in ("show", "run_start"):
        for key, outcome in actual[path].items():
            expected = _current_profile_outcome(key, baseline[path][key])
            assert outcome == expected, (
                f"both env carriers for {key}={blank!r} through {path}: "
                f"expected {expected!r}, got {outcome!r}"
            )


def test_whitespace_telemetry_pair_resolves_like_0105_in_both_resolvers(
    tmp_path, base_environment_alias_matrix,
):
    key, current_env, legacy_env = next(
        pair for pair in _ENV_ALIAS_PAIRS if pair[0] == "telemetry_export_enabled"
    )
    case = f"{_ENV_ALIAS_VALUES.index('  ')}:{_ENV_ALIAS_VALUES.index('true')}"
    expected = base_environment_alias_matrix["resolved_pairs"][legacy_env][case]
    actual = _environment_alias_resolver_outcome(
        key, current_env, legacy_env, "  ", "true", tmp_path,
    )
    assert actual == expected


def test_checkpoint_whitespace_current_and_zero_legacy_match_0105_in_both_resolvers(
    tmp_path, base_environment_alias_matrix,
):
    key, current_env, legacy_env = next(
        pair for pair in _ENV_ALIAS_PAIRS if pair[0] == "checkpoint_interval_steps"
    )
    case = f"{_ENV_ALIAS_VALUES.index('  ')}:{_ENV_ALIAS_VALUES.index('0')}"
    expected = base_environment_alias_matrix["resolved_pairs"][legacy_env][case]
    actual = _environment_alias_resolver_outcome(
        key, current_env, legacy_env, "  ", "0", tmp_path,
    )
    assert actual == expected


@pytest.mark.parametrize(
    "alias_pair",
    _ENV_ALIAS_PAIRS,
    ids=lambda item: f"{item[0]}:{item[2]}",
)
def test_environment_alias_matrix_matches_0105(
    tmp_path, base_environment_alias_matrix, current_environment_alias_matrix, alias_pair,
):
    key, current_env, legacy_env = alias_pair
    for current_index, current_value in enumerate(_ENV_ALIAS_VALUES):
        for legacy_index, legacy_value in enumerate(_ENV_ALIAS_VALUES):
            case = f"{current_index}:{legacy_index}"
            expected_pair = base_environment_alias_matrix["pairs"][legacy_env][case]
            actual_pair = _environment_alias_pair_outcome(
                key, current_env, legacy_env, current_value, legacy_value,
            )
            assert actual_pair == expected_pair, (
                f"{current_env}={current_value!r}, {legacy_env}={legacy_value!r}: "
                f"expected 0.10.5 pair outcome {expected_pair!r}, got {actual_pair!r}"
            )
            both_present = current_value is not None and legacy_value is not None
            has_blank_carrier = any(
                value is not None and not value.strip()
                for value in (current_value, legacy_value)
            )
            blank_versus_one = (
                (current_value in ("", "  ") and legacy_value == "1")
                or (legacy_value in ("", "  ") and current_value == "1")
            )
            blank_versus_zero = (
                (current_value in ("", "  ") and legacy_value == "0")
                or (legacy_value in ("", "  ") and current_value == "0")
            )
            if both_present and (
                blank_versus_one
                or blank_versus_zero
                or (key == "telemetry_export_enabled" and has_blank_carrier)
            ):
                expected_resolver_pair = base_environment_alias_matrix[
                    "resolved_pairs"
                ][legacy_env][case]
                expected_resolver_pair = {path: _current_profile_outcome(key, outcome)
                                          for path, outcome in expected_resolver_pair.items()}
                actual_resolver_pair = _environment_alias_resolver_outcome(
                    key, current_env, legacy_env, current_value, legacy_value, tmp_path,
                )
                assert actual_resolver_pair == expected_resolver_pair, (
                    f"{current_env}={current_value!r}, {legacy_env}={legacy_value!r} "
                    f"through both resolvers: expected 0.10.5 "
                    f"{expected_resolver_pair!r}, got {actual_resolver_pair!r}"
                )
            if not expected_pair["accepted"]:
                continue

            if current_value is not None and current_value.strip():
                side, selected_index = "current", current_index
            elif legacy_value is not None and legacy_value.strip():
                side, selected_index = "legacy", legacy_index
            else:
                side, selected_index = "current", 0
            expected_single = base_environment_alias_matrix["single"][side][str(selected_index)]
            actual_single = current_environment_alias_matrix[side][str(selected_index)]
            for path in ("show", "run_start"):
                expected = _current_profile_outcome(key, expected_single[path][key])
                assert expected == actual_single[path][key], (
                    f"{current_env}={current_value!r}, {legacy_env}={legacy_value!r} "
                    f"via {path}: expected {expected!r}, "
                    f"got {actual_single[path][key]!r}"
                )


@dataclass(frozen=True)
class Entry:
    key: str
    env: str | None
    cli: str | None = None
    type: str = "string"
    choices: object = ()
    default: object = None
    project_safe: bool = True
    reason: str = ""
    section: int = 1
    old_env: tuple[str, ...] = ()
    old_cli: tuple[str, ...] = ()


ENTRIES = [
    Entry("endpoint", "STATEFRAME_ENDPOINT", "--endpoint", project_safe=False,
          reason="controls where source is sent"),
    Entry("model", "STATEFRAME_MODEL", "--model", default="local"),
    Entry("api_key_env", None, "--api-key-env", project_safe=False),
    Entry("api_key", "FIXTURE_API_KEY", project_safe=False),
    Entry("model_profile", "STATEFRAME_MODEL_PROFILE", type="enum", choices=("small", "large"),
          default="small"),
    Entry("profile_green_menu", "STATEFRAME_PROFILE_GREEN_MENU", type="bool", default=False),
    Entry("max_turns", "STATEFRAME_MAX_TURNS", "--max-turns", "int", default=10,
          section=2, old_env=("REACT_STEPS",), old_cli=("--steps",)),
    Entry("context.tokens", "STATEFRAME_CONTEXT_TOKENS", type="int", default=65536, section=3),
    Entry("parallel_max", "STATEFRAME_PARALLEL_MAX_CONCURRENCY", "--parallel-max",
          "int", {"min": 1, "max": 8}, 2, section=8),
    Entry("prompt_cache", "STATEFRAME_PROMPT_CACHE", type="bool", default=False, section=4),
    Entry("sandbox", None, "--shell-sandbox", "enum", ("on", "off"), "on",
          project_safe=False, section=13),
    Entry("shell", None, "--shell", "enum", ("off", "standard", "unrestricted"), "standard",
          project_safe=False, section=5),
    Entry("web", None, "--web", "bool", default=False, project_safe=False, section=5),
]


def _alias_checks(env, flags):
    for entry in ENTRIES:
        for layer, name, old_names in ((env, entry.env, entry.old_env), (flags, entry.cli, entry.old_cli)):
            for old in old_names:
                if old in layer and name in layer and str(layer[old]) != str(layer[name]):
                    raise ConfigError(f"{name} conflicts with {old}")


@pytest.fixture
def catalog_stubs(monkeypatch):
    catalog = ModuleType("stateframe.config.catalog")
    catalog.load = lambda: ENTRIES
    catalog.by_key = lambda: {entry.key: entry for entry in ENTRIES}
    catalog.by_env = lambda name: next((entry for entry in ENTRIES if name in (entry.env, *entry.old_env)), None)
    catalog.key_aliases = lambda: {}
    names = ModuleType("stateframe.config.names")
    names.check_aliases = _alias_checks
    names.canonical_key = lambda name: (name, False)
    names.canonical_env = lambda name: next(((entry.env, True) for entry in ENTRIES
                                             if name in entry.old_env), (name, False))
    names.canonical_cli = lambda name: next(((entry.cli, True) for entry in ENTRIES
                                             if name in entry.old_cli), (name, False))
    def without_blank_env_aliases(env):
        aliases = {
            name for entry in ENTRIES if entry.env and entry.old_env
            for name in (entry.env, *entry.old_env) if name
        }
        removed = {
            name for name in aliases
            if name in env and isinstance(env[name], str) and not env[name].strip()
        }
        return {name: value for name, value in env.items() if name not in removed}, removed

    names._without_blank_env_aliases = without_blank_env_aliases
    for module in (catalog, names):
        monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setattr(config, module.__name__.rsplit(".", 1)[1], module, raising=False)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def locations(tmp_path):
    project = tmp_path / "repo"
    home = tmp_path / "home"
    return project, home, home / ".config" / "stateframe" / "config.toml", project / "stateframe.toml"


@pytest.mark.usefixtures("catalog_stubs")
@pytest.mark.parametrize(("layer", "expected", "source"), [
    (0, 10, "default"), (1, 11, "profile"), (2, 12, "user"), (3, 13, "project"),
    (4, 14, "config"), (5, 15, "env"), (6, 16, "cli"),
])
def test_precedence_matrix(monkeypatch, locations, layer, expected, source):
    project, home, user, local = locations
    monkeypatch.setattr(profiles, "profile_switches", lambda *_: {"REACT_STEPS": "11"} if layer else {})
    if layer >= 2:
        _write(user, "[limits]\nmax_turns = 12\n").chmod(0o600)
    if layer >= 3:
        _write(local, "max_turns = 13\n")
    explicit = _write(project / "explicit.toml", "max_turns = 14\n") if layer >= 4 else None
    env = {"STATEFRAME_MAX_TURNS": "15"} if layer >= 5 else {}
    flags = {"--max-turns": 16} if layer >= 6 else {}
    result = resolve(flags, env, project, home, explicit)
    assert (result.values["max_turns"], result.sources["max_turns"]) == (expected, source)


@pytest.mark.usefixtures("catalog_stubs")
def test_project_restrictions_apply_even_when_cli_wins(locations):
    project, home, _, local = locations
    _write(local, '# untrusted\nendpoint = "https://example.invalid/v1"\n')
    with pytest.raises(ConfigError, match=r"stateframe\.toml:2: endpoint.*controls where source is sent"):
        resolve({"--endpoint": "http://127.0.0.1:8080"}, {}, project, home, None)


@pytest.mark.usefixtures("catalog_stubs")
def test_model_profile_supplies_defaults_below_project_values(locations):
    project, home, _, local = locations
    env = {"STATEFRAME_MODEL_PROFILE": "large"}
    result = resolve({}, env, project, home, None)
    assert (result.values["profile_green_menu"], result.sources["profile_green_menu"]) == (True, "profile")
    _write(local, "profile_green_menu = false\n")
    result = resolve({}, env, project, home, None)
    assert (result.values["profile_green_menu"], result.sources["profile_green_menu"]) == (False, "project")


@pytest.mark.usefixtures("catalog_stubs")
def test_section_can_share_name_with_a_setting(locations):
    project, home, _, local = locations
    _write(local, '[model]\nmodel = "custom-model"\n')
    result = resolve({}, {}, project, home, None)
    assert result.values["model"] == "custom-model"


@pytest.mark.usefixtures("catalog_stubs")
@pytest.mark.parametrize(("content", "line_and_message"), [
    ("# comment\nmax_turn = 4\n", r":2: max_turn.*max_turns"),
    ("[context]\ntokens = true\n", r":2: context.tokens: expected int"),
    ("max_turns = 4\nmax_turns = 8\n", r":2: duplicate key.*max_turns"),
    ("max_turns = 4\n[limits]\nmax_turns = 8\n", r":3: max_turns: duplicate key"),
    ("[limits\nmax_turns = 8\n", r":1: Expected"),
    ("model = 'unterminated", r":1: Expected|:1: Unterminated"),
    ("parallel_max = 12\n", r":1: parallel_max: out of range"),
    ("max_turns = -1\n", r":1: max_turns: out of range"),
    ('model = """\n[limits]\nmax_turns = 3\n"""\nmax_turns = "bad"\n',
     r":5: max_turns: expected int"),
    ('model = "${OTHER}"\n', r":1: model:.*without interpolation"),
    ('includes = ["another.toml"]\n', r":1: includes: unknown setting"),
])
def test_config_errors_report_source_line_and_setting(locations, content, line_and_message):
    project, home, _, local = locations
    _write(local, content)
    with pytest.raises(ConfigError, match=rf"stateframe\.toml{line_and_message}"):
        resolve({}, {}, project, home, None)


@pytest.mark.parametrize("section,key,value", [
    ("checks", "spec_obligations", "false"),
    ("checks", "spec_obligations", "true"),
    ("experimental", "estimate_planning_evidence_value", "true"),
    ("model", "plan_observation_reasoning_budget_tokens", "-1"),
    ("speed", "design_call", '"on"'),
    ("speed", "design_call_prompt", '"Plan before editing"'),
    ("speed", "jit_clauses", '"off"'),
    ("speed", "jit_clauses_bytes", "12000"),
    ("speed", "jit_clauses_timing", '"before"'),
    ("speed", "jit_coverage", '"on"'),
    ("speed", "jit_untouched", '"off"'),
])
def test_retired_operator_file_settings_are_diagnosed_without_entering_the_run(
        tmp_path, capsys, section, key, value):
    path = _write(tmp_path / "operator.toml", f"[{section}]\n{key} = {value}\n")
    result = resolve({}, {}, tmp_path, tmp_path, path)
    assert key not in result.values and key not in result.sources
    assert f"{section}.{key} is retired and ignored" in capsys.readouterr().err


@pytest.mark.parametrize("text,rule", [
    ('[speed]\njit_clauses_timing = "always"\n', "bad_choice"),
    ('[speed]\njit_clauses_bytes = "12000"\n', "wrong_type"),
    ('[experimental]\njit_coverage = "on"\n', "wrong_section"),
    ("[checks]\nspec_obligations = 3\n", "wrong_type"),
    ("[checks]\nspec_obligatons = false\n", "unknown_key"),
    ("[model]\nspec_obligations = true\n", "wrong_section"),
    ("spec_obligations = true\n[checks]\nspec_obligations = false\n", "duplicate_key"),
    ("[model]\nplan_observation_reasoning_budget_tokens = -2\n", "out_of_range"),
])
def test_retired_operator_keys_preserve_strict_file_validation(tmp_path, text, rule):
    path = _write(tmp_path / "operator.toml", text)
    with pytest.raises(ConfigError) as error:
        resolve({}, {}, tmp_path, tmp_path, path)
    assert error.value.rule == rule


def test_retired_operator_key_is_still_forbidden_in_project_file(locations):
    project, home, _, local = locations
    _write(local, "[checks]\nspec_obligations = true\n")
    with pytest.raises(ConfigError) as error:
        resolve({}, {}, project, home, None)
    assert error.value.rule == "not_project_safe"


@pytest.mark.usefixtures("catalog_stubs")
def test_invalid_file_encoding_and_missing_explicit_path(locations):
    project, home, _, local = locations
    project.mkdir()
    local.write_bytes(b"# comment\n\xff")
    with pytest.raises(ConfigError, match=r"stateframe\.toml:2:.*UTF-8"):
        resolve({}, {}, project, home, None)
    local.unlink()
    with pytest.raises(ConfigError, match=r"missing\.toml:1:.*does not exist"):
        resolve({}, {}, project, home, Path("missing.toml"))


@pytest.mark.usefixtures("catalog_stubs")
def test_library_does_not_open_user_config_until_requested(locations):
    project, home, user, local = locations
    _write(user, "max_turns = 3\n").chmod(0o666)
    _write(local, "max_turns = 8\n")
    assert resolve({}, {}, project, home, None, library=True).values["max_turns"] == 8
    with pytest.raises(ConfigError, match=r"config\.toml:1:.*writable only by its owner"):
        resolve({}, {}, project, home, None)
    user.chmod(0o600)
    assert resolve({}, {}, project, home, None).values["max_turns"] == 8


@pytest.mark.usefixtures("catalog_stubs")
def test_project_config_rejects_symlinks_and_special_files(locations):
    project, home, user, local = locations
    _write(user, "max_turns = 8\n").chmod(0o600)
    project.mkdir()
    local.symlink_to(user)
    with pytest.raises(ConfigError, match=r"stateframe\.toml:1: cannot open"):
        resolve({}, {}, project, home, None)
    local.unlink()
    os.mkfifo(local)
    with pytest.raises(ConfigError, match=r"stateframe\.toml:1:.*regular file"):
        resolve({}, {}, project, home, None)


@pytest.mark.usefixtures("catalog_stubs")
def test_credentials_are_references_and_run_record_redacts(locations):
    project, home, _, _ = locations
    explicit = _write(project / "explicit.toml", 'api_key_env = "FIXTURE_API_KEY"\n')
    env = {"FIXTURE_API_KEY": "test-credential"}
    resolved = resolve({}, env, project, home, explicit)
    record = run_record(resolved, {"FIXTURE_API_KEY"})
    assert record["values"]["api_key"] == "[redacted]"
    assert record["values"]["api_key_env"] == "FIXTURE_API_KEY"
    assert "test-credential" not in json.dumps(record)
    for content, error in (
        ('api_key = "test-credential"\n', "names an environment variable"),
        ('api_key_env = "test-credential"\n', "expected an environment variable name"),
        ('endpoint = "https://example.invalid/?key=test-credential"\n', "credentials must come"),
    ):
        _write(explicit, content)
        with pytest.raises(ConfigError, match=error) as caught:
            resolve({}, {}, project, home, explicit)
        assert "test-credential" not in str(caught.value)


_OTEL_CLIENT_KEYS = (
    ("OTEL_EXPORTER_OTLP_CLIENT_KEY", "telemetry_export_client_key"),
    ("OTEL_EXPORTER_OTLP_LOGS_CLIENT_KEY", "telemetry_export_logs_client_key"),
    ("OTEL_EXPORTER_OTLP_TRACES_CLIENT_KEY", "telemetry_trace_client_key"),
)


@pytest.mark.parametrize(("name", "key"), _OTEL_CLIENT_KEYS)
def test_otel_client_keys_are_redacted_from_run_configuration(locations, name, key):
    project, home, _, _ = locations
    secret = "telemetry-private-key-material"
    resolved = resolve({}, {name: secret}, project, home, None)

    record = runner._configuration_record(resolved)

    assert record["values"][key] == "[redacted]"
    assert name not in record["environment"]
    assert secret not in json.dumps(record)


@pytest.mark.parametrize("value", (None, ""), ids=("unset", "empty"))
def test_unconfigured_otel_client_keys_keep_value_in_run_configuration(locations, value):
    project, home, _, _ = locations
    env = {name: value for name, _ in _OTEL_CLIENT_KEYS} if value is not None else {}
    resolved = resolve({}, env, project, home, None)

    record = runner._configuration_record(resolved)

    keys = [key for _, key in _OTEL_CLIENT_KEYS]
    assert {key: record["values"][key] for key in keys} == dict.fromkeys(keys, value)


@pytest.mark.usefixtures("catalog_stubs")
def test_resolver_accepts_legacy_carrier_and_refuses_conflicting_aliases(locations):
    project, home, _, _ = locations
    result = resolve({}, {"REACT_STEPS": "4"}, project, home, None)
    assert result.values["max_turns"] == 4
    assert run_record(result, {"REACT_STEPS"})["environment"]["REACT_STEPS"] == "4"
    with pytest.raises(ConfigError, match="STATEFRAME_MAX_TURNS conflicts with REACT_STEPS"):
        resolve({}, {"REACT_STEPS": "4", "STATEFRAME_MAX_TURNS": "5"}, project, home, None)
    with pytest.raises(ConfigError, match="--max-turns conflicts with --steps"):
        resolve({"--steps": "4", "max_turns": 5}, {}, project, home, None)


def test_no_config_run_does_not_require_catalog(locations):
    project, home, _, _ = locations
    assert resolve_for_run({}, {}, project, home, None, library=False) is None


def test_operator_file_accepts_mutations_in_legacy_section(locations):
    project, home, _, _ = locations
    path = _write(project / "operator.toml", '[tools]\nmutations = "prebuilt"\n')
    result = resolve({}, {}, project, home, path)
    assert (result.values["mutations"], result.sources["mutations"]) == ("prebuilt", "config")

    _write(path, path.read_text() + '[editing]\nmutations = "authored"\n')
    with pytest.raises(ConfigError, match=r":4: mutations: duplicate key"):
        resolve({}, {}, project, home, path)


@pytest.mark.parametrize(("setting", "value"), [
    ("shell_network", '"full"'), ("shell", '"unrestricted"'),
    ("shell_allow", '["python3"]'), ("shell_read", '["/tmp"]'),
])
def test_operator_file_cannot_widen_library_shell_settings(monkeypatch, locations, setting, value):
    project, _, _, _ = locations
    path = _write(project / "operator.toml", f"{setting} = {value}\n")
    monkeypatch.setattr(runner, "_start_run", lambda options, _printer: options.tool_settings)
    options = runner.RunOptions(project, "check", runner.Endpoint("http://127.0.0.1:8080", "local"),
                                config_path=path)
    if setting in {"shell_allow", "shell_read"}:
        with pytest.raises(ConfigError, match=rf":1: {setting}: .*explicit command-line grant"):
            runner.run(options)
    else:
        assert runner.run(options) == options.tool_settings


@pytest.mark.usefixtures("catalog_stubs")
def test_cli_file_supplies_required_model_settings_and_cannot_grant_host_access(
    monkeypatch, locations, capsys,
):
    project, home, _, _ = locations
    monkeypatch.setattr(cli, "safe_home", lambda: home)
    monkeypatch.delenv("STATEFRAME_MODEL", raising=False)
    monkeypatch.delenv("STATEFRAME_ENDPOINT", raising=False)
    monkeypatch.delenv("STATEFRAME_CONTEXT_TOKENS", raising=False)
    explicit = _write(project / "explicit.toml", """
endpoint = "http://127.0.0.1:8080/v1"
model = "from-file"
max_turns = 33
context.tokens = 65536
web = true
""")
    captured = {}

    def start(options, _printer):
        captured.update(model=options.endpoint.model, max_turns=options.max_turns,
                        context=os.environ["STATEFRAME_CONTEXT_TOKENS"],
                        web=options.tool_settings.web, record=options._configuration)
        return {"exit_code": 0}

    monkeypatch.setattr(runner, "_start_run", start)
    args = ["run", "--task", "check", "--repo", str(project), "--config", str(explicit), "--json"]
    assert cli.main([*args, "--max-turns=5", "--no-web"]) == 0
    assert (captured["model"], captured["max_turns"], captured["context"]) == ("from-file", 5, "65536")
    assert captured["record"]["sources"]["max_turns"] == "cli"
    assert captured["web"] is False
    assert captured["record"]["sources"]["web"] == "cli"
    assert "STATEFRAME_CONTEXT_TOKENS" not in os.environ
    with explicit.open("a") as out:
        out.write('sandbox = "off"\n')
    assert cli.main(args) == 2
    assert "requires an explicit command-line grant" in capsys.readouterr().out
    explicit.write_text(explicit.read_text().replace('sandbox = "off"', 'shell = "unrestricted"'))
    assert cli.main([*args, "--shell-sandbox=off"]) == 2
    assert "--shell unrestricted must be supplied on the command line" in capsys.readouterr().out
    explicit.write_text('endpoint = "http://127.0.0.1:8080/v1"\ncontext.tokens = 65536\n')
    assert cli.main(args) == 0
    assert captured["model"] == "local"
    assert captured["record"]["sources"]["model"] == "default"


@pytest.mark.parametrize("settings", ("starting_file", "project_instructions", "both"))
def test_run_config_starting_file_and_project_instructions_reach_dispatch(
    monkeypatch, locations, settings,
):
    project, home, _, _ = locations
    instructions = _write(project / "instructions.md", "Use the project conventions.\n")
    config_lines = [
        'endpoint = "http://127.0.0.1:8080/v1"',
        'model = "from-file"',
    ]
    if settings in {"starting_file", "both"}:
        config_lines.append('starting_file = "src/stateframe/cli.py"')
    if settings in {"project_instructions", "both"}:
        config_lines.append(f"project_instructions = {json.dumps(instructions.name)}")
    explicit = _write(project / "explicit.toml", "\n".join(config_lines) + "\n")
    monkeypatch.chdir(project)
    monkeypatch.setattr(cli, "safe_home", lambda: home)
    dispatched = []

    def start(options, _printer):
        dispatched.append(options)
        return {"exit_code": 0}

    monkeypatch.setattr(runner, "_start_run", start)

    assert cli.main([
        "run", "--task", "check", "--repo", str(project), "--config", str(explicit), "--json",
    ]) == 0

    assert len(dispatched) == 1
    options = dispatched[0]
    if settings in {"starting_file", "both"}:
        assert options.target == "src/stateframe/cli.py"
    if settings in {"project_instructions", "both"}:
        assert options.instructions == str(instructions.resolve())


@pytest.mark.parametrize(("setting", "flags", "expected"), [
    ('project_instructions = "auto"\n', (), "AGENTS.md"),
    ("# Use default settings.\n", (), None),
    ('project_instructions = "auto"\n', ("--no-instructions",), None),
], ids=["auto", "default", "cli-override"])
def test_toml_project_instruction_modes_use_the_existing_lookup(monkeypatch, locations, setting, flags, expected):
    from stateframe import instructions

    project, home, _, _ = locations
    _write(project / "AGENTS.md", "Use the project conventions.\n")
    settings = _write(project.parent / "operator.toml", setting)
    monkeypatch.setattr(cli, "safe_home", lambda: home)
    observed = []

    def start(active, _printer):
        assert active.instructions == ("auto" if expected else "off")
        record = instructions.resolve(active.repo, None, discover=active.instructions == "auto")
        observed.append(record["source"] if record else None)
        return {"exit_code": 0}

    monkeypatch.setattr(runner, "_start_run", start)
    assert cli.main(["run", "--repo", str(project), "--task", "check", "--json", "--config", str(settings),
                     "--model", "mock", "--profile", "r2hc3", "--endpoint", "http://127.0.0.1:8080/v1", *flags]) == 0
    assert observed == [expected]


@pytest.mark.parametrize("placeholder", [" ", "env", " ENV "])
def test_ambient_frame_ceiling_placeholders_keep_the_file_value(locations, placeholder):
    project, home, _, _ = locations
    key = "frame_selection_ceiling_tokens"
    explicit = _write(project.parent / "operator.toml", f"[context]\n{key} = 20000\n")
    resolved = resolve_for_run({}, {runner.FRAME_CEILING_ENV: placeholder}, project, home, explicit, library=False)
    assert resolved is not None
    assert resolved.values[key] == 20000 and resolved.sources[key] == "config"


def test_configured_frame_selection_ceiling_keeps_the_ordinary_prompt_budget(locations):
    project, home, _, _ = locations
    explicit = _write(project.parent / "operator.toml", (
        "[context]\nframe_selection_ceiling_tokens = 20000\nsource_evidence_enabled = false\n"
    ))
    resolved = resolve_for_run({}, {}, project, home, explicit, library=False)
    assert resolved is not None
    record = runner._configuration_record(resolved)
    assert record["environment"][runner.FRAME_CEILING_ENV] == "20000"
    profile = profiles.load(profiles.LOCAL)
    context, budget, _, sizing = runner.resolve_context(profile, environment=record["environment"])
    assert (context, budget) == (65536, 33344)
    assert all(name not in sizing for name in runner.HERO_SIZING_ENV)


@pytest.mark.usefixtures("catalog_stubs")
def test_library_run_and_resume_use_original_carriers_after_config_change(monkeypatch, locations, capsys):
    project, home, user, local = locations
    _write(user, "context.tokens = 40000\n")
    _write(local, "context.tokens = 65536\n")
    monkeypatch.setattr(runner, "safe_home", lambda: home)
    monkeypatch.setenv("STATEFRAME_CONTEXT_TOKENS", "73728")
    run_dir = project.parent / "run"
    options = runner.RunOptions(project, "check", runner.Endpoint("http://127.0.0.1:8080", "local"),
                                run_dir=run_dir, config_path=_write(project / "explicit.toml", ""))

    def start(active, _printer):
        assert os.environ["STATEFRAME_CONTEXT_TOKENS"] == "73728"
        assert runner._configured_profile(active)["STATEFRAME_CONTEXT_TOKENS"] == "73728"
        assert str(user) not in active._configuration["files"]
        return active._configuration

    monkeypatch.setattr(runner, "_start_run", start)
    record = runner.run(options)
    assert record["sources"]["context.tokens"] == "env"
    _write(run_dir / "spec.json", json.dumps({"configuration": record}))
    _write(local, "invalid at this point [\n")
    monkeypatch.setenv("STATEFRAME_CONTEXT_TOKENS", "50000")

    def resume(checked_run_dir, *, _recorded_spec, _sizes_today):
        assert isinstance(_sizes_today, dict)
        assert checked_run_dir == run_dir
        assert os.environ["STATEFRAME_CONTEXT_TOKENS"] == "73728"
        assert _recorded_spec["configuration"] == record
        return {"resumed": True}

    assert runner._restore_run_configuration(resume)(run_dir) == {"resumed": True}
    assert f"configuration file changed: {local}" in capsys.readouterr().err
    assert os.environ["STATEFRAME_CONTEXT_TOKENS"] == "50000"


@pytest.mark.parametrize("change", ["edit-before-start", "edit-before-resume", "delete-before-resume"])
def test_configured_run_uses_one_switch_profile_snapshot(monkeypatch, locations, capsys, change):
    project, _, _, _ = locations
    profile = project / "operator.json"
    monkeypatch.chdir(project.parent)

    def write_profile(temperature):
        _write(profile, json.dumps({
            "schema": "stateframe-product-profile/1",
            "switches": {**profiles.load(profiles.LOCAL), "REACT_TEMP": str(temperature)},
            "routes": {"roles": {"read": {"temperature": temperature}}},
        }))

    write_profile(0.5)
    settings = _write(project / "operator.toml", 'switch_profile = "repo/operator.json"\n')
    endpoint = runner.Endpoint("http://localhost", "test")
    options = runner.RunOptions(project, "check", endpoint, config_path=settings)

    def verify(active):
        assert runner._configured_profile(active)["REACT_TEMP"] == "0.5"
        assert runner._resolve_routes(active).roles["read"]["temperature"] == 0.5

    def start(active, _printer):
        if change == "edit-before-start":
            write_profile(0.75)
        verify(active)
        return active._configuration

    monkeypatch.setattr(runner, "_start_run", start)
    record = runner.run(options)
    run_dir = project.parent / "run"
    _write(run_dir / "spec.json", json.dumps({"configuration": record}))
    if change == "delete-before-resume":
        profile.unlink()
    else:
        write_profile(0.75)

    def resume(_run_dir, *, _recorded_spec, _sizes_today):
        assert isinstance(_sizes_today, dict)
        active = runner.RunOptions(project, "check", endpoint, profile="repo/operator.json")
        active._configuration = _recorded_spec["configuration"]
        verify(active)

    runner._restore_run_configuration(resume)(run_dir)
    assert f"configuration file changed: {profile}" in capsys.readouterr().err


@pytest.mark.host_sandbox
@pytest.mark.usefixtures("catalog_stubs")
def test_resume_real_run_after_configuration_changes(tmp_path, monkeypatch, capsys):
    repo, run = tmp_path / "repo", tmp_path / "run"
    shutil.copytree(ROOT / "examples" / "discount_bug", repo)
    local = _write(repo / "stateframe.toml", "context.tokens = 65536\n")
    monkeypatch.delenv("STATEFRAME_CONTEXT_TOKENS", raising=False)
    monkeypatch.delenv("STATEFRAME_PROMPT_BUDGET", raising=False)
    document = json.loads((ROOT / "examples" / "discount_bug.script.json").read_text())
    script = Script(document)
    server = serve(script)
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        options = runner.RunOptions(repo, "Fix the pricing code so the tests pass.",
                                    runner.Endpoint(endpoint, "scripted"), max_turns=1,
                                    run_dir=run, test_python=sys.executable, quiet=True,
                                    config_path=_write(repo / "explicit.toml", ""))
        stopped = runner.run(options)
        assert stopped["runtime_outcome"] == "budget_stop"
        initial = json.loads((run / "spec.json").read_bytes())["configuration"]
        assert initial["sources"]["context.tokens"] == "project"
        assert initial["environment"]["STATEFRAME_CONTEXT_TOKENS"] == "65536"

        # Raising the step limit starts a new live attempt. The original file
        # can be invalid and the current environment can disagree with it.
        _write(local, "context.tokens = [\n")
        monkeypatch.setenv("STATEFRAME_CONTEXT_TOKENS", "50000")
        with script.lock:
            script.position = 0
            script._states = ["pending"] * len(script.steps)
        resumed = runner.resume_run(run, max_turns=16, quiet=True)
        assert resumed["exit_code"] == 0
        script.assert_consumed()
        spec = json.loads((run / "spec.json").read_bytes())
        assert spec["configuration"] == initial
        assert spec["environment"]["STATEFRAME_CONTEXT_TOKENS"] == "65536"
        assert "configuration file changed" in capsys.readouterr().err
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("release", [
    "5df660b04c99789341d6e3b1704b05469c685851",
    "90481cde0a4a1bb9a77dcd044704e012c6a1c3c6",
    pytest.param(None, id="current-engine"),
])
def test_resume_requires_original_engine_for_pre_config_specs(tmp_path, tmp_path_factory, release):
    from stateframe import resume

    baseline = pinned_tree(release, tmp_path_factory) if release else ROOT
    environment = {**os.environ, "PYTHONPATH": str(baseline / "src")}
    read_source = ("import json; from stateframe.profiles import engine_source_summary; "
                   "print(json.dumps(engine_source_summary()))")
    source = subprocess.check_output(
        [sys.executable, "-c", read_source], env=environment, cwd=tmp_path,
    )
    run = tmp_path / "run"
    parent = run / "parent"
    parent.mkdir(parents=True)
    spec = {"schema": "stateframe-run/1", "repo": str(tmp_path), "parent_snapshot": str(parent),
            "chat_url": "http://localhost/v1/chat/completions", "model": "test", "max_turns": 10,
            "environment": {}, "engine_source": json.loads(source), "public_row": {}}
    (run / "spec.json").write_text(json.dumps(spec))
    if release is None:
        assert resume.assess(run)["spec"] == spec
        return

    # Prove each historical spec is valid on its own engine before checking the refusal.
    assess = ("import json, sys; from pathlib import Path; from stateframe import resume; "
              "print(json.dumps(resume.assess(Path(sys.argv[1]))['spec']))")
    original = subprocess.check_output(
        [sys.executable, "-c", assess, str(run)], env=environment, cwd=tmp_path,
    )
    assert json.loads(original) == spec
    assert spec["engine_source"]["shipped_hash"] != profiles.engine_source_summary()["shipped_hash"]
    with pytest.raises(resume.ResumeRefused, match="needs the release that started it"):
        resume.assess(run)


def test_empty_file_accepts_the_shipped_profile(locations):
    project, home, _, local = locations
    _write(local, "")
    result = resolve({}, {}, project, home, None)
    assert result.values["challenge_budget"] == 3


@pytest.mark.parametrize("source", ["user", "explicit", "project"])
def test_config_file_cannot_enable_web(monkeypatch, locations, capsys, source):
    project, home, user, local = locations
    monkeypatch.setattr(cli, "safe_home", lambda: home)
    operator = project / "operator.toml"
    path = _write({"user": user, "explicit": operator, "project": local}[source], "web = true\n")
    if source == "user":
        path.chmod(0o600)
    grants = []
    monkeypatch.setattr(runner, "_start_run", lambda options, _: (
        grants.append(options.tool_settings.web) or {"exit_code": 0}))
    args = ["run", "--repo", str(project), "--task", "Inspect the project.", "--json",
            "--profile", "r2hc3", "--endpoint", "http://localhost/v1", "--model", "test"]
    if source == "explicit":
        args += ["--config", str(operator)]
    if source == "project":
        assert cli.main(args) == 2
        assert f"{path}:1: web: forbidden in project configuration" in capsys.readouterr().out
        assert grants == []
    else:
        assert cli.main(args) == 0
        assert grants == [False]
        assert cli.main([*args, "--web"]) == 0
        assert grants == [False, True]


def test_cli_only_settings_can_be_loaded_from_toml(locations):
    project, home, _, local = locations
    _write(local, "max_turns = 5\n")
    result = resolve({}, {}, project, home, None)
    assert result.values["max_turns"] == 5
    assert result.sources["max_turns"] == "project"


@pytest.mark.parametrize("source", ["user", "config"])
def test_internal_keys_are_forbidden_in_operator_files(monkeypatch, locations, source):
    monkeypatch.setattr(profiles, "load", lambda name: {})
    project, home, user, _ = locations
    path = user if source == "user" else project / "explicit.toml"
    _write(path, 'run_dir = "/tmp/another-run"\n').chmod(0o600)
    with pytest.raises(ConfigError, match=r":1: run_dir:.*internal"):
        resolve({}, {}, project, home, path if source == "config" else None)


def test_parallel_concurrency_has_same_positive_bound_as_run(monkeypatch, locations):
    monkeypatch.setattr(profiles, "load", lambda name: {})
    project, home, _, local = locations
    _write(local, "[parallel]\nparallel_max_concurrency = 0\n")
    with pytest.raises(ConfigError, match=r"stateframe\.toml:2: parallel_max_concurrency: out of range"):
        resolve({}, {}, project, home, None)


def test_library_run_does_not_read_project_file_without_opt_in(monkeypatch, locations):
    project, _, _, local = locations
    _write(local, "invalid syntax [\n")
    monkeypatch.setattr(runner, "_start_run", lambda options, printer: options._configuration)
    assert runner.run(runner.RunOptions(project, "check", runner.Endpoint("http://localhost", "test"))) is None


def test_concurrent_library_runs_resolve_their_own_file(monkeypatch, locations):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    project, _, _, _ = locations
    monkeypatch.setattr(profiles, "load", lambda name: {})
    monkeypatch.delenv("STATEFRAME_ENDPOINT_MAX_JSON_BYTES", raising=False)
    from stateframe.config.catalog import by_env
    key = by_env("STATEFRAME_ENDPOINT_MAX_JSON_BYTES").key
    first = _write(project / "first.toml", f"{key} = 1000\n")
    second = _write(project / "second.toml", f"{key} = 2000\n")
    first_active, second_called, finish_first = Event(), Event(), Event()
    endpoint = runner.Endpoint("http://localhost", "test")

    def start(options, printer):
        if options.config_path == first:
            first_active.set()
            assert finish_first.wait(10)
        return options._configuration["environment"]["STATEFRAME_ENDPOINT_MAX_JSON_BYTES"]

    def run_second():
        second_called.set()
        return runner.run(runner.RunOptions(project, "check", endpoint, config_path=second))

    monkeypatch.setattr(runner, "_start_run", start)
    with ThreadPoolExecutor(max_workers=2) as pool:
        one = pool.submit(runner.run, runner.RunOptions(project, "check", endpoint, config_path=first))
        try:
            if not first_active.wait(2):
                one.result(timeout=1)
            two = pool.submit(run_second)
            assert second_called.wait(2)
            # Let the competing run get through resolution if there is no isolation.
            from concurrent.futures import TimeoutError
            try:
                two.result(timeout=0.2)
            except TimeoutError:
                pass
        finally:
            finish_first.set()
        assert one.result() == "1000"
        assert two.result() == "2000"
    assert "STATEFRAME_ENDPOINT_MAX_JSON_BYTES" not in os.environ


@pytest.mark.host_sandbox
@pytest.mark.parametrize("route_override", [False, True], ids=["file-change", "route-override"])
def test_shipped_configuration_resumes_replay_with_unchanged_turn_limit(
    tmp_path, monkeypatch, capsys, route_override,
):
    import signal
    import threading
    import time

    from stateframe.scripted_endpoint import ScriptStepUnavailable

    repo, run = tmp_path / "repo", tmp_path / "run"
    shutil.copytree(ROOT / "examples" / "discount_bug", repo)
    settings = _write(tmp_path / "settings.toml", "context_tokens = 65536\n")
    profile = tmp_path / "operator.json"
    route_flags = []
    if route_override:
        _write(settings, "context_tokens = 65536\nroute_read_temperature = 0.3\n")
        route_flags = ["--route", "read.temperature=0.6"]
        local_profile = ["--profile", "r2hc3"]
    else:
        local_profile = []  # the settings file's own switch_profile selects the profile
        shutil.copyfile(profiles.profile_path(profiles.LOCAL), profile)
        _write(settings, f"context_tokens = 65536\nswitch_profile = {json.dumps(str(profile))}\n")
    monkeypatch.delenv("STATEFRAME_ROUTE_READ_TEMPERATURE", raising=False)
    monkeypatch.delenv("STATEFRAME_CONTEXT_TOKENS", raising=False)
    monkeypatch.setenv("STATEFRAME_CHECKPOINT", "off")
    document = json.loads((ROOT / "examples" / "discount_bug.script.json").read_text())

    pending, release = threading.Event(), threading.Event()

    class InterruptedScript(Script):
        def next_call(self, offered):
            if self.position == 1 and not release.is_set():
                pending.set()
                release.wait(360)
                raise ScriptStepUnavailable("interrupted after the first exchange")
            return super().next_call(offered)

    script = InterruptedScript(document)
    server = serve(script)
    process = None
    home = tmp_path / "home"
    home.mkdir()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1"
        process = subprocess.Popen(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", "Fix the pricing code so the tests pass.", *local_profile, "--endpoint", endpoint,
             "--model", "scripted", "--max-turns", "16", "--run-dir", str(run), "--config",
             str(settings), "--test-python", sys.executable, "--quiet", *route_flags],
            env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "HOME": str(home)},
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        deadline = time.monotonic() + 360
        while not pending.wait(0.2):
            if process.poll() is not None:
                pytest.fail("run stopped before recording a pending request:\n" + "".join(process.communicate()))
            assert time.monotonic() < deadline, "first attempt never reached the pending request"
        # This fixture disables checkpoints to exercise wire-only replay. The
        # provider barrier verifies a request is in flight before the graceful stop.
        signal_run_owned(run, process, signal.SIGTERM, deadline=deadline,
                         what="interrupt wire-only replay", require_checkpoint_saved=False)
        stdout, stderr = process.communicate(timeout=120)
        assert process.returncode == 130, stdout + stderr
        assert script.position == 1
        original_request = (run / "wire/0001.request.json").read_bytes()
        original_spec = json.loads((run / "spec.json").read_bytes())
        assert original_spec["protect_tests"] == "off"
        initial = original_spec["configuration"]
        if route_override:
            assert initial["sources"]["route_read_temperature"] == "cli"
            assert original_spec["routes"]["roles"]["read"]["temperature"] == 0.6
        else:
            _write(settings, "invalid [\n")
            profile.unlink()
        monkeypatch.setenv("STATEFRAME_CONTEXT_TOKENS", "50000")
        # Resume under the same HOME as the interrupted CLI process so optional
        # user-site packages cannot change the replayed repository map.
        monkeypatch.setenv("HOME", str(home))
        release.set()

        resumed = runner.resume_run(run, quiet=True)
        assert resumed["exit_code"] == 0
        script.assert_consumed()
        spec = json.loads((run / "spec.json").read_bytes())
        assert not spec["resume"].get("restart_live")
        assert resumed["resume"]["replayed"] >= 1
        assert (run / "wire/0001.request.json").read_bytes() == original_request
        assert spec["configuration"] == initial
        diagnostics = capsys.readouterr().err
        if route_override:
            assert "configuration file changed" not in diagnostics
            assert spec["routes"]["roles"]["read"]["temperature"] == 0.6
        else:
            assert f"configuration file changed: {settings}" in diagnostics
            assert f"configuration file changed: {profile}" in diagnostics
    finally:
        release.set()
        if process is not None and process.poll() is None:
            with suppress(ProcessLookupError):
                signal_run_owned(run, process, signal.SIGTERM, deadline=time.monotonic(),
                                 what="stop replay fixture on failure", require_checkpoint_saved=False)
            process.communicate(timeout=120)
        server.shutdown()
        server.server_close()


def test_renamed_route_env_uses_only_the_existing_route_carrier(monkeypatch, locations):
    from stateframe import routes

    project, _, _, _ = locations
    public = "STATEFRAME_ROUTE_ADVISORY_DECISION_MODEL"
    carrier = "STATEFRAME_ROUTE_DECIDE2_MODEL"
    monkeypatch.setenv(public, "adviser")
    monkeypatch.delenv(carrier, raising=False)

    def start(options, printer):
        assert routes._env_blocks(os.environ)["decide2"]["model"] == "adviser"
        assert public not in os.environ
        return {"exit_code": 0}

    monkeypatch.setattr(runner, "_start_run", start)
    assert runner.run(runner.RunOptions(project, "check", runner.Endpoint("http://localhost", "test"))) == {
        "exit_code": 0,
    }
    assert os.environ[public] == "adviser"
    assert carrier not in os.environ


@pytest.mark.parametrize("configured", [False, True])
@pytest.mark.parametrize("name", ["STATEFRAME_PROMPT_BUDGET", "STATEFRAME_PROMPT_BUDGET_TOKENS"])
def test_library_extra_environment_uses_the_engine_carrier(monkeypatch, locations, configured, name):
    project, _, _, _ = locations
    carrier = "STATEFRAME_PROMPT_BUDGET"
    extra_env = {name: "32000"}
    options = runner.RunOptions(project, "check", runner.Endpoint("http://localhost", "test"),
                                extra_env=extra_env,
                                config_path=_write(project / "operator.toml", "") if configured else None)

    def start(active, _printer):
        assert active.extra_env == {carrier: "32000"}
        return runner._provider_environment(active)[carrier]

    monkeypatch.setattr(runner, "_start_run", start)
    assert runner.run(options) == "32000"
    assert options.extra_env == {name: "32000"}


def test_library_extra_environment_refuses_renamed_host_only_setting(monkeypatch, locations):
    project, _, _, _ = locations
    name = "STATEFRAME_STARTUP_PROBE_TIMEOUT_SECONDS"
    options = runner.RunOptions(project, "check", runner.Endpoint("http://localhost", "test"),
                                extra_env={name: "100"}, config_path=_write(project / "operator.toml", ""))
    monkeypatch.setattr(runner, "_start_run", lambda *_: pytest.fail("the engine must not be started"))
    with pytest.raises(ConfigError, match=rf"{name} has no supported engine environment variable"):
        runner.run(options)


def test_library_opt_in_resolves_again_when_reusing_options(monkeypatch, locations):
    project, _, _, _ = locations
    settings = _write(project / "explicit.toml", "max_turns = 5\n")
    options = runner.RunOptions(project, "check", runner.Endpoint("http://localhost", "test"),
                                config_path=settings)

    def start(active, _printer):
        return active.max_turns, active._configuration["sources"]["max_turns"]

    monkeypatch.setattr(runner, "_start_run", start)
    assert runner.run(options) == (5, "config")
    _write(settings, "max_turns = 8\n")
    assert runner.run(options) == (8, "config")
    assert options.max_turns is None


@pytest.mark.parametrize("legacy_record", [False, True], ids=["current-record", "legacy-record"])
def test_configured_route_cli_winner_survives_resume(monkeypatch, locations, legacy_record):
    project, home, _, _ = locations
    settings = _write(project.parent / "settings.toml", "route_read_temperature = 0.3\n")
    run_dir = project.parent / "run"
    monkeypatch.setattr(cli, "safe_home", lambda: home)
    monkeypatch.delenv("STATEFRAME_ROUTE_READ_TEMPERATURE", raising=False)

    def start(options, printer):
        table = runner._resolve_routes(options)
        assert table.roles["read"]["temperature"] == 0.6
        record = options._configuration
        if legacy_record:
            record["sources"]["route_read_temperature"] = "config"
            record["values"]["route_read_temperature"] = 0.3
            record["environment"]["STATEFRAME_ROUTE_READ_TEMPERATURE"] = "0.3"
        else:
            assert record["sources"]["route_read_temperature"] == "cli"
        _write(run_dir / "spec.json", json.dumps({
            "configuration": record, "routes": table.public(),
        }))
        return {"exit_code": 0}

    monkeypatch.setattr(runner, "_start_run", start)
    assert cli.main(["run", "--repo", str(project), "--task", "check", "--config", str(settings),
                     "--profile", "r2hc3", "--endpoint", "http://localhost/v1", "--model", "test",
                     "--route", "read.temperature=0.6", "--json"]) == 0

    def resume(path, *, _recorded_spec, _sizes_today):
        assert isinstance(_sizes_today, dict)
        options = runner.RunOptions(project, "check", runner.Endpoint("http://localhost/v1", "test"))
        options._configuration = _recorded_spec["configuration"]
        options._recorded_routes = _recorded_spec["routes"]
        current = runner._resolve_routes(options)
        assert runner._compare_resume_routes(_recorded_spec["routes"], current, []) == []
        assert current.roles["read"]["temperature"] == 0.6

    runner._restore_run_configuration(resume)(run_dir)


def test_library_config_can_disable_shell_and_its_default_run_environment(monkeypatch, locations):
    project, _, _, _ = locations
    settings = _write(project.parent / "settings.toml", 'shell = "off"\n')
    options = runner.RunOptions(project, "check", runner.Endpoint("http://localhost/v1", "test"),
                                config_path=settings)
    monkeypatch.setattr(runner, "_start_run", lambda active, printer: active.tool_settings)

    active = runner.run(options)
    assert active.shell == "off"
    assert active.run_env is False
    assert options.tool_settings.shell == "standard"


def test_commented_file_does_not_promote_legacy_request_cap(monkeypatch, locations):
    project, _, _, local = locations
    carrier = "STATEFRAME_PER_REQUEST_TIMEOUT_S"
    monkeypatch.setenv(carrier, "1")
    monkeypatch.delenv("STATEFRAME_REQUEST_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr(runner, "_start_run", lambda options, printer: runner._configured_profile(options))
    options = runner.RunOptions(project, "check", runner.Endpoint("http://localhost/v1", "test"))
    ordinary = runner.run(options)
    assert float(ordinary[carrier]) == 5400
    options.config_path = _write(local, "# request_timeout_seconds = 1\n")
    assert runner.run(options)[carrier] == ordinary[carrier]

    options.config_path = _write(project.parent / "settings.toml", "request_timeout_seconds = 10\n")
    assert runner.run(options)[carrier] == "1"
    monkeypatch.delenv(carrier)
    assert float(runner.run(options)[carrier]) == 10


def test_commented_file_does_not_promote_an_internal_ambient_carrier(monkeypatch, locations):
    project, _, _, local = locations
    carrier = "STATEFRAME_CAPABILITY_MANIFEST"
    monkeypatch.setenv(carrier, "synthetic-private-marker")
    monkeypatch.setattr(runner, "_start_run", lambda options, printer: runner._configured_profile(options))
    endpoint = runner.Endpoint("http://localhost/v1", "test")
    options = runner.RunOptions(project, "inspect", endpoint)
    ordinary = runner.run(options)
    configured = _write(local, "# This file contains no active setting.\n")
    options.config_path = configured
    captured = runner.run(options)

    assert captured.get(carrier) == ordinary.get(carrier)
    assert "synthetic-private-marker" not in json.dumps(captured)

def test_empty_config_preserves_inherited_request_route_timeout(monkeypatch, locations):
    project, _, _, _ = locations
    monkeypatch.setenv("REACT_REQUEST_TIMEOUT_S", "120")
    empty_config = _write(project / "operator.toml", "")

    monkeypatch.setattr(
        runner, "_start_run",
        lambda options, _printer: runner._resolve_routes(options).roles["read"]["timeout_s"],
    )
    endpoint = runner.Endpoint("http://127.0.0.1:8080/v1", "local")
    without_config = runner.run(runner.RunOptions(project, "check", endpoint))
    with_empty_config = runner.run(
        runner.RunOptions(project, "check", endpoint, config_path=empty_config)
    )

    assert without_config == 5400
    assert with_empty_config == without_config
    configured = _write(empty_config, "inherited_request_timeout_seconds = 75\n")
    assert runner.run(runner.RunOptions(project, "check", endpoint, config_path=configured)) == 75


def test_shell_behavior_settings_reach_the_engine_profile(locations):
    project, home, _, _ = locations
    path = _write(project / "operator.toml", 'shell_state = "on"\ncache_shell_environment_identity = "off"\n')
    resolved = resolve({}, {}, project, home, path)
    options = runner.RunOptions(project, "check", None)
    options._configuration = runner._configuration_record(resolved)
    expected = {"STATEFRAME_SHELL_STATE": "on", "STATEFRAME_SHELL_ENV_IDENTITY_EPOCH": "off"}
    from stateframe.config.resolver import recorded_environment

    for environment in (options._configuration["environment"], runner._configured_profile(options),
                        recorded_environment(options._configuration, runner._configuration_carriers())):
        assert {name: environment.get(name) for name in expected} == expected


def test_cli_resume_resolves_replacement_endpoint_with_recorded_permission(monkeypatch, locations):
    project, home, _, _ = locations
    monkeypatch.delenv("STATEFRAME_ALLOW_REMOTE_ENDPOINT", raising=False)
    path = _write(project / "operator.toml", "allow_remote_endpoint = true\n")
    resolved = resolve({}, {}, project, home, path)
    run_dir = project / "run"
    _write(run_dir / "spec.json", json.dumps({
        "chat_url": "https://old.example.invalid/v1/chat/completions",
        "model": "test",
        "configuration": runner._configuration_record(resolved),
    }))

    def resume(_run_dir, *, endpoint, **kwargs):
        assert endpoint.base_url == "https://new.example.invalid/v1"
        assert os.environ["STATEFRAME_ALLOW_REMOTE_ENDPOINT"] == "1"
        return {"exit_code": 0}

    monkeypatch.setattr(cli, "resume_run", runner._restore_run_configuration(resume))
    assert cli.main(["resume", str(run_dir), "--endpoint", "https://new.example.invalid/v1", "--json"]) == 0


@pytest.mark.parametrize(("explicit", "expected"), [(False, (False, "auto")), (True, (True, "off"))])
def test_library_config_respects_explicit_default_valued_options(monkeypatch, locations, explicit, expected):
    project, _, _, _ = locations
    path = _write(project / "operator.toml", 'version_control_tool = false\nparallel = "auto"\n')
    kwargs = {"tool_settings": runner.ToolSettings(git_tool=True), "parallel_mode": "off"} if explicit else {}
    options = runner.RunOptions(project, "check", runner.Endpoint("http://localhost", "test"),
                                config_path=path, **kwargs)
    monkeypatch.setattr(runner, "_start_run", lambda active, _: (active.tool_settings.git_tool, active.parallel_mode))
    assert runner.run(options) == expected


def test_unconfigured_library_runs_can_start_concurrently(monkeypatch, locations):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    project, _, _, _ = locations
    first_started, second_started, release = Event(), Event(), Event()

    def start(options, _printer):
        if options.task == "first":
            first_started.set()
            assert release.wait(5)
        else:
            second_started.set()
        return {}

    monkeypatch.setattr(runner, "_start_run", start)
    endpoint = runner.Endpoint("http://localhost", "test")
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(runner.run, runner.RunOptions(project, "first", endpoint))
        try:
            assert first_started.wait(2)
            second = pool.submit(runner.run, runner.RunOptions(project, "second", endpoint))
            assert second_started.wait(2)
        finally:
            release.set()
        first.result()
        second.result()


def test_unconfigured_library_run_cannot_observe_temporary_configured_environment(monkeypatch, locations):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    project, _, _, _ = locations
    path = _write(project / "operator.toml", "endpoint_probe_max_bytes = 1000\n")
    name = "STATEFRAME_ENDPOINT_MAX_JSON_BYTES"
    monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("STATEFRAME_ENDPOINT_PROBE_MAX_BYTES", raising=False)
    active, ordinary_called, ordinary_started, release = Event(), Event(), Event(), Event()
    endpoint = runner.Endpoint("http://localhost", "test")

    def start(options, _printer):
        if options.config_path:
            assert os.environ[name] == "1000"
            active.set()
            assert release.wait(5)
        else:
            ordinary_started.set()
            assert name not in os.environ
        return {}

    def ordinary():
        ordinary_called.set()
        return runner.run(runner.RunOptions(project, "ordinary", endpoint))

    monkeypatch.setattr(runner, "_start_run", start)
    with ThreadPoolExecutor(max_workers=2) as pool:
        configured = pool.submit(runner.run, runner.RunOptions(project, "configured", endpoint, config_path=path))
        try:
            assert active.wait(2)
            unconfigured = pool.submit(ordinary)
            assert ordinary_called.wait(2)
            assert not ordinary_started.wait(0.2)
        finally:
            release.set()
        configured.result()
        unconfigured.result()
