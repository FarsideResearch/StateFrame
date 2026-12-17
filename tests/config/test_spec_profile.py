import json

import pytest

from stateframe import cli, profiles, runner
from stateframe.config.resolver import ConfigError, resolve
from stateframe.endpoint import Endpoint


KEYS = ("spec_witnesses", "spec_witness_parallelism")
ENV = ("STATEFRAME_SPEC_WITNESSES", "STATEFRAME_SPEC_WITNESS_PARALLEL")


@pytest.fixture
def settings(tmp_path, monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "config.toml"
    path.write_text("[checks]\n")
    path.chmod(0o600)
    return path


def _effective(options):
    environment = runner._provider_environment(options)
    return tuple(environment.get(name) for name in ENV)


def test_spec_default_profile_and_config_explain(settings, capsys):
    options = runner.RunOptions(settings.parent, "Verify the specification", None)
    assert _effective(options) == ("on", "3")
    resolved = resolve({}, {}, settings.parent, settings.parent, settings, library=False)
    assert tuple(resolved.values[key] for key in KEYS) == (True, 3)
    assert tuple(resolved.sources[key] for key in KEYS) == ("profile",) * 2
    for key, value in zip(KEYS, ("true", "3")):
        assert cli.main(["config", "explain", key]) == 0
        assert f"Default: {value}\n" in capsys.readouterr().out


def test_spec_inputs_reach_embedded_launch_in_precedence_order(settings, monkeypatch):
    assert set(ENV) <= runner.engine_switches()
    settings.write_text("[checks]\nspec_witnesses = false\nspec_witness_parallelism = 1\n")
    endpoint = Endpoint.from_args("http://127.0.0.1:8163/v1", "scripted", None)
    options = runner.RunOptions(settings.parent, "Verify the specification", endpoint, config_path=settings)
    monkeypatch.setattr(runner, "_start_run", lambda options, _printer: _effective(options))
    assert runner.run(options) == ("off", "1")

    for name, value in zip(ENV, ("0", "2")):
        monkeypatch.setenv(name, value)
    assert runner.run(options) == ("off", "2")
    options = runner.RunOptions(settings.parent, "Verify the specification", endpoint, config_path=settings,
                                extra_env=dict(zip(ENV, ("on", "1"))))
    assert runner.run(options) == ("on", "1")


def test_custom_profile_preserves_engine_fallbacks(settings):
    custom = settings.parent / "profile.json"
    custom.write_text(json.dumps({"schema": "stateframe-product-profile/1", "switches": {}}))
    resolved = resolve({"--profile": str(custom)}, {}, settings.parent, settings.parent, settings, library=False)
    assert tuple(resolved.values[key] for key in KEYS) == (False, 3)
    settings.write_text("[checks]\nspec_witnesses = true\n")
    resolved = resolve({"--profile": str(custom)}, {}, settings.parent, settings.parent, settings, library=False)
    assert tuple(resolved.values[key] for key in KEYS) == (True, 3)


def test_spec_witness_parallelism_requires_a_positive_integer(settings):
    settings.write_text("[checks]\nspec_witness_parallelism = 0\n")
    with pytest.raises(ConfigError, match="spec_witness_parallelism"):
        resolve({}, {}, settings.parent, settings.parent, settings, library=False)


@pytest.mark.parametrize("profile", [profiles.DEFAULT, profiles.LOCAL, "custom"])
def test_spec_profile_reports_the_effective_extraction_and_execution_settings(settings, profile):
    if profile == "custom":
        custom = settings.parent / "profile.json"
        custom.write_text(json.dumps({"schema": "stateframe-product-profile/1", "switches": {}}))
        profile = str(custom)
    resolved = resolve({"--profile": profile}, {}, settings.parent, settings.parent, settings, library=False)
    keys = ("spec_sources", "spec_extraction_guards", "spec_extraction_reasoning_effort",
            "spec_obligations_max_tokens", "witness_max_runs", "witness_revision_budget_s")
    expected = ((True, True, "low", 16000, 12, 90.0) if profile == profiles.DEFAULT
                else (False, False, "none", 6000, 0, 0.0))
    assert tuple(resolved.values[key] for key in keys) == expected
    source = "profile" if profile == profiles.DEFAULT else "default"
    assert all(resolved.sources[key] == source for key in keys)
    validator = ("check_validator", "check_validator_reasoning_effort",
                 "check_validator_max_tokens", "check_validator_max_calls")
    expected_validator = ((True, "low", 8000, 40) if profile == profiles.DEFAULT
                          else (False, "none", 8000, 40))
    assert tuple(resolved.values[key] for key in validator) == expected_validator
    assert all(resolved.sources[key] == source for key in validator)


def test_validator_token_limit_does_not_allow_credential_settings(settings):
    custom = settings.parent / "profile.json"
    custom.write_text(json.dumps({
        "schema": "stateframe-product-profile/1",
        "switches": {"STATEFRAME_CHECK_VALIDATOR_MAX_TOKENS": "8000",
                     "STATEFRAME_CHECK_VALIDATOR_API_TOKEN": "unsupported"},
    }))
    with pytest.raises(ConfigError, match="profile credentials"):
        resolve({"--profile": str(custom)}, {}, settings.parent, settings.parent, settings, library=False)


def test_profile_fallbacks_do_not_replace_explicit_spec_settings(settings):
    settings.write_text("[checks]\nspec_sources = true\nspec_obligations_max_tokens = 4000\n"
                        "witness_max_runs = 3\n")
    resolved = resolve({"--profile": profiles.LOCAL}, {}, settings.parent, settings.parent,
                       settings, library=False)
    for key, value in (("spec_sources", True), ("spec_obligations_max_tokens", 4000), ("witness_max_runs", 3)):
        assert resolved.values[key] == value
        assert resolved.sources[key] == "config"


@pytest.mark.parametrize("setting", ["spec_witnesses = false", "spec_witness_parallelism = 1"])
def test_project_cannot_change_operator_spec_checks(settings, setting):
    project = settings.parent / "repo"
    path = project / "stateframe.toml"
    path.parent.mkdir(parents=True)
    path.write_text(f"[checks]\n{setting}\n")
    with pytest.raises(ConfigError, match=setting.split(" ")[0]):
        resolve({}, {}, project, settings.parent, None, library=False)
