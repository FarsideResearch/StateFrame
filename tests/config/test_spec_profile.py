import json

import pytest

from stateframe import cli, runner
from stateframe.config.resolver import ConfigError, resolve
from stateframe.endpoint import Endpoint


KEYS = ("spec_obligations", "spec_witnesses", "spec_witness_parallelism")
ENV = ("STATEFRAME_SPEC_OBLIGATIONS", "STATEFRAME_SPEC_WITNESSES",
       "STATEFRAME_SPEC_WITNESS_PARALLEL")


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
    assert _effective(options) == ("off", "on", "3")  # 0.12.1 ships obligations off
    resolved = resolve({}, {}, settings.parent, settings.parent, settings, library=False)
    assert tuple(resolved.values[key] for key in KEYS) == (False, True, 3)
    assert tuple(resolved.sources[key] for key in KEYS) == ("profile",) * 3
    for key, value in zip(KEYS, ("false", "true", "3")):
        assert cli.main(["config", "explain", key]) == 0
        assert f"Default: {value}\n" in capsys.readouterr().out


def test_spec_inputs_reach_embedded_launch_in_precedence_order(settings, monkeypatch):
    assert set(ENV) <= runner.engine_switches()
    settings.write_text("[checks]\nspec_obligations = false\nspec_witnesses = false\n"
                        "spec_witness_parallelism = 1\n")
    endpoint = Endpoint.from_args("http://127.0.0.1:8163/v1", "scripted", None)
    options = runner.RunOptions(settings.parent, "Verify the specification", endpoint, config_path=settings)
    monkeypatch.setattr(runner, "_start_run", lambda options, _printer: _effective(options))
    assert runner.run(options) == ("off", "off", "1")

    for name, value in zip(ENV, ("true", "0", "2")):
        monkeypatch.setenv(name, value)
    assert runner.run(options) == ("on", "off", "2")
    options = runner.RunOptions(settings.parent, "Verify the specification", endpoint, config_path=settings,
                                extra_env=dict(zip(ENV, ("off", "on", "1"))))
    assert runner.run(options) == ("off", "on", "1")


def test_custom_profile_preserves_engine_fallbacks(settings):
    custom = settings.parent / "profile.json"
    custom.write_text(json.dumps({"schema": "stateframe-product-profile/1", "switches": {}}))
    resolved = resolve({"--profile": str(custom)}, {}, settings.parent, settings.parent, settings, library=False)
    assert tuple(resolved.values[key] for key in KEYS) == (False, False, 3)
    settings.write_text("[checks]\nspec_obligations = true\nspec_witnesses = true\n")
    resolved = resolve({"--profile": str(custom)}, {}, settings.parent, settings.parent, settings, library=False)
    assert tuple(resolved.values[key] for key in KEYS) == (True, True, 3)


def test_spec_witness_parallelism_requires_a_positive_integer(settings):
    settings.write_text("[checks]\nspec_witness_parallelism = 0\n")
    with pytest.raises(ConfigError, match="spec_witness_parallelism"):
        resolve({}, {}, settings.parent, settings.parent, settings, library=False)


@pytest.mark.parametrize("setting", ["spec_obligations = false", "spec_witnesses = false",
                                     "spec_witness_parallelism = 1"])
def test_project_cannot_change_operator_spec_checks(settings, setting):
    project = settings.parent / "repo"
    path = project / "stateframe.toml"
    path.parent.mkdir(parents=True)
    path.write_text(f"[checks]\n{setting}\n")
    with pytest.raises(ConfigError, match=setting.split(" ")[0]):
        resolve({}, {}, project, settings.parent, None, library=False)
