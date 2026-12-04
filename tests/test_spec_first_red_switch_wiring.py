"""STATEFRAME_SPEC_FIRST_RED wiring: default-off opt-in registration, shell -> run spec -> engine path,
config.toml resolution, and the shipped r2hc3 profile value.

The journal and prompt behaviour live in test_spec_first_red.py; this file only pins how the switch
is registered and carried. The kernel module is imported lazily so this file runs before it lands.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

ENV = "STATEFRAME_SPEC_FIRST_RED"
KEY = "spec_first_red"
ROOT = Path(__file__).resolve().parents[1]


def _clear_opt_ins(monkeypatch) -> None:
    from stateframe import runner
    for name in runner.OPT_IN_SWITCHES:
        monkeypatch.delenv(name, raising=False)


def _prepare(tmp_path: Path):
    from stateframe import runner
    from stateframe.endpoint import Endpoint
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "sample.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "test_sample.py").write_text("def test_sample(): assert True\n", encoding="utf-8")
    endpoint = Endpoint.from_args("http://127.0.0.1:8080/v1", "local-model", None)
    options = runner.RunOptions(repo, "check", endpoint, run_dir=tmp_path / "run")
    return runner.prepare(options, printer=lambda *_args: None)[2]


def test_spec_first_red_is_registered_as_default_off_opt_in():
    from stateframe import runner
    assert runner.OPT_IN_SWITCHES[ENV] == ("off", "on")


def test_spec_first_red_is_read_by_the_engine_and_the_shell_registry():
    from stateframe import runner
    assert ENV in runner.engine_switches()
    assert ENV in runner.OPT_IN_SWITCHES
    assert ENV not in runner.HOST_ONLY_SWITCHES


def test_spec_first_red_catalog_entry_is_default_off_and_enum():
    from stateframe.config import catalog
    entry = catalog.by_key()[KEY]
    assert entry.env == ENV
    assert entry.type == "enum"
    assert list(entry.choices) == ["off", "on"]
    assert entry.default == "off"
    assert entry.status == "opt-in"


def test_spec_first_red_shell_value_reaches_the_run_spec(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    _clear_opt_ins(monkeypatch)
    monkeypatch.setenv(ENV, "On")
    spec = _prepare(tmp_path)
    assert spec["environment"][ENV] == "on"
    assert spec["environment_sources"][ENV] == "ambient:" + ENV


def test_spec_first_red_unset_keeps_the_default_off(tmp_path, monkeypatch):
    from stateframe import profiles
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    _clear_opt_ins(monkeypatch)
    assert profiles.load("r2hc3")[ENV] == "off"
    spec = _prepare(tmp_path)
    assert spec["environment"].get(ENV, "off") == "off"


def test_spec_first_red_invalid_shell_value_refuses_the_launch(tmp_path, monkeypatch):
    from stateframe import runner
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    _clear_opt_ins(monkeypatch)
    monkeypatch.setenv(ENV, "yes-please")
    with pytest.raises(runner.RunError, match=ENV):
        _prepare(tmp_path)
    assert not (tmp_path / "run" / "spec.json").exists()


def test_spec_first_red_config_toml_key_resolves_to_env_on(tmp_path, monkeypatch):
    from stateframe.config.resolver import resolve
    _clear_opt_ins(monkeypatch)
    monkeypatch.delenv(ENV, raising=False)
    home = tmp_path / "home"
    config = home / ".config" / "stateframe" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text(f'{KEY} = "on"\n', encoding="utf-8")
    config.chmod(0o600)  # the resolver requires user config private to its owner
    project = tmp_path / "repo"
    project.mkdir()
    resolved = resolve({}, dict(os.environ), project, home, None, library=False)
    assert resolved.values[KEY] == "on"
    assert resolved.sources[KEY] == "user"


def test_spec_first_red_event_and_producer_come_from_the_kernel_module():
    kernel = pytest.importorskip("kernel_spec_first_red")
    assert kernel.EVENT == "spec_first_red_applied"
    assert kernel.PRODUCER == "kernel_spec_first_red"
    assert kernel.MODE_ENV == ENV
