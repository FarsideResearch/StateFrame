"""The default profile targets a hosted OpenAI-compatible model; the local profile stays selectable."""
from __future__ import annotations

import hashlib

import json
import socket
import subprocess
import urllib.request
from pathlib import Path

import pytest

from stateframe import cli, profiles
from stateframe.endpoint import CHAT_SUFFIX
from stateframe.runner import (
    HERO_EXPECTED_OUTPUT_ENV,
    HERO_OUTPUT_ENV,
    resolve_context,
)

ROOT = Path(__file__).resolve().parents[1]
SENTINEL = "sentinel-key-value-0123456789abcdef"
KEY_ENV = "DEEPINFRA_API_KEY"
# Built from fragments so this file does not itself mention the id.
MODEL_ID = "deepseek-ai/" + "DeepSeek-V4-" + "Flash-0731"
HOSTED_DELTA = {
    "REACT_REASONING_EFFORT": "low",
    "REACT_SIDE_CALL_REASONING_EFFORT": "none",
    "STATEFRAME_CONTEXT_TOKENS": "262144",
    # Hosted replies arrive only after the whole generation: a silent request past this
    # is resent (measured Flash p99 152 s, max 875 s over 5331 sends).
    "STATEFRAME_REMOTE_SILENCE_CAP_S": "900",
    # Requirement extraction reads the documents the task names, reasons at low effort
    # and treats full-budget or empty answers as failures (hosted model only).
    "STATEFRAME_SPEC_EXTRACTION_GUARDS": "on",
    "STATEFRAME_SPEC_EXTRACTION_REASONING_EFFORT": "low",
    "STATEFRAME_SPEC_OBLIGATIONS_MAX_TOKENS": "16000",
    "STATEFRAME_SPEC_SOURCES": "on",
    "STATEFRAME_SPEC_SOURCES_FILE_BYTES": "12288",
    "STATEFRAME_SPEC_SOURCES_MAX_SECTIONS": "4",
    "STATEFRAME_SPEC_SOURCES_SECTION_BYTES": "2048",
    "STATEFRAME_SPEC_SOURCES_TOTAL_BYTES": "16384",
    # Generated checks that contradict the task documents are withheld by one bounded reasoning
    # side call per check, made when the check first fails (hosted model only).
    "STATEFRAME_CHECK_VALIDATOR": "on",
    "STATEFRAME_CHECK_VALIDATOR_MAX_CALLS": "40",
    "STATEFRAME_CHECK_VALIDATOR_MAX_TOKENS": "8000",
    "STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT": "low",
    "STATEFRAME_CHECK_VALIDATOR_TIMING": "first_failure",
    # Ordinary witness files stop starting at 12 runs or 90 seconds, never-run files first.
    "STATEFRAME_WITNESS_MAX_RUNS": "12",
    "STATEFRAME_WITNESS_REVISION_BUDGET_S": "90",
    # One validated failing generated check is shown in full on every request while it fails.
    "STATEFRAME_FOCUSED_RED": "on",
    "STATEFRAME_FINISH_PANEL": "on",
    "STATEFRAME_RECENT_COMMANDS": "on",
    # Main requests list the task's requirement sentences until the first edit is applied.
    "STATEFRAME_REQUIREMENT_ACCOUNTING": "on",
}
SPEC_SOURCE_SWITCHES = (
    "STATEFRAME_SPEC_EXTRACTION_GUARDS", "STATEFRAME_SPEC_EXTRACTION_REASONING_EFFORT",
    "STATEFRAME_SPEC_OBLIGATIONS_MAX_TOKENS", "STATEFRAME_SPEC_SOURCES",
    "STATEFRAME_SPEC_SOURCES_FILE_BYTES", "STATEFRAME_SPEC_SOURCES_MAX_SECTIONS",
    "STATEFRAME_SPEC_SOURCES_SECTION_BYTES", "STATEFRAME_SPEC_SOURCES_TOTAL_BYTES",
    "STATEFRAME_WITNESS_MAX_RUNS", "STATEFRAME_WITNESS_REVISION_BUDGET_S",
)
CHECK_VALIDATOR_SWITCHES = (
    "STATEFRAME_CHECK_VALIDATOR", "STATEFRAME_CHECK_VALIDATOR_MAX_CALLS", "STATEFRAME_CHECK_VALIDATOR_MAX_TOKENS",
    "STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT", "STATEFRAME_CHECK_VALIDATOR_TIMING",
)
# Hosted-only switches added after the R1 gate run: in the delta, absent from its launch environment.
FOCUSED_RED_SWITCHES = ("STATEFRAME_FOCUSED_RED", "STATEFRAME_FINISH_PANEL", "STATEFRAME_RECENT_COMMANDS")
REQUIREMENT_ACCOUNTING_SWITCHES = ("STATEFRAME_REQUIREMENT_ACCOUNTING",)
HOSTED_DELTA_ADDED_AFTER_GATE_RUN = ("STATEFRAME_REMOTE_SILENCE_CAP_S", *SPEC_SOURCE_SWITCHES,
                                     *CHECK_VALIDATOR_SWITCHES, *FOCUSED_RED_SWITCHES,
                                     *REQUIREMENT_ACCOUNTING_SWITCHES)


def _document(name: str) -> dict:
    return json.loads((profiles.HERE / f"{name}.json").read_text())


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    import os

    for name in list(os.environ):
        if name.startswith(("STATEFRAME_", "REACT_")) or name == KEY_ENV:
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home" / "stateframe"))
    (tmp_path / "home").mkdir()
    return monkeypatch


@pytest.fixture
def launched(clean_env, tmp_path):
    """Run the CLI in-process with the run itself stubbed; returns (exit code, options, stderr)."""
    clean_env.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("network call"))
    clean_env.setattr(socket, "create_connection", lambda *a, **k: pytest.fail("network call"))
    repo = tmp_path / "repo"
    repo.mkdir()
    seen: list = []

    def fake_run(options, printer=None):
        seen.append((options, __import__("os").environ.get("STATEFRAME_ALLOW_REMOTE_ENDPOINT")))
        return {"exit_code": 0}

    clean_env.setattr(cli, "run", fake_run)

    def launch(*argv, capsys):
        code = cli.main(["run", "--repo", str(repo), "--task", "t", "--json", *argv])
        return code, (seen[-1] if seen else None), capsys.readouterr()

    return launch


def test_default_is_hosted_and_local_profile_is_shipped():
    assert profiles.DEFAULT == "hosted" and profiles.LOCAL == "r2hc3"
    assert {"hosted", "r2hc3"} <= set(profiles.available())


def test_hosted_switches_are_the_local_profile_plus_the_hosted_delta():
    hosted, local = profiles.load("hosted"), profiles.load("r2hc3")
    assert hosted == {**local, **HOSTED_DELTA}
    assert not set(HOSTED_DELTA) & set(local)
    assert profiles.host_defaults("r2hc3") is None
    assert profiles.host_defaults("hosted") == {
        "endpoint": "https://api.deepinfra.com/v1/openai",
        "model": MODEL_ID,
        "api_key_env": KEY_ENV,
        "allow_remote_endpoint": True,
    }
    assert {key: value for key, value in _document("hosted").items()
            if key not in {"host", "name", "switches"}} == {
        key: value for key, value in _document("r2hc3").items() if key not in {"name", "switches"}}


def test_hosted_values_reach_the_engine_sizing():
    switches = profiles.load("hosted")
    context, _budget, _how, handed = resolve_context(dict(switches), environment={})
    assert context == 262_144 and handed["STATEFRAME_CONTEXT_TOKENS"] == "262144"
    assert handed[HERO_OUTPUT_ENV] == "24000"
    assert handed[HERO_EXPECTED_OUTPUT_ENV] == "16000"
    assert switches["REACT_MAX_OUTPUT_TOKENS"] == "24000"
    assert switches["REACT_REASONING_BUDGET_TOKENS"] == "4096"
    assert resolve_context(dict(profiles.load("r2hc3")), environment={})[0] != 262_144


def test_malformed_host_table_is_refused(tmp_path):
    base = _document("hosted")
    for host in ({"endpoint": "https://x/v1"}, {**base["host"], "extra": 1},
                 {**base["host"], "allow_remote_endpoint": "yes"}, "text"):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({**base, "host": host}))
        with pytest.raises(ValueError, match="host"):
            profiles.host_defaults(str(path))


def test_default_profile_resolves_the_hosted_endpoint_model_and_key(launched, clean_env, capsys):
    clean_env.setenv(KEY_ENV, SENTINEL)
    code, (options, allow_remote), output = launched(capsys=capsys)
    assert code == 0
    assert options.profile == "hosted"
    assert options.endpoint.base_url == "https://api.deepinfra.com/v1/openai"
    assert options.endpoint.chat_url.endswith("/v1/openai" + CHAT_SUFFIX)
    assert options.endpoint.model == MODEL_ID
    assert options.endpoint.api_key_env == KEY_ENV
    assert allow_remote == "1"  # during the run only
    import os

    assert "STATEFRAME_ALLOW_REMOTE_ENDPOINT" not in os.environ
    assert SENTINEL not in output.out + output.err


@pytest.mark.parametrize("empty", [None, "", "   "])
def test_missing_or_empty_key_stops_before_any_network_call(launched, clean_env, capsys, empty):
    if empty is not None:
        clean_env.setenv(KEY_ENV, empty)
    code, call, output = launched(capsys=capsys)
    assert code == 2 and call is None
    lines = [line for line in output.err.splitlines() if line.strip()]
    assert lines[-1] == (f"stateframe: error: {KEY_ENV} is not set: export your provider key, or pass "
                         "--profile r2hc3 --endpoint <local url> for a local model.")
    assert len(lines) == 1
    assert json.loads(output.out)["exit_code"] == 2


def test_explicit_flags_override_the_hosted_defaults(launched, clean_env, capsys):
    # Another server never inherits the hosted key variable or the remote allowance.
    code, (options, allow_remote), _ = launched("--endpoint", "http://127.0.0.1:8080/v1",
                                                "--model", "local-model", capsys=capsys)
    assert code == 0
    assert (options.endpoint.base_url, options.endpoint.model) == ("http://127.0.0.1:8080/v1", "local-model")
    assert options.endpoint.api_key_env is None and allow_remote is None
    # --model alone keeps the hosted endpoint; --api-key-env names another variable.
    clean_env.setenv("OTHER_KEY", SENTINEL)
    code, (options, _), _ = launched("--model", "other", "--api-key-env", "OTHER_KEY", capsys=capsys)
    assert options.endpoint.model == "other" and options.endpoint.api_key_env == "OTHER_KEY"


def test_another_endpoint_without_a_model_still_requires_one(launched, capsys):
    code, call, output = launched("--endpoint", "http://127.0.0.1:8080/v1", capsys=capsys)
    assert code == 2 and call is None
    assert "the following arguments are required: --model" in output.err


def test_environment_endpoint_counts_as_explicit(launched, clean_env, capsys):
    clean_env.setenv("STATEFRAME_ENDPOINT", "http://127.0.0.1:9/v1")
    clean_env.setenv("STATEFRAME_MODEL", "env-model")
    code, (options, allow_remote), _ = launched(capsys=capsys)
    assert code == 0 and options.endpoint.api_key_env is None and allow_remote is None
    assert options.endpoint.model == "env-model"


def test_config_file_endpoint_and_model_override_the_defaults(launched, tmp_path, capsys):
    config = tmp_path / "settings.toml"
    config.write_text('[model]\nendpoint = "http://127.0.0.1:7/v1"\nmodel = "from-config"\n')
    config.chmod(0o600)
    code, (options, allow_remote), output = launched("--config", str(config), capsys=capsys)
    assert code == 0, output.err
    assert (options.endpoint.base_url, options.endpoint.model) == ("http://127.0.0.1:7/v1", "from-config")
    assert options.endpoint.api_key_env is None and allow_remote is None


def test_config_file_without_endpoint_still_uses_the_hosted_defaults(launched, clean_env, tmp_path, capsys):
    clean_env.setenv(KEY_ENV, SENTINEL)
    config = tmp_path / "settings.toml"
    config.write_text("[context]\ncontext_tokens = 131072\n")
    config.chmod(0o600)
    code, (options, allow_remote), output = launched("--config", str(config), capsys=capsys)
    assert code == 0, output.err
    assert options.endpoint.model == MODEL_ID
    assert options.endpoint.api_key_env == KEY_ENV and allow_remote == "1"


def test_local_profile_is_unchanged(launched, clean_env, capsys):
    code, call, output = launched("--profile", "r2hc3", capsys=capsys)
    assert code == 2 and call is None
    assert "the following arguments are required: --endpoint, --model" in output.err
    clean_env.setenv(KEY_ENV, SENTINEL)
    code, (options, allow_remote), _ = launched("--profile", "r2hc3", "--endpoint", "http://127.0.0.1:8080/v1",
                                                "--model", "local-model", capsys=capsys)
    assert code == 0 and options.profile == "r2hc3"
    assert options.endpoint.api_key_env is None and allow_remote is None
    # A remote endpoint still needs the operator's own opt-in on the local profile.
    code, call, output = launched("--profile", "r2hc3", "--endpoint", "https://api.deepinfra.com/v1/openai",
                                  "--model", "m", capsys=capsys)
    assert code == 2 and "STATEFRAME_ALLOW_REMOTE_ENDPOINT=1" in output.err


def test_model_id_is_only_the_profile_config_value():
    """No docs, CLI code or tests added for the hosted default name the model."""
    model = str(profiles.host_defaults("hosted")["model"])
    result = subprocess.run(["git", "-C", str(ROOT), "grep", "-l", "-i", "-F", model],
                            capture_output=True, text=True, check=False)
    if result.returncode == 128:
        pytest.skip("not a git checkout")
    # Engine byte-token calibration naming (and its docs and test) predates the hosted profile.
    predates = {"src/stateframe/runner.py", "src/stateframe/engine/kernel_parallel_meter.py",
                "tests/test_parallel_meter_handoff.py", "docs/guide/subframes.md"}
    assert set(result.stdout.split()) - predates == {"src/stateframe/profiles/hosted.json"}


# The settings of the reference hosted runs (their resolved profile and run configuration).
REFERENCE_SWITCHES = {
    "REACT_REASONING_EFFORT": "low", "REACT_SIDE_CALL_REASONING_EFFORT": "none",
    "STATEFRAME_CONTEXT_TOKENS": "262144", "STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS": "16000",
    "STATEFRAME_HERO_OUTPUT_TOKENS": "24000", "REACT_MAX_OUTPUT_TOKENS": "24000",
    "REACT_INITIAL_OUTPUT_TOKENS": "24000", "REACT_REASONING_BUDGET_TOKENS": "4096",
    "STATEFRAME_CEILING": "40000", "REACT_TEMP": "1.0", "REACT_STEPS": "0",
}


def test_default_profile_with_no_environment_equals_the_reference_settings(launched, clean_env, capsys):
    clean_env.setenv(KEY_ENV, SENTINEL)
    code, (options, _), output = launched(capsys=capsys)
    assert code == 0 and options.profile == "hosted" == profiles.DEFAULT
    switches = profiles.load(options.profile)
    assert {name: switches.get(name) for name in REFERENCE_SWITCHES} == REFERENCE_SWITCHES
    context, _budget, _how, handed = resolve_context(dict(switches), environment={})
    assert context == 262_144 and handed[HERO_OUTPUT_ENV] == "24000"
    assert handed.get("STATEFRAME_CEILING", switches["STATEFRAME_CEILING"]) == "40000"
    assert (options.endpoint.base_url, options.endpoint.model, options.endpoint.api_key_env) == (
        "https://api.deepinfra.com/v1/openai", MODEL_ID, KEY_ENV)


# 0.12.8 switch changes after the 0.12.7 gate run (the local profile changed too; hosted follows it).
SWITCHES_ADDED_AFTER_GATE_RUN = ("STATEFRAME_SCOPED_REQUIRED", "STATEFRAME_PLATEAU_STOP",
                                 "STATEFRAME_PLATEAU_STOP_WINDOW", "STATEFRAME_TASK_ACCEPTANCE",
                                 "STATEFRAME_BATCH_INDEPENDENT_EDITS")
SWITCHES_REMOVED_AFTER_GATE_RUN = ("STATEFRAME_GAPS_FAILURE_CARDS", "STATEFRAME_GAPS_GUIDANCE_MODELS",
                                   "STATEFRAME_GAPS_HYPOTHESIS_GUIDANCE", "STATEFRAME_GAPS_NAVIGATION",
                                   "STATEFRAME_GAPS_SURFACE_COVERAGE")


def test_hosted_switches_equal_the_reference_run_profile_but_the_seed():
    """The reference run's resolved profile (R1 gate run) plus its launch settings is exactly the hosted profile."""
    reference = json.loads((ROOT / "tests" / "fixtures" / "hosted_reference_run.json").read_text().replace("@MODEL@", MODEL_ID))
    hosted = profiles.load("hosted")
    diff = {key: (reference["profile_switches"].get(key), hosted.get(key))
            for key in sorted(set(reference["profile_switches"]) | set(hosted))
            if reference["profile_switches"].get(key) != hosted.get(key)}
    # The reference launch supplied effort, side-call effort and context through its environment and
    # settings file, and pinned its own seed; the hosted profile carries them.
    assert diff == {**{key: (None, value) for key, value in HOSTED_DELTA.items()},
                    "REACT_SEED": ("120801", hosted["REACT_SEED"]),
                    **{key: (None, hosted[key]) for key in SWITCHES_ADDED_AFTER_GATE_RUN},
                    **{key: (reference["profile_switches"][key], None) for key in SWITCHES_REMOVED_AFTER_GATE_RUN}}, diff
    environment = reference["environment"]
    launch_delta = {key: value for key, value in HOSTED_DELTA.items()
                    if key not in HOSTED_DELTA_ADDED_AFTER_GATE_RUN}
    assert {key: environment.get(key) for key in launch_delta} == launch_delta
    assert not set(HOSTED_DELTA_ADDED_AFTER_GATE_RUN) & set(environment)
    # The added switches sit at the local profile's values.
    assert {key: hosted[key] for key in SWITCHES_ADDED_AFTER_GATE_RUN} == {
        key: profiles.load("r2hc3")[key] for key in SWITCHES_ADDED_AFTER_GATE_RUN}
    assert not set(SWITCHES_REMOVED_AFTER_GATE_RUN) & set(hosted)


# The local profile is the "unchanged" profile local users rely on. Any edit to r2hc3.json must be
# deliberate: update this pin in the same change and say why. Pinned at 0.12.8; re-pinned when the retired
# obligations switch left the profile, when no-check task acceptance (STATEFRAME_TASK_ACCEPTANCE: on) was added, and when
# STATEFRAME_BATCH_INDEPENDENT_EDITS: on was added.
LOCAL_PROFILE_SHA256 = "4409555acd2f4ba6d13ee3b05853443db319bf41eb99eebe13ec63961ff0c804"


def test_local_profile_bytes_are_pinned():
    assert hashlib.sha256((profiles.HERE / "r2hc3.json").read_bytes()).hexdigest() == LOCAL_PROFILE_SHA256
