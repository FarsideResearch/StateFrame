"""Mutation L0 leaves full requests, tool order, imports and the run spec untouched."""

import json
import os
from pathlib import Path
import shutil
import sys
from urllib.request import urlopen

import pytest

from stateframe import runner
from stateframe.scripted_endpoint import Script, serve
from tools.compare_mutation_off_requests import capture, write_launcher
from tools.pinned_tree import pinned_tree


CURRENT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def baseline_tree(tmp_path_factory):
    return pinned_tree("7540148c9c7b58cd76dfec3b004dc3763451a3d3", tmp_path_factory)


def test_default_level_is_off_and_omits_spec_key(monkeypatch):
    monkeypatch.delenv("STATEFRAME_MUTATIONS", raising=False)
    before = {name for name in sys.modules if name.startswith("kernel_mutate")}
    assert runner.mutation_spec_options(None, {}) is None
    assert {name for name in sys.modules if name.startswith("kernel_mutate")} == before


def test_explicit_off_overrides_ambient_and_profile(monkeypatch):
    from stateframe.endpoint import Endpoint

    monkeypatch.setenv("STATEFRAME_MUTATIONS", "authored")
    options = runner.RunOptions(repo=Path("."), task="parity", mutations="off",
                                endpoint=Endpoint("http://127.0.0.1:1/v1", "scripted"))
    assert runner.mutation_spec_options(options, {"STATEFRAME_MUTATIONS": "authored"}) is None
    assert "STATEFRAME_MUTATIONS" not in runner.profiles.load("r2hc3")


def test_opt_in_switch_accepts_only_literal_levels(monkeypatch):
    assert runner.OPT_IN_SWITCHES["STATEFRAME_MUTATIONS"] == (
        "off", "prebuilt", "authored")
    monkeypatch.setenv("STATEFRAME_MUTATIONS", "prebuilt")
    assert runner.resolve_opt_in_switches()["STATEFRAME_MUTATIONS"] == "prebuilt"


@pytest.mark.host_sandbox
def test_ambient_level_reaches_run_spec_not_just_tool_menu(monkeypatch, tmp_path):
    from stateframe.endpoint import Endpoint

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "sample.py").write_text("VALUE = 1\n")
    (repo / "test_sample.py").write_text("def test_sample(): assert True\n")
    monkeypatch.setenv("STATEFRAME_MUTATIONS", "authored")
    options = runner.RunOptions(repo=repo, task="Read sample.py", target="sample.py",
                                run_dir=tmp_path / "run",
                                endpoint=Endpoint("http://127.0.0.1:1/v1", "scripted"),
                                max_turns=3)
    _, _, spec = runner.prepare(options, printer=lambda message: None)
    assert spec["mutations"]["level"] == "authored"
    assert spec["environment"]["STATEFRAME_MUTATIONS"] == "authored"


def _remove_run(path: Path) -> None:
    """A finished run may leave read-only directories (protected snapshots); make them writable first."""
    os.chmod(path, 0o700)
    for directory, children, _files in os.walk(path):
        for child in children:
            child_path = os.path.join(directory, child)
            if not os.path.islink(child_path):
                os.chmod(child_path, 0o700)
    shutil.rmtree(path)


def _stable_spec(value: dict) -> dict:
    """Drop only fields tied to the capture's endpoint, clock or absolute paths."""
    def normalize(item):
        if isinstance(item, dict):
            normalized = {
                key: normalize(child)
                for key, child in item.items()
                if key not in {"chat_url", "engine_dir", "created", "run_identity_seed"}
                and not (key in {"file_count", "shipped_hash", "release_manifest", "source_hash"}
                         and item is value.get("engine_source"))
                and key != "DS_URL"
            }
            providers = item.get("provider_capabilities")
            if isinstance(providers, dict):
                # Each capture gets a fresh loopback port; preserve capability records and count.
                normalized["provider_capabilities"] = sorted(
                    (normalize(capability) for capability in providers.values()),
                    key=lambda capability: json.dumps(capability, sort_keys=True),
                )
            return normalized
        if isinstance(item, list):
            return [normalize(child) for child in item]
        if isinstance(item, str) and item.startswith("/"):
            return "<absolute-path>"
        return item
    return normalize(value)


def _current_historical_spec(released: dict, context_tokens: int) -> dict:
    defaults = {"STATEFRAME_A9_BYTE_WALL_RECOVERY": "off", "STATEFRAME_BYTE_WALL_DEGRADE": "off"}
    source_evidence = "STATEFRAME_HERO_SOURCE_EVIDENCE"
    return {
        **released,
        "environment": {**released["environment"], **defaults, source_evidence: "off"},
        "environment_sources": {
            **released["environment_sources"],
            **dict.fromkeys(defaults, "runner:default-off"),
            source_evidence: f"ambient:{source_evidence}",
        },
        "provider_capabilities": {
            origin: {**capabilities, "context_tokens": context_tokens}
            for origin, capabilities in released["provider_capabilities"].items()
        },
    }


@pytest.fixture(scope="module")
def scripted_context_tokens():
    server = serve(Script({}))
    try:
        with urlopen(f"http://127.0.0.1:{server.server_port}/props", timeout=15) as response:
            return json.load(response)["default_generation_settings"]["n_ctx"]
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.host_sandbox
@pytest.mark.parametrize("example", ["discount_bug", "tiny_site", "brief_to_report"])
def test_l0_full_run_capture_parity_against_base(baseline_tree, tmp_path, example, scripted_context_tokens):
    launcher = tmp_path / "launch.py"
    write_launcher(launcher)
    repo = tmp_path / "repo"
    run = tmp_path / "run"
    base_request, base_tools, base_spec = capture(baseline_tree, sys.executable, launcher, example, repo, run,
                                                  stable_tool_head="on", final_cache_layout="on",
                                                  profile_reference=baseline_tree)
    _remove_run(run)
    current_request, current_tools, current_spec = capture(CURRENT, sys.executable, launcher, example, repo, run,
                                                            stable_tool_head="on", final_cache_layout="on",
                                                            profile_reference=baseline_tree)
    assert current_request == base_request
    assert current_tools == base_tools
    assert _stable_spec(current_spec) == _stable_spec(_current_historical_spec(base_spec, scripted_context_tokens))
