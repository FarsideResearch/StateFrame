"""Keep byte-wall degradation out of requests that already fit."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
from kernel_working_set_prepare import PreparedCandidate, prepare_candidate
from kernel_working_set_proof import verify_certificate
from kernel_working_set_stop import ReasonCode
from test_working_set_performance import random_cases, recorded_snapshot
from test_a9_reclaim import _rank_one

from stateframe import runner
from stateframe.endpoint import Endpoint

SWITCH = "STATEFRAME_BYTE_WALL_DEGRADE"
FIXTURES = Path(__file__).with_name("fixtures")


def _require_switch() -> None:
    if SWITCH not in runner.engine_switches():
        raise AssertionError(f"{SWITCH} is missing from the release switch registry")


def _prepared_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str | None) -> str:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    (repo / "sample.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "test_sample.py").write_text("def test_sample():\n    assert True\n", encoding="utf-8")
    endpoint = Endpoint.from_args("http://127.0.0.1:8080/v1", "scripted", None)
    options = runner.RunOptions(
        repo, "Inspect sample.py", endpoint, run_dir=tmp_path / "run",
        tool_settings=runner.ToolSettings(shell="off", run_env=False),
    )
    with monkeypatch.context() as environment:
        for name in runner.OPT_IN_SWITCHES:
            environment.delenv(name, raising=False)
        environment.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
        if mode is None:
            environment.delenv(SWITCH, raising=False)
        else:
            environment.setenv(SWITCH, mode)
        _, _, spec = runner.prepare(options, printer=lambda _message: None)
    expected = "off" if mode is None else mode
    effective = spec["environment"].get(SWITCH)
    assert effective == expected, f"{SWITCH} in run spec with shell value {mode!r}: {effective!r}"
    if mode is not None:
        assert spec["environment_sources"].get(SWITCH) == f"ambient:{SWITCH}"
    return effective


@pytest.mark.parametrize("baseline", ["7467debf1", "911db220e"])
def test_bw96_pinned_under_cap_wires_are_identical(tmp_path, monkeypatch, baseline):
    reference = FIXTURES / f"working_set_reference_{baseline}.json.gz"
    with gzip.open(reference, "rt", encoding="utf-8") as stream:
        expected = json.load(stream)
    assert expected["schema"] == "working-set-reference/1"
    assert expected["baseline"].startswith(baseline)

    assert _prepared_switch(tmp_path / "default", monkeypatch, None) == "off"
    modes = [_prepared_switch(tmp_path / mode, monkeypatch, mode) for mode in ("off", "on")]
    monkeypatch.setenv(SWITCH, modes[0])
    snapshots = [recorded_snapshot(), *(snapshot for snapshot, _ in random_cases())]
    checked = 0
    for index, (snapshot, case) in enumerate(zip(snapshots, expected["cases"], strict=True)):
        prepared = case["prepared"]
        if prepared["$type"] == "kernel_working_set_prepare.Blocked":
            continue
        assert prepared["$type"] == "kernel_working_set_prepare.PreparedCandidate"
        pinned = bytes.fromhex(prepared["fields"]["rendered"]["fields"]["wire"]["$bytes"])
        assert 0 < len(pinned) <= snapshot.byte_cap, index

        wires = []
        for mode in modes:
            monkeypatch.setenv(SWITCH, mode)
            result = prepare_candidate(snapshot)
            assert isinstance(result, PreparedCandidate), (baseline, index, mode, result)
            wires.append(result.wire)
        off, on = wires
        assert off == pinned, (baseline, index, "off")
        assert on == off, (baseline, index, "on")
        checked += 1

    assert checked > 0
    _require_switch()


def test_bw96_is_registered_and_off_by_default(tmp_path, monkeypatch):
    _require_switch()
    shipped = json.loads((runner.ENGINE_DIR / "switch-registry.json").read_bytes())
    assert SWITCH in shipped["switches"]
    assert runner.OPT_IN_RUNNER_DEFAULTS[SWITCH] == "off"
    assert _prepared_switch(tmp_path, monkeypatch, None) == "off"


def test_profile_byte_wall_opt_ins_survive_runner_defaults(tmp_path, monkeypatch):
    from stateframe import profiles

    switches = ("STATEFRAME_A9_BYTE_WALL_RECOVERY", SWITCH)
    profile = tmp_path / "profile.json"
    profile_switches = profiles.load(profiles.DEFAULT)
    profile_switches.update({name: "on" for name in switches})
    profile.write_text(json.dumps({"schema": "stateframe-product-profile/1",
                                   "switches": profile_switches}),
                       encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "sample.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "test_sample.py").write_text(
        "def test_sample():\n    assert True\n", encoding="utf-8")
    options = runner.RunOptions(
        repo, "Inspect sample.py", Endpoint.from_args("http://127.0.0.1:8080/v1", "scripted", None),
        profile=str(profile), run_dir=tmp_path / "run",
        tool_settings=runner.ToolSettings(shell="off", run_env=False),
    )
    with monkeypatch.context() as environment:
        for name in runner.OPT_IN_SWITCHES:
            environment.delenv(name, raising=False)
        environment.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
        for name in switches:
            assert runner.resolve_opt_in_switches()[name] == "off"
        _, _, spec = runner.prepare(options, printer=lambda _message: None)

    for name in switches:
        assert spec["environment"][name] == "on"
        assert spec["environment_sources"][name] == f"profile:{profile}"


def test_bw96_explicit_on_reclaims_only_a_proven_duplicate_after_floor_exhaustion(monkeypatch):
    snapshot = _rank_one("plain", history=False).certificate.snapshot
    monkeypatch.setenv(SWITCH, "on")

    recovered = prepare_candidate(snapshot)
    assert isinstance(recovered, PreparedCandidate)
    assert recovered.total_bytes <= snapshot.byte_cap
    assert recovered.rendered.certificate.snapshot.fixed_body != snapshot.fixed_body
    assert verify_certificate(recovered.wire, recovered.rendered.certificate)

    monkeypatch.setenv(SWITCH, "off")
    legacy = prepare_candidate(snapshot)
    assert not isinstance(legacy, PreparedCandidate)
    assert legacy.reason is ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED
