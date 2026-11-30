"""User-settable engine switches must accept exactly the values their protocol spec declares."""
from __future__ import annotations

import json

import pytest

from kernel_read_working_set import ReadWorkingSet, capacity
from stateframe import profiles, runner
from stateframe.endpoint import Endpoint
from stateframe.engine import kernel_protocol_spec

SPEC = {ref.name: ref for ref in kernel_protocol_spec._SWITCH_REFS}


@pytest.mark.parametrize("name", ["STATEFRAME_UNIT_PLAN_V2", "STATEFRAME_SEAM_RECALL"])
def test_unit_plan_switches_are_user_settable(name):
    assert name in runner.OPT_IN_SWITCHES, f"{name} is in the protocol spec but users cannot set it"


def test_opt_in_values_match_protocol_spec():
    # Class guard: a runner entry with a value list must not drift from the spec it passes through.
    drift = {
        name: (tuple(values), SPEC[name].values)
        for name, values in runner.OPT_IN_SWITCHES.items()
        if name in SPEC and values and set(values) != set(SPEC[name].values)
    }
    assert drift == {}


@pytest.mark.parametrize(("shell_value", "mode", "evicted"), [
    (None, "legacy", "observed_4.py"),
    ("   ", "legacy", "observed_4.py"),
    ("off", "legacy", "observed_4.py"),
    ("on", "on", "caller.py"),
])
def test_evictfix_profile_on_requires_shell_opt_in(tmp_path, monkeypatch, shell_value, mode, evicted):
    switch = "STATEFRAME_EVICTFIX"
    profile = tmp_path / "profile.json"
    switches = {**profiles.load(profiles.DEFAULT), switch: "on"}
    profile.write_text(json.dumps({"schema": "stateframe-product-profile/1", "switches": switches}),
                       encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "caller.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "test_caller.py").write_text("def test_caller():\n    assert True\n", encoding="utf-8")
    options = runner.RunOptions(
        repo, "Inspect caller.py", Endpoint.from_args("http://127.0.0.1:8080/v1", "scripted", None),
        profile=str(profile), run_dir=tmp_path / "run",
        tool_settings=runner.ToolSettings(shell="off", run_env=False),
    )
    for name in runner.OPT_IN_SWITCHES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    if shell_value is not None:
        monkeypatch.setenv(switch, shell_value)
    _, _, spec = runner.prepare(options, printer=lambda _message: None)

    for name in (switch, "KERNEL_RETAINED_WORKING_SET"):
        monkeypatch.setenv(name, spec["environment"][name])
    assert capacity() == 6
    working_set = ReadWorkingSet(capacity(), lambda *_args, **_fields: None)
    pages = [
        ("caller.py", "required_caller"),
        *((f"owner_{index}.py", "requested_owner") for index in range(1, 4)),
        *((f"observed_{index}.py", "observed") for index in range(4, 7)),
    ]
    for path, role in pages:
        working_set.remember({"reference": f"read:{path}", "path": path, "revision": "rev",
                              "start_line": 1, "freshness": "current", "content": "VALUE = 1\n",
                              "owner_role": role})

    assert [row["path"] for row in working_set.removed] == [evicted]
    assert {row["path"] for row in working_set.spans.values()} == {path for path, _ in pages} - {evicted}
    assert spec["environment"][switch] == mode
    expected_source = f"ambient:{switch}" if shell_value and shell_value.strip() else "runner:default-legacy"
    assert spec["environment_sources"][switch] == expected_source
