"""Deleted engine switches stay out of every registry, profile, doc and reader.

An old profile or exported environment that still carries one is told it is ignored,
never refused (the retired-switch table), so no recorded spec breaks.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from _stateframe_home import isolated_stateframe_home

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "stateframe"
sys.path.insert(0, str(SRC / "engine"))
import kernel_release_switch_registry as registry  # noqa: E402
from stateframe import runner  # noqa: E402

REMOVED = (
    "STATEFRAME_PLAN_OBSERVATION_VALUE",
    "STATEFRAME_SPEC_OBLIGATIONS",
    "STATEFRAME_CONVERGENCE_OBSERVER",
    "STATEFRAME_CONVERGENCE_OBSERVER_N",
    "REACT_PLAN_OBSERVATION_REASONING_BUDGET_TOKENS",
)
# STATEFRAME_SPEC_OBLIGATIONS_MAX_TOKENS sizes the extraction that the witness path shares, so it stays.
KEPT = ("STATEFRAME_SPEC_OBLIGATIONS_MAX_TOKENS", "STATEFRAME_SPEC_WITNESSES")


def _mentions(name: str) -> list[str]:
    """Files that name the switch as a whole word (a longer switch name does not count)."""
    pattern = re.compile(rf"(?<![A-Z0-9_]){re.escape(name)}(?![A-Z0-9_])")
    hits: list[str] = []
    for root in (SRC, ROOT / "docs" / "guide", ROOT / "examples"):
        for path in sorted(p for p in root.rglob("*")
                           if p.is_file() and p.suffix in {".py", ".json", ".md", ".toml"}):
            if path.name == "kernel_release_switch_registry.py":
                continue
            if pattern.search(path.read_text(encoding="utf-8", errors="replace")):
                hits.append(str(path.relative_to(ROOT)))
    return hits


@pytest.mark.parametrize("name", REMOVED)
def test_removed_switch_has_no_reader_registry_profile_or_doc(name):
    assert _mentions(name) == []


@pytest.mark.parametrize("name", REMOVED)
def test_removed_switch_is_not_a_runner_switch(name):
    assert name not in runner.OPT_IN_SWITCHES
    assert name not in runner.engine_switches()


@pytest.mark.parametrize("name", REMOVED)
def test_removed_switch_is_retired_not_unknown(name, monkeypatch):
    # The registry preflight resolves state under STATEFRAME_HOME; keep it off the real ~/.stateframe.
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    if name.partition("_")[0] != "STATEFRAME":
        pytest.skip("only STATEFRAME_ switches pass through the registry preflight")
    assert name in registry.RETIRED_SWITCHES
    detail = registry.unconsumed_stateframe_switches({name: "on"})
    assert detail["unknown_switches"] == []
    assert detail["retired_switches"] == [name]


@pytest.mark.parametrize("name", KEPT)
def test_shared_extraction_switch_is_still_registered(name):
    data = json.loads((SRC / "engine" / "switch-registry.json").read_text(encoding="utf-8"))
    assert name in (data if isinstance(data, list) else data.get("switches", data))
