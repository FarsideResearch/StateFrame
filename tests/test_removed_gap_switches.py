"""Removed never-acting switches must stay out of catalog, profiles and registry."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1] / "src" / "stateframe"
_REMOVED = (
    "STATEFRAME_GAPS_FAILURE_CARDS",
    "STATEFRAME_GAPS_SURFACE_COVERAGE",
    "STATEFRAME_GAPS_NAVIGATION",
    "STATEFRAME_GAPS_HYPOTHESIS_GUIDANCE",
    "STATEFRAME_GAPS_GUIDANCE_MODELS",
)
_KEPT = ("STATEFRAME_GAPS_WITNESSES", "STATEFRAME_LARGE_HYPOTHESIS_FILTER", "STATEFRAME_PROFILE_HYPOTHESIS_FILTER",
         "STATEFRAME_UNIT_PLAN_V2")


def _names(path: Path) -> set[str]:
    return set(json.loads(path.read_text(encoding="utf-8")))


def _catalog_names() -> set[str]:
    out: set[str] = set()
    for entry in json.loads((_ROOT / "config" / "catalog.json").read_text(encoding="utf-8")):
        out.update([entry["env"], *entry["old_env"]])
    return out


def _profile_names() -> set[str]:
    out: set[str] = set()
    for path in (_ROOT / "profiles").glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        out.update(data.get("switches", data))
    return out


def _registry_names() -> set[str]:
    data = json.loads((_ROOT / "engine" / "switch-registry.json").read_text(encoding="utf-8"))
    return set(data if isinstance(data, list) else data.get("switches", data))


@pytest.mark.parametrize("name", _REMOVED)
def test_removed_switch_is_absent_everywhere(name):
    assert name not in _catalog_names()
    assert name not in _profile_names()
    assert name not in _registry_names()


def test_removed_gap_modules_are_gone():
    engine = _ROOT / "engine"
    for module in ("failure_cards", "surface_coverage", "navigation", "hypothesis_recovery"):
        assert not (engine / f"kernel_gap_{module}.py").exists()


@pytest.mark.parametrize("name", _KEPT)
def test_kept_names_stay_declared(name):
    """Related names that remain must still be declared in the catalog or registry (not a liveness check)."""
    assert name in _catalog_names() or name in _registry_names()
