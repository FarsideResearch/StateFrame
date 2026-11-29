"""Shared profile edits for chain-parity runs with HERO behavior disabled."""

import json
from pathlib import Path

HERO_SIZING_SWITCHES = (
    "STATEFRAME_HERO_OUTPUT_TOKENS",
    "STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS",
    "STATEFRAME_HERO_MIN_OUTPUT_TOKENS",
)

HERO_VISIBLE_SWITCHES = (
    "STATEFRAME_HONEST_SUBMIT_VISIBLE_GATE",
    "STATEFRAME_GREEN_PARTIAL_DONE",
    "STATEFRAME_SIBLING_CUE",
    "STATEFRAME_VISIBLE_REFRESH",
)


def _predates_source_evidence(reference: Path) -> bool:
    registry = reference / "src/stateframe/engine/switch-registry.json"
    return not registry.exists() or (
        "STATEFRAME_HERO_SOURCE_EVIDENCE" not in json.loads(registry.read_bytes())["switches"]
    )


def worker_profile(tree: Path, *, reference: Path | None = None) -> dict:
    """Use the named release profile in both processes of a historical comparison."""
    profile = json.loads(((reference or tree) / "src/stateframe/profiles/r2hc3.json").read_bytes())
    if reference is not None and tree != reference and _predates_source_evidence(reference):
        profile["switches"]["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
    return profile


def historical_profile_args(engine: Path, reference: Path, env: dict[str, str]) -> list[str]:
    """Start both CLIs with the predecessor's profile and source fitting."""
    if engine != reference and _predates_source_evidence(reference):
        env["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
    return ["--profile", str(reference / "src/stateframe/profiles/r2hc3.json")]


def remove_hero_visible_switches(profile: dict[str, object]) -> None:
    switches = profile.get("switches")
    if not isinstance(switches, dict):
        raise ValueError("profile switches must be a mapping")
    for name in HERO_VISIBLE_SWITCHES:
        switches.pop(name, None)


def disable_hero_profile(profile: dict[str, object]) -> None:
    switches = profile.get("switches")
    if not isinstance(switches, dict):
        raise ValueError("profile switches must be a mapping")
    has_sizing = any(name in switches for name in HERO_SIZING_SWITCHES)
    has_source_evidence = "STATEFRAME_HERO_SOURCE_EVIDENCE" in switches
    for name in HERO_SIZING_SWITCHES:
        switches.pop(name, None)
    remove_hero_visible_switches(profile)
    switches.pop("REACT_REASONING_BUDGET_TOKENS", None)
    if has_sizing or has_source_evidence:
        switches["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
