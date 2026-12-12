"""Shared profile edits for chain-parity runs with HERO behavior disabled."""

import json
import re
import tempfile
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


# Removed from the product after historical releases shipped them. A historical profile that still
# names one makes the current engine refuse to seal request 1 (unconsumed settings), and the
# historical engine never acted on them, so both builds can drop them and stay on one wire.
RETIRED_NEVER_ACTING_SWITCHES = (
    "STATEFRAME_GAPS_FAILURE_CARDS",
    "STATEFRAME_GAPS_SURFACE_COVERAGE",
    "STATEFRAME_GAPS_NAVIGATION",
    "STATEFRAME_GAPS_HYPOTHESIS_GUIDANCE",
    "STATEFRAME_GAPS_GUIDANCE_MODELS",
)


def drop_retired_switches(profile: dict) -> dict:
    for name in RETIRED_NEVER_ACTING_SWITCHES:
        profile.get("switches", {}).pop(name, None)
    return profile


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
    if reference is not None and tree != reference:
        drop_retired_switches(profile)
    return profile


def historical_profile_args(engine: Path, reference: Path, env: dict[str, str]) -> list[str]:
    """Start both CLIs with the predecessor's profile and source fitting."""
    if engine != reference and _predates_source_evidence(reference):
        env["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
    source = reference / "src/stateframe/profiles/r2hc3.json"
    if engine == reference or not source.is_file():
        return ["--profile", str(source)]
    profile = json.loads(source.read_bytes())
    if not set(RETIRED_NEVER_ACTING_SWITCHES).intersection(profile.get("switches", {})):
        return ["--profile", str(source)]
    # Concurrent comparisons may share this pin. Give each child a complete,
    # private file without writing into the archived source.
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=reference.parent, prefix="r2hc3-", suffix=".json", delete=False,
    ) as adjusted:
        json.dump(drop_retired_switches(profile), adjusted)
    return ["--profile", adjusted.name]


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


_FRONT_DOOR_GOAL = re.compile(rb"(\[contract\] [A-Z_]+: goal=)[^;]*(; done=)")


def with_current_front_door_notice(wire: bytes, task: str = "") -> bytes:
    """Rewrite a pre-62fb5c54 wire's [contract] notice to the current wording.

    That commit stopped the notice from repeating the (possibly truncated) task; it now
    says "goal=the task above". Every other byte of a historical wire must still match.
    """
    return _FRONT_DOOR_GOAL.sub(rb"\1the task above\2", wire)


def first_wire_difference(actual: tuple[bytes, ...], expected: tuple[bytes, ...]) -> str:
    """Show the bytes around the first difference between two request tuples."""
    if len(actual) != len(expected):
        return f"request count {len(actual)} != {len(expected)}"
    for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
        if left != right:
            at = next((i for i, (x, y) in enumerate(zip(left, right, strict=False)) if x != y),
                      min(len(left), len(right)))
            lo = max(0, at - 300)
            return (f"request {index} differs at byte {at} (lengths {len(left)} vs {len(right)})\n"
                    f"expected: ...{right[lo:at + 300]!r}\nactual:   ...{left[lo:at + 300]!r}")
    return "identical"
