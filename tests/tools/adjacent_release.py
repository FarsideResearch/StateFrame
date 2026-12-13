"""Exact adjacent source used by the 0.12.17 release comparisons."""

import json
from pathlib import Path

from _hero_profile import drop_retired_switches

# Verified signed public StateFrame 0.12.16 merge.
ADJACENT_RELEASE = "e6735c0629a09b25dba6545f1b9772957add6f29"

PROFILE_PATH = Path("src/stateframe/profiles/r2hc3.json")
SWITCH_REGISTRY = Path("src/stateframe/engine/switch-registry.json")

_RETIRED_PROFILE_VALUES = {
    "STATEFRAME_GAPS_FAILURE_CARDS": "on",
    "STATEFRAME_GAPS_SURFACE_COVERAGE": "on",
    "STATEFRAME_GAPS_NAVIGATION": "on",
    "STATEFRAME_GAPS_HYPOTHESIS_GUIDANCE": "on",
    "STATEFRAME_GAPS_GUIDANCE_MODELS": "",
}


def write_shared_profile(reference: Path, path: Path, *checkouts: Path) -> Path:
    """Copy the historical profile after verifying only its known retirements on every modern tree."""
    profile = json.loads((reference / PROFILE_PATH).read_bytes())
    switches = profile["switches"]
    historical = set(json.loads((reference / SWITCH_REGISTRY).read_bytes())["switches"])
    for checkout in checkouts:
        registry = set(json.loads((checkout / SWITCH_REGISTRY).read_bytes())["switches"])
        retired = switches.keys() & (historical - registry)
        assert {name: switches[name] for name in retired} == _RETIRED_PROFILE_VALUES, checkout
    path.write_text(json.dumps(drop_retired_switches(profile)), encoding="utf-8")
    return path
