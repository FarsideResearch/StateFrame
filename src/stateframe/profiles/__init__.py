"""Shipped switch profiles. ``hosted`` is the default; ``r2hc3`` is the local-model profile."""
from __future__ import annotations

import json
from pathlib import Path

from ..engine.kernel_route_budget import LEGACY_MODE_ENV, MODE_ENV, warn_legacy_switch

HERE = Path(__file__).resolve().parent
DEFAULT = "hosted"
# The local-model profile: no provider defaults, endpoint and model are always explicit.
LOCAL = "r2hc3"
PRIVILEGED_PREFIXES = ("STATEFRAME_SHELL", "STATEFRAME_WEB", "STATEFRAME_TOOLS",
                       "STATEFRAME_HOST_MODE", "STATEFRAME_HOST_AUTHORIZATION",
                       "STATEFRAME_HOST_SANDBOX", "STATEFRAME_RUN_ENV", "STATEFRAME_GIT_TOOL",
                       "STATEFRAME_TOOL_SETTINGS", "STATEFRAME_HOOK")


def available() -> list[str]:
    return sorted(p.stem for p in HERE.glob("*.json"))


def profile_path(name: str) -> Path:
    path = Path(name)
    return path if path.suffix else HERE / f"{name}.json"


def load(name: str) -> dict[str, str]:
    """Switch values of a profile (a name from ``available()`` or a path to a profile file)."""
    path = profile_path(name)
    if not path.is_file():
        raise ValueError(f"unknown profile {name!r}; available: {', '.join(available())}")
    return profile_switches(json.loads(path.read_text()), path)


def profile_switches(document: object, path: Path) -> dict[str, str]:
    if not isinstance(document, dict) or document.get("schema") != "stateframe-product-profile/1":
        raise ValueError(f"{path.name} is not a StateFrame product profile")
    switches = document.get("switches")
    if not isinstance(switches, dict):
        raise ValueError(f"{path.name}: switches must be an object")
    switches = dict(switches)
    warn_legacy_switch(switches, source="profile")
    if LEGACY_MODE_ENV in switches:
        legacy = switches.pop(LEGACY_MODE_ENV)
        switches.setdefault(MODE_ENV, legacy)
    privileged = [key for key in switches if isinstance(key, str) and key.startswith(PRIVILEGED_PREFIXES)]
    if privileged:
        raise ValueError(f"{path.name}: privileged tool settings belong on the host CLI, not in profiles: "
                         + ", ".join(sorted(privileged)))
    # The product requires sealed typed frames; lean builds an append-only
    # transcript instead. Refuse before materialization, not at request 1.
    if str(switches.get("STATEFRAME_LEAN", "off")).strip().lower() != "off":
        raise ValueError("REFUSED LEAN_UNSUPPORTED: product runs require typed frames; "
                         "set STATEFRAME_LEAN=off and use the composed loop")
    return {str(k): str(v) for k, v in switches.items()}


HOST_FIELDS = ("endpoint", "model", "api_key_env", "allow_remote_endpoint")


def host_defaults(name: str) -> dict[str, object] | None:
    """Provider defaults a profile may carry in its optional ``host`` table.

    These are run-launch inputs (where the model is served and which environment variable
    holds its key), not engine switches. Returns ``None`` for a profile without them.
    """
    path = profile_path(name)
    if not path.is_file():
        return None
    host = json.loads(path.read_text()).get("host")
    if host is None:
        return None
    if not isinstance(host, dict) or set(host) - set(HOST_FIELDS):
        raise ValueError(f"{path.name}: host must be an object with only {', '.join(HOST_FIELDS)}")
    for field in ("endpoint", "model", "api_key_env"):
        if not isinstance(host.get(field), str) or not host[field].strip():
            raise ValueError(f"{path.name}: host.{field} must be a non-empty string")
    if not isinstance(host.get("allow_remote_endpoint", False), bool):
        raise ValueError(f"{path.name}: host.allow_remote_endpoint must be true or false")
    return dict(host)


def load_routes(name: str) -> object:
    """Read a profile's optional routing table separately from engine switches."""
    document = json.loads(profile_path(name).read_text())
    return document.get("routes", {})


def recorded_switches(name: str, configuration: dict | None) -> dict[str, str]:
    snapshot = configuration.get("profile") if configuration is not None else None
    return dict(snapshot["switches"]) if snapshot is not None else load(name)


def engine_source_summary() -> dict[str, object]:
    path = HERE.parent / "engine" / "ENGINE_SOURCE.json"
    if not path.is_file():
        return {}
    record = json.loads(path.read_text())
    return {k: record.get(k) for k in ("source_tree", "source_hash", "shipped_hash", "file_count", "release_manifest")}
