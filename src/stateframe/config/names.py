"""Translate public configuration names without changing their runtime carriers."""
from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from threading import Lock

TELEMETRY_ENABLED_ENV = "STATEFRAME_TELEMETRY_EXPORT_ENABLED"

_warned: set[str] = set()
_warning_lock = Lock()


def canonical_env(name: str) -> tuple[str, bool]:
    """Return the public environment name and whether the supplied name is an alias."""
    from .catalog import by_env

    entry = by_env(name)
    if entry is None or not entry.env:
        return name, False
    return entry.env, entry.env != name


def canonical_cli(name: str) -> tuple[str, bool]:
    """Return the public flag and whether the supplied flag is an alias."""
    from .catalog import load

    for entry in load():
        if entry.cli and name in entry.old_cli:
            return entry.cli, entry.cli != name
    return name, False


def canonical_key(name: str) -> tuple[str, bool]:
    """Return the public TOML key and whether the supplied key is an alias."""
    from .catalog import KEY_ALIASES

    current = KEY_ALIASES.get(name)
    return (current, True) if current is not None else (name, False)


def legacy_telemetry_veto(value: str) -> tuple[bool, bool]:
    """Return (disabled, invalid) using the SDK's legacy environment rules."""
    lowered = value.lower()
    # The SDK checks the untrimmed string for the veto and trims for validation.
    return lowered == "true", bool(value) and lowered.strip() not in {"true", "false"}


def _legacy_telemetry_enabled(value: object, *, from_env: bool = False) -> tuple[object, bool]:
    """Translate the old SDK-disabled carrier to the positive setting."""
    if not isinstance(value, str):
        return value, False
    if from_env:
        disabled, invalid = legacy_telemetry_veto(value)
        return (value, False) if invalid else (not disabled, True)
    normalized = value.strip().lower()
    if normalized == "true":
        return False, True
    if normalized in {"false", ""}:
        return True, True
    return value, False


def legacy_carrier_value(entry, name: str, value: object) -> object:
    """Convert a canonical telemetry value for the legacy SDK environment reader."""
    if entry.key == "telemetry_export_enabled" and name == "OTEL_SDK_DISABLED":
        if type(value) is bool:
            return "false" if value else "true"
        return value
    return value


def _without_blank_env_aliases(env: Mapping[str, object]) -> tuple[dict[str, object], set[str]]:
    """Drop empty aliases while retaining standalone route values that require validation."""
    from ..routes import _ENV_PREFIX
    from .catalog import load

    entries = load()
    # Timeouts and candidate token counts can inherit. Other route aliases still go through
    # validation so, for example, an empty key name cannot inherit a credential.
    standalone_route_aliases = {
        name
        for entry in entries
        if entry.env and entry.env.startswith(_ENV_PREFIX)
        and not entry.env.endswith(("_TIMEOUT_SECONDS", "_CANDIDATE_TOKEN_COUNT"))
        and not (
            entry.env in env
            and isinstance(env[entry.env], str)
            and env[entry.env].strip()
        )
        for name in entry.old_env
        if name
    }
    aliases = {
        name
        for entry in entries
        if entry.env and entry.old_env
        for name in (entry.env, *entry.old_env)
        if name
    }
    removed = {
        name for name in aliases
        if name in env and name not in standalone_route_aliases
        and isinstance(env[name], str) and not env[name].strip()
    }
    return {name: value for name, value in env.items() if name not in removed}, removed


def _check_slot(
    supplied: Mapping[str, object], current: str, aliases: Mapping[str, str],
    notices: dict[str, str], *, key: str | None = None, negative: str | None = None,
    normalize: Callable[[object, str], tuple[object, bool]] | None = None,
) -> None:
    used = [alias for alias in aliases if alias != current and alias in supplied]
    if not used:
        return

    if current in supplied:
        first = current
    elif negative is not None and negative in supplied:
        first = negative
    elif key is not None and key in supplied:
        first = key
    else:
        first = used[0]
    value = normalize(supplied[first], first)[0] if normalize else supplied[first]
    for alias in used:
        other, valid = normalize(supplied[alias], alias) if normalize else (supplied[alias], True)
        if alias != first and other != value:
            from .resolver import ConfigError

            first_name = current if first == key else first
            raise ConfigError(f"Conflicting settings {first_name} and {alias}.")
        if valid:
            notices[alias] = aliases[alias]


def check_aliases(env: Mapping[str, object], cli: Mapping[str, object]) -> None:
    """Check explicit spellings within each precedence layer and warn on valid aliases.

    CLI values are parsed per spelling, including the polarity of boolean flags.
    The mappings are read-only here so callers can keep their existing carriers.
    """
    from .catalog import load
    from .resolver import ConfigError, REASONING_BUDGET_SETTINGS, _validate

    notices: dict[str, str] = {}
    environment, _ = _without_blank_env_aliases(env)
    for entry in load():
        if entry.env and entry.old_env and entry.key not in REASONING_BUDGET_SETTINGS:
            def normalize(value, name):
                if entry.key == "telemetry_export_enabled" and name in entry.old_env:
                    return _legacy_telemetry_enabled(value, from_env=True)
                if getattr(entry, "type", None) in {"bool", "int", "float"}:
                    try:
                        return _validate(entry, value, name, parse_text=True), True
                    except ConfigError:
                        # Leave the invalid value and its diagnostic to the original reader.
                        return value, False
                return value, True

            _check_slot(
                environment, entry.env, dict.fromkeys(entry.old_env, entry.env), notices,
                normalize=normalize,
            )
        if entry.cli and entry.old_cli:
            aliases = dict.fromkeys(entry.old_cli, entry.cli)
            aliases.update({"--no-" + old[2:]: "--no-" + entry.cli[2:]
                            for old in entry.old_cli if not old.startswith("--no-")})
            _check_slot(cli, entry.cli, aliases, notices, key=entry.key, negative="--no-" + entry.cli[2:])

    if notices:
        with _warning_lock:
            for old, current in notices.items():
                if old not in _warned:
                    replacement = current
                    if old == "OTEL_SDK_DISABLED":
                        replacement = (f"{current}=false to disable trace export "
                                       f"or {current}=true to enable it")
                    print(f"{old} is deprecated. Use {replacement}.", file=sys.stderr)
                    _warned.add(old)
