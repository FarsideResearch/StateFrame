"""Resolve operator and project settings before starting a run."""
from __future__ import annotations

import difflib
import hashlib
import json
import math
import os
import re
import stat
import sys
import tomllib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from .. import profiles, routes


class ConfigError(ValueError):
    """An invalid configuration setting or file."""

    def __init__(self, message: str, *, rule: str = "wrong_type", key: str | None = None,
                 line: int | None = None, suggestion: str | None = None):
        super().__init__(message)
        self.rule = rule
        self.key = key
        self.line = line
        self.suggestion = suggestion


@dataclass(frozen=True)
class _FileLocation:
    path: Path
    line: int
    key: str
    dotted_key: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.key}"

    def error(self, message: str, rule: str, suggestion: str | None = None) -> ConfigError:
        return ConfigError(f"{self}: {message}", key=self.dotted_key, line=self.line,
                           rule=rule, suggestion=suggestion)


@dataclass(frozen=True)
class Resolved:
    values: dict[str, object]
    sources: dict[str, str]
    _files: dict[str, str | None] = field(default_factory=dict, repr=False, compare=False)
    _locations: dict[str, _FileLocation] = field(default_factory=dict, repr=False, compare=False)
    _raw_env: dict[str, str] = field(default_factory=dict, repr=False, compare=False)
    _profile: dict | None = field(default=None, repr=False, compare=False)
    _reasoning_budgets: dict[str, dict] = field(default_factory=dict, repr=False, compare=False)


_SECTIONS = ("model", "limits", "context", "caching", "tools", "editing", "checks",
             "parallel", "chat", "speed", "storage", "observability", "security", "experimental")


@dataclass(frozen=True)
class _RetiredFileSetting:
    """Historical operator-file schema. A retired setting has no runtime carrier."""

    key: str
    section: int
    type: str
    choices: tuple | Mapping
    project_safe = False
    reason = "requires operator configuration"
    env = cli = None
    old_env = old_cli = ()


_SPEED_SECTION = _SECTIONS.index("speed") + 1
_RETIRED_FILE_SETTINGS = {entry.key: entry for entry in (
    _RetiredFileSetting("spec_obligations", _SECTIONS.index("checks") + 1, "bool", (True, False)),
    _RetiredFileSetting("estimate_planning_evidence_value", _SECTIONS.index("experimental") + 1,
                        "bool", (True, False)),
    _RetiredFileSetting("plan_observation_reasoning_budget_tokens", _SECTIONS.index("model") + 1,
                        "int", {"min": -1}),
    *(_RetiredFileSetting(key, _SPEED_SECTION, "enum", ("off", "on")) for key in
      ("design_call", "jit_clauses", "jit_coverage", "jit_untouched")),
    _RetiredFileSetting("design_call_prompt", _SPEED_SECTION, "str", ()),
    _RetiredFileSetting("jit_clauses_bytes", _SPEED_SECTION, "int", ()),
    _RetiredFileSetting("jit_clauses_timing", _SPEED_SECTION, "enum", ("after", "before")),
)}

_MAX_FILE_BYTES = 1024 * 1024
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_INTERPOLATION = re.compile(r"\$(?:[{(]|[A-Za-z_])|\{\{")
_KEY_PART = r"""(?:[A-Za-z0-9_-]+|"(?:[^"\\]|\\.)*"|'[^']*')"""
_KEY_PATH = rf"{_KEY_PART}(?:\s*\.\s*{_KEY_PART})*"
_ASSIGNMENT = re.compile(rf"\s*({_KEY_PATH})\s*=")
_HEADER = re.compile(rf"\s*\[\[?\s*({_KEY_PATH})\s*\]\]?\s*(?:#.*)?$")
_TRUE = {"1", "on", "true", "yes"}
_FALSE = {"0", "off", "false", "no"}

# These limits already apply at the existing run entry points. Catalog choices may
# also describe a range with min/max bounds or enumerate individual allowed values.
_BOUNDS = {
    "REACT_STEPS": (0, 500), "--max-turns": (0, 500), "STATEFRAME_CONTEXT_TOKENS": (1, None),
    "STATEFRAME_PROMPT_BUDGET": (1, None), "REACT_SLOT_ID": (0, None), "--slot": (0, None),
    "STATEFRAME_PUBLIC_CHECK_CPU_SECONDS": (0, 86400), "STATEFRAME_SEND_STALL_S": (10, 600),
    "STATEFRAME_TRANSPORT_BACKOFF_S": (0, 60), "STATEFRAME_STARTUP_PROBE_SECONDS": (None, 300),
    "STATEFRAME_PARALLEL_BYTE_TOKEN_HEADROOM_PCT": (0, 50),
    "STATEFRAME_PARALLEL_SUGGEST_MIN_UNITS": (2, 10000),
    "STATEFRAME_PARALLEL_SUGGEST_INPUT_SHARE_PCT": (1, 100),
    "STATEFRAME_PARALLEL_SUGGEST_EDIT_FRACTION_PCT": (1, 100),
    "STATEFRAME_PARALLEL_SUGGEST_TOKENS_PER_EDIT_LINE": (1, 10000),
    "STATEFRAME_STABLE_WIRE_HEADROOM": (1, None), "STATEFRAME_ZERO_PROGRESS_NUDGE_STEP": (1, None),
}
_REQUEST_CAP = "STATEFRAME_PER_REQUEST_TIMEOUT_S"
_POSITIVE = {
    "--timeout", "STATEFRAME_CHECK_STALL_SECONDS", "STATEFRAME_EXEC_RPC_SECONDS", _REQUEST_CAP,
    "STATEFRAME_STARTUP_PROBE_SECONDS", "STATEFRAME_QUEUE_WAIT_MAX_S", "STATEFRAME_PLAIN_WALL_S",
    "STATEFRAME_PARALLEL_INSPECT_SECONDS", "STATEFRAME_PARALLEL_CLEANUP_SECONDS",
    "STATEFRAME_PARALLEL_WATCHDOG_GRACE_SECONDS", "STATEFRAME_PARALLEL_HOST_RESPONSE_SECONDS",
    "STATEFRAME_PARALLEL_PREPARE_SECONDS",
    "REACT_REQUEST_TIMEOUT_S", "STATEFRAME_PROVIDER_LIVENESS_S",
}
_ENV_TYPES = {"env", "env_var", "env-var"}
_HOST_GRANTS = {"--yolo", "--container-is-sandbox", "--allow-source-tree",
                "--trust-skill-tools", "--shell-allow", "--shell-read"}
# Ignore grant-only values so a file cannot replace a narrower setting or stand
# in for a command-line grant. A real flag still takes precedence.
_CLI_ONLY_VALUES = {"--shell": "unrestricted", "--shell-network": "full",
                    "--shell-ask": False, "--web": True}
_HOST_ENV_PREFIXES = profiles.PRIVILEGED_PREFIXES
# These switches control behavior inside an already authorized shell tool.
_SHELL_BEHAVIOR_CARRIERS = {"STATEFRAME_SHELL_STATE", "STATEFRAME_SHELL_ENV_IDENTITY_EPOCH"}
# Catalog defaults describe the hosted profile. If the selected profile omits a
# setting, report the fallback its engine reader will actually use.
_SPEC_ENGINE_FALLBACKS = {
    "STATEFRAME_SPEC_WITNESSES": False,
    "STATEFRAME_SPEC_SOURCES": False,
    "STATEFRAME_SPEC_EXTRACTION_GUARDS": False,
    "STATEFRAME_SPEC_EXTRACTION_REASONING_EFFORT": "none",
    "STATEFRAME_SPEC_OBLIGATIONS_MAX_TOKENS": 6000,
    "STATEFRAME_WITNESS_MAX_RUNS": 0,
    "STATEFRAME_WITNESS_REVISION_BUDGET_S": 0.0,
    "STATEFRAME_CHECK_VALIDATOR": False,
    "STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT": "none",
    "STATEFRAME_CHECK_VALIDATOR_TIMING": "authoring",
}

REASONING_BUDGET_KEY = "reasoning_budget_tokens"
REASONING_BUDGET_FLAG = "--reasoning-budget-tokens"
REASONING_BUDGET_ENV = "REACT_REASONING_BUDGET_TOKENS"
DEFAULT_REASONING_BUDGET_TOKENS = 4096
LEGACY_PLAIN_BUDGET_ENV = "STATEFRAME_PLAIN_REASONING_BUDGET"


# None preserves an omitted field, or lets a request supply its own legacy default.
REASONING_BUDGET_SETTINGS: dict[str, tuple[str, int | None]] = {
    REASONING_BUDGET_KEY: (REASONING_BUDGET_ENV, DEFAULT_REASONING_BUDGET_TOKENS),
    "design_reasoning_budget_tokens": ("REACT_DESIGN_REASONING_BUDGET_TOKENS", 4096),
    "decision_micro_reasoning_budget_tokens": ("REACT_DECIDE2_MICRO_REASONING_BUDGET_TOKENS", 0),
    "decision_work_reasoning_budget_tokens": ("REACT_DECIDE2_WORK_REASONING_BUDGET_TOKENS", None),
    "bind_quantity_reasoning_budget_tokens": ("REACT_BIND_QUANTITY_REASONING_BUDGET_TOKENS", 1024),
    "spec_reasoning_budget_tokens": ("REACT_SPEC_REASONING_BUDGET_TOKENS", None),
    "witness_reasoning_budget_tokens": ("REACT_WITNESS_REASONING_BUDGET_TOKENS", None),
    "public_review_reasoning_budget_tokens": ("REACT_PUBLIC_REVIEW_REASONING_BUDGET_TOKENS", 4096),
    "plain_reasoning_budget_tokens": ("REACT_PLAIN_REASONING_BUDGET_TOKENS", 0),
    "self_plan_reasoning_budget_tokens": ("REACT_SELF_PLAN_REASONING_BUDGET_TOKENS", 4096),
    "summary_reasoning_budget_tokens": ("REACT_SUMMARY_REASONING_BUDGET_TOKENS", None),
    "turtle_reasoning_budget_tokens": ("REACT_TURTLE_REASONING_BUDGET_TOKENS", None),
    "public_identifier_slot_reasoning_budget_tokens": ("REACT_PUBLIC_IDENTIFIER_SLOT_REASONING_BUDGET_TOKENS", None),
    "long_horizon_reasoning_budget_tokens": ("REACT_LONG_HORIZON_REASONING_BUDGET_TOKENS", -1),
}
# Accepted for compatibility: the design call it tuned no longer exists, so a set value changes nothing.
_NO_EFFECT_BUDGET_KEY = "design_reasoning_budget_tokens"
_no_effect_warned = False
REASONING_BUDGET_CARRIERS = frozenset(env for env, _ in REASONING_BUDGET_SETTINGS.values())
_PLAIN_BUDGET_KEY = "plain_reasoning_budget_tokens"


def _parse_budget(raw: object, source: str, key: str) -> int:
    if type(raw) is int or isinstance(raw, str):
        try:
            value = int(raw)
        except ValueError:
            pass
        else:
            if value >= -1:
                return value
    raise ConfigError(f"{source}: {key} must be -1 or a nonnegative integer", key=key)


def reasoning_budget_tokens(environ: Mapping[str, str] | None = None, *,
                            key: str = REASONING_BUDGET_KEY,
                            request_default: int | None = None) -> int | None:
    """Read the sealed carrier, or use the setting's legacy default."""
    env, default = REASONING_BUDGET_SETTINGS[key]
    source = os.environ if environ is None else environ
    raw = source.get(env)
    if raw is None and key == _PLAIN_BUDGET_KEY:
        raw = source.get(LEGACY_PLAIN_BUDGET_ENV)
    if raw is None:
        return request_default if default is None else default
    return _parse_budget(raw, env, key)


def apply_optional_reasoning_budget(body: dict, *, key: str) -> None:
    """Add a configured budget when the call otherwise delegates to the provider."""
    budget = reasoning_budget_tokens(key=key)
    if budget is not None:
        body[REASONING_BUDGET_KEY] = budget


def resolve_reasoning_budget(flag: object, ambient: Mapping[str, str],
                             launcher: Mapping[str, str], profile: Mapping[str, str], *,
                             files: Mapping[str, int] | None = None,
                             key: str = REASONING_BUDGET_KEY) -> dict:
    """Resolve one setting and record disagreeing explicit sources."""
    env, default = REASONING_BUDGET_SETTINGS[key]
    files = files or {}

    def environment_layers(source: str, values: Mapping[str, str]):
        yield source, values.get(env)
        if key == _PLAIN_BUDGET_KEY:
            yield f"{source}:{LEGACY_PLAIN_BUDGET_ENV}", values.get(LEGACY_PLAIN_BUDGET_ENV)

    layers = (("cli", flag), *environment_layers("launcher", launcher),
              *environment_layers("env", ambient), ("config", files.get("config")),
              ("project", files.get("project")), ("user", files.get("user")),
              *environment_layers("profile", profile))
    winner = None
    conflicts = []
    for source, raw in layers:
        if raw is None:
            continue
        if winner is None:
            winner = {"source": source.split(":")[0], "value": _parse_budget(raw, source, key)}
            if ":" in source:
                winner["carrier"] = LEGACY_PLAIN_BUDGET_ENV
            continue
        try:
            value = _parse_budget(raw, source, key)
        except ConfigError:
            conflicts.append({"source": source, "invalid": True})
        else:
            if value != winner["value"]:
                conflicts.append({"source": source, "value": value})
    if winner is not None and key == _NO_EFFECT_BUDGET_KEY:
        _warn_no_effect_budget()
    return {**(winner or {"source": "default", "value": default}), "conflicts": conflicts}


def _warn_no_effect_budget() -> None:
    """Print one deprecation line per process when the retired design budget is set."""
    global _no_effect_warned
    if _no_effect_warned:
        return
    _no_effect_warned = True
    env = REASONING_BUDGET_SETTINGS[_NO_EFFECT_BUDGET_KEY][0]
    print(f"{_NO_EFFECT_BUDGET_KEY} ({env}, --design-reasoning-budget-tokens) is deprecated: "
          "the design call was removed, so this setting no longer affects any request.", file=sys.stderr)


def resolve_reasoning_budgets(flags: Mapping[str, object], ambient: Mapping[str, str],
                              launcher: Mapping[str, str], profile: Mapping[str, str], *,
                              files: Mapping[str, Mapping[str, int]] | None = None) -> dict[str, dict]:
    return {key: resolve_reasoning_budget(flags.get("--" + key.replace("_", "-")),
                                          ambient, launcher, profile, files=(files or {}).get(key), key=key)
            for key in REASONING_BUDGET_SETTINGS}


def reasoning_budget_environment(budgets: Mapping[str, dict], environment: dict[str, str]) -> None:
    """Seal the selected values and keep legacy plain carriers out of new child environments."""
    environment.pop(LEGACY_PLAIN_BUDGET_ENV, None)
    for key, budget in budgets.items():
        env, _ = REASONING_BUDGET_SETTINGS[key]
        if budget["value"] is not None:
            environment[env] = str(budget["value"])


def _host_grant_carrier(name: str) -> bool:
    return name.startswith(_HOST_ENV_PREFIXES) and name not in _SHELL_BEHAVIOR_CARRIERS


def _read_file(path: Path, source: str, *, follow_symlinks: bool = False) -> bytes | None:
    flags = os.O_RDONLY | os.O_NONBLOCK
    if not follow_symlinks:
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path, flags)
    except FileNotFoundError as error:
        if source == "config":
            raise ConfigError(f"{path}:1: configuration file does not exist",
                              rule="malformed_toml", line=1) from error
        return None
    except OSError as error:
        raise ConfigError(f"{path}:1: cannot open configuration file ({error.strerror})",
                          rule="malformed_toml", line=1) from error
    try:
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ConfigError(f"{path}:1: configuration must be a regular file",
                                  rule="malformed_toml", line=1)
            if source == "user" and info.st_uid != os.geteuid():
                raise ConfigError(f"{path}:1: user configuration must be owned by the current user",
                                  rule="world_readable", line=1)
            if source == "user" and info.st_mode & 0o077:
                raise ConfigError(f"{path}:1: user configuration must be private to its owner "
                                  "(writable only by its owner)", rule="world_readable", line=1)
            data = stream.read(_MAX_FILE_BYTES + 1)
    except OSError as error:
        raise ConfigError(f"{path}:1: cannot read configuration file ({error.strerror})",
                          rule="malformed_toml", line=1) from error
    if len(data) > _MAX_FILE_BYTES:
        raise ConfigError(f"{path}:1: configuration file exceeds 1 MiB", rule="malformed_toml", line=1)
    return data


def _inputs(cwd: Path, home: Path | None, config_path: Path | None, library: bool):
    if not library and home is not None:
        yield "user", (home / ".config" / "stateframe" / "config.toml").absolute()
    yield "project", (cwd / "stateframe.toml").absolute()
    if config_path is not None:
        yield "config", (cwd / config_path).absolute()


def _key_parts(expression: str) -> tuple[str, ...]:
    # Let the TOML parser decode quoted and dotted keys using the same rules as values.
    value = tomllib.loads(expression + " = 0")
    path = []
    while isinstance(value, dict):
        name, value = next(iter(value.items()))
        path.append(name)
    return tuple(path)


def _statements(text: str) -> Iterator[tuple[int, bool, re.Match[str] | None, re.Match[str] | None]]:
    """Yield each line with whether it starts outside a multiline TOML value."""
    quote = ""
    depth = 0
    for number, line in enumerate(text.split("\n"), 1):
        outside = not quote and not depth
        header = _HEADER.match(line) if outside else None
        assignment = _ASSIGNMENT.match(line) if outside else None
        yield number, outside, header, assignment
        if header:
            continue
        index = assignment.end() if assignment else 0
        while index < len(line):
            char = line[index]
            if quote:
                if char == "\\" and quote[0] == '"':
                    index += 2
                    continue
                if line.startswith(quote, index):
                    index += len(quote)
                    if len(quote) == 3:
                        # A valid multiline delimiter can include up to two content quotes.
                        while index < len(line) and line[index] == char:
                            index += 1
                    quote = ""
                    continue
            elif char == "#":
                break
            elif char in ("'", '"'):
                quote = char * 3 if line.startswith(char * 3, index) else char
                index += len(quote)
                continue
            elif char in {"[", "{"}:
                depth += 1
            elif char in {"]", "}"}:
                depth = max(0, depth - 1)
            index += 1


def _locations(text: str) -> dict[tuple[str, ...], int]:
    locations = {}
    table: tuple[str, ...] = ()
    for number, _, header, assignment in _statements(text):
        try:
            if header:
                table = _key_parts(header[1])
                locations.setdefault(table, number)
            elif assignment:
                locations.setdefault(table + _key_parts(assignment[1]), number)
        except tomllib.TOMLDecodeError:
            pass  # The document parser owns syntax diagnostics.
    return locations


def _toml(path: Path, data: bytes) -> tuple[dict, dict[tuple[str, ...], int]]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        line = data.count(b"\n", 0, error.start) + 1
        raise ConfigError(f"{path}:{line}: configuration must be UTF-8",
                          rule="malformed_toml", line=line) from None
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        # Python 3.11–3.13 report location in the message only.
        match = re.search(r" \(at line (\d+), column \d+\)$", str(error))
        line = getattr(error, "lineno", None) or (int(match[1]) if match else text.count("\n") + 1)
        message = getattr(error, "msg", re.sub(r" \(at .+\)$", "", str(error)))
        rule = "malformed_toml"
        if message == "Cannot overwrite a value":
            message = "duplicate key"
            rule = "duplicate_key"
        elif message.startswith("Cannot declare"):
            message = "duplicate table or key"
            rule = "duplicate_key"
        elif message.startswith("Expected ']'"):
            message = "Expected ']'"
        elif message in {"Unterminated string", "Expected \"'\""}:
            message = "Unterminated string"
        else:
            # Some TOML diagnostics quote the input. Keep source values out.
            message = "malformed TOML"
        key = _error_key(text, line)
        hint = f" near {key}" if key else ""
        raise ConfigError(f"{path}:{line}: {message}{hint}", rule=rule, key=key, line=line) from None
    except (RecursionError, ValueError):
        raise ConfigError(f"{path}:1: configuration contains an oversized or deeply nested value",
                          rule="malformed_toml", line=1) from None
    return document, _locations(text)


def _error_key(text: str, line: int) -> str | None:
    table: tuple[str, ...] = ()
    try:
        for number, _, header, assignment in _statements(text):
            if number > line:
                break
            if header:
                table = _key_parts(header[1])
                if number == line:
                    return ".".join(table)
            if assignment and number == line:
                return ".".join((*table, *_key_parts(assignment[1])))
    except tomllib.TOMLDecodeError:
        pass
    return None


def _field_paths(document: dict, entries: Mapping, prefix: tuple[str, ...] = ()):
    for part, value in document.items():
        path = (*prefix, part)
        key = ".".join(path)
        if not prefix and part in _SECTIONS and isinstance(value, dict):
            yield from _field_paths(value, entries, path)
            continue
        if (key not in entries and len(path) == 2 and path[0] in _SECTIONS and part in entries
                and entries[part].section == _SECTIONS.index(path[0]) + 1):
            key = part
        if key not in entries and isinstance(value, dict) and value and len(path) < 32:
            yield from _field_paths(value, entries, path)
        else:
            yield path, key, value


def _credential_kind(entry) -> str | None:
    if entry.type.lower() in _ENV_TYPES:
        return "reference"
    if (entry.type.lower() == "secret" or (entry.env or "").endswith("_HEADERS")
            or entry.key == "test_environment"):
        return "secret"
    names = (entry.key, entry.env, entry.cli, *entry.old_env, *entry.old_cli)
    for name in (name for name in names if isinstance(name, str)):
        normalized = re.sub(r"[^a-z0-9]+", "_", name.lower().lstrip("-")).strip("_")
        if normalized.endswith(("_key_environment_variable", "_api_key_env")):
            return "reference"
        parts = re.split(r"[_.-]+", name.lower().lstrip("-"))
        if parts[-1] in {"env", "environment"} and any(
                part in parts for part in ("key", "token", "password", "secret", "credential")):
            return "reference"
        if (parts[-1] in {"password", "secret", "credential", "token"}
                or tuple(parts[-2:]) in {("api", "key"), ("client", "key")}):
            return "secret"
    return None


def _file_value(value: object, entry, where: str) -> None:
    if _credential_kind(entry) == "secret":
        raise ConfigError(f"{where}: use a setting that names an environment variable for credentials")
    if isinstance(value, str):
        from ..redaction import setting_requires_redaction

        if "\0" in value or _INTERPOLATION.search(value):
            raise ConfigError(f"{where}: use literal values without interpolation")
        if (_url_has_credentials(value) or _credential_kind(entry) != "reference"
                and setting_requires_redaction(value, entry.key, entry.env, entry.cli,
                                               value_type=entry.type, catalog_known=True)):
            raise ConfigError(f"{where}: credentials must come from an environment variable")
    if isinstance(value, (list, dict)):
        items = value.values() if isinstance(value, dict) else value
        for item in items:
            if type(item) not in {bool, int, float, str, dict, list}:
                raise ConfigError(f"{where}: unsupported value in collection")
            if isinstance(item, float) and not math.isfinite(item):
                raise ConfigError(f"{where}: expected a finite number")
            _file_value(item, entry, where)


def _url_has_credentials(value: str) -> bool:
    protocol, separator, _ = value.partition("://")
    if not separator:
        return False
    if "=" in protocol:
        value = value.partition("=")[2]
    try:
        url = urlsplit(value)
    except ValueError:
        return True
    return bool(url.scheme and (url.username is not None or url.query or url.fragment))


def _validate(entry, raw: object, where: str, *, parse_text: bool = False) -> object:
    kind = entry.type.lower()
    array_item = kind.removeprefix("array<").removesuffix(">") if kind.startswith("array<") else None
    value = os.fspath(raw) if parse_text and isinstance(raw, os.PathLike) else raw
    if parse_text and isinstance(raw, str):
        text = raw.strip()
        try:
            if kind in {"bool", "boolean"} and text.lower() in _TRUE | _FALSE:
                value = text.lower() in _TRUE
            elif kind in {"int", "integer"}:
                if entry.env == "STATEFRAME_CHALLENGE_BUDGET" and text.lower() in {"", "off", "none", "false"}:
                    value = 0
                else:
                    value = int(text.replace(",", "").replace("_", ""))
            elif kind in {"float", "number"}:
                value = float(text)
            elif kind in {"array", "list", "list[str]", "string[]"} or array_item:
                value = text.split(",") if text else []
            elif kind in {"enum", "choice"} and entry.choices:
                value = next((choice for choice in entry.choices
                              if str(choice).lower() == text.lower()), raw)
                if entry.env == "STATEFRAME_EDIT_SCOPE_WIDEN":
                    value = {"off": "scoped", "on": "widen"}.get(text.lower(), value)
                if entry.env == "STATEFRAME_CHECKPOINT":
                    value = {"on": "save", "1": "save", "0": "off", "": "save"}.get(text.lower(), value)
        except ValueError:
            pass  # Report the same type error as a mistyped file value.

    expected = {
        "bool": (bool,), "boolean": (bool,), "int": (int,), "integer": (int,),
        "float": (int, float), "number": (int, float),
        "str": (str,), "string": (str,), "path": (str,), "url": (str,),
        "env": (str,), "env_var": (str,), "env-var": (str,), "secret": (str,),
        "list": (list,), "array": (list,), "string[]": (list,), "list[str]": (list,),
        "dict": (dict,), "object": (dict,), "table": (dict,),
        "enum": (str, bool, int, float), "choice": (str, bool, int, float),
    }.get("array" if array_item else kind)
    if expected is None:
        raise ConfigError(f"{where}: unsupported setting type {kind}")
    if type(value) not in expected or isinstance(value, float) and not math.isfinite(value):
        raise ConfigError(f"{where}: expected {kind}")
    if kind in {"list[str]", "string[]"} and not all(isinstance(item, str) for item in value):
        raise ConfigError(f"{where}: expected a list of strings")
    if array_item in {"string", "path"}:
        value = [os.fspath(item) if parse_text and isinstance(item, os.PathLike) else item for item in value]
        if not all(isinstance(item, str) for item in value):
            raise ConfigError(f"{where}: expected {kind}")
    if _credential_kind(entry) == "reference" and (
            not isinstance(value, str) or not _ENV_NAME.fullmatch(value)):
        raise ConfigError(f"{where}: expected an environment variable name")
    if entry.cli == "--parallel" and value not in {"off", "auto"} and (
            not isinstance(value, str) or not value.isascii() or not value.isdecimal() or int(value) < 1):
        raise ConfigError(f"{where}: out of range (expected off, auto, or a positive integer)",
                          rule="out_of_range")
    names = (entry.env, *entry.old_env, entry.cli, *entry.old_cli)
    if "--parallel-slots" in names:
        from ..parallel_resources import SlotPoolError, parse_slot_pool

        try:
            parse_slot_pool(value, source=where)
        except SlotPoolError as error:
            raise ConfigError(str(error)) from None
    if "STATEFRAME_PROVIDER" in names and value.strip():
        from ..runner import OPT_IN_SWITCHES

        allowed = OPT_IN_SWITCHES["STATEFRAME_PROVIDER"]
        if value.strip().lower() not in allowed:
            raise ConfigError(f"{where}: expected one of {', '.join(allowed)}", rule="bad_choice")
    if "STATEFRAME_LEAN" in (entry.env, *entry.old_env) and value not in ("off", False, 0):
        raise ConfigError(f"{where}: this run requires typed frames", rule="bad_choice")
    choices = entry.choices
    if choices and not isinstance(choices, Mapping) and not any(
            value == choice and type(value) is type(choice) for choice in choices):
        raise ConfigError(f"{where}: expected one of {', '.join(map(str, choices))}", rule="bad_choice")
    if type(value) in {int, float}:
        if value <= 0 and any(name in _POSITIVE for name in names):
            raise ConfigError(f"{where}: out of range (expected a positive value)", rule="out_of_range")
        low, high = next((_BOUNDS[name] for name in names if name in _BOUNDS), (None, None))
        if isinstance(choices, Mapping):
            low, high = choices.get("min", low), choices.get("max", high)
        if low is not None and value < low or high is not None and value > high:
            bounds = " and ".join(part for part in
                                  (f"at least {low}" if low is not None else "",
                                   f"at most {high}" if high is not None else "") if part)
            raise ConfigError(f"{where}: out of range (expected {bounds})", rule="out_of_range")
    return value


def _apply_file(path: Path, data: bytes, source: str, entries: Mapping, values: dict, sources: dict,
                locations: dict, *, checking: bool = False,
                grant_warnings: dict[str, str] | None = None) -> None:
    from . import names

    document, lines = _toml(path, data)
    seen: set[str] = set()
    for parts, key, raw in _field_paths(document, entries):
        line = next((lines[parts[:i]] for i in range(len(parts), 0, -1) if parts[:i] in lines), 1)
        location = _FileLocation(path, line, key, ".".join(parts))
        where = str(location)
        problem = location.error

        if len(parts) == 2 and parts[1] in entries and key not in entries:
            entry = entries[parts[1]]
            suggestion = f"{_SECTIONS[entry.section - 1]}.{entry.key}"
            raise problem(f"wrong section (use {suggestion})", "wrong_section", suggestion)
        if key not in entries:
            nearby = difflib.get_close_matches(parts[-1], entries, n=1)
            suggestion = nearby[0] if nearby else None
            hint = f" (did you mean {suggestion}?)" if suggestion else ""
            raise problem(f"unknown setting{hint}", "unknown_key", suggestion)
        entry = entries[key]
        canonical_key, is_alias = names.canonical_key(key)
        if canonical_key in seen:
            raise problem("duplicate key", "duplicate_key")
        seen.add(canonical_key)
        if getattr(entry, "class_", None) == "internal":
            raise problem("internal settings cannot be set in configuration files", "internal_key")
        if source == "project" and not entry.project_safe:
            reason = entry.reason or "requires operator configuration"
            raise problem(f"forbidden in project configuration ({reason})", "not_project_safe")
        if checking and (is_alias or parts == ("tools", "mutations")):
            suggestion = f"{_SECTIONS[entry.section - 1]}.{entry.key}"
            raise problem(f"legacy name (use {suggestion})", "legacy_name", suggestion)
        try:
            _file_value(raw, entry, where)
            if entry.key == "telemetry_export_enabled" and is_alias:
                value, valid = names._legacy_telemetry_enabled(raw)
                # The legacy TOML enum allowed "empty" and the exporter diagnoses it.
                if not valid and not (isinstance(raw, str) and raw.strip().lower() == "empty"):
                    raise ConfigError(f"{where}: expected one of true, false, empty", rule="bad_choice")
            else:
                value = _validate(entry, raw, where)
            if isinstance(value, str):
                _validate_file_string(entry, value, where)
            if entry.env and entry.env.startswith(routes._ENV_PREFIX):
                # Renamed settings still go through the existing route parser.
                for name in (*entry.old_env, entry.env):
                    try:
                        setting = routes.environment_field(name)
                    except routes.RouteError:
                        continue
                    if setting and routes.valid_role(setting[0]):
                        try:
                            routes._value(*setting, _env_value(value, entry, name), text_value=True)
                        except routes.RouteError as error:
                            raise ConfigError(f"{where}: {error}") from None
                        break
        except ConfigError as error:
            raise ConfigError(str(error), rule=error.rule, key=location.dotted_key, line=line) from None

        if entry.cli:
            flags = (entry.cli, *entry.old_cli)
            for flag in flags:
                try:
                    check_host_grant(flag, value, where)
                except ConfigError as error:
                    raise ConfigError(str(error), rule="cli_only_value", key=location.dotted_key, line=line) from None
            grant = next((flag for flag in flags if flag in _CLI_ONLY_VALUES
                          and value == _CLI_ONLY_VALUES[flag]), None)
            if grant:
                detail = f"{key} = {json.dumps(value)} can only be granted on the command line ({grant})"
                if checking:
                    raise problem(detail, "cli_only_value")
                if grant_warnings is not None:
                    grant_warnings.setdefault(grant, f"{where}: {detail}")
                continue
        if isinstance(entry, _RetiredFileSetting):
            print(f"stateframe: {location.dotted_key} is retired and ignored", file=sys.stderr)
            continue
        values[entry.key] = value
        sources[entry.key], locations[entry.key] = source, location


def _validate_file_string(entry, value: str, where: str) -> None:
    flags = {entry.cli, *entry.old_cli}
    if "--endpoint" in flags:
        from ..endpoint import EndpointError, normalize_base_url

        try:
            normalize_base_url(value)
        except EndpointError as error:
            raise ConfigError(f"{where}: {error}") from None
    if "--test-cmd" in flags or ("--check-cmd" in flags and value):
        from ..test_runners import parse_command

        try:
            parse_command(value)
        except ValueError as error:
            raise ConfigError(f"{where}: {error}") from None


def _resolve(cli: dict, env: Mapping, inputs: list, *, only_with_file: bool = False,
             extra_env: Mapping | None = None, checking: bool = False) -> Resolved | None:
    files = [(source, path, _read_file(path, source)) for source, path in inputs]
    if only_with_file and not any(data is not None for _, _, data in files):
        return None

    from . import catalog, names

    entries = catalog.by_key()
    file_entries = {**_RETIRED_FILE_SETTINGS, **entries, **catalog.key_aliases()}
    extra_env = extra_env or {}
    shell_env = env
    env = {**env, **extra_env}
    env, _ = names._without_blank_env_aliases(env)
    named_cli = {key: value for key, value in cli.items() if key != "--route"}
    if cli.get("--route"):
        for name, value in routes.cli_environment(cli["--route"]).items():
            if entry := catalog.by_env(name):
                named_cli[entry.key] = value
    for key, entry in entries.items():
        if key in cli and entry.cli and entry.cli not in cli:
            named_cli[entry.cli] = cli[key]
    names.check_aliases(dict(env), named_cli)

    values = {key: entry.default for key, entry in entries.items()}
    sources = dict.fromkeys(entries, "default")
    locations: dict[str, _FileLocation] = {}
    raw_env: dict[str, str] = {}
    budget_files: dict[str, dict[str, int]] = {key: {} for key in REASONING_BUDGET_SETTINGS}
    grant_warnings: dict[str, str] | None = {} if only_with_file else None
    for source, path, data in files:
        if data is not None:
            _apply_file(path, data, source, file_entries, values, sources, locations,
                        checking=checking, grant_warnings=grant_warnings)
            for key, budget_sources in budget_files.items():
                if sources.get(key) == source:
                    budget_sources[source] = values[key]

    profile = named_cli.get("--profile")
    profile_where = "--profile"
    for key, entry in entries.items():
        if entry.cli == "--profile" and profile is None:
            env_name = next((name for name in (entry.env, *entry.old_env) if name and name in env), None)
            if env_name is not None:
                profile, profile_where = env[env_name], env_name
            elif sources[key] != "default":
                profile, profile_where = values[key], locations[key]
    profile_path = profiles.profile_path(profile or profiles.DEFAULT).absolute()
    try:
        profile_data = _read_file(profile_path, "config", follow_symlinks=True)
        assert profile_data is not None
        profile_document = json.loads(profile_data)
        profile_values = profiles.profile_switches(profile_document, profile_path)
        profile_routes = profile_document.get("routes", {})
        _check_profile_credentials(profile_values, profile_routes)
    except ValueError as error:
        if isinstance(profile_where, _FileLocation):
            raise profile_where.error(str(error), "wrong_type") from None
        raise ConfigError(f"{profile_where}: {error}") from None
    from ..engine.kernel_launch_identity_cost import SIDE_CALL_REASONING_EFFORT_ENV
    from ..runner import (
        FRAME_CEILING_ENV,
        OPERATOR_CONTEXT_SETTINGS,
        SHELL_SETTINGS,
        USER_ENV,
    )

    operator_env = (SHELL_SETTINGS | set(USER_ENV) | set(OPERATOR_CONTEXT_SETTINGS)
                    | {"REACT_REASONING_EFFORT", SIDE_CALL_REASONING_EFFORT_ENV})
    frame_ceiling = env.get(FRAME_CEILING_ENV)
    if isinstance(frame_ceiling, str):
        frame_ceiling = frame_ceiling.strip()
        if frame_ceiling.lower() in {"", "env"}:
            del env[FRAME_CEILING_ENV]
        else:
            # Host sizing trims its input. The child requires a decimal carrier.
            env[FRAME_CEILING_ENV] = frame_ceiling
    for key, entry in entries.items():
        if key in REASONING_BUDGET_SETTINGS:
            continue
        if entry.env in _SPEC_ENGINE_FALLBACKS and sources[key] == "default":
            values[key] = _SPEC_ENGINE_FALLBACKS[entry.env]
        env_names = (entry.env, *entry.old_env)
        negative_aliases = ("--no-" + flag[2:] for flag in (entry.cli, *entry.old_cli)
                            if entry.old_cli and flag and not flag.startswith("--no-"))
        cli_names = (entry.cli, *negative_aliases, *entry.old_cli, key)
        profile_names = ("REACT_STEPS",) if entry.cli == "--max-turns" and not entry.env else env_names
        # The runner has historically ignored an ambient request cap. Enable
        # this carrier from a file (or explicit API environment) only.
        ambient = env
        # The engine's internal carriers cannot gain ambient authority from a
        # config file. Telemetry is owned by its own exporter and remains redacted
        # when recorded for inspection.
        internal_engine_input = (getattr(entry, "class_", None) == "internal"
                                 and any(name and name.startswith(("STATEFRAME_", "REACT_"))
                                         for name in env_names)
                                 and _credential_kind(entry) is None
                                 and not operator_env.intersection(env_names))
        # As in the runner, a side effort set in the profile takes precedence over the shell.
        if ("REACT_REQUEST_TIMEOUT_S" in env_names
                or _REQUEST_CAP in env_names and key not in locations or internal_engine_input
                or entry.env == SIDE_CALL_REASONING_EFFORT_ENV and entry.env in profile_values):
            ambient = extra_env
        for source, layer, aliases in (("cli", named_cli, cli_names), ("env", ambient, env_names),
                                       ("profile", profile_values, profile_names)):
            if source == "profile" and sources[key] != "default":
                break
            carrier = next((name for name in aliases if name and name in layer and layer[name] is not None), None)
            if carrier is not None:
                raw = layer[carrier]
                if key == "telemetry_export_enabled" and carrier in entry.old_env:
                    values[key], _ = names._legacy_telemetry_enabled(raw, from_env=True)
                else:
                    try:
                        values[key] = _validate(entry, raw, carrier, parse_text=True)
                    except ConfigError:
                        # Existing environment and profile readers own their own coercion,
                        # diagnostics and fallbacks. File inputs alone use the TOML schema.
                        if source == "cli":
                            raise
                        values[key] = raw
                if source == "env":
                    raw_env[key] = raw
                sources[key] = source
                locations.pop(key, None)
                break

    reasoning_budgets = resolve_reasoning_budgets(named_cli, shell_env, extra_env, profile_values,
                                                 files=budget_files)
    for key, budget in reasoning_budgets.items():
        if key not in entries:
            continue
        values[key] = budget["value"]
        sources[key] = budget["source"]
        if budget["source"] not in budget_files[key]:
            locations.pop(key, None)

    from ..engine.kernel_model_profile import LARGE_PROFILE, PROFILE_ENV, RELAXATION_ENV

    model_profile = next((values[key] for key, entry in entries.items()
                          if PROFILE_ENV in (entry.env, *entry.old_env)
                          and values[key] is not None), env.get(PROFILE_ENV))
    if model_profile == LARGE_PROFILE:
        model_defaults = set(RELAXATION_ENV.values())
        for key, entry in entries.items():
            if sources[key] == "default" and model_defaults.intersection((entry.env, *entry.old_env)):
                values[key] = _validate(entry, "on", key, parse_text=True)
                sources[key] = "profile"

    context_key = next((key for key, entry in entries.items()
                        if entry.env == "STATEFRAME_CONTEXT_TOKENS"), None)
    budget_key = next((key for key, entry in entries.items()
                       if "STATEFRAME_PROMPT_BUDGET" in (entry.env, *entry.old_env)), None)
    size_env = (*OPERATOR_CONTEXT_SETTINGS,
                "STATEFRAME_HERO_SOURCE_EVIDENCE", "STATEFRAME_WORKING_SET_ALLOCATOR",
                "STATEFRAME_AGENT_LOOP", "STATEFRAME_LEAN", "STATEFRAME_SOURCE_WORKING_SET",
                "STATEFRAME_DELIVER_REQUESTED_BYTES")
    by_env = {name: entry for entry in entries.values() for name in (entry.env, *entry.old_env)
              if name in size_env}
    size_entries = {name: by_env[name] for name in size_env if name in by_env}
    configured_size = {name: _env_value(values[entry.key], entry, name)
                       for name, entry in size_entries.items()
                       if sources[entry.key] not in {"default", "profile"} and values[entry.key] is not None}
    if configured_size or budget_key and sources[budget_key] == "default":
        from ..runner import RunError, resolve_context

        try:
            _, budget, _, _ = resolve_context({**profile_values, **configured_size}, environment={})
        except RunError as error:
            key = next((key for key in (budget_key, context_key, *(entry.key for entry in size_entries.values()))
                        if key in locations), None)
            if key:
                raise locations[key].error(str(error), "out_of_range") from None
        else:
            if budget_key and sources[budget_key] == "default" and values[budget_key] != budget:
                values[budget_key] = budget
                dependency = next((size_entries[name].key for name in configured_size), None)
                sources[budget_key] = f"derived from {dependency}" if dependency else "profile"

    mode_key, retention_key = "stable_wire", "source_window_retention_tokens"
    where = locations.get(retention_key) or locations.get(mode_key)
    if where and str(values[mode_key]).strip().lower() == "on":
        from ..runner import _workspace_engine_imports

        with _workspace_engine_imports():
            from ..engine.kernel_stable_wire import HEADROOM_ENV, headroom_tokens

        try:
            headroom_tokens({HEADROOM_ENV: str(values[retention_key])})
        except ValueError as error:
            raise where.error(str(error), "out_of_range") from None

    if grant_warnings:
        from ..redaction import redact_output_text

        for warning in grant_warnings.values():
            print(f"stateframe: warning: {redact_output_text(warning)}", file=sys.stderr)
    return Resolved(values, sources, {str(path): hashlib.sha256(data).hexdigest() if data is not None
                                      else None for _, path, data in files}, locations, raw_env,
                    {"path": str(profile_path), "sha256": hashlib.sha256(profile_data).hexdigest(),
                     "switches": profile_values, "routes": profile_routes}, reasoning_budgets)


def _check_profile_credentials(switches: Mapping[str, str], tables: object) -> None:
    """Only replayable, non-secret profile inputs belong in a configured run record."""
    from ..redaction import _kind_for_name, redact_url_userinfo, setting_requires_redaction

    def contains_credentials(name: str, value: object) -> bool:
        if isinstance(value, dict):
            return any(contains_credentials(key, nested) for key, nested in value.items())
        if isinstance(value, list):
            return any(contains_credentials(name, nested) for nested in value)
        if name == "KERNEL_NATIVE_PREFIX_AUTHORITY" and value in ("0", "1"):
            return False  # A legacy engine mode, not an authorization credential.
        if _kind_for_name(name) in {"secret", "header", "reference"}:
            return setting_requires_redaction(value, name)
        return isinstance(value, str) and redact_url_userinfo(value) != value

    if any(contains_credentials(name, value) for name, value in switches.items()) or contains_credentials("", tables):
        raise ConfigError("profile credentials must come from an environment variable")


def resolve(cli: dict, env: Mapping, cwd: Path, home: Path, config_path: Path | None,
            library: bool = False) -> Resolved:
    """Resolve canonical keys, reading the user file only outside library mode."""
    result = _resolve(cli, env, list(_inputs(cwd, home, config_path, library)))
    assert result is not None
    return result


def resolve_for_run(cli: dict, env: Mapping, cwd: Path, home: Path | None, config_path: Path | None,
                    *, library: bool, extra_env: Mapping | None = None) -> Resolved | None:
    """Keep the existing startup path when there is no configuration file."""
    return _resolve(cli, env, list(_inputs(cwd, home, config_path, library)),
                    only_with_file=True, extra_env=extra_env)


def check_file(path: Path, source: str) -> None:
    """Validate just the named file under the rules for its location."""
    _resolve({}, {}, [(source, path)], checking=True)


def _env_value(value: object, entry, name: str) -> str:
    if isinstance(value, bool):
        if name.startswith(routes._ENV_PREFIX):
            return str(value).lower()
        if name == "STATEFRAME_ALLOW_REMOTE_ENDPOINT":
            return "1" if value else "0"
        if str(entry.default).lower() in {"0", "1"}:
            return "1" if value else "0"
        return "on" if value else "off"
    if isinstance(value, list):
        return ",".join(map(str, value))
    if name == "STATEFRAME_EDIT_SCOPE_WIDEN":
        return {"scoped": "off", "widen": "on"}.get(value, value)
    return str(value)


def _sensitive_value(value: object) -> bool:
    if isinstance(value, str):
        return _url_has_credentials(value)
    if isinstance(value, list):
        return any(map(_sensitive_value, value))
    if isinstance(value, dict):
        return any(map(_sensitive_value, value.values()))
    return False


def _valid_reference_name(value: object) -> bool:
    return isinstance(value, str) and _ENV_NAME.fullmatch(value) is not None


def run_record(resolved: Resolved, carriers: set[str]) -> dict:
    """Record effective settings and the existing, non-secret environment inputs."""
    from . import catalog
    from ..redaction import setting_requires_redaction

    entries = catalog.by_key()
    references = {value for key, value in resolved.values.items()
                  if _credential_kind(entries[key]) == "reference" and _valid_reference_name(value)}
    environment = {}
    unset = set()
    values = {}
    for key, value in resolved.values.items():
        entry = entries[key]
        # Preserve the original null or empty value for client keys with no credential.
        empty_client_key = key.endswith("_client_key") and value in (None, "")
        credential_kind = _credential_kind(entry)
        secret = credential_kind == "secret" and not empty_client_key
        invalid_reference = (credential_kind == "reference" and value not in (None, "")
                             and not _valid_reference_name(value))
        redaction_sensitive = setting_requires_redaction(
            value, entry.key, entry.env, entry.cli, *entry.old_env, *entry.old_cli,
            value_type=entry.type, catalog_known=True,
        )
        sensitive = (secret or invalid_reference or redaction_sensitive or _sensitive_value(value)
                     or any(name in references for name in (entry.env, *entry.old_env)))
        values[key] = "[redacted]" if sensitive else value
        if sensitive and resolved.sources[key] in {"user", "project", "config"}:
            raise ConfigError(f"{resolved._locations[key]}: credentials cannot be set in a configuration file")
        if sensitive:
            continue
        # A renamed setting still uses the carrier already consumed by the runner or engine.
        names = (entry.env, *entry.old_env)
        name = next((name for name in names if name and name in carriers
                     and not _host_grant_carrier(name)), None)
        if name is None:
            continue
        if value is None or resolved.sources[key] not in {"cli", "launcher", "env", "user", "project", "config"}:
            unset.add(name)
        else:
            if entry.key == "telemetry_export_enabled":
                from . import names

                environment[name] = names.legacy_carrier_value(entry, name, value)
            else:
                environment[name] = (resolved._raw_env[key] if key in resolved._raw_env
                                     else _env_value(value, entry, name))
    record = {"values": values, "sources": resolved.sources, "files": resolved._files,
              "environment": environment, "unset": sorted(unset - environment.keys())}
    if resolved._profile is not None:
        record["profile"] = resolved._profile
    if resolved._reasoning_budgets:
        record["reasoning_budget"] = resolved._reasoning_budgets[REASONING_BUDGET_KEY]
        record["reasoning_budgets"] = resolved._reasoning_budgets
    return record


def check_host_grant(flag: str, value: object, where: str) -> None:
    if (flag in _HOST_GRANTS and value) or flag == "--shell-sandbox" and value == "off":
        raise ConfigError(f"{where}: {flag} requires an explicit command-line grant")


def alias_carriers(env: Mapping[str, str], flags: Mapping[str, object] | None = None) -> dict[str, str | None]:
    """Keep unchanged runs on their original carriers, including when no file exists."""
    from . import catalog, names

    env, unset_aliases = names._without_blank_env_aliases(env)
    carriers: dict[str, str | None] = {name: None for name in unset_aliases}
    if flags is not None:
        names.check_aliases(env, flags)
    for entry in catalog.load():
        if entry.key not in REASONING_BUDGET_SETTINGS and entry.old_env and entry.env in env:
            carriers[entry.env] = None
            value = env[entry.env]
            if entry.key == "telemetry_export_enabled":
                try:
                    value = names.legacy_carrier_value(
                        entry, entry.old_env[0], _validate(entry, value, entry.env, parse_text=True))
                except ConfigError:
                    pass
            carriers.update({old: value for old in entry.old_env if old not in env})
    return carriers


@contextmanager
def carrier_scope(environment: Mapping[str, str | None]) -> Iterator[None]:
    """Use the existing environment readers for the lifetime of this run."""
    prior = {name: os.environ.get(name) for name in environment}
    try:
        for name, value in environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        yield
    finally:
        for name, value in prior.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def changed_files(record: Mapping) -> Iterator[str]:
    """Compare recorded file contents without parsing or using their current settings."""
    files = dict(record["files"])
    profile_path = None
    if profile := record.get("profile"):
        profile_path = profile["path"]
        files[profile_path] = profile["sha256"]
    for path, expected in files.items():
        try:
            data = _read_file(Path(path), "resume", follow_symlinks=path == profile_path)
            current = hashlib.sha256(data).hexdigest() if data is not None else None
        except ConfigError:
            yield path
            continue
        if current != expected:
            yield path


def recorded_environment(record: object, carriers: set[str]) -> dict[str, str | None]:
    """Validate the stored carrier names and file receipts before using them on resume."""
    if not isinstance(record, dict):
        raise ConfigError("recorded configuration must be an object")
    if "profile" in record:
        profile = record["profile"]
        if (not isinstance(profile, dict) or not isinstance(path := profile.get("path"), str)
                or not Path(path).is_absolute() or "\0" in path
                or not isinstance(digest := profile.get("sha256"), str)
                or not re.fullmatch(r"[a-f0-9]{64}", digest)
                or not isinstance(switches := profile.get("switches"), dict)
                or any(not isinstance(name, str) or name.startswith(profiles.PRIVILEGED_PREFIXES)
                       or not isinstance(value, str) or "\0" in name or "\0" in value
                       for name, value in switches.items()) or "routes" not in profile):
            raise ConfigError("recorded configuration has an invalid switch profile snapshot")
    files = record.get("files")
    if not isinstance(files, dict) or any(
            not isinstance(path, str) or not Path(path).is_absolute() or "\0" in path
            or digest is not None and (not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest))
            for path, digest in files.items()):
        raise ConfigError("recorded configuration has invalid file receipts")
    # Old records may list the retired plain-only carrier even on composed runs.
    recorded_carriers = carriers | {LEGACY_PLAIN_BUDGET_ENV}
    environment = record.get("environment")
    if not isinstance(environment, dict) or any(
            name not in recorded_carriers or _host_grant_carrier(name)
            or not isinstance(value, str) or "\0" in value
            for name, value in environment.items()):
        raise ConfigError("recorded configuration has invalid environment settings")
    unset = record.get("unset", [])
    if not isinstance(unset, list) or any(
            not isinstance(name, str) or name not in recorded_carriers or _host_grant_carrier(name)
            for name in unset):
        raise ConfigError("recorded configuration has invalid unset environment settings")
    restored = {**dict.fromkeys(unset), **environment}
    restored.pop(LEGACY_PLAIN_BUDGET_ENV, None)
    return restored
