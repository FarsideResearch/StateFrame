"""The configuration commands and their catalog-driven reference formats."""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import os
import re
import stat
import sys
import tempfile
import tomllib
from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from ..engine.kernel_safe_paths import safe_expanduser
from ..redaction import redact_output_text, redact_setting_value

if TYPE_CHECKING:
    from .catalog import Entry

# The numeric positions are part of the catalog format.
SECTIONS = (
    ("model", "Model and endpoint", "Choose the model and the server that runs it."),
    ("limits", "Run limits and stopping", "Set limits on time, requests, and work."),
    ("context", "Context and memory", "Control how much information a model request can carry."),
    ("caching", "Prompt caching", "Reuse parts of requests when the server supports caching."),
    ("tools", "Tools and shell", "Choose which tools and shell commands are available."),
    ("editing", "Editing and mutations", "Control how changes are prepared and applied."),
    ("checks", "Checks and tests", "Choose how changes are verified."),
    ("parallel", "Parallel work and subframes", "Control how independent work runs in parallel."),
    ("chat", "Chat and resume", "Configure interactive sessions and continued runs."),
    ("speed", "Speed", "Tune how work is scheduled and reused."),
    ("storage", "Storage and logs", "Choose what to keep and where to store it."),
    ("observability", "Observability", "Choose which measurements to collect or export."),
    ("security", "Security and network", "Control access to the host and network."),
    ("experimental", "Experimental", "Try settings that are still being evaluated."),
)

_PUBLIC_CLASSES = ("user", "advanced", "experimental")
_SWITCH_ENV_NAME = re.compile(r"(?:STATEFRAME|REACT)_[A-Z0-9]+(?:_[A-Z0-9]+)*\Z")
_USER_FILE = Path(".config/stateframe/config.toml")
_ROUTES_FILE = Path(".stateframe/routes.toml")
_REFERENCE_START = "# >>> StateFrame configuration reference"
_REFERENCE_END = "# <<< StateFrame configuration reference"
_REFERENCE_TEXT = "# |"
_REFERENCE_EXAMPLE = " # Reference example"
_REFERENCE_LINES = "# Reference line hashes: "


def _catalog() -> list[Entry]:
    from .catalog import load

    return load()


def _ordered(entries: Iterable[Entry]) -> list[list[Entry]]:
    sections: list[list[Entry]] = [[] for _ in SECTIONS]
    for entry in entries:
        if entry.class_ not in _PUBLIC_CLASSES:
            continue
        if not 1 <= entry.section <= len(SECTIONS):
            raise ValueError(f"invalid configuration section for {entry.key}")
        sections[entry.section - 1].append(entry)

    for entries_in_section in sections:
        entries_in_section.sort(key=lambda entry: (_PUBLIC_CLASSES.index(entry.class_), entry.key))
        keys = {entry.key for entry in entries_in_section}
        dependents: dict[str, list[Entry]] = {}
        roots = []
        for entry in entries_in_section:
            parent = next((key for key in entry.needs if key in keys and key != entry.key), None)
            if parent is None:
                roots.append(entry)
            else:
                dependents.setdefault(parent, []).append(entry)

        # Keep related settings by the switch they depend on, including chains.
        seen = set()
        ordered = []
        pending = list(reversed(roots + entries_in_section))
        while pending:
            entry = pending.pop()
            if entry.key in seen:
                continue
            ordered.append(entry)
            seen.add(entry.key)
            pending.extend(reversed(dependents.get(entry.key, [])))
        entries_in_section[:] = ordered
    return sections


def _literal(value: object) -> str:
    if isinstance(value, str):
        # TOML uses the same basic-string escapes as JSON apart from DEL and surrogate pairs.
        return json.dumps(value, ensure_ascii=False).replace("\x7f", r"\u007f")
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_literal(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{_literal(key)} = {_literal(item)}" for key, item in value.items()) + " }"
    if value is None:
        return "unset"
    return json.dumps(value, ensure_ascii=False)


def _choices(entry: Entry) -> str:
    if isinstance(entry.choices, Mapping):
        return ", ".join(f"{bound} {_literal(value)}" for bound, value in entry.choices.items())
    if entry.choices:
        return ", ".join(_literal(choice) for choice in entry.choices)
    if entry.type in {"bool", "boolean"}:
        return "true, false"
    return {"int": "integer", "float": "number", "str": "text"}.get(entry.type, entry.type)


def _when_to_change(entry: Entry) -> str:
    notes = [entry.help or entry.meaning]
    for note in (entry.reason, entry.cost_note):
        if note and note not in notes:
            notes.append(note)
    if entry.class_ == "experimental":
        notes.append("Compare task results, elapsed time, and model use before keeping this setting.")
    return " ".join(notes)


def _example(entry: Entry) -> object:
    if entry.default is not None:
        return entry.default
    if isinstance(entry.choices, Mapping):
        return entry.choices.get("min", 0)
    if entry.choices:
        return entry.choices[0]
    return {
        "bool": False, "boolean": False, "int": 0, "integer": 0,
        "float": 0.0, "number": 0.0, "list": [], "array": [], "list[str]": [],
        "dict": {}, "table": {},
    }.get(entry.type, "")


def _display_value(entry: Entry, value: object) -> object:
    return redact_setting_value(
        value, entry.key, entry.env, *getattr(entry, "old_env", ()),
        value_type=entry.type, catalog_known=True,
    )


def _switch_value(entry: Entry, value: object, aliases: Mapping[str, str] | None = None) -> object:
    """Normalize an environment/profile value to the catalog's effective value."""
    if not isinstance(value, str):
        return value
    normalized = value.strip()
    if aliases:
        normalized = aliases.get(normalized.lower(), normalized)
    if entry.env == "STATEFRAME_KEEP_RUN_ENV":
        normalized = {"true": "on", "yes": "on", "1": "on",
                      "false": "off", "no": "off", "0": "off"}.get(normalized.lower(), normalized)
    if entry.key == "checkpoint" and normalized.lower() == "on":
        return "save"
    if entry.key == "challenge_budget" and normalized.lower() == "off":
        return 0
    if entry.key == "edit_scope_widen":
        return {"off": "scoped", "on": "widen"}.get(normalized.lower(), normalized)
    if entry.type in {"int", "integer"}:
        numeric = normalized
        if entry.env == "STATEFRAME_ZERO_PROGRESS_NUDGE_STEP":
            numeric = numeric.replace(",", "").replace("_", "")
        if not re.fullmatch(r"[+-]?[0-9]+", numeric):
            return value
        return int(numeric)
    if entry.type in {"float", "number"}:
        try:
            parsed = float(normalized)
        except ValueError:
            return value
        return parsed if math.isfinite(parsed) else value
    if entry.type in {"bool", "boolean"}:
        if normalized.lower() in {"on", "true", "yes", "1"}:
            return True
        if normalized.lower() in {"off", "false", "no", "0", ""}:
            return False
    if entry.type == "enum":
        return normalized.lower()
    if entry.env == "STATEFRAME_PARALLEL_FORCE_MANIFEST" and normalized:
        try:
            return str(safe_expanduser(normalized).absolute())
        except (OSError, ValueError):
            return value
    return normalized


def _engine_switch_rows(entries: Iterable[Entry], profile_info: object,
                        environment: Mapping[str, str], resolved_values: Mapping[str, object],
                        resolved_sources: Mapping[str, str],
                        reasoning_budget_keys: Collection[str]) -> list[dict[str, object]]:
    """Resolve switch values from the profile, configuration, then supported shell overrides."""
    from .. import profiles, runner
    from ..engine import kernel_gap_switches
    from ..engine.kernel_launch_identity_cost import SIDE_CALL_REASONING_EFFORT_ENV

    by_env: dict[str, Entry] = {}
    for entry in entries:
        for name in filter(None, (entry.env, *getattr(entry, "old_env", ()))):
            by_env[name] = entry

    profile_info = profile_info if isinstance(profile_info, Mapping) else {}
    profile_values = profile_info.get("switches", {})
    if not isinstance(profile_values, Mapping):
        profile_values = {}
    profile_path = profile_info.get("path")
    default_profile = (not isinstance(profile_path, str) or
                       Path(profile_path).resolve() == profiles.profile_path(profiles.DEFAULT).resolve())
    gap_names = {
        *kernel_gap_switches.TRUTH_SWITCHES.values(),
        kernel_gap_switches.GUIDANCE_SWITCH,
        kernel_gap_switches.GUIDANCE_MODELS,
    }
    names = set(runner.engine_switches()) | set(runner.OPT_IN_SWITCHES) | gap_names
    names.update(name for name in profile_values if isinstance(name, str))
    names.update(name for name in by_env if name.startswith("REACT_"))
    # REACT_REQUEST_TIMEOUT_S stays profile-derived in legacy startup.
    permitted_environment = (
        set(runner.OPT_IN_SWITCHES) | set(runner.CHECK_SETTINGS) | set(runner.CHECKPOINT_ENV)
        | {"STATEFRAME_EXEC_RPC_SECONDS"}
    )
    # The runner carries shell reasoning settings only when the profile leaves them unset.
    permitted_environment.update({"REACT_REASONING_EFFORT", SIDE_CALL_REASONING_EFFORT_ENV} - profile_values.keys())

    rows = []
    for name in sorted(name for name in names if isinstance(name, str) and _SWITCH_ENV_NAME.fullmatch(name)):
        entry = by_env.get(name)
        if entry is None:
            continue
        candidates = tuple(dict.fromkeys((name, entry.env, *getattr(entry, "old_env", ()))))
        profile_name = next((candidate for candidate in candidates if candidate in profile_values), None)
        if profile_name is not None and not default_profile:
            value = _switch_value(entry, profile_values[profile_name])
            source = "profile"
        else:
            value = entry.default
            source = "default"

        config_source = resolved_sources.get(entry.key)
        if (entry.key in resolved_values and config_source in {"user", "project", "config"}):
            value = _switch_value(entry, resolved_values[entry.key])
            source = config_source

        carrier = next((candidate for candidate in candidates if candidate in permitted_environment), None)
        if carrier is not None:
            # Startup maps a canonical environment name to its existing runtime carrier.
            raw = environment.get(carrier, "")
            if not raw.strip() and entry.env:
                raw = environment.get(entry.env, "")
            if raw.strip() or (carrier == SIDE_CALL_REASONING_EFFORT_ENV and carrier in environment):
                value = _switch_value(entry, raw, runner.OPT_IN_ALIASES.get(carrier))
                source = "env"

        if entry.key in reasoning_budget_keys and entry.key in resolved_values:
            value = resolved_values[entry.key]
            source = resolved_sources[entry.key]

        rows.append({
            "env": name,
            "key": entry.key,
            "value": _display_value(entry, value),
            "default": _display_value(entry, entry.default),
            "source": source,
            "meaning": entry.meaning,
            "_changed": value != entry.default,
            "_enabled": _switch_enabled(value, entry),
        })
    return rows


def _switch_enabled(value: object, entry: Entry) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if value is None:
        return False
    normalized = str(value).strip().lower()
    if entry.type in {"int", "integer", "float", "number"}:
        try:
            return float(normalized) != 0 and math.isfinite(float(normalized))
        except ValueError:
            return False
    if entry.type in {"bool", "boolean"}:
        return normalized in {"on", "true", "yes", "1"}
    if entry.type == "enum" and entry.choices and not isinstance(entry.choices, Mapping):
        allowed = {str(choice).strip().lower() for choice in entry.choices}
        if normalized not in allowed:
            return False
    return normalized not in {"", "0", "false", "no", "off", "disabled", "none"}


def render_template(entries: Iterable[Entry] | None = None) -> str:
    """Render a TOML file with every section and setting inactive."""
    lines = [
        _REFERENCE_START,
        f"{_REFERENCE_TEXT} Uncomment a section heading and the settings you want to change.",
        f"{_REFERENCE_TEXT} Settings left commented follow the defaults of the installed release.",
        f"{_REFERENCE_TEXT} If a default is unset, replace the example value before enabling it.",
    ]
    for (section, title, purpose), group in zip(SECTIONS, _ordered(_catalog() if entries is None else entries)):
        lines.extend([
            _REFERENCE_TEXT,
            f"{_REFERENCE_TEXT} {title}",
            f"{_REFERENCE_TEXT} {purpose}",
            f"# [{section}]{_REFERENCE_EXAMPLE}",
        ])
        for entry in group:
            meaning = " ".join(entry.meaning.split())
            when = " ".join(_when_to_change(entry).split())
            availability = " Experimental." if entry.class_ == "experimental" else ""
            default = _display_value(entry, entry.default)
            example = _display_value(entry, _example(entry))
            lines.extend([
                _REFERENCE_TEXT,
                f"{_REFERENCE_TEXT} {meaning}{availability}",
                f"{_REFERENCE_TEXT} Choices: {' '.join(_choices(entry).split())}",
                f"{_REFERENCE_TEXT} Default: {_literal(default)}",
                f"{_REFERENCE_TEXT} When to change: {when}",
                f"# {entry.key} = {_literal(example)}{_REFERENCE_EXAMPLE}",
            ])
    hashes = [_reference_hash(line.encode("utf-8")).decode("ascii") for line in lines[1:]]
    # Keep the manifest in short comments so editors can open and wrap the file normally.
    manifest = [_REFERENCE_LINES + " ".join(hashes[start:start + 8]) for start in range(0, len(hashes), 8)]
    lines[1:1] = manifest
    lines.append(_REFERENCE_END)
    return "\n".join(lines) + "\n"


def _markdown(value: str) -> str:
    return " ".join(value.split()).replace("|", r"\|")


def _code(value: str) -> str:
    value = _markdown(value)
    fence = "`" * (1 + max(map(len, re.findall(r"`+", value)), default=0))
    if value.startswith("`") or value.endswith("`"):
        value = f" {value} "
    return f"{fence}{value}{fence}"


def render_guide(entries: Iterable[Entry] | None = None) -> str:
    """Render the checked-in guide and its public settings reference."""
    lines = [
        "# Configuration",
        "",
        "## Create and inspect a configuration",
        "",
        "Run `stateframe config init` to create `~/.config/stateframe/config.toml` with",
        "every setting commented out. To create a project file, run",
        "`stateframe config init --path stateframe.toml` from the project directory.",
        "Uncomment the section heading and each setting you want to set. If a section",
        "already has an active heading, add settings under that heading.",
        "The default command also creates the commented routing example if it is missing.",
        "",
        "| Command | What it does |",
        "| --- | --- |",
        "| `stateframe config show` | Shows effective settings, active engine switches, "
        "and their sources. Use `--json` for machine-readable output. |",
        "| `stateframe config explain KEY` | Describes a setting, its choices, and when to change it. |",
        "| `stateframe config check FILE` | Validates a file and reports the first problem. Use `--json` for a structured result. |",
        "| `stateframe config diff` | Shows effective values that differ from built-in defaults. "
        "Use `--json` for machine-readable output. |",
        "| `stateframe config update` | Refreshes the reference while preserving your lines byte for byte. |",
        "",
        "Pass `--config FILE` to `show` or `diff` to include an explicit file. Pass",
        "`--path FILE` to `update` to refresh a file other than your user configuration.",
        "Use `show --mode chat` or `diff --mode chat` for chat defaults. Chat asks",
        "before running shell commands by default. The default inspection mode is `run`.",
        "`check` applies project restrictions to files named `stateframe.toml`.",
        "Use `stateframe config init --routes` for the per-step model routing example.",
        "",
        "`stateframe config check FILE --json` prints one object and exits 0 for a valid",
        "file or 2 for an invalid file. The result has `file`, `valid`, and `problems`",
        "fields. Each problem has `key` (a dotted TOML key or null), `line` (1-based or",
        "null), `rule`, `message`, and `suggestion` (a replacement key or null). Both",
        "output formats use the same redacted message.",
        "",
        "| Rule | Meaning |",
        "| --- | --- |",
        "| `unknown_key` | No setting matches the key. |",
        "| `wrong_section` | The key belongs under a different heading. |",
        "| `duplicate_key` | A key or table appears twice. |",
        "| `wrong_type` | The value does not match the expected type or form. |",
        "| `out_of_range` | A number falls outside the accepted bounds. |",
        "| `bad_choice` | The setting does not accept the selected value. |",
        "| `malformed_toml` | The file could not be read as TOML. |",
        "| `internal_key` | The setting is reserved for the runtime. |",
        "| `not_project_safe` | The setting requires an operator file. |",
        "| `world_readable` | The user file must be owned by and private to the current user. |",
        "| `cli_only_value` | The value requires an explicit command-line grant. |",
        "| `legacy_name` | Use the suggested current TOML key. |",
        "",
        "`stateframe config show --json` includes a `switches` array with each engine",
        "switch's effective value, catalog default, and source (`default`, `profile`, `user`,",
        "`project`, `config`, or `env`). For `REACT_REASONING_EFFORT` and",
        "`REACT_SIDE_CALL_REASONING_EFFORT`, a value set in the switch profile takes priority over the shell.",
        "`stateframe config diff --json` includes only settings and switches that differ from",
        "their catalog defaults.",
        "",
        "## Which value wins",
        "",
        "From highest to lowest priority, StateFrame uses a command-line flag, an",
        "environment variable, an explicit `--config FILE`, the project's",
        "`stateframe.toml`, your `~/.config/stateframe/config.toml`, the model",
        "profile, then the built-in default.",
        "The user config path is fixed. StateFrame does not read `XDG_CONFIG_HOME`.",
        "",
        "Set `[model].reasoning_budget_tokens` to change the main solver turns' thinking",
        "budget (default 4096). The run and chat flag is `--reasoning-budget-tokens`, and",
        "the environment and switch profile use `REACT_REASONING_BUDGET_TOKENS`.",
        "Embedded runs can use `RunOptions.reasoning_budget_tokens` or `extra_env`.",
        "",
        "Each configurable auxiliary budget has its own `[model]` key, flag and environment variable",
        "in the reference below. An explicit launcher environment takes precedence",
        "over the inherited shell at the environment layer. Startup reports conflicts",
        "and records the winner and conflicting inputs per setting in",
        "`spec.json` under `reasoning_budgets`.",
        "",
        "The design budget defaults to 4096 and participates in the cache key.",
        "DECIDE2 micro calls default to 0 and keep their thinking-off template.",
        "DECIDE2 work calls default to their request's `max_tokens`.",
        "Spec extraction, witness authoring and other auxiliary calls with unset",
        "defaults defer to the transport, where the answer reserve can add a budget.",
        "Public review and self-plan prefill previously read the same REACT budget",
        "as the solver and now start from independent 4096-token defaults.",
        "BIND_QUANTITY previously capped the shared budget at 1024 and now defaults",
        "to 1024. A zero plain-loop budget omits the provider field, and the previous",
        "`STATEFRAME_PLAIN_REASONING_BUDGET` environment spelling still works.",
        "",
        "The answer reserve can lower a budget to leave room for the reply. After",
        "a length cutoff, an unbounded primary request can retry with a fixed bound.",
        "`STATEFRAME_REASONING_PROFILE=off` in a custom profile uses an explicit zero, as do the scored",
        "System One and one-token decision protocols. The strict OpenAI-compatible",
        "transport omits the llama.cpp token field.",
        "",
        "Project files can set the keys marked **Yes** in the **Project file** column.",
        "Keep the user file private to your account. Authentication settings take the",
        "name of an environment variable. Keep its secret value in the environment.",
        "Internal settings are unavailable in configuration files.",
        "Use command-line flags to grant unrestricted shell access, disable the shell",
        "sandbox, grant full shell network access, or add shell allowlist or read entries.",
        "Configuration files can restrict shell access and turn on shell confirmation.",
        "Use `--web` to enable web fetching. A configuration file can set `web = false`.",
        "When a run loads a file that requests a command-line-only grant, it warns",
        "and ignores that value. `config check` reports it as invalid.",
        "",
        "Pass `--config FILE` to use a specific file with `run` or `chat`. Embedded",
        "runs read configuration files when their caller specifies `config_path` or",
        "sets `config_user=True`. Chat reads settings again for each task.",
        "Resume uses the recorded settings, including the selected switch profile and its",
        "routes. It reports changes to configuration and profile files read at run start.",
        "",
        "The telemetry commands `export` and `status` read the user configuration.",
        "Use `--stateframe-config FILE` to select a shared configuration explicitly.",
        "The exporter's own `--config FILE` keeps priority for settings it supplies.",
        "Telemetry export settings require operator configuration.",
        "",
        "## Settings reference",
        "",
        "The section names in code are the table headings to use in the TOML file.",
        "An unset default means the setting has no built-in value.",
        "",
        "<!-- Settings reference generated from the configuration catalog. -->",
    ]
    for (section, title, purpose), group in zip(SECTIONS, _ordered(_catalog() if entries is None else entries)):
        lines.extend(["", f"### {title}", "", f"{_code(f'[{section}]')}. {purpose}"])
        if not group:
            continue
        lines.extend([
            "",
            "| Key | Meaning | Choices | Default | Class | Status | Project file | When to change |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ])
        for entry in group:
            row = (
                _code(entry.key), _markdown(entry.meaning), _code(_choices(entry)),
                _code(_literal(_display_value(entry, entry.default))), entry.class_, entry.status,
                "Yes" if entry.project_safe else "No", _markdown(_when_to_change(entry)),
            )
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def register(commands: argparse._SubParsersAction) -> None:
    root = commands.add_parser("config", help="create and inspect configuration")
    actions = root.add_subparsers(dest="config_command", required=True)
    init = actions.add_parser("init", help="write a commented configuration file")
    init.add_argument("--path", type=Path, help="output file (default: ~/.config/stateframe/config.toml)")
    init.add_argument("--routes", action="store_true", help="write a per-step model routing example")
    show = actions.add_parser("show", help="show effective settings and their sources")
    explain = actions.add_parser("explain", help="explain a configuration key")
    explain.add_argument("key", metavar="KEY")
    check = actions.add_parser("check", help="validate a configuration file")
    check.add_argument("file", metavar="FILE", type=Path)
    check.add_argument("--json", action="store_true", help="print one JSON validation result")
    diff = actions.add_parser("diff", help="show values that differ from built-in defaults")
    update = actions.add_parser("update", help="refresh reference comments in a configuration file")
    update.add_argument("--path", type=Path, help="file to update (default: ~/.config/stateframe/config.toml)")
    for command in (show, diff):
        command.add_argument("--config", type=Path, metavar="FILE", help="include an explicit configuration file")
        command.add_argument("--mode", choices=("run", "chat"), default="run", help="which command's defaults to use")
        command.add_argument("--json", action="store_true", help="print settings and switches as JSON")


def _path(path: Path | None, home: Path | None, relative_default: Path = _USER_FILE) -> Path:
    if path is not None:
        return safe_expanduser(path)
    if home is None:
        raise ValueError("cannot find the home directory. To continue, set HOME or pass --path")
    return home / relative_default


def _file_identity(info: os.stat_result) -> tuple[int, int, int]:
    return info.st_dev, info.st_ino, info.st_ctime_ns


def _publish(path: Path, data: bytes, previous: os.stat_result | None = None) -> None:
    """Publish complete contents, refusing to clobber an existing file on init."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".stateframe-config-", delete=False) as output:
        staged = Path(output.name)
        try:
            output.write(data)
            output.flush()
            if previous is not None:
                os.chmod(staged, stat.S_IMODE(previous.st_mode) & 0o777)
            os.fsync(output.fileno())
            output.close()
            if previous is None:
                try:
                    os.link(staged, path)
                except FileExistsError as error:
                    raise FileExistsError(f"{path} already exists") from error
            else:
                if _file_identity(path.lstat()) != _file_identity(previous):
                    raise OSError(f"{path} changed while updating. Run config update again.")
                os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)


def _reference_hash(line: bytes) -> bytes:
    return hashlib.blake2b(line, digest_size=12).hexdigest().encode("ascii")


def _user_contents(contents: bytes, template: bytes) -> bytes:
    """Remove owned reference comments, leaving user lines in their original order."""
    from .catalog import key_aliases
    from .resolver import _field_paths, _statements

    lines = contents.splitlines(keepends=True)
    start, end, manifest = (
        part.encode("utf-8") for part in (_REFERENCE_START, _REFERENCE_END, _REFERENCE_LINES)
    )
    for start_index, line in enumerate(lines):
        body = line.rstrip(b"\r\n")
        if body == start:
            break
        stripped = body.lstrip(b" \t")
        if stripped and not stripped.startswith(b"#"):
            return contents
    else:
        return contents
    first = start_index + 1
    owned: Counter[bytes] = Counter()
    while first < len(lines) and lines[first].startswith(manifest):
        hashes = lines[first][len(manifest):].split()
        if not hashes or not all(re.fullmatch(rb"[a-f0-9]{24}", digest) for digest in hashes):
            break
        owned.update(hashes)
        first += 1
    if not owned:
        # Older templates have no provenance. Recognize only lines that still
        # match the generated reference and retain ambiguous comments.
        owned.update(_reference_hash(line) for line in template.splitlines()[1:-1]
                     if not line.startswith(manifest))
    retained: list[bytes] = []
    try:
        source = contents.decode("utf-8")
    except UnicodeDecodeError:
        return contents
    multiline = False
    for number, outside, _, _ in _statements(source):
        index = number - 1
        if index < first or index >= len(lines):
            continue
        line = lines[index]
        body = line.rstrip(b"\r\n")
        if not outside:
            multiline = True
            retained.append(line)
            continue
        if body == end:
            candidate = b"".join(lines[:start_index] + retained + lines[index + 1:])
            if not retained:
                return candidate
            try:
                document = tomllib.loads(source)
                if multiline:
                    entries = {entry.key: entry for entry in _catalog()}
                    entries.update(key_aliases())
                    if any(key not in entries for _, key, _ in _field_paths(document, entries)):
                        return contents
                if repr(document) == repr(tomllib.loads(candidate.decode("utf-8"))):
                    return candidate
            except ValueError:
                pass
            return contents
        digest = _reference_hash(body)
        if owned[digest]:
            owned[digest] -= 1
            continue
        retained.append(line)
    return contents


def _update(path: Path) -> None:
    previous = path.lstat()
    if not stat.S_ISREG(previous.st_mode):
        raise OSError(f"{path} must be a regular file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as source:
        if _file_identity(os.fstat(source.fileno())) != _file_identity(previous):
            raise OSError(f"{path} changed while opening. Run config update again.")
        original = source.read()
    template = render_template().encode("utf-8")
    if original.split(b"\n", 1)[0].endswith(b"\r"):
        template = template.replace(b"\n", b"\r\n")
    if original.startswith(template):
        return
    refreshed = template + _user_contents(original, template)
    if refreshed != original:
        _publish(path, refreshed, previous)


def _explain(key: str, entries: list[Entry]) -> None:
    from .catalog import key_aliases

    alias = key_aliases().get(key)
    if alias is not None:
        key = alias.key

    for (_, title, _), group in zip(SECTIONS, _ordered(entries)):
        for entry in group:
            if entry.key != key:
                continue
            print(f"{entry.key} ({title})")
            print(entry.meaning)
            print(f"Choices: {_choices(entry)}")
            default = _display_value(entry, entry.default)
            print(f"Default: {_literal(default)}")
            print(f"Availability: {entry.class_}, {entry.status}")
            print(f"When to change: {_when_to_change(entry)}")
            print(f"Project file: {'allowed' if entry.project_safe else 'unavailable'}")
            if entry.env:
                print(f"Environment: {entry.env}")
            if entry.cli:
                print(f"Flag: {entry.cli}")
            return
    nearest = difflib.get_close_matches(key, [entry.key for entry in entries if entry.class_ in _PUBLIC_CLASSES], n=1)
    hint = f". Did you mean {nearest[0]}?" if nearest else ""
    raise ValueError(f"unknown configuration key {key!r}{hint}")


def _check(path: Path, home: Path | None, *, as_json: bool) -> int:
    from .resolver import ConfigError, check_file

    filename = redact_output_text(str(path))
    problems = []
    try:
        path = Path(os.path.abspath(safe_expanduser(path)))
        filename = redact_output_text(str(path))
        if home is not None and path == (home / _USER_FILE).absolute():
            source = "user"
        else:
            source = "project" if path.name == "stateframe.toml" else "config"
        original = _file_identity(path.lstat())
        check_file(path, source)
        if _file_identity(path.lstat()) != original:
            raise ConfigError(f"{path}:1: file changed during validation", rule="malformed_toml", line=1)
    except OSError as error:
        problems.append({"key": None, "line": 1, "rule": "malformed_toml",
                         "message": f"{filename}:1: cannot read configuration file ({error.strerror})",
                         "suggestion": None})
    except ConfigError as error:
        problems.append({"key": redact_output_text(error.key) if error.key is not None else None,
                         "line": error.line, "rule": error.rule,
                         "message": redact_output_text(str(error)), "suggestion": error.suggestion})
    except (RuntimeError, ValueError) as error:
        problems.append({"key": None, "line": None, "rule": "malformed_toml",
                         "message": redact_output_text(str(error)), "suggestion": None})
    if as_json:
        print(json.dumps({"file": filename, "valid": not problems, "problems": problems}, ensure_ascii=False))
    elif problems:
        print(f"stateframe: config check: {problems[0]['message']}", file=sys.stderr)
    else:
        print(f"{filename}: valid configuration")
    return 2 if problems else 0


def _inspect(args: argparse.Namespace, home: Path | None) -> None:
    from .resolver import resolve

    cwd = Path.cwd()
    path = safe_expanduser(args.config) if args.config is not None else None
    resolved = resolve({}, os.environ, cwd, home or cwd, path, library=home is None)

    defaults = {}
    if args.mode == "chat":
        from ..cli import _default_tool_settings

        defaults["shell_ask"] = _default_tool_settings("chat").shell_ask
    shell_off = resolved.values.get("shell") == "off"
    entries = _catalog()
    setting_rows: list[dict[str, object]] = []
    text_sections: list[tuple[str, list[str]]] = []
    for (section, _, _), group in zip(SECTIONS, _ordered(entries)):
        rows = []
        for entry in group:
            if entry.key not in resolved.values:
                continue
            value = resolved.values[entry.key]
            source = resolved.sources[entry.key]
            default = defaults.get(entry.key, entry.default)
            if source == "default" and entry.key in defaults:
                value = default
            if source == "default" and entry.key == "run_environment" and shell_off:
                value, source = False, "derived from shell"
            if args.config_command == "diff":
                comparable = tuple(value) if isinstance(value, list) and isinstance(default, tuple) else value
                if comparable == default:
                    continue
            display_value = _display_value(entry, value)
            rows.append(f"{entry.key} = {_literal(display_value)}  ({source})")
            setting_rows.append({
                "key": entry.key,
                "env": entry.env,
                "value": display_value,
                "default": _display_value(entry, default),
                "source": source,
            })
        if rows:
            text_sections.append((section, rows))

    switch_rows = _engine_switch_rows(
        entries, getattr(resolved, "_profile", None), os.environ,
        resolved.values, resolved.sources, getattr(resolved, "_reasoning_budgets", {}),
    )
    if args.config_command == "diff":
        switch_rows = [row for row in switch_rows if row["_changed"]]

    if getattr(args, "json", False):
        public_switch_rows = [{key: value for key, value in row.items() if not key.startswith("_")}
                              for row in switch_rows]
        print(json.dumps({"settings": setting_rows, "switches": public_switch_rows},
                         indent=2, ensure_ascii=False))
        return

    for section, rows in text_sections:
        print(f"[{section}]")
        print("\n".join(rows))

    visible_switches = (switch_rows if args.config_command == "diff"
                        else [row for row in switch_rows if row["_enabled"]])
    if visible_switches:
        print("[engine switches]" if args.config_command == "diff" else "\nEngine switches")
        print("\n".join(
            f"{row['env']} = {_literal(row['value'])}  ({row['source']})"
            for row in visible_switches
        ))


def _write_route_example(path: Path, home: Path | None, *, only_missing: bool = False) -> None:
    from ..routes import example

    if only_missing and os.path.lexists(path):
        return
    if home is not None and path.parent == home / _ROUTES_FILE.parent:
        from ..state_dirs import private_directory

        private_directory(path.parent)
    else:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        _publish(path, example().encode("utf-8"))
    except FileExistsError:
        if not only_missing:
            raise
    else:
        print(f"wrote {path}")


def dispatch(args: argparse.Namespace, *, home: Path | None) -> int:
    command = args.config_command
    try:
        if command == "init":
            # Keep explicit calls using the established routing filename working.
            route_example = args.routes or (args.path is not None and args.path.name == "routes.toml")
            if route_example:
                _write_route_example(_path(args.path, home, _ROUTES_FILE), home)
            else:
                path = _path(args.path, home)
                path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                _publish(path, render_template().encode("utf-8"))
                print(f"wrote {path}")
                if args.path is None and home is not None:
                    _write_route_example(home / _ROUTES_FILE, home, only_missing=True)
        elif command == "update":
            path = _path(args.path, home)
            _update(path)
            print(f"updated {path}")
        elif command == "explain":
            _explain(args.key, _catalog())
        elif command == "check":
            return _check(args.file, home, as_json=args.json)
        else:
            _inspect(args, home)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"stateframe: config {command}: {redact_output_text(str(error))}", file=sys.stderr)
        return 2
    return 0
