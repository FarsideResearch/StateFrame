"""Source-aware redaction for settings, URLs, and user-facing diagnostics."""
from __future__ import annotations

import json
import re
import shlex
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote_plus

_ENVIRONMENT_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_URL_SCHEME = re.compile(r"(?i)[A-Za-z][A-Za-z0-9+.-]*://")
_QUERY_SEPARATOR = re.compile(r"([&;])")
_OPENAI_KEY = re.compile(r"(?i)(?<![A-Za-z0-9])sk-(?!llama-)[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])")
_COMMAND_SETTINGS = frozenset({"test_command", "check_command"})
_TEST_NAME_PATTERN_OPTION = "--test-name-pattern"

_KNOWN_TYPES = {"bool", "enum", "env", "float", "int", "list[str]", "str"}
_TEXT_TYPES = {"env", "list[str]", "str", "string", "secret", "list", "array", "dict", "object", "table"}
_TYPE_ALIASES = {"boolean": "bool", "integer": "int", "number": "float", "string": "str"}
_REFERENCE_SUFFIXES = ("_key_environment_variable", "_api_key_env")
_DIRECT_REFERENCE_NAMES = {"api_key_env", "endpoint_key_environment_variable"}
_DIRECT_HEADER_NAMES = {"header", "headers"}
_CREDENTIAL_NAME_PARTS = (
    "token", "key", "secret", "passw", "pwd", "auth", "credential",
    "signature", "bearer", "jwt", "session", "cookie", "assertion",
)
_CREDENTIAL_NAME_EXACT_PARTS = {"sig"}
_CATALOG_CREDENTIAL_NAME_PARTS = {
    "auth", "authorization", "token", "key", "secret", "password", "passwd",
    "credential", "assertion", "signature", "sig", "jwt", "cookie", "session",
}
_ARGPARSE_MISSING_ARGUMENT = re.compile(
    r"argument --[A-Za-z][A-Za-z0-9_.-]*(?:/--[A-Za-z][A-Za-z0-9_.-]*)*: expected one argument\Z"
)
# The exact range guidance the argparse type functions in cli.py emit. They echo no supplied
# value, so they need no masking even when the option is outside the settings catalog.
# Literals only: a pattern would let a lowercase secret pass as guidance.
_ARGPARSE_RANGE_GUIDANCE = re.compile(
    r"argument --[A-Za-z][A-Za-z0-9_.-]*: must be (?:"
    + "|".join(re.escape(text) for text in (
        "0 (no limit) or between 1 and 500",
        "a positive integer",
        "off, auto, or a positive integer",
        "zero or a positive integer",
        "a nonnegative number of days",
    ))
    + r")\Z"
)
_REFERENCE_RECOVERY = re.compile(
    r"run: --api-key-env (?P<name>[A-Za-z_][A-Za-z0-9_]*) is not set; export it and resume\Z"
)
_RESUME_MISSING_CREDENTIAL = re.compile(
    r"stateframe: error: this run was started with --api-key-env "
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*), and (?P=name) is not set now; set it again, "
    r"or pass --api-key-env NAME to use another variable\Z"
)
_ENDPOINT_MISSING_CREDENTIAL = re.compile(
    r"(?:stateframe: error: )?--api-key-env (?P<name>[A-Za-z_][A-Za-z0-9_]*) "
    r"is not set in the environment\Z"
)
_PROJECT_REFERENCE_REFUSAL = re.compile(
    r".+:\d+: (?P<name>[A-Za-z_][A-Za-z0-9_]*): forbidden in project configuration "
    r"\((?P<reason>[^()\r\n]*)\)\Z"
)


def _normalize_name(name: object) -> str:
    if not isinstance(name, str) or not name:
        return ""
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name.lstrip("-"))
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()


def _catalog_alias_key(name: object) -> str:
    """Keep catalog aliases whole; in particular, preserve leading CLI dashes."""
    return name.casefold() if isinstance(name, str) and name else ""


def _credential_name(name: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "", name.lower())
    components = set(_normalize_name(name).split("_"))
    return (
        any(part in normalized for part in _CREDENTIAL_NAME_PARTS)
        or bool(components & _CREDENTIAL_NAME_EXACT_PARTS)
    )


def _is_header_name(name: object) -> bool:
    if not isinstance(name, str) or not name:
        return False
    normalized = re.sub(r"[^a-z0-9]+", "", name.lower())
    if normalized in {"header", "headers"} or normalized.endswith("headers"):
        return True
    return normalized.endswith("header") and any(
        token in normalized for token in _CREDENTIAL_NAME_PARTS
    )


def _canonical_type(value_type: str) -> str:
    normalized = value_type.strip().lower()
    return _TYPE_ALIASES.get(normalized, normalized)


def _catalog_kind(key: str, value_type: str) -> str:
    name = _normalize_name(key)
    kind = _canonical_type(value_type)
    if name in _DIRECT_REFERENCE_NAMES or name.endswith(_REFERENCE_SUFFIXES):
        return "reference"
    if name in _DIRECT_HEADER_NAMES or _is_header_name(key):
        return "header"
    if kind == "secret":
        return "secret"
    if name == "session_dir":
        return "public"  # The documented --session-dir value is a chat storage path.
    if (name, kind) == ("parallel_token_estimate_profile", "str"):
        return "public"  # The catalog entry selects a token-count calibration profile.
    # Catalog entries have already been resolved to their canonical key and declared type.
    # Keep their established whole-component classification; aliases are looked up exactly.
    if kind in _TEXT_TYPES and _CATALOG_CREDENTIAL_NAME_PARTS.intersection(name.split("_")):
        return "secret"
    if kind in _KNOWN_TYPES:
        return "public"
    return "unknown"


@lru_cache(maxsize=1)
def _catalog_name_kinds() -> dict[str, tuple[str, str]]:
    """Map every catalog key and alias to its classification and declared type."""
    path = Path(__file__).with_name("config") / "catalog.json"
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return {}
    if not isinstance(rows, list):
        return {}

    result: dict[str, tuple[str, str]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        key = row.get("key")
        value_type = row.get("type")
        if not isinstance(key, str) or not isinstance(value_type, str):
            continue
        classification = _catalog_kind(key, value_type)
        declared_type = _canonical_type(value_type)
        aliases: list[object] = [key, row.get("env"), row.get("cli")]
        for field in ("old_env", "old_cli"):
            values = row.get(field)
            if isinstance(values, list):
                aliases.extend(values)
        for alias in aliases:
            alias_key = _catalog_alias_key(alias)
            if alias_key:
                previous = result.get(alias_key)
                # A duplicate alias with conflicting metadata must fail closed.
                if previous is not None and previous != (classification, declared_type):
                    old_kind, old_type = previous
                    sensitive = {"secret", "header", "reference"}
                    classification = (
                        old_kind if old_kind in sensitive else
                        classification if classification in sensitive else
                        "unknown"
                    )
                    declared_type = old_type
                result[alias_key] = (classification, declared_type)
    return result


@lru_cache(maxsize=1)
def _catalog_cli_names() -> frozenset[str]:
    """Return only actual catalog CLI spellings, excluding keys and environment names."""
    path = Path(__file__).with_name("config") / "catalog.json"
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return frozenset()
    if not isinstance(rows, list):
        return frozenset()

    names: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        aliases: list[object] = [row.get("cli")]
        old_cli = row.get("old_cli")
        if isinstance(old_cli, list):
            aliases.extend(old_cli)
        names.update(
            normalized
            for alias in aliases
            if (normalized := _normalize_name(alias))
        )
    return frozenset(names)


@lru_cache(maxsize=1)
def _catalog_project_reasons() -> dict[str, str]:
    """Map catalog aliases to their fixed project-file refusal reason."""
    path = Path(__file__).with_name("config") / "catalog.json"
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return {}
    if not isinstance(rows, list):
        return {}

    reasons: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("reason"), str):
            continue
        aliases: list[object] = [row.get("key"), row.get("env"), row.get("cli")]
        for field in ("old_env", "old_cli"):
            values = row.get(field)
            if isinstance(values, list):
                aliases.extend(values)
        for alias in aliases:
            normalized = _normalize_name(alias)
            if normalized:
                reasons[normalized] = row["reason"]
    return reasons


def _is_catalog_project_reference_refusal(value: str) -> bool:
    match = _PROJECT_REFERENCE_REFUSAL.fullmatch(value)
    if match is None or _kind_for_name(match.group("name")) != "reference":
        return False
    reason = _catalog_project_reasons().get(_normalize_name(match.group("name")))
    return reason is not None and match.group("reason") == reason


def _kind_for_name(name: object, value_type: object = None) -> str:
    alias_key = _catalog_alias_key(name)
    if not alias_key:
        return "unknown"

    if _is_header_name(name):
        return "header"

    catalog_entry = _catalog_name_kinds().get(alias_key)
    if catalog_entry is not None:
        classification, catalog_type = catalog_entry
        if classification in {"secret", "header", "reference"}:
            return classification
        if value_type is None:
            return classification
        if not isinstance(value_type, str):
            return "unknown"
        supplied_type = _canonical_type(value_type)
        if supplied_type == "secret":
            return "secret"
        if supplied_type not in _KNOWN_TYPES or supplied_type != catalog_type:
            return "unknown"
        return classification

    normalized = _normalize_name(name)
    if normalized in _DIRECT_REFERENCE_NAMES or normalized.endswith(_REFERENCE_SUFFIXES):
        return "reference"
    if normalized in _DIRECT_HEADER_NAMES or normalized.endswith("_headers"):
        return "header"
    if isinstance(value_type, str) and value_type.strip().lower() == "secret":
        return "secret"
    if _credential_name(normalized):
        return "secret"
    return "unknown"


def _kind_for_catalog_names(
    names: tuple[object, ...], value_type: object, catalog: dict[str, tuple[str, str]],
) -> str:
    aliases: list[tuple[object, str]] = []
    for name in names:
        alias = _catalog_alias_key(name)
        if alias:
            aliases.append((name, alias))
    if not aliases:
        return "unknown"

    matches = [catalog[alias] for _name, alias in aliases if alias in catalog]
    sensitive = [
        kind for kind, _declared_type in matches
        if kind in {"secret", "header", "reference"}
    ]
    if sensitive:
        return sensitive[0]
    if value_type is None:
        if (
            matches
            and len(matches) == len(aliases)
            and all(kind == "public" for kind, _declared_type in matches)
        ):
            return "public"
        return "unknown"
    if not isinstance(value_type, str):
        return "unknown"

    supplied_type = _canonical_type(value_type)
    if supplied_type == "secret":
        return "secret"
    if supplied_type not in _KNOWN_TYPES:
        return "unknown"

    for name, alias in aliases:
        registered = catalog.get(alias)
        if registered is None:
            kind = _catalog_kind(name, value_type)
            normalized_name = _normalize_name(name)
            public_override = (
                normalized_name == "session_dir"
                or (normalized_name, supplied_type) == ("parallel_token_estimate_profile", "str")
            )
            if (
                kind == "public"
                and supplied_type in _TEXT_TYPES
                and not public_override
                and _credential_name(normalized_name)
            ):
                kind = "secret"
            declared_type = supplied_type
        else:
            kind, declared_type = registered
        if kind in {"secret", "header", "reference"}:
            return kind
        if kind != "public" or declared_type != supplied_type:
            return "unknown"
    return "public"


def _kind_for_names(
    names: tuple[object, ...], value_type: object = None, *, catalog_known: bool = False,
) -> str:
    catalog = _catalog_name_kinds()
    if catalog_known:
        return _kind_for_catalog_names(names, value_type, catalog)

    matches = [
        catalog[normalized]
        for name in names
        if (normalized := _catalog_alias_key(name)) in catalog
    ]
    sensitive = [kind for kind, _declared_type in matches if kind in {"secret", "header", "reference"}]
    if sensitive:
        return sensitive[0]

    for name in names:
        normalized = _catalog_alias_key(name)
        if normalized in catalog:
            continue
        kind = _kind_for_name(name, value_type)
        if kind in {"secret", "header", "reference"}:
            return kind

    if matches:
        if value_type is None:
            return "public" if all(kind == "public" for kind, _ in matches) else "unknown"
        if not isinstance(value_type, str):
            return "unknown"
        supplied_type = _canonical_type(value_type)
        if supplied_type == "secret":
            return "secret"
        if supplied_type not in _KNOWN_TYPES:
            return "unknown"
        return (
            "public"
            if all(kind == "public" and supplied_type == declared_type for kind, declared_type in matches)
            else "unknown"
        )

    return "unknown"


def _is_reference_value(value: object) -> bool:
    return isinstance(value, str) and _ENVIRONMENT_VARIABLE_NAME.fullmatch(value) is not None


def _is_empty(value: object) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _quoted_value(value: str) -> tuple[str, str, str]:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[0], value[1:-1], value[-1]
    return "", value, ""


def _mask_text_value(value: str) -> str:
    quote_start, _inner, quote_end = _quoted_value(value)
    return f"{quote_start}***{quote_end}"


def _is_sensitive_query_name(name: str) -> bool:
    return _credential_name(unquote_plus(name))


def _looks_like_token(value: str) -> bool:
    decoded = unquote_plus(value).strip()
    segments = decoded.split(".")
    if (
        len(segments) == 3
        and all(segment and all(char.isalnum() or char in "_-" for char in segment) for segment in segments)
        and all(len(segment) >= 10 for segment in segments)
    ):
        return True
    if len(decoded) < 16 or not all(char.isalnum() or char in "_-" for char in decoded):
        return False
    has_lower = any(char.islower() for char in decoded)
    has_upper = any(char.isupper() for char in decoded)
    has_digit = any(char.isdigit() for char in decoded)
    return (has_lower and has_upper and has_digit) or (len(decoded) >= 24 and has_digit)


def _redact_openai_keys(value: str) -> str:
    """Mask provider keys even when they are embedded in a public setting value."""
    return _OPENAI_KEY.sub("***", value)


def _sensitive_fragment(fragment: str) -> bool:
    decoded = unquote_plus(fragment)
    if "=" in decoded:
        return True
    return any(_looks_like_token(part) for part in re.split(r"[&;]", decoded))


def _url_authority_end(value: str, authority_start: int) -> int:
    endings = [index for marker in "/?#" if (index := value.find(marker, authority_start)) >= 0]
    return min(endings) if endings else len(value)


def _redact_url(url: str) -> str:
    scheme = _URL_SCHEME.match(url)
    if scheme is not None:
        authority_start = scheme.end()
        authority_end = _url_authority_end(url, authority_start)
        authority = url[authority_start:authority_end]
        if "@" in authority:
            host = authority.rpartition("@")[2]
            url = url[:authority_start] + "***@" + host + url[authority_end:]

    before_fragment, fragment_mark, fragment = url.partition("#")
    before_query, query_mark, query = before_fragment.partition("?")
    if query_mark:
        parts = _QUERY_SEPARATOR.split(query)
        for index in range(0, len(parts), 2):
            name, separator, _query_value = parts[index].partition("=")
            if separator and _is_sensitive_query_name(name):
                parts[index] = f"{name}{separator}***"
        query = "".join(parts)
    if fragment_mark and _sensitive_fragment(fragment):
        fragment = "***"
    return before_query + query_mark + query + fragment_mark + fragment


def _hard_url_end(value: str, start: int) -> int:
    ipv6_close = None
    scheme = _URL_SCHEME.match(value, start)
    if scheme is not None:
        authority_start = scheme.end()
        authority_end = _url_authority_end(value, authority_start)
        authority = value[authority_start:authority_end]
        host = authority.rpartition("@")[2]
        close = host.find("]")
        if host.startswith("[") and close > 0:
            ipv6_close = authority_start + len(authority) - len(host) + close
    endings = [
        index for marker in "\r\n\"'<>)]}"
        if (index := value.find(marker, start)) >= 0 and index != ipv6_close
    ]
    return min(endings) if endings else len(value)


def _url_span_end(value: str, start: int) -> int:
    hard_end = _hard_url_end(value, start)
    fragment_start = value.find("#", start, hard_end)
    first_space = next(
        (index for index in range(start, hard_end) if value[index].isspace()),
        hard_end,
    )
    if fragment_start >= 0 and _sensitive_fragment(value[fragment_start + 1:hard_end]):
        return hard_end
    return first_space


def _redact_urls_in_text(value: str) -> str:
    chunks: list[str] = []
    cursor = 0
    search_from = 0
    while match := _URL_SCHEME.search(value, search_from):
        start = match.start()
        end = _url_span_end(value, start)
        if end <= start:
            search_from = match.end()
            continue
        chunks.append(value[cursor:start])
        chunks.append(_redact_url(value[start:end]))
        cursor = end
        search_from = end
    if not chunks:
        return value
    chunks.append(value[cursor:])
    return "".join(chunks)


def redact_url_userinfo(value: str, *, verified_model: bool = False) -> str:
    """Mask embedded credentials and URL userinfo, query values, and fragments."""
    # Route preflight can identify a complete model name that resembles a key.
    # Embedded assignments and URLs still use the usual scan.
    if verified_model and _OPENAI_KEY.fullmatch(value):
        return value
    return _redact_embedded_credentials(value)


def _redact_header_value(value: object) -> object:
    if isinstance(value, str):
        if not value:
            return value
        fields = []
        for field in value.split(","):
            name, separator, field_value = field.partition("=")
            # A bare token with base64 padding has no header value to separate.
            if not separator or ":" in name or not field_value.strip("= \t\r\n"):
                fields.append("***")
                continue
            padding = field_value[:len(field_value) - len(field_value.lstrip())]
            fields.append(f"{name}{separator}{padding}***")
        return ",".join(fields)
    if isinstance(value, list):
        return [_redact_header_value(item) for item in value]
    if isinstance(value, dict):
        return {key: "***" if not _is_empty(item) else item for key, item in value.items()}
    return value


def _redact_embedded_credentials(value: str, *, command: bool = False) -> str:
    value = _redact_assignments(value, command=command)
    value = _redact_urls_in_text(value)
    return _redact_openai_keys(value)


def _redact_nested_urls(value: object) -> object:
    if isinstance(value, str):
        return _redact_embedded_credentials(value)
    if isinstance(value, list):
        return [_redact_nested_urls(item) for item in value]
    if isinstance(value, dict):
        return {key: _redact_nested_urls(item) for key, item in value.items()}
    return value


def redact_setting_value(
    value: object, *names: object, value_type: object = None, catalog_known: bool = False,
) -> object:
    """Redact values unless registered or supplied catalog metadata marks them public."""
    if _is_empty(value):
        return value
    kind = _kind_for_names(names, value_type, catalog_known=catalog_known)
    if kind == "reference":
        return value if _is_reference_value(value) else "***"
    if kind == "header":
        return _redact_header_value(value)
    if kind in {"secret", "unknown"}:
        return "***"
    return _redact_nested_urls(value)


def _parse_name(value: str, start: int, *, option: bool = False) -> tuple[str, int] | None:
    if start >= len(value):
        return None
    if option:
        if value.startswith("--", start):
            name_start = start + 2
        elif (value.startswith("-", start) and start + 1 < len(value)
              and (value[start + 1].isalpha() or value[start + 1] == "_")):
            name_start = start + 1
        else:
            return None
    else:
        if not (value[start].isalpha() or value[start] == "_"):
            return None
        name_start = start

    end = name_start
    while end < len(value) and (value[end].isalnum() or value[end] in "_.-"):
        end += 1
    if end == name_start:
        return None
    return value[start:end], end


def _assignment_at(value: str, start: int) -> tuple[str, int, int] | None:
    option = (
        value.startswith("--", start)
        or value.startswith("-", start) and start + 1 < len(value)
        and (value[start + 1].isalpha() or value[start + 1] == "_")
    )
    parsed = _parse_name(value, start, option=option)
    if parsed is None:
        return None
    name, name_end = parsed
    separator_pos = name_end
    while separator_pos < len(value) and value[separator_pos].isspace():
        separator_pos += 1
    if separator_pos >= len(value) or value[separator_pos] not in ":=":
        return None
    value_start = separator_pos + 1
    while value_start < len(value) and value[value_start].isspace():
        value_start += 1
    return name, separator_pos, value_start


def _quoted_span_end(value: str, start: int) -> int | None:
    quote = value[start]
    escaped = False
    for index in range(start + 1, len(value)):
        char = value[index]
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == quote:
            return index + 1
    return None


def _assignment_value_end(value: str, start: int) -> int:
    if start >= len(value):
        return start
    if value[start] in "\"'":
        return _quoted_span_end(value, start) or len(value)

    index = start
    while index < len(value):
        char = value[index]
        if char in "\"'":
            # A credential-bearing outer assignment can contain a quoted nested
            # field, as in Cookie: sid="value". Include that field before masking
            # the outer value so the scanner cannot stop at the opening quote.
            quoted_end = _quoted_span_end(value, index)
            if quoted_end is None:
                return len(value)
            index = quoted_end
            continue
        if char in ",;\r\n{}[]":
            return index
        if char.isspace():
            next_nonspace = index
            while next_nonspace < len(value) and value[next_nonspace].isspace():
                next_nonspace += 1
            if (_assignment_at(value, next_nonspace) is not None
                    or value.startswith("--", next_nonspace)):
                return index
            index = next_nonspace
            continue
        index += 1
    return len(value)


def _kind_for_text_name(name: str) -> str:
    return _kind_for_name(name)


def _command_requires_redaction(value: str) -> bool:
    # Use the same quoting rules as the test runner, including adjacent quoted
    # fragments which can hide an assignment in the original text.
    try:
        arguments = shlex.split(value)
    except ValueError:
        return _redact_embedded_credentials(value) != value

    scan_arguments = []
    follows_pattern_option = False
    for argument in arguments:
        option, _, inline_value = argument.partition("=")
        pattern = argument if follows_pattern_option else ""
        if option == _TEST_NAME_PATTERN_OPTION:
            pattern = inline_value
        follows_pattern_option = argument == _TEST_NAME_PATTERN_OPTION
        # A simple Node test name such as ^token=valid$ can have regex anchors.
        name, separator, marker = pattern.removeprefix("^").removesuffix("$").partition("=")
        if separator and name.casefold() == "token" and _is_reference_value(marker) and not _looks_like_token(marker):
            argument = argument.removesuffix(pattern) + marker
        scan_arguments.append(argument)
    scan_text = " ".join(scan_arguments)
    return _redact_embedded_credentials(scan_text, command=True) != scan_text


def setting_requires_redaction(
    value: object, *names: object, value_type: object = None, catalog_known: bool = False,
) -> bool:
    """Return whether a setting value is sensitive or unclassified for its source."""
    if _is_empty(value):
        return False
    kind = _kind_for_names(names, value_type, catalog_known=catalog_known)
    if kind == "reference":
        return not _is_reference_value(value)
    if kind == "public":
        if isinstance(value, str) and _COMMAND_SETTINGS.intersection(map(_catalog_alias_key, names)):
            return _command_requires_redaction(value)
        return _redact_nested_urls(value) != value
    return kind in {"secret", "header", "unknown"}


def _redact_assignments(value: str, *, command: bool = False, allow_references: bool = True) -> str:
    chunks: list[str] = []
    cursor = 0
    index = 0
    while index < len(value):
        scheme = _URL_SCHEME.match(value, index)
        if scheme is not None:
            index = _url_span_end(value, index)
            continue
        if index and (value[index - 1].isalnum() or value[index - 1] in "_.-"):
            index += 1
            continue
        parsed = _assignment_at(value, index)
        if parsed is None:
            index += 1
            continue
        name, separator_pos, value_start = parsed
        value_end = _assignment_value_end(value, value_start)
        # An assignment displayed as a quoted argument ends before its closing quote.
        if value[index - 1:index] in ("'", '"'):
            quoted_end = _quoted_span_end(value, index - 1)
            if quoted_end is not None and quoted_end > value_start:
                value_end = min(value_end, quoted_end - 1)
        kind = _kind_for_text_name(name)
        external_option = command and kind == "unknown" and name.startswith("-") and value[separator_pos] == "="
        if kind == "public" or external_option:
            # A public field or external command option can contain nested fields.
            index = value_start
            continue
        if kind not in {"secret", "reference", "header", "unknown"}:
            index = max(value_start, value_end)
            continue
        # In diagnostic text, only recognized credential names and flags are fields.
        if kind == "unknown" and not name.startswith("-"):
            index += 1
            continue
        raw_value = value[value_start:value_end]
        quote_start, inner_value, _quote_end = _quoted_value(raw_value)
        if kind == "reference" and allow_references and _is_reference_value(inner_value):
            index = max(value_start, value_end)
            continue
        if kind == "header":
            redacted_value = _redact_header_value(inner_value)
            _quote_start, _inner, quote_end = _quoted_value(raw_value)
            replacement = f"{quote_start}{redacted_value}{quote_end}"
        else:
            replacement = _mask_text_value(raw_value)
        chunks.append(value[cursor:value_start])
        chunks.append(str(replacement))
        cursor = value_end
        index = max(value_start, value_end)
    if not chunks:
        return value
    chunks.append(value[cursor:])
    return "".join(chunks)


def _next_option_start(value: str, start: int) -> int | None:
    index = value.find("--", start)
    while index >= 0:
        if (index == 0 or value[index - 1].isspace()) and index + 2 < len(value) and value[index + 2].isalpha():
            return index
        index = value.find("--", index + 2)
    return None


def _flag_value_end(value: str, start: int) -> int:
    if start < len(value) and value[start] in "\"'":
        return _quoted_span_end(value, start) or len(value)
    endings = [index for marker in ";\r\n" if (index := value.find(marker, start)) >= 0]
    next_option = _next_option_start(value, start)
    if next_option is not None:
        endings.append(next_option)
    return min(endings) if endings else len(value)


def _kind_for_flag(name: str) -> str:
    normalized = _normalize_name(name)
    if normalized in _catalog_cli_names():
        return _kind_for_name(name)
    if (
        normalized in _DIRECT_REFERENCE_NAMES
        or normalized.endswith(_REFERENCE_SUFFIXES)
        or _is_header_name(name)
    ):
        return _kind_for_name(name)
    if _credential_name(normalized):
        return "secret"
    return "unknown"


def _redact_flag_value(kind: str, value: str) -> str:
    if not value:
        return value
    if kind == "public":
        return str(_redact_nested_urls(value))
    quote_start, inner_value, quote_end = _quoted_value(value)
    if kind == "reference" and _is_reference_value(inner_value):
        return value
    if kind == "header":
        redacted = _redact_header_value(inner_value)
        return f"{quote_start}{redacted}{quote_end}"
    return _mask_text_value(value)


def _redact_flag_text(value: str, *, allow_references: bool = True) -> str:
    chunks: list[str] = []
    cursor = 0
    index = 0
    while index < len(value):
        scheme = _URL_SCHEME.match(value, index)
        if scheme is not None:
            index = _url_span_end(value, index)
            continue
        if index and (value[index - 1].isalnum() or value[index - 1] in "_.-"):
            index += 1
            continue
        parsed = _parse_name(value, index, option=True)
        if parsed is None:
            index += 1
            continue
        name, name_end = parsed
        if name_end < len(value) and value[name_end] == "=":
            index = name_end + 1
            continue
        kind = _kind_for_flag(name)
        if kind == "public":
            index = name_end
            continue
        value_start = name_end
        while value_start < len(value) and value[value_start].isspace():
            value_start += 1
        if value_start >= len(value) or value[value_start] in ":\r\n":
            index = value_start
            continue
        if value.startswith("--", value_start):
            index = value_start
            continue
        value_end = _flag_value_end(value, value_start)
        while value_end > value_start and value[value_end - 1].isspace():
            value_end -= 1
        if value_end <= value_start:
            index = value_start
            continue
        raw_value = value[value_start:value_end]
        safe_value = (_mask_text_value(raw_value) if kind == "reference" and not allow_references
                      else _redact_flag_value(kind, raw_value))
        if safe_value == raw_value:
            index = value_end
            continue
        chunks.append(value[cursor:value_start])
        chunks.append(safe_value)
        cursor = value_end
        index = value_end
    if not chunks:
        return value
    chunks.append(value[cursor:])
    return "".join(chunks)


def _argparse_range_guidance(value: str) -> bool:
    """Exact parser guidance, never for an option that names a credential."""
    match = _ARGPARSE_RANGE_GUIDANCE.fullmatch(value)
    if match is None:
        return False
    flag = value.split(":", 1)[0].removeprefix("argument --")
    return _kind_for_flag("--" + flag) not in {"secret", "reference", "header"} and not any(
        part in _CATALOG_CREDENTIAL_NAME_PARTS for part in _normalize_name(flag).split("_"))


def _diagnostic_is_safe(value: str) -> bool:
    return bool(
        _ARGPARSE_MISSING_ARGUMENT.fullmatch(value)
        or _argparse_range_guidance(value)
        or _REFERENCE_RECOVERY.fullmatch(value)
        or _RESUME_MISSING_CREDENTIAL.fullmatch(value)
        or _ENDPOINT_MISSING_CREDENTIAL.fullmatch(value)
        or _is_catalog_project_reference_refusal(value)
    )


def _redact_diagnostic_text(value: str, *, allow_references: bool = True) -> str:
    if _diagnostic_is_safe(value):
        return value
    if _URL_SCHEME.match(value) and not any(mark in value for mark in "\r\n\"'<>"):
        return _redact_url(value)
    allow_references = allow_references and not value.startswith("unrecognized arguments:")
    value = _redact_assignments(value, allow_references=allow_references)
    value = _redact_flag_text(value, allow_references=allow_references)
    value = _redact_urls_in_text(value)
    return _redact_openai_keys(value)


def _is_known_flag(name: str) -> bool:
    normalized = _normalize_name(name)
    if normalized in _catalog_cli_names():
        return True
    return normalized in _DIRECT_REFERENCE_NAMES or normalized in _DIRECT_HEADER_NAMES


def _redact_argument_tokens(arguments: list[str]) -> str:
    redacted: list[str] = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--":
            redacted.extend(_redact_diagnostic_text(item) for item in arguments[index:])
            break

        name, separator, argument_value = argument.partition("=")
        is_option = name.startswith("-") and name not in {"-", "--"}
        kind = _kind_for_flag(name) if is_option else "public"
        if separator and is_option:
            redacted.append(f"{name}={_redact_flag_value(kind, argument_value)}")
            index += 1
            continue

        if is_option and index + 1 < len(arguments) and kind != "public":
            next_value = arguments[index + 1]
            next_name = next_value.partition("=")[0]
            header_text = kind == "header" and ":" in next_value and "=" not in next_value
            next_is_option = next_value.startswith("-") and next_value not in {"-", "--"}
            if next_value != "--" and (
                not next_is_option
                or header_text
            ) and (not next_is_option or not _is_known_flag(next_name)):
                redacted.extend((name, _redact_flag_value(kind, next_value)))
                index += 2
                continue

        redacted.append(_redact_diagnostic_text(argument))
        index += 1
    return " ".join(redacted)


def redact_output_text(value: str | list[str], *, allow_references: bool = True) -> str:
    """Redact setting values in parsed argument tokens or diagnostic text."""
    if isinstance(value, list):
        return _redact_argument_tokens(value)
    if _diagnostic_is_safe(value):
        return value
    return _redact_diagnostic_text(value, allow_references=allow_references)
