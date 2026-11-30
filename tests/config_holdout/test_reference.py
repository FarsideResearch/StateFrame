import collections
import hashlib
import json
import re
import tomllib
from typing import NamedTuple

import pytest

from .conftest import ROOT, setting, successful

GUIDE = ROOT / "docs/guide/configuration.md"
EXAMPLE = ROOT / "examples/stateframe.toml"
READER_SUBMISSION = ROOT / "tests/config_holdout/reader_submission.json"
SECTIONS = (
    ("Model and endpoint", "model"),
    ("Run limits and stopping", "limits"),
    ("Context and memory", "context"),
    ("Prompt caching", "caching"),
    ("Tools and shell", "tools"),
    ("Editing and mutations", "editing"),
    ("Checks and tests", "checks"),
    ("Parallel work and subframes", "parallel"),
    ("Chat and resume", "chat"),
    ("Speed", "speed"),
    ("Storage and logs", "storage"),
    ("Observability", "observability"),
    ("Security and network", "security"),
    ("Experimental", "experimental"),
)


class GuideSetting(NamedTuple):
    section: str
    key: str
    meaning: str
    choices: str
    default: str
    audience: str
    guidance: str


def guide_settings():
    section = None
    reference = GUIDE.read_text(encoding="utf-8").split("## Settings reference", 1)[1]
    for line in reference.splitlines():
        heading = re.match(r"^`\[([^]]+)\]`\.", line)
        if heading:
            section = heading[1]
        if line.startswith("| `"):
            key, meaning, choices, default, audience, _status, _safe, guidance = (
                field.strip().strip("`") for field in line.strip("|").split("|")
            )
            yield GuideSetting(
                section, key, meaning, choices, default, audience, guidance
            )


def guide_rows():
    for row in guide_settings():
        yield row.section, row.key, row.choices, row.default, row.audience


@pytest.fixture
def initialized(consumer, tmp_path):
    path = tmp_path / "generated.toml"
    successful(consumer.cli("config", "init", "--path", path))
    return path.read_text(encoding="utf-8")


def test_n5_section_order_and_purpose_in_guide():
    text = GUIDE.read_text(encoding="utf-8")
    reference = text.split("## Settings reference", 1)[1]
    headings = re.findall(
        r"(?m)^### ([^\n]+)\n\n`\[([^]]+)\]`\. (\S[^\n]+)$", reference
    )
    assert [(title, section) for title, section, _ in headings] == list(SECTIONS)


def reference_sections(text):
    return re.findall(r"(?m)^#\s*\[([^]]+)\](?:\s*#.*)?$", text)


def reference_keys(text):
    section = None
    for line in text.splitlines():
        if sections := reference_sections(line):
            section = sections[0]
        elif match := re.match(r"^#\s*([a-z0-9_]+)\s*=", line):
            yield section, match[1]


N5_GROUPS = (
    (
        "place_stable_source_first",
        "stable_wire",
        "keep_prior_source_windows",
        "source_window_retention_tokens",
    ),
    ("prompt_cache", "prompt_cache_unpinned"),
    (
        "checkpoint",
        "checkpoint_background_writes",
        "checkpoint_interval_steps",
        "checkpoint_min_free_bytes",
        "checkpoint_retention_count",
        "checkpoint_restore",
    ),
)


def assert_n5_key_order(entries, audiences):
    section_order = {section: index for index, (_, section) in enumerate(SECTIONS)}
    audience_order = {"user": 0, "advanced": 1, "experimental": 2}
    groups = {
        key: (group[0], index) for group in N5_GROUPS for index, key in enumerate(group)
    }

    def order(entry):
        section, key = entry
        anchor, index = groups.get(key, (key, 0))
        return section_order[section], audience_order[audiences[anchor]], anchor, index

    expected = sorted(entries, key=order)
    assert entries == expected, [
        (actual, wanted)
        for actual, wanted in zip(entries, expected, strict=True)
        if actual != wanted
    ]


def test_n5_section_order_matches_init_show_and_example(consumer, initialized):
    expected = [section for _title, section in SECTIONS]
    assert tomllib.loads(initialized) == {}, (
        "Active defaults would freeze future upgrades"
    )
    assert reference_sections(initialized) == expected
    assert reference_sections(EXAMPLE.read_text(encoding="utf-8")) == expected
    shown = successful(consumer.cli("config", "show"))
    populated = {section for section, *_ in guide_rows()}
    assert re.findall(r"(?m)^\[([^]]+)\]$", shown) == [
        s for s in expected if s in populated
    ]
    purposes = re.findall(r"(?m)^# \| ([^\n]+)\n# \[([^]]+)\]", initialized)
    assert [section for _purpose, section in purposes] == expected


def test_n5_public_keys_keep_their_section_and_order(initialized):
    rows = list(guide_rows())
    documented = {(section, key) for section, key, *_ in rows}
    public = {
        (section, key)
        for section, key, _, _, audience in rows
        if audience in {"user", "advanced"}
    }
    generated = list(reference_keys(initialized))
    assert len(generated) == len(set(generated)), "Duplicate reference entries"
    generated_set = set(generated)
    assert public <= generated_set <= documented
    audiences = {key: audience for _, key, _, _, audience in rows}
    assert_n5_key_order([(section, key) for section, key, *_ in rows], audiences)
    assert_n5_key_order(generated, audiences)
    example = list(reference_keys(EXAMPLE.read_text(encoding="utf-8")))
    assert example == generated
    assert generated == [
        (section, key) for section, key, *_ in rows if (section, key) in generated_set
    ]
    for section, key in public:
        assert section in dict(SECTIONS).values(), key

    for section, keys in [
        ("caching", ("keep_prior_source_windows", "source_window_retention_tokens")),
        ("caching", ("prompt_cache", "prompt_cache_unpinned")),
        (
            "storage",
            ("checkpoint", "checkpoint_background_writes", "checkpoint_interval_steps"),
        ),
    ]:
        section_keys = [key for key_section, key in generated if key_section == section]
        start = section_keys.index(keys[0])
        assert tuple(section_keys[start : start + len(keys)]) == keys


def test_n5_sections_match_the_purpose_of_representative_keys():
    # HOLDOUT RED: The mutations grant appears in Tools and shell instead of Editing and mutations.
    locations = {key: section for section, key, *_ in guide_rows()}
    expected = {
        "endpoint": "model",
        "max_turns": "limits",
        "context_tokens": "context",
        "prompt_cache": "caching",
        "shell": "tools",
        "mutations": "editing",
        "protect_tests": "checks",
        "parallel_max_subframes": "parallel",
        "keep_checkpoints": "storage",
        "telemetry_endpoint": "observability",
        "allow_remote_endpoint": "security",
    }
    assert {key: locations.get(key) for key in expected} == expected


def test_n6_examples_explain_each_setting(initialized):
    comments = {}
    preceding = []
    for line in initialized.splitlines():
        if match := re.match(r"^#\s*([a-z0-9_]+)\s*=", line):
            comments[match[1]] = preceding.copy()
            preceding.clear()
        elif re.fullmatch(r"#\s*\|?\s*", line) or reference_sections(line):
            preceding.clear()
        elif line.startswith("# | "):
            preceding.append(line.removeprefix("# | "))

    incomplete = []
    for row in guide_settings():
        if row.key not in comments and row.audience == "experimental":
            continue
        comment = comments.get(row.key, [])
        meaning = row.meaning
        if row.audience == "experimental":
            meaning += " Experimental."
            if not re.search(r"measure|compare|evaluat", row.guidance, re.IGNORECASE):
                incomplete.append((row.key, "experimental measurement"))
        expected = [
            meaning,
            f"Choices: {row.choices}",
            f"Default: {row.default}",
            f"When to change: {row.guidance}",
        ]
        if comment != expected:
            incomplete.append((row.key, comment, expected))
        if any(
            not value.strip()
            or re.fullmatch(r"(?:placeholder|tbd|todo|n/a)[.!]?", value, re.IGNORECASE)
            for value in (row.meaning, row.choices, row.default, row.guidance)
        ):
            incomplete.append((row.key, "missing substantive reference content"))
    assert not incomplete


def test_n1_names_are_unique_positive_lower_snake_case():
    # HOLDOUT RED: telemetry_disabled names the setting in the negative sense.
    names = [
        key
        for _, key, _, _, audience in guide_rows()
        if audience in {"user", "advanced"}
    ]
    assert names
    duplicates = [key for key, count in collections.Counter(names).items() if count > 1]
    forbidden = re.compile(
        r"(?:^|_)(?:disable|disabled|fl|r2hc3|wave\d+|attempt\d+)(?:_|$)"
    )
    invalid = [
        name
        for name in names
        if name.startswith("no_")
        or forbidden.search(name)
        or not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", name)
    ]
    opposites = [
        (name, name.removeprefix("no_").removeprefix("disable_"))
        for name in names
        if name.startswith(("no_", "disable_"))
        and name.removeprefix("no_").removeprefix("disable_") in names
    ]
    assert not (duplicates or invalid or opposites), (duplicates, invalid, opposites)


def test_n1_numeric_names_express_what_is_counted_or_measured():
    # HOLDOUT RED: parallel_max_concurrency omits what runs concurrently.
    units = {
        "seconds",
        "milliseconds",
        "tokens",
        "bytes",
        "turns",
        "attempts",
        "paths",
        "steps",
        "subframes",
        "requests",
        "percent",
        "pairs",
        "count",
        "gigabytes",
        "step",
        "probability",
        "temperature",
        "ratio",
        "check",
    }
    unitless_identifiers = {"slot"}
    missing = []
    for _, key, choices, default, audience in guide_rows():
        if audience not in {"user", "advanced"}:
            continue
        numeric = choices in {"integer", "number"} or bool(
            re.match(r"(?:min |max |\d)", choices)
        )
        numeric |= bool(re.fullmatch(r"-?\d+(?:\.\d+)?", default))
        if (
            numeric
            and key not in unitless_identifiers
            and not units.intersection(key.split("_"))
        ):
            missing.append(key)
    assert not missing, missing


@pytest.mark.parametrize("mode", ["run", "chat"])
def test_public_effective_defaults_match_documentation(consumer, mode):
    shown = successful(consumer.cli("config", "show", "--mode", mode))
    defaults = {
        key: None if default == "unset" else tomllib.loads(f"v = {default}")["v"]
        for _, key, _, default, audience in guide_rows()
        if audience in {"user", "advanced"}
    }
    if mode == "chat":
        defaults["shell_ask"] = True
    mismatches = {
        key: (expected, actual)
        for key, expected in defaults.items()
        if (actual := setting(shown, key)[0]) != expected
    }
    assert not mismatches


READER_NEEDS = (
    ("Point the primary model client at our inference server URL.", "endpoint"),
    (
        "Name the environment variable that contains the primary model credential.",
        "endpoint_key_environment_variable",
    ),
    ("Stop the model after at most 25 turns.", "max_turns"),
    ("Stop the entire run after 90 seconds.", "run_timeout_seconds"),
    ("Time out each model request after 15 seconds.", "request_timeout_seconds"),
    (
        "Describe a serving context capacity of 64K tokens, including reserved output.",
        "context_tokens",
    ),
    ("Cap the input tokens assembled into each model prompt.", "prompt_budget_tokens"),
    (
        "Reuse tokenizer results when counting identical inputs.",
        "exact_token_count_cache",
    ),
    ("Ask before a shell program outside the allowlist can run.", "shell_ask"),
    ("Limit shell commands to loopback network connections.", "shell_network"),
    (
        "Preserve the shell working directory and exports between foreground commands.",
        "shell_state",
    ),
    ("Protect all existing test files from edits.", "protect_tests"),
    (
        "Limit the number of subframes that may be active at once.",
        "parallel_max_concurrent_subframes",
    ),
    ("Limit the total number of subframes in the run.", "parallel_max_subframes"),
    ("Keep checkpoint files after a successful run.", "keep_checkpoints"),
    (
        "Change the number of engine steps between checkpoint attempts.",
        "checkpoint_interval_steps",
    ),
    ("Change the number of recent checkpoints retained.", "checkpoint_retention_count"),
    (
        "After a run completes, preserve its isolated Python environment for troubleshooting.",
        "keep_run_environment",
    ),
    (
        "Configure the destination that receives telemetry by default.",
        "telemetry_endpoint",
    ),
    (
        "Set the export timeout for trace delivery in milliseconds.",
        "telemetry_export_timeout_milliseconds",
    ),
)


def reader_packet():
    """Share this packet alone with a fresh reader when the naming surface changes."""
    return {
        "needs": [need for need, _ in READER_NEEDS],
        "available_keys": sorted({key for _, key, _, _, _ in guide_rows()}),
    }


def reader_packet_digest(packet):
    return hashlib.sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest()


def reader_misses(answers, packet):
    assert isinstance(answers, list) and len(answers) == len(READER_NEEDS) == 20
    available_keys = set(packet["available_keys"])
    assert all(expected in available_keys for _, expected in READER_NEEDS)
    assert all(isinstance(key, str) and key in available_keys for key in answers)
    return [
        (need, expected, picked)
        for (need, expected), picked in zip(READER_NEEDS, answers, strict=True)
        if picked != expected
    ]


def test_n7_blind_reader_can_find_at_least_18_of_20_current_keys():
    assert READER_SUBMISSION.is_file(), "A fresh reader's 20 choices are required"
    submission = json.loads(READER_SUBMISSION.read_bytes())
    packet = reader_packet()
    assert submission["reviewer"].strip()
    assert submission["packet_sha256"] == reader_packet_digest(packet), (
        "The prompts or available names changed. Give the current packet to a fresh reader."
    )
    misses = reader_misses(submission["answers"], packet)
    assert len(misses) <= 2, misses
