"""Guard the installed catalog against source and metadata drift."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from stateframe import __version__
from stateframe.config import catalog

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "tools" / "gen_config_catalog.py"


def test_command_starts():
    result = subprocess.run([sys.executable, "-m", "stateframe.cli", "--version"],
                            cwd=ROOT / "src", capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"stateframe {__version__}"


def test_changelog_has_current_release_first_without_merge_markers():
    from stateframe import __version__

    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    markers = ("<" * 7, "=" * 7, ">" * 7)
    lines = changelog.splitlines()
    assert not any(line.startswith(markers[0]) or line == markers[1] or line.startswith(markers[2])
                   for line in lines)
    first_release = next(line for line in lines if line.startswith("## ") and line != "## Unreleased")
    assert first_release.startswith(f"## {__version__} (")


@pytest.fixture(scope="module")
def generator():
    sys.path.insert(0, str(ROOT))
    try:
        from tools import gen_config_catalog
    finally:
        sys.path.pop(0)
    return gen_config_catalog


def test_checked_in_catalog_matches_source():
    result = subprocess.run([sys.executable, str(GENERATOR), "--check"], cwd=ROOT,
                            capture_output=True, text=True, timeout=300, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_load_and_indexes_agree():
    document = json.loads((ROOT / "src/stateframe/config/catalog.json").read_text(encoding="utf-8"))
    entries = catalog.load()
    index = catalog.by_key()
    assert len(entries) == len(index) == len(document)
    for row, entry in zip(document, entries, strict=True):
        assert index[entry.key] is entry
        for name in filter(None, (entry.env, *entry.old_env)):
            assert catalog.by_env(name) is entry
        assert catalog.SECTIONS[entry.section - 1]
        assert all(list(entry[key]) == row[key] if isinstance(row[key], list)
                   else entry[key] == row[key] for key in row)
    assert catalog.by_env("STATEFRAME_NO_SUCH_SETTING") is None
    assert catalog.by_env(None) is None
    entries.clear()
    index.clear()
    assert len(catalog.load()) == len(catalog.by_key()) == len(document)


def test_environment_index_supports_legacy_spelling(monkeypatch):
    from dataclasses import replace

    entry = replace(catalog.load()[0], old_env=("STATEFRAME_PREVIOUS_MODEL",))
    monkeypatch.setattr(catalog, "_entries", lambda: (entry,))
    catalog._environment.cache_clear()
    try:
        assert catalog.by_env("STATEFRAME_PREVIOUS_MODEL") is entry
        assert catalog.by_env("stateframe_previous_model") is None
    finally:
        catalog._environment.cache_clear()


def test_loading_does_not_import_the_runtime():
    code = (
        "import sys; from stateframe.config.catalog import load; assert load(); "
        "assert 'stateframe.runner' not in sys.modules; "
        "assert 'stateframe.engine' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT / "src", capture_output=True,
        text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stderr


def _row(**changes):
    return {
        "key": "example", "env": "STATEFRAME_EXAMPLE", "cli": None,
        "old_env": [], "old_cli": [], "replaced_by": None,
        "type": "int", "choices": [], "default": 7,
        "meaning": "Example count", "help": "Set the example count.",
        "class": "internal", "status": "on", "reason": "Enabled by default.",
        "flip_release": None, "since": "0.9.9", "needs": [], "section": 2,
        "project_safe": False, "cost_note": "", **changes,
    }


@pytest.fixture
def example_reader(generator):
    source = generator.SourceFile(Path("example.py"), """
import os
SETTING = "STATEFRAME_EXAMPLE"
OTHER = "STATEFRAME_NOT_READ"
def read_limit():
    return int(os.environ.get(SETTING, "7"))
def write_only():
    os.environ["STATEFRAME_WRITE_ONLY"] = "value"
""")
    source.resolve_constants({})
    readers = {}
    for name, reader in source.readers():
        readers.setdefault(name, []).append(reader)
    return readers


def test_read_coverage_and_dead_entry_guard(generator, example_reader):
    assert set(example_reader) == {"STATEFRAME_EXAMPLE"}
    assert generator.validate([_row()], example_reader, set(), {}, {}) == []
    errors = generator.validate([], example_reader, set(), {}, {})
    assert errors == ["STATEFRAME_EXAMPLE: source read has no catalog entry"]
    errors = generator.validate([_row()], {}, {"STATEFRAME_EXAMPLE"}, {}, {})
    assert any("catalog entry has no source reader" in error for error in errors)


@pytest.mark.parametrize(
    ("changes", "diagnostic"),
    [
        ({"default": 8}, "catalog default 8 != source default 7"),
        ({"status": "staged"}, "requires a reason and flip release"),
        ({"status": "staged", "flip_release": "later"}, "requires a reason and flip release"),
        ({"section": 0}, "section must be an integer from 1 to 14"),
    ],
)
def test_invalid_metadata_is_rejected(generator, example_reader, changes, diagnostic):
    errors = generator.validate([_row(**changes)], example_reader, set(), {}, {})
    assert any(diagnostic in error for error in errors)


def test_refresh_uses_reader_default(generator, example_reader):
    row = _row(default=8)
    assert generator.validate([row], example_reader, set(), {}, {}, refresh=True) == []
    assert row["default"] == 7


def test_renamed_entry_can_cover_its_existing_carrier(generator, example_reader):
    row = _row(env="STATEFRAME_RENAMED", old_env=["STATEFRAME_EXAMPLE"])
    assert generator.validate([row], example_reader, set(), {}, {}) == []


def test_default_from_local_reader_and_its_fallback(generator):
    source = generator.SourceFile(Path("example.py"), """
import os
KEY = "STATEFRAME_EXAMPLE"
LIMIT = 3 * 2
def read(key, default):
    value = os.environ.get(key)
    if value is None:
        return default
    return int(value)
def example():
    return read(KEY, LIMIT)
""")
    source.resolve_constants({})
    ((name, read),) = source.readers()
    assert (name, read.default) == ("STATEFRAME_EXAMPLE", 6)


def test_common_defaults_match_existing_runtime_readers(monkeypatch):
    from stateframe import endpoint, profiles, runner
    from stateframe.engine import (
        kernel_check_watchdog,
        kernel_checkpoint,
    )

    names = ("STATEFRAME_ENDPOINT_MAX_JSON_BYTES", "STATEFRAME_CONTEXT_TOKENS",
             "STATEFRAME_PROMPT_BUDGET", "STATEFRAME_CHECKPOINT", "STATEFRAME_CHECK_STALL_SECONDS")
    entries = []
    for name in names:
        entry = catalog.by_env(name)
        assert entry is not None
        for spelling in (entry.env, *entry.old_env):
            monkeypatch.delenv(spelling, raising=False)
        entries.append(entry)
    endpoint_limit, context, budget, checkpoint, check_stall = entries
    slot, prompt, _, _ = runner.resolve_context(profiles.load(profiles.DEFAULT), environment={})
    assert endpoint_limit.default == endpoint._max_json_bytes()
    assert (context.default, budget.default) == (slot, prompt)
    assert check_stall.default == kernel_check_watchdog.host_check_stall_seconds({})
    assert checkpoint.default == kernel_checkpoint.mode()
    assert checkpoint.default == runner.checkpoint_env({})["STATEFRAME_CHECKPOINT"]


def test_catalog_records_effective_protected_tests_default():
    from stateframe import profiles

    entry = catalog.by_env("STATEFRAME_PROTECT_TESTS")
    assert entry.default == profiles.load(profiles.DEFAULT)["STATEFRAME_PROTECT_TESTS"] == "off"


def test_telemetry_detail_default_comes_from_catalog(monkeypatch):
    from dataclasses import replace
    from stateframe.otel import config

    entry = catalog.by_env("OTEL_STATEFRAME_INCLUDE_COST")
    assert entry is not None and entry.default is False and not entry.project_safe
    lookup = catalog.by_env
    monkeypatch.setattr(catalog, "by_env", lambda name: replace(entry, default=True)
                        if name == entry.env else lookup(name))
    assert config.resolve(config.Settings(), {}).levels.include_cost is True
    assert config.resolve(config.Settings(), {entry.env: "false"}).levels.include_cost is False


@pytest.mark.parametrize("command", ["run", "chat"])
def test_config_default_output_matches_effective_tool_settings(command, monkeypatch, tmp_path, capsys):
    from stateframe import cli, runner

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "safe_home", lambda: tmp_path)
    parser = cli.build_parser(defer_run_model=True)
    args = parser.parse_args([command, "--repo", str(tmp_path)] + (["--task", "check"] if command == "run" else []))
    settings = cli._run_options(args, runner.Endpoint("http://localhost", "test")).tool_settings
    assert cli.main(["config", "show"] + (["--mode", "chat"] if command == "chat" else [])) == 0
    output = capsys.readouterr().out
    for key, value in {"run_environment": settings.run_env, "version_control_tool": settings.git_tool,
                       "shell_ask": settings.shell_ask}.items():
        assert f"{key} = {str(value).lower()}  (default)" in output


def test_run_wide_tokenizer_carrier_is_discoverable_and_configurable(generator, tmp_path):
    from stateframe import runner
    from stateframe.config.resolver import ConfigError, resolve

    name = "LLAMA_CPP_TOKENIZE_URL"
    assert name in generator.source_readers()[0]
    entry = catalog.by_env(name)
    assert entry is not None and entry.class_ != "internal" and not entry.project_safe
    url = "http://localhost:8080/tokenize"
    path = tmp_path / "operator.toml"
    path.write_text(f'{entry.key} = "{url}"\n')
    resolved = resolve({}, {}, tmp_path, tmp_path, path)
    assert runner._configuration_record(resolved)["environment"][name] == url
    path.rename(tmp_path / "stateframe.toml")
    with pytest.raises(ConfigError, match=f"{entry.key}: forbidden in project configuration"):
        resolve({}, {}, tmp_path, tmp_path, None)


def test_shipped_renames_do_not_change_internal_flags():
    import csv

    path = ROOT / "src/stateframe/config/renames.tsv"
    with path.open(newline="", encoding="utf-8") as source:
        renames = {row["old_cli"] for row in csv.DictReader(source, delimiter="\t")}
    for flag in ("--yolo", "--test-env"):
        assert flag not in renames
        assert any(entry.cli == flag and entry.class_ == "internal" and not entry.old_cli
                   for entry in catalog.load())


def test_sdist_contains_configuration_reference_and_example(tmp_path):
    import tarfile
    from _build import sf_backend

    archive = sf_backend.build_sdist(str(tmp_path))
    with tarfile.open(tmp_path / archive) as package:
        names = {name.partition("/")[2] for name in package.getnames()}
    assert {"docs/guide/configuration.md", "examples/stateframe.toml"} <= names
