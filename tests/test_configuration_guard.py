"""The release gate must qualify the catalog and the generated public reference."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
from _timeouts import scaled

from stateframe import cli, contract, runner
from tools import gen_config_catalog

ROOT = Path(__file__).resolve().parents[1]


def test_configuration_catalog_and_reference_match_product_readers():
    result = subprocess.run(
        [sys.executable, "-I", str(ROOT / "tools/gen_config_catalog.py"), "--check"],
        capture_output=True, text=True, check=False, timeout=scaled(90),
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_source_read_without_catalog_entry_is_a_release_failure(tmp_path):
    new_name = "STATEFRAME_NEW_OPERATION_LIMIT"
    file = tmp_path / "operator.py"
    source = gen_config_catalog.SourceFile(file, f'import os\nlimit = os.environ.get("{new_name}", "5")')
    source.resolve_constants({})
    readers = {name: [read] for name, read in source.readers()}

    assert set(readers) == {new_name}
    assert gen_config_catalog.validate([], readers, set(), {}, {}) == [
        f"{new_name}: source read has no catalog entry",
    ]


@pytest.mark.parametrize("surface", ["SHELL_SETTINGS", "OPT_IN_SWITCHES", "OPERATOR_CONTEXT_SETTINGS"])
def test_public_settings_need_declared_runtime_bindings(monkeypatch, surface):
    rows = json.loads(gen_config_catalog.CATALOG.read_text())
    new_name = "STATEFRAME_NEW_OPERATOR_INPUT"
    monkeypatch.setattr(runner, surface, set(getattr(runner, surface)) | {new_name})
    assert gen_config_catalog.check_bindings(rows, gen_config_catalog._cli_actions()) == [
        f"{new_name}: supported operator environment setting needs a public TOML entry",
    ]


def test_exporter_fallback_requires_a_public_transport_setting():
    rows = json.loads(gen_config_catalog.CATALOG.read_text())
    name = "OTEL_EXPORTER_OTLP_TRACES_TIMEOUT"
    next(row for row in rows if row["env"] == name)["class"] = "internal"
    assert gen_config_catalog.check_bindings(rows, gen_config_catalog._cli_actions()) == [
        f"{name}: supported operator environment setting needs a public TOML entry",
    ]


def test_config_check_appears_alongside_existing_contract_outputs():
    document = contract.document(cli.build_parser())
    commands = {item["name"]: item for item in document["commands"]}
    assert commands["config check"]["json_output"] is True
    assert "spec.json" in {item["file"] for item in document["outputs"]}
    assert document["events"]
