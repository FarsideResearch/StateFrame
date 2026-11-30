"""A config file written by a GUI writer in per-section table form ([model], [limits], ...) must check and apply.

The desktop app writes ~/.config/stateframe/config.toml with one TOML table per catalog section. This pins that
format so the reader and that writer cannot drift apart.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

SAMPLE = """\
[model]
model = "qwen3"
endpoint_key_environment_variable = "MY_API_KEY"

[limits]
max_turns = 40

[checks]
protect_tests = "task"

[observability]
log_level = "info"
"""


def _cli(*args: str, home: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("STATEFRAME_", "OTEL_"))}
    env["HOME"] = str(home)
    src = Path(__file__).resolve().parents[2] / "src"
    env["PYTHONPATH"] = str(src) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, "-m", "stateframe", "config", *args], env=env,
                          capture_output=True, text=True, timeout=300)


@pytest.fixture
def sample(tmp_path: Path) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(SAMPLE)
    path.chmod(0o600)
    return path


def test_table_form_file_passes_config_check(sample: Path, tmp_path: Path) -> None:
    result = _cli("check", str(sample), home=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "valid configuration" in result.stdout


def test_table_form_values_apply(sample: Path, tmp_path: Path) -> None:
    result = _cli("show", "--config", str(sample), home=tmp_path)
    assert result.returncode == 0, result.stderr
    for line in ('model = "qwen3"', "max_turns = 40", 'protect_tests = "task"', 'log_level = "info"',
                 'endpoint_key_environment_variable = "MY_API_KEY"'):
        assert any(row.strip().startswith(line) and "(config)" in row for row in result.stdout.splitlines()), line


@pytest.mark.parametrize("body, needle", [
    ('[limits]\nmodel = "qwen3"\n', "wrong section (use model.model)"),
    ('[model]\nmodle = "qwen3"\n', "did you mean"),
])
def test_key_under_wrong_table_or_typo_is_refused(tmp_path: Path, body: str, needle: str) -> None:
    path = tmp_path / "bad.toml"
    path.write_text(body)
    path.chmod(0o600)
    result = _cli("check", str(path), home=tmp_path)
    assert result.returncode != 0
    assert needle in result.stderr
