"""The config CLI must start and redact endpoint credentials."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from _stateframe_home import isolated_stateframe_home


ROOT = Path(__file__).resolve().parents[2]


def test_config_diff_starts_and_redacts_endpoint_query_secret(monkeypatch, tmp_path):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / ".stateframe"))
    stateframe_home = isolated_stateframe_home()
    monkeypatch.setenv("HOME", str(tmp_path))
    secret = "s3cr3t-PLACEHOLDER"
    endpoint = f"https://model.example.invalid/v1?api_key={secret}&revision=stable"
    environment = {
        "HOME": str(tmp_path),
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(ROOT / "src"),
        "STATEFRAME_HOME": stateframe_home,
        "STATEFRAME_ENDPOINT": endpoint,
    }

    completed = subprocess.run(
        [sys.executable, "-m", "stateframe", "config", "diff"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    assert secret not in completed.stdout
    assert secret not in completed.stderr
    assert "https://model.example.invalid/v1?api_key=***&revision=stable" in completed.stdout


def test_config_diff_preserves_route_credential_variable_name(monkeypatch, tmp_path):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / ".stateframe"))
    stateframe_home = isolated_stateframe_home()
    monkeypatch.setenv("HOME", str(tmp_path))
    environment = {
        "HOME": str(tmp_path),
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(ROOT / "src"),
        "STATEFRAME_HOME": stateframe_home,
        "STATEFRAME_ROUTE_READ_ENDPOINT_KEY_ENVIRONMENT_VARIABLE": "MODEL_API_KEY",
        "MODEL_API_KEY": "s3cr3t-PLACEHOLDER",
    }

    completed = subprocess.run(
        [sys.executable, "-m", "stateframe", "config", "diff"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        check=False,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == b""
    assert completed.stdout == (
        f'[storage]\nhome = "{stateframe_home}"  (env)\n'.encode()
        + b"[security]\n"
        b'route_read_endpoint_key_environment_variable = "MODEL_API_KEY"  (env)\n'
    )


@pytest.mark.parametrize("json_errors", (False, True), ids=("text", "json"))
@pytest.mark.parametrize("flag", ("--endpoint-key-environment-variable", "--api-key-env"))
@pytest.mark.parametrize(
    ("value", "diagnostic"),
    (
        ("MODEL_API_KEY", "MODEL_API_KEY is not set in the environment"),
        ("s3cr3t-PLACEHOLDER", "must be an environment variable NAME, not a key"),
    ),
    ids=("missing-variable", "pasted-secret"),
)
def test_run_reports_endpoint_key_environment_error(
    monkeypatch, tmp_path, json_errors, flag, value, diagnostic,
):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / ".stateframe"))
    stateframe_home = isolated_stateframe_home()
    monkeypatch.setenv("HOME", str(tmp_path))
    environment = {
        "HOME": str(tmp_path),
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(ROOT / "src"),
        "STATEFRAME_HOME": stateframe_home,
    }
    command = [
        sys.executable, "-m", "stateframe", "run", "--repo", str(tmp_path),
        "--task", "Inspect the repository.", "--profile", "r2hc3", "--endpoint", "http://127.0.0.1:1/v1",
        "--model", "scripted", flag, value,
    ]
    if json_errors:
        command.append("--json")

    completed = subprocess.run(
        command, cwd=tmp_path, env=environment, capture_output=True, check=False, timeout=30,
    )

    message = f"stateframe: error: --api-key-env {diagnostic}"
    warning = (
        "--api-key-env is deprecated. Use --endpoint-key-environment-variable.\n"
        if flag == "--api-key-env" else ""
    )
    assert completed.returncode == 2
    assert completed.stderr == f"{warning}{message}\n".encode()
    expected = json.dumps({"error": message, "exit_code": 2, "succeeded": False}, indent=1)
    assert completed.stdout == (f"{expected}\n".encode() if json_errors else b"")
