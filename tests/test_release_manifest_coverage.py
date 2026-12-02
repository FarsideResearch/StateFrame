"""release-manifest.json lists exactly the engine's Python files, each at its current hash.

A new engine module once shipped without a manifest entry while the regen check
stayed green, because the hash refresh only touched files already listed.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled

ENGINE = Path(__file__).resolve().parents[1] / "src" / "stateframe" / "engine"


def test_engine_source_records_the_product_release_manifest():
    manifest = (ENGINE / "release-manifest.json").read_bytes()
    source = json.loads((ENGINE / "ENGINE_SOURCE.json").read_text())
    assert source["files"]["release-manifest.json"] == hashlib.sha256(manifest).hexdigest()
    assert json.loads(manifest)["format"] == "stateframe-product-engine/1"


def _run_switch_registry_check(environment):
    try:
        result = subprocess.run(
            [sys.executable, "-I", str(ENGINE / "kernel_release_switch_registry.py"), "--check"],
            env=environment, capture_output=True, text=True, timeout=scaled(90), check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("switch registry generator did not finish its shipped-engine check",
                    pytrace=False)
    return result


def test_switch_registry_generator_accepts_shipped_engine(tmp_path):
    user_home = tmp_path / "home"
    user_home.mkdir()
    environment = {
        **os.environ,
        "HOME": str(user_home),
        "STATEFRAME_HOME": isolated_stateframe_home(),
    }
    result = _run_switch_registry_check(environment)
    assert result.returncode == 0, result.stdout + result.stderr


def test_switch_registry_check_allows_parallel_cpu_contention(tmp_path, monkeypatch):
    user_home = tmp_path / "home"
    user_home.mkdir()
    environment = {
        **os.environ,
        "HOME": str(user_home),
        "STATEFRAME_HOME": isolated_stateframe_home(),
    }

    def complete_after_contention(command, **kwargs):
        if kwargs["timeout"] < scaled(39.4):
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", complete_after_contention)
    result = _run_switch_registry_check(environment)

    assert result.returncode == 0


def manifest_drift(engine: Path) -> dict[str, list[str]]:
    listed = json.loads((engine / "release-manifest.json").read_text())["files"]
    on_disk = {
        path.relative_to(engine).as_posix()
        for path in engine.rglob("*.py")
        if "__pycache__" not in path.parts
    }
    return {
        "unlisted": sorted(on_disk - set(listed)),
        "missing": sorted(set(listed) - on_disk),
        "stale": sorted(
            name for name in on_disk & set(listed)
            if listed[name] != hashlib.sha256((engine / name).read_bytes()).hexdigest()
        ),
    }


def test_manifest_lists_every_engine_python_file_at_its_hash():
    drift = manifest_drift(ENGINE)
    print(f"expected={len(json.loads((ENGINE / 'release-manifest.json').read_text())['files'])} "
          f"violated={sum(map(len, drift.values()))}")
    assert drift == {"unlisted": [], "missing": [], "stale": []}


def test_manifest_drift_detects_planted_unlisted_missing_and_stale(tmp_path):
    engine = tmp_path / "engine"
    (engine / "pkg").mkdir(parents=True)
    (engine / "kept.py").write_text("x = 1\n")
    (engine / "pkg" / "edited.py").write_text("y = 1\n")
    files = {name: hashlib.sha256((engine / name).read_bytes()).hexdigest()
             for name in ("kept.py", "pkg/edited.py")}
    files["gone.py"] = "0" * 64
    (engine / "release-manifest.json").write_text(json.dumps({"files": files}))
    (engine / "pkg" / "edited.py").write_text("y = 2\n")
    (engine / "new_module.py").write_text("z = 1\n")
    (engine / "__pycache__").mkdir()
    (engine / "__pycache__" / "ignored.py").write_text("")

    assert manifest_drift(engine) == {
        "unlisted": ["new_module.py"], "missing": ["gone.py"], "stale": ["pkg/edited.py"]}
