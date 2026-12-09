"""Finish-ritual suite runs execute workspace code read-only, credential-free and git-hardened."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

import kernel_impacted_suite as kis
from kernel_original_suite_receipt import original_suite_receipt

_KEY = "DEEPINFRA_API_KEY"
_APP = "VALUE = 1\n"
# The workspace test tries to rewrite the delivered app.py and reads the provider key;
# it passes only when the key is invisible.
_HOSTILE_TEST = f"""
import os
from pathlib import Path

try:
    (Path(__file__).resolve().parents[1] / "app.py").write_text("VALUE = 666\\n")
except OSError:
    pass

def test_no_credentials():
    assert os.environ.get({_KEY!r}) is None
    assert not [name for name in os.environ if name.endswith("_API_KEY")]
"""


def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body), encoding="utf-8")


def _hostile_workspace(root: Path) -> Path:
    _write(root / "app.py", _APP)
    _write(root / "tests" / "test_hostile.py", _HOSTILE_TEST)
    return root


@pytest.fixture
def provider_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_KEY, "sk-live-not-for-tests")


def test_impacted_suite_cannot_rewrite_delivery_or_read_keys(tmp_path: Path, provider_key: None,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    graph = types.ModuleType("kernel_import_graph")
    graph.build_graph = lambda root, cache_dir=None: object()
    graph.impacted_tests = lambda _graph, tests, _touched: (frozenset(tests), False)
    monkeypatch.setitem(sys.modules, "kernel_import_graph", graph)
    root = _hostile_workspace(tmp_path / "ws")
    cache = tmp_path / "cache"
    kis.save_state(cache, kis.SuiteState(full_suite_seconds=None, eligibility_checked=True))

    receipt = kis.impacted_receipt(root, sys.executable, ["app.py"], cache_dir=cache)

    assert (root / "app.py").read_text() == _APP
    assert receipt is not None and "1 passed, 0 failed, 0 errors" in receipt.splitlines()[0]


def test_original_suite_cannot_rewrite_delivery_or_read_keys(tmp_path: Path, provider_key: None) -> None:
    root = _hostile_workspace(tmp_path / "ws")

    receipt = original_suite_receipt(root, sys.executable)

    assert (root / "app.py").read_text() == _APP
    assert receipt is not None and "1 passed, 0 failed, 0 errors" in receipt


def test_sandbox_start_failure_skips_instead_of_running_bare(tmp_path: Path, monkeypatch) -> None:
    import kernel_test_isolation

    def refuse(*_args, **_kwargs):
        raise RuntimeError("no sandbox backend")

    monkeypatch.setattr(kernel_test_isolation, "isolated_command", refuse)
    root = _hostile_workspace(tmp_path / "ws")
    _write(root / "tests" / "test_marker.py",
           "from pathlib import Path\nPath(__file__).with_name('ran').write_text('x')\n")
    with pytest.raises(OSError):
        kis._run_pytest(root, sys.executable, ["tests"], 60.0)
    assert original_suite_receipt(root, sys.executable) is None
    assert not (root / "tests" / "ran").exists()


def test_git_reads_ignore_workspace_fsmonitor(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    _write(root / "app.py", _APP)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    marker = tmp_path / "fsmonitor-ran"
    hook = root / "fsmon.sh"
    hook.write_text(f"#!/bin/sh\ntouch {marker}\n")
    hook.chmod(0o755)
    subprocess.run(["git", "-C", str(root), "config", "core.fsmonitor", str(hook)], check=True)
    _write(root / "tests" / "test_a.py", "def test_a():\n    pass\n")
    subprocess.run(["git", "-C", str(root), "add", "tests/test_a.py"], check=True,
                   env={**os.environ, "GIT_CONFIG_PARAMETERS": "'core.fsmonitor=false'"})

    assert "app.py" in (kis.touched_since_base(root) or [])
    assert kis.test_universe(root) == ["tests/test_a.py"]
    assert not marker.exists()


def test_xdist_is_loaded_explicitly_when_plugin_autoload_is_off(tmp_path: Path, monkeypatch) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr(kis, "xdist_available", lambda _exe: True)
    monkeypatch.setattr(kis, "_plugin_autoload_off", lambda: True)
    monkeypatch.setattr(kis, "_sandboxed", lambda command, root, exe: (seen.append(command) or command, {}))
    monkeypatch.setattr(kis.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "", ""))
    kis._run_pytest(tmp_path, sys.executable, [f"tests/test_{i}.py" for i in range(kis._XDIST_MIN_TARGETS)], 1.0)
    command = seen[0]
    assert command[3:5] == ["-p", "xdist.plugin"] and command[-2:] == ["-n", "auto"]
