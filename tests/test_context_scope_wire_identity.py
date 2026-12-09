"""A bound context scope never puts a per-process object address into identity or wire bytes.

With ``STATEFRAME_CONTEXT_SCOPE_ISOLATION=1`` the runtime carries a ``ContextScope`` object. Its
default repr is ``<... object at 0x...>``; once that reached the check binding, every check
execution reference hashed a memory address, so two runs (and a resume replay against its own
recording) sent different bytes. These tests pin the stable text form and guard the whole class:
no ``object at 0x...`` may appear in anything a run seals or sends.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from _timeouts import scaled
from stateframe.scripted_endpoint import Script, serve
from tools.compare_no_mcp_requests import write_launcher


ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "src" / "stateframe" / "engine"
OBJECT_ADDRESS = re.compile(rb"object at 0x[0-9a-fA-F]+")

_CHILD = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
from kernel_context_scope import ContextScope, ScopeIdentity, scope_binding_value
from kernel_verdict import _wire_event_refs
scope = ContextScope(None, ScopeIdentity("run-1", "workspace-1", "grant-1"))
row = {"producer": "test_subprocess", "selector": "tests/test_x.py",
       "binding": {"authorization_scope": scope_binding_value(scope)},
       "after_binding": {"authorization_scope": scope}}
print(json.dumps({"str": str(scope), "repr": repr(scope),
                  "binding": scope_binding_value(scope),
                  "refs": _wire_event_refs([(0, row)], wire_seed="task:t", wire_step=1)}))
'''


def _child_projection() -> dict[str, object]:
    result = subprocess.run(
        [sys.executable, "-c", _CHILD, str(ENGINE)],
        capture_output=True, text=True, timeout=scaled(120), check=True,
    )
    return json.loads(result.stdout)


def test_context_scope_text_and_check_refs_are_identical_across_processes():
    first, second = _child_projection(), _child_projection()
    assert first == second
    assert first["str"] == first["repr"] == first["binding"] == "context-scope/1:grant-1"
    assert not OBJECT_ADDRESS.search(json.dumps(first).encode())


def _scoped_run(work: Path) -> Path:
    repo, run, home = work / "repo", work / "run", work / "home"
    shutil.copytree(ROOT / "examples" / "discount_bug", repo)
    home.mkdir(parents=True)
    launcher = work / "fixed-seed-run.py"
    write_launcher(launcher)
    script = Script(json.loads((ROOT / "examples" / "discount_bug.script.json").read_text()))
    server = serve(script)
    environment = {name: value for name, value in os.environ.items()
                   if not name.startswith(("STATEFRAME_", "REACT_"))}
    environment.update({
        "PYTHONPATH": str(ROOT / "src"), "HOME": str(home),
        "STATEFRAME_HOME": str(home / ".stateframe"),
        "STATEFRAME_CONTEXT_SCOPE_ISOLATION": "1", "PYTHONDONTWRITEBYTECODE": "1",
    })
    try:
        result = subprocess.run(
            [sys.executable, str(launcher), "run", "--repo", str(repo),
             "--task", "Fix the pricing code so the tests pass.",
             "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
             "--model", "scripted", "--run-dir", str(run), "--test-python", sys.executable,
             "--max-turns", "16", "--quiet"],
            env=environment, capture_output=True, text=True, timeout=scaled(900))
        assert result.returncode in (0, 1), result.stdout + result.stderr
    finally:
        server.shutdown()
        server.server_close()
    assert json.loads((run / "spec.json").read_text())  # the run sealed its spec
    return run


@pytest.mark.host_sandbox
def test_scoped_runs_seal_and_send_no_object_address(tmp_path):
    runs = [_scoped_run(tmp_path / name) for name in ("a", "b")]
    for run in runs:
        leaks = [
            f"{path.relative_to(run)}: {match.group().decode()}"
            for path in sorted(run.rglob("*")) if path.is_file()
            for match in [OBJECT_ADDRESS.search(path.read_bytes())] if match
        ]
        assert not leaks, leaks
    # The wire carries check_execution_ref; two same-seed scoped runs must send equal bytes.
    requests = [sorted((run / "wire").glob("[0-9][0-9][0-9][0-9].request.json")) for run in runs]
    assert requests[0] and len(requests[0]) == len(requests[1])
    for left, right in zip(*requests):
        assert left.read_bytes() == right.read_bytes(), left.name
