"""The capability probe imports the running engine's own stateframe tree, never another one.

The probe runs ``python -P`` with an allowlisted environment, so neither the working directory nor
PYTHONPATH reaches it. When stateframe is importable only through PYTHONPATH (a source checkout or
a test gate), the probe still has to load the grammar adapter from the exact tree the engine runs
from, and a workspace or a different install that also holds a ``stateframe`` package must never be
imported in its place. When the adapter genuinely cannot load, the run says so loudly.
"""
from __future__ import annotations

import importlib.util
import io
import subprocess
from pathlib import Path

import pytest

from stateframe import runner
from stateframe.engine import kernel_reason_log as reason_log

_GRAMMARS_HERE = all(importlib.util.find_spec(name) is not None
                     for name in ("tree_sitter", "tree_sitter_python"))


@pytest.fixture
def stream():
    reason_log.reset_for_tests()
    out = io.StringIO()
    reason_log.configure(level="WARN", stream=out)
    yield out
    reason_log.reset_for_tests()


def _options(tmp_path: Path) -> runner.RunOptions:
    import sys

    return runner.RunOptions(repo=tmp_path, task="Inspect the repository.", endpoint=None,
                             python=sys.executable, timeout_s=30)


def _probe_with(monkeypatch, *, cwd: Path, pythonpath: Path) -> list[list[str]]:
    """Run the real probe, but with ``cwd`` and ``pythonpath`` forced into its process."""
    real_run = subprocess.run
    commands: list[list[str]] = []

    def run(command, *args, **kwargs):
        commands.append(list(command))
        kwargs["cwd"] = str(cwd)
        kwargs["env"] = {**kwargs.get("env", {}), "PYTHONPATH": str(pythonpath)}
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(runner.subprocess, "run", run)
    return commands


def test_probe_loads_grammars_when_stateframe_comes_only_from_pythonpath(tmp_path, stream):
    receipt = runner._probe_capabilities(_options(tmp_path))
    repo_map = receipt["repo_map_ast"]
    assert "grammar install failed" not in repo_map["detail"]
    if _GRAMMARS_HERE:
        assert repo_map["enabled"] is True, repo_map
        assert "python" in repo_map["detail"]


def test_workspace_stateframe_package_is_never_imported(tmp_path, monkeypatch, stream):
    workspace = tmp_path / "workspace"
    fake = workspace / "stateframe"
    fake.mkdir(parents=True)
    marker = tmp_path / "foreign-stateframe-imported"
    (fake / "__init__.py").write_text(f"open({str(marker)!r}, 'w').close()\n")
    (fake / "ts_grammars.py").write_text(
        f"open({str(marker)!r}, 'w').close()\n"
        "def install_as_language_pack():\n    return False\n"
        "def available_languages():\n    return []\n")
    commands = _probe_with(monkeypatch, cwd=workspace, pythonpath=workspace)
    receipt = runner._probe_capabilities(_options(tmp_path))
    assert commands, "the probe never ran"
    assert not marker.exists(), "the probe imported a stateframe package from outside the engine tree"
    repo_map = receipt["repo_map_ast"]
    assert receipt["schema_validation"]["enabled"] is not None
    assert "grammar install failed" not in repo_map["detail"]
    if _GRAMMARS_HERE:
        assert repo_map["enabled"] is True, repo_map


def test_unloadable_grammar_adapter_is_a_loud_typed_event(tmp_path, monkeypatch, stream):
    shadow = tmp_path / "shadow"
    (shadow / "tree_sitter").mkdir(parents=True)
    (shadow / "tree_sitter" / "__init__.py").write_text("raise ImportError('no native core')\n")
    _probe_with(monkeypatch, cwd=tmp_path, pythonpath=shadow)
    receipt = runner._probe_capabilities(_options(tmp_path))
    assert receipt["repo_map_ast"]["enabled"] is False
    assert "repo map AST OFF" in receipt["display"]
    cause = reason_log.run_summary()["by_cause"]["fallback:repo_map_ast_unavailable"]
    assert cause["count"] == 1
    line = next(line for line in stream.getvalue().splitlines() if "repo map AST unavailable" in line)
    assert line.startswith("[stateframe] WARN runner: ")
    assert "tree-sitter-language-pack missing" in line


def test_receipt_with_repo_map_on_emits_no_repo_map_event(tmp_path, monkeypatch, stream):
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a[0], 0, stdout='{"schema_validation": {"enabled": true, "detail": "jsonschema 4"}, '
                        '"yaml": {"enabled": true, "detail": "PyYAML 6"}, '
                        '"repo_map_ast": {"enabled": true, "detail": "1 languages: python"}}'))
    runner._probe_capabilities(_options(tmp_path))
    assert "fallback:repo_map_ast_unavailable" not in reason_log.run_summary()["by_cause"]


def test_own_import_root_is_the_directory_holding_this_package():
    import stateframe
    from stateframe import _own_tree

    assert Path(_own_tree.own_import_root()) == Path(stateframe.__file__).resolve().parent.parent


def test_own_import_root_of_a_zipapp_is_the_archive(tmp_path):
    import sys
    import zipfile

    import stateframe

    package = Path(stateframe.__file__).resolve().parent
    archive = tmp_path / "app.pyz"
    with zipfile.ZipFile(archive, "w") as bundle:
        for name in ("__init__.py", "_own_tree.py"):
            bundle.write(package / name, f"stateframe/{name}")
    code = "from stateframe._own_tree import own_import_root; print(own_import_root())"
    out = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(archive)!r}); {code}"],
                         capture_output=True, text=True, check=True, cwd=tmp_path)
    root = out.stdout.strip()
    assert root == str(archive)
    from stateframe._own_tree import PRELUDE, OWN_TREE_FLAG
    probe = PRELUDE + "import stateframe; print(stateframe.__file__)"
    out = subprocess.run([sys.executable, "-I", "-c", probe, OWN_TREE_FLAG, root],
                         capture_output=True, text=True, check=True, cwd=tmp_path)
    assert out.stdout.strip().startswith(str(archive) + "/stateframe/")


def test_otel_companion_worker_imports_the_same_tree():
    from stateframe._own_tree import own_import_root
    from stateframe.otel.companion import worker_environment

    assert worker_environment({})["PYTHONPATH"] == own_import_root()
