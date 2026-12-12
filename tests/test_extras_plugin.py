"""The requires_extra marker: missing extra fails at collection, opt-out skips loudly, present extra runs."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import extras_plugin

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent

SAMPLE = '''
import pytest

@pytest.mark.requires_extra("repomap")
def test_needs_repomap():
    pass

def test_plain():
    pass
'''


def _run(tmp_path: Path, *, missing: bool, env_extra: dict[str, str] | None = None, body: str = SAMPLE):
    """Run a throwaway pytest session that reuses extras_plugin; `missing` forces the extra to look absent."""
    (tmp_path / "test_sample.py").write_text(body)
    (tmp_path / "conftest.py").write_text(
        f"import sys\nsys.path.insert(0, {str(TESTS)!r})\nsys.path.insert(0, {str(ROOT / 'src')!r})\n"
        "import extras_plugin, pytest\n"
        f"extras_plugin.EXTRA_MODULES['repomap'] = lambda: ({'(\"no_such_module_xyz\",)' if missing else '()'})\n"
        "def pytest_configure(config): extras_plugin.configure(config)\n"
        "def pytest_collection_modifyitems(items, config): extras_plugin.collect(items, config)\n"
        "def pytest_terminal_summary(terminalreporter, config): extras_plugin.terminal_summary(terminalreporter, config)\n")
    env = {k: v for k, v in os.environ.items() if k != extras_plugin.OPT_OUT_ENV}
    env.update(env_extra or {})
    return subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-rs", str(tmp_path)],
                          cwd=tmp_path, env=env, text=True, capture_output=True)


def test_missing_extra_fails_at_collection_with_install_command(tmp_path):
    result = _run(tmp_path, missing=True)
    out = result.stdout + result.stderr
    assert result.returncode != 0
    assert "pip install -e .[repomap]" in out and "STATEFRAME_TEST_SKIP_EXTRAS=repomap" in out
    assert "no_such_module_xyz" in out
    assert "passed" not in out  # nothing ran, not even the unmarked test


def test_opt_out_skips_marked_tests_and_warns(tmp_path):
    result = _run(tmp_path, missing=True, env_extra={"STATEFRAME_TEST_SKIP_EXTRAS": "repomap"})
    out = result.stdout
    assert result.returncode == 0, out
    assert "1 passed, 1 skipped" in out
    assert "optional extra 'repomap' not installed" in out
    assert "WARNING STATEFRAME_TEST_SKIP_EXTRAS is set (repomap: 1 test(s) skipped)" in out


def test_present_extra_runs_the_tests(tmp_path):
    result = _run(tmp_path, missing=False)
    assert result.returncode == 0, result.stdout
    assert "2 passed" in result.stdout and "WARNING" not in result.stdout


def test_opt_out_with_extra_present_still_runs_and_warns(tmp_path):
    result = _run(tmp_path, missing=False, env_extra={"STATEFRAME_TEST_SKIP_EXTRAS": "repomap"})
    assert result.returncode == 0, result.stdout
    assert "2 passed" in result.stdout
    assert "WARNING STATEFRAME_TEST_SKIP_EXTRAS is set (repomap: 0 test(s) skipped)" in result.stdout


def test_unmarked_session_is_unaffected_when_extra_missing(tmp_path):
    result = _run(tmp_path, missing=True, body="def test_plain():\n    pass\n")
    assert result.returncode == 0 and "1 passed" in result.stdout


def test_unknown_extra_names_are_rejected(tmp_path):
    bad = _run(tmp_path, missing=False, body='import pytest\n@pytest.mark.requires_extra("nope")\ndef test_x(): pass\n')
    assert bad.returncode != 0 and "known extra name" in bad.stdout + bad.stderr
    with pytest.raises(pytest.UsageError):
        extras_plugin.opted_out_extras({extras_plugin.OPT_OUT_ENV: "nope"})


def test_repomap_probe_names_tree_sitter_and_every_grammar_module():
    from stateframe import ts_grammars

    modules = set(extras_plugin.EXTRA_MODULES["repomap"]())
    assert "tree_sitter" in modules
    assert {module for module, _ in ts_grammars.GRAMMARS.values()} <= modules
