"""Wiring tests for the impacted-suite receipt: git-touched files, end-to-end receipts,
the finish ritual (import check) and the react_repair submit-site guard."""

from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

import kernel_impacted_suite as kis

REACT_REPAIR = Path(__file__).resolve().parents[1] / "src" / "stateframe" / "engine" / "probes" / "react_repair.py"


def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body), encoding="utf-8")


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        check=True, capture_output=True,
    )


def _git_repo(root: Path) -> Path:
    """Tiny package plus three original tests, committed as the base."""
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True, capture_output=True)
    _write(root / "pkg" / "__init__.py", "")
    _write(root / "pkg" / "mod.py", "VALUE = 1\n")
    _write(root / "pkg" / "old.py", "NAME = 'old'\n")
    _write(root / "tests" / "test_ok.py", "from pkg.mod import VALUE\n\ndef test_ok():\n    assert VALUE == 1\n")
    _write(root / "tests" / "test_other.py", "def test_other():\n    assert True\n")
    _write(root / "tests" / "test_third.py", "def test_third():\n    assert True\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    return root


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kis, "default_cache_dir", lambda root: tmp_path / "cache")
    monkeypatch.delenv("STATEFRAME_IMPACTED_SUITE", raising=False)


# ---------------------------------------------------------------------------
# touched_since_base
# ---------------------------------------------------------------------------

def test_touched_since_base_reports_modified_added_renamed_and_excludes_witness(tmp_path: Path) -> None:
    root = _git_repo(tmp_path / "repo")
    _write(root / "pkg" / "mod.py", "VALUE = 2\n")  # modified tracked
    _write(root / "pkg" / "fresh.py", "X = 1\n")  # added untracked
    _git(root, "mv", "pkg/old.py", "pkg/renamed.py")  # rename: new path counts, old path does not
    _write(root / "tests" / "_witness" / "test_host.py", "def test_host():\n    pass\n")
    _write(root / "README.md", "not python\n")

    touched = kis.touched_since_base(root)

    assert "pkg/mod.py" in touched
    assert "pkg/fresh.py" in touched
    assert "pkg/renamed.py" in touched
    assert "pkg/old.py" not in touched
    assert not any(path.startswith("tests/_witness/") for path in touched)
    assert "README.md" not in touched


def test_touched_since_base_non_git_directory_is_unknown(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    _write(plain / "pkg" / "mod.py", "VALUE = 1\n")

    assert kis.touched_since_base(plain) is None


# ---------------------------------------------------------------------------
# receipt_for_run end to end (real pytest on a tiny git repo)
# ---------------------------------------------------------------------------

def test_receipt_names_the_test_that_a_product_edit_broke(tmp_path: Path) -> None:
    root = _git_repo(tmp_path / "repo")
    _write(root / "pkg" / "mod.py", "VALUE = 2\n")  # product edit breaks tests/test_ok.py only

    receipt = kis.receipt_for_run(root, sys.executable)

    assert receipt is not None
    assert "test_ok" in receipt
    assert "1 failed" in receipt
    assert "PARTIAL" not in receipt


def test_host_witness_import_error_is_set_aside_and_originals_still_report(tmp_path: Path) -> None:
    # Witnesses are --ignore'd, never collected, so their import error cannot poison the receipt.
    # (The "Host witness collection error" formatter is covered with a fake run in test_impacted_suite.py.)
    root = _git_repo(tmp_path / "repo")
    _write(root / "tests" / "_witness" / "test_host.py", "import no_such_host_module_for_witness\n\ndef test_h():\n    pass\n")
    _write(root / "pkg" / "mod.py", "VALUE = 3\n")

    receipt = kis.receipt_for_run(root, sys.executable)

    assert receipt is not None
    assert "test_ok" in receipt
    assert "1 failed, 0 errors" in receipt
    assert "no_such_host_module_for_witness" not in receipt
    assert "tests/_witness/" not in receipt


# ---------------------------------------------------------------------------
# finish_ritual_receipt
# ---------------------------------------------------------------------------

def test_ritual_reports_touched_module_that_fails_to_import(tmp_path: Path) -> None:
    root = _git_repo(tmp_path / "repo")
    _write(root / "pkg" / "broken.py", "def broken(:\n    pass\n")

    receipt = kis.finish_ritual_receipt(root, sys.executable)

    assert receipt is not None
    assert "Import check: 1 touched module failed to import:" in receipt
    assert "pkg.broken (pkg/broken.py)" in receipt
    assert "SyntaxError" in receipt


@pytest.mark.host_sandbox
def test_ritual_import_check_cannot_write_the_workspace(tmp_path: Path) -> None:
    """Importing a touched script-like module must not mutate the files being delivered."""
    root = _git_repo(tmp_path / "repo")
    _write(root / "pkg" / "script.py", """\
        from pathlib import Path

        Path("pkg/mod.py").write_text("VALUE = 99\\n")
        Path("generated.txt").write_text("side effect\\n")
    """)

    kis.finish_ritual_receipt(root, sys.executable)

    assert (root / "pkg" / "mod.py").read_text() == "VALUE = 1\n"
    assert not (root / "generated.txt").exists()


def test_ritual_clean_tree_has_no_import_line(tmp_path: Path) -> None:
    root = _git_repo(tmp_path / "repo")
    _write(root / "pkg" / "mod.py", "VALUE = 5\n")

    receipt = kis.finish_ritual_receipt(root, sys.executable)

    assert receipt is not None
    assert "Import check" not in receipt
    assert "pkg.mod" not in receipt


def test_ritual_import_block_caps_at_five_lines(tmp_path: Path) -> None:
    failures = [f"pkg.m{i} (pkg/m{i}.py): ModuleNotFoundError: x" for i in range(7)]

    block = kis._import_block(failures)

    assert block is not None
    assert block.splitlines()[0] == "Import check: 7 touched modules failed to import:"
    assert len(block.splitlines()) == 1 + 5 + 1
    assert block.splitlines()[-1] == "- (+2 more)"
    assert len(block) <= kis._MAX_IMPORT_BLOCK_CHARS


def test_ritual_first_done_only_per_runtime(tmp_path: Path) -> None:
    root = _git_repo(tmp_path / "repo")
    runtime = SimpleNamespace()

    first = kis.finish_ritual_receipt(root, sys.executable, runtime)
    second = kis.finish_ritual_receipt(root, sys.executable, runtime)

    assert first is not None
    assert second is None


def test_ritual_first_done_only_per_root_without_runtime(tmp_path: Path) -> None:
    root = _git_repo(tmp_path / "repo")

    assert kis.finish_ritual_receipt(root, sys.executable) is not None
    assert kis.finish_ritual_receipt(root, sys.executable) is None


def test_ritual_never_raises_on_missing_interpreter(tmp_path: Path) -> None:
    root = _git_repo(tmp_path / "repo")

    assert kis.finish_ritual_receipt(root, str(tmp_path / "no-such-python")) is None


# ---------------------------------------------------------------------------
# Switch-off parity: react_repair's ritual call is only reachable under the switch
# ---------------------------------------------------------------------------

def _parents(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    return {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}


def _is_switch_guard(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Call)
        and isinstance(node.test.func, ast.Name)
        and node.test.func.id == "_osr_enabled"
    )


def test_react_repair_ritual_call_is_inside_switch_guard() -> None:
    tree = ast.parse(REACT_REPAIR.read_text(encoding="utf-8"))
    parents = _parents(tree)
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_osr_finish"
    ]

    assert len(calls) == 1, "exactly one finish-ritual call site expected"
    node: ast.AST = calls[0]
    guarded = False
    while node in parents:
        node = parents[node]
        if _is_switch_guard(node):
            guarded = True
            break
    assert guarded, "finish_ritual_receipt must only run inside the STATEFRAME_IMPACTED_SUITE guard"


def test_switch_off_means_guard_is_false(monkeypatch: pytest.MonkeyPatch) -> None:
    from kernel_original_suite_receipt import enabled

    monkeypatch.delenv("STATEFRAME_IMPACTED_SUITE", raising=False)
    assert enabled() is False
    monkeypatch.setenv("STATEFRAME_IMPACTED_SUITE", "on")
    assert enabled() is True


# ---------------------------------------------------------------------------
# Regression: 12-02 quota seed 2. The engine workspace has no .git; touched came back
# empty, the cache key never changed, and the model got the same stale receipt 4 times.
# ---------------------------------------------------------------------------

def _plain_repo(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / "pkg").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    (root / "tests" / "test_calc.py").write_text(
        "from pkg.calc import add\n\ndef test_add():\n    assert add(1, 2) == 3\n"
    )
    return root


def test_no_git_workspace_edit_invalidates_cached_receipt(tmp_path: Path, monkeypatch) -> None:
    root = _plain_repo(tmp_path)
    monkeypatch.setattr(kis, "default_cache_dir", lambda _root: tmp_path / "cache")
    first = kis.receipt_for_run(root, sys.executable)
    assert first is not None and "1 passed" in first
    (root / "pkg" / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    second = kis.receipt_for_run(root, sys.executable)
    assert second is not None
    assert "cached" not in second
    assert "1 failed" in second


def test_no_git_workspace_unchanged_tree_still_hits_cache(tmp_path: Path, monkeypatch) -> None:
    root = _plain_repo(tmp_path)
    monkeypatch.setattr(kis, "default_cache_dir", lambda _root: tmp_path / "cache")
    kis.receipt_for_run(root, sys.executable)
    kis.receipt_for_run(root, sys.executable)
    third = kis.receipt_for_run(root, sys.executable)
    assert third is not None and "cached, same tree" in third


def test_workspace_inside_parent_git_repo_is_unknown(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    subprocess.run(["git", "init", "-q", str(parent)], check=True)
    ws = parent / "ws"
    ws.mkdir()
    (ws / "a.py").write_text("x = 1\n")
    assert kis.touched_since_base(ws) is None


def test_cache_key_changes_when_an_untouched_file_changes(tmp_path: Path) -> None:
    root = _plain_repo(tmp_path)
    key1 = kis._cache_key(root, "py", [], ["tests/test_calc.py"], None, "full")
    (root / "pkg" / "calc.py").write_text("def add(a, b):\n    return 0\n")
    key2 = kis._cache_key(root, "py", [], ["tests/test_calc.py"], None, "full")
    assert key1 != key2
