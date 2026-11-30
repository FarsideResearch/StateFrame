"""Regression coverage for the reviewed process-spawn allowlist."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace

import pytest

from _stateframe_home import isolated_stateframe_home


GUARD_PATH = Path(__file__).with_name("test_engine_subprocess_guard.py")


def _load_spawn_guard():
    spec = importlib.util.spec_from_file_location(
        "_stateframe_engine_subprocess_guard", GUARD_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reviewed_site_is_pinned_and_unregistered_scratch_spawn_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    guard = _load_spawn_guard()

    guard.test_engine_process_spawn_sites_match_reviewed_allowlist()

    scratch_engine = tmp_path / "engine"
    scratch_engine.mkdir()
    (scratch_engine / "unreviewed_spawn.py").write_text(
        "import subprocess\nsubprocess.run(['git', 'status'])\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(guard, "ENGINE_DIR", scratch_engine)

    with pytest.raises(
        AssertionError,
        match=r"unreviewed_spawn\.py: new unsandboxed process call sites",
    ):
        guard.test_engine_process_spawn_sites_match_reviewed_allowlist()


def test_witness_pytest_and_ledger_ignore_checks_use_sandboxed_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    execution = importlib.import_module("kernel_execution_policy")
    witness = importlib.import_module("kernel_blind_witness")
    ledger_module = importlib.import_module("kernel_obligation_ledger")
    calls: list[tuple[tuple[str, ...], Path, dict[str, object]]] = []

    home = tmp_path / "home"
    home.mkdir()
    stateframe_home = Path(isolated_stateframe_home()) / "hs-lc-sandbox-checks"
    stateframe_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", str(stateframe_home))

    def run_sandboxed(command, cwd, **kwargs):
        argv = tuple(str(part) for part in command)
        workdir = Path(cwd)
        calls.append((argv, workdir, dict(kwargs)))
        if "check-ignore" in argv:
            return SimpleNamespace(
                timed_out=False,
                completed=CompletedProcess(argv, 1, stdout="", stderr=""),
            )

        junit = next(part.removeprefix("--junitxml=") for part in argv
                     if part.startswith("--junitxml="))
        report = workdir / junit
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(
            "<testsuite tests='1'><testcase classname='witness' name='test_public_api' />"
            "</testsuite>",
            encoding="utf-8",
        )
        return SimpleNamespace(
            timed_out=False,
            completed=CompletedProcess(argv, 0, stdout="1 passed", stderr=""),
        )

    monkeypatch.setattr(execution, "run_sandboxed", run_sandboxed)

    ledger_root = tmp_path / "ledger-root"
    ledger_root.mkdir()
    (ledger_root / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    ledger = ledger_module.Ledger([], repo_root=ledger_root)
    assert ledger._path_problem("module.py") == ("module.py", None)

    workspace = tmp_path / "witness-workspace"
    witness_path = Path("tests/_witness/test_W_O1.py")
    (workspace / witness_path.parent).mkdir(parents=True)
    (workspace / witness_path).write_text(
        "def test_public_api():\n    assert True\n", encoding="utf-8",
    )
    status, _report, receipt = witness._triage_witness_sandbox(
        workspace,
        workspace,
        None,
        "O1",
        witness_path.as_posix(),
        "a" * 64,
        sys.executable,
        3.0,
        1,
    )

    assert status == "passed"
    assert receipt is not None and receipt["status"] == "passed"
    assert len(calls) == 2
    ignore_argv, ignore_root, ignore_options = calls[0]
    assert ignore_root == ledger_root
    assert ignore_argv[:3] == ("git", "check-ignore", "--quiet")
    assert ignore_options["readonly_workspace"] is True

    witness_argv, witness_root, witness_options = calls[1]
    assert witness_root == workspace
    assert witness_argv[0] == sys.executable
    assert "pytest.main" in witness_argv[2]
    assert witness_path.as_posix() in witness_argv
    assert witness_options["generic_check"] is True


@pytest.mark.parametrize(
    ("returncode", "stdout", "stderr", "has_git_metadata", "expected"),
    [
        (1, "", "", True, ("module.py", None)),
        (0, "", "", True, (None, "path is ignored by Git")),
        (1, "", "bwrap: No permissions to create new namespace", True,
         (None, "could not verify whether path is ignored")),
        (1, "unexpected output", "", True,
         (None, "could not verify whether path is ignored")),
        (1, "", "unexpected output", True,
         (None, "could not verify whether path is ignored")),
        (128, "", "fatal: not a git repository (or any parent directory)", False,
         ("module.py", None)),
        (128, "", "fatal: not a git repository (or any parent up to mount point /workspace)\n"
         "Stopping at filesystem boundary (GIT_DISCOVERY_ACROSS_FILESYSTEM not set).\n",
         False, ("module.py", None)),
        (128, "", "fatal: not a git repository (or any parent directory)\nlauncher error",
         False, (None, "could not verify whether path is ignored")),
        (2, "", "fatal: not a git repository (or any parent directory)", False,
         (None, "could not verify whether path is ignored")),
        (128, "", "bwrap: No permissions to create new namespace", False,
         (None, "could not verify whether path is ignored")),
        (128, "", "fatal: not a git repository (or any parent directory)", True,
         (None, "could not verify whether path is ignored")),
    ],
)
def test_git_ignore_result_requires_unambiguous_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    returncode: int, stdout: str, stderr: str, has_git_metadata: bool,
    expected: tuple[str | None, str | None],
) -> None:
    import importlib

    execution = importlib.import_module("kernel_execution_policy")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    if has_git_metadata:
        (repo / ".git").mkdir()

    def run_sandboxed(command, _cwd, **_kwargs):
        argv = tuple(str(part) for part in command)
        return SimpleNamespace(
            timed_out=False,
            completed=CompletedProcess(argv, returncode, stdout=stdout, stderr=stderr),
        )

    monkeypatch.setattr(execution, "run_sandboxed", run_sandboxed)
    ledger = importlib.import_module("kernel_obligation_ledger").Ledger(repo_root=repo)

    assert ledger._path_problem("module.py") == expected


def test_git_ignore_check_keeps_symlink_escape_blocked_without_spawning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    execution = importlib.import_module("kernel_execution_policy")
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("VALUE = 2\n", encoding="utf-8")
    (repo / "link.py").symlink_to(outside)

    def reject_spawn(*_args, **_kwargs):
        pytest.fail("outside symlink should be rejected before Git ignore checks")

    monkeypatch.setattr(execution, "run_sandboxed", reject_spawn)
    ledger = importlib.import_module("kernel_obligation_ledger").Ledger(repo_root=repo)

    assert ledger._path_problem("link.py") == (
        None, "path resolves outside the repository",
    )


def test_witness_candidate_vacuity_check_keeps_named_test_scope() -> None:
    import importlib

    witness = importlib.import_module("kernel_blind_witness")
    valid = (
        "from app.answer import answer\n\n"
        "def test_O1_public_answer():\n"
        "    assert answer() == 42\n"
    )
    assert witness._parse_python_response(valid) == valid

    vacuous = "def test_O1_empty():\n    assert True\n"
    assert witness._parse_python_response(vacuous) is None
