"""A suite whose runner cannot start must read as an environment error, never a clean 0/0/0.

Repro: a venv whose pytest comes from a .pth that points outside the venv. Inside the
read-only check sandbox that directory is not visible, so the runner dies with
"No module named pytest" before collecting anything.
"""
from __future__ import annotations

import importlib.metadata
import shutil
import subprocess
import sys
from pathlib import Path

import kernel_impacted_suite as kis
import kernel_original_suite_receipt as osr
import pytest

_ZERO_COUNTS = "0 passed, 0 failed, 0 errors"


def _completed(returncode: int, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["python"], returncode, stdout, stderr)


def test_missing_runner_is_an_environment_error() -> None:
    loud = osr.runner_environment_error(
        _completed(1, stderr="/venv/bin/python: No module named pytest\n"), "Suite")
    assert loud is not None
    assert loud.startswith("Suite: ENVIRONMENT_ERROR No module named pytest (exit 1)")
    assert "NOT a pass" in loud and "environment problem" in loud


def test_broken_conftest_names_the_import_error() -> None:
    stderr = ("ImportError while loading conftest '/w/tests/conftest.py'.\n"
              "tests/conftest.py:1: in <module>\n    import missing_dep\n"
              "E   ModuleNotFoundError: No module named 'missing_dep'\n")
    loud = osr.runner_environment_error(_completed(4, stderr=stderr), "Suite")
    assert loud is not None and "No module named 'missing_dep'" in loud


@pytest.mark.parametrize("completed", [
    _completed(0, stdout="2 passed in 0.1s\n"),
    _completed(1, stdout="1 failed, 1 passed in 0.1s\n"),
    _completed(2, stdout="1 error in 0.1s\n"),
    _completed(5, stdout="no tests ran in 0.01s\n"),
])
def test_real_results_are_not_environment_errors(completed: subprocess.CompletedProcess[str]) -> None:
    assert osr.runner_environment_error(completed, "Suite") is None


def _run_pytest(root: Path, monkeypatch: pytest.MonkeyPatch, addopts: str = "",
                *extra: str) -> subprocess.CompletedProcess[str]:
    monkeypatch.setenv("PYTEST_ADDOPTS", addopts)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *extra, "tests"],
        cwd=root, capture_output=True, text=True, check=False)


def _red_repo(root: Path) -> Path:
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "test_x.py").write_text(
        "def test_red():\n    assert 1 == 2\n\ndef test_green():\n    assert True\n")
    return root


@pytest.mark.parametrize("addopts", ["", "-q", "-q -q", "-rN", "-q -q -rN"])
def test_failing_pytest_is_red_not_environment_under_any_verbosity(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, addopts: str) -> None:
    """Exit 1 from pytest means tests failed, even when quiet flags drop every count line."""
    completed = _run_pytest(_red_repo(tmp_path), monkeypatch, addopts, "-q")
    assert completed.returncode == 1
    assert osr.runner_environment_error(completed, "Suite") is None


@pytest.mark.parametrize("continue_flag", [(), ("--continue-on-collection-errors",)])
def test_tests_ran_then_an_import_error_is_failing_not_environment(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, continue_flag: tuple[str, ...]) -> None:
    """One file collects and runs; another hits an import error: a red result, exit 1 or 2."""
    root = _red_repo(tmp_path)
    (root / "tests" / "test_y.py").write_text("import missing_dep_c23\n\ndef test_y():\n    pass\n")
    completed = _run_pytest(root, monkeypatch, "-q -q", "-q", *continue_flag)
    assert completed.returncode in (1, 2)
    assert osr.runner_environment_error(completed, "Suite") is None


def test_pytest_that_cannot_import_is_an_environment_error() -> None:
    completed = subprocess.CompletedProcess(
        ["/venv/bin/python", "-m", "pytest", "tests"], 1, "",
        "/venv/bin/python: No module named pytest\n")
    loud = osr.runner_environment_error(completed, "Suite")
    assert loud is not None and "ENVIRONMENT_ERROR No module named pytest (exit 1)" in loud


def test_conftest_import_error_under_real_pytest_is_an_environment_error(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _red_repo(tmp_path)
    (root / "tests" / "conftest.py").write_text("import missing_dep_c23\n")
    completed = _run_pytest(root, monkeypatch, "-q -q", "-q")
    assert completed.returncode == 4
    loud = osr.runner_environment_error(completed, "Suite")
    assert loud is not None and "missing_dep_c23" in loud


def test_wrapped_pytest_command_is_still_classified_by_exit_code() -> None:
    completed = subprocess.CompletedProcess(
        ["bwrap", "--ro-bind", "/", "/", "--", sys.executable, "-m", "pytest", "-q", "tests"],
        1, "FAILED tests/test_x.py::test_red - assert 1 == 2\n", "")
    assert osr.runner_environment_error(completed, "Suite") is None


def test_unknown_runner_keeps_the_output_fallback() -> None:
    """Exit codes mean nothing for a non-pytest runner: no counts still reads as not started."""
    completed = subprocess.CompletedProcess(["make", "check"], 1, "FAILED somewhere\n", "")
    assert osr.runner_environment_error(completed, "Suite") is not None
    counted = subprocess.CompletedProcess(["make", "check"], 1, "1 failed, 2 passed\n", "")
    assert osr.runner_environment_error(counted, "Suite") is None


@pytest.mark.parametrize("args", ["bash -c 'python -m pytest -q tests'",
                                  ["bash", "-c", "python -m pytest -q tests"]])
def test_string_or_shell_commands_use_the_output_fallback(args: object) -> None:
    """A command string or a shell -c body is not parsed for pytest; the output rule applies."""
    quiet_red = subprocess.CompletedProcess(args, 1, "FAILED tests/test_x.py::test_red\n", "")
    assert osr.runner_environment_error(quiet_red, "Suite") is not None
    counted = subprocess.CompletedProcess(args, 1, "1 failed in 0.1s\n", "")
    assert osr.runner_environment_error(counted, "Suite") is None


def test_signal_killed_pytest_is_started_only_with_result_lines() -> None:
    args = ["python3", "-m", "pytest", "-q", "tests"]
    with_lines = subprocess.CompletedProcess(args, -9, "FAILED tests/test_x.py::test_red\n", "")
    assert osr.runner_environment_error(with_lines, "Suite") is None
    silent = subprocess.CompletedProcess(args, -9, "", "")
    assert osr.runner_environment_error(silent, "Suite") is not None


@pytest.mark.parametrize("addopts", ["-q", "-q -q"])
def test_quiet_failing_suite_still_makes_the_skeptic_refuse_done(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, addopts: str) -> None:
    """Regression lock: a real red suite under quiet addopts is red evidence, so done is refused."""
    from types import SimpleNamespace

    import kernel_v46_mechanism_wiring as wiring

    completed = _run_pytest(_red_repo(tmp_path), monkeypatch, addopts, "-q")
    assert completed.returncode == 1
    assert osr.runner_environment_error(completed, "Suite") is None
    monkeypatch.setenv("STATEFRAME_DETREASON_SKEPTIC", "on")
    events: list[dict] = []
    runtime = SimpleNamespace(
        journal=SimpleNamespace(emit=lambda kind, **f: events.append({"kind": kind, **f})),
        binding=lambda: {"product_revision": "r1"},
        owner=SimpleNamespace(last_test_exit=completed.returncode, current_step=4, fn=None),
        test_receipts=(),
    )
    finding = wiring.skeptic_before_completion(runtime, True)
    assert finding is not None
    assert finding["finding"] == "completion claim conflicts with a recorded red check"
    fired = [event for event in events if event["kind"] == "skeptic_fired"]
    assert fired[-1]["payload"]["environment_inconclusive"] is False


def _sandbox_available() -> bool:
    from kernel_test_isolation import backend
    try:
        return backend() is not None
    except (OSError, RuntimeError):
        return False


def _pth_venv(tmp_path: Path) -> str:
    """Venv without pytest of its own; a .pth points at an outside dir that holds pytest."""
    outside = tmp_path / "outside-site"
    for name in ("pytest", "pluggy", "iniconfig", "packaging", "pygments"):
        dist = importlib.metadata.distribution(name)
        for rel in dist.files or ():
            if rel.is_absolute() or ".." in rel.parts or rel.suffix in {".pyc", ".pth"}:
                continue
            source = Path(dist.locate_file(rel))
            if source.is_file():
                (outside / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, outside / rel)
    base = str(Path(getattr(sys, "_base_executable", sys.executable)).resolve())
    venv = tmp_path / "venv"
    subprocess.run([base, "-m", "venv", "--without-pip", str(venv)], check=True)
    python = venv / "bin" / "python"
    purelib = subprocess.run([str(python), "-c", "import sysconfig;print(sysconfig.get_path('purelib'))"],
                             capture_output=True, text=True, check=True).stdout.strip()
    (Path(purelib) / "outside.pth").write_text(f"{outside}\n", encoding="utf-8")
    # Precondition: outside the sandbox the .pth works, so the failure is the sandbox view.
    subprocess.run([str(python), "-c", "import pytest"], check=True)
    return str(python)


def _venv_without_pytest(tmp_path: Path) -> str:
    """A venv whose interpreter cannot import pytest: the runner dies before collecting.

    This is what a sandboxed check sees when pytest comes from a .pth outside the venv,
    and what any check sees when the project venv simply lacks pytest.
    """
    base = str(Path(getattr(sys, "_base_executable", sys.executable)).resolve())
    venv = tmp_path / "venv"
    subprocess.run([base, "-m", "venv", "--without-pip", str(venv)], check=True)
    python = venv / "bin" / "python"
    probe = subprocess.run([str(python), "-c", "import pytest"], capture_output=True, check=False)
    if probe.returncode == 0:
        pytest.skip("base interpreter exposes pytest to a fresh venv")
    return str(python)


def _repo(root: Path) -> Path:
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "mod.py").write_text("VALUE = 1\n")
    (root / "tests").mkdir()
    (root / "tests" / "test_mod.py").write_text("from pkg.mod import VALUE\n\ndef test_ok():\n    assert VALUE == 1\n")
    return root


needs_sandbox = pytest.mark.skipif(not sys.platform.startswith("linux") or not _sandbox_available(),
                                   reason="needs the bwrap check sandbox")


@needs_sandbox
def test_impacted_suite_pth_pytest_is_loud(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    python = _pth_venv(tmp_path)
    root = _repo(tmp_path / "work")
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", python)
    receipt = kis.impacted_receipt(root, python, ["pkg/mod.py"], cache_dir=tmp_path / "cache")
    assert receipt is not None
    assert "ENVIRONMENT_ERROR" in receipt and "No module named pytest" in receipt, receipt
    assert _ZERO_COUNTS not in receipt
    # Never cached: the next call reruns the runner instead of replaying the failure.
    stored = [p for p in (tmp_path / "cache").rglob("*") if p.is_file()]
    assert all("ENVIRONMENT_ERROR" not in p.read_text(errors="replace") for p in stored)


@needs_sandbox
def test_original_suite_fallback_pth_pytest_is_loud(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    python = _pth_venv(tmp_path)
    root = _repo(tmp_path / "work")
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", python)
    receipt = osr.original_suite_receipt(root, python, 120)
    assert receipt is not None
    assert "ENVIRONMENT_ERROR" in receipt and "No module named pytest" in receipt, receipt
    assert _ZERO_COUNTS not in receipt


def test_impacted_suite_missing_pytest_is_loud(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    python = _venv_without_pytest(tmp_path)
    root = _repo(tmp_path / "work")
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", python)
    receipt = kis.impacted_receipt(root, python, ["pkg/mod.py"], cache_dir=tmp_path / "cache")
    assert receipt is not None
    assert "ENVIRONMENT_ERROR" in receipt and "No module named pytest" in receipt, receipt
    assert _ZERO_COUNTS not in receipt
    # Never cached: the next call reruns the runner instead of replaying the failure.
    stored = [p for p in (tmp_path / "cache").rglob("*") if p.is_file()]
    assert all("ENVIRONMENT_ERROR" not in p.read_text(errors="replace") for p in stored)


def test_original_suite_fallback_missing_pytest_is_loud(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    python = _venv_without_pytest(tmp_path)
    root = _repo(tmp_path / "work")
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", python)
    receipt = osr.original_suite_receipt(root, python, 120)
    assert receipt is not None
    assert "ENVIRONMENT_ERROR" in receipt and "No module named pytest" in receipt, receipt
    assert _ZERO_COUNTS not in receipt
