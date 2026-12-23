"""Unit tests for the impacted-suite receipt (original tests affected by a change)."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

import kernel_impacted_suite as kis

_PASS_COUNT_RE = re.compile(r"\b\d+ passed\b")
_TOUCHED = ["pkg/mod.py"]


def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body), encoding="utf-8")


def _small_repo(root: Path) -> Path:
    """Tiny real package plus three original tests: one passes, one fails, one fails (new)."""
    _write(root / "pkg" / "__init__.py", "")
    _write(root / "pkg" / "mod.py", "VALUE = 1\n")
    _write(
        root / "tests" / "test_ok.py",
        """
        from pkg.mod import VALUE

        def test_ok():
            assert VALUE == 1
        """,
    )
    _write(root / "tests" / "test_bad.py", "def test_bad():\n    assert False\n")
    _write(root / "tests" / "test_new.py", "def test_new():\n    assert 1 == 2\n")
    return root


def _originals(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (root / "tests").glob("*.py")}


def _prime(cache_dir: Path, seconds: float | None) -> None:
    """Mark eligibility as already checked so the first call skips the eligibility run."""
    kis.save_state(cache_dir, kis.SuiteState(full_suite_seconds=seconds, eligibility_checked=True))


def _install_graph(
    monkeypatch: pytest.MonkeyPatch,
    impacted: frozenset[str] | None,
    *,
    approximate: bool = False,
    graph_calls: list[object] | None = None,
) -> None:
    """Stub the sibling kernel_import_graph module (None impacted means every test is impacted)."""
    module = types.ModuleType("kernel_import_graph")

    def build_graph(root, cache_dir=None):
        if graph_calls is not None:
            graph_calls.append(root)
        return object()

    def impacted_tests(graph, test_relpaths, touched_relpaths):
        if impacted is None:
            return frozenset(test_relpaths), approximate
        return impacted, approximate

    module.build_graph = build_graph
    module.impacted_tests = impacted_tests
    monkeypatch.setitem(sys.modules, "kernel_import_graph", module)


def _spy_pytest_runs(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Record argv of every pytest invocation while still running them for real."""
    real_run = subprocess.run
    calls: list[list[str]] = []

    def spy(args, *positional, **keyword):
        if isinstance(args, list) and "pytest" in args:
            calls.append(list(args))
        return real_run(args, *positional, **keyword)

    monkeypatch.setattr(kis.subprocess, "run", spy)
    return calls


# ---------------------------------------------------------------------------
# test_universe
# ---------------------------------------------------------------------------

def test_universe_excludes_witnesses_and_authored_checks_without_git(tmp_path: Path) -> None:
    _write(tmp_path / "tests" / "test_a.py", "def test_a():\n    pass\n")
    _write(tmp_path / "tests" / "b_test.py", "def test_b():\n    pass\n")
    _write(tmp_path / "tests" / "helper.py", "X = 1\n")
    _write(tmp_path / "tests" / "conftest.py", "")
    _write(tmp_path / "tests" / "_witness" / "test_w.py", "def test_w():\n    pass\n")
    _write(tmp_path / "tests" / "_authored_checks" / "test_c.py", "def test_c():\n    pass\n")
    _write(tmp_path / "tests" / "sub" / "_authored_checks" / "test_d.py", "def test_d():\n    pass\n")
    _write(tmp_path / "tests" / "sub" / "test_e.py", "def test_e():\n    pass\n")

    assert kis.test_universe(tmp_path) == ["tests/b_test.py", "tests/sub/test_e.py", "tests/test_a.py"]


def test_universe_prefers_git_tracked_files(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    _write(tmp_path / "tests" / "test_tracked.py", "def test_t():\n    pass\n")
    _write(tmp_path / "tests" / "test_untracked.py", "def test_u():\n    pass\n")
    subprocess.run(
        ["git", "-C", str(tmp_path), "add", "tests/test_tracked.py"], check=True
    )

    assert kis.test_universe(tmp_path) == ["tests/test_tracked.py"]


def test_universe_empty_without_tests_dir(tmp_path: Path) -> None:
    assert kis.test_universe(tmp_path) == []


# ---------------------------------------------------------------------------
# build_command / xdist
# ---------------------------------------------------------------------------

def test_build_command_has_no_x_and_xdist_only_for_large_sets() -> None:
    small = [f"tests/test_{i}.py" for i in range(199)]
    large = [f"tests/test_{i}.py" for i in range(200)]

    cmd = kis.build_command(sys.executable, small, True)
    assert cmd[:4] == [sys.executable, "-m", "pytest", small[0]]
    assert "-x" not in cmd and "-n" not in cmd
    for flag in ("--ignore=tests/_witness", "-p", "no:cacheprovider", "-q", "-rfE", "--no-header"):
        assert flag in cmd

    assert kis.build_command("py", large, True)[-2:] == ["-n", "auto"]
    assert "-n" not in kis.build_command("py", large, False)


def test_xdist_available_is_true_for_installed_xdist_and_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kis, "_XDIST_CACHE", {})
    probes: list[list[str]] = []
    real_run = subprocess.run

    def counting(args, *positional, **keyword):
        if isinstance(args, list) and "import xdist" in args:
            probes.append(list(args))
        return real_run(args, *positional, **keyword)

    monkeypatch.setattr(kis.subprocess, "run", counting)
    assert kis.xdist_available(sys.executable) is True
    assert kis.xdist_available(sys.executable) is True
    assert len(probes) == 1


def test_xdist_available_false_for_missing_interpreter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kis, "_XDIST_CACHE", {})
    assert kis.xdist_available("/nonexistent/python-for-impacted-suite") is False


# ---------------------------------------------------------------------------
# State persistence
# ---------------------------------------------------------------------------

def test_state_roundtrip_corrupt_defaults_and_atomic_write(tmp_path: Path) -> None:
    state = kis.SuiteState(full_suite_seconds=3.5, eligibility_checked=True)
    assert kis.save_state(tmp_path, state) is True
    assert kis.load_state(tmp_path) == state
    assert sorted(p.name for p in tmp_path.iterdir()) == [kis._STATE_FILE]

    (tmp_path / kis._STATE_FILE).write_text("{not json", encoding="utf-8")
    assert kis.load_state(tmp_path) == kis.SuiteState()

    (tmp_path / kis._STATE_FILE).write_text(json.dumps([1, 2]), encoding="utf-8")
    assert kis.load_state(tmp_path) == kis.SuiteState()

    (tmp_path / kis._STATE_FILE).write_text(
        json.dumps({"full_suite_seconds": True, "eligibility_checked": True}), encoding="utf-8"
    )
    assert kis.load_state(tmp_path) == kis.SuiteState()


def test_eligibility_recorded_once_and_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _small_repo(tmp_path / "repo")
    cache = tmp_path / "cache"
    graph_calls: list[object] = []
    _install_graph(monkeypatch, frozenset(), graph_calls=graph_calls)
    pytest_runs = _spy_pytest_runs(monkeypatch)
    saves: list[kis.SuiteState] = []
    real_save = kis.save_state

    def counting_save(cache_dir, state):
        saves.append(state)
        return real_save(cache_dir, state)

    monkeypatch.setattr(kis, "save_state", counting_save)

    expected = _originals(root)
    first = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache, original_tests=expected)
    second = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache, original_tests=expected)

    assert first is not None and first.startswith("Full original suite (3 files")
    assert second is not None and second.startswith("Full original suite (3 files")
    assert "(cached, same tree)" in second.splitlines()[0]
    assert len(saves) == 1 and saves[0].eligibility_checked is True
    assert saves[0].full_suite_seconds is not None
    assert kis.load_state(cache).full_suite_seconds == saves[0].full_suite_seconds
    assert len(pytest_runs) == 1
    assert graph_calls == []


# ---------------------------------------------------------------------------
# Receipt contents
# ---------------------------------------------------------------------------

def test_failing_original_tests_get_base_markers(tmp_path: Path) -> None:
    root = _small_repo(tmp_path / "repo")
    cache = tmp_path / "cache"
    _prime(cache, 0.5)
    base = frozenset({"tests/test_ok.py::test_ok", "tests/test_bad.py::test_bad"})

    receipt = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache, base_pass_set=base,
                                   original_tests=_originals(root))

    assert receipt is not None
    assert receipt.splitlines()[0] == (
        "Full original suite (3 files; harness witnesses set aside): 1 passed, 2 failed, 0 errors."
    )
    assert "FAILED tests/test_bad.py::test_bad - assert False [passed at base]" in receipt
    assert "FAILED tests/test_new.py::test_new - assert 1 == 2 [red at base]" in receipt


def test_no_base_set_means_no_markers(tmp_path: Path) -> None:
    root = _small_repo(tmp_path / "repo")
    cache = tmp_path / "cache"
    _prime(cache, 0.5)

    receipt = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache)

    assert receipt is not None
    assert "FAILED tests/test_bad.py::test_bad - assert False" in receipt
    assert "[passed at base]" not in receipt and "[red at base]" not in receipt


def test_impacted_subset_header_counts_only_selected_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _small_repo(tmp_path / "repo")
    cache = tmp_path / "cache"
    _prime(cache, None)
    _install_graph(monkeypatch, frozenset({"tests/test_ok.py"}))

    receipt = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache, original_tests=_originals(root))

    assert receipt is not None
    assert receipt.splitlines()[0] == (
        "Impacted suite (1 of 3 original test files import your changed modules; "
        "harness witnesses set aside): 1 passed, 0 failed, 0 errors."
    )


def test_no_impacted_tests_runs_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _small_repo(tmp_path / "repo")
    cache = tmp_path / "cache"
    _prime(cache, None)
    _install_graph(monkeypatch, frozenset())
    pytest_runs = _spy_pytest_runs(monkeypatch)

    receipt = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache, original_tests=_originals(root))

    assert receipt is not None
    assert receipt.startswith("Impacted suite (0 of 3 original test files")
    assert receipt.endswith("nothing to run.")
    assert pytest_runs == []


def test_graph_import_failure_falls_back_to_all_tests_approximate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _small_repo(tmp_path / "repo")
    cache = tmp_path / "cache"
    _prime(cache, None)
    monkeypatch.setitem(sys.modules, "kernel_import_graph", None)  # import raises ImportError

    receipt = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache, original_tests=_originals(root))

    assert receipt is not None
    assert receipt.splitlines()[0] == (
        "Impacted suite (3 of 3 original test files import your changed modules, approximate; "
        "harness witnesses set aside): 1 passed, 2 failed, 0 errors."
    )


def test_budget_timeout_is_partial_never_a_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "repo"
    _write(root / "pkg" / "mod.py", "VALUE = 1\n")
    _write(
        root / "tests" / "test_slow.py",
        "import time\n\ndef test_slow():\n    time.sleep(5)\n",
    )
    cache = tmp_path / "cache"
    _prime(cache, None)
    _install_graph(monkeypatch, frozenset({"tests/test_slow.py"}))

    receipt = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache, budget_s=1.0)

    assert receipt is not None
    assert receipt.startswith(
        "Impacted suite: PARTIAL - ran with a 1s cap and did not finish; this is NOT a pass."
    )
    assert "Not finished: tests/test_slow.py" in receipt
    assert "Impacted suite (" not in receipt
    assert not _PASS_COUNT_RE.search(receipt)
    assert not (cache / kis._RESULTS_DIR).exists()  # partial results are never cached


def test_cache_hit_skips_pytest_and_edit_causes_miss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _small_repo(tmp_path / "repo")
    cache = tmp_path / "cache"
    _prime(cache, 0.5)
    pytest_runs = _spy_pytest_runs(monkeypatch)

    first = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache)
    second = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache)

    assert first is not None and second is not None
    assert len(pytest_runs) == 1
    assert second.splitlines()[0].endswith(" (cached, same tree)")
    assert second.splitlines()[1:] == first.splitlines()[1:]

    _write(root / "pkg" / "mod.py", "VALUE = 2\n")
    third = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache)

    assert third is not None
    assert len(pytest_runs) == 2
    assert "(cached" not in third


def test_witness_collection_error_gets_its_own_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _small_repo(tmp_path / "repo")
    cache = tmp_path / "cache"
    _prime(cache, 0.5)
    fake_stdout = (
        "ERROR collecting tests/_witness/test_host.py\n"
        "E   ImportError: no module named host\n"
        "1 error in 0.10s\n"
    )

    def fake_run(args, *positional, **keyword):
        if isinstance(args, list) and "pytest" in args:
            return subprocess.CompletedProcess(args, 2, stdout=fake_stdout, stderr="")
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="")

    monkeypatch.setattr(kis.subprocess, "run", fake_run)

    receipt = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache)

    assert receipt is not None
    assert (
        "Host witness collection error (not your product): tests/_witness/test_host.py"
        in receipt.splitlines()
    )


def test_receipt_is_capped_with_fifty_failures(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write(root / "pkg" / "mod.py", "VALUE = 1\n")
    body = "\n".join(f"def test_fail_{i:02d}():\n    assert False, 'nope {i}'\n" for i in range(50))
    _write(root / "tests" / "test_many.py", body)
    cache = tmp_path / "cache"
    _prime(cache, 0.5)

    receipt = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache, base_pass_set=frozenset())

    assert receipt is not None
    assert len(receipt) <= 1500
    failed_lines = [line for line in receipt.splitlines() if line.startswith("FAILED ")]
    assert len(failed_lines) == 8  # FAILED/ERROR listing cap
    assert all(line.endswith("[red at base]") for line in failed_lines)
    assert receipt.splitlines()[0].endswith("0 passed, 50 failed, 0 errors.")


def test_missing_interpreter_returns_none(tmp_path: Path) -> None:
    root = _small_repo(tmp_path / "repo")
    cache = tmp_path / "cache"
    _prime(cache, 0.5)

    assert kis.impacted_receipt(root, "/nonexistent/python-for-impacted-suite", _TOUCHED, cache_dir=cache) is None


def test_no_original_tests_returns_none(tmp_path: Path) -> None:
    _write(tmp_path / "pkg" / "mod.py", "VALUE = 1\n")
    _write(tmp_path / "tests" / "_witness" / "test_w.py", "def test_w():\n    pass\n")

    assert kis.impacted_receipt(tmp_path, sys.executable, _TOUCHED, cache_dir=tmp_path / "cache") is None


def test_suite_origin_depends_on_checked_files_not_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _small_repo(tmp_path / "repo")
    cache = tmp_path / "cache"
    expected = _originals(root)
    _write(root / "tests/test_original.py", "def test_later():\n    assert 3 == 4\n")
    calls = _spy_pytest_runs(monkeypatch)

    def receipt(inventory: dict[str, str] | None) -> str:
        text = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache, original_tests=inventory)
        assert text is not None
        return text

    mixed = receipt(expected)
    assert mixed.startswith("Full test suite (4 files; harness witnesses set aside): 1 passed, 3 failed, 0 errors.")
    assert "FAILED tests/test_original.py::test_later" in mixed
    assert "repository's own tests" not in mixed
    assert receipt(expected) == receipt(None) == receipt({}) == kis._as_cached_receipt(mixed)
    fully_pinned = receipt(_originals(root))
    assert fully_pinned.startswith("Full original suite (4 files")
    assert fully_pinned.endswith(kis._FOOTER)
    assert fully_pinned.splitlines()[1:-1] == mixed.splitlines()[1:-1]
    assert len(calls) == 1

    from kernel_original_tests import ORIGINAL_TESTS_CHANGED

    _write(root / "tests/test_bad.py", "def test_bad():\n    pass\n")
    assert receipt(expected).startswith(ORIGINAL_TESTS_CHANGED)
    assert len(calls) == 1


@pytest.mark.parametrize("selected", [False, True])
def test_suite_origin_counts_all_files_even_for_subsets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selected: bool
) -> None:
    root = _small_repo(tmp_path / "repo")
    cache = tmp_path / "cache"
    _prime(cache, None)
    expected = _originals(root)
    _write(root / "tests/user_test.py", "def test_extra():\n    pass\n")
    targets = frozenset({"tests/test_ok.py"}) if selected else frozenset()
    _install_graph(monkeypatch, targets)
    text = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache, original_tests=expected)

    assert text is not None
    assert text.startswith(f"Impacted suite ({len(targets)} of 4 test files import ")
    assert text.endswith("1 passed, 0 failed, 0 errors." if selected else "nothing to run.")


def test_suite_origin_never_rewrites_failure_detail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _small_repo(tmp_path / "repo")
    failure = f"FAILED tests/test_bad.py::test_bad - {kis._FOOTER}"
    output = f"{failure}\n1 failed in 0.01s\n"
    fake = subprocess.CompletedProcess(["pytest"], 1, output, "")
    monkeypatch.setattr(kis, "_run_pytest", lambda *args: fake)
    text = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=tmp_path / "cache")

    assert text is not None
    assert text.splitlines()[1] == failure
    assert text.count(kis._FOOTER) == 1


def test_suite_origin_survives_a_capped_legacy_cache_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _small_repo(tmp_path / "repo")
    cache = tmp_path / "cache"
    failures = [f"FAILED tests/test_bad.py::test_bad[{i}] - ".ljust(186, "x") for i in range(7)]
    output = "\n".join([*failures, "7 failed in 0.01s"])
    fake = subprocess.CompletedProcess(["pytest"], 1, output, "")
    monkeypatch.setattr(kis, "_run_pytest", lambda *args: fake)
    known = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache, original_tests=_originals(root))
    assert known is not None and kis._as_cached_receipt(known).endswith("...")

    current = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache)
    assert current is not None and len(current) <= 1500
    assert current.splitlines()[1:-1] == failures
    assert "repository's own tests" not in current
    assert current.endswith("Resolve these failures before relying on a green visible check.")


def test_neutral_receipt_is_relabelled_before_caching_display_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kernel_wire_delivery import carried_pending, reset_carry

    root = _small_repo(tmp_path / "repo")
    cache = tmp_path / "cache"
    failures = [f"FAILED tests/test_bad.py::test_bad[{i}] - ".ljust(200, "x") for i in range(7)]
    failures[-1] = failures[-1][:193]
    # Double-quiet pytest can list failures without a final count line or host footer.
    fake = subprocess.CompletedProcess([sys.executable, "-m", "pytest"], 1, "\n".join(failures), "")
    monkeypatch.setattr(kis, "_run_pytest", lambda *args: fake)
    fresh = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache)
    cached = kis.impacted_receipt(root, sys.executable, _TOUCHED, cache_dir=cache)
    assert fresh is not None and cached is not None
    assert cached.endswith("...") and len(cached) == 1500
    assert cached == kis._as_cached_receipt(fresh)

    reset_carry()
    try:
        assert kis.carry_receipt(fresh) == kis.carry_receipt(cached) == fresh
        assert carried_pending() == (("impacted_suite_receipt", fresh),)
    finally:
        reset_carry()


def test_fallback_receipt_is_neutral_only_at_display() -> None:
    from kernel_wire_delivery import carried_pending, reset_carry

    failure = f"ERROR tests/test_bad.py - {kis._FOOTER}"
    source = (
        "Original suite rerun (tests/, host witnesses set aside, no -x): 0 passed, 0 failed, 1 errors.\n"
        f"{failure}\n{kis._FOOTER}"
    )
    reset_carry()
    try:
        shown = kis.carry_receipt(source)
        assert shown.startswith("Test suite rerun (")
        assert shown.splitlines()[1] == failure
        assert shown.endswith("Resolve these failures before relying on a green visible check.")
        assert kis.carry_receipt(source) == shown
        assert carried_pending() == (("impacted_suite_receipt", shown),)
    finally:
        reset_carry()


def test_fallback_display_requires_the_exact_host_header() -> None:
    from kernel_wire_delivery import reset_carry

    diagnostic = f"Original suite rerun (example)\n{kis._FOOTER}"
    reset_carry()
    try:
        assert kis.carry_receipt(diagnostic) == diagnostic
    finally:
        reset_carry()


def test_tree_digest_frames_names_and_link_targets(tmp_path):
    """Two different trees must never read as one, or a stale suite result would count as current."""
    from kernel_impacted_suite import tree_digest

    one, two, plain = (tmp_path / name for name in ("one", "two", "plain"))
    for root in (one, two, plain):
        root.mkdir()
    (one / "a").symlink_to("x\ny")
    (one / "b").symlink_to("z")
    (two / "a").symlink_to("x")
    (two / "y\nb").symlink_to("z")
    assert tree_digest(one) != tree_digest(two)

    (plain / "a").write_text("one", encoding="utf-8")
    before = tree_digest(plain)
    assert before == tree_digest(plain)
    (plain / "__pycache__").mkdir()
    (plain / "__pycache__" / "a.pyc").write_bytes(b"cache")
    (plain / ".coverage").write_bytes(b"cache")
    assert before == tree_digest(plain)
    (plain / "a").write_text("two", encoding="utf-8")
    assert before != tree_digest(plain)
