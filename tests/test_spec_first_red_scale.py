"""STATEFRAME_SPEC_FIRST_RED scale: the spec-first addendum must cost the same bytes whatever the
repo size. Builds synthetic repos (5000 small modules, 10000 trivial tests) in tmp_path; the test
suite is written, never executed.
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

ENV = "STATEFRAME_SPEC_FIRST_RED"
MAX_SECONDS = 0.5
SMALL_FILES = 10
LARGE_FILES = 5000
TEST_FILES = 100
TESTS_PER_FILE = 100


def _write_repo(root: Path, module_count: int) -> Path:
    """Write module_count small .py files plus a tests/ tree of 10000 trivial test functions."""
    src = root / "src"
    src.mkdir(parents=True)
    for index in range(module_count):
        (src / f"mod_{index:05d}.py").write_text(f"VALUE_{index} = {index}\n", encoding="utf-8")
    tests = root / "tests"
    tests.mkdir()
    for file_index in range(TEST_FILES):
        body = "".join(
            f"def test_case_{file_index}_{case}():\n    assert True\n\n"
            for case in range(TESTS_PER_FILE)
        )
        (tests / f"test_batch_{file_index:03d}.py").write_text(body, encoding="utf-8")
    return root


def _listing(root: Path) -> str:
    names = sorted(str(path.relative_to(root)) for path in root.rglob("*.py"))
    return "Repository files:\n" + "\n".join(names)


def _messages(root: Path) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are the StateFrame engine."},
        {"role": "user", "content": _listing(root)},
    ]


def _content_bytes(messages: list[dict[str, str]]) -> int:
    return sum(len(message["content"].encode("utf-8")) for message in messages)


@pytest.fixture
def kernel(monkeypatch):
    module = pytest.importorskip("kernel_spec_first_red")
    monkeypatch.setenv(ENV, "on")
    return module


def _apply_added_bytes(kernel, root: Path) -> tuple[int, float]:
    messages = _messages(root)
    before = _content_bytes(messages)
    started = time.perf_counter()
    result = kernel.apply(messages)
    elapsed = time.perf_counter() - started
    return _content_bytes(result) - before, elapsed


def test_addendum_bytes_are_constant_and_independent_of_repo_size(kernel, tmp_path, monkeypatch):
    expected = len(kernel.ADDENDUM.encode("utf-8")) + 1
    small_root = _write_repo(tmp_path / "small", SMALL_FILES)
    small_added, _ = _apply_added_bytes(kernel, small_root)
    large_root = _write_repo(tmp_path / "large", LARGE_FILES)
    large_added, elapsed = _apply_added_bytes(kernel, large_root)
    assert small_added == expected
    assert large_added == expected
    assert small_added == large_added
    assert elapsed < MAX_SECONDS


def test_apply_runtime_stays_under_budget_on_large_repo(kernel, tmp_path):
    root = _write_repo(tmp_path / "large", LARGE_FILES)
    _, elapsed = _apply_added_bytes(kernel, root)
    assert elapsed < MAX_SECONDS, f"apply took {elapsed:.3f}s"
