"""Pinning the visible tests reads each test file once, not once for every test in it.

A project with thousands of tests in one file never got to its first request: the whole file was
parsed again for each of them.
"""
from __future__ import annotations

import ast
from types import SimpleNamespace

import kernel_required_tests as required
import pytest

TESTS = 120
SOURCE = "def test_reads():\n    assert open('data.txt').read() == 'one'\n" + "".join(
    f"\n\ndef test_extra_{number}():\n    assert {number} + 1 == {number + 1}\n" for number in range(TESTS - 1))


@pytest.fixture
def parses(monkeypatch):
    """The sources handed to ast.parse, as text."""
    seen: list[str] = []
    real = ast.parse

    def counted(source, *args, **kwargs):
        seen.append(source.decode() if isinstance(source, bytes) else source)
        return real(source, *args, **kwargs)

    monkeypatch.setattr(ast, "parse", counted)
    if reads := getattr(required, "_literal_reads", None):
        reads.cache_clear()
    return seen


def _project(root, source=SOURCE):
    (root / "app.py").write_text("value = 1\n")
    (root / "data.txt").write_text("one")
    (root / "other.txt").write_text("two")
    (root / "test_large.py").write_text(source)


def test_pinning_a_large_test_file_parses_it_a_fixed_number_of_times(tmp_path, parses):
    _project(tmp_path)
    runtime = SimpleNamespace(owner=SimpleNamespace(root=tmp_path), stateframe_done_is_submit_mode="on")
    required.pin_visible_cases(runtime, tmp_path, {
        "visible_acceptance_cases": ["test_large.py"], "msg": "",
        "public_tests": {"test_large.py": SOURCE}, "public_check_paths": ["test_large.py"]})

    gate = runtime._visible_cases
    assert len(gate.nodes) == TESTS and not gate.pin_error
    assert all("data.txt" in gate.case_inputs[node] for node in gate.nodes), gate.case_inputs[gate.nodes[0]]
    assert parses.count(SOURCE) <= 3, "the file must not be parsed once for every test"


def _inputs(root, count=1):
    return [required._case_literal_inputs(root, (f"test_large.py::test_{number}",), {}, {})
            for number in range(count)]


def test_a_changed_file_is_read_anew_even_with_the_same_size_and_time(tmp_path, parses):
    import os

    _project(tmp_path)
    path = tmp_path / "test_large.py"
    before = path.stat()
    assert _inputs(tmp_path, 5) == [{"data.txt"}] * 5
    changed = SOURCE.replace("'data.txt'", "'none.txt'")
    path.write_text(changed)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (path.stat().st_size, path.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert _inputs(tmp_path) == [set()]
    path.write_text(SOURCE.replace("'data.txt'", "'other.txt'"))
    assert _inputs(tmp_path) == [{"other.txt"}]
    path.write_text(SOURCE)
    assert _inputs(tmp_path) == [{"data.txt"}]
    assert parses.count(SOURCE) == parses.count(changed) == 1


def test_a_file_that_appears_later_becomes_an_input(tmp_path, parses):
    """Only the reading of the text is kept. What exists on disk is looked up every time."""
    _project(tmp_path)
    (tmp_path / "data.txt").unlink()
    assert _inputs(tmp_path) == [set()]
    (tmp_path / "data.txt").write_text("one")
    assert _inputs(tmp_path) == [{"data.txt"}]


@pytest.mark.parametrize("source", ["def broken(:\n", b"\xff\xfe not text", "x = '\0'\n"])
def test_a_file_that_does_not_parse_has_no_inputs(source):
    assert required._case_literal_inputs(".", ("test_large.py::test",), {"test_large.py": source}, {}) == set()
