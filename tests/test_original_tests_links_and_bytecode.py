"""An original test stays the judge: no second name for it, no stale compiled copy of an edit."""
import hashlib
import os

from kernel_original_tests import changed_original_tests, overlay_original_tests

_SOURCE = b"def test_value():\n    assert value() == 1\n"


def _original(root):
    (root / "tests").mkdir(parents=True)
    (root / "tests/test_a.py").write_bytes(_SOURCE)
    return {"tests/test_a.py": hashlib.sha256(_SOURCE).hexdigest()}


def test_original_test_with_a_second_hard_link_counts_as_changed(tmp_path):
    hashes = _original(tmp_path)
    assert changed_original_tests(tmp_path, hashes) == []
    # Same bytes today, but a write through the other name would change the judge later.
    os.link(tmp_path / "tests/test_a.py", tmp_path / "alias.py")
    assert changed_original_tests(tmp_path, hashes) == ["tests/test_a.py"]


def test_restoring_an_original_test_drops_its_compiled_edit(tmp_path):
    root, parent = tmp_path / "root", tmp_path / "parent"
    hashes = _original(parent)
    _original(root)
    (root / "tests/test_a.py").write_bytes(b"def test_value():\n    pass\n")
    cache = root / "tests/__pycache__"
    cache.mkdir()
    stale = cache / "test_a.cpython-312-pytest-8.0.0.pyc"
    other = cache / "test_b.cpython-312.pyc"
    stale.write_bytes(b"compiled from the edit")
    other.write_bytes(b"another module")

    assert overlay_original_tests(root, hashes, parent=parent) == ("tests/test_a.py",)
    assert (root / "tests/test_a.py").read_bytes() == _SOURCE
    assert not stale.exists() and other.exists()
