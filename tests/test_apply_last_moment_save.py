"""A save the user makes between the apply's last two reads of a file is not overwritten."""
from __future__ import annotations

import hashlib

import pytest

from stateframe import workcopy


def test_a_save_just_before_the_rename_is_kept(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_bytes(b"before\n")
    baseline = {"app.py": hashlib.sha256(b"before\n").hexdigest()}
    verify = workcopy._verify_staged_identity

    def user_saves_then_verify(*args):
        # Runs after the first read of the destination and before the last one.
        (tmp_path / "app.py").write_bytes(b"the user's save\n")
        verify(*args)

    monkeypatch.setattr(workcopy, "_verify_staged_identity", user_saves_then_verify)
    with pytest.raises(workcopy.WorkCopyError, match="changed in the original since the start"):
        workcopy.guarded_apply(tmp_path, {"app.py": b"candidate\n"}, baseline, what="test apply")
    assert (tmp_path / "app.py").read_bytes() == b"the user's save\n"
    assert [path.name for path in tmp_path.iterdir()] == ["app.py"]
