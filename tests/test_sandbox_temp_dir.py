"""sandbox_visible_temp_dir honours a disk TMPDIR but never lands under /dev (bwrap shadows it)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from tools.sandbox_temp import sandbox_visible_temp_dir, shadowed_by_bwrap_dev

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux sandbox rule")


def _parent(monkeypatch, tmpdir_value):
    if tmpdir_value is None:
        monkeypatch.delenv("TMPDIR", raising=False)
    else:
        monkeypatch.setenv("TMPDIR", tmpdir_value)
    with sandbox_visible_temp_dir() as directory:
        return Path(directory).resolve().parent


def test_tmpdir_on_disk_is_used(monkeypatch, tmp_path_factory):
    disk = Path(tmp_path_factory.mktemp("scratch-root", numbered=True)).resolve()
    if shadowed_by_bwrap_dev(disk):
        pytest.skip("pytest basetemp itself is under /dev/shm")
    assert _parent(monkeypatch, str(disk)) == disk


def test_tmpdir_under_dev_shm_falls_back_to_tmp(monkeypatch):
    shm = Path("/dev/shm")
    if not shm.is_dir():
        pytest.skip("no /dev/shm")
    assert _parent(monkeypatch, str(shm)) == Path("/tmp").resolve()


def test_unset_tmpdir_uses_tmp(monkeypatch):
    assert _parent(monkeypatch, None) == Path("/tmp").resolve()


def test_empty_tmpdir_uses_tmp(monkeypatch):
    assert _parent(monkeypatch, "") == Path("/tmp").resolve()


def test_missing_or_relative_tmpdir_uses_tmp(monkeypatch, tmp_path):
    assert _parent(monkeypatch, str(tmp_path / "absent")) == Path("/tmp").resolve()
    assert _parent(monkeypatch, "relative/dir") == Path("/tmp").resolve()


def test_symlink_into_dev_shm_falls_back_to_tmp(monkeypatch, tmp_path):
    if not Path("/dev/shm").is_dir():
        pytest.skip("no /dev/shm")
    link = tmp_path / "shm-link"
    link.symlink_to("/dev/shm")
    assert _parent(monkeypatch, str(link)) == Path("/tmp").resolve()
