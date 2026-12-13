"""A PATH entry that disappears between scanning and binding must not stop the run.

Package managers replace executables through short-lived names (for example
/usr/bin/perf.dpkg-new). The host scans PATH into shell_read_roots, and the
engine walks those roots again when it binds the shell. A temporary name that
vanished in between crashed the engine with FileNotFoundError before its first
send. A vanished entry grants no authority, so it is skipped, never widened.
"""
from __future__ import annotations

import os
from pathlib import Path

from kernel_exec_capability import shell_capability

from stateframe import shell_host


def _dirs(tmp_path: Path) -> dict[str, Path]:
    names = {name: tmp_path / name for name in ("workspace", "env", "home")}
    for path in names.values():
        path.mkdir()
    return names


def test_shell_capability_skips_a_read_root_that_vanished_after_the_host_scan(tmp_path):
    dirs = _dirs(tmp_path)
    vanished = tmp_path / "bin" / "tool.dpkg-new"
    present = tmp_path / "bin" / "tool"
    present.parent.mkdir()
    present.write_text("#!/bin/sh\n", encoding="utf-8")
    present.chmod(0o755)

    cap = shell_capability(workspace=dirs["workspace"], run_env_dir=dirs["env"],
                           scratch_home=dirs["home"], network="none", writable=True,
                           extra_read_roots=(present, vanished))

    reads = set(map(Path, cap.read_roots))
    assert present in reads
    assert vanished not in reads


def test_shell_capability_still_admits_the_symlink_chain_of_surviving_roots(tmp_path):
    dirs = _dirs(tmp_path)
    target = tmp_path / "real" / "tool"
    target.parent.mkdir()
    target.write_text("#!/bin/sh\n", encoding="utf-8")
    link = tmp_path / "link-tool"
    link.symlink_to(target)

    cap = shell_capability(workspace=dirs["workspace"], run_env_dir=dirs["env"],
                           scratch_home=dirs["home"], network="none", writable=True,
                           extra_read_roots=(link, tmp_path / "gone"))

    reads = set(map(Path, cap.read_roots))
    assert {link, target} <= reads
    assert tmp_path / "gone" not in reads


def test_host_path_scan_skips_an_executable_removed_during_iteration(tmp_path, monkeypatch):
    directory = tmp_path / "bin"
    directory.mkdir()
    for name in ("kept", "temp.dpkg-new"):
        executable = directory / name
        executable.write_text("#!/bin/sh\n", encoding="utf-8")
        executable.chmod(0o755)

    def racing_read_roots(path):
        if path.name == "temp.dpkg-new":
            path.unlink()
        return real(path)

    import stateframe.engine.kernel_exec_capability as packaged

    real = packaged.executable_read_roots
    monkeypatch.setattr(packaged, "executable_read_roots", racing_read_roots)
    monkeypatch.setattr(os, "get_exec_path", lambda *_args: [str(directory)])
    # A noexec temp mount (for example /dev/shm) would hide X_OK; the scan's
    # executable filter is not what this test is about.
    access = os.access
    monkeypatch.setattr(os, "access", lambda path, mode, **kw: (
        True if Path(path).parent == directory else access(path, mode, **kw)))

    directories, roots = shell_host._live_path_authority()

    assert directories == [str(directory.resolve())]
    assert str(directory.resolve() / "kept") in roots
    assert not any(root.endswith("temp.dpkg-new") for root in roots)


def test_live_path_scan_excludes_protected_links_without_losing_neighbors(tmp_path, monkeypatch):
    import stateframe.engine.kernel_exec_capability as packaged

    directory = tmp_path.resolve() / "bin"
    directory.mkdir()
    kept = directory / "kept"
    kept.write_text("#!/bin/sh\n", encoding="utf-8")
    kept.chmod(0o755)
    denied = directory / "protected"
    denied.symlink_to(tmp_path / "private")
    late = directory / "late"
    late.symlink_to(kept)
    is_file = Path.is_file
    read_roots = packaged.executable_read_roots
    access = os.access

    def probe(path):
        if path == denied:
            raise PermissionError(path)
        return is_file(path)

    def resolve(path):
        if path == late:
            raise PermissionError(path)
        return read_roots(path)

    monkeypatch.setattr(os, "get_exec_path", lambda *_args: [str(directory)])
    monkeypatch.setattr(Path, "is_file", probe)
    monkeypatch.setattr(packaged, "executable_read_roots", resolve)
    monkeypatch.setattr(os, "access", lambda path, mode, **kw: (
        True if Path(path).parent == directory else access(path, mode, **kw)))

    directories, roots = shell_host._live_path_authority()

    assert directories == [str(directory)]
    assert set(roots) == set(map(str, read_roots(kept)))
