"""Concurrent context edits cannot produce a verified incomplete application."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from stateframe import runner, workcopy
from tests.test_incomplete_apply import invoke  # noqa: F401 - pytest fixture


def _prepared_changes(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_bytes(b"before\n")
    (repo / "context.py").write_bytes(b"original context\n")
    work = workcopy.create(repo, tmp_path / "candidate")
    (work.copy / "a.py").write_bytes(b"after\n")
    (work.copy / "new.py").write_bytes(b"new\n")
    checked = {}
    runner.candidate_digest(work.copy, file_digests=checked)
    return work, checked


def test_unrelated_edit_during_staged_buffer_verification_refuses_before_replacing(
    tmp_path, monkeypatch
):
    work, checked = _prepared_changes(tmp_path)
    verify_bytes = workcopy._verify_staged_bytes
    context = work.original / "context.py"

    def verify_then_edit(parent, name, expected, data):
        result = verify_bytes(parent, name, expected, data)
        if data == b"new\n":
            context.write_bytes(b"user changed context\n")
        return result

    monkeypatch.setattr(workcopy, "_verify_staged_bytes", verify_then_edit)
    with pytest.raises(
        workcopy.WorkCopyError,
        match="original context changed since the start: context.py",
    ):
        runner._apply_checked_context(work, workcopy.changed_files(work), checked)

    assert (work.original / "a.py").read_bytes() == b"before\n"
    assert not (work.original / "new.py").exists()
    assert context.read_bytes() == b"user changed context\n"
    assert not list(work.original.glob(".stateframe-*.tmp"))


@pytest.mark.parametrize("drift", ["changed", "added", "removed"])
def test_post_apply_context_drift_reports_and_keeps_completed_writes(
    tmp_path, monkeypatch, drift
):
    work, checked = _prepared_changes(tmp_path)
    replace = os.replace
    context = work.original / "context.py"
    added = work.original / "user_added.py"

    def replace_then_drift(src, dst, *args, **kwargs):
        replace(src, dst, *args, **kwargs)
        if Path(dst).name != "new.py":
            return
        if drift == "changed":
            context.write_bytes(b"user changed context\n")
        elif drift == "added":
            added.write_bytes(b"user's new file\n")
        else:
            context.rename(tmp_path / "user-moved-context.py")

    monkeypatch.setattr(workcopy.os, "replace", replace_then_drift)
    with pytest.raises(
        workcopy.WorkCopyError,
        match=r"post-apply context verification failed: .*already applied: \['a.py', 'new.py'\]",
    ):
        runner._apply_checked_context(work, workcopy.changed_files(work), checked)

    assert (work.original / "a.py").read_bytes() == b"after\n"
    assert (work.original / "new.py").read_bytes() == b"new\n"
    if drift == "changed":
        assert context.read_bytes() == b"user changed context\n"
    elif drift == "added":
        assert added.read_bytes() == b"user's new file\n"
    else:
        assert not context.exists()
        assert (
            tmp_path / "user-moved-context.py"
        ).read_bytes() == b"original context\n"
    assert not list(work.original.glob(".stateframe-*.tmp"))


@pytest.mark.parametrize("json_output", [True, False])
def test_cli_reports_partial_application_without_receipt_on_post_apply_drift(
    request, monkeypatch, json_output
):
    run, repo, run_dir = request.getfixturevalue("invoke")
    replace = os.replace
    repo_id = workcopy._identity(repo.stat())

    def replace_then_edit(src, dst, *args, **kwargs):
        replace(src, dst, *args, **kwargs)
        target_fd = kwargs.get("dst_dir_fd")
        if (
            Path(dst).name == "value.py"
            and target_fd is not None
            and workcopy._identity(os.fstat(target_fd)) == repo_id
        ):
            (repo / "helper.py").write_bytes(b"CONTEXT = 'user edited'\n")

    monkeypatch.setattr(workcopy.os, "replace", replace_then_edit)
    status, summary, output = run("DEADLINE_EXCEEDED", json_output=json_output)

    assert status == 2
    assert summary["runtime_outcome"] == "budget_stop"
    assert summary["succeeded"] is False
    assert "post-apply context verification failed" in summary["apply_error"]
    assert "already applied: ['value.py']" in summary["apply_error"]
    assert not summary.get("applied_incomplete")
    assert (run_dir / "apply-pending.json").is_file()
    assert not (run_dir / "apply-receipt.json").exists()
    if not json_output:
        assert "partial diff (application unconfirmed)" in output.out
        assert "partial diff (not promoted)" not in output.out
    assert b"'selected'" in (repo / "value.py").read_bytes()
    assert (repo / "helper.py").read_bytes() == b"CONTEXT = 'user edited'\n"


def test_post_apply_detects_a_file_modified_after_its_bytes_were_read(
    tmp_path, monkeypatch
):
    work, checked = _prepared_changes(tmp_path)
    replace = os.replace
    open_file = os.open
    wrote_new = False
    drifted = False

    def replace_and_arm(src, dst, *args, **kwargs):
        nonlocal wrote_new
        replace(src, dst, *args, **kwargs)
        if Path(dst).name == "new.py":
            wrote_new = True

    def open_and_edit_context(path, flags, *args, **kwargs):
        nonlocal drifted
        descriptor = open_file(path, flags, *args, **kwargs)
        if wrote_new and not drifted and Path(path).name == "new.py":
            drifted = True
            (work.original / "context.py").write_bytes(b"changed after hashing\n")
        return descriptor

    monkeypatch.setattr(workcopy.os, "replace", replace_and_arm)
    monkeypatch.setattr(workcopy.os, "open", open_and_edit_context)
    with pytest.raises(
        workcopy.WorkCopyError,
        match="post-apply context verification failed: .*context.py",
    ):
        runner._apply_checked_context(work, workcopy.changed_files(work), checked)

    assert wrote_new and drifted
    assert (work.original / "context.py").read_bytes() == b"changed after hashing\n"
    assert (work.original / "a.py").read_bytes() == b"after\n"
    assert (work.original / "new.py").read_bytes() == b"new\n"


@pytest.mark.parametrize("action", ["replace", "delete"])
@pytest.mark.parametrize("when", ["before", "staging", "after-first"])
def test_checked_apply_respects_read_only_destinations(tmp_path, monkeypatch, action, when):
    work, checked = _prepared_changes(tmp_path)
    locked = work.original / "context.py"
    if action == "replace":
        (work.copy / locked.name).write_bytes(b"candidate\n")
    else:
        (work.copy / locked.name).rename(tmp_path / "retained-context.py")
    checked.clear()
    runner.candidate_digest(work.copy, file_digests=checked)
    if when == "before":
        locked.chmod(0o444)
    elif when == "staging":
        verify = workcopy._verify_staged_bytes

        def lock_during_verification(*args):
            stamp = verify(*args)
            locked.chmod(0o444)
            return stamp

        monkeypatch.setattr(workcopy, "_verify_staged_bytes", lock_during_verification)
    else:
        replace = os.replace

        def lock_after_first(src, dst, *args, **kwargs):
            replace(src, dst, *args, **kwargs)
            if dst == "a.py":
                locked.chmod(0o444)

        monkeypatch.setattr(workcopy.os, "replace", lock_after_first)

    reason = "destination mode changed" if when == "after-first" and action == "replace" else "read-only"
    with pytest.raises(workcopy.WorkCopyError, match=reason) as exc:
        runner._apply_checked_context(work, workcopy.changed_files(work), checked)
    assert locked.read_bytes() == b"original context\n"
    assert not list(work.original.glob(".stateframe-*.tmp"))
    if when == "after-first":
        earlier = ["a.py"] if action == "replace" else ["a.py", "new.py"]
        assert f"already applied: {earlier}" in str(exc.value)
        assert (work.original / "a.py").read_bytes() == b"after\n"
    else:
        assert (work.original / "a.py").read_bytes() == b"before\n"
        assert not (work.original / "new.py").exists()


@pytest.mark.parametrize("mode", [0o600, 0o644, 0o755])
def test_checked_apply_preserves_writable_modes_and_read_only_context(tmp_path, mode):
    work, checked = _prepared_changes(tmp_path)
    target = work.original / "a.py"
    target.chmod(mode)
    context = work.original / "context.py"
    context.chmod(0o444)

    applied = runner._apply_checked_context(work, workcopy.changed_files(work), checked)
    assert applied == ["a.py", "new.py"]
    assert target.read_bytes() == b"after\n"
    assert target.stat().st_mode & 0o777 == mode
    assert context.read_bytes() == b"original context\n"
    assert context.stat().st_mode & 0o777 == 0o444


def test_checked_apply_rejects_same_bytes_in_a_new_inode(tmp_path, monkeypatch):
    work, checked = _prepared_changes(tmp_path)
    target = work.original / "a.py"
    verify = workcopy._verify_staged_bytes

    def exchange_target(*args):
        stamp = verify(*args)
        if not (tmp_path / "earlier").exists():
            target.rename(tmp_path / "earlier")
            target.write_bytes(b"before\n")
        return stamp

    monkeypatch.setattr(workcopy, "_verify_staged_bytes", exchange_target)
    with pytest.raises(workcopy.WorkCopyError, match="destination changed"):
        runner._apply_checked_context(work, workcopy.changed_files(work), checked)
    assert target.read_bytes() == b"before\n"
    assert not (work.original / "new.py").exists()


@pytest.mark.parametrize(
    ("drift", "reason"),
    [
        ("mode", "destination changed"),
        ("owner", "belongs to another user"),
        ("access", "read-only"),
        ("directory", "directory is not writable"),
    ],
)
def test_checked_apply_rechecks_write_authority(tmp_path, monkeypatch, drift, reason):
    work, checked = _prepared_changes(tmp_path)
    target = work.original / "a.py"
    target.chmod(0o600)
    verify = workcopy._verify_staged_bytes
    inspect = workcopy._stat_destination
    access = os.access

    def changed_owner(parent, name):
        info = inspect(parent, name)
        if name == target.name:
            fields = list(info)
            fields[4] = os.geteuid() + 1
            return os.stat_result(fields)
        return info

    def deny(path, *args, **kwargs):
        if path == ("." if drift == "directory" else target.name):
            return False
        return access(path, *args, **kwargs)

    def change_permissions(*args):
        stamp = verify(*args)
        if drift == "mode":
            target.chmod(0o640)
        elif drift == "owner":
            monkeypatch.setattr(workcopy, "_stat_destination", changed_owner)
        else:
            monkeypatch.setattr(workcopy.os, "access", deny)
        return stamp

    monkeypatch.setattr(workcopy, "_verify_staged_bytes", change_permissions)
    with pytest.raises(workcopy.WorkCopyError, match=reason):
        runner._apply_checked_context(work, workcopy.changed_files(work), checked)
    assert target.read_bytes() == b"before\n"
    assert not (work.original / "new.py").exists()
    assert not list(work.original.glob(".stateframe-*.tmp"))


def test_cli_checked_apply_refuses_a_newly_locked_target(request, monkeypatch):
    run, repo, run_dir = request.getfixturevalue("invoke")
    begin = runner._begin_incomplete_apply
    target = repo / "value.py"
    original = target.read_bytes()

    def lock_target(*args):
        target.chmod(0o444)
        return begin(*args)

    monkeypatch.setattr(runner, "_begin_incomplete_apply", lock_target)
    status, summary, _ = run("DEADLINE_EXCEEDED")
    assert status == summary["exit_code"] == 2
    assert summary["runtime_outcome"] == "budget_stop"
    assert summary["succeeded"] is False
    assert "read-only" in summary["apply_error"]
    assert not summary.get("applied_incomplete")
    assert not summary.get("applied_in_place")
    assert not (run_dir / "apply-receipt.json").exists()
    assert (run_dir / "apply-pending.json").is_file()
    assert target.read_bytes() == original
