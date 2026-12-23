"""One large file in the repository must not hide every other change from git status and diff."""
from __future__ import annotations

import json
import os
import re
import subprocess
import tracemalloc

import pytest

from acceptance._support import copy_repo, run_case
from stateframe.engine import kernel_git_view as git_view
from stateframe.engine.kernel_git_view import handle_git_call
from test_kernel_git_view import git, repo, runner, view_for  # noqa: F401 -- repo is a fixture

# Just over the view's 1 MiB per-file limit, the size of an ordinary lock file.
LARGE = "x" * 63 + "\n"
LARGE_LINES = 18_000


@pytest.mark.parametrize("arguments", [
    {"action": "status"},
    {"action": "diff"},
    {"action": "diff", "paths": ["public.txt"]},
    {"action": "status", "against": "HEAD"},
], ids=["status", "diff", "diff-one-path", "status-head"])
def test_unchanged_large_file_does_not_block_a_small_change(repo, tmp_path, arguments):  # noqa: F811
    (repo / "package-lock.json").write_text(LARGE * LARGE_LINES)
    git(repo, "add", "package-lock.json")
    git(repo, "commit", "-qm", "lock file")
    view = view_for(repo, tmp_path)
    (view.workspace / "public.txt").write_text("after\n")

    output, receipt = handle_git_call(view, runner, arguments)

    assert receipt["ok"], output
    assert "public.txt" in output
    # A note that names the skipped file is fine; listing it as a change is not.
    assert not re.search(r"^(?:[MAD] |\+\+\+ b/|--- a/)package-lock\.json", output, re.MULTILINE)


@pytest.mark.host_sandbox
def test_agent_git_status_in_a_repository_with_a_large_file(tmp_path):
    source = copy_repo(tmp_path)
    (source / "package-lock.json").write_text(LARGE * LARGE_LINES)
    for args in (("init", "-q"), ("config", "user.name", "Test"),
                 ("config", "user.email", "test@example.invalid"), ("add", "."),
                 ("commit", "-qm", "initial")):
        subprocess.run(("git", *args), cwd=source, check=True, capture_output=True)
    steps = [{"tool": "shell", "arguments": {"command": "echo 'EXTRA = 1' >> app.py"}},
             {"tool": "git", "arguments": {"action": "status"}},
             {"tool": "done", "arguments": {"summary": "Status read."}}]
    script = tmp_path / "large_git.script.json"
    script.write_text(json.dumps({"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"}}))

    # A red check keeps the observation tools on the normal menu.
    case = run_case(tmp_path, str(script), repo=source, default_test_cmd=False,
                    task="Add a constant to app.py and inspect the change with git.",
                    flags=("--test-cmd", 'python -c "import sys; sys.exit(1)"'))

    case.assert_offered("git")
    replies = [message["content"] for request in case.requests for message in request["messages"]
               if message.get("role") == "tool"]
    assert any("M app.py" in str(reply) for reply in replies), (
        f"git status did not report app.py; tool replies: {[str(r)[:300] for r in replies]}")


def call(view, action, **arguments):
    output, receipt = handle_git_call(view, runner, {"action": action, **arguments})
    assert receipt["ok"], output
    return output


def commit_large(repo, *names, data=LARGE * LARGE_LINES):  # noqa: F811
    for name in names:
        (repo / name).write_text(data)
    git(repo, "add", *names)
    git(repo, "commit", "-qm", "large files")


@pytest.mark.parametrize("against", ["baseline", "HEAD"])
def test_changed_large_files_are_named_and_other_diffs_stay_complete(repo, tmp_path, against):  # noqa: F811
    commit_large(repo, "same-size.lock", "grown.lock", "removed.lock", "shrunk.lock", "same.lock")
    view = view_for(repo, tmp_path)
    work = view.workspace
    size = len(LARGE) * LARGE_LINES
    # Only the last byte differs, so size alone cannot tell.
    (work / "same-size.lock").write_text((LARGE * LARGE_LINES)[:-1] + "y")
    (work / "grown.lock").write_text(LARGE * LARGE_LINES + "UNIQUE-TAIL\n")
    (work / "removed.lock").unlink()
    (work / "shrunk.lock").write_text("small\n")
    (work / "new.bin").write_bytes(b"\0" * (size + 1))
    (work / "public.txt").write_text("after\n")

    assert call(view, "status", against=against).splitlines() == [
        "M grown.lock", "A new.bin", "M public.txt", "D removed.lock", "M same-size.lock", "M shrunk.lock"]
    assert call(view, "diff", against=against) == (
        "--- a/public.txt\n+++ b/public.txt\n@@ -1 +1 @@\n-before\n+after\n"
        f"Large file changed, diff not shown: M grown.lock ({size} -> {size + 12} bytes)\n"
        f"Large file changed, diff not shown: A new.bin ({size + 1} bytes)\n"
        f"Large file changed, diff not shown: D removed.lock ({size} bytes)\n"
        f"Large file changed, diff not shown: M same-size.lock ({size} -> {size} bytes)\n"
        f"Large file changed, diff not shown: M shrunk.lock ({size} -> 6 bytes)\n")
    assert call(view, "diff", against=against, paths=["same.lock"]) == ""


def test_large_file_matches_a_sha256_object_id(tmp_path):
    git(tmp_path, "init", "-q", "--object-format=sha256")
    data = LARGE * LARGE_LINES
    (tmp_path / "a.lock").write_text(data)
    pinned = git_view._LargeFile(len(data), oid=git(tmp_path, "hash-object", "a.lock"))
    assert git_view._large_equal(pinned, git_view._files(tmp_path)["a.lock"]) is True
    (tmp_path / "a.lock").write_text(data[:-1] + "y")
    assert git_view._large_equal(pinned, git_view._files(tmp_path)["a.lock"]) is False


@pytest.mark.parametrize("against", ["baseline", "HEAD"])
def test_withheld_large_files_are_neither_read_nor_named(repo, tmp_path, monkeypatch, against):  # noqa: F811
    commit_large(repo, "server.pem", "hidden.dat", "seen.dat")
    view = view_for(repo, tmp_path)
    view.secret_filter = lambda path: path == "hidden.dat"
    outside = tmp_path / "outside.dat"
    outside.write_text("OUTSIDE" + LARGE * LARGE_LINES)
    for name in ("server.pem", "hidden.dat", "seen.dat"):
        (view.workspace / name).write_text((LARGE * LARGE_LINES)[:-1] + "y")
    (view.workspace / "link.dat").symlink_to(outside)
    read = []
    original = git_view._LargeFile.blocks
    monkeypatch.setattr(git_view._LargeFile, "blocks",
                        lambda self: read.append(self.path.name) or original(self))

    status, diff = call(view, "status", against=against), call(view, "diff", against=against)

    assert status == "M seen.dat\n"
    assert diff.startswith("Large file changed, diff not shown: M seen.dat (") and diff.count("\n") == 1
    assert set(read) == {"seen.dat"}
    refused, receipt = handle_git_call(view, runner, {"action": "diff", "paths": ["hidden.dat"]})
    assert not receipt["ok"] and "excluded" in refused


def test_a_file_swapped_for_a_link_or_pipe_after_listing_is_not_read(tmp_path):
    outside = tmp_path / "outside"
    outside.write_text(LARGE * LARGE_LINES)
    for kind in ("link", "parent-link", "pipe", "other-file"):
        base, work = tmp_path / kind / "base", tmp_path / kind / "work"
        for root in (base, work):
            (root / "d").mkdir(parents=True)
            (root / "d/outside").write_text(LARGE * LARGE_LINES)
        before, after = git_view._files(base), git_view._files(work)
        if kind == "parent-link":
            (work / "d").rename(work / "moved")
            (work / "d").symlink_to(tmp_path)
        else:
            (work / "d/outside").rename(work / "moved")
            if kind == "link":
                (work / "d/outside").symlink_to(outside)
            elif kind == "pipe":
                os.mkfifo(work / "d/outside")
            else:
                (work / "d/outside").write_text(LARGE * LARGE_LINES)
        changed, note = git_view._changes(before, after, lambda _: False)
        assert changed == {}, kind
        assert note.startswith("Large file not compared, may have changed: d/outside ("), kind


@pytest.mark.parametrize("against", ["baseline", "HEAD"])
def test_no_configured_program_runs_for_large_files(repo, tmp_path, against):  # noqa: F811
    marker = tmp_path / "ran"
    program = tmp_path / "program"
    program.write_text(f"#!/bin/sh\ntouch {marker}\ncat\n")
    program.chmod(0o755)
    commit_large(repo, ".gitattributes", data="*.lock filter=evil diff=evil\n")
    commit_large(repo, "a.lock")
    view = view_for(repo, tmp_path)
    (view.workspace / "a.lock").write_text(LARGE * LARGE_LINES + "more\n")
    for key in ("filter.evil.clean", "filter.evil.smudge", "filter.evil.process", "diff.evil.textconv",
                "diff.evil.command", "diff.external", "core.fsmonitor", "core.pager"):
        git(repo, "config", key, str(program))
    commands = []

    def recorded(argv, env, roots):
        commands.append(argv)
        return runner(argv, env, roots)

    for action in ("status", "diff"):
        output, receipt = handle_git_call(view, recorded, {"action": action, "against": against})
        assert receipt["ok"] and "a.lock" in output
    assert not marker.exists()
    oid = git(repo, "rev-parse", "HEAD:a.lock")
    assert not any(oid in argv for argv in commands), "a large pinned blob was fetched"


def test_submodule_note_is_kept_with_large_files(repo, tmp_path):  # noqa: F811
    commit_large(repo, "a.lock")
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{git(repo, 'rev-parse', 'HEAD')},vendored")
    git(repo, "commit", "-qm", "submodule")
    view = view_for(repo, tmp_path)
    assert call(view, "status", against="HEAD") == "Submodules not traversed: vendored\n"


def test_large_file_work_memory_and_output_are_bounded(tmp_path, monkeypatch):
    # A small budget keeps the files small: a tool that reads this folder must not meet gigabytes.
    budget = 4 << 20
    assert git_view._MAX_LARGE_COMPARE == 256 << 20
    monkeypatch.setattr(git_view, "_MAX_LARGE_COMPARE", budget)
    limit = git_view._MAX_FILE
    base, work = tmp_path / "base", tmp_path / "work"
    for root in (base, work):
        root.mkdir()
        sizes = {f"{index:03}.bin": budget + 1 for index in range(70)}
        sizes |= {f"n{index:03}.bin": limit + (index + 1 if root is work else 200) for index in range(100)}
        sizes["z.bin"] = 3 << 20
        for name, size in sizes.items():
            with (root / name).open("wb") as stream:  # sparse
                stream.truncate(size)
        (root / "a.txt").write_text(root.name + "\n")
    read = 0
    original = git_view._LargeFile.blocks

    def counted(self):
        nonlocal read
        for block in original(self):
            read += len(block)
            yield block

    monkeypatch.setattr(git_view._LargeFile, "blocks", counted)
    tracemalloc.start()
    try:
        output = git_view.engine_diff(base, work)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert output.startswith("--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-base\n+work\n")
    assert "z.bin" not in output  # a file that still fits is compared after larger ones were passed over
    assert output.count("diff not shown") == output.count("not compared") == 50
    assert "... and 50 more large files\n" in output and "... and 20 more large files\n" in output
    assert len(output) < 16_384
    assert read == 2 * (3 << 20) <= 2 * budget
    assert peak < 16 << 20


def test_file_of_exactly_the_limit_still_shows_its_diff(tmp_path):
    base, work = tmp_path / "base", tmp_path / "work"
    base.mkdir()
    work.mkdir()
    line = "x" * 63 + "\n"
    (base / "a.txt").write_text(line * (git_view._MAX_FILE // 64))
    (work / "a.txt").write_text(line * (git_view._MAX_FILE // 64 - 1) + "y" * 63 + "\n")
    output = git_view.engine_diff(base, work)
    assert "+" + "y" * 63 in output and "Large file" not in output
