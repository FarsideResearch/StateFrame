"""A write that lands between the scans of one shell call meets exactly the multi-read outcome.

The single-read path skips the final rescan and the live re-read of already stored bytes. The
sandbox rules out any writer in those windows, but the outcome must not depend on that: a
write injected after the pre-command scan, after the post-command scan, or just before the
final capture must give the same replies, failures, effect records, tape, store, workspace and
kept manifest as ``ShellTool._single_read_reconcile = False`` (the original multi-read path).

Each case fires one deterministic mutation at one point inside the target call, then runs one
more call so that any late change that is carried forward is attributed the same way.
Two timing modes: "fresh" keeps the real racy window (fixture files were written moments ago,
so nothing is vouched for by metadata and every check re-reads), "aged" sets the window to zero
so unchanged metadata vouches for a file and the metadata checks themselves are exercised.
"""
from __future__ import annotations

import os
import pickle
import time
from pathlib import Path

import pytest

from test_shell_single_read_reconcile import Boundary, _cas_tree, _tree

import kernel_effects
import kernel_shell_tool
from kernel_shell_tool import ShellExecutionFailed, ShellTool
from kernel_tool_settings import ToolSettings
from kernel_tool_tape import configure_replay, tape_for_run

PROTECTED = "tests/test_app.py"


def _build(base: Path, *, single: bool, action):
    root = base / "workspace"
    root.mkdir(parents=True)
    initial = {"app.py": b"VALUE = 1\n", "pkg/__init__.py": b"", "pkg/sub/__init__.py": b"",
               "notes.txt": b"keep\n", PROTECTED: b"def test_app():\n    assert True\n"}
    for relative, data in initial.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    run = base / "run"
    run.mkdir()
    row = {"files": {"app.py": "VALUE = 1\n", "big.bin": ""}, "scoped_edits": True,
           "allowed_product_paths": ["app.py", "big.bin"], "new_file_roots": []}
    tool = ShellTool(run, ToolSettings(run_env=False), {}, Boundary({"target": action}))
    tool.bind(root, row, {PROTECTED})
    tool._single_read_reconcile = single
    configure_replay(run, active=False)
    return tool, root, run


def _write(relative, data):
    return lambda root: (root / relative).write_bytes(data)


def _symlink_swap(root):
    (root / "notes.txt").unlink()
    (root / "notes.txt").symlink_to("app.py")


def _file_to_dir(root):
    (root / "notes.txt").unlink()
    (root / "notes.txt").mkdir()


MUTATIONS = {
    "modify_in_scope": _write("app.py", b"VALUE = 12345\n"),
    "same_size_in_scope": _write("app.py", b"VALUE = 9\n"),
    "same_size_out_of_scope": _write("notes.txt", b"lost\n"),
    "to_stored_object": _write("notes.txt", b"VALUE = 1\n"),
    "protected_same_size": _write(PROTECTED, b"def test_app():\n    assert Fals\n"),
    "delete_in_scope": lambda root: (root / "app.py").unlink(),
    "delete_out_of_scope": lambda root: (root / "notes.txt").unlink(),
    "chmod_file": lambda root: (root / "notes.txt").chmod(0o600),
    "chmod_dir": lambda root: (root / "pkg/sub").chmod(0o700),
    "symlink_swap": _symlink_swap,
    "hardlink_alias": lambda root: os.link(root / "notes.txt", root / "pkg/alias.txt"),
    "file_to_dir": _file_to_dir,
    "rename": lambda root: (root / "notes.txt").rename(root / "notes2.txt"),
    "create_in_scope": _write("big.bin", b"late\n"),
    "create_with_stored_digest": _write("pkg/copy.py", b""),
}

SHAPES = {
    "noop": lambda cwd: None,
    "own_edit": _write("app.py", b"VALUE = 5\n"),
    "deny_create": _write("extra.py", b"x = 1\n"),
    "protected_edit": _write(PROTECTED, b"def test_app():\n    assert 1\n"),
}

# (event, ordinal, fire before the event instead of after it, invalidate the cache first)
POINTS = {
    "after_pre_scan": ("scan", 1, False, True),
    "after_post_scan": ("scan", 1, False, False),
    "after_post_scan_with_pre_scan": ("scan", 2, False, True),
    "before_final_capture": ("capture", 1, True, False),
    "before_final_capture_with_pre_scan": ("capture", 2, True, True),
}


class Injector:
    """Fires one mutation at an exact scan or capture boundary of the armed call."""

    def __init__(self, monkeypatch, root: Path, mutation, point, *, settle: float):
        self.root, self.mutation, self.settle = root, mutation, settle
        self.event, self.ordinal, self.before, _ = point
        self.counts = {"scan": 0, "capture": 0}
        self.armed = self.fired = False
        real_scan, real_capture = kernel_shell_tool.scan, kernel_effects.ContentStore.capture
        injector = self

        def scan(*args, **kwargs):
            injector._tick("scan", before=True)
            result = real_scan(*args, **kwargs)
            injector._tick("scan", before=False)
            return result

        def capture(store, *args, **kwargs):
            injector._tick("capture", before=True)
            return real_capture(store, *args, **kwargs)

        monkeypatch.setattr(kernel_shell_tool, "scan", scan)
        monkeypatch.setattr(kernel_effects.ContentStore, "capture", capture)

    def _tick(self, event: str, *, before: bool) -> None:
        if not self.armed or event != self.event:
            return
        if before:
            self.counts[event] += 1
        if before == self.before and self.counts[event] == self.ordinal and not self.fired:
            self.fired = True
            if self.settle:
                # Lets a coarse clock tick, so the write must move the file's change time.
                time.sleep(self.settle)
            self.mutation(self.root)


def _outcome(base: Path, monkeypatch, *, single: bool, mutation, point, shape, aged: bool):
    tool, root, run = _build(base, single=single, action=SHAPES[shape])
    injector = Injector(monkeypatch, root, MUTATIONS[mutation], POINTS[point],
                        settle=0.02 if aged else 0.0)
    outcomes, applied = [], []
    for index, command in enumerate(("echo warm", "target", "echo after")):
        if command == "target":
            if POINTS[point][3]:
                tool.invalidate_manifest_cache()
            injector.armed = True
        try:
            reply = tool.execute({"command": command}, f"call-{index}")
        except (Exception, ShellExecutionFailed) as error:
            outcomes.append(("failed", type(error).__name__, str(error).replace(str(base), "<b>")))
            break
        finally:
            injector.armed = False
        outcomes.append(("reply", reply.observation, reply.fatal, reply.exit_code))
        applied.append(reply.applied)
    for path in root.rglob("*"):
        if not path.is_symlink() and path.stat().st_mode & 0o500 != 0o500 and path.is_dir():
            path.chmod(0o755)
    kept = tool._post_manifest
    result = {
        "fired": injector.fired,
        "outcomes": outcomes,
        "applied": applied,
        "tape": tape_for_run().path.read_bytes(),
        "cas": _cas_tree(run),
        "workspace": _tree(root),
        "kept": None if kept is None else list(kept.items()),
        "pickle": pickle.dumps((kept, applied), protocol=pickle.HIGHEST_PROTOCOL),
    }
    monkeypatch.undo()
    return result


@pytest.mark.parametrize("aged", [False, True], ids=["fresh", "aged"])
@pytest.mark.parametrize("shape", sorted(SHAPES))
@pytest.mark.parametrize("point", sorted(POINTS))
@pytest.mark.parametrize("mutation", sorted(MUTATIONS))
def test_late_write_meets_the_multi_read_outcome(tmp_path, monkeypatch, mutation, point, shape,
                                                 aged):
    results = []
    for single in (True, False):
        if aged:
            monkeypatch.setattr(kernel_effects, "_SCAN_RACY_WINDOW_NS", 0)
        results.append(_outcome(tmp_path / str(single), monkeypatch, single=single,
                                mutation=mutation, point=point, shape=shape, aged=aged))
    assert results[0]["fired"] and results[1]["fired"]
    assert results[0] == results[1]


@pytest.mark.parametrize("aged", [False, True], ids=["fresh", "aged"])
def test_late_write_before_capture_after_a_restoration_is_fatal(tmp_path, monkeypatch, aged):
    """R1: the multi-read path refuses the call; the late bytes must not become the baseline."""
    if aged:
        monkeypatch.setattr(kernel_effects, "_SCAN_RACY_WINDOW_NS", 0)
    result = _outcome(tmp_path, monkeypatch, single=True, mutation="same_size_out_of_scope",
                      point="before_final_capture", shape="deny_create", aged=aged)
    assert result["outcomes"][1][:2] == ("failed", "ShellExecutionFailed")
    assert "workspace changed while capturing notes.txt" in result["outcomes"][1][2]


def _tree_with_stamp(tmp_path):
    root = tmp_path / "workspace"
    (root / "d").mkdir(parents=True)
    (root / "d/a.py").write_bytes(b"alpha\n")
    (root / "gone.py").write_bytes(b"old\n")
    (root / "link").symlink_to("d/a.py")
    before = kernel_effects.scan(root, exclude=lambda _: False)
    (root / "gone.py").unlink()
    stamp = kernel_effects.ScanStamp()
    after = kernel_effects.scan(root, exclude=lambda _: False, stamp=stamp)
    return root, before, after, stamp


def test_stamp_records_every_entry_and_vouches_only_outside_the_racy_window(tmp_path, monkeypatch):
    root, _, after, stamp = _tree_with_stamp(tmp_path)
    assert set(stamp.seen) == set(after)
    # Written moments ago: a later write could share the clock tick, so no vouching.
    assert not stamp.vouches_file(root, "d/a.py", after["d/a.py"])
    monkeypatch.setattr(kernel_effects, "_SCAN_RACY_WINDOW_NS", 0)
    assert stamp.vouches_file(root, "d/a.py", after["d/a.py"])
    assert not stamp.vouches_file(root, "missing.py", after["d/a.py"])


@pytest.mark.parametrize("change", ["same_size_keep_mtime", "chmod", "replace", "hardlink"])
def test_stamp_stops_vouching_after_any_change(tmp_path, monkeypatch, change):
    monkeypatch.setattr(kernel_effects, "_SCAN_RACY_WINDOW_NS", 0)
    root, _, after, stamp = _tree_with_stamp(tmp_path)
    path = root / "d/a.py"
    time.sleep(0.02)
    if change == "same_size_keep_mtime":
        info = path.stat()
        path.write_bytes(b"omega\n")
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    elif change == "chmod":
        path.chmod(0o600)
    elif change == "replace":
        path.unlink()
        path.write_bytes(b"alpha\n")
    else:
        os.link(path, root / "alias.py")
    assert not stamp.vouches_file(root, "d/a.py", after["d/a.py"])


@pytest.mark.parametrize("aged", [False, True], ids=["fresh", "aged"])
def test_rescan_matches_only_what_a_rescan_would_return(tmp_path, monkeypatch, aged):
    if aged:
        monkeypatch.setattr(kernel_effects, "_SCAN_RACY_WINDOW_NS", 0)
    root, before, after, stamp = _tree_with_stamp(tmp_path)
    assert kernel_effects._rescan_matches(root, before, after, stamp)
    time.sleep(0.02)
    (root / "gone.py").write_bytes(b"back\n")  # a path of `before` that the final scan visits
    assert not kernel_effects._rescan_matches(root, before, after, stamp)
    (root / "gone.py").unlink()
    (root / "new.py").write_bytes(b"x\n")  # outside before and after: the final scan skips it
    assert kernel_effects._rescan_matches(root, before, after, stamp)
    (root / "link").unlink()
    (root / "link").symlink_to("d/b.py")  # same length, new target
    assert not kernel_effects._rescan_matches(root, before, after, stamp)
