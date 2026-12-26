"""One shell call reads each workspace file once, with the same evidence as the multi-read path.

The original reconcile path read every live file up to four times per call (post scan, final
scan, capture stream, stored-object verify) and seven after a native edit. The single-read path
keeps the post-command scan real, verifies stored objects on their own, and reuses bytes already
hashed in the same call only while the scan's metadata stamp vouches that they are unchanged.
Read-count tests set the racy window to zero, as if every fixture file were older than it;
``test_recently_changed_files_are_read_again`` covers the real window.

Every parity case runs the same steps with ``ShellTool._single_read_reconcile`` on and off and
compares replies or exceptions, tape bytes, the CAS tree, the kept manifest (with order) and the
pickle of the kept manifest next to the effect records.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for import_root in (ROOT / "src", ROOT / "src" / "stateframe" / "engine"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

import kernel_effects
import kernel_shell_tool
from kernel_exec_session import CleanupReport, ExecResult
from kernel_shell_tool import ShellExecutionFailed, ShellTool
from kernel_tool_settings import ToolSettings
from kernel_tool_tape import configure_replay, tape_for_run

BIG = 17 << 20  # above MAX_FILE_BYTES, so restores take the streaming path


class Boundary:
    """Runs a step's Python action in place of the sandboxed command."""

    def __init__(self, actions):
        self.actions = actions

    def configure(self, capability):
        self.capability = capability

    def run(self, argv, capability, *, cwd):
        action = self.actions.get(argv[-1])
        if action is not None:
            action(cwd)
        return ExecResult(0, False, b"ok\n", False, 3, 0.01,
                          CleanupReport(True, 0, (), "test cleanup"))


def _blob(size: int, seed: int) -> bytes:
    return random.Random(seed).randbytes(size)


def _make(base: Path, *, single: bool, files=None, actions=None, scoped=True):
    root = base / "workspace"
    root.mkdir(parents=True)
    initial = {"app.py": b"VALUE = 1\n", "pkg/__init__.py": b"", "pkg/sub/__init__.py": b"",
               "notes.txt": b"keep\n", **(files or {})}
    for relative, data in initial.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    run = base / "run"
    run.mkdir()
    row = {"files": {"app.py": "VALUE = 1\n", "big.bin": ""}, "scoped_edits": scoped,
           "allowed_product_paths": ["app.py", "big.bin"], "new_file_roots": []}
    tool = ShellTool(run, ToolSettings(run_env=False), {}, Boundary(actions or {}))
    tool.bind(root, row, set())
    tool._single_read_reconcile = single
    configure_replay(run, active=False)
    return tool, root, run


def _cas_tree(run: Path) -> list:
    rows = []
    for path in sorted((run / "cas").rglob("*")):
        relative = path.relative_to(run).as_posix()
        if path.is_dir():
            rows.append((relative, "dir"))
        else:
            rows.append((relative, oct(path.lstat().st_mode & 0o777),
                         hashlib.sha256(path.read_bytes()).hexdigest()))
    return rows


def _tree(root: Path) -> list:
    rows = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        info = path.lstat()
        if path.is_symlink():
            rows.append((relative, "link", os.readlink(path)))
        elif path.is_dir():
            rows.append((relative, "dir", oct(info.st_mode & 0o777)))
        else:
            data = path.read_bytes() if info.st_mode & 0o400 else b"<unreadable>"
            rows.append((relative, oct(info.st_mode & 0o777), hashlib.sha256(data).hexdigest()))
    return rows


def _run_case(base: Path, case: dict, *, single: bool):
    tool, root, run = _make(base, single=single, files=case.get("files"),
                            actions=case.get("actions"), scoped=case.get("scoped", True))
    outcomes, applied = [], []
    for index, command in enumerate(case["steps"]):
        between = case.get("between", {}).get(index)
        if between is not None:
            between(tool, root, run)
        try:
            reply = tool.execute({"command": command}, f"call-{index}")
        except ShellExecutionFailed as error:
            outcomes.append(("failed", str(error).replace(str(base), "<base>")))
            break
        outcomes.append(("reply", reply.observation, reply.fatal, reply.exit_code))
        applied.append(reply.applied)
    for path in root.rglob("*"):
        if not path.is_symlink() and path.stat().st_mode & 0o400 == 0:
            path.chmod(0o644)
    kept = tool._post_manifest
    return {
        "outcomes": outcomes,
        "applied": applied,
        "tape": tape_for_run().path.read_bytes(),
        "cas": _cas_tree(run),
        "workspace": _tree(root),
        "kept": None if kept is None else list(kept.items()),
        "pickle": pickle.dumps((kept, applied), protocol=pickle.HIGHEST_PROTOCOL),
    }


def _write_keep_stat(relative: str, data: bytes):
    def action(cwd: Path) -> None:
        path = cwd / relative
        info = path.stat()
        assert len(data) == info.st_size
        path.write_bytes(data)
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    return action


def _replace_with_link(cwd: Path) -> None:
    (cwd / "app.py").unlink()
    (cwd / "app.py").symlink_to("notes.txt")


def _native_edit(tool, root, run):
    from probes.react_repair import _workspace_write_scope
    kernel_shell_tool._active = tool
    try:
        with _workspace_write_scope(root / "app.py"):
            (root / "app.py").write_bytes(b"VALUE = 3\n")
    finally:
        kernel_shell_tool._active = None


def _corrupt_app_object(tool, root, run):
    digest = hashlib.sha256((root / "app.py").read_bytes()).hexdigest()
    target = run / "cas" / digest[:2] / digest[2:]
    target.chmod(0o644)
    target.write_bytes(b"VALUE = 0\n")


def _delete_during_scan(monkeypatch):
    real = kernel_effects._scan_file_digest
    armed = {"on": False}

    def scan_file(path, relative, info, scope, cutoff):
        if armed["on"] and relative == "doomed.py":
            os.unlink(path)
        return real(path, relative, info, scope, cutoff)

    monkeypatch.setattr(kernel_effects, "_scan_file_digest", scan_file)
    return armed


CASES = {
    "noop": {"steps": ["echo one", "echo two", "echo three"]},
    "modify_keep_size_and_mtime": {
        "steps": ["echo one", "edit", "echo three"],
        "actions": {"edit": _write_keep_stat("app.py", b"VALUE = 7\n")}},
    "modify_outside_scope_keep_size_and_mtime": {
        "steps": ["echo one", "edit"],
        "actions": {"edit": _write_keep_stat("notes.txt", b"lost\n")}},
    "file_replaced_by_symlink": {
        "steps": ["echo one", "swap", "echo three"], "actions": {"swap": _replace_with_link}},
    "permission_denied_file": {
        "steps": ["echo one", "lock"],
        "actions": {"lock": lambda cwd: (cwd / "notes.txt").chmod(0)}},
    "create_outside_scope_and_allowed_edit": {
        "steps": ["echo one", "both", "echo three"],
        "actions": {"both": lambda cwd: ((cwd / "app.py").write_bytes(b"VALUE = 22\n"),
                                         (cwd / "extra.py").write_bytes(b"x = 1\n"))}},
    "delete_and_create_directories": {
        "steps": ["echo one", "dirs", "echo three"], "scoped": False,
        "actions": {"dirs": lambda cwd: ((cwd / "pkg/sub/__init__.py").unlink(),
                                         (cwd / "pkg/sub").rmdir(),
                                         (cwd / "newdir").mkdir(),
                                         (cwd / "newdir/mod.py").write_bytes(b""))}},
    "large_binary_created": {
        "steps": ["echo one", "big", "echo three"],
        "actions": {"big": lambda cwd: (cwd / "big.bin").write_bytes(_blob(BIG, 1))}},
    "large_binary_restored": {
        "steps": ["echo one", "big", "echo three"], "files": {"data.bin": _blob(BIG, 2)},
        "actions": {"big": lambda cwd: (cwd / "data.bin").write_bytes(_blob(BIG, 3))}},
    "native_edit_between_calls": {
        "steps": ["echo one", "echo two", "echo three"], "between": {1: _native_edit}},
    "native_edit_then_modify": {
        "steps": ["echo one", "edit", "echo three"], "between": {1: _native_edit},
        "actions": {"edit": lambda cwd: (cwd / "app.py").write_bytes(b"VALUE = 44\n")}},
    "corrupt_object_between_calls": {
        "steps": ["echo one", "echo two"], "between": {1: _corrupt_app_object}},
    "duplicate_contents": {
        "steps": ["echo one", "dup", "echo three"], "scoped": False,
        "files": {f"pkg/m{i}.py": b"" for i in range(5)},
        "actions": {"dup": lambda cwd: (cwd / "pkg/m9.py").write_bytes(b"")}},
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_single_read_matches_multi_read_evidence(tmp_path, name):
    case = CASES[name]
    single = _run_case(tmp_path / "single", case, single=True)
    multi = _run_case(tmp_path / "multi", case, single=False)
    assert single == multi


def test_file_deleted_during_post_scan_fails_identically(tmp_path, monkeypatch):
    armed = _delete_during_scan(monkeypatch)
    case = {"steps": ["echo one", "arm"], "files": {"doomed.py": b"gone\n"},
            "actions": {"arm": lambda cwd: armed.__setitem__("on", True)}}
    results = []
    for single in (True, False):
        armed["on"] = False
        results.append(_run_case(tmp_path / str(single), case, single=single))
    assert results[0] == results[1]
    assert results[0]["outcomes"][-1][0] == "failed"


def test_post_command_scan_sees_same_size_and_mtime_rewrite(tmp_path):
    tool, root, _ = _make(tmp_path, single=True,
                          actions={"edit": _write_keep_stat("app.py", b"VALUE = 7\n")})
    tool.execute({"command": "echo one"}, "call-0")
    reply = tool.execute({"command": "edit"}, "call-1")
    assert [(effect.path, effect.change) for effect in reply.applied] == [("app.py", "modified")]
    assert tool.store.get(tool._post_manifest["app.py"].digest) == b"VALUE = 7\n"


def test_restoration_still_takes_a_real_final_scan(tmp_path, monkeypatch):
    tool, root, _ = _make(tmp_path, single=True, actions={
        "noop": lambda cwd: None, "bad": lambda cwd: (cwd / "extra.py").write_bytes(b"x\n")})
    tool.execute({"command": "noop"}, "call-0")
    scans = []
    real = kernel_effects.scan
    monkeypatch.setattr(kernel_effects, "scan", lambda *a, **k: scans.append(1) or real(*a, **k))
    monkeypatch.setattr(kernel_shell_tool, "scan", kernel_effects.scan)
    tool.execute({"command": "noop"}, "call-1")
    assert len(scans) == 1  # the post-command scan only
    scans.clear()
    reply = tool.execute({"command": "bad"}, "call-2")
    assert "extra.py (outside edit scope)" in reply.observation
    assert len(scans) == 2  # post-command scan plus the final scan after restoring
    assert not (root / "extra.py").exists()


class _ReadCounter:
    """Counts opens and bytes read, split into live workspace files and stored objects."""

    def __init__(self, monkeypatch, root: Path, run: Path):
        self.root, self.cas = str(root) + os.sep, str(run / "cas") + os.sep
        self.fds: dict[int, str] = {}
        self.opens = {"workspace": 0, "cas": 0}
        self.bytes = {"workspace": 0, "cas": 0}
        self.active = False
        real_open, real_read = os.open, os.read

        def counted_open(path, flags, *args, **kwargs):
            fd = real_open(path, flags, *args, **kwargs)
            text = os.fspath(path) if not isinstance(path, int) else ""
            kind = ("cas" if text.startswith(self.cas) else
                    "workspace" if text.startswith(self.root) else None)
            if self.active and kind is not None and not flags & (os.O_WRONLY | os.O_RDWR):
                self.opens[kind] += 1
                self.fds[fd] = kind
            else:
                self.fds.pop(fd, None)
            return fd

        def counted_read(fd, size):
            data = real_read(fd, size)
            if self.active and fd in self.fds:
                self.bytes[self.fds[fd]] += len(data)
            return data

        monkeypatch.setattr(os, "open", counted_open)
        monkeypatch.setattr(os, "read", counted_read)

    def measure(self, call):
        self.opens = {"workspace": 0, "cas": 0}
        self.bytes = {"workspace": 0, "cas": 0}
        self.active = True
        try:
            call()
        finally:
            self.active = False
        return dict(self.opens), dict(self.bytes)


def _counts(tmp_path, monkeypatch, *, single: bool, after_native_edit: bool, sandboxed=True,
            aged=True):
    from dataclasses import replace
    # A real window would depend on how long the setup takes on a busy machine.
    monkeypatch.setattr(kernel_effects, "_SCAN_RACY_WINDOW_NS", 0 if aged else 3_600_000_000_000)
    files = {f"src/mod_{index:03d}.py": f"MOD = {index}\n".encode() for index in range(40)}
    tool, root, run = _make(tmp_path, single=single, files=files, scoped=False)
    if not sandboxed:
        tool.capability = replace(tool.capability, sandboxed=False)
    tool.execute({"command": "echo warm"}, "call-0")
    if after_native_edit:
        _native_edit(tool, root, run)
    counter = _ReadCounter(monkeypatch, root, run)
    opens, read = counter.measure(lambda: tool.execute({"command": "echo measured"}, "call-1"))
    monkeypatch.undo()
    manifest = kernel_effects.scan(root, exclude=lambda _: False)
    regular = [entry for entry in manifest.values() if entry.kind == "file"]
    distinct = {entry.digest: entry.size for entry in regular}
    return (opens, read, len(regular), len(distinct), sum(entry.size for entry in regular),
            sum(distinct.values()))


def test_noop_call_reads_each_live_file_once(tmp_path, monkeypatch):
    opens, read, files, digests, size, stored = _counts(
        tmp_path / "single", monkeypatch, single=True, after_native_edit=False)
    base_opens, base_read, *_ = _counts(
        tmp_path / "multi", monkeypatch, single=False, after_native_edit=False)
    assert digests == files - 1  # the two empty package markers share one object
    assert opens == {"workspace": files, "cas": digests}
    assert read == {"workspace": size, "cas": stored}
    assert base_opens == {"workspace": 3 * files, "cas": files}
    assert base_read == {"workspace": 3 * size, "cas": size}


def test_call_after_native_edit_reads_each_live_file_twice(tmp_path, monkeypatch):
    opens, read, files, digests, size, stored = _counts(
        tmp_path / "single", monkeypatch, single=True, after_native_edit=True)
    base_opens, base_read, *_ = _counts(
        tmp_path / "multi", monkeypatch, single=False, after_native_edit=True)
    # The pre scan and the post scan each read every live file once. The edited file's new
    # bytes are copied into the store once (one more live read); every other stored object
    # is verified once by each of the two captures.
    edited = len(b"VALUE = 3\n")
    assert opens == {"workspace": 2 * files + 1, "cas": 2 * digests - 1}
    assert read == {"workspace": 2 * size + edited, "cas": 2 * stored - edited}
    assert base_opens == {"workspace": 5 * files, "cas": 2 * files - 1}
    assert base_read == {"workspace": 5 * size, "cas": 2 * size - edited}


def test_unsandboxed_commands_keep_the_multi_read_path(tmp_path, monkeypatch):
    single = _counts(tmp_path / "single", monkeypatch, single=True,
                     after_native_edit=False, sandboxed=False)
    multi = _counts(tmp_path / "multi", monkeypatch, single=False,
                    after_native_edit=False, sandboxed=False)
    assert single == multi


def test_recently_changed_files_are_read_again(tmp_path, monkeypatch):
    # Every fixture file changed moments ago, inside the racy window, so no metadata vouches
    # for it and each check re-reads it: the same live and stored reads as the multi-read path.
    single = _counts(tmp_path / "single", monkeypatch, single=True,
                     after_native_edit=False, aged=False)
    multi = _counts(tmp_path / "multi", monkeypatch, single=False,
                    after_native_edit=False, aged=False)
    assert single == multi


def _stamped_scan(root):
    stamp = kernel_effects.ScanStamp()
    return kernel_effects.scan(root, exclude=lambda _: False, stamp=stamp), stamp


def test_fresh_capture_verifies_each_stored_object_once_and_copies_new_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(kernel_effects, "_SCAN_RACY_WINDOW_NS", 0)
    root = tmp_path / "workspace"
    root.mkdir()
    for index in range(4):
        (root / f"empty_{index}.py").write_bytes(b"")
    (root / "a.txt").write_bytes(b"alpha")
    store = kernel_effects.ContentStore(tmp_path / "run")
    manifest, stamp = _stamped_scan(root)
    store.capture(root, manifest, stamp=stamp)
    assert store.get(manifest["a.txt"].digest) == b"alpha"
    verified = []
    real_verify = kernel_effects._verify_object
    monkeypatch.setattr(kernel_effects, "_verify_object",
                        lambda path, digest: verified.append(digest) or real_verify(path, digest))
    store.capture(root, manifest, stamp=stamp)
    assert sorted(verified) == sorted({entry.digest for entry in manifest.values()
                                       if entry.kind == "file"})


def test_fresh_capture_still_rejects_a_corrupt_stored_object(tmp_path, monkeypatch):
    monkeypatch.setattr(kernel_effects, "_SCAN_RACY_WINDOW_NS", 0)
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "a.txt").write_bytes(b"alpha")
    store = kernel_effects.ContentStore(tmp_path / "run")
    manifest, stamp = _stamped_scan(root)
    store.capture(root, manifest, stamp=stamp)
    target = store._path(manifest["a.txt"].digest)
    target.chmod(0o644)
    target.write_bytes(b"omega")
    assert stamp.vouches_file(root, "a.txt", manifest["a.txt"])
    with pytest.raises(kernel_effects.EffectError, match="is corrupt"):
        store.capture(root, manifest, stamp=stamp)


def test_fresh_capture_of_new_bytes_still_checks_the_live_source(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "a.txt").write_bytes(b"alpha")
    store = kernel_effects.ContentStore(tmp_path / "run")
    manifest, stamp = _stamped_scan(root)
    (root / "a.txt").write_bytes(b"ALPHA")
    with pytest.raises(kernel_effects.EffectError, match="workspace changed while capturing a.txt"):
        store.capture(root, manifest, stamp=stamp)
    assert not store._path(manifest["a.txt"].digest).exists()


def test_unshared_copy_is_equal_and_shares_no_objects(tmp_path):
    root = tmp_path / "workspace"
    (root / "d").mkdir(parents=True)
    (root / "d/a.py").write_bytes(b"a")
    (root / "link").symlink_to("d/a.py")
    manifest = kernel_effects.scan(root, exclude=lambda _: False)
    copy = kernel_effects._unshared_copy(root, manifest)
    rescan = kernel_effects.scan(root, exclude=lambda _: False)
    assert list(copy.items()) == list(manifest.items())
    for (path, entry), (copied_path, copied), (rescanned_path, _) in zip(
            manifest.items(), copy.items(), rescan.items()):
        assert copied is not entry
        assert entry.digest is None or copied.digest is not entry.digest
        # Shared with the first scan exactly when a rescan's key is.
        assert (copied_path is path) == (rescanned_path is path)
    assert pickle.dumps((manifest, copy)) == pickle.dumps((manifest, rescan))


def test_cache_hit_call_computes_the_workspace_identity_once(tmp_path, monkeypatch):
    tool, root, _ = _make(tmp_path, single=True)
    tool.execute({"command": "echo one"}, "call-0")
    computed = []
    real = kernel_shell_tool.workspace_identity
    monkeypatch.setattr(kernel_shell_tool, "workspace_identity",
                        lambda manifest: computed.append(1) or real(manifest))
    tool.execute({"command": "echo two"}, "call-1")
    assert len(computed) == 1  # the new settled manifest; the pre-state reused call-0's value
    computed.clear()
    _native_edit(tool, root, None)
    tool.execute({"command": "echo three"}, "call-2")
    assert len(computed) == 2  # a fresh pre-state scan is a new object and is hashed again


def test_memo_answers_only_for_the_same_object(tmp_path):
    tool, root, _ = _make(tmp_path, single=True)
    first = kernel_effects.scan(root, exclude=lambda _: False)
    value = tool._workspace_identity(first)
    (root / "app.py").write_bytes(b"VALUE = 9\n")
    second = kernel_effects.scan(root, exclude=lambda _: False)
    assert tool._workspace_identity(second) == kernel_shell_tool.workspace_identity(second) != value
    assert tool._workspace_identity(first) == value


def test_new_state_stays_out_of_the_pickled_instance(tmp_path):
    tool, _, _ = _make(tmp_path, single=True)
    del tool._single_read_reconcile  # the parity seam set by _make; the default is the class value
    tool.execute({"command": "echo one"}, "call-0")
    tool.execute({"command": "echo two"}, "call-1")
    assert {"_single_read_reconcile", "_identity_memo"}.isdisjoint(vars(tool))
