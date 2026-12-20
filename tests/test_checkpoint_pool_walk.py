"""Checkpoint walk over pooled run folders (wire/, requests/, checks/, worker blob stores).

Two shortcuts replace work that repeated on every save without changing what a save decides:

- ``_pooled_unchanged``: an unchanged pooled file whose live and pool inodes are already verified
  and stable is accepted with the capture's own checks on plain strings, before any Path object is
  built for it.
- ``_relearn_pooled_target``: the save after a pooled file was first published re-verifies the
  live bytes and the pool inode without writing, fsyncing and discarding a private copy.

Each comparison runs a reference arm with both shortcuts switched off (``_pooled_unchanged`` returns
False, ``_relearn_pooled_target`` returns None): that is the v0.12.38 capture code. Both arms run
the same operations in their own run folder; the durable result of every save (files, pool,
manifests, digests, modes, mtimes, journal chunks) or the error it raised must be identical.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import random
import stat
import subprocess
import sys
import tempfile
from contextvars import ContextVar
from pathlib import Path

import pytest

from stateframe.engine import kernel_checkpoint as checkpoint

posix_only = pytest.mark.skipif(os.name != "posix", reason="pool inodes and fork are POSIX")
_SECRET_TEXT = "pooled-walk-secret-0123456789"
_JOURNAL = "worker/measurement-runs/fixture/events.jsonl"
_BLOBS = "worker/measurement-runs/fixture/blobs"
_CACHES = ("_VERIFIED_POOL_IDENTITIES", "_STABLE_POOL_IDENTITIES", "_VERIFIED_OBJECTS")
_REAL_UNCHANGED = getattr(checkpoint, "_pooled_unchanged", None)
_REAL_RELEARN = getattr(checkpoint, "_relearn_pooled_target", None)
_REAL_CAPTURE = checkpoint._capture_snapshot_file
_REAL_SCAN = checkpoint._check_registered_secrets


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setenv(checkpoint.LEGACY_DIRECT_ENGINE_ENV, "1")
    monkeypatch.setenv(checkpoint._PUBLICATION_SWITCH, "off")
    monkeypatch.setenv(checkpoint.KEEP_ENV, "2")
    monkeypatch.setattr(checkpoint, "_SIGNING_KEY", [b"pool-walk-test-signing-key-0123456"])
    monkeypatch.setattr(checkpoint, "_PRODUCT_HOST", True)
    monkeypatch.setattr(checkpoint, "_HOST_IDENTITY_BOUND", False)
    monkeypatch.setattr(checkpoint, "_FINGERPRINT", None)
    monkeypatch.setattr(checkpoint, "_SECRETS", [])
    monkeypatch.setattr(checkpoint, "_SECRET_GENERATION", 0)
    for name in _CACHES:
        monkeypatch.setattr(checkpoint, name, set())
    monkeypatch.setattr(checkpoint, "_POOL_KNOWN", {})
    monkeypatch.setattr(checkpoint, "_DIGEST_MEMO", {})
    monkeypatch.setattr(checkpoint, "_STATE", {})
    monkeypatch.setattr(checkpoint, "_SAVE", {})
    monkeypatch.setattr(checkpoint, "_PATH_SCAN_CLEAN", ((), checkpoint._CleanPathMemo()))
    monkeypatch.setattr(checkpoint, "_JOURNAL_SCAN_STATE", {})
    monkeypatch.setattr(checkpoint, "_META_SEQ_MEMO", {})
    context = {name: {} for name in ("hostfns", "participants", "framecells", "framefuncs", "cvars")}
    state = {"frame": {}, "modules": {}, "classes": {}, "patched": {}, "participants": {},
             "context": [], "random": random.Random(7).getstate()}
    monkeypatch.setattr(checkpoint, "collect", lambda _frame: (dict(state), context))
    monkeypatch.setattr(checkpoint, "dump_to",
                        lambda stream, payload, _ctx, protocol=5: pickle.dump(payload, stream))


def _reset_caches() -> None:
    """Fresh process-level memory for one arm (what a new engine process starts with)."""
    for name in _CACHES:
        getattr(checkpoint, name).clear()
    checkpoint._POOL_KNOWN.clear()
    checkpoint._DIGEST_MEMO.clear()
    checkpoint._STATE.clear()
    checkpoint._SAVE.clear()
    checkpoint._PATH_SCAN_CLEAN = ((), checkpoint._CleanPathMemo())
    checkpoint._JOURNAL_SCAN_STATE.clear()
    checkpoint._META_SEQ_MEMO.clear()
    checkpoint._SECRETS.clear()
    checkpoint._SECRET_GENERATION = 0


def _write(path: Path, data: bytes, mtime_ns: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.utime(path, ns=(mtime_ns, mtime_ns))  # both arms record the same live mtimes


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _durable_view(run: Path, saved: Path) -> dict:
    """Everything a save made durable that does not legitimately differ between two run folders."""
    meta = json.loads((saved / checkpoint.META_FILE).read_text())
    files = {}
    for path in sorted((saved / "run").rglob("*")):
        info = path.lstat()
        if stat.S_ISREG(info.st_mode):
            files[path.relative_to(saved).as_posix()] = (_sha(path), stat.S_IMODE(info.st_mode))
        elif stat.S_ISDIR(info.st_mode):
            files[path.relative_to(saved).as_posix()] = "dir"
        else:
            files[path.relative_to(saved).as_posix()] = ("link", os.readlink(path))
    pool = {}
    pool_root = run / "checkpoints" / checkpoint.POOL_DIR
    for path in sorted(pool_root.rglob("*")) if pool_root.is_dir() else ():
        info = path.lstat()
        if stat.S_ISREG(info.st_mode):
            pool[path.relative_to(pool_root).as_posix()] = (_sha(path), stat.S_IMODE(info.st_mode))
    chunks = {relative: [row[1:] for row in rows] for relative, rows in meta["file_chunks"].items()}
    keep = ("step", "seq", "sends", "entries", "files", "blob_manifest_sha256", "pool_sha256",
            "file_sha256", "file_modes", "file_mtime_ns", "link_fallback", "bytes_new", "blob_count",
            "state_sha256", "state_bytes")
    return {"meta": {key: meta[key] for key in keep}, "chunks": chunks, "files": files, "pool": pool,
            "blobs": (saved / checkpoint.MANIFEST_FILE).read_text(),
            "staging_left": sorted(p.name for p in (run / "checkpoints").glob(".*.tmp"))}


def _save(run: Path, step: int, background: bool) -> Path:
    checkpoint._STATE["setup"] = {"code": sys._getframe().f_code, "line": 0, "funcs": frozenset()}
    saved = checkpoint.save(sys._getframe(), step, run, background=background)
    if background:
        checkpoint.finish_background_writer()
    return saved


def _outcome(run: Path, step: int, background: bool):
    try:
        saved = _save(run, step, background)
    except BaseException as error:  # noqa: BLE001 - compared between arms
        return ("error", type(error).__name__, str(error))
    if background:
        log = (run / "checkpoints" / "events.jsonl").read_text().splitlines()
        events = [json.loads(line) for line in log]
        failed = [row for row in events
                  if row.get("event") == "checkpoint_failed" and row.get("step") == step]
        if failed:
            return ("writer-failed", failed[-1].get("error"))
    return ("saved", _durable_view(run, saved))


class _Shortcuts:
    """Counts the new paths; in the reference arm turns them off (the original capture code)."""

    def __init__(self, monkeypatch, reference: bool):
        self.unchanged = 0
        self.relearned = 0
        self.captures = 0
        real_unchanged, real_relearn, real_capture = _REAL_UNCHANGED, _REAL_RELEARN, _REAL_CAPTURE

        def unchanged(*args, **kwargs):
            if reference:
                return False
            result = real_unchanged(*args, **kwargs)
            self.unchanged += bool(result)
            return result

        def relearn(*args, **kwargs):
            if reference:
                return None
            result = real_relearn(*args, **kwargs)
            self.relearned += result is not None
            return result

        def capture(*args, **kwargs):
            self.captures += 1
            return real_capture(*args, **kwargs)

        monkeypatch.setattr(checkpoint, "_pooled_unchanged", unchanged)
        monkeypatch.setattr(checkpoint, "_relearn_pooled_target", relearn)
        monkeypatch.setattr(checkpoint, "_capture_snapshot_file", capture)


def _copies_counter(monkeypatch) -> list[str]:
    """Names of the private copies the capture writes (each one is copied, fsynced and scanned)."""
    made: list[str] = []
    real = tempfile.mkstemp

    def counting(*args, **kwargs):
        if str(kwargs.get("prefix", "")).startswith(".capture-") and os.getpid() == parent:
            made.append(str(kwargs.get("dir")))
        return real(*args, **kwargs)

    parent = os.getpid()
    monkeypatch.setattr(tempfile, "mkstemp", counting)
    return made


def _make_run(run: Path) -> None:
    for number in range(12):
        _write(run / "wire" / f"{number:04d}.request.json", b'{"n": %d}' % number * 40,
               1_000_000_000 + number)
        _write(run / _BLOBS / f"blob{number:03d}", b"blob %d\n" % number * 30, 1_100_000_000 + number)
    _write(run / "requests" / "0001.json", b"request one\n" * 20, 1_200_000_000)
    _write(run / "workspace" / "src" / "app.py", b"print('v1')\n", 1_300_000_000)
    _write(run / _JOURNAL, b'{"event": "start"}\n', 1_400_000_000)


def _grow(run: Path, step: int, workspace: bool = True) -> None:
    """One turn's worth of new write-once files, a workspace edit and a journal append."""
    for extra in range(3):
        _write(run / "wire" / f"{100 + step:04d}-{extra}.json", b"turn %d/%d\n" % (step, extra) * 25,
               2_000_000_000 + step * 10 + extra)
    _write(run / _BLOBS / f"turn{step:03d}", b"blob turn %d\n" % step * 17, 2_100_000_000 + step)
    if workspace:
        _write(run / "workspace" / "src" / "app.py", b"print('v%d')\n" % step, 2_200_000_000 + step)
    with (run / _JOURNAL).open("ab") as stream:
        stream.write(b'{"step": %d}\n' % step)


def _arm(tmp_path: Path, monkeypatch, name: str, reference: bool, background: bool,
         steps: int, operations=None, workspace: bool = True):
    _reset_caches()
    shortcuts = _Shortcuts(monkeypatch, reference)
    run = tmp_path / name / "run"
    _make_run(run)
    outcomes = []
    for step in range(1, steps + 1):
        _grow(run, step, workspace)
        if operations and step in operations:
            operations[step](run)
        outcomes.append(_outcome(run, step, background))
    return outcomes, shortcuts


def _compare(tmp_path, monkeypatch, *, background, steps=6, operations=None, racy=0,
             workspace=True):
    monkeypatch.setattr(checkpoint, "_RACY_WINDOW_NS", racy)
    reference, _ = _arm(tmp_path, monkeypatch, "reference", True, background, steps, operations,
                        workspace)
    new, shortcuts = _arm(tmp_path, monkeypatch, "new", False, background, steps, operations,
                          workspace)
    assert new == reference
    return new, shortcuts


# --------------------------------------------------------------------------- equivalence


@posix_only
@pytest.mark.parametrize("background", [True, False])
@pytest.mark.parametrize("publication", ["off", "on"])
def test_saves_match_the_original_capture_while_the_run_grows(tmp_path, monkeypatch, background,
                                                              publication):
    monkeypatch.setenv(checkpoint._PUBLICATION_SWITCH, publication)
    outcomes, shortcuts = _compare(tmp_path, monkeypatch, background=background)
    assert all(kind == "saved" for kind, *_ in outcomes)
    assert shortcuts.unchanged > 0
    if background:
        assert shortcuts.relearned > 0


def _set_pool_scan_age(monkeypatch, age_ns: int) -> None:
    """Control the verifier's scan age, leaving file metadata and all other clocks real."""
    clock = checkpoint.time
    verify = checkpoint._verify_snapshot_bytes
    started = ContextVar("pool_scan_start", default=None)

    class ScanClock:
        @staticmethod
        def time_ns():
            instant = started.get()
            return clock.time_ns() if instant is None else instant

        def __getattr__(self, name):
            return getattr(clock, name)

    def scan(path, before, *args, **kwargs):
        token = started.set(max(before.st_mtime_ns, before.st_ctime_ns) + age_ns)
        try:
            return verify(path, before, *args, **kwargs)
        finally:
            started.reset(token)

    monkeypatch.setattr(checkpoint, "time", ScanClock())
    monkeypatch.setattr(checkpoint, "_verify_snapshot_bytes", scan)


@posix_only
@pytest.mark.parametrize("background", [True, False])
def test_saves_match_the_original_capture_under_the_racy_window(tmp_path, monkeypatch, background):
    """A scan inside the default window must stay ineligible even on a slow host."""
    assert checkpoint._RACY_WINDOW_NS == 2_000_000_000
    _set_pool_scan_age(monkeypatch, 1_999_999_999)
    outcomes, shortcuts = _compare(tmp_path, monkeypatch, background=background,
                                   racy=checkpoint._RACY_WINDOW_NS)
    assert all(kind == "saved" for kind, *_ in outcomes)
    assert not checkpoint._STABLE_POOL_IDENTITIES
    assert shortcuts.unchanged == 0


@posix_only
@pytest.mark.parametrize("age_ns,stable", [(2_000_000_000, False), (2_000_000_001, True)])
def test_pool_shortcut_requires_a_scan_strictly_outside_the_window(tmp_path, monkeypatch,
                                                                  age_ns, stable):
    _set_pool_scan_age(monkeypatch, age_ns)
    source, target = tmp_path / "live", tmp_path / "pool"
    data = b"same bytes"
    known = (len(data), hashlib.sha256(data).hexdigest())
    for path in (source, target):
        _write(path, data, 1_000_000_000)
    for path in (source, target):
        assert not checkpoint._pooled_unchanged(str(source), str(target), known)
        assert checkpoint._check_snapshot_file(path, digest_hint=known[1]) == known
        key = checkpoint._snapshot_file_cache_key(path.lstat(), checkpoint._SECRET_GENERATION, known[1])
        assert key in checkpoint._VERIFIED_POOL_IDENTITIES
        assert (key in checkpoint._STABLE_POOL_IDENTITIES) is stable
    assert checkpoint._pooled_unchanged(str(source), str(target), known) is stable


def _rewrite_live_same_size(relative: str):
    def operation(run: Path) -> None:
        path = run / relative
        data = path.read_bytes()
        path.write_bytes(data[::-1])  # same size, new bytes, mtime and ctime move
    return operation


def _rewrite_pool_copy(relative_store: str, name: str):
    def operation(run: Path) -> None:
        path = run / "checkpoints" / checkpoint.POOL_DIR / relative_store / name
        os.chmod(path, 0o600)
        data = path.read_bytes()
        path.write_bytes(data[::-1])
        os.chmod(path, 0o400)
    return operation


def _delete_pool_copy(relative_store: str, name: str):
    def operation(run: Path) -> None:
        (run / "checkpoints" / checkpoint.POOL_DIR / relative_store / name).unlink()
    return operation


def _pool_copy_to_symlink(relative_store: str, name: str):
    def operation(run: Path) -> None:
        path = run / "checkpoints" / checkpoint.POOL_DIR / relative_store / name
        path.unlink()
        path.symlink_to("/dev/null")
    return operation


def _replace_live_same_bytes(relative: str):
    def operation(run: Path) -> None:
        path = run / relative
        data, info = path.read_bytes(), path.stat()
        fresh = path.with_name(path.name + ".fresh")
        fresh.write_bytes(data)
        os.utime(fresh, ns=(info.st_mtime_ns, info.st_mtime_ns))
        os.replace(fresh, path)  # new inode, same bytes and mtime
    return operation


def _touch_pool_copy(relative_store: str, name: str):
    def operation(run: Path) -> None:
        path = run / "checkpoints" / checkpoint.POOL_DIR / relative_store / name
        os.chmod(path, 0o400)  # ctime moves, bytes do not
    return operation


def _register_secret_in_pooled_bytes(run: Path) -> None:
    _write(run / "wire" / "holder.json", b'{"key": "%s"}' % _SECRET_TEXT.encode(), 1_000_000_003)


def _register(run: Path) -> None:
    checkpoint.register_secret(_SECRET_TEXT)


@posix_only
@pytest.mark.parametrize("background", [True, False])
@pytest.mark.parametrize("case", [
    "live_rewritten_old", "live_rewritten_new", "pool_rewritten_old", "pool_rewritten_new",
    "pool_deleted", "pool_symlink", "live_replaced_same_bytes", "pool_touched",
    "secret_in_bytes", "secret_in_name",
])
def test_out_of_band_changes_are_caught_exactly_like_the_original(tmp_path, monkeypatch, background,
                                                                  case):
    """Changes made outside the engine to a pooled file or its pool copy, old (stable) and new."""
    wire = "wire"
    operations = {
        "live_rewritten_old": {4: _rewrite_live_same_size("wire/0002.request.json")},
        "live_rewritten_new": {4: _rewrite_live_same_size("wire/0103-1.json")},
        "pool_rewritten_old": {4: _rewrite_pool_copy(wire, "0005.request.json")},
        "pool_rewritten_new": {4: _rewrite_pool_copy(wire, "0103-0.json")},
        "pool_deleted": {4: _delete_pool_copy(wire, "0001.request.json")},
        "pool_symlink": {4: _pool_copy_to_symlink(wire, "0001.request.json")},
        "live_replaced_same_bytes": {4: _replace_live_same_bytes("wire/0103-2.json")},
        "pool_touched": {4: _touch_pool_copy(wire, "0004.request.json")},
        "secret_in_bytes": {3: _register_secret_in_pooled_bytes, 4: _register},
        "secret_in_name": {3: lambda run: _write(run / "wire" / f"{_SECRET_TEXT}.json", b"x", 1),
                           4: _register},
    }[case]
    outcomes, _ = _compare(tmp_path, monkeypatch, background=background, operations=operations)
    if case in {"live_rewritten_old", "live_rewritten_new", "pool_rewritten_old",
                "pool_rewritten_new", "secret_in_bytes", "secret_in_name"}:
        assert outcomes[3][0] != "saved"  # the save after the change refuses, in both arms


# --------------------------------------------------------------------------- work skipped


@posix_only
def test_a_published_pool_file_is_not_copied_again_on_the_next_save(tmp_path, monkeypatch):
    """Was two private copies per new pooled file: one when new, one on the following save."""
    monkeypatch.setattr(checkpoint, "_RACY_WINDOW_NS", 0)
    made = _copies_counter(monkeypatch)
    run = tmp_path / "run"
    _make_run(run)
    per_save = []
    for step in range(1, 6):
        _grow(run, step)
        made.clear()
        _save(run, step, background=True)
        per_save.append(len(made))
    new_per_save = 4  # _grow adds three wire files and one blob
    assert per_save[1:] == [new_per_save] * 4


@posix_only
def test_unchanged_stable_pooled_files_never_reach_the_full_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "_RACY_WINDOW_NS", 0)
    shortcuts = _Shortcuts(monkeypatch, reference=False)
    run = tmp_path / "run"
    _make_run(run)
    for step in range(1, 4):
        _save(run, step, background=True)
    shortcuts.captures = 0
    before = shortcuts.unchanged
    pooled = len(list((run / "wire").iterdir())) + len(list((run / _BLOBS).iterdir())) + 1
    _save(run, 4, background=True)
    assert shortcuts.captures == 0
    assert shortcuts.unchanged - before == pooled


@posix_only
def test_shortcut_reads_no_bytes_and_builds_no_paths_for_a_stable_file(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "_RACY_WINDOW_NS", 0)
    run = tmp_path / "run"
    _make_run(run)
    for step in range(1, 4):
        _save(run, step, background=True)
    store = run / "checkpoints" / checkpoint.POOL_DIR / "wire"
    known = checkpoint._POOL_KNOWN[str(store)]["0000.request.json"]
    opened = []
    real_open = os.open
    monkeypatch.setattr(os, "open", lambda *a, **k: opened.append(a[0]) or real_open(*a, **k))
    assert checkpoint._pooled_unchanged(
        os.path.join(os.fspath(run / "wire"), "0000.request.json"),
        os.path.join(os.fspath(store), "0000.request.json"), known)
    assert opened == []


# --------------------------------------------------------------------------- function level


def _normalized(keys, source: Path, target: Path) -> list:
    """Cache keys with inode and timestamps replaced by which file they name."""
    names = {}
    for label, path in (("source", source), ("target", target)):
        try:
            info = path.lstat()
        except OSError:
            continue
        names[(info.st_dev, info.st_ino)] = label
    rows = []
    for key in keys:
        if len(key) == 7:  # pool identity: dev, ino, size, mtime, ctime, generation, digest
            rows.append((names.get((key[0], key[1]), "other"), key[2], key[5], key[6]))
        else:
            rows.append(("object", key[4], key[6]))
    return sorted(rows)


def _capture_outcome(source: Path, target: Path, known, staged_root: Path):
    pool_files: list[Path] = []
    before = {name: set(getattr(checkpoint, name)) for name in _CACHES}
    try:
        result = ("ok", checkpoint._capture_snapshot_file(source, target, known=known,
                                                           new_pool_files=pool_files))
    except BaseException as error:  # noqa: BLE001 - compared between paths
        result = ("error", type(error).__name__, str(error))
    added = {name: _normalized(set(getattr(checkpoint, name)) - before[name], source, target)
             for name in _CACHES}
    staged = sorted(p.relative_to(staged_root).as_posix() for p in staged_root.rglob("*")
                    if p.is_file()) if staged_root.is_dir() else []
    folders = sorted(p.relative_to(staged_root).as_posix() for p in staged_root.rglob("*")
                     if p.is_dir()) if staged_root.is_dir() else []
    return result, added, [p.name for p in pool_files], staged, folders


def _published_pair(folder: Path):
    """A live pooled file, its pool copy re-linked by a publication (cache now stale for it)."""
    pool_root = folder / "checkpoints" / checkpoint.POOL_DIR
    store = pool_root / "wire"
    source = folder / "run" / "wire" / "0001.json"
    _write(source, b"payload\n" * 64, 1_000_000_000)
    staging = folder / "save" / checkpoint.ARTIFACT_STAGE_DIR
    checkpoint._SAVE.clear()
    checkpoint._SAVE.update(artifact_root=staging, pool_root=pool_root)
    identity, _ = _REAL_CAPTURE(source, store / source.name, new_pool_files=[])
    staged = staging / checkpoint.POOL_DIR / "wire" / source.name
    store.mkdir(parents=True, exist_ok=True)
    os.link(staged, store / source.name)
    staged.unlink()  # what the writer's publication does: link, then drop the staging name
    return source, store / source.name, identity, staging


_RELEARN_CHANGES = [
    None, "source_same_stat", "target_rewritten_same_size", "target_other_size", "target_gone",
    "target_symlink", "target_is_source", "source_stat_moves", "source_gone", "secret_bytes",
    "secret_mid_scan_hit", "secret_mid_scan_miss", "protected_source",
]


def _relearn_case(folder: Path, monkeypatch, change, use_relearn: bool):
    _reset_caches()
    source, target, known, staging = _published_pair(folder)
    if change == "source_same_stat":
        # A rewrite the stat tuple cannot show: forge the cache entry for the rewritten file.
        source.write_bytes(b"PAYLOAD\n" * 64)
        checkpoint._VERIFIED_POOL_IDENTITIES.add(checkpoint._snapshot_file_cache_key(
            source.lstat(), checkpoint._SECRET_GENERATION, known[1]))
    elif change == "target_rewritten_same_size":
        os.chmod(target, 0o600)
        target.write_bytes(b"PAYLOAD\n" * 64)
    elif change == "target_other_size":
        os.chmod(target, 0o600)
        target.write_bytes(b"other\n")
    elif change == "target_gone":
        target.unlink()
    elif change == "target_symlink":
        target.unlink()
        target.symlink_to(source)
    elif change == "target_is_source":
        target.unlink()
        os.link(source, target)
    elif change == "secret_bytes":
        checkpoint._SECRETS.append(b"payload\npayload")  # no generation bump, as tests elsewhere do
    elif change == "protected_source":
        info = source.lstat()
        checkpoint._STATE["protected_home_identity"] = {"key_st_dev": info.st_dev,
                                                       "key_st_ino": info.st_ino}
    elif change in {"secret_mid_scan_hit", "secret_mid_scan_miss"}:
        secret = "payload\npayload" if change.endswith("hit") else "absent-secret-text"
        real = checkpoint._check_registered_secrets
        fired = []

        def registering(data, *args, **kwargs):
            if not fired:
                fired.append(True)
                checkpoint.register_secret(secret)
            return real(data, *args, **kwargs)

        monkeypatch.setattr(checkpoint, "_check_registered_secrets", registering)
    elif change in {"source_stat_moves", "source_gone"}:
        real_lstat = os.lstat
        moved = []

        def moving_lstat(path, *args, **kwargs):
            result = real_lstat(path, *args, **kwargs)
            if os.fspath(path) == os.fspath(source) and not moved:
                moved.append(True)  # right after the capture's own lstat of the live file
                if change == "source_gone":
                    source.unlink()
                else:
                    source.write_bytes(b"payload\n" * 64)
            return result

        monkeypatch.setattr(checkpoint.os, "lstat", moving_lstat)
    monkeypatch.setattr(checkpoint, "_relearn_pooled_target",
                        _REAL_RELEARN if use_relearn else (lambda *a, **k: None))
    try:
        return _capture_outcome(source, target, known, staging)
    finally:
        monkeypatch.setattr(checkpoint.os, "lstat", os.lstat)
        monkeypatch.setattr(checkpoint, "_check_registered_secrets",
                            _REAL_SCAN)


@posix_only
@pytest.mark.parametrize("racy", [0, 2_000_000_000])
@pytest.mark.parametrize("change", _RELEARN_CHANGES)
def test_relearn_matches_the_full_capture(tmp_path, monkeypatch, racy, change):
    """Same result, same cache additions, same staged files, same errors as the full capture."""
    monkeypatch.setattr(checkpoint, "_RACY_WINDOW_NS", racy)
    reference = _relearn_case(tmp_path / "reference", monkeypatch, change, use_relearn=False)
    new = _relearn_case(tmp_path / "new", monkeypatch, change, use_relearn=True)
    assert new == reference


@posix_only
def test_relearn_is_used_only_where_the_full_capture_would_keep_the_pool_copy(tmp_path, monkeypatch):
    source, target, known, staging = _published_pair(tmp_path / "case")
    calls = []
    real = checkpoint._relearn_pooled_target
    monkeypatch.setattr(checkpoint, "_relearn_pooled_target",
                        lambda *a, **k: calls.append(a[0]) or real(*a, **k))
    made = _copies_counter(monkeypatch)
    result, *_ = _capture_outcome(source, target, known, staging)
    assert result == ("ok", (known, False))
    assert calls == [source] and made == []
    # Not for a file the cache has not verified under its current stat (it changed).
    source.write_bytes(b"payload\n" * 64)
    calls.clear()
    _capture_outcome(source, target, known, staging)
    assert calls == []


@posix_only
def test_relearn_is_not_used_where_the_full_capture_would_clone(tmp_path, monkeypatch):
    source, target, known, staging = _published_pair(tmp_path / "case")
    monkeypatch.setattr(checkpoint.sys, "platform", "darwin")
    monkeypatch.setattr(checkpoint, "_clonefile", lambda *_a: False)
    monkeypatch.setattr(checkpoint, "_BIG_FILE", 1)
    calls = []
    monkeypatch.setattr(checkpoint, "_relearn_pooled_target", lambda *a, **k: calls.append(a) or None)
    _capture_outcome(source, target, known, staging)
    assert calls == []


@posix_only
@pytest.mark.parametrize("change", [None, "protected_source", "same_inode", "not_stable",
                                    "other_generation", "size", "secret_path", "empty_digest"])
def test_unchanged_check_is_true_only_where_the_capture_returns_early(tmp_path, monkeypatch, change):
    monkeypatch.setattr(checkpoint, "_RACY_WINDOW_NS", 0)
    source, target, known, _staging = _published_pair(tmp_path / "case")
    checkpoint._capture_snapshot_file(source, target, known=known, new_pool_files=[])  # relearn
    checkpoint._capture_snapshot_file(source, target, known=known, new_pool_files=[])  # stable now
    if change == "protected_source":
        info = source.lstat()
        checkpoint._STATE["protected_home_identity"] = {"key_st_dev": info.st_dev,
                                                       "key_st_ino": info.st_ino}
    elif change == "same_inode":
        target.unlink()
        os.link(source, target)
    elif change == "not_stable":
        checkpoint._STABLE_POOL_IDENTITIES.clear()
    elif change == "other_generation":
        checkpoint._SECRET_GENERATION += 1
    elif change == "size":
        known = (known[0] + 1, known[1])
    elif change == "secret_path":
        checkpoint._SECRETS.append(b"0001.json")
    elif change == "empty_digest":
        known = (known[0], "")
    made = _copies_counter(monkeypatch)
    try:
        fast = checkpoint._pooled_unchanged(os.fspath(source), os.fspath(target), known)
    except BaseException as error:  # noqa: BLE001 - compared below
        fast = (type(error).__name__, str(error))
    try:
        reference = checkpoint._capture_snapshot_file(source, target, known=known, new_pool_files=[])
        early = reference == (known, False) and made == []
    except BaseException as error:  # noqa: BLE001 - compared below
        reference = (type(error).__name__, str(error))
        early = False
    if fast is True:
        assert early
    elif isinstance(fast, tuple):
        assert fast == reference  # the path-text refusal is the capture's own first step
    assert (change is None) == (fast is True)


@posix_only
def test_unchanged_check_uses_the_same_path_text_as_the_capture(tmp_path):
    for parent in (tmp_path / "a", Path("/"), tmp_path / "b c", tmp_path / "é"):
        for name in ("x", "y.json", "été", "a b"):
            assert os.path.join(os.fspath(parent), name) == os.fspath(parent / name)


# --------------------------------------------------------------------------- workspace changes


def _same_clock(run: Path) -> None:
    """Give the file the same mtime in both arms (they run seconds apart); ctime still moves."""
    os.utime(run / "workspace" / "src" / "app.py", ns=(3_100_000_000, 3_100_000_000))


def _shell_write(run: Path) -> None:
    subprocess.run(["/bin/sh", "-c", "printf 'by shell\\n' > src/app.py"],
                   cwd=run / "workspace", check=True)
    _same_clock(run)


def _test_run_write(run: Path) -> None:
    script = "import pathlib; pathlib.Path('src/app.py').write_text('by test run\\n')"
    subprocess.run([sys.executable, "-c", script], cwd=run / "workspace", check=True)
    _same_clock(run)


def _out_of_band_same_size_and_mtime(run: Path) -> None:
    path = run / "workspace" / "src" / "app.py"
    info = path.stat()
    data = path.read_bytes()
    path.write_bytes(bytes(reversed(data)))
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))  # only ctime shows the write


@posix_only
@pytest.mark.parametrize("writer", [_shell_write, _test_run_write, _out_of_band_same_size_and_mtime])
def test_workspace_changes_between_saves_are_captured_like_the_original(tmp_path, monkeypatch, writer):
    def steady(run: Path) -> None:
        _write(run / "workspace" / "src" / "app.py", b"print('steady')\n", 3_000_000_000)

    operations = {1: steady, 4: writer}
    outcomes, _ = _compare(tmp_path, monkeypatch, background=True, operations=operations,
                           workspace=False)
    view = outcomes[3][1]
    live = (tmp_path / "new" / "run" / "workspace" / "src" / "app.py").read_bytes()
    assert view["files"]["run/workspace/src/app.py"][0] == hashlib.sha256(live).hexdigest()


# --------------------------------------------------------------------------- interruption


def _tree_state(folder: Path) -> dict:
    out = {}
    for path in sorted(folder.rglob("*")):
        info = path.lstat()
        out[path.relative_to(folder).as_posix()] = (
            _sha(path) if stat.S_ISREG(info.st_mode) else "dir" if stat.S_ISDIR(info.st_mode) else "other")
    return out


@posix_only
@pytest.mark.parametrize("stop_at", ["source_read", "target_check"])
def test_relearn_stopped_midway_writes_nothing_and_the_next_capture_is_unchanged(
        tmp_path, monkeypatch, stop_at):
    """A stop anywhere inside the relearn leaves the pool and staging as they were (it writes no
    file), and a later full capture of the same state gives the original result."""
    source, target, known, staging = _published_pair(tmp_path / "case")
    pool_before = _tree_state(target.parent.parent)
    staging_files_before = {k: v for k, v in _tree_state(staging).items() if v != "dir"}

    class Stop(BaseException):
        pass

    def stopper(*_args, **_kwargs):
        raise Stop()

    name = "_writer_progress" if stop_at == "source_read" else "_check_snapshot_file"
    original = getattr(checkpoint, name)
    monkeypatch.setattr(checkpoint, name, stopper)
    with pytest.raises(Stop):
        checkpoint._capture_snapshot_file(source, target, known=known, new_pool_files=[])
    monkeypatch.setattr(checkpoint, name, original)
    assert _tree_state(target.parent.parent) == pool_before
    assert {k: v for k, v in _tree_state(staging).items() if v != "dir"} == staging_files_before
    assert checkpoint._capture_snapshot_file(source, target, known=known, new_pool_files=[]) == (
        known, False)
