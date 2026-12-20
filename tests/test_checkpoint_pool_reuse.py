"""Checkpoint pool reuse when a file changes or a cached identity is unreliable."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from stateframe.engine import kernel_checkpoint as ck
from tests import test_checkpoint_pool_walk as pool
from tests.test_checkpoint_pool_walk import _isolated  # noqa: F401 - autouse fixture isolates cache state

pytestmark = pool.posix_only

NAME = "0000.request.json"


def _prime(tmp_path, monkeypatch):
    monkeypatch.setattr(ck, "_RACY_WINDOW_NS", 0)
    run = tmp_path / "run"
    pool._make_run(run)
    for step in range(1, 4):
        pool._save(run, step, True)
    store = run / "checkpoints" / ck.POOL_DIR / "wire"
    known = ck._POOL_KNOWN[str(store)][NAME]
    src = os.path.join(os.fspath(run / "wire"), NAME)
    tgt = os.path.join(os.fspath(store), NAME)
    assert ck._pooled_unchanged(src, tgt, known)
    return run, store, known, src, tgt


def _key(path, known):
    return ck._snapshot_file_cache_key(os.lstat(path), ck._SECRET_GENERATION, known[1])


def test_target_verified_but_not_stable_is_not_accepted(tmp_path, monkeypatch):
    _run, _store, known, src, tgt = _prime(tmp_path, monkeypatch)
    ck._STABLE_POOL_IDENTITIES.discard(_key(tgt, known))
    assert not ck._pooled_unchanged(src, tgt, known)


def test_source_verified_but_not_stable_is_not_accepted(tmp_path, monkeypatch):
    _run, _store, known, src, tgt = _prime(tmp_path, monkeypatch)
    ck._STABLE_POOL_IDENTITIES.discard(_key(src, known))
    assert not ck._pooled_unchanged(src, tgt, known)


def test_pool_copy_sharing_the_live_inode_is_not_accepted(tmp_path, monkeypatch):
    run, store, known, src, tgt = _prime(tmp_path, monkeypatch)
    os.chmod(store, 0o700)
    os.unlink(tgt)
    os.link(src, tgt)  # pool copy is now the live inode
    key = _key(src, known)  # forge both caches as if the shared inode had been verified
    ck._VERIFIED_POOL_IDENTITIES.add(key)
    ck._STABLE_POOL_IDENTITIES.add(key)
    assert not ck._pooled_unchanged(src, tgt, known)
    ck._SAVE.update(
        artifact_root=run / "checkpoints" / ".9999-1.tmp",
        pool_root=run / "checkpoints" / ck.POOL_DIR,
    )
    (run / "checkpoints" / ".9999-1.tmp" / ck.POOL_DIR).mkdir(
        parents=True, exist_ok=True
    )
    with pytest.raises(ck.CheckpointError, match="identity conflict"):
        ck._capture_snapshot_file(Path(src), Path(tgt), known=known, new_pool_files=[])


def test_wrong_known_size_is_not_accepted(tmp_path, monkeypatch):
    _run, _store, known, src, tgt = _prime(tmp_path, monkeypatch)
    wrong = (known[0] + 1, known[1])
    for path in (src, tgt):  # Keep both cache entries populated.
        key = _key(path, known)
        ck._VERIFIED_POOL_IDENTITIES.add(key)
        ck._STABLE_POOL_IDENTITIES.add(key)
    assert not ck._pooled_unchanged(src, tgt, wrong)


def test_protected_key_inode_is_not_accepted(tmp_path, monkeypatch):
    _run, _store, known, src, tgt = _prime(tmp_path, monkeypatch)
    info = os.lstat(src)
    ck._STATE["protected_home_identity"] = {
        "key_st_dev": info.st_dev,
        "key_st_ino": info.st_ino,
    }
    assert not ck._pooled_unchanged(src, tgt, known)
    with pytest.raises(ck.CheckpointError):
        ck._capture_snapshot_file(Path(src), Path(tgt), known=known, new_pool_files=[])


def test_registered_secret_in_path_text_is_refused(tmp_path, monkeypatch):
    _run, _store, known, src, tgt = _prime(tmp_path, monkeypatch)
    ck.register_secret(
        os.path.basename(os.path.dirname(os.path.dirname(src))) + "-pad-pad"
    )  # not in path
    ck._SECRETS.append(NAME.encode() * 2)  # a secret that is a substring of nothing yet
    ck._SECRETS.append(
        os.path.basename(src).encode()
    )  # path text now contains a secret
    ck._SECRET_GENERATION += 1
    with pytest.raises(ck.CheckpointError):
        ck._pooled_unchanged(src, tgt, known)
    with pytest.raises(ck.CheckpointError):
        ck._capture_snapshot_file(Path(src), Path(tgt), known=known, new_pool_files=[])


# ----------------------------------------------------------------------- differential, function level


def _snapshot_caches():
    return (set(ck._VERIFIED_POOL_IDENTITIES), set(ck._STABLE_POOL_IDENTITIES))


def _restore_caches(saved):
    ck._VERIFIED_POOL_IDENTITIES.clear()
    ck._VERIFIED_POOL_IDENTITIES.update(saved[0])
    ck._STABLE_POOL_IDENTITIES.clear()
    ck._STABLE_POOL_IDENTITIES.update(saved[1])


def _outcome(fn):
    try:
        return ("ok", fn())
    except (ck.CheckpointError, OSError) as error:
        return ("err", type(error).__name__, str(error))


def _staged(run):
    root = run / "checkpoints"
    return sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if ".tmp" in p.as_posix() or ".capture-" in p.name
    )


def _both(run, src, tgt, known):
    """New relearn vs the original full capture on the same inputs and state."""
    source, target = Path(src), Path(tgt)
    saved = _snapshot_caches()
    info = os.lstat(src)
    ck._SAVE.update(
        artifact_root=run / "checkpoints" / ".9999-1.tmp",
        pool_root=run / "checkpoints" / ck.POOL_DIR,
    )
    (run / "checkpoints" / ".9999-1.tmp" / ck.POOL_DIR).mkdir(
        parents=True, exist_ok=True
    )
    new = _outcome(lambda: ck._relearn_pooled_target(source, target, info, known))
    new_caches = _snapshot_caches()
    _restore_caches(saved)
    real = ck._relearn_pooled_target
    ck._relearn_pooled_target = lambda *a, **k: None
    try:
        ref = _outcome(
            lambda: ck._capture_snapshot_file(
                source, target, known=known, new_pool_files=[]
            )
        )
    finally:
        ck._relearn_pooled_target = real
    ref_caches = _snapshot_caches()
    return new, ref, new_caches == ref_caches


def _norm(outcome):
    if outcome[0] == "ok":
        return ("ok", outcome[1][0] if isinstance(outcome[1][0], tuple) else outcome[1])
    return outcome


@pytest.mark.parametrize(
    "scenario",
    [
        "live_secret_same_size",
        "live_flipped_same_size",
        "live_shorter",
        "pool_flipped",
        "pool_symlink_to_dup",
        "live_unreadable",
        "pool_unreadable",
        "pool_shorter",
        "unrelated_secret_registered",
        "pool_secret_only",
        "live_secret_at_end",
    ],
)
def test_relearn_equals_full_capture_on_forged_states(tmp_path, monkeypatch, scenario):
    run, store, known, src, tgt = _prime(tmp_path, monkeypatch)
    data = Path(src).read_bytes()
    secret = pool._SECRET_TEXT.encode()
    flip = bytes([data[0] ^ 1]) + data[1:]
    if scenario == "live_secret_same_size":
        Path(src).write_bytes((secret + b"x" * len(data))[: len(data)])
        ck._SECRETS.append(secret)
    elif scenario == "live_secret_at_end":
        Path(src).write_bytes((b"x" * len(data) + secret)[-len(data) :])
        ck._SECRETS.append(secret)
    elif scenario == "live_flipped_same_size":
        Path(src).write_bytes(flip)
    elif scenario == "live_shorter":
        Path(src).write_bytes(data[:-1])
    elif scenario == "pool_flipped":
        os.chmod(tgt, 0o600)
        Path(tgt).write_bytes(flip)
        os.chmod(tgt, 0o400)
    elif scenario == "pool_symlink_to_dup":
        os.chmod(store, 0o700)
        os.unlink(tgt)
        os.symlink(src, tgt)
    elif scenario == "live_unreadable":
        os.chmod(src, 0)
    elif scenario == "pool_unreadable":
        os.chmod(tgt, 0)
    elif scenario == "pool_shorter":
        os.chmod(tgt, 0o600)
        os.truncate(tgt, len(data) - 1)
        os.chmod(tgt, 0o400)
    elif scenario == "unrelated_secret_registered":
        ck._SECRETS.append(secret)
    elif scenario == "pool_secret_only":
        os.chmod(tgt, 0o600)
        Path(tgt).write_bytes((secret + b"x" * len(data))[: len(data)])
        os.chmod(tgt, 0o400)
        ck._SECRETS.append(secret)
    new, ref, same_caches = _both(run, src, tgt, known)
    if os.path.exists(src) and scenario == "live_unreadable":
        os.chmod(src, 0o600)
    if scenario == "pool_unreadable":
        os.chmod(tgt, 0o400)
    # a None from the relearn means "the full capture decides": then nothing else to compare
    if new == ("ok", None):
        return
    assert _norm(new) == _norm(ref), (new, ref)
    assert same_caches


# ----------------------------------------------------------------------- interleavings via the per-block hook


def _hooked(monkeypatch, action):
    fired = []
    real = ck._writer_progress

    def hook():
        if not fired:
            fired.append(1)
            action()
        return real()

    monkeypatch.setattr(ck, "_writer_progress", hook)


def _call_relearn(run, src, tgt, known):
    ck._SAVE.update(
        artifact_root=run / "checkpoints" / ".9999-1.tmp",
        pool_root=run / "checkpoints" / ck.POOL_DIR,
    )
    (run / "checkpoints" / ".9999-1.tmp" / ck.POOL_DIR).mkdir(
        parents=True, exist_ok=True
    )
    return _outcome(
        lambda: ck._relearn_pooled_target(Path(src), Path(tgt), os.lstat(src), known)
    )


def test_live_rewritten_during_the_read_is_refused(tmp_path, monkeypatch):
    run, _store, known, src, tgt = _prime(tmp_path, monkeypatch)
    data = Path(src).read_bytes()
    info = os.lstat(src)

    def action():
        Path(src).write_bytes(bytes([data[0] ^ 1]) + data[1:])
        os.utime(src, ns=(info.st_atime_ns, info.st_mtime_ns))

    _hooked(monkeypatch, action)
    out = _call_relearn(run, src, tgt, known)
    assert out == (
        "err",
        "CheckpointError",
        "run file changed during checkpoint capture",
    )


def test_live_replaced_by_a_new_inode_during_the_read_is_refused(tmp_path, monkeypatch):
    run, _store, known, src, tgt = _prime(tmp_path, monkeypatch)
    data = Path(src).read_bytes()
    info = os.lstat(src)

    def action():
        fresh = src + ".n"
        Path(fresh).write_bytes(data)
        os.utime(fresh, ns=(info.st_atime_ns, info.st_mtime_ns))
        os.replace(fresh, src)

    _hooked(monkeypatch, action)
    out = _call_relearn(run, src, tgt, known)
    assert out == (
        "err",
        "CheckpointError",
        "run file changed during checkpoint capture",
    )


def test_pool_copy_deleted_during_the_read_hands_over(tmp_path, monkeypatch):
    run, store, known, src, tgt = _prime(tmp_path, monkeypatch)

    def action():
        os.chmod(store, 0o700)
        os.unlink(tgt)

    _hooked(monkeypatch, action)
    assert _call_relearn(run, src, tgt, known) == ("ok", None)


def test_pool_copy_made_a_symlink_during_the_read_hands_over(tmp_path, monkeypatch):
    run, store, known, src, tgt = _prime(tmp_path, monkeypatch)

    def action():
        os.chmod(store, 0o700)
        os.unlink(tgt)
        os.symlink(src, tgt)

    _hooked(monkeypatch, action)
    assert _call_relearn(run, src, tgt, known) == ("ok", None)


def test_secret_registered_during_the_read_hands_over(tmp_path, monkeypatch):
    run, _store, known, src, tgt = _prime(tmp_path, monkeypatch)
    _hooked(monkeypatch, lambda: ck.register_secret("unrelated-secret-value-xyz"))
    assert _call_relearn(run, src, tgt, known) == ("ok", None)


def test_secret_in_live_bytes_waits_for_the_stat_checks(tmp_path, monkeypatch):
    run, _store, known, src, tgt = _prime(tmp_path, monkeypatch)
    data = Path(src).read_bytes()
    info = os.lstat(src)
    ck._SECRETS.append(
        data[:12]
    )  # the file's own first bytes are now a secret (no cache bump)

    def action():
        Path(src).write_bytes(bytes([data[0] ^ 1]) + data[1:])
        os.utime(src, ns=(info.st_atime_ns, info.st_mtime_ns))

    _hooked(monkeypatch, action)
    out = _call_relearn(run, src, tgt, known)
    assert out == (
        "err",
        "CheckpointError",
        "run file changed during checkpoint capture",
    )


def test_live_swapped_for_a_symlink_before_open_is_refused_like_the_full_capture(
    tmp_path, monkeypatch
):
    run, _store, known, src, tgt = _prime(tmp_path, monkeypatch)
    real_open = os.open

    def opener(path, *a, **k):
        if os.fspath(path) == src and not os.path.islink(src):
            os.unlink(src)
            os.symlink(tgt, src)
        return real_open(path, *a, **k)

    monkeypatch.setattr(os, "open", opener)
    out = _call_relearn(run, src, tgt, known)
    assert out == (
        "err",
        "CheckpointError",
        "run file could not be captured for checkpoint",
    )


def test_pool_copy_symlinked_to_a_duplicate_pool_file_is_not_accepted(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(ck, "_RACY_WINDOW_NS", 0)
    run = tmp_path / "run"
    pool._make_run(run)
    same = b"duplicate payload\n" * 30
    pool._write(run / "wire" / "dupA.json", same, 1_000_000_100)
    pool._write(run / "wire" / "dupB.json", same, 1_000_000_100)
    for step in range(1, 4):
        pool._save(run, step, True)
    store = run / "checkpoints" / ck.POOL_DIR / "wire"
    known = ck._POOL_KNOWN[str(store)]["dupA.json"]
    src = os.path.join(os.fspath(run / "wire"), "dupA.json")
    tgt = os.path.join(os.fspath(store), "dupA.json")
    assert ck._pooled_unchanged(src, tgt, known)
    other = os.path.join(os.fspath(store), "dupB.json")
    os.chmod(store, 0o700)
    os.unlink(tgt)
    os.symlink(other, tgt)
    assert not ck._pooled_unchanged(src, tgt, known)
