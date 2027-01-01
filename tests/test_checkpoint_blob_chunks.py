"""Journal blobs are checkpointed as signed append-only chunks, not as one private file each."""
from __future__ import annotations

import hashlib
import json
import lzma
import pickle
import random
import shutil
import zlib
from pathlib import Path

import pytest

from _checkpoint_chunks import decoded_bytes
from _journal import write_journal_bytes
from stateframe.engine import kernel_checkpoint as checkpoint
from stateframe.engine.kernel_measurement import _read_journal_blob, canonical_bytes

STORE = "worker/measurement-runs/fixture/blobs"
SECRET = "late-registered-secret-0123456789"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setenv(checkpoint.LEGACY_DIRECT_ENGINE_ENV, "1")
    monkeypatch.setenv(checkpoint._PUBLICATION_SWITCH, "off")
    monkeypatch.setenv(checkpoint.KEEP_ENV, "2")
    monkeypatch.setattr(checkpoint, "_SIGNING_KEY", [b"blob-chunk-test-signing-key-012345"])
    monkeypatch.setattr(checkpoint, "_PRODUCT_HOST", True)
    monkeypatch.setattr(checkpoint, "_HOST_IDENTITY_BOUND", False)
    monkeypatch.setattr(checkpoint, "_FINGERPRINT", None)
    monkeypatch.setattr(checkpoint, "_SECRETS", [])
    monkeypatch.setattr(checkpoint, "_SECRET_GENERATION", 0)
    for name in ("_VERIFIED_POOL_IDENTITIES", "_STABLE_POOL_IDENTITIES", "_VERIFIED_OBJECTS"):
        monkeypatch.setattr(checkpoint, name, set())
    for name in ("_POOL_KNOWN", "_DIGEST_MEMO", "_STATE", "_SAVE", "_JOURNAL_SCAN_STATE",
                 "_META_SEQ_MEMO", "_BLOB_CHUNK_NAMES"):
        monkeypatch.setattr(checkpoint, name, {})
    monkeypatch.setattr(checkpoint, "_PATH_SCAN_CLEAN", ((), checkpoint._CleanPathMemo()))
    context = {name: {} for name in ("hostfns", "participants", "framecells", "framefuncs", "cvars")}
    state = {"frame": {}, "modules": {}, "classes": {}, "patched": {}, "participants": {},
             "context": [], "random": random.Random(7).getstate()}
    monkeypatch.setattr(checkpoint, "collect", lambda _frame: (dict(state), context))
    monkeypatch.setattr(checkpoint, "dump_to",
                        lambda stream, payload, _ctx, protocol=5: pickle.dump(payload, stream))


def _add(run: Path, *values: object) -> dict[str, bytes]:
    """Store values the way the journal does, plus one journal row naming them."""
    folder = run / STORE
    folder.mkdir(parents=True, exist_ok=True)
    added = {}
    for value in values:
        data = canonical_bytes(value)
        digest = hashlib.sha256(data).hexdigest()
        (folder / f"{digest}.zlib").write_bytes(zlib.compress(data, 6))
        added[digest] = data
    write_journal_bytes(folder.parent / "events.jsonl", json.dumps(sorted(added)).encode() + b"\n", append=True)
    return added


def _live(run: Path) -> dict[str, bytes]:
    folder = run / STORE
    return {path.stem: _read_journal_blob(folder.parent / "events.jsonl", path.stem)
            for path in sorted(folder.iterdir())}


def _chunks(run: Path) -> list[Path]:
    return sorted((run / "checkpoints" / checkpoint.CACHE_DIR).glob("blobs-*"))


def test_each_save_adds_one_chunk_and_every_checkpoint_restores_its_own_blobs(tmp_path):
    run = tmp_path / "run"
    first = _add(run, *[f"first {n} " * 900 for n in range(40)])
    one = checkpoint.save(None, 1, run)
    second = _add(run, *[f"second {n} " * 900 for n in range(40)])
    two = checkpoint.save(None, 2, run)

    assert len(_chunks(run)) == 2
    assert not list((run / "checkpoints" / checkpoint.POOL_DIR).rglob("*.zlib"))
    meta = json.loads((two / checkpoint.META_FILE).read_text())
    assert [row[1:3] for row in meta["file_chunks"][STORE]] == [[0, 40], [40, 80]]
    assert not any(key.startswith(STORE) for key in (*meta["pool_sha256"], *meta["file_mtime_ns"]))

    later = _add(run, "written after the last checkpoint " * 200)
    for saved, expected in ((two, first | second), (one, first)):
        copy = tmp_path / f"resumed-{saved.name}"
        shutil.copytree(run, copy)
        saved = copy / "checkpoints" / saved.name
        checkpoint._restore_files(saved, copy, checkpoint.validate(saved))
        assert _live(copy) == expected
        assert not set(later) & set(_live(copy))
        assert all(path.stat().st_mode & 0o777 == 0o600 for path in (copy / STORE).iterdir())


def test_chunks_cost_far_less_than_a_private_file_per_blob(tmp_path):
    run = tmp_path / "run"
    rng = random.Random(3)
    for step in range(1, 6):
        _add(run, *[{"step": step, "n": n, "rows": [rng.random() for _ in range(3)], "text": "shared line\n" * 400}
                    for n in range(60)])
        checkpoint.save(None, step, run)
    live = sum(path.stat().st_blocks * 512 for path in (run / STORE).iterdir())
    assert sum(path.stat().st_blocks * 512 for path in _chunks(run)) < live / 10


def test_a_new_process_continues_the_same_chunks_without_storing_blobs_twice(tmp_path):
    run = tmp_path / "run"
    first = _add(run, "a" * 5000, "b" * 5000)
    checkpoint.save(None, 1, run)
    checkpoint._BLOB_CHUNK_NAMES.clear()
    checkpoint._STATE.clear()
    checkpoint.save(None, 2, run)
    assert len(_chunks(run)) == 1, "nothing new: no chunk"
    second = _add(run, "c" * 5000)
    saved = checkpoint.save(None, 3, run)
    rows = json.loads((saved / checkpoint.META_FILE).read_text())["file_chunks"][STORE]
    assert [row[1:3] for row in rows] == [[0, 2], [2, 3]]
    checkpoint._restore_files(saved, run, checkpoint.validate(saved))
    assert _live(run) == first | second


def test_a_damaged_or_missing_chunk_is_refused(tmp_path):
    run = tmp_path / "run"
    _add(run, "a" * 5000)
    saved = checkpoint.save(None, 1, run)
    chunk, = _chunks(run)
    data = bytearray(chunk.read_bytes())
    data[len(data) // 2] ^= 1
    chunk.write_bytes(data)
    with pytest.raises(checkpoint.CheckpointError, match="checksum mismatch"):
        checkpoint.validate(saved)
    chunk.unlink()
    with pytest.raises(checkpoint.CheckpointError, match="missing"):
        checkpoint.validate(saved)


def test_a_secret_in_a_new_blob_is_refused(tmp_path):
    run = tmp_path / "run"
    checkpoint.register_secret(SECRET)
    _add(run, "x" * 5000 + SECRET)
    with pytest.raises(checkpoint.CheckpointError, match="registered secret"):
        checkpoint.save(None, 1, run)
    assert not _chunks(run)


def test_a_secret_registered_later_is_found_in_blobs_saved_earlier(tmp_path):
    run = tmp_path / "run"
    _add(run, "x" * 5000 + SECRET)
    checkpoint.save(None, 1, run)
    checkpoint.register_secret(SECRET)
    _add(run, "harmless " * 900)
    with pytest.raises(checkpoint.CheckpointError, match="registered secret"):
        checkpoint.save(None, 2, run)


@pytest.mark.parametrize("name", [".blob-leftover", "pack-0001.sfpk", "note.zlib"])
def test_a_folder_with_other_files_keeps_using_the_file_pool(tmp_path, name):
    run = tmp_path / "run"
    blobs = _add(run, "a" * 5000)
    (run / STORE / name).write_bytes(b"other")
    saved = checkpoint.save(None, 1, run)
    assert not _chunks(run)
    checkpoint._restore_files(saved, run, checkpoint.validate(saved))
    assert (run / STORE / name).read_bytes() == b"other"
    assert all((run / STORE / f"{digest}.zlib").is_file() for digest in blobs)


def test_an_unreadable_blob_fails_the_save_and_keeps_the_last_checkpoint(tmp_path):
    run = tmp_path / "run"
    first = _add(run, "a" * 5000)
    saved = checkpoint.save(None, 1, run)
    (run / STORE / f"{'0' * 64}.zlib").write_bytes(b"not zlib")
    with pytest.raises(checkpoint.CheckpointError, match="could not be captured"):
        checkpoint.save(None, 2, run)
    assert checkpoint.latest(run) == saved
    checkpoint._restore_files(saved, run, checkpoint.validate(saved))
    assert _live(run) == first


@pytest.mark.parametrize("damage", ["missing", "changed"])
def test_a_damaged_older_chunk_is_rebuilt_from_the_live_blobs(tmp_path, damage):
    run = tmp_path / "run"
    first = _add(run, "a" * 5000)
    checkpoint.save(None, 1, run)
    second = _add(run, "b" * 5000)
    checkpoint.save(None, 2, run)
    chunk = _chunks(run)[-1]
    if damage == "missing":
        chunk.unlink()
    else:
        chunk.write_bytes(b"damaged")
    third = _add(run, "c" * 5000)
    saved = checkpoint.save(None, 3, run)
    checkpoint._restore_files(saved, run, checkpoint.validate(saved))
    assert _live(run) == first | second | third


def test_a_save_after_an_older_restore_does_not_bring_back_later_blobs(tmp_path):
    run = tmp_path / "run"
    first = _add(run, "a" * 5000)
    older = checkpoint.save(None, 1, run)
    abandoned = _add(run, "abandoned " * 900)
    checkpoint.save(None, 2, run)  # stays the newest checkpoint
    checkpoint._restore_files(older, run, checkpoint.validate(older))
    shutil.rmtree(run / "checkpoints" / next(p.name for p in (run / "checkpoints").glob("setup-discard.*")))
    checkpoint._BLOB_CHUNK_NAMES.clear()
    second = _add(run, "b" * 5000)
    saved = checkpoint.save(None, 3, run)
    checkpoint._restore_files(saved, run, checkpoint.validate(saved))
    assert _live(run) == first | second
    assert not set(abandoned) & set(_live(run))


def test_a_secret_that_matches_a_saved_blob_name_is_refused(tmp_path):
    run = tmp_path / "run"
    digest, = _add(run, "a" * 5000)
    checkpoint.save(None, 1, run)
    checkpoint.register_secret(digest[-20:])
    with pytest.raises(checkpoint.CheckpointError, match="registered secret"):
        checkpoint.save(None, 2, run)


def test_pool_copies_are_freed_once_blobs_are_saved_as_chunks_again(tmp_path):
    run = tmp_path / "run"
    _add(run, *[f"blob {n}" for n in range(20)])
    stray = run / STORE / ".blob-interrupted"
    stray.write_bytes(b"partial")
    pooled = checkpoint.save(None, 1, run)
    pool = run / "checkpoints" / checkpoint.POOL_DIR
    assert len(list(pool.rglob("*.zlib"))) == 20
    stray.unlink()

    checkpoint.save(None, 2, run)
    assert len(list(pool.rglob("*.zlib"))) == 20  # checkpoint 1 is still kept and needs them
    checkpoint.validate(pooled)
    saved = checkpoint.save(None, 3, run)
    assert not list(pool.rglob("*.zlib"))
    expected = _live(run)
    shutil.rmtree(run / "worker")
    checkpoint._restore_files(saved, run, checkpoint.validate(saved))
    assert _live(run) == expected


def test_the_shared_test_decoder_finds_a_secret_planted_in_a_saved_chunk(tmp_path):
    """Checks for secrets in other tests rely on this decoder, so it must never skip or miss an xz chunk."""
    run = tmp_path / "run"
    _add(run, *[f"ordinary {n} " * 900 for n in range(20)], f"before {SECRET} after " * 300)
    checkpoint.save(None, 1, run)  # SECRET is not registered, so the save accepts it
    [chunk] = _chunks(run)
    stored = chunk.read_bytes()
    assert SECRET.encode() not in stored, "the planted secret is readable without decoding"
    assert SECRET.encode() in decoded_bytes(stored)
    with pytest.raises((EOFError, lzma.LZMAError)):
        decoded_bytes(stored[:len(stored) // 2])
