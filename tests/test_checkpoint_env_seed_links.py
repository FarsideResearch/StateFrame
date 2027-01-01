"""A checkpoint shares unchanged environment files with the read-only seed, never with the live run."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import random
import shutil
import sys
from pathlib import Path

import pytest

from stateframe import storage_gc
from stateframe.engine import kernel_checkpoint as checkpoint

KEY = hashlib.sha256(b"seed-links").hexdigest()
pytestmark = pytest.mark.skipif(sys.platform == "darwin", reason="macOS clones instead of linking")


@pytest.fixture(autouse=True)
def _checkpoint_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "state-home"))
    monkeypatch.setenv(checkpoint.LEGACY_DIRECT_ENGINE_ENV, "1")
    monkeypatch.setattr(checkpoint, "_SIGNING_KEY", [b"seed-link-signing-key-0123456789ab"])
    context = {name: {} for name in ("hostfns", "participants", "framecells", "framefuncs", "cvars")}
    state = {"frame": {}, "modules": {}, "classes": {}, "patched": {}, "participants": {},
             "context": [], "random": random.Random(1).getstate()}
    monkeypatch.setattr(checkpoint, "collect", lambda _frame: (dict(state), context))
    monkeypatch.setattr(checkpoint, "dump_to",
                        lambda stream, payload, _ctx, protocol=5: pickle.dump(payload, stream))


@pytest.fixture
def seeded(tmp_path):
    """The shipped ext4 layout: env/ is a private full copy of its seed."""
    seed = tmp_path / "home" / "env-seeds" / KEY
    (seed / "lib" / "pkg").mkdir(parents=True)
    (seed / "seed.json").write_text(json.dumps({"key": KEY}))
    for index in range(12):
        (seed / "lib" / "pkg" / f"m{index}.py").write_bytes(os.urandom(200_000))
    run = tmp_path / "run"
    run.mkdir()
    shutil.copytree(seed, run / "env", ignore=shutil.ignore_patterns("seed.json"))
    (run / "env-seed.json").write_text(json.dumps({"path": str(seed)}))
    return run, seed


def _new_bytes(root: Path, *others: Path) -> int:
    shared = {(i.st_dev, i.st_ino) for other in others for p in other.rglob("*") if p.is_file()
              for i in [p.stat()]}
    found = {(i.st_dev, i.st_ino): i.st_blocks * 512 for p in root.rglob("*") if p.is_file()
             for i in [p.lstat()]}
    return sum(size for inode, size in found.items() if inode not in shared)


def test_an_unchanged_environment_is_not_stored_again(seeded):
    run, seed = seeded
    for step in (1, 2, 3):
        saved = checkpoint.save(None, step, run)
    assert _new_bytes(run / "checkpoints", seed) < 300_000  # the environment holds 2.4 MB
    for path in (run / "env").rglob("*.py"):
        stored = saved / "run" / path.relative_to(run)
        assert stored.samefile(seed / path.relative_to(run / "env"))
        assert not stored.samefile(path)


def test_a_file_the_run_changed_is_stored_and_the_seed_is_untouched(seeded):
    run, seed = seeded
    checkpoint.save(None, 1, run)
    original = (seed / "lib/pkg/m0.py").read_bytes()
    (run / "env/lib/pkg/m0.py").write_bytes(b"patched by the run")
    (run / "env/lib/pkg/new.py").write_bytes(b"installed by the run")
    saved = checkpoint.save(None, 2, run)

    assert (saved / "run/env/lib/pkg/m0.py").read_bytes() == b"patched by the run"
    checkpoint._restore_files(saved, run, checkpoint.validate(saved))
    restored = run / "env/lib/pkg"
    assert (restored / "m0.py").read_bytes() == b"patched by the run"
    assert (restored / "new.py").read_bytes() == b"installed by the run"
    # A restored file is private again: writing to it reaches neither the seed nor the checkpoint.
    for name in ("m1.py", "m2.py"):
        assert not (restored / name).samefile(seed / "lib/pkg" / name)
        (restored / name).write_bytes(b"later")
    assert (seed / "lib/pkg/m0.py").read_bytes() == original
    checkpoint.validate(saved)


def test_a_seed_with_other_bytes_or_a_live_hard_link_is_not_used(seeded):
    run, seed = seeded
    wrong, linked = seed / "lib/pkg/m0.py", run / "env/lib/pkg/m1.py"
    wrong.write_bytes(os.urandom(200_000))  # same size, other content
    linked.unlink()
    os.link(seed / "lib/pkg/m1.py", linked)
    saved = checkpoint.save(None, 1, run)
    assert (saved / "run/env/lib/pkg/m0.py").read_bytes() == (run / "env/lib/pkg/m0.py").read_bytes()
    assert not (saved / "run/env/lib/pkg/m1.py").samefile(linked)
    checkpoint.validate(saved)


def test_a_seed_on_a_filesystem_that_refuses_links_falls_back_to_a_copy(seeded, monkeypatch):
    run, seed = seeded
    real = os.link

    def refuse(source, target, **kwargs):
        if str(source).startswith(str(seed)):
            raise OSError(18, "Invalid cross-device link")
        return real(source, target, **kwargs)

    monkeypatch.setattr(checkpoint.os, "link", refuse)
    saved = checkpoint.save(None, 1, run)
    checkpoint.validate(saved)
    assert not (saved / "run/env/lib/pkg/m0.py").samefile(seed / "lib/pkg/m0.py")


def test_seed_removal_waits_for_the_checkpoint_and_cleanup_keeps_the_seed(seeded):
    run, seed = seeded
    modes = {path: path.stat().st_mode for path in seed.rglob("*")}
    checkpoint.save(None, 1, run)
    with pytest.raises(OSError, match="hard-linked"):
        storage_gc._remove_seed(seed)
    storage_gc.remove_tree(run / "checkpoints")
    assert {path: path.stat().st_mode for path in seed.rglob("*")} == modes
    storage_gc._remove_seed(seed)
    assert not seed.exists()


def test_a_checkpoint_survives_a_seed_deleted_by_hand(seeded):
    run, seed = seeded
    saved = checkpoint.save(None, 1, run)
    expected = {path.name: path.read_bytes() for path in (seed / "lib/pkg").iterdir()}
    shutil.rmtree(seed)
    checkpoint._restore_files(saved, run, checkpoint.validate(saved))
    assert {path.name: path.read_bytes() for path in (run / "env/lib/pkg").iterdir()} == expected


def test_a_seed_file_rewritten_in_place_does_not_reach_later_checkpoints(seeded):
    run, seed = seeded
    checkpoint.save(None, 1, run)
    good = (run / "env/lib/pkg/m0.py").read_bytes()
    (seed / "lib/pkg/m0.py").write_bytes(os.urandom(200_000))  # same inode and size, other bytes

    for step in (2, 3, 4):
        saved = checkpoint.save(None, step, run)
        checkpoint.validate(saved)
        assert (saved / "run/env/lib/pkg/m0.py").read_bytes() == good
        assert (saved / "run/env/lib/pkg/m1.py").samefile(seed / "lib/pkg/m1.py")


@pytest.mark.parametrize("afterwards", ["rebuilt", "removed", "no manifest", "damaged manifest"])
def test_a_damaged_seed_that_is_gone_or_unreadable_does_not_reach_later_checkpoints(seeded, afterwards):
    run, seed = seeded
    checkpoint.save(None, 1, run)
    good = (run / "env/lib/pkg/m0.py").read_bytes()
    (seed / "lib/pkg/m0.py").write_bytes(os.urandom(200_000))  # checkpoint 1 shares this inode
    if afterwards == "no manifest":
        (seed / "seed.json").unlink()
    elif afterwards == "damaged manifest":
        (seed / "seed.json").write_text("{")
    else:
        seed.rename(seed.with_name(f"quarantine-1-{KEY}"))
    if afterwards == "rebuilt":  # other inodes at the same path, published after the damage
        shutil.copytree(run / "env", seed)
        (seed / "seed.json").write_text(json.dumps({"key": KEY}))

    for step in (2, 3, 4):
        saved = checkpoint.save(None, step, run)
        checkpoint.validate(saved)
        assert (saved / "run/env/lib/pkg/m0.py").read_bytes() == good


def test_unchanged_and_run_owned_copies_are_not_hashed_again(seeded, monkeypatch):
    run, _seed = seeded
    (run / "env/lib/pkg/m0.py").write_bytes(b"patched by the run")
    os.utime(run / "env/lib/pkg/m0.py", ns=(1, 1))  # the object store keeps its own times
    checkpoint.save(None, 1, run)
    hashed = []
    real = checkpoint._file_sha256
    monkeypatch.setattr(checkpoint, "_file_sha256",
                        lambda path, **kw: hashed.append(str(path)) or real(path, **kw))
    saved = checkpoint.save(None, 2, run)
    assert not [path for path in hashed if "/checkpoints/" in path and "/run/env/" in path]
    checkpoint.validate(saved)
