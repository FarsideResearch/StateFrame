"""Shared run environment seeds must remain immutable across runs."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from _timeouts import scaled
from stateframe.engine import kernel_env_seed
from stateframe.engine import kernel_run_env
from stateframe.engine.kernel_run_env import create_run_env


def _source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    site = source / "lib/python3.11/site-packages/demo-1.0.dist-info"
    site.mkdir(parents=True)
    (site / "METADATA").write_text("Name: demo\nVersion: 1.0\n")
    (site / "RECORD").write_text("demo.py,,\n")
    package = site.parent / "demo.py"
    package.write_text("value = 1\n")
    # Large binary payloads are the only seed files a run clone hardlinks.
    (site.parent / "native.so").write_bytes(b"\x7fELF" + b"value = 1\n" + bytes(range(256)) * 80)
    (source / "bin").mkdir()
    (source / "bin/python").symlink_to(sys.executable)
    (source / "bin/tool").write_text(f"#!{source}/bin/python\n")
    (source / "pyvenv.cfg").write_text(f"home = {source}\n")
    return source


def test_seed_reuse_and_private_relocation(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    source = _source(tmp_path)
    first = tmp_path / "first"
    second = tmp_path / "second"
    one = kernel_env_seed.clone(source, first, source / "bin/python", None, ())
    two = kernel_env_seed.clone(source, second, source / "bin/python", None, ())
    assert one == two
    assert len(list((tmp_path / "home/env-seeds").glob("[0-9a-f]" * 64))) == 1
    assert (first / "bin/tool").stat().st_ino != (one / "bin/tool").stat().st_ino
    assert (first / "lib/python3.11/site-packages/demo.py").read_text() == "value = 1\n"
    assert json.loads((one / "seed.json").read_text())["files"]


def test_seed_quarantines_tampered_file(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    source = _source(tmp_path)
    seed = kernel_env_seed.clone(source, tmp_path / "first", source / "bin/python", None, ())
    target = seed / "lib/python3.11/site-packages/demo.py"
    target.chmod(0o600)
    target.write_text("corrupt\n")
    events = []
    rebuilt = kernel_env_seed.clone(source, tmp_path / "second", source / "bin/python", None, (),
                                    event=events.append)
    assert rebuilt == seed
    assert target.read_text() == "value = 1\n"
    assert list(seed.parent.glob("quarantine-*"))
    assert events and events[0]["event"] == "env_seed_quarantined"


def test_run_env_quarantine_uses_engine_event_stream(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(kernel_run_env, "_run", lambda *_args, **_kwargs: "pip fixture")
    source = _source(tmp_path)
    first = tmp_path / "first"
    create_run_env(first, source / "bin/python")
    seed = Path(json.loads((first / "env-seed.json").read_text())["path"])
    changed = seed / "lib/python3.11/site-packages/demo.py"
    changed.chmod(0o600)
    changed.write_text("corrupt\n")

    second = tmp_path / "second"
    create_run_env(second, source / "bin/python")
    metadata = json.loads((second / "env-seed.json").read_text())
    assert metadata["events"][0]["event"] == "env_seed_quarantined"
    assert not (second / "checkpoints" / "events.jsonl").exists()


def test_child_emits_run_env_seed_events(tmp_path, capsys):
    from stateframe import _child

    (tmp_path / "env-seed.json").write_text(json.dumps({
        "path": "/seed", "events": [{"event": "env_seed_quarantined", "key": "digest"}]}))
    _child.emit_run_env_events(tmp_path)
    line = capsys.readouterr().out.strip()
    assert line.startswith("[sf] ")
    assert json.loads(line[5:]) == {"kind": "env_seed_quarantined", "key": "digest"}


def test_source_env_edit_changes_seed_key(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    source = _source(tmp_path)
    first = kernel_env_seed.clone(source, tmp_path / "first", source / "bin/python", None, ())
    (source / "lib/python3.11/site-packages/demo.py").write_text("value = 2\n")
    second = kernel_env_seed.clone(source, tmp_path / "second", source / "bin/python", None, ())
    assert first != second
    assert (tmp_path / "second/lib/python3.11/site-packages/demo.py").read_text() == "value = 2\n"


def test_copy_switch_uses_legacy_copy_path(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_ENV_SEED", "copy")
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(kernel_run_env, "_run", lambda *_args, **_kwargs: "pip fixture")
    source = _source(tmp_path)
    run = create_run_env(tmp_path / "run", source / "bin/python")
    assert run.kind == "clone"
    assert (run.bin_dir / "tool").read_text() == f"#!{run.root}/bin/python\n"
    assert not (tmp_path / "run/env-seed.json").exists()
    assert not (tmp_path / "home/env-seeds").exists()


def test_concurrent_seed_builders_publish_one_seed(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    source = _source(tmp_path)
    code = ("import sys; from pathlib import Path; "
            "from stateframe.engine.kernel_env_seed import clone; "
            "source = Path(sys.argv[1]); "
            "clone(source, Path(sys.argv[2]), source / 'bin/python', None, ())")
    processes = [subprocess.Popen([sys.executable, "-c", code, str(source),
                                   str(tmp_path / f"run-{index}")],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for index in range(2)]
    for process in processes:
        stdout, stderr = process.communicate(timeout=scaled(60))
        assert process.returncode == 0, stdout + stderr
    seeds = list((tmp_path / "home/env-seeds").glob("[0-9a-f]" * 64))
    assert len(seeds) == 1
    assert not list(seeds[0].parent.glob(".*.tmp-*"))


def test_seed_preserves_empty_directories_and_directory_symlinks(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    source = _source(tmp_path)
    (source / "lib/empty").mkdir()
    (source / "lib/alias").symlink_to("empty", target_is_directory=True)
    run = tmp_path / "run"
    seed = kernel_env_seed.clone(source, run, source / "bin/python", None, ())
    assert (run / "lib/empty").is_dir()
    assert (run / "lib/alias").is_symlink()
    assert os.readlink(run / "lib/alias") == "empty"
    assert kernel_env_seed.clone(source, tmp_path / "again", source / "bin/python", None, ()) == seed
    assert not list(seed.parent.glob("quarantine-*"))


@pytest.mark.skipif(sys.platform != "linux", reason="inode identity is Linux specific")
def test_clone_never_shares_an_inode_with_the_seed(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(kernel_env_seed, "_reflink", lambda *_args: False)
    source = _source(tmp_path)
    run = tmp_path / "run"
    seed = kernel_env_seed.clone(source, run, source / "bin/python", None, ())
    relative = "lib/python3.11/site-packages/native.so"
    shared = run / relative
    assert shared.stat().st_ino != (seed / relative).stat().st_ino
    original = (seed / relative).read_bytes()
    shared.chmod(0o644)
    shared.write_bytes(b"edited")
    assert (seed / relative).read_bytes() == original
    assert kernel_env_seed._valid(seed, seed.name)


@pytest.mark.skipif(sys.platform != "linux", reason="hardlink fallback is Linux specific")
@pytest.mark.parametrize("workspace_objects", ["on", "off"])
def test_provisioned_env_is_a_private_copy_with_or_without_object_checkpoints(tmp_path, monkeypatch, workspace_objects):
    from stateframe import shell_host
    from stateframe.engine.kernel_tool_settings import ToolSettings
    from stateframe.runner import RunOptions

    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("STATEFRAME_ENV_SEED", "auto")
    monkeypatch.setattr(kernel_env_seed, "_reflink", lambda *_args: False)
    monkeypatch.setattr(kernel_run_env, "_run", lambda *_args, **_kwargs: "pip fixture")
    monkeypatch.setattr(shell_host, "path_authority", lambda: ([], []))

    source = _source(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()
    run = tmp_path / "run"
    options = RunOptions(repo, "test", None, tool_settings=ToolSettings())
    options._test_python = str(source / "bin/python")
    spec = {"repo": str(repo), "capabilities": {}, "environment": {}}
    if workspace_objects == "on":
        spec["environment"]["STATEFRAME_WORKSPACE_OBJECTS"] = "on"

    shell_host.provision(options, run, spec)

    seed = Path(json.loads((run / "env-seed.json").read_text())["path"])
    relative = "lib/python3.11/site-packages/native.so"
    package = run / "env" / relative
    assert not package.samefile(seed / relative)
    assert package.stat().st_nlink == 1
    replacement = package.with_name("replacement")
    replacement.write_text("value = 2\n")
    replacement.replace(package)
    assert b"value = 1" in (seed / relative).read_bytes()


@pytest.mark.host_sandbox
def test_run_env_relocates_script_shebang_from_seed(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    source = tmp_path / "source"
    subprocess.run([sys.executable, "-m", "venv", str(source)], check=True)
    run = create_run_env(tmp_path / "run", source / "bin/python")
    script = run.bin_dir / "pip"
    head = script.read_bytes().splitlines()[:2]
    # pip writes a /bin/sh exec launcher instead of a direct shebang when the path is too long.
    launcher = head[1] if head[0] == b"#!/bin/sh" else head[0][2:]
    assert os.fsencode(str(run.bin_dir)) + b"/python" in launcher
    assert os.fsencode(str(source)) not in b"\n".join(head)
    assert (tmp_path / "run/env-seed.json").is_file()


def test_clone_across_filesystems_copies_instead_of_linking(tmp_path, monkeypatch):
    """A seed store on another filesystem (EXDEV) still yields a private, complete run env."""
    import errno

    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(kernel_env_seed, "_reflink", lambda source, target: False)

    def cross_device(source, target, *args, **kwargs):
        raise OSError(errno.EXDEV, "Invalid cross-device link", str(source), None, str(target))

    monkeypatch.setattr(kernel_env_seed.os, "link", cross_device)
    source = _source(tmp_path)
    run = tmp_path / "run"
    seed = kernel_env_seed.clone(source, run, source / "bin/python", None, ())
    module = run / "lib/python3.11/site-packages/demo.py"
    assert module.read_text() == "value = 1\n"
    assert module.stat().st_ino != (seed / "lib/python3.11/site-packages/demo.py").stat().st_ino


def test_source_digest_is_framed_and_sees_content_mode_links_and_names(tmp_path):
    root = tmp_path / "src"
    (root / "lib").mkdir(parents=True)
    (root / "lib/a.py").write_text("a")
    (root / "lib/a.py").chmod(0o644)
    (root / "bin").mkdir()
    # Link targets are digest data only (never executed); kept off /usr/bin so the portable-executables guard stays quiet.
    (root / "bin/python").symlink_to("/opt/seed-target/python3")
    seen = {kernel_env_seed._source_digest(root)}
    for change in (lambda: (root / "lib/a.py").write_text("b"),
                   lambda: (root / "lib/a.py").chmod(0o600),
                   lambda: ((root / "bin/python").unlink(), (root / "bin/python").symlink_to("/opt/seed-target/python")),
                   lambda: (root / "lib/a.py").rename(root / "lib/b.py"),
                   # Shifting bytes between a name and its content must not collide (framed entries).
                   lambda: (root / "lib/ab").write_text("")):
        change()
        seen.add(kernel_env_seed._source_digest(root))
    assert len(seen) == 6


def test_second_clone_skips_source_digest_and_keys_identically(tmp_path, monkeypatch):
    source = _source(tmp_path)
    calls = []
    real = kernel_env_seed._source_digest
    monkeypatch.setattr(kernel_env_seed, "_source_digest",
                        lambda root: calls.append(root) or real(root))
    first = kernel_env_seed.clone(source, tmp_path / "run1", source / "bin/python", None, ())
    after_first = len(calls)
    assert after_first >= 1
    # Seed already built: the second run must not walk the source again.
    second = kernel_env_seed.clone(source, tmp_path / "run2", source / "bin/python", None, ())
    assert len(calls) == after_first
    assert second == first
    assert (second / "seed.json").read_bytes() == (first / "seed.json").read_bytes()


def test_source_digest_cache_recomputes_when_a_file_changes(tmp_path, monkeypatch):
    source = _source(tmp_path)
    cache = tmp_path / "cache" / "digest.json"
    calls = []
    real = kernel_env_seed._source_digest
    monkeypatch.setattr(kernel_env_seed, "_source_digest",
                        lambda root: calls.append(root) or real(root))
    before = kernel_env_seed._cached_source_digest(source, cache)
    assert kernel_env_seed._cached_source_digest(source, cache) == before
    assert len(calls) == 1
    module = source / "lib/python3.11/site-packages/demo.py"
    module.write_text("value = 2\n")
    after = kernel_env_seed._cached_source_digest(source, cache)
    assert len(calls) == 2 and after != before
    # Same-size edit is still seen (mtime/ctime move).
    module.write_text("value = 3\n")
    assert kernel_env_seed._cached_source_digest(source, cache) != after
    assert len(calls) == 3
    assert not list(cache.parent.glob("*.tmp"))


def test_tilde_seed_root_without_a_home_is_rejected_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.setattr(kernel_env_seed.os, "getuid", lambda: 2**31 - 5)
    monkeypatch.setenv(kernel_env_seed.SEED_ROOT_VARIABLE, "~/seeds")
    events = []
    assert kernel_env_seed.store_for(tmp_path, events.append) == tmp_path / "env-seeds"
    assert events and events[0]["event"] == "env_seed_root_rejected"


def test_scratch_sweep_tilde_seed_root_without_a_home_does_not_crash(tmp_path, monkeypatch):
    from stateframe import scratch_sweep
    monkeypatch.setenv(kernel_env_seed.SEED_ROOT_VARIABLE, "~/seeds")
    monkeypatch.setenv("HOME", "")
    with pytest.raises(RuntimeError, match="home directory"):
        scratch_sweep.sweep_scratch([tmp_path], home=tmp_path / "h", printer=lambda _line: None)
