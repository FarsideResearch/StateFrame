"""The host writes the installed engine package's missing bytecode once; the engine child keeps -B.

Covers engine_bytecode.ensure (missing, current, stale, read-only, not owned, disabled, pycache prefix,
other interpreter, source checkout, syntax errors, locked or shared subdirectories, symlinked
__pycache__ and subpackages, full disk, single CPU, concurrent launches, timeouts, interrupts, orphaned
workers) and the drive() wiring (called before the child starts, child flags unchanged, notice on stderr).
"""
from __future__ import annotations

import errno
import importlib.util
import json
import marshal
import os
from pathlib import Path
import py_compile
import signal
import stat
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from fixtures.process_signals import record_identity, signal_run_owned, signal_run_verified
from stateframe import engine_bytecode, runner

TAG = sys.implementation.cache_tag
MODULES = {
    "__init__.py": "",
    "alpha.py": "VALUE = 1\n",
    "beta.py": "import os\nNAME = 'beta'\n",
    "engine/__init__.py": "",
    "engine/kernel_one.py": "def f():\n    return 41 + 1\n",
    "engine/probes/__init__.py": "",
    "engine/probes/deep.py": "X = [i for i in range(3)]\n",
}
NOT_ROOT = pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")


def _install(root: Path, modules: dict[str, str] = MODULES) -> tuple[Path, set[Path]]:
    """A fake site-packages directory holding a ``stateframe`` package without bytecode."""
    site_dir = root / "site-packages"
    package = site_dir / "stateframe"
    for name, text in modules.items():
        path = package / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    for directory in [package, *package.rglob("*")]:
        if directory.is_dir():
            directory.chmod(0o755)
    return package.resolve(), {site_dir.resolve()}


def _many(count: int, line: str = "V = {i}\n", repeat: int = 1) -> dict[str, str]:
    return {"__init__.py": "", **{f"m{i:03d}.py": line.format(i=i) * repeat for i in range(count)}}


def _pyc(source: Path) -> Path:
    return Path(engine_bytecode.child_cache_path(str(source), TAG))


def _flags(source: Path) -> int:
    return int.from_bytes(_pyc(source).read_bytes()[4:8], "little")


def _valid(source: Path) -> bool:
    """A checked-hash pyc for exactly this source, loadable by marshal."""
    data = _pyc(source).read_bytes()
    marshal.loads(data[16:])
    return (data[:4] == importlib.util.MAGIC_NUMBER and _flags(source) == 0b11
            and data[8:16] == importlib.util.source_hash(source.read_bytes()))


def _sources(package: Path) -> list[Path]:
    return sorted(p for p in package.rglob("*.py") if "__pycache__" not in p.parts)


def _tree(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*")}


def _ensure(package, sites, **kwargs):
    return engine_bytecode.ensure(sys.executable, package=package, sites=sites, **kwargs)


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    monkeypatch.setattr(engine_bytecode, "_noticed", False)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    monkeypatch.setattr(sys, "pycache_prefix", None)
    monkeypatch.setattr(engine_bytecode, "cpu_count", lambda: 4)
    monkeypatch.setattr(engine_bytecode, "_SPACE_MARGIN", 0)


@pytest.fixture
def spawned(monkeypatch):
    """Record every compile worker process."""
    workers = []
    real = subprocess.Popen

    class Recording(real):
        def __init__(self, args, *rest, **kwargs):
            super().__init__(args, *rest, **kwargs)
            if "-c" in args and args[args.index("-c") + 1] == engine_bytecode._WORKER:
                workers.append(self)

    monkeypatch.setattr(engine_bytecode.subprocess, "Popen", Recording)
    return workers


# ---- writing ---------------------------------------------------------------------------------------

def test_missing_bytecode_is_compiled_as_checked_hash(tmp_path, spawned):
    package, sites = _install(tmp_path, _many(200, repeat=800))
    outcome = _ensure(package, sites)
    assert (outcome.status, outcome.total, outcome.stale, outcome.notice) == ("compiled", 201, 201, None)
    assert sum(source.stat().st_size for source in _sources(package)) > engine_bytecode._IN_PROCESS_BYTES
    assert all(_valid(source) for source in _sources(package))
    assert spawned and all(worker.returncode == 0 for worker in spawned)
    # The pycs hold what Python's own compiler produces, and use the source's mode plus owner write.
    for source in _sources(package):
        code = compile(source.read_bytes(), str(source), "exec", dont_inherit=True)
        assert marshal.loads(_pyc(source).read_bytes()[16:]).co_code == code.co_code
        assert _pyc(source).stat().st_mode & 0o200


def test_small_package_is_written_in_process_without_workers(tmp_path, spawned):
    package, sites = _install(tmp_path)
    assert _ensure(package, sites).status == "compiled"
    assert all(_valid(source) for source in _sources(package))


def test_second_launch_finds_everything_current_and_spawns_nothing(tmp_path, spawned):
    package, sites = _install(tmp_path, _many(200, repeat=800))
    _ensure(package, sites)
    before = {p: p.stat().st_mtime_ns for p in package.rglob("*.pyc")}
    spawned.clear()
    outcome = _ensure(package, sites)
    assert (outcome.status, outcome.stale) == ("current", 0)
    assert spawned == []
    assert {p: p.stat().st_mtime_ns for p in package.rglob("*.pyc")} == before


def test_child_reads_the_bytecode_under_dash_b(tmp_path):
    package, sites = _install(tmp_path)
    _ensure(package, sites)
    probe = ("import stateframe.alpha as a, stateframe.engine.kernel_one as k;"
             "print(a.__spec__.cached, a.VALUE, k.f())")
    done = subprocess.run([sys.executable, "-I", "-B", "-c", f"import sys; sys.path.insert(0, {str(package.parent)!r});"
                           + probe], capture_output=True, text=True, check=True)
    cached, value, result = done.stdout.split()
    assert Path(cached) == _pyc(package / "alpha.py") and (value, result) == ("1", "42")


def test_stale_bytecode_is_never_executed_even_with_identical_size_and_mtime(tmp_path):
    """The failure mode of timestamp pycs: same size, same mtime, new content. Hash pycs catch it."""
    package, sites = _install(tmp_path)
    _ensure(package, sites)
    source = package / "alpha.py"
    stamp = source.stat()
    source.write_text("VALUE = 7\n", encoding="utf-8")
    os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert source.stat().st_size == stamp.st_size
    done = subprocess.run([sys.executable, "-I", "-B", "-c",
                           f"import sys; sys.path.insert(0, {str(package.parent)!r}); import stateframe.alpha as a;"
                           "print(a.VALUE)"], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "7"


def test_valid_timestamp_bytecode_is_kept_and_a_changed_package_is_refreshed(tmp_path, spawned):
    package, sites = _install(tmp_path)
    for source in _sources(package):
        py_compile.compile(str(source), doraise=True, optimize=0,
                           invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    assert (_ensure(package, sites).status, spawned) == ("current", [])
    (package / "beta.py").write_text("import os\nNAME = 'beta, longer'\n", encoding="utf-8")
    outcome = _ensure(package, sites)
    assert (outcome.status, outcome.stale) == ("compiled", 1)
    assert _valid(package / "beta.py")


def test_mismatched_unchecked_hash_bytecode_is_replaced_and_never_written(tmp_path):
    package, sites = _install(tmp_path)
    source = package / "alpha.py"
    py_compile.compile(str(source), doraise=True, optimize=0,
                       invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    source.write_text("VALUE = 9\n", encoding="utf-8")
    os.utime(source, ns=(0, 0))  # older than the pyc: only the hash comparison can tell
    _ensure(package, sites)
    assert {_flags(s) for s in _sources(package)} == {0b11}
    assert _valid(source)


# ---- when not to write -----------------------------------------------------------------------------

def test_one_small_stale_file_is_written_in_process(tmp_path, spawned):
    package, sites = _install(tmp_path, _many(40))
    _ensure(package, sites)
    _pyc(package / "m003.py").unlink()
    spawned.clear()
    outcome = _ensure(package, sites)
    assert (outcome.status, outcome.stale, spawned) == ("compiled", 1, [])
    assert _valid(package / "m003.py")


def test_large_stale_minority_by_bytes_is_compiled(tmp_path, spawned):
    """Few files but most of the bytes (the round-2 case): compiled, once."""
    modules = {**_many(200), **{f"big{i}.py": f"B{i} = 1\n" * 40_000 for i in range(5)}}
    package, sites = _install(tmp_path, modules)
    _ensure(package, sites)
    for i in range(5):
        _pyc(package / f"big{i}.py").unlink()
    spawned.clear()
    outcome = _ensure(package, sites)
    assert (outcome.status, outcome.stale) == ("compiled", 5) and spawned
    assert all(_valid(package / f"big{i}.py") for i in range(5))
    spawned.clear()
    assert (_ensure(package, sites).status, spawned) == ("current", [])


def _import_error(package: Path, module: str) -> str:
    done = subprocess.run([sys.executable, "-I", "-B", "-c",
                           f"import sys; sys.path.insert(0, {str(package.parent)!r}); import stateframe.{module}"],
                          capture_output=True, text=True)
    return done.stderr


def test_syntax_error_gets_a_marker_and_is_never_retried(tmp_path, spawned):
    package, sites = _install(tmp_path, {**_many(200), "broken.py": "def f(:\n"})
    expected = _import_error(package, "broken")
    assert "SyntaxError" in expected
    assert _ensure(package, sites).status == "compiled"
    assert all(_valid(s) for s in _sources(package) if s.name != "broken.py")
    assert _pyc(package / "broken.py").read_bytes()[:4] == b"SFNC"
    # The import system ignores the marker: same error, same text, as with an empty slot.
    assert _import_error(package, "broken") == expected
    spawned.clear()
    again = _ensure(package, sites)
    assert (again.status, again.stale, spawned) == ("current", 0, [])


def test_marker_is_retried_once_the_source_is_fixed(tmp_path):
    package, sites = _install(tmp_path, {**_many(30), "broken.py": "def f(:\n"})
    _ensure(package, sites)
    (package / "broken.py").write_text("def f():\n    return 3\n", encoding="utf-8")
    outcome = _ensure(package, sites)
    assert (outcome.status, outcome.stale) == ("compiled", 1)
    assert _valid(package / "broken.py")


def test_canary_skips_sources_that_do_not_compile(tmp_path):
    modules = {"__init__.py": "", "a.py": "(\n", "b.py": "def(\n", "c.py": "V = 1\n" * 3}
    package, sites = _install(tmp_path, modules)
    assert _ensure(package, sites).status == "compiled"
    assert _valid(package / "c.py") and _valid(package / "__init__.py")
    assert _pyc(package / "a.py").read_bytes()[:4] == b"SFNC" == _pyc(package / "b.py").read_bytes()[:4]


@pytest.mark.parametrize("total_inodes", [10_000_000, 0])
def test_inode_gate(tmp_path, monkeypatch, spawned, total_inodes):
    """Few free inodes: skip. A filesystem reporting 0 inodes (unknown, e.g. btrfs): no inode limit."""
    package, sites = _install(tmp_path)
    real = os.statvfs

    def statvfs(path):
        info = real(path)
        fields = {name: getattr(info, name) for name in dir(info) if name.startswith("f_")}
        fields.update(f_files=total_inodes, f_favail=50, f_ffree=50)
        return SimpleNamespace(**fields)

    monkeypatch.setattr(engine_bytecode.os, "statvfs", statvfs)
    outcome = _ensure(package, sites)
    assert outcome.status == ("low-space" if total_inodes else "compiled")


@NOT_ROOT
def test_read_only_install_is_left_alone_with_one_notice(tmp_path, spawned):
    package, sites = _install(tmp_path)
    before = _tree(tmp_path)
    package.chmod(0o555)
    try:
        first = _ensure(package, sites)
        second = _ensure(package, sites)
    finally:
        package.chmod(0o755)
    assert (first.status, first.stale, first.total) == ("not-writable", 7, 7)
    assert "7 of 7" in first.notice and "is not writable" in first.notice
    assert f"as the directory's owner where it is writable: {sys.executable} -m compileall -q {package}" in first.notice
    assert "—" not in first.notice
    assert (second.status, second.notice) == ("not-writable", None)
    assert spawned == [] and _tree(tmp_path) == before


def test_install_owned_by_another_user_gets_its_own_reason(tmp_path, monkeypatch, spawned):
    package, sites = _install(tmp_path)
    before = _tree(tmp_path)
    monkeypatch.setattr(engine_bytecode.os, "geteuid", lambda: os.stat(package).st_uid + 1)
    outcome = _ensure(package, sites)
    assert outcome.status == "not-owned" and "belongs to another user" in outcome.notice
    assert spawned == [] and _tree(tmp_path) == before


@pytest.mark.parametrize("setting", ["dont_write_bytecode", "pycache_prefix"])
def test_user_choices_are_respected_silently(tmp_path, monkeypatch, spawned, setting):
    package, sites = _install(tmp_path)
    before = _tree(tmp_path)
    monkeypatch.setattr(sys, setting, True if setting == "dont_write_bytecode" else str(tmp_path / "prefix"))
    first, second = _ensure(package, sites), _ensure(package, sites)
    assert (first.status, first.notice, second.notice) == ("disabled", None, None)
    assert spawned == [] and _tree(tmp_path) == before


def test_pycache_prefix_in_the_environment_writes_nothing(tmp_path):
    """End to end: a host started with PYTHONPYCACHEPREFIX never compiles the package."""
    package, _sites = _install(tmp_path)
    before = _tree(tmp_path)
    script = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]);"
              "from stateframe import engine_bytecode as e;"
              "print(e.ensure(sys.executable, package=Path(sys.argv[2]), sites={Path(sys.argv[3])}).status)")
    env = {**os.environ, "PYTHONPYCACHEPREFIX": str(tmp_path.parent / (tmp_path.name + "-prefix"))}
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    done = subprocess.run([sys.executable, "-B", "-c", script, _src(), str(package), str(package.parent)],
                          capture_output=True, text=True, env=env, check=True)
    assert done.stdout.strip() == "disabled" and _tree(tmp_path) == before


def test_single_cpu_skips_the_compile(tmp_path, monkeypatch, spawned):
    package, sites = _install(tmp_path)
    before = _tree(tmp_path)
    monkeypatch.setattr(engine_bytecode, "cpu_count", lambda: 1)
    outcome = _ensure(package, sites)
    assert (outcome.status, outcome.notice) == ("single-cpu", None)
    assert spawned == [] and _tree(tmp_path) == before


def test_cpu_count_honours_affinity():
    if not hasattr(os, "sched_setaffinity"):
        pytest.skip("no affinity API")
    done = subprocess.run(["taskset", "-c", "0", sys.executable, "-c",
                           f"import sys; sys.path.insert(0, {_src()!r}); "
                           "from stateframe import engine_bytecode as e; print(e.cpu_count())"],
                          capture_output=True, text=True)
    if done.returncode != 0:
        pytest.skip("taskset unavailable")
    assert done.stdout.strip() == "1"


def test_low_free_space_writes_nothing(tmp_path, monkeypatch, spawned):
    package, sites = _install(tmp_path)
    before = _tree(tmp_path)
    monkeypatch.setattr(engine_bytecode, "_SPACE_MARGIN", 512 << 20)
    monkeypatch.setattr(engine_bytecode.shutil, "disk_usage",
                        lambda _path: SimpleNamespace(total=1 << 30, used=(1 << 30) - (100 << 20), free=100 << 20))
    outcome = _ensure(package, sites)
    assert outcome.status == "low-space" and outcome.notice is None
    assert spawned == [] and _tree(tmp_path) == before


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT, errno.EROFS])
def test_writes_that_do_not_stick_stop_after_one_small_attempt(tmp_path, monkeypatch, spawned, code):
    package, sites = _install(tmp_path, _many(200))
    attempts = []

    def failing(root, relative, tag):
        attempts.append(relative)
        raise engine_bytecode.CacheWriteError(code, os.strerror(code))  # what the writer raises

    monkeypatch.setattr(engine_bytecode, "write_pyc", failing)
    for _ in range(3):
        assert _ensure(package, sites).status == "write-failed"
    assert len(attempts) == 3 and spawned == []


def test_canary_that_does_not_read_back_stops_the_compile(tmp_path, monkeypatch, spawned):
    package, sites = _install(tmp_path, _many(200))
    monkeypatch.setattr(engine_bytecode, "write_pyc", lambda root, relative, tag: None)
    assert _ensure(package, sites).status == "write-failed"
    assert spawned == []


def test_source_checkout_is_never_touched(tmp_path, spawned):
    package, _sites = _install(tmp_path)
    before = _tree(tmp_path)
    outcome = _ensure(package, {tmp_path / "elsewhere"})
    assert (outcome.status, outcome.notice) == ("not-installed", None)
    assert spawned == [] and _tree(tmp_path) == before


def test_other_engine_interpreter_is_left_alone(tmp_path, spawned):
    package, sites = _install(tmp_path)
    other = tmp_path / "python-other"
    other.write_text("#!/bin/sh\n", encoding="utf-8")
    before = _tree(tmp_path)
    outcome = engine_bytecode.ensure(str(other), package=package, sites=sites)
    assert outcome.status == "other-interpreter"
    assert spawned == [] and _tree(tmp_path) == before


def test_running_interpreter_is_recognised_through_a_symlink(tmp_path):
    link = tmp_path / "python"
    link.symlink_to(sys.executable)
    assert engine_bytecode.same_interpreter(str(link))
    assert not engine_bytecode.same_interpreter(str(tmp_path / "missing"))


def test_layout_predicate():
    sites = {Path("/x/site-packages")}
    assert engine_bytecode.is_installed_package(Path("/x/site-packages/stateframe"), sites)
    assert not engine_bytecode.is_installed_package(Path("/x/src/stateframe"), sites)
    assert not engine_bytecode.is_installed_package(Path("/x/site-packages/vendor/stateframe"), sites)


def test_this_checkout_is_not_an_install():
    """The test suite runs from a source tree: ensure() must never write into it."""
    assert engine_bytecode.ensure(sys.executable).status == "not-installed"


def test_unexpected_error_never_breaks_a_launch(tmp_path, monkeypatch):
    package, sites = _install(tmp_path)

    def boom(*_args, **_kwargs):
        raise OSError("disk on fire")

    monkeypatch.setattr(engine_bytecode, "scan", boom)
    assert _ensure(package, sites).status == "error"


# ---- never outside the package ---------------------------------------------------------------------

def _outside(tmp_path: Path) -> Path:
    outside = tmp_path / "workspace"
    (outside / "pkg").mkdir(parents=True)
    (outside / "user.py").write_text("SECRET = 1\n", encoding="utf-8")
    (outside / "pkg" / "mod.py").write_text("Y = 2\n", encoding="utf-8")
    return outside


def test_symlinked_pycache_is_never_followed(tmp_path, spawned):
    package, sites = _install(tmp_path, {**_many(200), "sub/__init__.py": "", "sub/s0.py": "A = 0\n",
                                         "sub/s1.py": "A = 1\n"})
    outside = _outside(tmp_path)
    (package / "sub" / "__pycache__").symlink_to(outside, target_is_directory=True)
    before = _tree(outside)
    outcome = _ensure(package, sites)
    assert outcome.status == "compiled"
    assert _tree(outside) == before
    assert all(_valid(s) for s in _sources(package) if s.parent.name != "sub")


def test_writer_refuses_a_pycache_swapped_for_a_symlink_after_the_scan(tmp_path):
    package, _sites = _install(tmp_path)
    outside = _outside(tmp_path)
    (package / "engine" / "__pycache__").symlink_to(outside, target_is_directory=True)
    before = _tree(outside)
    with pytest.raises(OSError):
        engine_bytecode.write_pyc(str(package), "engine/kernel_one.py", TAG)
    assert _tree(outside) == before


def test_writer_refuses_a_symlinked_subpackage(tmp_path):
    package, _sites = _install(tmp_path)
    outside = _outside(tmp_path)
    (package / "linked_dir").symlink_to(outside / "pkg", target_is_directory=True)
    before = _tree(outside)
    with pytest.raises(OSError):
        engine_bytecode.write_pyc(str(package), "linked_dir/mod.py", TAG)
    assert _tree(outside) == before


def test_symlinked_files_and_subpackages_are_not_walked(tmp_path, spawned):
    package, sites = _install(tmp_path)
    outside = _outside(tmp_path)
    (package / "linked.py").symlink_to(outside / "user.py")
    (package / "linked_dir").symlink_to(outside / "pkg", target_is_directory=True)
    before = _tree(outside)
    outcome = _ensure(package, sites)
    assert (outcome.status, outcome.total) == ("compiled", 7)
    assert _tree(outside) == before and not _pyc(package / "linked.py").exists()


def test_symlinked_pyc_is_replaced_inside_the_package_not_followed(tmp_path):
    package, sites = _install(tmp_path)
    victim = tmp_path / "victim"
    victim.write_bytes(b"keep")
    (package / "__pycache__").mkdir()
    _pyc(package / "alpha.py").symlink_to(victim)
    _ensure(package, sites)
    assert victim.read_bytes() == b"keep"
    assert not _pyc(package / "alpha.py").is_symlink() and _valid(package / "alpha.py")


@NOT_ROOT
@pytest.mark.parametrize("mode", [0o777, 0o757])
def test_directories_writable_by_other_users_are_skipped(tmp_path, spawned, mode):
    package, sites = _install(tmp_path, {**_many(200), "shared/__init__.py": "", "shared/s.py": "S = 1\n"})
    shared = package / "shared"
    shared.chmod(mode)
    try:
        assert _ensure(package, sites).status == "compiled"
        assert not (shared / "__pycache__").exists()
        spawned.clear()
        assert _ensure(package, sites).status == "current"  # skipped files are not retried
        assert spawned == []
    finally:
        shared.chmod(0o755)


def test_group_writable_directory_of_another_group_is_skipped(tmp_path, monkeypatch):
    info = os.stat(tmp_path)
    shared = os.stat_result((info.st_mode | 0o020, *tuple(info)[1:5], info.st_gid + 1, *tuple(info)[6:]))
    own = os.stat_result((info.st_mode | 0o020, *tuple(info)[1:]))
    assert engine_bytecode.safe_directory(own, info.st_uid, info.st_gid)
    assert not engine_bytecode.safe_directory(shared, info.st_uid, info.st_gid)
    assert not engine_bytecode.safe_directory(info, info.st_uid + 1, info.st_gid)


@NOT_ROOT
def test_unwritable_subdirectory_is_skipped_without_retries(tmp_path, spawned):
    package, sites = _install(tmp_path, {**_many(200), "locked/__init__.py": "", "locked/l.py": "L = 1\n"})
    locked = package / "locked"
    locked.chmod(0o555)
    try:
        assert _ensure(package, sites).status == "compiled"
        assert not (locked / "__pycache__").exists()
        assert all(_valid(s) for s in _sources(package) if s.parent != locked)
    finally:
        locked.chmod(0o755)


@NOT_ROOT
def test_pycache_owned_by_root_style_lock_is_skipped(tmp_path, spawned):
    package, sites = _install(tmp_path, _many(200))
    (package / "__pycache__").mkdir(mode=0o555)
    try:
        assert _ensure(package, sites).status == "current"  # locked __pycache__: skipped, not retried
        assert spawned == [] and list((package / "__pycache__").iterdir()) == []
    finally:
        (package / "__pycache__").chmod(0o755)


def test_writes_land_only_in_package_pycache_directories(tmp_path):
    package, sites = _install(tmp_path, _many(200))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "app.py").write_text("A = 1\n", encoding="utf-8")
    before = _tree(tmp_path)
    _ensure(package, sites)
    added = _tree(tmp_path) - before
    assert added and all("/__pycache__" in f"/{name}" for name in added)
    assert all(name.startswith("site-packages/stateframe/") for name in added)
    assert all(name.endswith(f".{TAG}.pyc") or name.endswith("__pycache__") for name in added)


# ---- concurrency, deadlines, interrupts ------------------------------------------------------------

def _src() -> str:
    return str(Path(engine_bytecode.__file__).resolve().parents[1])


def test_concurrent_launches_leave_only_valid_bytecode(tmp_path):
    package, sites = _install(tmp_path, _many(300, repeat=50))
    script = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]);"
              "from stateframe import engine_bytecode as e; e._SPACE_MARGIN = 0; e.cpu_count = lambda: 4;"
              "print(e.ensure(sys.executable, package=Path(sys.argv[2]), sites={Path(sys.argv[3])}).status)")
    env = {key: value for key, value in os.environ.items()
           if key not in ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX")}
    launches = [subprocess.Popen([sys.executable, "-c", script, _src(), str(package), str(package.parent)],
                                 stdout=subprocess.PIPE, text=True, env=env) for _ in range(4)]
    statuses = [launch.communicate(timeout=300)[0].strip() for launch in launches]
    assert set(statuses) <= {"compiled", "current"} and "compiled" in statuses
    assert all(launch.returncode == 0 for launch in launches)
    assert all(_valid(s) for s in _sources(package))
    leftovers = [p.name for p in (package / "__pycache__").iterdir() if not p.name.endswith(".pyc")]
    assert leftovers == []


def test_threads_in_one_process_are_safe_too(tmp_path):
    package, sites = _install(tmp_path, _many(200))
    results = []
    threads = [threading.Thread(target=lambda: results.append(_ensure(package, sites).status)) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 3 and set(results) <= {"compiled", "current"}
    assert all(_valid(s) for s in _sources(package))


def test_timeout_kills_workers_and_never_leaves_a_partial_pyc(tmp_path, spawned):
    package, sites = _install(tmp_path, _many(200, repeat=2000))
    outcome = _ensure(package, sites, timeout_s=0.0)
    assert outcome.status == "compiled"
    assert spawned and all(worker.returncode is not None for worker in spawned)
    for source in _sources(package):
        if _pyc(source).exists():
            assert _valid(source)


def test_interrupt_reaps_workers_and_propagates(tmp_path, monkeypatch, spawned):
    package, sites = _install(tmp_path, _many(200, repeat=800))
    real_sleep = time.sleep

    def interrupted(seconds):
        if spawned and any(worker.returncode is None for worker in spawned):
            raise KeyboardInterrupt
        return real_sleep(seconds)

    monkeypatch.setattr(engine_bytecode.time, "sleep", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _ensure(package, sites)
    monkeypatch.setattr(engine_bytecode.time, "sleep", real_sleep)
    assert spawned and all(worker.returncode is not None for worker in spawned)
    assert not [p for p in package.rglob("*") if ".sftmp-" in p.name]

def _stop_helper(tmp_path: Path, process: subprocess.Popen, what: str) -> None:
    """SIGKILL a helper process this test started (a compile worker or its host, never a run)."""
    if process.poll() is None:
        try:
            signal_run_owned(tmp_path, process, signal.SIGKILL, deadline=time.monotonic() + 5, what=what,
                             require_checkpoint_saved=False)
        except ProcessLookupError:
            pass
    process.wait()


def _alive(pid: int) -> bool:
    """True while pid runs and is not a zombie, read without sending it a signal."""
    stat_path = Path(f"/proc/{pid}/stat")
    if Path("/proc/self/stat").exists():
        try:
            return stat_path.read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except (FileNotFoundError, ProcessLookupError, IndexError):
            return False
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False)
    return state.returncode == 0 and bool(state.stdout.strip()) and not state.stdout.strip().startswith("Z")


def _worker_on_slow_stdin(tmp_path: Path, deadline: str) -> subprocess.Popen:
    package, _sites = _install(tmp_path)
    return subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", engine_bytecode._WORKER, str(package), TAG,
                             deadline], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def test_worker_stops_at_its_own_deadline(tmp_path):
    worker = _worker_on_slow_stdin(tmp_path, "1.0")  # stdin never closes: it would wait forever
    try:
        assert worker.wait(timeout=30) == 3  # SIGALRM handler: SystemExit(3), temporary unlinked
    finally:
        _stop_helper(tmp_path, worker, "compile worker cleanup")


def test_worker_exits_when_its_parent_goes_away(tmp_path):
    package, _sites = _install(tmp_path)
    pid_file = tmp_path / "worker.pid"
    parent = ("import subprocess, sys;"
              f"w = subprocess.Popen([sys.executable, '-I', '-S', '-B', '-c', sys.argv[1], {str(package)!r}, {TAG!r},"
              " '600'], stdin=subprocess.PIPE);"
              f"open({str(pid_file)!r}, 'w').write(str(w.pid)); sys.stdout.write('ready\\n'); sys.stdout.flush();"
              "import time; time.sleep(600)")
    launched = time.time()
    host = subprocess.Popen([sys.executable, "-c", parent, engine_bytecode._WORKER], stdout=subprocess.PIPE, text=True)
    try:
        assert host.stdout.readline().strip() == "ready"
        pid = int(pid_file.read_text())
        identity = record_identity(pid, launched_after=launched, command_fragment=TAG)
        _stop_helper(tmp_path, host, "compile worker host")
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and _alive(pid):
            time.sleep(0.1)
        if _alive(pid):
            signal_run_verified(tmp_path, pid, identity, signal.SIGKILL, deadline=time.monotonic() + 5,
                                what="orphaned compile worker", require_checkpoint_saved=False)
            pytest.fail("orphaned worker kept running")
    finally:
        _stop_helper(tmp_path, host, "compile worker host cleanup")


def test_workers_get_no_credentials_from_the_environment(tmp_path, monkeypatch):
    package, sites = _install(tmp_path, _many(200, repeat=800))
    monkeypatch.setenv("SOME_API_KEY", "secret-value")
    monkeypatch.setenv("LANG", "C.UTF-8")
    seen = []
    real = subprocess.Popen

    def popen(args, *rest, **kwargs):
        seen.append(kwargs.get("env"))
        return real(args, *rest, **kwargs)

    monkeypatch.setattr(engine_bytecode.subprocess, "Popen", popen)
    assert _ensure(package, sites).status == "compiled"
    assert seen and all(env is not None and "SOME_API_KEY" not in env and env.get("LANG") == "C.UTF-8"
                        for env in seen)


# ---- drive() wiring -------------------------------------------------------------------------------

_FAKE_CHILD = """\
import json, os, sys
print({prefix!r} + json.dumps({{"kind": "probe", "dont_write": sys.flags.dont_write_bytecode,
      "env": os.environ.get("PYTHONDONTWRITEBYTECODE")}}), flush=True)
print('[sf] {{"kind":"engine_end","result":"SUBMITTED"}}', flush=True)
"""


def _drive(tmp_path, monkeypatch, outcome):
    calls = []
    child = tmp_path / "engine.py"
    child.write_text(_FAKE_CHILD.format(prefix=runner.LOG_PREFIX), encoding="utf-8")
    monkeypatch.setattr(runner, "CHILD", child)
    real_popen = subprocess.Popen

    def ensure(python, *, timeout_s):
        calls.append(("ensure", python, timeout_s))
        return outcome

    def popen(*args, **kwargs):
        calls.append(("popen",))
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(engine_bytecode, "ensure", ensure)
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    options = runner.RunOptions(repo=tmp_path, task="bytecode", endpoint=None, quiet=True)
    status = runner.drive(tmp_path, options, printer=lambda *_: None)
    return status, calls


def test_drive_ensures_bytecode_before_the_child_and_keeps_child_flags(tmp_path, monkeypatch, capsys):
    status, calls = _drive(tmp_path, monkeypatch, engine_bytecode.Outcome("current"))
    assert status == 0
    assert calls[0][:2] == ("ensure", sys.executable) and calls[0][2] == float("inf")
    assert calls[1] == ("popen",)
    assert capsys.readouterr().err == ""
    log = (tmp_path / "engine.log").read_text()
    probe = next(json.loads(line[len(runner.LOG_PREFIX):]) for line in log.splitlines()
                 if line.startswith(runner.LOG_PREFIX) and '"probe"' in line)
    assert probe == {"kind": "probe", "dont_write": 1, "env": "1"}


def test_drive_prints_the_notice_on_stderr(tmp_path, monkeypatch, capsys):
    status, _calls = _drive(tmp_path, monkeypatch, engine_bytecode.Outcome("not-writable", notice="notice: compile me"))
    assert status == 0
    captured = capsys.readouterr()
    assert captured.err == "notice: compile me\n" and "compile me" not in captured.out


def test_child_command_keeps_dash_b():
    options = SimpleNamespace(python=sys.executable, _execution_boundary=None)
    command, _cwd = runner._engine_child_launch(options, Path("/run"))
    assert command[1] == "-B" and command.count("-B") == 1


# ---- special files in pyc slots never block ---------------------------------------------------------

def _special(kind: str, path: Path) -> bool:
    if kind == "fifo":
        os.mkfifo(path)
    elif kind == "socket":
        import socket
        sock = socket.socket(socket.AF_UNIX)
        here = os.getcwd()
        try:
            os.chdir(path.parent)  # a relative name: socket paths are limited to about 100 bytes
            sock.bind(path.name)
        except OSError:
            return False
        finally:
            os.chdir(here)
            sock.close()
    elif kind == "device":
        try:
            os.mknod(path, 0o600 | stat.S_IFCHR, os.makedev(1, 3))
        except (PermissionError, OSError):
            return False
    elif kind == "directory":
        path.mkdir()
    return True


def _ensure_with_deadline(package, sites, seconds=30):
    result = []
    thread = threading.Thread(target=lambda: result.append(_ensure(package, sites)), daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), "ensure() blocked"
    return result[0]


@pytest.mark.parametrize("kind", ["fifo", "socket", "device", "directory"])
def test_special_file_in_a_pyc_slot_never_blocks_and_is_left_alone(tmp_path, spawned, kind):
    package, sites = _install(tmp_path, _many(200))
    slot = _pyc(package / "m005.py")
    slot.parent.mkdir()
    if not _special(kind, slot):
        pytest.skip(f"cannot create a {kind} here")
    before = os.lstat(slot)
    outcome = _ensure_with_deadline(package, sites)
    assert outcome.status == "compiled"
    after = os.lstat(slot)
    assert (after.st_ino, stat.S_IFMT(after.st_mode)) == (before.st_ino, stat.S_IFMT(before.st_mode))
    assert all(_valid(s) for s in _sources(package) if s.name != "m005.py")
    spawned.clear()
    again = _ensure_with_deadline(package, sites)
    assert (again.status, spawned) == ("current", [])  # blocked slot is not retried


def test_special_file_in_a_pyc_slot_never_blocks_the_notice_scan(tmp_path, monkeypatch):
    package, sites = _install(tmp_path)
    slot = _pyc(package / "alpha.py")
    slot.parent.mkdir()
    os.mkfifo(slot)
    monkeypatch.setattr(engine_bytecode.os, "geteuid", lambda: os.stat(package).st_uid + 1)
    assert _ensure_with_deadline(package, sites).status == "not-owned"


def test_writer_refuses_a_fifo_swapped_into_the_slot_without_opening_it(tmp_path):
    package, _sites = _install(tmp_path)
    slot = _pyc(package / "alpha.py")
    slot.parent.mkdir()
    os.mkfifo(slot)
    with pytest.raises(OSError):
        engine_bytecode.write_pyc(str(package), "alpha.py", TAG)
    assert stat.S_ISFIFO(os.lstat(slot).st_mode)
    assert not [p for p in slot.parent.iterdir() if ".sftmp-" in p.name]


def test_fifo_named_like_a_source_is_skipped(tmp_path):
    package, sites = _install(tmp_path)
    os.mkfifo(package / "pipe.py")
    assert _ensure_with_deadline(package, sites).total == 7


def test_writer_reads_sources_without_blocking(tmp_path):
    package, _sites = _install(tmp_path)
    os.mkfifo(package / "pipe.py")
    with pytest.raises(OSError):
        engine_bytecode.write_pyc(str(package), "pipe.py", TAG)


# ---- temporary files ------------------------------------------------------------------------------

def _dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def test_leftover_temporaries_are_removed_by_the_next_launch(tmp_path):
    package, sites = _install(tmp_path, _many(30))
    _ensure(package, sites)
    cache = package / "__pycache__"
    dead = cache / f"m001.{TAG}.pyc.sftmp-{_dead_pid()}-deadbeef"
    live = cache / f"m002.{TAG}.pyc.sftmp-{os.getpid()}-cafef00d"
    old = cache / f"m003.{TAG}.pyc.sftmp-{os.getpid()}-0badf00d"
    other = cache / "m004.unrelated.tmp"
    for path in (dead, live, old, other):
        path.write_bytes(b"x")
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    victim = tmp_path / "victim"
    victim.write_bytes(b"keep")
    linked = cache / f"m005.{TAG}.pyc.sftmp-{_dead_pid()}-feedface"
    linked.symlink_to(victim)
    _ensure(package, sites)
    assert not dead.exists() and not old.exists()
    assert live.exists() and other.exists()  # a live writer's file and foreign names are kept
    assert linked.is_symlink() and victim.read_bytes() == b"keep"  # not ours: not a regular file


def test_workers_stopped_early_leave_no_temporaries(tmp_path):
    package, sites = _install(tmp_path, _many(200, repeat=4000))
    _ensure(package, sites, timeout_s=0.3)
    assert not [p for p in package.rglob("*") if ".sftmp-" in p.name]


def test_kill_9_of_the_host_mid_compile_then_a_launch_leaves_nothing_behind(tmp_path):
    package, sites = _install(tmp_path, _many(400, repeat=3000))
    script = ("import sys, time; from pathlib import Path; sys.path.insert(0, sys.argv[1]);"
              "from stateframe import engine_bytecode as e; e._SPACE_MARGIN = 0; e.cpu_count = lambda: 4;"
              "print('go', flush=True);"
              "e.ensure(sys.executable, package=Path(sys.argv[2]), sites={Path(sys.argv[3])})")
    env = {key: value for key, value in os.environ.items()
           if key not in ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX")}
    host = subprocess.Popen([sys.executable, "-c", script, _src(), str(package), str(package.parent)],
                            stdout=subprocess.PIPE, text=True, env=env)
    assert host.stdout.readline().strip() == "go"
    time.sleep(0.4)
    _stop_helper(tmp_path, host, "compiling host")
    time.sleep(1.5)  # workers notice the parent is gone within 0.2 s and stop between files
    _ensure(package, sites)
    assert not [p for p in package.rglob("*") if ".sftmp-" in p.name]
    assert all(_valid(s) for s in _sources(package))


# ---- transient failures never become a "does not compile" marker ----------------------------------

def _only_for(name, real, error):
    """A stand-in that raises ``error`` when ``name`` appears in its arguments, else calls ``real``."""
    def wrapper(*args, **kwargs):
        if any(name in str(arg) for arg in args):
            raise error
        return real(*args, **kwargs)
    return wrapper


def _no_trace(package: Path, source: str) -> None:
    slot = _pyc(package / source)
    assert not slot.exists() and not os.path.lexists(slot)
    assert not [p for p in package.rglob("*") if ".sftmp-" in p.name]


def _patch_write(monkeypatch, name, error):
    real = os.fdopen

    def fdopen(fd, mode="r", *args, **kwargs):
        if "w" in mode and name in os.readlink(f"/proc/self/fd/{fd}"):
            os.close(fd)
            raise error
        return real(fd, mode, *args, **kwargs)

    monkeypatch.setattr(os, "fdopen", fdopen)


@pytest.mark.parametrize("failure", ["memory", "write", "rename"])
@pytest.mark.parametrize("victim", ["alpha.py", "__init__.py"])  # a later file, and the canary itself
def test_transient_failure_writes_no_marker_and_is_retried(tmp_path, monkeypatch, failure, victim):
    package, sites = _install(tmp_path)
    if failure == "memory":
        monkeypatch.setitem(engine_bytecode._writer, "compile",
                            _only_for(f"stateframe/{victim}", compile, MemoryError()))
    elif failure == "write":
        _patch_write(monkeypatch, victim[:-3] + ".", OSError(errno.ENOSPC, "No space left on device"))
    else:
        monkeypatch.setattr(os, "replace", _only_for(victim[:-3] + ".", os.replace, OSError(errno.EIO, "I/O error")))
    first = _ensure(package, sites)
    assert first.status in {"compiled", "write-failed"}
    _no_trace(package, victim)
    monkeypatch.undo()
    monkeypatch.setattr(engine_bytecode, "_noticed", False)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    monkeypatch.setattr(sys, "pycache_prefix", None)
    monkeypatch.setattr(engine_bytecode, "cpu_count", lambda: 4)
    monkeypatch.setattr(engine_bytecode, "_SPACE_MARGIN", 0)
    second = _ensure(package, sites)
    assert second.status == "compiled" and second.stale >= 1
    assert _valid(package / victim)


def test_recursion_error_is_treated_as_transient(tmp_path, monkeypatch):
    package, sites = _install(tmp_path)
    monkeypatch.setitem(engine_bytecode._writer, "compile", _only_for("stateframe/alpha.py", compile, RecursionError()))
    _ensure(package, sites)
    _no_trace(package, "alpha.py")


def test_syntax_error_marker_is_kept_until_the_source_changes(tmp_path, monkeypatch, spawned):
    package, sites = _install(tmp_path, {**MODULES, "broken.py": "def f(:\n"})
    calls = []
    monkeypatch.setitem(engine_bytecode._writer, "compile",
                        lambda data, name, *rest, **kwargs: (calls.append(name), compile(data, name, *rest, **kwargs))[1])
    assert _ensure(package, sites).status == "compiled"
    marker = _pyc(package / "broken.py").read_bytes()
    assert marker[:4] == b"SFNC" and marker[8:16] == importlib.util.source_hash(b"def f(:\n")
    calls.clear()
    for _ in range(2):
        assert _ensure(package, sites).status == "current"
    assert calls == [] and spawned == []  # never retried while the bytes are unchanged
    # Same size and mtime, different bytes: the marker is keyed to the content hash, so it is retried.
    source = package / "broken.py"
    stamp = source.stat()
    source.write_text("def g(:\n", encoding="utf-8")
    os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    outcome = _ensure(package, sites)
    assert (outcome.status, outcome.stale) == ("compiled", 1) and len(calls) == 1
    assert _pyc(source).read_bytes()[8:16] == importlib.util.source_hash(b"def g(:\n")


def _hard_source(kind: str) -> str:
    # CPython raises these deterministically for these bytes (parser stack / compiler stack limits).
    return "x = " + "-" * 20_000 + "1\n" if kind == "memory" else "x = " + "+".join(["1"] * 100_000) + "\n"


@pytest.mark.parametrize("kind", ["memory", "recursion"])
def test_deterministic_compile_exception_first_in_line_does_not_block_the_rest(tmp_path, spawned, kind):
    """Round 4 repro: such a file sorted first (smallest stale) must not stop the others, on any launch."""
    package, sites = _install(tmp_path)
    for source in _sources(package):
        if source.name != "deep.py":
            engine_bytecode.write_pyc(str(package), source.relative_to(package).as_posix(), TAG)
    hard = package / "aa_hard.py"
    hard.write_text(_hard_source(kind), encoding="utf-8")
    try:
        compile(hard.read_bytes(), str(hard), "exec")
    except (MemoryError, RecursionError):
        pass
    else:
        pytest.skip("this interpreter compiles the source")
    (package / "sub").mkdir()
    (package / "sub" / "__init__.py").write_text("", encoding="utf-8")
    (package / "sub" / "s0.py").write_text("S = 0\n" * 40000, encoding="utf-8")  # larger than aa_hard.py
    assert hard.stat().st_size < (package / "sub" / "s0.py").stat().st_size
    for launch in range(3):
        outcome = _ensure(package, sites)
        assert outcome.status == ("compiled" if launch == 0 else "nothing-compiled")
        assert _valid(package / "sub" / "s0.py") and _valid(package / "engine" / "probes" / "deep.py")
        assert not os.path.lexists(_pyc(hard))  # never cached, no marker
        assert not [p for p in package.rglob("*") if ".sftmp-" in p.name]
        if launch:
            assert outcome.stale == 1  # only the hard file is retried


def test_unreadable_source_is_skipped_by_the_canary(tmp_path, monkeypatch):
    package, sites = _install(tmp_path)
    real = engine_bytecode._writer["read_regular"]

    def read_regular(name, dir_fd=None):
        if name == "__init__.py":
            raise PermissionError(13, "Permission denied")
        return real(name, dir_fd=dir_fd)

    monkeypatch.setitem(engine_bytecode._writer, "read_regular", read_regular)
    assert _ensure(package, sites).status == "compiled"
    assert _valid(package / "alpha.py") and not _pyc(package / "__init__.py").exists()


def test_cache_write_failure_still_stops_the_pass(tmp_path, monkeypatch, spawned):
    package, sites = _install(tmp_path, _many(30))
    calls = []
    real = os.replace

    def replace(*args, **kwargs):
        calls.append(args[0])
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(os, "replace", replace)
    assert _ensure(package, sites).status == "write-failed"
    assert len(calls) == 1 and spawned == []
    monkeypatch.setattr(os, "replace", real)
    assert not [p for p in package.rglob("*") if ".sftmp-" in p.name]


def test_worker_stops_at_the_first_cache_write_failure(tmp_path):
    package, _sites = _install(tmp_path, {**_many(40), "sub/__init__.py": "", "sub/one.py": "ONE = 1\n"})
    blocked = package / "sub"
    (blocked / "__pycache__").write_bytes(b"not a directory")  # open(O_DIRECTORY) fails: CacheWriteError
    names = ["sub/one.py"] + [f"m{i:03d}.py" for i in range(40)]
    worker = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", engine_bytecode._WORKER, str(package), TAG, "60"],
                            input=b"\0".join(n.encode() for n in names), capture_output=True, timeout=60)
    assert worker.returncode == engine_bytecode._CACHE_WRITE_FAILED
    assert not (package / "__pycache__").exists()  # nothing after the failure was written
    assert not [p for p in package.rglob("*") if ".sftmp-" in p.name]


def test_one_worker_reporting_a_cache_write_failure_stops_the_others(tmp_path, monkeypatch, spawned):
    package, _sites = _install(tmp_path, _many(400))
    fake = ("import sys, time\n"
            "names = sys.stdin.buffer.read().split(b'\\0')\n"
            "if names[0].endswith(b'm000.py'):\n"
            "    sys.exit(4)\n"
            "time.sleep(60)\n")
    monkeypatch.setattr(engine_bytecode, "_WORKER", fake)
    started = time.monotonic()
    engine_bytecode.compile_sources(package, [f"m{i:03d}.py" for i in range(400)], TAG, timeout_s=60)
    assert time.monotonic() - started < 10
    assert len(spawned) > 1 and all(worker.returncode is not None for worker in spawned)
    assert sorted(worker.returncode for worker in spawned)[-1] == 4


@pytest.mark.parametrize("kind", ["memory", "recursion"])
def test_everything_skipped_is_reported_as_nothing_compiled(tmp_path, spawned, kind):
    package, sites = _install(tmp_path)
    for source in _sources(package):
        engine_bytecode.write_pyc(str(package), source.relative_to(package).as_posix(), TAG)
    hard = package / "aa_hard.py"
    hard.write_text(_hard_source(kind), encoding="utf-8")
    try:
        compile(hard.read_bytes(), str(hard), "exec")
    except (MemoryError, RecursionError):
        pass
    else:
        pytest.skip("this interpreter compiles the source")
    outcome = _ensure(package, sites)
    assert (outcome.status, outcome.stale, outcome.skipped, outcome.notice) == ("nothing-compiled", 1, 1, None)
    assert not os.path.lexists(_pyc(hard)) and spawned == []
