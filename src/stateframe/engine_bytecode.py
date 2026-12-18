"""Write the installed engine package's missing bytecode before the engine child starts.

The engine child runs with ``-B`` and ``PYTHONDONTWRITEBYTECODE=1`` so it never writes bytecode into a
run's workspace or sandbox. Python still reads bytecode that already exists, so an install made without
it (for example ``uv pip install`` or ``uv tool install`` without ``--compile-bytecode``) recompiled
about a thousand engine modules from source on every launch, roughly 2.4 seconds each time.

The host process is not under that constraint: like any Python program it already writes bytecode for
the modules it imports itself. Before spawning the child it fills in the rest of the package, once.
It never makes a launch slower than leaving the package alone, and never writes outside it:

* only the ``stateframe`` package directory of a regular install (its parent is a site-packages
  directory of this interpreter); never a source checkout, the workspace or any user code;
* only when this process may write bytecode where the child reads it: ``sys.dont_write_bytecode`` is
  false and no ``pycache_prefix`` redirects this user's bytecode elsewhere (both are honoured silently),
  the engine interpreter is this interpreter, and this user owns the package directory;
* every directory written is reached from the package directory with no-follow opens and must be a real
  directory owned by this user and not writable by other users; a symlinked ``__pycache__`` or
  subpackage is skipped, so nothing can land outside the package;
* only when at least two CPUs are available (on one CPU the compile would cost more than the child
  saves on the first launch), the volume has room for the output (bytes and inodes) plus a safety
  margin, and a first file written in-process reads back as valid bytecode (so a full disk, a quota or
  a read-only mount costs one small attempt per launch, never a full recompile); a small stale set is
  written in-process, a large one by workers;
* a source that does not compile gets a marker in its own pyc slot: a file whose header the import
  system rejects, so imports compile the source exactly as if the slot were empty, and uninstallers
  remove it with the pyc name; it is retried only after the source changes;
* existing entries are checked with ``lstat`` and opened non-blocking: a FIFO, socket, device or
  directory in a pyc slot is skipped, never opened for reading; a symlink there is replaced by rename;
* temporary files carry a recognisable suffix; ones left by a killed worker are removed at the next
  launch through the same guarded directory handles (own uid, regular file, writer gone or old);
* checked-hash pycs (PEP 552): every import compares the source hash, so a stale file is never
  executed whatever the file timestamps say; each file is written to a temporary name and renamed;
* short-lived worker processes compile in parallel; each has its own deadline and exits when its parent
  goes away; failures are ignored and the child compiles that module in memory, as before.

When the bytecode is mostly missing and the install belongs to another user or is not writable, a
one-line notice says how to compile it once.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import site
import stat
import subprocess
import sys
import sysconfig
import time

# Notice threshold: share of the package's modules without bytecode.
_STALE_SHARE = 0.10
# Stale sets up to this many source bytes are written in-process (about 9 MB/s): no worker processes.
_IN_PROCESS_BYTES = 1 << 20
# Free inodes needed beyond the files and __pycache__ directories to be created.
_INODE_MARGIN = 10_000
_MIN_CPUS = 2
# Workers: at most this many, each with at least this many files.
_MAX_WORKERS = 8
_FILES_PER_WORKER = 64
_TIMEOUT_S = 120.0
# Room needed on the install volume: pyc output is about 1.35 times the source size.
_SPACE_FACTOR = 1.5
_SPACE_MARGIN = 512 << 20
_CANARY_TRIES = 8
_WORKER_ENV = ("LANG", "LC_ALL", "LC_CTYPE", "PATH", "SYSTEMROOT")

# The writer is shared verbatim by the in-process canary and the -I -S worker processes, which cannot
# import this package. It only uses the standard library.
_WRITER = r'''
import errno, marshal, os, re, stat, time
from importlib.util import MAGIC_NUMBER, source_hash

_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
# Marker for a source that does not compile: not a pyc magic number, so the import system treats the
# slot as empty and compiles the source; bytes 8-16 hold the source hash it was made for.
NOCOMPILE = b"SFNC"
TEMPORARY = re.compile(r"\.pyc\.sftmp-(\d+)-[0-9a-f]{8}$")
TEMPORARY_MAX_AGE_S = 600.0


def read_regular(name, dir_fd=None):
    """Bytes of a regular file opened without following links or blocking; OSError otherwise."""
    handle = os.open(name, os.O_RDONLY | _NOFOLLOW | _NONBLOCK, dir_fd=dir_fd)
    with os.fdopen(handle, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise PermissionError("not a regular file")
        return info, stream.read()


def safe_directory(info, euid, egid):
    """A real directory owned by this user that no other user can write."""
    mode = info.st_mode
    return (stat.S_ISDIR(mode) and info.st_uid == euid and not mode & stat.S_IWOTH
            and not (mode & stat.S_IWGRP and info.st_gid != egid))


def _open_directory(root, parts, opened):
    """Open root/parts... without following links; every level must pass safe_directory."""
    euid, egid = os.geteuid(), os.getegid()
    handle = os.open(root, os.O_RDONLY | _DIRECTORY | _NOFOLLOW)
    opened.append(handle)
    for name in parts:
        if not safe_directory(os.fstat(handle), euid, egid):
            raise PermissionError("unsafe directory: " + name)
        handle = os.open(name, os.O_RDONLY | _DIRECTORY | _NOFOLLOW, dir_fd=handle)
        opened.append(handle)
    if not safe_directory(os.fstat(handle), euid, egid):
        raise PermissionError("unsafe directory")
    return handle


def _close(opened):
    for handle in reversed(opened):
        os.close(handle)


class CacheWriteError(OSError):
    """Creating or writing in a __pycache__ directory failed (full disk, quota, read-only, I/O):
    the condition is not specific to one source, so a pass stops at the first one."""


def _cache_write(call, *args, **kwargs):
    try:
        return call(*args, **kwargs)
    except CacheWriteError:
        raise
    except OSError as error:
        raise CacheWriteError(error.errno, error.strerror or str(error)) from error


def write_pyc(root, relative, tag):
    """Compile root/relative to root/<dirs>/__pycache__/<stem>.<tag>.pyc as a checked-hash pyc.

    Every directory is opened from root without following symlinks and checked with safe_directory,
    so the write cannot leave root. Returns True for a pyc, False when compiling these exact bytes
    raises SyntaxError or ValueError (the slot then holds the NOCOMPILE marker). Raises CacheWriteError
    when creating __pycache__, opening it or writing/renaming in it fails, including a __pycache__ that
    is a symlink or a plain file (callers stop the whole pass on CacheWriteError; the scan normally
    leaves such directories out before any write). Anything else (reading the source, an unsafe
    source directory, a __pycache__ owned by or writable for another user, a slot that is not a regular
    file, any other compile exception such as MemoryError or RecursionError) propagates as raised and
    concerns this file only. Nothing is left behind in either case.
    """
    euid, egid = os.geteuid(), os.getegid()
    parts = relative.split("/")
    opened = []
    try:
        handle = _open_directory(root, parts[:-1], opened)
        info, data = read_regular(parts[-1], dir_fd=handle)
        digest = source_hash(data)
        try:
            code = compile(data, os.path.join(root, *parts), "exec", dont_inherit=True, optimize=0)
        except (SyntaxError, ValueError):
            # Deterministic for these exact bytes: remember it until the source changes. Any other
            # compile exception (MemoryError, RecursionError, ...) is never cached: it propagates,
            # nothing is written, and the caller skips this file only.
            payload, compiled = NOCOMPILE + bytes(4) + digest, False
        else:
            payload, compiled = MAGIC_NUMBER + (0b11).to_bytes(4, "little") + digest + marshal.dumps(code), True
        try:
            _cache_write(os.mkdir, "__pycache__", dir_fd=handle)
        except FileExistsError:
            pass
        except CacheWriteError as error:
            if error.errno != errno.EEXIST:
                raise
        cache = _cache_write(os.open, "__pycache__", os.O_RDONLY | _DIRECTORY | _NOFOLLOW, dir_fd=handle)
        opened.append(cache)
        if not safe_directory(os.fstat(cache), euid, egid):
            raise PermissionError("unsafe __pycache__")
        final = parts[-1][:-3] + "." + tag + ".pyc"
        try:
            existing = os.stat(final, dir_fd=cache, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            if not (stat.S_ISREG(existing.st_mode) or stat.S_ISLNK(existing.st_mode)):
                raise PermissionError("pyc slot is not a regular file")
        temporary = "%s.sftmp-%d-%s" % (final, os.getpid(), os.urandom(4).hex())
        # Same mode rule as the import system: the source's permissions plus owner write.
        out = _cache_write(os.open, temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW,
                           (info.st_mode | 0o200) & 0o666, dir_fd=cache)
        try:
            def _write():
                with os.fdopen(out, "wb") as stream:
                    stream.write(payload)
            _cache_write(_write)
            _cache_write(os.replace, temporary, final, src_dir_fd=cache, dst_dir_fd=cache)
        except BaseException:
            try:
                os.unlink(temporary, dir_fd=cache)
            except OSError:
                pass
            raise
        return compiled
    finally:
        _close(opened)


def _process_gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    return False


def clean_temporaries(root, relative_directory):
    """Remove our own temporary files left in <dir>/__pycache__ by a writer that is gone.

    Same no-follow, ownership-checked handles as write_pyc; only regular files owned by this user whose
    name has our suffix and whose writer process is gone (or that are older than any writer can live).
    Returns how many were removed.
    """
    euid = os.geteuid()
    parts = [part for part in relative_directory.split("/") if part]
    opened = []
    removed = 0
    try:
        handle = _open_directory(root, parts + ["__pycache__"], opened)
        now = time.time()
        for name in os.listdir(handle):
            match = TEMPORARY.search(name)
            if match is None:
                continue
            try:
                info = os.stat(name, dir_fd=handle, follow_symlinks=False)
            except OSError:
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_uid != euid:
                continue
            if _process_gone(int(match.group(1))) or now - info.st_mtime > TEMPORARY_MAX_AGE_S:
                try:
                    os.unlink(name, dir_fd=handle)
                    removed += 1
                except OSError:
                    pass
    finally:
        _close(opened)
    return removed
'''

# Worker: argv = root, cache tag, deadline seconds; NUL-separated relative paths on stdin.
_WORKER = _WRITER + r'''
import signal, sys, threading, time

CACHE_WRITE_FAILED = 4

def _stop(_signal, _frame):
    # Raised in the main thread between bytecodes: an in-flight write unlinks its temporary file.
    raise SystemExit(3)


def _orphan_guard(parent):
    while True:
        time.sleep(0.2)
        if os.getppid() != parent:
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)
            os._exit(3)

signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGALRM, _stop)
signal.alarm(max(1, int(float(sys.argv[3]) + 0.999)))
threading.Thread(target=_orphan_guard, args=(os.getppid(),), daemon=True).start()
for name in sys.stdin.buffer.read().split(b"\0"):
    if name:
        try:
            write_pyc(sys.argv[1], os.fsdecode(name), sys.argv[2])
        except CacheWriteError:
            sys.exit(CACHE_WRITE_FAILED)  # the host stops the other workers too
        except Exception:
            pass
'''

_CACHE_WRITE_FAILED = 4  # worker exit status, see _WORKER
_writer: dict[str, object] = {}
exec(compile(_WRITER, "<engine_bytecode writer>", "exec"), _writer)  # noqa: S102 - our own constant
CacheWriteError = _writer["CacheWriteError"]
safe_directory = _writer["safe_directory"]
write_pyc = _writer["write_pyc"]
read_regular = _writer["read_regular"]
clean_temporaries = _writer["clean_temporaries"]
_NOCOMPILE = _writer["NOCOMPILE"]
_TEMPORARY = _writer["TEMPORARY"]

_noticed = False


@dataclass(frozen=True)
class Outcome:
    """What ``ensure`` did. ``status`` is one of: not-installed, other-interpreter, disabled, not-owned,
    not-writable, current, single-cpu, low-space, write-failed, compiled, nothing-compiled, error.

    ``nothing-compiled``: every stale file was skipped for its own reasons (``skipped`` of them, for
    example compile failures other than SyntaxError/ValueError); nothing was written."""

    status: str
    package: Path | None = None
    total: int = 0
    stale: int = 0
    notice: str | None = None
    skipped: int = 0


def package_directory() -> Path | None:
    """This ``stateframe`` package's directory, or None inside a zip archive."""
    package = Path(os.path.abspath(__file__)).parent
    return package.resolve() if package.is_dir() else None


def site_directories() -> set[Path]:
    """Directories a regular install of this interpreter puts packages in."""
    raw = {sysconfig.get_path("purelib"), sysconfig.get_path("platlib")}
    try:
        raw.update(site.getsitepackages())
    except AttributeError:  # some embedded site modules lack it
        pass
    if site.ENABLE_USER_SITE:
        raw.add(site.getusersitepackages())
    found = set()
    for item in raw:
        if item:
            try:
                found.add(Path(item).resolve())
            except OSError:
                continue
    return found


def is_installed_package(package: Path, sites: set[Path]) -> bool:
    """True for a package that sits directly in a site-packages directory (not a source checkout)."""
    return package.parent in sites


def same_interpreter(engine_python: str) -> bool:
    """Bytecode is per interpreter version: only the running interpreter's tag is known here."""
    try:
        return os.path.samefile(os.path.realpath(engine_python), os.path.realpath(sys.executable))
    except OSError:
        return False


def cache_tag() -> str | None:
    return sys.implementation.cache_tag


def child_cache_path(source: str, tag: str) -> str:
    """Where the engine child looks for ``source``'s bytecode: it never has a pycache prefix."""
    head, name = os.path.split(source)
    return os.path.join(head, "__pycache__", f"{name[:-3]}.{tag}.pyc")


def cpu_count() -> int:
    """CPUs this process may use: affinity, then a cgroup v2 quota on Linux."""
    counter = getattr(os, "process_cpu_count", None) or os.cpu_count
    count = counter() or 1
    try:
        with open("/proc/self/cgroup", encoding="utf-8") as stream:
            relative = next((line.split("::", 1)[1].strip() for line in stream if line.startswith("0::")), None)
    except OSError:
        relative = None
    if relative is not None:
        group = Path("/sys/fs/cgroup") / relative.lstrip("/")
        for directory in (group, *group.parents):
            if directory == Path("/sys/fs"):
                break
            try:
                quota, period = (directory / "cpu.max").read_text(encoding="utf-8").split()[:2]
            except (OSError, ValueError):
                continue
            if quota != "max" and int(period) > 0:
                count = min(count, max(1, -(-int(quota) // int(period))))
    return count


CURRENT, STALE, BLOCKED = "current", "stale", "blocked"


def bytecode_state(source: str, info: os.stat_result, tag: str) -> str:
    """CURRENT when the pyc slot the child reads for ``source`` holds matching bytecode (or our marker for
    this exact source, which does not compile), STALE when it should be (re)written, BLOCKED when the slot
    holds something the writer must not touch (a directory, FIFO, socket or device): never opened.

    Used only to decide what to compile; the import system validates every pyc again on load.
    """
    import importlib.util

    cache = child_cache_path(source, tag)
    try:
        slot = os.lstat(cache)
    except FileNotFoundError:
        return STALE
    except OSError:
        return BLOCKED
    if stat.S_ISLNK(slot.st_mode):
        return STALE  # replaced by rename inside __pycache__, never followed
    if not stat.S_ISREG(slot.st_mode):
        return BLOCKED
    try:
        handle = os.open(cache, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        return STALE
    with os.fdopen(handle, "rb") as stream:
        cache_info = os.fstat(stream.fileno())
        if not stat.S_ISREG(cache_info.st_mode):
            return BLOCKED  # swapped since the lstat: do not read it
        header = stream.read(16)
    if len(header) != 16:
        return STALE
    if header[:4] == _NOCOMPILE:
        return CURRENT if _source_digest(source) == header[8:16] else STALE
    if header[:4] != importlib.util.MAGIC_NUMBER:
        return STALE
    flags = int.from_bytes(header[4:8], "little")
    if flags == 0:
        # Timestamp pyc (written by a normal import): the import system's own mtime and size check.
        current = (int.from_bytes(header[8:12], "little") == (int(info.st_mtime) & 0xFFFFFFFF)
                   and int.from_bytes(header[12:16], "little") == (info.st_size & 0xFFFFFFFF))
        return CURRENT if current else STALE
    if flags & ~0b11 or not flags & 0b01:
        return STALE
    if flags & 0b10 and cache_info.st_mtime_ns >= info.st_mtime_ns:
        # Written after the source last changed; an import still checks the hash.
        return CURRENT
    # Unchecked pycs are never validated by an import, and an older checked one may be stale.
    return CURRENT if _source_digest(source) == header[8:16] else STALE


def _source_digest(source: str) -> bytes | None:
    import importlib.util

    try:
        _info, data = read_regular(source)
    except OSError:
        return None
    return importlib.util.source_hash(data)


def bytecode_current(source: str, info: os.stat_result, tag: str) -> bool:
    return bytecode_state(source, info, tag) == CURRENT


@dataclass(frozen=True)
class Scan:
    stale: list[tuple[str, int]]  # (path relative to the package, source bytes), smallest first
    total: int
    directories: int = 0  # directories holding stale files (each may need a new __pycache__)


def scan(package: Path, tag: str, *, writable_only: bool = True) -> Scan:
    """Regular ``.py`` files under ``package`` without current bytecode.

    With ``writable_only``, files in a directory (or under a ``__pycache__``) the writer would refuse
    are left out, so they are never retried.
    """
    euid, egid = os.geteuid(), os.getegid()
    stale: list[tuple[str, int]] = []
    stale_directories = set()
    total = 0
    for directory, directories, files in os.walk(package, followlinks=False):
        directories[:] = sorted(name for name in directories if name != "__pycache__")
        usable = True
        if writable_only:
            cache = None
            try:
                usable = safe_directory(os.lstat(directory), euid, egid)
                cache = os.lstat(os.path.join(directory, "__pycache__"))
            except FileNotFoundError:
                pass
            except OSError:
                usable = False
            else:
                usable = usable and safe_directory(cache, euid, egid)
            # The writer needs to create __pycache__ (or files in it): a locked directory is not retried.
            target = directory if cache is None else os.path.join(directory, "__pycache__")
            usable = usable and os.access(target, os.W_OK | os.X_OK)
            if usable and cache is not None:
                _clean_directory(package, directory)
        for name in sorted(files):
            if not name.endswith(".py"):
                continue
            path = os.path.join(directory, name)
            try:
                info = os.lstat(path)
            except OSError:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            total += 1
            if usable and bytecode_state(path, info, tag) == STALE:
                stale.append((os.path.relpath(path, package).replace(os.sep, "/"), info.st_size))
                stale_directories.add(directory)
    stale.sort(key=lambda item: (item[1], item[0]))
    return Scan(stale, total, len(stale_directories))


def _clean_directory(package: Path, directory: str) -> None:
    """Remove temporaries a killed writer left in this directory's __pycache__ (listing first: cheap)."""
    try:
        names = os.listdir(os.path.join(directory, "__pycache__"))
    except OSError:
        return
    if any(_TEMPORARY.search(name) for name in names):
        relative = os.path.relpath(directory, package)
        try:
            clean_temporaries(os.fspath(package), "" if relative == "." else relative.replace(os.sep, "/"))
        except OSError:
            pass


def _worker_environment() -> dict[str, str]:
    """Locale only (path decoding must match this process); no credentials or other settings."""
    return {name: value for name, value in os.environ.items() if name in _WORKER_ENV}


def compile_sources(package: Path, relatives: list[str], tag: str, *, timeout_s: float = _TIMEOUT_S) -> None:
    """Compile ``relatives`` in parallel workers; never raises for a failed file.

    Workers are always reaped before this returns or raises (including KeyboardInterrupt); each also
    stops itself at its own deadline and when this process goes away.
    """
    if not relatives:
        return
    count = max(1, min(_MAX_WORKERS, cpu_count(), -(-len(relatives) // _FILES_PER_WORKER)))
    timeout_s = max(0.0, timeout_s)
    workers: list[subprocess.Popen] = []
    try:
        for index in range(count):
            payload = b"\0".join(os.fsencode(path) for path in relatives[index::count])
            worker = subprocess.Popen(
                [sys.executable, "-I", "-S", "-B", "-c", _WORKER, os.fspath(package), tag, repr(timeout_s)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                close_fds=True, env=_worker_environment())
            workers.append(worker)
            assert worker.stdin is not None
            try:
                worker.stdin.write(payload)
                worker.stdin.close()
            except BrokenPipeError:
                pass
        # Poll all workers: the first one that reports a cache write failure ends the pass, like the
        # in-process loop; the finally block stops the rest (each unlinks its in-flight temporary).
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            codes = [worker.poll() for worker in workers]
            if _CACHE_WRITE_FAILED in codes or all(code is not None for code in codes):
                break
            time.sleep(0.02)
    finally:
        # SIGTERM first: a worker unlinks its in-flight temporary file before exiting.
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
        grace = time.monotonic() + 2.0
        interrupted: BaseException | None = None
        try:
            for worker in workers:
                worker.wait(timeout=max(0.0, grace - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
        except BaseException as error:  # a second Ctrl-C: still reap every worker, then re-raise
            interrupted = error
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
            worker.wait()
        if interrupted is not None:
            raise interrupted


_ALL_SKIPPED: list[str] = []  # identity sentinel returned by _canary


def _canary(package: Path, stale: list[tuple[str, int]], tag: str) -> list[str] | None:
    """Prove that writing works here before the bulk pass, starting with the smallest stale files.

    A file whose compile raises (any exception other than SyntaxError/ValueError, which get their marker),
    or whose source cannot be read, is skipped for this launch only and the next file is tried. The pass
    stops (returns None, nothing more attempted this launch) only when writing to a __pycache__ fails
    (CacheWriteError) or a written file does not read back as valid. Returns the files left for the bulk
    pass once one write (a pyc or a marker) has been verified; _ALL_SKIPPED when every stale file was
    skipped for its own reasons (nothing written); None if no write was verified within _CANARY_TRIES
    files.
    """
    skipped: set[str] = set()
    for relative, _size in stale[:_CANARY_TRIES]:
        try:
            write_pyc(os.fspath(package), relative, tag)
        except CacheWriteError:
            return None
        except Exception:  # noqa: BLE001 - this file only: never cached, retried next launch
            skipped.add(relative)
            continue
        path = os.path.join(package, *relative.split("/"))
        try:
            ok = bytecode_current(path, os.lstat(path), tag)
        except OSError:
            ok = False
        if not ok:
            return None
        done = skipped | {relative}
        return [item for item, _ in stale if item not in done]
    # No write verified: fine when every stale file was skipped for its own reasons (nothing to do).
    return _ALL_SKIPPED if all(item in skipped for item, _ in stale) else None


def _write_in_process(package: Path, relatives: list[str], tag: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    for relative in relatives:
        if time.monotonic() > deadline:
            return
        try:
            write_pyc(os.fspath(package), relative, tag)
        except CacheWriteError:
            return  # writing in __pycache__ fails here: stop the pass, as the canary does
        except Exception:  # noqa: BLE001 - this file only, as in the workers; retried next launch
            continue


def _inodes_short(package: Path, needed: int) -> bool:
    """True when the volume reports fewer free inodes than needed; unknown (0 total) is not short."""
    try:
        info = os.statvfs(package)
    except (OSError, AttributeError):
        return False
    return info.f_files > 0 and info.f_favail < needed + _INODE_MARGIN


def _notice(package: Path, stale: int, total: int, reason: str) -> str:
    return (f"notice: {stale} of {total} StateFrame engine modules in {package} have no compiled bytecode "
            f"({reason}), so each run spends a few seconds compiling them. To compile them once, run this "
            f"as the directory's owner where it is writable: {sys.executable} -m compileall -q {package}")


def ensure(engine_python: str, *, timeout_s: float = _TIMEOUT_S, package: Path | None = None,
           sites: set[Path] | None = None) -> Outcome:
    """Make sure the installed engine package has current bytecode for ``engine_python``.

    Never raises an ``Exception``: a launch must not fail because bytecode could not be written.
    """
    global _noticed
    try:
        package = package_directory() if package is None else package
        if package is None or not is_installed_package(package, site_directories() if sites is None else sites):
            return Outcome("not-installed", package)
        tag = cache_tag()
        if tag is None or not same_interpreter(engine_python):
            return Outcome("other-interpreter", package)
        if sys.dont_write_bytecode or sys.pycache_prefix is not None:
            # The user turned bytecode writing off or redirected it: respect that, silently.
            return Outcome("disabled", package)
        info = os.stat(package)
        status = ("not-owned" if info.st_uid != os.geteuid()
                  else "not-writable" if not os.access(package, os.W_OK | os.X_OK) else None)
        if status is not None:
            found = scan(package, tag, writable_only=False)
            notice = None
            if not _noticed and found.stale and len(found.stale) >= _STALE_SHARE * found.total:
                _noticed = True
                reason = ("the install directory belongs to another user" if status == "not-owned"
                          else "the install directory is not writable, for example a read-only mount")
                notice = _notice(package, len(found.stale), found.total, reason)
            return Outcome(status, package, found.total, len(found.stale), notice)
        found = scan(package, tag)
        stale = len(found.stale)
        if not stale:
            return Outcome("current", package, found.total, 0)
        if cpu_count() < _MIN_CPUS:
            return Outcome("single-cpu", package, found.total, stale)
        stale_bytes = sum(size for _, size in found.stale)
        if (shutil.disk_usage(package).free < _SPACE_FACTOR * stale_bytes + _SPACE_MARGIN
                or _inodes_short(package, stale + found.directories + _MAX_WORKERS)):
            return Outcome("low-space", package, found.total, stale)
        rest = _canary(package, found.stale, tag)
        if rest is None:
            return Outcome("write-failed", package, found.total, stale)
        if rest is _ALL_SKIPPED:
            return Outcome("nothing-compiled", package, found.total, stale, skipped=stale)
        budget = min(_TIMEOUT_S, timeout_s)
        if stale_bytes <= _IN_PROCESS_BYTES:
            _write_in_process(package, rest, tag, budget)
        else:
            compile_sources(package, rest, tag, timeout_s=budget)
        return Outcome("compiled", package, found.total, stale)
    except Exception:  # noqa: BLE001 - an optimisation; the child compiles in memory as before
        return Outcome("error", package)
