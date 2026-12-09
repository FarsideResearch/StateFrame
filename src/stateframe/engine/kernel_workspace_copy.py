"""Disposable workspace copies for read-only runs where no sandbox can mount the root read-only.

In container mode there is no bwrap/sandbox-exec, so `readonly_workspace=True` cannot be a
read-only bind. Instead the workspace is copied (reflink when the filesystem supports it)
into a private per-uid directory and the command runs there; writes land in the copy and
the copy is removed afterwards.

Lifecycle:
- The engine creates the copy (`make_copy`) and records itself as owner.
- The command is wrapped with this file as a launcher (`launcher_command`). The launcher
  records itself as owner, runs the command with cwd inside the copy, and removes the copy
  when the command ends, including on SIGTERM/SIGINT/SIGHUP.
- A caller that owns the whole run (run_sandboxed) also removes the copy after reaping.
- A launcher killed by SIGKILL cannot clean up; `sweep_stale` removes copies whose owner
  process is gone. A copy with a live owner is never removed, whatever its age.

Location: a per-uid directory beside the workspace (same filesystem, so `cp --reflink`
clones instead of copying on btrfs/xfs); the temp directory only when that is not writable.
A temp directory on tmpfs holds the whole copy in RAM for the length of the run. Measured:
a 200 MB, 2,000-file tree copies in about 0.6-0.75 s on ext4 and tmpfs without reflink.

This file is also executed directly with `python -I`, so it imports only the stdlib.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_PREFIX = "stateframe-ws-copies"
_COPY_PREFIX = "ws-"
_OWNER_FILE = "owner"
_TREE_NAME = "tree"
_LOGGER = logging.getLogger(__name__)
# Copy bases used by this process (beside workspaces, plus the temp directory).
_KNOWN_BASES: set[Path] = set()
_LAST_COPY: dict[str, object] = {}
# A copy with no recorded owner (creation interrupted) is removed only after this age.
UNOWNED_GRACE_SECONDS = 3600.0


class WorkspaceCopyError(RuntimeError):
    """The disposable copy could not be created; callers fail closed (no bare run)."""


def copies_base(parent: Path | None = None) -> Path:
    """Private per-uid directory holding copies; refuses a planted or foreign one.

    `parent` None means the temp directory (the last-resort location).
    """
    base = Path(tempfile.gettempdir() if parent is None else parent) / f"{_PREFIX}-{os.getuid()}"
    try:
        base.mkdir(mode=0o700, exist_ok=True)
        info = os.lstat(base)
    except OSError as error:
        raise WorkspaceCopyError(f"workspace copy directory unavailable: {error}") from error
    if not _is_private_base(base):
        raise WorkspaceCopyError("workspace copy directory is not a private directory of this user")
    _KNOWN_BASES.add(base)
    return base


def _select_base(root: Path) -> Path:
    """Prefer a directory beside the workspace (same filesystem, so reflink can work);
    the temp directory is the last resort."""
    parent = root.parent
    try:
        if (parent != Path(parent.anchor) and os.stat(parent).st_dev == os.stat(root).st_dev
                and os.access(parent, os.W_OK | os.X_OK)):
            return copies_base(parent)
    except (OSError, WorkspaceCopyError):
        pass
    return copies_base()


def last_copy() -> dict[str, object] | None:
    """Where the most recent copy in this process went and whether reflink was used."""
    return dict(_LAST_COPY) if _LAST_COPY else None


def _is_private_base(path: Path) -> bool:
    """True for a real per-uid copies directory owned by this user and closed to others."""
    if path.name != f"{_PREFIX}-{os.getuid()}":
        return False
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077


def _process_start(pid: int) -> str | None:
    """Kernel start time of `pid` (Linux), '' where unknown, None when the pid is gone."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass  # Exists, owned by someone else.
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
        return raw[raw.rfind(")") + 2:].split()[19]
    except (OSError, IndexError):
        return ""


def _write_owner(copy_dir: Path, pid: int) -> None:
    start = _process_start(pid) or ""
    temporary = copy_dir / f".{_OWNER_FILE}.{pid}"
    temporary.write_text(f"{pid} {start}\n", encoding="ascii")
    os.replace(temporary, copy_dir / _OWNER_FILE)


def _owner_alive(copy_dir: Path) -> bool | None:
    """True/False for a recorded owner, None when no owner is recorded."""
    try:
        fields = (copy_dir / _OWNER_FILE).read_text(encoding="ascii").split()
        pid = int(fields[0])
    except (OSError, ValueError, IndexError):
        return None
    recorded = fields[1] if len(fields) > 1 else ""
    current = _process_start(pid)
    if current is None:
        return False
    # A reused pid has a different start time.
    return not (recorded and current and recorded != current)


def tree_of(copy_dir: Path) -> Path:
    return copy_dir / _TREE_NAME


def discard(copy_dir: Path) -> None:
    """Remove one copy. Never follows symlinks; only paths inside our own base."""
    copy_dir = Path(os.path.abspath(copy_dir))
    # Validate the copy structurally, not against tempfile.gettempdir(): the launcher runs
    # with TMPDIR pointed into the copy, so its temp dir is not the engine's.
    if not copy_dir.name.startswith(_COPY_PREFIX) or not _is_private_base(copy_dir.parent):
        return

    def make_writable(function, path, _info):  # noqa: ANN001 - shutil callback
        # Workspace code may leave read-only directories; fix the parent and retry once.
        try:
            parent = os.path.dirname(path)
            if not os.path.islink(parent):
                os.chmod(parent, 0o700)
            function(path)
        except OSError:
            pass

    if os.path.islink(copy_dir) or not copy_dir.exists():
        return
    # shutil.rmtree unlinks symlinks rather than following them.
    if sys.version_info >= (3, 12):
        shutil.rmtree(copy_dir, onexc=make_writable)
    else:
        shutil.rmtree(copy_dir, onerror=make_writable)


def sweep_stale(now: float | None = None) -> list[Path]:
    """Remove copies whose owner is dead, or ownerless ones past the grace age.

    Sweeps the temp-directory base and every base this process has used.
    """
    removed: list[Path] = []
    try:
        copies_base()
    except WorkspaceCopyError:
        pass
    entries: list[Path] = []
    for base in sorted(_KNOWN_BASES):
        if not _is_private_base(base):
            continue
        try:
            entries.extend(base.iterdir())
        except OSError:
            continue
    moment = time.time() if now is None else now
    for entry in entries:
        if not entry.name.startswith(_COPY_PREFIX) or entry.is_symlink() or not entry.is_dir():
            continue
        alive = _owner_alive(entry)
        if alive:
            continue
        if alive is None:
            try:
                if moment - entry.lstat().st_mtime < UNOWNED_GRACE_SECONDS:
                    continue
            except OSError:
                continue
        discard(entry)
        removed.append(entry)
    return removed


def make_copy(root: Path) -> Path:
    """Copy `root` into a fresh private directory; returns the copy directory."""
    base = _select_base(root)
    sweep_stale()
    copy_dir = Path(tempfile.mkdtemp(prefix=_COPY_PREFIX, dir=base))
    reflink = False
    try:
        _write_owner(copy_dir, os.getpid())
        tree = tree_of(copy_dir)
        cp = shutil.which("cp", path="/usr/bin:/bin")
        if cp and sys.platform.startswith("linux"):
            # -a keeps symlinks as symlinks (never follows out of the root). Reflink first:
            # free on btrfs/xfs; it fails fast elsewhere and the byte copy runs instead.
            completed = _cp(cp, "always", root, tree)
            reflink = completed.returncode == 0
            if not reflink:
                if tree.exists() or tree.is_symlink():
                    shutil.rmtree(tree)
                completed = _cp(cp, "never", root, tree)
            if completed.returncode != 0:
                raise WorkspaceCopyError("workspace copy failed: "
                                         + completed.stderr.decode("utf-8", "replace")[-300:])
        else:
            shutil.copytree(root, tree, symlinks=True)
    except BaseException as error:
        discard(copy_dir)
        if isinstance(error, (OSError, shutil.Error)):
            raise WorkspaceCopyError(f"workspace copy failed: {error}") from error
        raise
    record = {"root": str(base), "beside_workspace": base.parent == root.parent, "reflink": reflink}
    if record != _LAST_COPY:
        _LOGGER.info("workspace copy location %s beside_workspace=%s reflink=%s",
                     record["root"], record["beside_workspace"], reflink)
    _LAST_COPY.clear()
    _LAST_COPY.update(record)
    return copy_dir


def _cp(cp: str, reflink: str, root: Path, tree: Path) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run([cp, "-a", f"--reflink={reflink}", "--", str(root), str(tree)],
                          stdin=subprocess.DEVNULL, capture_output=True, check=False)


def remap(value: str, roots: tuple[str, ...], tree: Path) -> str:
    """Point every mention of the live root in an argument at the copy.

    Covers a bare path argument and a root embedded in inline code or an option value
    (`-c "sys.path[:0] = ['/ws/src']"`, `--rootdir=/ws`). A mention counts only when the
    root is followed by a path separator or a non-name character, so `/ws` never
    rewrites `/wsx`.

    Limit: the rewrite is textual. A string in inline code that equals the root but is not
    used as a path (a dict key, a message) is rewritten too. That only changes what the
    check sees inside its copy; nothing it does can reach the live root through it.
    """
    for root in sorted({r.rstrip("/") for r in roots if r.rstrip("/")}, key=len, reverse=True):
        pattern = re.compile(r"(?<![\w.\-])" + re.escape(root) + r"(?![\w.\-])")
        value = pattern.sub(lambda _match: str(tree), value)
    return value


def launcher_command(copy_dir: Path, command: list[str]) -> list[str]:
    return [os.path.realpath(sys.executable), "-I", str(Path(__file__).resolve()),
            "run", str(copy_dir), "--", *command]


def _die_with_launcher() -> None:
    """Linux: the command dies if this launcher is SIGKILLed (a caller's subprocess timeout
    kills only its direct child); otherwise it would keep running in an orphaned copy."""
    if not sys.platform.startswith("linux"):
        return
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        os._exit(126)
    if os.getppid() == 1:  # The launcher died before prctl took effect.
        os._exit(126)


def _run(copy_dir: Path, command: list[str]) -> int:
    child: subprocess.Popen[bytes] | None = None

    def forward(signum, _frame):  # noqa: ANN001 - signal callback
        if child is not None and child.poll() is None:
            child.send_signal(signum)

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, forward)
    try:
        _write_owner(copy_dir, os.getpid())
        # close_fds=False keeps the reporting pipes the engine passed to this process.
        child = subprocess.Popen(command, cwd=str(tree_of(copy_dir)), close_fds=False,
                                 preexec_fn=_die_with_launcher)
        while True:
            try:
                return child.wait()
            except InterruptedError:
                continue
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.wait()
        discard(copy_dir)


def main(argv: list[str]) -> int:
    if len(argv) < 4 or argv[0] != "run" or argv[2] != "--":
        print("usage: kernel_workspace_copy.py run <copy_dir> -- <command...>", file=sys.stderr)
        return 2
    code = _run(Path(argv[1]), argv[3:])
    if code < 0:
        signal.signal(-code, signal.SIG_DFL)
        os.kill(os.getpid(), -code)
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
