"""Shared OS boundary for all restricted v46 execution.

Path checks on read/grep are insufficient: model-created code can open host
files. Restricted policies therefore execute children with only the selected
workspace and installed interpreter/libraries readable, with no network.

This builder is intentionally shared by the central execution policy and the
typed observation probe. Callers must still use the policy's capability check
and resource-limited launcher; this function never supplies an unsandboxed
fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from functools import lru_cache
import os
from pathlib import Path
import platform
import re
import shutil
import site
import subprocess
import sys


@dataclass(frozen=True)
class SandboxReadGrants:
    """Exact subpath and literal read grants emitted into a macOS check profile."""

    subpaths: frozenset[Path]
    literals: frozenset[Path]

    def allows(self, path: Path) -> bool:
        if not path.is_absolute():
            return False
        lexical = Path(os.path.abspath(path))
        try:
            resolved = lexical.resolve(strict=False)
        except (OSError, RuntimeError):
            return False
        return all(
            candidate in self.literals
            or any(candidate.is_relative_to(root) for root in self.subpaths)
            for candidate in (lexical, resolved)
        )


if __package__:
    from .kernel_safe_paths import container_active, safe_home
    from .kernel_exec_capability import (executable_read_roots, executable_symlinks,
                                         public_ca_read_roots, system_runtime_read_roots)
    from .kernel_sbpl import sbpl_path_regex, sbpl_string
    from .kernel_test_python import selected_test_python
else:
    from kernel_safe_paths import container_active, safe_home
    from kernel_exec_capability import (executable_read_roots, executable_symlinks,
                                        public_ca_read_roots, system_runtime_read_roots)
    from kernel_sbpl import sbpl_path_regex, sbpl_string
    from kernel_test_python import selected_test_python


# Host task policy is read LAZILY at sandbox-build time, never frozen at import: a module imported
# before the host policy is visible (or across a config purge) must still honour it (10-06, prior run).
def host_task_network() -> str:
    return os.environ.get("STATEFRAME_TASK_NETWORK", "")


def host_task_pytest_plugins() -> str:
    return os.environ.get("STATEFRAME_TASK_PYTEST_PLUGINS", "")


def _declared_relay_dir(env: dict[str, str]) -> Path | None:
    raw = env.get("STATEFRAME_TASK_RELAY_SOCKET_DIR")
    if not raw:
        return None
    candidate = Path(raw)
    if (
        candidate.parent != Path("/tmp")
        or candidate.is_symlink()
        or not candidate.is_dir()
        or not candidate.name.startswith("stage6-pg-")
    ):
        raise RuntimeError("invalid Stage 6 relay directory")
    return candidate


# Standard install locations, used when PATH does not list the sandbox binary (an IDE, cron or a
# minimal-PATH launcher must still get the sandbox, never a silent "unavailable").
_SANDBOX_DIRS = ("/usr/bin", "/bin", "/usr/local/bin", "/usr/sbin")
NO_SANDBOX_BINARY_CONTAINER = "no sandbox binary: container"


def sandbox_executable(name: str) -> str | None:
    """Resolve sandbox-exec/bwrap from PATH, then from the standard system locations."""
    found = shutil.which(name)
    if found:
        return found
    for directory in _SANDBOX_DIRS:
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def backend() -> str:
    if sys.platform.startswith("linux") and container_active():
        return NO_SANDBOX_BINARY_CONTAINER
    name = "sandbox-exec" if platform.system() == "Darwin" else "bwrap"
    executable = sandbox_executable(name)
    if executable is None:
        raise RuntimeError(f"restricted information policy requires {name}; no unsandboxed fallback")
    return executable


@lru_cache(maxsize=16)
def _bwrap_userns_guard_supported(executable: str) -> bool:
    """Launch once per binary to learn whether the guard works here, not each command.

    Advertised flags are not enough: the guard also needs a user namespace, which hosts
    may forbid. Any failure keeps the existing launch contract instead of breaking it.
    """
    probe = [executable, "--unshare-user", "--disable-userns", "--assert-userns-disabled",
             "--ro-bind", "/", "/", "--", "/bin/sh", "-c", "exit 0"]
    try:
        result = subprocess.run(probe, capture_output=True, timeout=5, check=False,
                                env={"PATH": os.defpath, "LANG": "C", "LC_ALL": "C"})
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _interpreter_roots(selected: Path, env: dict[str, str] | None = None) -> set[str]:
    """Admit only installed Python prefixes, including virtualenvs and PATH Pythons."""
    roots: set[str] = set()
    home = safe_home(env)
    for binary in (selected, selected.resolve()):
        prefix = binary.parent.parent
        if (home is not None and prefix == home) or prefix in {
                Path("/"), Path("/Users"), Path("/home"), Path("/opt"), Path("/tmp"),
                Path("/private/tmp")}:
            continue
        library = prefix / "lib"
        if (prefix / "pyvenv.cfg").is_file() or any(
                path.is_dir() for path in library.glob("python*/site-packages")):
            roots.add(str(prefix))
    return roots


def _link_chain(path: Path, limit: int = 40) -> list[Path]:
    """Every path the kernel visits to open ``path``: each symlink hop and the final file.

    uv venvs link bin/python into ~/.local/share/uv/python/cpython-3.12-<platform>/, a
    symlinked directory; admitting only the fully resolved file left that hop unreadable
    and sandbox-exec refused to exec the interpreter (11-02).
    """
    chain: list[Path] = []
    pending = Path(os.path.abspath(path))
    for _ in range(limit):
        resolved_prefix = Path(pending.anchor)
        hop: Path | None = None
        for index, part in enumerate(pending.parts[1:], start=1):
            candidate = resolved_prefix / part
            if candidate.is_symlink():
                chain.append(candidate)
                target = Path(os.readlink(candidate))
                rest = Path(*pending.parts[index + 1:]) if index + 1 < len(pending.parts) else None
                base = target if target.is_absolute() else resolved_prefix / target
                hop = Path(os.path.normpath(base / rest if rest else base))
                break
            resolved_prefix = candidate
        if hop is None:
            chain.append(pending)
            return chain
        pending = hop
    return chain


def _program_read_roots(program: Path, env: dict[str, str] | None = None) -> set[str]:
    """Read roots for a selected executable, its system shebang, and Python install."""
    roots = {str(hop) for hop in _link_chain(program)}
    roots |= _interpreter_roots(program, env)
    if program.is_file() and os.access(program, os.X_OK):
        system_roots = system_runtime_read_roots()
        # A selected shell wrapper needs its shebang interpreter. Admit only the
        # exact chain inside installed system roots; a private shebang stays denied.
        chain = executable_read_roots(program)
        roots.update(str(hop) for hop in chain
                     if any(hop.is_relative_to(root) for root in system_roots))
        if Path("/bin/sh") in chain:
            # macOS resolves sh through this selector after opening /bin/sh.
            selector = Path("/private/var/select")
            if selector in system_roots:
                roots.add(str(selector))
                selected_shell = selector / "sh"
                if selected_shell.is_file():
                    roots.update(str(hop) for hop in executable_read_roots(selected_shell))
    return roots


def _public_ca_mount_roots() -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Return the shell capability's CA roots and non-overlapping bind targets."""
    try:
        roots = public_ca_read_roots()
    except (OSError, RuntimeError, ValueError):
        return (), ()
    resolved: set[Path] = set()
    valid_roots: list[Path] = []
    for root in roots:
        try:
            if root.is_absolute():
                resolved.add(root.resolve(strict=True))
                valid_roots.append(root)
        except (OSError, RuntimeError, ValueError):
            # A root disappearing between discovery and command construction is
            # equivalent to an unavailable optional trust store.
            continue
    mounts: list[Path] = []
    for path in sorted(resolved, key=lambda item: (len(item.parts), str(item))):
        if not any(parent.is_dir() and path.is_relative_to(parent) for parent in mounts):
            mounts.append(path)
    return tuple(dict.fromkeys(valid_roots)), tuple(mounts)


def check_sandbox_exec_denial(python: str, timeout: float = 60.0) -> str | None:
    """Start ``python`` once under the exact check sandbox; the loud message if it is refused.

    The startup probe uses a different capability profile, so it can pass while every
    check sandbox exec is refused and every check comes back as a fake RED (11-02).
    """
    import tempfile
    if __package__:
        from .kernel_check_receipts import sandbox_exec_denial, sandbox_open_denial
    else:
        from kernel_check_receipts import sandbox_exec_denial, sandbox_open_denial
    with tempfile.TemporaryDirectory(prefix="stateframe-check-sandbox-") as directory:
        try:
            read_grants: list[SandboxReadGrants] = []
            argv, env = isolated_command([python, "-I", "-B", "-c", "pass"], Path(directory),
                                         dict(os.environ), selected_python=python,
                                         read_grants_out=read_grants)
        except RuntimeError:
            return None  # no sandbox at all: the capability check reports that, not this probe
        try:
            result = subprocess.run(argv, cwd=directory, env=env, capture_output=True,
                                    text=True, timeout=timeout, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None  # not an exec refusal; the startup probe reports real failures
    output = result.stderr + "\n" + result.stdout
    if sandbox_open_denial(output, read_grants[0] if read_grants else None):
        return (f"the sandbox blocked the project interpreter at {python}: this is an environment "
                "error, not a test result (no test ran)")
    return sandbox_exec_denial(output)


def isolated_command(command: list[str], root: Path, env: dict[str, str], *,
                     readonly_workspace: bool = False,
                     generic_check: bool = False,
                     check_tool_root: str | None = None,
                     nproc_budget: int | None = None,
                     selected_python: str | None = None,
                     read_grants_out: list[SandboxReadGrants] | None = None,
                     private_pid_check: bool = False,
                     workspace_copy_out: list[Path] | None = None) -> tuple[list[str], dict[str, str]]:
    """Build the isolated argv and environment for one check.

    In container mode there is no sandbox binary: `readonly_workspace=True` then runs the
    command in a disposable copy of the workspace (see kernel_workspace_copy). The copy
    directory is appended to `workspace_copy_out` so a caller that owns the run can remove
    it after reaping; the launcher removes it as well.
    """
    container = sys.platform.startswith("linux") and container_active()
    executable = None if container else backend()
    requested_root = str(root)
    root = root.resolve()
    scratch = root / ".test-tmp"
    scratch.mkdir(exist_ok=True)
    # Second filter layer: keep it in sync with kernel_execution_policy._safe_environment,
    # which also admits host-declared task keys (STATEFRAME_TASK_ENV_KEYS). 10-03: this
    # layer re-stripped DATABASE_URL and every sample project check still died with pytest exit 4.
    if __package__:  # lazy: kernel_execution_policy imports this module at load time
        from .kernel_execution_policy import _host_task_env_keys
    else:
        from kernel_execution_policy import _host_task_env_keys
    allowed = {
        "PATH", "LANG", "LC_ALL", "PYTHONHASHSEED", "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
        "STATEFRAME_TASK_RELAY_SOCKET_DIR",
    }
    allowed |= _host_task_env_keys()
    clean = {key: value for key, value in env.items() if key in allowed}
    clean.update(HOME=str(scratch), TMPDIR=str(scratch), PYTHONDONTWRITEBYTECODE="1",
                 PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    # HOST-declared: a real project's pytest.ini can require installed plugins
    # (pytest-cov addopts, pytest-asyncio). The image's installed plugins are host
    # supplied, not model supplied. 10-03: forcing autoload off made every sample project check
    # exit 4 ("unrecognized arguments: --cov=...").
    if host_task_pytest_plugins() == "installed":
        clean.pop("PYTEST_DISABLE_PLUGIN_AUTOLOAD", None)
    relay_dir = _declared_relay_dir(clean)
    selected = Path(selected_test_python() if selected_python is None else selected_python)
    resolved_selected = selected.resolve()
    interpreter_roots = (_interpreter_roots(selected, env)
                         if selected != Path(sys.executable) else set())
    if platform.system() == "Darwin":
        readable = {"/System", "/usr", "/Library/Apple",
                    sys.prefix, sys.base_prefix, str(Path(sys.executable).parent),
                    str(Path(sys.prefix).resolve()), str(Path(sys.base_prefix).resolve()),
                    str(Path(sys.executable).resolve().parent), str(root)}
        if generic_check:
            readable.update(map(str, system_runtime_read_roots()))
        # sandbox-exec resolves a bare argv[0] itself. Admit only the host-declared
        # executable and its symlink target so PATH commands outside Python's roots
        # (for example /bin/sh or a Homebrew tool) can start.
        program = command[0]
        if generic_check and "/" in program and not Path(program).is_absolute():
            resolved_program = str((root / program).resolve())
        else:
            resolved_program = (program if Path(program).is_absolute() else
                                shutil.which(program, path=clean.get("PATH")))
        # Package-manager launchers commonly use /usr/bin/env node. Admit that
        # one installed interpreter for a host-selected package-manager command.
        if generic_check and Path(program).name in {"npm", "npx", "pnpm", "yarn"}:
            node = shutil.which("node", path=clean.get("PATH"))
            if node:
                for node_path in (Path(node), Path(node).resolve()):
                    if node_path.is_file():
                        readable.add(str(node_path))
        if resolved_program and Path(resolved_program).is_absolute():
            for executable_path in (Path(resolved_program), Path(resolved_program).resolve()):
                if (executable_path.is_file() and
                        not any(executable_path.is_relative_to(Path(allowed)) for allowed in readable)):
                    readable.add(str(executable_path))
        # The chain must start from the unresolved path the child execs (relative argv runs
        # from root): the symlink hops are exactly what a resolved path skips.
        if "/" in program and not Path(program).is_absolute():
            exec_path: Path | None = Path(os.path.abspath(root / program))
        elif resolved_program and Path(resolved_program).is_absolute():
            exec_path = Path(resolved_program)
        else:
            exec_path = None
        # Executables only: a link to a data file never widens what the child may read.
        if exec_path is not None and exec_path.is_file() and os.access(exec_path, os.X_OK):
            covered = [Path(allowed) for allowed in readable]
            readable.update(value for value in _program_read_roots(exec_path, env)
                            if not any(Path(value).is_relative_to(parent) for parent in covered))
        if selected != Path(sys.executable):
            # A selected executable can sit directly under HOME. Permit the file,
            # not its entire parent directory, before adding verified Python roots.
            readable.update((str(selected), str(resolved_selected)))
            readable.update(interpreter_roots)
            readable.update(_program_read_roots(selected, env))
        # Homebrew's launcher and dynamically linked runtime cross opt/Cellar
        # symlinks; these are installed code directories, not its var/data tree.
        if relay_dir is not None:
            readable.add(str(relay_dir))
        if any(str(p).startswith("/opt/homebrew/")
               for p in (Path(sys.executable), Path(sys.executable).resolve())):
            readable.update({"/opt/homebrew/Cellar", "/opt/homebrew/opt", "/opt/homebrew/lib"})
        readable.update(str(Path(value).resolve()) for value in site.getsitepackages())
        rules = " ".join(f"(subpath {sbpl_string(value)})" for value in sorted(readable))
        ancestors = {str(parent) for value in readable for parent in Path(value).parents}
        metadata = " ".join(f"(literal {sbpl_string(value)})" for value in sorted(ancestors))
        devices = '(subpath "/dev")'
        shared_xcrun_cache = _darwin_xcrun_shared_cache_read_filter()
        if read_grants_out is not None:
            # Record every read the profile grants, including the read-only xcrun cache literal.
            read_grants_out.append(SandboxReadGrants(
                frozenset(map(Path, readable | {"/dev"})),
                frozenset(map(Path, ancestors))
                | frozenset(path / "xcrun_db" for path in _darwin_xcrun_cache_paths())))
        # Keep ordinary interpreter Mach/IPC operations while restricting its
        # information-bearing filesystem and network capabilities explicitly.
        writable = scratch if readonly_workspace else root
        profile = ("(version 1) (allow default) (deny network*) "
                   # The launcher reads ancestor directories while resolving its
                   # executable. Permit those exact directories, not their children.
                   f"(deny file-read-data (require-not (require-any {rules} {metadata} {devices} {shared_xcrun_cache}))) "
                   f"(deny file-read-metadata (require-not (require-any {rules} {metadata} {devices} {shared_xcrun_cache}))) "
                   f"(deny file-write* (require-not (require-any (subpath {sbpl_string(str(writable))}) {devices})))")
        return [executable, "-p", profile, *command], clean
    # No host home, repository, private result tree, sockets or audit directory is mounted.
    arguments = [executable, "--die-with-parent", "--unshare-all", "--new-session",
                 "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    if private_pid_check:
        # The check command is namespace init. When it exits, Linux kills every
        # descendant, including children that called setsid or detached.
        arguments.append("--as-pid-1")
    # The HOST (never the model) may declare that checks need the container's own
    # private network, e.g. a stage6 worker whose tests reach a per-run Postgres on an
    # unpublished Docker bridge. Only then share the net namespace and expose the two
    # name-resolution files (nothing else from /etc). 10-03: without this, sample project checks
    # failed to connect to their database inside the sandbox.
    if host_task_network() == "container":
        arguments.append("--share-net")
        for path in ("/etc/hosts", "/etc/resolv.conf"):
            if os.path.exists(path):
                arguments.extend(["--ro-bind", path, path])
    # Do not mount host /etc: deployed images may place credentials and service
    # configuration there. Python and its dynamic libraries are covered by the
    # explicit runtime prefixes below; DNS is unavailable by design.
    for value in ("/usr", "/bin", "/lib", "/lib64"):
        if Path(value).exists():
            arguments.extend(["--ro-bind", value, value])
    # The loader finds libraries outside /lib and /usr/lib (a shared-library Python's
    # /usr/local/lib/libpython*.so) only through its cache, which holds library paths and
    # nothing secret. Without it such an interpreter cannot start and every check exits 127.
    if os.path.isfile("/etc/ld.so.cache"):
        arguments.extend(["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"])
    ca_roots, ca_mounts = _public_ca_mount_roots()
    prefixes ={str(Path(sys.prefix).resolve()), str(Path(sys.base_prefix).resolve())}
    prefixes.update(map(str, ca_mounts))
    if check_tool_root and generic_check and not container:
        # The root recorded when the run was prepared for the user's own test command. Every
        # rule is checked again here, and a different answer mounts nothing.
        if __package__:
            from .kernel_check_tool_root import find_tool_root, sandbox_path
        else:
            from kernel_check_tool_root import find_tool_root, sandbox_path
        tool_root, _refusal = find_tool_root(command[0], clean.get("PATH", ""), root)
        if tool_root is not None and tool_root.root == check_tool_root:
            prefixes.add(tool_root.root)
            clean["PATH"] = sandbox_path(clean["PATH"], tool_root)
    if selected != Path(sys.executable):
        prefixes.update((str(selected), str(resolved_selected)))
        prefixes.update(interpreter_roots)
    # A project venv (inside root) whose python links into a uv/pyenv install outside the
    # mounts: mount that install, and give each symlinked directory hop its real tree.
    program = command[0]
    exec_path = (Path(os.path.abspath(root / program))
                 if "/" in program and not Path(program).is_absolute()
                 else Path(program) if Path(program).is_absolute() else None)
    link_binds: list[tuple[str, str]] = []

    def bind_directory_hops(path: Path) -> None:
        for hop in _link_chain(path):
            bind = (str(hop.resolve()), str(hop))
            if (hop.is_symlink() and hop.resolve().is_dir() and not hop.is_relative_to(root)
                    and bind not in link_binds):
                link_binds.append(bind)

    if exec_path is not None and exec_path.is_file() and os.access(exec_path, os.X_OK):
        prefixes.update(_interpreter_roots(exec_path.resolve(), env))
        bind_directory_hops(exec_path)
    # The check program is not the only interpreter the sandbox execs: the process-limit
    # launcher below runs under the engine's own interpreter, and a selected test interpreter
    # can differ from the program. Either can be a venv link through a symlinked install
    # directory (uv's cpython-3.x-<platform> alias); without that hop every check exits 1 with
    # "bwrap: execvp <venv>/bin/python: No such file or directory" before the program starts.
    if nproc_budget is not None:
        bind_directory_hops(Path(sys.executable))
    if selected != Path(sys.executable) and selected.is_file() and os.access(selected, os.X_OK):
        bind_directory_hops(selected)
    mounted: list[Path] = []
    for value in sorted(prefixes):
        if value.startswith("/usr") or value in {"/", "/home", "/root"}:
            continue
        # A path inside an already read-only-mounted prefix (a venv's bin/python inside the
        # venv) is visible already; binding it again makes bwrap create a mount point inside a
        # read-only mount and fail ("Can't create file at ...").
        if any(Path(value).is_relative_to(parent) for parent in mounted):
            continue
        bind_flag = "--ro-bind-try" if Path(value) in ca_mounts else "--ro-bind"
        arguments.extend([bind_flag, value, value])
        mounted.append(Path(value))
    for source, destination in link_binds:
        if not any(Path(destination).is_relative_to(parent) for parent in mounted):
            arguments.extend(["--ro-bind", source, destination])
    try:
        ca_links = executable_symlinks(ca_roots)
    except (OSError, RuntimeError, ValueError):
        ca_links = {}
    already_readable = (*mounted, *(Path(value) for value in ("/usr", "/bin", "/lib", "/lib64")
                                    if Path(value).exists()))
    for link, target in sorted(ca_links.items(), key=lambda item: (len(item[0].parts), str(item[0]))):
        if not any(link.is_relative_to(parent) for parent in already_readable):
            arguments.extend(["--symlink", target, str(link)])
    if relay_dir is not None:
        # /tmp is a fresh sandbox tmpfs; expose only this run's relay directory.
        arguments.extend(["--bind", str(relay_dir), str(relay_dir)])
    arguments.extend(["--ro-bind" if readonly_workspace else "--bind", str(root), str(root)])
    if readonly_workspace:
        arguments.extend(["--bind", str(scratch), str(scratch)])
    if nproc_budget is not None:
        # bwrap must finish creating its namespaces before the uid-wide task
        # ceiling is installed. /tmp is private to this sandbox.
        launcher = Path(__file__).with_name("sf_launch.py").resolve()
        arguments.extend(["--ro-bind", str(launcher), "/tmp/sf_launch.py"])
        launcher = (Path(__file__).with_name("sf_launch.py").resolve()
                    if container else Path("/tmp/sf_launch.py"))
        command = [sys.executable, "-I", str(launcher), "--nproc-budget",
                   str(nproc_budget), *command]
    if container:
        return _container_command(command, clean, env, root, requested_root,
                                  readonly_workspace, workspace_copy_out)
    arguments.extend(["--chdir", str(root), "--", *command])
    return arguments, clean


def container_environment(clean: dict[str, str], env: dict[str, str]) -> dict[str, str]:
    """Container-mode environment: the shared scrub plus the same tool caches bwrap mounts.

    Without a sandbox binary the cache directories cannot be mounted read-only; their
    variables still point at the real paths so a HOME-relative default resolves after HOME
    moves to the check scratch directory.
    """
    if __package__:
        from .kernel_sandbox_env import readonly_cache_dirs, scrubbed_env
    else:
        from kernel_sandbox_env import readonly_cache_dirs, scrubbed_env
    keep = set(clean) - {"HOME", "TMPDIR"}
    scrubbed = scrubbed_env(clean, keep=keep, home=clean.get("HOME"), tmpdir=clean.get("TMPDIR"))
    scrubbed.update(readonly_cache_dirs(env))
    return scrubbed


def _container_command(command: list[str], clean: dict[str, str], env: dict[str, str],
                       root: Path, requested_root: str, readonly_workspace: bool,
                       workspace_copy_out: list[Path] | None) -> tuple[list[str], dict[str, str]]:
    """No sandbox binary: scrub the environment, and honor read-only with a disposable copy."""
    clean = container_environment(clean, env)
    if not readonly_workspace:
        # Writes must land in the live root (the model's own tools): unchanged behavior.
        return command, clean
    if __package__:
        from . import kernel_workspace_copy as workspace_copy
    else:
        import kernel_workspace_copy as workspace_copy
    copy_dir = workspace_copy.make_copy(root)
    tree = workspace_copy.tree_of(copy_dir)
    roots = tuple(dict.fromkeys((str(root), requested_root, os.path.abspath(requested_root))))
    remapped = [workspace_copy.remap(value, roots, tree) for value in command]
    for key in ("HOME", "TMPDIR"):
        if key in clean:
            clean[key] = workspace_copy.remap(clean[key], roots, tree)
    if workspace_copy_out is not None:
        workspace_copy_out.append(copy_dir)
    return workspace_copy.launcher_command(copy_dir, remapped), clean


def _darwin_user_temp_dir() -> Path:
    """Some Python builds omit Darwin's confstr names; getconf exposes them."""
    try:
        directory = os.confstr("CS_DARWIN_USER_TEMP_DIR")
    except ValueError:
        try:
            result = subprocess.run(
                ["/usr/bin/getconf", "DARWIN_USER_TEMP_DIR"], check=True,
                capture_output=True, text=True, timeout=5, cwd="/",
                env={"PATH": os.defpath, "LANG": "C", "LC_ALL": "C"})
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError("cannot determine Darwin user temporary directory via getconf") from error
        directory = result.stdout.strip()
    if not directory or not Path(directory).is_absolute():
        raise RuntimeError("cannot determine absolute Darwin user temporary directory")
    return Path(directory)


def _darwin_xcrun_cache_paths() -> list[Path]:
    """Developer shims use confstr's cache directory even with a private TMPDIR."""
    if sys.platform != "darwin":
        return []
    directory = _darwin_user_temp_dir()
    return sorted({directory, directory.resolve(strict=True)})


def _darwin_xcrun_filter() -> str:
    # Anchor both ends and exclude slashes: never grant the directory or children
    # of a cache-named directory. Admit the canonical /private path and its alias.
    return " ".join('(regex ' + sbpl_path_regex(path, "/xcrun_db-[^/]+$") + ')'
                    for path in _darwin_xcrun_cache_paths())


def _darwin_xcrun_shared_cache_read_filter() -> str:
    return " ".join(f'(literal {sbpl_string(str(path / "xcrun_db"))})'
                    for path in _darwin_xcrun_cache_paths())


_BWRAP_SPECIAL_MOUNTS = (Path("/dev"), Path("/proc"))


def _mount_points_from(mountinfo: str) -> frozenset[Path] | None:
    """Mount points (field 5) of a /proc/<pid>/mountinfo text; None when a line is malformed."""
    points = set()
    for line in mountinfo.splitlines():
        fields = line.split(" ")
        if len(fields) < 5 or not fields[4].startswith("/"):
            return None
        # The kernel escapes space, tab, newline and backslash as \ooo.
        points.add(Path(re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), fields[4])))
    return frozenset(points)


def _host_mount_points() -> frozenset[Path] | None:
    """This mount namespace's mount points, read fresh per command; None when unreadable."""
    try:
        with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as stream:
            return _mount_points_from(stream.read())
    except OSError:
        return None


def _uncovered_mounts(mounts: dict[Path, str], mount_points: frozenset[Path] | None) -> list[Path]:
    """Drop identity read-only binds that an identity read-only bind of an ancestor already shows.

    bwrap binds recursively, so --ro-bind P P under the nearest mounted ancestor --ro-bind A A exposes
    the same host tree, read-only, as A's mount already does; under a mostly-executable capability that
    is hundreds of redundant mounts, and each one costs mount-namespace work under load. A bind is kept
    when its nearest mounted ancestor is writable (the child narrows it) or /dev or /proc (bwrap's own),
    and when a host mount point lies below A and at or above P: a recursive bind omits unbindable
    submounts, so only a path inside A's own mount is guaranteed the same view. Without a readable mount
    table nothing is dropped.
    """
    if mount_points is None:
        return list(mounts)
    kept = []
    for path, flag in mounts.items():
        nearest = next((parent for parent in path.parents
                        if parent in mounts or parent in _BWRAP_SPECIAL_MOUNTS), None)
        if flag == "--ro-bind" and nearest is not None and mounts.get(nearest) == "--ro-bind":
            between = (path, *path.parents[:path.parents.index(nearest)])
            if not any(point in mount_points for point in between):
                continue
        kept.append(path)
    return kept


def _mutation_command(command, cap, executable: str, mounts: dict, shared_namespace: bool):
    """Build the payload namespace from only the qualified runtime and staged files."""
    required = {"boot", "unit", "ctl", "in", "resp"}
    if not isinstance(mounts, dict) or set(mounts) - {"hide"} != required:
        raise ValueError("mutation mounts must name boot, unit, ctl, in and resp")
    hide = mounts.get("hide", [])
    if (not isinstance(hide, list) or len(hide) > 256
            or any(not isinstance(path, str) or not os.path.isabs(path) for path in hide)):
        raise ValueError("mutation hidden paths are invalid")
    roots = {name: Path(mounts[name]).resolve(strict=True) for name in required}
    if any(not root.is_dir() for root in roots.values()):
        raise ValueError("mutation mounts must be directories")
    if cap.workspace_writable or cap.write_roots:
        raise ValueError("mutation command cannot have writable roots")
    if cap.purpose == "mutation" and cap.network != "none":
        raise ValueError("mutation payload must have no network")
    if cap.purpose == "mutation_broker" and cap.network != "full":
        raise ValueError("mutation broker requires full network")
    # The capability freezes CA read authority. Current discovery is only used
    # to mark those exact roots as optional binds if one disappears before launch.
    _, ca_mounts = _public_ca_mount_roots()
    read_roots = tuple(cap.read_roots)
    allowed = (*cap.read_roots, cap.workspace)
    if any(not any(root == admitted or admitted in root.parents for admitted in allowed)
           for root in roots.values()):
        raise ValueError("mutation mount lacks read authority")
    arguments = [executable, "--die-with-parent", "--new-session", "--as-pid-1"]
    if shared_namespace:
        arguments += ["--unshare-user", "--unshare-ipc", "--unshare-uts", "--unshare-pid"]
        if cap.network == "none":
            arguments += ["--unshare-net"]
    else:
        arguments += ["--unshare-all"]
        if cap.network == "full":
            arguments += ["--share-net"]
    if _bwrap_userns_guard_supported(executable):
        if not shared_namespace:
            arguments += ["--unshare-user"]
        arguments += ["--disable-userns", "--assert-userns-disabled"]
    arguments += ["--cap-drop", "ALL", "--proc", "/proc", "--remount-ro", "/proc",
                  "--dir", "/dev",
                  "--dev-bind", "/dev/null", "/dev/null",
                  "--dev-bind", "/dev/urandom", "/dev/urandom"]
    for link in ("/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32"):
        if os.path.islink(link):
            arguments += ["--symlink", os.readlink(link), link]
    if os.path.isfile("/etc/ld.so.cache"):
        arguments += ["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"]
    links = executable_symlinks(tuple(cap.read_roots))
    ca_mount_set = set(ca_mounts)
    for root in sorted({path.resolve(strict=True) for path in read_roots},
                       key=lambda path: (len(path.parts), str(path))):
        if root not in roots.values():
            bind_flag = "--ro-bind-try" if root in ca_mount_set else "--ro-bind"
            arguments += [bind_flag, str(root), str(root)]
    bound = [root for root in (path.resolve(strict=True) for path in read_roots)
             if root.is_dir() and root not in roots.values()]
    system_links = {Path(path) for path in ("/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32")
                    if os.path.islink(path)}
    for path, target in sorted(links.items(), key=lambda item: (len(item[0].parts), str(item[0]))):
        if path not in system_links and not any(path.is_relative_to(root) for root in bound):
            arguments += ["--symlink", target, str(path)]
    # Mask parts of a bound root (site-packages, unloadable extensions) instead of binding the
    # root entry by entry: a few hundred binds cost about a second per launch.
    for raw in sorted(set(hide)):
        path = Path(raw)
        if path.resolve(strict=True) != path or not any(root in path.parents for root in bound):
            raise ValueError("mutation hidden path lacks a bound parent")
        if path.is_dir():
            arguments += ["--tmpfs", raw, "--remount-ro", raw]
        elif path.is_file():
            arguments += ["--ro-bind", "/dev/null", raw]
        else:
            raise ValueError("mutation hidden path must be a file or directory")
    for name, target in (("boot", "/sf/boot"), ("unit", "/sf/unit"),
                         ("ctl", "/sf/ctl"), ("in", "/in"), ("resp", "/resp")):
        arguments += ["--ro-bind", str(roots[name]), target]
    arguments += ["--remount-ro", "/"]
    # The wrapper must skip site startup: it joins a fresh keyring only after Python starts.
    inner = [os.path.realpath(sys.executable), "-I", "-S", "/sf/boot/sf_launch.py",
             "--mutation-network-none" if cap.network == "none" else "--mutation-process-filter",
             json.dumps(dict(cap.env), separators=(",", ":")), *command]
    arguments += ["--chdir", "/sf/unit" if cap.purpose == "mutation" else "/",
                  "--", *inner]
    return arguments, dict(cap.env)


def capability_command(command, cap, *, platform_backend=None, shared_namespace=False,
                       single_process=False, private_pid_unit=False, mutation_mounts=None):
    """Build a shell/job boundary from explicit authority, never host test policy.

    shared_namespace is private to the Linux session supervisor: keep its PID/net
    namespaces while creating a per-command mount and user namespace. A none
    capability still gets a fresh, disconnected network namespace.
    """
    container = platform_backend == "container" or (
        sys.platform.startswith("linux") and container_active())
    if container:
        if __package__:
            from .kernel_execution_boundary import BoundaryRefused
        else:
            from kernel_execution_boundary import BoundaryRefused
        if cap.purpose in {"mutation", "mutation_broker"}:
            raise BoundaryRefused("CONTAINER_UNSUPPORTED:mutations")
        if cap.network != "full":
            if platform_backend == "container":
                raise RuntimeError("CONTAINER_NETWORK")
            raise BoundaryRefused("CONTAINER_NETWORK")
        if not cap.sandboxed:
            raise BoundaryRefused("CONTAINER_CONFLICT")
    if not cap.sandboxed:
        return list(command), dict(cap.env)
    selected = platform_backend or (
        "container" if container
        else "sandbox-exec" if platform.system() == "Darwin" else "bwrap")
    if selected not in {"sandbox-exec", "bwrap", "container"}:
        raise ValueError("execution backend must be sandbox-exec or bwrap")
    if cap.purpose in {"mutation", "mutation_broker"}:
        if selected == "sandbox-exec":
            # The mutation boot applies its final sandbox before importing unit code.
            if mutation_mounts is None:
                raise ValueError("mutation mounts are required")
            return list(command), dict(cap.env)
        executable = sandbox_executable("bwrap")
        if executable is None:
            raise RuntimeError("mutation execution requires bwrap")
        return _mutation_command(command, cap, executable, mutation_mounts, shared_namespace)
    if selected == "container":
        launcher = Path(__file__).with_name("sf_launch.py").resolve()
        wrapped = [os.path.realpath(sys.executable), "-I", str(launcher),
                   "--network-none" if cap.network == "none" else "--process-filter",
                   json.dumps(dict(cap.env), separators=(",", ":")), *command]
        return wrapped, dict(cap.env)
    executable = sandbox_executable(selected)
    if executable is None:
        raise RuntimeError(f"execution capability requires {selected}; no unsandboxed fallback")
    reads = set(cap.read_roots) | set(cap.write_roots) | {cap.workspace,
            Path(__file__).with_name("sf_launch.py").resolve()}
    writes = set(cap.write_roots) | ({cap.workspace} if cap.workspace_writable else set())
    if selected == "sandbox-exec":
        cache_filter = _darwin_xcrun_filter()
        shared_cache_read_filter = _darwin_xcrun_shared_cache_read_filter()
        def filters(paths):
            return " ".join(f"(subpath {sbpl_string(str(p))})" for p in sorted(paths))
        ancestors = {p for root in reads for p in root.parents}
        metadata = " ".join(f"(literal {sbpl_string(str(p))})" for p in sorted(ancestors))
        devices = '(literal "/dev/null") (literal "/dev/zero") (literal "/dev/random") (literal "/dev/urandom") (literal "/dev/fd")'
        profile = ("(version 1) (allow default) "
                   f"(deny file-read* (require-not (require-any {filters(reads)} {metadata} {devices} {cache_filter} {shared_cache_read_filter}))) "
                   f"(deny file-write* (require-not (require-any {filters(writes)} {cache_filter} (literal \"/dev/null\")))) ")
        if single_process:
            profile += "(deny process-fork) "
        if cap.network != "full":
            profile += "(deny network*) "
        if cap.network == "loopback":
            profile += ('(allow network-inbound (local ip "localhost:*")) '
                        '(allow network-outbound (remote ip "localhost:*")) ')
        return [executable, "-p", profile, *command], dict(cap.env)
    arguments = [executable, "--die-with-parent"]
    if shared_namespace:
        arguments += ["--unshare-user", "--unshare-ipc", "--unshare-uts"]
        if cap.network == "none":
            arguments += ["--unshare-net"]
        # Each command gets its own PID namespace and a procfs of only its own processes:
        # the supervisor's root and fds stay hidden, while tools that read /proc (df, ps,
        # free, mount) work. The supervisor still sees every nested descendant in its table,
        # and orphans die with the command's namespace instead of reparenting to it.
        arguments += ["--unshare-pid", "--proc", "/proc"]
    else:
        arguments += ["--unshare-all", "--new-session", "--proc", "/proc"]
        if private_pid_unit:
            arguments += ["--as-pid-1"]
        if cap.network == "full":
            arguments += ["--share-net"]
    # Refuse further user namespaces when this binary and host can enforce it. The guard
    # needs a user namespace of its own: --unshare-all only tries one, and running as root
    # skips it, so request it explicitly. Otherwise keep the existing contract.
    if _bwrap_userns_guard_supported(executable):
        if not shared_namespace:
            arguments += ["--unshare-user"]
        arguments += ["--disable-userns", "--assert-userns-disabled"]
    arguments += ["--dev", "/dev", "--cap-drop", "ALL"]
    # Merged-/usr distributions make /lib, /bin, ... symlinks. Capability roots are resolved,
    # so recreate those links or the ELF loader (/lib/ld-linux-*.so) is missing in the sandbox.
    for link in ("/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32"):
        if os.path.islink(link):
            arguments += ["--symlink", os.readlink(link), link]
    # The loader finds libraries outside /lib and /usr/lib (e.g. /usr/local/lib/libpython*.so)
    # only through its cache; it holds library paths, nothing secret. The rest of /etc stays out.
    if os.path.isfile("/etc/ld.so.cache"):
        arguments += ["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"]
    # Parent mounts first, narrower mounts last; writable roots are explicit.
    # Bind resolved targets, then recreate uncovered aliases. Binding a symlink
    # follows it and can hide a required directory link or create the wrong tree.
    if __package__:
        from .kernel_exec_capability import executable_symlinks
    else:
        from kernel_exec_capability import executable_symlinks
    links = executable_symlinks(tuple(reads))
    mounts = {p.resolve(strict=True): "--ro-bind" for p in reads}
    mounts.update({p: "--bind" for p in writes})
    # Each bind is a mount in a fresh user namespace; capability roots list every PATH executable,
    # and ~400 redundant mounts cost 1.5-3 s per command on Linux 7.0. Only binds that add something
    # are emitted (see _uncovered_mounts for when a child bind is already covered).
    for path in sorted(_uncovered_mounts(mounts, _host_mount_points()), key=lambda p: (len(p.parts), str(p))):
        arguments += [mounts[path], str(path), str(path)]
    system_links = {Path(p) for p in ("/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32")
                    if os.path.islink(p)}
    for path, target in sorted(links.items(), key=lambda item: (len(item[0].parts), str(item[0]))):
        if path not in system_links and not any(parent in mounts for parent in path.parents):
            arguments += ["--symlink", target, str(path)]
    # bwrap builds the root as a writable tmpfs and creates missing parents there; without this a
    # write outside every declared root "succeeds" into throwaway memory. Bind mounts keep their mode.
    arguments += ["--remount-ro", "/"]
    command = [os.path.realpath(sys.executable), "-I", str(Path(__file__).with_name("sf_launch.py").resolve()),
               "--network-none" if cap.network == "none" else "--process-filter",
               json.dumps(dict(cap.env), separators=(",", ":")), *command]
    arguments += ["--chdir", str(cap.workspace), "--", *command]
    return arguments, dict(cap.env)
