"""Single-request macOS worker for the existing SFMB1 mutation broker."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import resource
import selectors
import signal
import ssl
import subprocess
import sys
import threading
import time

_ENGINE = Path(__file__).resolve().parent
_CA = "/private/etc/ssl/cert.pem"
_MAX_FRAME = (1 << 20) + (8 << 10) + 64  # One runtime body, metadata and SFMB1 prefix.
_FILES = ("sf_mutate_fetch.py", "kernel_web_fetch.py", "kernel_reason_log.py",
          "kernel_mutate_macos_broker.py", "sf_mutate_boot.py")
# This policy is installed after importing trusted modules and before reading
# stdin. No unit, response file, workspace, keychain or home directory access.
_PROFILE = f"""(version 1)
(deny default)
(allow file-read-metadata (literal "/var"))
(allow file-read* (literal "{_CA}") (literal "/private/etc/hosts")
                  (literal "/private/var/run/resolv.conf"))
(allow mach-lookup (global-name "com.apple.dnssd.service"))
(allow network-outbound (literal "/private/var/run/mDNSResponder")
                        (remote tcp "*:80") (remote tcp "*:443"))
"""


def _watch_owner(owner: int) -> None:
    # A killed host cannot reap the broker. Stop even during a blocked read
    # without giving the network worker an open handle to the launch ledger.
    while os.getppid() == owner:
        time.sleep(0.05)
    os._exit(75)


def confine(owner: int) -> None:
    """Enter the worker sandbox once. No request is available on failure."""
    from sf_mutate_boot import activate_macos_profile

    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(12)
    for kind, ceiling in ((resource.RLIMIT_CPU, 5), (resource.RLIMIT_NOFILE, 64),
                          (resource.RLIMIT_CORE, 0), (resource.RLIMIT_FSIZE, 0)):
        resource.setrlimit(kind, (ceiling, ceiling))
    # Prime codecs before file reads are restricted to resolver and trust data.
    "example.test".encode("idna")
    "x".encode("iso-8859-1")
    activate_macos_profile(_PROFILE)
    try:
        with open(__file__, "rb"):
            raise RuntimeError("broker sandbox did not restrict file access")
    except PermissionError:
        pass
    if not ssl.create_default_context().get_ca_certs():
        raise RuntimeError("broker has no trust roots")
    if owner <= 1 or os.getppid() != owner:
        raise RuntimeError("broker owner unavailable")
    threading.Thread(target=_watch_owner, args=(owner,), daemon=True).start()


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def binding() -> dict:
    """Bind the worker to the engine's trusted modules and the system CA file."""
    python = Path(sys.executable).resolve(strict=True)
    release = (_ENGINE / "release-manifest.json").read_bytes()
    manifest = json.loads(release)["files"]
    for name in _FILES:
        if (_ENGINE / name).is_symlink() or _digest(_ENGINE / name) != manifest.get(name):
            raise ValueError("mutation broker source differs from release")
    subprocess.run(["/usr/bin/codesign", "--verify", "--strict", str(python)], env={},
                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   timeout=5, check=True)
    return {"python": str(python), "executable": _digest(python), "ca": _digest(Path(_CA)),
            "engine": hashlib.sha256(release).hexdigest(), "policy": hashlib.sha256(_PROFILE.encode()).hexdigest()}


def _exchange(process, data: bytes, deadline: float, cap: int) -> tuple[bytes, bool]:
    """Bound both sides of the pipe, including a worker stalled before its first read."""
    output = bytearray()
    with selectors.DefaultSelector() as selector:
        os.set_blocking(process.stdin.fileno(), False)
        os.set_blocking(process.stdout.fileno(), False)
        selector.register(process.stdin, selectors.EVENT_WRITE)
        selector.register(process.stdout, selectors.EVENT_READ)
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            for key, _ in selector.select(remaining):
                if key.fileobj is process.stdin:
                    try:
                        data = data[os.write(key.fd, data):]
                    except BrokenPipeError:
                        data = b""
                    if not data:
                        selector.unregister(process.stdin)
                        process.stdin.close()
                else:
                    chunk = os.read(key.fd, min(65536, cap + 1 - len(output)))
                    if not chunk:
                        selector.unregister(process.stdout)
                    output.extend(chunk)
                    if len(output) > cap:
                        return b"", True
    process.wait(timeout=max(0, deadline - time.monotonic()))
    return bytes(output), False


def qualify() -> dict:
    """Check the real sandbox and broker refusals without sending a public request."""
    if __package__:
        from .kernel_mutate_broker import parse_broker
        from .kernel_mutate_exec import LaunchSpec, MutationLimits, MutationPlatformError
    else:
        from kernel_mutate_broker import parse_broker
        from kernel_mutate_exec import LaunchSpec, MutationLimits, MutationPlatformError

    try:
        identity = binding()
        for url, domains, error_code in (("https://example.invalid/", ["allowed.invalid"], "domain_not_allowed"),
                                         ("http://127.0.0.1/", None, "non_public_address")):
            request = {"url": url, "accept": None, "domains": domains, "timeout_s": 2, "max_bytes": 256}
            spec = LaunchSpec("broker", "qualify", os.urandom(16).hex(), None, {}, {}, b"",
                              MutationLimits(wall_s=5, output_bytes=8512))
            result = launch(spec, request, identity)
            if (not result.cleanup.ok or result.timed_out or result.stdout_overflow or result.exit_code != 0
                    or parse_broker(result.stdout, max_bytes=256)[0]["error"] != error_code):
                raise ValueError("invalid broker denial")
        return identity
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        raise MutationPlatformError("macOS web broker failed qualification") from error


def launch(spec, request: dict, expected: dict, *, lease: int | None = None):
    if __package__:
        from .kernel_mutate_exec import CleanupReport, LaunchOutcome, MutationContainmentError
        from .kernel_reason_log import emit_kill
    else:
        from kernel_mutate_exec import CleanupReport, LaunchOutcome, MutationContainmentError
        from kernel_reason_log import emit_kill

    if binding() != expected:
        raise MutationContainmentError("macOS broker binding changed")
    data = json.dumps(request, separators=(",", ":"), allow_nan=False).encode()
    command = [expected["python"], "-I", "-S", "-B", str(_ENGINE / "sf_mutate_fetch.py"), str(os.getpid())]
    start = time.monotonic()
    deadline = start + min(spec.limits.wall_s, 12)
    timed_out = overflow = killed = False
    output = b""
    process = subprocess.Popen(command, cwd="/", env={"SSL_CERT_FILE": _CA, "SSL_CERT_DIR": ""},
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               close_fds=True, start_new_session=True,
                               pass_fds=() if lease is None else (lease,))
    try:
        output, overflow = _exchange(process, data, deadline, min(spec.limits.output_bytes, _MAX_FRAME))
    except (TimeoutError, subprocess.TimeoutExpired):
        timed_out = True
    finally:
        try:
            if process.poll() is None:
                process.kill()
                killed = True
            process.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise MutationContainmentError("macOS broker cleanup unverified") from error
        finally:
            process.stdin.close()
            process.stdout.close()
            elapsed = time.monotonic() - start
            if killed:
                # Keep diagnostics outside the worker budget and the replay journal.
                reason = ("exchange deadline exceeded" if timed_out else
                          "response limit exceeded" if overflow else "exchange interrupted")
                emit_kill("mutation_macos_broker", target="network worker", why=reason, journal=False)
    return LaunchOutcome(process.returncode, timed_out or process.returncode == -signal.SIGALRM,
                         output, overflow, min(elapsed, spec.limits.wall_s), None,
                         CleanupReport(True, 0, (), "network worker reaped"),
                         {"backend": "macos-broker", "launch": spec.launch})
