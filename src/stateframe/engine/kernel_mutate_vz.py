"""One offline Virtualization.framework guest per mutation launch on Apple silicon."""
from __future__ import annotations

import base64
from contextlib import contextmanager, ExitStack
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import stat
import struct
import subprocess
import time

if __package__:
    from .kernel_mutate_wire import strict_loads
    from .kernel_safe_paths import safe_home
else:
    from kernel_mutate_wire import strict_loads
    from kernel_safe_paths import safe_home


_ENGINE = Path(__file__).resolve().parent
_ASSETS = {"owner": 8 << 20, "Image": 128 << 20, "initrd": 192 << 20}
_MAX_REPLY = 2 << 20
# Changes to the trusted recipe must also invalidate the engine-bound install.
RECIPE_SHA256 = "4db2e880b8fc0238d355425ad55dcc119efbe471c640a085e6572742f1552083"


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def installation():
    # Profiles and repository-controlled environment must never select an executable.
    home = safe_home(env={})
    if home is None or not home.is_absolute() or home == home.parent or ".." in home.parts or not home.is_dir():
        raise ValueError("macOS guest requires a valid account home")
    return home / ".stateframe" / ("macos-vz-" + _digest(_ENGINE / "release-manifest.json"))


def installed():
    try:
        return platform.machine() == "arm64" and (installation() / "binding.json").is_file()
    except (OSError, ValueError):
        return False


def binding():
    root = installation()
    if platform.machine() != "arm64":
        raise ValueError("macOS mutations require Apple silicon")
    for path in (root.parent, root):
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise ValueError("unsafe macOS guest directory")
    for name, limit in {**_ASSETS, "binding.json": 1024}.items():
        info = (root / name).lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1
                or info.st_mode & 0o022 or not 0 < info.st_size <= limit):
            raise ValueError("unsafe macOS guest artifact")
    actual = {name: _digest(root / name) for name in _ASSETS}
    actual["engine"] = _digest(_ENGINE / "release-manifest.json")
    if strict_loads((root / "binding.json").read_bytes()) != actual:
        raise ValueError("macOS guest integrity check failed")
    if subprocess.run(["/usr/bin/codesign", "--verify", "--strict", str(root / "owner")],
                      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                      env={}, timeout=5).returncode:
        raise ValueError("macOS guest owner signature invalid")
    return {"os": "Darwin", "kernel": platform.release(), "arch": platform.machine(),
            "backend": "macos-vz", "assets": actual,
            "closure_digest": hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest(),
            "sdk_digest": _digest(_ENGINE / "sf_mutate_sdk.py"),
            "boot_digest": _digest(_ENGINE / "sf_mutate_boot.py")}


def _pack(directory, limit, count):
    files = {}
    for path in directory.iterdir():
        if len(files) >= count:
            raise ValueError("too many guest inputs")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
                raise ValueError("invalid guest input")
            data = stream.read(info.st_size + 1)
            if len(data) != info.st_size:
                raise ValueError("guest input changed")
            limit -= len(data)
            files[path.name] = base64.b64encode(data).decode("ascii")
    return files


def _request(spec, stage):
    if spec.role == "broker" or spec.unit_dir is None:
        raise ValueError("macOS guests require a local mutation unit")
    message = {"role": spec.role, "launch": spec.launch, "call": spec.call,
               "digest": spec.unit_dir.name, "limits": asdict(spec.limits),
               "hook": spec.budget_after_ready,
               "remaining": (None if spec.trigger_deadline is None else
                             max(0.0, spec.trigger_deadline - time.monotonic())),
               "stdin": base64.b64encode(spec.stdin_doc).decode("ascii"),
               "unit": _pack(stage / "unit", 1 << 20, 32),
               "inputs": _pack(stage / "in", 16 << 20, 16),
               "responses": _pack(stage / "resp", 16 << 20, 16)}
    data = json.dumps(message, separators=(",", ":"), allow_nan=False).encode()
    if len(data) > 64 << 20:
        raise ValueError("oversized guest request")
    return struct.pack(">I", len(data)) + data


def _reply(data, spec):
    if len(data) < 5 or len(data) > _MAX_REPLY + 4 or struct.unpack_from(">I", data)[0] != len(data) - 4:
        raise ValueError("invalid guest frame")
    record = strict_loads(data[4:])
    fields = {"launch", "exit", "timeout", "output", "overflow", "wall", "cpu"}
    if (not isinstance(record, dict) or set(record) != fields or record["launch"] != spec.launch
            or type(record["timeout"]) is not bool or type(record["overflow"]) is not bool
            or not isinstance(record["output"], str)
            or (record["exit"] is not None and type(record["exit"]) is not int)
            or type(record["wall"]) not in (int, float) or not 0 <= record["wall"] <= 150
            or not math.isfinite(record["wall"]) or record["cpu"] is not None):
        raise ValueError("invalid guest outcome")
    output = base64.b64decode(record["output"], validate=True)
    if len(output) > spec.limits.output_bytes:
        raise ValueError("oversized guest output")
    return record, output


def _capacity():
    """Use a second 768 MiB guest only with ample host headroom."""
    if platform.system() != "Darwin":
        return 1
    try:
        pressure = subprocess.run(["/usr/bin/memory_pressure", "-Q"], cwd="/", env={},
                                  capture_output=True, timeout=1, check=False)
        if pressure.returncode:
            return 0
        match = re.search(rb"System-wide memory free percentage:\s*(\d+)%", pressure.stdout)
        if not match:
            return 0
        free = int(match[1])
        if not 15 <= free <= 100:
            return 0
        if free < 30:
            return 1
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0
    try:
        total = subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], cwd="/",
                                        env={}, stderr=subprocess.DEVNULL, timeout=1)
        return 2 if int(total) >= 24 << 30 else 1
    except (OSError, ValueError, subprocess.SubprocessError):
        return 1


@contextmanager
def _lock(lock, mode):
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_nlink != 1 or info.st_mode & 0o077):
            raise ValueError("unsafe macOS guest lock")
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
        yield fd
    finally:
        os.close(fd)


@contextmanager
def slot(*, wait_s=0.0):
    """Older owners take an exclusive lock. Two-slot owners share it plus a numbered lease."""
    if __package__:
        from .kernel_mutate_exec import MutationAdmissionBusy
    else:
        from kernel_mutate_exec import MutationAdmissionBusy

    root = installation().parent
    deadline = time.monotonic() + wait_s
    while True:
        capacity = _capacity()
        with ExitStack() as held:
            leases = None
            if capacity:
                try:
                    mode = fcntl.LOCK_SH if capacity == 2 else fcntl.LOCK_EX
                    guard = held.enter_context(_lock(root / "macos-vz.lock", mode))
                    for index in range(capacity):
                        try:
                            number = held.enter_context(_lock(root / f"macos-vz.{index}.lock", fcntl.LOCK_EX))
                        except BlockingIOError:
                            continue
                        leases = (guard, number)
                        break
                except BlockingIOError:
                    pass
            if leases is not None:
                yield leases
                return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise MutationAdmissionBusy("macOS guest slots busy" if capacity else "macOS memory pressure")
        time.sleep(min(remaining, 0.2))


def launch(spec, stage, leases, expected):
    if __package__:
        from .kernel_mutate_exec import CleanupReport, LaunchOutcome, MutationContainmentError
    else:
        from kernel_mutate_exec import CleanupReport, LaunchOutcome, MutationContainmentError

    if binding() != expected:
        raise MutationContainmentError("macOS runtime changed after qualification")
    payload = _request(spec, stage)
    root = installation()
    started = time.monotonic()
    try:
        # Only the trusted, signed owner can write to stdout. It caps the frame
        # and releases it only from VZ's successful stop completion callback.
        budget = math.ceil(spec.limits.wall_s) + 15
        result = subprocess.run([str(root / "owner"), str(root), str(leases[0]), spec.launch,
                                 spec.call, spec.role, str(os.getpid()), str(budget)], cwd="/", env={},
                                input=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                timeout=budget + 5, pass_fds=leases, start_new_session=True)
        if result.returncode == 76 and not result.stdout:
            return LaunchOutcome(None, True, b"", False, spec.limits.wall_s, None,
                                 CleanupReport(True, 0, (), "VZ stopped on deadline"),
                                 {"backend": "macos-vz", "launch": spec.launch})
        result.check_returncode()
        record, output = _reply(result.stdout, spec)
    except (OSError, ValueError, subprocess.SubprocessError, RecursionError) as error:
        raise MutationContainmentError("macOS guest stop or response unverified") from error
    elapsed = time.monotonic() - started
    identity = {"backend": "macos-vz", "launch": spec.launch}
    # One vCPU bounds payload CPU by host elapsed time, including boot and
    # teardown. Never use a guest-supplied clock to release reservations.
    return LaunchOutcome(record["exit"], record["timeout"], output, record["overflow"],
                         min(spec.limits.wall_s, elapsed), min(spec.limits.cpu_s, elapsed),
                         CleanupReport(True, 0, (), "VZ stopped"), identity)
