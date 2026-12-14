"""Trusted init. A single disconnected job uses the shipped Linux executor."""
import base64
import json
import os
from pathlib import Path
import re
import socket
import struct
import sys
import time

sys.path.insert(0, "/engine")


def receive(channel, count):
    data = bytearray()
    while len(data) < count:
        chunk = channel.recv(min(65536, count - len(data)))
        if not chunk:
            raise EOFError
        data.extend(chunk)
    return data


def unpack(directory, files):
    directory.mkdir(mode=0o700)
    paths = {}
    for name, value in files.items():
        if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,255}", name) or name in {".", ".."}:
            raise ValueError("bad filename")
        paths[name] = directory / name
        with paths[name].open("xb") as stream:
            stream.write(base64.b64decode(value, validate=True))
    return paths


def execute(request):
    from kernel_mutate_exec import LaunchSpec, MutationExecutor, MutationLimits

    if request["role"] not in {"payload", "validator", "smoke"}:
        raise ValueError("offline guests do not service broker traffic")
    root = Path("/tmp/work")
    root.mkdir(mode=0o700)
    digest = request["digest"]
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("bad unit digest")
    unit = root / digest
    unpack(unit, request["unit"])
    inputs = unpack(root / "inputs", request["inputs"])
    responses = unpack(root / "responses", request["responses"])
    limits = MutationLimits(**request["limits"])
    spec = LaunchSpec(request["role"], request["call"], request["launch"], unit, inputs,
                      responses, base64.b64decode(request["stdin"], validate=True), limits,
                      budget_after_ready=request["hook"],
                      trigger_deadline=(None if request["remaining"] is None else
                                        time.monotonic() + request["remaining"]))
    runtime = root / "runtime"
    runtime.mkdir(mode=0o700)
    with MutationExecutor(runtime, network_envelope="none", brokered_inputs=True,
                          guest_ldd=Path("/guest.ldd").read_text()) as executor:
        result = executor.run(spec)
        if not result.cleanup.ok:
            raise RuntimeError("unclean launch")
    return {"launch": spec.launch, "exit": result.exit_code, "timeout": result.timed_out,
            "output": base64.b64encode(result.stdout).decode("ascii"), "overflow": result.stdout_overflow,
            "cpu": result.cpu_s, "wall": result.wall_s}


def main():
    for _ in range(100):
        channel = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
        try:
            channel.connect((socket.VMADDR_CID_HOST, 4050))
            break
        except OSError:
            channel.close()
            time.sleep(0.02)
    else:
        raise ConnectionError("owner unavailable")
    os.setgroups([])
    os.setgid(1000)
    os.setuid(1000)
    os.environ["HOME"] = "/tmp"
    os.chdir("/tmp")
    count, = struct.unpack(">I", receive(channel, 4))
    if not 0 < count <= 64 << 20:
        raise ValueError("invalid request")
    try:
        request = json.loads(receive(channel, count))
        result = execute(request)
    except Exception as error:
        result = {"failure": type(error).__name__}
    data = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
    channel.sendall(struct.pack(">I", len(data)) + data)
    # Only the owner can confirm the VM has stopped and release a result.
    channel.recv(1)


if __name__ == "__main__":
    main()
