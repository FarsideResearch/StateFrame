"""Supervisor RPC waits end on no progress or a lost supervisor, never on elapsed time."""
import socket
import subprocess
import sys
import time
from textwrap import dedent
from types import SimpleNamespace

import pytest

from _timeouts import scaled
import kernel_exec_session
from kernel_exec_session import ExecSession, ExecSessionError
from kernel_exec_tracker import capture_launch_identity

FAKE = dedent("""
    import json, os, socket, sys, time
    mode, hold = sys.argv[1], float(sys.argv[2])
    peer = socket.socket(fileno=0)
    data = b""
    while b"\\n" not in data:
        data += peer.recv(65536)
    rid = json.loads(data.partition(b"\\n")[0])["rid"]
    if mode == "exit":
        os._exit(3)
    if mode == "idle":
        time.sleep(hold)  # one sleep: no wakeups that would tick CPU time
    end = time.monotonic() + hold
    while mode == "busy" and time.monotonic() < end:
        pass
    peer.sendall(json.dumps({"rid": rid, "value": "answered"}).encode() + b"\\n")
    time.sleep(60)
""")


@pytest.fixture
def supervised(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_EXEC_RPC_SECONDS", "1")
    started = []

    def start(mode, hold):
        session = ExecSession(tmp_path)
        parent, child = socket.socketpair()
        process = subprocess.Popen([sys.executable, "-c", FAKE, mode, str(hold)], stdin=child,
                                   start_new_session=True)
        child.close()
        capture_launch_identity(process, session_leader=True)
        window = kernel_exec_session.rpc_timeout_seconds()
        parent.settimeout(window)
        session._process = process
        session._control = parent
        started.append((process, parent))
        return session, window

    yield start
    for process, parent in started:
        parent.close()
        process.kill()
        process.wait()


@pytest.mark.host_sandbox
def test_busy_supervisor_answering_after_three_windows_is_waited_for(supervised):
    session, window = supervised("busy", 3 * kernel_exec_session.rpc_timeout_seconds())
    assert session._rpc({"op": "slow"})["value"] == "answered"
    assert session._control.gettimeout() == pytest.approx(window)


@pytest.mark.host_sandbox
def test_idle_supervisor_times_out_after_one_window(supervised):
    session, window = supervised("idle", 120)
    started = time.monotonic()
    with pytest.raises(ExecSessionError, match="execution supervisor did not answer within") as caught:
        session._rpc({"op": "stuck"})
    elapsed = time.monotonic() - started
    assert not caught.value.supervisor_lost
    assert window <= elapsed <= window + scaled(3)


@pytest.mark.host_sandbox
def test_exited_supervisor_is_reported_lost_promptly(supervised):
    session, window = supervised("exit", 0)
    session._control.settimeout(30.0)
    started = time.monotonic()
    with pytest.raises(ExecSessionError, match="execution supervisor exited") as caught:
        session._rpc({"op": "gone"})
    assert caught.value.supervisor_lost
    assert time.monotonic() - started < scaled(5)


@pytest.mark.host_sandbox
def test_silent_supervisor_without_pid_keeps_the_fixed_window(tmp_path):
    session = ExecSession(tmp_path)
    parent, child = socket.socketpair()
    try:
        parent.settimeout(0.2)
        session._control = parent
        with pytest.raises(ExecSessionError, match="did not answer within 0.2 s"):
            session._rpc({"op": "nobody"})
    finally:
        parent.close()
        child.close()


@pytest.mark.parametrize("peer_reply", [b'reply', b""], ids=["live-peer", "real-eof"])
def test_rpc_reads_the_peer_after_the_launcher_exits(tmp_path, monkeypatch, peer_reply):
    """After one timeout, the peer can answer or actually close independently of its launcher."""
    session = ExecSession(tmp_path)
    session._process = SimpleNamespace(pid=123, poll=lambda: 0)
    monkeypatch.setattr(kernel_exec_session, "_launch_unit_progress", lambda *_: None)

    class DelayedPeer:
        def __init__(self):
            self.reads = 0
            self.timeout = 2.0

        def settimeout(self, timeout):
            self.timeout = timeout

        def recv(self, _size):
            self.reads += 1
            if self.reads == 1:
                raise TimeoutError
            return peer_reply

    peer = DelayedPeer()
    session._control = peer
    progress = kernel_exec_session.NoProgressWindow(session._process)

    assert session._recv_with_progress(2.0, progress) == peer_reply
    assert peer.reads == 2
    assert peer.timeout == 2.0
