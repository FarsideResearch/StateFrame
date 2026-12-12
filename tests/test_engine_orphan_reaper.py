"""The engine reaps adopted orphans during the run without stealing any owner's exit status."""
import os
import subprocess
import sys
from pathlib import Path
import textwrap
from textwrap import dedent

import pytest
from _timeouts import scaled

SRC = Path(__file__).resolve().parents[1] / "src"

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux orphan adoption")

_PRELUDE = """
import functools, os, signal, subprocess, sys, time
print = functools.partial(print, flush=True)
sys.path.insert(0, sys.argv[1])
from stateframe import _child

def zombie_children():
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as handle:
                fields = handle.read().rsplit(b")", 1)[1].split()
        except OSError:
            continue
        if fields[0] == b"Z" and int(fields[1]) == os.getpid():
            found.append(int(entry))
    return found

def orphan(delay=0.0):
    # child forks a grandchild and exits first; the grandchild is adopted and exits later
    if (launcher := os.fork()) == 0:
        try:
            grandchild = os.fork()
        except BlockingIOError:
            os._exit(11)
        if grandchild == 0:
            if delay:
                time.sleep(delay)
        os._exit(0)
    _, status = os.waitpid(launcher, 0)
    if os.waitstatus_to_exitcode(status) == 11:
        raise BlockingIOError("launcher could not fork its worker")

_child._adopt_orphan_workers()
"""


def _harness(body: str, timeout: float = 30) -> subprocess.CompletedProcess:
    script = _PRELUDE + dedent(body)
    return subprocess.run([sys.executable, "-c", script, str(SRC)], capture_output=True,
                          text=True, timeout=scaled(timeout))


def test_adopted_orphans_are_reaped_mid_run():
    result = _harness("""
        for _ in range(40):
            orphan(delay=0.02)
        deadline = time.monotonic() + 5.0
        while zombie_children() and time.monotonic() < deadline:
            time.sleep(0.05)
        left = zombie_children()
        print("ZOMBIES", len(left))
        os._exit(0 if not left else 3)
        """)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ZOMBIES 0" in result.stdout


def test_reaper_never_steals_owned_exit_status():
    result = _harness("""
        from stateframe.engine.kernel_exec_tracker import capture_launch_identity, child_exited_unreaped
        plain = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(7)"])
        tracked = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(3)"], start_new_session=True)
        capture_launch_identity(tracked, session_leader=True)
        if (forked := os.fork()) == 0:
            os._exit(5)
        for _ in range(10):
            orphan()
        deadline = time.monotonic() + 5.0
        owned = {plain.pid, tracked.pid, forked}
        while set(zombie_children()) - owned and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(1.0)  # several reaper passes while the owned children sit as zombies
        assert child_exited_unreaped(tracked), "tracked child was reaped behind its owner"
        assert plain.wait() == 7, plain.returncode
        assert tracked.wait() == 3, tracked.returncode
        _, status = os.waitpid(forked, 0)
        assert os.waitstatus_to_exitcode(status) == 5, status
        left = zombie_children()
        print("ZOMBIES", len(left))
        os._exit(0 if not left else 3)
        """)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ZOMBIES 0" in result.stdout


def test_orphan_churn_never_exhausts_rlimit_nproc():
    result = _harness("""
        import resource
        if os.geteuid() == 0:
            print("SKIP root ignores RLIMIT_NPROC")
            os._exit(0)
        soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)

        def fork_ok(cap):
            # The kernel counts tasks per user namespace, so measure the live count by probing.
            resource.setrlimit(resource.RLIMIT_NPROC, (cap, hard))
            try:
                pid = os.fork()
            except BlockingIOError:
                return False
            finally:
                resource.setrlimit(resource.RLIMIT_NPROC, (soft, hard))
            if pid == 0:
                os._exit(0)
            os.waitpid(pid, 0)
            return True

        low, high = 1, 1 << 20
        while low < high:
            middle = (low + high) // 2
            low, high = (low, middle) if fork_ok(middle) else (middle + 1, high)
        limit = low + 96
        if hard != resource.RLIM_INFINITY and hard < limit:
            print("SKIP hard limit too low")
            os._exit(0)
        print("LIMIT", limit)
        resource.setrlimit(resource.RLIMIT_NPROC, (limit, hard))
        for index in range(300):
            try:
                orphan()
            except BlockingIOError:
                print("EAGAIN at", index, "zombies", len(zombie_children()))
                os._exit(4)
            time.sleep(0.01)
        print("SPAWNED 300")
        os._exit(0)
        """, timeout=60)
    print(result.stdout)
    assert result.returncode == 0, result.stdout + result.stderr
    if "SKIP" in result.stdout:
        pytest.skip(result.stdout.strip())
    assert "SPAWNED 300" in result.stdout


def test_teardown_survivor_report_names_pid_and_command():
    result = _harness("""
        from stateframe.engine import kernel_exec_tracker
        kernel_exec_tracker.Descendants.signal = lambda self, rows, sig: set()
        stuck = subprocess.Popen([sys.executable, "-c",
                                  "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                                  "time.sleep(30)  # stuck-worker-marker"])
        time.sleep(0.3)
        try:
            _child._reap_workers()
        except RuntimeError as error:
            print("ERROR", error)
            print("PID", stuck.pid)
        finally:
            os.kill(stuck.pid, signal.SIGKILL)
            stuck.wait()
        os._exit(0)
        """)
    assert result.returncode == 0, result.stdout + result.stderr
    lines = dict(line.split(" ", 1) for line in result.stdout.splitlines() if " " in line)
    assert "ERROR" in lines, result.stdout + result.stderr
    message = lines["ERROR"]
    assert message.startswith("engine workers survived teardown"), message
    assert f"pid {lines['PID'].strip()}" in message, message
    assert "stuck-worker-marker" in message, message
    assert "state " in message and "wchan " in message, message


# Engine-level path: _child._adopt_orphan_workers() alone reaps an adopted grandchild mid-run.
def test_engine_subreaper_reaps_adopted_orphans_during_the_run(tmp_path):
    if sys.platform != "linux":
        pytest.skip("subreaper is linux-only")
    script = textwrap.dedent("""
        import os, sys, time
        from stateframe import _child
        _child._adopt_orphan_workers()
        mid = os.fork()
        if mid == 0:
            if os.fork() == 0:
                time.sleep(0.2)
                os._exit(0)
            os._exit(0)
        os.waitpid(mid, 0)
        time.sleep(1.5)
        zombies = []
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                stat = open(f"/proc/{name}/stat").read()
            except OSError:
                continue
            fields = stat.rsplit(")", 1)[1].split()
            if fields[0] == "Z" and int(fields[1]) == os.getpid():
                zombies.append(int(name))
        print(len(zombies))
    """)
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "0"
