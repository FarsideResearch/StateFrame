"""PENDING A BWRAP HOST: sandbox and wire-parity checks for the per-run environment clone.

These need a working bubblewrap (unprivileged user namespaces). They skip with a clear reason
where it is unavailable and have not been run anywhere yet.
"""
from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from _timeouts import scaled
from stateframe.engine import kernel_env_seed
from stateframe.request_records import list_request_records, read_request_record
from stateframe.scripted_endpoint import Script, serve
from tools.compare_no_mcp_requests import write_launcher

ROOT = Path(__file__).resolve().parents[1]
NATIVE = "lib/python3.11/site-packages/native.so"
PACKAGE = "lib/python3.11/site-packages/demo.py"


def _bwrap_usable() -> bool:
    exe = shutil.which("bwrap")
    if exe is None:
        return False
    return subprocess.run([exe, "--unshare-all", "--ro-bind", "/", "/", "--", "/bin/true"],
                          capture_output=True).returncode == 0


pytestmark = [
    pytest.mark.host_sandbox,
    pytest.mark.skipif(sys.platform != "linux" or not _bwrap_usable(),
                       reason="pending a bwrap host: unprivileged bubblewrap is unavailable here"),
]


def _source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    site = source / "lib/python3.11/site-packages/demo-1.0.dist-info"
    site.mkdir(parents=True)
    (site / "METADATA").write_text("Name: demo\nVersion: 1.0\n")
    (site / "RECORD").write_text("demo.py,,\n")
    (site.parent / "demo.py").write_text("value = 1\n")
    (site.parent / "native.so").write_bytes(b"\x7fELF" + bytes(range(256)) * 80)
    (source / "bin").mkdir()
    (source / "bin/python").symlink_to(sys.executable)
    (source / "pyvenv.cfg").write_text(f"home = {source}\n")
    return source


ATTEMPT = textwrap.dedent("""
    import errno, os, sys
    path = sys.argv[1]
    try:
        os.chmod(path, 0o644)
        with open(path, "ab") as stream:
            stream.write(b"tamper")
    except OSError as error:
        print(errno.errorcode[error.errno])
    else:
        print("WRITTEN")
""")


def _attempt_in_sandbox(run: Path, target: Path) -> str:
    """Run chmod u+w and an append on ``target`` the way the run shell does: / read-only, run dir writable."""
    result = subprocess.run(
        [shutil.which("bwrap"), "--unshare-all", "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev",
         "--bind", str(run), str(run), "--", sys.executable, "-I", "-c", ATTEMPT, str(target)],
        capture_output=True, text=True, timeout=scaled(60))
    return result.stdout.strip()


def test_in_sandbox_chmod_and_write_on_a_linked_file_cannot_change_the_seed(tmp_path, monkeypatch):
    """The chief's rule: a linked file must answer EROFS or EPERM and the seed must stay byte-identical.

    Analysis predicts this FAILS for linked payloads, because the run's env mount is writable and a
    hardlink is the same inode, so a read-only mount of the seed store does not protect it. If it
    fails on the first bwrap host, payload linking has to go.
    """
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    source = _source(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    seed = kernel_env_seed.clone(source, run / "env", source / "bin/python", None, ())
    before = (seed / NATIVE).read_bytes()
    outcome = _attempt_in_sandbox(run, run / "env" / NATIVE)
    assert outcome in {errno.errorcode[errno.EROFS], errno.errorcode[errno.EPERM]}, outcome
    assert (seed / NATIVE).read_bytes() == before


def test_in_sandbox_source_files_are_private_copies(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    source = _source(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    seed = kernel_env_seed.clone(source, run / "env", source / "bin/python", None, ())
    assert _attempt_in_sandbox(run, run / "env" / PACKAGE) == "WRITTEN"
    assert (seed / PACKAGE).read_text() == "value = 1\n"
    assert kernel_env_seed._valid(seed, seed.name)


def _capture(repo: Path, run: Path, launcher: Path, script_path: Path, python: Path, home: Path,
             extra: dict[str, str]) -> bytes:
    script = Script(json.loads(script_path.read_text()))
    server = serve(script)
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT / "src/stateframe/engine"))),
                   "HOME": str(home), "STATEFRAME_HOME": str(home / ".stateframe"), **extra}
    try:
        result = subprocess.run(
            [sys.executable, str(launcher), "run", "--repo", str(repo),
             "--task", "Complete the example task and run its checks.",
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(run), "--test-python", str(python),
             "--test-cmd", "python -m unittest discover -s tests -q",
             "--run-env", "--max-turns", "32", "--quiet"],
            env=environment, capture_output=True, text=True, timeout=scaled(900))
        assert result.returncode in (0, 1), result.stdout + result.stderr
        script.assert_consumed()
        names = list_request_records(run)
        assert names
        return b"\n".join(read_request_record(run, name) for name in names)
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("example", ("discount_bug", "tiny_site"))
def test_clone_mode_does_not_change_request_bytes(tmp_path, clean_test_environment, example):
    """Scripted engine run: seeded clone (shared root, linked payloads) versus a plain copy of the env."""
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "examples" / example, repo)
    python = clean_test_environment(tmp_path / "test-python")
    launcher = tmp_path / "launcher.py"
    write_launcher(launcher)
    script = ROOT / "examples" / f"{example}.script.json"
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o700)
    seeded = _capture(repo, tmp_path / "run-seeded", launcher, script, python, tmp_path / "home-a",
                      {"STATEFRAME_ENV_SEED_ROOT": str(shared)})
    copied = _capture(repo, tmp_path / "run-copy", launcher, script, python, tmp_path / "home-b",
                      {"STATEFRAME_ENV_SEED": "copy"})
    assert seeded == copied
