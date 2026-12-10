"""Catch imports that work in pytest but fail in an installed isolated child."""

import ast
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from _timeouts import scaled


ROOT = Path(__file__).resolve().parents[1]
# Direct script targets of -I launchers, plus the HTTP child's audited siblings.
# Probe those siblings too: their startup imports must work in the installed wheel
# without the checkout, script directory, or optional dependencies on sys.path.
ISOLATED_SCRIPTS = (
    "stateframe/engine/kernel_bounded_http.py",
    "stateframe/engine/kernel_capacity_retry.py",
    "stateframe/engine/kernel_redirect_policy.py",
    "stateframe/outer_checks.py",
    "stateframe/engine/kernel_exec_supervisor.py",
    "stateframe/engine/sf_launch.py",
)

# The HTTP entry point adds its installed directory before these deferred imports.
# Keep credential policy shared rather than duplicating it to satisfy this guard.
HTTP_SIBLING_IMPORTS = frozenset({
    "kernel_capacity_retry", "kernel_redirect_policy", ".kernel_redirect_policy",
    # Stdlib-only (json) SSE reply assembler for streamed hosted replies.
    "kernel_sse_reply", ".kernel_sse_reply",
})


def _unsupported_http_imports(source: str) -> set[str]:
    imports = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append("." * node.level + (node.module or ""))
    return {
        name for name in imports
        if name not in HTTP_SIBLING_IMPORTS
        and name.split(".")[0] not in sys.stdlib_module_names | {"__future__"}
    }


def test_bounded_http_child_uses_only_stdlib_or_audited_sibling_imports():
    source = ROOT / "src/stateframe/engine/kernel_bounded_http.py"
    assert not _unsupported_http_imports(source.read_text())


@pytest.mark.parametrize("statement, unexpected", [
    ("import requests", "requests"),
    ("from requests import post", "requests"),
    ("import kernel_unknown", "kernel_unknown"),
    ("import kernel_capacity_retry.extra", "kernel_capacity_retry.extra"),
    ("from ..kernel_redirect_policy import opener", "..kernel_redirect_policy"),
    ("from .json import loads", ".json"),
    ("from . import json", "."),
])
@pytest.mark.parametrize("deferred", [False, True])
def test_http_import_guard_rejects_unavailable_imports(statement, unexpected, deferred):
    source = f"def send():\n    {statement}\n" if deferred else statement
    assert _unsupported_http_imports(source) == {unexpected}


def _run(argv: list[str], *, cwd: Path, input_data: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    return subprocess.run(argv, cwd=cwd, env=env, input=input_data,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=scaled(60), check=False)


@contextmanager
def _isolated_venv_parent(tmp_path: Path, checkout: Path) -> Iterator[Path]:
    tmp_path = tmp_path.resolve()
    if not str(tmp_path).startswith(str(checkout)):
        yield tmp_path
        return

    # Pytest's scratch directory can be inside the checkout. Even with -I,
    # the venv's own site-packages is on sys.path.
    with tempfile.TemporaryDirectory(prefix="stateframe-isolated-wheel-", dir="/tmp") as directory:
        yield Path(directory).resolve()


@pytest.fixture
def isolated_venv(tmp_path: Path) -> Iterator[Path]:
    with _isolated_venv_parent(tmp_path, ROOT) as directory:
        yield directory / "venv"


def test_isolated_venv_parent_with_checkout_scratch(tmp_path: Path):
    scratch = tmp_path / "pytest"
    scratch.mkdir()
    with _isolated_venv_parent(scratch, tmp_path) as directory:
        assert directory.is_dir()
        assert not str(directory).startswith(str(tmp_path))
    assert not directory.exists()


@pytest.mark.host_sandbox
def test_installed_wheel_direct_isolated_children(tmp_path: Path, isolated_venv: Path):
    """Build the release wheel and exercise child imports without checkout paths."""
    backend_path = ROOT / "_build/sf_backend.py"
    spec = importlib.util.spec_from_file_location("sf_backend", backend_path)
    assert spec is not None and spec.loader is not None
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    wheel = tmp_path / backend.build_wheel(str(tmp_path))

    venv = isolated_venv
    created = _run([sys.executable, "-I", "-m", "venv", str(venv)], cwd=tmp_path)
    assert created.returncode == 0, created.stderr.decode(errors="replace")
    python = venv / "bin/python"
    installed = _run([str(python), "-I", "-m", "pip", "install", "--no-index",
                      "--no-deps", "--disable-pip-version-check", str(wheel)], cwd=tmp_path)
    assert installed.returncode == 0, installed.stderr.decode(errors="replace")

    located = _run([str(python), "-I", "-B", "-c",
                    "import importlib.util, pathlib; "
                    "print(pathlib.Path(importlib.util.find_spec("
                    "'stateframe.engine.kernel_bounded_http').origin).parent)"],
                   cwd=tmp_path)
    assert located.returncode == 0, located.stderr.decode(errors="replace")
    engine = Path(located.stdout.decode().strip())
    assert engine.is_relative_to(venv)
    package = engine.parent

    # An import probe executes each script's top level without entering its CLI.
    # -I must not place either the checkout or script directory on sys.path.
    probe = ("import pathlib, runpy, sys; "
             "script = pathlib.Path(sys.argv[1]); "
             "assert str(script.parent) not in sys.path, sys.path; "
             "assert not any(p.startswith(sys.argv[2]) for p in sys.path), sys.path; "
             "runpy.run_path(str(script), run_name='__isolated_import_probe__'); "
             "print('started')")
    for relative in ISOLATED_SCRIPTS:
        script = package.parent / relative
        assert script.is_file(), relative
        result = _run([str(python), "-I", "-B", "-c", probe,
                       str(script), str(ROOT)], cwd=tmp_path)
        assert result.returncode == 0, (relative, result.stderr.decode(errors="replace"))
        assert result.stdout == b"started\n", relative

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):  # noqa: N802
            self.server.received = self.rfile.read(int(self.headers["Content-Length"]))
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        wire = b'{"model":"test","messages":[]}'
        packet = json.dumps({"wire": wire.decode(),
                             "endpoint": f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                             "key": "", "deadline": time.monotonic() + scaled(30),
                             "socket_timeout": scaled(5), "gzip": False}).encode()
        result = _run([str(python), "-I", "-B", str(engine / "kernel_bounded_http.py"),
                       "--http-child"], cwd=tmp_path, input_data=packet)
        assert result.returncode == 0, result.stderr.decode(errors="replace")
        assert result.stdout == b'{"ok":true}'
        assert server.received == wire
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=scaled(5))
