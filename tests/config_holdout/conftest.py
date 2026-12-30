import json
import os
import re
import subprocess
import sys
import threading
import tomllib
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SLOT_TOKENS = 262144  # the shipped profile refuses a server without a slot of its context size
TASK = "Inspect note.txt and report what it says. Do not change any files."


def write_config(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents.encode() if isinstance(contents, str) else contents)
    path.chmod(0o600)
    return path


@dataclass
class Consumer:
    repo: Path
    home: Path
    env: dict[str, str]

    @property
    def user_file(self):
        return self.home / ".config/stateframe/config.toml"

    def cli(self, *args, env=None, source=ROOT / "src"):
        return subprocess.run(
            [sys.executable, "-m", "stateframe", *map(str, args)],
            cwd=self.repo,
            env={**self.env, "PYTHONPATH": str(source), **(env or {})},
            capture_output=True,
            check=False,
            timeout=300,
        )

    def run(self, run_dir, endpoint, *args, env=None, source=ROOT / "src", task=TASK):
        return self.cli(*self.run_args(run_dir, endpoint, *args, task=task), env=env, source=source)

    def run_args(self, run_dir, endpoint, *args, task=TASK):
        return (
            "run",
            "--repo",
            self.repo,
            "--task",
            task,
            "--run-dir",
            run_dir,
            "--endpoint",
            endpoint,
            "--model",
            "holdout-model",
            "--json",
            "--quiet",
            *args,
        )


@pytest.fixture
def consumer(tmp_path):
    repo, home = tmp_path / "repo", tmp_path / "home"
    repo.mkdir()
    home.mkdir()
    (repo / "note.txt").write_text("The fixture contains one line.\n", encoding="utf-8")
    # Allow only host settings required to launch Python and local subprocesses.
    env = {
        name: os.environ[name] for name in ("PATH", "SYSTEMROOT") if name in os.environ
    }
    if sys.prefix != sys.base_prefix:
        # A project's Python is not StateFrame's own. Older releases stop when their own is the first python3 in PATH.
        own = Path(sys.prefix).resolve()
        env["PATH"] = os.pathsep.join(
            entry for entry in env.get("PATH", "").split(os.pathsep)
            if entry and not Path(entry).resolve().is_relative_to(own)
        )
    env.update(
        HOME=str(home),
        XDG_CONFIG_HOME=str(home / ".config"),
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="0",
        LC_ALL="C.UTF-8",
        NO_PROXY="127.0.0.1",
    )
    return Consumer(repo, home, env)


def successful(result):
    assert result.returncode == 0, (result.stdout.decode(), result.stderr.decode())
    return result.stdout.decode()


def one_error(result):
    assert result.returncode != 0, (result.args, result.stdout[:500].decode())
    lines = result.stderr.decode().strip().splitlines()
    assert len(lines) == 1, lines
    return lines[0]


def setting(output, key):
    matches = re.findall(
        rf"^{re.escape(key)} = (.+?)\s+\(([^)]+)\)$", output, re.MULTILINE
    )
    assert len(matches) == 1, (key, matches)
    value, origin = matches[0]
    return (
        None if value == "unset" else tomllib.loads(f"value = {value}")["value"]
    ), origin


@dataclass
class Model:
    url: str = ""
    requests: list[bytes] = field(default_factory=list)
    read_first: bool = True
    second_action: tuple[str, dict[str, str]] | None = None
    pause: threading.Event | None = None
    release: threading.Event | None = None


@pytest.fixture
def model():
    model = Model()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def send_json(self, body, status=200):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in {"/models", "/v1/models"}:
                self.send_json({"data": [{"id": "holdout-model", "object": "model"}]})
            elif self.path == "/slots":
                self.send_json([{"id": 0, "n_ctx": SLOT_TOKENS, "is_processing": False}])
            elif self.path == "/props":
                self.send_json({"default_generation_settings": {"n_ctx": SLOT_TOKENS}, "total_slots": 1})
            else:
                self.send_json({"error": "unsupported probe"}, status=404)

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path in {"/tokenize", "/v1/tokenize"}:
                # Sufficient for the small synthetic task while making counts deterministic.
                content = json.loads(raw).get("content", "")
                self.send_json({"tokens": [1] * max(1, (len(content) + 3) // 4)})
                return
            if self.path != "/v1/chat/completions":
                self.send_json({"error": "unsupported endpoint"}, status=404)
                return
            if len(model.requests) >= 8:
                self.send_json(
                    {"error": "synthetic conversation exceeded eight sends"}, status=400
                )
                return
            model.requests.append(raw)
            if model.pause is not None and len(model.requests) == 2:
                model.pause.set()
                assert model.release is not None
                model.release.wait(120)
                return
            name, arguments = "done", {"summary": "The fixture contains one line."}
            if model.read_first and len(model.requests) == 1:
                name, arguments = "read", {"path": "note.txt"}
            elif model.second_action is not None and len(model.requests) == 2:
                name, arguments = model.second_action
            self.send_json(
                {
                    "id": "holdout-response",
                    "object": "chat.completion",
                    "model": "holdout-model",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": f"holdout-call-{len(model.requests)}",
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": json.dumps(arguments),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 8,
                        "total_tokens": 18,
                    },
                }
            )

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        model.url = f"http://127.0.0.1:{server.server_port}/v1"
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}
        )
        thread.start()
        try:
            yield model
        finally:
            server.shutdown()
            thread.join()
