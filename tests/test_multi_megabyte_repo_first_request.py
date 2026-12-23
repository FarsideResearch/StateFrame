"""A repository larger than one request, on the default profile: every request fits, the first holds the target."""
import json
import os
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from engine_run import run_monitored
from stateframe.scripted_endpoint import Script, make_handler

ROOT = Path(__file__).resolve().parents[1]
_WINDOW = 262_144  # the default profile's context setting
_TARGET = "store/pricing/discounts.py"
_OLD = "    return round(price * percent / 100, 2)"
_NEW = "    return round(price * (100 - percent) / 100, 2)"


def _tokens(size: int) -> int:
    """The scripted server's own count: four characters to a token."""
    return size // 4


def _repository(repo: Path) -> int:
    """420 modules and over 2 MB (twice what the window holds), with one small target and its test among them."""
    total = 0
    for number in range(420):
        path = repo / f"store/area_{number % 30:02d}/module_{number:04d}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        source = "".join(
            f"\n\ndef rule_{number}_{index}(quantity: int) -> int:\n"
            f'    """Stock rule {index} of module {number}."""\n'
            f"    return quantity * {index + 2} + {number}\n" for index in range(45))
        total += path.write_text(source, encoding="utf-8")
    (repo / "store/pricing").mkdir()
    total += (repo / _TARGET).write_text(
        "def apply_discount(price: float, percent: float) -> float:\n" + _OLD + "\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests/test_discounts.py").write_text(
        "from store.pricing.discounts import apply_discount\n\n\n"
        "def test_discount():\n    assert apply_discount(80, 25) == 60\n", encoding="utf-8")
    return total


@pytest.mark.host_sandbox
def test_first_request_of_a_multi_megabyte_repository_fits_and_holds_the_named_file(tmp_path):
    repo = tmp_path / "repo"
    size = _repository(repo)
    assert size > 2_000_000 and _tokens(size) > _WINDOW  # it cannot all be sent
    done = {"tool": "done", "arguments": {"summary": "Returned the discounted price."}}
    script = Script({"model": "scripted", "tokenize": {"mode": "ok"}, "slots": [_WINDOW], "steps": [
        {"tool": "str_replace", "arguments": {"path": _TARGET, "old_str": _OLD, "new_str": _NEW}},
        done, {**done, "required": False},
    ]})

    class Handler(make_handler(script)):
        def do_GET(self):
            if self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": script.model, "context_length": _WINDOW}]})
            else:
                super().do_GET()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    run_dir = tmp_path / "run"
    environment = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    environment.update(PYTHONPATH=str(ROOT / "src"), STATEFRAME_HOME=isolated_stateframe_home())
    environment.pop("LLAMA_CPP_TOKENIZE_URL", None)
    try:
        completed = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", f"Fix apply_discount in {_TARGET} to return the discounted price.",
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(run_dir), "--test-python", sys.executable, "--max-turns", "8",
             "--timeout", "1800", "--no-run-env", "--quiet"],
            env=environment, run_dir=run_dir, expected_seconds=scaled(400), check=False)
    finally:
        server.shutdown()
        server.server_close()

    output = completed.stdout + completed.stderr
    # What the server received, not what the product says it sent.
    main = [(request, raw) for request, raw in zip(script.requests, script.request_bytes, strict=True)
            if any(tool["function"]["name"] == "done" for tool in request.get("tools") or ())]
    assert main, output
    text = "\n".join(str(message.get("content") or "") for message in main[0][0]["messages"])
    assert "def apply_discount(price: float, percent: float) -> float:\n" + _OLD in text, "target not in request 1"
    for number, (request, raw) in enumerate(main, 1):
        needed = _tokens(len(raw)) + request["max_tokens"]
        assert needed <= _WINDOW, f"main request {number} needs {needed} tokens of a {_WINDOW} window"
    # The product's own receipt must exist for each of them and describe the body that arrived.
    receipts = {event["measurement"]["request_bytes"]: event["measurement"] for event in measurement_events(run_dir)
                if event.get("kind") == "request_budget_final_wire" and event.get("status") == "READY"
                and isinstance(event.get("measurement"), dict)}
    for number, (_request, raw) in enumerate(main, 1):
        receipt = receipts.get(len(raw))
        assert receipt, f"main request {number} ({len(raw)} bytes) has no receipt; receipts: {sorted(receipts)}"
        assert len(raw) <= receipt["max_request_bytes"], receipt
        assert receipt["prompt_tokens"] <= receipt["max_prompt_tokens"] < _WINDOW, receipt
    assert completed.returncode == 0, output
    assert json.loads((run_dir / "summary.json").read_text())["files_changed"] == [_TARGET]
