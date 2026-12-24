"""The model finished, but the engine could not store the result: the run says why."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from ._support import run_case

pytestmark = pytest.mark.host_sandbox
PROFILES = {
    "r2hc3": (("--profile", "r2hc3"), [65536]),
    "hosted": (("--profile", "hosted", "--api-key-env", "DEEPINFRA_API_KEY"), [262144]),
}


def _block_storage(run_dir: Path, stop: threading.Event) -> None:
    """Put a file where the engine will want the folder for finished results."""
    results = run_dir / "worker/results"
    while not stop.is_set():
        if results.is_dir():
            (results / "react_done_submissions").write_text("in the way\n", encoding="utf-8")
            return
        time.sleep(0.05)


@pytest.mark.parametrize("profile", PROFILES)
def test_the_reason_is_reported_and_resume_is_offered(tmp_path, profile):
    flags, slots = PROFILES[profile]
    script = tmp_path / "not-stored.script.json"
    script.write_text(json.dumps({"model": "scripted", "tokenize": {"mode": "ok"}, "slots": slots, "steps": [
        {"tool": "str_replace", "arguments": {"path": "app.py", "old_str": 'VALUE = "before"',
                                              "new_str": 'VALUE = "after"'}},
        {"tool": "done", "arguments": {"summary": "Changed the app value."}}]}))
    stop = threading.Event()
    blocker = threading.Thread(target=_block_storage, args=(tmp_path / "run", stop), daemon=True)
    blocker.start()
    try:
        case = run_case(tmp_path, str(script), task="Set VALUE to after in app.py.", flags=flags,
                        env_overrides={"DEEPINFRA_API_KEY": "sentinel-key-value-0123456789abcdef"})
    finally:
        stop.set()
        blocker.join()
    output = case.process.stdout + case.process.stderr
    assert case.summary is not None, output
    assert case.summary["runtime_outcome"] == "engine_error", output
    assert case.summary["engine_terminal"]["submission_error"] == "DONE_CAPTURE_ERROR"
    assert case.summary["engine_error_reason"].startswith(
        "the model finished, but its result could not be stored: ")
    assert "react_done_submissions" in case.summary["engine_error_reason"] or (
        "Error" in case.summary["engine_error_reason"])
    assert case.process.returncode == 2
    assert f"stateframe resume {case.run_dir}" in output
