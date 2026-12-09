"""Whole-file delivery follows Python coding cookies and tolerates other bytes."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from _stateframe_home import isolated_stateframe_home
from engine_run import run_monitored
from stateframe.scripted_endpoint import Script, serve
from stateframe.workcopy import create


ROOT = Path(__file__).resolve().parents[1]
RUN_TIMEOUT_SECONDS = 600


def test_hero_sends_complete_cp1252_python_source_on_send_one(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    source_bytes = b'# -*- coding: cp1252 -*-\nQUOTE = "\x93hello\x94"\n'
    (repo / "legacy.py").write_bytes(source_bytes)
    (repo / "tests").mkdir()
    (repo / "tests/test_legacy.py").write_text(
        "from legacy import QUOTE\n\ndef test_quote():\n    assert QUOTE == '“hello”'\n",
        encoding="utf-8",
    )
    (repo / "README.md").write_text("Keep the quote source intact.\n", encoding="utf-8")
    run_monitored(["git", "init", "-q"], cwd=repo, check=True, step="initialize the legacy source fixture")
    run_monitored(["git", "add", "-A"], cwd=repo, check=True, step="stage the legacy source fixture")
    run_monitored(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "i"],
                  cwd=repo, check=True, step="commit the legacy source fixture")

    server = serve(Script({"steps": [{"tool": "done", "arguments": {}}]}))
    run = tmp_path / "run"
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("STATEFRAME_")}
    environment.update({"PYTHONPATH": str(ROOT / "src"), "STATEFRAME_HOME": isolated_stateframe_home()})
    try:
        result = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", "Keep the legacy quote source intact.", "--target", "legacy.py",
             "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
             "--model", "scripted", "--run-dir", str(run), "--test-python", sys.executable,
             "--max-turns", "2", "--quiet"],
            env=environment, capture_output=True, text=True,
            expected_seconds=RUN_TIMEOUT_SECONDS, run_dir=run, step="prepare the first legacy source request")
    finally:
        server.shutdown()
        server.server_close()

    requests = sorted((run / "wire").glob("*.request.json"))
    log = (run / "engine.log").read_text(encoding="utf-8") if (run / "engine.log").exists() else ""
    output = log + result.stdout + result.stderr
    assert requests, output[-3000:]
    request = json.loads(requests[0].read_text(encoding="utf-8"))
    delivered = "\n".join(message.get("content") or "" for message in request["messages"])
    source_text = '# -*- coding: cp1252 -*-\nQUOTE = "“hello”"\n'
    assert source_text in delivered


def test_hero_delivers_undecodable_non_python_file_with_replacements(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "notes.txt").write_bytes(b"before \xff after\n")
    work = create(repo, tmp_path / "copy", admit_snapshot=False)

    delivered = work.text_files(preserve_utf8_bytes=True)

    assert delivered["notes.txt"] == "before \ufffd after\n"


def test_binary_target_stays_out_of_both_source_views(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "config.txt").write_bytes(b"before\x00after\xff")
    work = create(repo, tmp_path / "copy", admit_snapshot=False)

    for whole_file in (False, True):
        assert "config.txt" not in work.text_files(preserve_utf8_bytes=whole_file)
