"""The completion notice, the evidence block and the suite receipt in one request must agree."""
from __future__ import annotations

import json
import os
import re
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import kernel_refusal_compact as compact
import pytest
from _stateframe_home import isolated_stateframe_home
from engine_run import run_monitored, sandbox_test_python
from kernel_verdict import CompletionBasis
from test_green_revalidation_pair import CURRENT, OLD
from test_green_revalidation_pair import rt as rt
from test_jit_wire_delivery_e2e import ROOT, TASK, _profile, _repo, _step

from stateframe.scripted_endpoint import Script, make_handler

SUPERSEDED = "SUPERSEDED: this result is from an earlier revision"
ABOUT_TESTS = {"STALE_EVIDENCE", "TESTS_RED", "MISSING_TEST_EVIDENCE"}


TOOLS = [{"function": {"name": "read"}}]


def _render(runtime, *reason_codes: str) -> str:
    decision = SimpleNamespace(accepted=False, reason_codes=reason_codes) if reason_codes else None
    return compact.render(runtime, decision, TOOLS)


@pytest.fixture
def edited(rt, monkeypatch):  # noqa: F811 -- shared fixture
    """An applied edit whose evidence is still marked stale."""
    monkeypatch.setenv(compact.MODE_ENV, "on")
    rt.catalog_completion_blocker = None
    assert rt.continuation.engine.state.intentions["i"].stale_dependencies
    return rt


@pytest.mark.parametrize(("observations", "code"), [
    pytest.param([], "STALE_EVIDENCE", id="no-rerun"),
    pytest.param([(1, OLD)], "STALE_EVIDENCE", id="failed-before-the-edit"),
    pytest.param([(0, OLD)], "STALE_EVIDENCE", id="passed-before-the-edit"),
    pytest.param([(1, CURRENT)], "TESTS_RED", id="failed-on-the-current-files"),
    pytest.param([(0, CURRENT)], None, id="passed-on-the-current-files"),
])
def test_notice_follows_the_current_results_not_the_stale_mark(edited, observations, code):
    for exit_code, binding in observations:
        edited.test_observation(exit_code=exit_code, binding=binding)
    notice = _render(edited)
    if code is None:
        assert notice == ""
    else:
        assert f"code={code}; stale item=tests/test_public.py" in notice
    # Only the notice changes. Completion is still refused, for the reason the gate recorded.
    assert edited.continuation.completion_finding()["code"] == "STALE_EVIDENCE"
    assert "Evidence is stale" in edited.continuation.completion_blocker()


@pytest.mark.parametrize(("state", "finding", "reasons", "code"), [
    # A failure that the required tests do not show stays visible.
    ("SATISFIED", None, ("TESTS_RED",), "TESTS_RED"),
    ("SATISFIED", {"code": "TESTS_RED"}, (), "TESTS_RED"),
    ("SATISFIED", None, ("STALE_EVIDENCE", "DECLARED_WORK"), "DECLARED_WORK"),
    ("SATISFIED", {"code": "OPEN_CONTINUATION_CHILD"}, (), "OPEN_CONTINUATION_CHILD"),
    ("VIOLATED", None, ("STALE_EVIDENCE",), "TESTS_RED"),
    ("VIOLATED", {"code": "CATALOG_UNKNOWN", "detail": "a stale catalog row"}, (), "CATALOG_UNKNOWN"),
    # No current result: nothing to correct.
    ("UNRESOLVED", None, ("TESTS_RED",), "TESTS_RED"),
    ("UNRESOLVED", {"code": "CATALOG_UNKNOWN", "detail": "a stale catalog row"}, (), "STALE_EVIDENCE"),
    ("CONFLICT", {"code": "TEST_EVIDENCE_CONFLICT"}, (), "TEST_EVIDENCE_CONFLICT"),
])
def test_notice_code_for_each_test_state(monkeypatch, state, finding, reasons, code):
    monkeypatch.setenv(compact.MODE_ENV, "on")
    runtime = SimpleNamespace(continuation=SimpleNamespace(completion_finding=lambda: finding),
                              public_test_verdict=lambda: SimpleNamespace(state=state))
    notice = _render(runtime, *reasons)
    assert f"code={code}; " in notice if code else notice == ""


@pytest.mark.parametrize(("refused", "code"), [(OLD, None), (CURRENT, "TESTS_RED")],
                         ids=["earlier-files", "current-files"])
def test_an_old_refusal_does_not_outlive_the_repair(monkeypatch, refused, code):
    monkeypatch.setenv(compact.MODE_ENV, "on")
    runtime = SimpleNamespace(binding=lambda: dict(CURRENT),
                              public_test_verdict=lambda: SimpleNamespace(state="SATISFIED"))
    decision = SimpleNamespace(accepted=False, reason_codes=("TESTS_RED",),
                               basis=CompletionBasis.capture("snapshot", refused))
    notice = compact.render(runtime, decision, TOOLS)
    assert f"code={code}; " in notice if code else notice == ""


def _change(old: str, new: str) -> dict[str, object]:
    return _step("str_replace", path="pkg/core.py", old_str=old, new_str=new)


def _text(raw: bytes) -> str:
    return "\n".join(str(message.get("content") or "") for message in json.loads(raw)["messages"])


def _story(raw: bytes) -> list[object]:
    """The last action, the evidence headline and the notice of one request, for a readable failure."""
    text = _text(raw)
    calls = [call["function"]["name"] + call["function"]["arguments"][:70]
             for message in json.loads(raw)["messages"] for call in message.get("tool_calls") or []]
    return [calls[-1:], re.findall(r"check_status=\w+; freshness=\w+", text)[:1],
            re.findall(r"^code=\w+", text, re.MULTILINE)]


def _receipts(text: str) -> list[str]:
    return [part.partition("\n")[0] for part in text.split("Full original suite (")[1:]]


def _assert_one_story(text: str, status: str, where: str) -> None:
    """The evidence block, the notice and the suite receipts describe the same result."""
    pins = re.findall(r"check_status=(\w+); freshness=(\w+)", text)
    assert pins and set(pins) == {(status, "FRESH")}, (where, pins)
    codes = set(re.findall(r"^code=([A-Z_]+); stale item=", text, re.MULTILINE))
    allowed = {"TESTS_RED"} if status == "FAIL" else set()
    assert not (codes & ABOUT_TESTS) - allowed, (where, codes)
    receipts = _receipts(text)
    result = "0 passed, 1 failed" if status == "FAIL" else "1 passed"
    if receipts:
        assert any(result in receipt for receipt in receipts), (where, receipts)
        assert text.count(SUPERSEDED) < len(receipts), where


RED_START = ("a - b", (
    ("FAIL", _change("a - b", "a + b + 1")),
    # Two edits in one reply: the first suite result is out of date when the request leaves.
    ("FAIL", {**_change("a + b + 1", "a + b + 2"), "also": [
        _step("str_replace", path="pkg/extra.py", old_str="NOTE = 0", new_str="NOTE = 1")]}),
    ("FAIL", _step("done", summary="Refused, because the check fails.")),
    ("FAIL", _change("a + b + 2", "a + b")),
    # The refusal above is still the last decision, but the check passes now.
    ("PASS", _step("read", path="pkg/core.py")),
    ("PASS", _step("done", summary="Done.")),
))
GREEN_START = ("a + b", (
    ("PASS", _step("read", path="pkg/core.py")),
    ("PASS", _change("a + b", "a + b + 1")),
    ("FAIL", _change("a + b + 1", "b + a")),
    ("PASS", _step("done", summary="Done.")),
))


@pytest.mark.host_sandbox
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="engine sandboxing is exercised on Linux")
@pytest.mark.parametrize("start", [pytest.param(RED_START, id="fails-at-start"),
                                   pytest.param(GREEN_START, id="passes-at-start")])
@pytest.mark.parametrize(("name", "slot"), [("r2hc3", 65_536), ("hosted", 262_144)])
def test_every_request_tells_one_story_about_the_check(tmp_path: Path, name: str, slot: int, start):
    expression, turns = start
    repo, run = _repo(tmp_path), tmp_path / "run"
    core = repo / "pkg/core.py"
    core.write_text(core.read_text().replace("a - b", expression))
    (repo / "pkg/extra.py").write_text("NOTE = 0\n")
    profile = _profile(tmp_path)
    overrides = json.loads(profile.read_text())["switches"]
    shipped = json.loads((ROOT / f"src/stateframe/profiles/{name}.json").read_text())
    local = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_text())["switches"]
    # Take only the harness settings that keep side calls out of the scripted replies.
    shipped["switches"].update({key: value for key, value in overrides.items() if local.get(key) != value})
    assert shipped["switches"]["STATEFRAME_REFUSAL_COMPACT"] == "on"
    profile.write_text(json.dumps(shipped))
    script = Script({"tokenize": {"mode": "ok"}, "steps": [step for _status, step in turns]})

    class Handler(make_handler(script)):
        def do_GET(self):  # http.server API
            if self.path.rstrip("/") == "/props":
                self._send(200, {"default_generation_settings": {"n_ctx": slot},
                                 "model_path": "scripted-endpoint"})
            else:
                super().do_GET()

    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("STATEFRAME_", "REACT_"))}
    environment.update(HOME=str(tmp_path), STATEFRAME_HOME=isolated_stateframe_home(),
                       PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sandbox_test_python(sys.executable) as test_python:
            result = run_monitored(
                [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", TASK,
                 "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", script.model,
                 "--edit", "pkg/core.py", "--edit", "pkg/extra.py", "--run-dir", str(run),
                 "--test-python", test_python, "--check", "tests/test_core.py",
                 "--max-turns", "9", "--profile", str(profile), "--quiet"],
                env=environment, expected_seconds=240, run_dir=run, step=f"{name} one story")
    finally:
        server.shutdown()
        server.server_close()
    script.assert_consumed()
    requests = [_text(raw) for raw in script.request_bytes if json.loads(raw).get("tools")]
    trail = [_story(raw) for raw in script.request_bytes if json.loads(raw).get("tools")]
    assert len(requests) == len(turns), json.dumps(trail, indent=1)
    for number, (text, (status, _step_)) in enumerate(zip(requests, turns, strict=True), 1):
        _assert_one_story(text, status, f"request {number}")
