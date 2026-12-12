"""Provider-byte parity and scripted report revision coverage for F047."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from _hero_profile import worker_profile
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from acceptance._support import assert_tree_imports, tree_python
from fixtures.process_signals import (
    record_identity,
    signal_run_owned,
    signal_run_verified,
    wait_for_checkpoint_saved,
)
from test_hook_checkpoint_resume import InterruptAfterActions, _launcher
from test_r200_f038_committing_architecture_plan import _assert_wire_equal
from test_r200_f046_remember_product_consumer import (
    CHECKPOINT_ASYNC,
    _wait_for_checkpoint_sends,
)
from test_r200_f060_read_only_view import PUBLIC, SOURCE_EVIDENCE, _shared_profile
from tools.front_door_notice import expected_current_request
from tools.pinned_tree import pinned_tree

from stateframe.scripted_endpoint import Script, make_handler

ROOT = Path(__file__).resolve().parents[1]
BASE = "6e3b096cf3059f759138a88f7fdf46acd3d75baa"
SWITCH = "STATEFRAME_PROPOSITION_FOOTNOTES"
PREFIX = "Proposition footnotes (keep markers beside their original clauses): "
REPORT_TASK = "Revise report.md to move and renumber its footnotes. Verify the revision."
CAPACITY_TASK = "Fix app.py so VALUE is 7."
PASSAGE = "Unrelated text.\nLatency fell by 20%.\nCache misses fell by 8%.\n"
DRAFT = (
    "Acceleration reduces wait[^1]; caching reduces load[^2].\n\n"
    "A third claim holds; a fourth claim also holds[^3].\n\n"
    "[^1]: [Latency sample](evidence.txt#L2)\n"
    "[^2]: [Cache sample](evidence.txt#L3-L3)\n"
    "[^3]: [Ambiguous sample](evidence.txt#L1)\n"
)
REVISION = (
    "Caching reduces load[^20].\n\n"
    "A different statement[^10]; acceleration reduces wait.\n\n"
    "[^10]: [Latency sample](evidence.txt#L2)\n"
    "[^20]: [Cache sample](evidence.txt#L3)\n"
)
CAPACITY_ERROR = {"error": {
    "message": "This model's maximum context length is 32768 tokens. "
               "However, you requested 41652 tokens for this request.",
    "type": "invalid_request_error",
    "code": "context_length_exceeded",
}}


def _checkpoint_profile(target, checkout, *, reference=None):
    profile = worker_profile(checkout, reference=reference)
    profile["switches"]["STATEFRAME_CHECKPOINT_EVERY"] = "2"
    target.write_text(json.dumps(profile), encoding="utf-8")
    return target


def test_checkpoint_profile_keeps_release_switches(tmp_path):
    release = tmp_path / "release"
    shipped = release / "src/stateframe/profiles/r2hc3.json"
    shipped.parent.mkdir(parents=True)
    shipped.write_text(json.dumps({"switches": {"STATEFRAME_CHECKPOINT_EVERY": "1",
                                                "STATEFRAME_HARNESS_CARD": "on"}}))
    release_copy = _checkpoint_profile(tmp_path / "release.json", release)
    candidate_copy = _checkpoint_profile(tmp_path / "candidate.json", ROOT, reference=release)
    expected = {"STATEFRAME_CHECKPOINT_EVERY": "2", "STATEFRAME_HARNESS_CARD": "on"}
    assert json.loads(release_copy.read_bytes())["switches"] == expected
    assert json.loads(candidate_copy.read_bytes())["switches"] == {
        **expected, "STATEFRAME_HERO_SOURCE_EVIDENCE": "off"}
    assert json.loads(shipped.read_bytes())["switches"]["STATEFRAME_CHECKPOINT_EVERY"] == "1"


def _source_fixture(tmp_path, *, profile_tree=ROOT):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "report.md").write_text(DRAFT, encoding="utf-8")
    (repo / "evidence.txt").write_text(PASSAGE, encoding="utf-8")
    (repo / "test_report.py").write_text(
        "from pathlib import Path\n\n"
        "def test_report_has_current_markers():\n"
        "    report = Path(__file__).with_name('report.md').read_text()\n"
        "    assert '[^10]:' in report and '[^20]:' in report\n",
        encoding="utf-8",
    )
    return repo, _checkpoint_profile(tmp_path / "profile.json", profile_tree)


def _script(interrupted):
    steps = [
        ("read", {"path": "report.md"}),
        ("str_replace", {"path": "report.md", "old_str": DRAFT, "new_str": REVISION}),
        ("done", {"summary": "Revised the report."}),
    ]
    document = {"model": "scripted", "slots": [65536], "tokenize": {"mode": "ok"},
                "steps": [{"tool": name, "arguments": arguments} for name, arguments in steps]}
    return InterruptAfterActions(document, 2) if interrupted else Script(document)


def _run_subprocess(command, *, timeout, step, **kwargs):
    try:
        return subprocess.run(command, timeout=timeout, **kwargs)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{step} did not finish before its timeout")


def _communicate(process, *, timeout, step):
    try:
        return process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{step} did not finish before its timeout")


@contextmanager
def _endpoint():
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(_script(False)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=scaled(2))
        assert not thread.is_alive(), "scripted F047 endpoint did not stop after shutdown"


def _capture_requests(server, script):
    requests = []

    class RecordingHandler(make_handler(script)):
        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                return super().do_POST()
            stream = self.rfile
            data = stream.read(int(self.headers["Content-Length"]))
            requests.append(gzip.decompress(data) if self.headers.get("Content-Encoding") == "gzip" else data)
            self.rfile = io.BytesIO(data)
            try:
                return super().do_POST()
            except (BrokenPipeError, ConnectionResetError):
                if not isinstance(script, InterruptAfterActions) or not script.interrupted.is_set():
                    raise
            finally:
                self.rfile = stream

    server.RequestHandlerClass = RecordingHandler
    return requests


def _run_report(tmp_path, python, launcher, repo, profile, server, endpoint, mode, *, resume,
                checkpoint=True, synchronous_checkpoint=False):
    run = tmp_path / "run"
    script = _script(resume)
    requests = _capture_requests(server, script)
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH" and key != SWITCH}
    env["STATEFRAME_HOME"] = isolated_stateframe_home()
    if mode is not None:
        env[SWITCH] = mode
    env["STATEFRAME_CHECKPOINT"] = "save" if checkpoint else "off"
    launch = [python, str(launcher)]
    command = [*launch, "run", "--repo", str(repo), "--task", REPORT_TASK,
               "--endpoint", endpoint, "--model", "scripted", "--run-dir", str(run),
               "--test-python", sys.executable, "--max-turns", "12", "--shell", "off",
               "--keep-checkpoints", "--profile", str(profile), "--quiet"]
    options = {"env": env, "cwd": tmp_path, "capture_output": True, "text": True}
    if resume:
        process = subprocess.Popen(command, env=env, cwd=tmp_path, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + scaled(600)
            while not script.waiting.wait(0.2):
                if process.poll() is not None:
                    out, err = _communicate(
                        process, timeout=scaled(10),
                        step="F047 report process output after early exit")
                    pytest.fail(out + err)
                assert time.monotonic() < deadline, "provider did not receive the post-edit request"
            assert len(requests) == 3
            if checkpoint:
                if synchronous_checkpoint:
                    _wait_for_checkpoint_sends(run, process, minimum=2, deadline=deadline)
                else:
                    wait_for_checkpoint_saved(run, deadline=deadline, process=process,
                                              what="F047 revision resume")
                latest = (run / "checkpoints/LATEST").read_text().strip()
                metadata = json.loads((run / "checkpoints" / latest / "checkpoint.json").read_text())
                assert metadata["sends"] == 2
            children = _run_subprocess(
                ["pgrep", "-P", str(process.pid)], timeout=scaled(10),
                step="F047 run child process lookup", capture_output=True,
                text=True, check=True).stdout.split()
            assert len(children) == 1
            child = int(children[0])
            identity = record_identity(child, launched_after=0, command_fragment="_child.py")
            signal_run_verified(run, child, identity, signal.SIGKILL, deadline=deadline,
                                what="F047 revision resume", require_checkpoint_saved=checkpoint)
            script.release.set()
            assert script.interrupted.wait(scaled(10)), (
                "F047 resume did not reach its interruption after the post-edit request")
            _communicate(process, timeout=scaled(90),
                         step="F047 resumed run after scripted interruption")
        finally:
            script.release.set()
            if process.poll() is None:
                signal_run_owned(run, process, signal.SIGKILL, deadline=time.monotonic(),
                                 what="F047 cleanup", require_checkpoint_saved=False)
                _communicate(process, timeout=scaled(10),
                             step="F047 cleanup after terminating the run")
        result = _run_subprocess(
            [*launch, "resume", str(run), "--endpoint", endpoint, "--keep-checkpoints"],
            timeout=scaled(240), step="F047 resumed StateFrame run", check=False, **options)
        assert result.returncode == 0, result.stdout + result.stderr
        if checkpoint:
            assert "checkpoint_restored" in (run / "checkpoints/events.jsonl").read_text()
        assert requests[2] == requests[3]
    else:
        result = _run_subprocess(command, timeout=scaled(240),
                                 step="F047 StateFrame report run", check=False, **options)
        assert result.returncode == 0, result.stdout + result.stderr
    script.assert_consumed()
    wire = [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]
    assert wire == (requests[:3] + requests[4:] if resume else requests)
    return requests


def _footnotes(raw):
    panels = []
    for row in json.loads(raw)["messages"]:
        content = row.get("content")
        if isinstance(content, list):
            content = "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
        if isinstance(content, str) and content.startswith("[WIRE VOLATILE TAIL]"):
            panels.extend(line for line in content.splitlines() if line.startswith(PREFIX))
    assert len(panels) <= 1
    if not panels:
        return []
    assert len(panels[0].encode()) <= 2048
    return json.loads(panels[0].removeprefix(PREFIX))


def _assert_edit_refresh_and_capacity(tmp_path, raw):
    from kernel_post_edit_refresh import (
        refresh_after_applied_edit,
        report_footnote_projection,
        seed_report_footnotes,
    )
    from kernel_stateframe_framefit5 import _project_report_footnotes

    repo = tmp_path / "repo"
    report = repo / "report.md"
    source = repo / "evidence.txt"

    def binding():
        return {"product_files": {
            path.name: "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (report, source)
        }}

    runtime = SimpleNamespace(owner=SimpleNamespace(root=repo), binding=binding, frame_ceiling=33344)
    revision = binding()["product_files"][report.name]
    read = {"kind": "read", "result_class": "OK", "target_path": report.name,
            "delivery": {"revision": revision, "page_bytes_sha256": "sha256:partial",
                         "delivery_status": "DELIVERED"}}
    seed_report_footnotes(runtime, read)
    assert report_footnote_projection(runtime) is None
    read["delivery"]["page_bytes_sha256"] = revision
    read["delivery"]["delivery_status"] = "WITHHELD"
    seed_report_footnotes(runtime, read)
    assert report_footnote_projection(runtime) is None
    read["delivery"]["delivery_status"] = "DELIVERED"
    seed_report_footnotes(runtime, read)
    projection = report_footnote_projection(runtime)
    assert projection is not None

    body = json.loads(raw)
    messages = body["messages"]
    for _ in range(2):
        _project_report_footnotes(messages, runtime, body["tools"], None)
        assert _footnotes(json.dumps(body).encode()) == _footnotes(raw)
    messages[-1]["content"] = [{"type": "text", "text": messages[-1]["content"]}]
    for _ in range(2):
        _project_report_footnotes(messages, runtime, body["tools"], None)
        assert _footnotes(json.dumps(body).encode()) == _footnotes(raw)
    protected = json.dumps(messages[:-1]).encode()
    runtime.frame_ceiling = 32
    _project_report_footnotes(messages, runtime, body["tools"], None)
    assert not _footnotes(json.dumps(body).encode())
    assert json.dumps(messages[:-1]).encode() == protected

    report.write_text(REVISION, encoding="utf-8")
    assert report_footnote_projection(runtime) is None  # An unobserved revision has no binding.
    refresh_after_applied_edit(runtime, {"kind": "shell_effect", "result_class": "APPLIED",
                                       "changed_files": [{"path": report.name}]}, binding())
    revised = report_footnote_projection(runtime)
    assert revised is None

    source.write_text(PASSAGE + "The source was revised.\n", encoding="utf-8")
    assert report_footnote_projection(runtime) is None


@pytest.mark.host_sandbox
def test_f047_footnote_stable_internal_off_request_bytes_match_pinned_099(tmp_path, tmp_path_factory):
    base = pinned_tree(BASE, tmp_path_factory)
    published = pinned_tree(PUBLIC, tmp_path_factory)
    repo, profile = _source_fixture(tmp_path, profile_tree=base)
    compatible = _shared_profile(base, published, tmp_path / "shared-profile.json")
    shared = json.loads(compatible.read_bytes())
    historical = json.loads(profile.read_bytes())
    for selected in (historical, shared):
        selected["switches"].update({"STATEFRAME_CHECKPOINT_EVERY": "2", CHECKPOINT_ASYNC: "off"})
    profile.write_text(json.dumps(historical), encoding="utf-8")
    compatible.write_text(json.dumps(shared), encoding="utf-8")
    shared["switches"][SOURCE_EVIDENCE] = "off"
    adjacent = tmp_path / "adjacent-profile.json"
    adjacent.write_text(json.dumps(shared), encoding="utf-8")
    launcher = _launcher(tmp_path)
    capacity_repo = _capacity_parity_fixture(tmp_path)
    run = tmp_path / "run"
    reports, capacity, report_diffs, capacity_diffs = {}, {}, {}, {}
    with _endpoint() as (server, endpoint):
        for label, tree, settings, mode in (
            ("historical", base, profile, None),
            ("historical-shared", base, compatible, None),
            ("public", published, adjacent, None),
            ("default", ROOT, adjacent, None),
            ("explicit-off", ROOT, adjacent, "false"),
        ):
            python = tree_python(tree / "src", tmp_path / f"{label}-python")
            assert_tree_imports(python, tree / "src", Path(tree.anchor))
            reports[label] = _run_report(tmp_path, python, launcher, repo, settings, server, endpoint,
                                         mode, resume=True, synchronous_checkpoint=True)
            report_diffs[label] = _checked_diff(run, "report.md", b"+Caching reduces load[^20].")
            run.rename(tmp_path / f"{label}-report")
            capacity[label] = _run_capacity_parity(tmp_path, python, launcher, settings, capacity_repo,
                                                    mode=mode)
            capacity_diffs[label] = _checked_diff(run, "app.py", b"+VALUE = 7")
            run.rename(tmp_path / f"{label}-capacity")

    for traces, task in ((reports, REPORT_TASK), (capacity, CAPACITY_TASK)):
        _assert_wire_equal(traces["historical"], traces["historical-shared"],
                           step=f"0.10.2 original/shared: {task}")
        expected = [expected_current_request(raw, task) for raw in traces["public"]]
        _assert_wire_equal(expected, traces["default"], step=f"0.12.8/current: {task}")
        _assert_wire_equal(traces["default"], traces["explicit-off"], step=f"unset/explicit off: {task}")
        assert all(PREFIX.encode() not in raw for trace in traces.values() for raw in trace)
    assert len(set(report_diffs.values())) == len(set(capacity_diffs.values())) == 1


def _checked_diff(run, changed_path, added_line):
    summary = json.loads((run / "summary.json").read_bytes())
    assert summary["tests_before"]["passed"] is False and summary["tests_after"]["passed"] is True
    assert summary["files_changed"] == [changed_path] and not summary["test_files_changed"]
    diff = (run / "final.diff").read_bytes()
    assert added_line in diff
    return diff


@contextmanager
def _capacity_endpoint():
    requests = []
    script = Script({"model": "capacity-mock", "strict_openai": True,
                     "steps": [], "tokenize": {"mode": "ok"}})
    parent_handler = make_handler(script)
    class Handler(parent_handler):
        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                return super().do_POST()
            wire = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = (gzip.decompress(wire)
                    if self.headers.get("Content-Encoding") == "gzip" else wire)
            requests.append(body)
            request_number = len(requests)
            if request_number == 1:
                self._send(400, CAPACITY_ERROR)
                return
            submitted = json.loads(body)
            offered = {item.get("function", {}).get("name")
                       for item in submitted.get("tools", []) if isinstance(item, dict)}
            assert {"str_replace", "run_tests", "done"} <= offered, offered
            self._send(200, {
                "id": f"chatcmpl-{request_number}",
                "object": "chat.completion",
                "model": script.model,
                "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                    "role": "assistant", "content": "",
                    "tool_calls": [
                        {"id": f"call_{request_number}_edit", "type": "function",
                         "function": {"name": "str_replace", "arguments": json.dumps({
                             "path": "app.py", "old_str": "VALUE = 6",
                             "new_str": "VALUE = 7"})}},
                        {"id": f"call_{request_number}_tests", "type": "function",
                         "function": {"name": "run_tests", "arguments": json.dumps({
                             "target": "tests/test_app.py"})}},
                        {"id": f"call_{request_number}_done", "type": "function",
                         "function": {"name": "done", "arguments": json.dumps({
                             "summary": "app.py now defines seven and its test passes."})}},
                    ],
                }}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10,
                          "total_tokens": 110},
            })

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        yield requests, endpoint
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=scaled(2))
        assert not thread.is_alive(), "capacity F047 endpoint did not stop after shutdown"


def _capacity_parity_fixture(tmp_path):
    repo = tmp_path / "capacity-repo"
    repo.mkdir()
    (repo / "app.py").write_text("VALUE = 6\n", encoding="utf-8")
    tests = repo / "tests"
    tests.mkdir()
    (tests / "test_app.py").write_text(
        "from app import VALUE\n\n"
        "def test_value_is_seven():\n"
        "    assert VALUE == 7\n", encoding="utf-8")
    return repo


def _run_capacity_parity(tmp_path, python, launcher, profile, repo, *, mode):
    from _journal import measurement_events

    run = tmp_path / "run"
    with _capacity_endpoint() as (requests, endpoint):
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("STATEFRAME_", "REACT_"))
               and key != "PYTHONPATH"}
        env.update({"HOME": str(tmp_path / "home"),
                    "STATEFRAME_HOME": isolated_stateframe_home(),
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONHASHSEED": "0"})
        env["STATEFRAME_CHECKPOINT"] = "off"
        if mode is not None:
            env[SWITCH] = mode
        command = [str(python), str(launcher), "run", "--repo", str(repo), "--task",
                   CAPACITY_TASK, "--endpoint", endpoint,
                   "--model", "capacity-mock", "--run-dir", str(run), "--max-turns", "1",
                   "--test-cmd", "python3 -m pytest -q tests/test_app.py",
                   "--runner-kind", "pytest", "--test-python", sys.executable,
                   "--target", "app.py", "--edit", "app.py", "--shell", "off",
                   "--no-project-hooks", "--no-instructions", "--timeout", "180",
                   "--profile", str(profile), "--quiet", "--json"]
        result = _run_subprocess(
            command, env=env, cwd=tmp_path, capture_output=True, text=True,
            timeout=scaled(240), step="F047 capacity StateFrame run", check=False)
        assert result.returncode == 0, result.stdout + result.stderr
    assert len(requests) == 2
    assert len(requests[1]) < len(requests[0])
    assert json.loads((run / "spec.json").read_bytes())["profile"] == str(profile)
    wire = [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]
    assert wire == requests
    events = measurement_events(run)
    assert any(event.get("kind") == "capacity_retry" for event in events), events
    return requests


@pytest.mark.host_sandbox
def test_f047_off_capacity_requalification_request_bytes_match_pinned_099(
        tmp_path, tmp_path_factory):
    from tools.adjacent_release import ADJACENT_RELEASE, write_shared_profile

    base = pinned_tree(BASE, tmp_path_factory)
    public = pinned_tree(PUBLIC, tmp_path_factory)
    adjacent = pinned_tree(ADJACENT_RELEASE, tmp_path_factory)
    launcher = _launcher(tmp_path)
    repo = _capacity_parity_fixture(tmp_path)
    historical = _checkpoint_profile(tmp_path / "historical-profile.json", base)
    compatible = write_shared_profile(base, tmp_path / "shared-profile.json", public, adjacent, ROOT)
    profile = json.loads(compatible.read_bytes())
    profile["switches"]["STATEFRAME_CHECKPOINT_EVERY"] = "2"
    compatible.write_text(json.dumps(profile), encoding="utf-8")
    profile["switches"][SOURCE_EVIDENCE] = "off"
    modern = tmp_path / "modern-profile.json"
    modern.write_text(json.dumps(profile), encoding="utf-8")

    run = tmp_path / "run"
    traces, diffs = {}, {}
    for label, tree, settings, mode in (
        ("historical", base, historical, None),
        ("historical-shared", base, compatible, None),
        ("public", public, modern, None),
        ("adjacent", adjacent, modern, None),
        ("current", ROOT, modern, None),
        ("explicit-off", ROOT, modern, "false"),
    ):
        python = tree_python(tree / "src", tmp_path / f"{label}-python")
        assert_tree_imports(python, tree / "src", Path(tree.anchor))
        traces[label] = _run_capacity_parity(tmp_path, python, launcher, settings, repo, mode=mode)
        diffs[label] = _checked_diff(run, "app.py", b"+VALUE = 7")
        run.rename(tmp_path / f"{label}-run")

    _assert_wire_equal(traces["historical"], traces["historical-shared"], step="0.10.2 original/shared")
    expected = [expected_current_request(raw, CAPACITY_TASK) for raw in traces["public"]]
    _assert_wire_equal(expected, traces["adjacent"], step="0.12.8/adjacent")
    _assert_wire_equal(traces["adjacent"], traces["current"], step="adjacent/current")
    _assert_wire_equal(traces["current"], traces["explicit-off"], step="unset/explicit off")
    assert all(PREFIX.encode() not in raw for trace in traces.values() for raw in trace)
    assert len(set(diffs.values())) == 1


def test_f047_footnote_stable_internal_switch_defaults_off(monkeypatch):
    from stateframe.runner import OPT_IN_SWITCHES, resolve_opt_in_switches

    monkeypatch.delenv(SWITCH, raising=False)
    assert OPT_IN_SWITCHES[SWITCH] == ("off", "on")
    assert SWITCH not in resolve_opt_in_switches()
    for value in ("off", "false", "0"):
        monkeypatch.setenv(SWITCH, value)
        assert resolve_opt_in_switches()[SWITCH] == "off"
    monkeypatch.setenv(SWITCH, "on")
    assert resolve_opt_in_switches()[SWITCH] == "on"


@pytest.mark.host_sandbox
def test_f047_footnote_stable_internal_on_path_is_bounded_and_idempotent(tmp_path):
    repo, profile = _source_fixture(tmp_path)
    launcher = _launcher(tmp_path)
    python = tree_python(ROOT / "src", tmp_path / "python")
    with _endpoint() as (server, endpoint):
        control = _run_report(tmp_path, python, launcher, repo, profile, server, endpoint,
                              "on", resume=False, checkpoint=False)
        (tmp_path / "run").rename(tmp_path / "uninterrupted-run")
        resumed = _run_report(tmp_path, python, launcher, repo, profile, server, endpoint,
                              "on", resume=True)
    assert not _footnotes(control[0])
    original = _footnotes(control[1])
    assert [row["marker"] for row in original] == ["1", "2"]
    assert original[0]["original_clause"] == "Acceleration reduces wait"
    assert original[0]["passage"] == ["evidence.txt", 2, 2]
    assert original[0]["source_revision"] == "sha256:" + hashlib.sha256(PASSAGE.encode()).hexdigest()
    assert original[0]["passage_sha256"] == hashlib.sha256(b"Latency fell by 20%.\n").hexdigest()
    revised = _footnotes(control[2])
    assert revised == []
    assert [_footnotes(raw) for raw in resumed[:3] + resumed[4:]] == [_footnotes(raw) for raw in control]
    assert all(PASSAGE.splitlines()[0] not in json.dumps(_footnotes(raw)) for raw in resumed)
    _assert_edit_refresh_and_capacity(tmp_path, control[1])


def _footnote_runtime(root, report_text):
    from kernel_post_edit_refresh import _refresh_report_footnotes

    root.mkdir(parents=True, exist_ok=True)
    report_path = root / "report.md"
    evidence_path = root / "evidence.txt"
    report_path.write_text(report_text, encoding="utf-8")
    evidence_path.write_text("Latency fell by 20%.\nThroughput rose by 15%.\n", encoding="utf-8")

    def binding():
        return {"product_files": {
            path.name: "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (report_path, evidence_path)
        }}

    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), binding=binding,
                              _proposition_footnotes={})
    current = binding()
    revision = current["product_files"][report_path.name]
    _refresh_report_footnotes(runtime, root, report_path.name, current,
                              (report_path.read_text(encoding="utf-8"), revision))
    return runtime, binding


def _projected_rows(runtime):
    from kernel_post_edit_refresh import report_footnote_projection

    projection = report_footnote_projection(runtime)
    return json.loads(projection.removeprefix(PREFIX)) if projection else []


def _applied_report_edit(runtime, binding, *paths):
    from kernel_post_edit_refresh import refresh_after_applied_edit

    refresh_after_applied_edit(
        runtime,
        {"kind": "str_replace", "result_class": "APPLIED",
         "changed_files": [{"path": path} for path in paths]},
        binding(),
    )


def _reread_report_footnotes(runtime, binding, path="report.md"):
    from kernel_post_edit_refresh import seed_report_footnotes

    revision = binding()["product_files"][path]
    seed_report_footnotes(runtime, {
        "kind": "read", "result_class": "OK", "target_path": path,
        "delivery": {"delivery_status": "DELIVERED", "revision": revision,
                     "page_bytes_sha256": revision},
    })


def test_f047_single_letter_sentence_end_preserves_same_marker_binding(tmp_path):
    runtime, binding = _footnote_runtime(
        tmp_path, "Latency fell[^1].\n\n[^1]: [Benchmark](evidence.txt#L1)\n")
    latency, = _projected_rows(runtime)
    (tmp_path / "report.md").write_text(
        "We tested configuration A. Latency fell[^1].\n\n"
        "[^1]: [Benchmark](evidence.txt#L1)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == [latency]


def test_f047_us_initialism_does_not_end_negated_sentence_on_first_read(tmp_path):
    runtime, _ = _footnote_runtime(
        tmp_path,
        "We found no evidence that U.S. GDP rose[^9] or inflation fell[^10].\n\n"
        "[^9]: [GDP](evidence.txt#L1)\n"
        "[^10]: [Inflation](evidence.txt#L2)\n",
    )

    assert _projected_rows(runtime) == []


def test_f047_us_initialism_negation_survives_revision_alignment(tmp_path):
    runtime, binding = _footnote_runtime(
        tmp_path, "Inflation fell[^1].\n\n[^1]: [Inflation](evidence.txt#L2)\n")
    assert [row["original_clause"] for row in _projected_rows(runtime)] == ["Inflation fell"]
    (tmp_path / "report.md").write_text(
        "We found no evidence that U.S. GDP rose[^9] or inflation fell[^10].\n\n"
        "[^9]: [GDP](evidence.txt#L1)\n"
        "[^10]: [Inflation](evidence.txt#L2)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []


def test_f047_revised_us_claim_retires_old_marker_sentence_binding(tmp_path):
    runtime, binding = _footnote_runtime(
        tmp_path, "GDP rose[^1].\n\n[^1]: [GDP](evidence.txt#L1)\n")
    assert len(_projected_rows(runtime)) == 1
    (tmp_path / "report.md").write_text(
        "The sample covers the U.S. GDP rose[^1]. Costs increased.\n\n"
        "[^1]: [GDP](evidence.txt#L1)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    _reread_report_footnotes(runtime, binding)

    assert _projected_rows(runtime) == []


@pytest.mark.parametrize("first_marker", ["", "[^9]"])
def test_f047_abbreviation_keeps_negation_in_scope_after_passage_change(tmp_path, first_marker):
    runtime, binding = _footnote_runtime(
        tmp_path, "Latency fell[^1].\n\n[^1]: [Latency](evidence.txt#L1)\n")
    assert [row["original_clause"] for row in _projected_rows(runtime)] == ["Latency fell"]
    (tmp_path / "report.md").write_text(
        f"We found no evidence that costs rose in the U.S.{first_marker} or latency fell[^10].\n\n"
        "[^9]: [Costs](evidence.txt#L2)\n"
        "[^10]: [Other sample](evidence.txt#L2)\n", encoding="utf-8")

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []


def test_f047_separately_cited_claims_are_retired_after_sentence_merge(tmp_path):
    runtime, binding = _footnote_runtime(
        tmp_path, "There were no errors[^1]. Latency fell[^2].\n\n"
        "[^1]: [Errors](evidence.txt#L2)\n[^2]: [Latency](evidence.txt#L1)\n")
    assert len(_projected_rows(runtime)) == 2
    (tmp_path / "report.md").write_text(
        "There were no errors[^10], and latency fell[^20].\n\n"
        "[^10]: [Errors](evidence.txt#L2)\n[^20]: [Latency](evidence.txt#L1)\n",
        encoding="utf-8")

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []
    _reread_report_footnotes(runtime, binding)
    assert _projected_rows(runtime) == []


def test_f047_renumbered_claim_between_commas_is_retired(tmp_path):
    runtime, binding = _footnote_runtime(
        tmp_path, "Latency fell[^2].\n\n[^2]: [Latency](evidence.txt#L1)\n")
    assert len(_projected_rows(runtime)) == 1
    (tmp_path / "report.md").write_text(
        "Throughput rose, latency fell[^20], and costs held steady.\n\n"
        "[^20]: [Latency](evidence.txt#L1)\n", encoding="utf-8")

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []
    _reread_report_footnotes(runtime, binding)
    assert _projected_rows(runtime) == []


@pytest.mark.parametrize("sentence, line", [
    ("Throughput rose, latency fell[^20], and costs held steady.", 2),
    ("We found no evidence that throughput rose[^9], and latency fell[^20].", 1),
])
def test_f047_comma_recovery_requires_independent_claim_and_original_passage(
        tmp_path, sentence, line):
    runtime, binding = _footnote_runtime(
        tmp_path, "Latency fell[^2].\n\n[^2]: [Latency](evidence.txt#L1)\n")
    assert len(_projected_rows(runtime)) == 1
    (tmp_path / "report.md").write_text(
        f"{sentence}\n\n[^9]: [Throughput](evidence.txt#L2)\n"
        f"[^20]: [Sample](evidence.txt#L{line})\n", encoding="utf-8")

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []


def test_f047_removed_claim_and_renumbered_survivor_are_unbound(tmp_path):
    original = (
        "Latency fell[^1]. Throughput rose[^2].\n\n"
        "[^1]: [Benchmark](evidence.txt#L1-L2)\n"
        "[^2]: [Benchmark](evidence.txt#L1-L2)\n"
    )
    runtime, binding = _footnote_runtime(tmp_path, original)
    assert {row["original_clause"] for row in _projected_rows(runtime)} == {
        "Latency fell", "Throughput rose"}
    (tmp_path / "report.md").write_text(
        "Throughput rose[^10].\n\n[^10]: [Benchmark](evidence.txt#L1-L2)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []
    _reread_report_footnotes(runtime, binding)
    assert _projected_rows(runtime) == []


def test_f047_negated_or_split_does_not_retain_positive_clause_binding(tmp_path):
    original = (
        "Latency fell[^1].\n\n"
        "[^1]: [Benchmark](evidence.txt#L2)\n"
    )
    runtime, binding = _footnote_runtime(tmp_path / "negated_or", original)
    report_path = tmp_path / "negated_or/report.md"
    report_path.write_text(
        "We found no evidence that throughput rose or latency fell[^10].\n\n"
        "[^10]: [Benchmark](evidence.txt#L2)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    rows = _projected_rows(runtime)
    assert rows == []


@pytest.mark.parametrize("first_marker", ["", "[^9]"])
def test_f047_negation_covering_both_conjuncts_retires_old_binding(tmp_path, first_marker):
    original = "Latency fell[^1].\n\n[^1]: [Benchmark](evidence.txt#L1)\n"
    runtime, binding = _footnote_runtime(tmp_path, original)
    (tmp_path / "report.md").write_text(
        f"We found no evidence that throughput rose by 1.2%{first_marker} and latency fell[^10].\n\n"
        "[^9]: [Throughput](evidence.txt#L2)\n"
        "[^10]: [Latency](evidence.txt#L1)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []


def test_f047_comma_merge_retires_old_sentence_bindings(tmp_path):
    original = (
        "Latency fell[^1]. Throughput rose[^2].\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n"
    )
    runtime, binding = _footnote_runtime(tmp_path / "comma_merge", original)
    report_path = tmp_path / "comma_merge/report.md"
    report_path.write_text(
        "Latency fell[^2], throughput rose[^1], and errors stayed flat.\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []
    _reread_report_footnotes(runtime, binding)
    assert _projected_rows(runtime) == []


def test_f047_source_append_and_reorder_retires_moved_marker_bindings(tmp_path):
    original = (
        "Latency fell[^1]. Throughput rose[^2].\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n"
    )
    runtime, binding = _footnote_runtime(tmp_path / "append_reorder", original)
    (tmp_path / "append_reorder/evidence.txt").write_text(
        (tmp_path / "append_reorder/evidence.txt").read_text(encoding="utf-8")
        + "Unrelated appended line.\n",
        encoding="utf-8",
    )
    report_path = tmp_path / "append_reorder/report.md"
    report_path.write_text(
        "Throughput rose[^1]. Latency fell[^2].\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md", "evidence.txt")

    assert _projected_rows(runtime) == []
    _reread_report_footnotes(runtime, binding)
    assert _projected_rows(runtime) == []


def test_f047_merge_without_callout_retires_changed_marker_sentence(tmp_path):
    original = (
        "Latency fell[^1]. Throughput rose[^2].\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n"
    )
    runtime, binding = _footnote_runtime(tmp_path / "merge_without_callout", original)
    report_path = tmp_path / "merge_without_callout/report.md"
    report_path.write_text(
        "Latency fell[^1] and throughput rose.\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []
    _reread_report_footnotes(runtime, binding)
    assert _projected_rows(runtime) == []


def test_f047_removing_adjacent_callout_retires_changed_marker_sentences(tmp_path):
    original = (
        "Performance improved[^1][^2].\n\n"
        "[^1]: [First measurement](evidence.txt#L1)\n"
        "[^2]: [Second measurement](evidence.txt#L2)\n"
    )
    runtime, binding = _footnote_runtime(tmp_path / "one_adjacent_callout", original)
    report_path = tmp_path / "one_adjacent_callout/report.md"
    report_path.write_text(
        "Performance improved[^2].\n\n"
        "[^1]: [First measurement](evidence.txt#L1)\n"
        "[^2]: [Second measurement](evidence.txt#L2)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []


def test_f047_sentence_end_adjacent_markers_survive_appended_sentence_edit_and_reread(
        tmp_path):
    original = (
        "Latency fell.[^1][^2]\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n"
    )
    runtime, binding = _footnote_runtime(tmp_path / "sentence_end_adjacent", original)
    report_path = tmp_path / "sentence_end_adjacent/report.md"
    report_path.write_text(
        "Latency fell.[^1][^2] Costs rose.\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")
    after_edit = _projected_rows(runtime)
    _reread_report_footnotes(runtime, binding)
    after_reread = _projected_rows(runtime)

    expected = {
        ("Latency fell", "1", ("evidence.txt", 1, 1)),
        ("Latency fell", "2", ("evidence.txt", 2, 2)),
    }
    assert {(row["original_clause"], row["marker"], tuple(row["passage"]))
            for row in after_edit} == expected
    assert {(row["original_clause"], row["marker"], tuple(row["passage"]))
            for row in after_reread} == expected


def test_f047_full_report_reread_refreshes_bindings_after_unrelated_source_append(tmp_path):
    from kernel_post_edit_refresh import seed_report_footnotes

    original = (
        "Latency fell[^1]. Throughput rose[^2].\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n"
    )
    root = tmp_path / "reread_source_append"
    runtime, binding = _footnote_runtime(root, original)
    report_path = root / "report.md"
    report_path.write_text(
        "Throughput rose[^2].\n\nLatency fell[^1].\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n",
        encoding="utf-8",
    )
    _applied_report_edit(runtime, binding, "report.md")
    before = _projected_rows(runtime)
    assert {row["original_clause"] for row in before} == {"Latency fell", "Throughput rose"}

    evidence_path = root / "evidence.txt"
    evidence_path.write_text(
        evidence_path.read_text(encoding="utf-8") + "Unrelated appended line.\n",
        encoding="utf-8",
    )
    current = binding()
    revision = current["product_files"]["report.md"]
    seed_report_footnotes(runtime, {
        "kind": "read", "result_class": "OK", "target_path": "report.md",
        "delivery": {"delivery_status": "DELIVERED", "revision": revision,
                     "page_bytes_sha256": revision},
    })

    after = _projected_rows(runtime)
    assert {row["original_clause"] for row in after} == {"Latency fell", "Throughput rose"}
    assert {(row["original_clause"], tuple(row["passage"])) for row in after} == {
        ("Latency fell", ("evidence.txt", 1, 1)),
        ("Throughput rose", ("evidence.txt", 2, 2)),
    }
    assert {row["source_revision"] for row in after} == {
        current["product_files"]["evidence.txt"]
    }


def test_f047_adjacent_footnotes_bind_to_the_same_clause(tmp_path):
    from kernel_post_edit_refresh import report_footnote_projection

    report = (
        "Latency fell[^a][^b].\n\n"
        "[^a]: [First measurement](evidence.txt#L1)\n"
        "[^b]: [Second measurement](evidence.txt#L2)\n"
    )
    runtime, _ = _footnote_runtime(tmp_path / "adjacent", report)

    projection = report_footnote_projection(runtime)
    assert projection is not None
    rows = json.loads(projection.removeprefix(PREFIX))
    assert [(row["marker"], row["original_clause"], row["passage"])
            for row in rows] == [
        ("a", "Latency fell", ["evidence.txt", 1, 1]),
        ("b", "Latency fell", ["evidence.txt", 2, 2]),
    ]


def test_f047_refresh_does_not_transfer_a_binding_to_a_different_claim(tmp_path):
    from kernel_post_edit_refresh import (
        refresh_after_applied_edit,
        report_footnote_projection,
    )

    original = (
        "Latency fell[^1].\n\n"
        "[^1]: [Benchmark](evidence.txt#L1)\n"
    )
    runtime, binding = _footnote_runtime(tmp_path / "replacement", original)
    report_path = tmp_path / "replacement/report.md"
    replacement = (
        "Throughput rose[^10].\n\n"
        "[^10]: [Benchmark](evidence.txt#L1)\n"
    )
    report_path.write_text(replacement, encoding="utf-8")
    refresh_after_applied_edit(runtime,
                               {"kind": "str_replace", "result_class": "APPLIED",
                                "changed_files": [{"path": "report.md"}]},
                               binding())
    projection = report_footnote_projection(runtime)
    assert projection is None

    both = (
        "Latency fell[^1]. Throughput rose[^10].\n\n"
        "[^1]: [Benchmark](evidence.txt#L1)\n"
        "[^10]: [Benchmark](evidence.txt#L1)\n"
    )
    runtime, binding = _footnote_runtime(tmp_path / "both", original)
    report_path = tmp_path / "both/report.md"
    report_path.write_text(both, encoding="utf-8")
    refresh_after_applied_edit(runtime,
                               {"kind": "str_replace", "result_class": "APPLIED",
                                "changed_files": [{"path": "report.md"}]},
                               binding())
    projection = report_footnote_projection(runtime)
    assert projection is not None
    rows = json.loads(projection.removeprefix(PREFIX))
    assert [(row["marker"], row["original_clause"])
            for row in rows] == [("1", "Latency fell")]


def test_f047_formatting_move_with_new_marker_retires_old_binding(tmp_path):
    from kernel_post_edit_refresh import (
        refresh_after_applied_edit,
        report_footnote_projection,
    )

    original = (
        "Latency fell[^1]. Throughput rose by 15%.\n\n"
        "[^1]: [Benchmark](evidence.txt#L1)\n"
    )
    runtime, binding = _footnote_runtime(tmp_path / "formatted", original)
    before = report_footnote_projection(runtime)
    assert before is not None

    report_path = tmp_path / "formatted/report.md"
    report_path.write_text(
        "Throughput rose by 15%.\n\nLatency **fell**[^10].\n\n"
        "[^10]: [Benchmark](evidence.txt#L1)\n",
        encoding="utf-8",
    )
    refresh_after_applied_edit(runtime,
                               {"kind": "str_replace", "result_class": "APPLIED",
                                "changed_files": [{"path": "report.md"}]},
                               binding())

    after = report_footnote_projection(runtime)
    assert after is None


def test_f047_negated_rewrite_does_not_retain_affirmative_claim_binding(tmp_path):
    from kernel_post_edit_refresh import (
        refresh_after_applied_edit,
        report_footnote_projection,
    )

    original = (
        "Latency fell[^1].\n\n"
        "[^1]: [Benchmark](evidence.txt#L2)\n"
    )
    runtime, binding = _footnote_runtime(tmp_path / "negated", original)
    report_path = tmp_path / "negated/report.md"
    report_path.write_text(
        "We found no evidence that latency fell[^10].\n\n"
        "[^10]: [Benchmark](evidence.txt#L2)\n",
        encoding="utf-8",
    )
    refresh_after_applied_edit(runtime,
                               {"kind": "str_replace", "result_class": "APPLIED",
                                "changed_files": [{"path": "report.md"}]},
                               binding())

    projection = report_footnote_projection(runtime)
    rows = json.loads(projection.removeprefix(PREFIX)) if projection else []
    assert rows == []


def test_f047_source_revision_change_does_not_override_marker_identity(tmp_path):
    from kernel_post_edit_refresh import (
        refresh_after_applied_edit,
        report_footnote_projection,
    )

    original = (
        "Latency fell[^1].\n\n"
        "[^1]: [Benchmark](evidence.txt#L2)\n"
    )
    runtime, binding = _footnote_runtime(tmp_path / "source_revision", original)
    evidence_path = tmp_path / "source_revision/evidence.txt"
    evidence_path.write_text(
        evidence_path.read_text(encoding="utf-8") + "Unrelated appended line.\n",
        encoding="utf-8",
    )
    report_path = tmp_path / "source_revision/report.md"
    report_path.write_text(
        "Latency fell[^10].\n\n"
        "[^10]: [Benchmark](evidence.txt#L2)\n",
        encoding="utf-8",
    )
    refresh_after_applied_edit(runtime,
                               {"kind": "shell_effect", "result_class": "APPLIED",
                                "changed_files": [{"path": "report.md"},
                                                   {"path": "evidence.txt"}]},
                               binding())

    projection = report_footnote_projection(runtime)
    assert projection is None


def test_f047_period_before_marker_binds_sentence_local_footnotes(tmp_path):
    from kernel_post_edit_refresh import report_footnote_projection

    report = (
        "Latency fell.[^1] Throughput rose.[^2]\n\n"
        "[^1]: [Latency sample](evidence.txt#L1)\n"
        "[^2]: [Throughput sample](evidence.txt#L2)\n"
    )
    runtime, _ = _footnote_runtime(tmp_path / "period_before_marker", report)

    projection = report_footnote_projection(runtime)
    assert projection is not None
    rows = json.loads(projection.removeprefix(PREFIX))
    assert [(row["marker"], row["original_clause"], row["passage"])
            for row in rows] == [
        ("1", "Latency fell", ["evidence.txt", 1, 1]),
        ("2", "Throughput rose", ["evidence.txt", 2, 2]),
    ]


def test_f047_aligned_negation_scope_survives_invalidated_first_claim(tmp_path):
    original = (
        "GDP rose[^1]. Inflation fell[^2].\n\n"
        "[^1]: [GDP](evidence.txt#L1)\n"
        "[^2]: [Inflation](evidence.txt#L2)\n"
    )
    runtime, binding = _footnote_runtime(tmp_path / "negated_merge", original)
    report_path = tmp_path / "negated_merge/report.md"
    report_path.write_text(
        "We found no evidence that U.S. GDP rose[^9] or inflation fell[^10].\n\n"
        "[^9]: [GDP](evidence.txt#L1)\n"
        "[^10]: [Inflation](evidence.txt#L2)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []


def test_f047_reordered_claims_with_new_markers_retire_old_bindings(tmp_path):
    original = (
        "Throughput rose[^2]. Latency fell[^1].\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n"
    )
    runtime, binding = _footnote_runtime(tmp_path / "reordered_negation", original)
    report_path = tmp_path / "reordered_negation/report.md"
    report_path.write_text(
        "We found no evidence that latency fell[^10]. Throughput rose[^20].\n\n"
        "[^10]: [Latency](evidence.txt#L1)\n"
        "[^20]: [Throughput](evidence.txt#L2)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []


def test_f047_new_sentence_before_same_claim_with_new_marker_retires_binding(tmp_path):
    runtime, binding = _footnote_runtime(
        tmp_path / "inserted_sentence",
        "Latency fell[^1].\n\n[^1]: [Latency](evidence.txt#L1)\n",
    )
    report_path = tmp_path / "inserted_sentence/report.md"
    report_path.write_text(
        "The control showed no change. Latency fell[^10].\n\n"
        "[^10]: [Latency](evidence.txt#L1)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []


def test_f047_marker_inside_retracted_claim_does_not_keep_affirmative_binding(tmp_path):
    runtime, binding = _footnote_runtime(
        tmp_path / "retracted_claim",
        "Latency fell[^1].\n\n[^1]: [Latency](evidence.txt#L1)\n",
    )
    report_path = tmp_path / "retracted_claim/report.md"
    report_path.write_text(
        "The claim that latency fell[^1] was retracted.\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []


def test_f047_signed_numeric_change_does_not_retain_old_claim_text(tmp_path):
    runtime, binding = _footnote_runtime(
        tmp_path / "signed_change",
        "The latency adjustment was -5 ms[^1].\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n",
    )
    report_path = tmp_path / "signed_change/report.md"
    report_path.write_text(
        "The latency adjustment was +5 ms[^1].\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []


def test_f047_first_read_us_sentence_boundary_does_not_carry_negation(tmp_path):
    runtime, _ = _footnote_runtime(
        tmp_path / "initialism_boundary",
        "There were no outages in the U.S. Canadian latency fell[^1] and "
        "throughput rose[^2].\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n",
    )

    rows = _projected_rows(runtime)

    assert [(row["original_clause"], row["marker"], row["passage"])
            for row in rows] == [
        ("throughput rose", "2", ["evidence.txt", 2, 2]),
    ]


def test_f047_marker_after_retracted_claim_retires_old_binding(tmp_path):
    runtime, binding = _footnote_runtime(
        tmp_path / "marker_after_retraction",
        "Latency fell[^1].\n\n[^1]: [Latency](evidence.txt#L1)\n",
    )
    report_path = tmp_path / "marker_after_retraction/report.md"
    report_path.write_text(
        "The claim that latency fell was retracted[^1].\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []


def test_f047_currency_change_is_not_a_surviving_aligned_claim(tmp_path):
    runtime, binding = _footnote_runtime(
        tmp_path / "currency_change",
        "The fee was $5[^1].\n\n[^1]: [Fee](evidence.txt#L1)\n",
    )
    report_path = tmp_path / "currency_change/report.md"
    report_path.write_text(
        "The fee was €5[^1].\n\n[^1]: [Fee](evidence.txt#L1)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []


def test_f047_inserted_modifier_retires_old_binding(tmp_path):
    runtime, binding = _footnote_runtime(
        tmp_path / "inserted_modifier",
        "Latency fell[^1].\n\n[^1]: [Latency](evidence.txt#L1)\n",
    )
    report_path = tmp_path / "inserted_modifier/report.md"
    report_path.write_text(
        "Latency suddenly fell[^10].\n\n"
        "[^10]: [Latency](evidence.txt#L1)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []


def test_f047_initialism_boundary_does_not_suppress_later_claim(tmp_path):
    runtime, _ = _footnote_runtime(
        tmp_path / "initialism_after_no_evidence",
        "We found no evidence that outages originated in the U.S. "
        "Canadian latency fell[^1] and throughput rose[^2].\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n",
    )

    assert [(row["original_clause"], row["marker"], row["passage"])
            for row in _projected_rows(runtime)] == [
        ("throughput rose", "2", ["evidence.txt", 2, 2]),
    ]


def test_f047_comma_merge_reread_keeps_old_bindings_retired(tmp_path):
    from kernel_post_edit_refresh import seed_report_footnotes

    original = (
        "Latency fell[^1]. Throughput rose[^2].\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n"
    )
    root = tmp_path / "comma_merge_reread"
    runtime, binding = _footnote_runtime(root, original)
    report_path = root / "report.md"
    report_path.write_text(
        "Latency fell[^2], throughput rose[^1], and errors stayed flat.\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n",
        encoding="utf-8",
    )
    _applied_report_edit(runtime, binding, "report.md")

    before = _projected_rows(runtime)
    revision = binding()["product_files"]["report.md"]
    seed_report_footnotes(runtime, {
        "kind": "read", "result_class": "OK", "target_path": "report.md",
        "delivery": {"delivery_status": "DELIVERED", "revision": revision,
                     "page_bytes_sha256": revision},
    })

    assert before == []
    assert _projected_rows(runtime) == []


def test_f047_unterminated_us_negation_retires_same_passage_binding(tmp_path):
    runtime, binding = _footnote_runtime(
        tmp_path / "unterminated_us_negation",
        "Latency fell[^1].\n\n[^1]: [Benchmark](evidence.txt#L1)\n",
    )
    report_path = tmp_path / "unterminated_us_negation/report.md"
    report_path.write_text(
        "We found no evidence that costs rose in the U.S. or latency fell[^10]\n\n"
        "[^10]: [Benchmark](evidence.txt#L1)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")

    assert _projected_rows(runtime) == []


def test_f047_added_and_retires_binding_after_edit_and_reread(tmp_path):
    runtime, binding = _footnote_runtime(
        tmp_path / "new_and_sentence",
        "Latency fell[^1].\n\n[^1]: [Benchmark](evidence.txt#L1)\n",
    )
    latency, = _projected_rows(runtime)
    report_path = tmp_path / "new_and_sentence/report.md"
    report_path.write_text(
        "We found no evidence that costs changed. And latency fell[^1].\n\n"
        "[^1]: [Benchmark](evidence.txt#L1)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")
    after_edit = _projected_rows(runtime)
    _reread_report_footnotes(runtime, binding)

    assert after_edit == []
    assert _projected_rows(runtime) == []


def test_f047_added_but_retires_marker_sentence_binding_after_reread(tmp_path):
    runtime, binding = _footnote_runtime(
        tmp_path / "new_negative_sentence",
        "Latency fell[^1].\n\n[^1]: [Benchmark](evidence.txt#L1)\n",
    )
    latency, = _projected_rows(runtime)
    (tmp_path / "new_negative_sentence/report.md").write_text(
        "Costs did not change. But latency fell[^1].\n\n"
        "[^1]: [Benchmark](evidence.txt#L1)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")
    after_edit = _projected_rows(runtime)
    _reread_report_footnotes(runtime, binding)

    assert after_edit == []
    assert _projected_rows(runtime) == []


def test_f047_unrelated_negative_sentence_before_surviving_marker_keeps_binding(tmp_path):
    runtime, binding = _footnote_runtime(
        tmp_path / "unrelated_negative_sentence",
        "Latency fell[^1].\n\n[^1]: [Benchmark](evidence.txt#L1)\n",
    )
    latency, = _projected_rows(runtime)
    (tmp_path / "unrelated_negative_sentence/report.md").write_text(
        "We found no evidence that costs changed. Latency fell[^1].\n\n"
        "[^1]: [Benchmark](evidence.txt#L1)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")
    after_edit = _projected_rows(runtime)
    _reread_report_footnotes(runtime, binding)

    assert after_edit == [{**latency, "marker": "1"}]
    assert _projected_rows(runtime) == [{**latency, "marker": "1"}]


def test_f047_denial_before_aligned_claim_retires_affirmative_binding(tmp_path):
    runtime, binding = _footnote_runtime(
        tmp_path / "denied_claim",
        "Latency fell[^1].\n\n[^1]: [Benchmark](evidence.txt#L1)\n",
    )
    (tmp_path / "denied_claim/report.md").write_text(
        "The benchmark did not show that, after the upgrade, latency fell[^1].\n\n"
        "[^1]: [Benchmark](evidence.txt#L1)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")
    after_edit = _projected_rows(runtime)
    _reread_report_footnotes(runtime, binding)

    assert all(row["original_clause"] != "Latency fell" for row in after_edit)
    assert all(row["original_clause"] != "Latency fell"
               for row in _projected_rows(runtime))


def test_f047_changed_claim_and_new_marker_are_unbound_after_edit_and_reread(tmp_path):
    root = tmp_path / "repeated_claim_words"
    runtime, binding = _footnote_runtime(
        root,
        "Latency fell[^1].\n\n[^1]: [Latency](evidence.txt#L1)\n",
    )
    (root / "evidence.txt").write_text(
        "Latency fell by 20%.\nError rate fell by 2%.\n", encoding="utf-8")
    (root / "report.md").write_text(
        "Latency rose[^1]. Error rate fell[^2].\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Error rate](evidence.txt#L2)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md", "evidence.txt")
    after_edit = _projected_rows(runtime)
    _reread_report_footnotes(runtime, binding)

    assert after_edit == []
    assert _projected_rows(runtime) == []


def test_f047_sentence_after_punctuated_marker_keeps_binding_after_reread(tmp_path):
    root = tmp_path / "sentence_after_punctuated_marker"
    runtime, binding = _footnote_runtime(
        root,
        "Latency fell.[^1]\n\n[^1]: [Latency](evidence.txt#L1)\n",
    )
    original, = _projected_rows(runtime)
    (root / "report.md").write_text(
        "Latency fell.[^1] Costs rose.\n\n[^1]: [Latency](evidence.txt#L1)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")
    after_edit = _projected_rows(runtime)
    _reread_report_footnotes(runtime, binding)

    assert after_edit == [original]
    assert _projected_rows(runtime) == [original]


def test_f047_following_sentence_binding_survives_marker_punctuation_edit_and_reread(
        tmp_path):
    original_report = (
        "Latency fell.[^1] Throughput rose. [^2]\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n"
    )
    root = tmp_path / "following_sentence_marker"
    runtime, binding = _footnote_runtime(root, original_report)
    throughput, = [row for row in _projected_rows(runtime) if row["marker"] == "2"]
    (root / "report.md").write_text(
        "Latency fell[^1]. Throughput rose. [^2]\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")
    after_edit = _projected_rows(runtime)
    _reread_report_footnotes(runtime, binding)
    after_reread = _projected_rows(runtime)

    assert [row for row in after_edit if row["marker"] == "2"] == [throughput]
    assert [row for row in after_reread if row["marker"] == "2"] == [throughput]


def test_f047_preceding_punctuated_marker_does_not_join_following_identity_after_reread(
        tmp_path):
    original_report = (
        "Latency fell.[^1] Throughput rose. [^2]\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n"
    )
    root = tmp_path / "preceding_punctuated_marker"
    runtime, binding = _footnote_runtime(root, original_report)
    throughput, = [row for row in _projected_rows(runtime) if row["marker"] == "2"]
    (root / "report.md").write_text(
        "Latency fell.[^1] Throughput rose[^2].\n\n"
        "[^1]: [Latency](evidence.txt#L1)\n"
        "[^2]: [Throughput](evidence.txt#L2)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")
    after_edit = _projected_rows(runtime)
    _reread_report_footnotes(runtime, binding)
    after_reread = _projected_rows(runtime)

    assert [row for row in after_edit if row["marker"] == "2"] == [throughput]
    assert [row for row in after_reread if row["marker"] == "2"] == [throughput]


def test_f047_repointed_marker_cannot_transfer_binding_to_new_marker_after_reread(tmp_path):
    root = tmp_path / "repointed_marker_transfer"
    runtime, binding = _footnote_runtime(
        root,
        "Latency fell[^1].\n\n[^1]: [Latency](evidence.txt#L1)\n",
    )
    original, = _projected_rows(runtime)
    (root / "report.md").write_text(
        "Latency fell[^1]. Error rate fell[^2].\n\n"
        "[^1]: [Error rate](evidence.txt#L2)\n"
        "[^2]: [Latency](evidence.txt#L1)\n",
        encoding="utf-8",
    )

    _applied_report_edit(runtime, binding, "report.md")
    after_edit = _projected_rows(runtime)
    _reread_report_footnotes(runtime, binding)

    assert after_edit == []
    assert _projected_rows(runtime) == []
    assert original["passage"] == ["evidence.txt", 1, 1]


@pytest.mark.parametrize(
    ("revised_claim", "expected_binding"),
    [
        ("We found no evidence that costs changed. Latency fell[^1].", "keep"),
        ("The benchmark did not show that, after the upgrade, latency fell[^1].",
         "retire"),
        ("Costs changed. We found no evidence that latency fell[^1].", "retire"),
        ("Latency rose[^1]. Error rate fell[^2].", "retire"),
        ("Latency rose by 1.2%[^1]", "retire"),
        ("latency  fell[^1]", "keep"),
    ],
    ids=("unrelated-prior-sentence", "denial-in-marker-sentence",
         "denial-after-sentence-boundary", "changed-claim-and-new-marker",
         "changed-value", "case-and-whitespace-only"),
)
def test_f047_marker_sentence_identity_controls_binding_after_edit_and_reread(
        tmp_path, revised_claim, expected_binding):
    root = tmp_path / "marker_sentence_identity"
    runtime, binding = _footnote_runtime(
        root,
        "Latency fell[^1].\n\n[^1]: [Latency](evidence.txt#L1)\n",
    )
    original, = _projected_rows(runtime)
    definitions = "\n\n[^1]: [Latency](evidence.txt#L1)\n"
    if "[^2]" in revised_claim:
        definitions += "[^2]: [Throughput](evidence.txt#L2)\n"
    (root / "report.md").write_text(revised_claim + definitions, encoding="utf-8")

    _applied_report_edit(runtime, binding, "report.md")
    after_edit = _projected_rows(runtime)
    _reread_report_footnotes(runtime, binding)
    after_reread = _projected_rows(runtime)

    if expected_binding == "keep":
        expected = [original]
        assert after_edit == expected
        assert after_reread == expected
    else:
        assert after_edit == []
        assert after_reread == []
