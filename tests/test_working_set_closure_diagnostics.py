"""Cold static-site closure proof and bounded pre-send refusal diagnostics."""
import json

import pytest

import kernel_reason_log as reason_log
from kernel_request_evidence_closure import build_source_closure
from kernel_request_seal import RequestSealError
from kernel_request_source_window import verify_final_source_delivery
from kernel_working_set_live import prepare_live
from test_working_set_cutover import hook  # noqa: F401


def test_sparse_references_share_exact_closure_spans(tmp_path):
    import inspect

    path = "sample.py"
    source = "".join(f"VALUE_{i} = calculate_total()\n\n" for i in range(110))
    (tmp_path / path).write_text(source, encoding="utf-8")
    options = ({"compact_units": True}
               if "compact_units" in inspect.signature(build_source_closure).parameters else {})
    closure = build_source_closure(
        tmp_path, [path], "Adjust calculate_total calls in sample.py.", target_path=path, **options
    ).as_dict()
    assert not closure["omissions"]
    assert closure["source_contents"][path] == source
    covered = {line for unit in closure["units"] for line in range(unit["start_line"], unit["end_line"] + 1)}
    assert set(range(1, 220, 2)) <= covered


@pytest.mark.parametrize("unresolvable_source", [False, True])
def test_cold_static_site_certifies_or_explains_refusal(hook, monkeypatch, tmp_path, unresolvable_source):
    _, capture, runtime, body = hook
    sources = {
        "index.html": '<link rel="stylesheet" href="style.css">\n<p>old@example.test</p>\n'
                      + '<section class="card">Short description</section>\n' * 100,
        "style.css": "".join(f".card-{i} {{ color: black; background: white; }}\n" for i in range(320)),
    }
    for name, text in sources.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    task = ("Change the contact address in index.html to new@example.test.\n\n"
            "Previous conversation:\nAssistant: Centered the layout in style.css.\n"
            "User: Send an update.\nAssistant: No remaining layout work.")
    body["messages"][1]["content"] = "Task: " + task
    declared = list(sources)
    if unresolvable_source:
        # Explicit input authority is unresolvable. Historical prose by itself
        # does not give this path workspace authority or permit logging it.
        declared.append("/outside/private-location.css")
    plan = build_source_closure(tmp_path, declared, task, target_path="index.html").as_dict()
    plan["workspace_authorization"] = {"scope": "fixture", "generation": "current"}
    capture._request_source_closure_override = plan
    runtime._request_source_closure = plan
    monkeypatch.setattr("kernel_request_source_window.verify_final_source_delivery",
                        verify_final_source_delivery)
    problems = tmp_path / "problems.jsonl"
    monkeypatch.setattr(reason_log, "_STATE", reason_log._fresh())
    reason_log.configure(problems_path=problems)
    def qualify():
        return prepare_live(capture, runtime, body, dialect="llama.cpp", reasoning_mode="on")

    if unresolvable_source:
        with pytest.raises(RequestSealError, match="failed closure proof: PARTIAL"):
            qualify()
        assert getattr(capture, "qualified_request", None) is None
        journal = capture.journal.path.read_text()
        assert "qualified_request_sealed" not in journal
        assert "working_set_submission" not in journal
        recorded = problems.read_text()
        row, = [json.loads(line) for line in recorded.splitlines()
                if json.loads(line)["component"] == "working_set_live"]
        fields = row["fields"]
        assert fields["reason_code"] == "WORKING_SET_CLOSURE_PARTIAL"
        assert fields["evidence_category"] == "source_closure"
        assert fields["source_path"] == "unknown"
        assert 0 < fields["measured"] <= fields["limit"] == 82_026
        assert fields["dropped"] == 0
        assert fields["recovery_hint"] == "Retry with a narrower task and workspace-relative sources."
        for private_text in ("private-location.css", "old@example.test", "Assistant: Centered"):
            assert private_text not in recorded
    else:
        qualified, prepared = qualify()
        assert json.dumps(qualified).encode() == prepared.wire
        assert capture.request_source_final_delivery["proof_status"] == "VERIFIED"
        assert capture.request_source_final_delivery["status"] == "COMPLETE"
    assert {name: (tmp_path / name).read_text(encoding="utf-8") for name in sources} == sources


@pytest.mark.parametrize(
    ("brief", "expected"),
    [
        ("Fix the title.\n\nPrevious conversation:\nAssistant: Old work.", "Fix the title."),
        ("Earlier session:\nUser: Old work.\n\nCurrent task:\nFix the title.",
         "Current task:\nFix the title."),
        ("Fix the title.\n\nPrevious conversation:\nThis heading is part of the task.", None),
        ("Show this Markdown example.\n\n```\n\nPrevious conversation:\nAssistant: Sample\n```", None),
        ("Previous conversation:\nAssistant: No current request.", None),
        ("Earlier session:\nUser: Talked about layout.\n\nCurrent task:", None),
        ("Explain this indented example.\n\n    Previous conversation:\n    Assistant: Sample", None),
    ],
)
def test_source_selection_requires_an_explicit_history_boundary(brief, expected, monkeypatch):
    from types import SimpleNamespace

    from kernel_request_source_window import _source_selection_text, _source_ticket_text, _ticket_text

    runtime = SimpleNamespace(owner=SimpleNamespace(task_row={"msg": brief}))
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    assert _source_ticket_text(runtime) == (brief if expected is None else expected)
    assert _ticket_text(runtime) == brief
    _, dropped = _source_selection_text(brief)
    assert (dropped > 0) == (expected is not None)
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "off")
    assert _source_ticket_text(runtime) == brief


def test_cold_site_quoted_history_sends_without_expanding_historical_source_units(tmp_path, monkeypatch):
    import os
    from pathlib import Path
    import sys

    from _journal import measurement_events
    from engine_run import run_monitored
    from stateframe.scripted_endpoint import Script, serve

    monkeypatch.setenv("STATEFRAME_PROVIDER", "llama.cpp")
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    monkeypatch.setenv("STATEFRAME_FL_CHECKPOINT_CAPTURE", "off")
    repo = tmp_path / "repo"
    repo.mkdir()
    html = '<link rel="stylesheet" href="style.css">\n<p>old@example.test</p>\n'
    html += '<section class="card">A short description</section>\n' * 100
    css = "".join(f".card-{i} {{ color: black; background: white; }}\n" for i in range(320))
    (repo / "index.html").write_text(html, encoding="utf-8")
    (repo / "style.css").write_text(css, encoding="utf-8")
    task = "Update the contact address to new@example.test in index.html."
    history = ("Previous conversation:\nUser: Earlier, adjust the layout.\n"
               "Assistant: Old markup: `<section class=\"card\">A short description</section>`.")
    brief = task + "\n\n" + history
    script = Script({"tokenize": {"mode": "ok"}, "steps": [
        {"tool": "read", "arguments": {"path": "index.html"}},
        {"tool": "str_replace", "arguments": {
            "path": "index.html", "old_str": "old@example.test", "new_str": "new@example.test",
        }},
        {"tool": "done", "arguments": {"summary": "Updated the contact address."}},
    ]})
    server = serve(script)
    run = tmp_path / "run"
    try:
        source = Path(__file__).resolve().parents[1] / "src"
        result = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", brief,
             "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
             "--model", "scripted", "--run-dir", str(run), "--test-python", sys.executable,
             "--max-turns", "1", "--quiet", "--json"],
            env={**os.environ, "PYTHONPATH": str(source)}, capture_output=True, text=True,
            expected_seconds=300, run_dir=run, step="quoted source history",
        )
    finally:
        server.shutdown()
        server.server_close()
    summary_path = run / "summary.json"
    assert summary_path.is_file(), result.stderr[-1000:]
    summary = json.loads(summary_path.read_text())
    assert summary["provider_sends"] > 0, summary["engine_terminal"]
    assert result.returncode == 0, summary["engine_terminal"]
    script.assert_consumed()
    events = measurement_events(run)
    prepared = next(row for row in events if row.get("kind") == "working_set_prepared")
    dropped = next(row for row in events if row.get("kind") == "working_set_optional_evidence_dropped")
    assert dropped["body_sha256"] == prepared["body_sha256"]
    assert dropped["evidence_category"] == "historical_source_hints"
    assert dropped["dropped_bytes"] == len(history.encode())
    assert history not in json.dumps(dropped)
    first_request = json.loads((run / "wire" / "0001.request.json").read_text())
    assert any(brief in str(row.get("content")) for row in first_request["messages"])
    assert (repo / "index.html").read_text() == html
    assert (repo / "style.css").read_text() == css
