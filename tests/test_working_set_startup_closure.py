"""Cold first-send coverage with repositories generated entirely by the tests."""
import json
import os
from pathlib import Path
import sys

import pytest

from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from engine_run import run_monitored
from stateframe.scripted_endpoint import Script, serve


@pytest.fixture
def first_request(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_PROVIDER", "llama.cpp")
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    monkeypatch.setenv("STATEFRAME_FL_CHECKPOINT_CAPTURE", "off")
    repo = tmp_path / "repo"
    repo.mkdir()

    def run(task, target, old, new, *, whole_source=True):
        script = Script({"tokenize": {"mode": "ok"}, "steps": [
            {"tool": "read", "arguments": {"path": target}},
            {"tool": "str_replace", "arguments": {
                "path": target, "old_str": old, "new_str": new,
            }},
            {"tool": "done", "arguments": {"summary": "Applied the requested correction."}},
        ]})
        server = serve(script)
        run_dir = tmp_path / "run"
        source = Path(__file__).resolve().parents[1] / "src"
        env = {**os.environ, "PYTHONPATH": str(source),
               "STATEFRAME_HOME": isolated_stateframe_home()}
        if not whole_source:
            env["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
            env["STATEFRAME_PROMPT_BUDGET"] = "16512"
        try:
            result = run_monitored(
                [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", task,
                 "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
                 "--model", "scripted", "--run-dir", str(run_dir), "--test-python", sys.executable,
                 "--max-turns", "1", "--quiet", "--json"],
                env=env, capture_output=True, text=True,
                expected_seconds=300, run_dir=run_dir, step="startup closure",
            )
        finally:
            server.shutdown()
            server.server_close()
        summary_path = run_dir / "summary.json"
        assert summary_path.is_file(), result.stderr[-1000:]
        summary = json.loads(summary_path.read_text())
        assert summary["provider_sends"] > 0, summary["engine_terminal"]
        raw = (run_dir / "wire" / "0001.request.json").read_bytes()
        assert 0 < len(raw) <= 82_026
        wire = json.loads(raw)
        assert wire == script.requests[0]
        assert any(task in str(row.get("content")) for row in wire["messages"])
        prepared = next(row for row in measurement_events(run_dir)
                        if row.get("kind") == "working_set_prepared")
        assert prepared["proof_passed"] and prepared["total"] == len(raw)
        return wire

    return repo, run


@pytest.mark.parametrize("quotation", ["history", "html", "diff"])
def test_static_site_first_request_with_quoted_source(first_request, quotation):
    repo, send = first_request
    old = "old@example.test"
    new = "new@example.test"
    html = f'<link rel="stylesheet" href="style.css">\n<p>{old}</p>\n'
    repeated = '<section class="card">A short description</section>'
    html += (repeated + "\n") * 100
    css = "".join(f".card-{i} {{ color: black; background: white; }}\n" for i in range(320))
    (repo / "index.html").write_text(html, encoding="utf-8")
    (repo / "style.css").write_text(css, encoding="utf-8")
    task = f"Update the contact address to {new} in index.html."
    if quotation == "history":
        task += ("\n\nPrevious conversation:\nUser: Earlier, adjust the layout.\n"
                 f"Assistant: Old markup: `{repeated}`.")
    elif quotation == "html":
        task += f"\n\nThe old markup is `{repeated}`."
    else:
        task += f"\n\n```diff\n-<p>{old}</p>\n+<p>{new}</p>\n```"

    wire = send(task, "index.html", old, new)
    assert any(old in str(row.get("content")) and "Task:" not in str(row.get("content"))
               for row in wire["messages"])


@pytest.mark.parametrize("package", ["parcel", "email"])
@pytest.mark.parametrize("layout", ["small", "required-floor", "sparse-floor"])
def test_python_package_first_request(first_request, package, layout):
    repo, send = first_request
    (repo / package).mkdir()
    (repo / package / "__init__.py").write_text("from .calculator import calculate_total\n")
    target = f"{package}/calculator.py"
    (repo / target).write_text("def calculate_total():\n    return 1\n")
    supporting = {}
    for i in range(18):
        path = f"{package}/item_{i:02d}.py"
        if layout != "small":
            gap = "SPACER = None\n" if layout == "sparse-floor" else ""
            supporting[path] = "".join(
                f"VALUE_{j:03d} = calculate_total() + ({j} + {i})"
                + f"  # {'sample value ' * 12}\n" + gap
                for j in range(100)
            )
            supporting[path] = "from .calculator import calculate_total\n" + supporting[path]
        else:
            supporting[path] = f"VALUE = {i}\n"
        (repo / path).write_text(supporting[path], encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_calculator.py").write_text(
        f"from {package} import calculate_total\n\ndef test_total():\n"
        "    assert calculate_total() == 2\n",
        encoding="utf-8",
    )
    task = f"Correct calculate_total in {target} so it returns 2."
    if layout != "small":
        task += " Consult " + ", ".join(supporting) + "."
        # The closure scan can select ten supporting modules in addition to
        # the target and initializer. Their required references alone overflow.
        required = list(supporting.values())[:10]
        assert sum(len(text.encode()) for text in required) > 82_026

    wire = send(task, target, "return 1", "return 2", whole_source=layout == "small")
    assert any("def calculate_total():" in str(row.get("content")) for row in wire["messages"])
