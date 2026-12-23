"""A credential file in the repository must not reach a request, whichever tool asks for it."""
from __future__ import annotations

import json

import pytest

from ._support import run_case

pytestmark = pytest.mark.host_sandbox

FILES = (".envrc", ".pgpass", ".htpasswd", "release.jks", "debug.keystore", "terraform.tfstate",
         "terraform.tfstate.backup", "prod.tfvars")


def _value(name: str) -> str:
    return "invented-" + name.strip(".").replace(".", "-") + "-value"


def test_planted_values_never_reach_a_request(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.sh").write_text("VALUE=bad\n")
    (repo / "check.sh").write_text('. ./app.sh\n[ "$VALUE" = good ]\n')
    (repo / ".envrc.example").write_text("export TOKEN=template-is-visible\n")
    for name in FILES:
        (repo / name).write_text(f"token {_value(name)}\n")
    steps = [{"tool": "read", "arguments": {"path": name}} for name in FILES[:3]]
    steps += [
        {"tool": "shell", "arguments": {"command": "cat .envrc.example; grep -rh invented- . ; true"}},
        {"tool": "read", "arguments": {"path": "app.sh"}},
        {"tool": "str_replace", "arguments": {"path": "app.sh", "old_str": "bad", "new_str": "good"}},
        {"tool": "run_tests", "arguments": {"target": ""}},
        {"tool": "done", "arguments": {"summary": "Fixed the value."}},
    ]
    script = tmp_path / "steps.json"
    script.write_text(json.dumps({"model": "scripted", "tokenize": {"mode": "ok"}, "steps": steps}))
    case = run_case(tmp_path, str(script), repo=repo, default_test_cmd=False,
                    task="Fix the value in app.sh.",
                    flags=("--target", "app.sh", "--test-cmd", "sh check.sh"))
    sent = [name for name in FILES if _value(name) in case.transcript]
    copied = [name for name in FILES if (case.run_dir / "workspace" / name).exists()]
    print("sent:", sent, "copied:", copied)
    assert not sent and not copied
    assert "template-is-visible" in case.transcript
    assert case.summary["succeeded"] is True, case.process.stdout + case.process.stderr
    # The same start line and summary rows as for .env.
    assert f"start files skipped: {len(FILES)} total" in case.process.stdout + case.process.stderr
    assert {row["path"]: row["reason"] for row in case.summary["start_files_skipped"]} == {
        name: "excluded by file name" for name in FILES}
