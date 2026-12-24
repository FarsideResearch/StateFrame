"""A formatter hook with nothing to change does not end the run after a good edit."""
from __future__ import annotations

import json
import sys

import pytest

from ._support import copy_repo, run_case

pytestmark = pytest.mark.host_sandbox
PROFILES = {
    "r2hc3": (("--profile", "r2hc3"), [65536]),
    "hosted": (("--profile", "hosted", "--api-key-env", "DEEPINFRA_API_KEY"), [262144]),
}
FORMATTERS = {
    "already-formatted": "import pathlib,sys;p=pathlib.Path(sys.argv[1]);p.write_text(p.read_text())",
    # StateFrame takes the extra file back, so this hook has no accepted change either.
    "only-an-extra-file": "import pathlib;pathlib.Path('extra.txt').write_text('extra')",
    "changes-the-file": "import pathlib,sys;p=pathlib.Path(sys.argv[1]);p.write_text('# formatted\\n'+p.read_text())",
}


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("formatter", FORMATTERS)
def test_run_goes_on_after_the_formatter_hook(tmp_path, formatter, profile):
    flags, slots = PROFILES[profile]
    hooks = tmp_path / "hooks.json"
    hooks.write_text(json.dumps({"schema": "stateframe-hooks/1", "hooks": [
        {"name": "format", "event": "post_tool", "tools": ["str_replace"], "writes": "changed",
         "argv": [sys.executable, "-c", FORMATTERS[formatter], "{paths}"]}]}))
    script = tmp_path / "formatter.script.json"
    script.write_text(json.dumps({"model": "scripted", "tokenize": {"mode": "ok"}, "slots": slots, "steps": [
        {"tool": "read", "arguments": {"path": "app.py"}},
        {"tool": "str_replace", "arguments": {"path": "app.py", "old_str": 'VALUE = "before"',
                                              "new_str": 'VALUE = "after"'}},
        {"tool": "done", "arguments": {"summary": "Changed the app value."}}]}))
    case = run_case(tmp_path, str(script), repo=copy_repo(tmp_path), task="Set VALUE to after in app.py.",
                    flags=(*flags, "--hooks", str(hooks)),
                    env_overrides={"DEEPINFRA_API_KEY": "sentinel-key-value-0123456789abcdef"})
    output = case.process.stdout + case.process.stderr
    assert case.summary is not None, output
    records = [json.loads(line) for line in
               (case.run_dir / "hooks/records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(row["hook"], row["executed"], row["exit_code"]) for row in records] == [("format", True, 0)]
    assert case.summary["engine_result"] == "SUBMITTED", output
    assert len(case.requests) == 3
    assert case.summary["succeeded"] is True
    product = (case.run_dir / "workspace/app.py").read_text(encoding="utf-8")
    assert product.count('VALUE = "after"') == 1
    assert product.startswith("# formatted\n") is (formatter == "changes-the-file")
    assert not (case.run_dir / "workspace/extra.txt").exists()
