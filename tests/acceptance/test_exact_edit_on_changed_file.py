"""An exact text edit applies to a file that changed since the model read it.

The outside change is made by a shell command or by a formatter hook during the run. Every case
is one whole run through the public command, once with each shipped profile.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from ._support import Case, copy_repo, run_case

pytestmark = pytest.mark.host_sandbox
TASK = "Set VALUE to after in app.py."
PROFILES = {
    "r2hc3": (("--profile", "r2hc3"), [65536]),
    "hosted": (("--profile", "hosted", "--api-key-env", "DEEPINFRA_API_KEY"), [262144]),
}
READ = {"tool": "read", "arguments": {"path": "app.py"}}
DONE = {"tool": "done", "arguments": {"summary": "Changed the app value."}}
CHANGED = "app.py had changed since your last read"
REFUSED = "app.py changed since your last read"
FORMATTER = ("import sys,pathlib;p=pathlib.Path(sys.argv[1]);"
             "s=p.read_text();p.write_text(s if s.startswith('# formatted') else '# formatted\\n'+s)")


def _edit(old: str, new: str) -> dict[str, object]:
    return {"tool": "str_replace", "arguments": {"path": "app.py", "old_str": old, "new_str": new}}


def _shell(command: str) -> dict[str, object]:
    return {"tool": "shell", "arguments": {"command": command}}


def _run(tmp_path: Path, profile: str, steps: list[dict[str, object]], *flags: str) -> Case:
    profile_flags, slots = PROFILES[profile]
    path = tmp_path / "changed.script.json"
    path.write_text(json.dumps({"model": "scripted", "tokenize": {"mode": "ok"}, "slots": slots,
                                "steps": steps}))
    repo = copy_repo(tmp_path)
    (repo / "app.py").write_text(
        '"""Small product file used by the acceptance runs."""\n\n'
        'FIRST = 1\nSECOND = 2\nVALUE = "before"\nLIMIT = 10\n', encoding="utf-8")
    case = run_case(tmp_path, str(path), repo=repo, task=TASK, flags=(*profile_flags, *flags),
                    env_overrides={"DEEPINFRA_API_KEY": "sentinel-key-value-0123456789abcdef"})
    assert case.summary is not None, case.process.stdout + case.process.stderr
    return case


def _reply(case: Case, request: int) -> str:
    """The last tool reply the model had in this request."""
    replies = [message for message in case.requests[request]["messages"] if message["role"] == "tool"]
    return str(replies[-1]["content"])


def _product(case: Case) -> str:
    return (case.run_dir / "workspace/app.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("profile", PROFILES)
def test_edit_applies_after_a_shell_command_changed_the_file(tmp_path, profile):
    case = _run(tmp_path, profile, [
        READ,
        _shell("sed -i 's/LIMIT = 10/LIMIT = 20/' app.py && sed -i '1i # added outside' app.py"),
        _edit('VALUE = "before"', 'VALUE = "after"'), DONE])
    reply = _reply(case, 3)
    assert reply.startswith("str_replace applied."), reply
    assert CHANGED in reply
    # The place shows the outside change next to the edit, so the model learns of it.
    assert 'SECOND = 2\nVALUE = "after"\nLIMIT = 20' in reply
    product = _product(case)
    assert product.startswith("# added outside\n")
    assert 'VALUE = "after"\nLIMIT = 20\n' in product
    assert case.summary["succeeded"] is True


def _formatter(tmp_path: Path) -> tuple[str, str]:
    path = tmp_path / "hooks.json"
    path.write_text(json.dumps({"schema": "stateframe-hooks/1", "hooks": [
        {"name": "format", "event": "post_tool", "tools": ["str_replace"], "writes": "changed",
         "argv": [sys.executable, "-c", FORMATTER, "{paths}"]}]}))
    return "--hooks", str(path)


@pytest.mark.parametrize("profile", PROFILES)
def test_second_edit_applies_after_a_formatter_hook_changed_the_file(tmp_path, profile):
    case = _run(tmp_path, profile, [
        READ, _edit("LIMIT = 10", "LIMIT = 20"), _edit('VALUE = "before"', 'VALUE = "after"'), DONE],
        *_formatter(tmp_path))
    assert _product(case).startswith("# formatted\n"), "the hook did not change the file"
    reply = _reply(case, 3)
    assert reply.startswith("str_replace applied."), reply
    assert CHANGED in reply
    assert 'VALUE = "after"\nLIMIT = 20\n' in _product(case)


@pytest.mark.parametrize("profile", PROFILES)
def test_refused_edit_shows_the_text_the_next_call_needs(tmp_path, profile):
    case = _run(tmp_path, profile, [
        READ,
        _shell("""sed -i 's/VALUE = "before"/VALUE = "changed outside"/' app.py"""),
        _edit('VALUE = "before"', 'VALUE = "after"'),
        _edit('VALUE = "changed outside"', 'VALUE = "after"'), DONE])
    refused = _reply(case, 3)
    assert REFUSED in refused and "old_str not found" in refused, refused
    assert 'VALUE = "changed outside"' in refused
    assert _reply(case, 4).startswith("str_replace applied."), _reply(case, 4)
    assert 'VALUE = "after"\n' in _product(case)


@pytest.mark.parametrize("profile", PROFILES)
def test_ambiguous_edit_and_whole_file_replacement_stay_refused(tmp_path, profile):
    case = _run(tmp_path, profile, [
        READ,
        _shell("""printf 'VALUE = "before"\\n' >> app.py"""),
        _edit('VALUE = "before"', 'VALUE = "after"'),
        {"tool": "edit", "arguments": {"path": "app.py", "function_source": 'VALUE = "after"\n'}},
        _edit('LIMIT = 10\nVALUE = "before"\n', 'LIMIT = 10\n'),
        _edit('VALUE = "before"', 'VALUE = "after"'), DONE])
    ambiguous = _reply(case, 3)
    assert REFUSED in ambiguous and "old_str matches 2 places" in ambiguous, ambiguous
    assert re.search(r"old_str starts on these lines: 5, 7\.", ambiguous), ambiguous
    assert 'SECOND = 2\nVALUE = "before"' in ambiguous
    assert REFUSED in _reply(case, 4), _reply(case, 4)
    assert all(_reply(case, turn).startswith("str_replace applied.") for turn in (5, 6))
    assert _product(case).endswith('SECOND = 2\nVALUE = "after"\nLIMIT = 10\n')


@pytest.mark.parametrize("profile", PROFILES)
def test_whole_file_replacement_stays_refused_after_an_exact_edit_of_the_changed_file(
        tmp_path, profile):
    case = _run(tmp_path, profile, [
        READ, _shell("sed -i '1i # added outside' app.py"),
        _edit('VALUE = "before"', 'VALUE = "after"'),
        {"tool": "edit", "arguments": {"path": "app.py", "function_source": 'VALUE = "after"\n'}},
        DONE])
    assert _reply(case, 3).startswith("str_replace applied."), _reply(case, 3)
    assert REFUSED in _reply(case, 4), _reply(case, 4)
    assert _product(case).startswith("# added outside\n")


@pytest.mark.parametrize("profile", PROFILES)
def test_unchanged_file_and_protected_check_behave_as_before(tmp_path, profile):
    case = _run(tmp_path, profile, [
        READ, _edit('VALUE = "before"', 'VALUE = "after"'), _edit("LIMIT = 10", "LIMIT = 20"),
        {"tool": "read", "arguments": {"path": "tests/test_app.py"}},
        {"tool": "str_replace", "arguments": {"path": "tests/test_app.py", "old_str": "import app",
                                              "new_str": "import app  # changed"}},
        DONE], "--protect-tests", "all")
    assert "changed since your last read" not in case.transcript
    assert all(_reply(case, turn).startswith("str_replace applied.") for turn in (2, 3))
    assert "NOT_EDITABLE" in _reply(case, 5), _reply(case, 5)
