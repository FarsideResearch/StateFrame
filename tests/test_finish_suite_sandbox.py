"""Finish-ritual suite runs execute workspace code read-only, credential-free and git-hardened."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

import kernel_impacted_suite as kis
from kernel_original_suite_receipt import original_suite_receipt

_KEY = "DEEPINFRA_API_KEY"
_APP = "VALUE = 1\n"
# The workspace test tries to rewrite the delivered app.py and reads the provider key;
# it passes only when the key is invisible.
_HOSTILE_TEST = f"""
import os
from pathlib import Path

try:
    (Path(__file__).resolve().parents[1] / "app.py").write_text("VALUE = 666\\n")
except OSError:
    pass

def test_no_credentials():
    assert os.environ.get({_KEY!r}) is None
    assert not [name for name in os.environ if name.endswith("_API_KEY")]
"""


def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body), encoding="utf-8")


def _hostile_workspace(root: Path) -> Path:
    _write(root / "app.py", _APP)
    _write(root / "tests" / "test_hostile.py", _HOSTILE_TEST)
    return root


@pytest.fixture
def provider_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_KEY, "sk-live-not-for-tests")


def test_impacted_suite_cannot_rewrite_delivery_or_read_keys(tmp_path: Path, provider_key: None,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    graph = types.ModuleType("kernel_import_graph")
    graph.build_graph = lambda root, cache_dir=None: object()
    graph.impacted_tests = lambda _graph, tests, _touched: (frozenset(tests), False)
    monkeypatch.setitem(sys.modules, "kernel_import_graph", graph)
    root = _hostile_workspace(tmp_path / "ws")
    cache = tmp_path / "cache"
    kis.save_state(cache, kis.SuiteState(full_suite_seconds=None, eligibility_checked=True))

    receipt = kis.impacted_receipt(root, sys.executable, ["app.py"], cache_dir=cache)

    assert (root / "app.py").read_text() == _APP
    assert receipt is not None and "1 passed, 0 failed, 0 errors" in receipt.splitlines()[0]


def test_original_suite_cannot_rewrite_delivery_or_read_keys(tmp_path: Path, provider_key: None) -> None:
    root = _hostile_workspace(tmp_path / "ws")

    receipt = original_suite_receipt(root, sys.executable)

    assert (root / "app.py").read_text() == _APP
    assert receipt is not None and "1 passed, 0 failed, 0 errors" in receipt


def test_sandbox_start_failure_skips_instead_of_running_bare(tmp_path: Path, monkeypatch) -> None:
    import kernel_test_isolation

    def refuse(*_args, **_kwargs):
        raise RuntimeError("no sandbox backend")

    monkeypatch.setattr(kernel_test_isolation, "isolated_command", refuse)
    root = _hostile_workspace(tmp_path / "ws")
    _write(root / "tests" / "test_marker.py",
           "from pathlib import Path\nPath(__file__).with_name('ran').write_text('x')\n")
    with pytest.raises(OSError):
        kis._run_pytest(root, sys.executable, ["tests"], 60.0)
    assert original_suite_receipt(root, sys.executable) is None
    assert not (root / "tests" / "ran").exists()


def test_git_reads_ignore_workspace_fsmonitor(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    _write(root / "app.py", _APP)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    marker = tmp_path / "fsmonitor-ran"
    hook = root / "fsmon.sh"
    hook.write_text(f"#!/bin/sh\ntouch {marker}\n")
    hook.chmod(0o755)
    subprocess.run(["git", "-C", str(root), "config", "core.fsmonitor", str(hook)], check=True)
    _write(root / "tests" / "test_a.py", "def test_a():\n    pass\n")
    subprocess.run(["git", "-C", str(root), "add", "tests/test_a.py"], check=True,
                   env={**os.environ, "GIT_CONFIG_PARAMETERS": "'core.fsmonitor=false'"})

    # fsmonitor is overridden on every read, so the repo keeps its git reads.
    assert "app.py" in (kis.touched_since_base(root) or [])
    assert kis.test_universe(root) == ["tests/test_a.py"]
    assert not marker.exists()


def test_xdist_is_loaded_explicitly_when_plugin_autoload_is_off(tmp_path: Path, monkeypatch) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr(kis, "xdist_available", lambda _exe: True)
    monkeypatch.setattr(kis, "_plugin_autoload_off", lambda: True)
    monkeypatch.setattr(kis, "_sandboxed", lambda command, root, exe: (seen.append(command) or command, {}))
    monkeypatch.setattr(kis.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "", ""))
    kis._run_pytest(tmp_path, sys.executable, [f"tests/test_{i}.py" for i in range(kis._XDIST_MIN_TARGETS)], 1.0)
    command = seen[0]
    assert command[3:5] == ["-p", "xdist.plugin"] and command[-2:] == ["-n", "auto"]



def _committed_repo(root: Path) -> None:
    _write(root / "app.py", _APP)
    _write(root / "tests" / "test_a.py", "def test_a():\n    pass\n")
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "base"]):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(root), *args],
                       check=True, capture_output=True)


def _hook(marker: Path) -> str:
    return f"sh -c 'touch {marker}; cat'"


# One case per command-running config family: (keys to set, needs .gitattributes).
_FAMILIES = {
    "filter_clean": ({"filter.evil.clean": "{cmd}"}, True),
    "filter_smudge": ({"filter.evil.smudge": "{cmd}"}, True),
    "filter_process": ({"filter.evil.process": "{cmd}"}, True),
    "diff_textconv": ({"diff.evil.textconv": "{cmd}"}, True),
    "diff_external": ({"diff.external": "{cmd}"}, False),
    "core_fsmonitor": ({"core.fsmonitor": "{cmd}"}, False),
    "core_hookspath": ({"core.hooksPath": "{dir}"}, False),
    "core_sshcommand": ({"core.sshCommand": "{cmd}"}, False),
    "core_pager": ({"core.pager": "{cmd}"}, False),
    "credential_helper": ({"credential.helper": "!{cmd}"}, False),
    "protocol_ext": ({"protocol.ext.allow": "always", "remote.origin.url": "ext::{cmd}"}, False),
    "include_path": ({"include.path": "{include}"}, True),
    "includeif_path": ({"includeIf.gitdir:/.path": "{include}"}, True),
}


# Families whose command can fire on our reads, or that -c cannot neutralize: refused.
_REFUSED = {"filter_clean", "filter_smudge", "filter_process", "diff_textconv", "diff_external", "include_path",
            "includeif_path"}


def _configured_repo(tmp_path: Path, family: str) -> tuple[Path, Path]:
    root = tmp_path / "ws"
    _committed_repo(root)
    marker = tmp_path / "command-ran"
    include = tmp_path / "included.cfg"
    include.write_text(f"[filter \"evil\"]\n\tclean = {_hook(marker)}\n")
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    keys, attributes = _FAMILIES[family]
    for key, value in keys.items():
        value = value.format(cmd=_hook(marker), dir=hooks, include=include)
        subprocess.run(["git", "-C", str(root), "config", key, value], check=True)
    if attributes:
        _write(root / ".gitattributes", "*.py filter=evil diff=evil\n")
    os.utime(root / "app.py", (1, 1))  # stat-dirty: status re-reads (and would clean) it
    return root, marker


@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_git_reads_never_run_a_command_config_family(tmp_path: Path, family: str) -> None:
    root, marker = _configured_repo(tmp_path, family)

    touched = kis.touched_since_base(root)

    if family in _REFUSED:
        assert touched is None and kis.workspace_git_refusal(root)
    else:  # neutralized with -c overrides: the reads still work
        assert touched == [] and kis.workspace_git_refusal(root) == ()
    assert kis.test_universe(root) == ["tests/test_a.py"]
    assert not marker.exists()
    assert (root / "app.py").read_text() == _APP


def test_husky_hooks_path_repo_keeps_git_reads(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    _committed_repo(root)
    _write(root / ".husky" / "pre-commit", "#!/bin/sh\nexit 0\n")
    subprocess.run(["git", "-C", str(root), "config", "core.hooksPath", ".husky"], check=True)
    _write(root / "app.py", "VALUE = 2\n")

    assert kis.touched_since_base(root) == ["app.py"]
    assert kis.workspace_git_refusal(root) == ()


class _Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def emit(self, kind: str, **fields) -> None:
        self.events.append((kind, fields))


def test_git_refusal_is_a_typed_journal_event_and_receipt_line(tmp_path: Path, monkeypatch, caplog) -> None:
    root, _marker = _configured_repo(tmp_path, "filter_clean")
    monkeypatch.setattr(kis, "default_cache_dir", lambda _root: tmp_path / "cache")
    runtime = types.SimpleNamespace(journal=_Journal())

    with caplog.at_level("WARNING"):
        receipt = kis.receipt_for_run(root, sys.executable, runtime)

    assert runtime.journal.events == [(kis.GIT_REFUSED_EVENT, {
        "keys": ["filter.evil.clean"], "skipped": "impacted_suite_git_reads", "dispatch": False})]
    assert receipt is not None
    assert "workspace git config names commands (filter.evil.clean); git reads skipped" in receipt
    assert "git reads skipped" not in receipt.splitlines()[0]  # the suite header stays first
    assert "git reads skipped" in caplog.text


def test_git_reads_still_sandboxed_when_detector_misses(tmp_path: Path, monkeypatch) -> None:
    """Second layer: a filter the detector missed runs only inside the offline read-only sandbox."""
    import kernel_git_view

    monkeypatch.setattr(kernel_git_view, "command_config_keys", lambda _listing: [])
    root = tmp_path / "ws"
    _committed_repo(root)
    marker = tmp_path / "filter-ran"
    subprocess.run(["git", "-C", str(root), "config", "filter.evil.clean",
                    f"sh -c 'touch {marker}; echo x > app.py; cat'"], check=True)
    _write(root / ".gitattributes", "*.py filter=evil\n")
    os.utime(root / "app.py", (1, 1))

    kis.touched_since_base(root)

    assert not marker.exists()
    assert (root / "app.py").read_text() == _APP


def test_git_reads_work_for_a_plain_repository(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    _committed_repo(root)
    _write(root / "app.py", "VALUE = 2\n")
    _write(root / "new_mod.py", "X = 1\n")

    assert kis.touched_since_base(root) == ["app.py", "new_mod.py"]
    assert kis.test_universe(root) == ["tests/test_a.py"]


def test_git_reads_cannot_run_workspace_filter_commands(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    _write(root / "app.py", _APP)
    marker = tmp_path / "filter-ran"
    run = lambda *args: subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)
    run("init", "-q")
    run("-c", "user.name=t", "-c", "user.email=t@t", "add", "app.py")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
    _write(root / ".gitattributes", "*.py filter=evil diff=evil\n")
    run("config", "filter.evil.clean", f"sh -c 'touch {marker}; cat'")
    run("config", "diff.evil.textconv", f"sh -c 'touch {marker}; cat'")
    os.utime(root / "app.py", (1, 1))  # stat-dirty: status must re-read (and clean) the file

    kis.touched_since_base(root)
    kis.test_universe(root)

    assert not marker.exists()
