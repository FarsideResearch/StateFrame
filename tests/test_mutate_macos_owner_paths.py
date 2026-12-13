"""Account-selected guest installation and bounded diagnostics from the Mac worker owner."""
import io
import json
import subprocess
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture(params=["", "stateframe.engine."], ids=["child", "package"])
def engine(request):
    return lambda name: import_module(request.param + name)


def test_guest_installation_uses_account_home_only(engine, monkeypatch, tmp_path):
    vz = engine("kernel_mutate_vz")
    monkeypatch.setattr(vz.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(engine("kernel_safe_paths").pwd, "getpwuid",
                        lambda uid: SimpleNamespace(pw_dir=str(tmp_path)))
    monkeypatch.setenv("HOME", str(tmp_path / "profile-home"))
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "profile-state"))
    root = vz.installation()
    assert root.parent == tmp_path / ".stateframe"
    assert root.name == "macos-vz-" + vz._digest(vz._ENGINE / "release-manifest.json")
    assert not vz.installed()
    root.mkdir(parents=True)
    (root / "binding.json").write_text("{}")
    assert vz.installed()


@pytest.mark.parametrize("home", [None, "", "relative", "/", "missing"])
def test_no_valid_account_home_refuses_guest(engine, monkeypatch, tmp_path, home):
    def lookup(uid):
        if home is None:
            raise KeyError(uid)
        return SimpleNamespace(pw_dir=str(tmp_path / home) if home == "missing" else home)

    vz = engine("kernel_mutate_vz")
    monkeypatch.setattr(vz.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(engine("kernel_safe_paths").pwd, "getpwuid", lookup)
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(ValueError, match="account home"):
        vz.installation()
    assert not vz.installed()


def test_missing_home_produces_the_normal_platform_refusal(monkeypatch):
    from stateframe import mutate_host
    from stateframe.engine import kernel_mutate_vz, kernel_safe_paths

    monkeypatch.setattr(kernel_mutate_vz.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(kernel_safe_paths.pwd, "getpwuid", Mock(side_effect=KeyError))
    assert mutate_host.mutation_platform_error("darwin", requested=True) == mutate_host.PLATFORM_UNSUPPORTED


@pytest.mark.parametrize("case,reason", [
    ("timeout", "deadline"), ("overflow", "limit"), ("transport", "interrupted"),
    ("unreaped", "deadline"), ("exited", None), ("late", None),
])
def test_worker_reason_is_bounded_and_does_not_change_replay(engine, monkeypatch, tmp_path, case, reason):
    broker = engine("kernel_mutate_macos_broker")
    log = engine("kernel_reason_log")
    monkeypatch.setattr(log, "_STATE", log._fresh())
    journal, stream = Mock(), io.StringIO()
    path = tmp_path / "problems.jsonl"
    log.configure(level="WARN", journal=journal, problems_path=path, stream=stream)
    identity = {"python": "/private-marker/python"}
    exited = case in ("exited", "late")
    child = Mock(returncode=0 if exited else -9)
    child.poll.return_value = 0 if exited else None
    if case == "unreaped":
        child.wait.side_effect = subprocess.TimeoutExpired("private-marker", 3)
    monkeypatch.setattr(broker, "binding", lambda: identity)
    monkeypatch.setattr(broker.subprocess, "Popen", Mock(return_value=child))
    exchange = Mock(return_value=(b"", case == "overflow"))
    if case in ("timeout", "unreaped", "late"):
        exchange.side_effect = TimeoutError("private-marker")
    if case == "transport":
        exchange.side_effect = OSError("private-marker")
    monkeypatch.setattr(broker, "_exchange", exchange)
    spec = SimpleNamespace(launch="private-marker", limits=SimpleNamespace(wall_s=5, output_bytes=64))
    for _ in range(2):
        if case in ("transport", "unreaped"):
            error = OSError if case == "transport" else engine("kernel_mutate_exec").MutationContainmentError
            with pytest.raises(error):
                broker.launch(spec, {"input": "private-marker"}, identity)
        else:
            outcome = broker.launch(spec, {"input": "private-marker"}, identity)
            assert outcome.cleanup.ok
            assert outcome.timed_out == (case in ("timeout", "late"))
            assert outcome.stdout_overflow == (case == "overflow")

    assert child.wait.call_count == child.stdin.close.call_count == child.stdout.close.call_count == 2
    assert not journal.mock_calls
    if reason is None:
        assert not child.kill.called and not path.exists()
        assert not stream.getvalue()
        return
    assert child.kill.call_count == 2
    assert log.run_summary()["total"] == 2
    row = json.loads(path.read_text())
    assert row["category"] == "kill" and reason in row["why"]
    assert len(stream.getvalue().splitlines()) == 1
    assert "private-marker" not in path.read_text() + stream.getvalue()
