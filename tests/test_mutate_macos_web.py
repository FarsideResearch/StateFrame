"""Portable regression coverage for the public-web boundary around offline guests."""
from dataclasses import replace
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import ANY, Mock
from pathlib import Path

import pytest

import kernel_mutate_exec as execution
import kernel_mutate_macos_broker as broker
from kernel_mutate_broker import parse_broker
from kernel_mutate_policy import MutationPolicy
from kernel_mutate_records import Journal
from kernel_mutate_runtime import MutationBudgetError, MutationRuntime
from kernel_mutate_wire import request_key
import kernel_web_fetch as web
import sf_mutate_fetch as worker
import sf_mutate_sdk as sdk


def _spec(**changes):
    doc = dict(role="broker", launch="d" * 32, call="job", request={"url": "https://example.com/"})
    doc.update(changes)
    return execution.LaunchSpec("broker", "job", "d" * 32, None, {}, {}, json.dumps(doc).encode(),
                                execution.MutationLimits(output_bytes=128))


def _executor(clean=True):
    runner = execution.MutationExecutor.__new__(execution.MutationExecutor)
    runner.network_envelope = "full"
    runner._closed = runner._vz_failed = False
    runner._seen = set()
    runner._vz = SimpleNamespace(slot=lambda: pytest.fail("broker used guest slot"))
    runner._broker_binding = {"python": "qualified"}
    runner._owner = Path(__file__)
    runner._broker = Mock()
    runner._broker.launch.return_value.cleanup.ok = clean
    runner._record = Mock()
    return runner


def test_only_request_reaches_qualified_broker_once():
    runner = _executor()
    spec = _spec()
    assert runner.run(spec).cleanup.ok
    runner._broker.launch.assert_called_once_with(spec, {"url": "https://example.com/"}, runner._broker_binding,
                                                  lease=ANY)
    assert [call.args[1] for call in runner._record.call_args_list] == ["PREPARED", "REAPED"]
    with pytest.raises(ValueError, match="unique"):
        runner.run(spec)


def test_recorded_inputs_never_authorize_broker_or_extra_mounts(tmp_path):
    runner = _executor()
    for spec in (_spec(role="smoke"), _spec(call="different"), _spec(request=[]), _spec(grants={}),
                 replace(_spec(), unit_dir=tmp_path), replace(_spec(), inputs={"in0": tmp_path}),
                 replace(_spec(), responses={"a" * 64: tmp_path})):
        with pytest.raises(ValueError):
            runner.run(spec)
    runner.network_envelope = "none"
    runner._brokered_inputs = True
    with pytest.raises(execution.MutationPlatformError):
        runner.run(_spec())
    runner._broker.launch.assert_not_called()


def test_failed_broker_cleanup_stops_all_future_calls():
    runner = _executor(clean=False)
    for _ in range(2):
        with pytest.raises(execution.MutationContainmentError):
            runner.run(_spec())
    assert runner._broker.launch.call_count == 1
    assert [call.args[1] for call in runner._record.call_args_list] == ["PREPARED", "CLEANUP_FAILED"]


def test_failed_web_qualification_removes_empty_runtime(monkeypatch, tmp_path):
    import kernel_mutate_vz as vz

    root = tmp_path / "runtime"
    root.mkdir()
    monkeypatch.setattr(execution, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(vz, "binding", lambda: {})
    monkeypatch.setattr(broker, "qualify", Mock(side_effect=execution.MutationPlatformError("failed")))
    with pytest.raises(execution.MutationPlatformError):
        execution.MutationExecutor(root, network_envelope="full")
    assert not root.exists()


@pytest.mark.parametrize("failure", ["timeout", "overflow", "unreaped"])
def test_worker_isolated_and_reaped_on_failure(monkeypatch, failure):
    identity = {"python": "/qualified"}
    monkeypatch.setattr(broker, "binding", lambda: identity)
    popen = Mock()
    child = popen.return_value
    child.poll.return_value = None
    child.returncode = -9
    if failure == "unreaped":
        child.wait.side_effect = subprocess.TimeoutExpired("worker", 3)
    monkeypatch.setattr(broker.subprocess, "Popen", popen)
    exchange = Mock(return_value=(b"", True)) if failure == "overflow" else Mock(side_effect=TimeoutError)
    monkeypatch.setattr(broker, "_exchange", exchange)
    if failure == "unreaped":
        with pytest.raises(execution.MutationContainmentError):
            broker.launch(_spec(), {}, identity)
    else:
        result = broker.launch(_spec(), {}, identity)
        assert result.cleanup.ok and not result.stdout
        assert result.timed_out == (failure == "timeout")
        assert result.stdout_overflow == (failure == "overflow")
    args, kwargs = popen.call_args
    assert args[0][:4] == ["/qualified", "-I", "-S", "-B"]
    assert args[0][-1] == str(os.getpid())
    assert kwargs["env"] == {"SSL_CERT_FILE": broker._CA, "SSL_CERT_DIR": ""}
    assert kwargs["cwd"] == "/" and kwargs["close_fds"] and not kwargs["pass_fds"]
    assert kwargs["stderr"] == subprocess.DEVNULL
    child.kill.assert_called_once()
    child.wait.assert_called_once_with(timeout=3)
    child.stdin.close.assert_called_once()
    child.stdout.close.assert_called_once()


def test_owner_loss_stops_worker(monkeypatch):
    def stop(code):
        raise SystemExit(code)

    monkeypatch.setattr(broker, "os", SimpleNamespace(getppid=lambda: 1, _exit=stop))
    with pytest.raises(SystemExit) as stopped:
        broker._watch_owner(123)
    assert stopped.value.code == 75


def test_changed_binding_stops_before_launch(monkeypatch):
    monkeypatch.setattr(broker, "binding", lambda: {"ca": "changed"})
    monkeypatch.setattr(broker.subprocess, "Popen", lambda *a, **kw: pytest.fail("unqualified launch"))
    with pytest.raises(execution.MutationContainmentError):
        broker.launch(_spec(), {}, {"ca": "old"})


def test_qualification_requires_exact_denials(monkeypatch):
    monkeypatch.setattr(broker, "binding", lambda: {})
    launch = Mock()
    launch.return_value = SimpleNamespace(cleanup=SimpleNamespace(ok=True), exit_code=0, timed_out=False,
                                         stdout_overflow=False, stdout=worker._error("invalid_request"))
    monkeypatch.setattr(broker, "launch", launch)
    with pytest.raises(execution.MutationPlatformError):
        broker.qualify()


@pytest.mark.parametrize("body,declared", [(b"data", 4), (b"DATA", 4), (b"data", 5)])
def test_response_snapshot_matches_evidence(tmp_path, body, declared):
    digest = hashlib.sha256(b"data").hexdigest()
    path = tmp_path / "evidence"
    path.write_bytes(body)
    spec = replace(_spec(responses=[{"body": "/resp/" + digest, "bytes": declared}]),
                   role="payload", responses={digest: path})
    runner = _executor()
    runner._stage = tmp_path
    if body == b"data" and declared == 4:
        stage, _ = runner._stage_spec(spec)
        assert (stage / "resp" / digest).read_bytes() == body
    else:
        with pytest.raises(ValueError, match="recorded evidence"):
            runner._stage_spec(spec)


@pytest.mark.parametrize("bad", [{"url": "https://example.com/"}, {"input": "https://example.com/"},
                                 {"input": {"input_id": "in0"}, "inputs": ["https://example.com/"]}])
def test_html_usage_describes_url_input_not_file_mounts(tmp_path, bad):
    from kernel_mutate_wire import validate_schema

    runtime = MutationRuntime(level="prebuilt", journal=Journal(tmp_path), repo=tmp_path,
                              policy=MutationPolicy(level="prebuilt", network="public-web"))
    reply = runtime.dispatch(dict(op="use", id="html_extract", args=json.dumps(bad)), "attempt")
    assert reply.startswith("REFUSED ") and "mounted" not in reply
    usage = reply.split("\nusage: ")[1]
    assert usage in runtime.dispatch({"op": "catalog"}, "list")
    raw, _ = json.JSONDecoder().raw_decode(usage.split("args=")[1])
    args = json.loads(raw)
    assert args == {"input": {"url": "https://example.com/"}}
    validate_schema(args["input"], runtime._prebuilt("html_extract")[0]["input_schema"])
    assert runtime.executor is None


def test_exhausted_budget_cannot_leave_ambiguous_external_intent(tmp_path):
    runtime = MutationRuntime.__new__(MutationRuntime)
    runtime.journal = Journal(tmp_path)
    runtime.journal.append("BUDGET_RESERVE", name="broker_fetches", id="earlier", amount=10)
    with pytest.raises(MutationBudgetError, match="broker_fetches"):
        runtime._broker_fetch({"url": "https://example.com/", "accept": ""}, "job")
    assert [row["kind"] for row in runtime.journal.events()] == ["BUDGET_RESERVE", "BUDGET_EXHAUSTED"]


def test_oversize_encoded_metadata_drops_body():
    meta, body = parse_broker(worker._frame({"headers": {"x": '"' * 5000}}, b"private"), max_bytes=10)
    assert meta["error"] == "headers_too_large" and not body


def test_international_domain_uses_recorded_response(tmp_path):
    url = "https://bücher.example/"
    body = tmp_path / "data"
    body.write_bytes(b"ok")
    row = dict(key=request_key(url, "text/html"), body=str(body), status=200, headers={}, final_url=url)
    context = sdk.MutationContext(dict(call="job", grants={"network": True}, responses=[row]))
    assert context.fetch(url, accept="text/html").body == b"ok"
    assert not context.pending_fetches


def test_zero_port_and_mixed_dns_rejected():
    with pytest.raises(web.WebRefusal, match="port"):
        web._parse_url("https://example.com:0/", web.WebPolicy(()))
    answers = [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (ip, 443)) for ip in ("8.8.8.8", "127.0.0.1")]
    with pytest.raises(web.WebRefusal, match="non-public"):
        web._addresses("example.com", 443, lambda *a, **kw: answers, web.WebPolicy(()), time.monotonic() + 2)


def test_peer_mismatch_closes_socket(monkeypatch):
    sock = Mock()
    sock.getpeername.return_value = ("127.0.0.1", 443)
    monkeypatch.setattr(web.socket, "socket", lambda *args: sock)
    conn = web._PinnedHTTP("example.com", 443, [(socket.AF_INET, "8.8.8.8")], time.monotonic() + 2)
    with pytest.raises(web.WebRefusal, match="peer"):
        conn._connect_socket()
    sock.close.assert_called_once()


def test_ipv6_host_header_keeps_brackets(monkeypatch):
    address = "2606:4700:4700::1111"
    connection = Mock()
    connection.request.side_effect = OSError("stop after headers")
    monkeypatch.setattr(web, "_PinnedHTTP", lambda *a: connection)
    answer = (socket.AF_INET6, socket.SOCK_STREAM, 0, "", (address, 80, 0, 0))
    web.fetch_raw(f"http://[{address}]/", web.WebPolicy(()), max_bytes=10, resolver=lambda *a, **k: [answer])
    assert connection.request.call_args.kwargs["headers"]["Host"] == f"[{address}]"


def test_qualification_launch_ids_do_not_change_worker_inputs(monkeypatch):
    identity = {"python": sys.executable}
    observations = []

    def launch(spec, request, expected):
        assert expected == identity
        observations.append((spec.launch, request.copy()))
        reason = "domain_not_allowed" if request["domains"] else "non_public_address"
        return SimpleNamespace(cleanup=SimpleNamespace(ok=True), timed_out=False,
                               stdout_overflow=False, exit_code=0, stdout=worker._error(reason))

    monkeypatch.setattr(broker, "binding", lambda: identity)
    monkeypatch.setattr(broker, "launch", launch)
    for label in (b"a", b"b"):
        monkeypatch.setattr(broker, "os", SimpleNamespace(urandom=lambda n, label=label: label * n))
        assert broker.qualify() == identity
    assert len(observations) == 4
    for first, second in zip(observations[:2], observations[2:], strict=True):
        assert first[0] != second[0]
        assert first[1] == second[1]
