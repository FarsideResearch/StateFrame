"""Product CLI, routed startup, resume refusal, and summary contracts."""
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

import pytest

from stateframe import _child, cli, replay_tape, routes, runner
from stateframe.endpoint import Endpoint, EndpointError
from stateframe.engine.kernel_provider_dialect import ProviderCapabilityError
from stateframe.scripted_endpoint import Script, make_handler
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled


def test_config_init_writes_inactive_file_and_refuses_overwrite(tmp_path, capsys):
    path = tmp_path / "nested" / "routes.toml"
    assert cli.main(["config", "init", "--path", str(path)]) == 0
    assert path.read_text() == routes.example()
    assert not routes.resolve({"endpoint": "http://127.0.0.1:8080/v1", "model": "base"},
                              file=path, environ={}).active
    assert cli.main(["config", "init", "--path", str(path)]) == 2
    assert "exists" in capsys.readouterr().err


def test_cli_accepts_route_flags_on_run_chat_resume(tmp_path):
    parser = cli.build_parser()
    for command in ("run", "chat"):
        args = [command, "--repo", str(tmp_path), "--profile", "r2hc3", "--endpoint", "http://127.0.0.1:8080/v1",
                "--model", "base", "--route", "read.model=small", "--routes", str(tmp_path / "r.toml")]
        if command == "run":
            args += ["--task", "fix"]
        parsed = parser.parse_args(args)
        assert parsed.route == ["read.model=small"]
        assert parsed.routes == tmp_path / "r.toml"
    parsed = parser.parse_args(["resume", str(tmp_path), "--route", "edit.model=renamed"])
    assert parsed.route == ["edit.model=renamed"]


def test_argument_error_redacts_sensitive_bare_flag_values(capsys):
    parser = cli._SafeArgumentParser(prog="stateframe")
    message = ("unrecognized arguments: --headers Authorization: Bearer header-secret "
               "--endpoint-key-environment-variable ROUTE_KEY_ENV_SECRET")

    with pytest.raises(SystemExit):
        parser.error(message)

    error = capsys.readouterr().err
    assert "header-secret" not in error
    assert "ROUTE_KEY_ENV_SECRET" not in error
    assert "--headers ***" in error
    assert "--endpoint-key-environment-variable ***" in error


@pytest.mark.parametrize("arguments", [("--json", "--unknown-option"), ("--unknown-option", "--json")])
def test_run_json_lists_only_unrecognized_arguments(arguments, capsys):
    assert cli.main(["run", "--repo", ".", "--task", "test CLI parsing", *arguments]) == 2

    output = capsys.readouterr()
    message = "stateframe: error: unrecognized arguments: --unknown-option"
    assert output.err.splitlines()[-1] == message
    assert json.loads(output.out)["error"] == message


def test_malformed_route_error_redacts_api_key_environment_value():
    secret = "ROUTE_KEY_ENV_SECRET"

    with pytest.raises(routes.RouteError) as raised:
        routes._cli_blocks([f"api_key_env={secret}"])

    assert secret not in str(raised.value)
    assert "api_key_env=***" in str(raised.value)


def test_route_shell_names_are_recognized_but_unit_spec_names_are_ignored():
    names = {"STATEFRAME_ROUTES": "routes.toml", "STATEFRAME_ROUTE_READ_MODEL": "small",
             "STATEFRAME_ROUTE_UNIT_PATCH_SLOT": "2", "STATEFRAME_ROUTE_SCOPE": "unit",
             "STATEFRAME_ROUTE_UNIT_CLASS": "patch", "STATEFRAME_ROUTE_SLOT": "3"}
    assert runner.ignored_shell_settings(names) == ["STATEFRAME_ROUTE_SCOPE", "STATEFRAME_ROUTE_SLOT",
                                                    "STATEFRAME_ROUTE_UNIT_CLASS"]


@pytest.fixture
def servers(request):
    route_model, listing_status = getattr(request, "param", ("small", None))

    def routed_handler(handler):
        class Handler(handler):
            def do_GET(self):  # noqa: N802
                if self.path == "/v1/models":
                    self._send(listing_status, {"data": []})
                else:
                    super().do_GET()

        return Handler

    active = []
    for index, model in enumerate(("base", route_model)):
        handler = make_handler(Script({
            "model": model, "slots": [65536, 65536],
        }))
        if index == 1 and listing_status is not None:
            handler = routed_handler(handler)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        active.append((server, thread))
    try:
        yield [f"http://127.0.0.1:{server.server_port}/v1" for server, _ in active]
    finally:
        for server, thread in active:
            server.shutdown()
            thread.join(timeout=scaled(2))
            assert not thread.is_alive(), "scripted route server did not stop"
            server.server_close()


def _preflight_server(model, *, required_key=None):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def _send(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            authorization = self.headers.get("Authorization")
            requests.append((self.path, authorization))
            request_path = self.path.split("?", 1)[0]
            if required_key and authorization != f"Bearer {required_key}":
                self._send(401, {"error": {"message": "unauthorized"}})
            elif "?" in self.path and request_path.endswith("/provider_epoch"):
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif request_path.endswith("/models"):
                self._send(200, {"data": [{"id": model}]})
            elif request_path == "/props":
                self._send(200, {"default_generation_settings": {"n_ctx": 65536},
                                 "model_path": "preflight-test"})
            elif request_path == "/slots":
                self._send(200, [{"id": 0, "n_ctx": 65536, "is_processing": False}])
            else:
                self._send(404, {"error": {"message": "not found"}})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_port}/v1", requests


def _enable_real_preflight_epochs(monkeypatch):
    import stateframe
    from stateframe import send1_probe_cache

    monkeypatch.setenv("STATEFRAME_SEND1_WAVE4", "on")
    monkeypatch.setattr(stateframe, "_startup_optimization_enabled", lambda: True)
    monkeypatch.setattr(send1_probe_cache, "reads_available", lambda: True)
    monkeypatch.setattr(send1_probe_cache, "host_fingerprint", lambda: "test-host")
    monkeypatch.setattr(runner, "_provider_probe",
                        lambda _options, probe, *args, **kwargs: probe(*args, **kwargs))


def test_route_preflight_only_authenticates_tokenizer_at_generation_origin(monkeypatch):
    key = "route-preflight-secret"
    generation = _preflight_server("base", required_key=key)
    tokenizer = _preflight_server("base")
    generation_server, generation_thread, generation_url, generation_requests = generation
    tokenizer_server, tokenizer_thread, tokenizer_url, tokenizer_requests = tokenizer
    try:
        _enable_real_preflight_epochs(monkeypatch)
        monkeypatch.setenv("ROUTE_PREFLIGHT_KEY", key)
        options = runner.RunOptions(
            repo=None, task="task", endpoint=Endpoint(
                generation_url, "base", api_key_env="ROUTE_PREFLIGHT_KEY"),
            route_cli=[f"read.tokenizer={tokenizer_url}"],
        )
        options._send1_wave4 = True

        runner._probe_routes(options, lambda *_args: None)

        generation_paths = {path.split("?", 1)[0] for path, _ in generation_requests}
        tokenizer_paths = {path.split("?", 1)[0] for path, _ in tokenizer_requests}
        assert {"/v1/provider_epoch", "/v1/models", "/props", "/slots"} <= generation_paths
        assert {"/v1/provider_epoch", "/v1/models"} <= tokenizer_paths
        assert all(auth == f"Bearer {key}" for _, auth in generation_requests)
        assert all(auth is None for _, auth in tokenizer_requests)
    finally:
        for server, thread in ((tokenizer_server, tokenizer_thread),
                               (generation_server, generation_thread)):
            server.shutdown()
            thread.join(timeout=scaled(2))
            server.server_close()


def test_route_preflight_keeps_credentials_for_same_origin_tokenizer(monkeypatch):
    key = "route-preflight-secret"
    server, thread, endpoint_url, requests = _preflight_server("base", required_key=key)
    try:
        _enable_real_preflight_epochs(monkeypatch)
        monkeypatch.setenv("ROUTE_PREFLIGHT_KEY", key)
        options = runner.RunOptions(
            repo=None, task="task", endpoint=Endpoint(
                endpoint_url, "base", api_key_env="ROUTE_PREFLIGHT_KEY"),
            route_cli=[f"read.tokenizer={endpoint_url}/tokenizer"],
        )
        options._send1_wave4 = True

        runner._probe_routes(options, lambda *_args: None)

        tokenizer_requests = [(path, auth) for path, auth in requests
                              if path.startswith("/v1/tokenizer/")]
        assert {"/v1/tokenizer/provider_epoch", "/v1/tokenizer/models"} <= {
            path.split("?", 1)[0] for path, _ in tokenizer_requests}
        assert all(auth == f"Bearer {key}" for _, auth in tokenizer_requests)
        assert all(auth == f"Bearer {key}" for _, auth in requests)
    finally:
        server.shutdown()
        thread.join(timeout=scaled(2))
        server.server_close()


def test_route_preflight_401_error_names_repair_without_exposing_key(monkeypatch):
    key = "route-preflight-secret"
    tokenizer_key = "tokenizer-private-key"
    generation = _preflight_server("base", required_key=key)
    tokenizer = _preflight_server("base", required_key=tokenizer_key)
    generation_server, generation_thread, generation_url, _generation_requests = generation
    tokenizer_server, tokenizer_thread, tokenizer_url, tokenizer_requests = tokenizer
    try:
        _enable_real_preflight_epochs(monkeypatch)
        monkeypatch.setenv("ROUTE_PREFLIGHT_KEY", key)
        options = runner.RunOptions(
            repo=None, task="task", endpoint=Endpoint(
                generation_url, "base", api_key_env="ROUTE_PREFLIGHT_KEY"),
            route_cli=[f"read.tokenizer={tokenizer_url}"],
        )
        options._send1_wave4 = True

        with pytest.raises(runner.RunError) as raised:
            runner._probe_routes(options, lambda *_args: None)

        message = str(raised.value)
        assert "route read.tokenizer cannot be used" in message
        assert "HTTP 401" in message and "check --api-key-env" in message
        assert "change read.tokenizer" in message
        assert key not in message and tokenizer_key not in message
        assert all(auth is None for _, auth in tokenizer_requests)
    finally:
        for server, thread in ((tokenizer_server, tokenizer_thread),
                               (generation_server, generation_thread)):
            server.shutdown()
            thread.join(timeout=scaled(2))
            server.server_close()


@pytest.mark.parametrize(("servers", "route_model"), [
    pytest.param((model, listing_status), model, id=case)
    for model, listing_status, case in (
        ("small", None, "small"),
        ("sk-qwen3-coder-30b", None, "sk-qwen3-coder-30b"),
        ("sk-qwen3-coder-30b", 404, "alias-models-404"),
        ("sk-qwen3-coder-30b", 200, "alias-models-empty"),
        ("sk-qwen3-coder-30b-a3b-instruct", 404, "instruct-alias-models-404"),
        ("sk-qwen3-coder-30b-a3b-instruct", 200, "instruct-alias-models-empty"),
    )
], indirect=("servers",))
def test_routed_start_lines_and_public_spec(servers, route_model, tmp_path, monkeypatch):
    import kernel_frame_routes

    monkeypatch.delenv("LLAMA_CPP_TOKENIZE_URL", raising=False)
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    default, routed = servers
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def answer():\n    return 1\n")
    (repo / "test_calc.py").write_text("from calc import answer\ndef test_answer(): assert answer() == 1\n")
    options = runner.RunOptions(repo=repo, task="Fix answer", endpoint=Endpoint(default, "base"),
                                run_dir=tmp_path / "run", route_cli=[f"read.endpoint={routed}",
                                                                   f"read.model={route_model}"])
    lines = []
    runner._probe_routes(options, lines.append)
    assert options._routes is not None
    assert any(line.startswith(f"route read: {route_model} at 127.0.0.1:") for line in lines)
    assert any(line.startswith("route edit: default (base at 127.0.0.1:") for line in lines)
    run_dir, _, spec = runner.prepare(options)
    try:
        kernel_frame_routes.install(spec["routes"], baseline=runner._route_defaults(options))
        assert kernel_frame_routes.resolve("read").model == route_model
    finally:
        kernel_frame_routes.install(None)
    assert spec["routes"]["digest"] == options._routes.digest
    assert spec["routes"]["roles"]["read"]["model"] == route_model
    assert json.loads((run_dir / "spec.json").read_text())["routes"] == spec["routes"]


@pytest.mark.parametrize(("model", "use_as_api_key"), (
    pytest.param("sk-qwen3-coder-30b-s3cr3t-PLACEHOLDER", False, id="alias-with-secret-suffix"),
    pytest.param("sk-qwen3-coder-30b", True, id="alias-equals-configured-key"),
    pytest.param("sk-qwen3-coder-30b-a3b-instruct-s3cr3t-PLACEHOLDER", False,
                 id="instruct-alias-with-secret-suffix"),
    pytest.param("sk-qwen3-coder-30b-a3b-instruct", True, id="instruct-alias-equals-configured-key"),
))
def test_missing_model_listing_keeps_route_model_credentials_redacted(monkeypatch, model, use_as_api_key):
    endpoint_url = "http://127.0.0.1:8080/v1"
    route_cli = [f"read.model={model}"]
    environ = {}
    if use_as_api_key:
        key_name = "ROUTE_PREFLIGHT_KEY"
        monkeypatch.setenv(key_name, model)
        environ[key_name] = model
        route_cli.append(f"read.api_key_env={key_name}")
    monkeypatch.setattr(runner, "_provider_model", lambda *_: {"models_listed": False, "model_found": None})
    table = routes.resolve({"endpoint": endpoint_url, "model": "base"}, cli=route_cli, environ=environ)
    options = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(endpoint_url, "base"))

    endpoint = runner._routed_endpoint(table.roles["read"])
    assert runner._check_routed_model(options, endpoint, "read", table.sources["read"], None)
    spec = runner._redacted_route_spec(table, verified_models=options._verified_route_models)

    assert spec["roles"]["read"]["model"] == "***"
    assert model not in json.dumps(spec)


def test_default_endpoint_pin_is_removed_before_routed_capability_checks(servers, monkeypatch):
    from stateframe.engine.kernel_provider_dialect import ProviderCapabilities

    default, small = servers
    options = runner.RunOptions(
        repo=None, task="task", endpoint=Endpoint(default, "base"),
        route_cli=[f"read.endpoint={small}", "read.model=small"],
    )
    options._cache_slot = 0
    monkeypatch.setattr(
        runner,
        "_provider_capabilities_for",
        lambda endpoint, *_args: (
            ProviderCapabilities("llama.cpp", True, frozenset({0}))
            if endpoint.startswith(default)
            else ProviderCapabilities("openai-strict", reason="openai-strict because /props was 404")
        ),
    )
    monkeypatch.setattr(
        Endpoint, "get_slots",
        lambda self: [{"id": 0, "n_ctx": 65536}] if self.base_url == default else [],
    )

    runner._probe_routes(options, lambda *_args: None)

    assert options._routes is not None
    assert options._routes.roles["read"]["slot"] is None


def test_start_refusals_name_route_and_repair(servers, monkeypatch):
    default, small = servers
    options = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"))
    options.route_cli = [f"read.endpoint={small}", "read.model=wrong"]
    with pytest.raises(runner.RunError, match="route read endpoint does not serve model"):
        runner._probe_routes(options, lambda *_: None)
    options.route_cli = ["read.endpoint=http://127.0.0.1:1/v1", "read.model=small"]
    with pytest.raises(runner.RunError, match="route read endpoint unreachable"):
        runner._probe_routes(options, lambda *_: None)
    options.route_cli = [f"read.endpoint={small}", "read.model=small", "read.slot=auto"]
    from stateframe.engine.kernel_provider_dialect import ProviderCapabilities
    with monkeypatch.context() as patch:
        patch.setattr(runner, "_provider_capabilities_for", lambda *_args: ProviderCapabilities())
        # Explicit route.slot=auto requires proof; only the runner's optional profile pin degrades.
        with pytest.raises(ProviderCapabilityError, match=r"routed static slot.*/slots"):
            runner._probe_routes(options, lambda *_: None)
    options.route_cli = [f"read.endpoint={small}", "read.model=small", f"read.tokenizer={default}"]
    with pytest.raises(runner.RunError, match="tokenizer does not list model"):
        runner._probe_routes(options, lambda *_: None)
    monkeypatch.setenv("LLAMA_CPP_TOKENIZE_URL", default + "/tokenize")
    options.route_cli = [f"read.endpoint={small}", "read.model=small"]
    with pytest.raises(runner.RunError, match="LLAMA_CPP_TOKENIZE_URL is set while route read uses"):
        runner._probe_routes(options, lambda *_: None)
    # Regression: decide2's built-in "decision-tier" alias counted as another model, so any active
    # route was refused even after the routed role named its own tokenizer.
    options.route_cli = [f"read.endpoint={small}", "read.model=small", f"read.tokenizer={small}"]
    runner._probe_routes(options, lambda *_: None)
    assert options._routes is not None


@pytest.mark.parametrize("source", ("environment", "profile", "extra_env", "resume_spec"))
def test_run_wide_tokenizer_conflict_sources_refuse_before_route_probes(source, tmp_path, monkeypatch):
    monkeypatch.delenv("LLAMA_CPP_TOKENIZE_URL", raising=False)
    tokenizer = "http://127.0.0.1:8082"
    options = runner.RunOptions(
        repo=None, task="task", endpoint=Endpoint("http://127.0.0.1:8080/v1", "base"),
        route_cli=["read.endpoint=http://127.0.0.1:8081/v1", "read.model=small"],
    )
    if source == "environment":
        monkeypatch.setenv("LLAMA_CPP_TOKENIZE_URL", tokenizer)
    elif source == "profile":
        profile = tmp_path / "tokenizer-profile.json"
        profile.write_text(json.dumps({
            "schema": "stateframe-product-profile/1",
            "switches": {"LLAMA_CPP_TOKENIZE_URL": tokenizer},
        }))
        options.profile = str(profile)
    elif source == "extra_env":
        options.extra_env["LLAMA_CPP_TOKENIZE_URL"] = tokenizer

    probes: list[str] = []

    def record_probe(endpoint: str, *_args: object, **_kwargs: object) -> None:
        probes.append(endpoint)
        raise runner.RunError("route provider probe was reached")

    monkeypatch.setattr(runner, "_provider_capabilities_for", record_probe)
    with pytest.raises(runner.RunError, match="LLAMA_CPP_TOKENIZE_URL is set while route read uses"):
        if source == "resume_spec":
            runner._probe_routes(options, lambda *_args: None, tokenizer_url=tokenizer)
        else:
            runner._probe_routes(options, lambda *_args: None)
    assert probes == []


def test_resume_refuses_recorded_extra_env_tokenizer_before_route_probes(tmp_path, servers, monkeypatch):
    default, small = servers
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("value = 1\n")
    (repo / "test_app.py").write_text("from app import value\ndef test_value(): assert value == 1\n")
    options = runner.RunOptions(
        repo=repo, task="task", endpoint=Endpoint(default, "base"), run_dir=tmp_path / "run",
        profile="r2hc3", route_cli=[f"read.endpoint={small}", "read.model=small"],
        extra_env={"LLAMA_CPP_TOKENIZE_URL": default + "/tokenize"},
    )
    options._routes = runner._resolve_routes(options)
    runner.prepare(options)
    probes: list[str] = []

    def record_probe(endpoint: str, *_args: object, **_kwargs: object) -> None:
        probes.append(endpoint)
        raise runner.RunError("route provider probe was reached")

    monkeypatch.setattr(runner, "_provider_model", lambda *_args: {"model_found": True})
    monkeypatch.setattr(runner, "check_slot_context", lambda *_args: None)
    monkeypatch.setattr(runner, "_provider_capabilities_for", record_probe)
    with pytest.raises(runner.RunError, match="LLAMA_CPP_TOKENIZE_URL is set while route read uses"):
        runner.resume_run(tmp_path / "run", printer=lambda *_args: None)
    assert probes == []


def test_unit_overlay_model_is_probed_with_request_endpoint(servers, monkeypatch):
    default, small = servers
    served = {(default, "base"), (default, "large"), (small, "small")}
    checked = []

    def probe(endpoint):
        checked.append((endpoint.base_url, endpoint.model))
        return {"model_found": (endpoint.base_url, endpoint.model) in served}

    monkeypatch.setattr(Endpoint, "probe", probe)
    monkeypatch.setattr(Endpoint, "get_slots", lambda self: [{"id": 0, "n_ctx": 65536}])
    options = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"),
                                route_cli=[f"read.endpoint={small}", "read.model=small",
                                           "unit.model=large"])
    with pytest.raises(runner.RunError, match="route read.*unit.*does not serve model"):
        runner._probe_routes(options, lambda *_: None)
    assert (small, "large") in checked


def test_unit_overlay_context_is_checked_on_request_endpoint(servers, monkeypatch):
    default, small = servers
    monkeypatch.setattr(Endpoint, "get_slots", lambda self: [
        {"id": 0, "n_ctx": 65536 if self.base_url == small else 131072}])
    options = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"),
                                route_cli=[f"read.endpoint={small}", "read.model=small",
                                           "unit.context_tokens=131072"])
    with pytest.raises(runner.RunError, match="route read.*unit.*65,536-token slot"):
        runner._probe_routes(options, lambda *_: None)


def test_unit_overlay_slot_is_checked_on_request_endpoint(servers, monkeypatch):
    default, small = servers
    monkeypatch.setattr(Endpoint, "get_slots", lambda self: [
        {"id": 0 if self.base_url == small else 1, "n_ctx": 65536}])
    options = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"),
                                route_cli=[f"read.endpoint={small}", "read.model=small",
                                           "unit.slot=1"])
    with pytest.raises(runner.RunError, match=r"route read \(unit default\).slot 1 is not reported"):
        runner._probe_routes(options, lambda *_: None)


def test_unit_overlay_tokenizer_is_checked_for_effective_model(servers, monkeypatch):
    default, small = servers
    tokenizer = "http://127.0.0.1:12345/v1"
    served = {(default, "base"), (small, "small"), (small, "base"),
              (tokenizer, "small")}
    monkeypatch.setattr(Endpoint, "probe", lambda self: {
        "model_found": (self.base_url, self.model) in served})
    monkeypatch.setattr(Endpoint, "get_slots", lambda self: [{"id": 0, "n_ctx": 65536}])
    options = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"),
                                route_cli=[f"read.endpoint={small}", "read.model=small",
                                           f"read.tokenizer={tokenizer}", "unit.model=base"])
    with pytest.raises(runner.RunError, match="route read.*unit.*tokenizer does not list model"):
        runner._probe_routes(options, lambda *_: None)


def test_decide2_model_exception_does_not_hide_unit_model_refusal(servers):
    default, _ = servers
    options = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"),
                                route_cli=["plan.temperature=0.5",
                                           "unit.model=decision-tier"])
    with pytest.raises(runner.RunError, match="route unit endpoint does not serve model"):
        runner._probe_routes(options, lambda *_: None)


def test_default_tokenizer_override_keeps_spec_environment_and_output_inactive(
        servers, tmp_path, capsys):
    default, _ = servers
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def answer():\n    return 1\n")
    (repo / "test_calc.py").write_text("from calc import answer\ndef test_answer(): assert answer() == 1\n")
    baseline = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"))
    same = runner.RunOptions(repo=repo, task="task", endpoint=Endpoint(default, "base"),
                             run_dir=tmp_path / "run",
                             route_cli=[f"read.tokenizer={default}"])
    runner._probe_routes(baseline)
    baseline_output = capsys.readouterr()
    runner._probe_routes(same)
    assert capsys.readouterr() == baseline_output
    assert same._routes is None
    assert runner._child_env(same) == runner._child_env(baseline)
    _, _, spec = runner.prepare(same)
    assert "routes" not in spec
    assert "routes" not in json.loads((same.run_dir / "spec.json").read_text())


def test_routed_key_reaches_child_without_entering_spec(servers, monkeypatch):
    default, _ = servers
    monkeypatch.setenv("ROUTE_TEST_KEY", "secret-not-for-spec")
    options = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"),
                                route_cli=["edit.api_key_env=ROUTE_TEST_KEY"])
    runner._probe_routes(options, lambda *_: None)
    assert runner._child_env(options)["ROUTE_TEST_KEY"] == "secret-not-for-spec"
    assert "secret-not-for-spec" not in json.dumps(options._routes.public())


def test_routes_with_distinct_key_envs_are_probed_and_failure_names_role(servers, monkeypatch):
    default, _ = servers
    monkeypatch.setenv("ROUTE_FIRST_KEY", "first-secret")
    monkeypatch.setenv("ROUTE_SECOND_KEY", "second-secret")
    checked = []

    def probe(endpoint):
        checked.append(endpoint.api_key_env)
        if endpoint.api_key_env == "ROUTE_SECOND_KEY":
            raise EndpointError("authentication refused")
        return {"model_found": True}

    monkeypatch.setattr(Endpoint, "probe", probe)
    monkeypatch.setattr(Endpoint, "get_slots", lambda _self: [])
    options = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"),
                                route_cli=["read.api_key_env=ROUTE_FIRST_KEY",
                                           "plan.api_key_env=ROUTE_SECOND_KEY"])
    with pytest.raises(runner.RunError, match="route plan authentication refused"):
        runner._probe_routes(options, lambda *_: None)
    assert checked == ["ROUTE_FIRST_KEY", "ROUTE_SECOND_KEY"]


@pytest.mark.parametrize("source", ["test_env", "extra_env"])
def test_spec_environment_cannot_persist_routed_key_value(servers, tmp_path, monkeypatch, source):
    default, _ = servers
    monkeypatch.setenv("ROUTE_TEST_KEY", "secret-not-for-spec")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def answer():\n    return 1\n")
    (repo / "test_calc.py").write_text("from calc import answer\ndef test_answer(): assert answer() == 1\n")
    options = runner.RunOptions(repo=repo, task="Fix answer", endpoint=Endpoint(default, "base"),
                                run_dir=tmp_path / "run", route_cli=["edit.api_key_env=ROUTE_TEST_KEY"],
                                **{source: {"ROUTE_TEST_KEY": "secret-not-for-spec"}})
    runner._probe_routes(options, lambda *_: None)
    with pytest.raises(runner.RunError, match="ROUTE_TEST_KEY"):
        runner.prepare(options)
    assert not (tmp_path / "run" / "spec.json").exists()


def test_route_capacity_refusal_names_role(servers):
    default, _ = servers
    server = ThreadingHTTPServer(("127.0.0.1", 0),
                                 make_handler(Script({"model": "small", "slots": [32768]})))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        small = f"http://127.0.0.1:{server.server_port}/v1"
        options = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"),
                                    route_cli=[f"read.endpoint={small}", "read.model=small"])
        with pytest.raises(runner.RunError, match="route read model small has a 32,768-token slot"):
            runner._probe_routes(options, lambda *_: None)
    finally:
        server.shutdown()
        thread.join(timeout=scaled(2))
        server.server_close()


@pytest.mark.parametrize("slot_size", [65536, 16384])
def test_explicit_context_checks_run_slot_size(servers, monkeypatch, slot_size):
    default, small = servers
    options = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"),
                                route_cli=[f"read.endpoint={small}", "read.model=small",
                                           "read.context_tokens=65536"])
    options._context_tokens = 32768
    options._context_env = {runner.CONTEXT_TOKENS_ENV: "32768"}
    monkeypatch.setattr(Endpoint, "get_slots", lambda self: [{"id": 0, "n_ctx":
                          slot_size if self.model == "small" else 32768}])
    with pytest.raises(runner.RunError, match="route read model small has a"):
        runner._probe_routes(options, lambda *_: None)


@pytest.mark.parametrize("slot_entry,accepted", [
    ({"id": True, "n_ctx": 65536}, False),
    ({"id": "bad", "id_slot": 1, "n_ctx": 65536}, True),
])
def test_route_slot_uses_valid_nonnegative_integer_id(servers, monkeypatch, slot_entry, accepted):
    default, _ = servers
    options = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"),
                                route_cli=["read.slot=1"])
    monkeypatch.setattr(Endpoint, "get_slots", lambda self: [slot_entry])
    if accepted:
        runner._probe_routes(options, lambda *_: None)
        assert options._routes is not None
    else:
        with pytest.raises(runner.RunError, match="is not reported"):
            runner._probe_routes(options, lambda *_: None)


def test_resolved_inactive_auto_slot_emits_no_route_output(servers, monkeypatch, capsys):
    default, _ = servers
    monkeypatch.setenv("STATEFRAME_ALLOW_REMOTE_ENDPOINT", "1")
    options = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"),
                                route_cli=["read.slot=auto"])
    options._cache_slot = 0
    monkeypatch.setattr(Endpoint, "get_slots", lambda self: [{"id": 0, "n_ctx": 65536,
                                                                 "is_processing": False}])
    capsys.readouterr()
    runner._probe_routes(options)
    assert options._routes is None
    assert capsys.readouterr().err == ""


def test_proven_llama_auto_route_refuses_when_every_slot_is_busy():
    handler = make_handler(Script({"model": "base", "slots": [65536, 65536]}))
    normal_get = handler.do_GET

    def busy_slots(self):
        if self.path.rstrip("/") == "/slots":
            self._send(200, [
                {"id": 0, "n_ctx": 65536, "is_processing": True},
                {"id": 1, "n_ctx": 65536, "is_processing": True},
            ])
        else:
            normal_get(self)

    handler.do_GET = busy_slots
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1"
        options = runner.RunOptions(
            repo=None, task="task", endpoint=Endpoint(endpoint, "base"),
            route_cli=["read.slot=auto"],
        )
        with pytest.raises(runner.RunError, match="found no idle slot"):
            runner._probe_routes(options, lambda *_: None)
    finally:
        server.shutdown()
        thread.join(timeout=scaled(2))
        server.server_close()


def test_resume_reuses_resolved_auto_slot(servers, monkeypatch):
    default, _ = servers
    options = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"),
                                route_cli=["read.slot=auto"])
    monkeypatch.setattr(Endpoint, "get_slots", lambda self: [
        {"id": 0, "n_ctx": 65536, "is_processing": True},
        {"id": 1, "n_ctx": 65536, "is_processing": False}])
    runner._probe_routes(options, lambda *_: None)
    assert options._routes.roles["read"]["slot"] == 1
    runner._probe_routes(options, lambda *_: None, resume_roles={"read": {"slot": 0}})
    assert options._routes.roles["read"]["slot"] == 0


def _started_read_route(servers, monkeypatch):
    default, small = servers
    monkeypatch.delenv("LLAMA_CPP_TOKENIZE_URL", raising=False)
    monkeypatch.setattr(Endpoint, "get_slots", lambda self: [{"id": 0, "n_ctx": 65536}])
    started = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"),
                                route_cli=[f"read.endpoint={small}", "read.model=small",
                                           "read.slot=0", f"read.tokenizer={small}"])
    runner._probe_routes(started, lambda *_: None)
    recorded = started._routes.public()
    resumed = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"))
    resumed._recorded_routes = recorded
    resumed._recorded_route_default = runner._route_defaults(started)
    return recorded, resumed


def test_resume_uses_recorded_read_route_without_cli_and_with_tokenize_env(servers, monkeypatch):
    recorded, resumed = _started_read_route(servers, monkeypatch)
    monkeypatch.setenv("LLAMA_CPP_TOKENIZE_URL", servers[0] + "/tokenize")
    current = runner._resolve_routes(resumed)
    assert runner._compare_resume_routes(recorded, current, []) == []
    runner._probe_routes(resumed, lambda *_: None, resume_roles=recorded["roles"])
    assert resumed._routes.public() == recorded
    assert resumed._routes.sources["read"]["tokenizer"] == "recorded"


def test_resume_default_endpoint_move_keeps_explicit_read_route(servers, monkeypatch):
    recorded, resumed = _started_read_route(servers, monkeypatch)
    old_endpoint = servers[0]
    moved_endpoint = "http://127.0.0.1:18501/v1"
    resumed.endpoint = Endpoint(moved_endpoint, "base")
    current = runner._resolve_routes(resumed)
    changes = runner._compare_resume_routes(recorded, current, [],
                                            old_default=(old_endpoint, "base"),
                                            new_default=(moved_endpoint, "base"))
    assert current.roles["read"] == recorded["roles"]["read"]
    assert current.roles["edit"]["endpoint"] == moved_endpoint
    assert {change["role"] for change in changes} == {"plan", "edit", "finish", "decide2", "unit"}


def test_resume_refuses_conflicting_route_env_model(servers, monkeypatch):
    recorded, resumed = _started_read_route(servers, monkeypatch)
    monkeypatch.setenv("STATEFRAME_ROUTE_READ_MODEL", "other")
    with pytest.raises(runner.resume_module.ResumeRefused, match="route read.model changed"):
        runner._compare_resume_routes(recorded, runner._resolve_routes(resumed), [])


def test_resume_unrouted_run_accepts_inactive_current_routes():
    current = routes.resolve({"endpoint": "http://127.0.0.1:8080/v1", "model": "base"},
                             environ={"STATEFRAME_ROUTE_READ_MODEL": "base"})
    assert not current.active
    assert runner._compare_resume_routes(None, current, []) == []


def test_resume_unrouted_run_refuses_env_route_model(monkeypatch):
    monkeypatch.setenv("STATEFRAME_ROUTE_READ_MODEL", "small")
    current = routes.resolve({"endpoint": "http://127.0.0.1:8080/v1", "model": "base"},
                             environ={"STATEFRAME_ROUTE_READ_MODEL": "small"})
    assert current.active
    with pytest.raises(runner.resume_module.ResumeRefused,
                       match="this run started without per-step models; route read.model is set now"):
        runner._compare_resume_routes(None, current, [])


def test_resume_unrouted_run_names_effective_change_after_inactive_settings():
    current = routes.resolve({"endpoint": "http://127.0.0.1:8080/v1", "model": "base"},
                             cli=["read.allow_remote=true", "read.model=base", "plan.model=small"],
                             environ={})
    assert current.first_change == ("plan", "model")
    with pytest.raises(runner.resume_module.ResumeRefused, match="route plan.model is set now"):
        runner._compare_resume_routes(None, current, [])


def test_resume_unrouted_run_refuses_cli_route_endpoint():
    setting = "read.endpoint=http://127.0.0.1:8081/v1"
    current = routes.resolve({"endpoint": "http://127.0.0.1:8080/v1", "model": "base"},
                             cli=[setting], environ={})
    with pytest.raises(runner.resume_module.ResumeRefused,
                       match="this run started without per-step models; --route read.endpoint is set now"):
        runner._compare_resume_routes(None, current, [setting])


def test_resume_without_recorded_tokenizer_still_refuses_tokenize_env(servers, monkeypatch):
    default, small = servers
    monkeypatch.delenv("LLAMA_CPP_TOKENIZE_URL", raising=False)
    started = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"),
                                route_cli=[f"read.endpoint={small}", "read.model=small"])
    runner._probe_routes(started, lambda *_: None)
    resumed = runner.RunOptions(repo=None, task="task", endpoint=Endpoint(default, "base"))
    resumed._recorded_routes = started._routes.public()
    resumed._recorded_route_default = runner._route_defaults(started)
    monkeypatch.setenv("LLAMA_CPP_TOKENIZE_URL", default + "/tokenize")
    with pytest.raises(runner.RunError, match="LLAMA_CPP_TOKENIZE_URL is set while route read uses"):
        runner._probe_routes(resumed, lambda *_: None)


@pytest.mark.parametrize("bad_roles,fragment", [
    ({"read": {"unexpected": 1}}, "read.unexpected"),
    ({"read": {"slot": "zero"}}, "read.slot"),
    ({"read": {"api_key_env": ""}}, "read.api_key_env"),
    ({"reviewer": {"model": "small"}}, "reviewer.model"),
])
def test_resume_refuses_malformed_recorded_routes(servers, monkeypatch, tmp_path, bad_roles, fragment):
    endpoint = Endpoint(servers[0], "base")
    spec = {"repo": str(tmp_path), "public_row": {"msg": "task"}, "chat_url": endpoint.chat_url,
            "model": "base", "environment": {}, "max_turns": 1,
            "routes": {"schema": routes.SCHEMA, "roles": bad_roles}}
    monkeypatch.setattr(runner.resume_module, "assess", lambda *args, **kwargs: {
        "spec": spec, "max_turns": 1})
    monkeypatch.setattr(runner, "_check_python", lambda python, **_kwargs: python)
    monkeypatch.setattr(runner, "check_slot_context", lambda *args, **kwargs: None)
    with pytest.raises(runner.resume_module.ResumeRefused, match=fragment):
        runner.resume_run(tmp_path, endpoint=endpoint, printer=lambda *_: None)


# The scripted endpoint refuses (409) a request that offers no callable function, so physical sends carry one.
OFFERED_TOOLS = [{"type": "function", "function": {"name": "done", "parameters": {"type": "object"}}}]


def test_resume_run_skips_unproven_pending_across_endpoint_moves_and_refusal(tmp_path, monkeypatch):
    scripts = [Script({"model": model}) for model in ("base", "small", "small", "small")]
    active = []
    for script in scripts:
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(script))
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        active.append((server, thread))
    try:
        default, original, moved, latest = [f"http://127.0.0.1:{server.server_port}/v1"
                                             for server, _ in active]
        monkeypatch.delenv("LLAMA_CPP_TOKENIZE_URL", raising=False)
        monkeypatch.setattr(runner, "_check_python", lambda python, **_kwargs: python)
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "app.py").write_text("value = 1\n")
        (repo / "test_app.py").write_text("from app import value\ndef test_value(): assert value == 1\n")
        run = tmp_path / "run"
        options = runner.RunOptions(repo=repo, task="Inspect app.py", endpoint=Endpoint(default, "base"),
                                    run_dir=run, profile="r2hc3",
                                    route_cli=[f"read.endpoint={original}", "read.model=small"])
        runner._probe_routes(options, lambda *_: None)
        runner.prepare(options)

        request = json.dumps({"model": "small", "messages": [], "tools": OFFERED_TOOLS}).encode()

        def route(url):
            return {"role": "read", "scope": "run", "unit_class": None,
                    "endpoint": url + "/chat/completions",
                    "endpoint_host": url.removeprefix("http://").removesuffix("/v1"),
                    "model": "small", "escalated_from": None}

        def record(wire, number, url, response=None):
            wire.mkdir(exist_ok=True)
            stem = wire / f"{number:04d}"
            stem.with_suffix(".route.json").write_text(json.dumps(route(url)))
            stem.with_suffix(".request.json").write_bytes(request)
            if response is not None:
                stem.with_suffix(".response.json").write_bytes(response)

        def physical(url):
            with urlopen(Request(url + "/chat/completions", data=request,
                                 headers={"Content-Type": "application/json"}), timeout=scaled(5)) as reply:
                return reply.read()

        first_response = physical(original)
        record(run / "wire", 1, original, first_response)
        record(run / "wire", 2, original)
        seen = []

        def execute(_options, _started, _printer, run_dir, _work, spec, **_kwargs):
            resume_spec = spec["resume"]
            seen.append(resume_spec)
            current = moved if len(seen) == 1 else latest
            replay = replay_tape.Replayer(resume_spec["tape"], pending=resume_spec.get("pending"),
                                          route_changes=resume_spec.get("route_changes"))
            assert replay.answer(request, route=route(current)) == first_response
            assert replay.diverged is None
            record(run_dir / "wire", 1, current, first_response)
            if len(seen) == 2:
                assert "pending" not in resume_spec
                assert resume_spec["pending_check"] == {"status": "skipped", "reason": "unverified_pending"}
                assert replay.answer(request, route=route(current)) is None
                assert replay.diverged is None and replay.pending is None
                record(run_dir / "wire", 2, current, physical(current))
            return {"result": "INTERRUPTED"}

        monkeypatch.setattr(runner, "_execute", execute)
        printed = []
        runner.resume_run(run, route_cli=[f"read.endpoint={moved}"], printer=printed.append)
        assert not any("in-flight request of an earlier resume" in line for line in printed)
        after_first = (run / "spec.json").read_bytes()
        with pytest.raises(runner.RunError, match="route read endpoint does not serve model 'wrong'"):
            runner.resume_run(run, route_cli=["read.model=wrong"], printer=lambda *_: None)
        assert (run / "spec.json").read_bytes() == after_first
        runner.resume_run(run, route_cli=[f"read.endpoint={latest}"], printer=printed.append)

        assert len(seen) == 2
        assert len(seen[0]["route_changes"]) == 1
        assert seen[1]["route_changes"] == [
            {"role": "read", "field": "endpoint", "from": original, "to": moved},
            {"role": "read", "field": "endpoint", "from": moved, "to": latest}]
        assert sum("in-flight request of an earlier resume could not be proven" in line
                   for line in printed) == 1
        assert len(scripts[1].requests) == 1
        assert not scripts[2].requests
        assert len(scripts[3].requests) == 1
        assert not (run / "resume-divergence.json").exists()
    finally:
        for server, thread in active:
            server.shutdown()
            thread.join(timeout=scaled(2))
            server.server_close()


def _scope_routed_replay_providers(monkeypatch):
    import kernel_cache_layout_candidate as layout

    # A real resumed child installs callbacks for its own recording.
    for name in ("_REPLAY_LAYOUT_DECISION_PROVIDER", "_REPLAY_STABLE_WIRE_DECISION_PROVIDER",
                 "_REPLAY_STABLE_WIRE_WINDOWS_PROVIDER", "_REPLAY_STABLE_WIRE_RESERVES_PROVIDER"):
        monkeypatch.setattr(layout, name, None)


def test_routed_replay_provider_scope_restores_enclosing_callbacks(monkeypatch):
    import kernel_cache_layout_candidate as layout

    callbacks = {
        "_REPLAY_LAYOUT_DECISION_PROVIDER": layout.install_replay_layout_decision_provider,
        "_REPLAY_STABLE_WIRE_DECISION_PROVIDER": layout.install_replay_stable_wire_decision_provider,
        "_REPLAY_STABLE_WIRE_WINDOWS_PROVIDER": layout.install_replay_stable_wire_windows_provider,
        "_REPLAY_STABLE_WIRE_RESERVES_PROVIDER": layout.install_replay_stable_wire_reserves_provider,
    }
    original = {}
    for name in callbacks:
        original[name] = lambda: None
        monkeypatch.setattr(layout, name, original[name])
    with monkeypatch.context() as child:
        _scope_routed_replay_providers(child)
        for name, install in callbacks.items():
            assert getattr(layout, name) is None
            install(lambda: None)
    assert all(getattr(layout, name) is callback for name, callback in original.items())


def test_three_resumes_skip_unproven_pending_through_chained_endpoint_and_model_moves(tmp_path, monkeypatch):
    # Stub the engine launch and Python probe to choose the kill points. Route validation, attempt
    # archival, the child wire recorder, replay checks, and scripted-server HTTP sends run for real.
    monkeypatch.syspath_prepend(str(Path(_child.__file__).parent / "engine"))
    import kernel_bounded_http

    _scope_routed_replay_providers(monkeypatch)
    scripts = [Script({"model": model}) for model in ("base", "small", "middle", "latest", "final")]
    active = []
    for script in scripts:
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(script))
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        active.append((server, thread))
    try:
        urls = [f"http://127.0.0.1:{server.server_port}/v1" for server, _ in active]
        default, original, middle, latest, final = urls
        monkeypatch.delenv("LLAMA_CPP_TOKENIZE_URL", raising=False)
        monkeypatch.setattr(runner, "_check_python", lambda python, **_kwargs: python)
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "app.py").write_text("value = 1\n")
        (repo / "test_app.py").write_text("from app import value\ndef test_value(): assert value == 1\n")
        run = tmp_path / "run"
        options = runner.RunOptions(repo=repo, task="Inspect app.py", endpoint=Endpoint(default, "base"),
                                    run_dir=run, profile="r2hc3",
                                    route_cli=[f"read.endpoint={original}", "read.model=small"])
        runner._probe_routes(options, lambda *_: None)
        runner.prepare(options)
        physical = kernel_bounded_http.request_bytes
        monkeypatch.setattr(kernel_bounded_http, "request_bytes", physical)
        monkeypatch.setattr(_child, "HOST_STATE", dict(_child.HOST_STATE))

        def route(url, model):
            return {"role": "read", "scope": "run", "unit_class": None,
                    "endpoint": url + "/chat/completions",
                    "endpoint_host": url.removeprefix("http://").removesuffix("/v1"),
                    "model": model, "escalated_from": None}

        def send(body, url, model):
            return kernel_bounded_http.request_bytes(
                body, url + "/chat/completions", "", deadline=time.monotonic() + scaled(15),
                socket_timeout=scaled(5), route_meta=route(url, model))

        def pending(wire, number, body, url, model):
            stem = wire / f"{number:04d}"
            stem.with_suffix(".route.json").write_text(json.dumps(route(url, model)))
            stem.with_suffix(".request.json").write_bytes(body)

        initial = json.dumps({"model": "small", "messages": [], "tools": OFFERED_TOOLS}).encode()
        _child.install_wire_recorder(run, Endpoint(default, "base").chat_url,
                                     routed_endpoints={route(original, "small")["endpoint"]})
        recorded_responses = [send(initial, original, "small") for _ in range(2)]
        pending(run / "wire", 3, initial, original, "small")

        destinations = [(middle, "middle"), (latest, "latest"), (final, "final")]
        seen = []

        def execute(_options, _started, _printer, run_dir, _work, spec, **_kwargs):
            index = len(seen)
            url, model = destinations[index]
            resume_spec = spec["resume"]
            seen.append(resume_spec)
            monkeypatch.setattr(kernel_bounded_http, "request_bytes", physical)
            replay = replay_tape.Replayer(resume_spec["tape"], pending=resume_spec.get("pending"),
                                          route_changes=resume_spec.get("route_changes"))
            _child.install_wire_recorder(run_dir, spec["chat_url"], replayer=replay,
                                         routed_endpoints={route(url, model)["endpoint"]})
            body = json.dumps({"model": model, "messages": [], "tools": OFFERED_TOOLS}).encode()
            count = (1, 2, 3)[index]
            responses = [send(body, url, model) for _ in range(count)]
            assert responses[:min(count, 2)] == recorded_responses[:min(count, 2)]
            assert replay.diverged is None
            if index < 2:
                pending(run_dir / "wire", count + 1, body, url, model)
            else:
                assert replay.pending is None
                assert replay.pending_verified is None
            return {"result": "INTERRUPTED"}

        monkeypatch.setattr(runner, "_execute", execute)
        for url, model in destinations:
            runner.resume_run(run, route_cli=[f"read.endpoint={url}", f"read.model={model}"],
                              printer=lambda *_: None)

        assert len(seen) == 3
        assert [len(item["tape"]) for item in seen] == [2, 2, 2]
        assert seen[0]["pending"]["request_digest"] == replay_tape.normalized_digest(initial)
        assert all("pending" not in item and item["pending_check"]["status"] == "skipped"
                   for item in seen[1:])
        assert [len(item["route_changes"]) for item in seen] == [2, 4, 6]
        assert [len(script.requests) for script in scripts] == [0, 2, 0, 0, 1]
        recorded_sends = [json.loads(line) for line in (run / "sends.jsonl").read_text().splitlines()]
        assert [item.get("replayed", False) for item in recorded_sends] == [True, True, False]
        assert not (run / "resume-pending-verified.json").exists()
        assert not (run / "resume-divergence.json").exists()
    finally:
        for server, thread in active:
            server.shutdown()
            thread.join(timeout=scaled(2))
            server.server_close()


def test_unrouted_resume_never_prints_skipped_check(tmp_path, servers, monkeypatch):
    default, _ = servers
    monkeypatch.setattr(runner, "_check_python", lambda python, **_kwargs: python)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("value = 1\n")
    (repo / "test_app.py").write_text("from app import value\ndef test_value(): assert value == 1\n")
    run = tmp_path / "run"
    runner.prepare(runner.RunOptions(repo=repo, task="Inspect app.py", endpoint=Endpoint(default, "base"),
                                     run_dir=run, profile="r2hc3"))
    monkeypatch.setattr(runner, "_execute", lambda *_args, **_kwargs: {"result": "INTERRUPTED"})
    printed = []
    runner.resume_run(run, printer=printed.append)
    runner.resume_run(run, printer=printed.append)

    resumed = json.loads((run / "spec.json").read_text())["resume"]
    assert "pending_check" not in resumed
    assert not any("in-flight request of an earlier resume" in line for line in printed)


def test_inactive_spec_unchanged_shape(tmp_path):
    # The inactive route table is omitted from the run spec, including a fully commented file.
    endpoint = Endpoint("http://127.0.0.1:8080/v1", "base")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def answer():\n    return 1\n")
    (repo / "test_calc.py").write_text("from calc import answer\ndef test_answer(): assert answer() == 1\n")
    options = runner.RunOptions(repo=repo, task="Fix answer", endpoint=endpoint,
                                run_dir=tmp_path / "run")
    options.routes_file = tmp_path / "routes.toml"
    options.routes_file.write_text(routes.example())
    assert not runner._resolve_routes(options).active
    assert options._routes is None
    _, _, spec = runner.prepare(options)
    assert "routes" not in spec
    assert "routes" not in json.loads((options.run_dir / "spec.json").read_text())


def test_resume_refusal_names_role_and_field():
    recorded = {"roles": {"edit": {"model": "old", "endpoint": "http://127.0.0.1:8080/v1"}}}
    current = routes.RouteTable({"edit": {"model": "new", "endpoint": "http://127.0.0.1:8080/v1"}},
                                {}, True, "digest")
    with pytest.raises(runner.resume_module.ResumeRefused, match="route edit.model changed"):
        runner._compare_resume_routes(recorded, current, [])
    changes = runner._compare_resume_routes(recorded, current, ["edit.model=new"])
    assert changes == [{"role": "edit", "field": "model", "from": "old", "to": "new"}]
    with pytest.raises(runner.resume_module.ResumeRefused, match="only change ROLE.endpoint or ROLE.model"):
        runner._compare_resume_routes(recorded, current, ["edit.temperature=0.5"])


def test_resume_refuses_changed_unit_override_mask():
    before = routes.resolve({"endpoint": "http://127.0.0.1:8080/v1", "model": "base"},
                            cli=["plan.model=large", "unit.model=base"], environ={})
    after = routes.resolve({"endpoint": "http://127.0.0.1:8080/v1", "model": "base"},
                           cli=["plan.model=large"], environ={})
    assert before.roles == after.roles
    with pytest.raises(runner.resume_module.ResumeRefused, match="route unit.model changed"):
        runner._compare_resume_routes(before.public(), after, [])


def test_unit_send_uses_effective_rate_override(tmp_path):
    wire = tmp_path / "wire"
    wire.mkdir()
    (wire / "0001.route.json").write_text(json.dumps({"role": "read", "scope": "unit",
        "unit_class": "patch", "model": "base", "escalated_from": None}))
    spec = {"roles": {"read": {"cost_input_per_mtok": 1.0,
                              "cost_cached_input_per_mtok": 1.0, "cost_output_per_mtok": 1.0},
                      "edit": {"cost_input_per_mtok": 20.0,
                               "cost_cached_input_per_mtok": 20.0, "cost_output_per_mtok": 20.0},
                      "unit": {"cost_input_per_mtok": 10.0},
                      "unit.patch": {"cost_input_per_mtok": 12.0}},
            "unit_overrides": {"unit": ["cost_input_per_mtok"],
                               "unit.patch": ["cost_input_per_mtok"]}}
    costs = runner._route_costs(tmp_path, spec, [{"send": 1, "request_id": "unit-1",
                                                 "completion_tokens": 10}],
                                [{"total": 100, "cached": 20}])
    assert costs["roles"]["read"]["estimated_cost"] == 0.00099
    assert costs["total"]["estimated_cost"] == 0.00099
    assert costs["all_at_edit_rates"] == 0.00156
    assert costs["estimated_savings"] == 0.00057


def test_route_summary_uses_wire_usage_and_prices(tmp_path, capsys):
    wire = tmp_path / "wire"
    wire.mkdir()
    (tmp_path / "sends.jsonl").write_text("\n".join(json.dumps(row) for row in [
        {"send": 1, "request_id": "read-1", "completion_tokens": 10},
        {"send": 2, "request_id": "edit-1"},
    ]) + "\n")
    (wire / "0001.route.json").write_text(json.dumps({"role": "read", "scope": "main",
        "unit_class": None, "endpoint_host": "127.0.0.1:8081", "model": "small", "escalated_from": None}))
    (wire / "0002.route.json").write_text(json.dumps({"role": "edit", "scope": "main",
        "unit_class": None, "endpoint_host": "127.0.0.1:8080", "model": "base", "escalated_from": "read-1"}))
    for number, prompt, cached, completion in ((1, 100, 40, 10), (2, 200, 50, 20)):
        (wire / f"{number:04d}.response.json").write_text(json.dumps({"usage": {
            "prompt_tokens": prompt, "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens": completion}}))
    rates = {"cost_input_per_mtok": 10.0, "cost_cached_input_per_mtok": 2.0,
             "cost_output_per_mtok": 20.0}
    spec = {"routes": {"roles": {"read": {**rates, "cost_input_per_mtok": 1.0},
                                    "edit": rates}}}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    summary = runner.summarize(tmp_path, time.monotonic())
    costs = summary["route_costs"]
    assert costs["roles"]["read"]["escalated"] == 1
    assert costs["total"]["requests"] == 2
    assert costs["total"]["prompt_tokens"] == 300
    assert costs["total"]["cached_tokens"] == 90
    assert costs["total"]["completion_tokens"] == 30
    assert costs["all_at_edit_rates"] > costs["total"]["estimated_cost"]
    (tmp_path / "final.diff").write_text("")
    summary.update({"run_dir": str(tmp_path), "tests_before": {"passed": True},
                    "tests_after": {"command": "pytest"}, "runtime_outcome": "completed",
                    "check_outcome": "pass", "artifact": "captured", "succeeded": False,
                    "files_changed": []})
    cli._print_summary(summary)
    assert "=== model routes ===" in capsys.readouterr().out


def test_missing_route_record_makes_summary_totals_unknown(tmp_path, capsys):
    wire = tmp_path / "wire"
    wire.mkdir()
    (wire / "0001.route.json").write_text(json.dumps({"role": "read", "scope": "main"}))
    rates = {"cost_input_per_mtok": 1.0, "cost_cached_input_per_mtok": 1.0,
             "cost_output_per_mtok": 1.0}
    spec = {"roles": {"read": rates, "edit": rates}}
    sends = [{"send": 1, "request_id": "known", "completion_tokens": 5},
             {"send": 2, "request_id": "missing", "completion_tokens": 7}]
    usage = [{"total": 20, "cached": 2}, {"total": 30, "cached": 3}]
    costs = runner._route_costs(tmp_path, spec, sends, usage)
    assert costs["total"]["requests"] == 2
    assert costs["total"]["prompt_tokens"] is None
    assert costs["total"]["estimated_cost"] is None
    assert costs["all_at_edit_rates"] is None
    assert costs["estimated_savings"] is None
    assert costs["unattributed_sends"] == 1
    (tmp_path / "final.diff").write_text("")
    cli._print_summary({"run_dir": str(tmp_path), "tests_before": {"passed": True},
                        "tests_after": {"command": "pytest"}, "runtime_outcome": "completed",
                        "check_outcome": "pass", "artifact": "captured", "succeeded": False,
                        "route_costs": costs})
    output = capsys.readouterr().out
    assert "1 send(s) missing route records; totals unknown" in output
    assert "total             2   unknown  unknown" in output


def test_unreported_cached_tokens_make_cost_unknown_not_a_crash(tmp_path, capsys):
    # Regression: a server that reports no cached_tokens left one role's cost None, and the
    # total summed it (TypeError int + None) after a successful routed run.
    wire = tmp_path / "wire"
    wire.mkdir()
    for index, role in ((1, "read"), (2, "edit")):
        (wire / f"{index:04d}.route.json").write_text(json.dumps({"role": role, "scope": "run"}))
    rates = {"cost_input_per_mtok": 1.0, "cost_cached_input_per_mtok": 0.5,
             "cost_output_per_mtok": 2.0}
    spec = {"roles": {"read": rates, "edit": rates}}
    sends = [{"send": 1, "request_id": "a", "completion_tokens": 5},
             {"send": 2, "request_id": "b", "completion_tokens": 7}]
    usage = [{"total": 20, "cached": None}, {"total": 30, "cached": 3}]
    costs = runner._route_costs(tmp_path, spec, sends, usage)
    assert costs["roles"]["read"]["cached_tokens"] is None
    assert costs["roles"]["read"]["prompt_tokens"] == 20
    assert costs["roles"]["read"]["estimated_cost"] is None
    assert costs["roles"]["edit"]["estimated_cost"] is not None
    assert costs["total"]["cached_tokens"] is None
    assert costs["total"]["prompt_tokens"] == 50
    assert costs["total"]["estimated_cost"] is None
    assert costs["estimated_savings"] is None
    (tmp_path / "final.diff").write_text("")
    cli._print_summary({"run_dir": str(tmp_path), "tests_before": {"passed": True},
                        "tests_after": {"command": "pytest"}, "runtime_outcome": "completed",
                        "check_outcome": "pass", "artifact": "captured", "succeeded": False,
                        "route_costs": costs})
    assert "read              1         0       20  unknown" in capsys.readouterr().out
