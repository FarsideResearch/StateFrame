"""Configuration and CLI diagnostics never print setting credentials."""
from __future__ import annotations

import json
import stat
import sys
import threading
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest
from _stateframe_home import isolated_stateframe_home

from stateframe import cli, routes, runner
from stateframe.config import cli as config_cli

OUTPUT_COMMANDS = ("show", "diff", "explain", "update")
SECRET_SOURCES = ("env", "user_file", "project_file", "cli")
ENDPOINT_ENVIRONMENTS = (
    "STATEFRAME_ENDPOINT",
    "STATEFRAME_ROUTE_READ_ENDPOINT",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
)


@pytest.mark.parametrize("command", OUTPUT_COMMANDS)
@pytest.mark.parametrize("source", SECRET_SOURCES)
def test_config_output_commands_redact_url_credentials_from_each_source(
    monkeypatch, tmp_path, capsys, command, source,
):
    monkeypatch.chdir(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    secret = "url-password-must-never-print"
    url = f"https://config-user:{secret}@model.example.invalid/v1"
    for name in ENDPOINT_ENVIRONMENTS:
        monkeypatch.delenv(name, raising=False)

    source_file = None
    if source == "env":
        for index, name in enumerate(ENDPOINT_ENVIRONMENTS):
            monkeypatch.setenv(name, f"https://config-user:{secret}-{index}@model.example.invalid/v1")
    elif source == "user_file":
        source_file = home / ".config/stateframe/config.toml"
        source_file.parent.mkdir(parents=True)
        source_file.write_text(f'endpoint = "{url}"\n', encoding="utf-8")
        source_file.chmod(stat.S_IRUSR | stat.S_IWUSR)
    elif source == "project_file":
        source_file = tmp_path / "stateframe.toml"
        source_file.write_text(f'endpoint = "{url}"\n', encoding="utf-8")

    if command == "explain":
        arguments = ["config", "explain", "endpoint"]
    elif command == "update":
        target = source_file or (tmp_path / "update.toml")
        if source_file is None:
            target.write_text("# operator settings\n", encoding="utf-8")
        arguments = ["config", "update", "--path", str(target)]
    else:
        arguments = ["config", command]

    if source == "cli":
        # config inspection does not accept --endpoint; argparse diagnostics must
        # still avoid echoing rejected credential-bearing values.
        arguments.extend(("--endpoint", url))

    try:
        cli.main(arguments)
    except SystemExit as error:
        assert error.code == 2

    output = capsys.readouterr()
    assert secret not in output.out
    assert secret not in output.err
    if source == "cli":
        assert "https://***@model.example.invalid/v1" in output.err
    elif source == "env" and command in {"show", "diff"}:
        assert "https://***@model.example.invalid/v1" in output.out


@pytest.mark.parametrize("command", ("show", "diff"))
def test_show_and_diff_keep_url_readable_while_redacting_userinfo(
    monkeypatch, tmp_path, capsys, command,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    secret = "url-password-must-never-print"
    monkeypatch.setenv("STATEFRAME_ENDPOINT", f"https://config-user:{secret}@model.example.invalid/v1")

    assert cli.main(["config", command]) == 0

    output = capsys.readouterr()
    assert secret not in output.out
    assert secret not in output.err
    assert 'https://***@model.example.invalid/v1' in output.out


@pytest.mark.parametrize("command", ("show", "diff"))
def test_show_and_diff_redact_endpoint_query_and_route_credential_values(
    monkeypatch, tmp_path, capsys, command,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    endpoint_secret = "endpoint-query-token-secret"
    route_secret = "route-read-credential-secret"
    monkeypatch.setenv(
        "STATEFRAME_ENDPOINT",
        f"https://model.example.invalid/v1?access_token={endpoint_secret}&revision=stable",
    )
    monkeypatch.setenv(
        "STATEFRAME_ROUTE_READ_ENDPOINT_KEY_ENVIRONMENT_VARIABLE", route_secret,
    )

    assert cli.main(["config", command]) == 0

    output = capsys.readouterr()
    assert endpoint_secret not in output.out
    assert endpoint_secret not in output.err
    assert route_secret not in output.out
    assert route_secret not in output.err
    assert "https://model.example.invalid/v1?access_token=***&revision=stable" in output.out
    assert 'route_read_endpoint_key_environment_variable = "***"' in output.out


@pytest.mark.parametrize("command", ("show", "diff"))
@pytest.mark.parametrize(("url_suffix", "safe_suffix"), [
    ("?client_assertion=s3cr3t-PLACEHOLDER&revision=stable",
     "?client_assertion=***&revision=stable"),
    ("#state=s3cr3t-PLACEHOLDER&mode=visible", "#***"),
    ("#s3cr3t-PLACEHOLDER", "#***"),
    ("#overview", "#overview"),
])
def test_show_and_diff_redact_client_assertions_and_sensitive_fragments(
    monkeypatch, tmp_path, capsys, command, url_suffix, safe_suffix,
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("STATEFRAME_ENDPOINT", f"https://model.example.invalid/v1{url_suffix}")

    assert cli.main(["config", command]) == 0

    output = capsys.readouterr()
    assert "s3cr3t-PLACEHOLDER" not in output.out
    assert "s3cr3t-PLACEHOLDER" not in output.err
    assert f"https://model.example.invalid/v1{safe_suffix}" in output.out


@pytest.mark.parametrize("setting", (
    "telemetry_export_client_key", "telemetry_trace_client_key",
))
def test_catalog_secret_redaction_masks_values_that_look_like_environment_names(setting):
    from stateframe.redaction import redact_setting_value

    entry = next(item for item in config_cli._catalog() if item.key == setting)
    assert redact_setting_value(
        "MODEL_API_KEY", entry.key, entry.env, *entry.old_env, value_type=entry.type,
    ) == "***"


@pytest.mark.parametrize(("command", "value", "source"), (
    ("show", "auto", "default"),
    ("diff", "generic-conservative@v1", "env"),
))
def test_catalog_token_estimate_profile_is_public(monkeypatch, tmp_path, capsys, command, value, source):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("STATEFRAME_PARALLEL_TOKEN_ESTIMATE_PROFILE", raising=False)
    monkeypatch.delenv("STATEFRAME_PARALLEL_BYTE_TOKEN_CALIBRATION", raising=False)
    if source == "env":
        monkeypatch.setenv("STATEFRAME_PARALLEL_TOKEN_ESTIMATE_PROFILE", value)

    assert cli.main(["config", command]) == 0

    assert f'parallel_token_estimate_profile = "{value}"  ({source})\n' in capsys.readouterr().out


@pytest.mark.parametrize(("value", "expected"), [
    ("MODEL_API_KEY", "MODEL_API_KEY"),
    ("MODEL_API_KEY s3cr3t-PLACEHOLDER", "***"),
])
def test_reference_setting_requires_the_whole_value_to_be_an_environment_name(value, expected):
    from stateframe.redaction import redact_setting_value

    entry = next(item for item in config_cli._catalog()
                 if item.key == "endpoint_key_environment_variable")
    assert redact_setting_value(value, entry.key, value_type=entry.type) == expected


def test_cli_config_parse_error_redacts_rejected_endpoint_credentials(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    secret = "rejected-cli-password"
    url = f"https://config-user:{secret}@model.example.invalid/v1"

    with pytest.raises(SystemExit) as error:
        cli.main(["config", "show", "--endpoint", url])

    assert error.value.code == 2
    output = capsys.readouterr()
    assert secret not in output.out
    assert secret not in output.err
    assert "https://***@model.example.invalid/v1" in output.err


@pytest.mark.parametrize("json_errors", (False, True), ids=("text", "json"))
@pytest.mark.parametrize("inline", (True, False), ids=("inline", "separate"))
@pytest.mark.parametrize("header_name", ("Authorization", "--proxy-auth"))
def test_cli_config_parse_error_redacts_header_and_keeps_unrelated_argument(
    capsys, json_errors, inline, header_name,
):
    secret = "s3cr3t-PLACEHOLDER"
    header = f"{header_name}: Bearer {secret}"
    args = [f"--headers={header}"] if inline else ["--headers", header]
    args.append("unexpected")
    separator = "=" if inline else " "
    extra = " --json" if json_errors else ""
    expected = f"stateframe: error: unrecognized arguments: --headers{separator}*** unexpected{extra}"

    if json_errors:
        assert cli.main(["config", "show", *args, "--json"]) == 2
    else:
        with pytest.raises(SystemExit) as error:
            cli.main(["config", "show", *args])
        assert error.value.code == 2

    output = capsys.readouterr()
    assert output.err.splitlines()[-1] == expected
    assert secret not in output.err
    assert secret not in output.out
    if json_errors:
        assert json.loads(output.out) == {"error": expected, "exit_code": 2, "succeeded": False}


@pytest.mark.parametrize("case", ("reference-flag", "malformed-route", "headers"))
def test_argument_diagnostics_redact_whole_invalid_values_in_text_stderr_and_json(
    monkeypatch, tmp_path, capsys, case,
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    secret = "s3cr3t-PLACEHOLDER"
    if case == "reference-flag":
        arguments = [
            "config", "show", "--endpoint-key-environment-variable",
            f"MODEL_API_KEY {secret}", "--json",
        ]
    elif case == "malformed-route":
        monkeypatch.setattr(
            cli, "run", lambda options, printer=print: runner._probe_routes(options, printer),
        )
        arguments = [
            "run", "--repo", str(tmp_path), "--task", "route redaction",
            "--profile", "r2hc3", "--endpoint", "http://127.0.0.1:8080/v1", "--model", "test-model",
            "--route", f"api_key_env=MODEL_API_KEY {secret}", "--json",
        ]
    else:
        arguments = ["config", "show", "--headers", f"--proxy-auth={secret}", "--json"]

    assert cli.main(arguments) == 2

    output = capsys.readouterr()
    assert secret not in output.out
    assert secret not in output.err
    payload = json.loads(output.out)
    assert secret not in json.dumps(payload)


@pytest.mark.parametrize("json_errors", (False, True), ids=("text", "json"))
def test_review_blocker_header_bearer_padding_does_not_expose_token(
    monkeypatch, tmp_path, capsys, json_errors,
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    secret = "s3cr3t-PLACEHOLDER"
    arguments = [
        "config", "show", "--headers", f"Authorization: Bearer {secret}=", "unexpected",
    ]
    if json_errors:
        arguments.append("--json")

    if json_errors:
        assert cli.main(arguments) == 2
    else:
        with pytest.raises(SystemExit) as error:
            cli.main(arguments)
        assert error.value.code == 2

    output = capsys.readouterr()
    assert secret not in output.out
    assert secret not in output.err
    if json_errors:
        assert secret not in json.dumps(json.loads(output.out))


@pytest.mark.parametrize("padding", ("=", "=="))
def test_padded_header_argument_is_masked_in_stderr_and_json(monkeypatch, tmp_path, capsys, padding):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    secret = "s3cr3t-PLACEHOLDER"

    assert cli.main(["config", "show", "--headers", secret + padding, "--json"]) == 2

    output = capsys.readouterr()
    message = "stateframe: error: unrecognized arguments: --headers *** --json"
    assert output.err.splitlines()[-1] == message
    assert json.loads(output.out)["error"] == message
    assert secret not in output.err
    assert secret not in output.out


@pytest.mark.parametrize("json_errors", (False, True), ids=("text", "json"))
def test_review_blocker_route_camel_case_credential_field_is_masked(
    monkeypatch, tmp_path, capsys, json_errors,
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        cli, "run", lambda options, printer=print: runner._probe_routes(options, printer),
    )
    secret = "s3cr3t-PLACEHOLDER"
    arguments = [
        "run", "--repo", str(tmp_path), "--task", "route redaction",
        "--profile", "r2hc3", "--endpoint", "http://127.0.0.1:8080/v1", "--model", "test-model",
        "--route", f"accessToken={secret}",
    ]
    if json_errors:
        arguments.append("--json")

    assert cli.main(arguments) == 2

    output = capsys.readouterr()
    assert secret not in output.out
    assert secret not in output.err
    if json_errors:
        assert secret not in json.dumps(json.loads(output.out))


@pytest.mark.parametrize("json_errors", (False, True), ids=("text", "json"))
@pytest.mark.parametrize(("field", "separator"), [
    ("apikey", "="),
    ("api_key", "="),
    ("ApiKey", "="),
    ("x-api-key", ":"),
])
def test_malformed_route_compact_credential_names_are_masked(
    monkeypatch, tmp_path, capsys, json_errors, field, separator,
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        cli, "run", lambda options, printer=print: runner._probe_routes(options, printer),
    )
    secret = "s3cr3t-PLACEHOLDER"
    arguments = [
        "run", "--repo", str(tmp_path), "--task", "route redaction",
        "--profile", "r2hc3", "--endpoint", "http://127.0.0.1:8080/v1", "--model", "test-model",
        "--route", f"{field}{separator}{secret}",
    ]
    if json_errors:
        arguments.append("--json")

    assert cli.main(arguments) == 2

    output = capsys.readouterr()
    assert secret not in output.err
    assert secret not in output.out
    assert "***" in output.err
    if json_errors:
        payload = json.loads(output.out)
        assert secret not in json.dumps(payload)
        assert "***" in payload["error"]


@pytest.mark.parametrize("json_errors", (False, True), ids=("text", "json"))
@pytest.mark.parametrize("field", (
    "model=sk-s3cr3t-PLACEHOLDER",
    "model=api_key=s3cr3t-PLACEHOLDER",
    "model=token=s3cr3t-PLACEHOLDER",
))
def test_malformed_route_scans_credentials_inside_public_model_values(
    monkeypatch, tmp_path, capsys, json_errors, field,
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        cli, "run", lambda options, printer=print: runner._probe_routes(options, printer),
    )
    secret = "s3cr3t-PLACEHOLDER"
    arguments = [
        "run", "--repo", str(tmp_path), "--task", "route redaction",
        "--profile", "r2hc3", "--endpoint", "http://127.0.0.1:8080/v1", "--model", "test-model",
        "--route", field,
    ]
    if json_errors:
        arguments.append("--json")

    if json_errors:
        assert cli.main(arguments) == 2
    else:
        assert cli.main(arguments) == 2

    output = capsys.readouterr()
    assert secret not in output.err
    assert secret not in output.out
    assert "***" in output.err
    if json_errors:
        payload = json.loads(output.out)
        assert secret not in json.dumps(payload)
        assert "***" in payload["error"]


@pytest.mark.parametrize("json_errors", (False, True), ids=("text", "json"))
@pytest.mark.parametrize("header", (
    "X-Api-Key-Header", "X-Auth-Header", "Foo-Token-Header", "x_secret_header",
))
def test_malformed_route_masks_credential_headers_with_normalized_names(
    monkeypatch, tmp_path, capsys, json_errors, header,
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        cli, "run", lambda options, printer=print: runner._probe_routes(options, printer),
    )
    secret = "s3cr3t-PLACEHOLDER"
    arguments = [
        "run", "--repo", str(tmp_path), "--task", "route redaction",
        "--profile", "r2hc3", "--endpoint", "http://127.0.0.1:8080/v1", "--model", "test-model",
        "--route", f"model={header}={secret}",
    ]
    if json_errors:
        arguments.append("--json")

    if json_errors:
        assert cli.main(arguments) == 2
    else:
        assert cli.main(arguments) == 2

    output = capsys.readouterr()
    assert secret not in output.err
    assert secret not in output.out
    assert "***" in output.err
    if json_errors:
        assert secret not in json.dumps(json.loads(output.out))


def test_malformed_route_preserves_format_hint(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        cli, "run", lambda options, printer=print: runner._probe_routes(options, printer),
    )
    secret = "s3cr3t-PLACEHOLDER"

    assert cli.main([
        "run", "--repo", str(tmp_path), "--task", "route redaction",
        "--profile", "r2hc3", "--endpoint", "http://127.0.0.1:8080/v1", "--model", "test-model",
        "--route", f"accessToken={secret}", "--json",
    ]) == 2

    output = capsys.readouterr()
    message = "stateframe: error: --route 'accessToken=***' must be ROLE.FIELD=VALUE; change --route"
    assert output.err == f"{message}\n"
    assert json.loads(output.out)["error"] == message
    assert secret not in output.out


def test_malformed_route_masks_session_query_value(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        cli, "run", lambda options, printer=print: runner._probe_routes(options, printer),
    )
    secret = "session-query-secret"

    assert cli.main([
        "run", "--repo", str(tmp_path), "--task", "route redaction",
        "--profile", "r2hc3", "--endpoint", "http://127.0.0.1:8080/v1", "--model", "test-model",
        "--route", f"design=https://route.example.invalid/v1?session={secret}", "--json",
    ]) == 2

    output = capsys.readouterr()
    message = (
        "stateframe: error: --route "
        "'design=https://route.example.invalid/v1?session=***' "
        "must be ROLE.FIELD=VALUE; change --route"
    )
    assert output.err == f"{message}\n"
    assert json.loads(output.out)["error"] == message
    assert secret not in output.out


def test_malformed_route_keeps_noncredential_design_value(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        cli, "run", lambda options, printer=print: runner._probe_routes(options, printer),
    )

    assert cli.main([
        "run", "--repo", str(tmp_path), "--task", "route redaction",
        "--profile", "r2hc3", "--endpoint", "http://127.0.0.1:8080/v1", "--model", "test-model",
        "--route", "design=example", "--json",
    ]) == 2

    output = capsys.readouterr()
    message = (
        "stateframe: error: --route 'design=example' "
        "must be ROLE.FIELD=VALUE; change --route"
    )
    assert output.err == f"{message}\n"
    assert json.loads(output.out)["error"] == message


def test_documented_session_dir_remains_public(tmp_path):
    from stateframe.redaction import redact_output_text

    session_dir = str(tmp_path / "chat-sessions")
    assert redact_output_text(["chat", "--session-dir", session_dir]) == (
        f"chat --session-dir {session_dir}"
    )


@pytest.mark.parametrize("json_errors", (False, True), ids=("text", "json"))
def test_review_blocker_api_token_masks_value_containing_known_flag_assignment(
    monkeypatch, tmp_path, capsys, json_errors,
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    secret = "s3cr3t-PLACEHOLDER"
    arguments = ["config", "show", "--api-token", f"model={secret}"]
    if json_errors:
        arguments.append("--json")

    if json_errors:
        assert cli.main(arguments) == 2
    else:
        with pytest.raises(SystemExit) as error:
            cli.main(arguments)
        assert error.value.code == 2

    output = capsys.readouterr()
    assert secret not in output.out
    assert secret not in output.err
    if json_errors:
        assert secret not in json.dumps(json.loads(output.out))


@pytest.mark.parametrize("command", ("show", "diff"))
def test_review_blocker_ipv6_endpoint_query_is_scanned_past_host_bracket(
    monkeypatch, tmp_path, capsys, command,
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    secret = "s3cr3t-PLACEHOLDER"
    monkeypatch.setenv(
        "STATEFRAME_ENDPOINT", f" http://[::1]:8080/v1?key={secret}",
    )

    assert cli.main(["config", command]) == 0

    output = capsys.readouterr()
    assert secret not in output.out
    assert secret not in output.err
    assert "key=***" in output.out


def test_review_blocker_inline_public_endpoint_keeps_value_in_argument_error(
    monkeypatch, tmp_path, capsys,
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    endpoint = "http://127.0.0.1:8080/v1"
    assert cli.main(["config", "show", f"--endpoint={endpoint}", "--json"]) == 2

    output = capsys.readouterr()
    payload = json.loads(output.out)
    assert f"--endpoint={endpoint}" in payload["error"]
    assert f"--endpoint={endpoint}" in output.err


def test_review_blocker_project_reference_refusal_keeps_catalog_reason(
    monkeypatch, tmp_path, capsys,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    project_file = tmp_path / "stateframe.toml"
    project_file.write_text(
        '[model]\nendpoint_key_environment_variable = "MODEL_API_KEY"\n',
        encoding="utf-8",
    )

    assert cli.main(["config", "check", str(project_file)]) == 2

    output = capsys.readouterr()
    diagnostic = output.out + output.err
    assert "forbidden in project configuration" in diagnostic
    reason = (
        "Only an operator can select the environment variable used for authentication."
    )
    assert reason in diagnostic


@pytest.mark.parametrize("json_errors", (False, True), ids=("text", "json"))
def test_argument_diagnostics_do_not_consume_a_following_secret_flag_as_a_value(
    monkeypatch, tmp_path, capsys, json_errors,
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    secret = "s3cr3t-PLACEHOLDER"
    arguments = [
        "config", "show", "--api-key-env", "--endpoint-key-environment-variable", secret,
    ]
    if json_errors:
        arguments.append("--json")

    if json_errors:
        assert cli.main(arguments) == 2
    else:
        with pytest.raises(SystemExit) as error:
            cli.main(arguments)
        assert error.value.code == 2

    output = capsys.readouterr()
    assert secret not in output.out
    assert secret not in output.err
    if json_errors:
        assert secret not in json.dumps(json.loads(output.out))


def test_malformed_route_assignment_keeps_url_attached_to_reference_for_redaction(
    monkeypatch, tmp_path, capsys,
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        cli, "run", lambda options, printer=print: runner._probe_routes(options, printer),
    )
    secret = "s3cr3t-PLACEHOLDER"
    assert cli.main([
        "run", "--repo", str(tmp_path), "--task", "route redaction",
        "--profile", "r2hc3", "--endpoint", "http://127.0.0.1:8080/v1", "--model", "test-model",
        "--route", f"api_key_env=https://example.test/hooks/{secret}", "--json",
    ]) == 2

    output = capsys.readouterr()
    assert secret not in output.out
    assert secret not in output.err
    assert secret not in json.dumps(json.loads(output.out))


@pytest.mark.parametrize("command", ("show", "diff"))
def test_show_and_diff_mask_passwd_url_query_values(monkeypatch, tmp_path, capsys, command):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    secret = "s3cr3t-PLACEHOLDER"
    monkeypatch.setenv(
        "STATEFRAME_ENDPOINT", f"https://example.test/v1?passwd={secret}&revision=stable",
    )

    assert cli.main(["config", command]) == 0

    output = capsys.readouterr()
    assert secret not in output.out
    assert secret not in output.err
    assert "?passwd=***&revision=stable" in output.out


def test_unknown_credential_option_is_masked_in_json_diagnostics(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    secret = "s3cr3t-PLACEHOLDER"

    assert cli.main(["config", "show", "--api-token", secret, "--json"]) == 2

    output = capsys.readouterr()
    assert secret not in output.out
    assert secret not in output.err
    assert secret not in json.dumps(json.loads(output.out))


@pytest.mark.parametrize(
    ("name", "value_type"),
    (("service_token", None), ("STATEFRAME_FOO_TOKEN", "unrecognized"),
     ("unregistered_setting", "str")),
)
def test_unknown_setting_sources_default_to_mask(name, value_type):
    from stateframe.redaction import redact_setting_value

    assert redact_setting_value("s3cr3t-PLACEHOLDER", name, value_type=value_type) == "***"


@pytest.mark.parametrize(
    "flag", ("--unlisted-option", "-z", "--parallel-token-estimate-profile"),
)
def test_unknown_flag_value_defaults_to_mask_in_argument_errors(monkeypatch, tmp_path, capsys, flag):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    secret = "s3cr3t-PLACEHOLDER"

    assert cli.main(["config", "show", flag, secret, "--json"]) == 2

    output = capsys.readouterr()
    assert secret not in output.out
    assert secret not in output.err
    assert "***" in json.dumps(json.loads(output.out))


def test_unknown_credential_alias_overrides_a_known_public_alias():
    from stateframe.redaction import redact_setting_value

    assert redact_setting_value(
        "s3cr3t-PLACEHOLDER", "endpoint", "STATEFRAME_FOO_TOKEN", value_type="str",
    ) == "***"


@pytest.mark.parametrize("value_type", (None, "unrecognized"), ids=("missing-type", "unknown-type"))
def test_unknown_credential_like_setting_name_defaults_to_mask(value_type):
    from stateframe.redaction import redact_setting_value

    assert redact_setting_value(
        "s3cr3t-PLACEHOLDER", "service_token", value_type=value_type,
    ) == "***"


def test_unknown_compact_credential_name_stays_masked_with_catalog_type_hint():
    from stateframe.redaction import redact_setting_value

    assert redact_setting_value(
        "s3cr3t-PLACEHOLDER", "apikey", value_type="str", catalog_known=True,
    ) == "***"


@pytest.mark.parametrize("json_errors", (False, True), ids=("text", "json"))
def test_missing_api_key_env_value_preserves_argparse_diagnostic(
    capsys, json_errors,
):
    arguments = ["run", "--api-key-env"]
    if json_errors:
        arguments.append("--json")

    if json_errors:
        assert cli.main(arguments) == 2
    else:
        with pytest.raises(SystemExit) as error:
            cli.main(arguments)
        assert error.value.code == 2

    output = capsys.readouterr()
    diagnostic = (
        "argument --api-key-env/--endpoint-key-environment-variable: expected one argument"
    )
    assert diagnostic in output.err
    assert "***" not in output.err
    if json_errors:
        payload = json.loads(output.out)
        assert diagnostic in payload["error"]


def _catalog_entry_needs_redaction(entry):
    """Select credentials by catalog type/name, independently of redaction implementation."""
    if entry.key == "session_dir":
        return False  # --session-dir names a documented chat storage path.
    if (entry.key, entry.type) == ("parallel_token_estimate_profile", "str"):
        return False  # A token-count calibration selector is public.
    if _catalog_entry_is_reference(entry):
        return True
    text_types = {"str", "string", "secret", "env", "list", "list[str]", "array", "dict", "object", "table"}
    known_types = {"bool", "enum", "float", "int", "list[str]", "str", "env"}
    credential_parts = {
        "auth", "authorization", "token", "key", "secret", "password", "passwd",
        "credential", "assertion", "signature", "sig", "jwt", "cookie", "session",
    }
    credential_suffixes = (
        "_token", "_key", "_secret", "_password", "_passwd", "_auth", "_authorization",
        "_credential", "_assertion", "_signature", "_sig", "_jwt", "_cookie", "_session",
    )
    reference_suffixes = ("_key_environment_variable", "_api_key_env")
    header_names = {"header", "headers"}
    reference_names = {"api_key_env", "endpoint_key_environment_variable"}
    names = [entry.key, entry.env, entry.cli, *entry.old_env, *entry.old_cli]
    for name in names:
        if not name:
            continue
        normalized = "".join(
            character if character.isalnum() else "_"
            for character in name.lstrip("-")
        ).strip("_").lower()
        parts = set(normalized.split("_"))
        if normalized in reference_names or normalized.endswith(reference_suffixes):
            return True
        if normalized in header_names or normalized.endswith("_headers"):
            return True
        credential_like = (
            normalized in credential_parts or bool(parts & credential_parts)
            or normalized.endswith(credential_suffixes)
        )
        if entry.type.lower() in text_types and credential_like:
            return True
        if entry.type.lower() not in known_types and parts & credential_parts:
            return True
    return entry.type.lower() == "secret"


def _catalog_entry_is_reference(entry):
    return entry.type.lower() in {"env", "env_var", "env-var"} or entry.key.endswith(
        ("_api_key_env", "_key_environment_variable"),
    )


def test_every_documented_catalog_name_uses_its_owner_classification():
    from stateframe.redaction import redact_setting_value

    value = "catalog-value-PLACEHOLDER"
    for entry in config_cli._catalog():
        expected = "***" if _catalog_entry_needs_redaction(entry) else value
        aliases = (entry.key, entry.env, entry.cli, *entry.old_env, *entry.old_cli)
        for alias in filter(None, aliases):
            actual = redact_setting_value(
                value, alias, value_type=entry.type, catalog_known=True,
            )
            assert actual == expected, (
                f"catalog key {entry.key!r} alias {alias!r} classified incorrectly"
            )


def _catalog_run_credentials():
    # --session-dir sets a public chat storage path and is only available in chat.
    return tuple(entry for entry in config_cli._catalog()
                 if entry.key != "session_dir" and _catalog_entry_needs_redaction(entry))


_CATALOG_REDACTION_ENTRIES = tuple(
    entry for entry in config_cli._catalog() if _catalog_entry_needs_redaction(entry)
)
_CATALOG_REFERENCE_ENTRIES = tuple(
    entry for entry in _CATALOG_REDACTION_ENTRIES if _catalog_entry_is_reference(entry)
)


@pytest.fixture(scope="module")
def _redaction_offline_endpoint():
    from stateframe.scripted_endpoint import Script, serve

    server = serve(Script({"model": "scripted", "steps": [], "tokenize": {"mode": "ok"}}))
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        shutdown = threading.Thread(target=server.shutdown, daemon=True)
        shutdown.start()
        shutdown.join(timeout=5)
        stopped = not shutdown.is_alive()
        server.server_close()
        assert stopped, "offline scripted endpoint shutdown did not finish within 5 seconds"


@pytest.mark.parametrize(
    "entry", _CATALOG_REDACTION_ENTRIES, ids=lambda entry: entry.key,
)
def test_every_catalog_credential_is_redacted_in_env_file_and_argument_paths(
    monkeypatch, tmp_path, capsys, entry,
):
    secret = f"s3cr3t-PLACEHOLDER-{entry.key}"
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))

    for name in (entry.env, *entry.old_env):
        if name:
            monkeypatch.delenv(name, raising=False)

    environment_names = [name for name in (entry.env, *entry.old_env) if name]
    for environment_name in environment_names:
        for name in environment_names:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv(environment_name, secret)
        for command in ("show", "diff"):
            assert cli.main(["config", command]) == 0
            output = capsys.readouterr()
            assert secret not in output.out
            assert secret not in output.err
            if output.out.lstrip().startswith("{"):
                assert secret not in json.dumps(json.loads(output.out))
        monkeypatch.delenv(environment_name, raising=False)

    for name in (entry.env, *entry.old_env):
        if name:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "file-home"))
    user_file = tmp_path / "file-home" / ".config" / "stateframe" / "config.toml"
    user_file.parent.mkdir(parents=True)
    user_file.write_text(f"{entry.key} = {json.dumps(secret)}\n", encoding="utf-8")
    user_file.chmod(stat.S_IRUSR | stat.S_IWUSR)
    for command in ("show", "diff"):
        cli.main(["config", command])
        output = capsys.readouterr()
        assert secret not in output.out
        assert secret not in output.err

    monkeypatch.setenv("HOME", str(tmp_path / "error-home"))
    flag = entry.cli or (entry.old_cli[0] if entry.old_cli else f"--{entry.key.replace('_', '-')}")
    assert cli.main(["config", "show", flag, secret, "--json"]) == 2
    output = capsys.readouterr()
    assert secret not in output.out
    assert secret not in output.err
    assert secret not in json.dumps(json.loads(output.out))


@pytest.mark.parametrize(
    "entry", _CATALOG_REFERENCE_ENTRIES, ids=lambda entry: entry.key,
)
def test_invalid_catalog_references_never_enter_run_records_or_spec_json(
    monkeypatch, tmp_path, entry,
):
    import os

    from stateframe.config.resolver import ConfigError, resolve, run_record

    secret = f"s3cr3t-PLACEHOLDER-{entry.key}"
    if entry.env:
        monkeypatch.setenv(entry.env, secret)
        resolved = resolve({}, dict(os.environ), tmp_path, tmp_path, None, library=False)
        record = run_record(resolved, {entry.env})
        assert record["values"][entry.key] == "[redacted]"
        assert entry.env not in record["environment"]
        spec_path = tmp_path / "spec.json"
        spec_path.write_text(json.dumps({"configuration": record}), encoding="utf-8")
        assert secret.encode() not in spec_path.read_bytes()

    home = tmp_path / "file-home"
    user_file = home / ".config" / "stateframe" / "config.toml"
    user_file.parent.mkdir(parents=True)
    user_file.write_text(f"{entry.key} = {json.dumps(secret)}\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        file_resolved = resolve({}, {}, tmp_path, home, None, library=False)
        run_record(file_resolved, {entry.env} if entry.env else set())


@pytest.fixture
def _cli_only_catalog_secret(monkeypatch):
    from stateframe.config import catalog

    entries = catalog.by_key()
    entry = replace(
        entries["endpoint_key_environment_variable"],
        key="offline_run_binding", type="secret", cli="--offline-run-binding",
        env=None, old_env=(), old_cli=(), replaced_by=None,
    )
    entries[entry.key] = entry
    monkeypatch.setattr(catalog, "_entries", lambda: tuple(entries.values()))
    monkeypatch.setattr(catalog, "_keys", lambda: entries)

    add_task_arguments = cli._add_task_arguments

    def add_credential_flag(command, *, for_run=False, **kwargs):
        # Register the new flag before argparse starts capturing configuration options.
        add_task_arguments(command, for_run=for_run, **kwargs)
        if for_run:
            command.add_argument(entry.cli)

    monkeypatch.setattr(cli, "_add_task_arguments", add_credential_flag)
    return entry


@pytest.fixture
def _configured_redaction_run(monkeypatch, tmp_path, _redaction_offline_endpoint):
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "stateframe-home"))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    user_config = home / ".config" / "stateframe" / "config.toml"
    user_config.parent.mkdir(parents=True)
    user_config.touch(mode=stat.S_IRUSR | stat.S_IWUSR)
    run_dir = tmp_path / "run"
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("offline redaction probe\n", encoding="utf-8")
    arguments = [
        "run", "--repo", str(repo), "--task", "Inspect this small repository.",
        "--profile", "r2hc3", "--endpoint", _redaction_offline_endpoint, "--model", "scripted",
        "--run-dir", str(run_dir), "--max-turns", "1", "--quiet", "--json",
    ]
    return user_config, run_dir / "spec.json", arguments


@pytest.mark.parametrize("source", ("env", "user", "cli"))
def test_catalog_sensitive_env_values_are_redacted_from_configured_offline_run_spec(
    monkeypatch, capsys, _configured_redaction_run, source, request,
):
    cli_only_entry = request.getfixturevalue("_cli_only_catalog_secret") if source == "cli" else None
    user_config, spec_path, arguments = _configured_redaction_run
    settings = ['parallel = "off"', 'parallel_token_estimate_profile = "auto"']
    secrets = []
    records = {}
    route_references = {}
    for entry in _catalog_run_credentials():
        env_names = tuple(name for name in (entry.env, *entry.old_env) if name)
        for name in env_names:
            monkeypatch.delenv(name, raising=False)
        flag = next((name for name in (entry.cli, *entry.old_cli) if name), None)
        route = next((routes.environment_field(name) for name in env_names
                      if name.startswith("STATEFRAME_ROUTE_") and name.endswith("_API_KEY_ENV")), None)
        reference = _catalog_entry_is_reference(entry)
        file_reference = reference and entry.class_ != "internal"
        secret = f"s3cr3t-PLACEHOLDER-{entry.key}"
        value = f"STATEFRAME_TEST_CREDENTIAL_{entry.key.upper()}" if reference else secret

        if source == "cli" and flag:
            arguments.extend((flag, value))
            applied_source = "cli"
        elif source == "cli" and route:
            role, field = route
            arguments.extend(("--route", f"{role}.{field}={value}"))
            applied_source = "cli"
        elif file_reference and (source == "user" or not env_names):
            settings.append(f"{entry.key} = {json.dumps(value)}")
            applied_source = "user"
        elif env_names:
            monkeypatch.setenv(env_names[0], value)
            applied_source = "env"
        else:
            continue

        secrets.append(secret)
        records[entry.key] = (applied_source, value if reference else "[redacted]")
        if reference:
            monkeypatch.setenv(value, secret)
        if route:
            assert applied_source == source, entry.key
            route_references[route[0]] = value
    assert set(route_references) == set(routes.ROLES)

    unknown_secret = "s3cr3t-PLACEHOLDER-foo-token"
    monkeypatch.setenv("STATEFRAME_FOO_TOKEN", unknown_secret)
    secrets.append(unknown_secret)
    user_config.write_text("\n".join(settings) + "\n", encoding="utf-8")
    result = cli.main(arguments)
    output = capsys.readouterr()
    for secret in secrets:
        assert secret not in output.out
        assert secret not in output.err
    report = json.dumps(json.loads(output.out))
    assert all(secret not in report for secret in secrets)

    assert spec_path.is_file(), (
        f"offline run did not write {spec_path} (exit={result}, "
        f"stdout={output.out!r}, stderr={output.err!r})"
    )
    spec_bytes = spec_path.read_bytes()
    assert all(secret.encode() not in spec_bytes for secret in secrets)
    spec = json.loads(spec_bytes)
    spec_text = json.dumps(spec)
    assert all(secret not in spec_text for secret in secrets)
    configuration = spec["configuration"]
    for key, (applied_source, value) in records.items():
        assert configuration["sources"][key] == applied_source, key
        assert configuration["values"][key] == value, key
    if cli_only_entry is not None:
        assert configuration["sources"][cli_only_entry.key] == "cli"
        assert configuration["values"][cli_only_entry.key] == "[redacted]"
    assert configuration["sources"]["parallel"] == "user"
    assert configuration["values"]["parallel_token_estimate_profile"] == "auto"
    assert configuration["environment"]["STATEFRAME_PARALLEL_BYTE_TOKEN_CALIBRATION"] == "auto"
    assert spec["api_key_env"] == records["endpoint_key_environment_variable"][1]
    for role, reference in route_references.items():
        assert spec["routes"]["roles"][role]["api_key_env"] == reference


@pytest.mark.parametrize("entry", _catalog_run_credentials(), ids=lambda entry: entry.key)
def test_raw_catalog_credentials_in_user_files_are_refused_before_run_spec(
    capsys, _configured_redaction_run, entry,
):
    user_config, spec_path, arguments = _configured_redaction_run
    secret = f"s3cr3t-PLACEHOLDER-{entry.key}"
    user_config.write_text(f"{entry.key} = {json.dumps(secret)}\n", encoding="utf-8")

    assert cli.main(arguments) == 2

    output = capsys.readouterr()
    assert secret not in output.out
    assert secret not in output.err
    report = json.loads(output.out)
    location = f"{user_config}:1: {entry.key}:"
    assert location in report["error"]
    assert location in output.err
    assert secret not in json.dumps(report)
    assert not spec_path.exists()


@pytest.mark.parametrize("command", ("show", "diff"))
def test_config_rendering_masks_headers_tokens_keys_secrets_and_passwords(
    monkeypatch, tmp_path, capsys, command,
):
    entries = [
        _entry("endpoint", "STATEFRAME_ENDPOINT", "str", section=1),
        _entry("telemetry_headers", "OTEL_EXPORTER_OTLP_HEADERS", "str"),
        _entry("telemetry_trace_headers", "OTEL_EXPORTER_OTLP_TRACES_HEADERS", "str"),
        _entry("service_token", "STATEFRAME_SERVICE_TOKEN", "str"),
        _entry("client_key", "STATEFRAME_CLIENT_KEY", "str"),
        _entry("service_secret", "STATEFRAME_SERVICE_SECRET", "str"),
        _entry("database_password", "STATEFRAME_DATABASE_PASSWORD", "str"),
        _entry("page_log_window_key", "STATEFRAME_PAGE_LOG_WINDOW_KEY", "enum"),
    ]
    values = {
        "endpoint": "https://model.example.invalid/v1",
        "telemetry_headers": "authorization=Bearer header-secret,tenant=visible-tenant",
        "telemetry_trace_headers": "x-trace-key=trace-secret",
        "service_token": "token-secret",
        "client_key": "key-secret",
        "service_secret": "secret-secret",
        "database_password": "password-secret",
        "page_log_window_key": "visible-enum",
    }
    resolver_module = ModuleType("stateframe.config.resolver")
    resolver_module.resolve = lambda *_args, **_kwargs: SimpleNamespace(
        values=values, sources={key: "env" for key in values},
    )
    resolver_module.ConfigError = ValueError
    monkeypatch.setitem(sys.modules, resolver_module.__name__, resolver_module)
    monkeypatch.setattr(config_cli, "_catalog", lambda: entries)

    config_cli._inspect(SimpleNamespace(config_command=command, config=None, mode="run"), tmp_path)

    output = capsys.readouterr()
    for secret in (
        "header-secret", "visible-tenant", "trace-secret", "token-secret", "key-secret",
        "secret-secret", "password-secret",
    ):
        assert secret not in output.out
    assert 'authorization=***,tenant=***' in output.out
    assert 'x-trace-key=***' in output.out
    for setting in ("service_token", "client_key", "service_secret", "database_password"):
        assert f'{setting} = "***"' in output.out
    assert 'page_log_window_key = "visible-enum"' in output.out
    assert 'https://model.example.invalid/v1' in output.out


@pytest.mark.parametrize("command", ("show", "diff"))
def test_config_json_masks_credentials_and_reports_resolved_budget(monkeypatch, tmp_path, capsys, command):
    from stateframe.config.resolver import resolve

    secret = "json-url-secret"
    budget_env = "REACT_REASONING_BUDGET_TOKENS"
    endpoint = f"https://config-user:{secret}@model.example.invalid/v1"
    resolved = resolve(
        {}, {budget_env: "0", "STATEFRAME_ENDPOINT": endpoint}, tmp_path, tmp_path, None,
    )
    resolver_module = ModuleType("stateframe.config.resolver")
    resolver_module.resolve = lambda *_args, **_kwargs: resolved
    monkeypatch.setitem(sys.modules, resolver_module.__name__, resolver_module)

    args = SimpleNamespace(config_command=command, config=None, mode="run", json=True)
    config_cli._inspect(args, tmp_path)

    output = capsys.readouterr()
    assert secret not in output.out
    assert secret not in output.err
    report = json.loads(output.out)
    endpoint_row = next(row for row in report["settings"] if row["key"] == "endpoint")
    assert endpoint_row["value"] == "https://***@model.example.invalid/v1"
    budget = next(row for row in report["switches"] if row["env"] == budget_env)
    assert type(budget["value"]) is int
    assert budget["value"] == 0
    assert budget["source"] == "env"


def test_config_explain_redacts_secret_like_catalog_default(capsys):
    entry = _entry("service_token", "STATEFRAME_SERVICE_TOKEN", "str", default="explain-secret")

    config_cli._explain("service_token", [entry])

    output = capsys.readouterr().out
    assert "explain-secret" not in output
    assert "Default: \"***\"" in output


def test_url_redaction_masks_all_userinfo_before_host():
    from stateframe.redaction import redact_url_userinfo

    assert redact_url_userinfo("https://user:one@two@model.example.invalid/v1") == (
        "https://***@model.example.invalid/v1"
    )


def test_url_redaction_masks_sensitive_query_values_and_preserves_public_parameters():
    from stateframe.redaction import redact_url_userinfo

    assert redact_url_userinfo(
        "https://model.example.invalid/v1?api_key=query-secret&revision=stable"
        "&X-Amz-Signature=signature-secret#response"
    ) == (
        "https://model.example.invalid/v1?api_key=***&revision=stable"
        "&X-Amz-Signature=***#response"
    )


def test_url_redaction_masks_a_whole_fragment_with_unescaped_spaces():
    from stateframe.redaction import redact_url_userinfo

    assert redact_url_userinfo(
        "https://model.example.invalid/v1#state=s3cr3t-PLACEHOLDER extra"
    ) == "https://model.example.invalid/v1#***"


def test_config_init_update_and_guide_redact_secret_like_defaults(monkeypatch, tmp_path, capsys):
    entry = _entry("service_token", "STATEFRAME_SERVICE_TOKEN", "str", default="reference-secret")
    monkeypatch.setattr(config_cli, "_catalog", lambda: [entry])

    template = config_cli.render_template()
    guide = config_cli.render_guide([entry])
    target = tmp_path / "config.toml"
    target.write_text("# operator settings\n", encoding="utf-8")
    assert config_cli.dispatch(
        SimpleNamespace(config_command="update", path=target), home=tmp_path,
    ) == 0
    updated = target.read_text(encoding="utf-8")
    capsys.readouterr()

    for output in (template, guide, updated):
        assert "reference-secret" not in output
        assert '"***"' in output


def test_malformed_route_redacts_url_userinfo_in_text_and_json_errors(
    monkeypatch, tmp_path, capsys,
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    secret = "malformed-route-password"
    malformed = f"https://route-user:{secret}@route.example.invalid/v1"

    with pytest.raises(routes.RouteError) as error:
        routes.cli_environment([malformed])
    assert secret not in str(error.value)
    assert "https://***@route.example.invalid/v1" in str(error.value)

    monkeypatch.setattr(cli, "run", lambda options, printer=print: runner._probe_routes(options, printer))
    assert cli.main([
        "run", "--repo", str(tmp_path), "--task", "route redaction", "--profile", "r2hc3", "--endpoint",
        "http://127.0.0.1:8080/v1", "--model", "test-model", "--route", malformed, "--json",
    ]) == 2

    output = capsys.readouterr()
    assert secret not in output.out
    assert secret not in output.err
    assert "https://***@route.example.invalid/v1" in output.out
    assert "https://***@route.example.invalid/v1" in output.err


@pytest.mark.parametrize("json_errors", (False, True), ids=("text", "json"))
def test_malformed_route_redacts_quoted_cookie_value_in_text_and_json_errors(
    monkeypatch, tmp_path, capsys, json_errors,
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    secret = "s3cr3t-PLACEHOLDER"
    monkeypatch.setattr(cli, "run", lambda options, printer=print: runner._probe_routes(options, printer))
    arguments = [
        "run", "--repo", str(tmp_path), "--task", "route redaction", "--profile", "r2hc3", "--endpoint",
        "http://127.0.0.1:8080/v1", "--model", "test-model", "--route",
        f'Cookie: sid="{secret}"',
    ]
    if json_errors:
        arguments.append("--json")

    assert cli.main(arguments) == 2

    output = capsys.readouterr()
    assert secret not in output.err
    if json_errors:
        assert secret not in output.out
        assert secret not in json.dumps(json.loads(output.out))


def test_valid_route_model_with_sk_prefix_keeps_child_spec_digest_valid():
    import kernel_frame_routes

    default = {"endpoint": "http://127.0.0.1:8080/v1", "model": "base"}
    table = routes.resolve(
        default, cli=["read.model=sk-llama-3-instruct"], environ={},
    )
    spec = runner._redacted_route_spec(table)

    try:
        kernel_frame_routes.install(spec, baseline=default)
    finally:
        kernel_frame_routes.install(None)

    assert spec["roles"]["read"]["model"] == "sk-llama-3-instruct"


@pytest.mark.parametrize("command", (
    "node --test --test-name-pattern 'token=valid'",
    "node --test --test-name-pattern='token=valid'",
    "node --test '--test-name-pattern=token=valid'",
    "node --test --test-name-pattern='^token=valid$'",
    "node --test --test-name-pattern '^token=valid$'",
    "pytest --maxfail=1 -q",
), ids=("separate-selector", "inline-selector", "quoted-option", "inline-anchored-selector",
        "separate-anchored-selector", "inline-runner-option"))
def test_config_test_command_reaches_run_dispatch_unchanged(
    monkeypatch, tmp_path, command,
):
    home = tmp_path / "home"
    config = home / ".config/stateframe/config.toml"
    config.parent.mkdir(parents=True)
    config.write_text(f"test_command = {json.dumps(command)}\n", encoding="utf-8")
    config.chmod(0o600)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.chdir(tmp_path)
    dispatched = []

    def capture_run(options, printer=print):
        dispatched.append(options)
        return {"exit_code": 0}

    monkeypatch.setattr(cli, "run", capture_run)

    assert cli.main([
        "run", "--repo", str(tmp_path), "--task", "config redaction", "--profile", "r2hc3", "--endpoint",
        "http://127.0.0.1:1/v1", "--model", "test-model", "--json",
    ]) == 0

    assert len(dispatched) == 1
    assert dispatched[0].test_cmd == command


@pytest.mark.parametrize("json_output", (False, True), ids=("text", "json"))
def test_resume_missing_credential_keeps_exact_variable_and_recovery_message(
    monkeypatch, tmp_path, capsys, json_output,
):
    from stateframe.engine import kernel_checkpoint, kernel_request_auth_identity

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    spec = {
        "api_key_env": "MODEL_API_KEY",
        "chat_url": "http://127.0.0.1:8080/v1/chat/completions",
        "environment": {},
        "model": "test-model",
        "repo": str(repo),
    }
    (run_dir / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    identity = {"synthetic": "resume-test"}
    monkeypatch.setattr(kernel_checkpoint, "recorded_home_identity", lambda _spec: identity)
    monkeypatch.setattr(
        kernel_request_auth_identity, "protected_home_identity",
        lambda *_args, **_kwargs: identity,
    )
    monkeypatch.setattr(
        runner.resume_module, "assess",
        lambda _run_dir, **_kwargs: {
            "spec": spec, "max_turns": 1, "configured_timing": {},
        },
    )
    expected = (
        "stateframe: error: this run was started with --api-key-env MODEL_API_KEY, and "
        "MODEL_API_KEY is not set now; set it again, or pass --api-key-env NAME to use another variable"
    )

    arguments = ["resume", str(run_dir)] + (["--json"] if json_output else [])
    assert cli.main(arguments) == 2

    output = capsys.readouterr()
    assert "MODEL_API_KEY" in output.err
    assert "set it again, or pass --api-key-env NAME" in output.err
    if json_output:
        assert json.loads(output.out) == {"error": expected, "exit_code": 2, "succeeded": False}
    else:
        assert output.err.splitlines()[-1] == expected


def _entry(key, env, type_, *, section=12, default=""):
    return SimpleNamespace(
        key=key, section=section, class_="user", status="on", env=env, cli=None,
        type=type_, default=default, choices=(), needs=(), project_safe=False,
        meaning=f"Controls {key}.", help="", reason="", cost_note="", old_env=(),
    )


# Credential-reference settings name an environment variable. Users need the name to fix a missing
# credential, so only a value that is not a plain variable name (a pasted secret) is masked.
import pytest as _pytest  # noqa: E402

from stateframe.redaction import redact_output_text as _redact_text  # noqa: E402


@_pytest.mark.parametrize("text, expected", [
    ("run: --api-key-env MODEL_API_KEY is not set; export it and resume",
     "run: --api-key-env MODEL_API_KEY is not set; export it and resume"),
    ("--api-key-env MODEL_API_KEY is not set in the environment",
     "--api-key-env MODEL_API_KEY is not set in the environment"),
    ("STATEFRAME_ROUTE_READ_ENDPOINT_KEY_ENVIRONMENT_VARIABLE=MODEL_API_KEY",
     "STATEFRAME_ROUTE_READ_ENDPOINT_KEY_ENVIRONMENT_VARIABLE=MODEL_API_KEY"),
    ("STATEFRAME_ROUTE_READ_ENDPOINT_KEY_ENVIRONMENT_VARIABLE=s3cr3t-PLACEHOLDER-x!",
     "STATEFRAME_ROUTE_READ_ENDPOINT_KEY_ENVIRONMENT_VARIABLE=***"),
    ("--endpoint-key-environment-variable=sk-live-s3cr3t!", "--endpoint-key-environment-variable=***"),
    ("route read: api_key_env=s3cr3t-PLACEHOLDER!", "route read: api_key_env=***"),
    ("api_key_env=MODEL_API_KEY token=s3cr3t-PLACEHOLDER", "api_key_env=MODEL_API_KEY token=***"),
    ("password=hunter2 user=bob", "password=*** user=bob"),
    ("sig=s3cr3t-PLACEHOLDER", "sig=***"),
    (
        "https://example.invalid/v1?sig=s3cr3t-PLACEHOLDER",
        "https://example.invalid/v1?sig=***",
    ),
    ("max_turns=40 model=qwen3", "max_turns=40 model=qwen3"),
])
def test_reference_names_stay_visible_and_secrets_masked(text, expected):
    assert _redact_text(text) == expected
    assert "s3cr3t" not in _redact_text(text) and "hunter2" not in _redact_text(text)


def test_argument_list_keeps_reference_name_and_unrelated_argument():
    args = ["--api-key-env", "MODEL_API_KEY", "--headers", "Authorization: Bearer s3cr3t-PLACEHOLDER", "unexpected"]
    out = _redact_text(args)
    assert out == "--api-key-env MODEL_API_KEY --headers *** unexpected"


_PUBLIC_CATALOG_ENTRIES = tuple(
    entry for entry in config_cli._catalog()
    if entry.class_ in {"user", "advanced", "experimental"}
    and not _catalog_entry_needs_redaction(entry)
)


@pytest.mark.parametrize("entry", _PUBLIC_CATALOG_ENTRIES, ids=lambda entry: entry.key)
def test_public_catalog_values_scan_embedded_credentials_in_diagnostics_and_specs(entry):
    from stateframe.redaction import redact_output_text, redact_setting_value

    secret = "s3cr3t-PLACEHOLDER"
    embedded = f"operator-choice key={secret}"
    diagnostic = redact_output_text(f"{entry.key}={embedded}")
    spec_value = redact_setting_value(
        embedded, entry.key, entry.env, *entry.old_env, entry.cli, *entry.old_cli,
        value_type=entry.type, catalog_known=True,
    )

    assert secret not in diagnostic
    assert "key=***" in diagnostic
    assert secret not in str(spec_value)
    assert "key=***" in str(spec_value)
    payload = json.dumps({"error": diagnostic, "setting": spec_value})
    assert secret not in payload


def test_public_setting_embedded_credentials_are_redacted_from_run_spec():
    from stateframe.config.resolver import Resolved, run_record

    secret = "s3cr3t-PLACEHOLDER"
    resolved = Resolved(
        {"model": f"operator-choice key={secret}"},
        {"model": "default"},
    )

    record = run_record(resolved, set())

    assert record["values"]["model"] == "[redacted]"
    assert secret not in json.dumps(record)


@pytest.mark.parametrize("model, masked", (
    ("scripted key=s3cr3t-PLACEHOLDER", "scripted key=***"),
    ("sk-s3cr3t-PLACEHOLDER", "***"),
))
def test_public_route_values_are_redacted_before_run_spec_serialization(model, masked):
    from stateframe import routes
    from stateframe.runner import _redacted_route_spec

    secret = "s3cr3t-PLACEHOLDER"
    endpoint = "http://127.0.0.1:8080/v1"
    table = routes.RouteTable(
        roles={"read": {"endpoint": endpoint, "model": model, "api_key_env": "ROUTE_KEY"}},
        sources={"read": {}}, active=True, digest="route-digest",
    )

    spec = _redacted_route_spec(table, verified_models={(endpoint, model, None)})

    assert spec["roles"]["read"]["model"] == masked
    assert table.roles["read"]["model"] == model
    assert secret not in json.dumps(spec)


@pytest.mark.parametrize("command", (
    "pytest --api-key=s3cr3t-PLACEHOLDER",
    "pytest --selector='api_key=s3cr3t-PLACEHOLDER'",
    "pytest --selector='a''p''i''_''k''e''y'=s3cr3t-PLACEHOLDER",
    "pytest --selector=sk-s3cr3t-PLACEHOLDER",
    "node --test --test-name-pattern='token=s3cr3t-PLACEHOLDER'",
    "node --test --test-name-pattern='^token=s3cr3t-PLACEHOLDER$'",
    "node --test --test-name-pattern '^token=ABCdef1234567890$'",
))
def test_public_command_validation_still_rejects_embedded_credentials(command):
    from stateframe.redaction import setting_requires_redaction

    assert setting_requires_redaction(command, "test_command")
