import json
import re

import pytest

from .conftest import ROOT, one_error, setting, successful, write_config

CATALOG = ROOT / "src/stateframe/config/catalog.json"
GUIDE = ROOT / "docs/guide/configuration.md"


def project_unsafe_settings():
    sections = re.findall(
        r"(?m)^`\[([^]]+)\]`\.",
        GUIDE.read_text(encoding="utf-8").split("## Settings reference", 1)[1],
    )
    entries = json.loads(CATALOG.read_text(encoding="utf-8"))
    return tuple(
        (sections[row["section"] - 1], row)
        for row in entries
        if not row["project_safe"]
    )


def toml_literal(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(toml_literal(item) for item in value) + "]"
    if isinstance(value, dict):
        fields = (f"{toml_literal(key)} = {toml_literal(item)}" for key, item in value.items())
        return "{ " + ", ".join(fields) + " }"
    return repr(value)


def project_unsafe_value(row):
    default = row["default"]
    if default is not None:
        return default
    choices = row["choices"]
    if isinstance(choices, dict):
        return choices.get("min", 0)
    if choices:
        return choices[0]
    return {
        "bool": False,
        "env": "HOLDOUT_TOKEN",
        "float": 0.5,
        "int": 1,
        "list[str]": ["holdout"],
        "str": "holdout",
    }[row["type"]]


PROJECT_UNSAFE = project_unsafe_settings()

PROJECT_GRANTS = [
    ("model", "endpoint", '"http://127.0.0.1:1/v1"', r"server|prompt|operator"),
    (
        "model",
        "endpoint_key_environment_variable",
        '"HOLDOUT_TOKEN"',
        r"credential|auth",
    ),
    ("security", "allow_remote_endpoint", "true", r"local machine|remote|network"),
    ("tools", "shell_network", '"full"', r"operator|network"),
    ("tools", "shell", '"unrestricted"', r"operator|shell access"),
    ("tools", "hooks", '["hooks.json"]', r"operator|lifecycle"),
    ("tools", "tool_servers", '["tools.json"]', r"operator|tool server"),
    ("tools", "mutations", '"authored"', r"operator|extension|mutation"),
    ("editing", "mutation_write", '["../outside.txt"]', r"write|edit|operator"),
    (
        "observability",
        "telemetry_endpoint",
        '"http://127.0.0.1:1"',
        r"telemetry|operator",
    ),
    ("checks", "protect_tests", '"off"', r"test.*protect|operator"),
]


@pytest.mark.parametrize(
    ("section", "key", "value", "reason"),
    PROJECT_GRANTS,
    ids=[row[1] for row in PROJECT_GRANTS],
)
def test_project_file_refuses_operator_settings_with_a_reason(
    consumer, section, key, value, reason
):
    # HOLDOUT RED: Remote endpoints, authored mutations, and external write grants lack refusal reasons.
    path = write_config(
        consumer.repo / "stateframe.toml", f"[{section}]\n{key} = {value}\n"
    )
    for args in [("check", path), ("show",)]:
        error = one_error(consumer.cli("config", *args))
        assert f"{path}:2" in error and key in error
        refusal = re.search(
            r"forbidden|refused|unavailable|not allowed", error, re.IGNORECASE
        )
        assert refusal, error
        assert re.search(reason, error[refusal.end() :], re.IGNORECASE), error


def test_project_file_refuses_every_non_project_safe_key_with_a_reason(
    consumer, monkeypatch
):
    assert any(
        section == "model" and row["key"] == "routes"
        for section, row in PROJECT_UNSAFE
    )
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    from stateframe.config.resolver import ConfigError, resolve

    path = consumer.repo / "stateframe.toml"
    for section, row in PROJECT_UNSAFE:
        literal = toml_literal(project_unsafe_value(row))
        write_config(path, f"[{section}]\n{row['key']} = {literal}\n")
        with pytest.raises(ConfigError) as caught:
            resolve({}, {}, consumer.repo, consumer.home, None, library=True)

        if row["class"] == "internal":
            expected = (
                f"{path}:2: {row['key']}: internal settings cannot be set "
                "in configuration files"
            )
        else:
            reason = row["reason"] or "requires operator configuration"
            expected = (
                f"{path}:2: {row['key']}: forbidden in project configuration ({reason})"
            )
        assert str(caught.value) == expected


@pytest.mark.parametrize("location", ["user", "explicit"])
@pytest.mark.parametrize(
    ("key", "value", "default"),
    [
        ("shell", '"unrestricted"', "standard"),
        ("shell_network", '"full"', "loopback"),
        ("web", "true", False),
        ("shell_sandbox", '"off"', "on"),
        ("shell_allow", '["echo"]', []),
        ("shell_read", '["/tmp"]', []),
        ("container_is_sandbox", "true", None),
    ],
    ids=["shell", "network", "web", "sandbox", "allowlist", "read-scope", "container"],
)
def test_operator_files_cannot_create_command_line_grants(
    consumer, tmp_path, location, key, value, default
):
    path = consumer.user_file if location == "user" else tmp_path / "settings.toml"
    write_config(path, f"[tools]\n{key} = {value}\n")
    args = () if location == "user" else ("--config", path)
    result = consumer.cli("config", "show", *args)
    if result.returncode != 0 or key == "container_is_sandbox":
        error = one_error(result)
        assert f"{path}:2" in error and key in error
        assert re.search(
            r"grant|command.line|internal|forbidden", error, re.IGNORECASE
        ), error
    else:
        assert setting(successful(result), key)[0] == default


@pytest.mark.parametrize("location", ["user", "explicit"])
@pytest.mark.parametrize(
    ("key", "value"),
    [("shell", '"unrestricted"'), ("shell_network", '"full"')],
    ids=["shell", "network"],
)
def test_run_cannot_grant_shell_or_network_from_an_operator_file(
    consumer, model, tmp_path, location, key, value
):
    path = consumer.user_file if location == "user" else tmp_path / "settings.toml"
    write_config(path, f"[tools]\n{key} = {value}\n")
    args = () if location == "user" else ("--config", path)
    run_dir = tmp_path / "run"
    result = consumer.run(run_dir, model.url, *args)

    if result.returncode:
        error = one_error(result)
        assert str(path) in error and key in error
        assert re.search(r"command.line|grant|forbidden", error, re.IGNORECASE), error
        assert not model.requests, "The rejected grant reached the model"
    else:
        summary = json.loads(successful(result))
        assert summary["succeeded"] and model.requests
        tools = json.loads((run_dir / "tool-settings.json").read_bytes())
        assert tools["shell"] == "standard"
        assert tools["shell_network"] == "loopback"


def test_container_boundary_flag_does_not_authorize_sandbox_off_in_file(
    consumer, tmp_path
):
    path = write_config(tmp_path / "settings.toml", '[tools]\nshell_sandbox = "off"\n')
    result = consumer.run(
        tmp_path / "run",
        "http://127.0.0.1:1/v1",
        "--config",
        path,
        "--container-is-sandbox",
    )
    error = one_error(result)
    assert f"{path}:2" in error and "shell_sandbox" in error
    assert re.search(r"command.line|grant", error, re.IGNORECASE), error


def test_private_user_file_can_restrict_tools(consumer):
    write_config(
        consumer.user_file,
        '[tools]\nshell = "off"\nshell_network = "none"\n'
        "shell_ask = true\nweb = false\n",
    )
    output = successful(consumer.cli("config", "show"))
    for key, value in {
        "shell": "off",
        "shell_network": "none",
        "shell_ask": True,
        "web": False,
        "shell_sandbox": "on",
    }.items():
        assert setting(output, key)[0] == value


def test_world_readable_user_file_is_rejected(consumer):
    # HOLDOUT RED: The user resolver loads a config file readable by other accounts.
    path = write_config(consumer.user_file, "[limits]\nmax_turns = 17\n")
    path.chmod(0o644)
    error = one_error(consumer.cli("config", "show"))
    assert str(path) in error
    assert re.search(r"permission|private|mode", error, re.IGNORECASE), error
