import itertools
import json
import re
import tomllib

import pytest

from .conftest import one_error, setting, successful, write_config

LAYERS = ("env", "explicit", "project", "user")
LAYER_SETS = [
    layers
    for count in range(len(LAYERS) + 1)
    for layers in itertools.combinations(LAYERS, count)
]


@pytest.mark.parametrize(
    "layers", LAYER_SETS, ids=lambda layers: "+".join(layers) or "default"
)
@pytest.mark.parametrize("profile", [False, True], ids=["built-in-default", "profile"])
def test_all_file_and_environment_precedence_combinations(
    consumer, tmp_path, layers, profile
):
    values = {
        "env": 11,
        "explicit": 12,
        "project": 13,
        "user": 14,
        "profile": 17,
        "default": 6,
    }
    files = {
        "user": consumer.user_file,
        "project": consumer.repo / "stateframe.toml",
        "explicit": tmp_path / "explicit.toml",
    }
    profile_setting = ""
    if profile:
        path = tmp_path / "profile.json"
        path.write_text(
            json.dumps(
                {
                    "schema": "stateframe-product-profile/1",
                    "name": "holdout",
                    "id": "holdout",
                    "switches": {
                        "STATEFRAME_PARALLEL_MAX_SUBFRAMES": str(values["profile"])
                    },
                }
            ),
            encoding="utf-8",
        )
        profile_setting = f"[model]\nswitch_profile = {json.dumps(str(path))}\n"

    for layer, path in files.items():
        contents = profile_setting if layer == "user" else ""
        if layer in layers:
            contents += f"[parallel]\nparallel_max_subframes = {values[layer]}\n"
        if contents:
            write_config(path, contents)
    args = ("--config", files["explicit"]) if "explicit" in layers else ()
    env = (
        {"STATEFRAME_PARALLEL_MAX_SUBFRAMES": str(values["env"])}
        if "env" in layers
        else {}
    )
    winner = next(iter(layers), "profile" if profile else "default")
    value, origin = setting(
        successful(consumer.cli("config", "show", *args, env=env)),
        "parallel_max_subframes",
    )
    assert value == values[winner]
    if winner in files:
        label = "config" if winner == "explicit" else winner
        assert str(files[winner]) in origin or label in origin.lower()
    else:
        assert winner in origin.lower()


def test_user_file_overrides_shipped_profile_and_profile_overrides_default_source(
    consumer,
):
    shown = successful(consumer.cli("config", "show"))
    assert setting(shown, "parallel_max_subframes") == (6, "default")
    assert setting(shown, "max_turns") == (0, "profile")

    write_config(consumer.user_file, "[limits]\nmax_turns = 19\n")
    value, origin = setting(successful(consumer.cli("config", "show")), "max_turns")
    assert value == 19
    assert str(consumer.user_file) in origin or "user" in origin.lower()


def test_cli_flag_overrides_every_lower_precedence_layer(consumer, model, tmp_path):
    key = "max_turns"
    parallel_key = "parallel_max_subframes"
    for path, value in [
        (consumer.user_file, 14),
        (consumer.repo / "stateframe.toml", 13),
        (tmp_path / "explicit.toml", 12),
    ]:
        write_config(
            path,
            f"[limits]\n{key} = {value}\n"
            f"[parallel]\n{parallel_key} = {value}\n",
        )
    explicit_path = tmp_path / "explicit.toml"
    run_dir = tmp_path / "run"
    result = consumer.run(
        run_dir,
        model.url,
        "--config",
        explicit_path,
        "--max-turns",
        "15",
        "--parallel-max-subframes",
        "18",
        "--shell",
        "off",
        env={"STATEFRAME_PARALLEL_MAX_SUBFRAMES": "16"},
    )

    successful(result)
    record = json.loads((run_dir / "spec.json").read_bytes())
    assert record["configuration"]["values"][key] == 15
    assert record["configuration"]["sources"][key] == "cli"
    assert record["configuration"]["values"][parallel_key] == 18
    assert record["configuration"]["sources"][parallel_key] == "cli"


def test_cli_flag_overrides_environment_without_config_files(consumer, model, tmp_path):
    assert not consumer.user_file.exists()
    assert not (consumer.repo / "stateframe.toml").exists()
    run_dir = tmp_path / "run"
    result = consumer.run(
        run_dir,
        model.url,
        "--parallel",
        "auto",
        "--shell",
        "off",
        "--parallel-max-subframes",
        "9",
        env={"STATEFRAME_PARALLEL_MAX_SUBFRAMES": "7"},
    )

    successful(result)
    record = json.loads((run_dir / "spec.json").read_bytes())
    assert record["parallel_limits"]["max_units"] == 9


@pytest.mark.parametrize(
    ("body", "line", "key", "diagnostic"),
    [
        ("max_turns = @", 3, "max_turns", r"invalid|syntax|TOML"),
        ("max_turns = 7\nmax_turns = 8", 4, "max_turns", r"duplicate|overwrite|twice"),
        ("max_tunrs = 7", 3, "max_turns", r"unknown.*(?:mean|suggest).*max_turns"),
        ('max_turns = "7"', 3, "max_turns", r"\bint(?:eger)?\b|type"),
        ("max_turns = true", 3, "max_turns", r"\bint(?:eger)?\b|type"),
        ("max_turns = 501", 3, "max_turns", r"range|500"),
        ("max_turns = -1", 3, "max_turns", r"range|at least|minimum"),
    ],
    ids=[
        "malformed",
        "duplicate",
        "nearest",
        "string",
        "boolean",
        "above-max",
        "below-min",
    ],
)
@pytest.mark.parametrize("command", ["check", "show"])
def test_invalid_config_reports_one_located_error(
    consumer, tmp_path, command, body, line, key, diagnostic
):
    path = write_config(
        tmp_path / "settings.toml", f"# User settings\n[limits]\n{body}\n"
    )
    args = (path,) if command == "check" else ("--config", path)
    error = one_error(consumer.cli("config", command, *args))
    assert f"{path}:{line}:" in error
    assert key in error
    assert re.search(diagnostic, error, re.IGNORECASE), error


OLD_ENV = "STATEFRAME_KEEP_RUN_ENV"
NEW_ENV = "STATEFRAME_KEEP_RUN_ENVIRONMENT"


def test_conflicting_env_aliases_name_both_in_one_error(consumer):
    result = consumer.cli("config", "show", env={OLD_ENV: "1", NEW_ENV: "false"})
    error = one_error(result)
    assert OLD_ENV in re.findall(r"STATEFRAME_[A-Z_]+", error)
    assert NEW_ENV in error
    assert "conflict" in error.lower()
    assert not result.stdout


@pytest.mark.parametrize("with_new_name", [False, True], ids=["old-only", "same-value"])
def test_legacy_env_uses_same_precedence_slot(consumer, tmp_path, with_new_name):
    path = write_config(
        tmp_path / "explicit.toml", "[storage]\nkeep_run_environment = false\n"
    )
    env = {OLD_ENV: "1"}
    if with_new_name:
        env[NEW_ENV] = "true"
    result = consumer.cli("config", "show", "--config", path, env=env)
    assert setting(successful(result), "keep_run_environment") == (True, "env")
    warning = result.stderr.decode().strip().splitlines()
    assert len(warning) == 1
    assert set(re.findall(r"STATEFRAME_[A-Z_]+", warning[0])) == {OLD_ENV, NEW_ENV}


def test_legacy_env_warning_stays_off_json_stdout(consumer, model, tmp_path):
    run_dir = tmp_path / "run"
    result = consumer.run(run_dir, model.url, "--shell", "off", env={OLD_ENV: "1"})

    summary = json.loads(successful(result))
    assert isinstance(summary, dict)
    assert OLD_ENV not in result.stdout.decode()
    assert NEW_ENV not in result.stdout.decode()
    warning = result.stderr.decode().strip().splitlines()
    assert len(warning) == 1, warning
    assert OLD_ENV in warning[0] and NEW_ENV in warning[0]


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_update_preserves_user_content_byte_for_byte(consumer, newline):
    original = newline.join(
        [
            b"# Custom settings  ",
            b"[limits]    # workstation\t",
            b"  max_turns\t = 1_2 # caf\xc3\xa9  ",
            b"\t",
            b"[model]",
            b"model = '''my",
            b"local model'''  # keep this comment\t",
            b"",
        ]
    )
    path = write_config(consumer.user_file, original)
    expected = tomllib.loads(original.decode())
    successful(consumer.cli("config", "update"))
    updated = path.read_bytes()
    assert original in updated
    assert updated.count(original) == 1
    assert tomllib.loads(updated.decode()) == expected
    assert re.search(rb"(?m)^#\s*\[parallel\]", updated), "The reference was not added"

    successful(consumer.cli("config", "update"))
    assert path.read_bytes() == updated


def test_update_preserves_user_edits_inside_an_initialized_file(consumer):
    successful(consumer.cli("config", "init"))
    path = consumer.user_file
    template = path.read_bytes()
    heading = b"[limits]  # Laptop settings\t\r\n"
    user_line = b"  max_turns = 1_7  # Keep attempts short\t\r\n"
    edited, headings = re.subn(
        rb"(?m)^#\s*\[limits\][^\n]*\n", lambda _: heading, template
    )
    edited, settings = re.subn(
        rb"(?m)^#\s*max_turns\s*=[^\n]*\n", lambda _: user_line, edited
    )
    assert headings == settings == 1
    write_config(path, edited)

    successful(consumer.cli("config", "update"))
    updated = path.read_bytes()
    assert updated.count(heading) == updated.count(user_line) == 1
    assert tomllib.loads(updated.decode()) == {"limits": {"max_turns": 17}}
