import hashlib
import json
import re
import signal
import subprocess
import sys
import threading
import time
import tomllib
from contextlib import suppress
from pathlib import Path

import pytest
from _journal import measurement_events
from fixtures.process_signals import signal_run_owned
from tools.adjacent_release import ADJACENT_RELEASE

from .conftest import ROOT, SLOT_TOKENS, TASK, one_error, successful, write_config
from .test_reference import guide_rows

PRE_CONFIG = (
    "5df660b04c99789341d6e3b1704b05469c685851"  # 0.10.5 release before user configuration
)
OLD_ENV = "STATEFRAME_KEEP_RUN_ENV"
NEW_ENV = "STATEFRAME_KEEP_RUN_ENVIRONMENT"


def read_record(run_dir):
    return json.loads((run_dir / "spec.json").read_bytes())


@pytest.fixture(scope="module")
def pre_config_source(tmp_path_factory):
    return released_source(tmp_path_factory, PRE_CONFIG)


@pytest.fixture(scope="module")
def immediate_parent_source(tmp_path_factory):
    return released_source(tmp_path_factory, "f3bed91130b356e679cfb74bbbd2fe5709b9e9ff")


@pytest.fixture(scope="module")
def adjacent_release_source(tmp_path_factory):
    return released_source(tmp_path_factory, ADJACENT_RELEASE)


def released_source(tmp_path_factory, revision):
    release = tmp_path_factory.mktemp("pre-config-source")
    checkout = subprocess.run(
        ["git", "archive", revision, "src"],
        cwd=ROOT,
        capture_output=True,
        check=True,
        timeout=30,
    )
    subprocess.run(
        ["tar", "-xf", "-", "-C", str(release)],
        input=checkout.stdout,
        check=True,
        timeout=30,
    )
    return release / "src"


def synthetic_run(consumer, model, run_dir, *args, env=None, source=ROOT / "src"):
    model.requests.clear()
    return consumer.run(
        run_dir, model.url, "--shell", "off", *args, env=env, source=source
    )


def test_cli_flag_overrides_environment_and_all_file_layers(consumer, model, tmp_path):
    key = "parallel_max_subframes"
    for path, value in [
        (consumer.user_file, 4),
        (consumer.repo / "stateframe.toml", 5),
        (tmp_path / "explicit.toml", 6),
    ]:
        write_config(path, f"[parallel]\n{key} = {value}\n")
    run_dir = tmp_path / "run"
    env_name = "STATEFRAME_PARALLEL_MAX_SUBFRAMES"
    result = synthetic_run(
        consumer,
        model,
        run_dir,
        "--config",
        tmp_path / "explicit.toml",
        "--parallel-max-subframes",
        "9",
        env={env_name: "7"},
    )
    json.loads(successful(result))
    assert model.requests
    configuration = read_record(run_dir)["configuration"]
    assert configuration["values"][key] == 9
    assert configuration["sources"][key] == "cli"


def test_conflicting_flag_aliases_name_both_in_one_error(consumer, tmp_path):
    result = consumer.run(
        tmp_path / "run",
        "http://127.0.0.1:1/v1",
        "--timeout",
        "12",
        "--run-timeout-seconds",
        "23",
    )
    error = one_error(result)
    assert "--timeout" in error and "--run-timeout-seconds" in error
    assert "conflict" in error.lower()
    assert json.loads(result.stdout)["succeeded"] is False


@pytest.mark.parametrize(
    ("contents", "line", "message"),
    [
        ("[limits\nmax_turns = 3\n", 1, "Expected ']'"),
        ("[limits]\nmax_turns = 3\nmax_turns = 4\n", 3, "duplicate key"),
        (
            "[limits]\nmax_turnz = 3\n",
            2,
            "did you mean max_turns?",
        ),
        ("[limits]\nmax_turns = \"3\"\n", 2, "expected int"),
        (
            "[observability]\ntelemetry_export_timeout_milliseconds = 99\n",
            2,
            "out of range",
        ),
    ],
    ids=(
        "malformed-toml",
        "duplicate-key",
        "nearest-unknown-key",
        "wrong-type",
        "out-of-range",
    ),
)
def test_config_check_reports_one_error_with_file_and_line(
    consumer, tmp_path, contents, line, message
):
    path = write_config(tmp_path / "invalid.toml", contents)

    result = consumer.cli("config", "check", path)

    error = one_error(result)
    assert f"{path}:{line}:" in error
    assert message in error


def test_config_update_preserves_user_lines_byte_for_byte(consumer):
    original_lines = (
        b"# Local settings\r\n"
        b"[limits]\r\n"
        b"max_turns = 4\r\n"
    )
    write_config(consumer.user_file, original_lines)

    result = consumer.cli("config", "update")

    successful(result)
    updated = consumer.user_file.read_bytes()
    cursor = 0
    for line in original_lines.splitlines(keepends=True):
        position = updated.find(line, cursor)
        assert position >= 0, f"updated file lost or changed {line!r}"
        cursor = position + len(line)


def test_config_update_refreshes_reference_and_preserves_valid_user_settings(
    consumer, tmp_path
):
    path = tmp_path / "settings.toml"
    successful(consumer.cli("config", "init", "--path", path))
    reference = path.read_bytes()
    stale_line = next(
        line
        for line in reference.splitlines(keepends=True)
        if line.startswith(b"# parallel_max_subframes =")
    )
    assert reference.count(stale_line) == 1
    user_lines = (
        b"\r\n# Workstation settings\r\n"
        b"[limits]  # Keep this heading\r\n"
        b"  max_turns = 17  # Keep this value\t\r\n"
    )
    write_config(path, reference.replace(stale_line, b"", 1) + user_lines)
    assert stale_line not in path.read_bytes()

    successful(consumer.cli("config", "update", "--path", path))

    updated = path.read_bytes()
    assert updated.startswith(reference)
    assert updated[len(reference) :] == user_lines
    assert updated.count(stale_line) == 1
    assert tomllib.loads(updated.decode("utf-8")) == {"limits": {"max_turns": 17}}
    successful(consumer.cli("config", "update", "--path", path))
    assert path.read_bytes() == updated


def snapshot_sends(consumer, wire, run_dir, source):
    assert wire, "The loopback model received no requests"
    for send, payload in enumerate(wire, 1):
        inspected = consumer.cli(
            "inspect", run_dir, "--send", send, "--bytes", source=source
        )
        successful(inspected)
        # The inspect command may add a trailing display newline.
        assert inspected.stdout in (payload, payload + b"\n")
    journal = (run_dir / "sends.jsonl").read_bytes()
    request_fingerprints = tuple(
        json.loads(line)["request_sha256"] for line in journal.splitlines()
    )
    assert request_fingerprints == tuple(
        hashlib.sha256(send).hexdigest() for send in wire
    )
    journal = re.sub(rb'("seconds"\s*:\s*)[\d.]+', rb"\g<1>0", journal)
    return {
        "wire": wire,
        "journal (excluding elapsed seconds)": journal,
        "request fingerprints": request_fingerprints,
    }


def snapshot_run(consumer, wire, run_dir, source):
    sends = snapshot_sends(consumer, wire, run_dir, source)
    record = read_record(run_dir)
    profile = record["profile"]
    recorded_profile = (record.get("configuration") or {}).get("profile") or {}
    # No-file and pre-config runs record the selected shipped profile by name.
    # Its JSON asset is the profile used by that version of the CLI.
    profile_path = (
        source / "stateframe" / "profiles" / f"{profile}.json"
        if not recorded_profile
        else Path(recorded_profile["path"])
    )
    profile_bytes = profile_path.read_bytes()
    if recorded_profile:
        assert hashlib.sha256(profile_bytes).hexdigest() == recorded_profile["sha256"]
    profile_switches = {
        key: record["environment"][key]
        for key, origin in record["environment_sources"].items()
        if origin == f"profile:{profile}"
    }
    assert profile_switches, "The run recorded no switches from its selected profile"
    return {
        **sends,
        "request archive": (run_dir / "requests.pack.xz").read_bytes(),
        "profile name": profile,
        "profile bytes": profile_bytes,
        "profile switches": profile_switches,
    }


# The settings that this release adds to the hosted profile. Update with each release; empty when it adds none.
ADDED_SETTINGS = {"STATEFRAME_CHECK_VALIDATOR_TIMING", "STATEFRAME_FINISH_PANEL", "STATEFRAME_RECENT_COMMANDS"}


def without_added_settings(current, prior):
    """Both captures without the settings that this release adds. Any other new, missing or changed setting still differs."""
    added = current["profile switches"].keys() - prior["profile switches"].keys()
    assert added == ADDED_SETTINGS
    captures = []
    for capture in (current, prior):
        profile = json.loads(capture["profile bytes"])
        profile["switches"] = {key: value for key, value in profile["switches"].items() if key not in added}
        switches = {key: value for key, value in capture["profile switches"].items() if key not in added}
        captures.append({**capture, "profile bytes": profile, "profile switches": switches})
    return captures


def documented_defaults():
    by_section = {}
    for section, key, _, value, audience in guide_rows():
        if audience in {"user", "advanced", "experimental"} and value != "unset":
            by_section.setdefault(section, {})[key] = value
    return "".join(
        f"[{section}]\n"
        + "".join(f"{key} = {value}\n" for key, value in settings.items())
        for section, settings in by_section.items()
    )


def test_no_file_wire_parity_with_prior_release_empty_file_and_documented_defaults(
    consumer, model, tmp_path, adjacent_release_source
):
    explicit_empty = write_config(tmp_path / "empty.toml", b"")
    defaults = documented_defaults()
    assert tomllib.loads(defaults)["checks"]["protect_tests"] == "off"
    documented = write_config(tmp_path / "documented.toml", defaults)
    run_dir = tmp_path / "current-run"
    scenarios = {
        "no-file": (ROOT / "src", ()),
        "empty": (ROOT / "src", ("--config", explicit_empty)),
        "prior-release": (adjacent_release_source, ()),
        "documented": (ROOT / "src", ("--config", documented)),
    }
    artifacts = {}
    for label, (source, args) in scenarios.items():
        model.requests.clear()
        json.loads(successful(consumer.run(run_dir, model.url, *args, source=source)))
        if label == "documented":
            recorded = read_record(run_dir)["configuration"]
            expected = {
                key: value
                for values in tomllib.loads(defaults).values()
                for key, value in values.items()
            }
            assert {key: recorded["values"][key] for key in expected} == expected
            assert recorded["sources"]["protect_tests"] == "config"
        artifacts[label] = snapshot_run(
            consumer, tuple(model.requests), run_dir, source
        )
        # Reuse the same logical run path so a path in an artifact can't create a false delta.
        run_dir.rename(tmp_path / label)

    baseline = artifacts.pop("no-file")
    switches = artifacts["empty"]["profile switches"]
    artifacts["empty"]["profile switches"] = {
        key: switches[key] for key in baseline["profile switches"] if key in switches
    }
    # Explicit defaults can re-encode switches, such as checkpoint "on" as
    # "save". Compare their recorded effective settings and raw profile bytes.
    del artifacts["documented"]["profile switches"]
    for name, run in artifacts.items():
        reference, compared = without_added_settings(baseline, run) if name == "prior-release" else (baseline, run)
        for kind, value in compared.items():
            # Compare the values themselves so a failure shows the differing bytes.
            assert value == reference[kind], f"{name}: {kind}"


@pytest.mark.parametrize(("env_value", "expected", "origin"), [
    (None, 20000, "config"), (" 18000 ", 18000, "env"),
])
def test_frame_selection_ceiling_reaches_the_runner_and_engine(consumer, model, tmp_path, env_value, expected, origin):
    config = write_config(tmp_path / "operator.toml", "[context]\nframe_selection_ceiling_tokens = 20000\n")
    run_dir = tmp_path / "run"
    carrier = "STATEFRAME_CEILING"
    env = {carrier: env_value} if env_value is not None else None
    args = consumer.run_args(run_dir, model.url, "--shell", "off", "--config", config)
    result = consumer.cli(*(arg for arg in args if arg not in {"--quiet", "--json"}), env=env)

    assert f"prompt budget: {expected:,} tokens; {SLOT_TOKENS:,}-token server slot" in successful(result)
    assert model.requests
    spec = read_record(run_dir)
    assert spec["environment"][carrier] == str(expected)
    assert spec["environment"]["STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS"] == "16000"
    assert spec["configuration"]["sources"]["frame_selection_ceiling_tokens"] == origin
    events = measurement_events(run_dir)
    ceiling = next(event["ceiling_tokens"] for event in events if event.get("kind") == "f4_budget_fit")
    assert ceiling == expected
    budgets = {event["max_prompt_tokens"] for event in events
               if event.get("kind") == "request_budget_final_wire" and "max_prompt_tokens" in event}
    assert budgets == {expected}


def test_legacy_ambient_frame_ceiling_remains_file_free(consumer, model, tmp_path, adjacent_release_source):
    run_dir = tmp_path / "run"
    env = {"STATEFRAME_CEILING": "20000"}
    captures = []
    for name, source in [("parent", adjacent_release_source), ("current", ROOT / "src")]:
        model.requests.clear()
        args = consumer.run_args(run_dir, model.url, "--shell", "off")
        result = consumer.cli(*(arg for arg in args if arg not in {"--quiet", "--json"}), env=env, source=source)
        assert f"prompt budget: 20,000 tokens; {SLOT_TOKENS:,}-token server slot required" in successful(result)
        assert "configuration" not in read_record(run_dir)
        captures.append(snapshot_run(consumer, tuple(model.requests), run_dir, source))
        run_dir.rename(tmp_path / name)
    prior, current = captures
    current, prior = without_added_settings(current, prior)
    assert prior == current


def recorded_fingerprints(run_dir):
    record = read_record(run_dir)
    return {
        "task": record["public_row"]["sha"],
        "engine source": record["engine_source"]["source_hash"],
        "shipped engine": record["engine_source"]["shipped_hash"],
        "skills": record["skills_digest"],
        "custom tools": record["custom_tools_digest"],
    }


def interrupt_active_run(consumer, model, run_dir, *args, env=None, source=ROOT / "src", on_paused=None):
    model.requests.clear()
    model.pause, model.release = threading.Event(), threading.Event()
    command = [sys.executable, "-m", "stateframe",
               *map(str, consumer.run_args(run_dir, model.url, "--shell", "off", "--max-turns", "6", *args))]
    launched = subprocess.Popen(
        command, cwd=consumer.repo, env={**consumer.env, "PYTHONPATH": str(source), **(env or {})},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    deadline = time.monotonic() + 100
    try:
        while not model.pause.wait(0.1):
            if launched.poll() is not None or time.monotonic() >= deadline:
                raise AssertionError("run did not reach the second provider request")
        pending = model.requests[-1]
        if on_paused:
            on_paused()
        signal_run_owned(run_dir, launched, signal.SIGINT, deadline=deadline,
                         what="interrupt during the second provider request")
        stdout, stderr = launched.communicate(timeout=35)
        assert launched.returncode == 130, (stdout.decode(), stderr.decode())
        return pending, stdout, stderr
    finally:
        model.release.set()
        model.pause = None
        if launched.poll() is None:
            with suppress(ProcessLookupError):
                signal_run_owned(run_dir, launched, signal.SIGTERM, deadline=time.monotonic(),
                                 what="stop replay holdout on failure", require_checkpoint_saved=False)
            launched.communicate(timeout=20)


def resume_stopped_run(consumer, model, run_dir, pending, *, source=ROOT / "src"):
    initial = read_record(run_dir)
    identity = initial["run_identity_seed"]
    assert identity
    previous_sends = len(model.requests)
    assert previous_sends > 0
    resumed = consumer.cli("resume", run_dir, "--json", "--quiet", source=source)
    summary = json.loads(successful(resumed))
    assert summary["runtime_outcome"] == "completed", summary
    assert len(model.requests) > previous_sends
    assert model.requests[previous_sends] == pending
    assert summary["resume"]["faithful"] is True
    assert summary["resume"]["divergence"] is None
    assert read_record(run_dir)["run_identity_seed"] == identity
    archived = read_record(run_dir / "attempts" / "1")
    assert archived["run_identity_seed"] == identity
    return summary


def test_legacy_env_warns_once_only_on_stderr_and_matches_new_name(
    consumer, model, tmp_path
):
    captures = {}
    run_dir = tmp_path / "run"
    model.read_first = True
    for name in (OLD_ENV, NEW_ENV):
        pending, stdout, stderr = interrupt_active_run(
            consumer, model, run_dir, "--run-env", env={name: "1"}
        )
        warnings = [
            line for line in stderr.decode().splitlines() if OLD_ENV in line
        ]
        if name == OLD_ENV:
            assert len(warnings) == 1 and NEW_ENV in warnings[0]
        else:
            assert not warnings
        assert OLD_ENV.encode() not in re.findall(rb"STATEFRAME_[A-Z_]+", stdout)
        fingerprints = recorded_fingerprints(run_dir)
        resumed = resume_stopped_run(consumer, model, run_dir, pending)
        assert OLD_ENV.encode() not in re.findall(
            rb"STATEFRAME_[A-Z_]+", json.dumps(resumed).encode()
        )
        assert recorded_fingerprints(run_dir) == fingerprints
        for content in (*model.requests, (run_dir / "sends.jsonl").read_bytes()):
            assert not re.search(rb"\b" + OLD_ENV.encode() + rb"\b", content)
        captures[name] = fingerprints, tuple(model.requests)
        run_dir.rename(tmp_path / name)

    assert captures[OLD_ENV] == captures[NEW_ENV]


@pytest.mark.parametrize("release", ["immediate", "historical"])
def test_pre_config_run_using_legacy_name_preserves_replay_authority(
    consumer, model, tmp_path, pre_config_source, immediate_parent_source, release
):
    run_dir = tmp_path / "legacy-run"
    model.read_first = True
    source = immediate_parent_source if release == "immediate" else pre_config_source
    pending, _, _ = interrupt_active_run(
        consumer,
        model,
        run_dir,
        "--run-env",
        env={OLD_ENV: "1"},
        source=source,
    )
    assert read_record(run_dir)["tool_settings"]["run_env"] is True
    initial_wire = tuple(model.requests)
    if release == "historical":
        # This release continues beside the run; the run itself still resumes on the release that started it.
        continued = json.loads(successful(consumer.cli("resume", run_dir, "--json", "--quiet")))
        assert Path(continued["continued_from"]["run"]) == run_dir
        assert not (run_dir / "attempts").exists()
        resume_stopped_run(consumer, model, run_dir, pending, source=source)
    else:
        resume_stopped_run(consumer, model, run_dir, pending)
    assert (run_dir / "attempts/1/wire/0001.request.json").read_bytes() == initial_wire[0]


def test_resume_reports_changed_file_but_uses_recorded_setting(
    consumer, model, tmp_path
):
    path = write_config(tmp_path / "settings.toml", '[checks]\nprotect_tests = "all"\n')
    run_dir = tmp_path / "run"
    model.read_first = True
    pending, _, _ = interrupt_active_run(
        consumer, model, run_dir, "--config", path,
        on_paused=lambda: write_config(path, '[checks]\nprotect_tests = "task"\n'),
    )
    assert read_record(run_dir)["protect_tests"] == "all"
    assert model.requests

    write_config(path, '[checks]\nprotect_tests = "off"\n')
    # Ensure the changed file would resolve differently in a fresh invocation.
    shown = successful(consumer.cli("config", "show", "--config", path))
    assert re.search(r'^protect_tests = "off"', shown, re.MULTILINE)
    previous_sends = len(model.requests)
    resumed = consumer.cli("resume", run_dir, "--json")
    summary = json.loads(successful(resumed))
    assert len(model.requests) > previous_sends
    assert model.requests[previous_sends] == pending
    assert summary["protect_tests"] == "all"
    report = (resumed.stderr + resumed.stdout).decode()
    assert re.search(r"config[^\n]*chang|chang[^\n]*config", report, re.IGNORECASE), (
        report
    )
    assert str(path) in report
    assert re.search(
        rf"(?im)^configuration file changed: {re.escape(str(path))}\. "
        r"Using the recorded settings\.$",
        report,
    ), report


def test_embedded_run_ignores_user_file_until_opted_in(consumer, model, tmp_path, immediate_parent_source):
    user_config = write_config(consumer.user_file, "[limits]\nmax_turns = @\n")
    script = """
import json
import sys
from pathlib import Path

from stateframe.endpoint import Endpoint
from stateframe.runner import RunOptions, run

url, repo, run_dir, task, read_user, explicit = sys.argv[1:]
config = {}
if read_user != 'parent':
    config.update(config_user=read_user == 'yes', config_path=Path(explicit) if explicit else None)
options = RunOptions(repo=Path(repo), task=task, endpoint=Endpoint(url, 'holdout-model'),
                     run_dir=Path(run_dir), **config)
try:
    result = run(options, printer=lambda *_: None)
except ValueError as exc:
    sys.exit(str(exc))
print(json.dumps(result))
"""

    def library_run(label, read_user, explicit="", source=ROOT / "src"):
        return subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                model.url,
                str(consumer.repo),
                str(tmp_path / label),
                TASK,
                read_user,
                str(explicit),
            ],
            cwd=consumer.repo,
            env={**consumer.env, "PYTHONPATH": str(source)},
            capture_output=True,
            check=False,
            timeout=100,
        )

    # Reject the same opt-in file at both entry points before provider traffic.
    for result in [
        library_run("user", "yes"),
        library_run("explicit", "no", user_config),
    ]:
        error = one_error(result)
        assert f"{user_config}:2" in error
    assert not model.requests

    default = json.loads(successful(library_run("default", "no")))
    assert default["provider_sends"] == len(model.requests) > 0
    model.requests.clear()
    parent = json.loads(successful(library_run("parent", "parent", source=immediate_parent_source)))
    assert parent["provider_sends"] == len(model.requests) > 0
