"""Run the two patch releases' configuration surface through the public entry points."""
import json
import subprocess
import sys

import pytest

from stateframe.engine.kernel_hook_wiring import write_chart_audit_bundle

from .conftest import ROOT, successful, write_config
from .test_runs import read_record


PATCH_OPTIONS = """[model]
reasoning_budget_tokens = 1024

[limits]
inherited_request_timeout_seconds = 45.0
request_timeout_seconds = 40.0
provider_liveness_seconds = 20.0

[context]
expected_output_tokens = 12000
maximum_output_tokens = 24000
minimum_output_tokens = 8000
source_evidence_enabled = true
exact_token_read_recovery = true
reduce_over_budget_read_pages = true
show_related_source_after_stalled_edits = false

[checks]
check_required_file_operations = false
check_visible_acceptance = false
refresh_visible_check_failures = false
audit_chart_captions_each_turn = true

[editing]
track_clause_footnotes = true

[observability]
route_settings_evidence = true
telemetry_phase_spans = true

[experimental]
estimate_planning_evidence_value = true
"""

PATCH_CARRIERS = {
    "REACT_REASONING_BUDGET_TOKENS": "1024",
    "STATEFRAME_PROVIDER_LIVENESS_S": "20.0",
    "STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS": "12000",
    "STATEFRAME_HERO_OUTPUT_TOKENS": "24000",
    "STATEFRAME_HERO_MIN_OUTPUT_TOKENS": "8000",
    "STATEFRAME_HERO_SOURCE_EVIDENCE": "on",
    "STATEFRAME_A9_BYTE_WALL_RECOVERY": "on",
    "STATEFRAME_BYTE_WALL_DEGRADE": "on",
    "STATEFRAME_SIBLING_CUE": "off",
    "STATEFRAME_GREEN_PARTIAL_DONE": "off",
    "STATEFRAME_HONEST_SUBMIT_VISIBLE_GATE": "off",
    "STATEFRAME_VISIBLE_REFRESH": "off",
    "STATEFRAME_PROPOSITION_FOOTNOTES": "on",
    "STATEFRAME_CONFIG_PROVENANCE": "on",
    "STATEFRAME_PLAN_OBSERVATION_VALUE": "on",
}


@pytest.mark.parametrize("entry", ["cli", "embedded"])
@pytest.mark.parametrize("authorize_chart_hook", [False, True], ids=["no-grant", "explicit-hook"])
def test_patch_options_reach_the_engine_child(consumer, model, tmp_path, entry, authorize_chart_hook):
    settings = PATCH_OPTIONS
    expected = PATCH_CARRIERS.copy()
    if authorize_chart_hook:
        settings = settings.replace("source_evidence_enabled = true", "source_evidence_enabled = false")
        expected["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
        hero_limits = {"STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS", "STATEFRAME_HERO_OUTPUT_TOKENS",
                       "STATEFRAME_HERO_MIN_OUTPUT_TOKENS"}
        for name in hero_limits:
            del expected[name]
    config = write_config(tmp_path / "operator.toml", settings)
    run_dir = tmp_path / "patched"
    checked = json.loads(successful(consumer.cli("config", "check", config, "--json")))
    assert checked["valid"] is True

    task = "Read note.txt, then change READY in app.py from False to True."
    (consumer.repo / "app.py").write_text("READY = False\n")
    model.second_action = ("str_replace", {
        "path": "app.py", "old_str": "READY = False", "new_str": "READY = True",
    })
    hook = None
    if authorize_chart_hook:
        bundle = tmp_path / "audit"
        bundle.mkdir()
        (bundle / "caption.txt").write_text("Category A has a value of 4 units.\n")
        (bundle / "rows.json").write_text('[ ["A", 4], ["B", 7] ]\n')
        hook = write_chart_audit_bundle(bundle)
    if entry == "cli":
        result = consumer.run(run_dir, model.url, "--config", config, "--shell", "off", "--max-turns", "5",
                              *(["--hooks", hook] if hook else []), task=task)
    else:
        code = """
import json
import sys
from pathlib import Path
from stateframe.endpoint import Endpoint
from stateframe.engine.kernel_tool_settings import ToolSettings
from stateframe.runner import RunOptions, run

url, repo, task, run_dir, config, hook = sys.argv[1:]
opts = RunOptions(Path(repo), task, Endpoint(url, "holdout-model"), run_dir=Path(run_dir),
                  config_path=Path(config), tool_settings=ToolSettings(shell="off", run_env=False),
                  hooks_files=(Path(hook),) if hook else (), max_turns=5)
print(json.dumps(run(opts, printer=lambda *_: None)))
"""
        result = subprocess.run(
            [sys.executable, "-c", code, model.url, str(consumer.repo), task, str(run_dir), str(config),
             str(hook) if hook else ""],
            cwd=consumer.repo, env={**consumer.env, "PYTHONPATH": str(ROOT / "src")},
            capture_output=True, check=False, timeout=100,
        )
        assert b"--run-env is deprecated" not in result.stderr
    summary = json.loads(successful(result))
    assert summary["provider_sends"] == len(model.requests) > 0
    assert "app.py" in summary["product_files_changed"]
    record = read_record(run_dir)
    environmental = record["environment"]
    assert {name: environmental[name] for name in expected} == expected
    assert 0 < float(environmental["REACT_REQUEST_TIMEOUT_S"]) <= 45
    assert 0 < float(environmental["STATEFRAME_PER_REQUEST_TIMEOUT_S"]) <= 40
    chart_switch = "STATEFRAME_R200_F070_TURN_CAPTIONS_CENTRAL"
    if authorize_chart_hook:
        assert hero_limits.isdisjoint(environmental)
        assert environmental[chart_switch] == "on"
        assert record["environment_sources"][chart_switch] == "configuration:config"
    else:
        assert chart_switch not in environmental
    assert "OTEL_STATEFRAME_PHASE_SPANS" not in environmental

    configuration = record["configuration"]
    assert configuration["values"]["expected_output_tokens"] == 12000
    assert configuration["values"]["audit_chart_captions_each_turn"] is True
    assert configuration["values"]["telemetry_phase_spans"] is True
    assert configuration["sources"]["source_evidence_enabled"] == "config"
    assert record["environment_sources"]["STATEFRAME_CONFIG_PROVENANCE"] == "configuration:config"


def test_phase_span_setting_reaches_the_exporter_with_environment_precedence(consumer, tmp_path):
    from stateframe.otel.config import Settings, operator_settings, resolve

    write_config(consumer.user_file, "[observability]\ntelemetry_phase_spans = true\n")
    root = tmp_path / "experiment"
    root.mkdir()
    environment = consumer.env
    settings = operator_settings(environment, None, root, ())
    assert resolve(Settings(), environment, operator=settings).phase_spans is True

    env_with_override = {**environment, "OTEL_STATEFRAME_PHASE_SPANS": "false"}
    overridden = operator_settings(env_with_override, None, root, ())
    assert resolve(Settings(), env_with_override, operator=overridden).phase_spans is False


def test_run_records_and_consumes_all_seven_resolution_layers(consumer, model, tmp_path):
    write_config(consumer.user_file, '[checks]\nprotect_tests = "task"\n')
    write_config(consumer.repo / "stateframe.toml", "[limits]\nmax_turns = 7\n")
    config = write_config(tmp_path / "operator.toml", '[caching]\nprompt_cache = "off"\n')
    run_dir = tmp_path / "layers"
    result = consumer.run(run_dir, model.url, "--config", config, "--shell", "off",
                          env={"STATEFRAME_HERO_SOURCE_EVIDENCE": "on"})
    summary = json.loads(successful(result))
    assert summary["provider_sends"] == len(model.requests) > 0
    spec = read_record(run_dir)
    config_record = spec["configuration"]
    winners = {
        "telemetry_phase_spans": (False, "default"),
        "expected_output_tokens": (36000, "profile"),
        "protect_tests": ("task", "user"),
        "max_turns": (7, "project"),
        "prompt_cache": ("off", "config"),
        "source_evidence_enabled": (True, "env"),
        "shell": ("off", "cli"),
    }
    assert {key: (config_record["values"][key], config_record["sources"][key]) for key in winners} == winners
    assert spec["tool_settings"]["shell"] == "off"
    assert spec["protect_tests"] == "task" and spec["max_turns"] == 7
    assert spec["environment"]["STATEFRAME_PROMPT_CACHE"] == "off"
