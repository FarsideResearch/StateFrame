"""Best-checkpoint selection for runs that end without a submission seal.

Synthetic run dirs with legacy files_base64 captures and tiny packages. No model calls.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from stateframe import best_checkpoint as bc
from stateframe import test_runners
from stateframe.best_checkpoint import SWITCH

ROOT = Path(__file__).resolve().parents[1]
import sys as _sys  # noqa: E402
_sys.path.insert(0, str(ROOT / "src/stateframe/engine"))

BASE_INIT = "from .models import AccountState\n"
BASE_MODELS = "class AccountState:\n    balance = 0\n"
CLEAN_MODELS = "class AccountState:\n    balance = 5\n"
# Truncated model: drops AccountState and references an undefined name at import time.
TRUNCATED_MODELS = "class Ledger:\n    total = missing_name\n"
SYNTAX_MODELS = "class AccountState(:\n    balance = 0\n"


def _baseline(tmp_path: Path) -> Path:
    root = tmp_path / "baseline"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text(BASE_INIT, encoding="utf-8")
    (root / "pkg" / "models.py").write_text(BASE_MODELS, encoding="utf-8")
    return root


def _run(tmp_path: Path, captures: list[dict[str, str]]) -> Path:
    """One legacy capture per entry, numbered 0001.. in order; each capture is a cumulative state."""
    run = tmp_path / "run"
    folder = run / "worker" / "candidates"
    folder.mkdir(parents=True)
    for number, files in enumerate(captures, start=1):
        record = {"files_base64": {name: base64.b64encode(src.encode()).decode() for name, src in files.items()},
                  "deleted_files": []}
        (folder / f"{number:04d}.json").write_text(json.dumps(record), encoding="utf-8")
    return run


def _capture_models(source: str) -> dict[str, str]:
    return {"pkg/models.py": source}


def test_checkpoint_keeps_configured_pytest_module_with_future_import(tmp_path, monkeypatch):
    baseline = _baseline(tmp_path)
    (baseline / "pytest.ini").write_text(
        "[pytest]\npython_files = check_*.py\npython_functions = verify_*\ntestpaths = pkg\n",
        encoding="utf-8",
    )
    target = "pkg/check_future.py"
    source = "from pkg.models import FutureContract\n\ndef verify_future():\n    assert FutureContract\n"
    latest = {**_capture_models(CLEAN_MODELS), target: source}
    run = _run(tmp_path, [_capture_models(BASE_MODELS), latest])
    read_config = test_runners._pytest_config_options
    reads = []

    def record_config(config):
        reads.append(config)
        return read_config(config)

    monkeypatch.setattr(test_runners, "_pytest_config_options", record_config)
    index, files, report = bc.choose(run, baseline, test_runner=lambda _root: frozenset(), original_tests={})

    assert index == 2
    assert files[target] == source.encode()
    assert report["candidates"][2]["import_error"] is None
    assert reads == [baseline / "pytest.ini"]


@pytest.mark.parametrize("change", ["same-path-lookalike", "candidate-config", "outside-testpaths"])
def test_configured_checkpoint_exemptions_stay_bound_to_baseline_and_candidate_source(tmp_path, change):
    baseline = _baseline(tmp_path)
    (baseline / "pkg" / "checks").mkdir()
    (baseline / "pkg" / "checks" / "__init__.py").touch()
    config = "[pytest]\npython_files = check_*.py\ntestpaths = pkg/checks\n"
    (baseline / "pytest.ini").write_text(config, encoding="utf-8")
    expected_test = "pkg/checks/check_future.py"
    broken_import = "from pkg.models import FutureContract\n"
    source = broken_import + "\ndef test_future():\n    assert FutureContract\n"
    previous = {**_capture_models(CLEAN_MODELS), expected_test: source}
    if change == "same-path-lookalike":
        current = {**previous, expected_test: broken_import}
    elif change == "candidate-config":
        current = {**previous, "pytest.ini": config.replace("pkg/checks", "pkg"),
                   "pkg/check_outside.py": source}
    else:
        current = {**previous, "pkg/check_outside.py": source}
    run = _run(tmp_path, [previous, current])

    index, files, report = bc.choose(run, baseline, test_runner=lambda _root: frozenset())

    assert index == 1
    assert files[expected_test] == source.encode()
    assert "FutureContract" in report["candidates"][2]["import_error"]


def test_checkpoint_scores_existing_product_even_with_new_test_function(tmp_path):
    baseline = _baseline(tmp_path)
    (baseline / "pytest.ini").write_text("[pytest]\npython_files = check_*.py\ntestpaths = pkg\n")
    existing = "pkg/check_runtime.py"
    (baseline / existing).write_text("VALUE = 1\n")
    replacement = "from pkg.models import FutureContract\n\ndef test_future():\n    assert FutureContract\n"
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), {existing: replacement}])

    index, files, report = bc.choose(run, baseline, original_tests={})

    assert index == 1
    assert existing not in files
    assert "FutureContract" in report["candidates"][2]["import_error"]


def test_checkpoint_does_not_trust_external_pytest_configuration_symlink(tmp_path, monkeypatch):
    baseline = _baseline(tmp_path)
    external = tmp_path / "external.ini"
    external.write_text("[pytest]\npython_files = check_*.py\ntestpaths = pkg\n")
    (baseline / "pytest.ini").symlink_to(external)
    source = "from pkg.models import FutureContract\n\ndef test_future():\n    assert FutureContract\n"
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), {"pkg/check_future.py": source}])

    def reject_read(_path):
        pytest.fail("out-of-repository pytest configuration must not be read")

    monkeypatch.setattr(test_runners, "_pytest_config_options", reject_read)
    index, files, report = bc.choose(run, baseline, original_tests={})

    assert index == 1
    assert "pkg/check_future.py" not in files
    assert "FutureContract" in report["candidates"][2]["import_error"]


@pytest.fixture
def switch_on(monkeypatch):
    monkeypatch.setenv(SWITCH, "on")


# (a) RED case mirroring the real failure: last capture truncates models.py and breaks `import pkg`.
def test_truncated_last_capture_loses_to_earlier_clean_capture(tmp_path):
    baseline = _baseline(tmp_path)
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), _capture_models(TRUNCATED_MODELS)])
    assert bc.enabled("on", sealed=False)
    index, files, report = bc.choose(run, baseline)
    assert index == 1
    assert files == {"pkg/models.py": CLEAN_MODELS.encode()}
    assert report["chosen"] == 1
    assert report["candidates"][2]["import_error"] is not None


# (b) Switch off: the predicate is false, and final_candidate still delivers the last capture as today.
def test_switch_off_delivers_last_capture(tmp_path):
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), _capture_models(TRUNCATED_MODELS)])
    assert not bc.enabled(None, sealed=False)
    assert not bc.enabled("off", sealed=False)
    from stateframe.runner import final_candidate

    assert final_candidate(run) == {"pkg/models.py": TRUNCATED_MODELS.encode()}


# (c) Every capture fails parse/import. Updated contract (collection-failure fix): after any edit a
# broken capture is "unscorable" (no evidence), so the newest edited tree is delivered, never the starter.
def test_all_captures_broken_delivers_latest_edit_not_starter(tmp_path):
    baseline = _baseline(tmp_path)
    run = _run(tmp_path, [_capture_models(TRUNCATED_MODELS), _capture_models(SYNTAX_MODELS)])
    index, files, report = bc.choose(run, baseline)
    assert index == 2
    assert files == {"pkg/models.py": SYNTAX_MODELS.encode()}
    assert report["delivery"] == "latest_unscorable_error"


# (d) Two clean captures tie on score: the newer one wins.
def test_tied_clean_captures_prefer_newest(tmp_path):
    baseline = _baseline(tmp_path)
    older = "class AccountState:\n    balance = 1\n"
    newer = "class AccountState:\n    balance = 2\n"
    run = _run(tmp_path, [_capture_models(older), _capture_models(newer)])
    index, files, _ = bc.choose(run, baseline)
    assert index == 2
    assert files == {"pkg/models.py": newer.encode()}


@pytest.mark.parametrize("change", ["rewrite", "delete"])
def test_capture_with_changed_original_test_loses_to_pristine_capture(tmp_path, change):
    baseline = _baseline(tmp_path)
    path = "pkg/models_test.py"
    original = "def test_original():\n    assert False\n"
    (baseline / path).write_text(original)
    older = {**_capture_models(CLEAN_MODELS), path: original}
    newest = {**_capture_models(CLEAN_MODELS), path: "def test_original():\n    assert True\n"}
    run = _run(tmp_path, [older, newest if change == "rewrite" else _capture_models(CLEAN_MODELS)])
    if change == "delete":
        capture = bc.capture_paths(run)[-1]
        record = json.loads(capture.read_text())
        record["deleted_files"] = [path]
        capture.write_text(json.dumps(record))

    index, files, report = bc.choose(run, baseline, protect_tests="all")

    assert index == 1
    assert files[path] == original.encode()
    assert path in report["candidates"][2]["skipped"]


def test_discovered_original_tests_use_streamed_exact_bytes(tmp_path, monkeypatch):
    baseline = _baseline(tmp_path)
    name = "pkg/models_test.py"
    original_path = baseline / name
    test_text = "def test_original():\n    assert True\n"
    original_path.write_bytes(test_text.replace("\n", "\r\n").encode("utf-8"))
    run = _run(tmp_path, [{name: test_text}])
    read_bytes = Path.read_bytes

    def reject_eager_read(path: Path) -> bytes:
        assert path != original_path, "hash the original test without reading it all into memory"
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", reject_eager_read)

    index, files, report = bc.choose(run, baseline, protect_tests="all")

    assert index == 0
    assert files == {}
    assert report["candidates"][1]["skipped"] == f"original tests changed: {name}"


@pytest.mark.parametrize("change", ["rewrite", "delete"])
def test_best_checkpoint_prefers_passing_pinned_original_over_new_tests(tmp_path, change):
    baseline = _baseline(tmp_path)
    path = "pkg/models_test.py"
    original = "def test_original():\n    assert balance == 2\n"
    (baseline / path).write_text(original)
    product = _capture_models("class AccountState:\n    balance = 2\n")
    new_test = "pkg/extra_test.py"
    old = {**product, path: "# retained rewrite\n"}
    newest = {**_capture_models(CLEAN_MODELS), new_test: "def test_new():\n    assert True\n"}
    if change == "rewrite":
        newest[path] = original.replace("== 2", "== 1")
    run = _run(tmp_path, [old, newest])
    if change == "delete":
        capture = bc.capture_paths(run)[-1]
        record = json.loads(capture.read_text())
        record["deleted_files"] = [path]
        capture.write_text(json.dumps(record))

    def passing(root):
        assert (root / path).read_text() == original
        tests = set()
        if "balance = 2" in (root / "pkg/models.py").read_text():
            tests.add(path + "::test_original")
        if (root / new_test).exists():
            tests.add(new_test + "::test_new")
        return frozenset(tests)

    index, files, report = bc.choose(run, baseline, test_runner=passing)

    assert index == 1
    assert files[path] == b"# retained rewrite\n"
    assert report["candidates"][1]["originals_passed"] == 1
    assert report["candidates"][2]["new_tests_passed"] == 1
    assert report["candidates"][2]["skipped"] is None


# (e) A sealed run is never redirected, whatever the switch says.
def test_seal_disables_best_checkpoint_even_when_switch_on():
    assert not bc.enabled("on", sealed=True)
    assert not bc.enabled("on", sealed=True)


# (f) best-checkpoint.json records the chosen index, every score, and the reason.
def test_report_file_lists_chosen_index_and_reason(tmp_path):
    baseline = _baseline(tmp_path)
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), _capture_models(TRUNCATED_MODELS)])
    index, _, report = bc.choose(run, baseline)
    bc.write_report(run, report)
    data = json.loads((run / "best-checkpoint.json").read_text(encoding="utf-8"))
    assert data["chosen"] == index == 1
    assert isinstance(data["reason"], str) and data["reason"]
    assert [row["index"] for row in data["candidates"]] == [0, 1, 2]
    assert all("score" in row for row in data["candidates"])


# (g) A syntax-error capture loses to a clean one, even when it is the newest.
def test_syntax_error_capture_loses_to_clean_capture(tmp_path):
    baseline = _baseline(tmp_path)
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), _capture_models(SYNTAX_MODELS)])
    index, files, report = bc.choose(run, baseline)
    assert index == 1
    assert files == {"pkg/models.py": CLEAN_MODELS.encode()}
    assert report["candidates"][2]["parse_ok"] is False


def test_score_tree_reports_parse_failure_without_importing(tmp_path):
    root = _baseline(tmp_path)
    (root / "pkg" / "models.py").write_text(SYNTAX_MODELS, encoding="utf-8")
    parse_ok, import_error = bc.score_tree(root, ["pkg/models.py"], ("",))
    assert parse_ok is False
    assert import_error is None


def test_score_tree_reports_import_failure_text(tmp_path):
    root = _baseline(tmp_path)
    (root / "pkg" / "models.py").write_text(TRUNCATED_MODELS, encoding="utf-8")
    parse_ok, import_error = bc.score_tree(root, ["pkg/models.py"], ("",))
    assert parse_ok is True
    assert import_error and "missing_name" in import_error


def test_score_tree_clean_tree_passes(tmp_path):
    root = _baseline(tmp_path)
    assert bc.score_tree(root, ["pkg/models.py"], ("",)) == (True, None)


def test_test_runner_prefers_capture_keeping_every_baseline_test(tmp_path):
    """Newest-first test order: the newer capture loses test_b, so the older full keeper is chosen."""
    baseline = _baseline(tmp_path)
    keeps = "class AccountState:\n    balance = 3\n"
    breaks = "class AccountState:\n    balance = 4\n"
    run = _run(tmp_path, [_capture_models(keeps), _capture_models(breaks)])

    def runner(root: Path) -> frozenset[str]:
        source = (root / "pkg" / "models.py").read_text(encoding="utf-8")
        passing = {"test_a", "test_b"}
        if "balance = 4" in source:
            passing.discard("test_b")
        return frozenset(passing)

    index, files, report = bc.choose(run, baseline, test_runner=runner)
    assert index == 1
    assert files == {"pkg/models.py": keeps.encode()}
    assert report["candidates"][1]["tests_kept"] == 2
    assert report["candidates"][2]["tests_kept"] == 1


# (e, at the runner call site) A stored submission keeps the untouched seal path: no selection, no report.
def test_helper_keeps_sealed_path_even_when_switch_on(tmp_path):
    from stateframe import runner

    baseline = _baseline(tmp_path)
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), _capture_models(TRUNCATED_MODELS)])
    lines: list[str] = []
    terminal = {"submission": {"stored": True}}
    files = runner._best_checkpoint_candidate(run, baseline, {"best_checkpoint": "on"}, terminal, lines.append)
    assert files == runner.final_candidate(run)
    assert files == {"pkg/models.py": TRUNCATED_MODELS.encode()}
    assert lines == []
    assert not (run / bc.REPORT_NAME).exists()


def test_helper_switch_on_unsealed_writes_report_and_prints(tmp_path):
    from stateframe import runner

    baseline = _baseline(tmp_path)
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), _capture_models(TRUNCATED_MODELS)])
    lines: list[str] = []
    files = runner._best_checkpoint_candidate(run, baseline, {"best_checkpoint": "on"}, {}, lines.append)
    assert files == {"pkg/models.py": CLEAN_MODELS.encode()}
    data = json.loads((run / bc.REPORT_NAME).read_text(encoding="utf-8"))
    assert data["chosen"] == 1
    assert len(lines) == 1 and lines[0].startswith("best checkpoint: delivering capture 1 of 2")


def _journal(run, *kinds):
    folder = run / "worker" / "measurement-runs" / "j1"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "events.jsonl").write_text(
        "".join(json.dumps({"kind": kind}) + "\n" for kind in kinds), encoding="utf-8")


# A plateau stop delivers the live state: the journaled stop event, not STALLED in general, skips selection.
def test_plateau_stopped_run_delivers_the_live_state_without_selection(tmp_path):
    from stateframe import runner

    baseline = _baseline(tmp_path)
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), _capture_models(TRUNCATED_MODELS)])
    _journal(run, "response_received", "plateau_stop")
    lines: list[str] = []
    terminal = {"result": "STALLED"}
    files = runner._best_checkpoint_candidate(run, baseline, {"best_checkpoint": "on"}, terminal, lines.append)
    assert files == runner.final_candidate(run)
    assert files == {"pkg/models.py": TRUNCATED_MODELS.encode()}
    assert lines == [] and not (run / bc.REPORT_NAME).exists()


def test_other_stalled_runs_still_get_best_checkpoint_selection(tmp_path):
    from stateframe import runner

    baseline = _baseline(tmp_path)
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), _capture_models(TRUNCATED_MODELS)])
    _journal(run, "response_received", "unbounded_no_progress_terminal")
    files = runner._best_checkpoint_candidate(
        run, baseline, {"best_checkpoint": "on"}, {"result": "STALLED"}, [].append)
    assert files == {"pkg/models.py": CLEAN_MODELS.encode()}


def test_plateau_detection_reads_live_and_sealed_journals_and_fails_closed(tmp_path):
    import lzma

    assert bc.plateau_stopped(tmp_path) is False
    run = tmp_path / "r"
    _journal(run, "plateau_window")
    assert bc.plateau_stopped(run) is False
    _journal(run, "plateau_stop")
    assert bc.plateau_stopped(run) is True
    sealed = tmp_path / "s" / "worker" / "measurement-runs" / "j"
    sealed.mkdir(parents=True)
    with lzma.open(sealed / "events.jsonl.xz", "wt", encoding="utf-8") as out:
        out.write(json.dumps({"kind": "plateau_stop"}) + "\n")
    assert bc.plateau_stopped(tmp_path / "s") is True
    (sealed / "events.jsonl.xz").write_bytes(b"not xz")
    assert bc.plateau_stopped(tmp_path / "s") is False


def test_switch_is_host_only_and_resolves_when_set(monkeypatch):
    from stateframe import runner

    monkeypatch.setenv(SWITCH, "on")
    assert SWITCH in runner.HOST_ONLY_SWITCHES
    assert runner.OPT_IN_SWITCHES[SWITCH] == ("on", "off")
    assert runner.resolve_opt_in_switches()[SWITCH] == "on"


# Profile route (measurement runs): the switch comes from the in-tree profile only, not the shell.
def test_profile_switch_is_recorded_on_spec_and_kept_from_engine(tmp_path):
    from types import SimpleNamespace

    from stateframe import runner

    profile = tmp_path / "bc-profile.json"
    profile.write_text(json.dumps({"schema": "stateframe-product-profile/1", "switches": {SWITCH: "on"}}),
                       encoding="utf-8")
    options = SimpleNamespace(profile=str(profile), _configuration=None)
    environment = runner._configured_profile(options)
    assert environment[SWITCH] == "on"
    recorded = runner._pop_best_checkpoint(environment)
    assert recorded == "on"  # becomes spec["best_checkpoint"]
    assert SWITCH not in environment  # the engine environment never carries it


# Baseline (checkpoint 0) gets the same import check as captures. A broken baseline is refused, not assumed clean.
def test_broken_baseline_is_refused_not_assumed_clean(tmp_path):
    baseline = _baseline(tmp_path)
    (baseline / "pkg" / "models.py").write_text(TRUNCATED_MODELS, encoding="utf-8")
    # The baseline is scored only when no capture is clean (it is chosen only then).
    run = _run(tmp_path, [_capture_models(SYNTAX_MODELS)])
    with pytest.raises(bc.BaselineUnclean, match="missing_name"):
        bc.choose(run, baseline)


def test_hook_falls_back_to_last_capture_when_baseline_unclean(tmp_path):
    from stateframe import runner

    baseline = _baseline(tmp_path)
    (baseline / "pkg" / "models.py").write_text(TRUNCATED_MODELS, encoding="utf-8")
    # Every capture is broken, so the (broken) baseline would be chosen: refuse it and keep the last capture.
    run = _run(tmp_path, [_capture_models(SYNTAX_MODELS)])
    lines: list[str] = []
    files = runner._best_checkpoint_candidate(run, baseline, {"best_checkpoint": "on"}, {}, lines.append)
    assert files == {"pkg/models.py": SYNTAX_MODELS.encode()}
    assert any("baseline" in line and "fall" in line for line in lines)


def _e2e_profile(tmp_path):
    document = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_text())
    document["switches"]["STATEFRAME_SPEC_WITNESSES"] = "off"
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(document))
    return path


def test_green_delivery_uses_a_boundary_after_terminal_import(tmp_path):
    from kernel_bridge_evidence import CandidateDelivery

    from stateframe.runner import final_candidate

    root = tmp_path / "workspace"
    root.mkdir()
    product = root / "value.py"
    candidates = tmp_path / "worker" / "candidates"
    row = {"path": product.name, "files": {product.name: {}}, "parent_src": "VALUE = 1\n"}
    delivery = CandidateDelivery(str(candidates), row)
    product.write_text("VALUE = 3\n")
    delivery.remember(root, ("passing-receipt",), 1)
    product.write_text("VALUE = 4\n")
    delivery.capture_latest(root, 1)

    imported_boundary = candidates / "0002.json"
    imported = json.loads((candidates / "0001.json").read_text())
    imported["proposals"] = 2
    imported_boundary.write_text(json.dumps(imported))
    (candidates / "0003.final-import.json").write_text("{}")

    assert delivery.publish(root, 0, accepted=False) == 4
    assert final_candidate(tmp_path)[product.name] == b"VALUE = 3\n"
    assert json.loads(imported_boundary.read_text()) == imported


@pytest.mark.host_sandbox
@pytest.mark.parametrize("protection", ["all", "off"])
def test_e2e_turn_limit_without_done_delivers_best_capture_without_crashing(tmp_path, protection):
    """Live wiring: the shipped default (on) at a turn limit with no done must not crash _execute
    (regression: UnboundLocalError 'original') and must record its choice."""
    import os
    import sys
    from engine_run import run_monitored
    from stateframe.scripted_endpoint import Script, serve

    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg/__init__.py").write_text("from .value import VALUE\n")
    (repo / "pkg/value.py").write_text("VALUE = 1\n")
    (repo / "tests/test_value.py").write_text("from pkg.value import VALUE\ndef test_value():\n    assert VALUE == 3\n")
    step = lambda tool, **arguments: {"tool": tool, "required": True, "arguments": arguments}  # noqa: E731
    steps = [step("str_replace", path="pkg/value.py", old_str="VALUE = 1", new_str="VALUE = 3"),
             step("run_tests", target="tests/test_value.py"),
             step("str_replace", path="pkg/value.py", old_str="VALUE = 3", new_str="VALUE = 4")]
    if protection == "off":
        steps[1:] = [step("read", path="pkg/value.py"), step(
            "shell", command=("printf 'VALUE = 4\\n' > pkg/value.py; "
                              "sed 's/== 3/== 4/' tests/test_value.py > adjusted; "
                              "cat adjusted > tests/test_value.py; rm adjusted"))]
    script = Script({"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"}})
    server = serve(script)
    run = tmp_path / "run"
    try:
        result = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
             "--task", "Set VALUE to three in pkg/value.py. Keep the package importable.",
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", "3",
             # --protect-tests all skips the test-wrong block that used to bind `original`.
             "--protect-tests", protection,
             "--profile", str(_e2e_profile(tmp_path)), "--quiet"],
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, capture_output=True, text=True,
            expected_seconds=240)
    finally:
        server.shutdown()
        server.server_close()
    output = result.stdout + result.stderr
    assert "Traceback" not in output and "UnboundLocalError" not in output, output
    assert json.loads((run / "spec.json").read_text())["best_checkpoint"] == "on"
    report = json.loads((run / "best-checkpoint.json").read_text())
    assert report, output
    assert "+VALUE = 4" not in (run / "final.diff").read_text(), output
    if protection == "off":
        script.assert_consumed()
    from _journal import measurement_events

    assert report["chosen"] < report["last_capture"], report
    events = list(measurement_events(run))
    terminal, = [event for event in events if event["kind"] == "final_product_no_candidate"]
    assert terminal["delivered"] == "last_green"
    assert terminal["receipt_id"] == report["receipt_id"]
    green = next(event for event in events if event["kind"] == "check_receipt"
                 and event.get("outcome") == "PASS" and event["receipt_id"] == report["receipt_id"])
    if protection == "all":
        assert any(event["kind"] == "check_receipt" and event.get("outcome") == "BEHAVIOR_FAIL"
                   and green["sequence"] < event["sequence"] < terminal["sequence"] for event in events)
    assert (run / "workspace/pkg/value.py").read_text() == "VALUE = 3\n"


def test_scoring_stops_at_newest_clean_capture(tmp_path, monkeypatch):
    """0.11.12 e2e: scoring every capture serially doubled a hung-import run's delivery time.
    Without a test runner only the baseline and captures down to the newest clean one are scored."""
    baseline = _baseline(tmp_path)
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS)] * 4 + [_capture_models(TRUNCATED_MODELS)])
    scored: list[str] = []
    real = bc._score

    def counting(tree, changed, roots):
        scored.append(tree.name)
        return real(tree, changed, roots)

    monkeypatch.setattr(bc, "_score", counting)
    index, _, report = bc.choose(run, baseline)
    assert index == 4
    assert scored == ["c5", "c4"]
    skipped = {row["index"]: row["skipped"] for row in report["candidates"]}
    assert skipped[1] == skipped[2] == skipped[3] == "newer clean capture already chosen"
    assert skipped[0] == "baseline not needed: a capture is clean"


def test_scoring_budget_skips_remaining_captures(tmp_path, monkeypatch):
    baseline = _baseline(tmp_path)
    run = _run(tmp_path, [_capture_models(TRUNCATED_MODELS)] * 3)
    monkeypatch.setattr(bc, "SCORE_BUDGET_S", -1)
    index, _, report = bc.choose(run, baseline)
    assert index == 0
    assert all(row["skipped"] for row in report["candidates"][1:])


def test_witness_tests_importing_unbuilt_names_do_not_make_the_product_broken(tmp_path):
    """Model-written tests/_witness/*.py may import names the product does not define yet; they
    must not mark a capture broken (that delivered a near-starter tree on a real run)."""
    baseline = _baseline(tmp_path)
    witness = "from pkg.models import NotBuiltYet\n\ndef test_w():\n    assert NotBuiltYet\n"
    # Importable test packages, as in the real run (tests/__init__.py exists in the task repos).
    newest = {**_capture_models(CLEAN_MODELS), "tests/__init__.py": "", "tests/_witness/__init__.py": "",
              "tests/_witness/test_W_O1.py": witness,
              "tests/test_extra.py": "import pkg.missing_module\n"}
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), newest])
    index, files, _ = bc.choose(run, baseline)
    assert index == 2
    assert "tests/_witness/test_W_O1.py" in files


def test_is_test_path():
    assert bc._is_test_path("tests/_witness/test_W_O1.py")
    assert bc._is_test_path("pkg/tests/helpers.py")
    assert bc._is_test_path("conftest.py") and bc._is_test_path("pkg/foo_test.py")
    assert not bc._is_test_path("pkg/models.py") and not bc._is_test_path("pkg/testament.py")


def _pinned(score):
    def run(tree, strict):
        assert strict
        return score(tree)

    return bc.PinnedChecks(run)


@pytest.mark.parametrize("starter", [SYNTAX_MODELS, TRUNCATED_MODELS], ids=["syntax", "import"])
@pytest.mark.parametrize("reverse", [False, True], ids=["late-regression", "late-repair"])
def test_broken_starter_still_compares_repaired_captures(tmp_path, starter, reverse):
    baseline = _baseline(tmp_path)
    (baseline / "pkg/models.py").write_text(starter)
    test = "test_balance.py"
    (baseline / test).write_text("def test_balance(): pass\n")
    partial = "class AccountState:\n    balance = 1\n"
    versions = [CLEAN_MODELS, partial]
    if reverse:
        versions.reverse()
    run = _run(tmp_path, [_capture_models(value) for value in versions])
    calls = []

    def score(tree):
        value = (tree / "pkg/models.py").read_text()
        calls.append(value)
        return bc.PytestPasses({
            test + "::test_balance": "passed" if value == CLEAN_MODELS else "failed",
        })

    index, files, report = bc.choose(run, baseline, _pinned(score), protect_tests="all")
    assert calls == versions[::-1]
    assert index == (2 if reverse else 1)
    assert files == {"pkg/models.py": CLEAN_MODELS.encode()}
    rows = report["candidates"]
    assert rows[0]["unscorable"] and rows[0]["tests_kept"] is None
    assert rows[0]["parse_error" if starter == SYNTAX_MODELS else "import_error"]
    assert rows[index]["originals_passed"] == 1
    assert rows[index]["tests_kept"] == 0


@pytest.mark.parametrize("score", [None, bc.UNSCORABLE, frozenset(), frozenset({"new.py::test_new"})])
def test_broken_starter_requires_positive_original_evidence(tmp_path, score):
    baseline = _baseline(tmp_path)
    (baseline / "test_balance.py").write_text("def test_balance(): pass\n")
    (baseline / "pkg/models.py").write_text(TRUNCATED_MODELS)
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), _capture_models(SYNTAX_MODELS)])
    with pytest.raises(bc.BaselineUnclean, match="missing_name"):
        bc.choose(run, baseline, _pinned(lambda _root: score), protect_tests="all")


def test_broken_starter_cannot_bypass_pinned_tests(tmp_path):
    baseline = _baseline(tmp_path)
    (baseline / "pkg/models.py").write_text(SYNTAX_MODELS)
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS)])
    with pytest.raises(bc.BaselineUnclean, match="pinned original test snapshot"):
        bc.choose(run, baseline, lambda _root: pytest.fail("runner must not be called"),
                  original_tests={"test_balance.py": "0" * 64})


@pytest.mark.parametrize("latest", ["import", "missing", "collection"])
def test_failed_starter_cannot_displace_a_newer_unscored_edit(tmp_path, latest, monkeypatch):
    monkeypatch.delenv("OPENING_BALANCE", raising=False)
    baseline = _baseline(tmp_path)
    (baseline / "pkg/models.py").write_text(TRUNCATED_MODELS)
    test = "test_balance.py"
    (baseline / test).write_text("def test_balance(): pass\n")
    # Public fixtures can supply initialization absent during a standalone import.
    configured = "import os\nclass AccountState:\n    balance = os.environ['OPENING_BALANCE']\n"
    final = configured if latest == "import" else CLEAN_MODELS
    run = _run(tmp_path, [_capture_models(BASE_MODELS), _capture_models(final)])

    def score(tree):
        if (tree / "pkg/models.py").read_text() == BASE_MODELS:
            return bc.PytestPasses({test + "::test_balance": "passed"})
        assert latest != "import"
        return None if latest == "missing" else bc.UNSCORABLE

    with pytest.raises(bc.BaselineUnclean, match="missing_name"):
        bc.choose(run, baseline, _pinned(score), protect_tests="all")


@pytest.mark.parametrize("older, newer", [
    ({"a": "passed", "b": "passed", "c": "passed", "d": "failed"}, {"a": "passed", "b": "passed"}),
    ({"a": "passed", "b": "passed"}, {"a": "passed", "c": "failed"}),
    ({"a": "passed", "b": "passed"}, {"a": "passed", "b": "skipped"}),
    ({"a": "passed", "b": "passed", "c": "failed"}, {"a": "passed", "b": "failed", "c": "failed"}),
    ({"a": "passed", "b": "skipped"}, {"a": "failed", "b": "failed"}),
])
def test_broken_starter_requires_comparable_full_repair(tmp_path, older, newer):
    baseline = _baseline(tmp_path)
    (baseline / "pkg/models.py").write_text(SYNTAX_MODELS)
    (baseline / "test_balance.py").write_text("def test_balance(): pass\n")
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), _capture_models(BASE_MODELS)])

    def score(tree):
        result = older if (tree / "pkg/models.py").read_text() == CLEAN_MODELS else newer
        return bc.PytestPasses({"test_balance.py::test_" + key: value for key, value in result.items()})

    with pytest.raises(bc.BaselineUnclean):
        bc.choose(run, baseline, _pinned(score), protect_tests="all")


@pytest.mark.parametrize("problem", ["launch", "timeout", "signal", "exit", "interpreter"])
def test_unavailable_import_child_does_not_authorize_comparison(tmp_path, monkeypatch, problem):
    baseline = _baseline(tmp_path)
    (baseline / "test_balance.py").write_text("def test_balance(): pass\n")
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), _capture_models(BASE_MODELS)])
    calls = []

    def unavailable(*args, **kwargs):
        calls.append(True)
        if problem == "launch":
            raise OSError("unavailable")
        if problem == "timeout":
            raise bc.subprocess.TimeoutExpired(args[0], 1)
        code = {"signal": -9, "exit": 1, "interpreter": 2}[problem]
        return bc.subprocess.CompletedProcess(args[0], code, "", "interpreter startup failed")

    monkeypatch.setattr(bc.subprocess, "run", unavailable)
    with pytest.raises(bc.BaselineUnclean):
        bc.choose(run, baseline, _pinned(lambda _tree: pytest.fail("no tests expected")), protect_tests="all")
    assert len(calls) == 1


def test_abnormal_exit_of_imported_module_is_not_an_import_exception(tmp_path):
    baseline = _baseline(tmp_path)
    (baseline / "test_balance.py").write_text("def test_balance(): pass\n")
    (baseline / "pkg/models.py").write_text("raise SystemExit(1)\n")
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS)])
    with pytest.raises(bc.BaselineUnclean):
        bc.choose(run, baseline, _pinned(lambda _tree: pytest.fail("no tests expected")), protect_tests="all")


@pytest.mark.parametrize("stage", ["setup", "teardown", "skip", "assertion"])
def test_broken_starter_compares_only_executed_original_test_calls(tmp_path, stage):
    from hashlib import sha256

    from stateframe import runner

    baseline = _baseline(tmp_path)
    (baseline / "pkg/models.py").write_text(SYNTAX_MODELS)
    test = "test_balance.py"
    source = f"""import pytest
from pkg import AccountState


@pytest.fixture
def balance():
    if AccountState.balance == 0:
        if {stage!r} == "setup":
            raise ValueError("setup")
        if {stage!r} == "skip":
            pytest.skip()
    yield AccountState.balance
    if AccountState.balance == 0 and {stage!r} == "teardown":
        raise ValueError("teardown")


def test_loaded():
    assert AccountState is not None


def test_balance(balance):
    assert {stage!r} != "assertion" or balance == 5
"""
    (baseline / test).write_text(source)
    spec = {"original_test_hashes": {test: sha256(source.encode()).hexdigest()},
            "public_row": {"public_check_paths": [test]}}
    options = runner.RunOptions(repo=baseline, task="", endpoint=None, runner_kind="pytest")
    options._test_python = _sys.executable
    scorer = runner._checkpoint_test_runner(options, spec, check_settings={}, execution_boundary=None)
    assert scorer is not None
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), _capture_models(BASE_MODELS)])
    if stage == "assertion":
        assert bc.choose(run, baseline, scorer, protect_tests="all")[0] == 1
    else:
        with pytest.raises(bc.BaselineUnclean):
            bc.choose(run, baseline, scorer, protect_tests="all")


@pytest.mark.parametrize("middle", ["unavailable", "uncollectable", "parse", "protected", "same", "tie"])
def test_broken_starter_preserves_latest_on_unknown_or_equal_mixed_scores(tmp_path, middle):
    baseline = _baseline(tmp_path)
    (baseline / "pkg/models.py").write_text(SYNTAX_MODELS)
    test = "test_balance.py"
    (baseline / test).write_text("def test_balance(): pass\n")
    intermediate = SYNTAX_MODELS if middle == "parse" else BASE_MODELS + "\n"
    second = _capture_models(intermediate)
    if middle == "protected":
        second[test] = "def test_balance(): assert False\n"
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), second, _capture_models(BASE_MODELS)])

    def score(tree):
        value = (tree / "pkg/models.py").read_text()
        if value == intermediate:
            if middle == "unavailable":
                return None
            if middle == "uncollectable":
                return bc.UNSCORABLE
        green = value == CLEAN_MODELS or middle == "tie"
        return bc.PytestPasses({test + "::test_balance": "passed" if green else "failed"})

    if middle in {"same", "tie"}:
        index, _, _ = bc.choose(run, baseline, _pinned(score), protect_tests="all")
        assert index == (3 if middle == "tie" else 1)
    else:
        with pytest.raises(bc.BaselineUnclean):
            bc.choose(run, baseline, _pinned(score), protect_tests="all")


def test_broken_starter_cannot_spend_an_expired_scoring_budget(tmp_path, monkeypatch):
    baseline = _baseline(tmp_path)
    (baseline / "pkg/models.py").write_text(SYNTAX_MODELS)
    (baseline / "test_balance.py").write_text("def test_balance(): pass\n")
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), _capture_models(BASE_MODELS)])
    monkeypatch.setattr(bc, "SCORE_BUDGET_S", -1)
    with pytest.raises(bc.BaselineUnclean):
        bc.choose(run, baseline, _pinned(lambda _tree: pytest.fail("budget exhausted")), protect_tests="all")


@pytest.mark.parametrize("protection", ["off", "task"])
def test_broken_starter_keeps_existing_fallback_for_editable_tests(tmp_path, protection):
    baseline = _baseline(tmp_path)
    (baseline / "pkg/models.py").write_text(SYNTAX_MODELS)
    test = "test_balance.py"
    (baseline / test).write_text("def test_balance(): pass\n")
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), _capture_models(BASE_MODELS)])
    with pytest.raises(bc.BaselineUnclean):
        bc.choose(run, baseline, _pinned(lambda _tree: pytest.fail("scoring disabled")), protect_tests=protection)


@pytest.mark.parametrize("starter", [SYNTAX_MODELS, BASE_MODELS])
def test_broken_starter_does_not_add_generic_check_invocations(tmp_path, monkeypatch, starter):
    from stateframe import runner

    baseline = _baseline(tmp_path)
    (baseline / "pkg/models.py").write_text(starter)
    (baseline / "test_balance.py").write_text("def test_balance(): pass\n")
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), _capture_models(BASE_MODELS)])
    calls = []

    def check(command, root, **options):
        calls.append(command)
        return {"passed": True}

    monkeypatch.setattr(runner, "run_test_cmd", check)
    options = runner.RunOptions(repo=baseline, task="", endpoint=None,
                                runner_kind="generic", test_cmd="make check")
    options._test_python = _sys.executable
    scorer = runner._checkpoint_test_runner(options, {}, check_settings={}, execution_boundary=None)
    assert scorer is not None
    if starter == SYNTAX_MODELS:
        with pytest.raises(bc.BaselineUnclean):
            bc.choose(run, baseline, scorer, protect_tests="all")
        assert calls == []
    else:
        assert bc.choose(run, baseline, scorer, protect_tests="all")[0] == 2
        assert calls == ["make check"] * 3


def test_broken_starter_without_runner_still_uses_import_scores(tmp_path):
    baseline = _baseline(tmp_path)
    (baseline / "pkg/models.py").write_text(SYNTAX_MODELS)
    (baseline / "test_balance.py").write_text("def test_balance(): pass\n")
    run = _run(tmp_path, [_capture_models(CLEAN_MODELS), _capture_models(BASE_MODELS)])
    assert bc.choose(run, baseline, None, protect_tests="all")[0] == 2


@pytest.mark.parametrize("command, paths, expected", [
    (None, ["test_a.py", "test_b.py"], True),
    ("python -m pytest -q -m integration test_a.py", ["test_a.py", "test_b.py"], False),
    ("python -m pytest -q test_a.py test_b.py", ["test_a.py", "test_b.py"], False),
    (None, ["test_a.py"], False),
    (None, ["test_b.py", "test_a.py"], False),
    (None, ["test_a.py::test_balance"], False),
    (None, [], False),
])
def test_broken_starter_never_substitutes_a_different_check_scope(tmp_path, command, paths, expected):
    from stateframe import runner

    options = runner.RunOptions(repo=tmp_path, task="", endpoint=None, test_cmd=command,
                                check_source="tests", runner_kind="pytest")
    options._test_python = _sys.executable
    spec = {"original_test_hashes": {"test_b.py": "0" * 64, "test_a.py": "1" * 64},
            "public_row": {"public_check_paths": paths}}
    scorer = runner._checkpoint_test_runner(options, spec, check_settings={}, execution_boundary=None)
    assert isinstance(scorer, bc.PinnedChecks) is expected
