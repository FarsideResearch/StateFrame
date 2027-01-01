"""The disabled startup pilot keeps its modules out of both launch processes."""
from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from textwrap import dedent
from threading import Barrier, Event

import pytest
from _hero_profile import historical_profile_args
from _journal import measurement_events, measurement_journal_paths
from _timeouts import scaled
from engine_run import run_monitored, start_monitored
from fixtures.process_signals import signal_run_owned, wait_for_checkpoint_saved
from kernel_cache_layout_view import FINAL_LAYOUT_NAME
from test_r200_f038_committing_architecture_plan import (
    PUBLIC_RELEASE,
    _assert_wire_equal,
    _wire,
)
from test_r200_f060_read_only_view import (
    LEGACY_SLOT,
    PROFILE,
    _provider,
    _shared_profile,
)
from tools.adjacent_release import ADJACENT_RELEASE, write_shared_profile
from tools.front_door_notice import expected_current_request
from tools.pinned_tree import pinned_tree
from tools.stale_notice import notices_left_out, without_stale_notice

from stateframe import profiles
from stateframe.request_records import list_request_records, read_request_record
from stateframe.scripted_endpoint import Script, serve

ROOT = Path(__file__).resolve().parents[1]
BASE_REVISION = PUBLIC_RELEASE
HISTORICAL_REVISION = "b34f7b667159e6562a774579c65986617b084b41"
# Frozen signed releases for the original startup qualification. The adjacent
# release advances independently with each release cut.
_STARTUP_09_RELEASE = "e7cdad75869097bab22e6c9e38afdf5a63bfe783"
_STARTUP_10_RELEASE = "66c84dee42171992e47d9ad9810ea5e96d8bc530"
_STARTUP_53_RELEASE = "24febe3bbd8f654584f9e2e5058b45597e10500e"
_STARTUP_54_RELEASE = "bb944536076c2210b108eb1d6f94516d48f08ff4"
MODULE_CAPTURE = dedent("""\
    import sys

    def capture(frame, event, arg):
        if event != "call":
            return
        if frame.f_code.co_name == "main" and frame.f_code.co_filename.endswith("/_child.py"):
            sys.modules["threading"].setprofile(capture)
        elif (frame.f_code.co_name == "build_qualified_request"
                and frame.f_globals.get("__name__") == "kernel_final_wire_allocation"):
            sys.setprofile(None)
            sys.modules["threading"].setprofile(None)
            with open({child_path!r}, "x", encoding="utf-8") as output:
                output.write("\\n".join(sorted(sys.modules)))

    sys.setprofile(capture)
""")
CLI_CAPTURE = dedent("""\
    import subprocess
    import sys

    launch = subprocess.Popen

    def capture_child(command, *args, **kwargs):
        if isinstance(command, list) and command[-1] == "stateframe._child":
            command = [*command[:3], {child_code!r} + command[3], command[4]]
        elif isinstance(command, list) and len(command) == 4 and command[2].endswith("/_child.py"):
            bootstrap = (
                "import os, runpy\\n"
                "sys.argv.pop(0)\\n"
                "sys.path[0] = os.path.dirname(sys.argv[0])\\n"
                "runpy.run_path(sys.argv[0], run_name='__main__')"
            )
            command = [*command[:2], "-c", {child_code!r} + bootstrap, *command[2:]]
        else:
            return launch(command, *args, **kwargs)
        with open({parent_path!r}, "w", encoding="utf-8") as output:
            output.write("\\n".join(sorted(sys.modules)))
        return launch(command, *args, **kwargs)

    subprocess.Popen = capture_child
    from stateframe.cli import main
    raise SystemExit(main(sys.argv[1:]))
""")
QUALIFICATION_SETUP = dedent("""\
    import secrets
    import sys
    from types import SimpleNamespace

    from stateframe import runner
    from stateframe.cli import main

    runner.secrets = SimpleNamespace(
        token_hex=lambda size: "0123456789abcdef" * 2 if size == 16 else secrets.token_hex(size),
    )
""")
QUALIFICATION_LAUNCH = QUALIFICATION_SETUP + "raise SystemExit(main(sys.argv[1:]))\n"
ALLOCATION_CAPTURE = dedent("""\
    import sys

    project_task = {project_task!r}

    def capture_allocation(frame, event, record):
        if event == "call" and frame.f_code.co_name == "main" and frame.f_code.co_filename.endswith("/_child.py"):
            sys.modules["threading"].setprofile(capture_allocation)
        elif (event == "return" and project_task is not None
                and frame.f_code.co_name == "task_start"
                and frame.f_globals.get("__name__") == "kernel_v46_mechanism_wiring"):
            runtime = frame.f_locals["runtime"]
            notice = runtime._v46_mechanism_notice
            target = ": goal=" + project_task + "; done="
            assert notice.startswith("[contract] ") and notice.count(target) == 1
            runtime._v46_mechanism_notice = notice.replace(
                target, ": goal=the task above; done=", 1)
        elif (event == "return" and record is not None
                and frame.f_code.co_name == "build_qualified_request"
                and frame.f_globals.get("__name__") == "kernel_final_wire_allocation"):
            import json
            with open({path!r}, "a", encoding="utf-8") as output:
                print(json.dumps([record.request_id, record.allocation.to_document()]), file=output)

    sys.setprofile(capture_allocation)
""")
IMPORT_GUARD = """
import sys

class StartupModuleGuard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {
            "stateframe.send1_probe_cache",
            "stateframe.startup_cache_writes",
            "stateframe.workspace_start_snapshot",
            "kernel_agent_registration",
        }:
            raise AssertionError(f"disabled pilot imported {fullname}")

sys.meta_path.insert(0, StartupModuleGuard())
"""


@pytest.fixture(scope="session")
def release_tree(tmp_path_factory):
    return pinned_tree(BASE_REVISION, tmp_path_factory)


@pytest.fixture
def startup_script():
    return Script({"tokenize": {"mode": "ok"}, "steps": [
        {"tool": "read", "arguments": {"path": "sample.py"}, "repeat": True},
    ]})


@pytest.fixture
def scripted_startup(tmp_path, startup_script):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "sample.py").write_text("def sample():\n    return 42\n", encoding="utf-8")
    with serve(startup_script) as server:
        def start(source, name, mode, *, launcher=("-m", "stateframe"), turns=1, action="run",
                  home=None, extra_env=None, task="Inspect sample.py.", profile_reference=None,
                  profile=None, provider_endpoint=None):
            run = tmp_path / name
            env = {key: value for key, value in os.environ.items()
                   if not key.startswith(("STATEFRAME_", "REACT_", "SF_LAB_"))}
            env.update(PYTHONPATH=str(source / "src"), PATH=os.defpath,
                       STATEFRAME_CHECKPOINT="off",
                       STATEFRAME_HOME=str(home or tmp_path / f"home-{name}"))
            env.update(extra_env or {})
            if mode is not None:
                env["STATEFRAME_SEND1_WAVE4"] = mode
            profile_args = (historical_profile_args(source, profile_reference, env)
                            if profile_reference is not None else [])
            if profile is not None:
                assert profile_reference is not None
                profile_args = ["--profile", str(profile)]
            endpoint = provider_endpoint or f"http://127.0.0.1:{server.server_port}/v1"
            if action in {"run", "launch"}:
                command = [
                    sys.executable, "-B", *launcher, "run", "--repo", str(repo),
                    "--run-dir", str(run), "--task", task,
                    "--profile", "r2hc3", "--endpoint", endpoint, "--model", "scripted",
                    "--test-python", str(Path(sys.executable).resolve()),
                    "--check-cmd", "true", "--max-turns", str(turns),
                    "--keep-checkpoints", "--quiet", *profile_args,
                ]
            elif action == "resume":
                command = [
                    sys.executable, "-B", *launcher, "resume", str(run),
                    "--endpoint", endpoint, "--max-turns", str(turns),
                    "--keep-checkpoints", "--quiet",
                ]
            else:
                raise ValueError(f"unsupported scripted startup action: {action}")
            if action == "launch":
                return start_monitored(command, env=env, cwd=tmp_path, run_dir=run, step=name)
            process = run_monitored(command, env=env, cwd=tmp_path, run_dir=run, step=name)
            if action == "run":
                assert f"{turns:04d}.json" in list_request_records(run), process.stdout + process.stderr
            elif process.returncode != 0:
                raise AssertionError(process.stdout + process.stderr)
            return run

        try:
            yield start
        finally:
            server.shutdown()


_HISTORICAL_STARTUP_DELTA = {
    "CLI": {
        "added": [
            # Configuration catalog resource loading and prompt-cost arithmetic.
            "_decimal", "decimal", "importlib.readers", "importlib.resources",
            "importlib.resources._adapters", "importlib.resources._common",
            "importlib.resources._functional", "importlib.resources._itertools",
            "importlib.resources.abc", "importlib.resources.readers",
            # Sandbox argv bounds and prompt accounting are shared with the standalone engine.
            "kernel_execution_policy", "kernel_prompt_accounting", "numbers",
            # CLI config commands, checkpoint delivery, check protection, and route redaction.
            "stateframe.best_checkpoint", "stateframe.config", "stateframe.config.catalog",
            "stateframe.config.cli", "stateframe.config.names", "stateframe.config.resolver",
            "stateframe.engine.kernel_check_argv", "stateframe.engine.kernel_jit_clauses",
            "stateframe.engine.kernel_mutate_records", "stateframe.engine.kernel_mutate_wire",
            "stateframe.engine.kernel_original_tests", "stateframe.engine.kernel_prompt_accounting",
            "stateframe.engine.kernel_required_tests", "stateframe.redaction",
            "zipfile", "zipfile._path", "zipfile._path.glob",
        ],
        "missing": [],
    },
    "engine": {
        "added": [
            # Standalone bootstrap accounting and liveness now use package-qualified imports.
            "_decimal", "decimal", "engine.kernel_pid_liveness", "engine.kernel_prompt_accounting",
            # Solver startup now prepares read-first design, specification checks and witnesses.
            "kernel_design_call", "kernel_issue_order", "kernel_jit_clauses",
            "kernel_optional_work", "kernel_original_tests", "kernel_plateau_stop",
            "kernel_read_first_phase", "kernel_requirement_recheck", "kernel_spec_done",
            "kernel_spec_first_red", "kernel_spec_obligations", "kernel_testmaker",
            "kernel_testmaker_worker", "kernel_wire_delivery", "kernel_witness_execution",
            # The engine shares host profile and route resolution.
            "stateframe.config", "stateframe.config.resolver", "stateframe.endpoint",
            "stateframe.engine.kernel_prompt_accounting", "stateframe.engine.kernel_route_budget",
            "stateframe.profiles", "stateframe.routes",
        ],
        # 438803d2 removed the never-acting capability-gap features and their readers.
        "missing": ["kernel_gap_failure_cards", "kernel_gap_hypothesis_recovery",
                    "kernel_gap_navigation", "kernel_gap_surface_coverage"],
    },
}

# The .8/.9 boundary: f9a7d547 pins capability probing to the CLI's own source.
# 5e1435a9 adds the engine orphan reaper. ee3ef58b removes the convergence observer.
_V09_STARTUP_DELTA = {
    "CLI": {"added": ["stateframe._own_tree"], "missing": []},
    "engine": {"added": ["orphan_reaper"], "missing": ["kernel_convergence_observer"]},
}

# af573864 defers CLI inspection and edit protocol imports past the startup
# census. Its registered tool schemas, probe cache and snapshot paths are live.
_WAVE4_ENABLED_DELTA = {
    "CLI": {
        "added": ["stateframe.send1_probe_cache", "stateframe.send1_wave4",
                  "stateframe.startup_cache_writes", "stateframe.workspace_start_snapshot"],
        "missing": ["stateframe.inspect_run"],
    },
    "engine": {
        "added": ["kernel_agent_registration", "stateframe.send1_probe_cache", "stateframe.send1_wave4",
                  "stateframe.startup_cache_writes", "stateframe.workspace_start_snapshot"],
        "missing": ["kernel_destructive_edit_guard", "kernel_edit_source_tool"],
    },
}


# The .10 source adds task acceptance (840ced1a) and the scrubbed Git
# environment (37c0cd53), and replaces the design/JIT path (08a4b004, 8aa2640e).
_FOLLOWON_STARTUP_DELTA = {
    "CLI": {
        "added": ["stateframe.engine.kernel_task_acceptance", "stateframe.task_acceptance_host"],
        "missing": [],
    },
    "engine": {
        "added": ["kernel_design_clauses", "kernel_empty_tree", "kernel_git_env"],
        "missing": ["kernel_design_call", "kernel_jit_clauses"],
    },
}
# The older profile additionally resolves TestMaker's design clauses in the CLI.
_HISTORICAL_PROFILE_FOLLOWON_DELTA = {
    **_FOLLOWON_STARTUP_DELTA,
    "CLI": {
        "added": sorted([*_FOLLOWON_STARTUP_DELTA["CLI"]["added"],
                         "stateframe.engine.kernel_design_clauses"]),
        "missing": ["stateframe.engine.kernel_jit_clauses"],
    },
}
# 0.12.54 adds the check for files a test run writes and the runner for async checks.
_V54_STARTUP_DELTA = {
    "CLI": {"added": ["stateframe.check_writes"], "missing": []},
    "engine": {"added": ["kernel_coroutine_checks"], "missing": []},
}
# The done gate asks kernel_finish_panel which failures hold a finish, and the function that adds failing
# checks to a request asks both modules for their blocks. Both load with the settings off and then do nothing.
_FINISH_PANEL_STARTUP_DELTA = {
    "engine": {"added": ["kernel_finish_panel", "kernel_recent_commands"], "missing": []},
}
# A release's own profile also writes checks, and the module that writes them loads their reviewer.
_FINISH_PANEL_RELEASE_PROFILE_DELTA = {
    "engine": {"added": ["kernel_finish_panel", "kernel_recent_commands", "kernel_red_review"], "missing": []},
}
_FINISH_PANEL_SOURCE = "src/stateframe/engine/kernel_finish_panel.py"
_STARTUP_TASK = "Inspect sample.py."


def _startup_revisions(adjacent):
    """Keep the signed .53/.54 boundary when the adjacent pin advances. Run each tree once."""
    revisions = {"frozen-53": _STARTUP_53_RELEASE, "frozen-54": _STARTUP_54_RELEASE}
    if adjacent != _STARTUP_54_RELEASE:
        revisions["adjacent"] = adjacent
    return revisions


def _recent_trees(tmp_path_factory):
    trees = {name: pinned_tree(revision, tmp_path_factory)
             for name, revision in _startup_revisions(ADJACENT_RELEASE).items()}
    trees["current"] = ROOT
    return trees


def _recent_startup_deltas(trees, finish_panel=_FINISH_PANEL_STARTUP_DELTA):
    deltas = {pair: _V54_STARTUP_DELTA if pair == ("frozen-53", "frozen-54") else {}
              for pair in pairwise(trees)}
    if isinstance(trees, dict):
        # The step between releases that brings the finish panel, wherever the adjacent pin stands.
        for first, second in deltas:
            if (trees[second] / _FINISH_PANEL_SOURCE).is_file() and not (trees[first] / _FINISH_PANEL_SOURCE).is_file():
                deltas[first, second] = finish_panel
    return deltas


@pytest.mark.parametrize("released", [False, True], ids=["before_release", "after_release"])
def test_the_finish_panel_modules_are_declared_at_the_step_that_adds_them(tmp_path, released):
    trees = {name: tmp_path / name for name in ("frozen-53", "frozen-54", "adjacent", "current")}
    for name in ("adjacent", "current") if released else ("current",):
        source = trees[name] / _FINISH_PANEL_SOURCE
        source.parent.mkdir(parents=True)
        source.write_text("")
    step = ("frozen-54", "adjacent") if released else ("adjacent", "current")
    assert _recent_startup_deltas(trees) == {
        ("frozen-53", "frozen-54"): _V54_STARTUP_DELTA, ("frozen-54", "adjacent"): {},
        ("adjacent", "current"): {}, step: _FINISH_PANEL_STARTUP_DELTA}


def test_startup_additions_stay_at_the_signed_54_boundary():
    pinned = _startup_revisions(_STARTUP_54_RELEASE)
    assert list(pinned.values()) == [_STARTUP_53_RELEASE, _STARTUP_54_RELEASE]
    expected = {("frozen-53", "frozen-54"): _V54_STARTUP_DELTA}
    assert _recent_startup_deltas((*pinned, "current")) == {
        **expected, ("frozen-54", "current"): {},
    }
    later = _startup_revisions("later-release")
    assert list(later.values()) == [*pinned.values(), "later-release"]
    assert _recent_startup_deltas((*later, "current")) == {
        **expected, ("frozen-54", "adjacent"): {}, ("adjacent", "current"): {},
    }


def _module_delta(earlier, later):
    return {
        process: {"added": sorted(set(later[process]) - set(before)),
                  "missing": sorted(set(before) - set(later[process]))}
        for process, before in earlier.items() if later[process] != before
    }


def _startup_inventory(source, name, mode, profile, reference, scripted_startup, startup_script, tmp_path):
    parent = tmp_path / f"{name}-parent.txt"
    child = tmp_path / f"{name}-child.txt"
    launcher = CLI_CAPTURE.format(parent_path=str(parent),
                                  child_code=MODULE_CAPTURE.format(child_path=str(child)))
    before = len(startup_script.request_bytes)
    run = scripted_startup(source, name, mode, launcher=("-c", launcher), task=_STARTUP_TASK,
                           profile_reference=reference, profile=profile)
    inbound = startup_script.request_bytes[before:]
    assert len(inbound) == 1, name
    _assert_wire_equal(inbound, _wire(run), step=f"{name}: archived startup request")
    provider = run / "provider"
    provider.mkdir()
    (provider / "0001.request.json").write_bytes(inbound[0])
    spec = json.loads((run / "spec.json").read_bytes())
    assert Path(spec["engine_dir"]).resolve() == (source / "src/stateframe/engine").resolve()
    [send] = [json.loads(row) for row in (run / "sends.jsonl").read_bytes().splitlines()]
    summary = json.loads((run / "summary.json").read_bytes())
    assert send["send"] == summary["provider_sends"] == 1
    assert send["request_sha256"] == hashlib.sha256(inbound[0]).hexdigest()
    assert (summary["engine_result"], summary["exit_code"]) == ("RESPONSE_BUDGET_EXHAUSTED", 1)
    assert summary["tests_before"]["passed"] is True and summary["files_changed"] == []
    assert (spec.get("send1_wave4") is True) == (mode == "on"), name
    assert (run / "parent-start.json").is_file() == (mode == "on"), name
    result = {"CLI": parent.read_text().splitlines(), "engine": child.read_text().splitlines()}
    assert "stateframe.cli" in result["CLI"] and "kernel_final_wire_allocation" in result["engine"]
    if mode != "on":
        pilot_modules = {module for delta in _WAVE4_ENABLED_DELTA.values() for module in delta["added"]}
        assert all(pilot_modules.isdisjoint(entries) for entries in result.values()), (name, result)
    return result, inbound


@pytest.mark.host_sandbox
@pytest.mark.parametrize("mode", [None, "off"], ids=["unset", "off"])
def test_disabled_cli_startup_module_set_matches_release(
    release_tree, scripted_startup, startup_script, tmp_path, tmp_path_factory, mode,
):
    historical = pinned_tree(HISTORICAL_REVISION, tmp_path_factory)
    frozen09 = pinned_tree(_STARTUP_09_RELEASE, tmp_path_factory)
    frozen10 = pinned_tree(_STARTUP_10_RELEASE, tmp_path_factory)
    recent = _recent_trees(tmp_path_factory)
    shared = write_shared_profile(historical, tmp_path / "startup-shared-profile.json",
                                  release_tree, frozen09, frozen10, *recent.values())
    inventories = {}
    wires = {}
    failures = {}
    pilots = {"public": release_tree, "frozen-09": frozen09, "frozen-10": frozen10, **recent}
    cases = [
        ("historical", historical, mode, historical / PROFILE),
        ("historical-shared", historical, mode, shared),
    ]
    for name, tree in pilots.items():
        cases.append((name, tree, mode, shared))
        cases.append((f"{name}-enabled", tree, "on", shared))
    for name, tree, value, profile in cases:
        try:
            inventories[name], wires[name] = _startup_inventory(
                tree, name, value, profile, historical, scripted_startup, startup_script, tmp_path,
            )
        except (AssertionError, OSError, pytest.fail.Exception) as error:
            failures[name] = str(error)
    assert not failures, json.dumps(failures, indent=2)

    pairs = {
        ("historical", "historical-shared"): {},
        ("historical-shared", "public"): _HISTORICAL_STARTUP_DELTA,
        ("public", "frozen-09"): _V09_STARTUP_DELTA,
        ("public-enabled", "frozen-09-enabled"): _V09_STARTUP_DELTA,
        ("frozen-09", "frozen-10"): _HISTORICAL_PROFILE_FOLLOWON_DELTA,
        ("frozen-09-enabled", "frozen-10-enabled"): _HISTORICAL_PROFILE_FOLLOWON_DELTA,
    }
    for (first, second), expected in _recent_startup_deltas(recent).items():
        pairs[first, second] = expected
        pairs[f"{first}-enabled", f"{second}-enabled"] = expected
    for name in pilots:
        pairs[name, f"{name}-enabled"] = _WAVE4_ENABLED_DELTA
    comparisons = {f"{a}/{b}": _module_delta(inventories[a], inventories[b]) for a, b in pairs}
    comparisons["historical/current"] = _module_delta(inventories["historical"], inventories["current"])
    (tmp_path / "startup-inventory.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
    assert {f"{a}/{b}": comparisons[f"{a}/{b}"] for a, b in pairs} == {
        f"{a}/{b}": expected for (a, b), expected in pairs.items()
    }, json.dumps(comparisons, indent=2)

    _assert_wire_equal(wires["historical"], wires["historical-shared"], step="historical original/shared profile")
    for name in pilots:
        _assert_wire_equal(wires[name], wires[f"{name}-enabled"], step=f"{name} disabled/enabled startup")
    projected = [expected_current_request(body, _STARTUP_TASK) for body in wires["public"]]
    assert projected != wires["public"]
    _assert_wire_equal(projected, wires["frozen-09"], step="signed public .8/frozen .9 startup")
    _assert_wire_equal(wires["frozen-09"], wires["frozen-10"], step="frozen .9/frozen .10 startup")
    for first, second in pairwise(("frozen-10", *recent)):
        _assert_wire_equal(wires[first], wires[second], step=f"{first}/{second} shared profile startup")


@pytest.mark.host_sandbox
@pytest.mark.parametrize("mode", [None, "off"], ids=["unset", "off"])
def test_disabled_cli_startup_module_set_with_release_profile(
    release_tree, scripted_startup, startup_script, tmp_path, tmp_path_factory, mode,
):
    frozen09 = pinned_tree(_STARTUP_09_RELEASE, tmp_path_factory)
    frozen10 = pinned_tree(_STARTUP_10_RELEASE, tmp_path_factory)
    recent = _recent_trees(tmp_path_factory)
    # Since 0.12.53 no release calls a passing result for the current files stale.
    truthful = without_stale_notice(frozen10, tmp_path / "frozen-10-truthful-tree")
    inventories = {}
    wires = {}
    for name, tree in (("release", release_tree), ("frozen-09", frozen09), ("frozen-10", frozen10),
                       ("truthful", truthful), *recent.items()):
        inventories[name], wires[name] = _startup_inventory(
            tree, name, mode, None, release_tree, scripted_startup, startup_script, tmp_path,
        )
    assert _module_delta(inventories["release"], inventories["frozen-09"]) == _V09_STARTUP_DELTA
    assert _module_delta(inventories["frozen-09"], inventories["frozen-10"]) == _FOLLOWON_STARTUP_DELTA
    for (first, second), expected in _recent_startup_deltas(recent, _FINISH_PANEL_RELEASE_PROFILE_DELTA).items():
        assert _module_delta(inventories[first], inventories[second]) == expected, (first, second)
    projected = [expected_current_request(body, _STARTUP_TASK, allow_check_receipt_prefix=True)
                 for body in wires["release"]]
    assert projected != wires["release"]
    _assert_wire_equal(projected, wires["frozen-09"], step="release profile signed .8/frozen .9 startup")
    _assert_wire_equal(wires["frozen-09"], wires["frozen-10"], step="release profile frozen .9/frozen .10 startup")
    assert notices_left_out(truthful) and wires["truthful"] != wires["frozen-10"]
    for first, second in pairwise(("truthful", *recent)):
        _assert_wire_equal(wires[first], wires[second], step=f"{first}/{second} release profile startup")


def test_release_profile_notice_projection_keeps_receipt_and_tail_bytes():
    receipt = "Receipt " + "b" * 20 + " records test_subprocess_completed/PASS for sha256:" + "a" * 64
    receipt += "; cite this receipt for that observation, not as proof of other requirements.\n\n"
    menu = ("[host] Available now: done().\n"
            "[host] Calling done now captures and submits the current candidate, then ends the run. "
            "Readiness, certification, evidence currency, open items, counterexamples, coverage, and catalog status "
            "are recorded as labels for the grader.")
    contract = f"\n\n[contract] ASK_ONE: goal={_STARTUP_TASK}; done=target exists: sample.py; assumption=previous"
    host = menu + contract
    message = {"role": "user", "content": receipt + host}
    quoted = {"role": "user", "content": "Unrelated user text.\n\n" + receipt + host}
    tool = {"role": "tool", "content": receipt + host}
    wrong_receipt = {"role": "user", "content": receipt.replace("/PASS", "/FAIL") + host}

    def encode(*messages):
        return json.dumps({"model": "scripted", "messages": messages, "seed": 71}).encode("utf-8")

    raw = encode(message, quoted, tool, wrong_receipt)
    expected = encode({**message, "content": receipt + host.replace(_STARTUP_TASK, "the task above")},
                      quoted, tool, wrong_receipt)
    assert expected_current_request(raw, _STARTUP_TASK) == raw
    assert expected_current_request(raw, _STARTUP_TASK, allow_check_receipt_prefix=True) == expected

    for changed in (
        raw.replace(b"Receipt " + b"b" * 20, b"Receipt " + b"9" * 20, 1),
        raw.replace(b"assumption=previous", b"assumption=altered", 1),
    ):
        projected = expected_current_request(changed, _STARTUP_TASK, allow_check_receipt_prefix=True)
        with pytest.raises(pytest.fail.Exception, match="receipt-bearing notice"):
            _assert_wire_equal([expected], [projected], step="receipt-bearing notice")

    for unrelated in (
        menu + "\n\nUnrelated paragraph quoting the contract below." + contract,
        menu + contract.replace("ASK_ONE", "INVENTED_VERDICT"),
        menu + contract.replace(_STARTUP_TASK, "Unrelated task") + contract,
    ):
        unrelated_wire = encode({"role": "user", "content": receipt + unrelated})
        assert expected_current_request(unrelated_wire, _STARTUP_TASK, allow_check_receipt_prefix=True) == unrelated_wire

    with pytest.raises(AssertionError, match="ambiguous host notices"):
        expected_current_request(encode(message, message), _STARTUP_TASK, allow_check_receipt_prefix=True)


def _allocation_digest_at_prefit_limit(document, journal_digest, *, initial, frozen,
                                       require_prefit_limit):
    from kernel_frame_request_allocation import (
        canonical_allocation_bytes,
        frame_request_allocation_digest,
    )

    payload = dict(document)
    digest = payload.pop("digest")
    assert frame_request_allocation_digest(canonical_allocation_bytes(payload)) == digest == journal_digest
    capacity = payload["capacity"]
    assert capacity["byte_ceiling"] == frozen
    assert initial <= frozen
    if require_prefit_limit:
        assert frozen == initial
    payload["capacity"] = {**capacity, "byte_ceiling": initial}
    return frame_request_allocation_digest(canonical_allocation_bytes(payload))


def test_allocation_byte_ceiling_alignment_requires_verified_input():
    from kernel_frame_request_allocation import (
        canonical_allocation_bytes,
        frame_request_allocation_digest,
    )

    def document(limit):
        payload = {"capacity": {"byte_ceiling": limit}, "source": "receipt"}
        return {**payload, "digest": frame_request_allocation_digest(canonical_allocation_bytes(payload))}

    old, current = document(200), document(100)
    assert _allocation_digest_at_prefit_limit(
        old, old["digest"], initial=100, frozen=200, require_prefit_limit=False) == current["digest"]
    with pytest.raises(AssertionError):
        _allocation_digest_at_prefit_limit(
            {**old, "source": "stale"}, old["digest"], initial=100, frozen=200,
            require_prefit_limit=False)
    with pytest.raises(AssertionError):
        _allocation_digest_at_prefit_limit(
            old, old["digest"], initial=100, frozen=200, require_prefit_limit=True)


def qualification_records(run, allocations_path, *, require_prefit_limit):
    assert len(measurement_journal_paths(run)) == 1
    selected_kinds = {
        "qualified_request_sealed", "framefit5_provider_boundary_checked", "working_set_prepared",
        "request_source_final_wire", "read_reuse_visibility_checked", "wire_truth_checked",
        "action_receipt", "action_receipt_amended", "native_batch_call_receipt", "read_repeat_assessed",
    }
    # Verdict-fact deduplication changes journal positions and position-derived IDs.
    envelope = {"event_id", "sequence", "previous_hash", "record_hash", "timestamp_ns"}
    events = list(measurement_events(run))
    allocations = dict(map(json.loads, allocations_path.read_text().splitlines()))
    initial_limits = {}
    frozen_proofs = {}
    for row in events:
        if row["kind"] != "request_budget_final_wire" or row["status"] != "READY":
            continue
        if row.get("phase") == "frozen_transport_revalidation":
            frozen_proofs[(row["request_id"], row["body_sha256"])] = row
        elif row.get("phase") is None:
            initial_limits.setdefault(row["request_id"], row["max_request_bytes"])
    wire_sizes = {}
    for path in (run / "wire").glob("*.request.json"):
        body = path.read_bytes()
        wire_sizes["sha256:" + hashlib.sha256(body).hexdigest()] = len(body)

    event_counts = {}
    event_positions = {}
    for event in events:
        kind = event["kind"]
        event_counts[kind] = event_counts.get(kind, 0) + 1
        if isinstance(event.get("event_id"), str):
            event_positions[event["event_id"]] = f"{kind}:{event_counts[kind]}"
    records = []
    for row in events:
        if row["kind"] not in selected_kinds:
            continue
        record = {key: value for key, value in row.items() if key not in envelope}
        if record["kind"] == "qualified_request_sealed":
            request_id = record["request_id"]
            body_digest = record["body_sha256"]
            proof = frozen_proofs[(request_id, body_digest)]
            assert wire_sizes[body_digest] == proof["request_bytes"] <= proof["max_request_bytes"]
            record["allocation_digest"] = _allocation_digest_at_prefit_limit(
                allocations[request_id], record["allocation_digest"],
                initial=initial_limits[request_id], frozen=proof["max_request_bytes"],
                require_prefit_limit=require_prefit_limit,
            )
        if record["kind"] == "working_set_prepared":
            record.pop("assignment_digest", None)  # hashes read-capture IDs derived from journal positions
        if "receipt" in record:
            record["receipt"].pop("ts", None)
            reference = record["receipt"].get("continuation_dispatch_ref")
            if isinstance(reference, str):
                record["receipt"]["continuation_dispatch_ref"] = event_positions.get(reference, reference)
        if record["kind"] == "native_batch_call_receipt":
            reference = record.get("origin_response_event_id")
            if isinstance(reference, str):
                record["origin_response_event_id"] = event_positions.get(reference, reference)
        records.append(record)
    assert sum(row["kind"] == "qualified_request_sealed" for row in records) == 2
    assert any(row["kind"] == "action_receipt_amended" for row in records)
    return json.dumps(records, sort_keys=True, indent=1).encode()


@pytest.mark.host_sandbox
def test_disabled_qualification_and_receipts_match_release(release_tree, scripted_startup, tmp_path):
    def capture(source, label, *, stable_tool_head, final_cache_layout):
        allocations = tmp_path / f"{label}-allocations.jsonl"
        launcher = QUALIFICATION_SETUP + CLI_CAPTURE.format(
            parent_path=str(tmp_path / f"{label}-modules.txt"),
            child_code=ALLOCATION_CAPTURE.format(path=str(allocations), project_task=None),
        )
        run = scripted_startup(source, "qualification", "off", launcher=("-c", launcher), turns=2,
                               task="the task above", profile_reference=release_tree,
                               extra_env={"STATEFRAME_STABLE_TOOL_HEAD": stable_tool_head,
                                          "STATEFRAME_FINAL_CACHE_LAYOUT": final_cache_layout})
        # The 0.12.8 release and the current engine both freeze the byte ceiling above the pre-fit
        # limit, so the digest is aligned at the pre-fit limit on both sides.
        return run, qualification_records(run, allocations, require_prefit_limit=False)

    released = without_stale_notice(release_tree, tmp_path / "released-tree")
    run, release = capture(released, "release", stable_tool_head="on", final_cache_layout="on")
    assert notices_left_out(released), "the released engine no longer writes the stale notice here"
    release_run = tmp_path / "release"
    run.rename(release_run)
    current_run, current = capture(ROOT, "current", stable_tool_head="on", final_cache_layout="on")
    assert current == release
    release_wire = sorted((release_run / "wire").glob("*.request.json"))
    current_wire = sorted((current_run / "wire").glob("*.request.json"))
    assert [path.name for path in release_wire] == [path.name for path in current_wire]
    assert len(release_wire) == 2
    for expected, actual in zip(release_wire, current_wire, strict=True):
        assert actual.read_bytes() == expected.read_bytes(), actual.name


@pytest.mark.host_sandbox
def test_disabled_qualification_and_receipts_match_historical_and_adjacent_releases(
    release_tree, scripted_startup, tmp_path, tmp_path_factory,
):
    historical = pinned_tree(HISTORICAL_REVISION, tmp_path_factory)
    adjacent = pinned_tree(ADJACENT_RELEASE, tmp_path_factory)
    shared = _shared_profile(historical, release_tree, tmp_path / "shared-profile.json")
    task = "Inspect the sample."
    steps = [{"tool": "read", "arguments": {"path": "sample.py"}, "repeat": True}]
    traces = {}
    with _provider(steps, tmp_path / "provider", slot=LEGACY_SLOT) as (script, raw, endpoint, reset):
        for label, tree, profile in (
            ("historical", historical, historical / PROFILE),
            ("historical-shared", historical, shared),
            ("public", release_tree, shared),
            ("public-projected", release_tree, shared),
            ("adjacent", adjacent, shared),
            ("current", ROOT, shared),
        ):
            # The original scripted startup advertised capacity through /props alone.
            script.slots.clear()
            allocations = tmp_path / f"{label}-allocations.jsonl"
            # Apply 62fb5c54 before released allocation and receipt generation.
            # The standalone public arm authenticates the exact projection below.
            project_task = task if label == "public-projected" else None
            launcher = QUALIFICATION_SETUP + CLI_CAPTURE.format(
                parent_path=str(tmp_path / f"{label}-modules.txt"),
                child_code=ALLOCATION_CAPTURE.format(path=str(allocations), project_task=project_task),
            )
            run = scripted_startup(
                tree, "qualification", "off", launcher=("-c", launcher), turns=2,
                task=task, profile_reference=historical, profile=profile, provider_endpoint=endpoint,
                extra_env={"STATEFRAME_STABLE_TOOL_HEAD": "on", "STATEFRAME_FINAL_CACHE_LAYOUT": "on"},
            )
            script.assert_consumed()
            assert len(raw) == 2
            assert [path.name for path in sorted((run / "wire").glob("*.request.json"))] == [
                "0001.request.json", "0002.request.json"]
            _assert_wire_equal(raw, _wire(run), step=f"{label} archived wire")
            records = qualification_records(run, allocations, require_prefit_limit=tree == adjacent)
            traces[label] = list(raw), records
            (tmp_path / f"{label}-qualification.json").write_bytes(records)
            run.rename(tmp_path / label)
            reset()
    historical_wire, historical_records = traces["historical"]
    _assert_wire_equal(historical_wire, traces["historical-shared"][0], step="historical original/shared profile")
    assert historical_records == traces["historical-shared"][1]
    public_wire, _ = traces["public"]
    projected_wire, projected_records = traces["public-projected"]
    adjacent_wire, adjacent_records = traces["adjacent"]
    current_wire, current_records = traces["current"]
    expected_wire = [expected_current_request(body, task) for body in public_wire]
    assert expected_wire[0] != public_wire[0] and expected_wire[1] == public_wire[1]
    _assert_wire_equal(expected_wire, projected_wire, step="0.12.8 authorized task wording")
    _assert_wire_equal(projected_wire, adjacent_wire, step="0.12.8 projected/0.12.9 shared profile")
    assert adjacent_records == projected_records
    _assert_wire_equal(adjacent_wire, current_wire, step="0.12.9/0.12.10 shared profile")
    assert current_records == adjacent_records
    receipt_kinds = {"action_receipt", "action_receipt_amended", "native_batch_call_receipt"}
    assert ([row for row in json.loads(historical_records) if row["kind"] in receipt_kinds]
            == [row for row in json.loads(current_records) if row["kind"] in receipt_kinds])


@pytest.mark.host_sandbox
@pytest.mark.parametrize("layout", ["off", "on"])
def test_shipped_layout_and_startup_switch_keep_host_marker_out_of_wire(
        scripted_startup, startup_script, tmp_path, layout):
    bodies = []
    for mode in ("off", "on"):
        marker = f"PRIVATE-HOST-STARTUP-{mode.upper()}-9DEC3A"
        home = tmp_path / marker
        run = scripted_startup(
            ROOT, "matrix", mode, launcher=("-c", QUALIFICATION_LAUNCH), turns=2, home=home,
            extra_env={"STATEFRAME_FINAL_CACHE_LAYOUT": layout, "STATEFRAME_PAGE_LOG": "off"},
        )
        spec = json.loads((run / "spec.json").read_bytes())
        assert spec["profile"] == profiles.LOCAL
        assert spec["environment"]["STATEFRAME_HOME"] == str(home)
        assert spec["environment"]["STATEFRAME_FINAL_CACHE_LAYOUT"] == layout
        assert "STATEFRAME_SEND1_WAVE4" not in spec["environment"]
        assert (spec.get("send1_wave4") is True) == (mode == "on")
        assert (run / "parent-start.json").is_file() == (mode == "on")

        sends = [json.loads(row) for row in (run / "sends.jsonl").read_bytes().splitlines()]
        assert [row["send"] for row in sends] == [1, 2]
        wire = [(run / "wire" / f"{send:04d}.request.json").read_bytes() for send in (1, 2)]
        assert all(b"PRIVATE-HOST-STARTUP-" not in body for body in wire)
        requests = [json.loads(body) for body in wire]
        assert len(startup_script.requests) == 2 * (len(bodies) + 1)
        assert requests == startup_script.requests[-2:]
        assert [body["messages"][-1].get("name") for body in requests] == [
            FINAL_LAYOUT_NAME if layout == "on" else None,
        ] * 2
        bodies.append(wire)
        run.rename(tmp_path / mode)
    assert bodies[0] == bodies[1]


@pytest.mark.host_sandbox
def test_two_engines_can_reach_first_send_with_one_startup_store(
        scripted_startup, startup_script, tmp_path, monkeypatch):
    arrive = Barrier(2, timeout=scaled(45))
    next_call = startup_script.next_call

    def accept_together(offered):
        arrive.wait()
        return next_call(offered)

    monkeypatch.setattr(startup_script, "next_call", accept_together)
    home = tmp_path / "shared-home"
    tasks = ["Inspect sample.py for ALPHA.", "Inspect sample.py for BRAVO."]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(scripted_startup, ROOT, f"parallel-{index}", "on", home=home, task=task)
                   for index, task in enumerate(tasks)]
        runs = {future.result(): task for future, task in zip(futures, tasks, strict=True)}

    assert len(startup_script.requests) == 2
    engine_pids = {(run / ".engine.lock").read_text().splitlines()[0] for run in runs}
    assert len(engine_pids) == 2
    for run, task in runs.items():
        spec = json.loads((run / "spec.json").read_bytes())
        assert spec["environment"]["STATEFRAME_HOME"] == str(home)
        assert (run / "parent-start.json").is_file()
        body = (run / "wire/0001.request.json").read_bytes()
        assert task.encode() in body
        assert all(other.encode() not in body for other in tasks if other != task)
        sends = [json.loads(row) for row in (run / "sends.jsonl").read_bytes().splitlines()]
        assert [row["send"] for row in sends] == [1]


def test_disabled_tokenizer_skips_parallel_schema_work_and_unpinned_capability_lookup(
        tmp_path, monkeypatch):
    from kernel_agent_schemas import prepare_schema_measurement
    from kernel_request_diet import RequestTokenMeter

    monkeypatch.setenv("STATEFRAME_SEND1_WAVE4", "off")
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path))

    def unexpected(*args, **kwargs):
        pytest.fail("disabled pilot ran a speculative tokenizer check")

    monkeypatch.setattr(RequestTokenMeter, "overlap_http_counts", unexpected)
    monkeypatch.setattr(RequestTokenMeter, "_tokenizer_capability_proven", unexpected)
    count = prepare_schema_measurement(tokenizer=lambda _text: 2)
    assert count()["shell"] == {"tokens": 2, "method": "tokenize"}
    meter = RequestTokenMeter(endpoint="http://127.0.0.1:1/v1")
    assert meter._persistent_count_slot("identity", "content") is None


def test_disabled_path_listing_does_not_build_an_inventory_key(tmp_path, monkeypatch):
    from stateframe import shell_host

    executable = tmp_path / "example-tool"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setenv("STATEFRAME_SEND1_WAVE4", "off")
    monkeypatch.setenv("PATH", str(tmp_path))

    def unexpected(_inputs):
        pytest.fail("path listing constructed a fingerprint with the pilot disabled")

    monkeypatch.setattr(shell_host, "path_authority_fingerprint", unexpected)
    directories, roots = shell_host.path_authority()
    assert directories == [str(tmp_path)]
    assert str(executable) in roots


def test_disabled_bootstrap_uses_release_environment_installer(tmp_path, monkeypatch):
    from stateframe import _child

    class Installed(Exception):
        pass

    spec = {"environment": {}}
    (tmp_path / "spec.json").write_text(json.dumps(spec), encoding="utf-8")

    def install(recorded_spec):
        assert recorded_spec == spec
        raise Installed

    monkeypatch.setenv("STATEFRAME_SEND1_WAVE4", "off")
    monkeypatch.setattr(_child, "watch_parent", lambda: None)
    monkeypatch.setattr(_child, "hold_engine_lock", lambda _run: None)
    monkeypatch.setattr(_child, "_runner_home_identity_pin", lambda: None)
    monkeypatch.setattr(_child, "install_environment", install)
    with pytest.raises(Installed):
        _child.main(["_child.py", str(tmp_path)])


@pytest.mark.host_sandbox
def test_disabled_launch_uses_no_pilot_modules_and_matches_enabled_wire(tmp_path):
    launcher = tmp_path / "launch.py"
    launcher.write_text(
        "import os, subprocess, sys\n"
        f"guard = {IMPORT_GUARD!r}\n"
        "if os.environ['STATEFRAME_SEND1_WAVE4'] == 'off':\n"
        "    exec(guard)\n"
        "    launch = subprocess.Popen\n"
        "    def guarded_launch(command, *args, **kwargs):\n"
        "        if isinstance(command, list) and command[-1] == 'stateframe._child':\n"
        "            command = [*command[:3], guard + '\\n' + command[3], command[4]]\n"
        "        elif isinstance(command, list) and len(command) == 4 and command[2].endswith('/_child.py'):\n"
        "            bootstrap = guard + '\\nimport os, runpy\\n'\n"
        "            bootstrap += 'sys.argv.pop(0); sys.path[0] = os.path.dirname(sys.argv[0]); runpy.run_path(sys.argv[0], run_name=\"__main__\")'\n"
        "            command = [*command[:2], '-c', bootstrap, *command[2:]]\n"
        "        return launch(command, *args, **kwargs)\n"
        "    subprocess.Popen = guarded_launch\n"
        "from stateframe.cli import main\n"
        "raise SystemExit(main(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "sample.py").write_text("def sample():\n    return 42\n", encoding="utf-8")
    script = Script({"tokenize": {"mode": "ok"}, "steps": [
        {"tool": "read", "arguments": {"path": "sample.py"}, "repeat": True},
    ]})
    results = []
    python = str(Path(sys.executable).resolve())
    with serve(script) as server:
        try:
            for mode in ("off", "on"):
                run = tmp_path / mode
                home = tmp_path / f"home-{mode}"
                env = {key: value for key, value in os.environ.items()
                       if not key.startswith(("STATEFRAME_", "REACT_"))}
                env.update(PYTHONPATH=str(ROOT / "src"), PATH=os.defpath,
                           STATEFRAME_SEND1_WAVE4=mode, STATEFRAME_CHECKPOINT="off",
                           STATEFRAME_HOME=str(home))
                command = [sys.executable, str(launcher), "run", "--repo", str(repo),
                           "--run-dir", str(run), "--task", "Inspect sample.py.",
                           "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
                           "--model", "scripted", "--test-python", python,
                           "--check-cmd", "true", "--max-turns", "1", "--quiet"]
                process = run_monitored(command, env=env, run_dir=run,
                                        step=f"scripted startup with pilot {mode}")
                assert "0001.json" in list_request_records(run), process.stdout + process.stderr
                spec = json.loads((run / "spec.json").read_text())
                assert "STATEFRAME_SEND1_WAVE4" not in spec["environment"]
                if mode == "off":
                    assert "send1_wave4" not in spec
                    assert not (home / "startup-probes-v1").exists()
                    assert not (run / "parent-start.json").exists()
                else:
                    assert spec["send1_wave4"] is True
                results.append((read_request_record(run, "0001.json"), (run / "wire/0001.request.json").read_bytes()))
        finally:
            server.shutdown()
    assert results[0] == results[1]


@pytest.mark.host_sandbox
def test_wave4_checkpoint_saves_and_resumes_from_serialized_state(
        scripted_startup, startup_script, monkeypatch, tmp_path):
    # Hold a live request after a checkpoint is published, then resume that same
    # interrupted attempt from the checkpoint.
    next_call = startup_script.next_call
    run = tmp_path / "wave4-checkpoint"
    checkpoint_events = run / "checkpoints" / "events.jsonl"
    in_flight = Event()
    release_response = Event()

    def hold_third_response(offered):
        result = next_call(offered)
        if len(startup_script.requests) == 3:
            in_flight.set()
            if not release_response.wait(120):
                raise TimeoutError("the test did not release the third scripted response")
        return result

    monkeypatch.setattr(startup_script, "next_call", hold_third_response)
    process = scripted_startup(
        ROOT, "wave4-checkpoint", "on", action="launch", turns=0,
        extra_env={"STATEFRAME_CHECKPOINT": "on"},
        task="Inspect sample.py and report its value.",
    )
    try:
        assert in_flight.wait(120), "the scripted third request did not become in flight"
        assert (run / "requests" / "0003.json").is_file()
        wait_for_checkpoint_saved(
            run, deadline=time.monotonic() + 120, what="wave-4 checkpoint regression",
            process=process,
        )
        signal_run_owned(
            run, process, signal.SIGKILL, deadline=time.monotonic(),
            what="wave-4 checkpoint regression", require_checkpoint_saved=False, group=True,
        )
    finally:
        if process.poll() is None:
            try:
                signal_run_owned(
                    run, process, signal.SIGKILL, deadline=time.monotonic(),
                    what="wave-4 checkpoint test cleanup", require_checkpoint_saved=False, group=True,
                )
            except ProcessLookupError:
                pass  # the runner exited between poll() and identity verification
        process.wait(timeout=30)
        release_response.set()
        process.close()

    rows = [json.loads(line) for line in checkpoint_events.read_text().splitlines()]
    assert any(row.get("event") == "checkpoint_saved" for row in rows), rows
    assert not any(row.get("event") == "checkpoint_disabled" for row in rows), rows

    resume_next_call = startup_script.next_call

    def finish_resumed_run(offered):
        if len(startup_script.requests) >= 4:
            return {"tool": "done", "arguments": {"summary": "sample() returns 42."}}
        return resume_next_call(offered)

    monkeypatch.setattr(startup_script, "next_call", finish_resumed_run)
    scripted_startup(
        ROOT, "wave4-checkpoint", "on", action="resume", turns=0,
        extra_env={"STATEFRAME_CHECKPOINT": "on"},
    )
    rows = [json.loads(line) for line in checkpoint_events.read_text().splitlines()]
    assert any(row.get("event") == "checkpoint_restored" for row in rows), rows
    assert not any(row.get("event") == "checkpoint_restore_refused" for row in rows), rows
