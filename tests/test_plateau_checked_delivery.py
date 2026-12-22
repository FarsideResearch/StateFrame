"""Host-only checked partial delivery regressions; no providers or pytest subprocesses."""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from stateframe import cli, delivery_verification, outcomes, runner, workcopy
from stateframe.endpoint import Endpoint
from stateframe.engine import (
    kernel_checkpoint,
    kernel_plateau_stop,
    kernel_request_auth_identity,
)
from stateframe.engine.kernel_plateau_stop import TERMINAL_REASON_CODE

START = "VALUE = 0\n"
SELECTED = "VALUE = 1\n"
TEST_PATH = "tests/test_value.py"
TEST_SOURCE = """from value import VALUE

def test_preserved():
    assert VALUE >= 0

def test_repaired():
    assert VALUE == 1
"""

# A real OS child publishes the same envelope shape as _child.py. Deliberately
# keep this fixture independent of providers, shell commands and credentials.
CHILD = r"""
import json
import os
from pathlib import Path
import signal
import sys
import time

path = Path(sys.argv[1]) / 'engine-result.json'
config = json.loads(sys.argv[2])
if config['write']:
    os.umask(0o077)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(config['receipt'])
    path.chmod(config['mode'])
for event in config['events']:
    print('[sf] ' + json.dumps({'kind': 'engine_end', 'result': event}), flush=True)
if config['hang']:
    time.sleep(10)
if config['kill']:
    os.kill(os.getpid(), signal.SIGKILL)
sys.exit(config['exit'])
"""

# Exercise both original test functions using ordinary Python, emit a synthetic
# pytest-shaped inventory and pass it to the real host ledger/verification.
CHECK = r"""
import json
import runpy

ns = runpy.run_path('tests/test_value.py')
observed = {}
for name in ('test_preserved', 'test_repaired'):
    try:
        ns[name]()
    except AssertionError:
        result = 'failed'
    else:
        result = 'passed'
    observed['tests/test_value.py::' + name] = result
print(json.dumps(observed))
"""


def terminal(reason: str | None = TERMINAL_REASON_CODE, *, result: str = "STALLED", **fields: object) -> dict:
    payload = {"result": result, "done_facts": {"unresolved_gating_items": 1}, **fields}
    if reason is not None:
        payload["reason_code"] = reason
    return payload


def envelope(result: dict, status: int = 0) -> str:
    return json.dumps({"result": result, "exit_status": status, "seconds": 0.01})


def child_configuration(result: dict, **overrides: object) -> dict:
    return {"receipt": envelope(result), "write": True, "mode": 0o600,
            "events": [result["result"]], "hang": False, "kill": False, "exit": 0, **overrides}


def write_private(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(text)


def synthetic_child(run: Path, configuration: dict):
    return [sys.executable, "-B", "-c", CHILD, str(run), json.dumps(configuration)], run


def options_for(root: Path, protect: str = "all") -> runner.RunOptions:
    return runner.RunOptions(
        repo=root, task="Update synthetic value.",
        endpoint=Endpoint("http://127.0.0.1:9/v1", "synthetic", None, 1),
        runner_kind="pytest", protect_tests=protect, test_cmd=f"python -m pytest -q {TEST_PATH}",
        check_source="explicit", in_place=True, keep_checkpoints=True, keep_run_env=True,
        no_project_hooks=True,
    )


def spec_for(root: Path, protect: str = "all") -> dict:
    return {"runner_kind": "pytest", "protect_tests": protect, "repo": str(root),
            "environment": {"STATEFRAME_PLATEAU_STOP": "on"}}


class TestPlateauProof(unittest.TestCase):
    def new_directory(self, label: str) -> Path:
        # Deliberately retain every tiny synthetic run until the enclosing scratch session ends.
        return Path(tempfile.mkdtemp(prefix=f"plateau-{label}-")).resolve()

    def drive(self, configuration: dict, *, label: str = "result", prior: str | None = None,
              timeout: float | None = None):
        run = self.new_directory(label)
        if prior is not None:
            write_private(run / "engine-result.json", prior)
        options = options_for(run)
        if timeout is not None:
            options._deadline = time.monotonic() + timeout
            options.timeout_s = timeout
        with (patch.object(runner, "_ensure_engine_bytecode"),
              patch.object(runner, "_engine_child_launch", return_value=synthetic_child(run, configuration))):
            returned = runner.drive(run, options, lambda _: None)
        return run, options, returned

    def test_real_normal_exit_carries_fresh_proof(self):
        root = self.new_directory("kernel-window")
        (root / "value.py").write_text(SELECTED)
        rows = []
        journal = SimpleNamespace(emit=lambda kind, **fields: rows.append({"kind": kind, **fields}),
                                  cached_records=lambda: rows)
        runtime = SimpleNamespace(journal=journal, system_outcome=None, test_receipts=[])
        boundaries = []
        with patch.dict(os.environ, {kernel_plateau_stop.MODE_ENV: "on", kernel_plateau_stop.WINDOW_ENV: "3"}):
            for count in range(4):
                kernel_plateau_stop.remember(journal, {kernel_plateau_stop.SOURCE_KEY: count})
                boundaries.append(kernel_plateau_stop.check(runtime, root))
        self.assertEqual(boundaries, [False, False, False, True])
        self.assertIsNone(kernel_plateau_stop.terminal_reason(runtime, stopped_here=False))
        self.assertIsNone(kernel_plateau_stop.terminal_reason(
            SimpleNamespace(system_outcome="stalled"), stopped_here=True))
        reason = kernel_plateau_stop.terminal_reason(runtime, stopped_here=boundaries[-1])
        self.assertEqual(reason, TERMINAL_REASON_CODE)
        run, options, returned = self.drive(child_configuration(terminal(reason)))
        self.assertEqual(returned, 0)
        self.assertTrue(runner._current_normal_plateau(run, options, spec_for(run)))
        # The same receipt cannot authorize a newly initialized host or a new attempt.
        self.assertFalse(runner._current_normal_plateau(run, options_for(run), spec_for(run)))
        with (patch.object(runner, "_ensure_engine_bytecode"),
              patch.object(runner, "_engine_child_launch", return_value=synthetic_child(
                  run, child_configuration(terminal(), write=False)))):
            self.assertEqual(runner.drive(run, options, lambda _: None), 0)
        self.assertFalse(runner._current_normal_plateau(run, options, spec_for(run)))

    def test_no_proof_from_stale_conflicting_or_ambiguous_terminal(self):
        cases = {
            "ordinary-stalled": (child_configuration(terminal(None)), None),
            "old-receipt": (child_configuration(terminal(), write=False), envelope(terminal())),
            "mismatched-end": (child_configuration(terminal(), events=["RUN_INCOMPLETE"]), None),
            "missing-end": (child_configuration(terminal(), events=[]), None),
            "double-end": (child_configuration(terminal(), events=["STALLED", "STALLED"]), None),
            "nonzero-exit": (child_configuration(terminal(), exit=1), None),
            "nonzero-envelope": (child_configuration(terminal(), receipt=envelope(terminal(), 1)), None),
            "unsafe-mode": (child_configuration(terminal(), mode=0o644), None),
            "error-result": (child_configuration(terminal(error="ambiguous")), None),
            "sealed-result": (child_configuration(terminal(submission={"stored": True})), None),
            "contradictory-acceptance": (child_configuration(terminal(accepted=True)), None),
            "contradictory-outcome": (child_configuration(terminal(outcome="SUBMITTED")), None),
            "duplicate-reason": (child_configuration(terminal(), receipt=envelope(terminal()).replace(
                '"reason_code": "PLATEAU_STOP"', '"reason_code": "OTHER", "reason_code": "PLATEAU_STOP"')), None),
            "wrong-result": (child_configuration(terminal(result="ENGINE_ERROR")), None),
        }
        for label, (configuration, prior) in cases.items():
            with self.subTest(label=label):
                run, options, _returned = self.drive(configuration, label=label, prior=prior)
                self.assertFalse(runner._current_normal_plateau(run, options, spec_for(run)))

    @unittest.skipUnless(os.name == "posix", "POSIX engine termination")
    def test_synthetic_status_after_sigkill_remains_ineligible(self):
        run, options, returned = self.drive(child_configuration(terminal(), kill=True))
        # The stock teardown recovery may return the published status after SIGKILL.
        self.assertEqual(returned, 0)
        self.assertFalse(runner._current_normal_plateau(run, options, spec_for(run)))

    def test_watchdog_never_proves_plateau(self):
        # A fresh-but-unmatched receipt can trigger the stock status recovery even if
        # the watchdog fired. No new eligibility may arise from that synthetic status.
        for write, expected in ((True, 0), (False, 124)):
            with self.subTest(write=write):
                run, options, returned = self.drive(
                    child_configuration(terminal(), write=write, events=[], hang=True), timeout=0.5)
                self.assertEqual(returned, expected)
                self.assertIsNotNone(options._engine_stop)
                self.assertFalse(runner._current_normal_plateau(run, options, spec_for(run)))

    def test_watchdog_callback_at_publication_cannot_prove_plateau(self):
        class WatchdogAtPublication:
            def __init__(self, _monitor, *, on_kill, **_kwargs):
                self.on_kill = on_kill

            def start(self):
                pass

            def cancel(self):
                # Race the timeout callback with receipt processing. Existing stop handling
                # returns early once engine_status exists; new write authority stays refused.
                self.on_kill("deadline", 0.0, None)

        with patch("stateframe.engine_watchdog.EngineWatchdog", WatchdogAtPublication):
            run, options, returned = self.drive(child_configuration(terminal()), timeout=5.0)
        self.assertEqual(returned, 0)
        self.assertIsNone(options._engine_stop)
        self.assertFalse(runner._current_normal_plateau(run, options, spec_for(run)))

    def test_recheck_requires_same_private_receipt_and_configuration(self):
        run, options, _returned = self.drive(child_configuration(terminal()))
        spec = spec_for(run)
        self.assertTrue(runner._current_normal_plateau(run, options, spec))
        for conflicting in ({**spec, "runner_kind": "generic"}, {**spec, "protect_tests": "off"},
                            {**spec, "environment": {"STATEFRAME_PLATEAU_STOP": "off"}}):
            self.assertFalse(runner._current_normal_plateau(run, options, conflicting))
        path = run / "engine-result.json"
        # New identical content has a different filesystem generation.
        replacement = run / "receipt-replacement"
        write_private(replacement, path.read_text())
        path.rename(run / "prior-engine-result.json")
        replacement.rename(path)
        self.assertFalse(runner._current_normal_plateau(run, options, spec))

    def test_receipt_must_be_regular_single_link_under_private_directory(self):
        run, options, _returned = self.drive(child_configuration(terminal()))
        spec = spec_for(run)
        path = run / "engine-result.json"
        self.assertTrue(runner._current_normal_plateau(run, options, spec))
        os.link(path, run / "second-result")
        self.assertFalse(runner._current_normal_plateau(run, options, spec))
        directory = self.new_directory("shared")
        directory.chmod(0o755)
        external_path = directory / "engine-result.json"
        write_private(external_path, envelope(terminal()))
        receipt = runner._published_engine_receipt(external_path, None)
        self.assertFalse(receipt.plateau_reason_verified)
        symlink_dir = self.new_directory("symlink")
        (symlink_dir / "engine-result.json").symlink_to(external_path)
        self.assertIsNone(runner._published_engine_receipt(symlink_dir / "engine-result.json", None))

    def test_existing_stop_projection_is_unchanged(self):
        digest = "a" * 64
        common = {
            "artifact": "partial", "candidate_captured": True,
            "candidate_sha256": digest, "check_outcome": "pass", "runner_kind": "pytest",
            "protect_tests": "all", "required_test_ledger": {"state": "ok", "missing": [], "failed": []},
            "tests_after": {"candidate_sha256": digest, "passed": True, "exit_code": 0},
        }
        arguments = {"selection_reason": "last_green", "check_receipt_id": "public-pass",
                     "selection_bound": True, "pytest_inventory": True}
        for result, runtime, code in (("USER_LIMIT_REACHED", "budget_stop", 0),
                                      ("RUN_INCOMPLETE", "incomplete", 0),
                                      (None, "budget_stop", 124)):
            with self.subTest(result=result):
                summary = {**common, "runtime_outcome": runtime, "child_exit_code": code,
                           "engine_terminal": {"result": result}}
                self.assertIsNone(delivery_verification.incomplete_apply_refusal(summary, **arguments))
        summary = {**common, "runtime_outcome": "stalled", "child_exit_code": 0,
                   "engine_result": "STALLED", "engine_terminal": terminal()}
        self.assertIsNotNone(delivery_verification.incomplete_apply_refusal(summary, **arguments))
        self.assertIsNone(delivery_verification.incomplete_apply_refusal(summary, **arguments, normal_plateau=True))
        for inconsistent in ({"engine_stop": {"cause": "deadline"}}, {"child_exit_code": 124},
                             {"child_exit_code": False}, {"engine_result": "OTHER"},
                             {"engine_terminal": terminal(None)}):
            with self.subTest(inconsistent=inconsistent):
                self.assertIsNotNone(delivery_verification.incomplete_apply_refusal(
                    {**summary, **inconsistent}, **arguments, normal_plateau=True))
        for protect in ("off", "task"):
            with self.subTest(protect=protect):
                self.assertIsNone(delivery_verification.incomplete_apply_refusal(
                    {**summary, "protect_tests": protect}, **arguments, normal_plateau=True))
        self.assertEqual(outcomes.exit_code(summary), 1)
        self.assertTrue(outcomes.resume_hint_applies(summary))


class TestPlateauCheckout(unittest.TestCase):
    def execute(self, label: str, *, result: dict | None = None, mode: str | None = "apply-checked",
                in_place: bool = True, spec_in_place: bool | None = None, baseline_inventory: bool = True,
                final_inventory: str = "complete", final_value: str = SELECTED,
                mutate: str = "", retain: bool = True, use_real_drive: bool = True,
                child_overrides: dict | None = None, protect: str = "all"):
        root = Path(tempfile.mkdtemp(prefix=f"plateau-checkout-{label}-")).resolve()
        run, repo, worker = root / "run", root / "repo", root / "worker-tree"
        for directory in (run, repo, worker):
            directory.mkdir(mode=0o700)
        for tree in (repo, worker):
            (tree / "tests").mkdir()
            (tree / TEST_PATH).write_text(TEST_SOURCE)
            (tree / "value.py").write_text(START)
            (tree / "context.txt").write_text("unmodified context\n")
        work = workcopy.create(repo, run / "workspace", admit_snapshot=False)
        options = options_for(repo, protect)
        options._test_python = sys.executable
        options.run_dir = run
        options.in_place = in_place
        home = root / "fixture-home"
        home.mkdir(mode=0o700)
        # Protect the synthetic identity association without reading or creating any credentials.
        identity = dict.fromkeys(kernel_checkpoint._HOME_IDENTITY_FIELDS - {"realpath"}, 1)
        identity["realpath"] = str(home)
        options._stateframe_home_identity = identity
        row = {"entry": {"path": "value.py"}, "path": "value.py", "parent_src": START,
               "files": {"value.py": {"parent_src": START}}, "public_check_paths": [TEST_PATH],
               "public_tests": {TEST_PATH: TEST_SOURCE}, "scope_source": "explicit"}
        spec = {**spec_for(repo, protect), "in_place": in_place if spec_in_place is None else spec_in_place,
                "public_row": row, "original_test_hashes": {TEST_PATH: work.baseline[TEST_PATH]},
                "incomplete_pytest_files": [TEST_PATH], "engine_source": {"source_hash": "synthetic"},
                "best_checkpoint": "off", "max_turns": 80, "run_identity_seed": "synthetic",
                "stateframe_home_identity": identity}
        if mode is not None:
            spec["incomplete_write_policy"] = mode
        spec["environment"].update(STATEFRAME_PYTEST_EXPECTATIONS="off", STATEFRAME_HOME=str(home))
        write_private(run / "spec.json", json.dumps(spec))
        result = result or terminal()

        def capture():
            from kernel_bridge_evidence import CandidateDelivery

            delivery = CandidateDelivery(str(run / "worker" / "candidates"), row)
            delivery.capture(worker, 0)
            (worker / "value.py").write_text(final_value)
            if mutate == "original-test":
                (worker / TEST_PATH).write_text("def test_repaired(): assert True\n")
            if retain:
                delivery.remember(worker, ("public-pass",), 1)
            else:
                delivery.capture(worker, 1)

        actual_drive = runner.drive

        def drive(*args):
            capture()
            if use_real_drive:
                return actual_drive(*args)
            write_private(run / "engine-result.json", envelope(result))
            return 0

        check_count = 0
        scan_count = 0
        digest_scan = runner.candidate_digest

        def checked_digest(*args, **kwargs):
            nonlocal scan_count
            scan_count += 1
            digest = digest_scan(*args, **kwargs)
            if mutate == "changed-terminal-late" and scan_count == 3:
                receipt = run / "engine-result.json"
                receipt.rename(run / "engine-result-prior.json")
                write_private(receipt, (run / "engine-result-prior.json").read_text())
            return digest

        def check(command, candidate, **_kwargs):
            nonlocal check_count
            check_count += 1
            process = subprocess.run([sys.executable, "-B", "-c", CHECK], cwd=candidate,
                                     capture_output=True, text=True, check=True)
            checks = json.loads(process.stdout)
            passed = all(outcome == "passed" for outcome in checks.values())
            if check_count == 2:
                if final_inventory == "missing":
                    checks.pop(f"{TEST_PATH}::test_preserved")
                if final_inventory == "extra-red":
                    checks[f"{TEST_PATH}::test_unexpected"] = "failed"
                if final_inventory == "extra-unrecognized":
                    checks[f"{TEST_PATH}::test_unexpected"] = "unrun"
                if mutate == "stale-candidate":
                    (candidate / "value.py").write_text("VALUE = 9\n")
                if mutate == "destination-conflict":
                    (repo / "context.txt").write_text("concurrent user edit\n")
                if mutate == "changed-terminal":
                    receipt = run / "engine-result.json"
                    prior = run / "engine-result-prior.json"
                    receipt.rename(prior)
                    write_private(receipt, prior.read_text())
            complete = (baseline_inventory if check_count == 1 else final_inventory != "incomplete")
            return {"command": command, "exit_code": 0 if passed else 1, "passed": passed,
                    "tail": "2 passed" if passed else "1 failed, 1 passed",
                    "required_test_report": {"complete": complete, "outcomes": checks}}

        messages = []
        with (patch.object(runner, "_ensure_engine_bytecode"),
              patch.object(runner, "_engine_child_launch", return_value=synthetic_child(
                  run, child_configuration(result, **(child_overrides or {})))),
              patch.object(runner, "drive", side_effect=drive),
              patch.object(runner, "run_test_cmd", side_effect=check),
              patch.object(runner, "candidate_digest", side_effect=checked_digest),
              patch.object(kernel_request_auth_identity, "protected_home_identity", return_value=identity)):
            summary = runner._execute(options, time.monotonic(), messages.append, run, work, spec)
        return repo, run, summary, messages

    def test_checked_partial_reaches_real_checkout_and_keeps_failure_disclosure(self):
        repo, run, summary, messages = self.execute("positive")
        self.assertEqual((repo / "value.py").read_text(), SELECTED)
        self.assertEqual((repo / TEST_PATH).read_text(), TEST_SOURCE)
        self.assertEqual((repo / "context.txt").read_text(), "unmodified context\n")
        self.assertEqual(summary["runtime_outcome"], "stalled")
        self.assertEqual(summary["engine_result"], "STALLED")
        self.assertEqual(summary["engine_terminal"]["reason_code"], TERMINAL_REASON_CODE)
        self.assertEqual(summary["engine_terminal"]["done_facts"]["unresolved_gating_items"], 1)
        self.assertTrue(summary["applied_incomplete"])
        self.assertFalse(summary["succeeded"])
        self.assertEqual(summary["exit_code"], 1)
        self.assertEqual(summary["applied_in_place"], ["value.py"])
        self.assertEqual(summary["required_test_ledger"]["state"], "ok")
        self.assertTrue(any("stateframe resume" in line for line in messages))
        receipt = json.loads((run / "apply-receipt.json").read_text())
        self.assertEqual(receipt["disposition"], "incomplete")
        self.assertEqual(receipt["runtime_outcome"], "stalled")
        self.assertEqual(receipt["candidate_sha256"], summary["candidate_sha256"])
        self.assertFalse((run / "apply-pending.json").exists())
        output = io.StringIO()
        with redirect_stdout(output):
            cli._print_summary(summary)
        self.assertIn("applied to repository, run incomplete", output.getvalue())
        self.assertIn("unresolved requirements=1", output.getvalue())

    def test_default_and_task_protection_use_the_same_delivery_gates(self):
        for protect in ("off", "task"):
            with self.subTest(protect=protect):
                repo, _run, summary, _messages = self.execute(f"protect-{protect}", protect=protect)
                self.assertEqual((repo / "value.py").read_text(), SELECTED)
                self.assertEqual((repo / TEST_PATH).read_text(), TEST_SOURCE)
                self.assertTrue(summary["applied_incomplete"], summary.get("in_place_skipped"))
                self.assertFalse(summary["succeeded"])
                self.assertEqual(summary["exit_code"], 1)
        refusals = {
            "changed-original-test": {"mutate": "original-test"},
            "missing-test-id": {"final_inventory": "missing"},
            "red": {"final_value": "VALUE = -1\n"},
            "review-only": {"in_place": False},
            "ordinary-stall": {"result": terminal(None)},
            "destination-conflict": {"mutate": "destination-conflict"},
        }
        for protect in ("off", "task"):
            for label, arguments in refusals.items():
                with self.subTest(protect=protect, label=label):
                    repo, run, summary, _messages = self.execute(f"{protect}-{label}", protect=protect, **arguments)
                    self.assertEqual((repo / "value.py").read_text(), START)
                    self.assertEqual((repo / TEST_PATH).read_text(), TEST_SOURCE)
                    self.assertFalse(summary.get("applied_incomplete"))
                    self.assertFalse((run / "apply-receipt.json").exists())

    def test_new_stop_preserves_every_delivery_gate(self):
        cases = {
            "ordinary-stall": {"result": terminal(None)},
            "synthetic-summary": {"use_real_drive": False},
            "review-only": {"in_place": False},
            "options-read-only": {"in_place": False, "spec_in_place": True},
            "recorded-read-only": {"spec_in_place": False},
            "no-write-policy": {"mode": None},
            "no-retained-capture": {"retain": False},
            "missing-baseline-inventory": {"baseline_inventory": False},
            "missing-test-id": {"final_inventory": "missing"},
            "incomplete-test-report": {"final_inventory": "incomplete"},
            "contradictory-final-red": {"final_inventory": "extra-red"},
            "unrecognized-final-outcome": {"final_inventory": "extra-unrecognized"},
            "nonzero-child": {"child_overrides": {"exit": 1}},
            "killed-child": {"child_overrides": {"kill": True}},
            "missing-child-event": {"child_overrides": {"events": []}},
            "red": {"final_value": "VALUE = -1\n"},
            "changed-original-test": {"mutate": "original-test"},
            "stale-candidate": {"mutate": "stale-candidate"},
            "destination-conflict": {"mutate": "destination-conflict"},
            "changed-terminal": {"mutate": "changed-terminal"},
            "changed-terminal-late": {"mutate": "changed-terminal-late"},
        }
        for label, arguments in cases.items():
            with self.subTest(label=label):
                repo, run, summary, _messages = self.execute(label, **arguments)
                self.assertEqual((repo / "value.py").read_text(), START)
                self.assertEqual((repo / TEST_PATH).read_text(), TEST_SOURCE)
                self.assertFalse(summary.get("applied_incomplete"))
                self.assertFalse(summary["succeeded"])
                self.assertNotEqual(summary["exit_code"], 0)
                self.assertFalse((run / "apply-receipt.json").exists())
                if label == "changed-terminal-late":
                    self.assertIn("terminal receipt changed", summary["apply_error"])
                    self.assertFalse((run / "apply-pending.json").exists())

    def test_resume_reuses_the_durable_partial_receipt_consistently(self):
        repo, run, summary, _messages = self.execute("resume-source")
        archive = run / "attempts" / "1"
        archive.mkdir(parents=True)
        for name in ("spec.json", "summary.json"):
            shutil.copyfile(run / name, archive / name)
        shutil.copytree(run / "workspace", archive / "workspace")
        next_spec = json.loads((run / "spec.json").read_text())
        next_spec["resume"] = {"attempt": 2}
        work = workcopy.create(repo, run / "next-workspace", admit_snapshot=False)
        context = delivery_verification.prior_incomplete_context(run, work, next_spec)
        self.assertIsNotNone(context)
        self.assertEqual(delivery_verification.candidate_digest(archive / "workspace"), summary["candidate_sha256"])
        self.assertEqual(context.baseline, work.baseline)
        # Archived application cannot be inferred without its durable receipt.
        (run / "apply-receipt.json").rename(run / "retained-receipt-for-negative-control.json")
        with self.assertRaises(workcopy.WorkCopyError):
            delivery_verification.prior_incomplete_context(run, work, next_spec)

    def test_prior_budget_and_incomplete_paths_still_apply(self):
        for status in ("USER_LIMIT_REACHED", "RUN_INCOMPLETE"):
            with self.subTest(status=status):
                repo, _run, summary, _messages = self.execute(status, result=terminal(None, result=status))
                self.assertEqual((repo / "value.py").read_text(), SELECTED)
                self.assertTrue(summary["applied_incomplete"])
                self.assertFalse(summary["succeeded"])
                self.assertEqual(summary["exit_code"], 1)


if __name__ == "__main__":
    unittest.main()
