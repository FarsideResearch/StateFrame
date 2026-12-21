"""Regression tests for honest bounded coverage of the existing host parser."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from stateframe import chat, outcomes, runner
from stateframe import task_acceptance_host as host
from stateframe.delivery_verification import candidate_digest
from stateframe.engine import kernel_task_acceptance as acceptance
from stateframe.engine import kernel_task_acceptance_review as review


def text(values):
    return "Register\n" + "\n".join(values) + "\n"


def brief_for(values):
    return "\n".join(f'register.txt must include "{value}".' for value in values)


def summary_for(after, block, digest, files, *, authored=False):
    artifact = "sha256:" + digest
    result = {
        "engine_terminal": {
            "result": "SUBMITTED",
            "submission": {"stored": True, "seal_id": "sha256:" + "f" * 64, "artifact_digest": artifact},
        },
        "engine_result": "SUBMITTED",
        "child_exit_code": 0,
        "runner_kind": "generic",
        "check_source": "acceptance",
        "candidate_captured": True,
        "candidate_sha256": digest,
        "candidate_artifact_digest": artifact,
        "files_changed": sorted(files),
        "tests_after": runner._check_summary(after) if after is not None else {},
        "acceptance": block,
        "final_diff_error": True,
    }
    if authored:
        result["authored_check_receipt_id"] = "authored-lifecycle:fixture"
    result.update(outcomes.project(result))
    return result


class HostCoverageCap(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sequence = 0
        self.values = [f"Référence {index:03d}" for index in range(65)]

    def settle(self, brief, files, *, changed=None, drift=False, authored=False):
        self.sequence += 1
        episode = self.root / f"case-{self.sequence}"
        workspace = episode / "workspace"
        workspace.mkdir(parents=True)
        run = episode / "run"
        run.mkdir()
        for path, value in files.items():
            target = workspace / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(value, encoding="utf-8")
        row = {"msg": brief, "files": dict.fromkeys(files, "")}
        items = host.prepare(run, row)
        self.assertEqual(items, acceptance.extract_acceptance(brief, sorted(files)))
        self.assertEqual(review.attested_items(row), [item for item in items if item.verify == "attested"])
        digest = candidate_digest(workspace)
        executor = Mock(return_value={"passed": True, "exit_code": 0})
        with patch.object(acceptance, "_read", wraps=acceptance._read) as reads:
            after, block = host.settle(
                run, row, workspace, sorted(files) if changed is None else changed,
                digest=digest, current_digest=lambda: "stale" if drift else candidate_digest(workspace),
                run_command=executor,
            )
        self.assertEqual(candidate_digest(workspace), digest)
        result = summary_for(after, block, digest, files, authored=authored)
        self.assertEqual(result["runtime_outcome"], "completed")
        self.assertEqual(result["artifact"], "saved")
        self.assertLessEqual(len(items), 64)
        ledger = [json.loads(line) for line in (run / host.LEDGER).read_text().splitlines()]
        return items, after, block, result, ledger, executor, reads.call_count

    def assert_outcome(self, result, expected):
        self.assertEqual(result["check_outcome"], expected)
        permitted = expected in {"pass", "not_run"}
        self.assertEqual(outcomes.exit_code(result) == 0, permitted)
        self.assertEqual(runner.succeeded(result), permitted)

    def assert_omission(self, block, result, ledger, wanted, brief):
        marker = block["host_coverage"]
        self.assertEqual(marker["schema"], acceptance.COVERAGE_SCHEMA)
        self.assertEqual(marker["status"], "incomplete")
        self.assertEqual(marker["reason"], acceptance.HOST_COVERAGE_LIMIT)
        self.assertEqual(marker["limit"], 64)
        self.assertEqual(marker["candidate_sha256"], result["candidate_sha256"])
        omitted = marker["first_omitted"]
        self.assertEqual(tuple(omitted[key] for key in ("kind", "path", "literal", "command")), wanted)
        start, end = omitted["span"]
        source = brief.encode("utf-8")[start:end].decode("utf-8")
        for value in wanted[1:]:
            if value is not None:
                self.assertIn(value, source)
        markers = [row for row in ledger if row.get("host_coverage")]
        self.assertEqual([row["phase"] for row in markers], ["prepare_coverage", "settle_coverage"])
        self.assertEqual(markers[-1]["host_coverage"], marker)
        self.assertIn("coverage incomplete", result["verification"])

    def test_exact_cap_and_ordinal_65(self):
        for count, missing, expected in (
            (64, None, "pass"), (64, 63, "fail"), (65, None, "incomplete"),
            (65, 64, "incomplete"), (65, 0, "fail"),
        ):
            with self.subTest(count=count, missing=missing):
                values = self.values[:count]
                brief = brief_for(values)
                files = {"register.txt": text([value for index, value in enumerate(values) if index != missing])}
                items, after, block, result, ledger, executor, reads = self.settle(brief, files)
                self.assertEqual([item.literal for item in items], values[:64])
                self.assertEqual(reads, 65)  # 64 retained literals and the existing file parse
                executor.assert_not_called()
                self.assert_outcome(result, expected)
                if count == 64:
                    self.assertNotIn("host_coverage", block)
                else:
                    self.assert_omission(block, result, ledger, ("contains", "register.txt", values[64], None), brief)
                    self.assertEqual(after["execution_complete"], expected == "fail")
                    self.assertIs(after["passed"], False)

    def test_first_distinct_omitted_host_kind_and_exact_duplicate(self):
        values = self.values[:64]
        prefix = brief_for(values)
        files = {"register.txt": text(values)}
        duplicates = f'\nregister.txt must include "{values[0]}" and must include "{values[-1]}".'
        items, _, block, result, _, _, _ = self.settle(prefix + duplicates, files)
        self.assertEqual(len(items), 64)
        self.assertNotIn("host_coverage", block)
        self.assert_outcome(result, "pass")
        cases = (
            (f'\nFor review, register.txt must include "{values[0]}" and should contain "Extra notice".',
             ("contains", "register.txt", "Extra notice", None)),
            ('\nRemove "Retired" from register.txt.', ("absent", "register.txt", "Retired", None)),
            ("\nCreate receipt.txt.", ("file_exists", "receipt.txt", None, None)),
            ("\n`fixture-check` must pass.", ("command_ok", None, None, "fixture-check")),
        )
        for suffix, wanted in cases:
            with self.subTest(kind=wanted[0]):
                brief = prefix + duplicates + suffix
                items, _, block, result, ledger, executor, _ = self.settle(brief, files)
                self.assertEqual(len(items), 64)
                self.assert_omission(block, result, ledger, wanted, brief)
                self.assert_outcome(result, "incomplete")
                executor.assert_not_called()
        brief = "\n".join(f"Consider layout {index}" for index in range(80))
        items, after, block, result, _, _, _ = self.settle(brief, {}, changed=[])
        self.assertEqual(len(items), 64)
        self.assertIsNone(after)
        self.assertNotIn("host_coverage", block)
        self.assert_outcome(result, "not_run")

    def test_last_slot_creation_parse_omission_is_conservative(self):
        brief = brief_for(self.values[:63]) + "\nCreate receipt.txt."
        files = {"register.txt": text(self.values[:63]), "receipt.txt": text(["Receipt"])}
        items, _, block, result, ledger, _, _ = self.settle(brief, files)
        self.assertEqual(items[-1].kind, "file_exists")
        self.assert_omission(block, result, ledger, ("parses", "receipt.txt", None, None), brief)
        self.assert_outcome(result, "incomplete")

    def test_retained_failure_stale_receipt_and_authored_label(self):
        brief = brief_for(self.values)
        healthy = {"register.txt": text(self.values)}
        _, _, _, summary, _, _, _ = self.settle(brief, healthy, authored=True)
        self.assert_outcome(summary, "incomplete")
        self.assertIn("host-verified", summary["verification"])
        stale = copy.deepcopy(summary)
        stale["candidate_sha256"] = "different-candidate"
        stale.update(outcomes.project(stale))
        self.assert_outcome(stale, "incomplete")
        _, _, _, drifted, _, _, _ = self.settle(brief, healthy, drift=True)
        self.assert_outcome(drifted, "fail")
        _, _, _, failed, _, _, _ = self.settle(brief, {"register.txt": text(self.values[1:])})
        failed["tests_after"].update(passed=True, exit_code=0, execution_complete=True)
        failed.update(outcomes.project(failed))
        self.assert_outcome(failed, "fail")

    def test_signed_scalar_predicates_keep_ordinary_prefixes_and_trailing_prose(self):
        for brief in (
            'The requested register.txt must include "Start time" and should state "Door code".',
            'Create register.txt with text that must include "Start time" and must include "Door code".',
            'register.txt must include "Start time" and must include "Door code" for audit or review.',
            'register.txt must include "Start time" and must include "Door code" but do not change layout.',
        ):
            with self.subTest(brief=brief):
                items, _, block, result, _, _, _ = self.settle(brief, {"register.txt": text(["Start time"])})
                positives = [(item.path, item.literal) for item in items if item.kind == "contains"]
                self.assertEqual(positives, [("register.txt", "Start time"), ("register.txt", "Door code")])
                self.assertNotIn("host_coverage", block)
                self.assert_outcome(result, "fail")

    def test_large_literal_list_retains_only_first_64_and_one_omission(self):
        values = [f"Label {index:04d}" for index in range(257)]
        brief = 'register.txt must include "' + values[0] + '"' + "".join(
            f' and "{value}"' for value in [values[0], *values[1:]])
        items, marker = acceptance.extract_acceptance_with_coverage(brief, [])
        self.assertEqual([(item.path, item.literal) for item in items],
                         [("register.txt", value) for value in values[:64]])
        self.assertEqual(marker["first_omitted"]["literal"], values[64])
        self.assertEqual(len(items), 64)

    def test_real_chat_stage_does_not_promote_coverage_limited_candidate(self):
        original = self.root / "original"
        original.mkdir()
        (original / "register.txt").write_text("Original\n")
        session = chat.Session(original, self.root / "session", runner.RunOptions(original, "fixture", None))
        session._project_hooks_resolved = True
        session.start(printer=lambda *_: None)
        episodes = iter((self.values, self.values[:64]))

        def fake_run(options, *, printer):
            values = next(episodes)
            files = {"register.txt": text(values)}
            result = self.settle(brief_for(values), files)[3]
            workspace = options.run_dir / "workspace"
            workspace.mkdir(parents=True)
            (workspace / "register.txt").write_text(files["register.txt"])
            self.assertEqual(candidate_digest(workspace), result["candidate_sha256"])
            return result

        with patch.object(chat, "run", side_effect=fake_run):
            first = session.run_task(brief_for(self.values), printer=lambda *_: None)
            self.assertEqual(first.check_outcome, "incomplete")
            self.assertEqual(first.artifact, "saved")
            self.assertFalse(first.kept)
            self.assertEqual((session.copy / "register.txt").read_text(), "Original\n")
            self.assertEqual((Path(first.run_dir) / "workspace" / "register.txt").read_text(), text(self.values))
            second = session.run_task(brief_for(self.values[:64]), printer=lambda *_: None)
            self.assertTrue(second.kept)
            self.assertEqual((session.copy / "register.txt").read_text(), text(self.values[:64]))
            self.assertEqual((original / "register.txt").read_text(), "Original\n")


if __name__ == "__main__":
    unittest.main()
