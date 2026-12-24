"""The run summary lists generated checks that are failing or were never run on the delivered files."""
from __future__ import annotations

import json
import lzma
from pathlib import Path

import pytest

from stateframe import cli, generated_checks

FINAL = "sha256:" + "a" * 64
OLDER = "sha256:" + "b" * 64
OLDEST = "sha256:" + "c" * 64
ENVIRONMENT = {"STATEFRAME_SPEC_WITNESSES": "on"}


def authored(ident: str, requirement: str = "") -> dict:
    return {"kind": "blind_witness_authored", "id": ident, "sha256": ident * 8,
            "requirement": requirement or f"Requirement of {ident}."}


def executed(ident: str, outcome: str, product: str = FINAL, observation: str = "", node: str = "t") -> dict:
    return {"kind": "witness_executed", "obligation_id": ident, "node_id": f"tests/_witness/{ident}.py::{node}",
            "outcome": outcome, "observation": observation, "product": product}


def journal(run: Path, rows: list[dict], *, attempt: str = "", name: str = "m") -> Path:
    directory = run / attempt / "worker" / "measurement-runs" / name
    directory.mkdir(parents=True)
    path = directory / "events.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def collect(run: Path, product: str | None = FINAL, *, sends: int = 3, environment=None) -> dict | None:
    return generated_checks.collect(run, product, ENVIRONMENT if environment is None else environment,
                                    provider_sends=sends)


def states(report: dict) -> dict[str, str]:
    return {row["check_id"]: row["state"] for row in report["checks"]}


def test_lists_failing_unrunnable_and_never_run_checks_and_omits_passing(tmp_path):
    journal(tmp_path, [authored("O1"), authored("O2"), authored("O3"), authored("O4"),
                       executed("O1", "pass"), executed("O2", "product_red", observation="assert 1 == 2"),
                       executed("O3", "setup_error", observation="ImportError: no name")])
    report = collect(tmp_path)
    assert states(report) == {"O2": "failing", "O3": "could not run", "O4": "not run"}
    assert report["status"] == "known" and report["total"] == 3 and report["omitted"] == 0
    assert report["checks"][0] == {"check_id": "O2", "requirement": "Requirement of O2.",
                                   "state": "failing", "failure": "assert 1 == 2"}


def test_a_failure_from_an_older_revision_is_not_current(tmp_path):
    journal(tmp_path, [authored("O1"), executed("O1", "product_red", OLDER, "old failure")])
    row, = collect(tmp_path)["checks"]
    assert row["state"] == "not run" and row["failure"] == ""


TIMEOUT = "TimeoutError: pytest node exceeded its time limit"
SINCE = "failed on an earlier version of the code and has not run since"


def test_a_check_that_failed_before_and_could_not_run_on_the_delivered_files_says_so(tmp_path, capsys):
    journal(tmp_path, [authored("O1"), authored("O2"), executed("O1", "product_red", OLDER, "assert 1 == 2"),
                       executed("O1", "setup_error", observation=TIMEOUT),
                       executed("O2", "setup_error", observation=TIMEOUT)])
    report = collect(tmp_path)
    assert report["checks"][0] == {"check_id": "O1", "requirement": "Requirement of O1.", "state": "could not run",
                                   "failure": TIMEOUT, "failed_earlier": True}
    assert "failed_earlier" not in report["checks"][1]
    text = printed(capsys, summary(tmp_path, generated_checks=report))
    assert text.count("failed on an earlier version") == 1
    assert (f"  O1  [could not run]  Requirement of O1.\n      {TIMEOUT}\n"
            "      failed on an earlier version of the code and could not run since\n  O2  [could not run]") in text


def test_a_check_that_failed_before_and_was_not_run_again_says_so(tmp_path):
    journal(tmp_path, [authored("O1"), executed("O1", "product_red", OLDER, "old failure")])
    report = collect(tmp_path)
    assert generated_checks.terminal_lines(report)[-2:] == ["  O1  [not run]  Requirement of O1.", f"      {SINCE}"]


@pytest.mark.parametrize(("rows", "expected"), [
    ([executed("O1", "product_red", OLDER), executed("O1", "setup_error", OLDEST)], True),
    ([executed("O1", "product_red", OLDEST), executed("O1", "pass", OLDER)], False),
    ([executed("O1", "pass", OLDEST), executed("O1", "product_red", OLDER)], True),
    # Another test of the same check passing does not settle the one that failed.
    ([executed("O1", "product_red", OLDER, node="a"), executed("O1", "pass", node="b"),
      executed("O1", "setup_error", node="a")], True),
    # A pass on the delivered files settles it, even when other files were tried afterwards.
    ([executed("O1", "pass", node="a"), executed("O1", "setup_error", node="b"),
      executed("O1", "product_red", OLDER, node="a")], False),
    # An earlier text of the check says nothing about this one.
    ([executed("O1", "product_red", OLDER), {**authored("O1"), "sha256": "new"}], False),
])
def test_only_the_latest_real_result_of_a_check_counts_as_an_earlier_failure(tmp_path, rows, expected):
    journal(tmp_path, [authored("O1"), *rows])
    row, = collect(tmp_path)["checks"]
    assert row.get("failed_earlier", False) is expected


def test_a_check_that_fails_on_the_delivered_files_is_only_called_failing(tmp_path):
    journal(tmp_path, [authored("O1"), executed("O1", "product_red", OLDER), executed("O1", "product_red")])
    row, = collect(tmp_path)["checks"]
    assert row["state"] == "failing" and "failed_earlier" not in row


def test_the_delivered_revision_wins_over_a_later_result_on_other_files(tmp_path):
    journal(tmp_path, [authored("O1"), executed("O1", "pass"), executed("O1", "product_red", OLDER)])
    assert collect(tmp_path)["total"] == 0


def test_any_failing_node_makes_the_check_failing_and_a_rerun_replaces_it(tmp_path):
    rows = [authored("O1"), executed("O1", "pass", node="a"), executed("O1", "product_red", node="b")]
    journal(tmp_path / "one", rows)
    assert states(collect(tmp_path / "one")) == {"O1": "failing"}
    journal(tmp_path / "two", [*rows, executed("O1", "pass", node="b")])
    assert collect(tmp_path / "two")["total"] == 0


def test_a_carried_result_follows_the_delivered_revision(tmp_path):
    journal(tmp_path, [authored("O1"), executed("O1", "product_red", OLDER, "still red"),
                       {"kind": "witness_execution_bounded", "carried": {"O1": "x"}, "product": FINAL}])
    assert states(collect(tmp_path)) == {"O1": "failing"}


def test_public_regressions_and_retired_checks_are_not_listed(tmp_path):
    journal(tmp_path, [authored("O1"), {"kind": "host_check_retired", "id": "O1", "check_sha256": "O1" * 8},
                       {**executed("visible", "product_red"), "source": "visible_regression"}])
    assert collect(tmp_path)["total"] == 0


def test_dropped_checks_are_listed(tmp_path):
    journal(tmp_path, [authored("O1"), authored("O2"),
                       {"kind": "blind_witness_dropped", "id": "O1", "reason": "capacity"},
                       {"kind": "blind_witness_dropped", "id": "O2", "reason": "setup"}])
    assert states(collect(tmp_path)) == {"O2": "could not run", "O1": "not run"}


def test_resumed_run_reads_archived_attempts_first_and_sealed_journals(tmp_path):
    old = journal(tmp_path, [authored("O1"), authored("O2"), executed("O1", "product_red"),
                             executed("O2", "product_red")], attempt="attempts/1")
    old.with_name("events.jsonl.xz").write_bytes(lzma.compress(old.read_bytes()))
    old.unlink()
    journal(tmp_path, [executed("O1", "pass")])
    assert states(collect(tmp_path)) == {"O2": "failing"}


@pytest.mark.parametrize("damage", ["missing", "torn", "not_xz", "no_delivery"])
def test_unreadable_evidence_is_unknown_never_none(tmp_path, damage):
    if damage != "missing":
        path = journal(tmp_path, [authored("O1"), executed("O1", "pass")])
    if damage == "torn":
        path.write_text(path.read_text() + '{"kind": "witness_exe', encoding="utf-8")
    if damage == "not_xz":
        path.with_name("events.jsonl.xz").write_bytes(b"not xz")
        path.unlink()
    report = collect(tmp_path, None if damage == "no_delivery" else FINAL)
    assert report["status"] == "unknown" and report["reason"]
    assert "checks" not in report and "total" not in report


def test_no_generated_checks_adds_nothing(tmp_path):
    journal(tmp_path / "quiet", [{"kind": "request_submitted"}])
    assert collect(tmp_path / "quiet") is None
    assert collect(tmp_path / "quiet", None) is None
    assert collect(tmp_path / "off", environment={}) is None
    assert collect(tmp_path / "unstarted", sends=0) is None


def test_list_is_bounded_and_text_is_one_sanitized_line(tmp_path):
    secret = "sk-" + "Z9" * 24
    rows = [authored(f"O{index}", "word " * 200) for index in range(1, 26)]
    rows.append(executed("O1", "product_red", observation=f"\x1b[31mboom\x07\napi_key={secret}\n" + "y" * 900))
    journal(tmp_path, rows)
    report = collect(tmp_path)
    assert (report["total"], len(report["checks"]), report["omitted"]) == (25, 20, 5)
    first = report["checks"][0]
    assert first["check_id"] == "O1" and first["state"] == "failing"
    for value in (first["requirement"], first["failure"]):
        assert len(value) <= 200 and value.isprintable()
    assert secret not in first["failure"] and "\x1b" not in first["failure"]


@pytest.mark.parametrize("line", ["AssertionError: assert -3 == 1 +  where -3 = add(-1, 2)",
                                  "ValueError: positive budget required [shop/cart.py:4 in total]"])
def test_an_ordinary_failure_line_is_kept_whole(tmp_path, line):
    journal(tmp_path, [authored("O1"), executed("O1", "product_red", observation=line)])
    assert collect(tmp_path)["checks"][0]["failure"] == " ".join(line.split())


def summary(tmp_path: Path, **extra: object) -> dict:
    (tmp_path / "final.diff").write_text("", encoding="utf-8")
    return {"run_dir": str(tmp_path), "runtime_outcome": "completed", "check_outcome": "pass",
            "artifact": "saved", "tests_before": {"passed": True}, "tests_after": {"command": "pytest"}, **extra}


def printed(capsys, value: dict) -> str:
    cli._print_summary(value)
    return capsys.readouterr().out


def test_terminal_section_only_when_something_is_listed(tmp_path, capsys):
    plain = printed(capsys, summary(tmp_path))
    none_listed = {"status": "known", "total": 0, "omitted": 0, "checks": []}
    assert printed(capsys, summary(tmp_path, generated_checks=none_listed)) == plain
    assert "generated checks" not in plain
    report = {"status": "known", "total": 25, "omitted": 5, "checks": [
        {"check_id": f"O{index}", "requirement": f"Keep {index}.", "state": "failing", "failure": "assert 0"}
        for index in range(1, 21)]}
    text = printed(capsys, summary(tmp_path, generated_checks=report))
    section = text[text.index("=== generated checks to review ==="):]
    assert "written by a model from the task text" in section and "may be wrong" in section
    assert "O1" in section and "Keep 1." in section and "assert 0" in section
    assert "O11 " not in section and "15 more" in section
    assert "your test" not in section.lower() and "broken" not in section.lower()


def test_terminal_says_unknown(tmp_path, capsys):
    text = printed(capsys, summary(tmp_path, generated_checks={"status": "unknown", "reason": "journal missing"}))
    assert "generated checks: unknown (journal missing)" in text
