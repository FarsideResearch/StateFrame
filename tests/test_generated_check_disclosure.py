"""The run summary lists generated checks that are failing or were never run on the delivered files."""
from __future__ import annotations

import json
import lzma
from pathlib import Path

import pytest
from _journal import journal_bytes, write_journal_bytes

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
    old.with_name("events.jsonl.xz").write_bytes(lzma.compress(journal_bytes(old)))
    old.unlink()
    journal(tmp_path, [executed("O1", "pass")])
    assert states(collect(tmp_path)) == {"O2": "failing"}


@pytest.mark.parametrize("damage", ["missing", "torn", "not_xz", "no_delivery"])
def test_unreadable_evidence_is_unknown_never_none(tmp_path, damage):
    if damage != "missing":
        path = journal(tmp_path, [authored("O1"), executed("O1", "pass")])
    if damage == "torn":
        write_journal_bytes(path, b'{"kind": "witness_exe', append=True)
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


def carried(tmp_path: Path, rows: list[dict], earlier: dict | None = None, environment=None) -> dict:
    """What a run with these records leaves for the run that continues it."""
    journal(tmp_path / "before", rows)
    return generated_checks.failures(tmp_path / "before", environment or ENVIRONMENT, earlier)


def continued(tmp_path: Path, earlier: dict, rows: list[dict], product: str | None = FINAL) -> dict | None:
    journal(tmp_path / "after", rows)
    return generated_checks.collect(tmp_path / "after", product, ENVIRONMENT, provider_sends=3, earlier=earlier)


def listed(report: dict | None) -> list[tuple]:
    return [(row["check_id"], row["state"], row.get("earlier_run", False), row.get("failed_earlier", False))
            for row in (report or {}).get("checks") or ()]


FAILED = [authored("O1"), executed("O1", "product_red", observation="assert 1 == 2")]
AGAIN = [authored("O7", "Requirement of O1."), executed("O7", "product_red", observation="assert 3 == 4")]
STAYS_FAILING, STAYS_OPEN = [("O1", "failing", True, False)], [("O1", "not run", True, True)]
OWN_OPEN = [("O1", "not run", False, True)]


def test_only_failures_are_carried_and_a_repaired_one_is_not_told_as_failing(tmp_path):
    found = carried(tmp_path, [
        *FAILED, authored("O2"), executed("O2", "pass"), authored("O3"), authored("O4"),
        executed("O4", "setup_error"), authored("O5"), executed("O5", "product_red", OLDER), executed("O5", "pass"),
        authored("O6"), executed("O6", "product_red"),
        {"kind": "host_check_retired", "id": "O6", "check_sha256": "O6" * 8}])
    assert [(row["check_id"], row["still_failing"], row["products"]) for row in found["checks"]] == [
        ("O1", True, [FINAL]), ("O5", False, [OLDER])]
    assert found["checks"][0]["failure"] == "assert 1 == 2"
    assert found["checks"][0]["requirement"] == "Requirement of O1."
    assert [row["check_id"] for row in generated_checks.still_failing(found)] == ["O1"]
    assert carried(tmp_path / "clean", [authored("O1"), executed("O1", "pass")]) == {}


@pytest.mark.parametrize("rows, product, expected", [
    ([], FINAL, STAYS_FAILING),
    ([], OLDER, STAYS_OPEN),
    ([], None, []),
    ([authored("O1"), executed("O1", "pass")], FINAL, []),
    ([authored("O1"), executed("O1", "pass", OLDER)], OLDER, []),
    ([authored("O1"), executed("O1", "pass", OLDER)], OLDEST, [("O1", "not run", False, False)]),
    ([authored("O1"), executed("O1", "pass", OLDER)], FINAL, [("O1", "failing", True, False),
                                                           ("O1", "not run", False, False)]),
    ([authored("O1")], OLDER, OWN_OPEN),
    ([authored("O1"), executed("O1", "setup_error", OLDER)], OLDER, [("O1", "could not run", False, True)]),
    ([authored("O1"), executed("O1", "pass", OLDER, node="other")], OLDER, STAYS_OPEN),
    ([authored("O7", "Requirement of O1."), executed("O7", "pass", OLDER)], OLDER, []),
    ([authored("O7", "Requirement of O1."), executed("O7", "pass", OLDER)], OLDEST, [("O7", "not run", False, False)]),
    ([authored("O7", "Requirement of O1."), executed("O7", "pass")], FINAL, STAYS_FAILING),
    ([authored("O7", "Requirement of O1."), executed("O7", "setup_error", OLDER)], OLDER,
     [("O1", "not run", True, True), ("O7", "could not run", False, False)]),
    ([authored("O7", "Requirement of O1."), executed("O7", "pass", OLDER, node="a"),
      executed("O7", "setup_error", OLDER, node="b")], OLDER,
     [("O1", "not run", True, True), ("O7", "could not run", False, False)]),
    ([authored("O1", "Something else.") | {"sha256": "other"}, executed("O1", "pass")], FINAL, STAYS_FAILING)],
    ids=["same_files", "other_files", "unknown_files", "same_check_passes", "same_check_passes_later",
         "same_check_passed_before_one_more_edit", "same_check_passed_elsewhere_and_the_files_are_back",
         "same_check_not_run", "same_check_could_not_run", "only_another_test_of_it_ran",
         "rewritten_check_passes_later", "rewritten_check_passed_before_one_more_edit",
         "rewritten_check_passes_on_the_same_files", "rewritten_check_could_not_run", "rewritten_check_ran_in_part",
         "another_check_with_the_same_id"])
def test_a_carried_failure_stays_until_there_is_a_newer_answer(tmp_path, rows, product, expected):
    report = continued(tmp_path, carried(tmp_path, FAILED), rows, product)
    if product is None:
        assert report["checks"][0]["failed_earlier"] is True
        return
    assert sorted(listed(report)) == sorted(expected)
    assert all(row["failure"] == "" for row in report["checks"] if row["state"] == "not run") if report else not expected


def test_a_check_that_passed_and_was_edited_after_is_not_said_to_have_never_run_since(tmp_path, capsys):
    earlier = carried(tmp_path, FAILED)
    report = continued(tmp_path, earlier, [authored("O1"), executed("O1", "pass", OLDER)], OLDEST)
    assert SINCE not in printed(capsys, summary(tmp_path, generated_checks=report))


def test_a_check_that_fails_again_is_listed_once_in_every_later_run(tmp_path):
    first = carried(tmp_path / "1", FAILED)
    assert listed(continued(tmp_path / "1", first, AGAIN)) == [("O7", "failing", False, False)]
    for same_or_rewritten, name in ((FAILED, "O1"), (AGAIN, "O7")):
        root = tmp_path / name
        second = carried(root / "2", same_or_rewritten, first)
        third = carried(root / "3", same_or_rewritten, second)
        for earlier in (second, third):
            assert listed(continued(root / str(id(earlier)), earlier, [])) == [(name, "failing", True, False)]


def test_a_failure_passes_through_several_runs(tmp_path):
    first = carried(tmp_path / "1", FAILED)
    second = carried(tmp_path / "2", [authored("O2"), executed("O2", "pass")], first)
    assert second == first
    third = carried(tmp_path / "3", [authored("O9", "Requirement of O1."), executed("O9", "pass", OLDER)], second)
    assert generated_checks.still_failing(third) == []
    assert listed(continued(tmp_path / "4", third, [], OLDER)) == []
    # The run can still end on the very files that the check failed on.
    assert listed(continued(tmp_path / "5", third, [])) == STAYS_FAILING


@pytest.mark.parametrize("length", [250, 450])
def test_another_requirement_with_the_same_start_does_not_settle_a_failure(tmp_path, length):
    start = "x" * length
    # The journal itself keeps only 400 characters, so two longer texts can look the same there.
    first, other = ((start + end)[:400] for end in (" must be a", " must be b"))
    earlier = carried(tmp_path, [authored("O1", first), executed("O1", "product_red")])
    report = continued(tmp_path, earlier, [authored("O7", other), executed("O7", "pass", OLDER)], OLDER)
    assert listed(report) == STAYS_OPEN


def test_with_two_checks_for_one_text_all_must_pass_before_the_failure_goes(tmp_path):
    earlier = carried(tmp_path, [authored("O1", "R"), executed("O1", "product_red"),
                                 authored("O2", "R"), executed("O2", "pass")])
    sibling = [authored("O2", "R"), executed("O2", "pass", OLDER)]
    assert listed(continued(tmp_path / "1", earlier, sibling, OLDER)) == STAYS_OPEN
    unfinished = [*sibling, authored("O8", "R")]
    assert ("O1", "not run", True, True) in listed(continued(tmp_path / "2", earlier, unfinished, OLDER))
    assert listed(continued(tmp_path / "3", earlier, [*unfinished, executed("O8", "pass", OLDER)], OLDER)) == []


@pytest.mark.parametrize("end", ['{"kind": "witness_exec', '{"kind": "witness_exec\n', '{"kind": "wit\u00e9ness'],
                         ids=["half_written", "damaged", "cut_inside_a_character"])
def test_damage_in_an_archived_attempt_does_not_hide_a_newer_failure(tmp_path, end, capsys):
    archived = journal(tmp_path / "before", [authored("O9")], attempt="attempts/1")
    write_journal_bytes(archived, end.encode()[:-5] if "\u00e9" in end else end.encode(), append=True)
    found = carried(tmp_path, FAILED)
    assert [row["check_id"] for row in found["checks"]] == ["O1"]
    assert found.get("incomplete", False) is end.endswith("\n")
    report = continued(tmp_path, found, [])
    assert report.get("earlier_run_incomplete", False) is end.endswith("\n")
    text = printed(capsys, summary(tmp_path, generated_checks=report))
    assert ("some records of the run before could not be read" in text) is end.endswith("\n")


def test_unreadable_records_alone_are_said_and_carried_on(tmp_path, capsys):
    before = tmp_path / "before"
    journal(before, []).with_name("events.jsonl.xz").write_bytes(b"not xz")
    (before / "worker/measurement-runs/m/events.jsonl").unlink()
    found = generated_checks.failures(before, ENVIRONMENT)
    assert found == {"incomplete": True} == carried(tmp_path / "next", [], found)
    assert generated_checks.failures(before, {}) == {}  # that run generated no checks
    report = continued(tmp_path, found, [])
    assert "some records of the run before could not be read" in printed(
        capsys, summary(tmp_path, generated_checks=report))


def test_a_carried_failure_is_shown_when_the_own_journal_is_unreadable(tmp_path, capsys):
    earlier = carried(tmp_path, FAILED)
    report = generated_checks.collect(tmp_path / "none", FINAL, ENVIRONMENT, provider_sends=3, earlier=earlier)
    text = printed(capsys, summary(tmp_path, generated_checks=report))
    assert "generated checks: unknown (run journal missing)" in text and "O1 of the run before  [failing]" in text


@pytest.mark.parametrize("damaged", [
    "x", [None], {"checks": "x"}, {"checks": [None]}, {"checks": [{}]}, {"checks": [{"still_failing": True}]},
    {"not_carried": "3"}, {"not_carried": -1}, "without:requirement", "without:tests", "without:products"])
def test_a_damaged_record_never_stops_a_resume_and_is_said(tmp_path, damaged):
    if str(damaged).startswith("without:"):
        good, = carried(tmp_path / "good", FAILED)["checks"]
        damaged = {"checks": [{key: value for key, value in good.items() if key != damaged.partition(":")[2]}]}
    journal(tmp_path, [authored("O1"), executed("O1", "pass")])
    assert generated_checks.failures(tmp_path, ENVIRONMENT, damaged) == {"incomplete": True}
    report = generated_checks.collect(tmp_path, FINAL, ENVIRONMENT, provider_sends=3, earlier=damaged)
    assert report == {**collect(tmp_path), "earlier_run_incomplete": True}


def test_the_counts_and_the_most_important_rows_are_right_with_more_checks_than_fit(tmp_path):
    earlier = carried(tmp_path, [row for ident in ("E1", "E2", "E3") for row in (
        authored(ident), executed(ident, "product_red", FINAL if ident == "E1" else OLDER, "assert 1 == 2"))])
    own = [authored(f"O{index}") for index in range(1, 26)]
    own += [executed("O24", "product_red"), executed("O25", "setup_error")]
    assert collect_counts(continued(tmp_path / "plain", {}, own)) == (25, 5, 20)
    report = continued(tmp_path, earlier, own)
    assert collect_counts(report) == (28, 8, 20)
    assert [(row["check_id"], row["state"]) for row in report["checks"][:6]] == [
        ("O24", "failing"), ("E1", "failing"), ("O25", "could not run"), ("E2", "not run"), ("E3", "not run"),
        ("O1", "not run")]


def collect_counts(report: dict) -> tuple[int, int, int]:
    return report["total"], report["omitted"], len(report["checks"])


def test_carried_failures_are_bounded_and_the_rest_is_counted(tmp_path, capsys):
    rows = [row for index in range(60) for row in (authored(f"O{index}", f"{index} " + "R" * 300),
                                                   executed(f"O{index}", "product_red", observation="x" * 900))]
    found = carried(tmp_path, rows)
    assert len(found["checks"]) == generated_checks.MAX_CARRIED and found["not_carried"] == 20
    assert all(len(row[key]) <= 200 for row in found["checks"] for key in ("requirement", "failure"))
    again = carried(tmp_path / "next", [], found)
    assert again == found
    report = continued(tmp_path, again, [])
    assert collect_counts(report) == (40, 20, 20) and report["earlier_failures_not_listed"] == 20
    assert "and 20 more failed in the run before" in printed(capsys, summary(tmp_path, generated_checks=report))
