"""Bounded host-check execution: run what changed, carry what did not, never pass off stale results.

The executor is replaced by a recording fake, so these tests exercise the per-revision
planning in ``execute_current`` without starting sandboxed check processes.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import kernel_witness_bounds as bounds
import kernel_witness_execution as execution
import pytest
from kernel_witness_execution import current_verdicts, execute_current


class Journal:
    def __init__(self):
        self.events = []

    def emit(self, kind, **fields):
        self.events.append((kind, fields))

    def of(self, kind):
        return [fields for name, fields in self.events if name == kind]


@pytest.fixture
def rail(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    for name in ("STATEFRAME_WITNESS_EXECUTION", "STATEFRAME_DECOMP_ATOMS", "STATEFRAME_WITNESS_DECOUPLED",
                 "STATEFRAME_VISIBLE_NO_BREAK", bounds.MAX_RUNS_ENV, bounds.REVISION_BUDGET_ENV):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "sample").mkdir()
    (tmp_path / "sample" / "__init__.py").write_text("", encoding="utf-8")
    for module in ("alpha", "beta", "gamma"):
        (tmp_path / "sample" / f"{module}.py").write_text("def value():\n    return 0\n", encoding="utf-8")
    (tmp_path / "tests" / "_witness").mkdir(parents=True)
    records = {}
    state = {"blind_witnesses": records}
    journal = Journal()
    outcomes: dict[str, str] = {}
    calls: list[tuple[str, str]] = []

    def fake_execute_file(root, ident, path, digest, revision, journal, timeout, **kwargs):
        calls.append((ident, revision))
        return [execution._verdict(ident, f"{path}::test_{ident}_behavior", revision,
                                   outcomes.get(ident, "pass"), "observed")]

    monkeypatch.setattr(execution, "_execute_file", fake_execute_file)

    def add(ident, module):
        source = f"from sample.{module} import value\n\ndef test_{ident}_behavior():\n    assert value() == 0\n"
        path = f"tests/_witness/test_W_{ident}.py"
        (tmp_path / path).write_text(source, encoding="utf-8")
        records[ident] = {"path": path, "sha256": hashlib.sha256(source.encode()).hexdigest(),
                          "status": "authored"}

    def edit(relative, text):
        (tmp_path / relative).write_text(text, encoding="utf-8")

    def refresh(continue_waiting=False):
        calls.clear()
        execute_current(tmp_path, state, journal, continue_waiting=continue_waiting)
        return sorted(ident for ident, _revision in calls)

    return SimpleNamespace(add=add, edit=edit, refresh=refresh, state=state, journal=journal,
                           outcomes=outcomes, root=tmp_path)


def _current(rail):
    return {row.obligation_id: row.outcome for row in current_verdicts(rail.state)}


def test_unbounded_default_runs_every_check_on_every_revision(rail):
    rail.add("O1", "alpha")
    rail.add("O2", "beta")
    assert rail.refresh() == ["O1", "O2"]
    rail.edit("sample/alpha.py", "def value():\n    return 1\n")
    assert rail.refresh() == ["O1", "O2"]
    assert rail.journal.of(bounds.EVENT) == []
    assert "bounded" not in rail.state["witness_execution"]


def test_only_checks_reaching_a_changed_file_run(rail, monkeypatch):
    monkeypatch.setenv(bounds.MAX_RUNS_ENV, "10")
    rail.add("O1", "alpha")
    rail.add("O2", "beta")
    assert rail.refresh() == ["O1", "O2"]
    first_revision = rail.journal.of(bounds.EVENT)[-1]["revision"]

    rail.edit("sample/alpha.py", "def value():\n    return 1\n")
    assert rail.refresh() == ["O1"]

    event = rail.journal.of(bounds.EVENT)[-1]
    assert event["carried"] == {"O2": first_revision}
    assert event["ran"] == ["O1"] and event["skipped"] == {}
    revision = rail.state["witness_execution"]["revision"]
    assert all(row.revision == revision for row in current_verdicts(rail.state))
    assert _current(rail) == {"O1": "pass", "O2": "pass"}
    executed = [fields["obligation_id"] for fields in rail.journal.of("witness_executed")]
    assert executed == ["O1", "O2", "O1"]


@pytest.mark.parametrize("changed", ["sample/conftest.py", "notes.txt"])
def test_unattributable_changes_rerun_every_check(rail, monkeypatch, changed):
    monkeypatch.setenv(bounds.MAX_RUNS_ENV, "10")
    rail.add("O1", "alpha")
    rail.add("O2", "beta")
    rail.refresh()
    rail.edit(changed, "x = 1\n")
    assert rail.refresh() == ["O1", "O2"]


def test_run_cap_skips_and_never_presents_a_stale_result_as_current(rail, monkeypatch):
    monkeypatch.setenv(bounds.MAX_RUNS_ENV, "1")
    rail.outcomes.update({"O1": "pass", "O2": "product_red", "O3": "pass"})
    rail.add("O1", "alpha")
    rail.add("O2", "beta")
    rail.add("O3", "gamma")
    assert rail.refresh() == ["O1"]
    assert rail.journal.of(bounds.EVENT)[-1]["skipped"] == {"O2": "run_cap", "O3": "run_cap"}
    # Second revision: a never-observed check goes first.
    rail.edit("sample/gamma.py", "def value():\n    return 2\n")
    assert rail.refresh() == ["O2"]
    assert _current(rail) == {"O1": "pass", "O2": "product_red"}
    red_revision = rail.state["witness_execution"]["revision"]

    # Third revision touches the red's module; the cap is spent on the never-run O3 first.
    rail.edit("sample/beta.py", "def value():\n    return 3\n")
    assert rail.refresh() == ["O3"]
    current = rail.state["witness_execution"]["revision"]
    assert "O2" not in _current(rail)
    kept = [row for row in rail.state["witness_execution"]["receipts"] if row["obligation_id"] == "O2"]
    assert [row["revision"] for row in kept] == [red_revision] and red_revision != current
    assert rail.journal.of(bounds.EVENT)[-1]["skipped"] == {"O2": "run_cap"}


def test_time_budget_stops_further_runs():
    ticks = iter([0.0, 0.5, 2.0, 2.0])
    plan = bounds.RevisionPlan(None, "sha256:r", {}, {}, (0, 1.0), clock=lambda: next(ticks))
    assert plan.admit() is None
    plan.note_run("O1")
    assert plan.admit() == "time_budget"


def test_workspace_failure_is_retried_instead_of_carried(rail, monkeypatch):
    monkeypatch.setenv(bounds.MAX_RUNS_ENV, "1")
    rail.add("O1", "alpha")
    observe = execution._execute_file

    def unavailable(root, ident, path, digest, revision, journal, timeout, **kwargs):
        return [execution._verdict(ident, f"{path}::test_{ident}_behavior", revision,
                                   "setup_error", "WorkspaceError: temporary failure")]

    monkeypatch.setattr(execution, "_execute_file", unavailable)
    rail.refresh()
    assert _current(rail) == {"O1": "setup_error"}
    monkeypatch.setattr(execution, "_execute_file", observe)
    assert rail.refresh() == ["O1"]
    assert _current(rail) == {"O1": "pass"}


@pytest.mark.parametrize("value", ["inf", "1e309"])
def test_nonfinite_wall_time_is_refused(value):
    with pytest.raises(ValueError, match=bounds.REVISION_BUDGET_ENV):
        bounds.bounds({bounds.REVISION_BUDGET_ENV: value})


@pytest.mark.parametrize("value", ["-1", "abc", "nan"])
def test_malformed_bounds_are_refused(value):
    with pytest.raises(ValueError):
        bounds.bounds({bounds.MAX_RUNS_ENV: value} if value != "nan"
                      else {bounds.REVISION_BUDGET_ENV: value})


def test_checkpointed_tree_snapshots_are_bounded():
    revisions = [f"sha256:{index:064x}" for index in range(20)]
    observed = {f"O{index}": [revision, index] for index, revision in enumerate(revisions)}
    trees = {revision: {"a.py": str(index)} for index, revision in enumerate(revisions)}
    plan = bounds.RevisionPlan(None, "sha256:now", {"bounded": {"observed": observed, "trees": trees,
                                                                "sequence": 20}},
                               {"a.py": "now"}, (5, 0))
    state = plan.state(list(observed))
    assert len(state["trees"]) == bounds.MAX_KEPT_TREES
    assert revisions[-1] in state["trees"] and revisions[0] not in state["trees"]
    # A check whose tree was dropped is treated as affected and runs again.
    later = bounds.RevisionPlan(None, "sha256:next", {"bounded": state}, {"a.py": "now"}, (5, 0))
    assert later.unaffected("O0", "tests/_witness/test_W_O0.py") is False


def test_with_the_finish_panel_a_first_run_is_free_and_known_failures_rerun_first(rail, monkeypatch):
    monkeypatch.setenv(bounds.MAX_RUNS_ENV, "1")
    monkeypatch.setattr("kernel_finish_panel.enabled", lambda: True)
    rail.outcomes["O3"] = "product_red"
    for ident, module in (("O1", "alpha"), ("O2", "beta"), ("O3", "gamma")):
        rail.add(ident, module)
    assert rail.refresh() == ["O1", "O2", "O3"]
    assert rail.journal.of(bounds.EVENT)[-1]["skipped"] == {}
    assert rail.refresh() == []
    # A change to every module leaves one rerun: the known failure takes it.
    rail.edit("conftest.py", "")
    assert rail.refresh() == ["O3"]
    assert rail.journal.of(bounds.EVENT)[-1]["skipped"] == {"O1": "run_cap", "O2": "run_cap"}


def test_with_the_finish_panel_checks_left_by_the_time_limit_run_on_the_next_step(rail, monkeypatch):
    monkeypatch.setenv(bounds.REVISION_BUDGET_ENV, "5")
    monkeypatch.setattr("kernel_finish_panel.enabled", lambda: True)
    now = [0.0]

    class Clocked(bounds.RevisionPlan):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs, clock=lambda: now[0])

        def note_run(self, ident, **kwargs):
            super().note_run(ident, **kwargs)
            now[0] += 6

    monkeypatch.setattr(bounds, "RevisionPlan", Clocked)
    rail.add("O1", "alpha")
    rail.add("O2", "beta")
    assert rail.refresh() == ["O1"]
    # A restored step rebuilds the request it saved; only a new step goes on.
    assert rail.refresh() == []
    assert rail.refresh(continue_waiting=True) == ["O2"] and rail.refresh(continue_waiting=True) == []
    assert set(_current(rail)) == {"O1", "O2"}


def test_with_the_finish_panel_a_regressed_check_always_reruns(rail, monkeypatch):
    monkeypatch.setenv(bounds.MAX_RUNS_ENV, "1")
    monkeypatch.setattr("kernel_finish_panel.enabled", lambda: True)
    rail.outcomes["O1"] = "product_red"
    for ident, module in (("O1", "alpha"), ("O2", "beta"), ("O3", "gamma")):
        rail.add(ident, module)
    rail.refresh()
    rail.outcomes["O2"] = "product_red"
    rail.edit("sample/beta.py", "def value():\n    return 1\n")
    assert rail.refresh() == ["O2"] and execution.regressed_receipts(rail.state)
    rail.edit("conftest.py", "")
    assert rail.refresh() == ["O1", "O2"]
    assert {row.obligation_id for row in execution.open_product_reds(rail.state)} == {"O1", "O2"}
    assert len(execution.regressed_receipts(rail.state)) == 2
