"""Done is refused while a task-named export is missing, even when its witness only failed construction."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from kernel_done_deferral import decide, has_open_reds, has_pending_deferral
from kernel_measurement import AuditJournal, iter_journal_records
from kernel_witness_execution import _EXECUTED_ROOTS, _tree_revision

TASK = "Add `lanternkit.ReplayRejected` so callers can catch a rejected replay."
IMPORT_ERROR = "construction: ImportError: cannot import name 'ReplayRejected' from 'lanternkit' (/w/lanternkit/__init__.py)"


@pytest.fixture(autouse=True)
def _switches(monkeypatch):
    monkeypatch.setenv("STATEFRAME_DONE_DEFERRAL", "on")
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "on")
    monkeypatch.setenv("STATEFRAME_DECOMP_ATOMS", "off")
    monkeypatch.setenv("STATEFRAME_WITNESS_DECOUPLED", "off")


def _product(tmp_path, source="class SignalRelay:\n    pass\n"):
    # The journal lives beside the workspace, never inside the tree being revisioned.
    root = tmp_path / "workspace"
    package = root / "lanternkit"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text(source)
    return root


def _runtime(root, observations, *, task=TASK, row_revision=None):
    revision = _tree_revision(root)
    rows = [{
        "obligation_id": f"O{i}", "node_id": f"tests/test_replay.py::test_{i}",
        "revision": row_revision or revision, "outcome": "setup_error",
        "observation": text, "receipt_id": f"receipt-{i}",
    } for i, text in enumerate(observations)]
    rail = {"witness_execution": {"revision": revision, "receipts": rows, "delivered": {}}}
    runtime = SimpleNamespace(
        owner=SimpleNamespace(root=root, current_step=3), _blind_witness_state=rail, _issue_task_text=task,
    )
    _EXECUTED_ROOTS[id(rail)] = root
    return runtime


def _decide(tmp_path, runtime):
    return decide(runtime, AuditJournal(tmp_path / "journal", "fixture", {}))


def test_missing_task_named_import_defers_done(tmp_path):
    runtime = _runtime(_product(tmp_path), [IMPORT_ERROR])
    payload = _decide(tmp_path, runtime)
    assert payload["exports"] == ["lanternkit does not export ReplayRejected (named in the task)"]
    assert payload["reds"] == []
    assert has_pending_deferral(runtime) and not has_open_reds(runtime)


def test_name_not_in_task_stays_a_construction_error(tmp_path):
    other = IMPORT_ERROR.replace("ReplayRejected", "ProbeFault")
    runtime = _runtime(_product(tmp_path), [other])
    assert _decide(tmp_path, runtime) is None
    assert not has_pending_deferral(runtime)


def test_exported_name_is_not_deferred(tmp_path):
    root = _product(tmp_path, "class ReplayRejected(Exception):\n    pass\n")
    assert _decide(tmp_path, _runtime(root, [IMPORT_ERROR])) is None


def test_reexported_name_is_not_deferred(tmp_path):
    root = _product(tmp_path, "from lanternkit.errors import ReplayRejected\n")
    assert _decide(tmp_path, _runtime(root, [IMPORT_ERROR])) is None


@pytest.mark.parametrize("source", [
    "def factory():\n    class ReplayRejected(Exception): pass\n    return ReplayRejected",
    "async def load():\n    from errors import Fault as ReplayRejected",
    "class Registry:\n    ReplayRejected = ValueError",
    "class Registry:\n    def __getattr__(self, name): return ValueError",
    "values = [ReplayRejected for ReplayRejected in range(2)]",
    "factory = lambda: (ReplayRejected := ValueError)",
])
def test_nested_names_do_not_satisfy_a_module_import(tmp_path, source):
    root = _product(tmp_path, source)
    payload = _decide(tmp_path, _runtime(root, [IMPORT_ERROR]))
    assert payload["exports"] == ["lanternkit does not export ReplayRejected (named in the task)"]


def test_nested_name_needs_current_frozen_evidence_and_clears_after_publication(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "off")
    monkeypatch.setenv("STATEFRAME_WITNESS_DECOUPLED", "on")
    monkeypatch.setenv("STATEFRAME_DECOMP_ATOMS", "on")
    root = _product(tmp_path, "class Registry:\n    ReplayRejected = ValueError\n")
    runtime = _runtime(root, [IMPORT_ERROR])
    rail = runtime._blind_witness_state
    source = {"node": rail["witness_execution"]["receipts"][0]["node_id"], "sha256": "a" * 64}
    rail["decomp_atom_checks"] = {"O0": source}
    rail["witness_execution"].update(decomp_atoms=True, sources={"O0": {**source, "sha256": "b" * 64}})
    assert _decide(tmp_path, runtime) is None
    rail["witness_execution"]["sources"] = {"O0": source}
    assert _decide(tmp_path, runtime)["exports"]
    (root / "lanternkit" / "__init__.py").write_text("ReplayRejected = ValueError\n")
    assert _decide(tmp_path, runtime) is None


@pytest.mark.parametrize("source", [
    "if enabled:\n    from errors import Fault as ReplayRejected",
    "def publish():\n    global ReplayRejected\n    ReplayRejected = ValueError\npublish()",
    "def factory(default=(ReplayRejected := ValueError)): pass",
    "factory = lambda default=(ReplayRejected := ValueError): default",
    "match data:\n    case {**ReplayRejected}: pass",
    "values = [(ReplayRejected := item) for item in errors]",
    "def __getattr__(name): return ValueError",
    "from errors import resolve as __getattr__",
    "globals()[name] = ValueError",
    "exec(source)",
])
def test_possible_module_exports_are_left_alone(tmp_path, source):
    root = _product(tmp_path, source)
    assert _decide(tmp_path, _runtime(root, [IMPORT_ERROR])) is None


def test_stale_verdict_does_not_count(tmp_path):
    root = _product(tmp_path)
    assert _decide(tmp_path, _runtime(root, [IMPORT_ERROR], row_revision="sha256:old")) is None
    runtime = _runtime(root, [IMPORT_ERROR])
    (root / "lanternkit" / "extra.py").write_text("VALUE = 1\n")  # tree moved after the run
    assert _decide(tmp_path, runtime) is None


@pytest.mark.parametrize("observation,task,fact", [
    ("construction: ModuleNotFoundError: No module named 'lanternkit.replay'",
     "Create the module `lanternkit.replay` for replay handling.",
     "lanternkit does not export replay (named in the task)"),
    ("construction: AttributeError: module 'lanternkit' has no attribute 'ReplayRejected'",
     TASK, "lanternkit does not export ReplayRejected (named in the task)"),
])
def test_other_missing_name_forms(tmp_path, observation, task, fact):
    runtime = _runtime(_product(tmp_path), [observation], task=task)
    assert _decide(tmp_path, runtime)["exports"] == [fact]


def test_missing_module_that_exists_is_not_deferred(tmp_path):
    root = _product(tmp_path)
    (root / "lanternkit" / "replay.py").write_text("VALUE = 1\n")
    runtime = _runtime(root, ["construction: ModuleNotFoundError: No module named 'lanternkit.replay'"],
                       task="Create the module `lanternkit.replay` for replay handling.")
    assert _decide(tmp_path, runtime) is None


def test_switch_off_returns_none(tmp_path, monkeypatch):
    runtime = _runtime(_product(tmp_path), [IMPORT_ERROR])
    monkeypatch.setenv("STATEFRAME_DONE_DEFERRAL", "off")
    assert _decide(tmp_path, runtime) is None
    assert not has_pending_deferral(runtime)


def test_refusal_repeats_until_resolved(tmp_path):
    root = _product(tmp_path)
    runtime = _runtime(root, [IMPORT_ERROR])
    for _ in range(2):
        assert _decide(tmp_path, runtime)["exports"]
    (root / "lanternkit" / "__init__.py").write_text("class ReplayRejected(Exception):\n    pass\n")
    runtime = _runtime(root, [IMPORT_ERROR])
    assert _decide(tmp_path, runtime) is None


def test_file_only_task_names_no_exports(tmp_path):
    runtime = _runtime(_product(tmp_path), [IMPORT_ERROR], task="update labels.py so the title is bold")
    assert _decide(tmp_path, runtime) is None


def test_several_witnesses_on_one_name_dedupe(tmp_path):
    runtime = _runtime(_product(tmp_path), [IMPORT_ERROR] * 4)
    assert len(_decide(tmp_path, runtime)["exports"]) == 1


def test_wildcard_module_cannot_be_confirmed_missing(tmp_path):
    runtime = _runtime(_product(tmp_path, "from lanternkit.impl import *\n"), [IMPORT_ERROR])
    assert _decide(tmp_path, runtime) is None


def test_pending_deferral_has_no_side_effects(tmp_path):
    runtime = _runtime(_product(tmp_path), [IMPORT_ERROR])
    journal_dir = tmp_path / "journal"
    assert has_pending_deferral(runtime)
    assert not journal_dir.exists() or not any(journal_dir.rglob("*.jsonl"))


def test_no_task_text_means_no_exports(tmp_path):
    runtime = _runtime(_product(tmp_path), [IMPORT_ERROR], task="")
    assert _decide(tmp_path, runtime) is None


def test_pending_deferral_is_true_for_open_reds(tmp_path):
    root = _product(tmp_path)
    runtime = _runtime(root, [])
    row = {"obligation_id": "O9", "node_id": "tests/test_relay.py::test_x", "revision": _tree_revision(root),
           "outcome": "product_red", "observation": "assert 1 == 2", "receipt_id": "receipt-9"}
    runtime._blind_witness_state["witness_execution"]["receipts"].append(row)
    assert has_pending_deferral(runtime) and has_open_reds(runtime)


def test_first_missing_name_lists_every_task_named_gap_in_that_module(tmp_path):
    # Python names only the first failing import; the fact lists the module's other gaps too.
    task = ("Add `lanternkit.ReplayRejected` and `lanternkit.ProbeFault`; keep "
            "`lanternkit.SignalRelay` and add `beaconkit.PulseLost`.")
    root = _product(tmp_path)
    (root / "beaconkit").mkdir()
    (root / "beaconkit" / "__init__.py").write_text("")
    assert sorted(_decide(tmp_path, _runtime(root, [IMPORT_ERROR], task=task))["exports"]) == [
        "lanternkit does not export ProbeFault (named in the task)",
        "lanternkit does not export ReplayRejected (named in the task)",
    ]


def test_unchanged_gap_is_accepted_and_disclosed_after_three_deferrals(tmp_path):
    # A run must always end: after the cap, done is accepted and the gap rides the delivery receipt.
    from kernel_done_deferral import DISCLOSED_GAPS_ATTR, EXPORT_DEFERRAL_LIMIT
    journal = AuditJournal(tmp_path / "journal", "fixture", {})
    runtime = _runtime(_product(tmp_path), [IMPORT_ERROR])
    runtime.journal = journal
    for _ in range(EXPORT_DEFERRAL_LIMIT):
        assert decide(runtime, journal)["exports"]
    assert not has_pending_deferral(runtime)
    assert decide(runtime, journal) is None
    fact = "lanternkit does not export ReplayRejected (named in the task)"
    assert getattr(runtime, DISCLOSED_GAPS_ATTR) == [fact]
    disclosed = [row for row in iter_journal_records(journal.path) if row.get("kind") == "done_export_gap_disclosed"]
    assert disclosed and disclosed[-1]["exports"] == [fact]
    assert decide(runtime, journal) is None


def test_changed_gap_resets_the_deferral_count(tmp_path):
    from kernel_done_deferral import EXPORT_DEFERRAL_LIMIT
    task = "Add `lanternkit.ReplayRejected` and `lanternkit.ProbeFault`."
    journal = AuditJournal(tmp_path / "journal", "fixture", {})
    root = _product(tmp_path)
    runtime = _runtime(root, [IMPORT_ERROR], task=task)
    for _ in range(EXPORT_DEFERRAL_LIMIT - 1):
        assert len(decide(runtime, journal)["exports"]) == 2
    (root / "lanternkit" / "__init__.py").write_text("class SignalRelay:\n    pass\nclass ProbeFault(Exception):\n    pass\n")
    runtime = _runtime(root, [IMPORT_ERROR], task=task)
    for _ in range(EXPORT_DEFERRAL_LIMIT):
        assert decide(runtime, journal)["exports"] == ["lanternkit does not export ReplayRejected (named in the task)"]
    assert decide(runtime, journal) is None


def test_open_reds_are_never_capped(tmp_path):
    from kernel_done_deferral import _export_deferrals
    history = [{"kind": "done_deferred", "reds": ["r"], "exports": []}] * 5
    assert _export_deferrals(history, ["x"]) == 0


def test_disclosed_gaps_reach_the_stored_receipt():
    import inspect
    import kernel_done_is_submit_authority as authority
    source = inspect.getsource(authority)
    assert 'stored_fields["disclosed_gaps"]' in source and "_done_disclosed_export_gaps" in source
