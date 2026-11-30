"""Regression coverage for witness triage in the emitted obligation report."""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from _stateframe_home import isolated_stateframe_home
from kernel_live_projection import WorkspaceViewStore
from kernel_request_reprepare import PreparationInput, RequestPreparationContractError

from stateframe.engine import kernel_blind_witness as witness
from stateframe.engine.kernel_obligation_ledger import Ledger
from stateframe.engine.probes import react_repair


class _Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def emit(self, kind: str, **fields: object) -> None:
        self.events.append((kind, fields))


@pytest.fixture
def _quarantine_binding(tmp_path):
    root = tmp_path / "repo"
    path = "tests/_witness/test_W_O1.py"
    source = root / path
    source.parent.mkdir(parents=True)
    content = b"def test_O1():\n    assert True\n"
    source.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    archive = "tests/_witness/dropped_test_W_O1.py"
    (root / "api.py").write_text("VALUE = 1\n")
    (root / "tests/test_public.py").write_text("from api import VALUE\n")
    store = WorkspaceViewStore(root, "fixture")
    mutations = []

    def note_mutation(paths, outcome):
        mutations.append((paths, outcome))
        return store.note_mutation(paths, outcome)

    runtime = SimpleNamespace(
        binding=lambda: store.current_view().as_binding(),
        current_view=store.current_view,
        note_mutation=note_mutation,
        mutations=mutations,
    )
    return root, path, archive, digest, runtime


def test_quarantine_rebinds_only_the_owned_archive_and_resumes_without_it_again(_quarantine_binding):
    root, path, archive, digest, runtime = _quarantine_binding
    before = runtime.binding()
    assert witness._archive_dropped_witness(root, path, digest) == archive

    react_repair._bind_blind_witness_quarantines(runtime, before, {path: (archive, digest)})

    after = runtime.binding()
    assert runtime.mutations == [((path, archive), "blind_witness_quarantine")]
    assert after["product_revision"] == before["product_revision"]
    assert after["test_harness_revision"] != before["test_harness_revision"]
    assert after["harness_files"] == {
        "tests/test_public.py": before["harness_files"]["tests/test_public.py"],
        archive: "sha256:" + digest,
    }

    # This is also the no-new-quarantine path after restoring a prior setup drop.
    react_repair._bind_blind_witness_quarantines(runtime, after, {})
    assert runtime.binding() == after
    assert len(runtime.mutations) == 1


@pytest.mark.parametrize("drift", ["product", "public-test", "archive-bytes", "restored-source", "race", "no-receipt"])
def test_quarantine_cannot_adopt_unowned_changes(_quarantine_binding, drift):
    root, path, archive, digest, runtime = _quarantine_binding
    before = runtime.binding()
    assert witness._archive_dropped_witness(root, path, digest) == archive
    receipts = {path: (archive, digest)}
    if drift == "product":
        (root / "api.py").write_text("VALUE = 2\n")
    elif drift == "public-test":
        (root / "tests/test_public.py").write_text("VALUE = 2\n")
    elif drift == "archive-bytes":
        (root / archive).write_text("# replaced archive\n")
    elif drift == "restored-source":
        (root / path).write_bytes((root / archive).read_bytes())
    elif drift == "race":
        note_mutation = runtime.note_mutation

        def mutating_notice(paths, outcome):
            note_mutation(paths, outcome)
            (root / "tests/unrelated.py").write_text("changed = True\n")

        runtime.note_mutation = mutating_notice
    else:
        receipts = {}

    with pytest.raises(RequestPreparationContractError, match="workspace changed during witness quarantine"):
        react_repair._bind_blind_witness_quarantines(runtime, before, receipts)


@pytest.mark.parametrize("invalid", ["wrong-digest", "wrong-path", "already-owned"])
def test_quarantine_rejects_invalid_move_receipts(_quarantine_binding, invalid):
    root, path, archive, digest, runtime = _quarantine_binding
    if invalid == "already-owned":
        (root / archive).write_bytes((root / path).read_bytes())
    before = runtime.binding()
    claimed_digest = "0" * 64 if invalid == "wrong-digest" else digest
    claimed_archive = "tests/arbitrary.py" if invalid == "wrong-path" else archive

    with pytest.raises(RequestPreparationContractError, match="lacks an exact owned move"):
        react_repair._bind_blind_witness_quarantines(
            runtime, before, {path: (claimed_archive, claimed_digest)},
        )
    assert runtime.mutations == []


def test_archive_produces_no_move_receipt_for_collisions_or_unowned_content(_quarantine_binding):
    root, path, archive, digest, _ = _quarantine_binding
    original = (root / path).read_bytes()
    assert witness._archive_dropped_witness(root, path, "0" * 64) is None
    assert not (root / archive).exists()
    (root / archive).write_bytes(b"pre-existing archive")

    assert witness._archive_dropped_witness(root, path, digest) is None
    assert (root / path).read_bytes() == original
    assert (root / archive).read_bytes() == b"pre-existing archive"


def test_quarantine_does_not_relax_the_next_presend_binding(_quarantine_binding):
    root, path, archive, digest, runtime = _quarantine_binding
    before = runtime.binding()
    assert witness._archive_dropped_witness(root, path, digest) == archive
    react_repair._bind_blind_witness_quarantines(runtime, before, {path: (archive, digest)})
    runtime.current_request_id = "next-solver-request"
    runtime.owner = SimpleNamespace(current_request_id=runtime.current_request_id)
    runtime.prepared_binding = runtime.binding()
    capture = SimpleNamespace(request_id=runtime.current_request_id, step=2)
    assert PreparationInput.capture(capture, runtime, {}).request_id == runtime.current_request_id

    (root / "api.py").write_text("VALUE = 3\n")
    with pytest.raises(RequestPreparationContractError, match="preparation binding changed before send"):
        PreparationInput.capture(capture, runtime, {})


def test_failed_triage_cannot_publish_an_unreceipted_quarantine(_quarantine_binding, monkeypatch):
    import kernel_blind_witness as live_witness

    root, path, archive, digest, runtime = _quarantine_binding

    def interrupted_triage(*_args, **_kwargs):
        assert witness._archive_dropped_witness(root, path, digest) == archive
        raise OSError("interrupted after host write")

    monkeypatch.setattr(live_witness, "triage_witnesses", interrupted_triage)
    journal = _Journal()
    with pytest.raises(RequestPreparationContractError, match="workspace changed during witness quarantine"):
        react_repair._triage_blind_witness_completion(
            root, runtime=runtime, initialization_failed=False, state={},
            witness_journal=journal, audit_journal=journal,
        )


def _function(tree: ast.AST, name: str) -> ast.FunctionDef:
    return next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _calls_named(node: ast.AST, name: str) -> list[ast.Call]:
    calls = [
        call for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and (
            isinstance(call.func, ast.Name) and call.func.id == name
            or isinstance(call.func, ast.Attribute) and call.func.attr == name
        )
    ]
    return sorted(calls, key=lambda call: call.lineno)


def test_live_react_repair_triages_before_the_report_emitting_gate() -> None:
    tree = ast.parse(Path(react_repair.__file__).read_text(encoding="utf-8"))
    work = _function(tree, "work")
    triage_completion = _function(tree, "_triage_blind_witness_completion")
    triage_calls = _calls_named(triage_completion, "triage_witnesses")
    witness_gate_calls = _calls_named(triage_completion, "witness_gate")

    assert len(triage_calls) == len(witness_gate_calls) == 1
    assert triage_calls[0].lineno < witness_gate_calls[0].lineno

    # `done` submission and ordinary completion share the helper, but each must
    # triage before its own obligation gate can emit a final report.
    completion_sites = _calls_named(work, "_triage_blind_witness_completion")
    obligation_gates = _calls_named(work, "inworld_obligation_gate")
    assert len(completion_sites) == len(obligation_gates) == 2
    for completion, obligation_gate in zip(completion_sites, obligation_gates):
        assert completion.lineno < obligation_gate.lineno
        assert any(
            keyword.arg == "witness_result"
            and isinstance(keyword.value, ast.Name)
            and keyword.value.id == "_witness_result"
            for keyword in obligation_gate.keywords
        )

    live_gate = _function(tree, "inworld_obligation_gate")
    spec_gate_calls = _calls_named(live_gate, "_spec_obligation_done_gate")
    assert len(spec_gate_calls) == 1
    assert any(
        keyword.arg == "witness_result"
        and isinstance(keyword.value, ast.Name)
        and keyword.value.id == "witness_result"
        for keyword in spec_gate_calls[0].keywords
    )

    spec_gate = _function(tree, "_spec_obligation_done_gate")
    report_calls = [
        call for call in _calls_named(spec_gate, "final_report")
        if len(call.args) == 1
        and isinstance(call.args[0], ast.Name)
        and call.args[0].id == "witness_result"
    ]
    report_emissions = _calls_named(spec_gate, "emit_final_report")
    assert len(report_calls) == len(report_emissions) == 2
    assert all(
        report.lineno < emission.lineno
        for report, emission in zip(report_calls, report_emissions)
    )


def test_setup_dropped_witness_is_in_emitted_live_obligation_report(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setattr(witness, "WITNESS_PROCESS_TIMEOUT_SECONDS", 10)

    root = tmp_path / "repo"
    root.mkdir()
    (root / "api.py").write_text(
        "def public_result(value: int) -> int:\n"
        "    return value * 2\n",
        encoding="utf-8",
    )
    obligation = {
        "id": "O1",
        "clause": "1",
        "obligation": "The public result follows the task requirement.",
        "check": "Call the public API and assert its result.",
    }
    run_state: dict[str, object] = {
        "spec_obligations": {"obligations": [obligation]},
    }
    journal = _Journal()
    witness_journal = react_repair._BlindWitnessRunJournal(run_state, journal)
    witness_source = (
        "import pytest\n\n"
        "@pytest.fixture\n"
        "def witness_setup():\n"
        "    missing_fixture_setup_name()\n\n"
        "from api import public_result\n\n"
        "def test_O1_fixture_setup(witness_setup):\n"
        "    assert public_result(3) == 6\n"
    )
    paths = witness.author_witnesses(
        [obligation],
        spec_text="The public result follows the task requirement.",
        repo_root=root,
        call=lambda _prompt, _max_tokens: witness_source,
        window=4096,
        cap=1024,
        journal=witness_journal,
    )
    assert paths == {"O1": "tests/_witness/test_W_O1.py"}

    triage_result = witness.triage_witnesses(root, paths, journal=witness_journal)
    assert triage_result["dropped_invalid"] == ["O1"]
    assert witness.witness_gate(run_state, triage_result["receipts"]) == (True, (), "")

    ledger = Ledger([obligation], journal=journal, repo_root=root)
    gate_state: dict[str, object] = {}
    decisions = [
        react_repair.inworld_obligation_gate(
            {}, (), (), spec_enabled=True, spec_ledger=ledger,
            spec_gate_state=gate_state, journal=journal, witness_result=triage_result,
        )
        for _ in range(4)
    ]

    assert [allowed for allowed, _ in decisions] == [False, False, False, True]
    event_kinds = [kind for kind, _ in journal.events]
    dropped_index = event_kinds.index("blind_witness_dropped")
    merged_index = event_kinds.index("spec_obligation_witness_triage_merged")
    report_index = event_kinds.index("spec_obligations_final_report")
    assert dropped_index < merged_index < report_index
    merged_event = journal.events[merged_index][1]
    assert merged_event["statuses"]["O1"] == "witness dropped (setup)"
    report_event = next(
        fields for kind, fields in journal.events if kind == "spec_obligations_final_report")
    report = report_event["report"]
    assert report["UNMET"] == ["O1"]
    assert report["witnesses"]["O1"]["status"] == "witness dropped (setup)"
