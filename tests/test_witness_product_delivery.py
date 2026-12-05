"""Native CLI delivers the requested product while retaining witness evidence."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import enginecheck
import pytest
from kernel_blind_witness import (
    WITNESS_EVENTS_KEY,
    WITNESS_STATE_KEY,
    project_witness_product,
    release_mutated_witness_paths,
)
from kernel_final_delivery_import import _publish_restored_candidate
from kernel_stateframe_resume import (
    capture_owner_restore,
    restore_owner_state,
    validate_owner_restore,
)
from kernel_workspace_candidate import _project_witness_tree
from kernel_workspace_tree import File, directory, lookup
from test_jit_wire_delivery_e2e import ROOT, _step

from stateframe.best_checkpoint import export_capture
from stateframe.runner import final_candidate

CHECK = "tests/test_counter.py"
WITNESS = "tests/_witness/test_W_O1.py"
COLLISION = "tests/_witness/test_W_O2.py"
ORIGINAL_TEST = b"def test_existing():\r\n    assert True\r\n"
CLAUSE = "DESIGN.md must explain why the public count is stable."
COLLISION_CLAUSE = "DESIGN.md must describe the public count."
DESIGN = "# Count design\n\nThe count is stable because it is a constant.\n"
WITNESS_SOURCE = b"from counter import COUNT\n\ndef test_O1_count_is_stable():\n    assert COUNT == 2\n"
AUTHOR = _step("decide2_answer", source=WITNESS_SOURCE.decode())
USER_TEST = "tests/_witness/test_user.py"
USER_TEST_SOURCE = b"from counter import COUNT\n\ndef test_user_count():\n    assert COUNT == 2\n"


def _obligation(ident: str, clause: str, path: str) -> dict:
    return {
        "id": ident, "clause": "intro", "obligation": clause,
        "check": "Test that the constant stays at two.", "files": [path],
        "source": {"clause": "intro", "quote": clause},
    }


@pytest.mark.host_sandbox
@pytest.mark.parametrize("in_place", [False, True])
def test_native_docs_witness_stays_out_of_product(tmp_path: Path, in_place: bool) -> None:
    trace = enginecheck.run(enginecheck.Scenario(
        files={
            "counter.py": b"COUNT = 2\n",
            CHECK: b"from counter import COUNT\n\ndef test_count():\n    assert COUNT == 2\n",
            COLLISION: ORIGINAL_TEST,
        },
        task=f"Create DESIGN.md. {COLLISION_CLAUSE} {CLAUSE}",
        steps=[
            _step("spec_obligations_answer", obligations=[
                _obligation("O1", CLAUSE, "DESIGN.md"),
                _obligation("O2", COLLISION_CLAUSE, "DESIGN.md"),
            ]),
            _step("file_create", path="DESIGN.md", content=DESIGN),
            AUTHOR,
            _step("run_tests", target=CHECK),
            _step("done", summary="Documented the stable public count."),
        ],
        cli_args=("--no-run-environment", "--check", CHECK, "--target", "counter.py",
                  *(("--in-place",) if in_place else ())),
    ), tmp_path)
    assert trace.exit_code == 0, trace.output
    summary = json.loads((trace.run_dir / "summary.json").read_bytes())
    assert summary["engine_result"] == "SUBMITTED", trace.output
    assert any(row.get("kind") == "blind_witness_authored" and row.get("path") == WITNESS
               and row.get("sha256") == sha256(WITNESS_SOURCE).hexdigest() for row in trace.events)
    assert any(row.get("kind") == "witness_executed" and row.get("obligation_id") == "O1"
               and row.get("outcome") == "pass" for row in trace.events)
    assert any(row.get("kind") == "blind_witness_missing" and row.get("id") == "O2"
               and row.get("reason") == "witness_path_already_exists" for row in trace.events)
    assert (trace.repo / COLLISION).read_bytes() == ORIGINAL_TEST
    assert (trace.repo / "DESIGN.md").exists() == in_place
    if in_place:
        assert summary["applied_in_place"] == ["DESIGN.md"]
    assert not (trace.repo / WITNESS).exists()
    diff = (trace.run_dir / "final.diff").read_bytes()
    assert b"+++ b/DESIGN.md\n" in diff
    assert WITNESS.encode() not in diff
    assert WITNESS not in final_candidate(trace.run_dir)


@pytest.mark.host_sandbox
def test_native_coding_delivery_keeps_solver_authored_tests(tmp_path: Path) -> None:
    clause = "Set the stable public count to 2 in counter.py."
    test_clause = "The new test must verify the public count."
    trace = enginecheck.run(enginecheck.Scenario(
        files={"counter.py": b"COUNT = 1\n", CHECK: USER_TEST_SOURCE, COLLISION: ORIGINAL_TEST},
        task=f"{clause} Create {USER_TEST}. {test_clause}",
        steps=[
            _step("spec_obligations_answer", obligations=[_obligation("O1", clause, "counter.py")]),
            _step("str_replace", path="counter.py", old_str="COUNT = 1", new_str="COUNT = 2"),
            AUTHOR,
            _step("file_create", path=USER_TEST, content=USER_TEST_SOURCE.decode()),
            _step("run_tests", target=CHECK),
            _step("done", summary="Updated the count and added a regression test."),
        ],
        cli_args=("--no-run-environment", "--check", CHECK, "--in-place"),
    ), tmp_path)
    assert trace.exit_code == 0, trace.output
    summary = json.loads((trace.run_dir / "summary.json").read_bytes())
    assert summary["engine_result"] == "SUBMITTED", trace.output
    assert any(row.get("kind") == "blind_witness_authored" and row.get("path") == WITNESS for row in trace.events)
    assert summary["applied_in_place"] == ["counter.py", USER_TEST]
    assert (trace.repo / USER_TEST).read_bytes() == USER_TEST_SOURCE
    assert (trace.repo / COLLISION).read_bytes() == ORIGINAL_TEST
    assert not (trace.repo / WITNESS).exists()
    sealed = final_candidate(trace.run_dir)
    assert sealed[USER_TEST] == USER_TEST_SOURCE
    assert WITNESS not in sealed
    patch = (trace.run_dir / "final.diff").read_bytes()
    assert USER_TEST.encode() in patch
    assert WITNESS.encode() not in patch


@pytest.mark.host_sandbox
def test_native_fallback_with_only_witness_activity_has_empty_patch(tmp_path: Path) -> None:
    clause = "Return the stable public count as 2."
    profile = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_bytes())
    profile["switches"]["STATEFRAME_SPEC_OBLIGATIONS"] = "on"
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile))
    trace = enginecheck.run(enginecheck.Scenario(
        files={"counter.py": b"COUNT = 2\n", CHECK: USER_TEST_SOURCE},
        task=f"{clause} Preserve the separate count status as ready.",
        steps=[
            _step("spec_obligations_answer", obligations=[_obligation("O1", clause, "counter.py")]),
            AUTHOR,
            _step("read", path="counter.py"),
        ],
        max_turns=1,
        cli_args=("--profile", str(profile_path), "--no-run-environment", "--check", CHECK),
    ), tmp_path)
    assert any(row.get("kind") == "blind_witness_authored" and row.get("path") == WITNESS for row in trace.events)
    assert (trace.run_dir / "final.diff").read_bytes() == b""
    summary = json.loads((trace.run_dir / "summary.json").read_bytes())
    assert summary["engine_result"] != "SUBMITTED"
    assert summary["files_changed"] == []
    assert summary["candidate_files_written"] == []


def _host_write() -> dict[str, str]:
    return {
        "event": "blind_witness_authored", "id": "O1", "path": WITNESS,
        "sha256": sha256(WITNESS_SOURCE).hexdigest(),
    }


def test_only_issued_path_and_bytes_are_private() -> None:
    write = _host_write()
    state = {
        WITNESS_EVENTS_KEY: [write, {**write, "id": "O2"}],
        WITNESS_STATE_KEY: {"O2": {**write, "path": COLLISION, "status": "authored"}},
    }
    runtime = SimpleNamespace(_blind_witness_state=state)
    sources = {WITNESS: WITNESS_SOURCE, COLLISION: WITNESS_SOURCE, USER_TEST: WITNESS_SOURCE}
    assert project_witness_product(runtime, sources) == {
        COLLISION: WITNESS_SOURCE, USER_TEST: WITNESS_SOURCE,
    }
    modified = {**sources, WITNESS: b"# different bytes\n"}
    assert project_witness_product(runtime, modified) == modified
    assert project_witness_product(runtime, sources, {WITNESS: ORIGINAL_TEST})[WITNESS] == ORIGINAL_TEST
    assert project_witness_product(SimpleNamespace(events=[write]), sources) == sources
    assert sources[WITNESS] == WITNESS_SOURCE


def test_quarantine_requires_the_authored_digest_and_exact_move() -> None:
    write = _host_write()
    archive = "tests/_witness/dropped_test_W_O1.py"
    drop = {**write, "event": "blind_witness_dropped", "archive_path": archive}
    sources = {WITNESS: WITNESS_SOURCE, archive: WITNESS_SOURCE}
    unproven = {**drop, "sha256": sha256(b"other bytes").hexdigest()}
    runtime = SimpleNamespace(_blind_witness_state={WITNESS_EVENTS_KEY: [write, unproven]})
    assert project_witness_product(runtime, sources) == {archive: WITNESS_SOURCE}
    runtime = SimpleNamespace(_blind_witness_state={WITNESS_EVENTS_KEY: [write, drop]})
    assert project_witness_product(runtime, sources) == {WITNESS: WITNESS_SOURCE}
    assert project_witness_product(runtime, {archive: WITNESS_SOURCE}, {WITNESS: ORIGINAL_TEST}) == {
        WITNESS: ORIGINAL_TEST,
    }
    release_mutated_witness_paths(runtime, [archive])
    assert project_witness_product(runtime, sources) == sources
    runtime._blind_witness_state[WITNESS_EVENTS_KEY].append(write)
    assert project_witness_product(runtime, sources) == {archive: WITNESS_SOURCE}


def test_workspace_proposal_projection_preserves_other_tree_entries() -> None:
    witness = File(0o644, len(WITNESS_SOURCE), sha256(WITNESS_SOURCE).digest())
    original = File(0o755, len(ORIGINAL_TEST), sha256(ORIGINAL_TEST).digest())

    def tree(entries):
        return directory(0o755, [(b"tests", directory(0o755, [(b"_witness", directory(0o755, entries))]))])

    root = tree([(b"test_W_O1.py", witness), (b"test_W_O2.py", witness)])
    parent = tree([(b"test_W_O1.py", original)])
    product = _project_witness_tree(root, parent, {WITNESS: witness.sha256.hex(), COLLISION: "0" * 64})
    assert lookup(product, (b"tests", b"_witness", b"test_W_O1.py")) == original
    assert lookup(product, (b"tests", b"_witness", b"test_W_O2.py")) == witness
    assert lookup(root, (b"tests", b"_witness", b"test_W_O1.py")) == witness
    quarantined = tree([(b"test_W_O2.py", witness)])
    product = _project_witness_tree(quarantined, parent, {WITNESS: None})
    assert lookup(product, (b"tests", b"_witness", b"test_W_O1.py")) == original


def test_native_checkpoint_owner_retains_witness_provenance(tmp_path: Path) -> None:
    target = tmp_path / WITNESS
    target.parent.mkdir(parents=True)
    target.write_bytes(ORIGINAL_TEST)
    runtime = SimpleNamespace(_blind_witness_state={WITNESS_EVENTS_KEY: [_host_write()]})
    manifest = validate_owner_restore(capture_owner_restore(runtime))
    restored = SimpleNamespace(_witness_product_parent=tmp_path)
    restore_owner_state(restored, manifest)
    assert project_witness_product(restored, {WITNESS: WITNESS_SOURCE}, {WITNESS: "wrong"}) == {
        WITNESS: ORIGINAL_TEST,
    }


def test_restored_import_capture_exports_only_product_effects(tmp_path: Path) -> None:
    folder = tmp_path / "worker" / "candidates"
    workspace = tmp_path / "sandbox"
    workspace.mkdir()
    journal = tmp_path / "worker" / "measurement-runs" / "trace" / "events.jsonl"
    runtime = SimpleNamespace(
        _blind_witness_state={WITNESS_EVENTS_KEY: [_host_write()]},
        journal=SimpleNamespace(path=journal),
        owner=SimpleNamespace(task_row={"_bridge_capture": str(folder), "path": "counter.py"}),
    )
    checkpoint = SimpleNamespace(checkpoint_id="final-import-000001")
    payload = {WITNESS: WITNESS_SOURCE, "counter.py": b"COUNT = 2\n", USER_TEST: USER_TEST_SOURCE}
    store = SimpleNamespace(bytes_for=lambda _checkpoint: payload)

    assert _publish_restored_candidate(runtime, store, checkpoint, workspace)
    assert export_capture(tmp_path, folder / "0000.json") == {
        "counter.py": b"COUNT = 2\n", USER_TEST: USER_TEST_SOURCE,
    }
    marker = json.loads((folder / "0000.final-import.json").read_bytes())
    assert set(marker["file_hashes"]) == {"counter.py", USER_TEST}
    assert payload[WITNESS] == WITNESS_SOURCE
