"""Bounded witness authoring keeps frozen public inputs and resumable progress."""
from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from stateframe.engine import kernel_blind_witness as witness


def _obligation(
    obligation_id: str, clause: str, *, status: str = "READY", blockers: list[str] | None = None,
) -> dict[str, object]:
    return {
        "id": obligation_id,
        "status": status,
        "blocking_ids": blockers or [],
        "obligation": f"public behavior for {obligation_id}",
        "check": "Call the public function and assert the specified result.",
        "source": {"clause": clause, "quote": f"The public API behavior for {obligation_id} is required."},
    }


def _response(ids: list[str]) -> str:
    functions = [
        f"def test_{obligation_id}_behavior():\n    assert read_value(1) == 7"
        for obligation_id in ids
    ]
    return "from public_api import read_value\n\n" + "\n\n".join(functions) + "\n"


def _schedule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, obligations: list[dict[str, object]],
) -> tuple[Path, dict[str, object], dict[str, object], list[str]]:
    root = tmp_path / "repo"
    root.mkdir()
    calls: list[str] = []
    monkeypatch.setattr(witness, "_public_api_signatures", lambda _root: "def read_value() -> int")
    schedule = witness.prepare_witness_authoring_schedule(
        obligations, spec_text="The public function returns 7.", repo_root=root, journal=calls,
    )
    return root, schedule, {"blind_witnesses": {}, "blind_witness_events": []}, calls


def test_schedule_is_json_safe_and_authors_one_clause_group_per_wave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    obligations = [_obligation("O1", "clause-a"), _obligation("O2", "clause-a"),
                   _obligation("O3", "clause-b")]
    root, schedule, journal, _ = _schedule(tmp_path, monkeypatch, obligations)
    restored = json.loads(json.dumps(schedule))
    obligations[0]["check"] = "edited check after enrollment"
    assert witness.pending_witness_ids(restored, spec_text="The public function returns 7.") == [
        "O1", "O2", "O3",
    ]
    api_scans: list[Path] = []
    monkeypatch.setattr(
        witness, "_public_api_signatures",
        lambda path: api_scans.append(Path(path)) or pytest.fail("later wave rescanned edited source"),
    )
    prompts: list[str] = []

    def call(prompt: str, max_tokens: int) -> str:
        assert max_tokens > 0
        prompts.append(prompt)
        return _response(["O1", "O2"] if "OBLIGATION ID: O2" in prompt else ["O3"])

    first = witness.author_witness_wave(
        restored, spec_text="The public function returns 7.", repo_root=root,
        call=call, window=4096, cap=1024, journal=journal,
    )
    assert first["attempted_ids"] == ["O1", "O2"]
    assert first["missing_ids"] == []
    assert first["pending_ids"] == ["O3"]
    assert restored["attempted_groups"] == [restored["groups"][0]["key"]]
    assert "def read_value() -> int" in prompts[0]
    assert "Call the public function and assert the specified result." in prompts[0]
    assert "edited check after enrollment" not in prompts[0]

    second = witness.author_witness_wave(
        restored, spec_text="The public function returns 7.", repo_root=root,
        call=call, window=4096, cap=1024, journal=journal,
    )
    assert second["attempted_ids"] == ["O3"]
    assert second["pending_ids"] == []
    assert second["authored_paths"] == {
        "O3": "tests/_witness/test_W_O3.py",
    }
    assert api_scans == []


def test_schedule_validates_task_and_content_before_any_provider_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    root, schedule, journal, _ = _schedule(tmp_path, monkeypatch, [_obligation("O1", "clause-a")])
    calls: list[str] = []
    with pytest.raises(ValueError, match="task identity mismatch"):
        witness.pending_witness_ids(schedule, spec_text="a different task")
    with pytest.raises(ValueError, match="task identity mismatch"):
        witness.author_witness_wave(
            schedule, spec_text="a different task", repo_root=root,
            call=lambda prompt, _limit: calls.append(prompt), window=4096, cap=1024, journal=journal,
        )
    assert calls == []

    corrupted = json.loads(json.dumps(schedule))
    corrupted["api_signatures"] = "def changed_api() -> int"
    with pytest.raises(ValueError, match="invalid frozen witness authoring inputs"):
        witness.pending_witness_ids(corrupted)


def test_restored_overlap_reuses_only_exact_owned_file_without_new_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    root, schedule, journal, _ = _schedule(
        tmp_path, monkeypatch, [_obligation("O1", "clause-a"), _obligation("O2", "clause-b")],
    )
    before_first_wave = json.loads(json.dumps(schedule))
    calls: list[str] = []

    def first_call(prompt: str, _limit: int) -> str:
        calls.append(prompt)
        return _response(["O1"])

    first = witness.author_witness_wave(
        schedule, spec_text="The public function returns 7.", repo_root=root,
        call=first_call, window=4096, cap=1024, journal=journal,
    )
    assert first["authored_paths"] == {"O1": "tests/_witness/test_W_O1.py"}

    overlap = witness.author_witness_wave(
        before_first_wave, spec_text="The public function returns 7.", repo_root=root,
        call=lambda *_args: pytest.fail("exact-owned witness must not be requested again"),
        window=4096, cap=1024, journal=journal,
    )
    assert overlap["authored_paths"] == {"O1": "tests/_witness/test_W_O1.py"}
    assert overlap["attempted_ids"] == ["O1"]
    assert overlap["pending_ids"] == ["O2"]
    path = root / "tests/_witness/test_W_O1.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == journal["blind_witnesses"]["O1"]["sha256"]
    assert len(calls) == 1


def test_failed_call_is_explicit_missing_and_advances_to_next_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    root, schedule, journal, _ = _schedule(
        tmp_path, monkeypatch, [_obligation("O1", "clause-a"), _obligation("O2", "clause-b")],
    )

    def failed_call(_prompt: str, _limit: int) -> str:
        raise RuntimeError("provider unavailable")

    result = witness.author_witness_wave(
        schedule, spec_text="The public function returns 7.", repo_root=root,
        call=failed_call, window=4096, cap=1024, journal=journal,
    )
    assert result["attempted_ids"] == ["O1"]
    assert result["missing_ids"] == ["O1"]
    assert result["status"] == "missing"
    assert result["missing_reasons"] == {"O1": "author_call_failed"}
    assert journal["blind_witnesses"]["O1"]["status"] == "missing"
    assert result["pending_ids"] == ["O2"]


def test_interrupted_claim_is_materialized_as_missing_before_next_wave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    root, schedule, journal, _ = _schedule(
        tmp_path, monkeypatch, [_obligation("O1", "clause-a"), _obligation("O2", "clause-b")],
    )
    first_group = schedule["groups"][0]
    schedule["next_group"] = 1
    schedule["attempted_groups"] = [first_group["key"]]
    schedule["claimed_groups"] = [first_group["key"]]
    schedule["attempted_ids"] = ["O1"]
    witness._seal_schedule_progress(schedule)
    assert witness.pending_witness_ids(schedule) == ["O1", "O2"]

    result = witness.author_witness_wave(
        schedule, spec_text="The public function returns 7.", repo_root=root,
        call=lambda _prompt, _limit: _response(["O1"]), window=4096, cap=1024, journal=journal,
    )
    assert result["interrupted_ids"] == ["O1"]
    assert result["missing_ids"] == []
    assert result["attempted_ids"] == ["O1"]
    assert result["pending_ids"] == ["O2"]
    assert journal["blind_witnesses"]["O1"]["status"] == "authored"


def test_keyboard_interrupt_releases_live_claim_and_preserves_durable_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    root, schedule, journal, _ = _schedule(tmp_path, monkeypatch, [_obligation("O1", "clause-a")])
    root = root.resolve(strict=True)

    def interrupted_call(_prompt: str, _limit: int) -> str:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        witness.author_witness_wave(
            schedule, spec_text="The public function returns 7.", repo_root=root,
            call=interrupted_call, window=4096, cap=1024, journal=journal,
        )

    restored = json.loads(json.dumps(schedule))
    assert restored["claimed_groups"] == [restored["groups"][0]["key"]]
    assert restored["completed_groups"] == []
    assert witness.pending_witness_ids(restored) == ["O1"]

    retry = witness.author_witness_wave(
        restored, spec_text="The public function returns 7.", repo_root=root,
        call=lambda _prompt, _limit: _response(["O1"]), window=4096, cap=1024, journal=journal,
    )
    assert retry["status"] == "complete"
    assert retry["interrupted_ids"] == ["O1"]
    assert retry["authored_paths"] == {"O1": "tests/_witness/test_W_O1.py"}
    assert retry["pending_ids"] == []
    assert restored["claimed_groups"] == []


def test_finalization_sealing_failure_preserves_recoverable_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    root, schedule, journal, _ = _schedule(tmp_path, monkeypatch, [_obligation("O1", "clause-a")])
    seal_progress = witness._seal_schedule_progress
    claimed_snapshot: dict[str, object] = {}

    def call(_prompt: str, _limit: int) -> str:
        claimed_snapshot.update(json.loads(json.dumps(schedule)))
        return _response(["O1"])

    def fail_completion_seal(progress: dict[str, object]) -> None:
        if progress["completed_groups"] and progress["claimed_groups"] == []:
            raise RuntimeError("completion seal failed")
        seal_progress(progress)

    with monkeypatch.context() as patch:
        patch.setattr(witness, "_seal_schedule_progress", fail_completion_seal)
        with pytest.raises(RuntimeError, match="completion seal failed"):
            witness.author_witness_wave(
                schedule, spec_text="The public function returns 7.", repo_root=root,
                call=call, window=4096, cap=1024, journal=journal,
            )

    assert schedule == claimed_snapshot
    assert witness.pending_witness_ids(schedule) == ["O1"]
    assert journal["blind_witnesses"]["O1"]["status"] == "authored"

    retry = witness.author_witness_wave(
        schedule, spec_text="The public function returns 7.", repo_root=root,
        call=lambda *_args: pytest.fail("recovery must reuse the authored witness"),
        window=4096, cap=1024, journal=journal,
    )
    assert retry["status"] == "complete"
    assert retry["interrupted_ids"] == []
    assert retry["pending_ids"] == []
    assert schedule["claimed_groups"] == []


def test_keyboard_interrupt_at_normal_claim_release_runs_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    root, schedule, journal, _ = _schedule(tmp_path, monkeypatch, [_obligation("O1", "clause-a")])
    release_claim = witness._release_witness_author_claim
    release_attempts = 0

    def interrupt_first_release(token: witness._WitnessAuthorClaimToken, owner: object) -> None:
        nonlocal release_attempts
        release_attempts += 1
        if release_attempts == 1:
            raise KeyboardInterrupt
        release_claim(token, owner)

    with monkeypatch.context() as patch:
        patch.setattr(witness, "_release_witness_author_claim", interrupt_first_release)
        with pytest.raises(KeyboardInterrupt):
            witness.author_witness_wave(
                schedule, spec_text="The public function returns 7.", repo_root=root,
                call=lambda _prompt, _limit: _response(["O1"]), window=4096, cap=1024, journal=journal,
            )

    assert release_attempts == 2
    restored = json.loads(json.dumps(schedule))
    assert restored["claimed_groups"] == [restored["groups"][0]["key"]]
    assert restored["completed_groups"] == []
    assert witness.pending_witness_ids(restored) == ["O1"]

    retry = witness.author_witness_wave(
        restored, spec_text="The public function returns 7.", repo_root=root,
        call=lambda *_args: pytest.fail("recovery must reuse the authored witness"),
        window=4096, cap=1024, journal=journal,
    )
    assert retry["status"] == "complete"
    assert retry["interrupted_ids"] == []
    assert retry["pending_ids"] == []
    assert restored["claimed_groups"] == []


def test_deferred_and_existing_owned_records_keep_their_existing_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(witness, "_public_api_signatures", lambda _root: "")
    owned_path = root / "tests/_witness/test_W_O3.py"
    owned_path.parent.mkdir(parents=True)
    source = "def test_O3_behavior():\n    assert True\n"
    owned_path.write_text(source, encoding="utf-8")
    journal = {"blind_witnesses": {
        "O3": {"path": "tests/_witness/test_W_O3.py", "sha256": hashlib.sha256(source.encode()).hexdigest(),
               "status": "authored"},
    }}
    schedule = witness.prepare_witness_authoring_schedule(
        [_obligation("O1", "clause-a"), _obligation("O2", "clause-b", status="WAITING"),
         _obligation("O3", "clause-c")],
        spec_text="The public function returns 7.", repo_root=root, journal=journal,
    )
    assert witness.pending_witness_ids(schedule) == ["O1"]
    assert schedule["deferred_ids"] == ["O2"]
    assert schedule["owned_ids"] == ["O3"]
    assert owned_path.read_text(encoding="utf-8") == source


def test_legacy_exhaustive_authoring_still_processes_all_clause_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(witness, "_public_api_signatures", lambda _root: "def read_value() -> int")
    calls: list[str] = []
    journal: dict[str, object] = {"blind_witnesses": {}, "blind_witness_events": []}

    def call(prompt: str, _limit: int) -> str:
        calls.append(prompt)
        obligation_id = "O1" if "OBLIGATION ID:\nO1" in prompt else "O2"
        return _response([obligation_id])

    paths = witness.author_witnesses(
        [_obligation("O1", "clause-a"), _obligation("O2", "clause-b")],
        spec_text="The public function returns 7.", repo_root=root,
        call=call, window=4096, cap=1024, journal=journal,
    )
    assert paths == {
        "O1": "tests/_witness/test_W_O1.py", "O2": "tests/_witness/test_W_O2.py",
    }
    assert len(calls) == 2


def test_author_results_merge_in_submission_order_after_reverse_completion(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESS_PARALLEL", "3")
    journal = {"blind_witnesses": {}, "blind_witness_events": []}
    completed = []
    finished = {ident: threading.Event() for ident in ("O2", "O3")}

    def author(prompt, _limit):
        ident = prompt.split("OBLIGATION ID:\n", 1)[1].splitlines()[0]
        next_id = {"O1": "O2", "O2": "O3"}.get(ident)
        if next_id is not None and not finished[next_id].wait(timeout=5):
            pytest.fail(f"{next_id} did not finish while {ident} was waiting")
        completed.append(ident)
        if ident in finished:
            finished[ident].set()
        return _response([ident])

    paths = witness.author_witnesses(
        [_obligation(ident, ident) for ident in ("O1", "O2", "O3")],
        spec_text="The public function returns 7.", repo_root=tmp_path,
        call=author, window=4096, cap=1024, journal=journal, api_signatures="",
    )
    assert completed == ["O3", "O2", "O1"]
    assert list(paths) == list(journal["blind_witnesses"]) == ["O1", "O2", "O3"]
    assert [row["id"] for row in journal["blind_witness_events"]
            if row["event"] == "blind_witness_authored"] == ["O1", "O2", "O3"]


def test_identical_schedules_in_distinct_working_roots_can_run_concurrently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    monkeypatch.setattr(witness, "_public_api_signatures", lambda _root: "def read_value() -> int")
    obligations = [_obligation("O1", "clause-a")]
    schedules: list[tuple[Path, dict[str, object], dict[str, object]]] = []
    for name in ("repo-a", "repo-b"):
        root = tmp_path / name
        root.mkdir()
        journal: dict[str, object] = {"blind_witnesses": {}, "blind_witness_events": []}
        schedule = witness.prepare_witness_authoring_schedule(
            obligations, spec_text="The public function returns 7.", repo_root=root, journal=journal,
        )
        schedules.append((root, schedule, journal))
    assert schedules[0][1]["content_sha256"] == schedules[1][1]["content_sha256"]

    barrier = threading.Barrier(2)

    def run(item: tuple[Path, dict[str, object], dict[str, object]]) -> dict[str, object]:
        root, schedule, journal = item

        def call(_prompt: str, _limit: int) -> str:
            barrier.wait(timeout=5)
            return _response(["O1"])

        return witness.author_witness_wave(
            schedule, spec_text="The public function returns 7.", repo_root=root,
            call=call, window=4096, cap=1024, journal=journal,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, schedules))
    assert all(result["status"] == "complete" for result in results)
    assert all(result["authored_paths"] == {"O1": "tests/_witness/test_W_O1.py"} for result in results)


def test_overlapping_snapshot_waits_for_active_claim_then_reuses_owned_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    root, schedule, journal, _ = _schedule(tmp_path, monkeypatch, [_obligation("O1", "clause-a")])
    overlapping_snapshot = json.loads(json.dumps(schedule))
    entered = threading.Event()
    release = threading.Event()
    request_count = 0

    def slow_call(_prompt: str, _limit: int) -> str:
        nonlocal request_count
        request_count += 1
        entered.set()
        assert release.wait(timeout=5)
        return _response(["O1"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(
            witness.author_witness_wave, schedule, spec_text="The public function returns 7.",
            repo_root=root, call=slow_call, window=4096, cap=1024, journal=journal,
        )
        assert entered.wait(timeout=5)
        overlap = witness.author_witness_wave(
            overlapping_snapshot, spec_text="The public function returns 7.", repo_root=root,
            call=lambda *_args: pytest.fail("overlapping snapshot duplicated an active call"),
            window=4096, cap=1024, journal=journal,
        )
        assert overlap["status"] == "in_flight"
        assert overlap["in_flight_ids"] == ["O1"]
        release.set()
        assert first.result(timeout=5)["status"] == "complete"

    retry = witness.author_witness_wave(
        overlapping_snapshot, spec_text="The public function returns 7.", repo_root=root,
        call=lambda *_args: pytest.fail("completed owned witness must not be requested again"),
        window=4096, cap=1024, journal=journal,
    )
    assert retry["authored_paths"] == {"O1": "tests/_witness/test_W_O1.py"}
    assert request_count == 1


# Liveness (12-01 P1): a witness that could not be AUTHORED never blocks done.

def _gate_state(journal: dict[str, object], ids: list[str]) -> dict[str, object]:
    return {**journal, "spec_obligations": {"obligations": [_obligation(i, "clause-a") for i in ids]}}


def test_failed_author_call_degrades_to_warning_and_does_not_block_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    root, schedule, journal, _ = _schedule(tmp_path, monkeypatch, [_obligation("O1", "clause-a")])
    attempts: list[int] = []

    def failed_call(_prompt: str, _limit: int) -> str:
        attempts.append(1)
        raise RuntimeError("provider unavailable")

    witness.author_witness_wave(
        schedule, spec_text="The public function returns 7.", repo_root=root,
        call=failed_call, window=4096, cap=1024, journal=journal,
    )
    assert len(attempts) == 2, "author call is retried exactly once"
    assert journal["blind_witnesses"]["O1"]["status"] == "missing"
    assert "WITNESS_AUTHOR_FAILED" in json.dumps(journal["blind_witness_events"])
    assert witness.witness_gate(_gate_state(journal, ["O1"]), {}) == (True, (), "")


def test_truncated_author_response_does_not_block_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    root, schedule, journal, _ = _schedule(tmp_path, monkeypatch, [_obligation("O1", "clause-a")])
    monkeypatch.setattr(witness, "_response_source_and_finish", lambda _response: ("", "length"))
    witness.author_witness_wave(
        schedule, spec_text="The public function returns 7.", repo_root=root,
        call=lambda _p, _m: "", window=4096, cap=1024, journal=journal,
    )
    assert journal["blind_witnesses"]["O1"]["status"] == "missing"
    assert witness.witness_gate(_gate_state(journal, ["O1"]), {})[0] is True


def test_transient_author_failure_is_retried_once_and_authors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    root, schedule, journal, _ = _schedule(tmp_path, monkeypatch, [_obligation("O1", "clause-a")])
    attempts: list[int] = []

    def flaky(_prompt: str, _limit: int) -> str:
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("transient")
        return _response(["O1"])

    result = witness.author_witness_wave(
        schedule, spec_text="The public function returns 7.", repo_root=root,
        call=flaky, window=4096, cap=1024, journal=journal,
    )
    assert result["authored_paths"] == {"O1": "tests/_witness/test_W_O1.py"}
    assert journal["blind_witnesses"]["O1"]["status"] == "authored"


def test_unattempted_and_authored_unrun_witnesses_still_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    journal: dict[str, object] = {"blind_witnesses": {
        "O1": {"path": "tests/_witness/test_W_O1.py", "sha256": "a" * 64, "status": "authored"},
    }, "blind_witness_events": []}
    ok, open_ids, _ = witness.witness_gate(_gate_state(journal, ["O1", "O2"]), {})
    assert ok is False
    assert open_ids == ("O1", "O2")
