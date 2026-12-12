"""Regression tests for batched, per-test blind witness authoring."""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from kernel_pilot import ACTIVE_PARENT, ACTIVE_RUNTIME, ParentMeter, charge

from stateframe import runner
from stateframe.engine import kernel_blind_witness as witness
from stateframe.engine.kernel_measurement import AuditJournal


@pytest.fixture(autouse=True)
def _enable_witness_authoring(monkeypatch) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")


def _obligation(
    obligation_id: str,
    clause: str = "1.2",
    *,
    status: str = "READY",
) -> dict[str, object]:
    return {
        "id": obligation_id,
        "clause": clause,
        "check": "Call the public API and assert the required result.",
        "source": {"clause": clause, "quote": f"Requirement for {obligation_id}."},
        "status": status,
    }


def _test_source(obligation_id: str) -> str:
    return (
        "from migration.service import apply_change\n\n"
        f"def test_{obligation_id}_public_behavior():\n"
        f"    assert apply_change({obligation_id!r}) == 'accepted'\n"
    )


def _missing_reason(journal: dict[str, object], obligation_id: str) -> str:
    events = journal.get("blind_witness_events", [])
    assert isinstance(events, list)
    missing = [event for event in events if isinstance(event, dict)
               and event.get("event") == "blind_witness_missing"
               and event.get("id") == obligation_id]
    assert len(missing) == 1
    reason = missing[0].get("reason")
    assert isinstance(reason, str)
    return reason


def test_parser_accepts_the_live_unittest_class_response() -> None:
    response = '''```python
import pytest
from migration.store import MemoryProfileStore
from migration.repository import ProfileRepository
from migration.schema import SchemaCatalog
from migration import OnlineMigration, MigrationPhase, InjectedCrash

class TestBeforeCommitCrashDuringFinish:
    def test_before_commit_crash_during_finish_preserves_state(self):
        store = MemoryProfileStore()
        repo = ProfileRepository(store)
        repo.create(1, "Alice Smith")

        migration = OnlineMigration(store)
        status = migration.start()
        assert status.phase == MigrationPhase.backfilling
        assert status.cursor == 0
        assert status.high_water == 1

        progress = migration.backfill(10)
        assert progress.complete is True
        assert progress.cursor == 1
        assert progress.examined == 1
        assert progress.migrated == 1

        store.inject_crash("before_commit")
        with pytest.raises(InjectedCrash):
            migration.finish()

        assert store.schema_version == 1
        status_after = migration.status()
        assert status_after.phase == MigrationPhase.backfilling
        assert status_after.cursor == 1
```'''

    parsed = witness._parse_python_responses(response, ("O17",))

    assert tuple(parsed) == ("O17",)
    assert "class TestBeforeCommitCrashDuringFinish" in parsed["O17"]
    assert "test_before_commit_crash_during_finish_preserves_state" in parsed["O17"]
    assert "migration.finish()" in parsed["O17"]


def test_parser_keeps_each_non_vacuous_method_from_a_three_test_class() -> None:
    response = '''class TestProfileMigration:
    def test_create_profile(self):
        from migration.repository import ProfileRepository
        repository = ProfileRepository()
        assert repository.create("Alice").name == "Alice"

    def test_read_profile(self):
        from migration.repository import ProfileRepository
        repository = ProfileRepository()
        assert repository.get(1).name == "Alice"

    def test_vacuous_placeholder(self):
        assert True
'''

    parsed = witness._parse_python_responses(response, ("O1",))

    assert tuple(parsed) == ("O1",)
    assert "test_create_profile" in parsed["O1"]
    assert "test_read_profile" in parsed["O1"]
    assert "test_vacuous_placeholder" not in parsed["O1"]


def test_parser_accepts_testcase_classes_with_constants_and_module_fixtures() -> None:
    response = '''import pytest
from unittest import TestCase

PROFILE_ID = 7

@pytest.fixture
def profile_id():
    return PROFILE_ID

class ProfileMigrationTests(TestCase):
    def test_O1_profile_lookup(self):
        from migration.repository import ProfileRepository
        repository = ProfileRepository()
        self.assertEqual(repository.get(PROFILE_ID).id, PROFILE_ID)
'''

    parsed = witness._parse_python_responses(response, ("O1",))

    assert tuple(parsed) == ("O1",)
    assert "PROFILE_ID = 7" in parsed["O1"]
    assert "def profile_id" in parsed["O1"]
    assert "class ProfileMigrationTests(TestCase)" in parsed["O1"]


def test_parser_prefers_complete_decide2_tool_source_over_assistant_chatter() -> None:
    source = _test_source("O1")
    response = {
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "content": _test_source("O2"),
                "tool_calls": [
                    {"id": "call-foreign", "type": "function", "function": {
                        "name": "another_tool", "arguments": json.dumps({"source": _test_source("O2")}),
                    }},
                    {"id": "call-decide2", "type": "function", "function": {
                        "name": "decide2_answer", "arguments": json.dumps({"source": source}),
                    }},
                ],
            },
        }],
    }

    assert witness._response_source_and_finish(response) == (source, "tool_calls")
    parsed = witness._parse_python_responses(response, ("O1",))
    assert tuple(parsed) == ("O1",)
    assert "test_O1_public_behavior" in parsed["O1"]
    assert "test_O2_public_behavior" not in parsed["O1"]


@pytest.mark.parametrize(
    "tool_call",
    [
        {"id": "call-foreign", "type": "function", "function": {
            "name": "other_tool", "arguments": json.dumps({"source": _test_source("O1")}),
        }},
        {"id": "", "type": "function", "function": {
            "name": "decide2_answer", "arguments": json.dumps({"source": _test_source("O1")}),
        }},
        {"id": "call-incomplete", "type": "custom", "function": {
            "name": "decide2_answer", "arguments": json.dumps({"source": _test_source("O1")}),
        }},
        {"id": "call-bad-arguments", "type": "function", "function": {
            "name": "decide2_answer", "arguments": "not-json",
        }},
        {"id": "call-extra-arguments", "type": "function", "function": {
            "name": "decide2_answer",
            "arguments": json.dumps({"source": _test_source("O1"), "other": "not contracted"}),
        }},
    ],
)
def test_inappropriate_or_incomplete_tool_call_never_falls_back_to_code_chatter(
    tool_call: dict[str, object],
) -> None:
    response = {
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {"content": _test_source("O1"), "tool_calls": [tool_call]},
        }],
    }

    assert witness._response_source_and_finish(response) == (None, "tool_calls")
    assert witness._parse_python_responses(response, ("O1",)) == {}


def test_multiple_decide2_tool_results_are_rejected_as_ambiguous() -> None:
    source = _test_source("O1")
    tool = {"type": "function", "function": {
        "name": "decide2_answer", "arguments": json.dumps({"source": source}),
    }}
    response = {"choices": [{"finish_reason": "tool_calls", "message": {
        "content": source,
        "tool_calls": [tool | {"id": "call-one"}, tool | {"id": "call-two"}],
    }}]}

    assert witness._response_source_and_finish(response) == (None, "tool_calls")
    assert witness._parse_python_responses(response, ("O1",)) == {}


def test_batch_authoring_uses_one_call_per_clause_for_one_hundred_obligations(
    tmp_path: Path,
) -> None:
    obligations = [
        _obligation(f"O{number}", f"clause-{(number - 1) // 5}")
        for number in range(1, 101)
    ]
    calls: list[str] = []

    def call(prompt: str, _max_tokens: int) -> str:
        calls.append(prompt)
        ids = re.findall(r"OBLIGATION ID:\s*(O[1-9][0-9]*)", prompt)
        assert ids, "clause author prompt did not include obligation IDs"
        return "\n".join(_test_source(obligation_id) for obligation_id in ids)

    journal: dict[str, object] = {}
    authored = witness.author_witnesses(
        obligations, spec_text="Every listed public behavior is required.",
        repo_root=tmp_path, call=call, window=65_536, cap=40_000, journal=journal,
    )

    assert len(calls) == 20
    assert all(len(re.findall(r"OBLIGATION ID:\s*O[1-9][0-9]*", prompt)) == 5 for prompt in calls)
    assert len(authored) == 100
    assert all(Path(path).name == f"test_W_{obligation_id}.py"
               for obligation_id, path in authored.items())
    assert all((tmp_path / path).is_file() for path in authored.values())


def test_non_ready_obligations_are_not_sent_to_the_clause_author(tmp_path: Path) -> None:
    calls: list[str] = []
    journal: dict[str, object] = {}

    authored = witness.author_witnesses(
        [_obligation("O1", status="BLOCKED"), _obligation("O2")],
        spec_text="Ready requirements only.", repo_root=tmp_path,
        call=lambda prompt, _max_tokens: calls.append(prompt) or _test_source("O2"),
        window=4096, cap=1024, journal=journal,
    )

    assert len(calls) == 1
    assert "O1" not in calls[0]
    assert "O2" in calls[0]
    assert set(authored) == {"O2"}


def test_authoring_clamps_output_tokens_to_both_limits(tmp_path: Path) -> None:
    for obligation_id, window, cap in (("O1", 4096, 64), ("O2", 2048, 10_000)):
        root = tmp_path / obligation_id
        root.mkdir()
        prompt_tokens: list[int] = []
        token_limits: list[int] = []

        def call(
            prompt: str,
            max_tokens: int,
            obligation_id: str = obligation_id,
            prompt_tokens: list[int] = prompt_tokens,
            token_limits: list[int] = token_limits,
        ) -> str:
            prompt_tokens.append(witness._input_tokens(prompt))
            token_limits.append(max_tokens)
            return _test_source(obligation_id)

        result = witness.author_witnesses(
            [_obligation(obligation_id, clause=f"{obligation_id}-clause")],
            spec_text="The public API must apply the change.", repo_root=root,
            call=call, window=window, cap=cap, journal={},
        )

        assert result == {obligation_id: f"tests/_witness/test_W_{obligation_id}.py"}
        assert token_limits == [min(cap, window - prompt_tokens[0] - witness.OUTPUT_RESERVE_TOKENS)]
        assert token_limits[0] > 0


@pytest.mark.parametrize(
    ("response", "expected_reason"),
    [
        ({"choices": [{"finish_reason": "length", "message": {"content": _test_source("O1")}}]},
         "response_truncated_length"),
        ({"choices": [{"finish_reason": "length", "message": {
            "content": _test_source("O2"),
            "tool_calls": [{"id": "call-decide2", "type": "function", "function": {
                "name": "decide2_answer", "arguments": json.dumps({"source": _test_source("O1")}),
            }}],
        }}]}, "response_truncated_length"),
        ("this is not Python", "response_not_one_parseable_test"),
    ],
)
def test_authoring_records_truncation_and_unparseable_reasons_separately(
    tmp_path: Path,
    response: object,
    expected_reason: str,
) -> None:
    journal: dict[str, object] = {}

    authored = witness.author_witnesses(
        [_obligation("O1")], spec_text="The API accepts one change.", repo_root=tmp_path,
        call=lambda _prompt, _max_tokens: response, window=4096, cap=1024, journal=journal,
    )

    assert authored == {}
    assert _missing_reason(journal, "O1") == expected_reason


def test_author_parallelism_defaults_to_three_and_enforces_the_configured_cap(
    tmp_path: Path,
    monkeypatch,
) -> None:
    switch = "STATEFRAME_SPEC_WITNESS_PARALLEL"
    monkeypatch.delenv(switch, raising=False)
    assert witness._authoring_parallel_limit() == 3
    monkeypatch.setenv(switch, "2")

    barrier = threading.Barrier(2)
    lock = threading.Lock()
    active = 0
    peak = 0
    calls: list[str] = []

    def call(prompt: str, _max_tokens: int) -> str:
        nonlocal active, peak
        obligation_id = re.search(r"OBLIGATION ID:\s*(O[1-9][0-9]*)", prompt)
        assert obligation_id is not None
        with lock:
            active += 1
            peak = max(peak, active)
            calls.append(obligation_id.group(1))
        try:
            try:
                barrier.wait(timeout=3)
            except threading.BrokenBarrierError:
                pytest.fail("the second concurrent witness author call was never reached", pytrace=False)
            return _test_source(obligation_id.group(1))
        finally:
            with lock:
                active -= 1

    journal: dict[str, object] = {}
    obligations = [_obligation(f"O{number}", f"clause-{number}") for number in range(1, 7)]
    authored = witness.author_witnesses(
        obligations, spec_text="Each clause has one requirement.", repo_root=tmp_path,
        call=call, window=4096, cap=1024, journal=journal,
    )

    assert len(calls) == 6
    assert peak == 2
    assert len(authored) == 6


def test_parallel_responses_keep_obligation_identity_and_receipt_order(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESS_PARALLEL", "3")
    ready = threading.Barrier(3)
    fast_responses = threading.Event()
    fast_count = 0
    fast_lock = threading.Lock()
    returned: list[str] = []
    lock = threading.Lock()

    def call(prompt: str, _max_tokens: int) -> str:
        found = re.search(r"OBLIGATION ID:\s*(O[1-9][0-9]*)", prompt)
        assert found is not None
        obligation_id = found.group(1)
        ready.wait(timeout=5)
        if obligation_id == "O1":
            assert fast_responses.wait(timeout=5)
            time.sleep(0.1)
        else:
            nonlocal fast_count
            with fast_lock:
                returned.append(obligation_id)
                fast_count += 1
                if fast_count == 2:
                    fast_responses.set()
            return _test_source(obligation_id)
        with lock:
            returned.append(obligation_id)
        return _test_source(obligation_id)

    journal: dict[str, object] = {}
    obligations = [_obligation(f"O{number}", f"clause-{number}") for number in range(1, 4)]
    authored = witness.author_witnesses(
        obligations, spec_text="Each clause has one requirement.", repo_root=tmp_path,
        call=call, window=4096, cap=1024, journal=journal,
    )

    assert set(returned) == {"O1", "O2", "O3"}
    assert returned[-1] == "O1"
    assert list(authored) == ["O1", "O2", "O3"]
    for obligation_id in authored:
        contents = (tmp_path / authored[obligation_id]).read_text(encoding="utf-8")
        assert f"test_{obligation_id}_public_behavior" in contents
        for other_id in {"O1", "O2", "O3"} - {obligation_id}:
            assert f"test_{other_id}_public_behavior" not in contents
    receipts = journal[witness.WITNESS_EVENTS_KEY]
    assert isinstance(receipts, list)
    assert [(event["event"], event["id"]) for event in receipts] == [
        ("blind_witness_authored", "O1"),
        ("blind_witness_authored", "O2"),
        ("blind_witness_authored", "O3"),
    ]


def test_parallel_author_calls_inherit_parent_runtime_and_stop_at_shared_budget(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESS_PARALLEL", "3")
    audit = AuditJournal(tmp_path / "measurement-runs", "wpf-parent-budget", {})
    runtime = SimpleNamespace(journal=audit)
    parent = ParentMeter(attempts=1, steps=None, enforce=True, provider_limit=1)
    parent_token = ACTIVE_PARENT.set(parent)
    runtime_token = ACTIVE_RUNTIME.set(runtime)
    ready = threading.Barrier(3)
    calls: list[str] = []
    lock = threading.Lock()

    def call(prompt: str, _max_tokens: int) -> str:
        found = re.search(r"OBLIGATION ID:\s*(O[1-9][0-9]*)", prompt)
        assert found is not None
        obligation_id = found.group(1)
        ready.wait(timeout=5)
        charge("model_calls", f"blind witness {obligation_id}")
        with lock:
            calls.append(obligation_id)
        return _test_source(obligation_id)

    journal: dict[str, object] = {}
    obligations = [_obligation(f"O{number}", f"budget-clause-{number}") for number in range(1, 4)]
    try:
        authored = witness.author_witnesses(
            obligations, spec_text="Each clause has one requirement.", repo_root=tmp_path,
            call=call, window=4096, cap=1024, journal=journal,
        )
    finally:
        ACTIVE_RUNTIME.reset(runtime_token)
        ACTIVE_PARENT.reset(parent_token)

    assert parent.used["model_calls"] == 1
    assert len(calls) == 1
    assert set(authored) == set(calls)
    parent_events = [event for event in parent.events if event.get("category") == "model_calls"]
    assert len(parent_events) == 3
    allowed = [event for event in parent_events if event.get("blocked") is False]
    blocked = [event for event in parent_events if event.get("blocked") is True]
    assert len(allowed) == 1
    assert len(blocked) == 2
    assert allowed[0]["reason"] == f"blind witness {calls[0]}"
    receipt_events = journal[witness.WITNESS_EVENTS_KEY]
    assert isinstance(receipt_events, list)
    expected: list[tuple[str, str]] = []
    for obligation_id in ("O1", "O2", "O3"):
        if obligation_id in authored:
            expected.append(("blind_witness_authored", obligation_id))
        else:
            # An author failure is journaled as missing plus a non-blocking warning.
            expected.extend([("blind_witness_missing", obligation_id),
                             ("blind_witness_warning", obligation_id)])
    assert [(event["event"], event["id"]) for event in receipt_events] == expected


def test_runner_registers_and_logs_invalid_parallelism(tmp_path: Path, monkeypatch) -> None:
    switch = "STATEFRAME_SPEC_WITNESS_PARALLEL"
    monkeypatch.delenv("STATEFRAME_SPEC_WITNESSES", raising=False)
    assert runner.OPT_IN_SWITCHES[switch] == ()
    assert switch in runner.engine_switches()
    monkeypatch.setenv(switch, "2")
    assert runner.resolve_opt_in_switches()[switch] == "2"

    refusals: list[tuple[tuple[object, ...], dict[str, object]]] = []
    monkeypatch.setattr(
        runner._reason_log, "emit_refusal",
        lambda *args, **kwargs: refusals.append((args, kwargs)),
    )
    monkeypatch.setenv(switch, "0")
    with pytest.raises(runner.RunError, match=re.escape(switch)):
        runner.resolve_opt_in_switches()
    assert refusals
    assert refusals[0][1]["cause_key"] == "spec_witness_parallel_invalid"

    monkeypatch.delenv("STATEFRAME_SPEC_WITNESSES", raising=False)
    monkeypatch.setenv(switch, "2")
    unsupported_engine = tmp_path / "unsupported-engine"
    unsupported_engine.mkdir()
    (unsupported_engine / "kernel_release_switch_registry.py").write_bytes(
        (runner.ENGINE_DIR / "kernel_release_switch_registry.py").read_bytes()
    )
    (unsupported_engine / "release_declarations.json").write_text(
        '{"python_modules": ["*.py"], "excluded_paths": '
        '["kernel_release_switch_registry.py"]}\n',
        encoding="utf-8",
    )
    (unsupported_engine / "unrelated.py").write_text("VALUE = 1\n", encoding="utf-8")
    with pytest.raises(runner.RunError, match=re.escape(switch)):
        runner.resolve_opt_in_switches(engine_dir=unsupported_engine)
    assert refusals[-1][1]["cause_key"] == "spec_witness_parallel_unsupported"
