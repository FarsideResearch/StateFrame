"""Reduced HERO output reserves stay inside the frame-only product ceiling."""
from __future__ import annotations

from pathlib import Path

import pytest

from stateframe.workcopy import create
from test_hero_fail_open import replay as hero_replay
from test_hero_reduced_output_reserve import _hero_size
from test_hero_reduced_reserve_seal import (
    _qualify_recorded_request, _recorded_request, _required_permissions_files,
)
from test_turn_rebuild_fresh_allocation import _run_live_turn
from _separate_runs import separate_runs  # noqa: F401


def _work_copy(tmp_path: Path) -> Path:
    repository = tmp_path / "required-source-repo"
    (repository / "app").mkdir(parents=True)
    (repository / "tests").mkdir()
    (repository / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repository / "app" / "answer.py").write_text(
        "def answer():\n    return 1\n", encoding="utf-8")
    (repository / "tests" / "test_answer.py").write_text(
        "from app.answer import answer\n\n"
        "def test_answer():\n    assert answer() == 2\n",
        encoding="utf-8",
    )
    return create(repository, tmp_path / "required-source-copy")


def _declare_required_source(_call, runtime, _args, _kwargs) -> None:
    row = dict(runtime.owner.task_row)
    row["files"] = ["app/answer.py"]
    runtime.owner.task_row = row
    runtime.owner.f2p_ids = ["tests/test_answer.py"]


def _fail_first_prepare_at_step(step: int):
    failed = False

    def fail_once(_call, _runtime, prepared):
        nonlocal failed
        if prepared.capture.step != step or failed:
            return
        failed = True
        from kernel_stateframe_framefit5 import FrameFit5Error

        raise FrameFit5Error("scripted source-frame contract failure")

    return fail_once


def _run_source_turn(tmp_path, monkeypatch, *, ceiling: int, tokens: object,
                     rebuild_step: int | None = None,
                     slots: list[int] | None = None,
                     expected_output_tokens: int = 36_000):
    monkeypatch.setenv("STATEFRAME_CEILING", str(ceiling))
    import kernel_request_kind

    monkeypatch.setattr(kernel_request_kind, "guard_physical_send", lambda *args, **kwargs: None)
    return _run_live_turn(
        tmp_path, monkeypatch, _work_copy(tmp_path),
        task_id=f"reduced-{ceiling}-{tokens}-{rebuild_step}",
        expected_output_tokens=expected_output_tokens,
        prepare_input_hook=_declare_required_source,
        prepare_hook=(_fail_first_prepare_at_step(rebuild_step)
                      if rebuild_step is not None else None),
        measure_prompt_tokens=tokens,
        slots=slots,
        script_steps=[{"tool": "done", "arguments": {}}],
        max_steps=1,
        stop_after=None,
        task_text="Fix answer in app/answer.py so the public test passes.",
    )


def _assert_fitted_or_typed_stop(events, requests, *, ceiling: int,
                                reduced_limit: int) -> None:
    capacities = [event for event in events
                  if event.get("kind") == "working_set_capacity"]
    if capacities:
        assert requests, [(event.get("kind"), event.get("result"),
                           event.get("error_type"), event.get("reason"),
                           event.get("reason_code")) for event in events
                          if event.get("kind") in {
                              "working_set_capacity", "working_set_blocked",
                              "turn_contract_rebuilt", "worker_exception",
                              "final_product_no_candidate"}]
        capacity = capacities[-1]
        assert capacity["window_tokens"] == 65_536
        assert capacity["prompt_limit"] == reduced_limit
        assert capacity["prompt_limit"] <= ceiling
        assert capacity["prompt_tokens"] <= ceiling
        assert any(event.get("kind") == "working_set_submission"
                   and event.get("request_id") == capacity.get("request_id")
                   for event in events)
        assert not any(event.get("error_type") == "FrameFit5Error"
                       for event in events)
        return

    blocked = [event for event in events if event.get("kind") == "working_set_blocked"]
    assert blocked
    suspension = blocked[-1]["suspension"]
    assert suspension["reason_code"] == "HERO_REQUIRED_SOURCE_OVER_CAP"
    assert suspension["proof"]["token_cap"] == ceiling
    assert f"limit {ceiling:,}. " in suspension["detail"]
    assert not requests
    assert not any(event.get("error_type") == "FrameFit5Error"
                   for event in events)


def test_reduced_reserve_frame_ceiling_dispatches_or_stops_at_default_ceiling(
        tmp_path, monkeypatch, shipped_runtime_profile):
    ceiling = int(shipped_runtime_profile["STATEFRAME_CEILING"])
    assert ceiling == 40_000
    _outcome, events, requests, _captures, _wires = _run_source_turn(
        tmp_path, monkeypatch, ceiling=ceiling, tokens=39_900,
    )

    assert any("def answer():\n    return 1" in str(message.get("content") or "")
               for message in requests[-1]["messages"])
    _assert_fitted_or_typed_stop(events, requests, ceiling=ceiling,
                                 reduced_limit=ceiling)


def test_reduced_reserve_frame_ceiling_survives_one_turn_contract_rebuild(
        tmp_path, monkeypatch, shipped_runtime_profile):
    ceiling = int(shipped_runtime_profile["STATEFRAME_CEILING"])
    outcome, events, requests, _captures, _wires = _run_source_turn(
        tmp_path, monkeypatch, ceiling=ceiling,
        tokens=lambda call, _runtime: 39_900 if call == 1 else 40_100,
        rebuild_step=0,
    )

    rebuilt, = [event for event in events if event.get("kind") == "turn_contract_rebuilt"]
    assert rebuilt["rebuild_attempt"] == 1
    assert rebuilt["phase"] == "prepare"
    capacities = [event for event in events if event.get("kind") == "working_set_capacity"]
    assert all(event["prompt_limit"] <= ceiling for event in capacities)
    blocked, = [event for event in events if event.get("kind") == "working_set_blocked"]
    assert blocked["suspension"]["reason_code"] == "HERO_REQUIRED_SOURCE_OVER_CAP"
    assert blocked["suspension"]["proof"]["token_cap"] == ceiling
    assert blocked["suspension"]["proof"]["measured_tokens"] == 40_100
    assert f"limit {ceiling:,}. " in blocked["suspension"]["detail"]
    assert not requests
    assert not any(event.get("error_type") == "FrameFit5Error" for event in events)
    assert not (isinstance(outcome, dict)
                and outcome.get("error_type") == "FrameFit5Error")


def test_required_source_over_default_ceiling_uses_typed_stop(
        tmp_path, monkeypatch, shipped_runtime_profile):
    ceiling = int(shipped_runtime_profile["STATEFRAME_CEILING"])
    _outcome, events, requests, _captures, _wires = _run_source_turn(
        tmp_path, monkeypatch, ceiling=ceiling, tokens=40_100,
    )

    _assert_fitted_or_typed_stop(events, requests, ceiling=ceiling,
                                 reduced_limit=ceiling)
    blocked, = [event for event in events if event.get("kind") == "working_set_blocked"]
    assert blocked["suspension"]["proof"]["measured_tokens"] == 40_100


def test_49152_frame_ceiling_keeps_the_48512_reduced_reserve(
        tmp_path, monkeypatch, shipped_runtime_profile):
    _outcome, events, requests, _captures, _wires = _run_source_turn(
        tmp_path, monkeypatch, ceiling=49_152, tokens=40_100,
    )

    _assert_fitted_or_typed_stop(events, requests, ceiling=49_152,
                                 reduced_limit=48_512)
    capacity, = [event for event in events if event.get("kind") == "working_set_capacity"]
    assert 40_000 < capacity["prompt_tokens"] <= 48_512


def test_final_wire_seal_uses_the_same_reduced_frame_ceiling(
        hero_replay, monkeypatch):
    _hero_size(monkeypatch)
    _prepare, runtime, capture, _events = hero_replay
    runtime.frame_ceiling = 40_000
    _required_permissions_files(runtime)

    record = _qualify_recorded_request(
        monkeypatch, runtime, capture, _recorded_request(),
        prompt_tokens=33_603, frame_ceiling=40_000,
    )

    assert capture._hero_output_reserve_reduced["reduced_prompt_limit"] == 40_000
    assert record.measurement.max_prompt_tokens == 40_000


@pytest.mark.parametrize(
    ("frame_ceiling", "expected"),
    [(40_000, 40_000), (49_152, 48_512)],
)
def test_shared_reduced_limit_matches_live_frame_ceiling(
        frame_ceiling: int, expected: int):
    from kernel_endpoint_size import hero_reduced_prompt_limit

    assert hero_reduced_prompt_limit(65_536, 16_000, 1_024, frame_ceiling) == expected
