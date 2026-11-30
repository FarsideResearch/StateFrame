"""CLI acceptance cases for provider-specific context-window HTTP 400 bodies."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
import json
from pathlib import Path

import pytest

from _timeouts import scaled
from stateframe.scripted_endpoint import Script, serve
from test_capacity_400_acceptance import Case, _run_case


pytestmark = pytest.mark.host_sandbox
FIXTURES = Path(__file__).parent / "fixtures" / "capacity_400"
PROVIDERS = ("openai", "llama_cpp", "deepinfra", "anthropic_compatible")


def _assert_recovered(case: Case) -> None:
    assert len(case.requests) == 2, (len(case.requests), case.summary, case.output)
    assert len(case.requests[1]) < len(case.requests[0]), (
        len(case.requests[0]),
        len(case.requests[1]),
        case.summary,
        case.output,
    )
    assert case.exit_code == 0, case.output
    assert case.summary["engine_result"] == "SUBMITTED", case.summary
    assert case.summary["succeeded"] is True, case.summary


def _run_provider_case(work: Path, provider: str, *, protected_task: bool = False) -> Case:
    fixture = json.loads((FIXTURES / f"{provider}.json").read_text(encoding="utf-8"))
    assert isinstance(fixture["source"], str) and fixture["source"]
    body = fixture["body"]
    assert isinstance(body, dict)
    error = body["error"]
    assert isinstance(error, dict) and isinstance(error["message"], str)
    task = "Fix app.py so VALUE is 7."
    if protected_task:
        # Keep the original mandatory task context for the floor refusal.
        preserved_context = (
            "Keep this required release constraint in the active task context verbatim. "
        )
        repetitions = (4095 - len(task)) // len(preserved_context)
        task += "\n" + preserved_context * repetitions
        assert len(task) <= 4096
    return _run_case(work, (body,), task=task)


@pytest.fixture
def vllm_tokenizer(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    # The strict OpenAI-compatible chat fixture has no tokenizer. Make this
    # case's provider-window measurement explicit and independent of the host.
    server = serve(Script({"model": "capacity-mock", "steps": [], "tokenize": {"mode": "ok"}}))
    origin = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("LLAMA_CPP_TOKENIZE_URL", origin + "/tokenize")
    try:
        yield origin
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture(scope="module")
def capacity_cases(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[dict[str, Future[Case]]]:
    """Independent local CLI runs can overlap without sharing endpoint state."""
    error = {
        "error": {
            "message": "context_length_exceeded",
            "type": "invalid_request_error",
            "code": "context_length_exceeded",
        }
    }
    work = {
        name: tmp_path_factory.mktemp(f"capacity-400-{name}")
        for name in ("code_only", *PROVIDERS)
    }
    with ThreadPoolExecutor(max_workers=3) as pool:
        cases = {"code_only": pool.submit(_run_case, work["code_only"], (error,))}
        cases.update(
            {
                provider: pool.submit(_run_provider_case, work[provider], provider)
                for provider in PROVIDERS
            }
        )
        yield cases


def _finished_case(cases: dict[str, Future[Case]], name: str) -> Case:
    try:
        return cases[name].result(timeout=scaled(600))
    except TimeoutError:
        pytest.fail(f"{name} capacity retry did not reach the final run summary")


def test_code_only_context_length_exceeded_400_retries_once_and_completes(
    capacity_cases: dict[str, Future[Case]],
) -> None:
    _assert_recovered(_finished_case(capacity_cases, "code_only"))


@pytest.mark.parametrize("provider", PROVIDERS)
def test_provider_capacity_400_matches_fixture_expectation(
    capacity_cases: dict[str, Future[Case]], provider: str
) -> None:
    _assert_recovered(_finished_case(capacity_cases, provider))


def test_vllm_16k_refit_degrades_and_retries(tmp_path: Path, vllm_tokenizer: str) -> None:
    case = _run_provider_case(tmp_path, "vllm")
    assert any(event.get("kind") == "capacity_context_limit_learned"
               and event.get("provider_limit_tokens") == 16_384 for event in case.events)
    assert not any(event.get("kind") == "working_set_blocked" for event in case.events)
    assert any(event.get("kind") == "working_set_omission" for event in case.events), case.summary
    retry, = (event for event in case.events if event.get("kind") == "capacity_retry")
    assert retry["retry_scheduled"] and retry["provider_limit_tokens"] == 16_384
    assert any(event.get("kind") == "request_budget_final_wire"
               and event.get("tokenize_route") == vllm_tokenizer
               and event.get("measure_method") == "tokenize" for event in case.events)
    _assert_recovered(case)


def test_vllm_16k_refuses_measured_mandatory_source_floor(tmp_path: Path, vllm_tokenizer: str) -> None:
    case = _run_provider_case(tmp_path, "vllm", protected_task=True)
    assert len(case.requests) == 1
    assert case.exit_code == 1
    assert case.summary["runtime_outcome"] == "suspended"
    terminal = case.summary["engine_terminal"]
    assert terminal["result"] == "BLOCKED"
    assert terminal["reason_code"] == "HERO_REQUIRED_SOURCE_OVER_CAP"
    assert terminal["resumable"] is True
    suspension = terminal["suspension"]
    assert suspension["violated_limits"] == ["prompt_tokens"]
    proof = suspension["proof"]
    assert proof["mandatory_only"] and proof["verified"]
    assert proof["measurement_method"] == "tokenize"
    assert proof["measured_tokens"] > proof["token_cap"]
    assert any(event.get("kind") == "request_budget_final_wire"
               and event.get("tokenize_route") == vllm_tokenizer
               and event.get("measure_method") == "tokenize" for event in case.events)


def test_vllm_131k_capacity_400_retries_once_and_completes(tmp_path: Path) -> None:
    _assert_recovered(_run_provider_case(tmp_path, "vllm_131k"))
