"""Slow /tokenize replies must not invalidate the final source proof."""
from __future__ import annotations

import json
import re
from urllib.request import Request, urlopen

import pytest

from _timeouts import scaled
from tests import test_allocation_replay_corpus as corpus
from tests.tape_server import TapeServer
from _separate_runs import separate_runs  # noqa: F401


SLOW_CASE_IDS = (
    "legacy-guard22",
    *(case_id for case_id in corpus.CASE_IDS
      if case_id.startswith(("factory-a-econ-", "factory-b-econ-"))),
)
SLOW_TOKENIZE_CALLS = (8, 9, 10)
TOKENIZE_TIMEOUT_SECONDS = 0.05
TOKENIZE_DELAY_SECONDS = 0.08


def test_tape_server_delays_only_configured_tokenize_calls():
    script = {
        "turns": [{"message": {"role": "assistant", "content": "done"}}],
        "tokenize_delay_s": 0.01,
        "tokenize_slow_calls": [2],
    }
    with TapeServer(script) as endpoint:
        for _call in range(3):
            request = Request(
                f"{endpoint.url}/tokenize",
                data=json.dumps({"content": "small request"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=scaled(2)) as response:
                assert json.loads(response.read())["tokens"]

    assert endpoint.tokenize_request_count == 3
    assert endpoint.delayed_tokenize_calls == (2,)


def test_tape_server_tokenizer_recovers_after_slow_turn():
    script = {
        "turns": [{"message": {"role": "assistant", "content": "done"}}],
        "tokenize_delay_s": 0.01,
        "tokenize_slow_after_requests": 1,
    }
    with TapeServer(script) as endpoint:
        def post(path, payload):
            request = Request(
                f"{endpoint.url}/{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=scaled(2)) as response:
                return json.load(response)

        for turn in range(3):
            for _ in range(2):
                assert post("tokenize", {"content": "hello"})["tokens"]
            if turn < 2:
                assert post("chat/completions", {"messages": []})["choices"]

    assert [(row["provider_requests"], row["delayed"]) for row in endpoint.tokenize_request_log] == [
        (0, False), (0, False), (1, True), (1, True), (2, False), (2, False),
    ]


@pytest.mark.host_sandbox
@pytest.mark.parametrize("case_id", SLOW_CASE_IDS, ids=SLOW_CASE_IDS)
def test_slow_tokenize_fallback_preserves_final_allocation(tmp_path, case_id):
    outcome = corpus._run_case(
        tmp_path,
        case_id,
        tokenize_delay_s=TOKENIZE_DELAY_SECONDS,
        # Hold tokenization slow throughout one actual solver turn, so a
        # preparatory side call cannot consume the entire injected outage.
        tokenize_slow_after_requests=1,
        tokenize_timeout_s=TOKENIZE_TIMEOUT_SECONDS,
        historical_allocation=True,
    )

    calls = outcome.tokenize_request_log
    assert any(row["provider_requests"] == 0 and not row["delayed"] for row in calls)
    delayed = [row for row in calls if row["delayed"]]
    assert delayed and all(row["provider_requests"] == 1 for row in delayed)
    assert all(row["delayed"] for row in calls if row["provider_requests"] == 1)
    allocation_errors = [
        error for error in corpus.ALLOCATION_ERRORS if error in outcome.evidence
    ]
    assert not allocation_errors, (
        f"{case_id}: allocation errors={allocation_errors}; "
        f"result={outcome.engine_result!r}; exit={outcome.returncode}; "
        f"endpoint requests={outcome.endpoint_requests}; "
        f"elapsed={outcome.elapsed_seconds:.2f}s\n{outcome.engine_log[-6000:]}\n"
        f"{outcome.stdout[-2000:]}\n{outcome.stderr[-2000:]}"
    )
    assert outcome.engine_result == "SUBMITTED", (
        f"{case_id}: result={outcome.engine_result!r}; exit={outcome.returncode}; "
        f"elapsed={outcome.elapsed_seconds:.2f}s\n{outcome.engine_log[-6000:]}"
    )

    warning_events = []
    for line in outcome.engine_log.splitlines():
        if line.startswith("[sf] "):
            try:
                warning_events.append(json.loads(line[len("[sf] "):]))
            except json.JSONDecodeError:
                continue
    fallback_warning = next(
        (event for event in warning_events
         if event.get("kind") == "token_counting_unavailable"),
        None,
    )
    assert fallback_warning is not None, f"{case_id}: fallback warning was not logged"
    assert fallback_warning.get("reason") == "timeout", (
        f"{case_id}: fallback warning omitted its reason: {fallback_warning!r}"
    )
    assert any(
        event.get("kind") == "request_diet_applied"
        and event.get("measure_method") == "calibrated_bytes"
        and event.get("tokenize_availability") == "unavailable"
        and event.get("tokenize_failure_reason") == "timeout"
        for event in outcome.measurement_events
    ), f"{case_id}: fallback reason was not recorded in measurement events"


@pytest.mark.host_sandbox
def test_shipped_slow_tokenize_sends_measured_requests_that_name_what_is_left_out(tmp_path):
    from _narrowed_request import (
        assert_left_out_and_readable, assert_within_measured_cap, listed_as_left_out,
    )
    from kernel_scoped_required import INDEX_HEADER

    outcome = corpus._run_case(
        tmp_path, "legacy-guard22", tokenize_delay_s=TOKENIZE_DELAY_SECONDS,
        tokenize_slow_calls=SLOW_TOKENIZE_CALLS, tokenize_timeout_s=TOKENIZE_TIMEOUT_SECONDS,
    )
    assert outcome.delayed_tokenize_calls == SLOW_TOKENIZE_CALLS
    assert outcome.engine_result == "SUBMITTED"
    assert not [row for row in outcome.measurement_events if row["kind"] == "working_set_blocked"]
    wires = [path.read_bytes() for path in sorted((tmp_path / "run/wire").glob("*.request.json"))]
    sent = [wire for wire in wires if b"[StateFrame]\\n" in wire]
    assert sent
    for wire in sent:
        assert_within_measured_cap(wire, outcome.measurement_events)
    # The source did not fit whole, so the first request names every file it leaves out.
    first = json.loads(sent[0])
    index = next(row["content"] for row in first["messages"]
                 if INDEX_HEADER in str(row.get("content") or ""))
    named = re.findall(r"^- (\S+) \(\d+ bytes\)", index[index.index(INDEX_HEADER):], re.MULTILINE)
    assert named and all(listed_as_left_out(first, path) for path in named)
    for path in named:
        assert_left_out_and_readable(first, path)
