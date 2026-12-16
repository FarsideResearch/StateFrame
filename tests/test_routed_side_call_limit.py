"""A forced answer closed at a lower route cap is still a cut."""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import kernel_check_validator as validator
import kernel_frame_routes as routes
import kernel_measurement
import kernel_pilot
from kernel_launch_identity_cost import CHECK_VALIDATOR_TOOL
from kernel_request_kind import validate_auxiliary_response
from kernel_spec_obligations import ExtractionReply

from stateframe.engine.probes import react_repair as runner

SPEC = "The list must contain exactly four values."
LINE = "assert len(items) == 8"


class RoutedSideCallTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "STATEFRAME_CHECK_VALIDATOR": "on", "STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT": "low",
            "STATEFRAME_CHECK_VALIDATOR_MAX_TOKENS": "8000", "STATEFRAME_SPEC_EXTRACTION_GUARDS": "on",
            "STATEFRAME_SPEC_OBLIGATIONS_MAX_TOKENS": "6000", "STATEFRAME_CONTEXT_TOKENS": "65536",
            "STATEFRAME_REASONING_PROFILE": "on", "STATEFRAME_REASONING_MODE": "on",
            "STATEFRAME_DEGENERATION_GUARD": "off",
        }))
        self.enterContext(patch.object(kernel_pilot, "charge"))
        self.enterContext(patch.object(routes, "ROUTES_ACTIVE", True))
        self.events = []
        journal = SimpleNamespace(emit=lambda event, **row: self.events.append((event, row)))
        self.runtime = SimpleNamespace(journal=journal, owner=SimpleNamespace(current_step=1), snapshot_id="test")
        self.wires = []
        self.limit = 1024
        self.count = 1024
        self.rows = []
        self.enterContext(patch.object(routes, "resolve", side_effect=self.route))
        self.enterContext(patch.object(kernel_measurement.RequestCapture, "send", autospec=True,
                                       side_effect=self.send))

    def route(self, role):
        self.assertEqual(role, "decide2")
        return routes.Route(role, "run", None, {"endpoint": "unused", "max_tokens": self.limit})

    def send(self, capture, body, endpoint, key, *, side_call_contract, **kwargs):
        self.wires.append(body)
        self.assertEqual(body["tools"][0]["function"]["name"], side_call_contract.tool_name)
        capture._wire_truth_side_call_contract = side_call_contract
        if side_call_contract.tool_name == CHECK_VALIDATOR_TOOL:
            answer = {"verdict": "contradicts", "document_sentence": SPEC, "check_line": LINE,
                      "reason": "Incorrect length", "facts_needed": []}
        else:
            answer = {"obligations": self.rows}
        function = {"name": side_call_contract.tool_name, "arguments": json.dumps(answer)}
        choice = {"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [
            {"type": "function", "function": function}]}}
        count = body["max_tokens"] if self.count is None else self.count
        response = {"choices": [choice], "usage": {"prompt_tokens": 900, "completion_tokens": count}}
        capture._v43g_retry_degenerate(response, body, endpoint, key, deadline=None,
                                       side_call_contract=side_call_contract)
        validate_auxiliary_response(capture, choice)
        return choice

    def choose(self, body, *, side_call_contract):
        return runner._capture_decide2_choice(self.runtime, body, "unused", "", side_call_contract=side_call_contract)

    def provider(self, body, *, side_call_contract):
        choice = self.choose(body, side_call_contract=side_call_contract)
        return runner._decide2_provider_result(choice, side_call_contract=side_call_contract)

    def extract(self):
        return runner._spec_side_call(self.provider, "Extract.", 6000, decision_id="spec")

    def test_extraction_only_retries_when_the_route_allows_growth(self):
        self.rows = [{"id": "O1", "clause": "intro", "obligation": SPEC, "check": "Check the length.",
                      "source": {"quote": SPEC, "clause": "intro"}, "depends_on": [], "files": [],
                      "kind": "behavior"}]
        self.count = None
        for limit, expected in ((1024, [1024]), (9000, [6000, 9000])):
            with self.subTest(limit=limit):
                self.limit = limit
                self.wires.clear()
                self.events.clear()
                runtime = SimpleNamespace(journal=self.runtime.journal)
                runner._extract_spec_obligation_rows(SPEC, Path.cwd(), runtime, self.provider)
                self.assertEqual([wire["max_tokens"] for wire in self.wires], expected)
                cuts = [row for name, row in self.events if name == "obligations_truncated"]
                self.assertEqual([row["cap"] for row in cuts], expected)
                self.assertEqual([row["tokens"] for row in cuts], expected)
                self.assertEqual([row["next_cap"] for row in cuts], [*expected[1:], None])

    def test_routed_verdict_uses_final_limit_for_cut_and_journal(self):
        for route_limit, count, effective, cut in (
            (1024, 1024, 1024, True), (1024, 1023, 1024, False),
            (12000, 8000, 8000, True), (12000, 7999, 8000, False),
        ):
            with self.subTest(route_limit=route_limit, count=count):
                self.events.clear()
                self.limit, self.count = route_limit, count
                service = runner._host_check_validator(
                    self.choose, spec_text=SPEC, state={}, journal=self.runtime.journal)
                review = service.review("size", f"def test_limit():\n    {LINE}\n")
                self.assertEqual(self.wires[-1]["max_tokens"], effective)
                self.assertEqual(review.outcome, "truncated" if cut else "retired")
                event, = [row for event, row in self.events if event == validator.VERDICT_EVENT]
                self.assertEqual(event["calls"][0]["max_tokens"], effective)
                self.assertEqual(event["completion_tokens_total"], count)
                self.assertEqual(event["prompt_tokens_total"], 900)

    def test_routed_extraction_retains_actual_count_and_reported_finish(self):
        answer = self.extract()
        self.assertEqual(self.wires[-1]["max_tokens"], 1024)
        self.assertIsInstance(answer, ExtractionReply)
        self.assertEqual((answer.finish_reason, answer.completion_tokens, answer.reported_finish_reason),
                         ("length", 1024, "tool_calls"))
        self.count = 1023
        self.assertEqual(self.extract(), "[]")
        self.limit = 12000
        self.count = 6000
        self.assertIsInstance(self.extract(), ExtractionReply)
        self.assertEqual(self.wires[-1]["max_tokens"], 6000)

    def test_extraction_guard_off_retains_legacy_decoding(self):
        with patch.dict(os.environ, {"STATEFRAME_SPEC_EXTRACTION_GUARDS": "off"}):
            self.assertEqual(self.extract(), "[]")
