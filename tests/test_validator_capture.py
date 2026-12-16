"""One check review must see one complete, individually metered response."""
from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import kernel_measurement
import kernel_pilot
from kernel_launch_identity_cost import CHECK_VALIDATOR_TOOL, SPEC_EXTRACTION_TOOL
from kernel_request_kind import RequestKindError, validate_auxiliary_response
from kernel_v43g_guard import detect_response
from kernel_v46_mechanism_wiring import Decide2SideCallContract

from stateframe.engine.probes import react_repair


def _response(completion=32, finish="tool_calls"):
    call = {"type": "function", "function": {"name": CHECK_VALIDATOR_TOOL, "arguments": "{}"}}
    message = {"role": "assistant", "tool_calls": [call], "content": ""}
    return {"choices": [{"finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": 900, "completion_tokens": completion}}


class ValidatorCaptureTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "STATEFRAME_DEGENERATION_GUARD": "on",
            "STATEFRAME_SPEC_EXTRACTION_GUARDS": "on",
        }))
        self.enterContext(patch.object(kernel_pilot, "charge"))
        self.enterContext(patch.object(react_repair._frame_routes, "ROUTES_ACTIVE", False))

    def capture(self, response, tool=CHECK_VALIDATOR_TOOL):
        contract = Decide2SideCallContract("review", tool_name=tool)
        journal = SimpleNamespace(emit=lambda *args, **kwargs: {"event_id": "local"})
        measurement = SimpleNamespace(journal=journal, owner=SimpleNamespace(current_step=1), snapshot_id="unit")
        capture = kernel_measurement.RequestCapture(journal, 1, "unit", call_purpose="decide2")
        capture._wire_truth_side_call_contract = contract
        self.sends = 0

        def send(body, endpoint, key, *, side_call_contract, **kwargs):
            self.sends += 1
            if self.sends > 1:
                return {"finish_reason": "stop", "message": {}}
            retried = capture._v43g_retry_degenerate(
                response, body, endpoint, key, deadline=None, side_call_contract=side_call_contract)
            choice = response["choices"][0] if retried is None else retried
            validate_auxiliary_response(capture, choice)
            return choice

        capture.send = send
        self.meter = capture
        with patch.object(kernel_measurement, "RequestCapture", return_value=capture):
            return react_repair._capture_decide2_choice(
                measurement, {"temperature": 0}, "unused", "", side_call_contract=contract)

    def test_verdict_preserves_response_even_if_choice_shadows_cap(self):
        for shadow in ({}, {"completion_tokens": 12}):
            with self.subTest(shadow=shadow):
                response = _response(8000)
                response["choices"][0]["usage"] = shadow
                actual = self.capture(response)
                self.assertEqual(actual, response)
                self.assertEqual(actual["usage"]["completion_tokens"], 8000)

    def test_preserves_missing_zero_and_ambiguous_usage(self):
        for completion in (None, 0, 32):
            with self.subTest(completion=completion):
                response = _response(completion)
                if completion is None:
                    del response["usage"]["completion_tokens"]
                self.assertEqual(self.capture(response), response)
                self.assertEqual(self.meter.v43g_logical_prompt_tokens, 900)
                self.assertEqual(self.meter.v43g_last_completion_tokens, completion)
        response = _response()
        response["choices"].append(dict(response["choices"][0]))
        self.assertEqual(self.capture(response), response)

    def test_repeat_cut_consumes_only_one_verdict(self):
        response = _response(8000, "length")
        response["choices"][0]["message"]["content"] = "An incomplete statement. " * 100
        self.assertIsNotNone(detect_response(response))
        actual = self.capture(response)
        self.assertEqual(self.sends, 1)
        self.assertFalse(self.meter.v43g_degradation_retry_used)
        self.assertEqual(self.meter.v43g_logical_completion_tokens, 8000)
        self.assertEqual(actual, response)

    def test_ordinary_decision_keeps_retry(self):
        response = _response(8000, "length")
        response["choices"][0]["message"] = {"content": "An incomplete statement. " * 100}
        self.assertEqual(self.capture(response, "decide2_answer"), {"finish_reason": "stop", "message": {}})
        self.assertEqual(self.sends, 2)

    def test_wrong_tool_still_refused(self):
        response = _response()
        response["choices"][0]["message"]["tool_calls"][0]["function"]["name"] = "other"
        with self.assertRaises(RequestKindError):
            self.capture(response)

    def test_extraction_still_returns_one_choice(self):
        response = _response()
        response["choices"][0]["message"] = {"content": "[]"}
        result = self.capture(response, SPEC_EXTRACTION_TOOL)
        self.assertEqual(result, {**response["choices"][0], "usage": {"completion_tokens": 32}})
