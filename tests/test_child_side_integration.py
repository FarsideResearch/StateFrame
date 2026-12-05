import json
from types import SimpleNamespace

import kernel_bounded_http
import pytest
from kernel_measurement import _request_bytes_for_capture

from stateframe import _child
from stateframe.cache_metrics import SIDE_SENDS


@pytest.mark.parametrize("fails", [False, True])
def test_alternate_witness_preserves_ordered_transport_and_usage(tmp_path, monkeypatch, fails):
    trace = []
    side_receipts = tmp_path / SIDE_SENDS
    primary = "http://primary.invalid/v1/chat/completions"
    alternate = "http://alternate.invalid/v1/chat/completions"
    wire = b'{"model":"test","messages":[]}'

    def original(actual_wire, endpoint, key, *, record_attempts):
        assert (actual_wire, endpoint, key) == (wire, alternate, "")
        trace.append("transport")
        record_attempts([{"http_status": 503 if fails else 200}])
        if fails:
            raise OSError("mock failure")
        return b'{"usage":{"prompt_tokens":10,"completion_tokens":4,"cost":0.012}}'

    def ordered(original_transport, *args, **kwargs):
        trace.append("submission")
        try:
            return original_transport(*args, **kwargs)
        finally:
            trace.append("settlement")
            assert not side_receipts.exists()

    monkeypatch.setattr(kernel_bounded_http, "request_bytes", original)
    monkeypatch.setattr(_child, "HOST_STATE", {})
    monkeypatch.setattr(_child, "emit", lambda *_args, **_kwargs: None)
    _child.install_wire_recorder(tmp_path, primary)
    capture = SimpleNamespace(
        request_kind="decide2",
        witness_author_attempt=SimpleNamespace(transport=ordered),
        _wire_truth_side_call_contract=SimpleNamespace(tool_name="blind_witness_answer"),
    )
    transport_attempts = []
    if fails:
        with pytest.raises(OSError, match="mock failure"):
            _request_bytes_for_capture(capture, wire, alternate, "", record_attempts=transport_attempts.extend)
    else:
        _request_bytes_for_capture(capture, wire, alternate, "", record_attempts=transport_attempts.extend)

    assert trace == ["submission", "transport", "settlement"]
    assert transport_attempts == [{"http_status": 503 if fails else 200}]
    record = json.loads(side_receipts.read_text())
    assert record["call_kind"] == "blind_witness_answer"
    assert record["request_bytes"] == len(wire)
    assert record.get("provider_cost") == (None if fails else 0.012)
    assert list((tmp_path / "wire").glob("*.request.json")) == []
