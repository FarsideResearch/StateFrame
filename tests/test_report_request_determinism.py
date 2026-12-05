"""Check the bundled brief_to_report request bytes in its own stock guard item."""

import pytest
from test_request_determinism import _assert_bundled_example_determinism


@pytest.mark.host_sandbox
def test_bundled_brief_to_report_sends_identical_bytes_with_fixed_seed(tmp_path, monkeypatch):
    _assert_bundled_example_determinism(tmp_path, monkeypatch, "brief_to_report")
