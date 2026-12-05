"""Check the bundled tiny_site request bytes in its own stock guard item."""

import pytest
from test_request_determinism import _assert_bundled_example_determinism


@pytest.mark.host_sandbox
def test_bundled_tiny_site_sends_identical_bytes_with_fixed_seed(tmp_path, monkeypatch):
    _assert_bundled_example_determinism(tmp_path, monkeypatch, "tiny_site")
