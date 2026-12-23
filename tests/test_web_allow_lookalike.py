"""The web allow list matches whole domain labels, not the end of the host string."""
import socket

import pytest

from stateframe.engine.kernel_web_fetch import WebPolicy, fetch


def _loopback(host, port, *, type):
    # A non-public answer: a host that passes the allow list is still refused before connecting.
    return [(socket.AF_INET, type, 6, "", ("127.0.0.1", port))]


@pytest.mark.parametrize("host,allowed", [
    ("evilexample.com", False),
    ("example.com", True),
    ("docs.example.com", True),
])
def test_allow_list_rejects_a_lookalike_domain(host, allowed):
    result = fetch(f"http://{host}/", WebPolicy(("example.com",)), resolver=_loopback)
    assert not result.ok
    if allowed:
        assert "non-public address" in result.refusal
    else:
        assert f"host is outside the web allow list: {host}" in result.refusal
