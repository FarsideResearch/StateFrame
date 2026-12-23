"""When a request without an answer counts as in flight instead of failed."""
from __future__ import annotations

import threading

import kernel_bounded_http
import pytest

from stateframe import _child


def _helper_died() -> Exception:
    return kernel_bounded_http._child_transport_error(b"", "", "http://127.0.0.1:1/v1")


def _provider_error() -> Exception:
    return kernel_bounded_http._child_transport_error(
        b'{"error_type": "HTTPError", "http_status": 500}', "", "http://127.0.0.1:1/v1")


@pytest.fixture(autouse=True)
def short_grace(monkeypatch):
    monkeypatch.setattr(_child, "STOP_SIGNAL_GRACE_SECONDS", 0.3)


def test_a_helper_that_died_without_a_report_is_what_a_group_stop_leaves():
    assert _helper_died().error_type == "ChildProcessError"
    assert _provider_error().error_type == "HTTPError"


@pytest.mark.parametrize("error", [_helper_died, _provider_error, lambda: TimeoutError("deadline")])
def test_any_request_that_ends_after_the_stop_is_in_flight(error):
    assert _child._stopped_mid_request(error(), lambda: True) is True


@pytest.mark.parametrize("error", [_helper_died, _provider_error, lambda: TimeoutError("deadline")])
def test_without_a_stop_the_request_failed(error):
    assert _child._stopped_mid_request(error(), lambda: False) is False
    assert _child._stopped_mid_request(error(), None) is False


def test_a_stop_that_shows_just_after_the_helper_died_counts():
    stopped = threading.Event()
    threading.Timer(0.05, stopped.set).start()
    assert _child._stopped_mid_request(_helper_died(), stopped.is_set) is True


def test_a_provider_error_is_not_given_the_wait():
    stopped = threading.Event()
    threading.Timer(0.05, stopped.set).start()
    assert _child._stopped_mid_request(_provider_error(), stopped.is_set) is False
