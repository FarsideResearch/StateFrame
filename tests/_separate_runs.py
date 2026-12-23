"""For tests that run turns inside the test process: no test sees the state of an earlier one.

Import ``separate_runs`` in the test module.
"""
from __future__ import annotations

import sys

# These two read the context and the frame ceiling once, when first imported. The engine imports them
# late, so the first test that ran a turn under its own profile used to set the limits of every later
# test in the worker. Imported here, during collection, they take the session's environment.
import kernel_endpoint_size  # noqa: F401
import kernel_request_budget  # noqa: F401
import pytest


def _drop_text_for_the_next_request() -> None:
    delivery = sys.modules.get("kernel_wire_delivery")
    if delivery is not None:
        delivery.reset()


@pytest.fixture(autouse=True)
def separate_runs():
    """Text queued for a run's next request must not reach another test in the same process.

    A queued test result keeps the journal of its run. A later run tried to correct that result,
    wrote to the closed journal and stopped without sending a request.
    """
    _drop_text_for_the_next_request()
    yield
    _drop_text_for_the_next_request()
