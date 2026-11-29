"""Chunk rex regression rows for batched read exchange retention."""
from __future__ import annotations

import pytest


@pytest.mark.host_sandbox
@pytest.mark.parametrize("budget", ["12000", "24000"])
def test_batch_read_exchange_keeps_earlier_page(tmp_path, budget):
    # Reuse the established end-to-end scenario and its unchanged expectations.
    from test_working_set_read_exchange_cli import test_read_exchange_continues

    test_read_exchange_continues(tmp_path, budget, "batch")
