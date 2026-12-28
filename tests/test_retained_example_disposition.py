"""Only accepted replies can retire a notice during checkpoint recovery."""

import kernel_continuation_restart as restart
import kernel_retained_example as example
import pytest
import test_retained_example_continuation as continuation

restart_environment = continuation.restart_environment


@pytest.mark.parametrize("flag", [None, False, 1, "true", True])
def test_only_an_accepted_offer_survives_restart(tmp_path, flag):
    with continuation._worker(tmp_path) as (journal, runtime):
        continuation._arm(runtime)
        continuation._checkpoint(runtime)
        sent = continuation._send(runtime)
        fields = {} if flag is None else {"retained_example_accepted": flag}
        row = journal.emit(
            "response_received",
            request_id=sent["request_id"],
            transport_attempt_id=sent["event_id"],
            **fields,
        )
        example.accept_response(runtime, sent, row)
        restored = continuation._restoring(journal, runtime)
        restart.restore_runtime(restored)
        expected = (sent["request_id"],) if flag is True else ()
        assert runtime._example_deliveries == restored._example_deliveries == expected
