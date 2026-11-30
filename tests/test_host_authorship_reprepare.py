"""A replacement capture shares the step's host-authorship ledger; it never forks it."""
from __future__ import annotations

import kernel_host_authorship as authorship
import kernel_measurement
import kernel_request_reprepare as reprepare
import pytest


def test_replacement_capture_shares_ledger_by_reference(tmp_path, monkeypatch):
    monkeypatch.setenv(authorship.MODE_ENV, "shadow")
    journal = kernel_measurement.AuditJournal(tmp_path, "host-authorship-reprepare", {})
    original = kernel_measurement.RequestCapture(journal, 2, "snapshot")
    ledger = authorship.HostAuthorship(2, original.request_id)
    row = authorship.author_row(ledger, "user", authorship.builder().host("[Panel]"), kind="panel",
                                site="t.panel")
    original._host_authorship = ledger
    original._framefit5_newest_user_suffix = ({"role": "user", "content": "newest"},)

    fresh = reprepare._replacement_capture(original)

    assert fresh is not original
    assert fresh._host_authorship is ledger  # same object: not a deep copy, not dropped
    # Ordinary stable fields are still copied, so only the ledger is shared.
    assert fresh._framefit5_newest_user_suffix == original._framefit5_newest_user_suffix
    assert fresh._framefit5_newest_user_suffix[0] is not original._framefit5_newest_user_suffix[0]
    # Rows the replacement's passes author are visible through the original's reference.
    authorship.author_row(fresh._host_authorship, "user", authorship.builder().host("[Later]"),
                          kind="panel", site="t.later")
    assert authorship.row_kind(original._host_authorship, {"role": "user", "content": "[Later]"}) == "panel"
    assert authorship.row_kind(fresh._host_authorship, row) == "panel"
    assert "_host_authorship" in reprepare._STABLE and "_host_authorship" in reprepare._OPAQUE
    # Off: there is nothing to share and nothing is created.
    plain = kernel_measurement.RequestCapture(journal, 2, "snapshot")
    assert reprepare._replacement_capture(plain)._host_authorship is None


def test_replacement_capture_keeps_links_and_route_provenance_but_discards_retry_input(tmp_path):
    journal = kernel_measurement.AuditJournal(tmp_path, "reprepare-owner-fields", {})
    original = kernel_measurement.RequestCapture(journal, 2, "snapshot")
    original.linked_keep_first = ("src/linked.py", "tests/test_linked.py")
    original._provider_probe_provenance = {
        "schema": "stateframe-probe-destination/1",
        "source": "model_router",
        "provider_id": "worker",
        "endpoint": "http://127.0.0.1/v1/chat/completions",
        "credential_source": "env",
        "credential_env": "FIXTURE_API_KEY",
    }
    original._capacity_retry_original_body = {"messages": [{"role": "user", "content": "rejected draft"}]}

    replacement = reprepare._replacement_capture(original)

    assert replacement.request_id != original.request_id
    assert replacement.linked_keep_first == original.linked_keep_first
    assert replacement._provider_probe_provenance == original._provider_probe_provenance
    assert replacement._provider_probe_provenance is not original._provider_probe_provenance
    assert not hasattr(replacement, "_capacity_retry_original_body")

    original._unexpected_request_owner = object()
    with pytest.raises(reprepare.RequestPreparationContractError, match="_unexpected_request_owner"):
        reprepare._replacement_capture(original)
