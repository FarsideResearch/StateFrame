"""Exercise the real structured edit path between tool decoding and prefix proof."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from enginecheck import Scenario, run
from kernel_action_identity import canonical_edit


def _batch(tmp_path, task, files, sources):
    calls = [
        {"tool": "edit", "arguments": {"path": name, "function_source": text}}
        for name, text in sources.items()
    ]
    return run(
        Scenario(
            files=files,
            task=task,
            steps=[
                {
                    "tool": "spec_obligations_answer",
                    "arguments": {"obligations": []},
                    "required": False,
                },
                {**calls[0], "also": calls[1:]},
                {"tool": "run_tests", "arguments": {}, "required": False},
                {
                    "tool": "done",
                    "arguments": {"summary": "Review the edits and checks."},
                    "required": False,
                },
            ],
            cli_args=(
                "--parallel",
                "off",
                "--protect-tests",
                "all",
                "--no-run-environment",
                "--no-project-hooks",
                "--no-web",
                "--shell",
                "off",
                "--shell-network",
                "none",
                "--apply-changes",
                "--check",
                "tests/test_total.py",
            ),
        ),
        tmp_path,
    )


@pytest.mark.host_sandbox
def test_batch_keeps_exact_whole_files_through_dispatch_and_delivery(tmp_path):
    sources = {
        "net.py": "\ndef net():\n    return 7\n",
        "fee.py": "def fee():\r\n    return 2\r\n",
        "tax.py": "def tax():\n    return 1",
    }
    files = {name: f"def {name[:-3]}():\n    return 0\n".encode() for name in sources}
    files["tests/test_total.py"] = (
        b"from net import net\nfrom fee import fee\nfrom tax import tax\n\n"
        b"def test_total():\n    assert net() + fee() + tax() == 10\n"
    )
    trace = _batch(
        tmp_path,
        "Update net.py, fee.py and tax.py to return 7, 2 and 1 respectively.",
        files,
        sources,
    )
    applied = [
        e
        for e in trace.events
        if e["kind"] == "native_batch_call_receipt" and e["tool"] == "edit"
    ]
    assert [(e["batch_index"], e["receipt_status"]) for e in applied] == [
        (0, "APPLIED"),
        (1, "APPLIED"),
        (2, "APPLIED"),
    ]
    assert len({e["origin_request_id"] for e in applied}) == 1
    assert trace.exit_code == 0, trace.output[-1000:]
    attempts = [
        e["receipt"]["attempt"]
        for e in trace.events
        if e["kind"] == "action_receipt" and e["receipt"]["kind"] == "edit"
    ]
    decisions = [
        e["input_identity"]
        for e in trace.events
        if e["kind"] == "predispatch_decision"
        and e["input_identity"].get("kind") == "edit"
    ]
    for name, attempt, decision in zip(sources, attempts, decisions, strict=True):
        text = sources[name]
        owner = SimpleNamespace(
            root=trace.repo,
            workspace_revision=attempt["read_set_revision"],
            leading_hypothesis_id=attempt["leading_hypothesis_id"],
        )
        expected = canonical_edit(
            owner, trace.repo / name, dialect="replace_fn", old="", new=text
        )
        assert attempt == expected
        assert decision["fingerprint"] == expected["fingerprint"]
        assert (trace.run_dir / "workspace" / name).read_bytes() == text.encode()
        assert (trace.repo / name).read_bytes() == text.encode()


@pytest.mark.host_sandbox
def test_whitespace_only_file_cannot_authorize_the_next_write(tmp_path):
    files = {
        "price.py": b"SUBTOTAL = 18\n",
        "handling.py": b"def fee():\n    return 0\n",
        "tests/test_total.py": (
            b"from price import SUBTOTAL\nfrom handling import fee\n\n"
            b"def test_total():\n    assert SUBTOTAL + fee() == 25\n"
        ),
    }
    sources = {"price.py": " \t  \r\n", "handling.py": "def fee():\n    return 7\n"}
    trace = _batch(
        tmp_path,
        "Update the amount in price.py and the fee in handling.py to total 25.",
        files,
        sources,
    )
    receipts = [
        e
        for e in trace.events
        if e["kind"] == "native_batch_call_receipt" and e["tool"] == "edit"
    ]
    assert receipts and receipts[0]["batch_index"] == 0
    assert all(
        r["receipt_status"] != "APPLIED" for r in receipts if r["batch_index"] > 0
    )
    assert (trace.run_dir / "workspace" / "handling.py").read_bytes() == files[
        "handling.py"
    ]
    for name, data in files.items():
        assert (trace.repo / name).read_bytes() == data
