"""Regression coverage for the live spec-obligation witness author call."""
from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from _journal import measurement_events
from kernel_request_kind import bind_auxiliary
from kernel_v46_mechanism_wiring import Decide2SideCallContract

from stateframe.engine import kernel_blind_witness as blind_witness
from stateframe.engine.kernel_measurement import AuditJournal, RequestCapture
from stateframe.engine.probes import react_repair
from stateframe.scripted_endpoint import Script, make_handler


class _AppendableAuditJournal(AuditJournal):
    """Supply the append protocol used by obligation extraction in this focused test."""

    def append(self, kind: str, **fields: object) -> dict[str, object]:
        return self.emit(kind, **fields)


def _serve_model_content_for_extraction(
    script: Script,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    base_handler = make_handler(script)

    class Handler(base_handler):
        def _send(self, status: int, payload: object) -> None:
            if status == 200 and isinstance(payload, dict):
                choices = payload.get("choices")
                choice = choices[0] if isinstance(choices, list) and choices else None
                message = choice.get("message") if isinstance(choice, dict) else None
                calls = message.get("tool_calls") if isinstance(message, dict) else None
                call = calls[0] if isinstance(calls, list) and calls else None
                function = call.get("function") if isinstance(call, dict) else None
                if (
                    isinstance(function, dict)
                    and function.get("name") == "spec_obligations_answer"
                ):
                    arguments = json.loads(function["arguments"])
                    obligations = (
                        arguments.get("obligations") if isinstance(arguments, dict) else None
                    )
                    if isinstance(obligations, list):
                        message["content"] = json.dumps(obligations)
                        message.pop("tool_calls", None)
                        choice["finish_reason"] = "stop"
                elif (isinstance(function, dict)
                      and function.get("name") == "decide2_answer"):
                    # The wire may carry commentary alongside a structured tool result.
                    # Only the contracted decide2_answer.source is authoritative.
                    message["content"] = (
                        "def test_O2_assistant_commentary():\n"
                        "    assert 1 == 2\n"
                    )
            super()._send(status, payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_live_witness_author_uses_decide2_contract_and_journals_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    repo = tmp_path / "repo"
    (repo / "shop").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "shop" / "pricing.py").write_text(
        "def apply_discount(price, percent):\n    return price * percent / 100\n",
        encoding="utf-8",
    )
    task_text = "apply_discount returns the price after the percentage discount"
    witness_source = (
        "def test_discounted_price_is_returned():\n"
        "    from shop.pricing import apply_discount\n"
        "    assert apply_discount(80.0, 25) == 60.0\n"
    )
    script = Script({
        "model": "scripted",
        "steps": [
            {"tool": "spec_obligations_answer", "arguments": {"obligations": [{
                "id": "O1",
                "clause": "intro",
                "obligation": "Return the price remaining after the discount.",
                "check": "Call apply_discount and verify the discounted price.",
                "depends_on": [],
                "files": [],
            }]}},
            {"tool": "decide2_answer", "arguments": {"source": witness_source}},
        ],
        "tokenize": {"mode": "ok"},
    })
    server, server_thread = _serve_model_content_for_extraction(script)
    run_dir = tmp_path / "run"
    journal = _AppendableAuditJournal(
        run_dir / "worker" / "measurement-runs", "wfx-u1", {},
    )
    contracts: list[object] = []
    endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"

    def provider(body: dict[str, object], *, side_call_contract=None) -> object:
        contracts.append(side_call_contract)
        capture = RequestCapture(
            journal, len(contracts) - 1, "wfx-u1-snapshot", call_purpose="decide2",
        )
        bind_auxiliary(capture, "decide2")
        return capture.send(
            dict(body), endpoint, "", side_call_contract=side_call_contract,
        )

    try:
        runtime = SimpleNamespace(journal=journal)
        ledger = react_repair._initialize_spec_obligations(
            {"msg": task_text}, repo, runtime, provider, enabled=True,
        )
        extracted = getattr(runtime, "_spec_obligations_extracted", ())
        obligations = react_repair._spec_obligations_from_ledger(ledger, extracted)
        authored = blind_witness.author_witnesses(
            obligations,
            spec_text=task_text,
            repo_root=repo,
            call=lambda prompt, max_tokens: react_repair._blind_witness_author_side_call(
                provider, prompt, max_tokens, journal=journal,
            ),
            window=65_536,
            cap=40_000,
            journal=journal,
        )
        script.assert_consumed()
    finally:
        shutdown_thread = threading.Thread(target=server.shutdown, daemon=True)
        shutdown_thread.start()
        shutdown_thread.join(timeout=5)
        server.server_close()
        server_thread.join(timeout=5)
        assert not shutdown_thread.is_alive(), "scripted endpoint shutdown step did not finish"
        assert not server_thread.is_alive(), "scripted endpoint serve loop stop was not reached"

    events = measurement_events(run_dir)
    assert any(
        event.get("kind") == "spec_obligations_extract" and event.get("outcome") == "model"
        for event in events
    ), "the witness author call must receive a model-backed ledger extraction"
    assert authored == {"O1": "tests/_witness/test_W_O1.py"}
    assert (repo / authored["O1"]).is_file()
    assert len(script.requests) == 2
    extraction_request, witness_request = script.requests
    assert "spec_obligations_answer" in {
        tool.get("function", {}).get("name") for tool in extraction_request.get("tools", [])
    }
    assert witness_request.get("tool_choice") == {
        "type": "function", "function": {"name": "decide2_answer"},
    }
    assert witness_request.get("chat_template_kwargs", {}).get("enable_thinking") is False
    assert isinstance(contracts[-1], Decide2SideCallContract)
    assert contracts[-1].tool_name == "decide2_answer"
    assert any(event.get("kind") == "blind_witness_author_request" for event in events)
    assert any(event.get("kind") == "blind_witness_authored" for event in events)
