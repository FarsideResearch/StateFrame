"""Blind-witness output is bounded independently of ordinary solver output."""

import hashlib
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from enginecheck import Scenario, run

from stateframe.scripted_endpoint import make_handler

_REQUIREMENTS = ("Return the stable public count as 2.", "Preserve the separate count status as ready.")
_TASK = " ".join(_REQUIREMENTS)
_CHECK = "tests/test_counter.py"
_SOURCE = (
    "from counter import COUNT, STATUS\n\n"
    "def test_O1_count():\n    assert COUNT == 2\n\n"
    "def test_O2_status():\n    assert STATUS == 'ready'\n"
)
_FILES = {
    "counter.py": b"COUNT = 1\nSTATUS = 'ready'\n",
    _CHECK: _SOURCE.encode(),
}


def _obligations(count=2):
    return [
        {"id": f"O{index}", "clause": "intro",
         "obligation": _REQUIREMENTS[(index - 1) % len(_REQUIREMENTS)],
         "check": f"Run public check O{index}.", "files": ["counter.py"],
         "source": {"clause": "intro", "quote": _REQUIREMENTS[(index - 1) % len(_REQUIREMENTS)]}}
        for index in range(1, count + 1)
    ]


def _serve_with_length(script):
    base = make_handler(script)

    class Handler(base):
        def _send(self, status, payload):
            if status == 200 and isinstance(payload, dict) and payload.get("choices"):
                [choice] = payload["choices"]
                for call in choice["message"].get("tool_calls", ()):
                    if call["function"]["name"] == "decide2_answer":
                        # A complete looking source still has no authority when the
                        # physical provider marked its response as length-limited.
                        choice["finish_reason"] = "length"
            super()._send(status, payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.mark.host_sandbox
@pytest.mark.parametrize("arm", ["complete", "truncated", "off"])
def test_native_witness_budget_preserves_solver_and_ownership(tmp_path, monkeypatch, arm):
    profile = json.loads(
        (Path(__file__).resolve().parents[1] / "src/stateframe/profiles/r2hc3.json").read_bytes(),
    )
    witness_mode = "off" if arm == "off" else "on"
    profile["switches"].update({
        # Witness authoring is opt-in and starts after the first edited public green.
        "STATEFRAME_SPEC_WITNESSES": witness_mode,
        # Keep the high-cap arm independent of the solver default lowered by e7ba4268.
        "STATEFRAME_HERO_OUTPUT_TOKENS": "48000",
    })
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile))
    # Witness extraction and authoring only run with witnesses on. Authoring starts
    # on the first public green of an edited tree, after a baseline public check.
    steps = [] if arm == "off" else [
        {"tool": "spec_obligations_answer", "arguments": {"obligations": _obligations()}},
    ]
    steps.extend([
        {"tool": "run_tests", "arguments": {"target": _CHECK}},
        {"tool": "str_replace", "arguments": {
            "path": "counter.py", "old_str": "COUNT = 1", "new_str": "COUNT = 2",
        }},
    ])
    if arm != "off":
        steps.append({"tool": "decide2_answer", "arguments": {"source": _SOURCE}})
    steps.append({"tool": "run_tests", "arguments": {"target": _CHECK}})
    if arm == "truncated":
        monkeypatch.setattr("enginecheck.serve", _serve_with_length)
        steps.append({"tool": "read", "arguments": {"path": "counter.py"}})
    else:
        steps.append({"tool": "done", "arguments": {"summary": "Count now returns 2; status remains ready."}})
    trace = run(Scenario(
        files=_FILES, task=_TASK, steps=steps, max_turns=4 if arm == "truncated" else 8,
        cli_args=("--profile", str(profile_path), "--apply-changes", "--no-run-environment"),
    ), tmp_path)
    sealed = json.loads((trace.run_dir / "spec.json").read_bytes())
    assert sealed["environment"]["STATEFRAME_SPEC_WITNESSES"] == witness_mode
    solver_cap = int(sealed["environment"]["STATEFRAME_HERO_OUTPUT_TOKENS"])
    assert solver_cap == 48_000
    dedicated = {"decide2_answer", "spec_obligations_answer"}
    authors = []
    ordinary = []
    extraction = []
    for request, raw in zip(trace.request_json, trace.requests):
        names = {tool.get("function", {}).get("name") for tool in request.get("tools", ())}
        if names == {"decide2_answer"}:
            authors.append(request)
        elif names & dedicated:
            extraction.append(request)
        else:
            ordinary.append((request, raw))
    assert len(extraction) == (0 if arm == "off" else 1)
    assert len(ordinary) >= 4
    assert any(body.get("max_tokens", 0) > 8_192 for body, _ in ordinary)
    assert any(e.get("kind") == "test_subprocess_completed" and e.get("exit_code") == 0
               and e.get("selectors") == [_CHECK] for e in trace.events)
    if arm != "truncated":
        assert trace.exit_code == 0, trace.output
        assert (trace.repo / "counter.py").read_bytes() == b"COUNT = 2\nSTATUS = 'ready'\n"

    native_authored = {e["id"]: e["sha256"] for e in trace.events if e.get("kind") == "blind_witness_authored"}
    native_missing = {e["id"]: e["reason"] for e in trace.events if e.get("kind") == "blind_witness_missing"}
    if arm == "complete":
        assert set(native_authored) == {"O1", "O2"}
        assert not native_missing
    else:
        assert not native_authored
        assert not (trace.repo / "tests/_witness").exists()
        if arm == "truncated":
            assert native_missing == {"O1": "response_truncated_length", "O2": "response_truncated_length"}
        else:
            assert not native_missing

    (tmp_path / "native-proof.json").write_text(json.dumps({
        "author_caps": [request["max_tokens"] for request in authors],
        "author_input_sha256": [hashlib.sha256(
            json.dumps({k: v for k, v in request.items() if k != "max_tokens"}, sort_keys=True).encode(),
        ).hexdigest() for request in authors],
        "ordinary_caps": [body.get("max_tokens") for body, _ in ordinary],
        "ordinary_wire_sha256": [hashlib.sha256(raw).hexdigest() for _, raw in ordinary],
        "authored_tape": native_authored, "missing_tape": native_missing,
    }, indent=2))
    assert [request["max_tokens"] for request in authors] == ([] if arm == "off" else [8_192])


@pytest.mark.parametrize(("count", "cap", "window", "expected_ceiling"), [
    (16, 48_000, 65_536, 8_192),
    (2, 1_570, 65_536, 1_570),
    (2, 48_000, 1_700, 48_000),
])
def test_per_group_limit_composes_with_caller_and_context(
    tmp_path, monkeypatch, count, cap, window, expected_ceiling,
):
    from stateframe.engine import kernel_blind_witness as witness

    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    captured = []
    source = "from counter import COUNT\n" + "".join(
        f"\ndef test_O{index}_behavior():\n    assert COUNT == 2\n"
        for index in range(1, count + 1)
    )

    def call(prompt, limit):
        captured.append((prompt, limit))
        return source

    paths = witness.author_witnesses(
        _obligations(count), spec_text=_TASK, repo_root=tmp_path, call=call,
        window=window, cap=cap, journal={}, api_signatures="",
    )

    assert set(paths) == {f"O{index}" for index in range(1, count + 1)}
    [(prompt, limit)] = captured
    estimated_input = (len(prompt.encode()) + witness.INPUT_TOKEN_BYTES - 1) // witness.INPUT_TOKEN_BYTES
    assert limit == min(expected_ceiling, window - estimated_input - witness.OUTPUT_RESERVE_TOKENS)
