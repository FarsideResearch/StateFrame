"""Compare the A9 pre-wall traces with public 0.9.8 and the end-to-end wires across the switch."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from _stateframe_home import isolated_stateframe_home
from tools.pinned_tree import pinned_tree

pytestmark = pytest.mark.host_sandbox

RELEASE = "47db805430cb312c05b5b487cc9ff78771723003"
SWITCH = "STATEFRAME_A9_BYTE_WALL_RECOVERY"
ROOT = Path(__file__).resolve().parents[1]
# The scripted end-to-end run carries every prompt, tail and receipt change landed since 0.9.8,
# none of them A9's, so its bytes are compared as a same-tree A/B (switch off against on, both
# byte-exact) instead of against the 0.9.8 wire. The A9 admission, retry and read traces stay
# pinned to the public release.
SAME_TREE_PARTS = ("provider_wires", "tool_replies")


def _matched_state_bytes(priced):
    """Attribute the physical plain request before scripted generation."""
    from collections import Counter

    assert priced.certificate.layout == "plain"
    body = json.loads(priced.wire)
    carriers = {witness.message_index for witness in priced.certificate.witnesses}
    parts = Counter(dict(priced.section_breakdown))
    del parts["fixed_and_layout"]
    for tool in body["tools"]:
        parts["tool/" + tool["function"]["name"]] += len(json.dumps(tool).encode())
    for index, row in enumerate(body["messages"]):
        if index in carriers:
            continue
        content = str(row.get("content"))
        if row["role"] == "system":
            parts["system"] += len(json.dumps(row).encode())
        elif content.startswith("Task:"):
            parts["task"] += len(json.dumps(row).encode())
        elif content.startswith("[StateFrame]\n"):
            payload = json.loads(content.split("\n", 1)[1])
            for field, value in payload["state"].items():
                fragment = json.dumps({field: value}, ensure_ascii=False,
                                      sort_keys=True, separators=(",", ":"))[1:-1]
                encoded = json.dumps(fragment)[1:-1].encode()
                assert fragment in content
                parts["state/" + field] += len(encoded)
        elif row["role"] in {"assistant", "tool"}:
            parts["exchange"] += len(json.dumps(row).encode())
    parts["serializer_remainder"] = len(priced.wire) - sum(parts.values())
    assert parts["serializer_remainder"] >= 0
    assert sum(parts.values()) == len(priced.wire)
    return dict(parts)


def _trace(work, mode, *, early=False):
    from dataclasses import replace
    from types import SimpleNamespace

    from kernel_capacity_retry import compact_tool_prose
    from kernel_read_exec import dispatch_live_read
    from kernel_read_receipts import begin_read_attempt
    from kernel_working_set_live import read_admission_floor, read_admission_snapshot
    from kernel_working_set_prepare import Blocked, Measurement, prepare_candidate
    from kernel_working_set_state import state_for
    from test_read_admission_qualification import seal_fixture
    from test_request_determinism import EXAMPLES, _run_scripted_example
    from test_working_set_capacity_retry import retry_case, transport
    from test_working_set_prepare import snapshot

    from stateframe import profiles, runner

    work.mkdir()
    parts = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
        reference_profile = work.parent / "reference-profile.json"
        if mode == "release":
            # The pinned 0.9.8 tree has no profiles.LOCAL; name the profile it shares.
            reference_profile.write_text(json.dumps(profiles.load("r2hc3")))
        else:
            patch.setenv(SWITCH, mode)
            # Exercise the same release profile on each side. Later defaults
            # increase the read range and reserve a different output budget.
            switches = {**json.loads(reference_profile.read_text()), SWITCH: mode,
                        "STATEFRAME_HERO_SOURCE_EVIDENCE": "off", "REACT_REASONING_BUDGET_TOKENS": "4096"}
            patch.setenv("STATEFRAME_HERO_SOURCE_EVIDENCE", "off")
            patch.setattr(profiles, "load", lambda _profile: dict(switches))
        patch.setenv("STATEFRAME_PROVIDER", "llama.cpp")
        patch.setenv("SF_LAB_DETFIX3", "on")
        runner.test_interpreter.choose = lambda *args, **kwargs: (sys.executable, "parity test interpreter")
        context = replace(snapshot(), prompt_limit=90, context_limit=100, byte_cap=12_000)
        # Token-limit refusal requires an exact count on newer releases. Supply
        # the same exact measurement to both sides of the comparison.
        blocked = prepare_candidate(context, measure=lambda _: Measurement(120, 90, "tokenize", "fixture"))
        assert isinstance(blocked, Blocked) and blocked.reason.value == "TOKEN_ADMISSION_SEARCH_EXHAUSTED"
        parts["small_context"] = {
            "reason": blocked.reason.value,
            "trials": [(trial.body_sha256, trial.violated_limits) for trial in blocked.trials],
        }

        fixture = work / "read"
        fixture.mkdir()
        _, runtime, body, _, _, tools = seal_fixture(fixture, patch)
        tools[0]["function"]["description"] = ""
        compact_tool_prose(body)
        assert tools[0]["function"]["description"] == ""
        parts["retry_menu"] = tools
        if not early:
            from kernel_working_set_allocator import DEFERRED, FULL
            from kernel_working_set_render import render_assignment

            retry_dir = work / "retry"
            retry_dir.mkdir()
            with patch.context() as transport_patch:
                _, request, full, _, wires, _ = retry_case(retry_dir, transport_patch)
                sealed = full.certificate.snapshot
                slot, = sealed.sources
                retry_body = json.loads(sealed.fixed_body)
                retry_body["tools"] = tools
                submitted = render_assignment(replace(sealed, fixed_body=json.dumps(retry_body).encode()),
                                              {slot.key: FULL})
                request._working_set_certificate = submitted.certificate
                request._capacity_retry_original_body = json.loads(submitted.wire)

                def refit(*args):
                    compact_tool_prose(retry_body)
                    retry = render_assignment(replace(sealed, fixed_body=json.dumps(retry_body).encode()),
                                              {slot.key: DEFERRED})
                    request._working_set_certificate = retry.certificate
                    request._request_measurement = SimpleNamespace(prompt_tokens=1000, output_tokens=100)
                    return json.loads(retry.wire), retry.wire, args[-1]

                transport_patch.setattr("kernel_capacity_retry.reseal_capacity_retry", refit)
                transport(request, submitted)
                assert len(wires) == 2 and wires[0] != wires[1]
                assert all(json.loads(wire)["tools"][0]["function"]["description"] == "" for wire in wires)
                parts["physical_retry_wires"] = [wire.decode() for wire in wires]
        (fixture / "source.py").write_text("λ" * 3000 + " TARGET_LITERAL\n")
        args = {"path": "source.py", "max_chars": 512, "max_lines": 120}
        call_id = "locator"
        runtime.native_batch = SimpleNamespace(inflight={"id": call_id, "type": "function",
            "function": {"name": "read", "arguments": json.dumps(args)}}, origin=call_id)
        scope = begin_read_attempt(runtime, args, call_id=call_id)
        if early:
            # Mutation of the acceptance boundary, before a real wall request.
            state_for(runtime).paging_layout = "stable_first"
            # The released read fixture's plain authority cannot be replaced by
            # this cache layout. Report the altered floor outcome in the trace.
            try:
                floor = read_admission_snapshot(runtime, body["messages"], byte_cap=12_000)
                parts["read_floor"] = read_admission_floor(floor).wire.decode()
            except (TypeError, ValueError, RuntimeError) as error:
                parts["read_floor"] = type(error).__name__
        else:
            floor = read_admission_snapshot(runtime, body["messages"], byte_cap=12_000)
            priced = read_admission_floor(floor)
            parts["read_floor"] = priced.wire.decode()
            parts["matched_state_bytes"] = _matched_state_bytes(priced)
            if mode in {"off", "on"}:
                for switch in ({"off": "on", "on": "off"}[mode], mode):
                    patch.setenv(SWITCH, switch)
                    matched = read_admission_snapshot(runtime, body["messages"], byte_cap=12_000)
                    assert read_admission_floor(matched).wire == priced.wire
        result, output, _, metadata = dispatch_live_read(
            fixture, fixture / "source.py", "source.py", "source.py", 0,
            args=args, measurement=runtime, step=1, bolt=SimpleNamespace(receipt=lambda *a, **k: None),
            policy=None, resolved_path="source.py", visible_messages=body["messages"])
        scope.finish(result)
        if not early:
            assert result == "OK" and metadata["shown_chars"] == 1 and metadata["next_cursor"]
        parts["locator_reply"] = [result, output, metadata["effective_range"], metadata["next_cursor"]]
        if not early:
            from hashlib import sha256

            hashes, requests, _ = _run_scripted_example(
                patch, "discount_bug", EXAMPLES["discount_bug"], work / "script")
            parts["provider_wires"] = [p.read_bytes().decode() for p in
                sorted((work / "script/run/wire").glob("*.request.json"))]
            assert len(parts["provider_wires"]) == len(hashes) == len(requests) > 1
            assert [sha256(wire.encode()).hexdigest() for wire in parts["provider_wires"]] == hashes
            parts["tool_replies"] = [
                [row for row in request["messages"] if row.get("role") == "tool"]
                for request in requests]
            assert any(parts["tool_replies"])
            summary = json.loads((work / "script/run/summary.json").read_text())
            assert summary["succeeded"] and summary["check_outcome"] == "pass"
            parts["graded"] = {"succeeded": summary["succeeded"], "files": summary["files_changed"]}
    return parts


def _isolated_trace(tree, work, mode, *, early=False):
    env = {key: val for key, val in os.environ.items() if not key.startswith("STATEFRAME_")}
    env["STATEFRAME_HOME"] = str(Path(isolated_stateframe_home()) / f"{work.name}-home")
    env["PYTHONPATH"] = os.pathsep.join(str(tree / subpath)
                                      for subpath in ("src", "src/stateframe/engine", "tests"))
    # Executing this file as a script would prepend the current tests directory
    # and mix this release's fixtures into the pinned baseline process.
    entry = "import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name='__main__')"
    completed = subprocess.run([sys.executable, "-c", entry, str(Path(__file__).resolve()),
                                str(work), mode, str(int(early))],
                               cwd=tree, env=env, capture_output=True, text=True, timeout=600, check=False)
    assert completed.returncode == 0, completed.stdout[-6000:] + completed.stderr[-6000:]
    return json.loads((work / "trace.json").read_text())


def test_a9_preblock_wires_and_tool_replies_equal_public_098(tmp_path, tmp_path_factory):
    release = pinned_tree(RELEASE, tmp_path_factory)
    assert subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{RELEASE}^{{commit}}"], cwd=ROOT,
        text=True).strip() == RELEASE
    assert 'version = "0.9.8"' in (release / "pyproject.toml").read_text()
    golden = _isolated_trace(release, tmp_path / "release", "release")
    off = _isolated_trace(ROOT, tmp_path / "off", "off")
    on = _isolated_trace(ROOT, tmp_path / "on", "on")
    assert off == on, "the A9 switch changed pre-wall bytes on the same tree"
    assert all(off[part] for part in SAME_TREE_PARTS)
    released = {key: value for key, value in off.items() if key not in SAME_TREE_PARTS}
    assert set(released) == set(golden) - set(SAME_TREE_PARTS)
    assert released == {key: golden[key] for key in released}
    early = _isolated_trace(ROOT, tmp_path / "early", "on", early=True)
    assert early["read_floor"] != golden["read_floor"]
    assert early["locator_reply"] != golden["locator_reply"]


if __name__ == "__main__":
    destination = Path(sys.argv[1])
    result = _trace(destination, sys.argv[2], early=bool(int(sys.argv[3])))
    (destination / "trace.json").write_text(json.dumps(result, sort_keys=True))
