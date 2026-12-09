"""Read-only early public witness evidence on the normal native decision path."""

import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from enginecheck import Scenario, run

from stateframe.engine import kernel_blind_witness as witness_engine
from stateframe.engine import kernel_early_witness as early


def _sha(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("spelling", ["absolute", "sub/../counter.py", "./counter.py", "counter.py/"])
def test_early_witness_rejects_noncanonical_binding_keys_before_copy(tmp_path, spelling):
    root = tmp_path / "repo"
    root.mkdir()
    product = root / "counter.py"
    product.write_text("COUNT = 2\n")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    key = str(product) if spelling == "absolute" else spelling
    files = {key: _sha(product.read_bytes())}

    assert early._workspace_files({"product_files": files, "harness_files": {}}) == {}
    with pytest.raises(ValueError, match="unbound witness input path"):
        early._bind_files(root, files, scratch)

    assert product.read_text() == "COUNT = 2\n"
    assert not list(scratch.iterdir())


@pytest.mark.parametrize("redirection", ["leaf_link", "parent_link", "fifo", "hard_link", "oversized"])
def test_witness_junit_reader_refuses_redirected_and_unbounded_files(tmp_path, redirection):
    root = tmp_path / "scratch"
    root.mkdir()
    sentry = tmp_path / "other"
    sentry.mkdir()
    external = sentry / "output.xml"
    content = '<testsuite><testcase name="must_not_be_read"/></testsuite>'
    external.write_text(content)
    relative = "output.xml"
    target = root / relative
    if redirection == "leaf_link":
        target.symlink_to(external)
    elif redirection == "parent_link":
        (root / "reports").symlink_to(sentry, target_is_directory=True)
        relative = "reports/output.xml"
    elif redirection == "fifo":
        os.mkfifo(target)
    elif redirection == "hard_link":
        os.link(external, target)
    else:
        with target.open("wb") as report:
            report.truncate(witness_engine.MAX_WITNESS_JUNIT_BYTES + 1)

    cases, reason = witness_engine._witness_junit_cases(root, relative)

    assert cases == []
    assert reason == ("junit_report_over_budget" if redirection == "oversized" else "unsafe_junit_report")
    assert external.read_text() == content


@pytest.mark.parametrize("kind", ["product_failure", "fixture_error", "collection", "witness_only", "timeout"])
def test_early_failure_requires_a_product_call_frame(tmp_path, kind):
    witness = tmp_path / "tests/_witness/test_W_O1.py"
    witness.parent.mkdir(parents=True)
    witness.write_text("def test_O1():\n    pass\n")
    product = tmp_path / "counter.py"
    product.write_text("def label():\n    raise ValueError('label is missing')\n")
    junit = tmp_path / "junit.xml"
    failure = (
        f'<testcase name="test_O1"><failure message="ValueError: label is missing">'
        f'{product}:2: ValueError</failure></testcase>'
    )
    case = {
        "product_failure": failure,
        "fixture_error": failure + '<testcase name="test_fixture"><error message="FixtureLookupError: missing"/></testcase>',
        "collection": '<testcase name="test_O1"><error message="collection failure"/></testcase>',
        "witness_only": failure.replace(str(product), str(witness)),
        "timeout": failure,
    }[kind]
    junit.write_text(f"<testsuite>{case}</testsuite>")
    execution = SimpleNamespace(
        timed_out=kind == "timeout",
        completed=SimpleNamespace(returncode=2 if kind == "collection" else 1, stdout="", stderr=""),
    )

    result = early._failure_report(tmp_path, witness, junit, execution, {product})

    assert result == (("test_O1", "ValueError: label is missing") if kind == "product_failure" else None)


def test_early_witness_cases_use_independent_bounded_sandbox_copies(tmp_path, monkeypatch):
    bound = tmp_path / "inputs"
    bound.mkdir()
    (bound / "counter.py").write_text("COUNT = 2\n")
    experienced = []

    def run_sandboxed(_argv, root, *, environment, timeout):
        product = root / "counter.py"
        assert product.read_text() == "COUNT = 2\n"
        assert 0 < timeout <= early._CASE_SECONDS
        assert environment["PYTHONPATH"] == str(root)
        experienced.append(root)
        product.write_text("COUNT = 19\n")
        return SimpleNamespace(timed_out=True)

    monkeypatch.setattr(early, "_run_witness_sandboxed", run_sandboxed)
    result = early._execute(
        bound, [("O1", "test_one.py"), ("O2", "test_two.py")], "python3",
        {"counter.py": "unused"}, time.monotonic() + 10,
    )

    assert result is None
    assert len(set(experienced)) == 2
    assert (bound / "counter.py").read_text() == "COUNT = 2\n"


@pytest.mark.parametrize("kind", [
    "fresh", "stale_product", "wrong_witness", "no_edit", "no_green", "ungrounded",
])
def test_early_witness_requires_fresh_owned_inputs_and_attempts_once(tmp_path, monkeypatch, kind):
    product = tmp_path / "counter.py"
    product.write_text("COUNT = 2\n")
    witness = tmp_path / "tests/_witness/test_W_O1.py"
    witness.parent.mkdir(parents=True)
    witness.write_text("def test_O1():\n    assert label() == 'ready'\n")
    relative = witness.relative_to(tmp_path).as_posix()
    digest = _sha(witness.read_bytes())
    binding = {"product_files": {"counter.py": _sha(product.read_bytes())},
               "harness_files": {relative: digest}}
    task = "Return the documented label as ready."
    state = {
        early.WITNESS_STATE_KEY: {"O1": {
            "status": "authored", "path": relative,
            "sha256": ("a" * 64 if kind == "wrong_witness" else digest[7:]),
        }},
        "spec_obligations": {"obligations": [{
            "id": "O1", "source": {"quote": "A different requirement." if kind == "ungrounded" else task},
        }]},
    }
    events = []
    runtime = SimpleNamespace(
        binding=lambda: binding, _last_product_edit_request_id=None if kind == "no_edit" else "edit",
        journal=SimpleNamespace(emit=lambda *a, **kw: events.append((a, kw))),
    )
    monkeypatch.setattr(early, "current_wire_revision", lambda _: "sha256:" + "c" * 64)
    monkeypatch.setattr(early, "_current_public_check",
                        lambda *_: (kind != "no_green", "native-receipt", "GREEN", "GREEN"))
    monkeypatch.setattr(early, "_witness_test_python", lambda: "python3")
    runs = []

    def observed(scratch, *_args):
        runs.append(scratch)
        assert (scratch / "counter.py").read_bytes() == b"COUNT = 2\n"
        assert (scratch / relative).read_bytes() == witness.read_bytes()
        if kind == "stale_product":
            product.write_text("COUNT = 3\n")
        return "O1", relative, "test_O1", "ValueError: label is missing"

    monkeypatch.setattr(early, "_execute", observed)

    note = early.early_witness_note(tmp_path, runtime, state, task)

    if kind == "fresh":
        assert note and relative + "::test_O1" in note.content and task in note.content
        assert note.witness_digest == digest
        assert note.evidence_id == f"early-witness:{relative}::O1"
        assert len(events) == 1
        assert not early.early_witness_note(tmp_path, runtime, state, task)
    else:
        assert note is None
        assert not events
    assert len(runs) == int(kind in {"fresh", "stale_product"})
    assert state[early.WITNESS_STATE_KEY]["O1"]["status"] == "authored"


_REQUIREMENTS = ("Return the stable public count as 2.", "Preserve the separate count status as ready.")
_CHECK = "tests/test_counter.py"
_WITNESSES = (
    "from counter import COUNT, read_label\n\n"
    "def test_O1_count():\n    assert COUNT == 2\n\n"
    "def test_O2_status():\n    assert read_label('status') == 'ready'\n"
)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("mode", ["eligible", "no_edit", "disabled"])
def test_native_next_decision_carries_only_eligible_witness_evidence(tmp_path, mode):
    profile = json.loads(
        (Path(__file__).resolve().parents[1] / "src/stateframe/profiles/r2hc3.json").read_bytes(),
    )
    profile["switches"].update({
        # Early observation belongs to the coupled authoring rail, which runs up front.
        "STATEFRAME_SPEC_WITNESSES": "on",
        "STATEFRAME_WITNESS_DECOUPLED": "off",
        # Atom routing bypasses the legacy GET_SURE early observation path.
        "STATEFRAME_DECOMP_ATOMS": "off",
        "STATEFRAME_GET_SURE": "off" if mode == "disabled" else "on",
    })
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile))
    starting_count = 2 if mode == "no_edit" else 1
    start = (
        f"COUNT = {starting_count}\n\n"
        "def read_label(key):\n"
        "    return getattr(object(), key)\n"
    ).encode()
    steps = [
        {"tool": "spec_obligations_answer", "arguments": {"obligations": [
            {"id": f"O{index}", "clause": "intro", "obligation": quote,
             "check": "Run the named public check.", "files": ["counter.py"],
             "source": {"clause": "intro", "quote": quote}}
            for index, quote in enumerate(_REQUIREMENTS, 1)
        ]}},
        {"tool": "decide2_answer", "arguments": {"source": _WITNESSES}},
        {"tool": "read", "arguments": {"path": "counter.py"}},
    ]
    if mode != "no_edit":
        steps.append({"tool": "str_replace", "arguments": {
            "path": "counter.py", "old_str": "COUNT = 1", "new_str": "COUNT = 2",
        }})
    steps.extend([
        {"tool": "run_tests", "arguments": {"target": _CHECK}},
        {"tool": "read", "arguments": {"path": "counter.py"}},
        {"tool": "read", "arguments": {"path": "counter.py"}},
    ])
    trace = run(Scenario(
        files={"counter.py": start, _CHECK: b"from counter import COUNT\n\ndef test_count():\n    assert COUNT == 2\n"},
        task=" ".join(_REQUIREMENTS), steps=steps, max_turns=len(steps),
        cli_args=("--profile", str(profile_path), "--apply-changes", "--no-run-environment"),
    ), tmp_path)
    observed = [event for event in trace.events if event.get("kind") == "early_blind_witness_observed"]
    attestations = [event for event in trace.events if event.get("kind") == "public_observation_final_wire"]
    wires = [(idx, msg) for idx, request in enumerate(trace.request_json)
             for msg in request["messages"]
             if isinstance(msg.get("content"), str) and "[Early public witness observation]" in msg["content"]]
    assert any(e.get("kind") == "test_subprocess_completed" and e.get("exit_code") == 0
               and e.get("selectors") == [_CHECK] for e in trace.events), trace.output
    assert {e["id"] for e in trace.events if e.get("kind") == "blind_witness_authored"} == {"O1", "O2"}
    if mode == "eligible":
        assert len(observed) == len(wires) == 1, trace.output
        _, witness = wires[0]
        assert witness["role"] == "user"
        assert witness["name"] == "stateframe_early_witness"
        text = witness["content"]
        assert observed[0]["obligation_id"] == "O2"
        assert "::test_O2_status" in text and "AttributeError" in text
        assert "assert read_label('status') == 'ready'" in text
        assert _REQUIREMENTS[1] in text
        assert observed[0]["product_revision"] in text and observed[0]["witness_digest"] in text
        assert len(attestations) == 1 and attestations[0]["status"] == "delivered"
        assert attestations[0]["product_revision"] == observed[0]["product_revision"]
        assert attestations[0]["evidence_ids"] == [f"early-witness:{observed[0]['witness_path']}::O2"]
    else:
        assert not observed and not wires and not attestations
