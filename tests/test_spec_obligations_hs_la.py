"""Live regressions for multi-file spec-obligation receipt attribution."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from _stateframe_home import isolated_stateframe_home
from stateframe.engine.probes import react_repair


def _native_runtime(tmp_path: Path) -> SimpleNamespace:
    journal = SimpleNamespace(
        path=tmp_path / "measurement" / "events.jsonl",
        emit=lambda *_args, **_kwargs: None,
    )
    return SimpleNamespace(
        owner=SimpleNamespace(current_step=1),
        journal=journal,
        current_request_id=None,
        current_tool_call_id=None,
        continuation=None,
        binding=lambda **_kwargs: {
            "product_revision": "sha256:" + "a" * 64,
            "test_harness_revision": "sha256:" + "b" * 64,
        },
        test_observation=lambda *_args, **_kwargs: None,
        completed_receipt=lambda *_args, **_kwargs: None,
        amend_receipt=lambda *_args, **_kwargs: None,
        host_check_receipts=[],
        _check_output_receipts={},
    )


def _run_native_selectors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    selectors: tuple[str, ...],
    *,
    fn: str = "selected",
    runtime: SimpleNamespace | None = None,
) -> tuple[SimpleNamespace, str, tuple[int, ...]]:
    """Run real pytest through react_repair.run_tests and retain native receipts."""
    import kernel_execution_policy
    import kernel_pilot

    isolated_home = isolated_stateframe_home()
    monkeypatch.setenv("STATEFRAME_HOME", isolated_home)
    monkeypatch.setenv("HOME", isolated_home)
    monkeypatch.setenv("STATEFRAME_EFFECT_BOUNDARY", "off")

    def run_local_pytest(command, root, **kwargs):
        try:
            completed = subprocess.run(
                command,
                cwd=root,
                env=kwargs.get("env"),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except subprocess.TimeoutExpired:
            pytest.fail(
                f"native pytest invocation for {command[-1]!r} did not reach completion "
                "within 30 seconds"
            )
        return SimpleNamespace(
            completed=completed,
            output_truncated=False,
            timed_out=False,
            execution_trace={},
            memory_limit_killed=False,
        )

    monkeypatch.setattr(kernel_execution_policy, "run_sandboxed", run_local_pytest)
    monkeypatch.setattr(kernel_execution_policy, "policy_read_grants", lambda _result: ())
    monkeypatch.setattr(
        kernel_execution_policy, "policy_memory_limit_mechanism", lambda _result: None)
    monkeypatch.setattr(kernel_pilot, "charge", lambda *_args, **_kwargs: None)

    runtime = runtime or _native_runtime(tmp_path)
    token = kernel_pilot.ACTIVE_RUNTIME.set(runtime)
    try:
        observation, codes = react_repair.run_tests_for_selectors(
            tmp_path,
            fn,
            selectors,
            row={"_skip_db": True, "python": sys.executable},
        )
    finally:
        kernel_pilot.ACTIVE_RUNTIME.reset(token)
    return runtime, observation, codes


@pytest.mark.parametrize(
    ("selector", "modified", "user_source", "code", "outcome", "phase"),
    [
        ("tests/", False, "pass", 0, "PASS", "NONE"),
        (".", False, "fail", 1, "BEHAVIOR_FAIL", "OBSERVATION"),
        ("tests/", False, "import_error", 1, "BEHAVIOR_FAIL", "OBSERVATION"),
        ("tests/", True, "pass", 1, "BEHAVIOR_FAIL", "OBSERVATION"),
        ("tests/_witness/", False, "pass", 1, "INVALID_CHECK", "COLLECTION"),
        ("tests/_witness/", False, "nested_import", 1, "BEHAVIOR_FAIL", "OBSERVATION"),
        ("tests/_witness/test_W_O1.py", False, "pass", 2, "INVALID_CHECK", "COLLECTION"),
        ("tests/_witness/test_W_O1.py::test_host", False, "pass", 4, "INVALID_CHECK", "COLLECTION"),
        ("tests/_witness/test_W_O2.py::test_user", False, "pass", 0, "PASS", "NONE"),
    ],
)
def test_ordinary_pytest_separates_exact_owned_witnesses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selector: str, modified: bool,
    user_source: str, code: int, outcome: str, phase: str,
) -> None:
    from hashlib import sha256

    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    monkeypatch.setenv("STATEFRAME_TOKENLAB_TRUTHFUL_EXIT2", "on")
    product_source = "PRESENT = 1\n"
    if user_source == "nested_import":
        (tmp_path / "dependency.py").write_text("EXISTING = 1\n", encoding="utf-8")
        product_source = "from dependency import MISSING\n"
    (tmp_path / "product_module.py").write_text(product_source, encoding="utf-8")
    witness_dir = tmp_path / "tests" / "_witness"
    witness_dir.mkdir(parents=True)
    host_witness = witness_dir / "test_W_O1.py"
    authored = b"from product_module import ABSENT\n\ndef test_host():\n    assert ABSENT\n"
    host_witness.write_bytes(authored + (b"\n# changed after authoring\n" if modified else b""))
    # The name and location alone confer no ownership.
    user_test = witness_dir / "test_W_O2.py"
    user_test.write_text({
        "pass": "def test_user():\n    assert True\n",
        "fail": "def test_user():\n    assert False, 'genuine user failure'\n",
        "import_error": "from product_module import MISSING\n",
        "nested_import": "def test_user():\n    assert True\n",
    }[user_source], encoding="utf-8")
    (tmp_path / "tests" / "test_public.py").write_text(
        "def test_public():\n    assert True\n", encoding="utf-8",
    )

    runtime = _native_runtime(tmp_path)
    runtime._blind_witness_state = {
        "blind_witnesses": {"O1": {
            "path": host_witness.relative_to(tmp_path).as_posix(),
            "sha256": sha256(authored).hexdigest(),
            "status": "authored",
        }},
    }
    runtime, observation, codes = _run_native_selectors(
        tmp_path, monkeypatch, (selector,), runtime=runtime,
    )

    assert codes == (code,), observation
    receipt, = runtime.host_check_receipts
    assert receipt["selector"] == selector
    assert receipt["outcome"] == outcome, observation
    assert receipt["failure_phase"] == phase
    assert receipt["reached_observation"] == (outcome != "INVALID_CHECK")
    assert react_repair._host_witness_collection_only(runtime, frozenset()) == (
        outcome == "INVALID_CHECK"
    )
    if outcome == "INVALID_CHECK":
        assert "HOST WITNESS COLLECTION ERROR" in observation
        assert "test_W_O1.py" in observation
    elif user_source == "fail":
        assert "genuine user failure" in observation
    elif user_source in {"import_error", "nested_import"}:
        assert "MISSING" in observation
    elif code == 0:
        actual = runtime._check_output_receipts[receipt["receipt_id"]]["stdout"]
        assert "passed" in actual
        if selector == "tests/":
            assert "2 passed" in actual
            assert "Host-authored witnesses are checked separately." in observation
    else:
        assert "ABSENT" in observation


def test_witness_collection_routing_requires_current_host_receipts_only() -> None:
    witness_failure = {
        "receipt_id": "owned-witness-import",
        "producer": "kernel_blind_witness",
        "outcome": "INVALID_CHECK",
        "failure_phase": "COLLECTION",
        "reached_observation": False,
    }
    green = {"receipt_id": "current-pass", "outcome": "PASS"}
    product_failure = {"receipt_id": "current-fail", "outcome": "BEHAVIOR_FAIL"}
    runtime = SimpleNamespace(host_check_receipts=[witness_failure, green])

    assert react_repair._host_witness_collection_only(runtime, frozenset())
    assert not react_repair._host_witness_collection_only(
        runtime, frozenset({witness_failure["receipt_id"]}),
    )
    runtime.host_check_receipts.append(product_failure)
    assert not react_repair._host_witness_collection_only(runtime, frozenset())
    runtime.host_check_receipts = [
        dict(witness_failure, producer="kernel_check_truth_adapter"), green,
    ]
    assert not react_repair._host_witness_collection_only(runtime, frozenset())
