"""Live regressions for multi-file spec-obligation receipt attribution."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import kernel_obligations as obligations
import pytest

from _stateframe_home import isolated_stateframe_home
from stateframe.engine.probes import react_repair


def _spec(identifier: str, check: str) -> dict[str, object]:
    return {
        "id": identifier,
        "clause": "1",
        "obligation": f"Preserve behavior for {identifier}.",
        "check": check,
        "depends_on": [],
        "files": [],
        "kind": "behavior",
    }


def _graph(*rows: dict[str, object]) -> obligations.ObligationGraph:
    return obligations.compile_obligation_graph(
        {"task_id": "hs-la-native-attribution"},
        spec=rows,
        include_units=False,
        include_contract=False,
    )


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
    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "on")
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


def _kernel_bolt_receipt(runtime: SimpleNamespace, *, result: str, observation: str,
                         scope: tuple[str, ...], paths: tuple[str, ...] = (),
                         selectors: tuple[str, ...] = (),
                         root: Path | None = None) -> dict[str, object]:
    from kernel_bolt import KernelBolt

    bolt = KernelBolt.__new__(KernelBolt)
    bolt._receipts = []
    bolt.measurement = runtime
    bolt.audit_journal = None
    bolt.current_step = 1
    bolt.workspace_revision = 1
    bolt.run_id = "hs-la-native-attribution"
    bolt.current_request_id = None
    bolt.receipt("test", "bare-run", "bare", result, test_output=observation)
    receipt = bolt._receipts[-1]
    receipt["selector_scope"] = list(scope)
    if paths:
        react_repair._annotate_receipt(
            bolt,
            paths=paths,
            scope=scope,
            before={},
            after={},
            selectors=selectors,
            failure_tail=observation,
            root=root,
        )
    return receipt


def test_multifile_native_run_expands_bare_k_expression_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = "tests/test_feature.py"
    second = "tests/test_auxiliary.py"
    (tmp_path / "tests").mkdir()
    (tmp_path / "feature.py").write_text(
        "def selected():\n    return 3\n\n"
        "def uncached():\n    return 4\n\n"
        "def unrelated():\n    return 5\n",
        encoding="utf-8",
    )
    (tmp_path / first).write_text(
        "from feature import selected, uncached, unrelated\n\n"
        "def test_O3_selected():\n    assert selected() == 3\n\n"
        "def test_O3_selected_without_cache():\n"
        '    """O4 behavior remains correct without cache."""\n'
        "    assert uncached() == 4\n\n"
        "def test_O5_unrelated():\n    assert unrelated() == 5\n",
        encoding="utf-8",
    )
    (tmp_path / second).write_text(
        "from feature import selected\n\n"
        "def test_auxiliary():\n    assert selected() == 3\n", encoding="utf-8")

    explicit = f"test_O3_selected {second}"
    from kernel_public_evidence import requested_check_targets

    selectors = tuple(requested_check_targets(tmp_path, explicit))
    runtime, observation, codes = _run_native_selectors(
        tmp_path, monkeypatch, selectors)
    assert codes == (0, 0), observation
    assert len(runtime._check_output_receipts) == 2
    assert [row["status"] for row in runtime.host_check_receipts] == ["PASS", "PASS"]

    scope = react_repair._spec_execution_scope(
        tmp_path, "selected", explicit, selectors, multifile=True)
    receipt = _kernel_bolt_receipt(
        runtime, result="GREEN", observation=observation, scope=scope,
        paths=(first, second), selectors=selectors, root=tmp_path)
    updated = obligations.discharge_spec(
        _graph(
            _spec("O3", "test_O3_selected verifies selected behavior."),
            _spec("O4", "The uncached behavior remains correct."),
            _spec("O5", "test_O5_unrelated verifies unrelated behavior."),
        ),
        test_files={
            first: (tmp_path / first).read_text(encoding="utf-8"),
            second: (tmp_path / second).read_text(encoding="utf-8"),
        },
        receipts=[receipt],
        check_outputs=runtime._check_output_receipts,
    )

    assert obligations.open_spec(updated) == (
        updated.get("O5"),
    ), f"scope={scope!r}; O3={updated.get('O3').state}; O4={updated.get('O4').state}"
    assert updated.get("O3").state is obligations.ObligationState.SATISFIED
    assert updated.get("O4").state is obligations.ObligationState.SATISFIED
    assert updated.get("O5").state is obligations.ObligationState.UNKNOWN
    assert set(scope) == {
        f"{first}::test_O3_selected",
        f"{first}::test_O3_selected_without_cache",
        second,
    }


def test_native_long_failure_and_passing_file_have_per_node_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = "tests/test_failure.py"
    second = "tests/test_sibling.py"
    (tmp_path / "tests").mkdir()
    (tmp_path / "feature.py").write_text(
        "def value():\n    return 4\n\n"
        "def sibling_value():\n    return 5\n",
        encoding="utf-8",
    )
    long_id = "parameter-" + "x" * (obligations.MAX_FAILURE_TAIL_CHARS + 80)
    (tmp_path / first).write_text(
        "import pytest\nfrom feature import value\n\n"
        f"@pytest.mark.parametrize('item', [pytest.param(1, id={long_id!r})])\n"
        "def test_O3_long_failure(item):\n    assert value() == 3\n",
        encoding="utf-8",
    )
    (tmp_path / second).write_text(
        "from feature import sibling_value\n\n"
        "def test_O4_sibling():\n    assert sibling_value() == 5\n",
        encoding="utf-8",
    )

    selectors = (first, second)
    runtime, observation, codes = _run_native_selectors(
        tmp_path, monkeypatch, selectors, fn="value")
    assert codes == (1, 0), observation
    assert [row["outcome"] for row in runtime.host_check_receipts] == [
        "BEHAVIOR_FAIL", "PASS",
    ]
    assert long_id in runtime._check_output_receipts[
        runtime.host_check_receipts[0]["receipt_id"]
    ]["stdout"]

    scope = react_repair._spec_execution_scope(
        tmp_path, "value", "", selectors, multifile=True)
    receipt = _kernel_bolt_receipt(
        runtime, result="RED", observation=observation, scope=scope,
        paths=selectors, selectors=selectors, root=tmp_path)
    assert receipt["per_test_results"] == {
        f"{first}::test_O3_long_failure": "FAIL",
        f"{second}::test_O4_sibling": "PASS",
    }
    updated = obligations.discharge_spec(
        _graph(
            _spec("O3", "test_O3_long_failure checks the failing value."),
            _spec("O4", "test_O4_sibling checks the passing sibling value."),
        ),
        test_files={
            first: (tmp_path / first).read_text(encoding="utf-8"),
            second: (tmp_path / second).read_text(encoding="utf-8"),
        },
        receipts=[receipt],
        check_outputs=runtime._check_output_receipts,
    )

    assert updated.get("O3").state is obligations.ObligationState.MISSING
    assert updated.get("O4").state is obligations.ObligationState.SATISFIED


def test_passing_bare_k_selector_does_not_overwrite_named_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = "tests/test_feature.py"
    second = "tests/test_auxiliary.py"
    (tmp_path / "tests").mkdir()
    (tmp_path / "feature.py").write_text(
        "def value():\n    return 4\n", encoding="utf-8")
    (tmp_path / first).write_text(
        "from feature import value\n\n"
        "def test_O3_named_failure():\n    assert value() == 3\n\n"
        "def test_O4_bare_pass():\n    assert value() == 4\n",
        encoding="utf-8",
    )
    (tmp_path / second).write_text(
        "from feature import value\n\n"
        "def test_O5_auxiliary():\n    assert value() == 4\n",
        encoding="utf-8",
    )

    selectors = (f"{first}::test_O3_named_failure", "test_O4_bare_pass", second)
    runtime, observation, codes = _run_native_selectors(
        tmp_path, monkeypatch, selectors, fn="value")
    assert codes == (1, 0, 0), observation
    bare_receipt = runtime.host_check_receipts[1]
    assert bare_receipt["selector_scope"] == ["test_O4_bare_pass"]
    assert "1 deselected" in runtime._check_output_receipts[
        bare_receipt["receipt_id"]
    ]["stdout"]

    scope = react_repair._spec_execution_scope(
        tmp_path, "value", "", selectors, multifile=True)
    receipt = _kernel_bolt_receipt(
        runtime, result="RED", observation=observation, scope=scope,
        paths=selectors, selectors=selectors, root=tmp_path)
    updated = obligations.discharge_spec(
        _graph(
            _spec("O3", "test_O3_named_failure verifies the failure."),
            _spec("O4", "test_O4_bare_pass verifies the passing check."),
            _spec("O5", "test_O5_auxiliary verifies the other file."),
        ),
        test_files={
            first: (tmp_path / first).read_text(encoding="utf-8"),
            second: (tmp_path / second).read_text(encoding="utf-8"),
        },
        receipts=[receipt],
        check_outputs=runtime._check_output_receipts,
    )

    assert receipt["per_test_results"] == {
        f"{first}::test_O3_named_failure": "FAIL",
        f"{first}::test_O4_bare_pass": "PASS",
        f"{second}::test_O5_auxiliary": "PASS",
    }
    assert updated.get("O3").state is obligations.ObligationState.MISSING
    assert updated.get("O4").state is obligations.ObligationState.SATISFIED
    assert updated.get("O5").state is obligations.ObligationState.SATISFIED


@pytest.mark.parametrize("counts", [{}, {"passed": 1, "skipped": 1}])
def test_auto_verification_green_sibling_cannot_certify_skipped_child(counts):
    mixed = "tests/test_feature.py"
    other = "tests/test_other.py"
    files = {
        mixed: ("from feature import value\n"
                "def test_O1(): assert value(1) == 1\n"
                "def test_O2(): assert value(2) == 2\n"),
        other: "from feature import value\ndef test_O3(): assert value(3) == 3\n",
    }
    record = {
        "kind": "test", "intent": "auto public verification", "result_class": "GREEN",
        "selectors": [mixed, other], "check_receipt_ids": ["mixed", "other"],
    }
    outputs = {
        "mixed": {"status": "PASS", "selector": mixed, "selector_scope": [mixed, other],
                  "counts": counts, "runner_tail": "1 passed, 1 skipped in 0.2s"},
        "other": {"status": "PASS", "selector": other, "selector_scope": [mixed, other],
                  "counts": {"passed": 1, "failed": 0}},
    }
    graph = obligations.discharge_spec(
        _graph(_spec("O1", mixed), _spec("O2", mixed), _spec("O3", other)),
        test_files=files, receipts=[record], check_outputs=outputs)
    assert graph.get("O2").state is obligations.ObligationState.UNKNOWN
    assert graph.get("O3").state is obligations.ObligationState.SATISFIED


@pytest.mark.parametrize("nonpassing", ["skipped", "xfailed", "xpassed"])
def test_green_mixed_result_credits_only_identified_public_pass(tmp_path, nonpassing):
    path = "tests/test_feature.py"
    (tmp_path / "tests").mkdir()
    (tmp_path / path).write_text(
        "def test_first(): pass\ndef test_variants(): pass\ndef test_last(): pass\n"
    )
    first, variants, last = (f"{path}::test_{name}" for name in ("first", "variants", "last"))
    runtime = _native_runtime(tmp_path)
    runtime._spec_test_run_output_handles = ["check"]
    runtime._check_output_receipts["check"] = {
        "selector": path, "status": "PASS",
        "assertion_context": (
            f"{first} PASSED [25%]\n{variants}[a] PASSED [50%]\n"
            f"{variants}[b] {nonpassing.upper()} [75%]\n{last} {nonpassing.upper()} [100%]\n"
        ),
        "runner_tail": f"2 passed, 2 {nonpassing} in 0.02s",
    }
    results = react_repair._spec_test_results_from_native_outputs(runtime, tmp_path, [path])
    assert results == {first: "PASS"}


def test_directory_and_file_selectors_both_keep_native_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = "tests/test_feature.py"
    second = "tests/test_auxiliary.py"
    (tmp_path / "tests").mkdir()
    (tmp_path / "feature.py").write_text(
        "def value():\n    return 4\n", encoding="utf-8")
    (tmp_path / first).write_text(
        "from feature import value\n\n"
        "def test_O3_directory():\n    assert value() == 4\n\n"
        "def test_O4_directory():\n    assert value() == 4\n",
        encoding="utf-8",
    )
    (tmp_path / second).write_text(
        "from feature import value\n\n"
        "def test_O5_auxiliary():\n    assert value() == 4\n",
        encoding="utf-8",
    )

    selectors = ("tests/", second)
    runtime, observation, codes = _run_native_selectors(
        tmp_path, monkeypatch, selectors, fn="value")
    assert codes == (0, 0), observation

    scope = react_repair._spec_execution_scope(
        tmp_path, "value", "", selectors, multifile=True)
    receipt = _kernel_bolt_receipt(
        runtime, result="GREEN", observation=observation, scope=scope,
        paths=selectors, selectors=selectors, root=tmp_path)
    updated = obligations.discharge_spec(
        _graph(
            _spec("O3", "test_O3_directory covers directory selection."),
            _spec("O4", "test_O4_directory covers directory selection."),
            _spec("O5", "test_O5_auxiliary covers the selected file."),
        ),
        test_files={
            first: (tmp_path / first).read_text(encoding="utf-8"),
            second: (tmp_path / second).read_text(encoding="utf-8"),
        },
        receipts=[receipt],
        check_outputs=runtime._check_output_receipts,
    )

    assert updated.get("O3").state is obligations.ObligationState.SATISFIED
    assert updated.get("O4").state is obligations.ObligationState.SATISFIED
    assert updated.get("O5").state is obligations.ObligationState.SATISFIED


def test_native_progress_marks_first_file_passes_before_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = "tests/test_failure.py"
    second = "tests/test_sibling.py"
    (tmp_path / "tests").mkdir()
    (tmp_path / "feature.py").write_text(
        "def value():\n    return 4\n", encoding="utf-8")
    (tmp_path / first).write_text(
        "from feature import value\n\n"
        "def test_O3_first_pass():\n    assert value() == 4\n\n"
        "def test_O4_second_pass():\n    assert value() == 4\n\n"
        "def test_O5_later_failure():\n    assert value() == 3\n",
        encoding="utf-8",
    )
    (tmp_path / second).write_text(
        "from feature import value\n\n"
        "def test_O6_sibling():\n    assert value() == 4\n",
        encoding="utf-8",
    )

    selectors = (first, second)
    runtime, observation, codes = _run_native_selectors(
        tmp_path, monkeypatch, selectors, fn="value")
    assert codes == (1, 0), observation
    assert [row["outcome"] for row in runtime.host_check_receipts] == [
        "BEHAVIOR_FAIL", "PASS",
    ]
    first_output = runtime._check_output_receipts[
        runtime.host_check_receipts[0]["receipt_id"]
    ]["stdout"]
    assert "test_O3_first_pass PASSED" in first_output
    assert "test_O4_second_pass PASSED" in first_output
    assert "test_O5_later_failure FAILED" in first_output

    scope = react_repair._spec_execution_scope(
        tmp_path, "value", "", selectors, multifile=True)
    receipt = _kernel_bolt_receipt(
        runtime, result="RED", observation=observation, scope=scope,
        paths=selectors, selectors=selectors, root=tmp_path)
    updated = obligations.discharge_spec(
        _graph(
            _spec("O3", "test_O3_first_pass covers the first execution."),
            _spec("O4", "test_O4_second_pass covers the second execution."),
            _spec("O5", "test_O5_later_failure covers the failure."),
            _spec("O6", "test_O6_sibling covers the second file."),
        ),
        test_files={
            first: (tmp_path / first).read_text(encoding="utf-8"),
            second: (tmp_path / second).read_text(encoding="utf-8"),
        },
        receipts=[receipt],
        check_outputs=runtime._check_output_receipts,
    )

    assert receipt["per_test_results"] == {
        f"{first}::test_O3_first_pass": "PASS",
        f"{first}::test_O4_second_pass": "PASS",
        f"{first}::test_O5_later_failure": "FAIL",
        f"{second}::test_O6_sibling": "PASS",
    }
    assert updated.get("O3").state is obligations.ObligationState.SATISFIED
    assert updated.get("O4").state is obligations.ObligationState.SATISFIED
    assert updated.get("O5").state is obligations.ObligationState.MISSING
    assert updated.get("O6").state is obligations.ObligationState.SATISFIED


@pytest.mark.parametrize(
    ("target_assertion", "expected_target"),
    [("assert value() == 4", "PASS"), ("assert value() == 3", "FAIL")],
)
def test_later_directory_failure_preserves_prior_named_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    target_assertion: str, expected_target: str,
) -> None:
    first = "tests/test_a_early_failure.py"
    second = "tests/test_z_target.py"
    (tmp_path / "tests").mkdir()
    (tmp_path / "feature.py").write_text(
        "def value():\n    return 4\n", encoding="utf-8")
    (tmp_path / first).write_text(
        "def test_O4_early_failure():\n    assert False\n", encoding="utf-8")
    (tmp_path / second).write_text(
        "from feature import value\n\n"
        f"def test_O3_named_target():\n    {target_assertion}\n",
        encoding="utf-8",
    )

    target = f"{second}::test_O3_named_target"
    selectors = (target, "tests/")
    runtime, observation, codes = _run_native_selectors(
        tmp_path, monkeypatch, selectors, fn="value")
    expected_first_code = 0 if expected_target == "PASS" else 1
    assert codes == (expected_first_code, 1), observation
    assert [row["outcome"] for row in runtime.host_check_receipts] == [
        "PASS" if expected_target == "PASS" else "BEHAVIOR_FAIL",
        "BEHAVIOR_FAIL",
    ]

    scope = react_repair._spec_execution_scope(
        tmp_path, "value", "", selectors, multifile=True)
    receipt = _kernel_bolt_receipt(
        runtime, result="RED", observation=observation, scope=scope,
        paths=(first, second), selectors=selectors, root=tmp_path)
    assert receipt["per_test_results"] == {
        f"{first}::test_O4_early_failure": "FAIL",
        target: expected_target,
    }
    updated = obligations.discharge_spec(
        _graph(
            _spec("O3", "test_O3_named_target verifies its named outcome."),
            _spec("O4", "test_O4_early_failure verifies the early failure."),
        ),
        test_files={
            first: (tmp_path / first).read_text(encoding="utf-8"),
            second: (tmp_path / second).read_text(encoding="utf-8"),
        },
        receipts=[receipt],
        check_outputs=runtime._check_output_receipts,
    )

    expected_state = (obligations.ObligationState.SATISFIED
                      if expected_target == "PASS" else obligations.ObligationState.MISSING)
    assert updated.get("O3").state is expected_state
    assert updated.get("O4").state is obligations.ObligationState.MISSING


@pytest.mark.parametrize(
    ("target_assertion", "expected_target"),
    [("assert value() == 4", "PASS"), ("assert value() == 3", "FAIL")],
)
def test_separate_later_directory_run_preserves_prior_named_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_assertion: str,
    expected_target: str,
) -> None:
    first = "tests/test_a_early_failure.py"
    second = "tests/test_z_target.py"
    (tmp_path / "tests").mkdir()
    (tmp_path / "feature.py").write_text(
        "def value():\n    return 4\n", encoding="utf-8")
    (tmp_path / first).write_text(
        "def test_O4_early_failure():\n    assert False\n", encoding="utf-8")
    (tmp_path / second).write_text(
        "from feature import value\n\n"
        f"def test_O3_named_target():\n    {target_assertion}\n",
        encoding="utf-8",
    )

    target = f"{second}::test_O3_named_target"
    runtime, named_observation, named_codes = _run_native_selectors(
        tmp_path, monkeypatch, (target,), fn="value")
    expected_named_code = 0 if expected_target == "PASS" else 1
    assert named_codes == (expected_named_code,), named_observation
    named_scope = react_repair._spec_execution_scope(
        tmp_path, "value", "", (target,), multifile=True)
    named_receipt = _kernel_bolt_receipt(
        runtime,
        result="GREEN" if expected_target == "PASS" else "RED",
        observation=named_observation,
        scope=named_scope,
        paths=(second,),
        selectors=(target,),
        root=tmp_path,
    )
    assert named_receipt["per_test_results"] == {target: expected_target}

    test_files = {
        first: (tmp_path / first).read_text(encoding="utf-8"),
        second: (tmp_path / second).read_text(encoding="utf-8"),
    }
    graph = _graph(
        _spec("O3", "test_O3_named_target verifies its named outcome."),
        _spec("O4", "test_O4_early_failure verifies the early failure."),
    )
    named_graph = obligations.discharge_spec(
        graph,
        test_files=test_files,
        receipts=[named_receipt],
        check_outputs=runtime._check_output_receipts,
    )
    expected_state = (obligations.ObligationState.SATISFIED
                      if expected_target == "PASS" else obligations.ObligationState.MISSING)
    assert named_graph.get("O3").state is expected_state

    runtime, directory_observation, directory_codes = _run_native_selectors(
        tmp_path, monkeypatch, ("tests/",), fn="value", runtime=runtime)
    assert directory_codes == (1,), directory_observation
    directory_output = runtime._check_output_receipts[
        runtime.host_check_receipts[-1]["receipt_id"]
    ]["stdout"]
    assert "test_O4_early_failure FAILED" in directory_output
    assert "test_O3_named_target" not in directory_output

    directory_scope = react_repair._spec_execution_scope(
        tmp_path, "value", "", ("tests/",), multifile=True)
    directory_receipt = _kernel_bolt_receipt(
        runtime,
        result="RED",
        observation=directory_observation,
        scope=directory_scope,
        paths=(first, second),
        selectors=("tests/",),
        root=tmp_path,
    )
    assert directory_receipt["per_test_results"] == {
        f"{first}::test_O4_early_failure": "FAIL",
    }
    all_outputs = {
        **runtime._check_output_receipts,
    }
    updated = obligations.discharge_spec(
        graph,
        test_files=test_files,
        receipts=[named_receipt, directory_receipt],
        check_outputs=all_outputs,
    )

    assert updated.get("O3").state is expected_state
    assert updated.get("O4").state is obligations.ObligationState.MISSING


def test_native_progress_maps_parametrized_passes_before_named_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = "tests/test_parametrized.py"
    second = "tests/test_sibling.py"
    (tmp_path / "tests").mkdir()
    (tmp_path / "feature.py").write_text(
        "def value():\n    return 4\n", encoding="utf-8")
    (tmp_path / first).write_text(
        "import pytest\nfrom feature import value\n\n"
        "@pytest.mark.parametrize('item', ['first', 'second'])\n"
        "def test_O3_parametrized_pass(item):\n    assert value() == 4\n\n"
        "def test_O4_named_failure():\n    assert value() == 3\n",
        encoding="utf-8",
    )
    (tmp_path / second).write_text(
        "from feature import value\n\n"
        "def test_O5_sibling():\n    assert value() == 4\n",
        encoding="utf-8",
    )

    selectors = (first, second)
    runtime, observation, codes = _run_native_selectors(
        tmp_path, monkeypatch, selectors, fn="value")
    assert codes == (1, 0), observation
    first_output = runtime._check_output_receipts[
        runtime.host_check_receipts[0]["receipt_id"]
    ]["stdout"]
    assert "test_O3_parametrized_pass[first] PASSED" in first_output
    assert "test_O3_parametrized_pass[second] PASSED" in first_output
    assert "test_O4_named_failure FAILED" in first_output

    scope = react_repair._spec_execution_scope(
        tmp_path, "value", "", selectors, multifile=True)
    receipt = _kernel_bolt_receipt(
        runtime, result="RED", observation=observation, scope=scope,
        paths=selectors, selectors=selectors, root=tmp_path)
    assert receipt["per_test_results"] == {
        f"{first}::test_O3_parametrized_pass": "PASS",
        f"{first}::test_O4_named_failure": "FAIL",
        f"{second}::test_O5_sibling": "PASS",
    }
    updated = obligations.discharge_spec(
        _graph(
            _spec("O3", "Both parameter instances of test_O3_parametrized_pass pass."),
            _spec("O4", "test_O4_named_failure verifies the failing outcome."),
            _spec("O5", "test_O5_sibling verifies its passing outcome."),
        ),
        test_files={
            first: (tmp_path / first).read_text(encoding="utf-8"),
            second: (tmp_path / second).read_text(encoding="utf-8"),
        },
        receipts=[receipt],
        check_outputs=runtime._check_output_receipts,
    )

    assert updated.get("O3").state is obligations.ObligationState.SATISFIED
    assert updated.get("O4").state is obligations.ObligationState.MISSING
    assert updated.get("O5").state is obligations.ObligationState.SATISFIED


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
        assert "test_W_O2.py::test_user PASSED" in actual
        if selector == "tests/":
            assert "test_public.py::test_public PASSED" in actual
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
