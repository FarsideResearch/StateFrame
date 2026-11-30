"""GetSure's caller examples carry exact workspace expressions on the native wire."""

import json
from pathlib import Path

import pytest

_CALL = b"""normalise_total(
        total,
        rebate=rebate,
        rounding="nearest-cent",
    )"""
_FILES = {
    "pricing/__init__.py": b"",
    "pricing/rules.py": (
        b"def normalise_total(total, *, rebate, rounding):\n"
        b'    raise ValueError("rebate has not been applied")\n'
    ),
    "pricing/dispatch.py": (
        b"from .rules import normalise_total\n\n"
        b"def checkout(total, rebate):\n"
        b"    return " + _CALL + b"\n"
    ),
    "tests/test_checkout.py": (
        b"from pricing.dispatch import checkout\n\n"
        b"def test_checkout():\n"
        b"    assert checkout(100, 10) == 90\n"
    ),
}


@pytest.mark.host_sandbox
@pytest.mark.parametrize("mode", ["on", "off"])
def test_cold_cli_red_check_delivers_complete_get_sure_caller(tmp_path, mode):
    from enginecheck import Scenario, run

    profile = json.loads(
        (Path(__file__).resolve().parents[1] / "src/stateframe/profiles/r2hc3.json").read_bytes(),
    )
    profile["switches"]["STATEFRAME_GET_SURE"] = mode
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile))
    trace = run(Scenario(
        files=_FILES,
        task="Fix normalise_total in pricing/rules.py so checkout applies the rebate.",
        steps=[
            {"tool": "run_tests", "arguments": {"target": "tests/test_checkout.py"}},
            {"tool": "str_replace", "arguments": {
                "path": "pricing/rules.py",
                "old_str": '    raise ValueError("rebate has not been applied")',
                "new_str": "    return total - rebate",
            }},
            {"tool": "run_tests", "arguments": {"target": "tests/test_checkout.py"}},
            {"tool": "done", "arguments": {"summary": "Checkout applies the rebate."}},
        ],
        switches={"KERNEL_INTERVENTIONS": "1"},
        cli_args=("--profile", str(profile_path), "--no-run-env", "--target", "pricing/rules.py"),
    ), tmp_path)
    assert trace.exit_code == 0, trace.output
    assert json.loads((trace.run_dir / "spec.json").read_bytes())["environment"]["STATEFRAME_GET_SURE"] == mode
    observations = [
        content for message in trace.request_json[1]["messages"]
        if isinstance(content := message.get("content"), str)
        and "rebate has not been applied" in content
        and "pytest exit 1" in content
    ]
    assert observations, "the next native HTTP frame must report the genuine red check"
    evidence = "\n".join(observations)
    assert ("pricing/dispatch.py:4-8" in evidence) is (mode == "on")
    assert (_CALL.decode() in evidence) is (mode == "on")


def test_anchored_examples_keep_exact_crlf_bytes_and_omit_imports(tmp_path):
    from stateframe.engine.detreason.knowledge import build_usage_index

    source = (
        b"from pricing import normalise_total\r\n"
        b"result = normalise_total(\r\n"
        b'    total=100, rebate=10, rounding="nearest-cent",\r\n'
        b")\r\n"
    )
    (tmp_path / "entry.py").write_bytes(source)
    index = build_usage_index(tmp_path, confined=True)
    assert index.anchored_call_examples(index.query("normalise_total")) == (
        (
            'entry.py:2-4 (byte column 10)\nnormalise_total(\r\n'
            '    total=100, rebate=10, rounding="nearest-cent",\r\n)'
        ),
    )
    assert not index.anchored_call_examples(index.query("Rules.normalise_total"))


@pytest.mark.parametrize("invalid", ["ambiguous", "oversized", "stale", "symlink"])
def test_anchored_examples_withhold_unverified_or_partial_source(tmp_path, invalid):
    from stateframe.engine.detreason.knowledge import build_usage_index

    root = tmp_path / "workspace"
    root.mkdir()
    path = root / "entry.py"
    outside = tmp_path / "outside.py"
    if invalid == "symlink":
        outside.write_text("normalise_total(7)\n")
        path.symlink_to(outside)
    elif invalid == "ambiguous":
        path.write_text("normalise_total(7); normalise_total(8)\n")
    elif invalid == "oversized":
        path.write_text("normalise_total(" + repr("x" * 1_000) + ")\n")
    else:
        path.write_text("normalise_total(7)\n")
    index = build_usage_index(root, confined=True)
    rows = index.query("normalise_total")
    if invalid == "stale":
        path.write_text("normalise_total(8)\n")
    assert not index.anchored_call_examples(rows)
    assert bool(rows) is (invalid != "symlink")


def test_get_sure_only_reads_a_new_complete_behavior_failure():
    from types import SimpleNamespace

    from stateframe.engine.kernel_check_truth_adapter import (
        begin_check_execution,
        receipt_ids,
        record_native_observation,
        single_native_red_stdout,
    )

    runtime = SimpleNamespace()

    def record(selector, output, *, truncated=False):
        return record_native_observation(
            runtime, execution_id=begin_check_execution(runtime, selector=selector),
            selector=selector, status="FAIL", exit_code=1,
            reached_observation=True, stdout=output, output_truncated=truncated,
        )

    record("tests/test_previous.py", "previous red")
    before = receipt_ids(runtime)
    assert single_native_red_stdout(runtime, before) is None

    record("tests/test_new.py", "real new red")
    assert single_native_red_stdout(runtime, before) == "real new red"

    before_partial = receipt_ids(runtime)
    record("tests/test_partial.py", "partial red", truncated=True)
    assert single_native_red_stdout(runtime, before_partial) is None
    assert single_native_red_stdout(runtime, before) is None
