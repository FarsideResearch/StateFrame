# A recorded run showed a passing product import and three edited product files, while
# its checks exited 2 on missing witness imports. Every capture scored 0 of 32 and the
# chooser picked the starter, leaving an empty final.diff. The fixture contains
# synthetic source only.
from __future__ import annotations

import base64
import hashlib
import json
import shlex
import sys
from pathlib import Path

from kernel_plain_host import CheckOutcome, run_plain

from stateframe import best_checkpoint, runner
from stateframe.engine import kernel_reason_log

PRODUCT = "product.py"
PUBLIC = "tests/test_product.py"
RUN_SPEC = {"best_checkpoint": "on", "protect_tests": "all"}


def _write_tree(root, files):
    for name, source in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


def _capture(run, name, files):
    path = run / "worker" / "candidates" / name
    record = {"files_base64": {name: base64.b64encode(source.encode()).decode()
                               for name, source in files.items()}, "deleted_files": []}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def _pinned_suite(root):
    return {"original_test_hashes": {PUBLIC: hashlib.sha256((root / PUBLIC).read_bytes()).hexdigest()},
            **RUN_SPEC}


def _scorer(root, spec):
    options = runner.RunOptions(repo=root, task="", endpoint=None, runner_kind="pytest")
    options._test_python = sys.executable
    score = runner._checkpoint_test_runner(options, spec, check_settings={}, execution_boundary=None)
    assert score is not None
    return score


def _select(run, parent, spec):
    return runner._best_checkpoint_candidate(run, parent, spec, {}, lambda _line: None,
                                             test_runner=_scorer(parent, spec))


def _json_lines(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _numbered_tests(count):
    return (
        "import pytest\n"
        "from product import PASSING\n\n"
        f"@pytest.mark.parametrize('index', range({count}))\n"
        "def test_index(index):\n"
        "    assert index in PASSING\n"
    )


def test_all_collection_failures_deliver_latest_and_journal_error(tmp_path, monkeypatch):
    parent, run = tmp_path / "parent", tmp_path / "run"
    public = (
        "from product import READY\n\n"
        "def test_export(): assert READY\n"
        "def test_revision(): assert READY == 'complete'\n"
    )
    _write_tree(parent, {PRODUCT: "READY = 'starter'\n", PUBLIC: public})
    _capture(run, "0000.json", {})
    _capture(run, "0001.json", {PRODUCT: "REVISION = 1\n"})
    latest = "REVISION = 2\n"
    _capture(run, "0002.json", {PRODUCT: latest})
    problems = run / runner.PROBLEMS_FILE
    monkeypatch.setattr(kernel_reason_log, "_STATE", kernel_reason_log._fresh())
    kernel_reason_log.configure(level="ERROR", problems_path=problems)

    files = _select(run, parent, _pinned_suite(parent))

    errors = [row for row in _json_lines(problems) if row.get("level") == "ERROR"]
    collection_error_journaled = any(
        "collect" in json.dumps(row).lower() or "unscorable" in json.dumps(row).lower() for row in errors
    )
    assert (files, collection_error_journaled) == ({PRODUCT: latest.encode()}, True), (
        "when every edit breaks collection, deliver the latest edit and journal an ERROR"
    )


def test_plain_settlement_delivers_last_full_public_green_after_collection_error(tmp_path):
    parent, worker = tmp_path / "parent", tmp_path / "worker"
    (worker / "scratch").mkdir(parents=True)
    starter, green, broken = "READY = False\n", "READY = True\n", "OTHER = True\n"
    public = "from product import READY\ndef test_ready(): assert READY\n"
    _write_tree(parent, {PRODUCT: starter, PUBLIC: public})
    row = {"_bridge_capture": str(worker / "candidates"), "path": PRODUCT, "parent_src": starter,
           "files": {PRODUCT: {"parent_src": starter}}, "public_tests": {PUBLIC: public},
           "public_check_paths": [PUBLIC]}
    actions = iter(enumerate((
        ("write_file", {"path": PRODUCT, "content": green}),
        ("run_tests", {"args": PUBLIC}),
        ("write_file", {"path": PRODUCT, "content": broken}),
        ("run_tests", {"args": PUBLIC}),
    )))

    def reply(_body, _timeout):
        index, (name, arguments) = next(actions)
        return {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [{
            "id": str(index), "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }]}}]}

    def check(argv, root, _env):
        command = shlex.join([sys.executable, *argv[1:]])
        result = runner.run_test_cmd(command, root, capture_output=True, check_settings={})
        return CheckOutcome(exit_code=result["exit_code"], output=result["output"])

    outcome = run_plain(row, worker, provider=reply, check_runner=check,
                        environ={"DS_MODEL": __name__, "STATEFRAME_PLAIN_MAX_REQUESTS": "4"})

    assert outcome["end"] == "request_cap"
    assert outcome["settlement"]["status"] == "NO_CANDIDATE"
    events = _json_lines(worker / "plain" / "events.jsonl")
    checks = [event["receipt"] for event in events if event["kind"] == "check_receipt"]
    assert [(check["selectors"], check["exit_code"]) for check in checks] == [([PUBLIC], 0), ([PUBLIC], 2)]
    assert runner.final_candidate(tmp_path)[PRODUCT] == green.encode()
    assert _select(tmp_path, parent, _pinned_suite(parent))[PRODUCT] == green.encode()


def test_checkpoint_scorer_distinguishes_collection_failure_from_executed_zero(tmp_path):
    _write_tree(tmp_path, {PRODUCT: "READY = False\n",
                           PUBLIC: "from product import READY\ndef test_ready(): assert READY\n"})
    score = _scorer(tmp_path, _pinned_suite(tmp_path))
    assert score(tmp_path) == frozenset()

    _write_tree(tmp_path, {PRODUCT: "OTHER = False\n"})

    assert score(tmp_path) == "unscorable"


def test_checkpoint_prefers_five_executed_passes_to_later_two(tmp_path):
    parent, run = tmp_path / "parent", tmp_path / "run"
    _write_tree(parent, {PRODUCT: "PASSING = (0, 1)\n", PUBLIC: _numbered_tests(32)})
    _capture(run, "0001.json", {PRODUCT: "PASSING = ()\n"})
    better = "PASSING = (2, 3, 4, 5, 6)\n"
    _capture(run, "0002.json", {PRODUCT: better})
    # This regression retains both starter passes, which used to outrank five different passes.
    _capture(run, "0003.json", {PRODUCT: "PASSING = (0, 1)\nREVISION = 3\n"})
    spec = _pinned_suite(parent)

    index, files, report = best_checkpoint.choose(run, parent, _scorer(parent, spec),
                                                  original_tests=spec["original_test_hashes"],
                                                  protect_tests="all")

    assert [row["originals_passed"] for row in report["candidates"]] == [2, 0, 5, 2]
    assert index == 2, "the later capture executed all 32 checks and passed only two of them"
    assert files == {PRODUCT: better.encode()}


def test_recorded_collection_failure_shape_does_not_deliver_starter(tmp_path):
    fixture = Path(__file__).with_name("fixtures") / "checkpoint_collection_e22.json"
    shape = json.loads(fixture.read_text(encoding="utf-8"))
    parent, run = tmp_path / "parent", tmp_path / "run"
    count = shape["original_tests"]
    _write_tree(parent, {PRODUCT: f"PASSING = range({count})\n", PUBLIC: _numbered_tests(count)})
    for capture in shape["captures"]:
        _capture(run, capture["name"], capture["files"])

    files = _select(run, parent, _pinned_suite(parent))

    latest = shape["captures"][-1]["files"][PRODUCT]
    assert (files or {}).get(PRODUCT) == latest.encode(), "an unsealed run delivered the starter"


def test_uncollectable_generated_check_never_delivers_the_starter(tmp_path):
    parent, run = tmp_path / "parent", tmp_path / "run"
    public = "from product import READY\ndef test_ready(): assert READY\n"
    _write_tree(parent, {PRODUCT: "READY = False\n", PUBLIC: public})
    green = "READY = True\n"
    broken_check = "from product import MISSING\ndef test_missing(): assert MISSING\n"
    _capture(run, "0001.json", {PRODUCT: green, "tests/_witness/test_generated.py": broken_check})

    files = _select(run, parent, _pinned_suite(parent))

    assert (files or {}).get(PRODUCT) == green.encode(), "an uncollectable generated check delivered the starter"


def test_unimportable_generated_check_does_not_zero_a_passing_capture(tmp_path):
    parent, run = tmp_path / "parent", tmp_path / "run"
    public = "from product import READY\ndef test_ready(): assert READY\n"
    _write_tree(parent, {PRODUCT: "READY = False\n", PUBLIC: public})
    green = "READY = True\n"
    broken_check = "from product import MISSING\ndef test_missing(): assert MISSING\n"
    _capture(run, "0001.json", {PRODUCT: green, "tests/_witness/test_generated.py": broken_check})
    spec = _pinned_suite(parent)

    index, files, report = best_checkpoint.choose(run, parent, _scorer(parent, spec),
                                                  original_tests=spec["original_test_hashes"],
                                                  protect_tests="all")

    assert [row["originals_passed"] for row in report["candidates"]] == [0, 1]
    assert index == 1, "an unimportable non-original test file zeroed the passing capture"
    assert files[PRODUCT] == green.encode()
