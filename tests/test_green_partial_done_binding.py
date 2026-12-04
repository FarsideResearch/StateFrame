import json
import hashlib
from types import SimpleNamespace

import pytest

from kernel_done_is_submit_authority import request_submission
from kernel_green_partial_done import assess, compile_contract
from stateframe.engine.probes.react_repair import _bind_partial_done_coverage


def test_delegated_edit_seals_only_the_units_owned_and_created_paths(tmp_path, monkeypatch):
    from kernel_done_is_submit_authority import capture_and_seal

    monkeypatch.setenv("STATEFRAME_GREEN_PARTIAL_DONE", "on")
    parent, worker = tmp_path / "parent", tmp_path / "worker"
    initial = {"left.py": "unchanged\n", "right.py": "other unit\n", "check.py": "fixture\n"}
    for root in (parent, worker):
        root.mkdir()
        for path, text in initial.items():
            (root / path).write_text(text)
    contract = SimpleNamespace(owns=("left.py",), creates=("fresh.py",),
                               outcome="Update left.py and create fresh.py.")
    runtime = SimpleNamespace(_unit_policy=SimpleNamespace(spec=SimpleNamespace(contract=contract)))
    fileset = SimpleNamespace(parent=initial, public_tests={"check.py": initial["check.py"]})
    row = {"_bridge_ordinary_brief": "Update left.py and right.py.", "public_check_paths": ["check.py"]}
    _bind_partial_done_coverage(runtime, worker, parent, fileset, row)
    (worker / "left.py").write_text("changed\n")
    (worker / "fresh.py").write_text("new\n")
    coverage = runtime._partial_done_coverage
    expected = {"left.py": b"changed\n", "fresh.py": b"new\n"}
    assert coverage.snapshot() == expected
    intent = request_submission(runtime, source="host", settled_mutations=())
    assert intent.accepted, intent.refusal_detail
    seal = capture_and_seal(runtime, destination=tmp_path / "seals", task_id="unit",
                            sources=coverage.snapshot(), parent_sources=initial)
    artifact, = (tmp_path / "seals").rglob("*.json")
    assert set(json.loads(artifact.read_text())["writes"]) == set(expected)
    assert set(json.loads(seal.file_digests_json)) == set(expected)


@pytest.mark.parametrize(("outcome", "creates", "accepted"), [
    ("Read reference.py completely and report what it contains.", (), True),
    ("Read missing.py and report its value.", (), False),
    ("Read reference.py and report its value.", ("result.py",), False),
    ("Read reference.py and change owned.py.", (), False),
])
def test_delegated_inspection_seals_only_declared_writes(tmp_path, monkeypatch, outcome, creates, accepted):
    from kernel_done_is_submit_authority import capture_and_seal

    monkeypatch.setenv("STATEFRAME_GREEN_PARTIAL_DONE", "on")
    parent, worker = tmp_path / "parent", tmp_path / "worker"
    sources = {"owned.py": "DATA = 2", "reference.py": "VALUE = 3", "sibling.py": "PRIVATE = 4"}
    for root in (parent, worker):
        root.mkdir()
        for path, source in sources.items():
            (root / path).write_text(source)
    unit = SimpleNamespace(owns=("owned.py",), creates=creates, exports=(), outcome=outcome)
    spec = SimpleNamespace(contract=unit, visible_paths=("owned.py", "reference.py"))
    runtime = SimpleNamespace(_unit_policy=SimpleNamespace(spec=spec))
    fileset = SimpleNamespace(parent=sources, public_tests={})
    _bind_partial_done_coverage(runtime, worker, parent, fileset, {"_bridge_ordinary_brief": outcome})
    intent = request_submission(runtime, source="host", settled_mutations=())
    assert intent.accepted is accepted
    if accepted:
        snapshot = runtime._partial_done_coverage.snapshot()
        assert snapshot == {"owned.py": b"DATA = 2"}
        seal = capture_and_seal(runtime, destination=tmp_path / "seals", task_id="unit",
                                sources=snapshot, parent_sources={})
        artifact, = (tmp_path / "seals").rglob("*.json")
        assert json.loads(artifact.read_text())["writes"] == {"owned.py": "DATA = 2"}
        assert set(json.loads(seal.file_digests_json)) == {"owned.py"}


def test_explicit_no_change_review_submits_without_partial_done_repair(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_GREEN_PARTIAL_DONE", "on")
    brief = ("Review shop/pricing.py for bugs and report your findings. "
             "Do not make any changes.")
    parent = tmp_path / "parent"
    candidate = tmp_path / "candidate"
    for root in (parent, candidate):
        path = root / "shop" / "pricing.py"
        path.parent.mkdir(parents=True)
        path.write_text("def price(total):\n    return total\n", encoding="utf-8")

    runtime = SimpleNamespace()
    fileset = SimpleNamespace(parent={}, public_tests={})
    row = {"_bridge_ordinary_brief": brief}
    _bind_partial_done_coverage(runtime, candidate, parent, fileset, row)

    intent = request_submission(runtime, source="host", settled_mutations=())
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING", intent.refusal_detail


def test_coverage_keeps_a_byte_edit_that_matches_an_older_text_overlay(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_GREEN_PARTIAL_DONE", "on")
    parent, worker = tmp_path / "parent", tmp_path / "worker"
    test = "tests/test_sample.py"
    authored = b"def test_sample():\n    assert True\n"
    pinned = authored.replace(b"\n", b"\r\n")
    for root, source in ((parent, pinned), (worker, authored)):
        (root / test).parent.mkdir(parents=True)
        (root / test).write_bytes(source)
        (root / "sample.py").write_text("value = 1\n")
    fileset = SimpleNamespace(parent={"sample.py": "value = 1\n"},
                              public_tests={test: authored.decode()})
    row = {"_bridge_ordinary_brief": "Update sample.py.", "public_check_paths": [test],
           "original_test_hashes": {test: hashlib.sha256(pinned).hexdigest()}, "protect_tests": "off"}
    runtime = SimpleNamespace()
    _bind_partial_done_coverage(runtime, worker, parent, fileset, row)

    assert runtime._partial_done_coverage.snapshot()[test] == authored


@pytest.mark.parametrize(("brief", "read_only"), [
    ("Review sample.py and report whether its rows are consistent.", True),
    ("Inspect sample.py and other.py, then report whether they are empty.", True),
    ("Review missing.py and report whether it is valid.", False),
    ("Review sample.py and report whether its rows are consistent, then fix them.", False),
    ("Review sample.py and report whether it is valid in output.md.", False),
    ("Read sample.py and summarize its value.", True),
    ("Read sample.py using a format reader and describe its contents.", True),
    ("Read sample.py with data_reader, then other.py with an indexed reader.", True),
    ("Read missing.py using a reader and describe its contents.", False),
    ("Read sample.py with data_reader, then replace other.py with a reader.", False),
    ("Read sample.py with data_reader and summarize its value in other.py.", False),
    ("Look up symbol get in this repository.", True),
    ("Please locate the method `Order.total` in the codebase.", True),
    ("Find the constant pricing::MAX.", True),
    ("Look up symbol get in this repository and fix it.", False),
    ("Find the class Order. Write the result into notes.md.", False),
    ("Find the function `get and edit sample.py`.", False),
    ("Inspect sample.py and report the result of answer.", True),
    ("Review sample.py and describe the return type of `Order.total`.", True),
    ("Review sample.py and report the signature of get in result.txt.", False),
    ("Read sample.py and report the result of get, then update other.py.", False),
])
def test_named_file_review_distinguishes_questions_from_change_requests(brief, read_only):
    from kernel_green_partial_done import explicitly_read_only

    assert explicitly_read_only(brief, {"sample.py", "other.py"}) is read_only


@pytest.mark.parametrize(("brief", "green", "accepted"), [
    ("Inspect the inputs, repair VALUE if necessary, and verify with public tests.", True, True),
    ("Inspect the inputs, repair VALUE if necessary, and verify with public tests.", False, False),
    ("Inspect the inputs, fix VALUE and run tests.", True, False),
    ("Fix app.py if needed and create output.py, then run tests.", True, False),
    ("Fix VALUE if needed.", True, False),
    ("Please inspect `app.py`; correct VALUE if needed; run the tests.", True, True),
    ("Inspect the inputs to generate output.py, fix VALUE if needed and run tests.", True, False),
    ("Inspect unknown.py, fix VALUE if needed and run tests.", True, False),
    ("Repair VALUE if needed and run tests.\nGenerate output.py.", True, False),
    ("Inspect app.py and verify its assertion.", True, True),
    ("Inspect app.py and verify its assertion.", False, False),
    ("Inspect unknown.py and check its invariants.", True, False),
    ("Inspect app.py and verify its assertion in output.md.", True, False),
    ("Read app.py and check its invariants, then fix its output.", True, False),
])
def test_conditional_repair_requires_current_public_checks(tmp_path, monkeypatch, brief, green, accepted):
    parent, candidate = tmp_path / "parent", tmp_path / "candidate"
    for root in (parent, candidate):
        root.mkdir()
        (root / "app.py").write_text("VALUE = 1\n")
    monkeypatch.setenv("STATEFRAME_GREEN_PARTIAL_DONE", "on")
    monkeypatch.setattr("kernel_green_lock.current_public_verdict_is_green", lambda _runtime: green)
    runtime = SimpleNamespace()
    _bind_partial_done_coverage(runtime, candidate, parent, SimpleNamespace(parent={}, public_tests={}),
                                {"_bridge_ordinary_brief": brief})
    assert request_submission(runtime, source="host", settled_mutations=()).accepted is accepted


@pytest.mark.parametrize(("command", "receipt_revision", "exit_code", "expected"), [
    ("check", "current", 0, True), ("check", "old", 0, False),
    ("", "current", 0, False), ("check", "current", 1, False),
])
def test_whole_command_verification_requires_declared_current_pass(command, receipt_revision, exit_code, expected):
    from kernel_green_lock import current_public_verdict_is_green
    from kernel_stateframe_runtime import StateFrameRuntime

    runtime = SimpleNamespace(owner=SimpleNamespace(task_row={"runner_kind": "generic", "test_command": command}),
                              binding=lambda: {"product_revision": "current"})
    runtime.required_public_selectors = lambda: StateFrameRuntime.required_public_selectors(runtime)
    binding = {"product_revision": receipt_revision}
    runtime.test_receipts = [{"producer": "test_subprocess", "kind": "test_subprocess_completed",
                              "receipt_id": "check-1", "sequence": 1, "selector": "@check", "selectors": ["@check"],
                              "binding": binding, "after_binding": binding, "binding_stable": True,
                              "exit_code": exit_code}]
    assert current_public_verdict_is_green(runtime) is expected


@pytest.mark.parametrize(("brief", "parent", "candidate"), [
    (
        "Add `config.json` to `.gitignore`.",
        {"config.json": "{}", ".gitignore": ""},
        {".gitignore": "config.json\n"},
    ),
    (
        "Update `pkg/old.py` to return 2. Rename `pkg/old.py` to `pkg/new.py`.",
        {"pkg/old.py": "return 1"},
        {"pkg/old.py": None, "pkg/new.py": "return 2"},
    ),
])
def test_completed_conflicting_file_operations_are_unbound_accepted_limit(brief, parent, candidate):
    contract = compile_contract(brief, known_paths=tuple(parent))
    assert not contract.changes
    runtime = SimpleNamespace(_partial_done_coverage=SimpleNamespace(
        assess=lambda: assess(contract, parent, candidate),
    ))
    intent = request_submission(runtime, source="host", settled_mutations=())
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING"


@pytest.mark.parametrize("brief", [
    "Fix `pkg/a.py` permissions.",
    "Update `config.json` in `.gitignore`.",
    "Update `pkg/a.py`?",
    "Update `pkg/a.py`; then move it to `pkg/new.py`.",
    "Update `pkg/a.py`. Rename the edited file to `pkg/new.py`.",
    "Update `pkg/a.py`. Ignore it instead.",
    "Update `pkg/a.py`. Delete `a.py`.",
    "Update `pkg/a.py`. Move `pkg` to `archive/modules`.",
    "Create a file `NOTICE`. Rename `NOTICE` to `docs/NOTICE.md`.",
])
def test_uncertain_file_target_is_unbound_accepted_limit(brief):
    assert not compile_contract(brief).changes


def test_fix_binds_an_unrelated_path_even_when_another_is_renamed():
    brief = ('Fix pkg/delete.py to emit "ignore". Update pkg/old.py to emit "new". '
             'Rename pkg/old.py to pkg/new.py.')
    parent = {"pkg/delete.py": "return 0", "pkg/old.py": "return 1"}
    contract = compile_contract(brief, known_paths=tuple(parent))
    assert [(change.operation, change.path) for change in contract.changes] == [("modify", "pkg/delete.py")]
    candidate = {"pkg/old.py": None, "pkg/new.py": "return 'new'"}
    assert assess(contract, parent, candidate).outstanding == contract.changes
    candidate["pkg/delete.py"] = "return 'ignore'"
    assert not assess(contract, parent, candidate).outstanding


@pytest.mark.parametrize(("brief", "parent", "candidate", "bound_paths"), [
    pytest.param(
        "- Fix pkg/old.py to return 2.\n    - Move pkg/old.py to pkg/new.py",
        {"pkg/old.py": "def value(): return 1\n"},
        {"pkg/old.py": None, "pkg/new.py": "def value(): return 2\n"},
        [],
        id="nested-move",
    ),
    pytest.param(
        "Fix pkg/a.py to return 2; or make the same change in pkg/b.py.",
        {"pkg/a.py": "def value(): return 1\n", "pkg/b.py": "def value(): return 1\n"},
        {"pkg/b.py": "def value(): return 2\n"},
        [],
        id="semicolon-alternative",
    ),
    pytest.param(
        "Fix pkg/a.py to return 2 as needed. Update pkg/b.py to set LIMIT to 4.",
        {"pkg/a.py": "def value(): return 2\n", "pkg/b.py": "LIMIT = 1\n"},
        {"pkg/b.py": "LIMIT = 4\n"},
        ["pkg/b.py"],
        id="already-correct-optional-fix",
    ),
    pytest.param(
        "Fix pkg/build.py to run the build, and create pkg/report.json to return its results "
        "to the caller on every invocation.",
        {"pkg/build.py": "def build(run): pass\n"},
        {"pkg/build.py": (
            "import json\nfrom pathlib import Path\n\ndef build(run):\n    result = run()\n"
            "    report = Path(__file__).with_name('report.json')\n"
            "    report.write_text(json.dumps(result))\n    return result\n"
        )},
        ["pkg/build.py"],
        id="generated-runtime-report",
    ),
])
def test_completed_review_scenarios_are_unbound_accepted_limit(brief, parent, candidate, bound_paths):
    contract = compile_contract(brief, known_paths=tuple(parent))
    runtime = SimpleNamespace(_partial_done_coverage=SimpleNamespace(
        assess=lambda: assess(contract, parent, candidate),
    ))
    intent = request_submission(runtime, source="host", settled_mutations=())
    assert intent.to_dict()["outcome"] == "SUBMIT_PENDING", intent.refusal_detail
    assert [change.path for change in contract.changes] == bound_paths
