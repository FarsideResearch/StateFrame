"""Host-side visible-input evidence for an incomplete delivery."""

from __future__ import annotations

import json
import shutil
import sys
import time

import pytest

from stateframe import engine_watchdog, outer_checks, runner, workcopy
from stateframe.delivery_verification import (
    visible_input_apply_refusal,
    visible_input_check_row,
)
from stateframe.engine import kernel_checkpoint, kernel_request_auth_identity


@pytest.mark.host_sandbox
@pytest.mark.parametrize("change", [
    "literal", "collection", "candidate-collection", "mixed-collection", "explicit-collection",
    "collection-output", "runtime", "chdir", "original-only", "delete", "unread", "output", "fixture",
])
def test_visible_input_probe_uses_original_and_candidate_cases(tmp_path, change):
    parent = tmp_path / "parent"
    parent.mkdir()
    path = "tests/fixture_source.py" if change == "fixture" else "catalog.txt"
    moved_collection = change in {"candidate-collection", "mixed-collection", "explicit-collection", "collection-output"}
    if change == "fixture":
        (parent / "tests").mkdir()
        (parent / "tests" / "__init__.py").touch()
        (parent / path).write_text("import pytest\n@pytest.fixture\ndef catalog(): return 'old'\n")
        source = "from tests.fixture_source import catalog\ndef test_catalog(catalog): assert catalog\n"
    else:
        (parent / path).write_text("original catalog")
        expressions = {
            "literal": "Path('catalog.txt').read_text()",
            "collection": "catalog",
            "runtime": "Path('catalog' + '.txt').read_text()",
            "chdir": "(Path('..') / ('catalog' + '.txt')).read_text()",
            "original-only": "Path(reader.catalog).read_text()",
            "delete": "Path('catalog.txt').read_text() if Path('catalog.txt').exists() else 'fallback'",
            "unread": "'unrelated product'",
            "output": "path.read_text()",
        }
        source = "from pathlib import Path\nimport reader\n"
        if change == "collection":
            source += "catalog = Path('catalog' + '.txt').read_text()\n"
        if moved_collection:
            if change == "collection-output":
                source += "Path(reader.catalog).write_text('generated')\n"
            source += "catalog = Path(reader.catalog).read_text()\n"
        source += "def test_catalog(monkeypatch):\n"
        if change == "chdir":
            (parent / "nested").mkdir()
            source += "    monkeypatch.chdir('nested')\n"
        if change == "output":
            source += "    path = Path('catalog' + '.txt')\n    path.write_text('generated')\n"
        source += f"    assert {'catalog' if moved_collection else expressions[change]}\n"
        start_catalog = "alternate.txt" if moved_collection else "catalog.txt"
        (parent / "reader.py").write_text(f"catalog = {start_catalog!r}\ndef report(): return True\n")
        (parent / "alternate.txt").write_text("alternate catalog")
    (parent / "test_catalog.py").write_text(source)
    if change == "mixed-collection":
        api_test = "import reader\ndef test_report(): assert reader.report()\n"
        (parent / "test_api.py").write_text(api_test)
    candidate = tmp_path / "candidate"
    shutil.copytree(parent, candidate)
    changed_paths = [path]
    if change == "delete":
        (candidate / path).unlink()
    elif change == "fixture":
        (candidate / path).write_text("import pytest\n@pytest.fixture\ndef catalog(): return 'new'\n")
    else:
        (candidate / path).write_text("revised catalog")
        if moved_collection or change == "original-only":
            selected = "catalog.txt" if moved_collection else "alternate.txt"
            (candidate / "reader.py").write_text(f"catalog = {selected!r}\ndef report(): return True\n")
            changed_paths.append("reader.py")
    row = {"tier": "USER-REPO", "msg": "Refresh the catalog reader.",
           "public_check_paths": ["test_catalog.py"], "visible_acceptance_cases": ["test_catalog.py"]}
    row["public_tests"] = {"test_catalog.py": source}
    row["files"] = {"reader.py": {"parent_src": "starter reader source"}}
    row["irrelevant"] = "other task context"
    if change == "mixed-collection":
        row["msg"] = "Implement reader.report."
        row["public_tests"]["test_api.py"] = api_test
    if change == "explicit-collection":
        row.update(scope_source="explicit", scoped_edits=True)
        row["files"]["catalog.txt"] = {"parent_src": "original catalog"}
    projected = visible_input_check_row(row, {"test_catalog.py": "digest"})
    assert projected["public_tests"] == dict.fromkeys(row["public_tests"])
    assert projected["files"] == dict.fromkeys(row["files"])
    assert "irrelevant" not in projected

    receipt = outer_checks.run(
        "python -m pytest -q test_catalog.py", candidate, python=sys.executable, test_python=sys.executable,
        visible_inputs={"parent": str(parent), "row": projected, "changed_paths": changed_paths},
    )

    writable = {"unread", "output", "explicit-collection", "collection-output"}
    assert receipt["changed_visible_input"] == (None if change in writable else path)
    if change in {"output", "collection-output"}:
        assert (parent / path).read_text() == "original catalog"
        assert (candidate / path).read_text() == "revised catalog"


def test_incomplete_promotion_uses_starting_input_even_after_resume(tmp_path):
    start = {"catalog.txt": "original", "service.py": "starter"}
    verified = {"catalog.txt": "altered", "service.py": "current"}
    work = workcopy.WorkCopy(tmp_path / "repo", tmp_path / "candidate", start, snapshot=tmp_path / "parent")

    def detect(parent, changes):
        assert parent == work.snapshot
        assert changes == ("catalog.txt", "service.py")
        return {"changed_visible_input": "catalog.txt"}

    assert visible_input_apply_refusal(work, verified, detect) == "pinned visible check input 'catalog.txt' was edited"
    assert visible_input_apply_refusal(work, {"service.py": "current"}, detect) == (
        "pinned visible check input 'catalog.txt' was deleted"
    )


@pytest.mark.parametrize("receipt", [{}, {"changed_visible_input": "other.txt"},
                                     {"changed_visible_input": None, "execution_stop": {"cause": "user_deadline"}}])
def test_unknown_visible_input_receipt_preserves_work_for_review(tmp_path, receipt):
    work = workcopy.WorkCopy(tmp_path / "repo", tmp_path / "candidate", {"catalog.txt": "original"},
                             snapshot=tmp_path / "parent")
    assert visible_input_apply_refusal(work, {"catalog.txt": "altered"}, lambda *_: receipt) == (
        "the original visible check inputs could not be verified"
    )


@pytest.mark.host_sandbox
@pytest.mark.skipif(sys.platform != "linux", reason="the real stall watchdog uses procfs")
@pytest.mark.parametrize("disposition", ["input-pinned", "explicit-edit", "probe-timeout", "cleanup-unverified"])
def test_expired_engine_wall_runs_visible_input_guard(tmp_path, monkeypatch, disposition):
    from kernel_bridge_evidence import CandidateDelivery

    from tests.test_plateau_checked_delivery import (
        child_configuration,
        options_for,
        spec_for,
        synthetic_child,
        terminal,
        write_private,
    )

    explicit_edit = disposition == "explicit-edit"
    run, repo = tmp_path / "run", tmp_path / "repo"
    run.mkdir(mode=0o700)
    repo.mkdir()
    rule = "from pathlib import Path\ndef test_catalog(): assert Path('catalog.txt').read_text() == 'new'\n"
    (repo / "test_catalog.py").write_text(rule)
    (repo / "catalog.txt").write_text("old")
    work = workcopy.create(repo, run / "workspace", admit_snapshot=False)
    work.snapshot = run / "parent"
    shutil.copytree(work.copy, work.snapshot)
    worker = tmp_path / "engine-workspace"
    shutil.copytree(repo, worker)
    options = options_for(repo)
    options.test_cmd = "python -m pytest -q test_catalog.py"
    options._test_python = sys.executable
    options.run_dir = run
    options.timeout_s = 90
    options._deadline = time.monotonic() + options.timeout_s
    home = tmp_path / "stateframe-home"
    home.mkdir(mode=0o700)
    monkeypatch.setenv("STATEFRAME_HOME", str(home))
    identity = dict.fromkeys(kernel_checkpoint._HOME_IDENTITY_FIELDS - {"realpath"}, 1)
    identity["realpath"] = str(home)
    options._stateframe_home_identity = identity
    monkeypatch.setattr(kernel_request_auth_identity, "protected_home_identity", lambda _: identity)
    row = {"tier": "USER-REPO", "msg": "Refresh the weekly report.",
           "entry": {"path": "catalog.txt"}, "path": "catalog.txt", "parent_src": "old",
           "files": {"catalog.txt": {"parent_src": "old"}}, "public_check_paths": ["test_catalog.py"],
           "public_tests": {"test_catalog.py": rule}, "visible_acceptance_cases": ["test_catalog.py"],
           "scoped_edits": explicit_edit, "scope_source": "explicit" if explicit_edit else "fallback_full"}
    spec = {**spec_for(repo), "public_row": row, "in_place": True,
            "original_test_hashes": {"test_catalog.py": work.baseline["test_catalog.py"]},
            "incomplete_pytest_files": ["test_catalog.py"], "incomplete_write_policy": "apply-checked",
            "best_checkpoint": "off", "max_turns": 80, "run_identity_seed": "visible-input-wall",
            "engine_source": {"source_hash": "fixture"},
            "stateframe_home_identity": options._stateframe_home_identity}
    spec["environment"].update(STATEFRAME_HONEST_SUBMIT_VISIBLE_GATE="on", STATEFRAME_HOME=str(home))
    write_private(run / "spec.json", json.dumps(spec))
    delivery = CandidateDelivery(str(run / "worker" / "candidates"), row)
    delivery.capture(worker, 0)
    (worker / "catalog.txt").write_text("new")
    delivery.remember(worker, ("public-pass",), 1)

    # The child stays alive past its engine wall. The real watchdog publishes
    # the eligible stop while the separate delivery deadline has time left.
    config = child_configuration(terminal(), write=False, events=[], hang=True)
    monkeypatch.setattr(runner, "_engine_child_launch", lambda *_: synthetic_child(run, config))
    monkeypatch.setattr(runner, "_ensure_engine_bytecode", lambda *_: None)
    monkeypatch.setattr(runner, "_engine_wall", lambda now, remaining, deadline: (now + 3, deadline))
    monkeypatch.setattr(engine_watchdog, "SAMPLE_SECONDS", 0.25)
    monkeypatch.setattr(engine_watchdog, "STALL_WINDOW_S", 1.0)
    normal_check = outer_checks.run
    probe_calls = []

    def check(*args, **kwargs):
        if kwargs.get("visible_inputs") is not None:
            probe_calls.append(kwargs["deadline"])
            if disposition == "probe-timeout":
                return {"execution_stop": {"cause": "user_deadline"}}
            if disposition == "cleanup-unverified":
                raise outer_checks.CheckCleanupError("private sandbox diagnostic")
        return normal_check(*args, **kwargs)

    monkeypatch.setattr(outer_checks, "run", check)
    if disposition == "cleanup-unverified":
        with pytest.raises(runner.CheckCleanupUnverified, match="visible input check containment unverified") as caught:
            runner._execute(options, time.monotonic(), lambda _: None, run, work, spec)
        assert "private sandbox diagnostic" not in str(caught.value)
        assert (repo / "catalog.txt").read_text() == "old"
        assert (work.copy / "catalog.txt").read_text() == "new"
        assert (run / "final.diff").is_file()
        assert not (run / "apply-pending.json").exists()
        assert not (run / "apply-receipt.json").exists()
        return
    summary = runner._execute(options, time.monotonic(), lambda _: None, run, work, spec)

    assert summary["child_exit_code"] == 124
    assert summary["engine_stop"]["cause"] == "no_work"
    assert summary["engine_stop"]["fired_after_s"] >= 3
    assert summary["runtime_outcome"] == "budget_stop"
    assert summary["check_outcome"] == "pass"
    assert summary["tests_after"]["passed"] is True
    assert probe_calls == [options._deadline - runner.DELIVERY_RECORD_MARGIN_S]
    assert (work.copy / "catalog.txt").read_text() == "new"
    assert (repo / "catalog.txt").read_text() == ("new" if explicit_edit else "old")
    if explicit_edit:
        assert summary["applied_incomplete"] is True
        assert summary["applied_in_place"] == ["catalog.txt"]
    else:
        reason = ("the original visible check inputs could not be verified" if disposition == "probe-timeout"
                  else "pinned visible check input 'catalog.txt' was edited")
        assert reason in summary["in_place_skipped"]
        assert not (run / "apply-pending.json").exists()
        assert not (run / "apply-receipt.json").exists()
