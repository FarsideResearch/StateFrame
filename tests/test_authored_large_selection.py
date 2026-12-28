"""Reproduce a valid, bounded pytest selection on the exact parent replay."""

from __future__ import annotations

import json
import re
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import kernel_authored_witness as witness
import kernel_check_argv as check_argv
import kernel_execution_policy as policy
import pytest
from kernel_check_argv import bounded_argv
from kernel_live_projection import workspace_binding
from kernel_public_evidence import check_selectors
from kernel_row_role import ABSENCE_ON_PARENT, NEW_BEHAVIOR, observe, runtime_role

TEST_PATH = "test_shipping.py"
COUNT = policy.MAX_ARGV_ITEMS + 2
COMMAND = (sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "--")
BASE_SOURCE = "def subtotal(value):\n    return value\n"
CANDIDATE_SOURCE = BASE_SOURCE + "\ndef delivery_fee(value):\n    return value + 2\n"


def create(path, source):
    with path.open("x", encoding="utf-8") as handle:
        handle.write(source)


@pytest.fixture
def authored(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_AUTHORED_WITNESS", "on")
    monkeypatch.setenv("STATEFRAME_ROW_ROLE", "on")
    parent = tmp_path / "shipping-parent"
    parent.mkdir()
    create(parent / "prices.py", BASE_SOURCE)
    owner = SimpleNamespace(
        root=parent,
        task_row={
            "id": "delivery",
            "public_baseline": "PASS",
            "public_entrypoints": ["prices.delivery_fee"],
            "files": {"prices.py": {"parent_src": BASE_SOURCE}},
        },
    )
    runtime = SimpleNamespace(
        owner=owner,
        _site_facts_entry={"status": "NOT_FOUND", "symbol": "delivery_fee"},
        binding=lambda: workspace_binding(owner.root, "selector-bound-review"),
    )
    observe(runtime)
    assert runtime_role(runtime)["role"] == NEW_BEHAVIOR
    root = tmp_path / "shipping-candidate"
    root.mkdir()
    create(root / "prices.py", CANDIDATE_SOURCE)
    owner.root = root
    return root, runtime


def large_source(operation, offset):
    return (
        "import pytest\n"
        "import prices\n\n\n"
        f"@pytest.mark.parametrize('value', range({COUNT}))\n"
        "def test_selected(value):\n"
        f"    assert prices.{operation}(value) == value + {offset}\n\n\n"
        "def test_unselected():\n"
        "    assert prices.delivery_fee(0) == 2\n"
    )


@pytest.mark.host_sandbox
@pytest.mark.parametrize("behavior", ["selected-red", "only-unselected-red"])
def test_large_exact_nodes_keep_policy_bound_and_exact_parent_identity(
    authored, behavior, monkeypatch, record_property
):
    root, runtime = authored
    active = behavior == "selected-red"
    create(
        root / TEST_PATH,
        large_source("delivery_fee" if active else "subtotal", 2 if active else 0),
    )
    targets = [f"{TEST_PATH}::test_selected[{index}]" for index in range(COUNT)]
    env = {"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    existing = bounded_argv(COMMAND, targets, root)
    assert existing.mode == "argfile"
    result = policy.run_sandboxed(existing.argv, root, env=env, timeout=20)
    good = result.completed
    assert good.returncode == 0 and result.execution_stop is None, good.stderr
    assert f"{COUNT} passed" in good.stdout
    observed = []
    replay = witness.replay_on_parent

    def observe_replay(*args, **kwargs):
        assert kwargs["test_selectors"] == targets
        reply = replay(*args, **kwargs)
        passed = re.search(r"\b(\d+) passed\b", reply.get("output_tail", ""))
        observed.append(
            {
                **{key: reply.get(key) for key in ("outcome", "reason", "exit_code")},
                "passed_nodes": int(passed[1]) if passed else 0,
            }
        )
        return reply

    monkeypatch.setattr(witness, "replay_on_parent", observe_replay)
    receipt = witness.note_test_run(
        runtime,
        selectors=check_selectors(root, targets),
        exit_code=good.returncode,
        observation=good.stdout,
        binding={
            **runtime.binding(),
            "binding_stable": True,
            "host_execution_id": "real-green",
        },
        command=COMMAND,
        environment=env,
    )
    record_property("parent_outcome", json.dumps(observed))
    record_property("candidate_green", COUNT)
    assert len(observed) == 1
    if active:
        assert receipt is not None, observed
        assert receipt["test_path"] == TEST_PATH
        assert receipt["witness_kind"] == ABSENCE_ON_PARENT
        assert receipt["host_execution_id"] == "real-green"
    else:
        assert observed[0]["exit_code"] == 0
        assert observed[0]["passed_nodes"] == COUNT
        (attempt,) = runtime._authored_witness_attempts.values()
        assert attempt["parent"]["exit_code"] == 0
        assert receipt is None
        assert not runtime._row_role_authored_receipts


@pytest.mark.host_sandbox
@pytest.mark.parametrize("storage", ["direct", "private", "unavailable"])
def test_parent_replay_argument_storage(authored, storage, monkeypatch):
    root, runtime = authored
    create(root / TEST_PATH, large_source("subtotal", 0))
    count = 1 if storage == "direct" else COUNT
    targets = [f"{TEST_PATH}::test_selected[{index}]" for index in range(count)]
    allocations = []
    launches = []
    mkdir = check_argv.mkdtemp
    sandbox = policy.run_sandboxed

    def tracked_directory(*, prefix, dir):
        allocations.append(dir)
        if storage != "private":
            raise PermissionError("scratch directory unavailable")
        return mkdir(prefix=prefix, dir=dir)

    def inspect_launch(argv, workdir, **kwargs):
        launches.append(workdir)
        if storage == "direct":
            assert tuple(argv) == (*COMMAND, *targets)
        else:
            assert tuple(argv[:-1]) == COMMAND
            assert argv[-1].startswith("@")
            argfile = workdir / Path(argv[-1][1:])
            assert argfile.parent.parent == workdir
            assert stat.S_IMODE(argfile.parent.stat().st_mode) == 0o700
            assert stat.S_IMODE(argfile.stat().st_mode) == 0o444
            assert argfile.read_text(encoding="utf-8").splitlines() == targets
            assert not (workdir / check_argv.ARGFILE_DIR).exists()
        return sandbox(argv, workdir, **kwargs)

    monkeypatch.setattr(check_argv, "mkdtemp", tracked_directory)
    monkeypatch.setattr(policy, "run_sandboxed", inspect_launch)
    reply = witness.replay_on_parent(
        runtime,
        root=root,
        command=COMMAND,
        environment={"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        test_path=TEST_PATH,
        parent=runtime._row_role_parent_binding,
        current=runtime.binding(),
        test_selectors=targets,
    )
    if storage == "unavailable":
        assert len(allocations) == 1
        assert launches == []
        assert reply == {"outcome": "ENVIRONMENT", "reason": "PARENT_RUN_FAILED:PermissionError"}
    else:
        assert len(launches) == 1
        assert allocations == ([] if storage == "direct" else launches)
        assert reply["exit_code"] == 0
        assert re.search(rf"\b{count} passed\b", reply["output_tail"])
