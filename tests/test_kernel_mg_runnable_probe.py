"""Unit coverage for first-runnable detection and slot offers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import kernel_execution_policy
import kernel_mg_runnable_probe as probe
import kernel_wire_delivery
import pytest

from _stateframe_home import isolated_stateframe_home

OWNER = "src/pkg/store.py"
DEPENDENCY = "src/pkg/journal.py"
SOURCE = "from . import journal\n\ndef commit_batch():\n    return journal.flush()\n"
CLAUSE = "On restart, commit batch must resume at the same checkpoint"
ISSUE = f"# Incident\n\n1. Display the batch size.\n2) {CLAUSE}\n"
FIELD_CHECK = (
    "Interrupt commit_batch at that point, restart from the stored state, "
    "and assert that the stored fields the clause names match it."
)


def _write(root: Path, path: str, source: str) -> Path:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
    return target


@pytest.fixture
def product(tmp_path: Path) -> Path:
    _write(tmp_path, "src/pkg/__init__.py", "")
    _write(tmp_path, OWNER, SOURCE)
    _write(tmp_path, DEPENDENCY, "def flush():\n    return 1\n")
    return tmp_path


@pytest.fixture
def hook_dependencies(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    checked = Mock(return_value="commit_batch")
    offer = Mock()
    monkeypatch.setattr(probe, "_imported_operation", checked)
    monkeypatch.setitem(sys.modules, "kernel_mg_slot", SimpleNamespace(offer=offer))
    monkeypatch.setenv(probe.SWITCH, "on")
    monkeypatch.delenv("STATEFRAME_MG_PROBE_MAX", raising=False)
    return checked, offer


@pytest.mark.parametrize("value", ["on", "1", "true", " TRUE "])
def test_enabled_values(value: str) -> None:
    assert probe.enabled({probe.SWITCH: value})


def test_switch_defaults_off_and_hook_does_no_work(
    product: Path, hook_dependencies: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch,
) -> None:
    checked, offer = hook_dependencies
    monkeypatch.delenv(probe.SWITCH)
    assert not probe.enabled()
    assert not probe.enabled({})
    assert not probe.enabled({probe.SWITCH: "yes"})

    measurement = SimpleNamespace(journal=Mock())
    assert probe.hook_runnable(measurement, {}, ISSUE, product, OWNER) is None
    checked.assert_not_called()
    offer.assert_not_called()
    measurement.journal.emit.assert_not_called()


def test_render_uses_the_verbatim_clause_and_full_header(product: Path) -> None:
    clause = "If commit batch crashes, preserve the café checkpoint.\n  Resume at the recorded offset."
    rendered = probe.render(product, OWNER, SOURCE, f"7. {clause}\n\n# Notes\nOther text.", "ignored receipt")
    assert rendered is not None
    block, marker, key, digest = rendered
    assert marker == f"[RUNNABLE {OWNER}] commit_batch now imports and runs."
    assert block.startswith(f"{marker}\nIssue clause 7: {clause} ")
    assert block.endswith(FIELD_CHECK)
    assert marker == probe.wire_marker(block)
    assert key == f"runnable:{OWNER}"
    assert len(digest) == 64
    assert rendered == probe.render(product, str(product / OWNER), SOURCE, f"7. {clause}\n\n# Notes")


@pytest.mark.parametrize("clause", [
    "Interrupt commit_batch between checkpoints.",
    "If commitBatch crashes afterCommit, resume from the checkpoint.",
    "Restart commit-batch after saving the checkpoint.",
    "Handle partial failure in commit_batch.",
    "Resume if commit_batch fails between writes.",
])
def test_matches_interruption_cases_and_operation_spellings(product: Path, clause: str) -> None:
    assert probe.render(product, OWNER, SOURCE, f"1. {clause}") is not None


@pytest.mark.parametrize("clause", [
    "Display the result from commit_batch.",
    "If recommit_batch crashes, preserve the checkpoint.",
    "If unrelated crashes, preserve the checkpoint.",
    "If commit_batching crashes, preserve the checkpoint.",
])
def test_requires_both_interruption_language_and_the_operation_name(product: Path, clause: str) -> None:
    assert probe.render(product, OWNER, SOURCE, f"1. {clause}") is None


def test_qualified_public_method_takes_precedence(product: Path) -> None:
    source = (
        "class Replicator:\n    def flush(self): pass\n"
        "class Store:\n    async def flush(self): pass\n"
    )
    result = probe.render(product, OWNER, source, "1. Restart Store.flush from the durable checkpoint.")
    assert result is not None
    assert "Store.flush now imports" in result[0]
    assert probe.render(product, OWNER, source, "1. Restart Other.flush from the durable checkpoint.") is None


@pytest.mark.parametrize("source", [
    "def commit_batch(:\n",
    "def _commit_batch(): pass\n",
    "def outer():\n    def commit_batch(): pass\n",
    "class _Store:\n    def commit_batch(self): pass\n",
])
def test_skips_invalid_source_and_non_public_operations(product: Path, source: str) -> None:
    assert probe.render(product, OWNER, source, ISSUE) is None


def test_skips_non_product_paths_and_escaping_aliases(product: Path) -> None:
    outside = _write(product.parent, "outside.py", SOURCE)
    (product / "alias.py").symlink_to(outside)
    for path in ("tests/store.py", "src/pkg/test_store.py", "../outside.py", str(outside), "alias.py"):
        assert probe.render(product, path, SOURCE, ISSUE) is None


def test_byte_budget_keeps_the_first_matching_clause_and_the_field_check(product: Path) -> None:
    clause = "Restart commit_batch after café."
    prefix = "1. "
    rendered = probe.render(product, OWNER, SOURCE, prefix + clause)
    assert rendered is not None
    spare = probe.MAX_BLOCK_BYTES - len(rendered[0].encode("utf-8"))
    fitting = clause[:-1] + "é" * (spare // 2) + "x" * (spare % 2) + "."
    whole = probe.render(product, OWNER, SOURCE, prefix + fitting)
    assert whole is not None
    assert len(whole[0].encode("utf-8")) == probe.MAX_BLOCK_BYTES

    oversized = prefix + fitting[:-1] + "é."
    clipped = probe.render(product, OWNER, SOURCE, f"{oversized}\n2. {clause}")
    assert clipped is not None
    assert "… (issue clause 1; re-read it in the task)" in clipped[0]
    assert clipped[0].endswith(FIELD_CHECK)
    assert len(clipped[0].encode("utf-8")) <= probe.MAX_BLOCK_BYTES


def test_long_owner_and_operation_fit(product: Path) -> None:
    operation = "checkpoint_" + "é" * 220
    path = "/".join(["nested_" * 24] * 3 + ["store.py"])
    result = probe.render(product, path, f"def {operation}(): pass", f"1. Restart {operation}.")
    assert result is not None
    block, marker, key, _ = result
    assert block.startswith(f"{marker}\nIssue clause 1: ")
    assert marker.startswith("[RUNNABLE ") and "…" in marker
    assert key == f"runnable:{path}"
    assert block.endswith("and assert that the stored fields the clause names match it.")
    assert len(block.encode("utf-8")) <= probe.MAX_BLOCK_BYTES


def test_dependency_hash_includes_transitive_imports_and_package_initializers(product: Path) -> None:
    _write(product, DEPENDENCY, "from .clock import tick\n\ndef flush():\n    return tick()\n")
    _write(product, "src/pkg/clock.py", "def tick():\n    return 1\n")
    initial = probe.render(product, OWNER, SOURCE, ISSUE)
    assert initial is not None

    _write(product, "src/pkg/clock.py", "def tick():\n    return 2\n")
    changed = probe.render(product, OWNER, SOURCE, ISSUE)
    assert changed is not None
    assert changed[:3] == initial[:3] and changed[3] != initial[3]
    assert probe.render(product, OWNER, SOURCE + "# owner edit\n", ISSUE) == changed

    _write(product, "src/pkg/__init__.py", "# package initializer changed\n")
    changed_init = probe.render(product, OWNER, SOURCE, ISSUE)
    assert changed_init is not None
    assert changed_init[:3] == initial[:3] and changed_init[3] != changed[3]

    _write(product, "src/pkg/clock.py", "def tick(:\n")
    assert probe.render(product, OWNER, SOURCE, ISSUE) is None


def test_offers_once_per_owner_and_rearms_only_on_changed_dependency(
    product: Path, hook_dependencies: tuple[Mock, Mock],
) -> None:
    checked, offer = hook_dependencies
    measurement = SimpleNamespace(journal=Mock())
    source_with_import = SOURCE + "\nfrom . import clock\n"
    _write(product, "src/pkg/clock.py", "")

    def edit(path: str) -> None:
        assert probe.hook_runnable(measurement, {"msg": "other", "_bridge_ordinary_brief": ISSUE},
                                   "fallback", product, path) is None

    edit(str(product / OWNER))
    name, block, marker, priority, key, digest, owner = offer.call_args.args
    assert (name, priority, key) == ("runnable_probe", 3, f"runnable:{OWNER}")
    assert block.startswith(marker + "\n")
    assert owner is measurement
    measurement.journal.emit.assert_called_once_with(
        "mg_runnable_probe_offered", path=OWNER, block_bytes=len(block.encode("utf-8")),
    )
    edit(OWNER)
    edit(DEPENDENCY)
    _write(product, OWNER, source_with_import)
    edit(OWNER)
    _write(product, "src/pkg/unrelated.py", "def flush(): pass\n")
    edit("src/pkg/unrelated.py")
    offer.assert_called_once()
    checked.assert_called_once_with(product, Path(OWNER), ("commit_batch",))

    _write(product, "src/pkg/clock.py", "from . import journal\n")
    edit("src/pkg/clock.py")
    assert offer.call_count == 2
    assert offer.call_args.args[2] == marker
    assert offer.call_args.args[5] != digest
    edit(DEPENDENCY)
    assert checked.call_count == offer.call_count == 2
    _write(product, DEPENDENCY, "def flush():\n    return 3\n")
    edit(DEPENDENCY)
    assert checked.call_count == offer.call_count == 2

    other_run = SimpleNamespace(journal=Mock())
    probe.hook_runnable(other_run, {}, ISSUE, product, OWNER)
    assert offer.call_count == 3 and offer.call_args.args[-1] is other_run


@pytest.mark.parametrize(("configured", "limit"), [(None, 2), ("1", 1), ("0", 0), ("9", 2), ("bad", 2)])
def test_probe_limit_is_shared_by_owners(
    product: Path, hook_dependencies: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch,
    configured: str | None, limit: int,
) -> None:
    checked, offer = hook_dependencies
    if configured is not None:
        monkeypatch.setenv("STATEFRAME_MG_PROBE_MAX", configured)
    measurement = SimpleNamespace(journal=Mock())
    for index in range(3):
        owner = f"src/pkg/store_{index}.py"
        _write(product, owner, SOURCE)
        probe.hook_runnable(measurement, {}, ISSUE, product, owner)
    assert checked.call_count == offer.call_count == limit


def test_dependency_edit_respects_remaining_allowance_across_owners(
    product: Path, hook_dependencies: tuple[Mock, Mock],
) -> None:
    checked, offer = hook_dependencies
    checked.side_effect = ["commit_batch", None, None]
    measurement = SimpleNamespace(journal=Mock())
    for index in range(3):
        owner = f"src/pkg/store_{index}.py"
        _write(product, owner, SOURCE)
        probe.hook_runnable(measurement, {}, ISSUE, product, owner)
    offer.assert_called_once()

    checked.side_effect = None
    _write(product, DEPENDENCY, "def flush():\n    return 2\n")
    probe.hook_runnable(measurement, {}, ISSUE, product, DEPENDENCY)
    assert checked.call_count == 4
    assert offer.call_count == 2


def test_waits_for_the_first_successful_import(
    product: Path, hook_dependencies: tuple[Mock, Mock],
) -> None:
    checked, offer = hook_dependencies
    checked.side_effect = [None, "commit_batch"]
    measurement = SimpleNamespace(journal=Mock())
    (product / DEPENDENCY).unlink()
    probe.hook_runnable(measurement, {}, ISSUE, product, OWNER)
    offer.assert_not_called()

    _write(product, DEPENDENCY, "def flush():\n    return 1\n")
    probe.hook_runnable(measurement, {}, ISSUE, product, DEPENDENCY)
    assert checked.call_count == 2
    offer.assert_called_once()


def test_broken_dependency_can_rearm_after_import_recovers(
    product: Path, hook_dependencies: tuple[Mock, Mock],
) -> None:
    checked, offer = hook_dependencies
    measurement = SimpleNamespace(journal=Mock())
    probe.hook_runnable(measurement, {}, ISSUE, product, OWNER)
    _write(product, DEPENDENCY, "def flush(:\n")
    probe.hook_runnable(measurement, {}, ISSUE, product, DEPENDENCY)
    checked.assert_called_once()

    _write(product, DEPENDENCY, "def flush():\n    return 2\n")
    probe.hook_runnable(measurement, {}, ISSUE, product, DEPENDENCY)
    assert checked.call_count == offer.call_count == 2


def test_hook_uses_the_operation_exported_at_runtime(product: Path, hook_dependencies: tuple[Mock, Mock]) -> None:
    checked, offer = hook_dependencies
    checked.return_value = "load_checkpoint"
    _write(product, OWNER, "if False:\n    def commit_batch(): pass\n\ndef load_checkpoint(): pass\n")
    issue = f"{ISSUE}3. If load_checkpoint crashes, preserve the checkpoint.\n"
    measurement = SimpleNamespace(journal=Mock())

    probe.hook_runnable(measurement, {}, issue, product, OWNER)
    checked.assert_called_once_with(product, Path(OWNER), ("commit_batch", "load_checkpoint"))
    assert "load_checkpoint now imports and runs.\nIssue clause 3:" in offer.call_args.args[1]


def test_import_check_requests_readonly_sandbox_and_requires_success_receipt(
    product: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    capability = Mock(return_value=SimpleNamespace(path_contained=True))
    completed = SimpleNamespace(returncode=0, stdout=f"startup output\n{probe._IMPORT_OK} 1\n")
    result = SimpleNamespace(completed=completed, timed_out=False)
    sandbox = Mock(return_value=result)
    monkeypatch.setattr(kernel_execution_policy, "capability_report", capability)
    monkeypatch.setattr(kernel_execution_policy, "run_sandboxed", sandbox)

    operations = ("unavailable", "commit_batch")
    assert probe._imported_operation(product, Path(OWNER), operations) == "commit_batch"
    argv, cwd = sandbox.call_args.args
    command = argv[argv.index("-c") + 1]
    assert "install_filter(network_none=True)" in command
    assert argv[-7:] == ["/tmp/sf_launch.py", "pkg.store", str(product / OWNER), json.dumps(operations),
                         probe._IMPORT_OK, str(product / "src"), str(product)]
    assert cwd == product
    assert sandbox.call_args.kwargs == {
        "env": {"PATH": os.defpath}, "timeout": 10, "cpu_seconds": 10, "output_limit": 4096,
        "readonly_workspace": True,
    }

    completed.stdout = ""
    assert probe._imported_operation(product, Path(OWNER), operations) is None
    completed.stdout = f"{probe._IMPORT_OK} 0"
    completed.returncode = 1
    assert probe._imported_operation(product, Path(OWNER), operations) is None
    completed.returncode = 0
    result.timed_out = True
    assert probe._imported_operation(product, Path(OWNER), operations) is None
    capability.return_value.path_contained = False
    sandbox.reset_mock()
    assert probe._imported_operation(product, Path(OWNER), operations) is None
    sandbox.assert_not_called()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux sandbox launcher binding")
def test_import_check_uses_the_sandbox_readonly_launcher(product: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import kernel_test_isolation as isolation

    monkeypatch.setattr(isolation, "backend", lambda: "/usr/bin/bwrap")
    monkeypatch.setattr(isolation, "container_active", lambda: False)
    sandbox = Mock(return_value=SimpleNamespace(
        timed_out=False, completed=SimpleNamespace(returncode=0, stdout=f"{probe._IMPORT_OK} 0\n"),
    ))
    monkeypatch.setattr(kernel_execution_policy, "capability_report", Mock(return_value=SimpleNamespace(
        path_contained=True,
    )))
    monkeypatch.setattr(kernel_execution_policy, "run_sandboxed", sandbox)
    assert probe._imported_operation(product, Path(OWNER), ("commit_batch",)) == "commit_batch"
    argv, root = sandbox.call_args.args
    bound, _ = isolation.isolated_command(argv, root, {"PATH": os.defpath}, nproc_budget=64,
                                          readonly_workspace=True)
    launcher = argv[argv.index("-c") + 2]
    trusted = str(Path(kernel_execution_policy.__file__).with_name("sf_launch.py").resolve())
    assert ["--ro-bind", trusted, launcher] in [bound[i:i + 3] for i in range(len(bound) - 2)]

    unexpected = _write(product, "unexpected.py", "raise AssertionError('unexpected launcher ran')\n")
    argv[argv.index("-c") + 2] = str(unexpected)
    home = product / "test-home"
    home.mkdir()
    environment = {**os.environ, "HOME": str(home), "STATEFRAME_HOME": isolated_stateframe_home()}
    try:
        result = subprocess.run(argv, cwd=root, env=environment, capture_output=True, text=True,
                                check=False, timeout=10)
    except subprocess.TimeoutExpired:
        pytest.fail("runnable probe launcher did not finish rejecting the unexpected script", pytrace=False)
    assert result.returncode == 1
    assert "unexpected sandbox launcher" in result.stderr
    assert "unexpected launcher ran" not in result.stderr


def test_hook_failures_never_escape_or_attach_to_the_wire_directly(
    product: Path, hook_dependencies: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch,
) -> None:
    checked, offer = hook_dependencies
    carry = Mock()
    monkeypatch.setattr(kernel_wire_delivery, "carry", carry)
    journal = Mock()
    measurement = SimpleNamespace(journal=journal)

    checked.side_effect = TimeoutError
    assert probe.hook_runnable(measurement, {}, ISSUE, product, OWNER) is None
    offer.assert_not_called()
    journal.emit.assert_called_once_with("mg_runnable_probe_failed", error_type="TimeoutError")

    checked.side_effect = None
    offer.side_effect = RuntimeError
    journal.emit.side_effect = OSError
    assert probe.hook_runnable(measurement, {}, ISSUE, product, OWNER) is None
    offer.assert_called_once()
    carry.assert_not_called()
