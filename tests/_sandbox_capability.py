"""Narrow host-capability checks for tests that exercise the real sandbox."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest


def require_host_user_namespace(root: Path) -> None:
    """Skip a sandbox integration test only for a known host capability limit."""
    import kernel_execution_policy

    report = kernel_execution_policy.capability_report()
    if not report.available:
        pytest.skip(f"host sandbox unavailable: {report.reason or 'capability check failed'}")

    true_command = shutil.which("true")
    if true_command is None:
        pytest.fail("sandbox probe could not locate the standard true command")
    probe = kernel_execution_policy.run_sandboxed(
        (true_command,), root, timeout=2.0, readonly_workspace=True,
    )
    if not probe.timed_out and probe.completed.returncode == 0 and not probe.completed.stderr:
        return
    if "bwrap: No permissions to create new namespace" in probe.completed.stderr:
        pytest.skip("host does not permit bubblewrap's user namespace")
    pytest.fail(
        "sandbox capability probe failed unexpectedly: "
        f"exit={probe.completed.returncode}, stderr={probe.completed.stderr!r}"
    )
