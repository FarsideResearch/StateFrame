"""Disk-backed scratch for tests that start a Linux sandbox boundary."""

from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path


def _sandbox_scratch_root() -> str | None:
    """Pick the parent for sandbox-visible scratch.

    Rule (Linux): use TMPDIR when it is an absolute, existing directory that does not resolve
    under /dev (bwrap mounts a fresh /dev, hiding /dev/shm); otherwise /tmp. Other disk paths are
    visible because the sandbox binds / read-only. Honouring TMPDIR keeps leaked dirs from killed
    workers on the disk the operator chose instead of filling /tmp.
    """
    if not sys.platform.startswith("linux"):
        return None
    raw = os.environ.get("TMPDIR", "")
    if raw and os.path.isabs(raw):
        candidate = Path(raw)
        if candidate.is_dir() and not shadowed_by_bwrap_dev(candidate) and os.access(candidate, os.W_OK | os.X_OK):
            return str(candidate)
    return "/tmp"


def sandbox_visible_temp_dir() -> tempfile.TemporaryDirectory[str]:
    """Keep executable test helpers visible when bwrap replaces /dev."""
    return tempfile.TemporaryDirectory(prefix="stateframe-sandbox-test-", dir=_sandbox_scratch_root())


def shadowed_by_bwrap_dev(path: Path) -> bool:
    return sys.platform.startswith("linux") and path.resolve().is_relative_to("/dev")


def timeout_scale() -> float:
    """Scale test-only wall budgets without changing product deadlines."""
    raw = os.environ.get("SF_TEST_TIMEOUT_SCALE", "1")
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError("SF_TEST_TIMEOUT_SCALE must be a finite positive number") from error
    if not math.isfinite(value) or value <= 0:
        raise ValueError("SF_TEST_TIMEOUT_SCALE must be a finite positive number")
    return value
