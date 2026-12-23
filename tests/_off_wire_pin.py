"""Fixture contract for the switch-OFF wires compared against the pinned release.

The fixture directory ``tests/fixtures/parallel/off_wire_<sha8>`` holds this tree's switch-OFF
request bytes. It starts as the pinned release's bytes (the pin is ``_OFF_RELEASE_COMMIT`` in
test_parallel_worker_prep.py, which moves at every release cut) and every intended byte change since
is a RECAPTURE: regenerate with ``RECAPTURE_OFF_WIRE=1 pytest <test>`` and add a row to
HEADER.json naming the commit that justifies the change. A release is published as one commit, so
its own recaptures name the release with its changelog entry. A byte change without a new row fails.

Moving the pin: set the new release in test_parallel_worker_prep.py, rename the directory to
off_wire_<new sha8>, set HEADER.json release_commit/release_version, capture from the new release
(its bytes are the fixture) and clear ``recaptures``.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/parallel"


def release_pin() -> tuple[str, str]:
    from test_parallel_worker_prep import _OFF_RELEASE_COMMIT, _OFF_RELEASE_VERSION

    return _OFF_RELEASE_COMMIT, _OFF_RELEASE_VERSION


def fixture_dir() -> Path:
    return FIXTURES / f"off_wire_{release_pin()[0][:8]}"


def recapturing() -> bool:
    return os.environ.get("RECAPTURE_OFF_WIRE") == "1"


def header() -> dict:
    return json.loads((fixture_dir() / "HEADER.json").read_text())


def check_header() -> tuple[str, str]:
    """The header names the pinned release and justifies every recapture with a commit or a release."""
    commit, version = release_pin()
    document = header()
    assert document["release_commit"] == commit, (
        "the parity pin moved: re-baseline the off-wire fixture from the new release "
        "(see tests/_off_wire_pin.py) and clear its recapture list")
    assert document["release_version"] == version
    def resolves(ref: str) -> bool:
        return subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{ref}^{{commit}}"],
                              capture_output=True, check=False).returncode == 0

    # Gate copies without history cannot resolve commits; then only the row shape is checked.
    has_history = resolves(commit)
    for row in document["recaptures"]:
        assert row.get("change", "").strip(), row
        if set(row) == {"release", "change"}:
            entries = re.findall(r"^## (\S+)", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)
            newer = entries[:entries.index(version)]
            assert row["release"] in newer, f"{row['release']} is not a release after {version}"
            continue
        assert set(row) == {"commit", "change"} and len(row["commit"]) >= 8, row
        assert not has_history or resolves(row["commit"]), f"recapture commit {row['commit']} is unknown"
    return document["release_commit"], document["release_version"]
