"""Private evidence fixtures independent of the pytest temp tree's permissions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


@pytest.fixture
def private_root():
    # The reader checks every ancestor. chmod on a leaf under tmp_path cannot
    # make a shared pytest base directory or its ancestors trustworthy.
    with TemporaryDirectory(prefix="stateframe-otel-") as directory:
        yield Path(directory)


@pytest.fixture
def phase_journal():
    # A metadata-only excerpt from the scripted run in test_end_to_end_reader.
    fixture = Path(__file__).with_name("fixtures") / "phase-journal.jsonl"
    return [json.loads(line) for line in fixture.read_bytes().splitlines()]
