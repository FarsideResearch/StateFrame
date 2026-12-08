"""File names in issue prose are never module/symbol exports."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parents[1] / "src" / "stateframe" / "engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from kernel_issue_exports import extract_public_exports  # noqa: E402

MODULES = {"labels", "pkg", "pkg.core", "notes", "config", "setup", "lanternkit"}


def _extract(text: str) -> tuple[tuple[str, str], ...]:
    return extract_public_exports(text, lambda m: m in MODULES, lambda: "lanternkit", lambda m, s: False)


@pytest.mark.parametrize("text", [
    "Update the public label formatter in `labels.py`.",
    "Update the formatter in `pkg/core.py` please.",
    "Document the change in `notes.md`.",
    "Bump the value in `config.yaml`.",
    "Edit `setup.cfg` to add the option.",
    "Edit labels.py and notes.md directly.",
])
def test_file_names_are_not_exports(text: str) -> None:
    assert _extract(text) == ()


def test_from_import_still_extracted() -> None:
    assert ("lanternkit", "Wick") in _extract("Callers use `from lanternkit import Wick`.")


def test_module_dot_symbol_still_extracted() -> None:
    assert ("lanternkit", "Wick") in _extract("Add `lanternkit.Wick` as a public class.")


def test_fenced_import_still_extracted() -> None:
    text = "Example:\n\n```python\nfrom lanternkit import Wick\n```\n"
    assert ("lanternkit", "Wick") in _extract(text)
