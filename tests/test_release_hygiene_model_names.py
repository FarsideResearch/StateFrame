"""Release gate: no vendor model-tier names or internal codenames in tracked files.

Built from fragments so this file never matches its own pattern. Provider compatibility
code (the anthropic provider) and CLAUDE.md filename support are not covered by the pattern.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_WORDS = ("hai" + "ku", "son" + "net", "op" + "us", "slay" + "er")
PATTERN = r"\b(" + "|".join(_WORDS) + r")\b"


def _tracked_hits() -> list[str]:
    try:
        result = subprocess.run(["git", "-C", str(ROOT), "grep", "-n", "-i", "-I", "-E", PATTERN],
                                capture_output=True, text=True, check=False, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as error:
        pytest.skip(f"git grep unavailable: {error}")
    if result.returncode == 128:
        pytest.skip("not a git checkout (exported tree)")
    return [line for line in result.stdout.splitlines() if line]


def test_no_model_tier_or_codename_mentions_in_tracked_files():
    hits = _tracked_hits()
    assert not hits, "remove these mentions before release:\n" + "\n".join(hits[:50])


def test_pattern_matches_whole_words_only():
    rx = re.compile(PATTERN, re.IGNORECASE)
    assert rx.search("uses " + _WORDS[2] + " here")
    assert not rx.search("s" + _WORDS[2] + "x")
