"""Report which selected skills the model loaded during a run.

A skill's instructions reach the model only after a skill_load call returns them. The run's
tool tape records every such call. This is reporting: nothing here changes an outcome.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

_LOGGER = logging.getLogger(__name__)
_TAPE = "tool-tape.jsonl"


def collect(run_dir: Path, records: Sequence[Mapping[str, object]], *,
            provider_sends: int) -> dict[str, object] | None:
    """The summary.json "skills" record, or None when no skill was selected or no request was sent."""
    selected = [str(record["name"]) for record in records]
    if not selected or not provider_sends:
        return None
    try:
        loaded = _loaded(run_dir / _TAPE)
    except (OSError, ValueError, TypeError, AttributeError) as error:
        # A report must never fail the delivery, and an unreadable tape is not proof of absence.
        _LOGGER.warning("Skill use could not be read (%s)", type(error).__name__)
        return {"status": "unknown", "selected": selected}
    return {"status": "known", "selected": selected,
            "loaded": [name for name in selected if name in loaded],
            "never_loaded": [name for name in selected if name not in loaded]}


def terminal_lines(report: object) -> list[str]:
    """One line when a selected skill was not used; empty otherwise."""
    if not isinstance(report, Mapping):
        return []
    if report.get("status") == "unknown":
        return ["skills: could not tell which selected skills were loaded (run record unreadable)"]
    missing = report.get("never_loaded")
    if not missing:
        return []
    return [f"skills never loaded, so the model did not see their instructions: {', '.join(missing)}"]


def _loaded(tape: Path) -> set[str]:
    """Names whose skill_load call completed with the skill in context."""
    if not tape.exists():
        return set()
    names: dict[str, str] = {}
    loaded: set[str] = set()
    with tape.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["kind"] == "intent" and row["tool"] == "skill_load":
                name = row["args"].get("name")
                if isinstance(name, str):
                    names[row["call_id"]] = name
            elif row["kind"] == "complete" and row["call_id"] in names:
                name = names[row["call_id"]]
                if row["observation"].startswith((f"skill {name} loaded", f"skill {name} already loaded")):
                    loaded.add(name)
    return loaded
