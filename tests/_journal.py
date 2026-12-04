"""Shared readers for StateFrame journals in test runs."""
from __future__ import annotations

import json
import lzma
from pathlib import Path

from stateframe.engine.kernel_journal_store import journal_paths, open_journal


class CaptureJournal:
    """In-memory events with a real location for content-addressed page blobs."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.events: list[dict[str, object]] = []

    def emit(self, kind: str, **fields: object) -> dict[str, object]:
        row = {"kind": kind, **fields}
        self.events.append(row)
        return {**row, "event_id": f"event-{len(self.events)}"}


def measurement_journal_paths(run_dir: str | Path) -> list[Path]:
    """Return measurement-journal paths for a run, whether live or sealed."""
    return journal_paths(Path(run_dir) / "worker" / "measurement-runs")


def measurement_events(run_dir: str | Path) -> list[dict[str, object]]:
    """Decode every nonblank event from each live or sealed measurement journal in a run."""
    return _decode_journals(measurement_journal_paths(run_dir))


def measurement_root_events(journal_root: str | Path) -> list[dict[str, object]]:
    """Decode journals under a measurement-journal root (one child dir per journal), live or sealed."""
    return _decode_journals(journal_paths(Path(journal_root)))


def journal_events(path: str | Path) -> list[dict[str, object]]:
    """Decode a single live or sealed engine journal at an explicit location."""
    return _decode_journals([Path(path)])


def delivery_events(run_dir: Path) -> list[dict[str, object]]:
    """Decode the host's unsealed delivery receipt journal."""
    with (run_dir / "delivery-events.jsonl").open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def _decode_journals(paths: list[Path]) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for path in paths:
        with open_journal(path) as source:
            for line in source:
                if not line.strip():
                    continue
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError(f"measurement event in {path} is not a JSON object")
                events.append(event)
    return events


def measurement_blob(run_dir: str | Path, reference: str) -> bytes:
    """Read a blob referenced by the run's measurement journal."""
    paths = measurement_journal_paths(run_dir)
    if len(paths) != 1:
        raise ValueError(f"expected one measurement journal in {run_dir}, found {len(paths)}")
    from stateframe.engine.kernel_measurement import _read_journal_blob

    return _read_journal_blob(paths[0], reference)


def _journal_path(path_or_run_dir: str | Path) -> Path:
    path = Path(path_or_run_dir)
    if (path / "worker" / "measurement-runs").is_dir():
        paths = measurement_journal_paths(path)
        if len(paths) != 1:
            raise ValueError(f"expected one measurement journal in {path}, found {len(paths)}")
        return paths[0]
    plain = path / "events.jsonl" if path.is_dir() else path
    if plain.suffix == ".xz":
        plain = plain.with_suffix("")
    actual = plain if plain.is_file() else Path(f"{plain}.xz")
    if not actual.is_file():
        raise FileNotFoundError(f"measurement journal is absent: {plain} or {plain}.xz")
    return actual


def journal_bytes(path_or_run_dir: str | Path, *, decompress: bool = False) -> bytes:
    """Read exact on-disk journal bytes for byte-identity, torn-line, or truncation proofs.

    Sealed journals return compressed bytes by default; ``decompress=True`` returns
    their original JSONL bytes. Use ``measurement_events`` for decoded-event checks.
    """
    path = _journal_path(path_or_run_dir)
    data = path.read_bytes()
    return lzma.decompress(data) if decompress and path.suffix == ".xz" else data


def write_journal_bytes(path: str | Path, data: bytes, *, append: bool = False) -> None:
    """Plant exact fixture bytes for byte-identity, torn-line, or truncation proofs.

    Use decoded readers for assertions that concern events rather than bytes.
    """
    with Path(path).open("ab" if append else "wb") as stream:
        stream.write(data)
