"""Journal helpers for the tests of storage work."""
from __future__ import annotations

import fcntl
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def locked_journal_writer(path: str | Path):
    """Append to a plain journal while holding the lock a live measurement writer holds."""
    with Path(path).open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield stream
