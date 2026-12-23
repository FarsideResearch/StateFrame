"""A minimal stopped run directory that `resume.assess` accepts, and a real lock holder for it."""
from __future__ import annotations

import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from stateframe import profiles

SEED = "0" * 32
_HOLD = """
import fcntl, os, sys
handle = open(sys.argv[1], "a+")
fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
handle.seek(0); handle.truncate(); handle.write(f"{os.getpid()}\\n"); handle.flush()
print("held", flush=True)
sys.stdin.read()
"""


def stopped_run(root: Path, **spec_changes: object) -> Path:
    """spec.json plus the start snapshot: the least a resume needs before it reads engine records."""
    run = root / "run"
    (run / "parent").mkdir(parents=True)
    (run / "workspace").mkdir()
    (run / "parent" / "app.py").write_bytes(b"VALUE = 1\n")
    (run / "workspace" / "app.py").write_bytes(b"VALUE = 2\n")
    spec = {
        "schema": "stateframe-run/1", "environment": {}, "public_row": {}, "model": "scripted",
        "parent_snapshot": str(run / "parent"), "chat_url": "http://127.0.0.1:1/v1/chat/completions",
        "max_turns": 0, "repo": str(root / "repo"), "run_identity_seed": SEED,
        "engine_source": {"shipped_hash": profiles.engine_source_summary()["shipped_hash"]},
        **spec_changes,
    }
    (run / "spec.json").write_text(json.dumps(spec))
    return run


def tree(root: Path) -> dict[str, bytes | None]:
    """Every entry under root with its bytes, so a test can show that nothing was written or moved."""
    return {path.relative_to(root).as_posix(): path.read_bytes() if path.is_file() else None
            for path in sorted(root.rglob("*"))}


@contextmanager
def lock_held_elsewhere(path: Path):
    """Hold an flock in a child process, the way a live engine or runner does; yields its pid."""
    child = subprocess.Popen([sys.executable, "-c", _HOLD, str(path)],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline() == "held\n"
        yield child.pid
    finally:
        child.stdin.close()
        child.wait()
        child.stdout.close()
