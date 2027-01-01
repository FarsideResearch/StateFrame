"""Sweep rebuildable per-run scratch (environment, seed copies, repo-intel cache) from dead runs.

Only an explicit allowlist of paths is ever touched, and only for runs whose engine is verifiably
gone and that have been idle for at least 48 hours. Journals, wire, products, checkpoints and
requests are never candidates. Dry run is the default; every applied removal is journaled.
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable

from .engine.kernel_pid_liveness import identity_alive, pid_alive
from .storage_gc import (ENV_REMOVAL_NAME, _acquire_gc_lock, _check_live_locks, _discover_runs, _logical_tree_bytes,
                         remove_run_env, remove_tree, stateframe_home)

# The only paths relative to a run directory this module may remove. Not a denylist: anything absent is safe.
# The leftover of a cut-off environment removal goes first; its manifest is already written.
SCRATCH_ALLOWLIST = (ENV_REMOVAL_NAME, "env", "home/env-seeds", "worker/repo-intel-cache")
MIN_IDLE_HOURS = 48.0
JOURNAL_NAME = "scratch-sweep.jsonl"
ENGINE_IDENTITY_FILE = ".engine.identity.json"
_ACTIVITY_FILES = ("spec.json", "summary.json", "engine-result.json", "sends.jsonl", ".run.lock",
                   ".engine.lock", ENGINE_IDENTITY_FILE, "vital-events.jsonl")


def _last_activity(run: Path) -> float:
    newest = 0.0
    for name in (".", *_ACTIVITY_FILES, "worker/measurement-runs"):
        try:
            newest = max(newest, (run / name).lstat().st_mtime)
        except OSError:
            pass
    return newest


def engine_verifiably_dead(run: Path, *, proc: Path = Path("/proc"),
                           check_locks: bool = True) -> tuple[bool, str]:
    """(dead, why). Dead needs no held lock AND the recorded engine process gone; unknown means alive.

    ``check_locks=False`` is for a caller that already holds the gc run lock, which proves both locks free.
    """
    held = _check_live_locks(run) if check_locks else None
    if held:
        return False, held
    identity = run / ENGINE_IDENTITY_FILE
    try:
        record = json.loads(identity.read_text(encoding="utf-8"))
    except FileNotFoundError:
        record = None
    except (OSError, ValueError):
        return False, "unreadable engine identity record"
    if isinstance(record, dict) and isinstance(record.get("pid"), int):
        started = record.get("start_time")
        if isinstance(started, int):
            verdict = identity_alive(record["pid"], started, proc)
            if verdict is None:
                return False, "engine liveness cannot be verified"
            return (not verdict), ("engine pid and start time gone" if not verdict else "engine still running")
    elif record is not None:
        return False, "invalid engine identity record"
    # Older runs: only the pid text in .engine.lock exists. A pid still present cannot be told from
    # a reused one, so it counts as alive; an absent pid is dead.
    try:
        text = (run / ".engine.lock").read_text(encoding="ascii", errors="replace").strip()
    except FileNotFoundError:
        return True, "no engine lock record"
    except OSError:
        return False, "unreadable engine lock"
    if text.isdigit():
        if pid_alive(int(text)):
            return False, "legacy engine pid still present"
        return True, "legacy engine pid gone"
    return (not text), ("no engine pid recorded" if not text else "invalid engine lock content")


def _candidates(run: Path, shared_store: Path | None) -> list[tuple[str, Path, int]]:
    found = []
    root = run.resolve()
    for relative in SCRATCH_ALLOWLIST:
        path = run / relative
        try:
            if path.is_symlink() or not path.is_dir():
                continue
            resolved = path.resolve()
            if resolved == root or root not in resolved.parents:
                continue
            if shared_store is not None and resolved == shared_store.resolve():
                continue
            found.append((relative, path, _logical_tree_bytes(path)))
        except OSError:
            continue
    return found


def _journal(home: Path, record: dict) -> None:
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(home / JOURNAL_NAME, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        os.write(descriptor, (json.dumps(record, sort_keys=True) + "\n").encode())
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def sweep_scratch(roots: list[str | os.PathLike[str]] | None = None, *, apply: bool = False,
                  min_idle_hours: float = MIN_IDLE_HOURS, home: Path | None = None,
                  now: float | None = None, proc: Path = Path("/proc"),
                  printer: Callable[[str], None] = print) -> dict[str, object]:
    """Plan (default) or apply removal of dead runs' scratch. The idle window never drops below 48 h."""
    from .engine.kernel_safe_paths import safe_expanduser
    from .storage_gc import default_runs_home

    idle_seconds = max(min_idle_hours, MIN_IDLE_HOURS) * 3600
    timestamp = time.time() if now is None else now
    state_home = safe_expanduser(home) if home is not None else stateframe_home()
    selected = [safe_expanduser(Path(root)).resolve() for root in roots] if roots else [default_runs_home()]
    from .engine.kernel_env_seed import SEED_ROOT_VARIABLE
    shared = safe_expanduser(os.environ[SEED_ROOT_VARIABLE].strip()) / "env-seeds" \
        if os.environ.get(SEED_ROOT_VARIABLE, "").strip() else None
    runs: list[Path] = []
    for root in selected:
        runs.extend(_discover_runs(root))
    rows: list[dict[str, object]] = []
    total = 0
    for run in sorted(set(runs)):
        row: dict[str, object] = {"run": str(run), "run_id": run.name, "paths": [], "bytes": 0}
        rows.append(row)
        idle = timestamp - _last_activity(run)
        if idle < idle_seconds:
            row["status"] = "too_new"
            continue
        dead, why = engine_verifiably_dead(run, proc=proc)
        if not dead:
            row["status"] = "live_or_unverified"
            row["why"] = why
            continue
        found = _candidates(run, shared)
        if not found:
            row["status"] = "nothing_to_sweep"
            continue
        row["status"], row["why"] = "eligible", why
        row["paths"] = [{"path": str(path), "bytes": size} for _, path, size in found]
        row["bytes"] = sum(size for _, _, size in found)
        if not apply:
            total += int(row["bytes"])
            continue
        with _acquire_gc_lock(run) as lock_reason:
            if lock_reason:  # a process took the run between the check and the lock
                row["status"], row["why"] = "locked", lock_reason
                row["paths"], row["bytes"] = [], 0
                continue
            # Re-verify under the lock: liveness can change between planning and removal.
            dead, why = engine_verifiably_dead(run, proc=proc, check_locks=False)
            if not dead:
                row["status"], row["why"] = "live_or_unverified", why
                row["paths"], row["bytes"] = [], 0
                continue
            removed = 0
            for relative, path, size in found:
                try:
                    if relative == "env":
                        # The manifest is written first, so the environment stays rebuildable.
                        remove_run_env(run, require_finished=False)
                    else:
                        remove_tree(path)
                except (OSError, ValueError) as error:
                    printer(f"warning: scratch was not removed from {path}: {error}")
                    continue
                removed += size
                _journal(state_home, {"ts": round(timestamp, 3), "run_id": run.name, "run": str(run),
                                      "path": str(path), "bytes": size,
                                      "reason": f"dead run scratch ({why}); idle {int(idle / 3600)} h"})
            row["status"], row["bytes"] = "swept", removed
            total += removed
    result = {"roots": [str(root) for root in selected], "applied": apply, "runs": rows,
              "bytes": total, "min_idle_hours": idle_seconds / 3600}
    verb = "removed" if apply else "would remove"
    printer(f"scratch sweep: {verb} {total} bytes from {sum(1 for r in rows if r['status'] in ('eligible', 'swept'))} run(s)"
            + ("" if apply else " (dry run; add --apply)"))
    return result
