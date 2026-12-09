"""Identify the ordinary worker bytes written by a declared check."""
from __future__ import annotations

import os
import stat
import time
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from kernel_host_done_facts import RACY_NS, _capture_worker_file, _file_signature
from stateframe.workcopy import _ignored, frame_source_path_allowed


Stamp = tuple[int, int, int, int, int, int]


def _inventory(root: Path) -> dict[str, Stamp]:
    def fail(error: OSError) -> None:
        raise error

    entries = {}
    for directory, dirs, files, fd in os.fwalk(root, onerror=fail, follow_symlinks=False):
        prefix = Path(directory).relative_to(root)
        dirs[:] = [name for name in dirs if name != ".test-tmp" and not _ignored(name, True, Path(directory).name)]
        for name in files:
            if not _ignored(name, False):
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if stat.S_ISREG(info.st_mode):
                    entries[(prefix / name).as_posix()] = _file_signature(info)
    return entries


def _digest(root: Path, path: str, stamp: Stamp | None) -> str | None:
    if stamp is None:
        return None
    value, _, _, actual = _capture_worker_file(root, path, keep_body=False, small_body=False)
    if actual != stamp:
        raise OSError("file identity changed during check observation")
    return value


@dataclass
class CheckOutputState:
    digests: dict[str, str | None] = field(default_factory=dict)
    observation_lost: bool = False
    generation: int = 0


def pytest_write_set(runtime: object, root: Path, before: Mapping[str, str],
                     after: Mapping[str, str]) -> tuple[str, ...]:
    """Reuse the selector runner's existing snapshots for submission evidence."""
    from kernel_test_artifact_policy import changed_write_set

    paths = changed_write_set(before, after)
    writes = getattr(getattr(runtime, "_partial_done_coverage", None), "check_writes", None)
    if not paths or writes is None or writes.root != root:
        return paths
    outputs = {}
    for path in paths:
        if not frame_source_path_allowed(path) or ".test-tmp" in Path(path).parts:
            continue
        old, new = before.get(path), after.get(path)
        if new and new.startswith("sha256:"):
            outputs[path] = new.removeprefix("sha256:")
        elif old and old.startswith("sha256:"):
            outputs[path] = None
    if outputs:
        writes.state.digests.update(outputs)
        writes.state.generation += 1
        runtime.note_mutation(tuple(outputs), "host_check")
        runtime._invalidate_binding_cache()
    return paths


class CheckWrites:
    def __init__(self, root: Path, state: CheckOutputState, *, pristine: bool = False):
        self.root = root
        self.state = state
        # An existing worker may already hold edits. A fresh worker starts with
        # no authored changes, including just-materialized public fixtures.
        try:
            self.previous: dict[str, Stamp] | None = _inventory(root) if pristine else None
        except OSError:
            self.previous = None
        self.known: dict[str, str | None] = {}
        self.pending_edits: set[str] = set()

    def applied(self, paths: Iterable[str]) -> None:
        # Even a same-size rewrite inside a coarse timestamp tick has a
        # trusted pre-check observation when the action reported that path.
        self.pending_edits.update(paths)

    def _before(self, cutoff: int) -> dict[str, Stamp]:
        stamps = _inventory(self.root)
        observed = {}
        for path, stamp in stamps.items():
            prior = self.known.get(path)
            possibly_authored = path in self.known and self.state.digests.get(path) != prior
            if (self.previous is None or self.previous.get(path) != stamp or path in self.pending_edits
                    or (possibly_authored and max(stamp[3:5]) >= cutoff)):
                observed[path] = _digest(self.root, path, stamp)
        if self.previous is not None:
            for path in self.previous.keys() - stamps.keys():
                observed[path] = None
        self.known.update(observed)
        self.pending_edits.clear()
        return stamps

    def _after(self, before: dict[str, Stamp], cutoff: int, changed: list[str]) -> None:
        after = _inventory(self.root)
        observed, outputs, changed_paths = {}, {}, []
        for path in before.keys() | after.keys():
            prior, current = before.get(path), after.get(path)
            if prior == current and current is not None and max(current[3:5]) < cutoff:
                continue
            digest = _digest(self.root, path, current)
            if path not in self.known or digest != self.known[path]:
                # Initial bytes and prior check outputs carry no change credit.
                # Retain the observed digest even on a coarse timestamp tick.
                outputs[path] = digest
                if prior != current or path in self.known:
                    changed_paths.append(path)
            observed[path] = digest
        self.state.digests.update(outputs)
        self.known.update(observed)
        self.previous = after
        if changed_paths:
            changed.extend(sorted(changed_paths))
            self.state.generation += 1

    @contextmanager
    def observe(self, root: Path) -> Iterator[list[str]]:
        changed: list[str] = []
        # Final rechecks can run in a disposable copy under the same runtime.
        if root != self.root:
            yield changed
            return
        cutoff = time.time_ns() - RACY_NS
        before = None
        for _attempt in range(2):
            try:
                before = self._before(cutoff)
                break
            except (OSError, ValueError):
                continue
        if before is None:
            self.state.observation_lost = True
        try:
            yield changed
        finally:
            if before is not None:
                for _attempt in range(2):
                    try:
                        self._after(before, cutoff, changed)
                        break
                    except (OSError, ValueError):
                        continue
                else:
                    # Preserve the real process result and withhold change credit.
                    self.state.observation_lost = True
