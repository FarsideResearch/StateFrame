"""A CPU bound for checks that execute model-written code, derived from the run itself.

A busy loop is one process burning CPU; an honest parallel suite is many processes each
doing moderate work. So every progress-supervised check (``run_sandboxed`` with a check
watchdog) runs under three limits that a busy process cannot renew:

* CPU of the busiest single process in the check's tree, at most ``cpu_seconds``
  (the per-process limit):
  - a positive ``STATEFRAME_PUBLIC_CHECK_CPU_SECONDS`` selects it explicitly;
  - else, in an outer check (the user's own test command, run once by a fresh helper
    process), ``OUTER_CPU_SECONDS``;
  - else, when the same check has completed earlier in this run,
    ``max(FLOOR_CPU_SECONDS, MULTIPLIER * its longest earlier completed per-process CPU)``;
  - else ``FIRST_CPU_SECONDS``.
  A limit for one check is never derived from a different check's history.
* CPU of the whole tree, at most ``TREE_FACTOR`` times the per-process limit (a fork
  storm of short busy processes).
* The engine's own stop point (``CAPABILITY_ATTEMPT_DEADLINE_MONOTONIC``, the run
  deadline minus the finalize reserve): no check runs past the moment the engine
  must stop to deliver. When it and a CPU limit are both reached, it is the reason given.

The zero-progress watchdog stays in force for a sleeping or blocked check.

"The same check" is the check identity: its argv and environment with the
workspace root, per-execution temporary directory names and random identifiers
(hex runs of 12 or more digits, UUIDs: execution ids, report file names) masked,
plus the contents of small files named on argv by absolute path (selectors passed
through an argument file). A check stopped by a CPU limit is remembered with a digest of
the workspace's file metadata; the same check on an unchanged workspace is answered from
that record instead of being executed again, because a re-run would spin again. A
workspace too large to digest keeps no record, and the model is not told otherwise.

Measurement (all lower bounds, never an over-count, so an honest check is never cut early):
per process, the user+system time of each live, identity-checked member, read at every
watchdog sample and by the resident-memory supervisor every few tens of milliseconds;
for the tree, the per-command cgroup's ``cpu.stat`` when one exists, else the summed
user+system time of live members plus the time of children they have reaped (the smaller
of two consecutive readings, so a racy read in the middle of a reap cannot inflate it).
A sandbox's pid-namespace leader does not carry its descendants' CPU after they exit,
so without a cgroup the per-process readings are the history.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat as stat_module
import sys
import tempfile
import threading

# Data behind the numbers (recorded real runs, 2415 check executions): pytest's own
# time per execution 0.01 to 0.93 s, the same check at most 5.5 times its earlier
# longest. 20x keeps a check ten times slower than before far inside the bound; the
# 60 s floor is 60x the slowest execution observed; 300 s of CPU in one process admits
# a heavy first execution; an outer check is the user's own suite, run once per side.
MULTIPLIER = 20.0
FLOOR_CPU_SECONDS = 60.0
FIRST_CPU_SECONDS = 300.0
OUTER_CPU_SECONDS = 3600.0
TREE_FACTOR = 8.0
CAUSE = "check_bound"
MECHANISM_CPU = "check_cpu_bound"
MECHANISM_DEADLINE = "engine_deadline"
DEADLINE_ENV = "CAPABILITY_ATTEMPT_DEADLINE_MONOTONIC"
STARTED_EVENT = "check_started"
STOPPED_EVENT = "check_stopped_by_bound"
FINISHED_EVENT = "check_finished"
NOT_RERUN_EVENT = "check_not_rerun_unchanged"
EVENT_PRODUCER = "kernel_check_bound"
# First line of every model-facing stop text; callers recognise a bound stop by it.
STOP_PREFIX = "did not complete: "

_MAX_COSTS = 4096
_MAX_STOPS = 256
_MAX_ARGFILE_BYTES = 1024 * 1024
_MAX_TREE_ENTRIES = 500_000
_MAX_MEMBERS = 4096
# Engine scratch and caches: never product or test sources.
_TREE_SKIP_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
                             ".test-tmp"})
_RANDOM_IDS = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
                         r"|(?<![0-9A-Za-z])[0-9a-fA-F]{12,}(?![0-9A-Za-z])")
_MAX_LABEL_CHARS = 240
_MAX_TAIL_CHARS = 4000

BOUND_FIELDS = frozenset({
    "trigger", "limit_cpu_seconds", "tree_limit_cpu_seconds", "process_cpu_seconds",
    "cpu_seconds", "wall_seconds", "basis", "prior_cpu_seconds", "prior_wall_seconds",
    "check", "last_test", "finished_tests", "not_rerun", "remembered",
})
_BASES = frozenset({"history", "first", "outer", "profile"})
TRIGGER_PROCESS = "process"
TRIGGER_TREE = "tree"
TRIGGER_DEADLINE = "deadline"
_TRIGGERS = frozenset({TRIGGER_PROCESS, TRIGGER_TREE, TRIGGER_DEADLINE})


@dataclass(frozen=True)
class CheckBound:
    """The limits one check execution runs under, and where they came from."""

    key: str
    label: str
    cpu_seconds: float
    basis: str
    prior_cpu_seconds: float | None
    deadline_monotonic: float | None
    started_monotonic: float
    cgroup: str | None = None
    prior_wall_seconds: float | None = None

    @property
    def tree_cpu_seconds(self) -> float:
        return TREE_FACTOR * self.cpu_seconds


@dataclass(frozen=True)
class StopMemo:
    """A bound stop, kept so the same check on unchanged files is not executed again."""

    tree: str
    stop: Mapping[str, object]
    returncode: int | None
    stdout: str
    stderr: str
    capabilities: object
    read_grants: object = None


Cost = tuple[float, float]  # (busiest-process CPU seconds, wall seconds), each the maximum seen


def _max_cost(old: Cost | None, cpu: float, wall: float) -> Cost:
    return (cpu, wall) if old is None else (max(old[0], cpu), max(old[1], wall))


class _Ledger:
    """Per-process record of completed check costs and bound stops (bounded, thread-safe)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.costs: OrderedDict[str, Cost] = OrderedDict()
        self.stops: OrderedDict[str, StopMemo] = OrderedDict()

    def longest(self, key: str) -> Cost | None:
        """This check's longest completed (per-process CPU, wall) in this run, or None."""
        with self.lock:
            return self.costs.get(key) if key else None

    def record_completed(self, key: str, cpu_seconds: float, wall_seconds: float) -> None:
        if (not key or not math.isfinite(cpu_seconds) or cpu_seconds < 0
                or not math.isfinite(wall_seconds) or wall_seconds < 0):
            return
        with self.lock:
            self.costs[key] = _max_cost(self.costs.get(key), cpu_seconds, wall_seconds)
            self.costs.move_to_end(key)
            while len(self.costs) > _MAX_COSTS:
                self.costs.popitem(last=False)
            # A completed execution supersedes any stop memo for this check.
            self.stops.pop(key, None)

    def record_stop(self, key: str, memo: StopMemo) -> None:
        with self.lock:
            self.stops[key] = memo
            self.stops.move_to_end(key)
            while len(self.stops) > _MAX_STOPS:
                self.stops.popitem(last=False)

    def stop_for(self, key: str) -> StopMemo | None:
        with self.lock:
            return self.stops.get(key)

    def clear(self) -> None:
        with self.lock:
            self.costs.clear()
            self.stops.clear()


LEDGER = _Ledger()
_RUN_LOG: list[Callable[..., None]] = []
# Set once by the outer-check helper (a fresh process that runs the user's own suite).
_OUTER = False


def use_outer_limits(enabled: bool = True) -> None:
    """Select the outer-check default (``OUTER_CPU_SECONDS``) for this process."""
    global _OUTER
    _OUTER = bool(enabled)


def install_run_log(sink: Callable[..., None] | None) -> None:
    """Route run-level records to the engine log (``sink(kind, **fields)``); None removes it."""
    _RUN_LOG[:] = [sink] if sink is not None else []


# ---------------------------------------------------------------------------
# Identity


def _temp_roots() -> tuple[str, ...]:
    roots = {tempfile.gettempdir()}
    for name in ("TMPDIR", "TMP", "TEMP"):
        value = os.environ.get(name)
        if value:
            roots.add(value)
    resolved = set()
    for root in roots:
        resolved.add(root.rstrip("/") or "/")
        try:
            resolved.add(str(Path(root).resolve()))
        except OSError:
            pass
    # Longest first so a nested temp root is masked before its parent.
    return tuple(sorted((r for r in resolved if r and r != "/"), key=len, reverse=True))


def _masker(root: str | os.PathLike[str]) -> Callable[[str], str]:
    raw = os.fspath(root)
    roots = {raw.rstrip("/")}
    try:
        roots.add(str(Path(raw).resolve()))
    except OSError:
        pass
    root_names = sorted((r for r in roots if r and r != "/"), key=len, reverse=True)
    temp_patterns = [re.compile(re.escape(t) + r"/[^/\s\"'\]\),]+") for t in _temp_roots()]

    def mask(text: str) -> str:
        for name in root_names:
            text = text.replace(name, "<root>")
        for pattern in temp_patterns:
            text = pattern.sub("<tmp>", text)
        return _RANDOM_IDS.sub("<id>", text)

    return mask


def _argfile_digest(part: str, root: str | os.PathLike[str], mask: Callable[[str], str]) -> str | None:
    """Digest of a small regular file named on argv by absolute path (an argument file).

    Relative selectors are workspace files: the workspace digest covers them for the stop
    record, and their content must not split one check's history across edits.
    """
    if not part or "\n" in part or len(part) > 4096 or not os.path.isabs(part):
        return None
    path = Path(part)
    try:
        if not path.is_file() or path.stat().st_size > _MAX_ARGFILE_BYTES:
            return None
        data = path.read_bytes()
    except (OSError, ValueError):
        return None
    text = data.decode("utf-8", "surrogateescape")
    return hashlib.sha256(mask(text).encode("utf-8", "surrogateescape")).hexdigest()


def check_key(command: Sequence[object], root: str | os.PathLike[str],
              env: Mapping[object, object] | None = None) -> str:
    """Stable identity of a check across executions; independent of temp names and root path."""
    mask = _masker(root)
    argv = [mask(str(part)) for part in command]
    files = [_argfile_digest(str(part), root, mask) for part in command]
    environment = sorted((str(k), mask(str(v))) for k, v in (env or {}).items())
    payload = json.dumps({"argv": argv, "files": files, "env": environment},
                         sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()[:32]


def check_label(command: Sequence[object], root: str | os.PathLike[str]) -> str:
    """Short readable name of a check: its test selectors, else a neutral name.

    Never an engine path: an argument file or scratch path names nothing the model knows.
    """
    mask = _masker(root)
    selectors = []
    for raw in command:
        part = mask(str(raw)).removeprefix("<root>/")
        if ("\n" in part or len(part) >= 400 or "<" in part or "/bin/" in part
                or part.startswith(("-", ".test-tmp", "/"))):
            continue
        if ".py" in part or "::" in part:
            selectors.append(part)
    text = " ".join(selectors) if selectors else "the check"
    return text if len(text) <= _MAX_LABEL_CHARS else text[:_MAX_LABEL_CHARS - 3] + "..."


def tree_digest(root: str | os.PathLike[str]) -> str | None:
    """Digest of the workspace's file metadata; None when it is too large or unreadable.

    Path, type, size, inode, modification and change time of every file (skipping engine
    scratch and caches): any write changes the change time, which a process cannot set, so
    an edited file always changes the digest. No file content is read, so the cost is one
    ``lstat`` per entry. Above ``_MAX_TREE_ENTRIES`` entries no record is kept.
    """
    base = Path(os.fspath(root))
    digest = hashlib.sha256()
    count = 0
    try:
        for current, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in _TREE_SKIP_DIRS)
            for name in sorted(files):
                count += 1
                if count > _MAX_TREE_ENTRIES:
                    return None
                path = Path(current) / name
                info = path.lstat()
                relative = path.relative_to(base).as_posix()
                digest.update(relative.encode("utf-8", "surrogateescape") + b"\0")
                digest.update(f"{stat_module.S_IFMT(info.st_mode)}:{info.st_size}:{info.st_ino}:"
                              f"{info.st_mtime_ns}:{info.st_ctime_ns}".encode())
                if stat_module.S_ISLNK(info.st_mode):
                    # The target enters as its own fixed-length SHA-256, so no target text can
                    # run into the following entry (tests/test_digest_class_guard.py).
                    target = hashlib.sha256(os.readlink(path).encode("utf-8", "surrogateescape"))
                    digest.update(b"L" + target.hexdigest().encode())
                digest.update(b"\0")
    except (OSError, ValueError):
        return None
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# The rule


def _engine_deadline(environ: Mapping[str, str]) -> float | None:
    raw = environ.get(DEADLINE_ENV)
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def derive_bound(key: str, label: str, *, now: float, environ: Mapping[str, str] | None = None,
                 profile_cpu_seconds: float | None = None, cgroup: str | None = None,
                 outer: bool | None = None) -> CheckBound:
    """Apply the rule in the module docstring to one execution about to start."""
    source = os.environ if environ is None else environ
    prior = LEDGER.longest(key)
    if profile_cpu_seconds is not None and profile_cpu_seconds > 0:
        cpu, basis = float(profile_cpu_seconds), "profile"
    elif _OUTER if outer is None else outer:
        cpu, basis = OUTER_CPU_SECONDS, "outer"
    elif prior is not None:
        cpu, basis = max(FLOOR_CPU_SECONDS, MULTIPLIER * prior[0]), "history"
    else:
        cpu, basis = FIRST_CPU_SECONDS, "first"
    return CheckBound(key=key, label=label, cpu_seconds=cpu, basis=basis,
                      prior_cpu_seconds=prior[0] if prior else None,
                      deadline_monotonic=_engine_deadline(source), started_monotonic=now,
                      cgroup=cgroup, prior_wall_seconds=prior[1] if prior else None)


# ---------------------------------------------------------------------------
# Measurement


def _ticks_per_second() -> float:
    if sys.platform == "darwin":
        return 1e9  # libproc task times are nanoseconds
    try:
        return float(os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError, AttributeError):
        return 100.0


TICKS_PER_SECOND = _ticks_per_second()


def cgroup_cpu_seconds(cgroup: str | None) -> float | None:
    """Exact CPU of every process that ever ran in the per-command cgroup."""
    if not cgroup:
        return None
    try:
        for line in (Path(cgroup) / "cpu.stat").read_text().splitlines():
            name, _, value = line.partition(" ")
            if name == "usage_usec":
                return int(value) / 1e6
    except (OSError, ValueError):
        return None
    return None


def member_cpu_seconds(identities: Iterable[tuple[int, tuple[int, int] | None]]
                       ) -> tuple[float | None, dict[tuple[int, int | None], float]]:
    """(tree reading, own CPU per member) from Linux procfs.

    The tree reading is user+system time of the live members plus the children they reaped;
    the per-member value is the member's own user+system time (all its threads). A member
    whose start time no longer matches (pid reuse) is skipped.
    """
    own: dict[tuple[int, int | None], float] = {}
    if not sys.platform.startswith("linux"):
        return None, own
    total = 0
    seen = False
    for pid, start in identities:
        try:
            raw = (Path("/proc") / str(pid) / "stat").read_text()
            fields = raw[raw.rfind(")") + 2:].split()
            if start is not None and int(fields[19]) != start[0]:
                continue
            mine = int(fields[11]) + int(fields[12])
            total += mine + int(fields[13]) + int(fields[14])
            own[(pid, start[0] if start is not None else None)] = mine / TICKS_PER_SECOND
            seen = True
        except (OSError, ValueError, IndexError):
            continue
    return (total / TICKS_PER_SECOND if seen else None), own


def family_cpu_seconds(identities: Iterable[tuple[int, tuple[int, int] | None]]) -> float | None:
    """User+system time of live members plus children they reaped (Linux procfs)."""
    return member_cpu_seconds(identities)[0]


class CheckCpuMeter:
    """Monotone lower bounds of a check's CPU: its busiest single process and its whole tree."""

    def __init__(self, cgroup: str | None = None):
        self.cgroup = cgroup
        self.used = 0.0          # whole tree
        self.peak = 0.0          # busiest single process
        self._members: dict[tuple[int, int | None], float] = {}
        self._last_family: float | None = None

    def take_reading(self, identities: Iterable[tuple[int, tuple[int, int] | None]],
               accumulated_seconds: float = 0.0,
               process_peak_hint: float | None = None) -> tuple[float, float]:
        """Update from one sample; returns (tree CPU, busiest-process CPU)."""
        readings = [accumulated_seconds]
        exact = cgroup_cpu_seconds(self.cgroup)
        if exact is not None:
            readings.append(exact)
        family, own = member_cpu_seconds(identities)
        if family is not None:
            if self._last_family is not None:
                readings.append(min(family, self._last_family))
            self._last_family = family
        self.used = max(self.used, *readings)
        for member, seconds in own.items():
            if member in self._members or len(self._members) < _MAX_MEMBERS:
                self._members[member] = max(self._members.get(member, 0.0), seconds)
            self.peak = max(self.peak, seconds)
        if _usable(process_peak_hint):
            self.peak = max(self.peak, float(process_peak_hint))
        return self.used, self.peak

    def completed(self, process_peak_hint: float | None = None) -> tuple[float, float]:
        """(busiest-process CPU, tree CPU) of a finished execution, for the history.

        The per-process value is what sampling saw (the supervisor reads every member every
        few tens of milliseconds). With an exact cgroup total, CPU the tree used after the
        last watchdog sample may all belong to the busiest process, so it is added, capped at
        the total: a short run never reads below its real cost.
        """
        peak = max(self.peak, float(process_peak_hint) if _usable(process_peak_hint) else 0.0)
        tree = max(self.used, self._last_family or 0.0)
        exact = cgroup_cpu_seconds(self.cgroup)
        if exact is not None:
            unsampled = max(0.0, exact - self.used)
            tree = max(tree, exact)
            peak = max(peak, min(exact, peak + unsampled))
        return peak, max(tree, peak)


def _usable(value: object) -> bool:
    return type(value) in {int, float} and math.isfinite(value) and value >= 0


# ---------------------------------------------------------------------------
# Where the check was


_NODE_LINE = re.compile(r"^(\S+\.py::\S+)(.*)$")
_RESULT_WORD = re.compile(r"\b(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b")
_PROGRESS_LINE = re.compile(r"^([.FEsxX]+)\s*(\[\s*\d+%\])?\s*$")


def where_it_was(stdout: str) -> tuple[str | None, int | None]:
    """(last test started without a result, tests finished) from pytest's own output, if any."""
    last_started = None
    finished = 0
    progress_seen = False
    for line in stdout.splitlines()[-2000:]:
        stripped = line.rstrip()
        node = _NODE_LINE.match(stripped)
        if node is not None:
            if _RESULT_WORD.search(node.group(2)):
                last_started = None
                finished += 1
                progress_seen = True
            else:
                last_started = node.group(1)
            continue
        progress = _PROGRESS_LINE.match(stripped)
        if progress is not None:
            finished += len(progress.group(1))
            progress_seen = True
    if last_started is not None and len(last_started) > _MAX_LABEL_CHARS:
        last_started = last_started[:_MAX_LABEL_CHARS - 3] + "..."
    return last_started, (finished if progress_seen else None)


def _round(value: float | None) -> float | None:
    return round(value, 3) if value is not None else None


def bound_report(bound: CheckBound, *, trigger: str, cpu_seconds: float, now: float,
                 process_cpu_seconds: float = 0.0, stdout: str = "") -> dict[str, object]:
    last_test, finished = where_it_was(stdout or "")
    return {
        "trigger": trigger,
        "limit_cpu_seconds": round(bound.cpu_seconds, 3),
        "tree_limit_cpu_seconds": round(bound.tree_cpu_seconds, 3),
        "process_cpu_seconds": round(max(0.0, process_cpu_seconds), 3),
        "cpu_seconds": round(max(0.0, cpu_seconds, process_cpu_seconds), 3),
        "wall_seconds": round(max(0.0, now - bound.started_monotonic), 3),
        "basis": bound.basis,
        "prior_cpu_seconds": _round(bound.prior_cpu_seconds),
        "prior_wall_seconds": _round(bound.prior_wall_seconds),
        "check": bound.label,
        "last_test": last_test,
        "finished_tests": finished,
        "not_rerun": False,
        "remembered": False,
    }


def validate_bound(value: object) -> dict[str, object]:
    if not isinstance(value, Mapping) or set(value) != BOUND_FIELDS:
        raise ValueError("invalid check bound fields")
    if value["trigger"] not in _TRIGGERS or value["basis"] not in _BASES:
        raise ValueError("invalid check bound trigger or basis")
    for name in ("limit_cpu_seconds", "tree_limit_cpu_seconds", "process_cpu_seconds",
                 "cpu_seconds", "wall_seconds"):
        number = value[name]
        if type(number) not in {int, float} or not math.isfinite(number) or number < 0:
            raise ValueError("invalid check bound number")
    for name in ("prior_cpu_seconds", "prior_wall_seconds"):
        prior = value[name]
        if prior is not None and (type(prior) not in {int, float} or not math.isfinite(prior) or prior < 0):
            raise ValueError("invalid check bound prior")
    if not isinstance(value["check"], str) or len(value["check"]) > _MAX_LABEL_CHARS:
        raise ValueError("invalid check bound label")
    last = value["last_test"]
    if last is not None and (not isinstance(last, str) or len(last) > _MAX_LABEL_CHARS):
        raise ValueError("invalid check bound last test")
    finished = value["finished_tests"]
    if finished is not None and (type(finished) is not int or finished < 0):
        raise ValueError("invalid check bound finished count")
    if type(value["not_rerun"]) is not bool or type(value["remembered"]) is not bool:
        raise ValueError("invalid check bound rerun flags")
    return dict(value)


# ---------------------------------------------------------------------------
# What the model is told


def _seconds(value: float) -> str:
    return f"{value:.0f}" if value >= 10 else f"{value:.1f}"


def _rule(bound: Mapping[str, object]) -> str:
    basis = bound["basis"]
    if basis == "history":
        prior = bound.get("prior_cpu_seconds")
        seen = f" ({_seconds(float(prior))} s)" if prior is not None else ""
        return (f"{MULTIPLIER:g} times the CPU of the busiest process in this check's longest "
                f"earlier completed run{seen}, at least {FLOOR_CPU_SECONDS:g} s")
    if basis == "profile":
        return "the per-process CPU limit this run was configured with"
    if basis == "outer":
        return "the per-process CPU limit of the final check of the delivered work"
    return "the per-process CPU limit of a check that has not completed earlier in this run"


def describe_stop(stop: Mapping[str, object], *, selector: str | None = None) -> str:
    """The truthful "did not complete" text for a bound stop; one outcome for every caller."""
    bound = stop.get("bound")
    if not isinstance(bound, Mapping):
        raise ValueError("a bound stop needs its bound report")
    name = selector or str(bound.get("check") or "the check")
    tree = float(bound["cpu_seconds"])
    process = float(bound["process_cpu_seconds"])
    wall = float(bound["wall_seconds"])
    limit = float(bound["limit_cpu_seconds"])
    trigger = bound["trigger"]
    if trigger == TRIGGER_DEADLINE:
        head = (f"{STOP_PREFIX}{name} was stopped by the engine after {_seconds(wall)} s "
                f"({_seconds(process)} s of CPU in its busiest process) because the run reached "
                f"the time it must stop to deliver its result.")
    elif trigger == TRIGGER_TREE:
        head = (f"{STOP_PREFIX}{name} was stopped by the engine after {_seconds(tree)} s of CPU "
                f"across all its processes ({_seconds(wall)} s elapsed), the limit of "
                f"{TREE_FACTOR:g} times its per-process CPU limit of {_seconds(limit)} s "
                f"({_rule(bound)}).")
    else:
        head = (f"{STOP_PREFIX}{name} was stopped by the engine after {_seconds(process)} s of "
                f"CPU in one process ({_seconds(wall)} s elapsed), its per-process CPU limit of "
                f"{_seconds(limit)} s ({_rule(bound)}).")
    lines = [head + " The check has no pass or fail result: this is not a test failure."]
    prior_wall = bound.get("prior_wall_seconds")
    prior_cpu = bound.get("prior_cpu_seconds")
    if prior_wall is not None and prior_cpu is not None:
        lines.append(f"Earlier completed runs of the same check in this run used at most "
                     f"{float(prior_cpu):.1f} s of CPU in one process "
                     f"({float(prior_wall):.1f} s elapsed).")
    elif bound["basis"] != "outer":
        lines.append("The same check had not completed earlier in this run.")
    if bound.get("last_test"):
        lines.append(f"Test running when it was stopped: {bound['last_test']}")
    elif bound.get("finished_tests"):
        lines.append(f"Tests that reported a result before the stop: {bound['finished_tests']}.")
    if bound.get("not_rerun"):
        lines.append("Not executed again: the files are unchanged since it was stopped. "
                     "It runs again after a file changes.")
    elif bound.get("remembered"):
        lines.append("It is not re-run on unchanged files; it runs again after a file changes.")
    return "\n".join(lines)


def is_stop_text(text: object) -> bool:
    """True when model-facing text begins with an engine check stop.

    Only the first line counts: the engine writes it; check output that follows it cannot.
    """
    return stop_line(text) is not None


def stop_line(text: object) -> str | None:
    """The engine's one-line stop statement heading ``text``, or None."""
    if not isinstance(text, str):
        return None
    first = text.lstrip("\n").split("\n", 1)[0]
    # The progress watchdog and resource stops use incomplete_label's other
    # heading. Display recognition alone is never execution evidence.
    return first if first.startswith((STOP_PREFIX, "check incomplete: ")) else None


def is_bound_stop(stop: object) -> bool:
    return (isinstance(stop, Mapping) and stop.get("cause") == CAUSE
            and isinstance(stop.get("bound"), Mapping))


# ---------------------------------------------------------------------------
# Run-level records


def publish(name: str, *, journal: bool = True, **fields: object) -> None:
    """Engine-log (and, unless ``journal`` is False, journal) record; never raises or alters a result."""
    for sink in list(_RUN_LOG):
        try:
            sink(name, **fields)
        except Exception:  # noqa: BLE001 - diagnostics cannot change a verdict
            pass
    if not journal:
        return
    try:
        try:
            from .kernel_pilot import ACTIVE_RUNTIME
        except ImportError:
            from kernel_pilot import ACTIVE_RUNTIME
        runtime = ACTIVE_RUNTIME.get()
        journal = getattr(runtime, "journal", None)
        journal_emit = getattr(journal, "emit", None)
        if callable(journal_emit):
            journal_emit(name, producer=EVENT_PRODUCER,
                         event_schema=f"stateframe-{name.replace('_', '-')}/1", **fields)
    except Exception:  # noqa: BLE001 - diagnostics cannot change a verdict
        pass


def tail(text: str) -> str:
    return text[-_MAX_TAIL_CHARS:] if isinstance(text, str) else ""


__all__ = [
    "BOUND_FIELDS", "CAUSE", "CheckBound", "CheckCpuMeter", "FINISHED_EVENT", "FIRST_CPU_SECONDS",
    "FLOOR_CPU_SECONDS", "LEDGER", "MECHANISM_CPU", "MECHANISM_DEADLINE", "MULTIPLIER",
    "NOT_RERUN_EVENT", "OUTER_CPU_SECONDS", "STARTED_EVENT", "STOPPED_EVENT", "STOP_PREFIX",
    "StopMemo", "TREE_FACTOR", "TRIGGER_DEADLINE", "TRIGGER_PROCESS", "TRIGGER_TREE",
    "bound_report", "cgroup_cpu_seconds", "check_key", "check_label",
    "derive_bound", "describe_stop", "family_cpu_seconds", "install_run_log", "is_bound_stop",
    "is_stop_text", "member_cpu_seconds", "stop_line", "publish", "tree_digest", "use_outer_limits",
    "validate_bound", "where_it_was",
]
