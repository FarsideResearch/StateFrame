"""Stop a run cleanly once a long stretch of main requests has moved nothing.

Rule (fixed, not tuned): at the boundary before main request ``r`` the run stops when the previous
``N`` main requests (default 40) had BOTH

* no product change: the product-state hash is the one the candidate capture records, the SHA-256 of
  every workspace file except the cache directories and private witness files, and
* no new red: no public check, auto-verify, witness or TestMaker clause went red that was not red
  at the previous boundary.

The engine delivers the live workspace at the stop; nothing here picks a best state. A workspace with
no checks has no red signal, so only product changes can hold the window open. With no change at all
the run stops after ``N`` requests.

Green gate: while a public check has run and its latest run is red, and the checks have never all
been green, every boundary is a fresh baseline. A run still building toward its first pass is never
cut: a frozen red set before green is the model working, not a plateau. The first all-green check
state arms the window for good; a later red does not disarm it. A workspace where no check has run
counts as before (product changes alone hold the window open).

The stop reuses the existing ``stalled`` terminal. Side work: a stop is deferred while TestMaker generation or witness authoring is still pending
(see kernel_side_work). The window keeps its state, so the stop fires at the first boundary after
that work resolves, and a ``plateau_stop_deferred`` event records each change of the pending set.

A plateau marks the runtime first so the
hard-budget-only policy keeps the outcome instead of turning it into an advisory.

State is plain data in the journal. Every main response records its running count on its
``response_received`` event, and a product or red change records ``plateau_window``; a reopened
journal rebuilds both. Observation failures fail open: an unreadable workspace never stops a run.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

MODE_ENV = "STATEFRAME_PLATEAU_STOP"
WINDOW_ENV = "STATEFRAME_PLATEAU_STOP_WINDOW"
DEFAULT_WINDOW = 40
WINDOW_RANGE = (1, 1000)

SOURCE_KEY = "plateau_main_requests"
STOP_EVENT = "plateau_stop"
WINDOW_EVENT = "plateau_window"
ERROR_EVENT = "plateau_stop_error"
DEFERRED_EVENT = "plateau_stop_deferred"
PRODUCER = "kernel_plateau_stop"
STOP_OUTCOME = "stalled"
TERMINAL_REASON_CODE = "PLATEAU_STOP"
PLATEAU_FLAG = "_plateau_stopped"

# Same exclusions as the candidate capture (kernel_bridge_evidence.capture_candidate).
IGNORED_DIRECTORIES = frozenset({"__pycache__", ".pytest_cache", ".test-tmp"})
# A file touched this recently can be rewritten inside the filesystem's timestamp granularity,
# so a cached digest is only trusted once the file is older than this.
_RACY_NS = 2_000_000_000
_MAX_REDS = 512
_MAX_ID_CHARS = 240
_STATE_ATTR = "_plateau_main_requests_state"
_WINDOW_ATTR = "_plateau_window_state"
_ERROR_ATTR = "_plateau_error_reported"
_DEFERRED_ATTR = "_plateau_deferred_pending"
_DIGEST_CACHE_ATTR = "_plateau_digest_cache"

_VISIBLE_SOURCE = "visible_regression"
_RED_OUTCOME = "BEHAVIOR_FAIL"
_GREEN_OUTCOME = "PASS"


def mode() -> str:
    value = str(os.environ.get(MODE_ENV, "off") or "off").strip().lower()
    if value not in {"off", "on"}:
        raise ValueError(f"{MODE_ENV} must be off or on")
    return value


def enabled() -> bool:
    return mode() == "on"


def window_size() -> int:
    raw = os.environ.get(WINDOW_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_WINDOW
    text = raw.strip()
    low, high = WINDOW_RANGE
    if not (text.isascii() and text.isdecimal()) or not low <= int(text) <= high:
        raise ValueError(f"{WINDOW_ENV} must be a whole number from {low} to {high}")
    return int(text)


def _valid_count(value: object) -> bool:
    return type(value) is int and value >= 0


class PlateauWindow:
    """Pure window logic over (main requests completed, product hash, red ids) observations."""

    def __init__(self, window: int = DEFAULT_WINDOW) -> None:
        if type(window) is not int or window < 1:
            raise ValueError("plateau window must be a positive whole number")
        self.window = window
        self.requests: int | None = None
        self.product_hash = ""
        self.reds: frozenset[str] = frozenset()
        self.last_product_change_req = 0
        self.last_new_red_req = 0
        self.armed = False

    def observe(self, requests: int, product_hash: str, reds: Iterable[str],
                green: bool | None = True) -> dict[str, int] | None:
        """Record the state seen after ``requests`` main requests; return stop fields or None.

        The first observation is the baseline, wherever it lands. An observation at or before one
        already seen changes nothing, so a repeated loop boundary is harmless.

        ``green`` is the public-check state: True all green, False some check red, None no check
        has run. True arms the window for good. False before arming makes this observation a fresh
        baseline, so nothing stops before the first visible green.
        """
        current = frozenset(reds)
        if self.requests is not None and requests <= self.requests:
            return None
        if not self.armed and green is False:
            self.requests = requests
            self.product_hash, self.reds = product_hash, current
            self.last_product_change_req = self.last_new_red_req = requests
            return None
        if green is True and not self.armed:
            self.armed = True
            if self.requests is not None:
                # The window starts at the first visible green, not at an earlier baseline.
                self.last_product_change_req = max(self.last_product_change_req, requests)
        if self.requests is None:
            self.requests = requests
            self.product_hash, self.reds = product_hash, current
            self.last_product_change_req = self.last_new_red_req = requests
        elif requests <= self.requests:
            return None
        else:
            self.requests = requests
            if product_hash != self.product_hash:
                self.product_hash = product_hash
                self.last_product_change_req = requests
            if current - self.reds:
                self.last_new_red_req = requests
            self.reds = current
        quiet_since = max(self.last_product_change_req, self.last_new_red_req)
        if requests - quiet_since < self.window:
            return None
        return {"request_index": requests + 1,
                "last_product_change_req": self.last_product_change_req,
                "last_new_red_req": self.last_new_red_req,
                "n_window": self.window}

    def snapshot(self) -> dict[str, Any]:
        return {"window": self.window, "armed": self.armed,
                "requests": self.requests, "product_hash": self.product_hash,
                "reds": sorted(self.reds)[:_MAX_REDS],
                "last_product_change_req": self.last_product_change_req,
                "last_new_red_req": self.last_new_red_req}

    @classmethod
    def from_snapshot(cls, value: object) -> PlateauWindow | None:
        if not isinstance(value, Mapping):
            return None
        window, requests = value.get("window"), value.get("requests")
        changed, red = value.get("last_product_change_req"), value.get("last_new_red_req")
        reds, product = value.get("reds"), value.get("product_hash")
        if (type(window) is not int or window < 1 or not _valid_count(changed)
                or not _valid_count(red) or not isinstance(product, str)
                or not (requests is None or _valid_count(requests))
                or not isinstance(reds, list) or len(reds) > _MAX_REDS
                or any(not isinstance(item, str) for item in reds)
                or not isinstance(value.get("armed", True), bool)):
            return None
        restored = cls(window)
        restored.requests, restored.product_hash = requests, product
        restored.reds = frozenset(reds)
        restored.last_product_change_req, restored.last_new_red_req = changed, red
        # A snapshot written before the green gate existed came from an armed window.
        restored.armed = value.get("armed", True)
        return restored


# --- product-state hash ------------------------------------------------------------------------

def _file_digest(path: Path, stat: os.stat_result, cache: dict[str, tuple[int, int, str]],
                 key: str, now_ns: int) -> str:
    cached = cache.get(key)
    if (cached is not None and cached[0] == stat.st_size and cached[1] == stat.st_mtime_ns
            and now_ns - stat.st_mtime_ns > _RACY_NS):
        return cached[2]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    cache[key] = (stat.st_size, stat.st_mtime_ns, digest)
    return digest


def file_hashes(root: str | Path, *, private_witnesses: Mapping[str, str | None] | None = None,
                cache: dict[str, tuple[int, int, str]] | None = None) -> dict[str, str]:
    """Relative path to SHA-256 for the files the candidate capture records as the product."""
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(str(base))
    memo = cache if cache is not None else {}
    now_ns = time.time_ns()
    found: dict[str, str] = {}
    for directory, names, files in os.walk(base):
        names[:] = sorted(name for name in names if name not in IGNORED_DIRECTORIES)
        for name in sorted(files):
            path = Path(directory) / name
            relative = path.relative_to(base).as_posix()
            if path.is_symlink():
                # The capture refuses links; a changed link target still has to move the hash.
                found[relative] = hashlib.sha256(("link:" + os.readlink(path)).encode()).hexdigest()
                continue
            digest = _file_digest(path, path.stat(), memo, relative, now_ns)
            if private_witnesses and private_witnesses.get(relative) == digest:
                continue
            found[relative] = digest
    return found


def product_hash(root: str | Path, *, private_witnesses: Mapping[str, str | None] | None = None,
                 cache: dict[str, tuple[int, int, str]] | None = None) -> str:
    rows = file_hashes(root, private_witnesses=private_witnesses, cache=cache)
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# --- red signals -------------------------------------------------------------------------------

def _selector_key(row: Mapping[str, object]) -> str:
    for name in ("selector", "selector_scope", "command"):
        value = row.get(name)
        if isinstance(value, (list, tuple)):
            value = ",".join(sorted(str(item) for item in value if str(item).strip()))
        if isinstance(value, str) and value.strip():
            return value.strip()[:_MAX_ID_CHARS]
    return "unknown"


def _check_state(row: Mapping[str, object]) -> bool | None:
    """True for a failed execution, False for a passed one, None when nothing executed."""
    outcome = row.get("outcome")
    if isinstance(outcome, str) and outcome.strip():
        value = outcome.strip().upper()
        return True if value == _RED_OUTCOME else False if value == _GREEN_OUTCOME else None
    code = row.get("exit_code")
    return None if type(code) is not int else code != 0


def _red_checks(runtime: object) -> set[str]:
    latest: dict[str, bool] = {}
    for row in getattr(runtime, "test_receipts", ()) or ():
        if not isinstance(row, Mapping):
            continue
        state = _check_state(row)
        if state is not None:
            latest[_selector_key(row)] = state
    return {f"check:{key}" for key, red in latest.items() if red}


def checks_green(runtime: object) -> bool | None:
    """None when no public check has run; else True when none is red on its latest run."""
    latest: dict[str, bool] = {}
    for row in getattr(runtime, "test_receipts", ()) or ():
        if isinstance(row, Mapping):
            state = _check_state(row)
            if state is not None:
                latest[_selector_key(row)] = state
    if not latest:
        return None
    return not any(latest.values())


def _red_witnesses(runtime: object) -> set[str]:
    from kernel_witness_execution import current_verdicts, may_refuse_done

    return {f"witness:{row.obligation_id}:{row.node_id}"[:_MAX_ID_CHARS]
            for row in current_verdicts(runtime) if row.outcome == "product_red" and may_refuse_done(row)}


def red_ids(runtime: object) -> frozenset[str]:
    """Open reds now: failing public/auto-verify checks plus product-red witnesses and clauses."""
    return frozenset(_red_checks(runtime) | _red_witnesses(runtime))


# --- main request count ------------------------------------------------------------------------

def _primary(capture: object) -> bool:
    from kernel_request_kind import PRIMARY

    return getattr(capture, "request_kind", None) == PRIMARY


def main_requests(journal: object) -> int:
    """Main responses seen so far; a reopened journal rebuilds the count from its records."""
    if not hasattr(journal, _STATE_ATTR):
        found = 0
        records = getattr(journal, "cached_records", None)
        if callable(records):
            for event in reversed(records()):
                count = event.get(SOURCE_KEY) if event.get("kind") == "response_received" else None
                if _valid_count(count):
                    found = count
                    break
        try:
            setattr(journal, _STATE_ATTR, found)
        except (AttributeError, TypeError):
            return found
    return getattr(journal, _STATE_ATTR)


def response_source(capture: object, response: object) -> int | None:
    """The running main-request count to record on a main response, or None for side calls and off."""
    if not enabled() or not _primary(capture):
        return None
    return main_requests(getattr(capture, "journal", None)) + 1


def remember(journal: object, event: Mapping[str, object]) -> None:
    count = event.get(SOURCE_KEY)
    if _valid_count(count):
        try:
            setattr(journal, _STATE_ATTR, count)
        except (AttributeError, TypeError):
            pass


# --- the loop gate -----------------------------------------------------------------------------

def _window_for(journal: object) -> PlateauWindow:
    """The live window; a reopened journal restores the latest recorded one when it matches the setting."""
    existing = getattr(journal, _WINDOW_ATTR, None)
    if isinstance(existing, PlateauWindow):
        return existing
    size = window_size()
    restored: PlateauWindow | None = None
    records = getattr(journal, "cached_records", None)
    if callable(records):
        for event in reversed(records()):
            if event.get("kind") == WINDOW_EVENT:
                restored = PlateauWindow.from_snapshot(event.get("state"))
                break
    window = restored if restored is not None and restored.window == size else PlateauWindow(size)
    try:
        setattr(journal, _WINDOW_ATTR, window)
    except (AttributeError, TypeError):
        pass
    return window


def _private_witnesses(runtime: object) -> Mapping[str, str | None] | None:
    if not getattr(runtime, "_blind_witness_state", None):
        return None
    from kernel_blind_witness import witness_product_ownership

    return witness_product_ownership(runtime) or None


def _report_error(runtime: object, error: Exception) -> None:
    journal = getattr(runtime, "journal", None)
    if getattr(journal, _ERROR_ATTR, False):
        return
    try:
        setattr(journal, _ERROR_ATTR, True)
    except (AttributeError, TypeError):
        pass
    emit = getattr(journal, "emit", None)
    if callable(emit):
        emit(ERROR_EVENT, producer=PRODUCER, error_type=type(error).__name__, dispatch=False)


def check(runtime: object, root: str | Path) -> bool:
    """Evaluate the window at a loop boundary; True means the run was stopped here.

    Cheap when nothing changed: the digests of untouched files come from a stat-keyed cache.
    """
    if not enabled():
        return False
    from kernel_done_acceptance import done_accepted

    if getattr(runtime, "system_outcome", None) is not None or done_accepted(runtime):
        return False
    journal = getattr(runtime, "journal", None)
    try:
        window = _window_for(journal)
        count = main_requests(journal)
        if window.requests is not None and count <= window.requests:
            return False
        cache = getattr(journal, _DIGEST_CACHE_ATTR, None)
        if cache is None:
            cache = {}
            try:
                setattr(journal, _DIGEST_CACHE_ATTR, cache)
            except (AttributeError, TypeError):
                pass
        before = (window.product_hash, window.reds, window.requests, window.armed)
        product = product_hash(root, private_witnesses=_private_witnesses(runtime), cache=cache)
        stop = window.observe(count, product, red_ids(runtime), checks_green(runtime))
    except Exception as error:  # noqa: BLE001 - an unreadable signal never ends a run
        _report_error(runtime, error)
        return False
    emit = getattr(journal, "emit", None)
    first = before[2] is None
    if callable(emit) and (first or (before[0], before[1], before[3])
                           != (window.product_hash, window.reds, window.armed)):
        emit(WINDOW_EVENT, producer=PRODUCER, state=window.snapshot(), dispatch=False)
    if stop is None:
        return False
    # Side work the stop would cut (TestMaker clauses, witness authoring) is still in flight: let it
    # land, and the unchanged window fires at the first boundary after it resolves.
    from kernel_side_work import pending_side_work

    try:
        pending = pending_side_work(runtime, lambda error: _report_error(runtime, error))
    except Exception as error:  # noqa: BLE001 - a broken reader never holds a run open
        _report_error(runtime, error)
        pending = ()
    if pending:
        if getattr(journal, _DEFERRED_ATTR, None) != pending:
            try:
                setattr(journal, _DEFERRED_ATTR, pending)
            except (AttributeError, TypeError):
                pass
            if callable(emit):
                emit(DEFERRED_EVENT, producer=PRODUCER, dispatch=False,
                     pending=list(pending), request_index=stop["request_index"])
        return False
    # Mark the runtime first: the hard-budget-only policy keeps a stalled outcome only for a plateau.
    setattr(runtime, PLATEAU_FLAG, True)
    runtime.system_outcome = STOP_OUTCOME
    if callable(emit):
        emit(STOP_EVENT, producer=PRODUCER, dispatch=False, **stop)
    return True


def terminal_reason(runtime: object, *, stopped_here: bool) -> str | None:
    """Only the invocation that took the plateau boundary may label its stalled terminal."""
    if (stopped_here is True and getattr(runtime, PLATEAU_FLAG, False) is True
            and getattr(runtime, "system_outcome", None) == STOP_OUTCOME):
        return TERMINAL_REASON_CODE
    return None


__all__ = [
    "DEFAULT_WINDOW", "DEFERRED_EVENT", "ERROR_EVENT", "MODE_ENV", "PLATEAU_FLAG", "PlateauWindow", "SOURCE_KEY",
    "STOP_EVENT", "TERMINAL_REASON_CODE", "WINDOW_ENV", "WINDOW_EVENT", "WINDOW_RANGE", "check", "checks_green", "enabled",
    "file_hashes", "main_requests", "mode", "product_hash", "red_ids", "remember",
    "response_source", "terminal_reason", "window_size",
]
