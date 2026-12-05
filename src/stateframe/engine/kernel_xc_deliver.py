"""Schedule and deliver failure records from the executed product checks."""

from __future__ import annotations

import hashlib
import json
import ntpath
import posixpath
import re
import time
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Final

if __package__:
    from . import kernel_mg_slot
    from .kernel_mg_red_owner import _product_path, _test_path
    from .kernel_mg_text import byte_len, clip
else:
    import kernel_mg_slot
    from kernel_mg_red_owner import _product_path, _test_path
    from kernel_mg_text import byte_len, clip

MAX_BLOCK_BYTES: Final = 700
_MAX_OFFERS: Final = 3
_CHECK_ORDER: Final = {"load": 0, "smoke": 1}
_STATE_ATTR: Final = "_xc_tail"
_PATH_START = r"(?:/|(?![A-Za-z]+://)[A-Za-z]:[/\\]|\\\\)"
_QUOTED_PATH = rf"""(?P<quote>['"])(?P<quoted>{_PATH_START}[^\r\n]*?)(?P=quote)"""
_PATH_BODY = r"""[^\s'"(){}\[\],:;<>]+"""


def _relative_paths(text: str, root: Path | None) -> str:
    """Shorten absolute paths in diagnostic text without touching relative paths or URLs."""
    bare = _PATH_START + _PATH_BODY
    if root is not None and root.is_absolute() and any(char.isspace() for char in str(root)):
        # Match the known directory before tokenizing the bare path suffix.
        bare = rf"{re.escape(str(root))}[/\\]{_PATH_BODY}|{bare}"

    def replace(match: re.Match[str]) -> str:
        raw = match["quoted"] or match["bare"]
        if raw.startswith("/"):
            path = PurePosixPath(posixpath.normpath(raw))
        else:
            path = PureWindowsPath(ntpath.normpath(raw))
        base = type(path)(root) if root is not None else None
        display = path.relative_to(base).as_posix() if base and path.is_relative_to(base) else path.name or "."
        quote = match["quote"] or ""
        return f"{quote}{display}{quote}"

    return re.sub(rf"{_QUOTED_PATH}|(?<![\w./\\:])(?P<bare>{bare})", replace, text)


def _is_test_path(path: Path) -> bool:
    return _test_path(path) or any(part.lower() in {"__tests__", "_witness"} for part in path.parts)


def _field(failure: dict[str, object], name: str) -> str:
    value = failure[name]
    if not isinstance(value, str):
        raise TypeError(f"invalid XC {name}")
    return value


def _location(failure: dict[str, object]) -> tuple[str, str, int]:
    check = _field(failure, "check")
    module = _field(failure, "module")
    line = failure["line"]
    path = Path(module)
    if (check not in _CHECK_ORDER or not path.parts or path.is_absolute() or ".." in path.parts
            or module.splitlines() != [module] or _is_test_path(path)
            or type(line) is not int or line < 1):
        raise ValueError("invalid XC product location")
    return check, module, line


def render(failure: dict[str, object], *, root: Path | None = None) -> tuple[str, str, str, str]:
    """Render the receipt, keeping the owner line when the surrounding span needs fitting."""
    check, module, line = _location(failure)
    kind = _field(failure, "kind")
    selector = " ".join(_relative_paths(_field(failure, "selector"), root).splitlines())
    observed = " ".join(_relative_paths(_field(failure, "observed"), root).splitlines())
    signature = _field(failure, "signature")
    if kind == "XC_ERROR" or kind.splitlines() != [kind] or not selector or not signature:
        raise ValueError("invalid XC evidence")

    # The span convention includes up to two preceding lines. A span shorter
    # than that plus the owner line ends at the owner.
    source = _relative_paths(_field(failure, "span"), root).removesuffix("\n").split("\n", 6)
    if len(source) > 6:
        raise ValueError("XC owner span exceeds six lines")
    owner = min(2, line - 1, len(source) - 1)
    start = line - owner
    marker = f"[EXECUTED RED {check} {module}:{line}]"
    identity = marker, "xc:" + signature, signature

    def block_for(first: int, excerpt: list[str], exercised: str, detail: str) -> str:
        last = first + len(excerpt) - 1
        indented = "\n".join("    " + text for text in excerpt)
        return (
            f"{marker}\nExercised: {exercised}\nObserved: {kind}: {detail}\n"
            f"Owner ({module} lines {start + first}-{start + last}):\n{indented}\n"
            f"Expected: {exercised} runs without {kind}."
        )

    for size in range(len(source), 0, -1):
        # Try the widest contiguous windows that still contain the owner line.
        for first in range(max(0, owner - size + 1), min(owner, len(source) - size) + 1):
            block = block_for(first, source[first:first + size], selector, observed)
            if byte_len(block) <= MAX_BLOCK_BYTES:
                return block, *identity

    # Only shorten individual fields after exhausting whole-line fitting.
    room = MAX_BLOCK_BYTES - byte_len(block_for(owner, [""], "", ""))
    if room < 8:
        raise ValueError("XC location and kind exceed the block budget")
    selector = clip(selector, room // 4)
    room -= 2 * byte_len(selector)
    observed = clip(observed, max(room // 2, room - byte_len(source[owner])))
    excerpt = clip(source[owner], room - byte_len(observed))
    return block_for(owner, [excerpt], selector, observed), *identity


class Tail:
    """Per-run trigger and offer history. The caller supplies the product digest."""

    def __init__(self) -> None:
        self._revision: str | None = None
        self._fired: set[tuple[str | None, str]] = set()
        self._offered: set[str] = set()
        self._green_turns: dict[str | None, int] = {}
        self._done_turn: int | None = None
        self._product_write_pending = False
        self._last_product_write: int | None = None
        self._test_write_pending = False

    @property
    def revision(self) -> str | None:
        return self._revision

    @revision.setter
    def revision(self, digest: str | None) -> None:
        """Bind a capture before reporting its test or done events."""
        if digest != self._revision:
            self._revision = digest
            self._done_turn = None
            self._test_write_pending = False

    def on_product_write(self, path: str, *, turn: int | None = None) -> None:
        """Record an applied write, including a possible tests-only edit."""
        if _is_test_path(Path(path)):
            self._test_write_pending |= bool(self._green_turns)
        else:
            self._last_product_write = turn
            self._product_write_pending = turn is None
            self._test_write_pending = False

    def on_test_result(self, passed: bool, covered_all_visible: bool, turn: int) -> None:
        if passed and covered_all_visible:
            self._green_turns.setdefault(self._revision, turn)

    def on_done(self, turn: int) -> None:
        if self._done_turn is None:
            self._done_turn = turn

    def due(self, turn: int, capture_changed: bool) -> str | None:
        """Consume the highest-priority eligible trigger for this product revision."""
        if self._product_write_pending:
            # Without a write turn, the changed boundary is the edit turn.
            # An already stable boundary follows the edit.
            self._last_product_write = turn if capture_changed else turn - 1
            self._product_write_pending = False
        if self._last_product_write == turn:
            self._test_write_pending = False

        idle_after_write = (self._last_product_write is not None
                            and turn > self._last_product_write and not capture_changed)
        green_turn = self._green_turns.get(self._revision)
        for name, eligible in (
            ("first_green", green_turn is not None and green_turn <= turn),
            ("dead_tail", self._test_write_pending or idle_after_write),
            ("done", self._done_turn is not None and self._done_turn <= turn),
        ):
            key = (self._revision, name)
            if eligible and key not in self._fired:
                self._fired.add(key)
                if name == "dead_tail":
                    self._test_write_pending = False
                return name
        return None


def tail(measurement: object) -> Tail:
    """Return the state attached to this run's measurement."""
    state: Tail | None = getattr(measurement, _STATE_ATTR, None)
    if state is None:
        state = Tail()
        setattr(measurement, _STATE_ATTR, state)
    return state


class RunChecks:
    """Bind tail events to the same product revision before offering wire evidence."""

    def __init__(self, measurement, root: Path, row: Mapping[str, object], *, load: bool, smoke: bool) -> None:
        from kernel_named_layer_coverage import snapshot_workspace

        self.root = root
        self.measurement = measurement
        self.load = load
        self.smoke = smoke
        self.baseline = snapshot_workspace(root)
        self.state = tail(measurement)
        self._previous = self._bind(self.baseline)
        originals = row.get("original_test_hashes") or row.get("original_test_paths") or ()
        if not isinstance(originals, (Mapping, list, tuple, set, frozenset)):
            originals = ()
        self.visible_tests = tuple(sorted(
            path for path in originals if isinstance(path, str) and _is_visible_test(path)))
        # The shipped mode prepares the untouched baseline for its first
        # request. An explicit override can leave that work to XC.
        if load and getattr(measurement, "stateframe_ship_tree_smoke_mode", "off") != "on":
            try:
                measurement.ship_tree_smoke()
            except Exception:  # noqa: BLE001 - keep later checks eligible after baseline preparation fails
                kernel_mg_slot._emit(measurement, "xc_check_error", trigger="baseline", check="load",
                                     reason="import baseline preparation failed")

    def _bind(self, snapshot: dict[str, str | None]) -> str:
        revision = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
        self.state.revision = revision
        return revision

    def _snapshot(self) -> dict[str, str | None]:
        from kernel_named_layer_coverage import snapshot_workspace

        return snapshot_workspace(self.root)

    def on_product_write(self, path: str, turn: int) -> None:
        self.state.on_product_write(path, turn=turn)

    def on_test_result(self, passed: bool, covered_all_visible: bool, turn: int) -> None:
        if passed and covered_all_visible:
            self._bind(self._snapshot())
        self.state.on_test_result(passed, covered_all_visible, turn)

    def on_done(self, turn: int) -> None:
        self._bind(self._snapshot())
        self.state.on_done(turn)

    def offer_due(self, turn: int) -> None:
        snapshot = self._snapshot()
        revision = self._bind(snapshot)
        capture_changed = revision != self._previous
        self._previous = revision
        if capture_changed:
            # Shell and other reconciled effects can write without an edit
            # or file_create action. Their change is visible at this boundary.
            self.state.on_product_write("", turn=turn - 1)
        trigger = self.state.due(turn, capture_changed)
        if trigger is None:
            return
        changed = [path for path, digest in sorted(snapshot.items())
                   if digest is not None and digest != self.baseline.get(path)
                   and path not in self.visible_tests and _product_path(Path(path))]
        if not changed:
            return
        failures = []
        if self.load:
            failures.extend(self._run_check(trigger, "load", lambda: self._load_changed(changed)))
        if self.smoke:
            from kernel_xc_smoke import check as smoke_check

            failures.extend(self._run_check(trigger, "smoke", lambda: smoke_check(
                self.root, changed, self.visible_tests)))
        deliver(self.measurement, failures, root=self.root)

    def _load_changed(self, changed: list[str]) -> list[dict]:
        from kernel_xc_load import check

        # Include reconciled writes in the runtime scope shared with completion.
        touched = self.measurement._ship_tree_touched
        touched.extend(path for path in changed if path not in touched)
        return check(self.root, changed, ship_tree_smoke=self.measurement.ship_tree_smoke)

    def _run_check(self, trigger: str, name: str, check: Callable[[], list[dict]]) -> list[dict]:
        started = time.monotonic()
        try:
            failures = check()
            if name == "smoke":
                failures = [
                    {**row, "observed": _relative_paths(observed, self.root)}
                    if isinstance(row, dict) and isinstance(observed := row.get("observed"), str) else row
                    for row in failures
                ]
            error = next((row for row in failures if row.get("kind") == "XC_ERROR"), None)
            if error is not None:
                # Loud, but partial evidence the check did complete stays deliverable.
                kernel_mg_slot._emit(self.measurement, "xc_check_error", trigger=trigger, check=name,
                                     reason=error["reason"])
                return [row for row in failures if row.get("kind") != "XC_ERROR"]
        except Exception:  # noqa: BLE001 - one check cannot prevent the other
            kernel_mg_slot._emit(self.measurement, "xc_check_error", trigger=trigger, check=name,
                                 reason="check execution failed")
            return []
        kernel_mg_slot._emit(self.measurement, "xc_check_ran", trigger=trigger, check=name,
                             failures=len(failures), seconds=time.monotonic() - started)
        return failures


def _is_visible_test(value: str) -> bool:
    from kernel_named_layer_coverage import _FORBIDDEN_PARTS

    path = Path(value)
    return (path.suffix == ".py" and not path.is_absolute()
            and not any(part.startswith(".") or part.lower() in _FORBIDDEN_PARTS
                        or part.lower() in {"_witness", "hidden", "backups"} for part in path.parts))


def deliver(measurement: object, failures: list[dict[str, object]], *, root: Path | None = None) -> int:
    """Offer up to three new signatures, leaving wire admission to the slot."""
    if not failures:
        return 0
    try:
        state = tail(measurement)
    except Exception:  # noqa: BLE001 - advisory evidence must fail open
        return 0

    candidates = []
    for failure in failures:
        try:
            check, module, line = _location(failure)
        except (KeyError, TypeError, ValueError):
            continue
        candidates.append((_CHECK_ORDER[check], module, line, failure))

    offered = attempts = 0
    for _, module, _, failure in sorted(candidates, key=lambda item: item[:3]):
        if attempts == _MAX_OFFERS:
            break
        try:
            signature = _field(failure, "signature")
            if signature in state._offered:
                continue
            block, marker, node_key, node_hash = render(failure, root=root)
            check = _field(failure, "check")
            kind = _field(failure, "kind")
            # A slot error could occur after enqueueing. Never repeat the offer.
            state._offered.add(signature)
            attempts += 1
            kernel_mg_slot.offer(name="xc_" + check, block=block, marker=marker, priority=2,
                                 node_key=node_key, node_hash=node_hash, measurement=measurement)
            offered += 1
            kernel_mg_slot._emit(measurement, "xc_red_offered", signature=signature, check=check,
                                 failure_kind=kind, module=module, bytes=byte_len(block))
        except Exception:  # noqa: BLE001, S112 - one bad record or offer must allow later evidence
            continue
    return offered
