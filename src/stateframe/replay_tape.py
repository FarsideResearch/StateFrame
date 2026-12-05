"""The recorded model responses of an interrupted run, replayed to resume it (stdlib only).

``stateframe resume`` restarts the same engine with the same settings on the same run directory. For
the requests the interrupted attempt already completed, replay uses the recorded response or witness
author transport failure instead of asking the model again. The engine therefore
re-executes exactly the actions it took before, on a fresh copy of the start state, and every part of
its state (the typed StateFrame, receipts, journal) is rebuilt by the engine itself. After the last
recorded response the run continues live.

A recorded response is served only while the engine's new request matches the recorded request byte
for byte.
A resume that continues under another model NAME (``stateframe resume --model``: the same weights served
under a different name) also compares with the request's leading top-level ``model`` value set back to
the recorded one; that field and nothing else.
A completed exchange mismatch refuses replay before its recorded outcome can be used. Each request
that was in flight when the attempt stopped is checked separately. If a request differs, the
unanswered records are discarded and the rebuilt request is sent live.

Imported by the runner as ``stateframe.replay_tape`` and by the engine child by file path.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path

try:
    from .engine.kernel_stable_wire_record import validate_reserves_record
    from .state_dirs import wire_stem
except ImportError:  # engine child imports this module by path
    from engine.kernel_stable_wire_record import validate_reserves_record
    from state_dirs import wire_stem

SCHEMA = "stateframe-resume/1"
_MODEL_FIELD = b'{"model": '


class TapeError(ValueError):
    """The recorded sends of a run cannot be trusted as a replay tape."""


@dataclass(frozen=True)
class RecordedAuthorFailure:
    """A physical author send ended in a transport error before the wave retried."""

    details: dict[str, object]
    retry_ready: bool | None


def _author_record(stem: Path, request: bytes | None) -> dict[str, object] | None:
    path = stem.with_suffix(".witness-author.json")
    if path.is_symlink():
        raise TapeError(f"wire/{path.name} is a symlink")
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_bytes())
    except (ValueError, OSError) as error:
        raise TapeError(f"wire/{path.name} is not a valid witness author record") from error
    if (not isinstance(record, dict)
            or record.keys() != {"step", "submission", "attempt", "request_sha256"}
            or any(type(record[field]) is not int or record[field] < 0
                   for field in ("step", "submission", "attempt"))
            or record["attempt"] < 1
            or not isinstance(record["request_sha256"], str)
            or re.fullmatch(r"[0-9a-f]{64}", record["request_sha256"]) is None
            or (request is not None and record["request_sha256"] != hashlib.sha256(request).hexdigest())):
        raise TapeError(f"wire/{path.name} does not bind the witness author request")
    return record


def _same_author_round(first: dict[str, object], second: dict[str, object] | None) -> bool:
    return (second is not None and first["step"] == second["step"]
            and first["attempt"] == second["attempt"] and first["submission"] < second["submission"])


def _read_author_failure(path: Path, expected_sha256: str | None = None) -> tuple[bytes, dict[str, object]]:
    if path.is_symlink():
        raise TapeError(f"wire/{path.name} is a symlink")
    try:
        raw = path.read_bytes()
        failure = json.loads(raw)
    except (OSError, ValueError) as error:
        raise TapeError(f"wire/{path.name} is not a valid witness transport failure") from error
    if (not isinstance(failure, dict)
            or failure.keys() != {"error_type", "http_status", "relay_error", "server_error",
                                  "pre_response_failure", "response_bytes_received", "retry_after_s"}
            or not isinstance(failure["error_type"], str) or not failure["error_type"].isidentifier()
            or any(failure[field] is not None and not isinstance(failure[field], str)
                   for field in ("relay_error", "server_error"))
            or any(type(failure[field]) is not bool
                   for field in ("pre_response_failure", "response_bytes_received"))
            or (failure["http_status"] is not None and
                (type(failure["http_status"]) is not int or not 100 <= failure["http_status"] <= 599))
            or (failure["retry_after_s"] is not None and
                (type(failure["retry_after_s"]) is not float or not 0 <= failure["retry_after_s"] < math.inf))
            or (expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256)):
        raise TapeError(f"wire/{path.name} has invalid or changed witness transport failure metadata")
    return raw, failure


def _author_retry_ready(stem: Path) -> bool | None:
    path = stem.with_suffix(".witness-author-retry.json")
    if path.is_symlink():
        raise TapeError(f"wire/{path.name} is a symlink")
    if not path.exists():
        return None
    try:
        ready = json.loads(path.read_bytes())
    except (OSError, ValueError) as error:
        raise TapeError(f"wire/{path.name} is not a valid witness retry decision") from error
    if type(ready) is not bool:
        raise TapeError(f"wire/{path.name} is not a valid witness retry decision")
    return ready


def _stable_wire_record(stem: Path, send_record: dict | None = None) -> dict[str, object]:
    """The durable pre-transport sidecar also covers interrupted pending sends."""
    path = stem.with_suffix(".stable-wire.json")
    try:
        durable = validate_reserves_record(json.loads(path.read_bytes())) if path.is_file() else None
        completed = validate_reserves_record((send_record or {}).get("stable_wire_reserves"))
        if durable is not None and completed is not None and durable != completed:
            raise ValueError("stable wire records differ")
    except (ValueError, OSError) as error:
        raise TapeError("invalid stable wire reserves tape record") from error
    record = durable if durable is not None else completed
    return {"stable_wire_reserves": record} if record is not None else {}


def numbered_wire_files(wire_dir: Path, suffix: str) -> list[tuple[int, Path]]:
    """Wire files in numeric order, accepting the recorder's minimum four-digit width."""
    if not wire_dir.is_dir():
        return []
    pattern = re.compile(r"([0-9]{4,})" + re.escape(suffix))
    files: list[tuple[int, Path]] = []
    for path in wire_dir.glob(f"*{suffix}"):
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        send = int(match.group(1))
        if path.name != f"{send:04d}{suffix}":
            continue
        files.append((send, path))
    files.sort(key=lambda item: item[0])
    return files


REFUSAL_FILE = "checkpoint-refused.json"


class CheckpointUnfaithful(BaseException):
    """A checkpoint-restored engine rebuilt a request that differs from the recorded one.

    Raised before that request is sent, so nothing live happens on a wrong state; the runner then
    falls back to replay resume from the start of the run. A BaseException, like KeyboardInterrupt,
    so no engine transport handler can mistake it for a retryable send failure.
    """


class ReplayUnfaithful(BaseException):
    """A full replay rebuilt a completed request differently; refuse before a live send."""


_TEXT_RUN_ID = re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])")
_TEXT_DURATION = re.compile(r" in [0-9]+(?:\.[0-9]+)?s(?: \(\d+:\d\d:\d\d\))?")
# A Python object's memory address in a repr ("<MonkeyPatch object at 0x106cd7360>"), printed in tracebacks.
_TEXT_ADDRESS = re.compile(r"\bat 0x[0-9a-fA-F]+")


def mask_volatile(text: str) -> str:
    """A check's output without what legitimately differs between two executions: durations, run ids and
    object addresses."""
    return _TEXT_ADDRESS.sub("at 0x<addr>", _TEXT_DURATION.sub(" in <t>s", _TEXT_RUN_ID.sub("<id>", text)))


def normalized_digest(request: bytes) -> str:
    """Legacy API name: request identity is the exact wire bytes."""
    return "sha256:" + hashlib.sha256(request).hexdigest()


def first_difference(recorded: bytes, replayed: bytes, context: int = 160) -> dict[str, object]:
    """Where requests first differ, with a short window of each for the run record."""
    a, b = recorded, replayed
    offset = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    start = max(0, offset - context // 2)
    return {"byte_offset": offset, "recorded_bytes": len(recorded), "replayed_bytes": len(replayed),
            "recorded_window": a[start:offset + context].decode("utf-8", "replace"),
            "replayed_window": b[start:offset + context].decode("utf-8", "replace")}


# The run's wall-clock countdown in the [CONTINUATION LIMITS] line: "unbounded", or seconds left
# with a plain-language note ("10737.6 (about 0179 minutes left, ~---- turns at your pace)").
_COUNTDOWN = re.compile(
    rb"(sandbox_seconds_remaining=)(unbounded|[0-9]+\.[0-9] \(about (?:[0-9]+|999\+) minutes left"
    rb"(?:, ~(?:[0-9]+|999\+|----) turns at your pace)?\))")
_WALL_LABEL_LINE = re.compile(
    r"\[CONTINUATION LIMITS \| stateframe-continuation-limits/1\] "
    r"model_decisions_remaining=[^;]+; tool_attempts_remaining=[^;]+; "
    r"automatic_checks_remaining=[^;]+; terminal_reserves_remaining=[0-9]+; "
    r"(?:funded_terminal_responses_remaining=[0-9]+; )?output_reservation_tokens=[^;]+; "
    r"sandbox_seconds_remaining=(unbounded|limited \(wall allowance (?:[0-9]+s|undeclared)\)); "
    r"next_action_admission=(?:allowed|denied); cap_stop_reasons=model_decisions\|"
    r"tool_attempts\|automatic_checks\|terminal_reserve\|output_reservation\|sandbox_deadline(?:; .+)?"
)


def with_recorded_countdown(request: bytes, recorded: bytes) -> bytes | None:
    """``request`` with each run countdown value replaced by the recorded request's, in order.

    A rebuilt request is made later than the one it replays, so its live countdown can never
    match; the recorded value is what the model saw at that send. Only this field moves, and
    only when both requests carry the same number of countdowns; None otherwise.
    """
    ours, theirs = list(_COUNTDOWN.finditer(request)), list(_COUNTDOWN.finditer(recorded))
    if not ours or len(ours) != len(theirs):
        return None
    pieces, position = [], 0
    for mine, recorded_match in zip(ours, theirs):
        pieces += [request[position:mine.start(2)], recorded_match.group(2)]
        position = mine.end(2)
    return b"".join(pieces) + request[position:]


# Private per-request record of the live countdown (seconds_left, time_allowance_seconds),
# written next to NNNN.request.json by the engine child. The request itself carries only the
# declared allowance, so same-seed runs stay byte-identical.
TIME_LEFT_SUFFIX = ".time-left.json"


def _time_left_record(request_path: Path) -> dict[str, object] | None:
    name = request_path.name
    if not name.endswith(".request.json"):
        return None
    sidecar = request_path.with_name(name[: -len(".request.json")] + TIME_LEFT_SUFFIX)
    try:
        value = json.loads(sidecar.read_bytes())
    except (OSError, ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def recorded_time_left(request_path: Path) -> float | None:
    """Seconds the run had left at this send: the sidecar, else the legacy countdown text."""
    record = _time_left_record(request_path)
    value = record.get("seconds_left") if record is not None else None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = float(value)
        if math.isfinite(seconds) and seconds >= 0:
            return seconds
    try:
        return recorded_countdown_seconds(request_path.read_bytes())
    except OSError:
        return None


def recorded_time_allowance(request_path: Path) -> float | None:
    """Declared run allowance from the private sidecar, if this is a current-format request."""
    record = _time_left_record(request_path)
    value = record.get("time_allowance_seconds") if record is not None else None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = float(value)
        if math.isfinite(seconds) and seconds > 0:
            return seconds
    return None


def recorded_countdown_seconds(request: bytes) -> float | None:
    """The last finite countdown a recorded request showed, in seconds; None if unbounded or absent."""
    values = [match.group(2) for match in _COUNTDOWN.finditer(request)]
    if not values or values[-1] == b"unbounded":
        return None
    return float(values[-1].split(b" ", 1)[0])


def recorded_countdown_window(wire_dir: Path) -> tuple[float, float] | None:
    """(first, last) finite countdown over the completed sends of an attempt, or None.

    first is about the whole time allowance the run started with; last is what was left at the
    most recent model step the attempt completed.
    """
    if not wire_dir.is_dir():
        return None
    seconds = []
    for _send, request in numbered_wire_files(wire_dir, ".request.json"):
        response = request.with_name(request.name.replace(".request.", ".response."))
        if not response.is_file() or not _response_ok(response.read_bytes()):
            continue
        value = recorded_time_left(request)
        if value is not None:
            allowance = recorded_time_allowance(request)
            seconds.append((allowance if allowance is not None else value, value))
    return (seconds[0][0], seconds[-1][1]) if seconds else None


def _leading_model(request: bytes) -> tuple[str, int] | None:
    """The leading top-level ``"model"`` value of a chat request and the byte offset just past it, else None."""
    if not request.startswith(_MODEL_FIELD):
        return None
    try:
        text = request.decode("utf-8")
        value, end = json.JSONDecoder().raw_decode(text, len(_MODEL_FIELD))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(value, str):
        return None
    return value, len(text[:end].encode("utf-8"))


def with_recorded_model(request: bytes, recorded: bytes, model_swap: dict | None) -> bytes | None:
    """``request`` with its model value replaced by the recorded request's exact bytes, when ``model_swap``
    allows exactly that swap (``served`` -> one of ``recorded``); None when it does not apply."""
    if not isinstance(model_swap, dict):
        return None
    ours, theirs = _leading_model(request), _leading_model(recorded)
    allowed = model_swap.get("recorded")
    if (ours is None or theirs is None or ours[0] != model_swap.get("served")
            or not isinstance(allowed, list) or theirs[0] not in allowed):
        return None
    return recorded[:theirs[1]] + request[ours[1]:]


def route_model_swap(route: object, route_changes: list[dict[str, object]],
                     model_swap: dict | None = None) -> dict | None:
    """The allowed model-name substitution for a recorded route after ordered route moves."""
    if not isinstance(route, dict):
        return model_swap
    recorded = route.get("model")
    served = recorded
    for change in route_changes:
        if (change.get("role") == route.get("role") and change.get("field") == "model"
                and change.get("from") == served):
            served = change.get("to")
    if served != recorded:
        return {"served": served, "recorded": [recorded]}
    return model_swap


def _send_records(sends_path: Path) -> dict[int, dict]:
    """sends.jsonl by send index; a torn final line (process killed mid-append) is ignored."""
    if not sends_path.is_file():
        return {}
    lines = sends_path.read_bytes().split(b"\n")
    records: dict[int, dict] = {}
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            if number == len(lines):  # unterminated last line
                continue
            raise TapeError(f"sends.jsonl line {number} is not valid JSON") from None
        if not isinstance(record, dict) or type(record.get("send")) is not int:
            raise TapeError(f"sends.jsonl line {number} is not a send record")
        records[record["send"]] = record
    return records


def _response_ok(data: bytes) -> bool:
    try:
        parsed = json.loads(data)
    except (ValueError, RecursionError):
        return False
    return isinstance(parsed, dict) and isinstance(parsed.get("choices"), list) and bool(parsed["choices"])


def _route_record(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, ValueError) as error:
        raise TapeError(f"wire/{path.name} is not a valid route record") from error
    if (not isinstance(value, dict) or not isinstance(value.get("role"), str)
            or not isinstance(value.get("endpoint"), str)
            or not isinstance(value.get("model"), str)
            or not {"role", "scope", "unit_class", "endpoint", "model", "escalated_from"}.issubset(value)
            or set(value) - {"role", "scope", "unit_class", "endpoint", "endpoint_host", "model",
                             "escalated_from"}):
        raise TapeError(f"wire/{path.name} is not a complete route record")
    return value


def _route_path(wire_dir: Path, index: int) -> Path:
    return wire_stem(wire_dir, index).with_suffix(".route.json")


def build(wire_dir: Path, sends_path: Path, *, routes_required: bool = False) -> list[dict[str, object]]:
    """Every completed model exchange of an attempt, in send order.

    Inline transport failures are skipped because their retry is the exchange that counted.
    A witness failure ends its capture and must be replayed in place. A single pending send
    or a submission-ordered suffix of an unfinished author round ends the completed tape.
    """
    if not wire_dir.is_dir():
        return []
    records = _send_records(sends_path)
    request_files = numbered_wire_files(wire_dir, ".request.json")
    route_files = numbered_wire_files(wire_dir, ".route.json")
    indexes = [send for send, _path in request_files]
    route_indexes = [send for send, _path in route_files]
    if routes_required and indexes and not route_indexes:
        raise TapeError("wire/ route records are required for this run")
    if route_indexes and route_indexes != list(range(1, route_indexes[-1] + 1)):
        raise TapeError("wire/ route files are not a contiguous sequence")
    if route_indexes and (route_indexes[:-1] != indexes[:len(route_indexes) - 1]
                          or route_indexes[-1] not in indexes + [len(indexes) + 1]):
        raise TapeError("wire/ route record is missing or has no matching send index")
    if indexes and indexes != list(range(1, indexes[-1] + 1)):
        raise TapeError("wire/ request files are not a contiguous sequence")
    tape: list[dict[str, object]] = []
    pending_author = None
    for index in indexes:
        stem = wire_stem(wire_dir, index)
        request_path, response_path = stem.with_suffix(".request.json"), stem.with_suffix(".response.json")
        request = request_path.read_bytes()
        route_path = _route_path(wire_dir, index)
        route = _route_record(route_path) if route_path.is_file() else None
        if route_indexes and route is None:
            raise TapeError(f"wire/{route_path.name} missing for routed request")
        record = records.get(index)
        if record is not None and record.get("request_sha256") != hashlib.sha256(request).hexdigest():
            raise TapeError(f"wire/{request_path.name} does not match its sends.jsonl record")
        error_path = stem.with_suffix(".error.txt")
        author = _author_record(stem, request)
        failure_path = stem.with_suffix(".witness-author-error.json")
        author_failure = failure_path.exists() or failure_path.is_symlink()
        failed_send = author_failure or error_path.is_file()
        if pending_author is not None and (failed_send or response_path.is_file()
                                          or not _same_author_round(pending_author, author)):
            raise TapeError(f"wire/{request_path.name} follows an unanswered send outside its witness round")
        identity_path = stem.with_suffix(".endpoint.json")
        identity = None
        if identity_path.exists():
            if identity_path.is_symlink():
                raise TapeError(f"wire/{identity_path.name} is a symlink")
            try:
                identity = json.loads(identity_path.read_bytes())
            except (ValueError, OSError) as error:
                raise TapeError(f"wire/{identity_path.name} is invalid: {error}") from error
            if (not isinstance(identity, dict) or set(identity) != {"url", "model"}
                    or any(not isinstance(value, str) or not value for value in identity.values())):
                raise TapeError(f"wire/{identity_path.name} has an invalid endpoint identity")
            if record is not None and record.get("endpoint_identity") != identity:
                # Older failed-send records predate endpoint_identity. They cannot be
                # replayed because the error artifact is skipped, so preserve compatibility.
                if not (failed_send and "endpoint_identity" not in record):
                    raise TapeError(f"wire/{identity_path.name} differs from its sends.jsonl record")
        if failed_send and not author_failure:
            if author is not None and record is not None:
                raise TapeError(f"wire/{failure_path.name} missing for recorded witness failure")
            continue
        last = index == indexes[-1]
        item = {"send": index, "request": str(request_path),
                "request_digest": normalized_digest(request),
                **_stable_wire_record(stem, record)}
        if author_failure:
            if author is None or response_path.exists():
                raise TapeError(f"wire/{failure_path.name} has no matching failed witness author send")
            failure, _ = _read_author_failure(failure_path)
            item.update(author_error=str(failure_path), author_error_sha256=hashlib.sha256(failure).hexdigest(),
                        author_retry_ready=_author_retry_ready(stem))
        else:
            if not response_path.is_file():
                if author is not None and record is not None:
                    raise TapeError(f"wire/{response_path.name} missing for recorded witness response")
                if last or author is not None:
                    pending_author = author
                    continue
                raise TapeError(f"wire/{response_path.name} missing although later sends exist")
            response = response_path.read_bytes()
            if not _response_ok(response):
                if last:
                    break  # torn write at the kill
                raise TapeError(f"wire/{response_path.name} is not a valid chat response")
            item.update(response=str(response_path), response_sha256=hashlib.sha256(response).hexdigest())
        if identity is not None:
            item["endpoint_identity"] = identity
        if route is not None:
            item["route"] = route
        tape.append(item)
    return tape


def pending_records(pending: dict[str, object] | None) -> list[dict[str, object]]:
    if pending is None:
        return []
    head = dict(pending)
    following = head.pop("following", [])
    if not isinstance(following, list) or any(not isinstance(item, dict) for item in following):
        raise TapeError("the pending witness round is not a list of send records")
    return [head, *following]


def pending_batch(records: list[dict[str, object]]) -> dict[str, object] | None:
    if len(records) <= 1:
        return records[0] if records else None
    return {**records[0], "following": records[1:]}


def pending_request(wire_dir: Path, *, routes_required: bool = False) -> dict[str, object] | None:
    """The unanswered send or author round suffix that must be checked before going live."""
    if not wire_dir.is_dir():
        return None
    request_files = numbered_wire_files(wire_dir, ".request.json")
    route_files = numbered_wire_files(wire_dir, ".route.json")
    indexes = [send for send, _path in request_files]
    routes = [send for send, _path in route_files]
    if routes_required and indexes and not routes:
        raise TapeError("wire/ route records are required for pending send")
    tail = []
    later_author = None
    if routes and (not indexes or routes[-1] == indexes[-1] + 1):
        route = _route_record(_route_path(wire_dir, routes[-1]))
        tail.append({"send": routes[-1], "route": route, "orphan_route": True})
        later_author = _author_record(wire_stem(wire_dir, routes[-1]), None)
        if later_author is None:
            return tail[0]
    for index in reversed(indexes):
        result = _pending_record(wire_dir, index)
        if result is None:
            break
        record, author = result
        if later_author is not None and (author is None or not _same_author_round(author, later_author)):
            break
        tail.append(record)
        later_author = author
        if later_author is None:
            break
    return pending_batch(list(reversed(tail)))


def _pending_record(wire_dir: Path, index: int) -> tuple[dict[str, object], dict[str, object] | None] | None:
    stem = wire_stem(wire_dir, index)
    response = stem.with_suffix(".response.json")
    if stem.with_suffix(".error.txt").is_file() or stem.with_suffix(".witness-author-error.json").is_file():
        return None
    if response.is_file() and _response_ok(response.read_bytes()):
        return None
    request = stem.with_suffix(".request.json")
    wire = request.read_bytes()
    pending = {"send": index, "request": str(request),
               "request_digest": normalized_digest(wire),
               **_stable_wire_record(stem)}
    identity_path = stem.with_suffix(".endpoint.json")
    if identity_path.exists():
        if identity_path.is_symlink() or not identity_path.is_file():
            raise TapeError(f"wire/{identity_path.name} is not a regular endpoint record")
        try:
            identity = json.loads(identity_path.read_bytes())
        except (ValueError, OSError) as error:
            raise TapeError(f"wire/{identity_path.name} is invalid: {error}") from error
        if (not isinstance(identity, dict) or set(identity) != {"url", "model"}
                or any(not isinstance(value, str) or not value for value in identity.values())):
            raise TapeError(f"wire/{identity_path.name} has an invalid endpoint identity")
        pending["endpoint_identity"] = identity
    route_path = _route_path(wire_dir, index)
    if route_path.is_file():
        pending["route"] = _route_record(route_path)
    return pending, _author_record(stem, wire)


class Replayer:
    """Engine-child side: answer matching sends from the tape until it ends or diverges."""

    def __init__(self, tape: list[dict[str, object]], model_swap: dict | None = None, *,
                 strict: bool = False, pending: dict[str, object] | None = None,
                 route_changes: list[dict[str, object]] | None = None) -> None:
        self.tape = list(tape)
        self.cursor = 0
        self.active = bool(self.tape)
        self.diverged: dict[str, object] | None = None
        self.route_mismatch = False
        self.check_divergence: int | None = None
        self.model_swap = model_swap if isinstance(model_swap, dict) else None
        self.model_swapped = 0  # replayed requests that matched only with the model name set back
        # strict (checkpoint resume): a divergence is a refusal, never a switch to live.
        self.strict = strict
        # Each request that was in flight must be rebuilt before that send goes live.
        self._pending_tail = deque(pending_records(pending))
        self.pending = self._pending_tail.popleft() if self._pending_tail else None
        self.pending_mismatch = False
        self.pending_verified: dict[str, object] | None = None
        self.route_changes = list(route_changes or [])

    def _layout_item(self) -> dict[str, object] | None:
        if self.diverged is not None or self.check_divergence is not None:
            return None
        if self.active and self.cursor < len(self.tape):
            return self.tape[self.cursor]
        elif self.pending is not None and not self.pending.get("orphan_route"):
            return self.pending
        return None

    def reserves_for_layout_decision(self) -> dict[str, object] | None:
        """Numeric trim history for the next completed or pending send, without consuming it."""
        item = self._layout_item()
        return validate_reserves_record(item.get("stable_wire_reserves")) if item else None

    def next_request_path(self) -> Path | None:
        """Locate the recorded request currently being rebuilt, without consuming it."""
        item = self._layout_item()
        request_path = item.get("request") if item is not None else None
        return Path(request_path) if isinstance(request_path, str) and request_path else None

    def request_for_layout_decision(self) -> bytes | None:
        """Return the recorded bytes for the send currently being rebuilt, without consuming it."""
        request_path = self.next_request_path()
        if request_path is None:
            return None
        try:
            return request_path.read_bytes()
        except OSError:
            return None

    def wall_label_for_rebuild(self) -> str | None:
        """Read the typed wall label without substituting any bytes during verification."""
        request_path = self.next_request_path()
        if request_path is None:
            return None
        try:
            request = json.loads(request_path.read_bytes())
        except (OSError, ValueError, RecursionError):
            return None
        messages = request.get("messages") if isinstance(request, dict) else None
        if not isinstance(messages, list):
            return None
        labels = {
            match[1]
            for message in messages
            if isinstance(message, dict) and message.get("role") in ("system", "user")
            and isinstance(message.get("content"), str)
            for line in message["content"].splitlines()
            if (match := _WALL_LABEL_LINE.fullmatch(line))
        }
        allowance = recorded_time_allowance(request_path)
        if allowance is not None:
            declared = f"limited (wall allowance {allowance:.0f}s)"
            # A later attempt can record its live clock beside a copied historical
            # body. The sidecar can select a label only if that request used it.
            if declared in labels:
                return declared
        return next(iter(labels)) if len(labels) == 1 else None

    def _route_matches(self, expected: dict[str, object], actual: dict[str, object] | None) -> bool:
        if actual is None:
            return False
        allowed = dict(expected)
        for change in self.route_changes:
            if change.get("role") == expected.get("role") and change.get("field") in {"endpoint", "model"}:
                field = str(change["field"])
                before = str(change.get("from"))
                if field == "endpoint":
                    before = before.rstrip("/") + "/chat/completions"
                if allowed.get(field) != before:
                    continue
                value = str(change.get("to"))
                allowed[field] = value.rstrip("/") + "/chat/completions" if field == "endpoint" else value
                if field == "endpoint" and "endpoint_host" in allowed:
                    from urllib.parse import urlsplit
                    allowed["endpoint_host"] = urlsplit(value).netloc
        return allowed == actual

    def note_check_divergence(self, index: int) -> None:
        """Prevent a matching wire body from masking a changed check effect."""
        if self.check_divergence is None:
            self.check_divergence = index

    def answer(self, request: bytes, *, route: dict[str, object] | None = None,
               endpoint_identity: dict[str, str] | None = None) -> bytes | RecordedAuthorFailure | None:
        """The recorded outcome for this request, or None to send it live."""
        if self.check_divergence is not None:
            expected = self.tape[self.cursor] if self.active else self.pending
            self.diverged = {
                "reason": "check termination or execution binding changed",
                "recorded_send": expected["send"] if expected is not None else None,
                "check": self.check_divergence,
            }
            self.pending_mismatch = not self.active and self.pending is not None
            self.active = False
            self.pending = None
            return None
        if not self.active:
            if self.pending is not None and self.diverged is None:
                expected, self.pending = self.pending, None
                if "route" in expected and not self._route_matches(expected["route"], route):
                    self.route_mismatch = True
                    self.diverged = {"reason": "pending routed send destination or model differs",
                                     "recorded_send": expected["send"]}
                    return None
                if expected.get("orphan_route"):
                    self.pending_verified = {"send": expected["send"], "request_sha256": None,
                                             "recorded_route": expected.get("route"), "route": route}
                    self.pending = self._pending_tail.popleft() if self._pending_tail else None
                    return None
                recorded = Path(str(expected["request"])).read_bytes()
                compared = request
                identity_mismatch = ("endpoint_identity" in expected and
                                     endpoint_identity != expected["endpoint_identity"])
                if identity_mismatch and request == recorded:
                    self.pending_mismatch = True
                    self.diverged = {
                        "tape_position": self.cursor + 1, "tape_total": len(self.tape),
                        "recorded_send": expected["send"],
                        "reason": "subframe route destination or model differs",
                        "recorded_endpoint_identity": expected["endpoint_identity"],
                        "replayed_endpoint_identity": endpoint_identity,
                    }
                    return None
                if request != recorded:
                    swapped = with_recorded_model(request, recorded,
                                                  self._route_model_swap(expected.get("route")))
                    if swapped == recorded and not identity_mismatch:
                        compared = recorded
                    else:
                        if swapped is not None:
                            compared = swapped
                        compared = with_recorded_countdown(compared, recorded) or compared
                        if compared != recorded or identity_mismatch:
                            self.pending_mismatch = True
                            self.diverged = {
                                "tape_position": self.cursor + 1, "tape_total": len(self.tape),
                                "recorded_send": expected["send"], "recorded_digest": self._digest(recorded),
                                "replayed_digest": self._digest(compared),
                                "reason": "the engine's rebuilt request or subframe route differs from the request "
                                          "in flight when the attempt stopped" if identity_mismatch else
                                          "the engine's rebuilt request differs from the request in flight when the "
                                          "attempt stopped",
                                "first_difference": first_difference(recorded, compared)}
                            if identity_mismatch:
                                self.diverged.update(recorded_endpoint_identity=expected["endpoint_identity"],
                                                     replayed_endpoint_identity=endpoint_identity)
                            return None
                self.pending_verified = {"send": expected["send"],
                                         "request_sha256": hashlib.sha256(recorded).hexdigest(),
                                         "recorded_route": expected.get("route"), "route": route}
                self.pending = self._pending_tail.popleft() if self._pending_tail else None
            return None
        item = self.tape[self.cursor]
        if "route" in item and not self._route_matches(item["route"], route):
            self.route_mismatch = True
            self.active = False
            self.diverged = {"reason": "routed send destination or model differs",
                             "recorded_send": item["send"]}
            return None
        identity_mismatch = ("endpoint_identity" in item and
                             endpoint_identity != item["endpoint_identity"])
        recorded = Path(str(item["request"])).read_bytes()
        if identity_mismatch and request == recorded:
            self.active = False
            self.pending = None
            self.diverged = {
                "tape_position": self.cursor + 1, "tape_total": len(self.tape),
                "recorded_send": item["send"],
                "reason": "subframe route destination or model differs",
                "recorded_endpoint_identity": item["endpoint_identity"],
                "replayed_endpoint_identity": endpoint_identity,
            }
            return None
        recorded_digest = self._digest(recorded)
        digest = self._digest(request)
        compared = request
        if request != recorded:
            swapped = with_recorded_model(request, recorded,
                                          self._route_model_swap(item.get("route")))
            if swapped == recorded and not identity_mismatch:
                compared = recorded
                self.model_swapped += 1
            else:
                if swapped is not None:
                    compared, digest = swapped, self._digest(swapped)
                countdown = with_recorded_countdown(compared, recorded)
                if countdown is not None and countdown != compared:
                    compared, digest = countdown, self._digest(countdown)
                if compared != recorded or identity_mismatch:
                    self.active = False
                    self.pending = None  # the later in-flight request belongs to the abandoned replay path
                    self.diverged = {"tape_position": self.cursor + 1, "tape_total": len(self.tape),
                                     "recorded_send": item["send"],
                                     "recorded_digest": recorded_digest, "replayed_digest": digest,
                                     "reason": ("the engine's rebuilt request or subframe route differs from the "
                                                "recorded request" if identity_mismatch else
                                                "the engine's rebuilt request differs from the recorded request"),
                                     # With a model swap, the window shows the difference beyond the model name.
                                     "first_difference": first_difference(recorded, compared)}
                    if self.model_swap is not None:
                        self.diverged["model_swap"] = dict(self.model_swap, swapped_matches=self.model_swapped)
                    if identity_mismatch:
                        self.diverged.update(recorded_endpoint_identity=item.get("endpoint_identity"),
                                             replayed_endpoint_identity=endpoint_identity)
                    return None
        if "author_error" in item:
            _, details = _read_author_failure(Path(str(item["author_error"])), str(item["author_error_sha256"]))
            response = RecordedAuthorFailure(details, item["author_retry_ready"])
        else:
            response = Path(str(item["response"])).read_bytes()
            if hashlib.sha256(response).hexdigest() != item["response_sha256"]:
                raise TapeError(f"recorded response for send {item['send']} changed after resume started")
        self.cursor += 1
        if self.cursor == len(self.tape):
            self.active = False
        return response

    def _digest(self, request: bytes) -> str:
        """Both replay paths compare exact request bytes."""
        return normalized_digest(request)

    def _route_model_swap(self, route: object) -> dict | None:
        return route_model_swap(route, self.route_changes, self.model_swap)
