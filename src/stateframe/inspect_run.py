"""``stateframe inspect``: read a finished run directory.

Everything here comes from the exact bytes the engine sent (``wire/NNNN.request.json``),
so the frame you see is the frame the model saw, not a re-render.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from .cache_metrics import read_side_sends, send_usage
from .replay_tape import numbered_wire_files, wire_stem
from .request_records import RequestRecordsError, list_request_records

FRAME_MARKER = "[StateFrame]"


class InspectError(ValueError):
    pass


def _wire_files(run: Path) -> list[Path]:
    wire = run / "wire"
    if not wire.is_dir():
        raise InspectError(f"{run} has no wire/ directory; is it a stateframe run directory?")
    return [path for _send, path in numbered_wire_files(wire, ".request.json")]


def load_send(run: Path, number: int) -> tuple[bytes, dict]:
    if type(number) is not int or number < 1:
        available = len(_wire_files(run))
        raise InspectError(f"no send {number}; this run has sends 1..{available}")
    path = wire_stem(run / "wire", number).with_suffix(".request.json")
    if not path.is_file():
        available = len(_wire_files(run))
        raise InspectError(f"no send {number}; this run has sends 1..{available}")
    data = path.read_bytes()
    return data, json.loads(data)


def frame_of(body: dict) -> dict | None:
    """The typed StateFrame payload carried in a request body, parsed from its JSON."""
    messages = body.get("messages") or []
    engine_dir = str(Path(__file__).resolve().parent / "engine")
    added_engine_dir = engine_dir not in sys.path
    if added_engine_dir:
        sys.path.insert(0, engine_dir)
    try:
        from kernel_cache_layout_view import semantic_messages

        messages = semantic_messages(messages)
    finally:
        if added_engine_dir:
            sys.path.remove(engine_dir)
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        # The engine writes "[StateFrame]" then a newline (or a space) then the JSON payload.
        if isinstance(content, str) and content.startswith(FRAME_MARKER):
            payload = content[len(FRAME_MARKER):].lstrip()
            try:
                return json.loads(payload)
            except ValueError:
                return {"_unparsed": payload}
    return None


def _sends(run: Path) -> dict[int, dict]:
    path = run / "sends.jsonl"
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {int(r["send"]): r for r in records}


def _usage_value(value: object) -> str:
    return "unknown" if value is None else str(value)


def _check_status(summary: dict) -> str:
    """Report the run's final check status, even if a raw result looked conclusive."""
    if "check_outcome" in summary:
        outcome = summary["check_outcome"]
        if outcome in ("pass", "fail", "not_run", "incomplete", "no_progress", "unverified"):
            return outcome.upper()
        return "UNKNOWN"

    # A modern record missing its final decision cannot be reconstructed
    # from one check. It may belong to another revision or an unfinished run.
    if summary.get("engine_result") == "PARTIAL" or any(
        key in summary for key in ("runtime_outcome", "engine_terminal", "candidate_sha256", "check_source")
    ):
        return "UNKNOWN"

    from .outcomes import check_label

    after = summary.get("tests_after")
    if not isinstance(after, dict) or "passed" not in after:
        return "UNKNOWN"
    passed = after["passed"]
    if passed is not None and not isinstance(passed, bool):
        return "UNKNOWN"

    # Only fall back to an older individual result with consistent evidence.
    if "candidate_sha256" in after:
        return "UNKNOWN"
    complete = after.get("execution_complete", True)
    if not isinstance(complete, bool):
        return "UNKNOWN"
    if complete and passed is None:
        # An older unexecuted check can carry a null exit and a not-started flag.
        if not after.keys() <= {"passed", "exit_code", "command", "not_started"}:
            return "UNKNOWN"
        if after.get("exit_code") is not None or after.get("not_started", True) is not True:
            return "UNKNOWN"
        command = after.get("command")
        if command is not None and not isinstance(command, str):
            return "UNKNOWN"
    elif complete:
        if (after.get("not_started") or after.get("execution_stop") is not None
                or after.get("cut_at_deadline_after_s") is not None or after.get("termination_reason")):
            return "UNKNOWN"
        if "exit_code" in after:
            code = after["exit_code"]
            if type(code) is not int or passed is not (code == 0):
                return "UNKNOWN"
    return check_label(after).replace(" ", "_")


def overview(run: Path) -> str:
    summary_path = run / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
    cost_coverage = summary.get("provider_cost_coverage") if isinstance(summary, dict) else None
    has_provider_coverage = (isinstance(cost_coverage, dict) and type(cost_coverage.get("n_sends")) is int
                             and type(cost_coverage.get("n_sends_with_cost")) is int)
    files = [] if has_provider_coverage and not (run / "wire").exists() else _wire_files(run)
    sends = _sends(run)
    lines = [f"run: {run}"]
    try:
        preflight_count = str(len(list_request_records(run)))
    except RequestRecordsError:
        preflight_count = "unavailable"
    lines.append(f"preflight records: {preflight_count} (preflight data, not wire requests)")
    if summary is not None:
        lines.append(f"result: {summary.get('engine_result')}  tests after: "
                     f"{_check_status(summary)}  "
                     f"files changed: {', '.join(summary.get('files_changed') or []) or 'none'}")
        problems = summary.get("problems")
        if isinstance(problems, dict) and problems.get("unknown"):
            lines.append(f"problems: unknown ({problems['unknown']})")
        elif isinstance(problems, dict):
            lines.append(f"problems: {problems.get('errors', 0)} errors, {problems.get('warnings', 0)} warnings"
                         + (" (incomplete)" if problems.get("self_errors") else ""))
        if has_provider_coverage:
            if isinstance(summary.get("cached_share_display"), str):
                lines.append(summary["cached_share_display"])
            cost = _usage_value(summary.get("provider_cost_total"))
            lines.append(f"provider cost: {cost}; coverage {cost_coverage['n_sends_with_cost']}/"
                         f"{cost_coverage['n_sends']} sends")
    lines.append(f"{'send':>4}  {'bytes':>7}  {'frame B':>7}  {'msgs':>4}  {'roles':<10} "
                 f"{'prompt':>7}  {'cached':>7}  action")
    for path in files:
        number = int(path.name.removesuffix(".request.json"))
        body = json.loads(path.read_bytes())
        frame = frame_of(body)
        frame_bytes = len(json.dumps(frame, separators=(",", ":"))) if frame else 0
        roles = "".join((m.get("role") or "?")[0] for m in body.get("messages") or [])
        record = sends.get(number, {})
        lines.append(f"{number:>4}  {path.stat().st_size:>7}  {frame_bytes:>7}  "
                     f"{len(body.get('messages') or []):>4}  {roles:<10} "
                     f"{str(record.get('prompt_tokens', '-')):>7}  "
                     f"{str(record.get('cached_tokens', '-')):>7}  "
                     f"{', '.join(record.get('actions') or []) or '-'}")
    side_sends = read_side_sends(run)
    if side_sends and (any("usage_sources" in row for row in side_sends)
                       or any("usage_sources" in row for row in sends.values())):
        for record in side_sends:
            lines.append(f"auxiliary call {record.get('call_kind')}: "
                         f"prompt {_usage_value(record.get('prompt_tokens'))}, "
                         f"cached {_usage_value(record.get('cached_tokens'))}, "
                         f"provider cost {_usage_value(record.get('provider_cost'))}")
    lines.append("inspect one send: stateframe inspect <run> --send N [--frame | --bytes | --messages]")
    return "\n".join(lines)


def show_send(run: Path, number: int, *, what: str = "summary") -> str | bytes:
    data, body = load_send(run, number)
    if what == "bytes":
        return data
    if what == "frame":
        frame = frame_of(body)
        if frame is None:
            raise InspectError(f"send {number} carries no [StateFrame] message")
        return json.dumps(frame, indent=2, ensure_ascii=False, sort_keys=True)
    if what == "messages":
        out = []
        for index, message in enumerate(body.get("messages") or []):
            content = message.get("content")
            text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            calls = message.get("tool_calls")
            out.append(f"--- [{index}] {message.get('role')} ({len(text or '')} chars)"
                       + (f" tool_calls={json.dumps(calls)}" if calls else ""))
            out.append(text or "")
        return "\n".join(out)
    frame = frame_of(body)
    record = _sends(run).get(number, {})
    if "usage_sources" not in record:
        response_path = wire_stem(run / "wire", number).with_suffix(".response.json")
        try:
            usage = send_usage(json.loads(response_path.read_bytes()))
        except (OSError, ValueError, RecursionError):
            usage = {}
        if "usage_sources" in usage:
            record = {**record, **usage}
    render_count = _usage_value if "usage_sources" in record else str
    tools = [t.get("function", {}).get("name") for t in body.get("tools") or []]
    lines = [
        f"send {number}: {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()}",
        f"file: {wire_stem(run / 'wire', number).with_suffix('.request.json')}",
        f"model: {body.get('model')}  max_tokens: {body.get('max_tokens')}  "
        f"temperature: {body.get('temperature')}",
        f"messages: {' '.join((m.get('role') or '?') for m in body.get('messages') or [])}",
        f"tools offered ({len(tools)}): {', '.join(str(t) for t in tools)}",
        f"frame: {len(json.dumps(frame, separators=(',', ':'))) if frame else 0} bytes, "
        f"top-level fields: {', '.join(sorted(frame)) if isinstance(frame, dict) else '-'}",
        (f"usage: prompt {render_count(record.get('prompt_tokens'))} "
         f"cached {render_count(record.get('cached_tokens'))} "
         f"completion {render_count(record.get('completion_tokens'))}  -> "
         f"{', '.join(record.get('actions') or []) or '-'}"),
    ]
    if "usage_sources" in record:
        lines.append(f"{record.get('call_kind')}: reasoning {_usage_value(record.get('reasoning_tokens'))}, "
                     f"provider cost {_usage_value(record.get('provider_cost'))}")
    return "\n".join(lines)
