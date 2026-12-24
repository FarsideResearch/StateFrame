"""Allocate opaque execution observations after the authoritative request frame.

The tool tape retains the original observation. Only its delivery is shortened;
tool identity, status and effect summaries remain in the newest exchange.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


def _delivery_path(run_dir: Path, content: str, call_id: str | None) -> Path:
    identity = content if call_id is None else json.dumps([call_id, content], ensure_ascii=True)
    return run_dir / "execution-delivery" / (hashlib.sha256(identity.encode()).hexdigest() + ".json")


def record_delivery(run_dir: Path, head: str, output: str, tail: str, *,
                    omitted_bytes: int | None = None, call_id: str | None = None) -> str:
    """Persist engine-owned boundaries separately from untrusted process text."""
    content = head + output + tail
    directory = run_dir / "execution-delivery"
    directory.mkdir(mode=0o700, exist_ok=True)
    # Identical text can come from different process deliveries (including a
    # forged truncation marker). Keep each call's accounting independent.
    path = _delivery_path(run_dir, content, call_id)
    if omitted_bytes is not None and (type(omitted_bytes) is not int or omitted_bytes < 0):
        raise ValueError("invalid execution delivery omitted-byte count")
    payload = json.dumps({"parts": [head, output, tail], "omitted_bytes": omitted_bytes}, ensure_ascii=True)
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except FileExistsError:
        if path.read_text(encoding="utf-8") != payload:
            raise ValueError("execution delivery identity collision")
    return content


def _parts(content: str, name: str, run_dir: Path | None = None,
           call_id: str | None = None) -> tuple[str, bytes, str, int | None]:
    if run_dir is not None:
        path = _delivery_path(run_dir, content, call_id)
        if not path.is_file() and call_id is not None:
            path = _delivery_path(run_dir, content, None)
        if path.is_file():
            metadata = json.loads(path.read_text(encoding="utf-8"))
            parts = metadata.get("parts") if isinstance(metadata, dict) else metadata
            omitted = metadata.get("omitted_bytes") if isinstance(metadata, dict) else None
            if omitted is not None and (type(omitted) is not int or omitted < 0):
                raise ValueError("invalid execution delivery omitted-byte count")
            if (not isinstance(parts, list) or len(parts) != 3
                    or not all(isinstance(item, str) for item in parts) or "".join(parts) != content):
                raise ValueError("invalid execution delivery metadata")
            return parts[0], parts[1].encode(), parts[2], omitted
    # Legacy/taped replies without structured metadata get no protected suffix.
    # Preserve only status lines, never infer authority from process text.
    lines = content.splitlines(keepends=True)
    header_lines = 2 if name == "shell" and content.startswith("$ ") else 1
    if content.startswith(("REFUSED TIMEOUT:", "NOT KEPT:")):
        header_lines = 3 if name == "shell" else 2
    elif content.startswith("REFUSED "):
        return content, b"", "", None
    return "".join(lines[:header_lines]), "".join(lines[header_lines:]).encode(), "", None



@dataclass(frozen=True)
class ShellDelivery:
    """Detached, exact call-owned partition of a completed shell observation."""
    call_id: str
    arguments_sha256: str
    head: str
    output: str
    tail: str
    omitted_bytes: int

    @property
    def original(self) -> str:
        return self.head + self.output + self.tail

    def __post_init__(self) -> None:
        if (not isinstance(self.call_id, str) or not self.call_id
                or not isinstance(self.arguments_sha256, str)
                or len(self.arguments_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.arguments_sha256)
                or not all(isinstance(item, str) for item in (self.head, self.output, self.tail))
                or not self.head or not self.tail
                or type(self.omitted_bytes) is not int or self.omitted_bytes < 0):
            raise ValueError("invalid detached shell delivery")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate shell delivery key")
        result[key] = value
    return result


def _canonical_arguments(arguments: object) -> bytes:
    if isinstance(arguments, str):
        arguments = json.loads(arguments, object_pairs_hook=_unique_object)
    if not isinstance(arguments, dict) or "_shell_state" in arguments:
        raise ValueError("invalid native shell arguments")
    return json.dumps(arguments, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def shell_delivery_row(messages: Sequence[Mapping[str, object]], call_id: str):
    """Find a unique native shell request/reply in the newest complete exchange."""
    from kernel_stateframe_f4 import latest_complete_tool_exchange

    exchange = latest_complete_tool_exchange(messages)
    if not exchange:
        return None
    # Duplicate IDs elsewhere in a transcript cannot acquire the latest call's authority.
    calls = [call for row in messages if row.get("role") == "assistant"
             and isinstance(row.get("tool_calls"), list) for call in row["tool_calls"]
             if isinstance(call, Mapping) and call.get("id") == call_id]
    rows = [row for row in messages if row.get("role") == "tool"
            and row.get("tool_call_id") == call_id]
    if len(calls) != 1 or len(rows) != 1 or rows[0] not in exchange[1:]:
        return None
    call, row = calls[0], rows[0]
    function = call.get("function")
    if (call not in exchange[0]["tool_calls"] or call.get("type") != "function"
            or not isinstance(function, Mapping) or function.get("name") != "shell"
            or row.get("name", "shell") != "shell" or not isinstance(row.get("content"), str)):
        return None
    try:
        arguments = _canonical_arguments(function.get("arguments"))
    except (ValueError, TypeError):
        return None
    return row, arguments


def _read_owned_delivery(run_dir: Path, call_id: str, content: str, arguments: bytes):
    """Open only the call-keyed host metadata, bounded and without following links."""
    if not all(hasattr(os, flag) for flag in ("O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK")):
        return None
    directory_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
    bound = len(json.dumps(content, ensure_ascii=True).encode()) + 256
    # Each component below the trusted run root is opened relative to its
    # parent descriptor. A model-supplied string never becomes a path.
    root_fd = os.open(run_dir, directory_flags)
    try:
        directory_fd = os.open("execution-delivery", directory_flags, dir_fd=root_fd)
        try:
            name = _delivery_path(run_dir, content, call_id).name
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > bound:
                    return None
                raw = stream.read(bound + 1)
        finally:
            os.close(directory_fd)
    finally:
        os.close(root_fd)
    if len(raw) > bound:
        return None
    metadata = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(metadata, dict) or set(metadata) != {"parts", "omitted_bytes"}:
        return None
    parts, omitted = metadata["parts"], metadata["omitted_bytes"]
    if (not isinstance(parts, list) or len(parts) != 3
            or not all(isinstance(part, str) for part in parts) or "".join(parts) != content
            or not parts[0] or not parts[2] or type(omitted) is not int or omitted < 0):
        return None
    return ShellDelivery(call_id, hashlib.sha256(arguments).hexdigest(), *parts, omitted)



def _matches_numeric_shell_status(delivery: ShellDelivery, command: object, exit_code: int) -> bool:
    """Reconcile the taped code with the emitter's exact ordinary status prefix."""
    if not isinstance(command, str):
        return False
    prefix = f"$ {command[:200]}\nexit {exit_code} | "
    if not delivery.head.startswith(prefix):
        return False
    details = delivery.head[len(prefix):]
    # The producer writes one status line after the exact (possibly multiline)
    # command excerpt. Timeout/refusal headers do not expose the same numeric
    # status grammar, so leave their existing delivery alone.
    return details.endswith("\n") and bool(details[:-1]) and "\n" not in details[:-1]


def freeze_shell_deliveries(messages: Sequence[Mapping[str, object]]) -> tuple[ShellDelivery, ...]:
    """Bind only completed foreground shell calls from the current host and tape."""
    from kernel_agent_tools import service
    from kernel_stateframe_f4 import latest_complete_tool_exchange
    from kernel_tool_tape import tape_for_run

    exchange = latest_complete_tool_exchange(messages)
    if not exchange:
        return ()
    shell_ids = {call["id"] for call in exchange[0]["tool_calls"]
                 if isinstance(call.get("function"), Mapping) and call["function"].get("name") == "shell"}
    if not shell_ids:
        return ()
    host = service()
    if host is None:
        return ()
    try:
        tape = tape_for_run()
        run_dir = Path(host.shell.run_dir).absolute()
        if (run_dir.resolve(strict=True) != run_dir
                or tape.path.absolute() != run_dir / "tool-tape.jsonl"
                or not tape.path.is_file() or tape.path.resolve(strict=True) != tape.path.absolute()
                or tape.path.stat().st_nlink != 1):
            return ()
    except (AttributeError, ValueError, OSError, RuntimeError):
        return ()
    deliveries = []
    for row in exchange[1:]:
        call_id = row.get("tool_call_id")
        if not isinstance(call_id, str) or call_id not in shell_ids:
            continue
        bound = shell_delivery_row(messages, call_id)
        if bound is None:
            continue
        _, arguments = bound
        content = row["content"]
        record = tape.lookup(call_id)
        if (record is None or not record.completed or record.tool != "shell"
                or record.observation != content or type(record.exit_code) is not int
                or not isinstance(record.args, dict)):
            continue
        try:
            # Stateful shell adds its own state witness to the taped intent.
            recorded = dict(record.args)
            recorded.pop("_shell_state", None)
            if len(content.encode()) <= 512 or _canonical_arguments(recorded) != arguments:
                continue
            delivery = _read_owned_delivery(run_dir, call_id, content, arguments)
        except (OSError, TypeError, ValueError, UnicodeError):
            continue
        if delivery is not None and _matches_numeric_shell_status(
                delivery, recorded.get("command"), record.exit_code):
            deliveries.append(delivery)
    return tuple(deliveries)


def fit_execution_replies(
        body: dict[str, object], *, max_request_bytes: int,
        measure_bytes: Callable[[], int], max_request_tokens: int | None = None,
        measure_tokens: Callable[[], int] | None = None,
) -> tuple[str, ...]:
    """Fit all execution replies together using whole-request measurements.

    No estimate of tokens per output byte is used. If the irreducible request
    still cannot fit, leave its explicit minimal observations for the normal
    fail-closed capacity check. Never remove an exchange or invent check credit.
    """
    if (max_request_tokens is None) != (measure_tokens is None):
        raise ValueError("execution reply token ceiling and meter must be supplied together")
    messages = body.get("messages")
    if not isinstance(messages, list):
        return ()
    from kernel_agent_tools import service
    host = service()
    names = {"shell", "job_wait", "job_output", *(host.custom if host is not None else ())}
    calls = {}
    for message in messages:
        if isinstance(message, Mapping) and message.get("role") == "assistant":
            for call in message.get("tool_calls", ()):
                if isinstance(call, Mapping) and isinstance(call.get("function"), Mapping):
                    calls[call.get("id")] = call["function"].get("name")

    def fits() -> bool:
        return (measure_bytes() <= max_request_bytes and
                (measure_tokens is None or measure_tokens() <= max_request_tokens))

    if fits():
        return ()
    rows = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        call_id = message.get("tool_call_id")
        name = calls.get(call_id)
        content = message.get("content")
        if name not in names or not isinstance(content, str):
            continue
        if "[execution output delivery:" in content:
            # A rebuilt candidate can gain mandatory source notices. Refit
            # from durable authority, never truncate an already shortened
            # excerpt and mislabel its digest as the original observation.
            if host is None:
                continue
            from kernel_tool_tape import tape_for_run
            record = tape_for_run().lookup(call_id)
            if record is None or not record.completed or record.tool != name:
                continue
            content = record.observation
        head, output, tail, prior_omitted = _parts(
            content, name, host.shell.run_dir if host is not None else None, call_id)
        if len(output) > 512:
            rows.append((message, call_id, content, head, output, tail, prior_omitted))
    if not rows:
        return ()

    def render(keep: int) -> None:
        for message, call_id, original, head, output, tail, prior_omitted in rows:
            if len(output) <= keep:
                message["content"] = original
                continue
            left = output[:keep // 2].decode("utf-8", "ignore")
            right = output[-(keep // 2):].decode("utf-8", "ignore") if keep // 2 else ""
            omitted = len(output) - len(left.encode()) - len(right.encode())
            marker = (f"\n[execution output delivery: {omitted} observation bytes omitted; "
                      f"process output bytes already omitted: {prior_omitted if prior_omitted is not None else 'unknown'}; "
                      f"full observation in tool-tape.jsonl call {call_id}; "
                      f"sha256 {hashlib.sha256(original.encode()).hexdigest()}]\n")
            message["content"] = head + left + marker + right + "\n" + tail

    # Halving bounds tokenizer work even for several flood replies. Retain the
    # largest tested allowance that fits; tokenization need not be monotonic.
    allowance = max(len(row[4]) for row in rows)
    while allowance:
        allowance //= 2
        render(allowance)
        if fits():
            break
    return tuple(str(row[1]) for row in rows if row[0]["content"] != row[2])


def project_execution_delivery(messages, delivered):
    """Carry fitted replies through a detached frame reconstruction."""
    import copy
    replacements = {m["tool_call_id"]: m["content"] for m in delivered
                    if isinstance(m, Mapping) and m.get("role") == "tool"
                    and "[execution output delivery:" in str(m.get("content", ""))}
    result = copy.deepcopy(messages)
    for message in result:
        if message.get("role") == "tool" and message.get("tool_call_id") in replacements:
            message["content"] = replacements[message["tool_call_id"]]
    return result
