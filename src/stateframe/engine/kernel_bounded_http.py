"""Optional killable HTTP transport; no model or filesystem effects in the child.

The child keeps the existing non-streamed response assembly. The parent therefore
uses provider-origin health probes during the wait instead of a first-byte timeout.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import datetime as _datetime
import email.utils
import errno
import functools
import ipaddress
import http.client
import json
import math
import os
from pathlib import Path
import re
import select
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import TypeVar

MAX_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_ERROR_BYTES = 8 * 1024
# The child reads at most 64 KiB of JSON; re-encoding can escape each byte sixfold.
# Per-path JSON body caps for capability probes. A loaded llama.cpp server with many
# slots answers /slots with a large list; truncating it would read as "not llama.cpp".
PROBE_JSON_BODY_LIMITS = {"/props": 65536, "/slots": 4 << 20}
# The child re-serializes the parsed body, so leave room for escaping growth.
_MAX_PROBE_RESPONSE_BYTES = max(6 * 65536, 2 * max(PROBE_JSON_BODY_LIMITS.values())) + 128
RELAY_ERROR_LABELS = frozenset({
    "upstream_reset", "upstream_timeout", "upstream_refused", "upstream_error",
    "downstream_disconnect", "relay_wall_cap", "relay_ttft_timeout",
})


DEFAULT_PROVIDER_LIVENESS_S = 90.0
DEFAULT_SEND_STALL_S = 90.0


class ProviderLivenessTimeout(TimeoutError):
    """No provider-origin HTTP response arrived before the liveness deadline."""


class RequestBodyDeadlineTimeout(TimeoutError):
    """The child did not finish its upload within the request deadline."""

    def __init__(self) -> None:
        super().__init__("HTTP request deadline exceeded before body completion")


class SendStallTimeout(TimeoutError):
    """Request-body bytes stopped moving before the body was fully sent."""

    error_type = "SendStallTimeout"
    http_status = None
    relay_error = None

    def __init__(self, bytes_sent: int, bytes_total: int, seconds_stalled: float,
                 origin: str = "unknown") -> None:
        super().__init__("HTTP request body send stalled")
        self.bytes_sent = bytes_sent
        self.bytes_total = bytes_total
        self.seconds_stalled = seconds_stalled
        self.origin = origin


class ResponseStallTimeout(TimeoutError):
    """Response bytes stopped arriving for socket_timeout seconds (idle bound, not elapsed time)."""

    def __init__(self, seconds_stalled: float) -> None:
        super().__init__(f"HTTP response stalled: no bytes for {seconds_stalled}s")
        self.seconds_stalled = seconds_stalled


class StreamIdleGap(TimeoutError):
    """A streamed reply went silent (no SSE frame or keepalive) for the idle gap.

    ``stream_started`` is True once a data frame arrived: the provider was generating, so a
    resend may bill twice. Before that the gap is a pre-response silence.
    """

    def __init__(self, seconds_idle: float, *, stream_started: bool) -> None:
        phase = "mid-stream" if stream_started else "before the first frame"
        super().__init__(f"HTTP stream idle for {seconds_idle}s {phase}")
        self.seconds_idle = seconds_idle
        self.stream_started = stream_started


# A streamed body carries per-chunk framing; the assembled reply still obeys MAX_RESPONSE_BYTES.
MAX_STREAM_BYTES = 4 * MAX_RESPONSE_BYTES
_SSE_CONTENT_TYPE = "text/event-stream"


# Imported lazily: the isolated child adds this directory to sys.path only in __main__.
def _sse_has_data_frame(raw: bytes) -> bool:
    if __package__:
        from .kernel_sse_reply import has_data_frame
    else:
        from kernel_sse_reply import has_data_frame
    return has_data_frame(raw)


def _sse_assemble(raw: bytes) -> dict[str, object]:
    if __package__:
        from .kernel_sse_reply import assemble_sse_reply
    else:
        from kernel_sse_reply import assemble_sse_reply
    return assemble_sse_reply(raw)


def _sse_protocol_error() -> type[ValueError]:
    if __package__:
        from .kernel_sse_reply import SseProtocolError
    else:
        from kernel_sse_reply import SseProtocolError
    return SseProtocolError


class BoundedTransportError(ConnectionError):
    """Safe child-process transport metadata, without response bodies or headers."""

    def __init__(self, *, error_type: str, http_status: int | None,
                 relay_error: str | None, server_error: str | None = None,
                 error_detail: str | None = None,
                 pre_response_failure: bool = False,
                 response_bytes_received: bool = False,
                 retry_after_s: float | None = None,
                 partial_usage: Mapping[str, object] | None = None) -> None:
        suffix = f" HTTP {http_status}" if http_status is not None else ""
        detail_suffix = f": {error_detail}" if error_detail else ""
        super().__init__(f"bounded HTTP child failed: {error_type}{suffix}{detail_suffix}")
        self.error_type = error_type
        self.http_status = http_status
        self.relay_error = relay_error
        self.error_detail = error_detail
        # Redacted, <= 2 KB provider error text (see safe_server_error).
        self.server_error = server_error
        self.pre_response_failure = pre_response_failure
        self.response_bytes_received = response_bytes_received
        self.retry_after_s = retry_after_s
        # Provider-reported usage seen in a reply that was then discarded (see salvage_partial_usage).
        self.partial_usage = dict(partial_usage) if partial_usage else None


_USAGE_INT_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")
_USAGE_COST_KEYS = ("cost", "estimated_cost")
_USAGE_FIND = re.compile(rb'"usage"\s*:\s*\{')


def salvage_partial_usage(partial: bytes) -> dict[str, object] | None:
    """Return the numeric usage object of a truncated reply, if it arrived whole.

    A failed attempt's content is discarded, but the provider already billed any usage it
    reported. Only counters and cost survive; every other field is dropped.
    """
    if not isinstance(partial, (bytes, bytearray)) or not partial:
        return None
    raw = bytes(partial)
    matches = list(_USAGE_FIND.finditer(raw))
    if not matches:
        return None
    start = matches[-1].end() - 1
    try:
        parsed, _ = json.JSONDecoder().raw_decode(raw[start:].decode("utf-8", errors="replace"))
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    kept: dict[str, object] = {}
    for name in _USAGE_INT_KEYS:
        if type(parsed.get(name)) is int and parsed[name] >= 0:
            kept[name] = parsed[name]
    for name in _USAGE_COST_KEYS:
        value = parsed.get(name)
        if type(value) in (int, float) and math.isfinite(value) and value >= 0:
            kept[name] = value
    for outer, inner in (("prompt_tokens_details", "cached_tokens"),
                         ("completion_tokens_details", "reasoning_tokens")):
        detail = parsed.get(outer)
        if isinstance(detail, dict) and type(detail.get(inner)) is int and detail[inner] >= 0:
            kept[outer] = {inner: detail[inner]}
    return kept or None


SERVER_ERROR_BYTES = 2048
# Server bodies that prove the REQUEST is wrong (deterministic, never retried).
_CONTRACT_MARKERS = (
    "json schema error", "failed to parse grammar", "invalid_request",
    "cannot set both", "invalid tool", "unsupported",
)
_CAPACITY_MARKERS = ("context size", "context length", "exceed_context", "n_ctx",
                     "exceeds the available context")
_SECRET_PATTERN = None


def capacity_400_reason(http_status: int | None, server_error: str | None) -> str | None:
    """Recognize provider context-window 400s, not arbitrary length errors."""
    if http_status != 400 or not isinstance(server_error, str):
        return None
    message = server_error
    recognized_code = False
    try:
        payload = json.loads(server_error)
    except ValueError:
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
        error = payload["error"]
        code = error.get("code")
        if isinstance(code, str):
            if code.casefold() in {"unsupported_parameter", "invalid_tool", "invalid_schema",
                                   "invalid_parameter", "invalid_request"}:
                return None
        message = error.get("message") if isinstance(error.get("message"), str) else ""
        recognized_code = isinstance(code, str) and code.casefold() == "context_length_exceeded"
    if re.search(r"\b(?:invalid|unsupported|unrecognized|unknown)\s+"
                 r"(?:response_format|schema|property|parameter|keyword)\b|"
                 r"\b(?:response_format|schema|property|parameter|keyword)\b"
                 r".{0,80}\b(?:invalid|unsupported|not valid|not supported)\b",
                 message, re.I):
        return None
    if recognized_code:
        return "context_length_exceeded"
    if message.strip().casefold() == "context_length_exceeded":
        return "context_length_exceeded"
    from kernel_capacity_retry import CAPACITY_400_PATTERNS
    for reason, pattern in CAPACITY_400_PATTERNS:
        if pattern.search(message):
            return reason
    return None


def safe_server_error(body: bytes | None, key: str = "") -> str | None:
    """First 2 KB of a provider error body, decoded, with credentials redacted."""
    if not body:
        return None
    global _SECRET_PATTERN
    if _SECRET_PATTERN is None:
        import re
        _SECRET_PATTERN = re.compile(
            r"(?i)(bearer\s+|authorization\W+|api[_-]?key\W+|token\W+)[A-Za-z0-9._\-]{6,}")
    text = body[:SERVER_ERROR_BYTES].decode("utf-8", errors="replace")
    if key and len(key) >= 4:
        text = text.replace(key, "[redacted]")
    return _SECRET_PATTERN.sub(lambda match: match.group(1) + "[redacted]", text)


_DETAIL_URL = re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://[^\s<>\"']+")
_DETAIL_USERINFO = re.compile(r"[^\s/@:]+:[^\s/@]+@[^\s/]+")
_DETAIL_QUERY = re.compile(r"\?[^\s<>\"']+")
_DETAIL_CREDENTIAL = re.compile(
    r"(?i)\b(authorization|api[_-]?key|access[_-]?token|token|key|secret|password)"
    r"(\s*[:=]\s*)(?:(?:bearer|basic|token)\s+)?[^\s,;]+")
_DETAIL_BEARER = re.compile(r"(?i)\bbearer\s+[^\s,;]+")


_TLS_PERMANENT_MARKERS = ("certificate verify failed", "certificate_verify_failed",
                          "hostname mismatch", "wrong version number")


def _transient_tls(reason: object) -> bool:
    """A TLS failure that says nothing about the peer's identity or protocol (retry-safe)."""
    if not isinstance(reason, ssl.SSLError) or isinstance(reason, ssl.SSLCertVerificationError):
        return False
    detail = f"{reason} {getattr(reason, 'reason', '') or ''}".casefold()
    return not any(marker in detail for marker in _TLS_PERMANENT_MARKERS)


def _transient_dns(reason: object) -> bool:
    """A temporary name-resolution failure (EAI_AGAIN): no connection was made, resend is safe.

    Permanent lookups (unknown host, no address) stay terminal: retrying cannot change them.
    """
    return (isinstance(reason, socket.gaierror)
            and getattr(reason, "errno", None) == getattr(socket, "EAI_AGAIN", object()))


def safe_transport_detail(error: BaseException | str, key: str = "") -> str | None:
    """Return a short diagnostic without destinations or credentials.

    Called in the HTTP child before crossing the pipe and again in the parent
    with the endpoint key, which is deliberately unavailable to the child guard.
    """
    reason: object = error.reason if isinstance(error, urllib.error.URLError) else error
    if isinstance(reason, ssl.SSLCertVerificationError):
        reason = reason.verify_message or reason.reason or reason
    elif isinstance(reason, ssl.SSLError):
        reason = reason.reason or reason
    detail = str(reason)[:4096]
    detail = _DETAIL_URL.sub("[redacted URL]", detail)
    detail = _DETAIL_USERINFO.sub("[redacted userinfo]", detail)
    detail = _DETAIL_QUERY.sub("?[redacted query]", detail)
    detail = _DETAIL_CREDENTIAL.sub(
        lambda match: match.group(1) + match.group(2) + "[redacted]", detail)
    detail = _DETAIL_BEARER.sub("Bearer [redacted]", detail)
    if key and len(key) >= 4:
        detail = detail.replace(key, "[redacted]")
    detail = safe_server_error(detail.encode("utf-8", errors="replace"), key) or ""
    detail = " ".join(detail.split())[:300]
    return detail or None


def transport_class(http_status: int | None, server_error: str | None = None,
                    error_type: str | None = None) -> str:
    """``contract`` (request is wrong), ``capacity`` or ``upstream``; never model.

    contract: 400/422 and other 4xx, plus a 500 whose body names a schema/grammar
    defect. capacity: 413/503/429 or a context-overflow body. upstream: 5xx gateway
    failures and every status-less connection/timeout failure.
    """
    text = (server_error or "").lower()
    if http_status == 400:
        return "capacity" if capacity_400_reason(http_status, server_error) else "contract"
    if any(marker in text for marker in _CAPACITY_MARKERS) or http_status in {413, 429, 503}:
        return "capacity"
    if http_status is None:
        return "upstream"
    if http_status == 408:
        return "upstream"
    if 400 <= http_status < 500:
        return "contract"
    if http_status == 500 and any(marker in text for marker in _CONTRACT_MARKERS):
        return "contract"
    return "upstream"


def _relay_error_label(body: bytes) -> str | None:
    """Accept only the relay's small, closed label vocabulary."""
    if len(body) > MAX_ERROR_BYTES:
        return None
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    error = payload.get("error") if isinstance(payload, dict) else None
    label = error.get("label") if isinstance(error, dict) else None
    return label if isinstance(label, str) and label in RELAY_ERROR_LABELS else None


def provider_liveness_timeout_seconds() -> float:
    """Return the allowed silence between healthy provider-origin probes."""
    raw = os.environ.get("STATEFRAME_PROVIDER_LIVENESS_S")
    if raw is None:
        return DEFAULT_PROVIDER_LIVENESS_S
    try:
        seconds = float(raw)
    except ValueError as error:
        raise ValueError(
            "STATEFRAME_PROVIDER_LIVENESS_S must be finite and positive") from error
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("STATEFRAME_PROVIDER_LIVENESS_S must be finite and positive")
    return seconds


def _provider_liveness_probe_timeout(liveness_timeout: float) -> float:
    """Allow slow provider status responses while bounding each liveness probe."""
    return max(10.0, liveness_timeout / 4)


def queue_wait_max_seconds() -> float | None:
    """User cap on total silent wait for a reachable provider request, or None (no engine cap).

    A dead server is still caught by the provider liveness probe, not by this cap.
    """
    raw = os.environ.get("STATEFRAME_QUEUE_WAIT_MAX_S")
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except ValueError as error:
        raise ValueError("STATEFRAME_QUEUE_WAIT_MAX_S must be finite and positive") from error
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("STATEFRAME_QUEUE_WAIT_MAX_S must be finite and positive")
    return seconds


def _hard_deadline(run_deadline: float | None, now: float) -> float | None:
    """Absolute total cap for a send: the earlier of the run deadline and the user's queue wait cap.

    None means no total cap. Only the provider liveness rules then end the request.
    """
    cap = queue_wait_max_seconds()
    bounds = [bound for bound in (run_deadline, None if cap is None else now + cap)
              if bound is not None]
    return min(bounds) if bounds else None


def _time_left(hard_deadline: float | None, now: float) -> float | None:
    """Seconds until the total cap, or None when there is no total cap."""
    return None if hard_deadline is None else hard_deadline - now


def send_stall_seconds() -> float:
    """Maximum silence between successful request-body socket writes."""
    raw = os.environ.get("STATEFRAME_SEND_STALL_S")
    if raw is None:
        return DEFAULT_SEND_STALL_S
    try:
        seconds = float(raw)
    except ValueError as error:
        raise ValueError("STATEFRAME_SEND_STALL_S must be between 10 and 600 seconds") from error
    if not math.isfinite(seconds) or not 10 <= seconds <= 600:
        raise ValueError("STATEFRAME_SEND_STALL_S must be between 10 and 600 seconds")
    return seconds


def _retry_after_seconds(value: str | None) -> float | None:
    """Parse Retry-After using the OTLP transport's delta/date rules, without header text."""
    if value is None or len(value) > 128:
        return None
    if value.isascii() and (value.isdecimal() or re.fullmatch(r"[0-9]+\.[0-9]+", value)):
        try:
            seconds = float(value)
            return seconds if math.isfinite(seconds) and seconds >= 0 else None
        except (ValueError, OverflowError):
            return None
    try:
        parsed = email.utils.parsedate_to_datetime(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=_datetime.timezone.utc)
        seconds = (parsed - _datetime.datetime.now(_datetime.timezone.utc)).total_seconds()
        return max(0.0, seconds) if math.isfinite(seconds) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _provider_probe_origin(endpoint: str) -> tuple[str, str, int | None] | None:
    """Validate a provider URL and return only its origin components."""
    try:
        parsed = urllib.parse.urlsplit(endpoint)
        if parsed.scheme in {"http", "https"} and parsed.hostname:
            return parsed.scheme, parsed.hostname, parsed.port
    except ValueError:
        pass
    return None


def _numeric_http_origin(origin: tuple[str, str, int | None] | None) -> bool:
    if origin is None or origin[0] != "http":
        return False
    try:
        ipaddress.ip_address(origin[1])
    except ValueError:
        return False
    return True


def _close_probe_connection(connection: http.client.HTTPConnection | None) -> None:
    if connection is None:
        return
    try:
        connection.close()
    except OSError:
        pass


def _provider_probe_status(origin: tuple[str, str, int | None], path: str,
                           key: str, timeout: float, read_ok: bool = False) -> tuple[int, bool] | None:
    """Probe in a disposable child; the parent enforces the whole-operation limit."""
    scheme, host, port = origin
    connection_type = (http.client.HTTPSConnection if scheme == "https"
                       else http.client.HTTPConnection)
    connection = None
    try:
        connection = connection_type(host, port, timeout=timeout)
        headers = {"Accept": "application/json"}
        if key:
            headers["Authorization"] = "Bearer " + key
        connection.request("GET", path, headers=headers)
        response = connection.getresponse()
        status = response.status
        healthy = b"ok" in response.read(1024) if read_ok else False
        response.close()
        return status, healthy
    except (OSError, ValueError, http.client.HTTPException):
        return None
    finally:
        _close_probe_connection(connection)


_PROBE_CHILD_FAILURE: dict[str, str] = {}


def _provider_probe_json_response(origin: tuple[str, str, int | None], path: str,
                                  key: str, timeout: float) -> list[object] | None:
    """Read one small JSON probe response without redirecting or leaking credentials."""
    scheme, host, port = origin
    connection_type = (http.client.HTTPSConnection if scheme == "https"
                       else http.client.HTTPConnection)
    connection = None
    try:
        connection = connection_type(host, port, timeout=timeout)
        headers = {"Accept": "application/json"}
        if key:
            headers["Authorization"] = "Bearer " + key
        connection.request("GET", path, headers=headers)
        response = connection.getresponse()
        status = response.status
        limit = PROBE_JSON_BODY_LIMITS.get(path, 65536)
        raw = response.read(limit + 1)
        response.close()
        if len(raw) > limit:
            return [status, None]
        if status != 200:
            return [status, None]
        try:
            return [status, json.loads(raw)]
        except (UnicodeDecodeError, ValueError):
            # The endpoint answered, but its payload cannot prove a dialect.
            return [status, None]
    except (OSError, http.client.HTTPException) as error:
        # Only the exception class is kept, so the probe child can name the
        # failure (refused, reset, timed out) without any message text.
        _PROBE_CHILD_FAILURE["error"] = type(error).__name__
        return None
    finally:
        _close_probe_connection(connection)


def _probe_output(process: subprocess.Popen[bytes], packet: bytes, timeout: float,
                  cancel: threading.Event | None = None) -> bytes | None:
    """Keep complete proof at expiry without waiting for another byte or child exit."""
    try:
        if cancel is None:
            output, _ = process.communicate(packet, timeout=timeout)
        else:
            stop_at = time.monotonic() + timeout
            while not cancel.is_set():
                remaining = stop_at - time.monotonic()
                try:
                    output, _ = process.communicate(packet, timeout=min(0.05, remaining))
                    break
                except subprocess.TimeoutExpired:
                    if remaining <= 0.05:
                        raise
                    packet = None
            else:
                return None
        if process.returncode != 0:
            return None
    except subprocess.TimeoutExpired as error:
        collected = error.output
        output = collected if isinstance(collected, bytes) else b""
        stream = process.stdout
        if stream is not None and not stream.closed:
            descriptor = stream.fileno()
            os.set_blocking(descriptor, False)
            # communicate checks its clock before consuming readiness. After descheduling,
            # the complete reply may still be in the pipe rather than TimeoutExpired.output.
            while len(output) <= _MAX_PROBE_RESPONSE_BYTES:
                if not select.select([descriptor], [], [], 0.0)[0]:
                    break
                try:
                    chunk = os.read(descriptor, min(65536, _MAX_PROBE_RESPONSE_BYTES + 1 - len(output)))
                except BlockingIOError:
                    break
                if not chunk:
                    break
                output += chunk
        if not output or len(output) > _MAX_PROBE_RESPONSE_BYTES:
            raise
        try:
            json.loads(output)
        except ValueError:
            # A partial reply at expiry is still a timeout.
            raise error from None
    return output if output and len(output) <= _MAX_PROBE_RESPONSE_BYTES else None


def _close_probe(process: subprocess.Popen[bytes]) -> None:
    """Ready-byte recovery can observe exit without communicate closing its pipes."""
    try:
        _terminate_child(process)
    finally:
        for name in ("stdin", "stdout", "stderr"):
            stream = getattr(process, name, None)
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


_PROBE_STATE = threading.local()


def last_probe_error() -> str | None:
    """Exception class name of this thread's most recent failed bounded_json_probe."""
    return getattr(_PROBE_STATE, "error", None)


PROBE_TIMEOUT_ENV = "STATEFRAME_PROVIDER_PROBE_TIMEOUT_S"
# A loaded llama.cpp server can take several seconds to answer /props or /slots.
# Slow is healthy: only a definite answer (an HTTP status or a malformed body) can
# prove a capability missing, so one attempt waits this long before it is a timeout.
DEFAULT_PROBE_TIMEOUT_S = 30.0


def probe_timeout_s(environ: Mapping[str, str] | None = None) -> float:
    """Per-attempt capability probe timeout; an invalid or out-of-range value uses the default."""
    raw = str((os.environ if environ is None else environ).get(PROBE_TIMEOUT_ENV, "")).strip()
    try:
        value = float(raw) if raw else DEFAULT_PROBE_TIMEOUT_S
    except ValueError:
        return DEFAULT_PROBE_TIMEOUT_S
    return value if 0 < value <= 600 else DEFAULT_PROBE_TIMEOUT_S


def bounded_json_probe(endpoint: str, key: str, path: str, *,
                       timeout: float | None = None,
                       deadline: float | None = None) -> tuple[int, object] | None:
    """Probe the request origin in the existing killable child with a hard deadline.

    A None return means no usable HTTP answer; the failure's exception class name
    (never its message) is then readable from ``last_probe_error()`` on this thread.
    """
    _PROBE_STATE.error = None
    origin = _provider_probe_origin(endpoint)
    if origin is None or path not in {"/props", "/slots"}:
        return None
    stop_at = time.monotonic() + (probe_timeout_s() if timeout is None else timeout)
    if deadline is not None:
        stop_at = min(stop_at, deadline)
    if stop_at <= time.monotonic():
        _PROBE_STATE.error = "TimeoutError"
        return None
    try:
        process = subprocess.Popen(
            [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--probe-child"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError as error:
        _PROBE_STATE.error = type(error).__name__
        return None
    packet = json.dumps({"origin": origin, "paths": [path], "key": key,
                         "stop_at": stop_at, "json_body": True}).encode()
    try:
        remaining = stop_at - time.monotonic()
        if remaining <= 0:
            _PROBE_STATE.error = "TimeoutError"
            return None
        output = _probe_output(process, packet, remaining)
        if not output:
            _PROBE_STATE.error = "ProbeNoResponse"
        else:
            result = json.loads(output)
            if isinstance(result, list) and len(result) == 2 and type(result[0]) is int:
                return result[0], result[1]
            _PROBE_STATE.error = _reported_probe_error(result) or "ProbeMalformed"
    except (OSError, subprocess.TimeoutExpired, ValueError) as error:
        _PROBE_STATE.error = type(error).__name__
    finally:
        _close_probe(process)
    return None


def _reported_probe_error(result: object) -> str | None:
    """Accept the child's failure report only when it is a bare class name."""
    if not isinstance(result, dict) or set(result) != {"error"}:
        return None
    name = result["error"]
    if isinstance(name, str) and name.isidentifier() and len(name) <= 64:
        return name
    return None


def _probe_socket_ready(connection, *, writing: bool, stop_at: float,
                        cancel: threading.Event | None) -> bool:
    reads, writes = ([], [connection]) if writing else ([connection], [])
    while cancel is None or not cancel.is_set():
        remaining = stop_at - time.monotonic()
        if remaining <= 0:
            break
        ready = select.select(reads, writes, [],
                              remaining if cancel is None else min(0.05, remaining))
        if ready[0] or ready[1]:
            return True
    return False


def _direct_http_probe(origin: tuple[str, str, int | None], path: str,
                       key: str, stop_at: float, read_ok: bool,
                       cancel: threading.Event | None = None) -> tuple[int, bool] | None:
    """Bound a numeric HTTP origin without process startup on short liveness windows."""
    _, host, port = origin
    try:
        address = ipaddress.ip_address(host)
        if "\r" in key or "\n" in key:
            return None
        authority = f"[{host}]" if address.version == 6 else host
        authority += f":{port}" if port is not None else ""
        headers = (f"GET {path} HTTP/1.1\r\nHost: {authority}\r\n"
                   "Accept: application/json\r\nConnection: close\r\n"
                   + (f"Authorization: Bearer {key}\r\n" if key else "")
                   + "\r\n").encode("latin-1")
    except (ValueError, UnicodeEncodeError):
        return None
    family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
    target = (host, 80 if port is None else port)
    try:
        with socket.socket(family, socket.SOCK_STREAM) as connection:
            connection.setblocking(False)
            code = connection.connect_ex(target)
            if code not in (0, errno.EINPROGRESS, errno.EWOULDBLOCK):
                return None
            if code:
                if not _probe_socket_ready(connection, writing=True, stop_at=stop_at, cancel=cancel):
                    return None
                if connection.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR):
                    return None
            sent = 0
            while sent < len(headers):
                if not _probe_socket_ready(connection, writing=True, stop_at=stop_at, cancel=cancel):
                    return None
                try:
                    written = connection.send(headers[sent:])
                except BlockingIOError:
                    continue
                if written == 0:
                    return None
                sent += written
            data = bytearray()
            header_end = -1
            status = None
            while len(data) < 64 * 1024 + 1024:
                if not _probe_socket_ready(connection, writing=False, stop_at=stop_at, cancel=cancel):
                    return None
                try:
                    chunk = connection.recv(4096)
                except BlockingIOError:
                    continue
                if not chunk:
                    return (status, False) if status is not None else None
                data.extend(chunk)
                if status is None and b"\r\n" in data:
                    first_line = bytes(data).split(b"\r\n", 1)[0].split(b" ", 2)
                    if len(first_line) < 2 or not first_line[0].startswith(b"HTTP/"):
                        return None
                    try:
                        status = int(first_line[1])
                    except ValueError:
                        return None
                    if not 100 <= status <= 599:
                        return None
                    if not read_ok:
                        return status, False
                if status is not None and header_end < 0:
                    header_end = data.find(b"\r\n\r\n")
                if header_end >= 0 and b"ok" in data[header_end + 4:]:
                    return status, True
    except OSError:
        return None
    return None


def _bounded_probe(endpoint: str, key: str, stop_at: float, *,
                   paths: tuple[str, ...], read_ok: bool = False) -> tuple[int, bool] | None:
    """Kill a trickling probe at its absolute deadline, including DNS and body reads."""
    origin = _provider_probe_origin(endpoint)
    if origin is None or stop_at <= time.monotonic():
        return None
    cancel = getattr(_PROBE_STATE, "cancel_liveness", None)
    if _numeric_http_origin(origin):
        for path in paths:
            if time.monotonic() >= stop_at or (cancel is not None and cancel.is_set()):
                break
            result = _direct_http_probe(origin, path, key, stop_at, read_ok, cancel)
            if result is not None:
                return result
        return None
    try:
        process = subprocess.Popen(
            [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--probe-child"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError:
        return None
    packet = json.dumps({"origin": origin, "paths": paths, "key": key,
                         "stop_at": stop_at, "read_ok": read_ok}).encode()
    try:
        remaining = stop_at - time.monotonic()
        if remaining <= 0:
            return None
        output = _probe_output(process, packet, remaining, cancel)
        if output:
            result = json.loads(output)
            if (isinstance(result, list) and len(result) == 2
                    and type(result[0]) is int and type(result[1]) is bool):
                return result[0], result[1]
    except (OSError, subprocess.TimeoutExpired, ValueError):
        pass
    finally:
        _close_probe(process)
    return None


def _probe_liveness(endpoint: str, key: str, timeout: float) -> int | None:
    """Any HTTP status from the request's origin proves the process is reachable."""
    result = _bounded_probe(endpoint, key, time.monotonic() + timeout,
                            paths=("/slots", "/health"))
    return result[0] if result is not None else None


def provider_health_ok(endpoint: str, key: str, stop_at: float) -> bool:
    """Check recovery health without following redirects or escaping the deadline."""
    result = _bounded_probe(endpoint, key, stop_at, paths=("/health",), read_ok=True)
    return result is not None and 200 <= result[0] < 300 and result[1]


def _safe_origin(endpoint: str) -> str:
    origin = _provider_probe_origin(endpoint)
    if origin is None:
        return "unknown"
    scheme, host, port = origin
    host = f"[{host}]" if ":" in host else host
    return f"{scheme}://{host}" + (f":{port}" if port is not None else "")



def _terminate_child(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.kill()
        process.communicate()


def _child_diagnostic(diagnostic: bytes) -> dict[str, object]:
    """The child may precede its final diagnostic with a flushed send marker."""
    try:
        detail = json.loads(diagnostic.rsplit(b"\n", 1)[-1])
    except (ValueError, UnicodeError):
        return {}
    return detail if isinstance(detail, dict) else {}


def _body_completion_state(
        diagnostic: bytes, attempt: int, completed_at: float | None,
) -> tuple[int, float | None]:
    """Use only the newest send attempt's timed completion marker."""
    for line in diagnostic.splitlines():
        try:
            marker = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if not isinstance(marker, dict) or type(marker.get("body_attempt")) is not int:
            continue
        marker_attempt = marker["body_attempt"]
        if marker_attempt < 1 or marker_attempt < attempt:
            continue
        if marker_attempt > attempt:
            attempt, completed_at = marker_attempt, None
        if marker.get("body_fully_sent") is False:
            completed_at = None
        elif marker.get("body_fully_sent") is True:
            value = marker.get("completed_at")
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                completed_at = float(value)
    return attempt, completed_at


def _deliver_packet(process: subprocess.Popen[bytes], packet: bytes) -> threading.Event | None:
    """Write the child's packet on a thread with blocking writes; set the event once all of it is in the pipe.

    ``communicate(input=...)`` feeds stdin 512 bytes per select and only while the parent is
    inside ``communicate``, so a multi-MiB wire can take longer than the request deadline on a
    loaded host. Taking stdin away from the Popen object leaves ``communicate`` draining
    stdout and stderr only. Returns None for a process object without a stdin pipe.
    """
    stdin = getattr(process, "stdin", None)
    if stdin is None:
        return None
    process.stdin = None
    delivered = threading.Event()

    def write() -> None:
        try:
            stdin.write(packet)
            stdin.flush()
            delivered.set()
        except (OSError, ValueError):
            pass  # the child exited or was terminated; its own exit status reports why
        finally:
            try:
                stdin.close()
            except (OSError, ValueError):
                pass

    threading.Thread(target=write, name="bounded-http-packet", daemon=True).start()
    return delivered


def _communicate_with_liveness(
        process: subprocess.Popen[bytes], packet: bytes, endpoint: str, key: str, *,
        deadline: float | None, hard_deadline: float | None, liveness_timeout: float,
        probe_state: dict[str, int | float | None]) -> tuple[bytes, bytes]:
    """Renew liveness after a provider probe or new cumulative response bytes.

    ``deadline`` (per attempt) bounds upload completion and the first liveness verdict.
    None means no per-attempt cap (inf): only ``hard_deadline`` and liveness end the wait.
    ``hard_deadline`` (total) is None when there is no user cap: then only liveness ends a wait.
    """
    deadline = math.inf if deadline is None else deadline
    probe_interval = min(10.0, max(0.01, liveness_timeout / 3))
    last_liveness = time.monotonic()
    first_probe_margin = min(0.05, max(0.0, (deadline - last_liveness) / 3))
    next_probe = min(last_liveness + probe_interval,
                     max(last_liveness, deadline - first_probe_margin))
    communication_started = False
    delivered: threading.Event | None = None
    observed_output_bytes = 0
    cancel_probe = threading.Event()
    probe_done = threading.Event()
    probe_result: tuple[int | None, float] | None = None
    probing = False

    def probe(timeout: float) -> None:
        nonlocal probe_result
        _PROBE_STATE.cancel_liveness = cancel_probe
        try:
            status = _probe_liveness(endpoint, key, timeout)
            probe_result = (status, time.monotonic())
        finally:
            probe_done.set()

    def record_markers(diagnostic: bytes | None) -> None:
        if diagnostic:
            attempt, completed_at = _body_completion_state(
                diagnostic, int(probe_state["body_attempt"] or 0),
                probe_state["completed_at"])
            probe_state["body_attempt"] = attempt
            probe_state["completed_at"] = completed_at

    try:
        while True:
            now = time.monotonic()
            remaining = _time_left(hard_deadline, now)
            if remaining is not None and remaining <= 0:
                _terminate_child(process)
                raise TimeoutError("HTTP absolute deadline exceeded")
            if probing and probe_done.is_set():
                probing = False
                status, probed_at = probe_result if probe_result is not None else (None, now)
                # Queue waiting requires a first HTTP verdict by the request cap.
                if status is not None and (probe_state["status"] is not None or probed_at <= deadline):
                    probe_state["status"] = status
                    last_liveness = max(last_liveness, probed_at)
                if probed_at - last_liveness >= liveness_timeout:
                    _terminate_child(process)
                    raise ProviderLivenessTimeout(
                        "provider-origin liveness lost before the total request deadline")
                next_probe = probed_at + probe_interval
            if now >= deadline and probe_state["status"] is None:
                _terminate_child(process)
                raise TimeoutError("HTTP request deadline exceeded before body completion or provider liveness")
            if now >= deadline and delivered is not None and not delivered.is_set():
                # The child cannot have sent a body it has not yet received: no verdict to wait for.
                _terminate_child(process)
                raise TimeoutError("HTTP request deadline exceeded before body completion")
            if now >= deadline and communication_started:
                # Let the child decide whether its final socket send beat the cap.
                try:
                    output, diagnostic = process.communicate(
                        timeout=0.01 if remaining is None else min(0.01, remaining))
                except subprocess.TimeoutExpired as error:
                    record_markers(error.stderr)
                else:
                    record_markers(diagnostic)
                    if (process.returncode == 0 and (probe_state["completed_at"] is None
                                                    or probe_state["completed_at"] > deadline)):
                        raise TimeoutError("HTTP request deadline exceeded before body completion")
                    return output, diagnostic
            completed_at = probe_state["completed_at"]
            body_sent_before_cap = isinstance(completed_at, float) and completed_at <= deadline
            wait_for = 0.05 if probing else max(0.01, next_probe - now)
            if remaining is not None:
                wait_for = min(remaining, wait_for)
            if (probe_state["status"] is None or not body_sent_before_cap) and now < deadline:
                wait_for = min(wait_for, deadline - now)
            try:
                if communication_started:
                    output, diagnostic = process.communicate(timeout=wait_for)
                else:
                    communication_started = True
                    delivered = _deliver_packet(process, packet)
                    output, diagnostic = process.communicate(
                        None if delivered is not None else packet, timeout=wait_for)
                record_markers(diagnostic)
                return output, diagnostic
            except subprocess.TimeoutExpired as error:
                communication_started = True
                record_markers(error.stderr)
                now = time.monotonic()
                partial_output = error.output
                if (isinstance(partial_output, bytes)
                        and len(partial_output) > observed_output_bytes):
                    observed_output_bytes = len(partial_output)
                    last_liveness = now
                if hard_deadline is not None and now >= hard_deadline:
                    _terminate_child(process)
                    raise TimeoutError("HTTP absolute deadline exceeded")
                if not probing and now >= next_probe:
                    probe_timeout = _provider_liveness_probe_timeout(liveness_timeout)
                    if hard_deadline is not None:
                        probe_timeout = min(probe_timeout, hard_deadline - now)
                    probe_done.clear()
                    probe_result = None
                    probing = True
                    threading.Thread(target=probe, args=(probe_timeout,),
                                     name="bounded-http-liveness", daemon=True).start()
                    # Immediate probe results do not need another child polling interval.
                    probe_done.wait(timeout=0.001)
    finally:
        cancel_probe.set()


def _child_transport_error(diagnostic: bytes, key: str, endpoint: str) -> Exception:
    failure = _child_diagnostic(diagnostic)
    kind = failure.get("error_type", "ChildProcessError")
    if not isinstance(kind, str) or not kind.isidentifier() or len(kind) > 80:
        kind = "ChildProcessError"
    if kind == "ProviderRedirectRefused":
        target_host = failure.get("redirect_target_host")
        if not isinstance(target_host, str) or (key and key.lower() in target_host.lower()):
            target_host = "unknown"
        if __package__:
            from .kernel_redirect_policy import ProviderRedirectRefused
        else:
            from kernel_redirect_policy import ProviderRedirectRefused
        host = f"[{target_host}]" if ":" in target_host else target_host
        error = ProviderRedirectRefused("//" + host)
        error.response_bytes_received = failure.get("response_bytes_received") is True
        return error
    status = failure.get("http_status")
    relay_error = failure.get("relay_error")
    if not isinstance(relay_error, str) or relay_error not in RELAY_ERROR_LABELS:
        relay_error = None
    server_error = failure.get("server_error")
    server_error = (safe_server_error(server_error.encode("utf-8"), key)
                    if isinstance(server_error, str) else None)
    error_detail = failure.get("error_detail")
    error_detail = (safe_transport_detail(error_detail, key)
                    if isinstance(error_detail, str) else None)
    retry_after = failure.get("retry_after_s")
    retry_after_s = None
    if type(retry_after) in (int, float) and retry_after >= 0:
        try:
            candidate = float(retry_after)
        except (OverflowError, ValueError):
            candidate = math.inf
        if math.isfinite(candidate):
            retry_after_s = candidate
    if kind == "SendStallTimeout":
        sent = failure.get("bytes_sent")
        total = failure.get("bytes_total")
        stalled = failure.get("seconds_stalled")
        if (type(sent) is int and type(total) is int and 0 <= sent < total <= 256 * 1024 * 1024
                and isinstance(stalled, (int, float)) and math.isfinite(stalled)
                and stalled >= 0):
            return SendStallTimeout(sent, total, float(stalled), _safe_origin(endpoint))
    if kind == "StreamIdleGap":
        idle = failure.get("seconds_idle")
        gap = StreamIdleGap(
            float(idle) if isinstance(idle, (int, float)) and math.isfinite(idle) and idle > 0
            else 0.0, stream_started=failure.get("stream_started") is True)
        gap.response_bytes_received = failure.get("response_bytes_received") is True
        gap.pre_response_failure = failure.get("pre_response_failure") is True
        gap.partial_usage = (salvage_partial_usage(
            json.dumps({"usage": failure["partial_usage"]}).encode())
            if isinstance(failure.get("partial_usage"), dict) else None)
        return gap
    if kind == "RequestBodyDeadlineTimeout":
        return TimeoutError("HTTP request deadline exceeded before body completion")
    if kind == "ResponseStallTimeout":
        stalled = failure.get("seconds_stalled")
        if isinstance(stalled, (int, float)) and math.isfinite(stalled) and stalled > 0:
            return ResponseStallTimeout(float(stalled))
    if kind == "TimeoutError":
        # The child's own absolute deadline can fire just before the parent's: same typed error
        # either way (kernel_measurement classifies both by error_type "TimeoutError").
        error = TimeoutError("HTTP absolute deadline exceeded")
        error.pre_response_failure = failure.get("pre_response_failure") is True
        error.response_bytes_received = failure.get("response_bytes_received") is True
        return error
    return BoundedTransportError(
        error_type=kind,
        http_status=status if type(status) is int and 100 <= status <= 599 else None,
        relay_error=relay_error,
        server_error=server_error,
        error_detail=error_detail,
        pre_response_failure=failure.get("pre_response_failure") is True,
        response_bytes_received=failure.get("response_bytes_received") is True,
        retry_after_s=retry_after_s,
        partial_usage=salvage_partial_usage(
            json.dumps({"usage": failure["partial_usage"]}).encode())
        if isinstance(failure.get("partial_usage"), dict) else None,
    )


def _require_routed_local(url: str, allow_remote: bool) -> None:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("routed HTTP destination is invalid")
    try:
        local = ipaddress.ip_address(parsed.hostname).is_loopback
    except ValueError:
        local = parsed.hostname.lower() == "localhost"
    if not local and not allow_remote and os.environ.get("STATEFRAME_ALLOW_REMOTE_ENDPOINT") != "1":
        raise ValueError("routed HTTP destination is not on this machine")


class _RoutedRedirects(urllib.request.HTTPRedirectHandler):
    def __init__(self, allow_remote: bool) -> None:
        self.allow_remote = allow_remote

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _require_routed_local(newurl, self.allow_remote)
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        from kernel_redirect_policy import (
            REDIRECT_CREDENTIAL_ORIGIN_ATTRIBUTE,
            REDIRECT_SECRET_HEADERS,
            scope_redirect_credentials,
        )

        credential_origin = getattr(req, REDIRECT_CREDENTIAL_ORIGIN_ATTRIBUTE, req.full_url)
        scope_redirect_credentials(
            redirected,
            credential_origin=credential_origin,
            secret_headers=REDIRECT_SECRET_HEADERS,
        )
        return redirected


def request_bytes(wire: bytes, endpoint: str, key: str, *,
                  deadline: float | None, socket_timeout: float,
                  run_deadline: float | None = None,
                  liveness_timeout: float | None = None,
                  route_meta: dict[str, object] | None = None,
                  route_allow_remote: bool = False,
                  record_attempts: Callable[[list[dict[str, object]]], None] | None = None,
                  record_queue_wait: Callable[[float, int, str], None] | None = None,
                  before_attempt: Callable[[int], None] | None = None,
                  send_index: int | None = None,
                  stream: bool = False,
                  first_byte_gap: float | None = None) -> bytes:
    """Bound the full HTTP operation and abort it after provider liveness is lost.

    ``deadline`` None = no per-request elapsed cap: a streaming response is only ended by
    ``socket_timeout`` idle silence, ``run_deadline``/queue cap, or provider liveness.
    ``stream`` reads a ``text/event-stream`` reply frame by frame (socket_timeout is then the
    idle gap) and returns it assembled into the non-streamed reply JSON.
    ``first_byte_gap`` bounds the wait for the first response byte after the body is sent
    (streamed requests: the idle gap also bounds the provider queue wait).
    """
    if first_byte_gap is not None and (not math.isfinite(first_byte_gap) or first_byte_gap <= 0):
        raise ValueError("invalid first-byte gap")
    if send_index is not None and (type(send_index) is not int or send_index < 1):
        raise ValueError("send index must be a positive integer")
    if ((deadline is not None and not math.isfinite(deadline))
            or not math.isfinite(socket_timeout) or socket_timeout <= 0):
        raise ValueError("invalid HTTP deadline or socket timeout")
    if liveness_timeout is None:
        liveness_timeout = provider_liveness_timeout_seconds()
    if (isinstance(liveness_timeout, bool)
            or not isinstance(liveness_timeout, (int, float))
            or not math.isfinite(liveness_timeout) or liveness_timeout <= 0):
        raise ValueError("provider liveness timeout must be finite and positive")
    remaining = None if deadline is None else deadline - time.monotonic()
    if remaining is not None and remaining <= 0:
        raise TimeoutError("HTTP deadline expired before submission")
    if route_meta is not None:
        _require_routed_local(endpoint, route_allow_remote)
    if run_deadline is not None and not math.isfinite(run_deadline):
        raise ValueError("invalid run deadline")
    # None = no total cap (no run deadline and no user queue wait cap); liveness alone ends the wait.
    hard_deadline = _hard_deadline(run_deadline, time.monotonic())
    if hard_deadline is not None and hard_deadline <= time.monotonic():
        raise TimeoutError("HTTP run deadline expired before submission")
    packet_data = {"wire": wire.decode("utf-8"), "endpoint": endpoint, "key": key,
                   "deadline": hard_deadline, "request_deadline": deadline,
                   "socket_timeout": (socket_timeout if remaining is None
                                      else min(socket_timeout, remaining)),
                   "send_stall_seconds": send_stall_seconds(), "report_body_sent": True,
                   "gzip": request_gzip_enabled(),
                   **({"route_allow_remote": route_allow_remote} if route_meta is not None else {}),
                   **({"send_index": send_index} if send_index is not None else {}),
                   **({"stream": True} if stream else {}),
                   **({"first_byte_gap": first_byte_gap}
                      if first_byte_gap is not None else {})}
    authority_parent, authority_child = socket.socketpair() if before_attempt is not None else (None, None)
    if authority_child is not None:
        packet_data["authority_fd"] = authority_child.fileno()
    try:
        packet = json.dumps(packet_data).encode()
        process = subprocess.Popen(
            [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--http-child"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            pass_fds=(authority_child.fileno(),) if authority_child is not None else ())
    except BaseException:
        if authority_parent is not None:
            authority_parent.close()
            authority_child.close()
        raise
    if authority_child is not None:
        authority_child.close()
    callback_errors: list[BaseException] = []
    authority_thread = None
    if authority_parent is not None:
        def authorize_attempts() -> None:
            attempt = 0
            try:
                while authority_parent.recv(1):
                    attempt += 1
                    try:
                        before_attempt(attempt)
                    except BaseException as error:
                        callback_errors.append(error)
                        authority_parent.sendall(b"N")
                        return
                    authority_parent.sendall(b"Y")
            except OSError as error:
                if process.poll() is None:
                    callback_errors.append(error)

        authority_thread = threading.Thread(target=authorize_attempts, daemon=True)
        try:
            authority_thread.start()
        except BaseException:
            _terminate_child(process)
            authority_parent.close()
            raise
    probe_state: dict[str, int | float | None] = {
        "status": None, "body_attempt": 0, "completed_at": None}
    diagnostic = b""
    try:
        output, diagnostic = _communicate_with_liveness(
            process, packet, endpoint, key, deadline=deadline,
            hard_deadline=hard_deadline, liveness_timeout=float(liveness_timeout),
            probe_state=probe_state)
        if record_attempts is not None and diagnostic:
            try:
                attempts = _child_diagnostic(diagnostic).get("transport_attempts")
            except (ValueError, AttributeError):
                attempts = None
            if isinstance(attempts, list):
                record_attempts(attempts)
        if callback_errors:
            raise callback_errors[0]
        if process.returncode != 0:
            raise _child_transport_error(diagnostic, key, endpoint)
        return output
    finally:
        try:
            # Queue wait is measured past the per-request deadline; with none there is nothing to measure.
            if (record_queue_wait is not None and deadline is not None
                    and probe_state["status"] is not None
                    and isinstance(probe_state["completed_at"], float)
                    and probe_state["completed_at"] <= deadline):
                detail = _child_diagnostic(diagnostic)
                first_response_at = detail.get("first_response_at") if isinstance(detail, dict) else None
                finished_at = (first_response_at if isinstance(first_response_at, (int, float))
                               and math.isfinite(first_response_at) else time.monotonic())
                capped_at = finished_at if hard_deadline is None else min(finished_at, hard_deadline)
                waited = max(0.0, capped_at - deadline)
                if waited > 0:
                    record_queue_wait(waited, probe_state["status"], _safe_origin(endpoint))
        finally:
            _terminate_child(process)
            if authority_parent is not None:
                authority_parent.close()
                authority_thread.join(timeout=1)


REQUEST_GZIP_ENV = "STATEFRAME_HTTP_GZIP"
REQUEST_GZIP_MIN_BYTES = 32 * 1024
SEND_INDEX_ENV = "STATEFRAME_SEND_INDEX_HEADER"
SEND_INDEX_HEADER = "X-SF-Send-Index"
SEND_ATTEMPT_HEADER = "X-SF-Send-Attempt"
_Response = TypeVar("_Response")


def send_with_gzip_fallback(
        send: Callable[[bytes, dict[str, str]], _Response],
        body: bytes, headers: dict[str, str], identity: bytes,
        identity_headers: dict[str, str],
        on_refused: Callable[[urllib.error.HTTPError], bool]) -> _Response:
    """Retry only the first HTTP 415 to a request actually encoded as gzip."""
    try:
        return send(body, headers)
    except urllib.error.HTTPError as error:
        if (error.code != 415 or headers.get("Content-Encoding") != "gzip"
                or not on_refused(error)):
            raise
    return send(identity, identity_headers)


def request_gzip_enabled(environ: dict[str, str] | None = None) -> bool:
    """``STATEFRAME_HTTP_GZIP`` off (default) | on; anything else fails closed."""
    mode = str((environ if environ is not None else os.environ).get(REQUEST_GZIP_ENV, "off")).strip().lower()
    if mode not in {"on", "off"}:
        raise ValueError(f"{REQUEST_GZIP_ENV} must be 'on' or 'off'")
    return mode == "on"


def send_index_header_enabled(environ: dict[str, str] | None = None) -> bool:
    """``STATEFRAME_SEND_INDEX_HEADER`` off (default) | on; anything else fails closed.

    On, each recorded chat POST names its engine send number and its physical attempt within that
    send in two request headers, so a server that numbers arrivals can tell a transport retry from
    a new send. The request body and every recorded identity are the same either way.
    """
    mode = str((environ if environ is not None else os.environ).get(SEND_INDEX_ENV, "off")).strip().lower()
    if mode not in {"on", "off"}:
        raise ValueError(f"{SEND_INDEX_ENV} must be 'on' or 'off'")
    return mode == "on"


def send_index_headers(send_index: object, attempt: int) -> dict[str, str]:
    """Headers for one physical attempt; empty when the caller supplied no send number."""
    if send_index is None:
        return {}
    if type(send_index) is not int or send_index < 1 or type(attempt) is not int or attempt < 1:
        raise ValueError("send index and attempt must be positive integers")
    return {SEND_INDEX_HEADER: str(send_index), SEND_ATTEMPT_HEADER: str(attempt)}


def encode_request(wire: bytes, *, gzip_enabled: bool) -> tuple[bytes, dict[str, str]]:
    """Identity wire -> (HTTP body, extra headers).

    10-13: the container -> socat sidecar -> host path truncates request bodies at ~149,326 bytes,
    and the relay -> provider leg zero-fills random bytes. Large bodies are gzipped (the reference relay
    inflates them) and every body carries X-Request-Body-SHA256 over the IDENTITY bytes so the relay
    can refuse a corrupted upload. The wire identity used by proofs is unchanged.
    """
    import hashlib
    headers = {"X-Request-Body-SHA256": hashlib.sha256(wire).hexdigest()}
    if gzip_enabled and len(wire) >= REQUEST_GZIP_MIN_BYTES:
        import gzip
        return gzip.compress(wire, compresslevel=6, mtime=0), {"Content-Encoding": "gzip", **headers}
    return wire, headers


# TCP keepalive on every provider connection: while a reply is silent (a non-streamed generation, a
# queue wait) the peer's TCP stack still answers these probes, so a live request is never cut. A
# path that stopped answering (peer gone, middlebox state dropped) fails after about
# IDLE + INTERVAL * COUNT seconds as a connection timeout, which the existing transport retry handles,
# instead of leaving the request silent until the run deadline. The probes also keep idle state in
# NAT and load-balancer tables fresh, so a long silent reply is not dropped in the first place.
TCP_KEEPALIVE_IDLE_S = 30
TCP_KEEPALIVE_INTERVAL_S = 10
TCP_KEEPALIVE_COUNT = 6


def enable_tcp_keepalive(sock: socket.socket) -> bool:
    """Turn on keepalive probes; False when the platform refuses (the request still proceeds)."""
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        idle = getattr(socket, "TCP_KEEPIDLE", None) or getattr(socket, "TCP_KEEPALIVE", None)
        if idle is not None:
            sock.setsockopt(socket.IPPROTO_TCP, idle, TCP_KEEPALIVE_IDLE_S)
        if hasattr(socket, "TCP_KEEPINTVL"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, TCP_KEEPALIVE_INTERVAL_S)
        if hasattr(socket, "TCP_KEEPCNT"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, TCP_KEEPALIVE_COUNT)
    except OSError:
        return False
    return True


class _AbortiveConnectionTracker:
    """Keep child HTTP sockets reset-capable until the parent accepts a full response."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._connections: list[_AbortiveConnectionMixin] = []
        self._aborted = False
        self.request_deadline = 0.0
        self.hard_deadline: float | None = None  # None = no total cap (see _hard_deadline)
        self.socket_timeout = 0.0
        self.response_deadline = 0.0
        # Streamed requests only: the first response byte must arrive within this many seconds
        # of the body being sent (the idle gap).
        self.first_byte_gap: float | None = None
        self.first_response_at: float | None = None
        self.send_stall_seconds = DEFAULT_SEND_STALL_S
        self.report_body_sent = False
        self.body_attempt = 0

    @property
    def aborted(self) -> bool:
        with self._lock:
            return self._aborted

    def register(self, connection: "_AbortiveConnectionMixin") -> None:
        with self._lock:
            self._connections.append(connection)
            aborted = self._aborted
        if aborted:
            connection.abort()

    def abort_all(self) -> None:
        with self._lock:
            self._aborted = True
            connections = tuple(self._connections)
        for connection in connections:
            connection.abort()

    def finish_all(self) -> None:
        with self._lock:
            connections = tuple(self._connections)
        for connection in connections:
            connection.finish()

    def set_timeout(self, seconds: float) -> None:
        with self._lock:
            connections = tuple(self._connections)
        for connection in connections:
            connection.set_timeout(seconds)


class _AbortiveConnectionMixin:
    def __init__(self, *args, tracker: _AbortiveConnectionTracker, **kwargs) -> None:
        self._tracker = tracker
        self._armed = True
        self._active_socket: socket.socket | None = None
        self._sending_output = False
        self._header_sent = False
        self._tracking_request = False
        self._tracking_body = False
        super().__init__(*args, **kwargs)
        tracker.register(self)

    def connect(self) -> None:
        if self._tracker.aborted:
            raise ConnectionError("HTTP request was aborted")
        if self._tracking_request:
            remaining = self._tracker.request_deadline - time.monotonic()
            if remaining <= 0:
                raise RequestBodyDeadlineTimeout()
            self.timeout = min(self.timeout, remaining)
        try:
            super().connect()
        except TimeoutError as error:
            if (self._tracking_request
                    and time.monotonic() >= self._tracker.request_deadline):
                raise RequestBodyDeadlineTimeout() from error
            raise
        if (self._tracking_request
                and time.monotonic() >= self._tracker.request_deadline):
            raise RequestBodyDeadlineTimeout()
        active_socket = self.sock
        if active_socket is not None:
            try:
                active_socket.setsockopt(
                    socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            except OSError:
                super().close()
                raise
            enable_tcp_keepalive(active_socket)
            self._active_socket = active_socket
        if self._tracker.aborted:
            self.abort()
            raise ConnectionError("HTTP request was aborted")

    def _send_output(self, message_body=None, encode_chunked=False):
        # The request deadline covers every redirect hop; body markers apply only to uploads.
        track_request = self._tracker.report_body_sent
        track_body = track_request and message_body is not None
        if track_request and time.monotonic() >= self._tracker.request_deadline:
            raise RequestBodyDeadlineTimeout()
        if track_body:
            self._tracker.body_attempt += 1
            attempt = self._tracker.body_attempt
            self._body_sent_at = None
            sys.stderr.write(json.dumps({"body_attempt": attempt,
                                         "body_fully_sent": False}) + "\n")
            sys.stderr.flush()
        self._tracking_request = track_request
        self._tracking_body = track_body
        self._sending_output = True
        self._header_sent = False
        try:
            result = super()._send_output(message_body, encode_chunked=encode_chunked)
        finally:
            self._sending_output = False
            self._tracking_request = False
            self._tracking_body = False
        # Flushed before waiting for a response, so the parent can distinguish
        # provider queue time from an unfinished upload at the request deadline.
        if track_body:
            completed_at = self._body_sent_at
            if completed_at is None or completed_at >= self._tracker.request_deadline:
                raise RequestBodyDeadlineTimeout()
            sys.stderr.write(json.dumps({"body_attempt": attempt,
                                         "body_fully_sent": True,
                                         "completed_at": completed_at}) + "\n")
            sys.stderr.flush()
        return result

    def send(self, data):
        if not self._sending_output or not self._header_sent:
            if (self._tracking_request and self._sending_output
                    and time.monotonic() >= self._tracker.request_deadline):
                raise RequestBodyDeadlineTimeout()
            if self._tracking_request and self._sending_output and self.sock is not None:
                # Idle bound first; the request deadline only tightens it (inf when there is no cap).
                self.sock.settimeout(max(0.001, min(
                    self._tracker.socket_timeout,
                    self._tracker.request_deadline - time.monotonic())))
            try:
                result = super().send(data)
            except TimeoutError as error:
                if (self._tracking_request and self._sending_output
                        and time.monotonic() >= self._tracker.request_deadline):
                    raise RequestBodyDeadlineTimeout() from error
                raise
            if (self._tracking_request and self._sending_output
                    and time.monotonic() >= self._tracker.request_deadline):
                raise RequestBodyDeadlineTimeout()
            if self._sending_output:
                self._header_sent = True
            return result
        if not isinstance(data, (bytes, bytearray, memoryview)):
            return super().send(data)
        body = memoryview(data)
        total = len(body)
        sent = 0
        last_progress = time.monotonic()
        active_socket = self.sock
        if active_socket is None:
            raise ConnectionError("HTTP socket closed before request body")
        while sent < total:
            now = time.monotonic()
            if self._tracking_body and now >= self._tracker.request_deadline:
                raise RequestBodyDeadlineTimeout()
            stalled = now - last_progress
            remaining = self._tracker.send_stall_seconds - stalled
            hard_left = _time_left(self._tracker.hard_deadline, now)
            if hard_left is not None:
                remaining = min(remaining, hard_left)
            if self._tracking_body:
                remaining = min(remaining, self._tracker.request_deadline - now)
            if stalled >= self._tracker.send_stall_seconds:
                raise SendStallTimeout(sent, total, stalled)
            if remaining <= 0:
                raise TimeoutError("HTTP absolute deadline exceeded during request body send")
            active_socket.settimeout(min(0.25, remaining))
            try:
                moved = active_socket.send(body[sent:])
            except (socket.timeout, BlockingIOError):
                continue
            if moved <= 0:
                raise ConnectionError("HTTP socket closed during request body send")
            sent += moved
            last_progress = time.monotonic()
        if self._tracking_body:
            self._body_sent_at = last_progress
            if last_progress >= self._tracker.request_deadline:
                raise RequestBodyDeadlineTimeout()

    def getresponse(self):
        """Wait for the first response byte without a premature socket timeout."""
        active_socket = self.sock
        response_deadline = self._tracker.request_deadline
        if active_socket is not None:
            # select(timeout=None) waits for the first byte; the parent's liveness probe ends a dead peer.
            now = time.monotonic()
            remaining = _time_left(self._tracker.hard_deadline, now)
            first_byte_left = self._tracker.first_byte_gap
            idle_binds = first_byte_left is not None and (
                remaining is None or first_byte_left < remaining)
            if idle_binds:
                remaining = first_byte_left
            if ((remaining is not None and remaining <= 0)
                    or not select.select([active_socket], [], [], max(0.0, remaining)
                                         if remaining is not None else None)[0]):
                if idle_binds:
                    raise StreamIdleGap(self._tracker.socket_timeout, stream_started=False)
                raise TimeoutError("HTTP absolute deadline exceeded before response")
            arrived_at = time.monotonic()
            # A reset or EOF also makes select readable. For plain HTTP, peek so
            # only an actual response byte can authorize the pre-response retry.
            if not isinstance(active_socket, ssl.SSLSocket):
                first_byte = active_socket.recv(1, socket.MSG_PEEK)
            else:
                first_byte = None  # TLS cannot safely peek; fail closed on ambiguity.
            if first_byte is None or first_byte:
                self._tracker.first_response_at = arrived_at
            if arrived_at >= response_deadline:
                response_deadline = arrived_at + self._tracker.socket_timeout
            if self._tracker.hard_deadline is not None:
                response_deadline = min(response_deadline, self._tracker.hard_deadline)
            self._tracker.response_deadline = response_deadline
            active_socket.settimeout(max(0.001, min(
                self._tracker.socket_timeout,
                response_deadline - arrived_at)))
        expired = threading.Event()
        finished = threading.Event()

        def stop_header_read() -> None:
            if not finished.is_set():
                expired.set()
                self.abort()

        # No per-request cap (inf): the socket idle timeout bounds the header read instead of a Timer.
        timer = None
        if math.isfinite(response_deadline):
            timer = threading.Timer(max(0.001, response_deadline - time.monotonic()),
                                    stop_header_read)
            timer.daemon = True
            timer.start()
        try:
            response = super().getresponse()
            if expired.is_set() or time.monotonic() >= response_deadline:
                raise TimeoutError("HTTP response header deadline exceeded")
            return response
        except Exception as error:
            if expired.is_set() or time.monotonic() >= response_deadline:
                raise TimeoutError("HTTP response header deadline exceeded") from error
            raise
        finally:
            finished.set()
            if timer is not None:
                timer.cancel()

    def close(self) -> None:
        # urllib closes its HTTPConnection as soon as it sees Connection: close, before the
        # response body is consumed. Defer that close so a parent timeout can still reset the TCP peer.
        if not self._armed:
            super().close()

    def set_timeout(self, seconds: float) -> None:
        active_socket = self._active_socket or self.sock
        # A finished earlier attempt (the gzip 415 resend) leaves a closed socket registered.
        if active_socket is not None and active_socket.fileno() != -1:
            active_socket.settimeout(seconds)

    def abort(self) -> None:
        if not self._armed:
            return
        self._armed = False
        active_socket = self._active_socket or self.sock
        if active_socket is not None:
            try:
                active_socket.setsockopt(
                    socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            except OSError:
                pass
            try:
                active_socket.shutdown(socket.SHUT_RD)
            except OSError:
                pass
        try:
            super().close()
        except OSError:
            pass

    def finish(self) -> None:
        if not self._armed:
            return
        self._armed = False
        active_socket = self._active_socket or self.sock
        if active_socket is not None:
            try:
                active_socket.setsockopt(
                    socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 0, 0))
            except OSError:
                pass
        try:
            super().close()
        except OSError:
            pass


class _AbortiveHTTPConnection(_AbortiveConnectionMixin, http.client.HTTPConnection):
    pass


class _AbortiveHTTPSConnection(_AbortiveConnectionMixin, http.client.HTTPSConnection):
    pass


class _AbortiveHTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, tracker: _AbortiveConnectionTracker) -> None:
        self._tracker = tracker
        super().__init__()

    def http_open(self, request):
        factory = functools.partial(_AbortiveHTTPConnection, tracker=self._tracker)
        return self.do_open(factory, request)


class _AbortiveHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, tracker: _AbortiveConnectionTracker) -> None:
        self._tracker = tracker
        # Built lazily on the first https send: a default context loads the CA store (~80 ms on 3.11
        # under load), and 3.12+ HTTPSHandler.__init__ builds one eagerly even for plain-http sends.
        # Never read HTTPSHandler private state: 3.12+ removed _check_hostname and broke every https send.
        self._tls_context: ssl.SSLContext | None = None
        urllib.request.AbstractHTTPHandler.__init__(self)

    def https_open(self, request):
        factory = functools.partial(_AbortiveHTTPSConnection, tracker=self._tracker)
        if self._tls_context is None:
            self._tls_context = ssl.create_default_context()
        return self.do_open(factory, request, context=self._tls_context)


def _read_response_body(
        response: object, tracker: _AbortiveConnectionTracker, *,
        deadline: float, socket_timeout: float, max_bytes: int,
        sse: bool = False) -> bytes:
    """Read at most max_bytes plus one byte.

    ``deadline`` bounds the wait for the next bytes. Every non-empty chunk is progress and renews
    it to now + socket_timeout, never past tracker.hard_deadline. Silence for socket_timeout is a
    stall; a deadline that binds first (or the user cap) is an absolute-deadline error.
    """
    reader = response
    read_once = getattr(response, "read1", None)
    if not callable(read_once):
        reader = getattr(response, "fp", None) or response
        read_once = getattr(reader, "read1", None)
    if not callable(read_once):
        read_once = getattr(reader, "read", None)
    if not callable(read_once):
        raise TypeError("bounded HTTP response has no readable body stream")

    data = bytearray()
    try:
        return _read_body_loop(
            reader, read_once, tracker, data, deadline=deadline,
            socket_timeout=socket_timeout, max_bytes=max_bytes)
    except Exception as error:
        if sse:
            error.stream_started = _sse_has_data_frame(bytes(data))
        # The partial content is dropped by the caller's retry; its reported usage is not.
        usage = salvage_partial_usage(bytes(data))
        if usage is not None and getattr(error, "partial_usage", None) is None:
            try:
                error.partial_usage = usage
            except AttributeError:
                pass
        raise


def _read_body_loop(
        reader: object, read_once: Callable[..., bytes], tracker: _AbortiveConnectionTracker,
        data: bytearray, *, deadline: float, socket_timeout: float, max_bytes: int) -> bytes:
    # Last progress + socket_timeout (the idle bound); None until the first byte arrives.
    idle_bound: float | None = None
    while len(data) <= max_bytes:
        if getattr(reader, "length", None) == 0:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("HTTP absolute deadline exceeded during response read")
        # Which bound fires decides the error: the cap is an absolute deadline, the idle bound a stall.
        if idle_bound is None:
            cap_binds = remaining <= socket_timeout
        else:
            cap_binds = tracker.hard_deadline is not None and tracker.hard_deadline <= idle_bound
        tracker.set_timeout(min(socket_timeout, remaining))
        read_size = min(64 * 1024, max_bytes + 1 - len(data))
        try:
            chunk = read_once(read_size)
        except (socket.timeout, TimeoutError) as error:
            if cap_binds:
                raise TimeoutError(
                    "HTTP absolute deadline exceeded during response read") from error
            raise ResponseStallTimeout(socket_timeout) from error
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError("HTTP absolute deadline exceeded during response read")
        if not chunk:
            break
        data.extend(chunk)
        # Progress renews the wait; the user's total cap is never extended.
        idle_bound = now + socket_timeout
        deadline = idle_bound
        if tracker.hard_deadline is not None:
            deadline = min(deadline, tracker.hard_deadline)

    result = bytes(data)
    remaining_length = getattr(reader, "length", None)
    if len(result) <= max_bytes and remaining_length is not None and remaining_length > 0:
        raise http.client.IncompleteRead(result, len(result) + remaining_length)
    return result


def _child() -> None:
    packet = json.load(sys.stdin)
    wire = packet["wire"].encode()
    body, encoding = encode_request(wire, gzip_enabled=packet.get("gzip") is True)
    identity, identity_headers = encode_request(wire, gzip_enabled=False)
    tracker = _AbortiveConnectionTracker()
    request_deadline = packet.get("request_deadline", packet["deadline"])
    if request_deadline is None:
        # null = no per-request elapsed cap; every use below must stay inf-safe.
        tracker.request_deadline = math.inf
    else:
        if (isinstance(request_deadline, bool) or not isinstance(request_deadline, (int, float))
                or not math.isfinite(request_deadline)):
            raise ValueError("HTTP child packet has an invalid request deadline")
        tracker.request_deadline = float(request_deadline)
    hard_deadline = packet["deadline"]  # null = no total cap; only provider liveness ends the wait
    if hard_deadline is not None and (isinstance(hard_deadline, bool)
                                      or not isinstance(hard_deadline, (int, float))
                                      or not math.isfinite(hard_deadline)):
        raise ValueError("HTTP child packet has an invalid total deadline")
    tracker.hard_deadline = None if hard_deadline is None else float(hard_deadline)
    tracker.socket_timeout = packet["socket_timeout"]
    first_byte_gap = packet.get("first_byte_gap")
    if first_byte_gap is not None:
        if (isinstance(first_byte_gap, bool) or not isinstance(first_byte_gap, (int, float))
                or not math.isfinite(first_byte_gap) or first_byte_gap <= 0):
            raise ValueError("HTTP child packet has an invalid first-byte gap")
        tracker.first_byte_gap = float(first_byte_gap)
    tracker.send_stall_seconds = packet.get("send_stall_seconds", DEFAULT_SEND_STALL_S)
    tracker.report_body_sent = packet.get("report_body_sent") is True
    if __package__:
        from .kernel_redirect_policy import build_credential_scoped_opener
    else:
        from kernel_redirect_policy import build_credential_scoped_opener
    if "route_allow_remote" in packet:
        _require_routed_local(packet["endpoint"], packet["route_allow_remote"])
        handlers = (
            _AbortiveHTTPHandler(tracker), _AbortiveHTTPSHandler(tracker),
            _RoutedRedirects(packet["route_allow_remote"]),
        )
    else:
        handlers = (_AbortiveHTTPHandler(tracker), _AbortiveHTTPSHandler(tracker))
    opener = build_credential_scoped_opener(proxy_mode="direct", handlers=handlers)
    authority = socket.socket(fileno=packet["authority_fd"]) if "authority_fd" in packet else None
    response_complete = False
    attempts: list[dict[str, object]] = []
    stream_flags: dict[str, bool] = {}

    def send(data: bytes, headers: dict[str, str]) -> bytes:
        import hashlib
        if authority is not None:
            authority.sendall(b"?")
            if authority.recv(1) != b"Y":
                raise PermissionError("HTTP attempt was refused before submission")
        request_headers = {"Content-Type": "application/json", **headers,
                           **send_index_headers(packet.get("send_index"), len(attempts) + 1)}
        request_headers["Authorization"] = "Bearer " + packet["key"]
        request = urllib.request.Request(packet["endpoint"], data=data,
                                         headers=request_headers)
        attempt = {"content_encoding": headers.get("Content-Encoding"),
                   "body_bytes": len(data), "body_sha256": hashlib.sha256(data).hexdigest(),
                   "http_status": None}
        attempts.append(attempt)
        try:
            remaining = _time_left(tracker.hard_deadline, time.monotonic())
            if remaining is not None and remaining <= 0:
                raise TimeoutError("HTTP absolute deadline exceeded before send")
            if tracker.report_body_sent and time.monotonic() >= tracker.request_deadline:
                raise RequestBodyDeadlineTimeout()
            # Without a total cap the per-operation socket timeout is the only connect/read bound here.
            open_timeout = packet["socket_timeout"] if remaining is None else remaining
            with opener.open(request, timeout=open_timeout) as response:
                attempt["http_status"] = response.status
                content_type = (response.headers.get("Content-Type") or "").split(";")[0]
                if (packet.get("stream") is True
                        and content_type.strip().lower() == _SSE_CONTENT_TYPE):
                    result = _read_sse_reply(response, tracker, packet["socket_timeout"])
                    tracker.finish_all()
                    return result
                if response.length is not None and response.length > MAX_RESPONSE_BYTES:
                    raise ValueError("HTTP response exceeds bounded transport limit")
                result = _read_response_body(
                    response, tracker, deadline=tracker.response_deadline,
                    socket_timeout=packet["socket_timeout"], max_bytes=MAX_RESPONSE_BYTES)
                if len(result) > MAX_RESPONSE_BYTES:
                    raise ValueError("HTTP response exceeds bounded transport limit")
                tracker.finish_all()
            return result
        except urllib.error.HTTPError as error:
            attempt["http_status"] = error.code
            error.retry_after_s = _retry_after_seconds(error.headers.get("Retry-After"))
            if error.code in (429, 529):
                # A 429/529's own diagnostic body is not a model response. Preserve a
                # separately attached partial-response fact if a transport supplied one.
                error.rate_limit_rejection = True
            try:
                error_body = _read_response_body(
                    error, tracker, deadline=tracker.response_deadline,
                    socket_timeout=packet["socket_timeout"], max_bytes=MAX_ERROR_BYTES)
            except Exception as body_error:
                body_error.http_status = error.code
                body_error.retry_after_s = error.retry_after_s
                if error.code in (429, 529):
                    body_error.rate_limit_rejection = True
                    body_error.response_bytes_received = (
                        getattr(body_error, "response_bytes_received", False) is True)
                raise
            error.relay_error = _relay_error_label(error_body)
            error.server_error = safe_server_error(error_body, packet["key"])
            raise
        except urllib.error.URLError as error:
            if isinstance(error.reason, (SendStallTimeout, RequestBodyDeadlineTimeout)):
                raise error.reason from error
            raise

    def _read_sse_reply(response: object, tracker: _AbortiveConnectionTracker,
                        idle_gap: float) -> bytes:
        """Read a streamed reply; every received byte (keepalives too) renews the idle gap."""
        try:
            raw = _read_response_body(
                response, tracker, deadline=tracker.response_deadline,
                socket_timeout=idle_gap, max_bytes=MAX_STREAM_BYTES, sse=True)
        except (ResponseStallTimeout, TimeoutError) as error:
            hard = tracker.hard_deadline
            if isinstance(error, ResponseStallTimeout) or hard is None or time.monotonic() < hard:
                gap = StreamIdleGap(idle_gap, stream_started=getattr(
                    error, "stream_started", False) is True)
                gap.partial_usage = getattr(error, "partial_usage", None)
                raise gap from error
            raise
        if len(raw) > MAX_STREAM_BYTES:
            raise ValueError("HTTP response exceeds bounded transport limit")
        try:
            reply = _sse_assemble(raw)
        except _sse_protocol_error() as error:
            failure = ConnectionResetError(str(error))
            failure.stream_started = _sse_has_data_frame(raw)
            failure.partial_usage = salvage_partial_usage(raw)
            raise failure from error
        if "usage" not in reply:
            stream_flags["usage_missing"] = True
        assembled = json.dumps(reply).encode()
        if len(assembled) > MAX_RESPONSE_BYTES:
            raise ValueError("HTTP response exceeds bounded transport limit")
        return assembled

    def on_refused(_error: urllib.error.HTTPError) -> bool:
        if time.monotonic() >= tracker.request_deadline:
            return False
        tracker.finish_all()
        # The resend has its own first byte. Its queue time must not inherit the 415.
        tracker.first_response_at = None
        tracker.response_deadline = tracker.request_deadline
        return True

    try:
        data = send_with_gzip_fallback(
            send, body, encoding, identity, identity_headers, on_refused)
        response_complete = True
    except Exception as error:
        if (attempts and "authority_fd" in packet) or len(attempts) > 1:
            error.transport_attempts = attempts
        error.first_response_at = tracker.first_response_at
        reason = error.reason if isinstance(error, urllib.error.URLError) else error
        error.pre_response_failure = (
            tracker.first_response_at is None
            and all(attempt["http_status"] is None for attempt in attempts)
            and (isinstance(reason, (ConnectionRefusedError, ConnectionResetError,
                                     ConnectionAbortedError, TimeoutError,
                                     http.client.RemoteDisconnected))
                 # urllib wraps only connect/send failures in URLError: a TLS error there means
                 # the request never fully reached the server.  Certificate failures stay terminal
                 # through the wire classifier.
                 or (isinstance(error, urllib.error.URLError)
                     and (_transient_tls(reason) or _transient_dns(reason))))
        )
        error.response_bytes_received = (
            getattr(error, "response_bytes_received", False) is True
            if getattr(error, "rate_limit_rejection", False) else
            tracker.first_response_at is not None
            or any(attempt["http_status"] is not None for attempt in attempts)
        )
        raise
    finally:
        if not response_complete:
            tracker.abort_all()
        if authority is not None:
            authority.close()
    if (attempts and "authority_fd" in packet) or len(attempts) > 1 or tracker.first_response_at is not None:
        sys.stderr.write(json.dumps({
            **({"transport_attempts": attempts} if (attempts and "authority_fd" in packet) or len(attempts) > 1 else {}),
            **({"stream_usage_missing": True} if stream_flags.get("usage_missing") else {}),
            "first_response_at": tracker.first_response_at}))
    sys.stdout.buffer.write(data)


def _probe_child() -> None:
    packet = json.load(sys.stdin)
    origin = tuple(packet["origin"])
    for path in packet["paths"]:
        remaining = packet["stop_at"] - time.monotonic()
        if remaining <= 0:
            break
        if packet.get("json_body"):
            result = _provider_probe_json_response(origin, path, packet["key"], remaining)
        else:
            result = _provider_probe_status(
                origin, path, packet["key"], remaining, packet["read_ok"])
        if result is not None:
            sys.stdout.write(json.dumps(result))
            sys.stdout.flush()
            return
    if _PROBE_CHILD_FAILURE:
        # No path answered: report the last transport failure's class name only.
        sys.stdout.write(json.dumps({"error": _PROBE_CHILD_FAILURE["error"]}))
        sys.stdout.flush()


if __name__ == "__main__":
    if sys.argv[1:] == ["--probe-child"]:
        _probe_child()
        raise SystemExit(0)
    if sys.argv[1:] != ["--http-child"]:
        raise SystemExit("HTTP child invocation required")
    # Isolated mode omits this script's directory; routed redirects load a sibling policy module.
    child_module_dir = str(Path(__file__).resolve().parent)
    if child_module_dir not in sys.path:
        sys.path.insert(0, child_module_dir)
    try:
        _child()
    except Exception as error:
        # Only a short sanitized reason crosses the pipe; the parent redacts
        # again using the endpoint key before exposing it to the run log.
        status = getattr(error, "code", None)
        relay_error = getattr(error, "relay_error", None)
        server_error = getattr(error, "server_error", None)
        redirect_target_host = getattr(error, "target_host", None)
        retry_after_s = getattr(error, "retry_after_s", None)
        try:
            retry_after_s = (float(retry_after_s)
                             if type(retry_after_s) in (int, float)
                             and retry_after_s >= 0
                             and math.isfinite(float(retry_after_s)) else None)
        except (OverflowError, ValueError):
            retry_after_s = None
        sys.stderr.write(json.dumps({"error_type": type(error).__name__,
                                     "error_detail": safe_transport_detail(error),
                                     "http_status": status if type(status) is int else None,
                                     "relay_error": relay_error
                                     if isinstance(relay_error, str)
                                     and relay_error in RELAY_ERROR_LABELS else None,
                                     "server_error": server_error
                                     if isinstance(server_error, str) else None,
                                      "first_response_at": getattr(error, "first_response_at", None),
                                     "pre_response_failure": getattr(
                                         error, "pre_response_failure", False) is True,
                                     "response_bytes_received": getattr(
                                         error, "response_bytes_received", False) is True,
                                     "retry_after_s": retry_after_s,
                                     **({"partial_usage": error.partial_usage}
                                        if isinstance(getattr(error, "partial_usage", None), dict)
                                        else {}),
                                     **({"redirect_target_host": redirect_target_host}
                                        if type(redirect_target_host) is str else {}),
                                      **({"bytes_sent": error.bytes_sent,
                                          "bytes_total": error.bytes_total,
                                          "seconds_stalled": error.seconds_stalled}
                                         if isinstance(error, SendStallTimeout) else {}),
                                      **({"seconds_stalled": error.seconds_stalled}
                                         if isinstance(error, ResponseStallTimeout) else {}),
                                      **({"seconds_idle": error.seconds_idle}
                                         if isinstance(error, StreamIdleGap) else {}),
                                      **({"stream_started": True}
                                         if getattr(error, "stream_started", False) is True
                                         else {}),
                                     **({"transport_attempts": error.transport_attempts}
                                        if hasattr(error, "transport_attempts") else {})}))
        raise SystemExit(1) from None
