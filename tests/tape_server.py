"""Loopback-only OpenAI-compatible server for recorded allocation responses."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import threading
import time
from collections.abc import Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from _timeouts import scaled


_PIECE = re.compile(r" ?[A-Za-z]{1,7}|\d|[^\sA-Za-z\d]{1,2}|\s+")
_MAX_BODY_BYTES = 32 * 1024 * 1024


class TapeServer:
    """Serve a fixed sequence of assistant messages and calibrated token counts."""

    def __init__(
        self,
        script: Mapping[str, object] | str | Path,
        *,
        turn_delay_seconds: float = 0.0,
    ) -> None:
        if isinstance(script, (str, Path)):
            try:
                with gzip.open(script, "rt", encoding="utf-8") as source:
                    loaded_script = json.load(source)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError("replay script must be readable gzip JSON") from error
            if not isinstance(loaded_script, Mapping):
                raise ValueError("replay script must be a JSON object")
            script = loaded_script
        if not isinstance(script, Mapping):
            raise ValueError("replay script must be a JSON object")
        turns = script.get("turns")
        if not isinstance(turns, Sequence) or isinstance(turns, (str, bytes)) or not turns:
            raise ValueError("replay script must contain at least one turn")
        self._turns = tuple(turns)
        if (isinstance(turn_delay_seconds, bool)
                or not isinstance(turn_delay_seconds, (int, float))
                or not math.isfinite(turn_delay_seconds)
                or not 0 <= turn_delay_seconds <= 5):
            raise ValueError("turn delay must be a finite number between 0 and 5 seconds")
        self._turn_delay_seconds = float(turn_delay_seconds)
        self._model = str(script.get("model") or "allocation-replay-model")
        self._divisor = float(script.get("tokenize_divisor", 1.245))
        if self._divisor <= 0:
            raise ValueError("tokenize_divisor must be positive")
        delay = script.get("tokenize_delay_s", 0.0)
        if (isinstance(delay, bool) or not isinstance(delay, (int, float))
                or not math.isfinite(delay) or delay < 0):
            raise ValueError("tokenize_delay_s must be a finite non-negative number")
        props_delay = script.get("props_delay_s", 0.0)
        if (isinstance(props_delay, bool) or not isinstance(props_delay, (int, float))
                or not math.isfinite(props_delay) or not 0 <= props_delay <= 5):
            raise ValueError("props_delay_s must be a finite number between 0 and 5 seconds")
        slow_calls = script.get("tokenize_slow_calls", ())
        if (not isinstance(slow_calls, Sequence)
                or isinstance(slow_calls, (str, bytes, bytearray))
                or any(type(call) is not int or call < 1 for call in slow_calls)):
            raise ValueError("tokenize_slow_calls must contain positive call numbers")
        self._tokenize_delay_s = float(delay)
        self._props_delay_s = float(props_delay)
        self._tokenize_slow_calls = frozenset(slow_calls)
        slow_turn = script.get("tokenize_slow_after_requests")
        if slow_turn is not None and (type(slow_turn) is not int or slow_turn < 0):
            raise ValueError("tokenize_slow_after_requests must be a non-negative request count")
        self._tokenize_slow_after_requests = slow_turn
        slots = script.get("slots", [65536] * 8)
        self._slots = tuple(slots) if isinstance(slots, Sequence) and not isinstance(slots, (str, bytes)) else (65536,)
        self._lock = threading.Lock()
        self._served_lock = threading.Lock()
        self._turn_index = 0
        self._request_count = 0
        self._served_turn_indexes: set[int] = set()
        self._tokenize_request_count = 0
        self._delayed_tokenize_calls: list[int] = []
        self._tokenize_request_log: list[dict[str, object]] = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._server.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    @property
    def request_count(self) -> int:
        with self._lock:
            return self._request_count

    @property
    def total_steps(self) -> int:
        return len(self._turns)

    @property
    def served_steps(self) -> int:
        with self._served_lock:
            return len(self._served_turn_indexes)

    @property
    def terminal_served(self) -> bool:
        with self._served_lock:
            return self.total_steps - 1 in self._served_turn_indexes

    @property
    def tokenize_request_count(self) -> int:
        with self._lock:
            return self._tokenize_request_count

    @property
    def delayed_tokenize_calls(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(self._delayed_tokenize_calls)

    @property
    def tokenize_request_log(self) -> tuple[dict[str, object], ...]:
        with self._lock:
            return tuple(dict(entry) for entry in self._tokenize_request_log)

    def _token_count(self, text: str) -> int:
        return max(1, round(len(_PIECE.findall(text)) / self._divisor))

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        tape = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: object) -> None:
                return

            def _send_json(self, status: int, payload: object) -> None:
                data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    return

            def do_GET(self) -> None:
                path = self.path.rstrip("/")
                if path.endswith("/models"):
                    self._send_json(200, {"object": "list", "data": [{"id": tape._model, "object": "model"}]})
                elif path.endswith("/props"):
                    # Match the llama.cpp identification shape used by scripted_endpoint.
                    if tape._props_delay_s:
                        time.sleep(tape._props_delay_s)
                    self._send_json(200, {
                        "default_generation_settings": {"n_ctx": 65536},
                        "model_path": "allocation-replay-model",
                    })
                elif path.endswith("/slots"):
                    self._send_json(200, [
                        {"id": index, "n_ctx": size, "is_processing": False}
                        for index, size in enumerate(tape._slots)
                    ])
                else:
                    self._send_json(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    self._send_json(400, {"error": {"message": "invalid content length"}})
                    return
                if length < 0 or length > _MAX_BODY_BYTES:
                    self._send_json(413, {"error": {"message": "request body too large"}})
                    return
                raw = self.rfile.read(length)
                try:
                    if self.headers.get("Content-Encoding") == "gzip":
                        raw = gzip.decompress(raw)
                    body = json.loads(raw)
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json(400, {"error": {"message": "invalid JSON request"}})
                    return

                path = self.path.rstrip("/")
                if path.endswith("/tokenize"):
                    content = body.get("content") if isinstance(body, Mapping) else ""
                    content_bytes = str(content or "").encode("utf-8")
                    with tape._lock:
                        tape._tokenize_request_count += 1
                        call_number = tape._tokenize_request_count
                        should_delay = (call_number in tape._tokenize_slow_calls
                                        or tape._request_count == tape._tokenize_slow_after_requests)
                        if should_delay:
                            tape._delayed_tokenize_calls.append(call_number)
                        tape._tokenize_request_log.append({
                            "call": call_number,
                            "provider_requests": tape._request_count,
                            "timestamp_ns": time.time_ns(),
                            "content_bytes": len(content_bytes),
                            "content_sha256": hashlib.sha256(content_bytes).hexdigest(),
                            "delayed": should_delay,
                        })
                    if should_delay and tape._tokenize_delay_s:
                        time.sleep(tape._tokenize_delay_s)
                    self._send_json(
                        200, {"tokens": list(range(tape._token_count(str(content or ""))))},
                    )
                    return
                if not path.endswith("/chat/completions"):
                    self._send_json(404, {"error": {"message": "not found"}})
                    return

                messages = body.get("messages") if isinstance(body, Mapping) else []
                messages = messages if isinstance(messages, list) else []
                with tape._lock:
                    index = tape._turn_index
                    tape._turn_index += 1
                    tape._request_count += 1
                turn_index = min(index, len(tape._turns) - 1)
                turn = tape._turns[turn_index]
                message = turn.get("message") if isinstance(turn, Mapping) else None
                if not isinstance(message, Mapping):
                    self._send_json(500, {"error": {"message": "invalid replay turn"}})
                    return
                prompt = tape._token_count(json.dumps(messages, ensure_ascii=False))
                if tape._turn_delay_seconds:
                    time.sleep(tape._turn_delay_seconds)
                # Hold the observation lock through the write so a client that has received
                # the response cannot observe stale served-turn state immediately afterward.
                with tape._served_lock:
                    self._send_json(200, {
                        "id": f"chatcmpl-{index + 1}",
                        "object": "chat.completion",
                        "model": tape._model,
                        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": dict(message)}],
                        "usage": {"prompt_tokens": prompt, "completion_tokens": 200, "total_tokens": prompt + 200},
                    })
                    tape._served_turn_indexes.add(turn_index)

        return Handler

    def start(self) -> "TapeServer":
        if self._thread is not None:
            raise RuntimeError("tape server is already running")
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        if self._thread is None:
            self._server.server_close()
            return
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=scaled(5))
        if self._thread.is_alive():
            raise RuntimeError("tape server did not stop")
        self._thread = None

    def __enter__(self) -> "TapeServer":
        return self.start()

    def __exit__(self, *_args: object) -> None:
        self.close()
