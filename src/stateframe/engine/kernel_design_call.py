"""Pre-solve design call: one no-tools LLM pass that writes a clause-by-clause design.

Before the solver's first request, the host asks the model once, with no tools, for a
prose design of each numbered clause of the task. The answer is returned as a user
message the host appends to the solver's conversation. Default off; enable with
STATEFRAME_DESIGN_CALL=on.

The call is deterministic in its inputs (temperature 0) and cached on disk keyed by
issue text, public test text, model and prompt tail, so a re-run replays the same notes
without a second model call.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path, PurePath
from typing import Any
from stateframe.config.resolver import REASONING_BUDGET_KEY, reasoning_budget_tokens

SWITCH = "STATEFRAME_DESIGN_CALL"
PROMPT_TAIL = (
    "For each numbered clause of the task, write the design: the data it needs, the invariant it "
    "keeps, its failure seams (what can go wrong, including crashes between steps), and its transaction "
    "boundary. Prose only, no code."
)
NOTE_PREFIX = "[DESIGN NOTES] A design for this task, clause by clause (prose only; write your own code):\n\n"
DEFAULT_MAX_TOKENS = 16_000
TESTS_BUDGET_BYTES = 96_000
SCHEMA_VERSION = "design-call/1"

_SKIP_DIRS = frozenset({"__pycache__", "_witness"})
_ON_VALUES = frozenset({"on", "1", "true"})

Provider = Callable[[dict[str, Any]], object]


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Return True when the design call switch is on. Reads os.environ when no mapping is given."""
    if environ is None:
        raw = os.environ.get("STATEFRAME_DESIGN_CALL", "off")
    else:
        raw = environ.get(SWITCH, "off")
    return raw.strip().lower() in _ON_VALUES


def collect_tests(root: str | os.PathLike[str]) -> str:
    """Concatenate the starter's public test files under root/tests, deterministically and within budget.

    Files are visited in sorted walk order. Symlinks, __init__.py, and anything under __pycache__ or _witness
    are skipped. Once the next file would push the total past TESTS_BUDGET_BYTES, collection stops, so the
    output is a stable prefix of the full listing. A missing tests dir yields "".
    """
    root_path = Path(os.fspath(root))
    tests_dir = root_path / "tests"
    if not tests_dir.is_dir():
        return ""

    parts: list[str] = []
    total = 0
    for dirpath, dirs, files in os.walk(tests_dir):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        for name in sorted(files):
            if not name.endswith(".py") or name == "__init__.py":
                continue
            file_path = os.path.join(dirpath, name)
            if os.path.islink(file_path):
                continue
            try:
                with open(file_path, encoding="utf-8") as handle:
                    file_text = handle.read()
            except (UnicodeDecodeError, OSError):
                continue
            rel = PurePath(os.path.relpath(file_path, root_path)).as_posix()
            chunk = f"=== {rel} ===\n{file_text}\n"
            chunk_bytes = len(chunk.encode("utf-8"))
            if total + chunk_bytes > TESTS_BUDGET_BYTES:
                return "".join(parts)
            parts.append(chunk)
            total += chunk_bytes
    return "".join(parts)


PROMPT_FILE_ENV = "STATEFRAME_DESIGN_CALL_PROMPT"
_MAX_PROMPT_FILE_BYTES = 64_000


class PromptUnavailable(ValueError):
    """The configured prompt file is missing, unreadable, empty or oversized."""


def prompt_spec(environ: Mapping[str, str] | None = None) -> str:
    """The design instruction in force: the built-in tail, or a profile-configured file.

    STATEFRAME_DESIGN_CALL_PROMPT names a UTF-8 file. If it contains both ``{task}`` and ``{tests}``
    it is a full template; otherwise its text replaces the built-in instruction tail. A configured
    but unusable file raises PromptUnavailable: a silent fallback would mislabel measurements.
    """
    path = (os.environ.get("STATEFRAME_DESIGN_CALL_PROMPT") if environ is None
            else environ.get(PROMPT_FILE_ENV))
    if not path:
        return PROMPT_TAIL
    try:
        raw = Path(path).read_bytes()
    except OSError as error:
        raise PromptUnavailable(type(error).__name__) from None
    if not raw.strip() or len(raw) > _MAX_PROMPT_FILE_BYTES:
        raise PromptUnavailable("EMPTY_OR_OVERSIZED")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise PromptUnavailable("NOT_UTF8") from None


def build_prompt(issue: str, tests_text: str, spec: str = PROMPT_TAIL) -> str:
    """Assemble the design-call user prompt from the task issue and public test text."""
    if "{task}" in spec and "{tests}" in spec:
        # Literal replace, not str.format: test sources are full of braces.
        return spec.replace("{tests}", "\0TESTS\0").replace("{task}", issue).replace("\0TESTS\0", tests_text)
    return "Task:\n" + issue + "\n\nPublic tests:\n" + tests_text + "\n\n" + spec


def build_body(prompt: str, max_tokens: int, *, model: str = "") -> dict[str, Any]:
    """Build a tool-free request with the configured model when known."""
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        REASONING_BUDGET_KEY: reasoning_budget_tokens(key="design_reasoning_budget_tokens"),
    }
    if model:
        body["model"] = model
    return body


def cache_key(issue: str, tests_text: str, model: str, spec: str = PROMPT_TAIL, *,
              reasoning_budget: int | None = None) -> str:
    """Stable sha256 hex key over every input that changes the design text."""
    payload = json.dumps(
        {"schema": SCHEMA_VERSION, "issue": issue, "tests": tests_text, "model": model, "tail": spec,
         REASONING_BUDGET_KEY: (
             reasoning_budget_tokens(key="design_reasoning_budget_tokens")
             if reasoning_budget is None else reasoning_budget)},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_cache(path: Path) -> str | None:
    """Return cached text when the entry exists and is non-empty, else None."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return text if text.strip() else None


def _write_cache(cache_dir: Path, key: str, text: str) -> None:
    """Atomically write the cache entry (temp file in the same dir, then os.replace). Cache errors are non-fatal."""
    tmp_name: str | None = None
    try:
        cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, tmp_name = tempfile.mkstemp(dir=cache_dir, prefix=f".{key}.", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, cache_dir / f"{key}.txt")
        tmp_name = None
    except OSError:
        pass
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _emit(journal: Any, kind: str, **fields: object) -> None:
    """Emit a journal event when a journal is attached."""
    if journal is not None:
        journal.emit(kind, **fields)


def run(
    issue: str,
    root: str | os.PathLike[str],
    provider: Provider,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    model: str = "",
    journal: Any = None,
) -> str | None:
    """Run the design call and return the raw design text, or None on any failure. Never raises on provider errors.

    A cache hit returns the stored text without calling the provider. Failures (provider exception, or a reply
    that is not a non-empty string) emit design_call_failed and return None so the solver proceeds without notes.
    """
    if not issue.strip():
        return None

    try:
        spec = prompt_spec()
    except PromptUnavailable as error:
        _emit(journal, "design_call_failed", reason="PROMPT_UNAVAILABLE", detail=str(error))
        return None
    tests_text = collect_tests(root)
    body = build_body(build_prompt(issue, tests_text, spec), max_tokens, model=model)
    key = cache_key(issue, tests_text, model, spec, reasoning_budget=body[REASONING_BUDGET_KEY])
    cache_path = Path(os.fspath(cache_dir)) / f"{key}.txt" if cache_dir is not None else None

    if cache_path is not None:
        cached = _read_cache(cache_path)
        if cached is not None:
            _emit(journal, "design_call", cached=True, chars=len(cached))
            return cached

    try:
        reply = provider(body)
    except Exception as exc:  # the design call is advisory; any provider failure degrades to no notes
        _emit(journal, "design_call_failed", error_type=type(exc).__name__)
        return None

    if not isinstance(reply, str) or not reply.strip():
        _emit(journal, "design_call_failed", reason="EMPTY")
        return None

    if cache_path is not None:
        _write_cache(Path(os.fspath(cache_dir)), key, reply)
    _emit(journal, "design_call", cached=False, chars=len(reply), prompt_chars=len(body["messages"][0]["content"]))
    return reply


def message(note: str) -> dict[str, str]:
    """Wrap design notes as the user message appended to the solver conversation."""
    return {"role": "user", "content": NOTE_PREFIX + note}


TASK_JOIN = "\n\n"


def _task_index(carrier: list[dict[str, Any]]) -> int | None:
    users = [i for i, m in enumerate(carrier) if isinstance(m, Mapping) and m.get("role") == "user"]
    return next((i for i in users if str(carrier[i].get("content") or "").startswith("Task:")),
                users[0] if users else None)


def attach(carrier: list[dict[str, Any]], note: str) -> None:
    """Fold the note into the task message. A separate user row after the task becomes the
    framefit5 newest-user suffix at turn 1, which the working-set snapshot refuses
    (SOURCE_SNAPSHOT_UNSTABLE, 12-02 smokes). No task row: append the message instead."""
    index = _task_index(carrier)
    if index is None or not isinstance(carrier[index].get("content"), str):
        carrier.append(message(note))
        return
    if NOTE_PREFIX in carrier[index]["content"]:
        return
    carrier[index] = {**carrier[index], "content": carrier[index]["content"] + TASK_JOIN + NOTE_PREFIX + note}


def _degrade_design_note(msg: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Last-resort budget rung: a design note is dropped whole, never cut. Inside the task
    message the note section (up to the next read-first block or the end) is removed."""
    content = msg.get("content")
    if not isinstance(content, str) or NOTE_PREFIX not in content:
        return msg
    start = content.index(NOTE_PREFIX)
    if start == 0:
        return None
    end = content.find(TASK_JOIN + "[READ FIRST |", start)
    head = content[:start]
    if head.endswith(TASK_JOIN):
        head = head[:-len(TASK_JOIN)]
    return {**msg, "content": head + (content[end:] if end >= 0 else "")}


def _register_degrader() -> None:
    try:
        from kernel_request_budget import register_degrader
    except Exception:  # noqa: BLE001 - budget module absent: nothing to register against
        return
    register_degrader("design_note", 20, _degrade_design_note)


_register_degrader()
