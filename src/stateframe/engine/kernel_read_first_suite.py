"""Run the public tests once on a throwaway copy of the workspace for READ FIRST.

The READ FIRST attach shows the model what the visible tests do on the
unchanged starter. The run happens in a temp copy so the workspace never gains
.pytest_cache or __pycache__. Output is captured, capped, and parsed into
counts for the SUITE header line. Nothing here decides pass or fail for a task.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

logger = logging.getLogger(__name__)

SUITE_TAIL_CHARS = 6000
SUITE_OUTPUT_CHARS = 12_000
SUITE_SUMMARY_MAX = 60
SUITE_DEFAULT_TIMEOUT = 120.0

_COPY_IGNORE = shutil.ignore_patterns(
    ".git", "__pycache__", ".pytest_cache", "*.pyc", ".venv", "venv"
)
_FINAL_LINE_RE = re.compile(
    r"^=*\s*(?P<body>.*?)\s+in \d+(?:\.\d+)?s(?:\s+\(\d+:\d{2}:\d{2}\))?\s*=*$"
)
_COUNT_HINT_RE = re.compile(
    r"\d+ (?:passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?)\b"
    r"|no tests ran"
)


@dataclass(frozen=True)
class SuiteResult:
    command: str
    exit: str  # str(returncode), "timeout", or "error"
    passed: str  # digits or "?"
    failed: str
    errors: str
    seconds: float
    summary: tuple[str, ...]  # FAILED / ERROR lines in order, max SUITE_SUMMARY_MAX
    tail: str  # last SUITE_TAIL_CHARS of combined output (type name on "error")
    output: str = ""  # head of combined output, capped at SUITE_OUTPUT_CHARS (tool-turn form)


def run_once(
    root: str | os.PathLike[str],
    public_tests: Iterable[str],
    python: str,
    *,
    timeout: float = SUITE_DEFAULT_TIMEOUT,
) -> SuiteResult | None:
    """Run the public tests once against a temp copy of ``root``.

    Invalid test paths are dropped with a warning. Returns None when no valid
    path remains, so the caller can omit the SUITE block.
    """
    root_path = Path(root).resolve()
    tests = _accepted_tests(root_path, public_tests)
    if not tests:
        return None

    command = " ".join(
        [os.path.basename(python), "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests]
    )
    argv = [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests]
    tmp_dir = tempfile.mkdtemp()
    started = time.monotonic()
    try:
        workspace = Path(tmp_dir) / "workspace"
        shutil.copytree(root_path, workspace, ignore=_COPY_IGNORE)
        env = _child_env(workspace)
        started = time.monotonic()
        try:
            proc = subprocess.run(
                argv,
                cwd=workspace,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            output = _as_text(exc.stdout)
            logger.warning("read_first_suite: public tests timed out after %.0fs", timeout)
            return _build_result(command, "timeout", output, time.monotonic() - started)
        output = _as_text(proc.stdout)
        return _build_result(command, str(proc.returncode), output, time.monotonic() - started)
    except (OSError, shutil.Error) as exc:
        logger.warning("read_first_suite: suite could not run: %s", type(exc).__name__)
        return SuiteResult(
            command=command,
            exit="error",
            passed="?",
            failed="?",
            errors="?",
            seconds=time.monotonic() - started,
            summary=(),
            tail=type(exc).__name__,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _accepted_tests(root: Path, public_tests: Iterable[str]) -> tuple[str, ...]:
    accepted: list[str] = []
    for raw in public_tests:
        if _is_root_file(root, raw):
            accepted.append(raw)
        else:
            logger.warning("read_first_suite: skipping public test path %r", raw)
    return tuple(accepted)


def _is_root_file(root: Path, raw: object) -> bool:
    if not isinstance(raw, str) or not raw or raw.startswith("-"):
        return False
    rel = Path(raw)
    if rel.is_absolute() or ".." in rel.parts:
        return False
    try:
        candidate = (root / rel).resolve()
    except (OSError, RuntimeError):
        return False
    return candidate.is_relative_to(root) and candidate.is_file()


def _child_env(workspace: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(workspace), existing) if p)
    return env


def _as_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    return ""


def _build_result(command: str, exit_code: str, output: str, seconds: float) -> SuiteResult:
    passed, failed, errors = _parse_counts(output)
    summary = tuple(
        line.rstrip("\r\n")
        for line in output.splitlines()
        if line.startswith(("FAILED ", "ERROR "))
    )[:SUITE_SUMMARY_MAX]
    return SuiteResult(
        command=command,
        exit=exit_code,
        passed=passed,
        failed=failed,
        errors=errors,
        seconds=seconds,
        summary=summary,
        tail=output[-SUITE_TAIL_CHARS:],
        output=output[:SUITE_OUTPUT_CHARS],
    )


def _parse_counts(output: str) -> tuple[str, str, str]:
    body = _final_summary_body(output)
    if body is None:
        return ("?", "?", "?")
    return (
        _count(body, r"passed"),
        _count(body, r"failed"),
        _count(body, r"errors?"),
    )


def _final_summary_body(output: str) -> str | None:
    """Return the text before ' in Xs' on the last summary-looking line."""
    for line in reversed(output.splitlines()):
        match = _FINAL_LINE_RE.match(line.strip())
        if match and _COUNT_HINT_RE.search(match.group("body")):
            return match.group("body")
    return None


def _count(body: str, word: str) -> str:
    match = re.search(rf"\b(\d+) {word}\b", body)
    return match.group(1) if match else "0"
