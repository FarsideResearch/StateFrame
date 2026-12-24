"""A bounded, observational pass over existing blind witnesses after public green."""

from __future__ import annotations

import ast
import hashlib
import logging
import re
import shutil
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from .kernel_blind_witness import (
        WITNESS_STATE_KEY,
        _canonical_witness_relative,
        _completed_output,
        _junit_setup_error,
        _ordered_witness_paths,
        _run_witness_sandboxed,
        _traceback_paths,
        _witness_junit_cases,
        _witness_pytest_command,
        _witness_test_environment,
        _witness_test_python,
        ran_as_coroutine,
        witness_paths,
    )
    from .kernel_check_receipts import current_wire_revision
    from .kernel_coroutine_checks import COROUTINE_NOTE
    from .kernel_wire_identity import public_wire_text
    from .kernel_wire_truth_facts import _current_public_check
else:
    from kernel_blind_witness import (
        WITNESS_STATE_KEY,
        _canonical_witness_relative,
        _completed_output,
        _junit_setup_error,
        _ordered_witness_paths,
        _run_witness_sandboxed,
        _traceback_paths,
        _witness_junit_cases,
        _witness_pytest_command,
        _witness_test_environment,
        _witness_test_python,
        ran_as_coroutine,
        witness_paths,
    )
    from kernel_check_receipts import current_wire_revision
    from kernel_coroutine_checks import COROUTINE_NOTE
    from kernel_wire_identity import public_wire_text
    from kernel_wire_truth_facts import _current_public_check

_LOGGER = logging.getLogger(__name__)

_MAX_WITNESSES = 8
_MAX_FILES = 512
_MAX_INPUT_BYTES = 16 * 1024 * 1024
_SCAN_SECONDS = 10
_CASE_SECONDS = 2
_SHA256 = re.compile(r"sha256:[a-f0-9]{64}")


def _workspace_files(binding: Mapping[str, object]) -> dict[str, str]:
    product = binding.get("product_files")
    harness = binding.get("harness_files")
    if not isinstance(product, Mapping) or not product or not isinstance(harness, Mapping):
        return {}
    if len(product) + len(harness) > _MAX_FILES or product.keys() & harness.keys():
        return {}
    files = {**product, **harness}
    return files if all(
        isinstance(name, str) and _canonical_witness_relative(name)
        and isinstance(sha, str) and _SHA256.fullmatch(sha)
        for name, sha in files.items()
    ) else {}


def _bind_files(root: Path, files: Mapping[str, str], scratch: Path | None = None) -> None:
    remaining = _MAX_INPUT_BYTES
    for relative, expected in files.items():
        if not _canonical_witness_relative(relative):
            raise ValueError("unbound witness input path")
        file = root / relative
        if (file != file.resolve(strict=True) or not file.is_relative_to(root)
                or not file.is_file()):
            raise ValueError("unbound witness input path")
        with file.open("rb") as source:
            content = source.read(remaining + 1)
        remaining -= len(content)
        if remaining < 0 or "sha256:" + hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("witness input changed or exceeded the byte bound")
        if scratch is not None:
            destination = scratch / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)


def _owned_paths(state: Mapping[str, object], harness: Mapping[str, str]) -> list[tuple[str, str]]:
    records = state.get(WITNESS_STATE_KEY)
    if not isinstance(records, Mapping):
        return []
    return [
        (obligation, path)
        for obligation, path in _ordered_witness_paths(witness_paths(state))
        if (record := records.get(obligation)) is not None
        and isinstance(record, Mapping) and record.get("status") == "authored"
        and harness.get(path) == "sha256:" + str(record.get("sha256", ""))
    ]


def _public_quotes(state: Mapping[str, object], task: str) -> dict[str, str]:
    spec = state.get("spec_obligations")
    requirements = spec.get("obligations") if isinstance(spec, Mapping) else None
    if not isinstance(requirements, (tuple, list)):
        return {}
    quotes = {}
    for obligation in requirements:
        source = obligation.get("source") if isinstance(obligation, Mapping) else None
        quote = source.get("quote") if isinstance(source, Mapping) else None
        if isinstance(quote, str) and 0 < len(quote) <= 650 and quote.strip() and quote in task:
            quotes[str(obligation.get("id", ""))] = quote
    return quotes


def _product_frame(detail: str, root: Path, files: set[Path]) -> bool:
    return any(
        (path if path.is_absolute() else root / path).resolve() in files
        for path in _traceback_paths(detail)
    )


def _failure_report(root: Path, witness: Path, junit: Path, execution: object,
                    product_paths: set[Path]) -> tuple[str, str] | None:
    completed = getattr(execution, "completed", None)
    if getattr(execution, "timed_out", False) or getattr(completed, "returncode", None) != 1:
        return None
    cases, error = _witness_junit_cases(root, junit.relative_to(root).as_posix())
    if (error is not None or not cases or any(case.find("error") is not None for case in cases)
            or _junit_setup_error(cases, root=root, witness_file=witness,
                                  output=_completed_output(completed)) is not None):
        return None
    for case in cases:
        issue = case.find("failure")
        name = case.get("name", "")
        if issue is None or not re.fullmatch(r"test_[A-Za-z0-9_]+", name):
            continue
        detail = issue.text or ""
        if _product_frame(detail, root, product_paths):
            summary = issue.get("message", "").splitlines()
            if summary:
                note = f" {COROUTINE_NOTE}" if ran_as_coroutine(case) else ""
                return name, summary[0][:500] + note
    return None


def _execute(root: Path, paths: list[tuple[str, str]], test_python: str,
             product_files: Mapping[str, str],
             deadline: float) -> tuple[str, str, str, str] | None:
    for obligation, relative in paths:
        if time.monotonic() >= deadline:
            break
        with tempfile.TemporaryDirectory(prefix="witness-case-", dir=root.parent) as tmp:
            work = Path(tmp) / "repo"
            shutil.copytree(root, work)
            environment = _witness_test_environment(work)
            junit = work / ".stateframe-early-witness.xml"
            if junit.exists():
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            command = _witness_pytest_command(test_python, environment, junit.name, relative)
            execution = _run_witness_sandboxed(
                command, work, environment=environment, timeout=min(_CASE_SECONDS, remaining))
            product_paths = {work / name for name in product_files}
            if report := _failure_report(work, work / relative, junit, execution, product_paths):
                name, error = report
                return obligation, relative, name, error
    return None


def _invocation(path: Path, name: str) -> str:
    source = path.read_text(encoding="utf-8")
    nodes = [node for node in ast.walk(ast.parse(source))
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name]
    if len(nodes) != 1:
        return ""
    lines = source.splitlines(keepends=True)
    node = nodes[0]
    return "".join(lines[node.lineno - 1:node.end_lineno])[:1350].rstrip()


@dataclass(frozen=True, slots=True)
class EarlyWitnessObservation:
    content: str
    product_revision: str
    witness_digest: str
    evidence_id: str


def early_witness_note(root: Path, runtime: object, state: Mapping[str, object],
                       task: str) -> EarlyWitnessObservation | None:
    """Observe one product-frame failure without upgrading any check or ledger verdict."""
    if (getattr(runtime, "_early_witness_attempted", False)
            or not getattr(runtime, "_last_product_edit_request_id", None)):
        return None
    journal = getattr(runtime, "journal", None)
    try:
        binding = dict(runtime.binding())
        files = _workspace_files(binding)
        if not files:
            return None
        owned = _owned_paths(state, binding["harness_files"])
        quotes = _public_quotes(state, task)
        paths = [(obligation, path) for obligation, path in owned if obligation in quotes][:_MAX_WITNESSES]
        scoped = _current_public_check(runtime, binding)
        if not paths or not isinstance(scoped, tuple) or not scoped[0] or not scoped[1]:
            return None
        revision = current_wire_revision(runtime)
        if not _SHA256.fullmatch(revision):
            return None

        runtime._early_witness_attempted = True
        root = root.resolve(strict=True)
        deadline = time.monotonic() + _SCAN_SECONDS
        with tempfile.TemporaryDirectory(prefix="stateframe-early-witness-") as tmp:
            scratch = Path(tmp) / "inputs"
            scratch.mkdir()
            _bind_files(root, files, scratch)
            result = _execute(scratch, paths, _witness_test_python(), binding["product_files"], deadline)
            if result is None:
                return None
            obligation, relative, name, error = result
            invocation = _invocation(scratch / relative, name)
        _bind_files(root, files)
        current = runtime.binding()
        if (current != binding or _workspace_files(current) != files
                or current_wire_revision(runtime) != revision or not invocation
                or _owned_paths(state, binding["harness_files"]) != owned
                or _public_quotes(state, task).get(obligation) != quotes[obligation]):
            return None
        witness_digest = files[relative]
        error = public_wire_text(error, journal)
        journal.emit("early_blind_witness_observed", product_revision=revision, witness_path=relative,
                     witness_digest=witness_digest, obligation_id=obligation, dispatch=False)
    except (AttributeError, OSError, RuntimeError, SyntaxError, TypeError, ValueError) as error:
        _LOGGER.debug("Unable to bind early witness evidence (%s)", type(error).__name__)
        return None
    content = (
        f"[Early public witness observation] revision={revision}; witness={witness_digest}\n"
        f"Public requirement {obligation}: {quotes[obligation]}\n"
        f"Observed FAIL: {relative}::{name} — {error}\n"
        "Executed witness source (preview):\n" + invocation
    )
    return EarlyWitnessObservation(
        content, revision, witness_digest, f"early-witness:{relative}::{obligation}",
    )
