"""``stateframe resume <run-dir>``: decide whether an interrupted run can continue, and set it up.

A run stopped before it finished (Ctrl-C, ``kill``, ``kill -9``, a laptop that slept or crashed, a model
server that went away) keeps everything resume needs in its run directory: the frozen run spec (engine
settings, task, endpoint), the read-only start snapshot ``parent/``, and every model exchange under
``wire/``. Resume moves that attempt's files to ``attempts/<n>/``, gives the engine a
fresh working copy of the start state, and restarts the SAME engine with the SAME settings. The engine is
answered from the recorded responses until it reaches the point where the attempt stopped
(``replay_tape``), then continues live. Requests stay frame-only throughout: no history is added.

A run made by another engine release, or stopped at a step limit that is now raised, cannot be replayed; its
saved work continues in a new run instead (``run_capsule``).

Resume refuses, with the reason, when the run cannot continue truthfully: the run already finished, its
records are damaged, an engine is still running on it, or the last attempt stopped for a reason that replay
would only reproduce.
"""
from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import stat
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from . import outcomes, profiles, replay_tape, workcopy
from .engine.kernel_safe_paths import safe_expanduser, safe_home
from .engine.kernel_tool_tape import TapeRecord, ToolTape, ToolTapeError
from .storage_gc import ENV_REMOVAL_NAME, _write_json_atomic, remove_tree

ENGINE_LOCK = ".engine.lock"
RUN_LOCK = ".run.lock"
# Per-attempt files: moved to attempts/<n>/ on resume, so the resumed attempt writes its own.
# The pending-verified marker moves first: an archive killed partway must never leave it at the run
# root without the wire/ it proves (the next attempt would then retire a check it never ran).
# send-starts.jsonl is archived with sends.jsonl, so each attempt's summary counts only its own
# requests (in flight, failed or unreceipted).
ATTEMPT_FILES = ("resume-pending-verified.json", "worker", "wire", "requests", "requests.pack.xz",
                 "sends.jsonl",
                 "send-starts.jsonl",
                 "engine.log", "engine-result.json",
                 "child-traceback.txt", "summary.json", "final.diff", "tests-after.txt",
                 "resume-divergence.json", "workspace", "checks",
                 "checkpoint-refused.json",
                 "env", "env-sites.json", "shell-home", "shell-cache",
                 "shell-ask.json", "shell-answer.json", "hooks")


CHECKPOINT_SCHEMA = "stateframe-engine-checkpoint/1"
PARALLEL_RECOVERY_SCHEMA = "stateframe-parallel-recovery/1"
PARALLEL_INTENT_SCHEMA = "stateframe-parallel-intent/1"
PARALLEL_INPUT_REFUSAL_SCHEMA = "stateframe-parallel-input-refusal/1"
_PARALLEL_CALL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_SUBFRAME_BLOCK_REASONS = frozenset({
    "NEEDS_UNOWNED_FILE", "INTERFACE_WRONG", "CONTRACT_IMPOSSIBLE", "CHECK_WRONG", "OTHER",
})


class ResumeRefused(RuntimeError):
    """The run directory cannot be resumed; the message says why and what to do."""


def _blocked_dispatch_marker(run: Path) -> dict[str, str] | None:
    """Read the consumed dispatch left even if the terminal receipt was interrupted."""
    root = run / "worker" / "measurement-runs"
    if root.is_symlink():
        raise ResumeRefused("subframe blocked dispatch state is a symlink")
    markers = list(root.glob("*/subframe-blocked.json"))
    if not markers:
        return None
    if len(markers) != 1 or markers[0].is_symlink() or markers[0].parent.is_symlink():
        raise ResumeRefused("subframe blocked dispatch state is ambiguous or unsafe")
    try:
        value = json.loads(markers[0].read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise ResumeRefused(f"subframe blocked dispatch state is damaged: {error}") from error
    if (not isinstance(value, dict) or set(value) != {"dispatch_id", "reason_code", "detail"}
            or not isinstance(value["dispatch_id"], str) or not value["dispatch_id"]
            or not isinstance(value["reason_code"], str)
            or value["reason_code"] not in _SUBFRAME_BLOCK_REASONS
            or not isinstance(value["detail"], str) or len(value["detail"]) > 300):
        raise ResumeRefused("subframe blocked dispatch state has invalid fields")
    return value


def _lock_holder(path: Path) -> str | None:
    """The pid recorded in a lock file that some live process still holds, else None."""
    if not path.is_file():
        return None
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.seek(0)
            return handle.read().strip() or "unknown"
        fcntl.flock(handle, fcntl.LOCK_UN)
    return None


def hold_run_lock(run: Path):
    """The runner's lock for one ``run``/``resume`` on this directory (released by the OS on exit)."""
    handle = (run / RUN_LOCK).open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise ResumeRefused("this run directory is in use by another stateframe process") from None
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()) + "\n")
    handle.flush()
    return handle


def _journal_lineage_ok(run: Path) -> str | None:
    """Structural check of the engine journal: contiguous sequence and hash links.

    A torn final record (the process was killed while appending) is expected after a hard kill.
    Returns a problem description, or None.
    """
    from .engine.kernel_journal_store import journal_paths, open_journal

    journals = journal_paths(run / "worker" / "measurement-runs")
    if len(journals) > 1:
        return "more than one engine journal in worker/measurement-runs"
    if not journals:
        return None  # stopped before the engine opened its journal
    with open_journal(journals[0], binary=True) as source:
        lines = source.read().split(b"\n")
    previous, expected = None, 1
    for number, line in enumerate(lines, start=1):
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            if number == len(lines):
                return None  # torn tail
            return f"journal record {number} is not valid JSON"
        if (not isinstance(record, dict) or record.get("sequence") != expected
                or record.get("previous_hash") != previous or not isinstance(record.get("record_hash"), str)):
            return f"journal lineage broken at record {number}"
        previous, expected = record["record_hash"], expected + 1
    return None


def carry_forward(spec: dict, tape: list[dict[str, object]], diverged: bool,
                  pending: dict[str, object] | None = None) -> list[dict[str, object]]:
    """The tape a resume should replay, given the stopped attempt's own completed exchanges.

    An attempt that was itself a resume and stopped while still replaying (killed, power loss) recorded only the
    prefix it got through; the rest of its tape is still valid and lives in the earlier attempt's archived files.
    Its own exchanges and any pending next request must be a faithful prefix of that tape
    (same raw requests, no divergence);
    otherwise its own exchanges are the whole truth and nothing is carried.
    """
    previous = (spec.get("resume") or {}).get("tape")
    if diverged or not isinstance(previous, list) or len(tape) >= len(previous):
        return tape
    swap = (spec.get("resume") or {}).get("model_swap")
    for own, old in zip(tape, previous):
        try:
            current = Path(str(own["request"])).read_bytes()
            recorded = Path(str(old["request"])).read_bytes()
        except (KeyError, OSError):
            return tape
        if current != recorded and replay_tape.with_recorded_model(current, recorded, swap) != recorded:
            return tape
    for in_flight, old in zip(replay_tape.pending_records(pending), previous[len(tape):]):
        try:
            current = Path(str(in_flight["request"])).read_bytes()
            recorded = Path(str(old["request"])).read_bytes()
        except (KeyError, OSError):
            return tape
        if current != recorded and replay_tape.with_recorded_model(current, recorded, swap) != recorded:
            return tape
    return tape + previous[len(tape):]


def _faithful_completed_request(own: dict[str, object], old: dict[str, object], *,
                               routed: bool, route_changes: list[dict[str, object]]) -> bool:
    if own.get("request_digest") == old.get("request_digest"):
        return True
    if not routed:
        return False
    swap = replay_tape.route_model_swap(old.get("route"), route_changes)
    own_path, old_path = own.get("request"), old.get("request")
    if swap is None or not isinstance(own_path, str) or not isinstance(old_path, str):
        return False
    try:
        alternate = replay_tape.with_recorded_model(Path(own_path).read_bytes(),
                                                    Path(old_path).read_bytes(), swap)
    except OSError:
        return False
    return alternate is not None and replay_tape.normalized_digest(alternate) == old.get("request_digest")


def _interrupted_archive_tape(run: Path, spec: dict) -> list[dict[str, object]] | None:
    """Recover the completed tape moved by a first archive killed before spec.json was updated."""
    if not spec.get("routes") or "resume" in spec or not (run / "attempts").is_dir():
        return None
    folders = sorted((p for p in (run / "attempts").iterdir() if p.is_dir() and p.name.isdigit()),
                     key=lambda p: int(p.name), reverse=True)
    for folder in folders:
        if (folder / "wire").is_dir():
            return replay_tape.build(folder / "wire", folder / "sends.jsonl",
                                     routes_required=bool(spec.get("routes")))
    return None


def _interrupted_archive(run: Path, spec: dict) -> Path | None:
    """Find the unfinished archive of the attempt still named by the live spec."""
    attempts = run / "attempts"
    seed = spec.get("run_identity_seed")
    resume = spec.get("resume")
    if not isinstance(seed, str) or not attempts.is_dir():
        return None
    if resume is not None and not isinstance(resume, dict):
        return None
    active_attempt = (resume or {}).get("attempt", 1)
    if type(active_attempt) is not int:
        return None
    folders = sorted((p for p in attempts.iterdir() if p.name.isdecimal()
                      and int(p.name) >= active_attempt
                      and p.is_dir() and not p.is_symlink()), key=lambda p: int(p.name), reverse=True)
    for folder in folders:
        # spec.json is copied before the first attempt-file move, so it alone can identify a killed archive.
        try:
            if (folder / "spec.json").is_symlink():
                continue
            archived = json.loads((folder / "spec.json").read_bytes())
            archived_attempt = (archived.get("resume") or {}).get("attempt", 1)
        except (OSError, ValueError, AttributeError):
            continue
        if archived.get("run_identity_seed") == seed and archived_attempt == active_attempt:
            return folder
    return None


def _attempt_file(run: Path, archive: Path | None, name: str) -> Path:
    live = run / name
    return archive / name if archive is not None and not live.exists() else live


def _refused_checkpoint(run: Path, archive: Path | None, resume: dict) -> bool:
    """Whether the stopped attempt restored a checkpoint that did not rebuild the recorded requests."""
    checkpoint = resume.get("checkpoint")
    if not isinstance(checkpoint, dict) or not checkpoint.get("dir") or checkpoint.get("status") == "skipped":
        return False
    if _attempt_file(run, archive, replay_tape.REFUSAL_FILE).is_file():
        return True
    # A kill can come after the rebuilt request was recorded and before its refusal was. Then the replay's own
    # comparison decides. It pairs requests by position: a failed send keeps its number, so numbers can shift.
    try:
        log = _attempt_file(run, archive, "engine.log")
        if log.is_file() and any(line.startswith(b'[sf] {"kind":"checkpoint_verified"')
                                 for line in log.read_bytes().splitlines()):
            return False
        wire, tape = _attempt_file(run, archive, "wire"), resume.get("tape") or []
        own = len(replay_tape.build(wire, _attempt_file(run, archive, "sends.jsonl")))
        in_flight = replay_tape.pending_records(resume.get("pending"))[max(0, own - len(tape)):]
        recorded = replay_tape.Replayer(tape[own:], resume.get("model_swap"), strict=True,
                                        pending=replay_tape.pending_batch(in_flight))
        for item in replay_tape.pending_records(replay_tape.pending_request(wire)):
            recorded.answer(Path(str(item["request"])).read_bytes(), route=item.get("route"),
                            endpoint_identity=item.get("endpoint_identity"))
        return recorded.diverged is not None
    except (OSError, KeyError, replay_tape.TapeError):
        return False  # damaged records are reported where the tape is built


def _attempt_to_replay(run: Path, spec: dict, archive: Path | None) -> Path | None:
    """The attempt before the stopped one, when that one refused its checkpoint and was not replayed yet.

    A refused attempt holds only the restored part and a request from a state that is not the run's. Taken as
    the recording, that request would be compared with itself, and the same checkpoint would pass.
    """
    resume = spec.get("resume")
    if not isinstance(resume, dict) or not _refused_checkpoint(run, archive, resume):
        return None
    previous = resume.get("previous_attempt")
    name = Path(previous).name if isinstance(previous, str) else ""
    source = run / "attempts" / name
    if not name.isdecimal() or source.is_symlink() or not (source / "wire").is_dir():
        raise ResumeRefused("the last attempt refused its checkpoint, and the attempt before it is missing, so "
                            "this run cannot be replayed; start a new run")
    return source


def _pending_marker_matches(wire_dir: Path, pending: dict[str, object],
                            route_changes: list[dict[str, object]]) -> bool:
    pending = replay_tape.pending_records(pending)[-1]
    marker = wire_dir.parent / "resume-pending-verified.json"
    try:
        verified = json.loads(marker.read_bytes())
    except (OSError, ValueError):
        return False
    if (not isinstance(verified, dict) or type(verified.get("send")) is not int
            or verified.get("send") != pending.get("send")
            or verified.get("recorded_route") != pending.get("route")
            or not isinstance(verified.get("route"), dict)
            or not isinstance(pending.get("route"), dict)
            or not replay_tape.Replayer([], route_changes=route_changes)._route_matches(
                pending["route"], verified["route"])):
        return False
    request_path = pending.get("request")
    try:
        request_sha256 = (hashlib.sha256(Path(request_path).read_bytes()).hexdigest()
                          if isinstance(request_path, str) else None)
    except OSError:
        return False
    return verified.get("request_sha256") == request_sha256


def carry_forward_records(spec: dict, own_tape: list[dict[str, object]],
                          own_pending: dict[str, object] | None, wire_dir: Path, *, diverged: bool,
                          restart_live: bool = False,
                          interrupted_archive_tape: list[dict[str, object]] | None = None
                          ) -> tuple[list[dict[str, object]], dict[str, object] | None,
                                     list[dict[str, object]], str | None]:
    """Select replay records and trust a routed in-flight check only with direct proof."""
    if restart_live:
        return [], None, [], None
    prior = spec.get("resume") or {}
    previous = prior.get("tape") if "resume" in spec else interrupted_archive_tape
    prior_route_changes = (prior.get("route_changes") or []) if spec.get("routes") else []
    faithful = (not diverged and isinstance(previous, list) and len(own_tape) <= len(previous)
                and all(_faithful_completed_request(own, old, routed=bool(spec.get("routes")),
                                                   route_changes=prior_route_changes)
                        for own, old in zip(own_tape, previous)))
    tape = own_tape + previous[len(own_tape):] if faithful else own_tape
    if not spec.get("routes"):
        return tape, None, [], None
    if "resume" not in spec and interrupted_archive_tape is None:
        return own_tape, own_pending, prior_route_changes, None
    if "resume" in spec and not diverged and isinstance(prior.get("pending"), dict) \
            and _pending_marker_matches(wire_dir, prior["pending"], prior_route_changes):
        return own_tape, own_pending, prior_route_changes, None
    reason = ("interrupted_archive" if "resume" not in spec else "diverged" if diverged
              else "no_pending_check" if not isinstance(prior.get("pending"), dict)
              else "unverified_pending")
    return tape, None, prior_route_changes, reason


def model_swap_for(spec: dict, model: str | None) -> dict[str, object] | None:
    """The model-name swap a resume runs under, or None.

    ``model`` is the name the endpoint serves now (``stateframe resume --model``); the run's records were made
    under ``spec["model"]`` and, after an earlier swapped resume, partly under older names. Replay sets the
    request's model field back to the name each recorded request carries, and only to one of these names.
    """
    current = str(spec["model"])
    served = current if model is None else model
    previous = ((spec.get("resume") or {}).get("model_swap") or {}).get("recorded") or []
    recorded = sorted(({str(name) for name in previous} | {current}) - {served})
    return {"served": served, "recorded": recorded} if recorded else None


def _terminal_resume_refusal(status: object, summary: dict, *, hooks_only: bool = False,
                             terminal: dict | None = None) -> str | None:
    """The terminal-result refusals shared by resume assessment and storage retention."""
    if (status == "RUN_INCOMPLETE" and isinstance(summary.get("engine_terminal"), dict)
            and summary["engine_terminal"].get("reason_code") == "DISCOVERY_SCOPE_NEEDS_TARGET"):
        return "empty discovery answer needs --target or --edit; start a new run"
    if (summary.get("runtime_outcome") == "hook_refused"
            or summary.get("engine_result") in {"HOOK_DENIED", "HOOK_FAILED"}):
        return "hook refused prompt submission; start a new run"
    if (status == "HOOK_CONTAINMENT" or summary.get("runtime_outcome") == "hook_containment"):
        return "HOOK_CONTAINMENT run cannot be resumed; start a new run"
    if status == "HOOK_BLOCKED":
        return "HOOK_BLOCKED run cannot be resumed; start a new run"
    if status == "CONTINUATION_BLOCKED":
        return "CONTINUATION_BLOCKED run cannot be resumed; start a new run"
    if hooks_only:
        return None
    if status == "SUBFRAME_BLOCKED":
        return "this subframe run already finished blocked; start a new run for more work"
    if status in outcomes.SUBMISSION_RESULTS:
        return "this run already finished: the engine submitted its result " \
            "(see summary.json and final.diff); start a new run for more work"
    if status in outcomes.SEAL_FAILURES and not outcomes.stopped_by_workspace_change(
            terminal or summary.get("engine_terminal")):
        return f"the last attempt stopped with {status} while preparing a request; " \
            "replaying it on the same engine would stop at the same point"
    return None


def run_finished_for_good(run_dir: Path) -> bool:
    """True only for a terminal engine result that resume refuses for its terminal outcome."""
    terminal = outcomes.terminal_receipt(run_dir)
    status = terminal.get("result")
    if not isinstance(status, str) or not status:
        return False
    try:
        summary = json.loads((run_dir / "summary.json").read_text())
    except (OSError, ValueError):
        summary = {}
    return _terminal_resume_refusal(status, summary if isinstance(summary, dict) else {},
                                    terminal=terminal) is not None


def finished_for_good(run: Path) -> bool:
    """Compatibility alias for the single run-finish eligibility rule."""
    return run_finished_for_good(run)


def _inspect_parallel_pending(run: Path, pending: tuple[object, ...]) -> dict[str, object] | None:
    """Inspect the one supported parallel recovery intent without changing run artifacts."""
    if len(pending) != 1 or getattr(pending[0], "tool", None) != "parallel":
        return None
    record = pending[0]
    args = getattr(record, "args", None)
    if isinstance(args, dict) and args.get("schema") == PARALLEL_INPUT_REFUSAL_SCHEMA:
        from .engine.kernel_parallel_records import canonical_json
        arguments = args.get("arguments")
        if (set(args) != {"schema", "arguments"} or not isinstance(arguments, dict)
                or record.replay_class != "local"
                or record.capability_digest != hashlib.sha256(b"stateframe-subframe-input/1").hexdigest()
                or record.definition_digest != hashlib.sha256(canonical_json(arguments)).hexdigest()
                or not isinstance(record.call_id, str) or not record.call_id):
            raise ResumeRefused("pending subframe input refusal intent is invalid")
        call_id = (record.call_id if _PARALLEL_CALL_ID.fullmatch(record.call_id)
                   else "call_" + hashlib.sha256(record.call_id.encode()).hexdigest()[:40])
        artifact_root = run / "parallel" / call_id
        if (artifact_root.parent.is_symlink() or artifact_root.is_symlink()
                or any((artifact_root / name).exists() or (artifact_root / name).is_symlink()
                       for name in ("units", "snapshots", "proposals", "txn", "intent.json"))):
            raise ResumeRefused("pending subframe input refusal has unexpected execution artifacts")
        return {"schema": PARALLEL_INPUT_REFUSAL_SCHEMA,
                "call_id": record.call_id, "arguments": arguments}
    intents = []
    if isinstance(args, dict) and args.get("schema") in {PARALLEL_RECOVERY_SCHEMA, PARALLEL_INTENT_SCHEMA}:
        intents.append(args)
    elif isinstance(args, dict):
        for key in ("recovery", "parallel_recovery"):
            candidate = args.get(key)
            if isinstance(candidate, dict) and candidate.get("schema") == PARALLEL_RECOVERY_SCHEMA:
                intents.append(candidate)
    if len(intents) != 1:
        return None
    intent = intents[0]
    from .engine.kernel_parallel_records import (
        AdmissionResult,
        ParallelRecordError,
        ParallelRequest,
        Proposal,
        UnitSpec,
    )
    live_intent = intent.get("schema") == PARALLEL_INTENT_SCHEMA
    required = {"schema", "call_id", "request", "admission", "reservations", "generation",
                "mode", "policy_digest", "executions"}
    if live_intent:
        required |= {"meter_calibration", "subframe_cap_calibration", "requirements_digest",
                     "snapshot_manifests"}
    if set(intent) != required:
        raise ResumeRefused(f"subframe recovery intent must contain exactly {sorted(required)}")
    try:
        request = ParallelRequest.from_json(intent["request"])
        admission = AdmissionResult.from_json(intent["admission"])
    except (ParallelRecordError, TypeError) as error:
        raise ResumeRefused(f"subframe recovery intent has invalid records: {error}") from error
    ids = {item.id for item in request.units}
    reservations = intent["reservations"]
    if (intent["call_id"] != request.call_id or intent["mode"] != request.mode
            or intent["generation"] != admission.generation or admission.status != "ADMITTED"
            or len(ids) != len(request.units) or set(admission.order) != ids
            or len(admission.order) != len(ids) or not isinstance(reservations, dict)
            or set(reservations) != ids or any(type(value) is not int or value < 1
                                               for value in reservations.values())
            or not isinstance(intent["policy_digest"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", intent["policy_digest"])):
        raise ResumeRefused("subframe recovery intent identities are inconsistent")
    call_id = intent.get("call_id")
    if not isinstance(call_id, str) or not _PARALLEL_CALL_ID.fullmatch(call_id):
        raise ResumeRefused("parallel recovery intent has an invalid call_id")
    parallel_root = run / "parallel"
    artifact_root = parallel_root / call_id
    if parallel_root.is_symlink() or artifact_root.is_symlink():
        raise ResumeRefused("parallel recovery artifacts contain a symlink")
    if not parallel_root.is_dir() or not artifact_root.is_dir():
        raise ResumeRefused("parallel recovery artifacts are missing")
    from .engine.kernel_parallel import ParallelError, _StartSnapshot

    if live_intent:
        # The tape freezes admission; the host adds executions and later snapshots to
        # intent.json. Authenticate the unchanged fields before using those additions.
        path = artifact_root / "intent.json"
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > (16 << 20):
                raise ValueError("live intent is missing, linked, or too large")
            on_disk = json.loads(path.read_bytes())
            if not isinstance(on_disk, dict) or set(on_disk) != required:
                raise ValueError("live intent has invalid fields")
            unchanged = {key: value for key, value in intent.items()
                         if key not in {"executions", "snapshot_manifests"}}
            durable_unchanged = {key: value for key, value in on_disk.items()
                                 if key not in {"executions", "snapshot_manifests"}}
            if durable_unchanged != unchanged:
                raise ValueError("live intent differs from the tape")
            initial = intent["snapshot_manifests"]
            snapshots = on_disk["snapshot_manifests"]
            if (not isinstance(initial, dict) or set(initial) != {"g0"}
                    or not isinstance(snapshots, dict) or snapshots.get("g0") != initial["g0"]
                    or not isinstance(on_disk["executions"], list)
                    or record.replay_class != "local"
                    or intent["call_id"] != (record.call_id if _PARALLEL_CALL_ID.fullmatch(record.call_id)
                                              else "call_" + hashlib.sha256(record.call_id.encode()).hexdigest()[:40])
                    or record.capability_digest != intent["policy_digest"]
                    or record.definition_digest != request.digest()
                    or record.pre_manifest_digest != admission.manifest_digest):
                raise ValueError("live intent identity differs from the tape")
            for key, digest in snapshots.items():
                if (not isinstance(key, str) or not re.fullmatch(r"g[0-9]+", key)
                        or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
                    raise ValueError("live snapshot identity is invalid")
                snapshot = artifact_root / "snapshots" / key
                if snapshot.is_symlink() or snapshot.parent.is_symlink():
                    raise ValueError("live snapshot is a symlink")
                captured = _StartSnapshot(snapshot, int(key[1:]))
                if (captured.snapshot_manifest_digest != digest
                        or (key == "g0" and captured.manifest_digest != admission.manifest_digest)):
                    raise ValueError("live snapshot differs from its recorded digest")
        except (OSError, ValueError, TypeError, KeyError, ParallelError) as error:
            raise ResumeRefused(f"parallel recovery live intent is damaged: {error}") from error
        intent = on_disk
    try:
        from .engine.kernel_parallel_txn import (
            TxnStore,
            TxnStoreError,
            inspect_recovery,
        )
    except ImportError as error:
        raise ResumeRefused(f"parallel recovery support is unavailable: {error}") from error
    try:
        descriptor = inspect_recovery(artifact_root, intent)
    except (OSError, TxnStoreError, ValueError) as error:
        raise ResumeRefused(f"parallel recovery artifacts are damaged: {error}") from error
    from .engine.kernel_parallel_admission import DirectorySnapshot
    contracts = {item.id: item for item in request.units}
    if len({item.unit_id for item in descriptor.executions}) != len(descriptor.executions):
        raise ResumeRefused("subframe recovery has duplicate execution identities")
    for execution in descriptor.executions:
        expected = artifact_root / "units" / execution.unit_id
        if (execution.unit_id not in ids or Path(execution.run_dir) != expected
                or expected.is_symlink() or not expected.is_dir()):
            raise ResumeRefused("subframe recovery execution path or identity is invalid")
        path = expected / "unit-spec.json"
        try:
            if path.is_symlink():
                raise ValueError("spec is a symlink")
            unit_spec = UnitSpec.from_json(json.loads(path.read_text(encoding="utf-8")))
            snapshot = artifact_root / "snapshots" / f"g{unit_spec.start_generation}"
            if snapshot.is_symlink() or snapshot.parent.is_symlink():
                raise ValueError("snapshot path is a symlink")
            manifest = (_StartSnapshot(snapshot, unit_spec.start_generation).manifest_digest
                        if live_intent else DirectorySnapshot(snapshot, unit_spec.start_generation).manifest_digest)
        except (OSError, ValueError, ParallelRecordError, ParallelError) as error:
            raise ResumeRefused(f"subframe recovery spec or snapshot is damaged: {error}") from error
        if (unit_spec.digest() != execution.spec_digest or unit_spec.call_id != request.call_id
                or unit_spec.unit_id != execution.unit_id
                or unit_spec.execution_id != execution.execution_id
                or unit_spec.contract.digest() != contracts[execution.unit_id].digest()
                or unit_spec.policy_digest != intent["policy_digest"]
                or unit_spec.limits != admission.limits
                or unit_spec.admission_generation != admission.generation
                or manifest != unit_spec.start_manifest_digest):
            raise ResumeRefused("subframe recovery spec or start snapshot identity differs from intent")
    for name in descriptor.proposals:
        proposal_dir = artifact_root / "proposals" / name
        proposal_path = proposal_dir / "proposal.json"
        try:
            if proposal_dir.is_symlink() or proposal_path.is_symlink():
                raise ValueError("proposal path is a symlink")
            proposal = Proposal.from_json(json.loads(proposal_path.read_text(encoding="utf-8")))
            if proposal.call_id != request.call_id or proposal.unit_id != name or name not in ids:
                raise ValueError("proposal identity differs from intent")
            for entry in proposal.entries:
                blob = proposal_dir / "blobs" / entry.after_sha256
                if blob.is_symlink() or hashlib.sha256(blob.read_bytes()).hexdigest() != entry.after_sha256:
                    raise ValueError(f"proposal blob is damaged: {entry.path}")
            digest_path = proposal_dir / "digest.json"
            if digest_path.exists() and json.loads(digest_path.read_text()).get("proposal_digest") != proposal.digest():
                raise ValueError("proposal digest sidecar differs from proposal")
        except (OSError, ValueError, ParallelRecordError) as error:
            raise ResumeRefused(f"subframe recovery proposal is damaged: {error}") from error
    try:
        history = TxnStore(artifact_root / "txn")._read(repair=False)
        for record, _, _ in history:
            if record.unit_id not in ids or record.call_id != request.call_id:
                raise ValueError("transaction identity differs from intent")
            for digest in {record.pre_manifest_digest, *(entry.after_sha256 for entry in record.entries)}:
                blob = artifact_root / "txn" / "blobs" / digest
                if blob.is_symlink() or hashlib.sha256(blob.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"transaction blob is damaged: {digest}")
    except (OSError, ValueError, TxnStoreError) as error:
        raise ResumeRefused(f"subframe recovery transaction is damaged: {error}") from error
    return descriptor.to_json()


def _cut_off(tape: ToolTape) -> list[TapeRecord]:
    """The calls that were running at the stop, apart from those whose own records say what they did."""
    return [item for item in tape.pending() if item.tool not in ("parallel", "mutate")]


def _can_act_outside(item: TapeRecord, spec: Mapping[str, object]) -> bool:
    """Whether a call that was cut off can have changed something outside the run."""
    settings = spec.get("tool_settings")
    settings = settings if isinstance(settings, Mapping) else {}
    # A background command is recorded as an observation, whatever its network can reach.
    background = item.tool == "shell" and isinstance(item.args, dict) and item.args.get("background")
    return bool(item.replay_class == "external" or background and settings.get("shell_network") == "full")


def unfinished_call(run: Path, spec: dict) -> bool:
    """Whether a tool call was still running at the stop. The caller has checked the tape."""
    return bool(_cut_off(ToolTape(_attempt_file(run, _interrupted_archive(run, spec), "tool-tape.jsonl").parent)))


def _tool_safety(run: Path, spec: dict, *, replay_external: bool,
                 parallel_pending: bool = False, read_only: bool = False) -> list[dict[str, str]]:
    """Check the live tape and prior external effects before any attempt is archived.

    With ``read_only`` the run is only read and a new one continues from its saved files. A call that was cut off
    does not matter then: nothing is taken over from it and it is not repeated. If it can act outside the run, the
    user has to agree with ``replay_external`` first.
    """
    interrupted = _interrupted_archive(run, spec)
    tool_root = _attempt_file(run, interrupted, "tool-tape.jsonl").parent
    try:
        tape = ToolTape(tool_root)
    except (OSError, ValueError, ToolTapeError) as error:
        raise ResumeRefused(f"tool tape is damaged: {error}") from error
    if "mutations" in spec:
        _reconcile_mutations(run, replay_external=replay_external)
        tape = ToolTape(tool_root)
    cut_off = {item.call_id: item for item in _cut_off(tape)} if read_only else {}
    pending = [item for item in tape.pending() if item.call_id not in cut_off]
    # A validated pending subframe call (parallel_pending) has its own recovery protocol.
    if pending and not parallel_pending:
        calls = ", ".join(item.call_id for item in pending)
        raise ResumeRefused(f"operation {calls} may or may not have happened; reconcile and start a new run")
    resume_record = spec.get("resume")
    if resume_record is not None and not isinstance(resume_record, dict):
        raise ResumeRefused("resume metadata is damaged")
    prior = (resume_record or {}).get("archived_external_operations", [])
    if not isinstance(prior, list) or any(
            not isinstance(item, dict) or set(item) != {"call_id", "tool"}
            or not all(isinstance(value, str) and value for value in item.values()) for item in prior):
        raise ResumeRefused("archived external operation metadata is damaged")
    archived = []
    for folder in sorted((p for p in (run / "attempts").glob("[0-9]*") if p.name.isdigit()),
                         key=lambda p: int(p.name)):
        if folder == tool_root:
            continue  # This tape still belongs to the attempt named by the live spec.
        if not (folder / "tool-tape.jsonl").exists():
            continue
        try:
            old = ToolTape(folder)
        except (OSError, ValueError, ToolTapeError) as error:
            raise ResumeRefused(f"archived tool tape is damaged in {folder.name}: {error}") from error
        cut_off.update({item.call_id: item for item in _cut_off(old)} if read_only else {})
        if unknown := [item.call_id for item in old.pending() if item.call_id not in cut_off]:
            calls = ", ".join(unknown)
            raise ResumeRefused(f"operation {calls} may or may not have happened; reconcile and start a new run")
        archived.extend({"call_id": item.call_id, "tool": item.tool}
                        for item in old.records() if item.replay_class == "external")
    if prior != archived:
        raise ResumeRefused("archived external operation metadata differs from the saved tool tapes")
    external = [*archived, *({"call_id": item.call_id, "tool": item.tool}
                             for item in tape.records() if item.replay_class == "external")]
    if cut_off:
        external = [*(item for item in external if item["call_id"] not in cut_off),
                    *({"call_id": item.call_id, "tool": item.tool, "uncertain": True}
                      for item in cut_off.values() if _can_act_outside(item, spec))]
        if not replay_external and any("uncertain" in item for item in external):
            names = ", ".join(f"{item['tool']} ({item['call_id']})" for item in external if "uncertain" in item)
            raise ResumeRefused(f"the run was stopped during {names}, which can act outside the run, so it may or may "
                                f"not have happened. Look the call up in {tool_root / 'tool-tape.jsonl'} and check "
                                "that first. Then pass --replay-external to continue from the saved files of the run; "
                                "the call is not repeated")
    if external and not replay_external:
        names = ", ".join(f"{item['call_id']} ({item['tool']})" for item in external)
        raise ResumeRefused(f"external operation {names} requires --replay-external")
    return external


def _reconcile_mutations(run: Path, *, replay_external: bool = False) -> None:
    """Validate and settle mutation intents before the ordinary pending-intent guard."""
    from .engine.kernel_mutate_records import Journal, reconcile

    if _lock_holder(run / ENGINE_LOCK) is not None:
        raise ResumeRefused("mutation evidence cannot be reconciled while the engine is running")
    try:
        spec = json.loads((run / "spec.json").read_text())
        seed = spec["run_identity_seed"]
        if not isinstance(seed, str) or len(seed) != 32 or any(c not in "0123456789abcdef" for c in seed):
            raise ValueError("invalid run identity seed")
        configured_home = (spec.get("environment", {}).get("STATEFRAME_HOME") or
                           os.environ.get("STATEFRAME_HOME"))
        if configured_home:
            home = safe_expanduser(Path(configured_home))
        else:
            user_home = safe_home()
            if user_home is None:
                raise ValueError("cannot determine home directory; set HOME or STATEFRAME_HOME")
            home = user_home / ".stateframe"
        ledger_path = home / "rt" / "mutations" / seed / "launches.jsonl"
        try:
            fd = os.open(ledger_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except FileNotFoundError:
            ledger_rows = []
        else:
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_size > 8 << 20:
                    raise ValueError("mutation launch ledger is not a bounded regular file")
                with os.fdopen(fd, "rb", closefd=False) as source:
                    ledger_rows = [json.loads(line) for line in source.read((8 << 20) + 1).splitlines()]
            finally:
                os.close(fd)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ResumeRefused(f"mutation launch ledger is damaged: {error}") from error
    try:
        tape = ToolTape(run)
        journal = Journal(run)
        rows = []
        tape_path = run / "tool-tape.jsonl"
        if tape_path.exists():
            fd = os.open(tape_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_size > 8 << 20:
                    raise ValueError("mutation tool tape is not a bounded regular file")
                with os.fdopen(fd, "rb", closefd=False) as source:
                    rows = [json.loads(line) for line in source.read((8 << 20) + 1).splitlines()]
            finally:
                os.close(fd)
        result = reconcile(rows, journal, ledger_rows, replay_external=replay_external)
    except (OSError, ValueError, ToolTapeError) as error:
        raise ResumeRefused(f"mutation evidence is damaged: {error}") from error
    if result.refuse:
        raise ResumeRefused(str(result.refuse))
    # A killed Mac host can leave only PREPARED while the independent
    # owner is still stopping. Verify both leases before changing the tape.
    mac_runtime = sys.platform == "darwin" and ledger_path.parent.exists()
    if mac_runtime or any(action.kind == "cleanup" for action in result.actions):
        from .engine.kernel_mutate_sweep import sweep

        runtime_parent = ledger_path.parent.parent
        swept = sweep(runtime_parent, run_locks=lambda name: name != seed,
                      **({"guest_wait_s": 5.0} if mac_runtime else {}))
        if seed in swept.unresolved or (runtime_parent / seed).exists():
            raise ResumeRefused("MUTATION_CONTAINMENT: interrupted mutation cleanup is unverified")
        # The ledger is ephemeral ownership evidence. The verified sweep removes it;
        # durable journal and tape rows still decide the interrupted observation.
        result = reconcile(rows, journal, [], replay_external=replay_external)
        if result.refuse or any(action.kind == "cleanup" for action in result.actions):
            raise ResumeRefused(str(result.refuse or "MUTATION_CONTAINMENT: cleanup evidence persists"))
    for action in result.actions:
        if action.kind == "serve":
            continue
        if action.kind == "interrupt_watch":
            journal.append("WATCH_TICK_INTERRUPTED", invocation_id=action.call_id,
                           parent_turn_id=action.detail)
            watch_record = tape.lookup(action.call_id)
            if watch_record is not None and not watch_record.completed:
                tape.complete(call_id=action.call_id, exit_code=None,
                              observation="REFUSED MUTATION_INTERRUPTED watch tick interrupted on resume",
                              post_manifest_digest=watch_record.pre_manifest_digest,
                              env_identity=watch_record.env_identity)
            continue
        if action.kind == "interrupt_hook":
            journal.append("HOOK_TRIGGER_INTERRUPTED", invocation_id=action.call_id)
            hook_record = tape.lookup(action.call_id)
            if hook_record is not None and not hook_record.completed:
                tape.complete(call_id=action.call_id, exit_code=None, observation="",
                              post_manifest_digest=hook_record.pre_manifest_digest,
                              env_identity=hook_record.env_identity)
            continue
        if action.kind in ("recover_effect", "verify_effect"):
            from types import SimpleNamespace
            from .engine.kernel_mutate_edits import MutationEdits

            workspace = run / "workspace"
            if not workspace.is_dir() or workspace.is_symlink():
                raise ResumeRefused("MUTATION_EFFECT_INDETERMINATE: workspace is unavailable")
            editor = MutationEdits(SimpleNamespace(repo=workspace, journal=journal))
            try:
                editor.recover(action.call_id, allow_rollforward=action.kind == "recover_effect")
            except (OSError, ValueError) as error:
                raise ResumeRefused(f"MUTATION_EFFECT_INDETERMINATE: {error}") from error
            action = type(action)("complete", action.call_id, "recovered local effect",
                                  action.attempt, action.evidence["terminal"])
        if action.kind not in ("interrupt", "complete", "complete_metadata"):
            raise ResumeRefused(f"mutation reconciliation needs {action.kind} for {action.call_id}")
        record = tape.lookup(action.call_id)
        if record is None or record.completed:
            raise ResumeRefused("mutation reconciliation tape state differs")
        if action.kind == "interrupt":
            observation = "REFUSED MUTATION_INTERRUPTED pending mutation was interrupted on resume"
            journal.append("INTERRUPTED", call=action.call_id, observation=observation)
        elif action.kind == "complete_metadata":
            observation = f"mutation {action.detail} recovered from durable evidence"
        else:
            from .engine.kernel_mutate_wire import parse_stdout
            import base64
            terminal = action.evidence
            if not isinstance(terminal, dict) or not isinstance(terminal.get("frame_b64"), str):
                raise ResumeRefused("mutation terminal evidence is missing")
            frame = parse_stdout(base64.b64decode(terminal["frame_b64"], validate=True),
                                 call=action.call_id, output_schema=terminal.get("output_schema"))
            if frame.kind != "result":
                observation = "REFUSED MUTATION_EXECUTION recorded mutation failed"
            else:
                observation = ("[untrusted mutation observation recovered - sha256:recorded "
                               "in:sha256:recorded]\n" + json.dumps(frame.result, sort_keys=True))
        tape.complete(call_id=action.call_id, exit_code=None, observation=observation,
                      post_manifest_digest="mutation-runtime/1", env_identity="mutation-runtime/1")


def assess(run: Path, *, max_turns: int | None = None, model: str | None = None,
           replay_external: bool = False) -> dict[str, object]:
    """Everything a resume needs, or ResumeRefused with the reason."""
    run = run.resolve()
    spec_path = run / "spec.json"
    if not spec_path.is_file():
        if any(run.glob(".workspace-start-*")) or (run / "workspace").is_dir():
            raise ResumeRefused(f"the run stopped before its start copy finished, so there is nothing to resume: "
                                f"{run}; start it again with a new run directory")
        raise ResumeRefused(f"not a stateframe run directory (no spec.json): {run}")
    try:
        spec = json.loads(spec_path.read_text())
    except (OSError, ValueError) as error:
        raise ResumeRefused(f"spec.json is damaged: {error}") from None
    if not isinstance(spec, dict) or spec.get("schema") != "stateframe-run/1":
        raise ResumeRefused("spec.json is not a stateframe-run/1 run spec")
    for key in ("environment", "public_row", "parent_snapshot", "chat_url", "model", "max_turns", "repo"):
        if key not in spec:
            raise ResumeRefused(f"spec.json lacks {key!r}; this run was made by an older stateframe")
    interrupted = _interrupted_archive(run, spec)
    terminal = outcomes.terminal_receipt(run)
    if not terminal and interrupted is not None:
        terminal = outcomes.terminal_receipt(interrupted)
    status = terminal.get("result")
    summary_path = _attempt_file(run, interrupted, "summary.json")
    try:
        summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    except (OSError, ValueError):
        summary = {}
    terminal_refusal = _terminal_resume_refusal(status, summary if isinstance(summary, dict) else {},
                                                hooks_only=True)
    if terminal_refusal:
        raise ResumeRefused(terminal_refusal)
    try:
        pending = ToolTape(run).pending()
    except (OSError, ValueError, ToolTapeError) as error:
        raise ResumeRefused(f"tool tape is damaged: {error}") from error
    parallel_recovery = _inspect_parallel_pending(run, pending) if pending else None
    external = _tool_safety(run, spec, replay_external=True,
                            parallel_pending=parallel_recovery is not None)
    if "hooks" in spec:
        from .hook_host import verify_resume_hooks
        try:
            verify_resume_hooks(run, spec["hooks"], run_seed=str(spec.get("run_identity_seed", "")))
        except (ValueError, OSError) as error:
            raise ResumeRefused(str(error)) from error
    recorded = (spec.get("engine_source") or {}).get("shipped_hash")
    installed = profiles.engine_source_summary().get("shipped_hash")
    if not recorded or not installed or recorded != installed:
        raise ResumeRefused(
            f"this run was made by engine release {str(recorded)[:12] or 'unknown'}, the installed engine is "
            f"{str(installed)[:12] or 'unknown'}; resume replays the run on the same engine, so it needs the "
            "release that started it")
    holder = _lock_holder(run / ENGINE_LOCK)
    if holder is not None:
        raise ResumeRefused(f"an engine is still running on this run directory (pid {holder}); "
                            "stop it before resuming")
    if _lock_holder(run / RUN_LOCK) is not None:
        raise ResumeRefused("this run directory is in use by another stateframe process")
    parent = run / "parent"
    if not parent.is_dir():
        raise ResumeRefused("the run's start snapshot parent/ is missing; this run cannot be resumed")
    if Path(spec["parent_snapshot"]).resolve() != parent.resolve():
        original = Path(spec["parent_snapshot"]).parent
        raise ResumeRefused(f"this run directory was moved: it was created at {original}, and its records "
                            f"use that path. Move it back to {original} (or copy it there) and resume from there")

    worker_root = _attempt_file(run, interrupted, "worker").parent
    blocked_dispatch = _blocked_dispatch_marker(worker_root)
    if blocked_dispatch is not None and status not in (None, "SUBFRAME_BLOCKED"):
        raise ResumeRefused("subframe blocked dispatch conflicts with the terminal receipt")
    if blocked_dispatch is not None and status == "SUBFRAME_BLOCKED" and (
            terminal.get("reason_code") != blocked_dispatch["reason_code"]
            or terminal.get("detail") != blocked_dispatch["detail"]):
        raise ResumeRefused("subframe blocked terminal differs from its consumed dispatch")
    if status == "SUBFRAME_BLOCKED" or blocked_dispatch is not None:
        reason = terminal if status == "SUBFRAME_BLOCKED" else blocked_dispatch
        raise ResumeRefused("this subframe run already finished blocked: "
                            f"{reason.get('reason_code', 'UNKNOWN')} "
                            f"({reason.get('detail', '')}); start a new run for more work")
    terminal_refusal = _terminal_resume_refusal(status, summary if isinstance(summary, dict) else {},
                                                terminal=terminal)
    if terminal_refusal:
        raise ResumeRefused(terminal_refusal)
    previous_turns = int(spec["max_turns"])
    turns = previous_turns if max_turns is None else max_turns
    budget_stop = status in outcomes.BUDGET_STOPS or status == "STEP_BUDGET_EXHAUSTED"
    # Older receipts can record budget exhaustion without a step count.
    steps = terminal.get("steps", previous_turns if budget_stop else None)
    stopped_at_limit = (
        previous_turns > 0 and type(steps) is int and steps >= previous_turns
        and (budget_stop or (status in outcomes.INCOMPLETE and terminal.get("reason_code") is None))
    )
    before = (spec.get("continued_from") or {}).get("turns_used")
    # A continuation records the turns that were left, while --max-turns is for the whole task.
    counted = (f" after {before} in the earlier run, {before + previous_turns} in all"
               if type(before) is int and before > 0 else "")
    if stopped_at_limit and turns != 0 and turns <= previous_turns:
        raise ResumeRefused(f"the last attempt stopped at its limit ({status}, step limit "
                            f"{previous_turns or 'none'}{counted}); pass a larger --max-turns (0 = no limit) to "
                            "continue. If it changed files, it then continues from them in a new run (a run type that "
                            "cannot do that is refused); if not, it starts again from request 1")
    if turns != previous_turns and not stopped_at_limit:
        # The step limit is part of request 1: a different one cannot replay the recorded run. Only a run that
        # stopped AT its limit may raise it (then run_capsule continues its files, or it restarts live when it has none).
        def name(limit: int) -> str:
            return "no limit (0)" if limit == 0 else str(limit)
        raise ResumeRefused(f"this run was started with --max-turns {name(previous_turns)}; resume keeps the original "
                            f"budget (drop --max-turns, or pass --max-turns {previous_turns}). Only a run that stopped "
                            "at its step limit can continue with a larger one; to use a different limit, start a fresh run")
    if external and not replay_external:
        names = ", ".join(f"{item['call_id']} ({item['tool']})" for item in external)
        raise ResumeRefused(f"external operation {names} requires --replay-external")
    problem = _journal_lineage_ok(worker_root)
    if problem:
        raise ResumeRefused(f"the engine journal is damaged ({problem}); this run cannot be resumed")
    try:
        wire = _attempt_file(run, interrupted, "wire")
        older = _attempt_to_replay(run, spec, interrupted)
        source, archive = (run, interrupted) if older is None else (older, None)
        source_wire = _attempt_file(source, archive, "wire")
        sends = _attempt_file(source, archive, "sends.jsonl")
        own_tape = replay_tape.build(source_wire, sends, routes_required=bool(spec.get("routes")))
        tape, _, _, _ = carry_forward_records(
            spec, own_tape, None, source_wire,
            diverged=_attempt_file(source, archive, "resume-divergence.json").exists(),
            interrupted_archive_tape=_interrupted_archive_tape(run, spec) if interrupted is None else None)
        if spec.get("routes"):
            replay_tape.pending_request(wire, routes_required=True)
    except (OSError, replay_tape.TapeError) as error:
        raise ResumeRefused(f"the recorded model exchanges are damaged ({error}); "
                            "this run cannot be resumed") from None
    attempts = sorted(int(p.name) for p in (run / "attempts").glob("[0-9]*") if p.name.isdigit()) \
        if (run / "attempts").is_dir() else []
    attempt = int(interrupted.name) if interrupted is not None else (attempts[-1] if attempts else 0) + 1
    result = {"run": run, "spec": spec, "tape_count": len(tape), "previous_status": status,
              "previous_error": terminal.get("error"), "max_turns": turns,
              "external_operations": external,
              "model_swap": model_swap_for(spec, model),
              "attempt": attempt}
    configured_timeout = configured_run_timeout(spec)
    if configured_timeout is not None:
        result["configured_timing"] = _configured_attempt_time(wire, spec.get("resume") or {}, configured_timeout)
    if parallel_recovery is not None:
        result["parallel_recovery"] = parallel_recovery
    return result


def _record_checkpoint_refusal(root: Path, folder: Path, detail: str) -> None:
    """Keep preflight corruption visible after the run falls back to full replay."""
    record = {"ts": round(datetime.now(UTC).timestamp(), 3),
              "event": "checkpoint_restore_refused", "source": str(folder), "detail": detail}
    try:
        with (root / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
    except OSError as error:
        print(f"checkpoint refusal could not be recorded: {error}", file=sys.stderr)


def _register_checkpoint_signing_key(kernel_checkpoint) -> None:
    """Load the install key into the host-side engine module before signature verification."""
    if getattr(kernel_checkpoint, "_SIGNING_KEY", None):
        return
    from ._child import checkpoint_key

    key = checkpoint_key()
    if key is not None:
        kernel_checkpoint.register_signing_key(key)


def select_checkpoint(run: Path, tape: list[dict[str, object]], wire_dir: Path, *,
                      atomic_publication: bool = False) -> dict[str, object] | None:
    """The newest intact engine checkpoint whose next request was recorded (so it can be verified).

    A checkpoint (``checkpoints/<step>/``, written by the engine at every step boundary by default:
    STATEFRAME_CHECKPOINT_EVERY=1, counted in engine steps) holds the
    engine's whole state at a step boundary plus a copy of the run files. Resuming from it skips the
    replay of everything before it; the recorded exchanges after it are replayed strictly, and the
    first rebuilt request must match the recorded one byte for byte, or the resume falls back to
    replaying the whole run. A checkpoint with no recorded
    request after it cannot be verified that way and is skipped. Returns None when none qualifies.
    """
    root = run / "checkpoints"
    # Selection runs after the stopped attempt is archived, so an I/O failure listing the checkpoints
    # (permissions, a vanished mount) must mean "no usable checkpoint" (full replay), never a crash.
    try:
        if not root.is_dir():
            return None
        if atomic_publication:
            from .engine import kernel_checkpoint

            try:
                indexed = kernel_checkpoint.publication_candidates(root)
                if indexed:
                    kernel_checkpoint.recover_publication_latest(root)
            except kernel_checkpoint.CheckpointError:
                return None
        else:
            indexed = None
        folders = indexed if indexed is not None else [
            folder for folder in root.iterdir() if folder.is_dir() and not folder.name.startswith(".")
        ]
    except OSError:
        return None
    pending = replay_tape.pending_request(wire_dir)
    recorded = {int(item["send"]) for item in tape}
    from .engine import kernel_checkpoint

    kernel_checkpoint.configure_product_host()
    last_recorded = max(recorded, default=0)
    pending = replay_tape.pending_batch([
        item for item in replay_tape.pending_records(pending) if int(item["send"]) > last_recorded
    ])
    candidates = []
    for folder in folders:
        try:
            meta = json.loads((folder / "checkpoint.json").read_text())
        except (OSError, ValueError):
            continue
        if isinstance(meta, dict):
            # Newest = highest engine "seq" (only grows within a run; a wall clock can step back). Checkpoints
            # without seq sort as oldest, the same rule as the engine's own checkpoint list.
            seq = meta.get("seq") if type(meta.get("seq")) is int else -1
            candidates.append((seq, meta.get("created") or 0, folder.name, folder, meta))
    for *_, folder, meta in sorted(candidates, key=lambda row: row[:3], reverse=True):  # newest first
        try:
            if type(meta.get("sends")) is not int:
                continue
            if meta.get("schema") == kernel_checkpoint._OBJECT_CHECKPOINT_SCHEMA:
                from .runner import _workspace_engine_imports

                _register_checkpoint_signing_key(kernel_checkpoint)
                with _workspace_engine_imports():
                    kernel_checkpoint.validate(folder)
            elif meta.get("schema") != CHECKPOINT_SCHEMA:
                continue
            else:
                # Cheap integrity check first so a truncated or altered state reports its checksum
                # mismatch rather than a later authentication error.
                state = folder / "state.pkl"
                kernel_checkpoint.decode_state(state.read_bytes(), meta)
                # Report an unusable pooled file before authentication so damaged old-layout
                # checkpoints keep their actionable blob diagnostic. This inspection is read-only.
                blob_problem = _blob_integrity_problem(folder, meta)
                if blob_problem:
                    _record_checkpoint_refusal(root, folder, blob_problem)
                    continue
                _register_checkpoint_signing_key(kernel_checkpoint)
                # Signed state metadata and every referenced journal-cache chunk must verify
                # before this checkpoint is offered to the restore path.
                kernel_checkpoint.validate(folder)
        except kernel_checkpoint.CheckpointError as error:
            _record_checkpoint_refusal(root, folder, str(error))
            continue
        except (OSError, ValueError):
            continue
        sends = meta["sends"]
        tail = sorted(n for n in recorded if n > sends)
        in_flight = pending if pending is not None and int(pending["send"]) > sends else None
        if not tail and in_flight is None:
            continue  # nothing recorded after it: unverifiable
        return {"dir": str(folder), "step": meta.get("step"), "sends": sends, "tail": len(tail),
                "pending": in_flight}
    return None


def _blob_integrity_problem(folder: Path, meta: dict) -> str | None:
    """Return the engine's pooled-blob refusal detail before offering a checkpoint."""
    try:
        manifest = (folder / "blobs.json").read_bytes()
    except OSError:
        manifest = None
    if manifest is None and meta.get("blob_manifest_sha256") is None:
        return None  # a checkpoint without pooled blobs
    if manifest is None:
        return "checkpoint blob manifest is missing"
    if hashlib.sha256(manifest).hexdigest() != meta.get("blob_manifest_sha256"):
        return "checkpoint blob manifest checksum mismatch"
    try:
        listing = json.loads(manifest)
        if not isinstance(listing, dict):
            return "checkpoint blob manifest is invalid"
        for relative, files in listing.items():
            if not isinstance(relative, str) or not isinstance(files, list):
                return "checkpoint blob manifest is invalid"
            store = folder.parent / "blob-pool" / str(relative).replace("/", "__")
            for row in files:
                if (not isinstance(row, list) or len(row) != 2 or not isinstance(row[0], str)
                        or Path(row[0]).name != row[0] or type(row[1]) is not int or row[1] < 0):
                    return "checkpoint blob manifest is invalid"
                name, size = row
                pooled = store / name
                try:
                    info = os.lstat(pooled)
                except FileNotFoundError:
                    return f"missing pooled blob {relative}/{name}"
                if not stat.S_ISREG(info.st_mode) or info.st_size != size:
                    return f"pooled blob size or type mismatch {relative}/{name}"
    except (OSError, ValueError, TypeError, AttributeError):
        return "checkpoint blob manifest is invalid"
    return None


def _blobs_intact(folder: Path, meta: dict) -> bool:
    """Compatibility check for the engine's checkpoint blob-manifest rule."""
    return _blob_integrity_problem(folder, meta) is None


def _resumed_time(tape: list[dict[str, object]], pending: dict[str, object] | None,
                  wire_dir: Path) -> dict[str, float]:
    """The run's --timeout as the recorded requests showed it, so a resume keeps it.

    ``seconds_left`` is the private remaining-time value of the newest recorded request (the one
    in flight when the run stopped, else the last replayed one); ``time_allowance_seconds`` is
    the declared allowance from its sidecar. Older tapes fall back to their first visible
    countdown. Empty when the run had no time limit.
    """
    requests = [Path(str(item["request"])) for item in tape if item.get("request")]
    requests.extend(Path(str(item["request"])) for item in replay_tape.pending_records(pending) if item.get("request"))
    seconds = [value for value in (replay_tape.recorded_time_left(path)
                                   for path in requests if path.is_file()) if value is not None]
    allowances = [value for value in (replay_tape.recorded_time_allowance(path)
                                      for path in requests if path.is_file())
                  if value is not None]
    if not seconds:
        window = replay_tape.recorded_countdown_window(wire_dir)
        seconds = list(window) if window is not None else []
    if not seconds:
        return {}
    allowance = allowances[0] if allowances else seconds[0]
    return {"seconds_left": seconds[-1], "time_allowance_seconds": allowance}


def configured_run_timeout(spec: dict) -> float | None:
    """Read the recorded allowance even when no request countdown is available."""
    # A continuation starts with what its earlier run had left, not with the whole allowance again.
    left = (spec.get("continued_from") or {}).get("seconds_left")
    if type(left) in (int, float) and math.isfinite(left) and left > 0:
        return float(left)
    values = (spec.get("configuration") or {}).get("values", {})
    allowance = values.get("run_timeout_seconds") if isinstance(values, dict) else None
    if allowance is None:
        return None
    if type(allowance) not in (int, float) or not math.isfinite(allowance) or allowance <= 0:
        raise ResumeRefused("recorded run_timeout_seconds must be finite and positive")
    return float(allowance)


def _configured_attempt_time(wire_dir: Path, prior: dict, allowance: float) -> dict[str, float]:
    """Read the latest send timing, including failed sends, or the saved attempt allowance."""
    previous_allowance = prior.get("time_allowance_seconds")
    timing = {}
    if (type(previous_allowance) in (int, float) and math.isfinite(previous_allowance)
            and previous_allowance > 0):
        timing["time_allowance_seconds"] = previous_allowance
    for _, request in reversed(replay_tape.numbered_wire_files(wire_dir, ".request.json")):
        seconds = replay_tape.recorded_time_left(request)
        if seconds is not None:
            recorded_allowance = replay_tape.recorded_time_allowance(request)
            return {"seconds_left": seconds, "time_allowance_seconds": (
                recorded_allowance or timing.get("time_allowance_seconds", allowance))}
    # Before its first send, an attempt can have an allowance without a countdown.
    seconds = prior.get("seconds_left")
    if timing and type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0:
        timing["seconds_left"] = seconds
    return timing


def archive_attempt(state: dict[str, object], engine_dir: Path, *, use_checkpoint: bool = True,
                    tape_from: Path | None = None, replay_external: bool = False,
                    timeout_override_s: float | None = None) -> Path:
    """Move the stopped attempt's files to attempts/<n>/ and point the spec at its tape."""
    run: Path = state["run"]  # type: ignore[assignment]
    spec: dict = state["spec"]  # type: ignore[assignment]
    configured_timeout = configured_run_timeout(spec)
    if (run / "checkpoints" / ".workspace-activation.json").exists():
        from .engine import kernel_checkpoint
        from .runner import _workspace_engine_imports

        try:
            _register_checkpoint_signing_key(kernel_checkpoint)
            with _workspace_engine_imports():
                kernel_checkpoint._workspace_checkpoint_codec().recover_activation(run)
        except (OSError, ValueError, kernel_checkpoint.CheckpointError) as error:
            raise ResumeRefused("interrupted workspace checkpoint restore could not be recovered") from error
    restart_live = int(state["max_turns"]) != int(spec["max_turns"])
    atomic_publication = (
        spec.get("environment", {}).get("STATEFRAME_TURN_ATOMIC_PUBLICATION", "").strip().lower() == "on"
    )
    interrupted = _interrupted_archive(run, spec)
    worker = _attempt_file(run, interrupted, "worker")
    measurements = worker / "measurement-runs"
    pending_journals = {intent.parent / "events.jsonl"
                        for name in (".journal-publication", ".journal-observer-report")
                        for intent in measurements.glob(f"*/{name}")}
    if pending_journals:
        from .runner import _workspace_engine_imports

        with _workspace_engine_imports():
            from .engine.kernel_continuation_journal import JournalError, recover_publication_mirror

            try:
                for journal_path in sorted(pending_journals):
                    recover_publication_mirror(journal_path)
            except (JournalError, OSError) as error:
                raise ResumeRefused("journal publication could not be recovered") from error
    external = _tool_safety(run, spec, replay_external=replay_external) if restart_live else []
    refused_before = None if restart_live or tape_from is not None else _attempt_to_replay(run, spec, interrupted)
    if refused_before is not None:
        # The user or a kill stopped the last resume before it replayed the run instead.
        tape_from, use_checkpoint = refused_before, False
    if interrupted is None:
        interrupted_archive_tape = None if restart_live else _interrupted_archive_tape(run, spec)
        number = int(state["attempt"])
        folder = run / "attempts" / str(number)
        folder.mkdir(parents=True)
        shutil.copy2(run / "spec.json", folder / "spec.json")
    else:
        # Finish the original archive so the journal stays beside the wire on another interruption.
        folder = interrupted
        number = int(folder.name)
        # Preserve the first routed resume's conservative pending check once the wire was moved.
        interrupted_archive_tape = [] if (folder / "wire").is_dir() else None
    with contextlib.suppress(OSError):  # the rest of a cut-off removal; checkpoints would store it again
        remove_tree(run / ENV_REMOVAL_NAME)
    for name in ATTEMPT_FILES:
        source_path = run / name
        if source_path.exists():
            os.replace(source_path, folder / name)
    # Rebuilt from the moved files, so the tape's paths name the archived bytes the child will read.
    # A fallback after a refused checkpoint restore replays the INTERRUPTED attempt (``tape_from``),
    # not the refused one, which holds only the restored prefix.
    source = tape_from or folder
    # The step limit is in request 1. A raised limit changes that request, so
    # the prior model and tool tape cannot be replayed on this fresh attempt.
    # Ordinary replay keeps tool-tape.jsonl at the run root for call-id lookup;
    # a live restart must archive it so fresh calls can reuse their original ids.
    if restart_live and (run / "tool-tape.jsonl").exists():
        os.replace(run / "tool-tape.jsonl", folder / "tool-tape.jsonl")
    own_tape = ([] if restart_live else replay_tape.build(
        source / "wire", source / "sends.jsonl", routes_required=bool(spec.get("routes"))))
    if spec.get("routes"):
        own_pending = (replay_tape.pending_request(source / "wire", routes_required=True)
                       if not restart_live else None)
        tape, pending, prior_route_changes, skipped_reason = carry_forward_records(
            spec, own_tape, own_pending, source / "wire",
            diverged=(source / "resume-divergence.json").exists(),
            restart_live=restart_live,
            interrupted_archive_tape=interrupted_archive_tape)
    else:
        wire = source / "wire"
        pending = replay_tape.pending_request(wire) if not restart_live else None
        # A moved model name may preserve request semantics, but a later resume cannot
        # prove the archived exchange's raw bytes without the route-specific record.
        prior = spec.get("resume") or {}
        moved_model = isinstance(prior.get("model_swap"), dict)
        diverged = (source / "resume-divergence.json").exists()
        tape = ([] if restart_live else own_tape if moved_model else carry_forward(spec, own_tape, diverged, pending))
        if len(tape) > len(own_tape):
            pending = replay_tape.pending_batch(replay_tape.pending_records(pending)[len(tape) - len(own_tape):])
        carried_pending = prior.get("pending")
        if (not restart_live and not moved_model and not diverged and not tape and pending is None
                and isinstance(carried_pending, dict) and isinstance(carried_pending.get("request"), str)
                and not replay_tape.numbered_wire_files(wire, ".request.json")):
            # The last attempt stopped before recording any request, so it could not check this one.
            pending = carried_pending
        prior_route_changes, skipped_reason = [], None
    # Checkpoint restore is not supported for routed runs: checkpoint selection reads the in-flight
    # request from the archived wire, not from the carried, route-verified check. Routed runs replay.
    if use_checkpoint and not restart_live and not spec.get("routes"):
        checkpoint = (select_checkpoint(run, tape, source / "wire", atomic_publication=True)
                      if atomic_publication else select_checkpoint(run, tape, source / "wire"))
    else:
        checkpoint = None
    spec["max_turns"] = int(state["max_turns"])
    spec["environment"]["REACT_STEPS"] = str(spec["max_turns"])
    spec["engine_dir"] = str(engine_dir)  # same release (checked in assess), current install path
    swap = state.get("model_swap")
    if isinstance(swap, dict):
        # The engine now asks for the name the endpoint serves; replay compares with the recorded name.
        spec["model"] = swap["served"]
        spec["environment"]["DS_MODEL"] = swap["served"]
    timing = {}
    if configured_timeout is not None:
        if timeout_override_s is not None:
            # Publish the replacement with the attempt, before any child can record a countdown.
            timing = {"time_allowance_seconds": timeout_override_s}
        else:
            # A checkpoint fallback can replay an older tape, while timing comes from this attempt.
            timing = _configured_attempt_time(folder / "wire", spec.get("resume") or {}, configured_timeout)
    spec["resume"] = {"schema": replay_tape.SCHEMA, "attempt": number + 1,
                      "previous_attempt": str(source),
                      "previous_status": state.get("previous_status"),
                      "resumed": datetime.now(UTC).isoformat(timespec="seconds"),
                      "tape": tape,
                      **({"wall_time_override": True} if timeout_override_s is not None else {}),
                      **({"pending": pending} if pending is not None else {}),
                      **({"pending_check": {"status": "skipped", "reason": skipped_reason}}
                         if skipped_reason is not None else {}),
                      **({"route_changes": prior_route_changes} if prior_route_changes else {}),
                      **({"restart_live": True} if restart_live else {}),
                      "archived_external_operations": (external if restart_live else
                          (spec.get("resume") or {}).get("archived_external_operations", [])),
                      **({"model_swap": swap} if isinstance(swap, dict) else {})}
    spec["resume"].update(timing or _resumed_time(tape, pending, source / "wire"))
    if refused_before is not None:
        spec["resume"]["checkpoint_refused"] = "the attempt before this one refused its checkpoint"
    if checkpoint is not None:
        spec["resume"]["checkpoint"] = checkpoint
    elif (run / "checkpoints").is_dir():
        # A replayed attempt rebuilds its own lineage. Preserve checkpoint metadata and events for
        # diagnosis, but release state, run snapshots and pools so repeated resumes stay bounded.
        os.replace(run / "checkpoints", folder / "checkpoints")
    _compact_archived_checkpoints(run / "attempts")
    _write_json_atomic(run / "spec.json", spec)
    return folder


def _compact_archived_checkpoints(root: Path) -> None:
    if root.name == "attempts" and root.is_symlink():
        return
    try:
        for attempt in root.iterdir() if root.name == "attempts" else (root,):
            try:
                if root.name == "attempts":
                    if attempt.is_symlink() or not attempt.is_dir(): continue
                    attempt = attempt / "checkpoints"
                    if attempt.is_symlink() or not attempt.is_dir(): continue
                for child in attempt.iterdir():
                    try:
                        if child.is_symlink() or not child.is_dir():
                            continue
                        if child.name.startswith(".") and child.name.endswith(".tmp"):
                            shutil.rmtree(child)
                        elif (child / "checkpoint.json").is_file():
                            for name in ("state.pkl", "run"):
                                payload = child / name
                                if payload.is_dir() and not payload.is_symlink():
                                    shutil.rmtree(payload)
                                elif payload.exists() or payload.is_symlink():
                                    payload.unlink()
                        elif child.name in {"blob-pool", "journal-cache"}:
                            shutil.rmtree(child)
                    except OSError as error: _report_checkpoint_compaction_error(error)
                (attempt / "LATEST").unlink(missing_ok=True)
            except OSError as error: _report_checkpoint_compaction_error(error)
    except OSError as error: _report_checkpoint_compaction_error(error)


def _report_checkpoint_compaction_error(error: OSError) -> None:
    print("checkpoint cleanup", type(error).__name__, errno.errorcode.get(error.errno, "?"), file=sys.stderr)


def fresh_workcopy(run: Path, repo: Path, *, preserve_symlinks: bool = False) -> workcopy.WorkCopy:
    """A new working copy of the start state, with the start-state hashes as its baseline."""
    run = Path(run).resolve()
    parent = run / "parent"
    work = workcopy.WorkCopy(original=repo.resolve(), copy=run / "workspace", snapshot=parent)
    workcopy.copy_tree_checked(parent, work.copy, work=work,
                               preserve_symlinks=preserve_symlinks)
    _restore_committed_mutation_effects(run, work)
    return work


def _restore_committed_mutation_effects(run: Path, work: workcopy.WorkCopy) -> None:
    """Restore journaled mutation edits into the fresh workspace used for replay."""
    spec_path = run / "spec.json"
    if not spec_path.is_file():
        return
    try:
        spec = json.loads(spec_path.read_text())
    except (OSError, ValueError) as error:
        raise ResumeRefused(f"spec.json is damaged while restoring mutation effects: {error}") from error
    if not isinstance(spec, dict) or "mutations" not in spec:
        return

    from .engine.kernel_mutate_records import Journal

    journal = Journal(run)
    restored: dict[str, bytes | None] = {}
    for row in journal.events():
        if row.get("kind") != "EFFECT_COMMITTED":
            continue
        files = row.get("files")
        if not isinstance(files, list):
            raise ResumeRefused("MUTATION_EFFECT_INDETERMINATE: committed file evidence is invalid")
        for item in files:
            if not isinstance(item, dict):
                raise ResumeRefused("MUTATION_EFFECT_INDETERMINATE: committed file evidence is invalid")
            path = item.get("path")
            try:
                workcopy._relative_parts(path)
            except (TypeError, workcopy.WorkCopyError) as error:
                raise ResumeRefused("MUTATION_EFFECT_INDETERMINATE: committed path is invalid") from error
            digest = item.get("post_sha256")
            blob = item.get("post_blob")
            if digest is None:
                if blob is not None:
                    raise ResumeRefused("MUTATION_EFFECT_INDETERMINATE: deleted file evidence is invalid")
                restored[path] = None
            else:
                if not isinstance(digest, str) or blob != digest:
                    raise ResumeRefused("MUTATION_EFFECT_INDETERMINATE: committed blob reference is invalid")
                data = journal.get_blob(blob)
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ResumeRefused("MUTATION_EFFECT_INDETERMINATE: committed file digest differs")
                restored[path] = data
    if restored:
        workcopy.apply_files(work, restored, declared=set(restored))
