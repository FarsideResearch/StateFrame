"""Interactive session (preview): type tasks, watch each run live, keep building on the result.

Every task is an ordinary ``stateframe run`` on the session's working copy: frame-only, no chat
history. A follow-up carries ONE typed record of the session's CURRENT state (which files differ
from the session start, with hashes; the last outcome; which test files the model wrote), never
earlier task texts, transcripts or diffs. The user's repository is only written by ``/apply``,
which is checked against the session-start baseline and refuses to clobber concurrent edits.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from . import outcomes, workcopy
from .config.resolver import ConfigError
from .endpoint import EndpointError
from .runner import HookContainmentRunError, HookRefusedRunError, RunError, RunOptions, run, succeeded
from .state_dirs import private_directory
from .storage_gc import _write_json_atomic
from .task_row import TaskRowError

from .engine.kernel_safe_paths import safe_home

if TYPE_CHECKING:
    from .engine.kernel_hooks import HookSet

HELP = """commands:
  <text>      run a task on the session copy (follow-ups build on earlier results)
  /diff       session changes vs your repo
  /tests      last recorded test output (not re-run), with that attempt's outcome
  /undo       drop the last task's changes        /apply     copy session changes into your repo
  /history    tasks so far                        /quit      leave (your repo is untouched unless /apply)
Ctrl-C stops a running task; Ctrl-D or /quit leaves."""

FACTS_SCHEMA = "stateframe-session-facts/1"
EXPECTED_ERRORS = (RunError, EndpointError, TaskRowError, workcopy.WorkCopyError, OSError)


@dataclass
class TaskRecord:
    task: str
    result: str
    tests_passed: bool
    files: list[str]
    diff: str
    run_dir: str
    kept: bool
    attempt: int = 0
    runtime_outcome: str = "engine_error"
    check_outcome: str = "not_run"
    artifact: str = "none"
    error: str | None = None
    test_execution_evidence: bool | None = None

    def session_test_status(self) -> str:
        """Only a bound passing test receipt earns PASS on a follow-up."""
        if self.test_execution_evidence is True and self.check_outcome == "pass":
            return "PASS"
        if self.test_execution_evidence is False:
            return "UNVERIFIED"
        return "UNKNOWN"

    def outcome_label(self) -> str:
        return (f"runtime={self.runtime_outcome} checks={self.check_outcome} "
                f"artifact={self.artifact}")


@dataclass
class Session:
    repo: Path
    home: Path
    base: RunOptions | None
    history: list[TaskRecord] = field(default_factory=list)
    snapshots: list[Path] = field(default_factory=list)
    baseline: dict[str, str] = field(default_factory=dict)  # original's sha256 per file at session start
    attempts: int = 0
    task_options: Callable[[], AbstractContextManager[RunOptions]] | None = field(default=None, repr=False)
    _project_hooks: HookSet | None = field(default=None, init=False, repr=False)
    _project_hooks_digest: str | None = field(default=None, init=False, repr=False)
    _project_hooks_resolved: bool = field(default=False, init=False, repr=False)
    _stopped: bool = field(default=False, init=False, repr=False)
    _active_copy: Path | None = field(default=None, init=False, repr=False)
    _baseline_snapshot: Path | None = field(default=None, init=False, repr=False)
    _apply_attempt: dict[str, object] = field(default_factory=dict, init=False, repr=False)

    @property
    def copy(self) -> Path:
        return self._active_copy or self.home / "repo"

    @property
    def start_snapshot(self) -> Path:
        return self._baseline_snapshot or self.home / "start"

    def start(self, printer=print) -> None:
        self._resolve_project_hooks(printer)
        home = safe_home()
        state_root = (home / ".stateframe" if home is not None else
                      Path(tempfile.gettempdir()) / f"stateframe-{getattr(os, 'getuid', lambda: 'unknown')()}"
                      / ".stateframe")
        if self.home.parent == state_root / "sessions":
            private_directory(state_root, "sessions", self.home.name)
        else:
            self.home.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            private_directory(self.home)
        work = workcopy.create(self.repo, self.copy)
        self.baseline = dict(work.baseline)
        try:
            workcopy.copy_tree_checked(self.copy, self.start_snapshot)
        except BaseException:
            shutil.rmtree(self.copy, ignore_errors=True)  # a session without its start state cannot start
            raise

    def facts(self) -> dict[str, object] | None:
        """Typed CURRENT state of the session copy (no earlier task texts, no diffs)."""
        kept = [r for r in self.history if r.kept]
        if not kept:
            return None
        start, now = _files(self.start_snapshot), _files(self.copy)
        changed = []
        for rel in _changed(self.start_snapshot, self.copy):
            status = "added" if rel not in start else "deleted" if rel not in now else "modified"
            entry = {"path": rel, "status": status}
            if rel in now:
                entry["sha256"] = now[rel]
            changed.append(entry)
        model_tests = sorted(rel for r in kept for rel in r.files
                             if rel.startswith("tests/") or Path(rel).name.startswith("test_"))
        last = kept[-1]
        return {
            "schema": FACTS_SCHEMA,
            "workspace": "already contains every change listed here (host-verified)",
            "files_changed_since_session_start": changed,
            "last_outcome": {"engine_result": last.result,
                             "tests_after": last.session_test_status()},
            # Written by the model earlier in this session: not the user's tests.
            "tests_written_this_session": sorted(set(model_tests)),
        }

    def _session_context(self) -> str:
        facts = self.facts()
        if facts is None:
            return ""
        return f"\n\nSESSION FACTS:\n{json.dumps(facts, indent=1, sort_keys=True)}"

    def task_text(self, text: str) -> str:
        return text + self._session_context()

    def run_task(self, text: str, printer=print) -> TaskRecord:
        if self._stopped:
            raise RunError("this chat session stopped after HOOK_CONTAINMENT; start a new session")
        if self.base is None:
            raise RunError("chat run options are required to run a task")
        # Reserve identity before facts/setup can fail. Undo never rewinds this counter.
        self.attempts += 1
        n = self.attempts
        run_dir = self.home / f"task-{n:02d}"
        record = TaskRecord(task=text, result="NOT_RUN", tests_passed=False, files=[], diff="",
                            run_dir=str(run_dir), kept=False, attempt=n)
        self.history.append(record)
        summary = {}
        try:
            scope = self.task_options() if self.task_options else nullcontext(self.base)
            with scope as base:
                self._resolve_project_hooks(printer)
                same_hook_policy = (base.no_project_hooks == self.base.no_project_hooks
                                    and base.tool_settings.shell_network == self.base.tool_settings.shell_network)
                options = replace(base, repo=self.copy, task=text,
                                  run_dir=run_dir, in_place=False, on_incomplete="review",
                                  shell_confirm=confirm_shell,
                                  hooks_repo=self.repo.resolve(), project_hooks=self._project_hooks,
                                  project_hooks_digest=self._project_hooks_digest,
                                  project_hooks_resolved=same_hook_policy)
                options._session_context = self._session_context()
                # Chat owns its working copy. A task must not regain either write
                # permission when the SDK resolves the user's configuration.
                options._supplied_fields = base._supplied_fields.union(("in_place", "on_incomplete"))
                options._configuration_checked = base._configuration_checked
                options._configuration = base._configuration
                summary = run(options, printer=printer)
            projection = outcomes.project(summary, cancelled=summary.get("runtime_outcome") == "cancelled",
                                          timed_out=summary.get("child_exit_code") == 124)
            record.runtime_outcome = str(projection["runtime_outcome"])
            record.check_outcome = str(projection["check_outcome"])
            record.artifact = str(projection["artifact"])
            record.result = str(summary.get("engine_result"))
            record.tests_passed = record.check_outcome == "pass"
            # The host finalized this with the declared command and its output.
            # Chat's projection above lacks both and cannot reconstruct it.
            evidence = summary.get("test_execution_evidence")
            if evidence is False:
                record.test_execution_evidence = False
            elif (evidence is True and summary.get("check_source") == "tests"
                  and summary.get("check_outcome") == "pass" and record.check_outcome == "pass"):
                record.test_execution_evidence = True
            record.files = list(summary.get("files_changed") or [])
            terminal = summary.get("engine_terminal")
            if isinstance(terminal, dict) and terminal.get("error_type") == "ProviderHTTPError":
                record.error = str(summary.get("engine_error_reason")
                                    or terminal.get("error_message")
                                    or "provider rejected the request")
            if not summary.get("final_diff_error"):
                record.diff = (run_dir / "final.diff").read_text()
            if record.runtime_outcome == "hook_containment":
                self._stopped = True
            if (record.files and succeeded(summary)
                    and record.runtime_outcome not in {"hook_blocked", "hook_containment",
                                                       "continuation_blocked"}
                    and record.result not in {"HOOK_BLOCKED", "HOOK_CONTAINMENT",
                                              "CONTINUATION_BLOCKED"}):
                self._promote(record)
        except HookContainmentRunError as error:
            record.runtime_outcome = "hook_containment"
            record.result = "HOOK_CONTAINMENT"
            record.error = f"task error: {_one_line(error)}"
            self._stopped = True
        except HookRefusedRunError as error:
            record.runtime_outcome = "hook_refused"
            record.result = error.result
            record.error = f"task error: {_one_line(error)}"
        except (KeyboardInterrupt, ConfigError, *EXPECTED_ERRORS) as error:
            cancelled = isinstance(error, KeyboardInterrupt)
            # Preserve check/artifact evidence, but the attempt did not finish successfully.
            failed = outcomes.project({**summary, "child_exit_code": 130 if cancelled else 1},
                                      cancelled=cancelled)
            record.runtime_outcome = str(failed["runtime_outcome"])
            record.check_outcome = str(failed["check_outcome"])
            record.artifact = str(failed["artifact"])
            record.tests_passed = record.check_outcome == "pass"
            record.error = "task cancelled" if cancelled else f"task error: {_one_line(error)}"
        return record

    def _resolve_project_hooks(self, printer=print) -> None:
        if self._project_hooks_resolved:
            return
        if self.base is None:
            self._project_hooks_resolved = True
            return
        from .hook_host import resolve_project_hooks
        selection = resolve_project_hooks(
            self.repo,
            shell_network=self.base.tool_settings.shell_network,
            no_project_hooks=self.base.no_project_hooks,
        )
        self._project_hooks = selection.hooks
        self._project_hooks_digest = selection.digest
        self._project_hooks_resolved = True
        if selection.message:
            printer(selection.message)

    def _promote(self, record: TaskRecord) -> None:
        """Stage the entire next state before changing the active copy; retain both as artifacts."""
        staged = self.home / f"session-{record.attempt:02d}"
        workcopy.copy_tree_checked(self.copy, staged)
        baseline = _files(self.copy)
        workspace = Path(record.run_dir) / "workspace"
        changes = {}
        for rel in record.files:
            path = Path(rel)
            if path.is_absolute() or ".." in path.parts or not path.parts:
                raise workcopy.WorkCopyError(f"invalid candidate path: {rel!r}")
            source = workspace / rel
            if source.is_symlink() or any((workspace / p).is_symlink() for p in path.parents):
                raise workcopy.WorkCopyError(f"symlink in candidate path: {rel!r}")
            changes[rel] = source.read_bytes() if source.is_file() else None
        workcopy.guarded_apply(staged, changes, baseline, what="session promotion")
        self.snapshots.append(self.copy)
        self._active_copy = staged
        record.kept = True

    def undo(self) -> str:
        for i in range(len(self.history) - 1, -1, -1):
            if self.history[i].kept:
                snap = self.snapshots.pop()
                self._active_copy = snap
                self.history[i].kept = False
                record = self.history[i]
                return f"undid task {record.attempt or i + 1}: {record.task!r}"
        return "nothing to undo"

    def session_diff(self) -> str:
        """Session changes vs the session-start snapshot (never re-reads the live repository)."""
        return _tree_diff(self.start_snapshot, self.copy)

    def apply(self, printer=print) -> list[str]:
        """Write session changes into the repository, refusing any file that changed there since
        the session started (the same guarded path as --in-place)."""
        if (self.base is not None and self.base.hooks_files) or self._project_hooks is not None:
            session_work = workcopy.WorkCopy(self.repo, self.copy, self.baseline)
            changes = {rel: (None if kind == "deleted" else (self.copy / rel).read_bytes())
                       for rel, kind in workcopy.changed_files(session_work).items()}
        else:
            changes = {rel: ((self.copy / rel).read_bytes() if (self.copy / rel).is_file() else None)
                       for rel in _changed(self.start_snapshot, self.copy)}
        attempt_path = self.home / "apply-attempt.json"
        allowed = set(changes) | set(self.baseline)
        try:
            descriptor = os.open(attempt_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(descriptor, "r", encoding="utf-8") as source:
                state = json.load(source)
            checksum_ok = isinstance(state, dict) and state.get("checksum") == _attempt_checksum(state.get("paths"))
        except FileNotFoundError:
            state = {
                "schema": _APPLY_ATTEMPT_SCHEMA,
                "paths": self._apply_attempt,
                "checksum": _attempt_checksum(self._apply_attempt),
            }
            checksum_ok = True
        except (OSError, UnicodeError, ValueError, TypeError, RecursionError):
            state = None
            checksum_ok = False
        previous = state.get("paths") if isinstance(state, dict) and set(state) == {"schema", "paths", "checksum"} \
            and state.get("schema") == _APPLY_ATTEMPT_SCHEMA and checksum_ok else None
        if isinstance(previous, dict):
            previous = {rel: value if isinstance(value, list) else [value] for rel, value in previous.items()}
        if not isinstance(previous, dict) or any(
            not isinstance(rel, str) or rel not in allowed or not isinstance(values, list) or not values
            or any(value is not None and (
                not isinstance(value, dict) or set(value) not in ({"sha256"}, {"sha256", "mode"})
                or not isinstance(value.get("sha256"), str) or len(value["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in value["sha256"])
                or "mode" in value and (type(value["mode"]) is not int or not 0 <= value["mode"] <= 0o7777))
                for value in values)
            for rel, values in previous.items()):
            printer("notice: ignored invalid apply-attempt.json")
            previous = {}
        planned = dict(changes)
        for rel in previous.keys() - changes.keys():
            planned[rel] = (self.start_snapshot / rel).read_bytes() if (self.start_snapshot / rel).is_file() else None
        if not planned:
            return []
        attempt = {rel: list(values) for rel, values in previous.items()}
        for rel, data in changes.items():
            value = None
            if data is not None:
                value = {"sha256": hashlib.sha256(data).hexdigest()}
                prior_mode = next((item["mode"] for item in attempt.get(rel, ())
                                   if isinstance(item, dict) and "mode" in item), None)
                if prior_mode is None and not attempt.get(rel):
                    try:
                        with workcopy._parent_fd(self.repo, rel) as parent:
                            current, mode = workcopy._read_at(parent, Path(rel).name)
                        if current is not None:
                            value["mode"] = mode
                    except (OSError, workcopy.WorkCopyError):
                        pass
                elif prior_mode is not None:
                    value["mode"] = prior_mode
            values = attempt.setdefault(rel, [])
            if value not in values: values.append(value)
        _write_json_atomic(attempt_path, {"schema": _APPLY_ATTEMPT_SCHEMA, "paths": attempt,
                                          "checksum": _attempt_checksum(attempt)}, mode=0o600)
        self._apply_attempt = attempt
        # Prepare the next baseline before writing the original. Failed staging leaves both intact.
        staged = Path(tempfile.mkdtemp(prefix="applied-", dir=self.home)) / "repo"
        workcopy.copy_tree_checked(self.copy, staged)
        applied = workcopy.guarded_apply(self.repo, planned, self.baseline, what="/apply", alternatives=previous)
        # The applied state is the new baseline: later /apply only writes later changes.
        self._baseline_snapshot = staged
        for rel, data in planned.items():
            if data is None:
                self.baseline.pop(rel, None)
            else:
                self.baseline[rel] = hashlib.sha256(data).hexdigest()
        try:
            attempt_path.unlink()
        except OSError:
            paths: dict[str, object] = {}
            _write_json_atomic(attempt_path, {"schema": _APPLY_ATTEMPT_SCHEMA, "paths": paths,
                                              "checksum": _attempt_checksum(paths)}, mode=0o600)
        self._apply_attempt = {}
        return applied


_APPLY_ATTEMPT_SCHEMA = "stateframe-chat-apply-attempt/2"


def _attempt_checksum(paths: object) -> str:
    encoded = json.dumps(paths, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _files(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): workcopy._hash_file(p)
            for p in root.rglob("*") if p.is_file() and not p.is_symlink()}


def _one_line(error: BaseException) -> str:
    return " ".join(str(error).splitlines()) or type(error).__name__


def _changed(a: Path, b: Path) -> list[str]:
    fa, fb = _files(a), _files(b)
    return sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))


def _tree_diff(a: Path, b: Path) -> str:
    import difflib
    out = []
    fa, fb = _files(a), _files(b)
    for rel in sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)):
        old_path, new_path = a / rel, b / rel
        old_data = old_path.read_bytes() if rel in fa else b""
        new_data = new_path.read_bytes() if rel in fb else b""
        old = old_data.decode("utf-8", "replace").splitlines(keepends=True)
        new = new_data.decode("utf-8", "replace").splitlines(keepends=True)
        out.extend(difflib.unified_diff(old, new, f"a/{rel}", f"b/{rel}"))
    return "".join(out) or "(no session changes)"


def default_home(repo: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    home = safe_home()
    state_root = (home if home is not None else
                  Path(tempfile.gettempdir()) / f"stateframe-{getattr(os, 'getuid', lambda: 'unknown')()}")
    return state_root / ".stateframe" / "sessions" / f"{repo.resolve().name}-{stamp}"


def _print_problems_line(summary_path: Path, printer) -> None:
    """One line when the run logged ERROR/WARN causes; silent when clean. Logging only."""
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    problems = summary.get("problems") if isinstance(summary, dict) else None
    if not isinstance(problems, dict):
        return
    if problems.get("unknown"):
        printer(f"[stateframe] problems: unknown ({problems['unknown']})")
        return
    errors, warnings = problems.get("errors", 0), problems.get("warnings", 0)
    if isinstance(errors, int) and isinstance(warnings, int) and (errors or warnings):
        printer(f"[stateframe] problems: {errors} ERROR, {warnings} WARN (see summary.json \"problems\")")
    if problems.get("self_errors"):
        printer(f"[stateframe] problem diagnostics incomplete: {problems['self_errors']} self-errors")


def repl(session: Session, read=input, printer=print, print_summary=None) -> int:
    session.start(printer=printer)
    printer(f"stateframe chat (preview) on {session.repo}  [session copy: {session.copy}]")
    printer(HELP)
    while True:
        try:
            line = read("\nstateframe> ").strip()
        except EOFError:
            printer("")
            break
        except KeyboardInterrupt:
            printer("\n(Ctrl-D or /quit to leave)")
            continue
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/help":
            printer(HELP)
        elif line == "/diff":
            printer(session.session_diff())
        elif line == "/undo":
            printer(session.undo())
        elif line == "/history":
            for i, r in enumerate(session.history, 1):
                printer(f"{r.attempt or i}. [{r.outcome_label()}"
                        f"{'' if r.kept else ', not kept'}] {r.task}")
            if not session.history:
                printer("(no tasks yet)")
        elif line == "/apply":
            try:
                changed = session.apply(printer=printer)
            except (KeyboardInterrupt, *EXPECTED_ERRORS) as error:
                printer(f"not applied: {_one_line(error)}")
                continue
            printer("applied to your repo: " + (", ".join(changed) if changed else "nothing"))
        elif line == "/tests":
            if not session.history:
                printer("(run a task first)")
            else:
                record = session.history[-1]
                printer(f"last recorded test output (not re-run); attempt {record.attempt}: "
                        f"{record.outcome_label()}")
                try:
                    printer(Path(record.run_dir, "tests-after.txt").read_text()[-2000:])
                except FileNotFoundError:
                    printer("(no recorded test output for this attempt)")
                except OSError as error:
                    printer(f"cannot read recorded test output: {_one_line(error)}")
        elif line.startswith("/"):
            printer(f"unknown command {line}; /help")
        else:
            record = session.run_task(line, printer=printer)
            if print_summary is not None and record.error is None:
                try:
                    print_summary(Path(record.run_dir) / "summary.json")
                except OSError as error:
                    printer(f"cannot read run summary: {_one_line(error)}")
                _print_problems_line(Path(record.run_dir) / "summary.json", printer)
            printer(f"=> attempt {record.attempt}: {record.error or record.result}; "
                    f"{record.outcome_label()}; "
                    f"{'kept on the session copy' if record.kept else 'session copy unchanged; attempt path ' + record.run_dir}"
                    f" (/diff, /undo, /apply)")
            if record.runtime_outcome == "hook_containment":
                printer("chat stopped after HOOK_CONTAINMENT; start a new session to continue")
                break
    printer(f"session dir {session.home} holds inspectable artifacts and is NOT resumable; "
            "your repo changes only through /apply")
    return 2 if session._stopped else 0


__all__ = ["Session", "repl", "default_home", "HELP"]


def confirm_shell(command: str) -> bool:
    """Confirm a shell request only while this chat owns an interactive terminal."""
    import sys
    if not sys.stdin.isatty():
        return False
    import select
    print(f"Run shell command {command!r}? [y/N] ", end="", flush=True)
    if not select.select([sys.stdin], [], [], 115)[0]:
        return False
    try:
        return input().strip().lower() in {"y", "yes"}
    except EOFError:
        return False
