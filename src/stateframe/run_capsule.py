"""Continue a stopped run on a different engine release, or with a larger step limit.

Replay and checkpoints both need the engine build that wrote them. A run capsule does not: it holds
the changed files of the last settled step and a few plain facts, read from records that every
release writes (``worker/candidates``, the journal, ``wire/``, ``tool-tape.jsonl``). It is built when
the user resumes, so it costs a running agent nothing and also covers runs made before it existed.

The continuation is a NEW run in a sibling directory, on the installed engine, from the same starting
files. The stopped run is only read. A failed continuation therefore loses nothing and can be retried.
"""
from __future__ import annotations

import hashlib
import json
import lzma
import os
import re
import stat
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from . import (
    best_checkpoint,
    generated_checks,
    outcomes,
    profiles,
    replay_tape,
    saved_work,
    workcopy,
)
from . import resume as resume_module
from .engine import kernel_run_capsule as codec

ResumeRefused = resume_module.ResumeRefused
MAX_ACTIONS = 12
MAX_NOTE_CHARS = 1_500
MAX_FAILED_CHECKS = 5


@dataclass(frozen=True)
class Capsule:
    source: Path
    spec: dict
    files: dict[str, bytes | None]
    turns_used: int
    max_turns: int
    session_context: str
    unfinished: bool = False
    unreadable: int = 0
    kept_deletions: tuple[str, ...] = ()
    live_tree: Path | None = None
    timing: dict[str, float] = field(default_factory=dict)
    outside_calls: list[dict[str, object]] = field(default_factory=list)
    failed_checks: dict[str, object] = field(default_factory=dict)  # see generated_checks.failures

    def encoded(self) -> bytes:
        return codec.encode(self.files, source_run=str(self.source), turns_used=self.turns_used,
                            source_engine=(self.spec.get("engine_source") or {}).get("shipped_hash"))


def read_spec(run: Path) -> dict | None:
    """The run's spec when it is one this module can judge; every other problem is assess()'s to report."""
    try:
        spec = json.loads((run / "spec.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return spec if isinstance(spec, dict) and spec.get("schema") == "stateframe-run/1" else None


def other_release(spec: Mapping[str, object]) -> bool:
    source = spec.get("engine_source")
    recorded = source.get("shipped_hash") if isinstance(source, Mapping) else None
    installed = profiles.engine_source_summary().get("shipped_hash")
    return isinstance(recorded, str) and bool(recorded) and bool(installed) and recorded != installed


def unsupported(spec: Mapping[str, object]) -> tuple[str, str] | None:
    """(code, plain reason) when this kind of run keeps state that a capsule does not carry."""
    environment = spec.get("environment") if isinstance(spec.get("environment"), Mapping) else {}
    settings = spec.get("tool_settings") if isinstance(spec.get("tool_settings"), Mapping) else {}
    from .mutate_host import spec_requests_mutations

    checks = (
        ("HOOKS", "hooks" in spec, "it uses lifecycle hooks"),
        ("MUTATIONS", spec_requests_mutations(spec), "it uses mutations"),
        ("SUBFRAMES", spec.get("parallel_mode", "off") != "off", "it uses subframes"),
        ("ROUTES", bool(spec.get("routes")), "it uses per-step models"),
        ("MCP", bool(settings.get("mcp_files") or spec.get("mcp_tools_digest")), "it uses MCP servers"),
        ("CUSTOM_TOOLS", bool(settings.get("tools_files")), "it uses custom tools"),
        ("SKILLS", bool(spec.get("skills")), "it uses skills"),
        ("POWERUPS", bool(spec.get("powerups")), "it uses powerups"),
        ("CONTAINER", "execution_boundary" in spec, "it ran inside a container boundary"),
        ("HOST_AUTHORIZATION", spec.get("yolo") is True or settings.get("host_authorization") is not None,
         "it was allowed to run commands on the host"),
        ("SCOPE_WIDEN", str(environment.get("STATEFRAME_EDIT_SCOPE_WIDEN", "")).strip().lower() == "on",
         "it can widen its edit scope"),
    )
    return next(((code, reason) for code, present, reason in checks if present), None)


class CaptureUnavailable(ResumeRefused):
    """The run changed files, but none of its saved steps can be read."""


def _refuse(code: str, detail: str) -> ResumeRefused:
    return ResumeRefused(f"{detail} [{code}]. Nothing was changed.")


def _records_root(run: Path, spec: dict) -> tuple[Path, dict]:
    """The attempt holding the newest work: a resume that stopped mid-replay is behind the attempt it replays."""
    # runner imports this module's callers, so the import has to wait for the call.
    from .runner import _replay_complete

    interrupted = resume_module._interrupted_archive(run, spec)
    root = run if interrupted is None or (run / "worker").is_dir() else interrupted
    seen = set()
    # A resume that started over live has no recorded exchanges, so nothing older holds newer work.
    while (isinstance(spec.get("resume"), dict) and spec["resume"].get("tape")
           and not _replay_complete(root, spec["resume"])):
        previous = spec["resume"].get("previous_attempt")
        name = Path(previous).name if isinstance(previous, str) else ""
        # Named inside this run, so a moved run directory still resolves.
        folder = run / "attempts" / name
        if not name.isdecimal() or folder in seen or not folder.is_dir() or folder.is_symlink():
            raise _refuse("ATTEMPT_MISSING", "an earlier attempt of this run is missing, so its newest work is unknown")
        seen.add(folder)
        earlier = read_spec(folder)
        if earlier is None:
            raise _refuse("ATTEMPT_MISSING", "an earlier attempt of this run has no readable spec.json")
        root, spec = folder, earlier
    return root, spec


def _read_capture(run: Path, path: Path) -> dict[str, bytes | None]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if "schema" in record:
        with best_checkpoint.workspace_engine_imports():
            from .engine.kernel_workspace_candidate import export_archived_candidate

            # The object store stays at the run root when an attempt's files are archived.
            files = export_archived_candidate(run, path)
    else:
        files = best_checkpoint.export_capture(run, path)
    hashes = record.get("file_hashes")
    if isinstance(hashes, dict) and any(data is not None and hashes.get(name) != hashlib.sha256(data).hexdigest()
                                        for name, data in files.items()):
        raise best_checkpoint.CaptureError("capture does not match its recorded digests")
    for name in files:
        codec.relative_path(name)
    parent = run / "parent"
    return {name: data for name, data in files.items() if _original(parent, name) != data and _is_product(name)}


def _is_product(name: str) -> bool:
    """Leave out what a run never delivers, and the host's own checks that old releases captured as files."""
    return codec.is_product(name)


def _settled_files(run: Path, root: Path, live: Path | None,
                   recorded: Mapping[str, bool]) -> tuple[dict[str, bytes | None], int]:
    """The newest readable step capture, and how many newer ones could not be read."""
    skipped, steps = 0, []
    for path in reversed(best_checkpoint.capture_paths(root)):
        try:
            if best_checkpoint._public_green_delivery(path) is not None:
                continue  # a copy of an older passing step, written at exit; the newest work is before it
            steps.append((path, _read_capture(run, path)))
        except codec.CapsuleError as error:
            raise _refuse("UNSAFE_PATH", str(error)) from error
        except (best_checkpoint.CaptureError, OSError, ValueError, TypeError, AttributeError):
            skipped += not steps
            continue
        if len(steps) == 2:
            break
    if not steps:
        missing = _missing_work(run, root, live, recorded)
        if skipped or missing:
            code, problem = (("CAPTURE_DAMAGED", "none of the run's saved steps can be read") if skipped else
                             ("CAPTURE_MISSING", missing))
            copy = _copy_with_work(run, root, live, recorded)
            where = f". Its files as they were at the stop are in {copy}" if copy is not None else ""
            raise CaptureUnavailable(str(_refuse(code, problem + where)))
        return {}, 0
    (newest, files), previous = steps[0], steps[-1][1]
    # The exit copy is written before the record that marks it as one. A kill between the two leaves an
    # unmarked copy of an older passing step; the worker then still holds the step before it.
    if (previous != files and live is not None and not _newer_in_worker(run, live, previous, recorded)
            and _differing(run, live, files, recorded)
            and any(_same_capture(newest, green) for green in newest.parent.glob(".retained-green-*.json"))):
        files = previous
    return files, skipped


def _recorded_changes(root: Path) -> bool:
    """Whether the run's own result says that it changed files."""
    try:
        if (root / "final.diff").stat().st_size:
            return True
    except OSError:
        pass
    try:
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(summary, dict) and bool(summary.get("files_changed"))


# Calls that cannot change a file. Used only when the engine's own records are gone.
_READING_CALLS = frozenset({"read", "text", "grep", "list_files", "recall", "run_tests", "done"})


def _missing_work(run: Path, root: Path, live: Path | None, recorded: Mapping[str, bool]) -> str | None:
    """What says that a run without any saved step changed files; a killed run has no result that does."""
    changed = "the run changed files, but its saved steps are missing"
    if _recorded_changes(root):
        return changed
    if _unsettled_calls(root):
        return "the run may have changed files, but the engine's records of it are incomplete"
    # Edits that were undone leave no difference in the worker, or in the last digests of the journal.
    differing = None if live is None else _differing(run, live, {}, recorded)
    return changed if differing or differing is None and _newer_in_journal(run, root, {}, recorded) else None


def _unsettled_calls(root: Path) -> bool:
    """Whether the model made a call that can change files and the journal ends before the result of that call."""
    calls = [call.get("function") for message in _solver_replies(root / "wire")
             for call in message.get("tool_calls") or () if isinstance(call, dict)]
    # Calls run in order and each one gets a row, also when it is refused. A replay may write the row again.
    rows = [row for row in _journal_rows(root) if row.get("kind") == "native_batch_call_receipt"]
    if any(row.get("receipt_status") == "UNKNOWN" and row.get("tool") not in _READING_CALLS for row in rows):
        return True  # it ran, or was about to, and nothing recorded how it ended
    settled = len({(row.get("origin_request_id"), row.get("tool_call_id"), row.get("batch_index")) for row in rows})
    return any(isinstance(call, dict) and call.get("name") not in _READING_CALLS for call in calls[settled:])


def _newer_in_journal(run: Path, root: Path, files: Mapping[str, bytes | None], recorded: Mapping[str, bool]) -> bool:
    """Whether the journal shows, or cannot rule out, a change that ``files`` lacks. For a run without a worker copy."""
    digests: dict[str, object] = {}
    unclosed = False
    for row in _journal_rows(root):
        if row.get("kind") == "action_receipt" and isinstance(receipt := row.get("receipt"), dict):
            unclosed |= receipt.get("result_class") == "APPLIED" and receipt.get("kind") in ("edit", "shell_effect")
        elif (changes := _closed_changes(row)) is not None:
            unclosed = False
            digests.update((item["path"], item.get("after")) for item in changes)
    if unclosed or _unsettled_calls(root):
        return True
    for name in filter(_product_name, {**recorded, **digests}):
        data = files[name] if name in files else _original(run / "parent", name)
        now = None if data is None else f"sha256:{hashlib.sha256(data).hexdigest()}"
        # A name without a digest comes from an action that no closing record covers, such as a restored capsule.
        if digests[name] != now if name in digests else name not in files:
            return True
    return False


def _copy_with_work(run: Path, root: Path, live: Path | None, recorded: Mapping[str, bool]) -> Path | None:
    """The folder that holds the changed files: ``workspace/`` gets them only when the run ends by itself."""
    workspace = root / "workspace"
    try:
        if workspace.is_dir() and saved_work._files(workspace) != saved_work._files(run / "parent"):
            return workspace
    except (OSError, workcopy.WorkCopyError):
        pass
    return live if live is not None and _differing(run, live, {}, recorded) else None


def _same_capture(path: Path, green: Path) -> bool:
    """Whether ``path`` holds the files of the older capture that this retained-green record names."""
    try:
        source = path.parent / f"{green.stem.rpartition('-')[2]}.json"
        first, second = (json.loads(item.read_text(encoding="utf-8")) for item in (path, source))
        return source != path and {**first, "proposals": 0} == {**second, "proposals": 0}
    except (OSError, ValueError, TypeError):
        return False


def _with_record(row: dict, journal: Path) -> dict:
    """The row with the record that closes an action; the engine keeps a large one in a blob beside the journal."""
    record = row.get("record")
    if row.get("kind") != "action_outcome_closed" or not isinstance(record, dict) or "$blob" not in record:
        return row
    try:
        with best_checkpoint.workspace_engine_imports():
            from .engine.kernel_measurement import resolve_journal_blob_refs

            return {**row, "record": resolve_journal_blob_refs(record, journal)}
    except (OSError, ValueError, KeyError, zlib.error):
        return {**row, "record": None}


def _closed_changes(row: Mapping[str, object]) -> list[dict] | None:
    """The files that a closed action changed, each with the digest of its new content; None without that list."""
    record = row.get("record") if row.get("kind") == "action_outcome_closed" else None
    changes = record.get("changes") if isinstance(record, dict) else None
    if not isinstance(changes, list):
        return None
    return [item for item in changes if isinstance(item, dict) and isinstance(item.get("path"), str)]


def _journal_rows(root: Path):
    from .engine.kernel_journal_store import journal_paths, open_journal

    try:
        for journal in journal_paths(root / "worker" / "measurement-runs"):
            with open_journal(journal, binary=True) as source:
                for line in source:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue  # the torn last line of a killed run; the lineage check judged the rest
                    if isinstance(row, dict):
                        yield _with_record(row, journal)
    except (OSError, EOFError, lzma.LZMAError) as error:
        raise _refuse("JOURNAL_DAMAGED", f"the engine journal cannot be read ({type(error).__name__})") from error


def _recorded_paths(root: Path) -> dict[str, bool]:
    """Every path an action changed, and whether the last action on it is known to have removed it.

    Commands, moves and deletions list ``changed_files``, most other edits name one ``target_path``, and a batch
    names its files only in the record that closes it.
    """
    paths: dict[str, bool] = {}
    for row in _journal_rows(root):
        for item in _closed_changes(row) or ():
            paths[item["path"]] = item.get("after") is None
        receipt = row.get("receipt") if row.get("kind") == "action_receipt" else None
        if not isinstance(receipt, dict):
            continue
        if (receipt.get("kind") == "edit" and receipt.get("result_class") == "APPLIED"
                and not receipt.get("changed_files") and isinstance(name := receipt.get("target_path"), str)):
            paths[name] = False
        for item in receipt["changed_files"] if isinstance(receipt.get("changed_files"), list) else ():
            if isinstance(item, dict) and isinstance(name := item.get("path"), str):
                paths[name] = receipt.get("intent") in (f"file_delete {name}", f"file_move {name}")
        for item in receipt["effects"] if isinstance(receipt.get("effects"), list) else ():
            if isinstance(item, dict) and isinstance(item.get("path"), str):
                paths[item["path"]] = item.get("change") in ("delete", "deleted")
    return paths


def _settled_deletions(run: Path, live: Path | None, files: Mapping[str, bytes | None],
                       recorded: Mapping[str, bool]) -> tuple[set[str], set[str]]:
    """(deletions to restore, deletions left out) among those that the capture does not list.

    A capture lists only some deletions and the journal does not say which of its rows are older. A file
    that moved after the capture would vanish: its removal is known, its new name is not. So a deletion
    counts only when the worker holds nothing that the capture lacks; otherwise the file is kept and named.
    """
    unlisted = {name: removed for name, removed in recorded.items()
                if name not in files and _product_name(name) and _original(run / "parent", name) is not None}
    if live is None or _differing(run, live, files, recorded) is None:
        return set(), {name for name, removed in unlisted.items() if removed}
    gone = {name for name in unlisted if not os.path.lexists(live / name)}
    return (set(), gone) if _newer_in_worker(run, live, files, recorded) else (gone, set())


def _product_name(name: str) -> bool:
    """Whether a recorded name is a canonical product path."""
    try:
        return _is_product(codec.relative_path(name))
    except codec.CapsuleError:
        return False


def _incoming(run: Path, root: Path, spec: Mapping[str, object]) -> dict[str, bytes | None] | None:
    """The work a continuation was given, when it stopped before putting that work in place itself."""
    continued = spec.get("continued_from")
    if not isinstance(continued, dict) or any(row.get("kind") == "run_capsule_restored" for row in _journal_rows(root)):
        return None
    try:
        raw = (run / codec.FILE_NAME).read_bytes()
        if hashlib.sha256(raw).hexdigest() != continued.get("capsule_sha256"):
            raise codec.CapsuleError("it changed after the run was set up")
        return codec.decode(raw) or None  # nothing was given, so any saved step is newer
    except (OSError, codec.CapsuleError) as error:
        raise _refuse("CAPSULE_DAMAGED", f"the saved work this run started from cannot be read ({error})") from error


def saved_step(run: Path, spec: dict) -> dict[str, bytes | None]:
    """The changed files a continuation of this run would restore."""
    root, _ = _records_root(run, spec)
    incoming = _incoming(run, root, spec)
    try:
        return (incoming if incoming is not None else
                _settled_files(run, root, _live_tree(root), _recorded_paths(root))[0])
    except CaptureUnavailable:
        # On the release that made the run, the check of workspace/ says how to go on, if the work is there.
        try:
            if saved_work.unreplayed(run, root):
                return {}
        except saved_work.SavedWorkError:
            return {}
        raise


def _original(parent: Path, name: str) -> bytes | None:
    path = parent / name
    return path.read_bytes() if path.is_file() and not path.is_symlink() else None


def _verify_parent(run: Path, spec: Mapping[str, object]) -> None:
    parent = run / "parent"
    if parent.is_symlink() or not parent.is_dir():
        raise _refuse("START_MISSING", "the run's starting files (parent/) are missing")
    for name, digest in (spec.get("original_test_hashes") or {}).items():
        try:
            data = _original(parent, codec.relative_path(name))
        except codec.CapsuleError as error:
            raise _refuse("UNSAFE_PATH",
                          f"the run records a test under a name that cannot be carried: {error}") from error
        if data is None or hashlib.sha256(data).hexdigest() != digest:
            raise _refuse("START_CHANGED", f"the run's saved copy of the original test {name} was changed")


def _live_tree(root: Path) -> Path | None:
    trees = [path for path in (root / "worker" / "continuation-workspaces").glob("*/repo") if path.is_dir()]
    return trees[0] if len(trees) == 1 else None


def _differing(run: Path, live: Path, files: Mapping[str, bytes | None],
               recorded: Mapping[str, bool]) -> set[str] | None:
    """Product files that have other bytes in the worker than in ``files``; None when it cannot be read.

    The worker also holds host-owned checks the model must not see. So a new file counts only when an
    action of the run made it, and no name found here is passed on.
    """
    try:
        names = set(files) | set(saved_work._files(run / "parent")) | {name for name in recorded if _product_name(name)}
        return {name for name in names
                if _original(live, name) != (files[name] if name in files else _original(run / "parent", name))}
    except (OSError, workcopy.WorkCopyError):
        return None


def _newer_in_worker(run: Path, live: Path, files: Mapping[str, bytes | None], recorded: Mapping[str, bool]) -> bool:
    """Whether the worker holds content that ``files`` lacks; a file missing from the worker does not count."""
    return any(os.path.lexists(live / name) for name in _differing(run, live, files, recorded) or ())


def _turns_used(replies: list[dict], spec: Mapping[str, object], terminal: Mapping[str, object]) -> int:
    earlier = (spec.get("continued_from") or {}).get("turns_used", 0)
    earlier = earlier if type(earlier) is int and earlier >= 0 else 0
    steps = terminal.get("steps")
    if type(steps) is int and steps >= 0:
        return earlier + steps
    return earlier + len(replies)


def _solver_replies(wire: Path) -> list[dict]:
    """Assistant messages of the main requests in send order; side calls advertise no edit or read tool."""
    replies = []
    for index, response in replay_tape.numbered_wire_files(wire, ".response.json"):
        try:
            request = json.loads((wire / f"{index:04d}.request.json").read_bytes())
            names = {(tool.get("function") or {}).get("name") for tool in request.get("tools") or ()}
            if "done" not in names and "read" not in names:
                continue
            message = json.loads(response.read_bytes())["choices"][0]["message"]
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            continue
        if isinstance(message, dict):
            replies.append(message)
    return replies


# Paths that exist only inside the stopped run, or checks that are not carried over: repeating them would fail.
_STALE_ACTION = re.compile(r"/run/worker/|continuation-workspaces|tests/_witness\b")


def _recent_actions(replies: list[dict]) -> list[str]:
    actions = []
    for message in replies:
        for call in message.get("tool_calls") or ():
            try:
                function = call["function"]
                arguments = json.loads(function.get("arguments") or "{}")
                subject = next((arguments[key] for key in ("path", "target", "command", "query", "pattern")
                                if isinstance(arguments.get(key), str)), "")
                if _STALE_ACTION.search(subject) is None:
                    actions.append(f"{function['name']} {' '.join(subject.split())[:160]}".strip())
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
    return actions[-MAX_ACTIONS:]


def _swapped(parent: Path, files: Mapping[str, bytes | None]) -> str | None:
    """The first path that was a file at the start and is a directory now, or the reverse."""
    for name, data in sorted(files.items()):
        if data is None:
            continue
        if (parent / name).is_dir():
            return name
        for above in PurePosixPath(name).parents:
            if (parent / above).is_file():
                return above.as_posix()
    return None


def _text_left(parent: Path, files: Mapping[str, bytes | None]) -> bool:
    """Whether the continued run has a file to start from (see ``kernel_run_capsule.closest_file``)."""
    if any(data is not None and codec.is_product(name) and codec.is_text(data) for name, data in files.items()):
        return True
    return any(name not in files and codec.is_product(name) and codec.is_text(path.read_bytes())
               for path in parent.rglob("*") if path.is_file() and not path.is_symlink()
               for name in (path.relative_to(parent).as_posix(),))


def _chat_facts(spec: Mapping[str, object]) -> object:
    """What the chat session had told the model about its earlier tasks, also through an earlier continuation."""
    row = spec.get("public_row")
    brief = row.get("_bridge_ordinary_brief") if isinstance(row, Mapping) else None
    _, found, text = brief.partition("\n\nSESSION FACTS:\n") if isinstance(brief, str) else ("", "", "")
    try:
        facts = json.loads(text) if found else None
    except ValueError:
        return None
    if isinstance(facts, dict) and "earlier_attempt" in facts:
        return facts.get("chat_session")
    return facts


def _had_shell(spec: Mapping[str, object]) -> bool:
    settings = spec.get("tool_settings")
    return not isinstance(settings, Mapping) or settings.get("shell") != "off"


def _session_context(files: Mapping[str, bytes | None], parent: Path, turns: int, replies: list[dict],
                     external: list[dict[str, str]], unfinished: bool, chat: object = None,
                     kept_deletions: Sequence[str] = (), failed_checks: Mapping[str, object] | None = None,
                     shell: bool = True) -> str:
    """The facts the model gets, in the channel chat already uses for earlier work in a session."""
    note = next((text.strip() for message in reversed(replies)
                 if isinstance(text := message.get("content"), str) and text.strip()), "")
    facts = {
        "earlier_attempt": "An earlier attempt at this same task was stopped. The files below already contain its "
                           "edits. Continue from them; do not start over. Its check results are not carried over.",
        "model_turns_already_used": turns,
        "files_already_changed": {name: "deleted" if data is None else
                                  "created" if _original(parent, name) is None else "modified"
                                  for name, data in sorted(files.items())},
        "last_actions_of_the_earlier_attempt": _recent_actions(replies),
    }
    if shell:
        facts["gone_with_the_earlier_attempt"] = ("Its shell: installed packages, variables, working directory and "
                                                  "background jobs. Install or start again what you still need.")
    carried = failed_checks or {}
    failed = generated_checks.still_failing(carried)
    more = max(0, len(failed) - MAX_FAILED_CHECKS) + int(carried.get("not_carried") or 0)
    if failed or more:
        facts["earlier_attempt"] = facts["earlier_attempt"].replace(
            "Its check results are not carried over.", "Of its check results, only the failures below are carried over.")
        facts["generated_checks_that_failed_in_the_earlier_attempt"] = {
            "note": "Written by a model from the task text, so a check can be wrong. "
                    "These are its last results before this attempt. Newer results in this request replace them.",
            "checks": [{"requirement": check["requirement"], "failure": check["failure"]}
                       for check in failed[:MAX_FAILED_CHECKS]],
            **({"more_not_listed": more} if more else {})}
    if carried.get("incomplete"):
        facts["earlier_check_results_incomplete"] = (
            "Some check records of the earlier attempt could not be read. A check that failed there may be missing here.")
    if chat:
        facts["chat_session"] = chat
    if note:
        facts["last_note_of_the_earlier_attempt"] = note[-MAX_NOTE_CHARS:]
    if unfinished:
        facts["last_step_was_interrupted"] = "Its last action may be missing from the files. Read them before editing."
    if kept_deletions:
        facts["files_it_may_have_deleted_or_moved"] = list(kept_deletions)  # they are still there
    if external:
        known = [f"{item['tool']} ({item['call_id']})" for item in external if "uncertain" not in item]
        cut_off = [f"{item['tool']} ({item['call_id']})" for item in external if "uncertain" in item]
        if known:
            facts["outside_operations_already_run"] = known
        if cut_off:
            facts["outside_operations_that_may_have_happened"] = {
                "calls": cut_off, "note": "Cut off while running. Find out whether they happened before you repeat them."}
    return f"\n\nSESSION FACTS:\n{json.dumps(facts, indent=1, sort_keys=True)}"


def _step_limit(spec: Mapping[str, object], requested: int | None, used: int) -> int:
    # A continuation records the turns that were left, and a raise in place updates only that number.
    own, before = int(spec["max_turns"]), (spec.get("continued_from") or {}).get("turns_used")
    total = own + before if own and type(before) is int else own
    total = total if requested is None else requested
    if total and total <= used:
        raise _refuse("STEP_LIMIT", f"the run already used {used} of its {total} model turns; pass a larger "
                                    "--max-turns (0 = no limit) to continue")
    return total


def own_limit(spec: Mapping[str, object] | None, requested: int | None) -> int | None:
    """A limit for the whole task as this run's own: a continuation records only the turns that were left."""
    earlier = (spec or {}).get("continued_from")
    if not requested or not isinstance(earlier, dict) or type(used := earlier.get("turns_used")) is not int:
        return requested
    if requested <= used:
        raise _refuse("STEP_LIMIT", f"the earlier run already used {used} model turns; pass a larger --max-turns "
                                    "(0 = no limit) to continue")
    return requested - used


def _earlier_outside_calls(spec: Mapping[str, object]) -> list[dict[str, object]]:
    """Outside operations of the runs before this one. Its own records do not name them, and the user agreed then."""
    calls = (spec.get("continued_from") or {}).get("outside_calls") or []
    return [item for item in calls if isinstance(item, dict) and isinstance(item.get("tool"), str)
            and isinstance(item.get("call_id"), str)] if isinstance(calls, list) else []


def derive(run: Path, spec: dict, *, max_turns: int | None = None, replay_external: bool = False) -> Capsule:
    """Read a stopped run into a capsule, or refuse with a reason code. Writes nothing."""
    run = run.resolve()
    if (blocked := unsupported(spec)) is not None:
        code, reason = blocked
        raise _refuse(code, f"this run was started with other engine settings than a capsule can carry: {reason}, "
                            "so it can only be resumed on the release that started it, with its own limits")
    for key in ("environment", "public_row", "model", "max_turns", "repo", "chat_url"):
        if key not in spec:
            raise ResumeRefused(f"spec.json lacks {key!r}; this run was made by an older stateframe")
    for name in (resume_module.ENGINE_LOCK, resume_module.RUN_LOCK):
        if (holder := resume_module._lock_holder(run / name)) is not None:
            raise _refuse("STILL_RUNNING", f"the run is still in use (pid {holder}); stop it before resuming")
    if (run / "apply-pending.json").exists():
        raise _refuse("APPLY_INDETERMINATE", "an earlier write to your repository did not finish; "
                                             "inspect the repository and final.diff first")
    _verify_parent(run, spec)
    root, records_spec = _records_root(run, spec)
    try:
        problem = resume_module._journal_lineage_ok(root)
    except (OSError, EOFError, lzma.LZMAError) as error:
        problem = type(error).__name__
    if problem is not None:
        raise _refuse("JOURNAL_DAMAGED", f"the engine journal is damaged ({problem})")
    terminal = outcomes.terminal_receipt(root)
    summary = {}
    try:
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    summary = summary if isinstance(summary, dict) else {}
    status = terminal.get("result")
    refusal = resume_module._terminal_resume_refusal(status, summary, terminal=terminal)
    # Replaying a request that could not be built only fails again; building it on another release may not.
    if refusal is not None and status not in outcomes.SEAL_FAILURES:
        raise ResumeRefused(refusal)
    if summary.get("applied_incomplete") is True:
        raise _refuse("ALREADY_APPLIED", "this run already wrote a partial result to your repository; "
                                         "start a new run there")
    external = resume_module._tool_safety(run, spec, replay_external=replay_external, read_only=True)
    external = [*_earlier_outside_calls(spec), *external]
    live = _live_tree(root)
    files, unfinished, unreadable, kept = _incoming(run, root, spec), False, 0, set()
    if files is None:
        recorded = _recorded_paths(root)
        files, unreadable = _settled_files(run, root, live, recorded)
        deletions, kept = _settled_deletions(run, live, files, recorded)
        files.update(dict.fromkeys(deletions))
        differing = None if live is None else _differing(run, live, files, recorded)
        unfinished = bool(kept) or (bool(differing) if differing is not None else
                                    _newer_in_journal(run, root, files, recorded))
    unfinished = unfinished or resume_module.unfinished_call(run, spec)
    try:
        codec.destinations(run / "parent", files)
    except codec.CapsuleError as error:
        raise _refuse("UNSAFE_PATH", str(error)) from error
    if (swapped := _swapped(run / "parent", files)) is not None:
        copy = next((path for path in (root / "workspace", live) if path is not None and path.is_dir()), None)
        raise _refuse("FILE_AND_DIRECTORY", f"the run put a directory in the place of a file, or a file in the place "
                      f"of a directory ({swapped}), and no run can submit that yet"
                      + (f". Its files as they were at the stop are in {copy}" if copy else ""))
    if None in files.values() and not _text_left(run / "parent", files):
        raise _refuse("NO_FILE_LEFT", "the run deleted every text file, so there is nothing to go on from; "
                                      "start a new run instead")
    replies = _solver_replies(root / "wire")  # a restored attempt's wire/ includes the exchanges before it
    used = _turns_used(replies, records_spec, terminal)
    limit = _step_limit(spec, max_turns, used)
    # The countdown is recorded with each request, also when --timeout came without a settings file.
    timing = resume_module._configured_attempt_time(
        root / "wire", records_spec.get("resume") or {}, resume_module.configured_run_timeout(spec) or 0)
    # In the new run's record, so that a further continuation and a removed old run do not lose them.
    failed = generated_checks.failures(run, spec.get("environment") or {},
                                       (spec.get("continued_from") or {}).get("failed_checks"))
    context = _session_context(files, run / "parent", used, replies, external, unfinished or unreadable > 0,
                               _chat_facts(spec), sorted(kept), failed, _had_shell(spec))
    capsule = Capsule(source=run, spec=spec, files=files, turns_used=used, max_turns=limit, session_context=context,
                      unfinished=unfinished, unreadable=unreadable, live_tree=live, timing=timing,
                      kept_deletions=tuple(sorted(kept)), failed_checks=failed, outside_calls=external)
    if (size := len(capsule.encoded())) > codec.MAX_CAPSULE_BYTES:
        raise _refuse("TOO_LARGE", f"the changed files need {size >> 20} MB, more than the "
                                   f"{codec.MAX_CAPSULE_BYTES >> 20} MB a continued run can take")
    return capsule


_CONTINUATION = re.compile(r"-continued(?:-(\d+))?$")


def _number(name: str) -> int:
    """0 for a first run, 1 for ``<run>-continued``, 2 for ``<run>-continued-2`` and so on."""
    match = _CONTINUATION.search(name)
    return 0 if match is None else int(match.group(1) or 1)


def _continuations(run: Path) -> list[Path]:
    """Every entry beside ``run`` that has the name of one of its continuations."""
    stem = _CONTINUATION.sub("", run.name)
    return [entry for entry in run.parent.iterdir()
            if _number(entry.name) and _CONTINUATION.sub("", entry.name) == stem]


def continuation_dir(run: Path) -> Path:
    """The sibling after the highest existing one, never a gap: a later run may still name a removed folder."""
    base = run.with_name(f"{_CONTINUATION.sub('', run.name)}-continued")
    highest = max((_number(entry.name) for entry in _continuations(run)), default=0)
    return base if highest == 0 else base.with_name(f"{base.name}-{highest + 1}")


def _owner(path: Path, kind: Callable[[int], bool]) -> int | None:
    """The owner of the path itself, not of a link's target; None when it is not of this kind."""
    try:
        info = path.lstat()
    except OSError:
        return None
    return info.st_uid if kind(info.st_mode) else None


def newest_continuation(run: Path, notice: Callable[[str], object] | None = None) -> Path:
    """The last run in the chain that continues ``run``, or ``run`` itself, so newer work is never passed over.

    A run directory names a server and a test command. So one that somebody else put next to this run in a
    shared folder is not followed: it must belong to the current user or to the owner of ``run``.
    """
    try:
        folders = sorted(_continuations(run), key=lambda folder: _number(folder.name))
    except OSError:
        return run  # the run itself may still be readable; if not, resume says so
    trusted = {os.geteuid(), _owner(run, stat.S_ISDIR)}
    links: dict[str, Path] = {}
    damaged: list[Path] = []
    for folder in folders:
        if (owner := _owner(folder, stat.S_ISDIR)) is None:
            continue
        record = _owner(folder / "spec.json", stat.S_ISREG)
        if owner not in trusted or record is not None and record not in trusted:
            if notice is not None:
                notice(f"ignoring {folder}: it belongs to another user")
            continue
        if not os.path.lexists(folder / "spec.json"):
            continue
        if (spec := read_spec(folder)) is None:
            if _number(folder.name) > _number(run.name):  # a lower number cannot hold newer work
                damaged.append(folder)
            continue
        earlier = spec.get("continued_from")
        if not isinstance(earlier, dict) or not isinstance(earlier.get("run"), str):
            continue
        # By name: the runs are siblings, and their folder may have been moved. The highest number wins.
        source = run.parent / Path(earlier["run"]).name
        # A name can be used again for another task, so the run in that folder must be the one that was continued.
        # A record that cannot be read proves nothing either way, so the link is kept.
        there = read_spec(source)
        if there is not None and there.get("run_identity_seed") != earlier.get("run_identity_seed"):
            if notice is not None:
                notice(f"not following {folder}: it continues another run that was in {source} before")
            continue
        links[source.name] = folder

    def last(start: Path) -> Path:
        seen = {start.name}
        while start.name in links and links[start.name].name not in seen:
            start = links[start.name]
            seen.add(start.name)
        return start

    newest = last(run)
    if damaged:
        later = [folder for folder in links.values() if _number(folder.name) > _number(damaged[-1].name)]
        way = (f"resume the newer {last(later[-1])} by its own path" if later else
               "restore that file; if you move the folder away instead, resume goes on without its work")
        raise _refuse("CONTINUATION_DAMAGED", f"{damaged[-1]} may hold newer work of this run, but its spec.json "
                                              f"cannot be read; {way}")
    for name, folder in links.items():
        if not os.path.lexists(run.parent / name) and (other := last(folder)) != newest:
            raise _refuse("CONTINUATION_MISSING", f"{other} may hold newer work of this run, but {name}, which it "
                                                  f"continues, is gone. To go on from it, resume {other} by its own "
                                                  "path; to go on without it, move it to another folder first")
    return newest


__all__ = ["Capsule", "continuation_dir", "derive", "newest_continuation", "other_release", "read_spec",
           "unsupported"]
