"""Keep terminal candidates importable and collectable, with bounded recovery."""
from __future__ import annotations

import json
import os
import re
import subprocess
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import Mapping, Sequence


_SWITCH = "STATEFRAME_FINAL_DELIVERY_IMPORT"
_IMPORT_TIMEOUT_S = 12
_COLLECT_TIMEOUT_S = 24
_MAX_CHECK_OUTPUT = 4000
_TEST_DIRS = {"test", "tests", "testing"}
_PYTEST_CONFIGS = {"pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml"}


def enabled() -> bool:
    return os.environ.get("STATEFRAME_FINAL_DELIVERY_IMPORT", "off").strip().lower() in {
        "on", "1", "true", "yes",
    }


def _state(runtime: object) -> dict[str, object]:
    current = getattr(runtime, "_final_delivery_import_state", None)
    if isinstance(current, dict):
        return current
    current = {
        "paths": set(),
        "checkpoint_count": 0,
        "latest_checkpoint_id": None,
        "latest_failure": None,
        "failure_step": None,
        "repair_step": None,
        "repair_used": False,
        "notice_delivered": False,
        "notice_pending": None,
        "store": None,
    }
    setattr(runtime, "_final_delivery_import_state", current)
    return current


def _workspace(runtime: object) -> Path | None:
    owner = getattr(runtime, "owner", None)
    raw_root = getattr(owner, "root", None)
    try:
        root = Path(raw_root).resolve(strict=True)
    except (OSError, TypeError, ValueError):
        return None
    return root if root.is_dir() else None


def _visible_tests(runtime: object, root: Path) -> tuple[str, ...]:
    owner = getattr(runtime, "owner", None)
    row = getattr(owner, "task_row", {})
    if not isinstance(row, Mapping):
        return ()
    raw_paths = row.get("test_file_paths")
    if not isinstance(raw_paths, (list, tuple, set, frozenset)):
        public_tests = row.get("public_tests")
        raw_paths = tuple(public_tests) if isinstance(public_tests, Mapping) else ()
    paths: set[str] = set()
    for raw in raw_paths:
        if not isinstance(raw, str) or not raw.strip():
            continue
        relative = Path(raw)
        if relative.is_absolute() or any(part in {".", ".."} for part in relative.parts):
            continue
        normalized = relative.as_posix()
        try:
            (root / normalized).resolve(strict=False).relative_to(root)
        except (OSError, ValueError):
            continue
        if (root / normalized).is_file():
            paths.add(normalized)
    return tuple(sorted(paths))


def _project_module(root: Path, runtime: object) -> tuple[str, tuple[Path, ...]] | None:
    name = None
    project_file = root / "pyproject.toml"
    try:
        if project_file.is_file() and project_file.stat().st_size <= 128 * 1024:
            document = tomllib.loads(project_file.read_text(encoding="utf-8"))
            project = document.get("project", {})
            if isinstance(project, Mapping) and isinstance(project.get("name"), str):
                name = project["name"]
            if not name:
                poetry = document.get("tool", {}).get("poetry", {})
                if isinstance(poetry, Mapping) and isinstance(poetry.get("name"), str):
                    name = poetry["name"]
    except (OSError, UnicodeError, ValueError, tomllib.TOMLDecodeError):
        name = None
    if not name:
        owner = getattr(runtime, "owner", None)
        row = getattr(owner, "task_row", {})
        entry = row.get("entry") if isinstance(row, Mapping) else None
        raw_path = entry.get("path") if isinstance(entry, Mapping) else None
        if not isinstance(raw_path, str):
            raw_path = row.get("path") if isinstance(row, Mapping) else None
        if isinstance(raw_path, str):
            candidate = Path(raw_path)
            for parent in candidate.parents:
                if parent.name and (root / parent / "__init__.py").is_file():
                    name = parent.name
                    break
            if not name and candidate.suffix == ".py":
                name = candidate.stem
    if not isinstance(name, str) or not name.strip():
        return None
    module = re.sub(r"[-_.]+", "_", name.strip()).lower()
    if not module.isidentifier():
        return None
    roots = tuple(path for path in (root / "src", root)
                  if ((path / module).is_dir() or (path / f"{module}.py").is_file()))
    if not roots:
        return None
    return module, roots


def _module_from_output(output: str, root: Path, import_roots: Sequence[Path], fallback: str) -> str:
    for match in reversed(list(re.finditer(r'File ["\']([^"\']+\.py)["\']', output))):
        try:
            path = Path(match.group(1)).resolve(strict=False)
        except (OSError, ValueError):
            continue
        for base in (*import_roots, root):
            try:
                relative = path.relative_to(base)
            except ValueError:
                continue
            pieces = list(relative.with_suffix("").parts)
            if pieces and pieces[-1] == "__init__":
                pieces.pop()
            if pieces:
                return ".".join(pieces)
    missing = re.search(r"No module named ['\"]([^'\"]+)['\"]", output)
    if missing:
        return missing.group(1)
    return fallback


def _last_error(output: str, *, phase: str, timed_out: bool = False) -> str:
    if timed_out:
        return f"{phase} check exceeded its bounded timeout"
    rows = [line.strip() for line in output.splitlines() if line.strip()]
    useful = rows[-1:] or [f"{phase} check failed without diagnostic output"]
    return " ".join(useful)[-_MAX_CHECK_OUTPUT:]


def _run_check(
        runtime: object,
        root: Path,
        module: str,
        import_roots: Sequence[Path],
        visible_tests: Sequence[str],
) -> dict[str, object]:
    from kernel_test_python import selected_test_python

    journal = getattr(runtime, "journal", None)
    journal_path = getattr(journal, "path", None)
    try:
        home = Path(journal_path).parent / "final-delivery-import-home"
        home.mkdir(parents=True, exist_ok=True)
    except (OSError, TypeError, ValueError):
        home = root / ".stateframe-final-delivery-home"
        home.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    existing_pythonpath = environment.get("PYTHONPATH", "")
    pythonpath = [str(path) for path in import_roots]
    if existing_pythonpath:
        pythonpath.append(existing_pythonpath)
    environment.update({
        "HOME": str(home),
        "STATEFRAME_HOME": str(home / "stateframe"),
        "STATEFRAME_FINAL_DELIVERY_IMPORT": "off",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join(pythonpath),
    })
    interpreter = selected_test_python()
    import_command = [interpreter, "-c", f"import importlib; importlib.import_module({module!r})"]
    collect_command = [
        interpreter, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
        *visible_tests,
    ]
    results: dict[str, object] = {"import": None, "collect": None}
    for phase, command, timeout in (
        ("import", import_command, _IMPORT_TIMEOUT_S),
        ("collect", collect_command, _COLLECT_TIMEOUT_S),
    ):
        if phase == "collect" and not visible_tests:
            results[phase] = {"status": "skipped_no_visible_tests", "module": None,
                              "summary": "no visible test paths were declared"}
            continue
        try:
            completed = subprocess.run(
                command, cwd=root, env=environment, capture_output=True,
                text=True, timeout=timeout, check=False,
            )
            output = (completed.stdout or "") + "\n" + (completed.stderr or "")
            passed = completed.returncode == 0
            results[phase] = {
                "status": "passed" if passed else "failed",
                "module": None if passed else _module_from_output(
                    output, root, import_roots, "pytest_collection" if phase == "collect" else module),
                "summary": "" if passed else _last_error(output, phase=phase),
            }
        except subprocess.TimeoutExpired:
            results[phase] = {
                "status": "failed", "module": module if phase == "import" else "pytest_collection",
                "summary": _last_error("", phase=phase, timed_out=True),
            }
        except OSError as error:
            results[phase] = {
                "status": "failed", "module": module if phase == "import" else "pytest_collection",
                "summary": f"{phase} check could not start: {type(error).__name__}",
            }
    failures = [results[key] for key in ("import", "collect")
                if isinstance(results.get(key), Mapping)
                and results[key].get("status") == "failed"]
    return {
        "status": "failed" if failures else "passed",
        "failing_module": failures[0].get("module") if failures else None,
        "error": failures[0].get("summary") if failures else "",
        "checks": results,
        "module": module,
        "visible_test_paths": list(visible_tests),
    }


def _eligible_changes(runtime: object, record: Mapping[str, object]) -> set[str]:
    root = _workspace(runtime)
    if root is None:
        return set()
    visible = set(_visible_tests(runtime, root))
    changes = record.get("changes")
    if not isinstance(changes, Sequence) or isinstance(changes, (str, bytes, bytearray)):
        return set()
    allowed: set[str] = set()
    for item in changes:
        if not isinstance(item, Mapping) or item.get("role") not in {"product", "test"}:
            continue
        raw = item.get("path")
        if not isinstance(raw, str) or not raw:
            continue
        relative = Path(raw)
        if relative.is_absolute() or any(part in {".", ".."} for part in relative.parts):
            continue
        path = relative.as_posix()
        parts = {part.lower() for part in relative.parts}
        is_test_path = bool(parts & _TEST_DIRS) or relative.name.startswith("test_")
        if item.get("role") == "test" and path not in visible and relative.name != "conftest.py":
            continue
        if is_test_path and path not in visible and relative.name != "conftest.py":
            continue
        if relative.name == "conftest.py":
            if not any(path.rpartition("/")[0] == test.rpartition("/")[0]
                       or test.startswith(path.rpartition("/")[0] + "/")
                       for test in visible):
                continue
        if item.get("role") == "test" and relative.name not in _PYTEST_CONFIGS:
            try:
                if not (root / path).resolve(strict=False).relative_to(root):
                    continue
            except (OSError, ValueError):
                continue
        allowed.add(path)
    return allowed


def _store(runtime: object, state: dict[str, object]):
    current = state.get("store")
    if current is not None:
        return current
    from kernel_candidate_checkpoint_store import CheckpointStore

    journal_path = getattr(getattr(runtime, "journal", None), "path", None)
    if journal_path is None:
        return None
    try:
        storage = Path(journal_path).parent / "final-delivery-import-checkpoints"
        current = CheckpointStore(storage, max_checkpoints=256)
    except (OSError, TypeError, ValueError):
        return None
    state["store"] = current
    return current


def _capture_checkpoint(runtime: object, state: dict[str, object], record: Mapping[str, object]) -> str | None:
    root = _workspace(runtime)
    if root is None:
        return None
    store = _store(runtime, state)
    if store is None:
        return None
    paths = state.get("paths")
    if not isinstance(paths, set) or not paths:
        return None
    from kernel_candidate_checkpoint_store import ProductManifest

    try:
        manifest = ProductManifest.from_root(root, sorted(paths))
        count = int(state.get("checkpoint_count", 0)) + 1
        state["checkpoint_count"] = count
        checkpoint_id = f"final-import-{count:06d}"
        binding = getattr(runtime, "binding", lambda: {})()
        owner = getattr(runtime, "owner", None)
        checkpoint = store.capture(
            manifest,
            checkpoint_id=checkpoint_id,
            run_id=str(getattr(getattr(runtime, "journal", None), "run_id", "")),
            task_id=str(getattr(owner, "task_id", "")),
            parent_revision=str(binding.get("product_revision", "")) if isinstance(binding, Mapping) else "",
            effect_id=str(record.get("step_record_id", "")),
            branch_id=str(binding.get("branch_id", "")) if isinstance(binding, Mapping) else "",
            model_owned=True, settled=True,
        )
    except Exception as error:  # noqa: BLE001 - snapshot diagnostics must not change tool dispatch
        runtime.journal.emit(
            "final_delivery_import_checkpoint",
            producer="kernel_final_delivery_import", status="capture_failed",
            error_type=type(error).__name__, step=record.get("step"), dispatch=False,
        )
        return None
    state["latest_checkpoint_id"] = checkpoint.checkpoint_id
    runtime.journal.emit(
        "final_delivery_import_checkpoint", producer="kernel_final_delivery_import",
        status="passed", checkpoint_id=checkpoint.checkpoint_id,
        manifest_digest=checkpoint.manifest.digest, paths=list(checkpoint.manifest.paths),
        step=record.get("step"), dispatch=False,
    )
    return checkpoint.checkpoint_id


def _run_product_check(runtime: object) -> dict[str, object]:
    root = _workspace(runtime)
    if root is None:
        return {"status": "skipped", "failing_module": None,
                "error": "workspace root is unavailable", "checks": {}}
    project = _project_module(root, runtime)
    if project is None:
        return {"status": "skipped", "failing_module": None,
                "error": "local Python package could not be identified", "checks": {}}
    module, import_roots = project
    return _run_check(runtime, root, module, import_roots, _visible_tests(runtime, root))


def _notice(result: Mapping[str, object]) -> str:
    module = str(result.get("failing_module") or "unknown module")
    error = str(result.get("error") or "The bounded package check failed.")
    return (
        "The final-delivery import and visible-test collection check failed. "
        f"Failing module: {module}. Error: {error}. Repair the import or collection failure, "
        "then continue the task."
    )


def observe_closed_action(runtime: object, record: Mapping[str, object], messages: Sequence[dict]) -> None:
    if not enabled() or str(record.get("result", "")).upper() not in {
            "APPLIED", "PASS", "SUCCESS", "OK"}:
        return
    tool = str(record.get("tool", "")).strip().lower()
    from kernel_edit_tool_names import is_edit_tool

    if not is_edit_tool(tool) and tool not in {"shell", "shell_effect"}:
        return
    state = _state(runtime)
    paths = state.get("paths")
    if not isinstance(paths, set):
        paths = set()
        state["paths"] = paths
    paths.update(_eligible_changes(runtime, record))
    try:
        if state.get("repair_step") == int(record.get("step")):
            state["repair_used"] = True
    except (TypeError, ValueError):
        pass
    outcome = _run_product_check(runtime)
    state["latest_check"] = outcome
    step = record.get("step")
    if outcome.get("status") == "passed":
        state["latest_failure"] = None
        state["notice_delivered"] = False
        state.pop("terminal_restore", None)
        _capture_checkpoint(runtime, state, record)
        return
    if outcome.get("status") == "skipped":
        runtime.journal.emit(
            "final_delivery_import_checkpoint", producer="kernel_final_delivery_import",
            status="check_skipped", reason=str(outcome.get("error", ""))[:300],
            step=step, dispatch=False,
        )
        return
    previous = state.get("latest_failure")
    state["latest_failure"] = outcome
    state["failure_step"] = step
    state["notice_delivered"] = False
    state["notice_pending"] = _notice(outcome)
    if previous is None and not state.get("repair_used") and state.get("repair_step") is None:
        try:
            current_step = int(step)
            limit = getattr(runtime, "step_limit", None)
            if limit is None or current_step + 1 < int(limit):
                state["repair_step"] = current_step + 1
        except (TypeError, ValueError):
            pass
    runtime.journal.emit(
        "final_delivery_import_checkpoint", producer="kernel_final_delivery_import",
        status="failed", failing_module=outcome.get("failing_module"),
        error=str(outcome.get("error", ""))[:_MAX_CHECK_OUTPUT], step=step,
        repair_step=state.get("repair_step"), dispatch=False,
    )


def deliver_notice(
        runtime: object,
        messages: Sequence[dict],
        uncapped: Sequence[dict],
) -> tuple[Sequence[dict], Sequence[dict]]:
    """Put the pending check error in both request views before request preparation."""
    state = _state(runtime)
    notice = state.get("notice_pending")
    if (not enabled() or not isinstance(notice, str) or state.get("notice_delivered")
            or bool(getattr(runtime, "_final_delivery_suppress_notice", False))):
        return messages, uncapped
    message_rows = messages if isinstance(messages, list) else list(messages)
    if uncapped is messages:
        uncapped_rows = message_rows
    else:
        uncapped_rows = uncapped if isinstance(uncapped, list) else list(uncapped)
    entry = {"role": "user", "content": notice}
    message_rows.append(dict(entry))
    if uncapped_rows is not message_rows:
        uncapped_rows.append(dict(entry))
    state["notice_delivered"] = True
    state["notice_pending"] = None
    failure = state.get("latest_failure")
    if isinstance(failure, Mapping) and state.get("repair_step") is not None:
        runtime.journal.emit(
            "final_delivery_import_repair_turn", producer="kernel_final_delivery_import",
            step=state.get("failure_step"), repair_step=state.get("repair_step"),
            failing_module=failure.get("failing_module"), action="repair_notice_delivered",
            dispatch=False,
        )
    return message_rows, uncapped_rows


def close_before_done(runtime: object, messages: Sequence[dict], current_step: int) -> str | None:
    """Close a same-response edit before accepting done; offer one repair turn if available."""
    if not enabled():
        return None
    setattr(runtime, "_final_delivery_suppress_notice", True)
    try:
        runtime.close_step(messages)
    finally:
        setattr(runtime, "_final_delivery_suppress_notice", False)
    state = _state(runtime)
    failure = state.get("latest_failure")
    if not isinstance(failure, Mapping):
        return None
    if (not state.get("notice_delivered")
            and state.get("repair_step") == current_step + 1):
        state["notice_delivered"] = True
        state["notice_pending"] = None
        runtime.journal.emit(
            "final_delivery_import_repair_turn", producer="kernel_final_delivery_import",
            step=current_step, repair_step=current_step + 1,
            failing_module=failure.get("failing_module"), action="defer_done_for_repair",
            dispatch=False,
        )
        return _notice(failure)
    checkpoint_used, restore_status = _restore_checkpoint(runtime, state)
    if restore_status == "ACTIVATED":
        state["notice_delivered"] = True
        state["notice_pending"] = None
    state["terminal_restore"] = {
        "checkpoint_used": checkpoint_used,
        "restore_status": restore_status,
        "failing_module": failure.get("failing_module"),
        "error": failure.get("error"),
    }
    runtime.journal.emit(
        "final_delivery_import_checkpoint", producer="kernel_final_delivery_import",
        status="restored_before_done" if restore_status == "ACTIVATED" else "restore_before_done_failed",
        checkpoint_id=checkpoint_used, restore_status=restore_status,
        failing_module=failure.get("failing_module"), step=current_step, dispatch=False,
    )
    return None


def begin_turn(runtime: object, current_step: int) -> None:
    if not enabled():
        return
    state = _state(runtime)
    if state.get("repair_step") == current_step:
        state["repair_used"] = True


def _restore_checkpoint(runtime: object, state: dict[str, object]) -> tuple[str | None, str]:
    checkpoint_id = state.get("latest_checkpoint_id")
    root = _workspace(runtime)
    store = _store(runtime, state)
    if not isinstance(checkpoint_id, str) or root is None or store is None:
        return None, "no passing checkpoint is available"
    try:
        checkpoint = store.get(checkpoint_id)
        if checkpoint is None:
            return None, "the latest passing checkpoint is unavailable"
        from kernel_candidate_checkpoint_store import ProductManifest

        values = store.bytes_for(checkpoint)
        modes = {entry.path: entry.mode for entry in checkpoint.manifest.entries}
        for path in sorted(state.get("paths", set())):
            values.setdefault(path, None)
        manifest = ProductManifest.from_mapping(values, modes=modes)
        checkpoint = replace(checkpoint, manifest=manifest)
        current = store.current_manifest(root, checkpoint)
        receipt = store.activate(
            checkpoint, root, expected_current_digest=current.digest,
            generation_id=f"final-delivery-restore-{checkpoint.created_index:06d}",
        )
        if not _publish_restored_candidate(runtime, store, checkpoint, root):
            return checkpoint.checkpoint_id, "ACTIVATED_CANDIDATE_CAPTURE_FAILED"
        return checkpoint.checkpoint_id, receipt.status
    except Exception as error:  # noqa: BLE001 - failure falls through to journaled candidate delivery
        return checkpoint_id, f"restore_failed:{type(error).__name__}"


def _publish_restored_candidate(runtime: object, store: object, checkpoint: object,
                                workspace: Path) -> bool:
    """Make the restored bytes the newest ordinary run candidate without scanning the tree."""
    import base64
    import hashlib

    owner = getattr(runtime, "owner", None)
    row = getattr(owner, "task_row", {})
    row = row if isinstance(row, Mapping) else {}
    raw_destination = row.get("_bridge_capture")
    journal_path = getattr(getattr(runtime, "journal", None), "path", None)
    run_root = None
    if journal_path is not None:
        try:
            run_root = Path(journal_path).parents[3].resolve()
        except (IndexError, OSError, TypeError, ValueError):
            run_root = None
    if isinstance(raw_destination, str) and raw_destination:
        folder = Path(raw_destination)
    elif journal_path is not None:
        try:
            folder = Path(journal_path).parents[2] / "candidates"
        except IndexError:
            return False
    else:
        return False
    try:
        folder = folder.resolve()
        workspace = workspace.resolve()
        if (folder.is_relative_to(workspace) or run_root is None
                or folder != (run_root / "worker" / "candidates").resolve()):
            return False
        folder.mkdir(parents=True, exist_ok=True)
        names = [int(match.group(1)) for path in folder.iterdir()
                 if (match := re.fullmatch(r"(\d{4,})\.json", path.name))]
        proposal = max(names, default=-1) + 1
        files: dict[str, str] = {}
        deleted: list[str] = []
        hashes: dict[str, str] = {}
        payload = store.bytes_for(checkpoint)
        for path, content in sorted(payload.items()):
            if content is None:
                deleted.append(path)
                continue
            files[path] = base64.b64encode(content).decode("ascii")
            hashes[path] = hashlib.sha256(content).hexdigest()
        record = {
            "proposals": proposal,
            "target": str(row.get("path") or ""),
            "capture": "stateframe-compact/1",
            "files_base64": files,
            "deleted_files": deleted,
            "file_hashes": hashes,
        }
        destination = folder / f"{proposal:04d}.json"
        with destination.open("x", encoding="utf-8") as output:
            output.write(json.dumps(record, sort_keys=True, indent=1) + "\n")
    except (OSError, TypeError, ValueError):
        return False
    return True


def finalize_delivery(runtime: object, result: Mapping[str, object], messages: Sequence[dict] | None) -> None:
    if not enabled():
        return
    if messages is not None:
        runtime.close_step(messages)
    state = _state(runtime)
    outcome = _run_product_check(runtime)
    if outcome.get("status") == "skipped":
        runtime.journal.emit(
            "final_delivery_import", producer="kernel_final_delivery_import",
            status="skipped", failing_module=None, action="deliver_as_is",
            checkpoint_used=None, reason=str(outcome.get("error", ""))[:300],
            terminal_result=str(result.get("result", "unknown")), dispatch=False,
        )
        return
    if outcome.get("status") == "passed":
        terminal_restore = state.get("terminal_restore")
        if isinstance(terminal_restore, Mapping) and terminal_restore.get("restore_status") == "ACTIVATED":
            runtime.journal.emit(
                "final_delivery_import", producer="kernel_final_delivery_import",
                status="restored", failing_module=terminal_restore.get("failing_module"),
                action="restored_checkpoint", checkpoint_used=terminal_restore.get("checkpoint_used"),
                restore_status="ACTIVATED", error=str(terminal_restore.get("error") or "")[:_MAX_CHECK_OUTPUT],
                terminal_result=str(result.get("result", "unknown")), dispatch=False,
            )
        else:
            runtime.journal.emit(
                "final_delivery_import", producer="kernel_final_delivery_import",
                status="passed", failing_module=None, action="deliver_candidate",
                checkpoint_used=None, checkpoint_available=state.get("latest_checkpoint_id"),
                terminal_result=str(result.get("result", "unknown")), dispatch=False,
            )
        return
    checkpoint_used, action = _restore_checkpoint(runtime, state)
    restored = action == "ACTIVATED"
    runtime.journal.emit(
        "final_delivery_import", producer="kernel_final_delivery_import",
        status="restored" if restored else "failed", failing_module=outcome.get("failing_module"),
        action="restored_checkpoint" if restored else "deliver_as_is",
        checkpoint_used=checkpoint_used, restore_status=action,
        error=str(outcome.get("error", ""))[:_MAX_CHECK_OUTPUT],
        terminal_result=str(result.get("result", "unknown")), dispatch=False,
    )


__all__ = ["begin_turn", "close_before_done", "deliver_notice", "enabled", "finalize_delivery",
           "observe_closed_action"]
