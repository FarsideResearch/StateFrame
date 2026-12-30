"""Shell calls among several calls of one reply: what they hold back, and how they are replayed.

A shell call names no file, so nothing about its effect can be planned from its arguments. What counts is
what the effect inspection recorded: the calls after it go on while the files are as the model expects them.

* exit code 0, or another exit code with nothing changed: later calls run;
* another exit code after a change, a time limit, a kill or a refusal: later shell calls and edits are held.
"""
from __future__ import annotations

import hashlib
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from kernel_native_prefix import require

if TYPE_CHECKING:
    from kernel_tool_tape import ToolTape

TOOL = "shell"
HELD_CODE = "HELD_AFTER_SHELL"
_FILE_GROUPS = ("product_files", "harness_files")
# What a command can change besides files: installed packages. Policy and scope never move.
_AUTHORITY_KEYS = ("policy_identity", "authorization_scope", "tenant_identity")


def active_shell_tape(workspace_root: object) -> ToolTape | None:
    """Use the already configured host, without activating shell for presentation."""
    host_module = sys.modules.get("kernel_shell_tool")
    tape_module = sys.modules.get("kernel_tool_tape")
    if host_module is None or tape_module is None:
        return None
    shell = host_module.service()
    if shell is None or shell.root is None or shell.root != workspace_root:
        return None
    try:
        tape = tape_module.tape_for_run()
    except tape_module.ToolTapeError:
        return None
    return tape if tape.path == shell.run_dir / "tool-tape.jsonl" else None


def completed_shell_observation(row: Mapping[str, object], tape: ToolTape) -> bool:
    """Verify the short, effect-free native closure against its exact taped call."""
    if row.get("changes") != [] or row.get("observation_omitted_chars") != 0:
        return False
    call_id = row.get("tool_call_id")
    receipt_ids = row.get("receipt_ids")
    if (not isinstance(call_id, str) or not call_id or not isinstance(receipt_ids, list)
            or len(receipt_ids) != 1 or not isinstance(receipt_ids[0], str) or not receipt_ids[0]):
        return False
    record = tape.lookup(call_id)
    if (record is None or not record.completed or record.tool != "shell"
            or type(record.exit_code) is not int or record.exit_code != 0
            or record.pre_manifest_digest != record.post_manifest_digest
            or record.env_identity != record.post_env_identity
            or not isinstance(record.args, Mapping) or not isinstance(record.observation, str)
            or record.observation != row.get("observation")):
        return False
    command = record.args.get("command")
    if (not isinstance(command, str) or not record.observation.startswith(f"$ {command[:200]}\nexit 0 | ")
            or "\nrestored (not allowed): " in record.observation
            or "this command and put back; " in record.observation):
        return False
    from kernel_measurement import digest

    arguments = {key: value for key, value in record.args.items() if key not in {"why", "reason", "_shell_state"}}
    return row.get("arguments_hash") == digest(arguments)


def _signal_number(exit_code: object) -> int | None:
    """Signal that ended the command, from a raw (-9) or shell style (137) exit code."""
    if type(exit_code) is not int:
        return None
    number = -exit_code if exit_code < 0 else exit_code - 128
    return number if 0 < number < 65 else None


def shell_receipt(receipts: Iterable[object], result: object) -> Mapping:
    """The execution receipt of a closed shell call, or an empty mapping."""
    for row in receipts:
        if (isinstance(row, Mapping) and row.get("kind") in {TOOL, "shell_effect"}
                and row.get("result_class") == result):
            return row
    return {}


def hold_reason(result: object, observation: object, receipt: Mapping) -> str | None:
    """Why later shell calls and edits must wait after this shell call, or None when they may run."""
    text = str(observation or "")
    exit_code = receipt.get("exit_code")
    changed = result == "APPLIED"
    after_change = " after it had changed files or installed packages" if changed else ""
    if text.startswith("REFUSED TIMEOUT"):
        return f"reached its time limit{after_change}"
    if text.startswith("REFUSED "):
        return f"was refused{after_change}: {' '.join(text.split())[:160]}"
    if result not in {"APPLIED", "NO_OP"}:
        return f"has no finished result ({result})"
    if (number := _signal_number(exit_code)) is not None:
        return f"was killed by signal {number} (exit code {exit_code}){after_change}"
    if changed and exit_code != 0:
        return f"ended with exit code {exit_code}{after_change}"
    return None


def held_texts(number: int, why: str) -> tuple[str, str]:
    """(receipt reason, advice for the tool result) of one held call."""
    reason = f"call {number} (shell) {why}, so the files may not be as this call expects"
    return reason, "Check the current files, then send this call again if it is still right."


def current_source(root: object, path: object, binding: object) -> dict[str, str]:
    """``{revision: text}`` of one bound file as it is now, for an edit after a shell call changed it."""
    files = binding.get("product_files") if isinstance(binding, Mapping) else None
    bound = files.get(path) if isinstance(files, Mapping) and isinstance(path, str) else None
    if not isinstance(bound, str):
        return {}
    try:
        raw = (Path(str(root)) / str(path)).read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeError):
        return {}
    return {bound: text} if "sha256:" + hashlib.sha256(raw).hexdigest() == bound else {}


def changed_paths(before: Mapping, after: Mapping) -> frozenset[str]:
    """Bound files that differ between two workspace bindings."""
    return frozenset(path for group in _FILE_GROUPS
                     for old, new in ((before.get(group) or {}, after.get(group) or {}),)
                     for path in set(old) | set(new) if old.get(path) != new.get(path))


def replay_shell(record: Mapping, receipt: Mapping, effect: object) -> frozenset[str]:
    """Files an earlier shell call of the reply changed; every change must be in its inspected effects."""
    before, after = record["before_binding"], record.get("after_binding")
    require(isinstance(after, Mapping), "missing resulting binding")
    require(hold_reason(record.get("result"), record.get("observation"), receipt) is None,
            "queued action follows a shell call that may have left unexpected files")
    if record.get("result") != "APPLIED":
        require(getattr(effect, "status", None) in {"applied", "not_applied"} and after == before,
                "shell call without an effect changed the workspace")
        return frozenset()
    require(getattr(effect, "status", None) == "applied"
            and all(before.get(key) == after.get(key) for key in _AUTHORITY_KEYS),
            "shell call lacks an inspected effect")
    changed = changed_paths(before, after)
    inspected = {row.get("path") for row in receipt.get("effects", ()) if isinstance(row, Mapping)}
    require(changed <= inspected, "shell call changed a file that its effect inspection does not name")
    return changed
