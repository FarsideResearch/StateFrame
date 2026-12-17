"""Independent whole-file edits survive a rejected sibling in one tool-call batch.

A model send can carry several tool calls. When one edit is not applied, the old
rule discarded every later call, even edits to unrelated files. With
``STATEFRAME_BATCH_INDEPENDENT_EDITS=on`` a later call keeps running only when it
is *provably a different file* that the rejected call is not referenced from:

* an edit or create whose real workspace path differs from every rejected edit
  (symlinks resolved, ``.``/``..`` collapsed, NFC and case folded, same inode
  counts as same) and whose own text never mentions a rejected target (its path,
  dotted module name, file name or bare module name), or
* a read-only lookup.

Independence is a conservative approximation, not a proof. A kept edit can still
lean on something the rejected edit would have added in a way this check cannot
see (a generated name, a string-built import). Everything uncertain is held:
a second edit of a rejected file, an edit that mentions a rejected file, check
runs, ``done``, shell, moves, deletes, unknown tools and anything whose target
cannot be resolved. Held calls receive a receipt naming the action, its target
and the earlier call that failed. Anchors and base content of kept calls are
still checked by the normal dispatcher. With the switch off nothing here runs.

Result codes: an edit that settles as ``NO_OP`` changed nothing and is a
completed success (the receipt says APPLIED, the engine's result class is
``settled_applied``), so it is not a rejection and never holds its siblings.
Only results whose receipt status is not APPLIED reject.
"""
from __future__ import annotations

import json
import os
import posixpath
import re
import unicodedata

SWITCH = "STATEFRAME_BATCH_INDEPENDENT_EDITS"
HELD_EVENT = "native_batch_calls_held"
# Edit tools whose single target is the string ``path`` argument.
FILE_EDIT_TOOLS = frozenset({"edit", "str_replace", "file_create", "insert_before"})
_MAX_DETAIL_CHARS = 120
NO_TARGET = "(no target)"


def enabled() -> bool:
    """Only the exact value "on" enables continued batches; anything else keeps the old stop."""
    return os.environ.get(SWITCH, "off") == "on"


def normalize_path(value: object) -> str | None:
    """Workspace-relative POSIX form, or None when the target cannot be proven."""
    if not isinstance(value, str) or not value or "\x00" in value or "\\" in value:
        return None
    path = posixpath.normpath(value)
    if path in {".", ".."} or path.startswith(("/", "../")):
        return None
    return path


def call_parts(call: object) -> tuple[str, dict | None]:
    """Return the tool name and its decoded argument object (None when undecodable)."""
    function = call.get("function") if isinstance(call, dict) else None
    function = function if isinstance(function, dict) else {}
    name = function.get("name")
    name = name if isinstance(name, str) and name else "unknown"
    try:
        arguments = json.loads(function.get("arguments", "{}"))
    except (TypeError, ValueError, RecursionError):
        return name, None
    return name, arguments if isinstance(arguments, dict) else None


def edit_path(name: str, arguments: dict | None) -> str | None:
    """The dispatcher's single-file path spelling, with symlink traversal left intact."""
    if name not in FILE_EDIT_TOOLS or arguments is None:
        return None
    if name == "str_replace" and isinstance(arguments.get("edits"), list):
        return None  # The batch rail ignores the scalar path.
    value = arguments.get("path")
    if not isinstance(value, str):
        return None
    path = value.strip()
    if name != "file_create":
        path = path.strip("`'\"")  # The edit rail accepts display quoting around paths.
    return path if normalize_path(path) is not None else None


def target_label(call: object) -> str:
    """Target for receipts: the path argument as written, or a marker."""
    _name, arguments = call_parts(call)
    for key in ("path", "target", "selector"):
        value = arguments.get(key) if arguments else None
        if isinstance(value, str) and value.strip():
            return one_line(value, 160)
    return NO_TARGET


def one_line(text: object, limit: int = _MAX_DETAIL_CHARS) -> str:
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 3].rstrip() + "..."


def workspace_root(runtime: object) -> str | None:
    """The retained workspace directory of a runtime, when it exposes one as a path."""
    owner = getattr(runtime, "owner", None)
    root = getattr(owner, "root", None)
    return os.fspath(root) if isinstance(root, (str, os.PathLike)) else None


def _resolved_path(path: str, root: str | None) -> str | None:
    """Resolve a validated path under the workspace, allowing new targets."""
    if root is None:
        return normalize_path(path)
    try:
        base = os.path.realpath(root, strict=True)
        target = os.path.join(base, path)
        try:
            resolved = os.path.realpath(target, strict=True)
        except FileNotFoundError:
            # Resolve all existing parents strictly. Only a plain missing suffix
            # can be a new file. A dangling link or later ".." is ambiguous.
            parent = base
            parts = path.split("/")
            for index, part in enumerate(parts):
                child = os.path.join(parent, part)
                try:
                    os.lstat(child)
                except FileNotFoundError:
                    suffix = parts[index:]
                    if ".." in suffix:
                        return None
                    resolved = os.path.join(os.path.realpath(parent, strict=True), *suffix)
                    break
                parent = child
            else:
                return None
        inside = os.path.relpath(resolved, base)
    except (OSError, ValueError):
        return None
    if inside in {".", ".."} or inside.startswith(".." + os.sep) or os.path.isabs(inside):
        return None
    return inside.replace(os.sep, "/")


def path_key(value: object) -> str | None:
    """Compare workspace paths after collapsing dot segments, NFC and case folding."""
    relative = normalize_path(value)
    if relative is None:
        return None
    folded = unicodedata.normalize("NFC", relative).casefold()
    return unicodedata.normalize("NFC", folded)


def same_inode(root: str | None, left: str | None, right: str | None) -> bool:
    """True when two existing workspace paths are one file (hard link, case-insensitive disk)."""
    if root is None or left is None or right is None:
        return False
    try:
        return os.path.samefile(os.path.join(root, left), os.path.join(root, right))
    except (OSError, ValueError):
        return False


def reference_tokens(path: str) -> tuple[str, ...]:
    """Spellings by which another file can name ``path``: path, dotted module, file name, bare name."""
    folded = unicodedata.normalize("NFC", path).casefold()
    parent, _sep, name = folded.rpartition("/")
    stem = name.rsplit(".", 1)[0] if "." in name else name
    tokens = {folded, name, stem}
    dotted = (parent.replace("/", ".") + "." if parent else "") + stem
    tokens.add(dotted)
    if stem in {"__init__", "index", "mod"} and parent:
        # A package or directory entry file is named by its directory.
        tokens.add(parent.rsplit("/", 1)[-1])
        tokens.add(parent.replace("/", "."))
    if stem == "__init__" and parent:
        # Nothing imports "__init__" itself, and every class mentions it.
        tokens.discard("__init__")
        tokens.discard(dotted)
    return tuple(sorted(token for token in tokens if token))


def _strings(value: object, depth: int = 0) -> list[str]:
    if isinstance(value, str):
        return [value]
    if depth > 4:
        return []
    if isinstance(value, dict):
        return [text for item in value.values() for text in _strings(item, depth + 1)]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _strings(item, depth + 1)]
    return []


def mentions(arguments: object, tokens: tuple[str, ...]) -> bool:
    """True when any text of a call names a rejected file (whole-word match, case folded)."""
    text = unicodedata.normalize("NFC", "\n".join(_strings(arguments))).casefold()
    return any(re.search(rf"(?<!\w){re.escape(token)}(?!\w)", text) for token in tokens)


def failed_edit_row(call: object, reason: object, number: int, root: str | None = None) -> dict:
    """Facts about one rejected edit, kept for the rest of its batch."""
    name, arguments = call_parts(call)
    path = edit_path(name, arguments)
    resolved = _resolved_path(path, root) if path is not None else None
    spellings = {normalize_path(path), resolved} if resolved is not None else set()
    tokens = {token for spelling in spellings if spelling for token in reference_tokens(spelling)}
    return {"number": number, "tool": name, "path": path if resolved is not None else None,
            "key": path_key(resolved), "tokens": tuple(sorted(tokens)),
            "label": target_label(call), "reason": one_line(reason)}


def classify(call: object, rejected: list[dict], *, read_only: frozenset[str],
             root: str | None = None) -> tuple[bool, str, dict]:
    """Return (run_now, why_not, blocking_row) for one queued call.

    ``rejected`` holds every rejected edit or create of this batch (never empty). A
    call survives only when its tool, real target and text show it is another file
    that does not mention any of them. Anything unsure is held.
    """
    name, arguments = call_parts(call)
    if name in read_only:
        return True, "", rejected[0]
    if name not in FILE_EDIT_TOOLS:
        return False, "this call may depend on it", rejected[0]
    target = edit_path(name, arguments)
    resolved = _resolved_path(target, root) if target is not None else None
    key = path_key(resolved)
    if target is None or key is None:
        return False, "the target of this call could not be determined", rejected[0]
    for row in rejected:
        if row["path"] is None:
            return False, row.get("unproven", "the target of that edit could not be determined"), row
    lexical_key = path_key(target)
    for row in rejected:
        if row["key"] == key or path_key(row["path"]) == lexical_key or same_inode(root, row["path"], target):
            return False, "this call edits the same file", row
    for row in rejected:
        if mentions(arguments, row["tokens"]):
            return False, "this call refers to the file that edit was meant to change", row
    return True, "", rejected[0]


def held_reason(why: str, blocker: dict, *, cause: bool = True) -> str:
    """Why a call was held: the rejected call (tool, target, cause) and the dependency."""
    detail = f" [{blocker['reason']}]" if cause and blocker["reason"] else ""
    return (f"call {blocker['number']} ({blocker['tool']} {blocker['label']}) was not applied"
            f"{detail}; {why}")


def held_message(call: object, reason: str) -> str:
    """Tool-result text for a held call: the action and target, the reason, the way forward."""
    name, _arguments = call_parts(call)
    label = target_label(call)
    action = name if label == NO_TARGET else f"{name} {label}"
    return f"{action} was not run: {reason}. Re-issue this call once that edit is resolved."
