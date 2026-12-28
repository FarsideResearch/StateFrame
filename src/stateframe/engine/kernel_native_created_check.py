"""An exact final edit of a test created by the same worker.

The normal test protection, step admission and collection checks still run.
The journal stores only the narrow additional source proof for this batch.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from kernel_file_digest_memo import Signature, stat_signature

Ownership = dict[str, tuple[str, Signature]]


def _test_path(name: object) -> bool:
    if not isinstance(name, str) or not 0 < len(name) <= 512:
        return False
    path = PurePosixPath(name)
    return (
        path.as_posix() == name
        and not path.is_absolute()
        and "\\" not in name
        and name.isprintable()
        and not any(p.startswith((".", "-")) for p in path.parts)
        and path.suffix == ".py"
        and (path.name.startswith("test_") or path.name.endswith("_test.py"))
    )


def _eligible_path(runtime, name):
    """Recognize only unprotected paths absent from the solver's original view."""
    if not _test_path(name) or getattr(runtime, "_unit_policy", None) is not None:
        return None
    owner = runtime.owner
    row = owner.task_row
    if (row.get("tier") != "USER-REPO" or row.get("scope_source") == "discovery"
            or row.get("task_file_scope") or row.get("runner_kind", "pytest") != "pytest"
            or row.get("protect_tests", "all") != "all"):
        return None
    root = Path(owner.root)
    path = root / name
    parent = runtime._row_role_parent_binding
    if (not root.is_absolute() or not parent["product_files"]
            or name in parent["product_files"] or name in parent["harness_files"]
            or name in runtime._row_role_parent_tests or name in row["files"]
            or path in runtime.protected_tests
            or any(name in row.get(k, ()) for k in (
                "protected_test_paths", "test_file_paths", "public_tests",
                "public_check_paths", "original_test_hashes", "original_test_paths"))):
        return None
    return root, path


def _signature(root: Path, path: Path, ref: object) -> Signature | None:
    """Bind a small ordinary source file to both its bytes and its current identity."""
    if path.resolve(strict=True) != path or not isinstance(ref, str):
        return None
    from kernel_scope_widen_guard import _parent

    with _parent(root, path.relative_to(root).as_posix()) as (parent, name):
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as source:
            before = os.fstat(fd)
            limit = 1024 * 1024
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > limit:
                return None
            data = source.read(limit + 1)
            signature = stat_signature(before)
            after = path.lstat()
            if (len(data) != before.st_size or after.st_nlink != 1
                    or signature != stat_signature(os.fstat(fd))
                    or signature != stat_signature(after)
                    or path.resolve(strict=True) != path
                    or ref != "sha256:" + hashlib.sha256(data).hexdigest()):
                return None
            return signature


def record_file_effect(runtime, ownership: Ownership, call, record) -> str | None:
    """Track successful native creation and explicit native replacements only."""
    try:
        fn = call["function"]
        if fn["name"] not in {"file_create", "str_replace"} or record["result"] != "APPLIED":
            return None
        args = json.loads(fn["arguments"])
        target = args["path"]
        eligible = _eligible_path(runtime, target)
        if eligible is None:
            return None
        root, path = eligible
        before, after = record["before_binding"], record["after_binding"]
        if target in before["product_files"] or target in after["product_files"]:
            return None
        old_ref = before["harness_files"].get(target)
        if fn["name"] == "file_create":
            ownership.pop(target, None)
            if old_ref is not None:
                return None
        else:
            prior = ownership.pop(target, None)
            if prior is None or prior[0] != old_ref:
                return None
        ref = after["harness_files"][target]
        signature = _signature(root, path, ref)
        if signature is not None:
            ownership[target] = (ref, signature)
            if fn["name"] == "file_create":
                return target
    except (AttributeError, ValueError, KeyError, TypeError, OSError, RuntimeError):
        return None
    return None


def attest(runtime, ownership: Ownership, created, calls, binding) -> dict:
    """Record a source proof only for a solver-created test with live identity."""
    if not ownership or not created or len(calls) != 2 or not isinstance(binding, Mapping):
        return {}
    try:
        first, last = (call["function"] for call in calls)
        if first["name"] not in {"str_replace", "edit"} or last["name"] != "str_replace":
            return {}
        target = json.loads(last["arguments"])["path"]
        eligible = _eligible_path(runtime, target)
        if eligible is None or target in binding["product_files"]:
            return {}
        root, path = eligible
        ref, expected = ownership[target]
        if (str(path) not in created or binding["harness_files"].get(target) != ref
                or _signature(root, path, ref) != expected):
            return {}
        return {"created_check": {"path": target, "revision": ref}}
    except (AttributeError, ValueError, KeyError, TypeError, OSError, RuntimeError):
        return {}


def forget_stale_ownership(runtime, ownership: Ownership, call) -> str | None:
    """Before a native exact edit, revoke ownership if its preimage changed."""
    try:
        if call["function"]["name"] != "str_replace":
            return None
        target = json.loads(call["function"]["arguments"])["path"]
        evidence = ownership.get(target)
    except (ValueError, KeyError, TypeError, RecursionError):
        return None
    if evidence is None:
        return None
    try:
        eligible = _eligible_path(runtime, target)
        if eligible is not None:
            root, path = eligible
            ref, signature = evidence
            if _signature(root, path, ref) == signature:
                return None
    except (AttributeError, ValueError, KeyError, TypeError, OSError, RuntimeError):
        pass
    del ownership[target]
    return target


def verify_final(batch, payload, expected, index, names, args, *, final_delivery):
    """Require exact visible replacement bytes. No inherited or stale authority."""
    from kernel_exact_match import unique_exact_match
    from kernel_native_prefix import delivered_source, require

    claim = batch.get("created_check")
    if claim is None:
        return False
    require(isinstance(claim, dict) and index == 1 and len(batch["calls"]) == 2
            and names in (["str_replace", "str_replace"], ["edit", "str_replace"])
            and final_delivery is True, "not a terminal created check edit")
    path = args[1].get("path")
    origin = batch["origin_binding"]
    first = args[0].get("path")
    ref = origin.get("harness_files", {}).get(path) if _test_path(path) else None
    require(isinstance(ref, str) and claim == {"path": path, "revision": ref}
            and expected.get("harness_files", {}).get(path) == ref
            and path not in origin["product_files"] and path not in expected["product_files"]
            and isinstance(first, str) and first in origin["product_files"]
            and first in expected["product_files"]
            and expected["product_files"][first] != origin["product_files"][first],
            "unverified created check target")
    source = delivered_source(payload["messages"], path, ref)
    require("sha256:" + hashlib.sha256(source.encode()).hexdigest() == ref,
            "created check source changed")
    old, new = args[1].get("old_str"), args[1].get("new_str")
    require(isinstance(old, str) and bool(old) and isinstance(new, str) and new != old
            and unique_exact_match(source, old), "created check edit is stale or ambiguous")
    return True
