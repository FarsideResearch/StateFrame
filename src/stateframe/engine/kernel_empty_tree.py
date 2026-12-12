"""Rows for new work in an empty tree: no product files, no target, whole-workspace scope.

task_row builds such a row (entry path "") when the workspace has no product file and the
brief names no path. Unlike an empty discovery scope it may create files anywhere the
product-path rules admit, so engine sites that require a resolved target treat it as
targetless instead of failing.
"""
from __future__ import annotations

from collections.abc import Mapping

TARGETLESS = "empty_tree"


def is_empty_tree_row(row: object) -> bool:
    if not isinstance(row, Mapping):
        return False
    files = row.get("files")
    entry = row.get("entry")
    # A discovery row (read-only empty scope, or its opt-in widening) keeps its own handling.
    return (row.get("tier") == "USER-REPO" and row.get("scoped_edits") is False
            and row.get("scope_source") != "discovery"
            and isinstance(files, Mapping) and not files
            and (not isinstance(entry, Mapping) or not entry.get("path")))


__all__ = ["TARGETLESS", "is_empty_tree_row"]
