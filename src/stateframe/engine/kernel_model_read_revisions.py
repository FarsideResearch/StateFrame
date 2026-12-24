"""Track source revisions the model received and guard edits of files that changed since.

Replacing a whole file or definition needs the revision the model read: anything else would
delete a change it never saw. An exact text edit replaces only the text it names, so it applies
to a changed file when that text occurs exactly once there."""
from __future__ import annotations

import hashlib
import re
from os.path import commonprefix
from pathlib import Path
from typing import Mapping


_REVISION = re.compile(r"sha256:[0-9a-f]{64}\Z")
CHANGED = "changed since your last read"
_PLACE_CONTEXT = 3
_PLACE_LINES = 40
_PLACE_CHARS = 4000


def revision_of(source: bytes) -> str:
    return "sha256:" + hashlib.sha256(source).hexdigest()


def workspace_path(root: str | Path, path: str | Path) -> str | None:
    """Return a canonical workspace-relative path for an already-resolved target."""
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except (OSError, RuntimeError, ValueError):
        return None


def _edited_place(source: bytes, start: int, width: int) -> str:
    """Current text of the edited lines with a few lines around them, within a fixed size."""
    lines = source.split(b"\n")
    if lines and not lines[-1]:
        lines.pop()
    if not lines:
        return "The file is now empty."
    first = min(source.count(b"\n", 0, start), len(lines) - 1)
    last = min(source.count(b"\n", 0, start + max(width - 1, 0)), len(lines) - 1)
    low, high = max(0, first - _PLACE_CONTEXT), min(len(lines), last + 1 + _PLACE_CONTEXT)
    shown = lines[low:high]
    if len(shown) > _PLACE_LINES:
        shown = shown[:_PLACE_LINES]
    text = b"\n".join(shown).decode("utf-8", errors="replace")
    label = f"Current lines {low + 1}-{low + len(shown)}, with the edited place"
    if len(text) > _PLACE_CHARS:
        text, label = text[:_PLACE_CHARS], label + " (cut short)"
    elif low + len(shown) < high:
        label += " (cut short)"
    return f"{label}:\n{text}"


def refusal_for_revision(*, relative_path: str, expected_revision: str,
                         current_source: bytes | None, operation: str,
                         current_missing: bool = False) -> str:
    """Render the ordinary tool refusal for a known stale or unverifiable source."""
    current_revision = ("missing" if current_missing else
                        revision_of(current_source) if current_source is not None else
                        "unavailable")
    if current_revision == expected_revision:
        return ""
    if current_revision == "unavailable":
        detail = "the current revision could not be verified"
    elif current_revision == "missing":
        detail = "the file is missing"
    else:
        detail = f"the current revision is {current_revision}"
    return (f"{operation} REJECTED: {relative_path} {CHANGED}; {detail}. "
            f"Re-read it with `read {relative_path}` and retry. Nothing was changed.")


class ModelReadRevisionLedger:
    """Per-run path revisions returned by successful, model-visible reads."""

    def __init__(self, values: Mapping[str, str] | None = None) -> None:
        self._revisions: dict[str, str] = {}
        for path, revision in (values or {}).items():
            self.record(str(path), str(revision))
        # Files changed since the read whose next exact edit is admitted, with their bytes before it.
        self._admitted: dict[str, bytes] = {}

    def record(self, relative_path: str, revision: str) -> None:
        normalized = Path(relative_path)
        if (not relative_path or normalized.is_absolute() or ".." in normalized.parts
                or normalized.as_posix() != relative_path or not _REVISION.fullmatch(revision)):
            return
        self._revisions[relative_path] = revision

    def expected_for(self, root: str | Path, path: str | Path) -> str | None:
        relative = workspace_path(root, path)
        return self._revisions.get(relative) if relative is not None else None

    def observe_read(self, root: str | Path, path: str | Path, revision: object) -> None:
        relative = workspace_path(root, path)
        if relative is not None and isinstance(revision, str):
            self._admitted.pop(relative, None)
            self.record(relative, revision)

    def observe_applied(self, root: str | Path, path: str | Path,
                        current_source: bytes) -> None:
        """Advance the model's known revision after its own edit was reported applied.

        An exact edit of a changed file does not advance it: the model still has not read the
        outside change, so replacing the whole file stays refused until it does.
        """
        relative = workspace_path(root, path)
        if relative is not None and self._admitted.pop(relative, None) is None:
            self.record(relative, revision_of(current_source))

    def snapshot(self) -> dict[str, str]:
        """Return the JSON-safe task state used by resumable runs."""
        return dict(self._revisions)

    def exact_edit_refusal(self, root: str | Path, path: str | Path, *, operation: str,
                           old_text: str, current_source: bytes | None = None) -> str | None:
        """Refuse an exact edit of a changed file unless its old text occurs there exactly once.

        A missing file is left to the edit tool, which says so; reading it again cannot succeed.
        """
        relative = workspace_path(root, path)
        expected = self._revisions.get(relative) if relative is not None else None
        if expected is None or relative is None:
            return None
        self._admitted.pop(relative, None)
        if not old_text:
            return None
        if current_source is None:
            try:
                from kernel_scope_widen_guard import read as guarded_read
                current_source = guarded_read(Path(path))
            except FileNotFoundError:
                return None
            except (OSError, ValueError):
                return self.refusal(root, path, operation=operation)
        if revision_of(current_source) == expected:
            return None
        from kernel_exact_match import count_exact_matches
        wanted = old_text.encode("utf-8", errors="surrogatepass")
        count = count_exact_matches(current_source, wanted)
        if count == 1:
            self._admitted[relative] = current_source
            return None
        problem = ("old_str not found in the current file. Copy the exact current text" if count == 0
                   else f"old_str matches {count} places in the current file. Include more surrounding "
                        "lines so it is unique")
        return (f"{operation} REJECTED: {relative} {CHANGED}; {problem}, or re-read it with "
                f"`read {relative}`, and retry. Nothing was changed.")

    def admit_bound_edit(self, root: str | Path, path: str | Path, source: bytes) -> None:
        """Remember the source of an exact edit that is bound to the current revision by a handle."""
        relative = workspace_path(root, path)
        if relative is None:
            return
        self._admitted.pop(relative, None)
        if self._revisions.get(relative) not in (None, revision_of(source)):
            self._admitted[relative] = source

    def applied_note(self, root: str | Path, path: str | Path, current_source: bytes) -> str:
        """Reply text for an exact edit that was applied to a changed file, else an empty string."""
        relative = workspace_path(root, path)
        before = self._admitted.get(relative) if relative is not None else None
        if before is None:
            return ""
        start = len(commonprefix((before, current_source)))
        kept = len(commonprefix((before[start:][::-1], current_source[start:][::-1])))
        return (f"{relative} had {CHANGED}. The edit was applied to the file as it is now. "
                "Read it again before you rely on any other part of it. "
                + _edited_place(current_source, start, len(current_source) - start - kept))

    def refusal(self, root: str | Path, path: str | Path, *, operation: str,
                current_source: bytes | None = None) -> str | None:
        relative = workspace_path(root, path)
        expected = self._revisions.get(relative) if relative is not None else None
        if expected is None or relative is None:
            return None
        self._admitted.pop(relative, None)
        if current_source is None:
            try:
                from kernel_scope_widen_guard import read as guarded_read
                current_source = guarded_read(Path(path))
            except FileNotFoundError:
                return refusal_for_revision(
                    relative_path=relative, expected_revision=expected,
                    current_source=None, current_missing=True, operation=operation,
                )
            except (OSError, ValueError):
                return refusal_for_revision(
                    relative_path=relative, expected_revision=expected,
                    current_source=None, operation=operation,
                )
        message = refusal_for_revision(
            relative_path=relative, expected_revision=expected,
            current_source=current_source, operation=operation,
        )
        return message or None


__all__ = ["CHANGED", "ModelReadRevisionLedger", "refusal_for_revision", "revision_of", "workspace_path"]
