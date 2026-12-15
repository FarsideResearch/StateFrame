"""GREENFACT.

Measured: benchmark run cut 4 (green + hidden-correct): done within 2 calls T 8/8 (done FIRST call 8/8) vs C 2/8 vs
P 3/8; premature benchmark cuts earlier run c11-c13: 0 dones in every arm (no harm), edits continued.
Lever = exact TEXT + exact POSITION: appended to the END of the LAST user message of the request
(splice op insert_after / role user / anchor_mode message_end). Rewording or moving it is a new arm and needs
its own screen. Rendered once per request ID and green revision (legacy callers without an ID deduplicate per revision):
when public tests are green on the CURRENT binding (owner's strict check), i.e. the candidate is green and unchanged since that
green.
"""
from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Mapping

# Two variants, chosen per request from what the host actually ran. FULL is the original, measured text and is
# used only when a whole-suite run is known green on the current candidate; PUBLIC (the default) claims only
# what the public check established.
GREENFACT_TEXT_FULL = ("\n\n[host] All tests pass on the current candidate. Calling done now will submit it. "
                       "Further edits will require re-running tests.")
GREENFACT_TEXT_PUBLIC = ("\n\n[host] The public check passes on the current candidate; other tests in the suite may "
                         "still fail. Calling done now will submit it. Further edits will require re-running tests.")
GREENFACT_TEXT = GREENFACT_TEXT_PUBLIC  # default variant; also the longest, so it prices the reserved suffix
GREENFACT_TEXTS = (GREENFACT_TEXT_PUBLIC, GREENFACT_TEXT_FULL)
GREENFACT_SHA256 = "385525ece9bbe18adc81b2744854c3eab8f67caaa55c1c8b9fe04a97c403a194"
GREENFACT_FULL_SHA256 = "d2c2c045587d7567948ba51f4b77fabe6580e406ebc353c7e89146119f99a6bc"
MODE_ENV = "STATEFRAME_GREENFACT"
EVENT = "done_fact_rendered"


def greenfact_suffix(content: object, extra: str = "") -> str:
    """The GREENFACT variant that ends ``content`` ("" when none does).

    ``extra`` is a caller-supplied text that also counts (checked first).
    """
    if isinstance(content, str):
        for text in ((extra,) if extra else ()) + GREENFACT_TEXTS:
            if content.endswith(text):
                return text
    return ""


def enabled() -> bool:
    return os.environ.get(MODE_ENV, "off").strip().lower() == "on"  # default OFF in the flagged release; FIVE enables via overlay


def _green_revision(runtime: object | None) -> tuple[str | None, str | None]:
    if runtime is None:
        return None, "no_runtime"
    # The turn-fact memo key can omit product_files; verify the live receipt uncached.
    from kernel_completion_owner import _green_current_uncached
    if not _green_current_uncached(runtime):
        return None, None
    from kernel_check_receipts import current_wire_revision
    revision = current_wire_revision(runtime)
    if not revision or revision == "UNKNOWN":
        return None, "no_revision"
    return revision, None


def _revision_set(runtime: object | None, journal: object | None, name: str) -> set[str] | None:
    for target in (runtime, journal):
        if target is None:
            continue
        value = getattr(target, name, None)
        if isinstance(value, set):
            return value
        try:
            value = set()
            setattr(target, name, value)
            return value
        except (AttributeError, TypeError):
            continue
    return None


def _receipt_selectors(row: object) -> list[str]:
    """Selector strings a recorded test receipt ran (``selectors``, ``selector_scope`` or ``selector``)."""
    if not isinstance(row, dict) and not hasattr(row, "get"):
        return []
    out: list[str] = []
    for key in ("selectors", "selector_scope", "selector"):
        value = row.get(key)
        if isinstance(value, str):
            out.append(value)
        elif isinstance(value, (list, tuple)):
            out.extend(str(item) for item in value)
        if out:
            break
    return out


def _is_whole_suite_selector(selector: str, root: object, declared: list[str]) -> bool:
    """True for ``.`` or a directory that contains every declared public check (never a file or node id)."""
    from pathlib import Path

    text = selector.strip()
    if "::" in text:
        return False
    if text in {"", ".", "./"}:
        return True
    if root is None or not declared:
        return False
    try:
        base = Path(root).resolve()
        target = (base / text).resolve()
        if not target.is_dir() or not target.is_relative_to(base):
            return False
        return all(
            (base / str(item).split("::", 1)[0]).resolve().is_relative_to(target) for item in declared)
    except (OSError, RuntimeError, ValueError):
        return False


def full_suite_green(runtime: object | None) -> bool:
    """True only when a whole-suite run passed, stable, on the CURRENT binding.

    The public check (the declared failing-to-passing ids) turning green says nothing about the rest of the
    suite, so a receipt for a file, a node id or a ``-k`` filter never counts.
    """
    if runtime is None:
        return False
    try:
        current = runtime.binding()  # type: ignore[attr-defined]
        receipts = list(getattr(runtime, "test_receipts", ()) or ())
        root = getattr(getattr(runtime, "owner", None), "root", None)
        declared = [str(item) for item in runtime.required_public_selectors()]  # type: ignore[attr-defined]
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False
    if not isinstance(current, Mapping) or not current:
        return False
    covered = False
    for row in receipts:
        if (not isinstance(row, Mapping) or row.get("producer") != "test_subprocess"
                or row.get("binding") != current or row.get("after_binding") != current):
            continue
        # A directory pass can omit an explicitly run test. Check every current
        # receipt before saying all passed, regardless of execution order.
        if (row.get("binding_stable") is not True or type(row.get("exit_code")) is not int
                or row["exit_code"] != 0 or row.get("execution_complete", True) is not True
                or row.get("execution_stop") is not None
                or row.get("outcome") not in (None, "PASS", "UNKNOWN")):
            return False
        if not covered:
            covered = any(_is_whole_suite_selector(item, root, declared) for item in _receipt_selectors(row))
    return covered


def select_greenfact_text(runtime: object | None) -> str:
    """The claim the host can back: the original wording only for a known-green whole suite."""
    return GREENFACT_TEXT_FULL if full_suite_green(runtime) else GREENFACT_TEXT_PUBLIC


def _emit(journal: object | None, kind: str, **fields: object) -> None:
    emit = getattr(journal, "emit", None)
    if callable(emit):
        emit(kind, producer="kernel_greenfact", dispatch=False, **fields)


def _record_skipped(
        runtime: object | None, journal: object | None, *, revision: str | None,
        reason: str, turn: object) -> None:
    seen = _revision_set(runtime, journal, "_greenfact_skipped_revisions")
    key = revision if revision is not None else f"{reason}:UNKNOWN"
    if seen is not None and key in seen:
        return
    if seen is not None:
        seen.add(key)
    fields: dict[str, object] = {"reason": reason, "turn": turn}
    if revision is not None:
        fields["revision"] = revision[:80]
    _emit(journal, "greenfact_skipped", **fields)


def maybe_append_greenfact(
        messages: object, runtime: object | None, *, journal: object | None = None,
        turn: object = None, validate: Callable[[], bool] | None = None,
        request_id: str | None = None) -> bool:
    """Append once per request/revision; calls without an ID deduplicate by revision."""
    from kernel_gate_switches import visible_refresh_enabled

    refresh_enabled = visible_refresh_enabled()
    if refresh_enabled:
        from kernel_visible_refresh import (
            append_pending_cues, cached_result, refresh as refresh_visible_checks,
        )

        prior = cached_result(runtime) if runtime is not None else None
        if prior is not None and prior.status in {"FAIL", "UNAVAILABLE"}:
            append_pending_cues(messages, runtime, request_id=request_id)
            return False
    if not enabled():
        return False
    active_journal = journal if journal is not None else getattr(runtime, "journal", None)
    if turn is None:
        turn = getattr(getattr(runtime, "owner", None), "current_step", None)
    revision, reason = _green_revision(runtime)
    if reason is not None:
        _record_skipped(
            runtime, active_journal, revision=None, reason=reason, turn=turn)
        return False
    if revision is None:
        return False

    from kernel_done_deferral import has_open_reds

    if has_open_reds(runtime):
        _record_skipped(runtime, active_journal, revision=revision, reason="open_witness_reds", turn=turn)
        return False

    if refresh_enabled:
        current_check = refresh_visible_checks(runtime)
        if current_check.status not in {"PASS", "NO_CHECKS"}:
            append_pending_cues(messages, runtime, request_id=request_id)
            return False

    from kernel_spec_done import project_completion

    extra_gate = project_completion(runtime)
    if extra_gate is not None:
        _record_skipped(runtime, active_journal, revision=revision, reason=extra_gate.outcome, turn=turn)
        return False

    event_fields: dict[str, object] = {"revision": revision[:80], "turn": turn}
    if isinstance(request_id, str) and request_id:
        event_fields["request_id"] = request_id
    _emit(active_journal, "greenfact_green_now", **event_fields)
    rendered_name = (
        "_greenfact_rendered_request_revisions"
        if isinstance(request_id, str) and request_id else
        "_greenfact_rendered_revisions"
    )
    rendered = _revision_set(runtime, active_journal, rendered_name)
    if rendered is None:
        _record_skipped(
            runtime, active_journal, revision=revision,
            reason="render_state_unavailable", turn=turn)
        return False
    render_key = (
        f"{revision}\0{request_id}"
        if rendered_name == "_greenfact_rendered_request_revisions"
        else revision
    )
    if render_key in rendered:
        return False
    if not isinstance(messages, list):
        _record_skipped(
            runtime, active_journal, revision=revision,
            reason="no_user_message", turn=turn)
        return False
    user_indexes = [
        index for index, message in enumerate(messages)
        if isinstance(message, dict) and message.get("role") == "user"
    ]
    if not user_indexes:
        _record_skipped(
            runtime, active_journal, revision=revision,
            reason="no_user_message", turn=turn)
        return False
    last = messages[user_indexes[-1]]
    content = last.get("content")
    if not isinstance(content, str):
        _record_skipped(
            runtime, active_journal, revision=revision,
            reason="non_string_content", turn=turn)
        return False

    text = select_greenfact_text(runtime)
    present = greenfact_suffix(content)
    already_present = present == text
    if not already_present:
        # A reserved placeholder of the other variant is swapped for the right claim.
        base = content[:-len(present)] if present else content
        last["content"] = base + text
        if validate is not None:
            try:
                accepted = validate()
            except Exception:
                last["content"] = content
                raise
            if not accepted:
                last["content"] = content
                _record_skipped(
                    runtime, active_journal, revision=revision,
                    reason="context_capacity", turn=turn)
                return False
    rendered.add(render_key)
    rendered_fields = dict(event_fields)
    rendered_fields["already_present"] = already_present
    _emit(active_journal, EVENT, **rendered_fields)
    return not already_present


assert hashlib.sha256(GREENFACT_TEXT_PUBLIC.encode("utf-8")).hexdigest() == GREENFACT_SHA256
assert hashlib.sha256(GREENFACT_TEXT_FULL.encode("utf-8")).hexdigest() == GREENFACT_FULL_SHA256

__all__ = ["GREENFACT_TEXT", "GREENFACT_TEXT_PUBLIC", "GREENFACT_TEXT_FULL", "GREENFACT_TEXTS", "GREENFACT_SHA256",
           "GREENFACT_FULL_SHA256", "greenfact_suffix", "full_suite_green", "select_greenfact_text", "EVENT", "MODE_ENV", "enabled", "maybe_append_greenfact"]
