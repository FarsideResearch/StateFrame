"""First-green disclosure and bounded progress bookkeeping for the earlier run frame.

The first-green policy is separate from the older green-lock text and done
arbiter. Witness execution uses the same volatile disclosure surface with its
own switch.
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from kernel_edit_tool_names import PROTOCOL_EDIT_TOOL_NAMES

if TYPE_CHECKING:
    from kernel_witness_execution import WitnessVerdict

_WitnessRed = tuple["WitnessVerdict", str]

MODE_ENV = "STATEFRAME_FIRST_GREEN_DISCLOSURE"
DISCLOSURE_PREFIX = "GREEN LOCK / open counterexamples disclosure:"
IDENTICAL_RERUN_PREFIX = "[first-green-disclosure] REFUSED_IDENTICAL_GREEN_RERUN:"
ACTION_HINT = (
    "make a real source edit, read a file not read since the challenge, "
    "or run a new probe before done"
)
_EDIT_KINDS = frozenset({
    "edit", "str_replace", "file_create", "replace_module", "write", "replace",
    *PROTOCOL_EDIT_TOOL_NAMES,
})
_READ_KINDS = frozenset({"read", "grep", "find", "search"})
_PROBE_KINDS = frozenset({"probe", "predict"})
_REFUSED_RESULTS = frozenset({"REFUSED", "REFUSED_PREDISPATCH", "ERROR", "FAILED", "FAIL", "STAGED"})  # M3
_READ_SUCCESS_RESULTS = frozenset({
    "OK", "READ", "READ_OK", "OBSERVED", "HOST_OBSERVED_READ",
    "RECALLED", "RECALLED_EVIDENCE",
})
_PROBE_SUCCESS_RESULTS = frozenset({
    "HOST_OBSERVED", "PROBED", "COMPLETED", "SUCCESS", "OK",
})
_GREEN_RESULTS = frozenset({"PASS", "PASSED", "GREEN", "SUCCESS", "OK", "CERTIFIED"})


def mode(environ: Mapping[str, str] | None = None) -> str:
    source = os.environ if environ is None else environ
    value = (source.get(MODE_ENV, "off") or "off").strip().lower()
    if value not in {"off", "on"}:
        raise ValueError(f"{MODE_ENV} must be off or on")
    return value


def enabled(runtime: object | None = None) -> bool:
    configured = getattr(runtime, "stateframe_first_green_disclosure_mode", None)
    return (configured == "on") if configured is not None else mode() == "on"


def wire_enabled() -> bool:
    return os.environ.get("STATEFRAME_FIRST_GREEN_DISCLOSURE_WIRE", "off").strip().lower() == "on"


def _product_changed_from_parent(runtime: object, *, reason: str,
                                 record_suppression: bool = False) -> bool:
    from kernel_green_lock import (
        note_unchanged_parent_green_suppressed,
        product_revision_change_from_parent,
    )
    changed, _revision, _comparison = product_revision_change_from_parent(runtime)
    from kernel_green_lock import PROVEN_PARENT_UNCHANGED as _PROVEN_UNCHANGED
    changed = changed or _comparison not in _PROVEN_UNCHANGED  # unknown parent identity is not "unchanged"
    if not changed and record_suppression:
        note_unchanged_parent_green_suppressed(runtime, reason=reason)
    return changed


def begin_challenge(runtime: object, revision: object) -> None:
    """Start a new done-challenge episode and forget pre-challenge actions."""
    if not enabled(runtime):
        return
    if not _product_changed_from_parent(
            runtime, reason="first_green_disclosure_challenge", record_suppression=True):
        return
    from kernel_green_lock import current_public_verdict_is_green
    if not current_public_verdict_is_green(runtime):
        return
    runtime._fgd_challenge_revision = str(revision)
    runtime._fgd_progress = False
    runtime._fgd_read_paths = set()
    runtime._fgd_probe_fingerprints = set()
    runtime._fgd_identical_reruns = {}


def progress_since_challenge(runtime: object) -> bool:
    return (bool(getattr(runtime, "_fgd_progress", False))
            if enabled(runtime) and _product_changed_from_parent(
                runtime, reason="first_green_disclosure_progress") else False)


def note_action(runtime: object, receipt: object, material: object = "") -> bool:
    """Record only non-redundant actions completed after the challenge.

    A passing test is deliberately not progress.  Reads and probes are keyed
    so that a repeated read/probe cannot satisfy the override accidentally.
    """
    if not enabled(runtime) or getattr(runtime, "_fgd_challenge_revision", None) is None:
        return False
    if not _product_changed_from_parent(runtime, reason="first_green_disclosure_action"):
        return False
    row = _mapping(receipt)
    kind = str(row.get("kind", row.get("tool", ""))).strip().lower()
    result = str(row.get("result_class", row.get("status", ""))).strip().upper()
    if result in _REFUSED_RESULTS:
        return False
    changed = row.get("changed", True)
    if changed is False:
        return False

    if kind in _EDIT_KINDS and result == "APPLIED":
        path = _path_from(row, material)
        if path and _is_product_path(path):
            runtime._fgd_progress = True
            getattr(runtime, "_fgd_identical_reruns", {}).clear()
            _emit(runtime, "first_green_disclosure_progress", action="edit", path=path)
            return True
        return False

    if kind in _READ_KINDS and result in _READ_SUCCESS_RESULTS:
        # A model-facing command line is not read evidence.  Only the
        # executor's resolved target_path or a host-produced read_evidence
        # path can establish that a file was actually read.
        path = _read_evidence_path(row)
        if not path:
            return False
        paths = getattr(runtime, "_fgd_read_paths", None)
        if paths is None:
            paths = set()
            runtime._fgd_read_paths = paths
        if path in paths:
            return False
        paths.add(path)
        runtime._fgd_progress = True
        getattr(runtime, "_fgd_identical_reruns", {}).clear()
        _emit(runtime, "first_green_disclosure_progress", action="read", path=path)
        return True

    if kind in _PROBE_KINDS and result in _PROBE_SUCCESS_RESULTS:
        fingerprint = _probe_fingerprint(row, material)
        fingerprints = getattr(runtime, "_fgd_probe_fingerprints", None)
        if fingerprints is None:
            fingerprints = set()
            runtime._fgd_probe_fingerprints = fingerprints
        if fingerprint in fingerprints:
            return False
        fingerprints.add(fingerprint)
        runtime._fgd_progress = True
        getattr(runtime, "_fgd_identical_reruns", {}).clear()
        _emit(runtime, "first_green_disclosure_progress", action="probe",
              fingerprint=fingerprint)
        return True
    return False


def decorate_test_result(runtime: object, observation: object,
                         frame: Mapping[str, object] | None = None) -> str:
    """Attach the disclosure to the first green result for a product revision."""
    text = str(observation)
    if not enabled(runtime) or not _is_green(observation):
        return text
    from kernel_green_lock import product_revision_change_from_parent
    changed, _current_revision, comparison = product_revision_change_from_parent(runtime)
    from kernel_green_lock import PROVEN_PARENT_UNCHANGED as _PROVEN_UNCHANGED
    changed = changed or comparison not in _PROVEN_UNCHANGED  # unknown parent identity is not "unchanged"
    if not changed:
        _product_changed_from_parent(
            runtime, reason="first_green_disclosure", record_suppression=True)
        if comparison in ("product_file_digests_match_parent", "product_revision_matches_parent"):
            fact = ("public checks already pass on the parent revision; "
                    "they do not prove the ticket.")
        else:
            fact = ("public checks are GREEN, but a changed product revision is not established; "
                    "they do not prove the ticket.")
        return text + ("\n" if text else "") + fact
    revision = _product_revision(runtime, frame)
    key = str(revision)
    seen = getattr(runtime, "_fgd_disclosed_revisions", None)
    if seen is None:
        seen = set()
        runtime._fgd_disclosed_revisions = seen
    if DISCLOSURE_PREFIX in text:
        seen.add(key)
        return text
    if key in seen:
        return text
    seen.add(key)
    identifiers = open_counterexample_ids(runtime, frame)
    live_ce = getattr(runtime, "stateframe_live_ce_challenge_mode", "off") == "on"
    rows, error = [], None
    if live_ce:
        # earlier run: the done challenge must act on exactly what was disclosed for this revision.
        # The open set is frame-scoped (readiness snapshot), so capture it HERE, where the
        # frame exists; at done time there is no frame and the recomputed set was empty
        # (smokefull-330-reviewer: 5 IDs disclosed, done naturally accepted).
        try:
            rows = _disclosed_rows(runtime, frame, identifiers)
        except Exception as exc:  # noqa: BLE001 - witness capture must never break a test result
            error = type(exc).__name__
    body = _disclosure_body(identifiers, rows) if live_ce else None
    if body is None:
        rendered = json.dumps(list(identifiers), ensure_ascii=False, separators=(",", ":"))
        body = f"open counterexamples {rendered}"
    post_green_notice = getattr(runtime, "stateframe_post_green_work_menu_mode", "off") == "on"
    if post_green_notice:
        # STATEFRAME_POST_GREEN_WORK_MENU rule 3: never a bare PASSED.
        from kernel_post_green_menu import green_notice_head
        line = (f"{DISCLOSURE_PREFIX} {green_notice_head(runtime)} at revision {json.dumps(key)}; "
                f"{body}. If one remains, {ACTION_HINT}.")
    else:
        line = (f"{DISCLOSURE_PREFIX} first green for revision {json.dumps(key)}; "
                f"{body}. If one remains, {ACTION_HINT}.")
    _emit(runtime, "first_green_disclosure", revision=key,
          counterexample_ids=list(identifiers))
    # earlier run (F4 x first-green, smokefull-319-reviewer): the first green is usually the host's
    # automatic post-edit verification, whose synthetic call/result pair F4 never renders, so
    # the decorated text alone never reached the model.  Keep the disclosure as revision-bound
    # state for presentations that must show it (current_disclosure()).
    runtime._fgd_last_disclosure = {"revision": key, "text": line}
    if post_green_notice:
        # re-rendered live by current_disclosure(): the open-clause count must stay current
        runtime._fgd_last_disclosure["tail"] = f"; {body}. If one remains, {ACTION_HINT}."
    if wire_enabled():
        from kernel_wire_delivery import carry

        # Match the whole GREEN LOCK disclosure. Other notices share the prefix,
        # and a truncated line or another revision must not settle this receipt.
        carry("first_green_disclosure", line, marker=line, revision=key)
        line = ""
    if live_ce:
        runtime._fgd_disclosed_open = {"revision": key, "ids": list(identifiers),
                                       "rows": rows, "capture_error": error}
        try:
            from kernel_live_counterexample_challenge import window_notice
            notice = window_notice(runtime, frame)
        except (ImportError, AttributeError, TypeError, ValueError, OSError):
            notice = None
        if notice:
            # proactive UNVERIFIED notice in the tool reply the window opens on
            line = f"{line}\n{notice}" if line else notice
    return text + ("\n" if text and line else "") + line


def _disclosure_body(identifiers: Sequence[str], rows: Sequence[Mapping[str, object]]) -> str | None:
    """earlier run relabel: host-demoted check problems are "unverified checks", not counterexamples."""
    try:
        from kernel_live_counterexample_challenge import label_ids
        return label_ids(list(identifiers), rows)
    except (ImportError, AttributeError, TypeError, ValueError):
        return None


def _disclosed_rows(runtime: object, frame: Mapping[str, object] | None,
                    identifiers: Sequence[str]) -> list[dict[str, object]]:
    """Witness rows (observed/expected) for the disclosed IDs, best effort."""
    rows: list[dict[str, object]] = []
    try:
        from kernel_green_menu_open_obligation import open_counterexamples
        for item in open_counterexamples(runtime, frame):
            to_dict = getattr(item, "to_dict", None)
            rows.append(dict(to_dict() if callable(to_dict) else item))
    except (ImportError, AttributeError, TypeError, ValueError, OSError):
        pass
    try:
        from kernel_counterexample_visibility import collect_counterexamples
        rows.extend(dict(row) for row in collect_counterexamples(runtime, frame))
    except (ImportError, AttributeError, TypeError, ValueError, OSError):
        pass
    wanted = {str(item) for item in identifiers}
    return [row for row in rows if str(row.get("check_id") or row.get("obligation_id") or "")
            in wanted]


def disclosed_open(runtime: object, frame: Mapping[str, object] | None = None
                   ) -> tuple[tuple[str, ...], list[dict[str, object]]]:
    """(ids, witness rows) disclosed for the CURRENT product revision, else ((), [])."""
    record = getattr(runtime, "_fgd_disclosed_open", None)
    if (not enabled(runtime) or not isinstance(record, Mapping)
            or not _product_changed_from_parent(runtime, reason="first_green_disclosure_open_ids")):
        return (), []
    if str(record.get("revision")) != str(_product_revision(runtime, frame)):
        return (), []
    ids = tuple(str(item) for item in record.get("ids") or () if str(item).strip())
    rows = [dict(row) for row in record.get("rows") or () if isinstance(row, Mapping)]
    return ids, rows


def current_disclosure(runtime: object, frame: Mapping[str, object] | None = None) -> str | None:
    """The first-green disclosure line while its product revision is still current, else None."""
    if (not enabled(runtime)
            or not _product_changed_from_parent(runtime, reason="first_green_disclosure_render")):
        return None
    record = getattr(runtime, "_fgd_last_disclosure", None)
    if not isinstance(record, Mapping):
        return None
    if str(record.get("revision")) != str(_product_revision(runtime, frame)):
        return None
    text = record.get("text")
    tail = record.get("tail")
    if (isinstance(tail, str) and tail
            and getattr(runtime, "stateframe_post_green_work_menu_mode", "off") == "on"):
        from kernel_post_green_menu import green_notice_head
        return (f"{DISCLOSURE_PREFIX} {green_notice_head(runtime)} at revision "
                f"{json.dumps(str(record.get('revision')))}{tail}")
    return text if isinstance(text, str) and text else None


# Decoupled delivery budget per solver request. Ordinary reds over budget stay
# pending. Admitted clauses and public regressions are whole mandatory blocks.
RED_BLOCKS_PER_REQUEST = 3
RED_BYTES_PER_REQUEST = 2400
FULL_RED_CLAUSES_PER_REQUEST = 3


def _within_red_budget(producer: object, runtime: object,
                       reds: tuple[_WitnessRed, ...], *,
                       mandatory: tuple[_WitnessRed, ...] = ()) -> tuple[_WitnessRed, ...]:
    """Regressions first, then authored order; whole blocks only, at least one block."""
    regressed = producer.regressed_receipts(runtime)
    ordered = sorted(reds, key=lambda pair: pair[0].receipt_id not in regressed)
    kept = {text for _, text in mandatory}
    used = _red_block_bytes(kept)
    # Mandatory clause and public regression blocks share their bytes across receipts.
    for text in dict.fromkeys(text for _, text in ordered):
        size = len(text.encode("utf-8")) + (2 if mandatory else 0)
        if kept and (len(kept) >= RED_BLOCKS_PER_REQUEST or used + size > RED_BYTES_PER_REQUEST):
            break
        kept.add(text)
        used += size
    return (*mandatory, *(pair for pair in ordered if pair[1] in kept))


def _red_block_bytes(blocks: Sequence[str] | set[str]) -> int:
    return sum(len(text.encode("utf-8")) for text in blocks) + 2 * max(0, len(blocks) - 1)


def _clause_red_block(pairs: list[_WitnessRed], *, compact: bool) -> str:
    from kernel_red_group import failure_line
    from kernel_wire_string_hygiene import sanitize_text

    if len(pairs) == 1 and not compact:
        return pairs[0][1]
    signatures: dict[str, list[str]] = {}
    for verdict, _ in pairs:
        signature = failure_line(verdict.observation)[:120]
        node = f"node={verdict.node_id}"
        if not compact:
            node = f"obligation={verdict.obligation_id} {node}"
        signatures.setdefault(signature, []).append(node)
    label = pairs[0][1].split("] ", 1)[0] + "]"
    import kernel_witness_execution as producer

    note = next(filter(None, (_note_line(producer, verdict) for verdict, _ in pairs)), "")
    return sanitize_text("\n".join(
        [label, *(line for failure, nodes in signatures.items() for line in (*nodes, failure))]
    ) + note)[0]


def _admission_red_blocks(reds: tuple[_WitnessRed, ...], clauses: Mapping[str, str],
                          groups: Mapping[str, str]) -> tuple[tuple[_WitnessRed, ...], tuple[_WitnessRed, ...]]:
    required = [pair for pair in reds if pair[0].source == "visible_regression"]
    by_clause: dict[str, list[_WitnessRed]] = {}
    remaining = []
    for pair in reds:
        verdict = pair[0]
        if verdict.source == "visible_regression":
            continue
        if clause := clauses.get(verdict.obligation_id):
            by_clause.setdefault(clause, []).append(pair)
        else:
            remaining.append(pair)
    clause_blocks = [_clause_red_block(pairs, compact=False) for pairs in by_clause.values()]
    if _red_block_bytes({text for _, text in required}.union(clause_blocks)) > RED_BYTES_PER_REQUEST:
        # Public blocks and exact node IDs are mandatory, even when their minimum
        # representation alone exceeds the carrier's soft evidence budget.
        clause_blocks = [_clause_red_block(pairs, compact=True) for pairs in by_clause.values()]
    by_group: dict[str, list[tuple[list[_WitnessRed], str]]] = {}
    for (clause, pairs), block in zip(by_clause.items(), clause_blocks, strict=True):
        by_group.setdefault(groups.get(clause, clause), []).append((pairs, block))
    for members in by_group.values():
        block = "\n\n".join(text for _, text in members)
        required.extend((verdict, block) for pairs, _ in members for verdict, _ in pairs)
    return tuple(required), tuple(remaining)


def _held_note(held: list[tuple[str, str]], blocks: list[str]) -> str:
    from kernel_wire_string_hygiene import sanitize_text

    available = RED_BYTES_PER_REQUEST - _red_block_bytes(blocks) - bool(blocks)
    lines = [sanitize_text(f"- held: {node}: {failure[:120]}")[0] for node, failure in held[:8]]
    for count in range(len(lines), -1, -1):
        extra = len(held) - count
        note = "\n".join([*lines[:count], *([f"(+{extra} more held)"] if extra else [])])
        if len(note.encode("utf-8")) <= available:
            return note
    return ""


def _render_witness_red(producer: object, runtime: object, verdict: WitnessVerdict) -> str:
    from kernel_wire_string_hygiene import sanitize_text

    return sanitize_text(
        f"[{_red_label(producer, runtime, verdict)}] obligation={verdict.obligation_id} "
        f"node={verdict.node_id}\nThis check fails on the current tree: {verdict.observation}"
        + _note_line(producer, verdict)
    )[0]


def _note_line(producer: object, verdict: object) -> str:
    noted = getattr(verdict, "coroutine", False) or getattr(verdict, "not_raised", False)
    return f"\n{producer.red_note(verdict)}" if noted else ""


def _render_visible_reds(verdicts: tuple[WitnessVerdict, ...]) -> tuple[_WitnessRed, ...]:
    if not verdicts:
        return ()
    from kernel_visible_regression import render

    block = render(verdicts)
    return tuple((verdict, block) for verdict in verdicts)


def _testmaker_admission(runtime: object, *, witnesses_on: bool) -> Mapping | None:
    rail = getattr(runtime, "_blind_witness_state", None)
    if witnesses_on and rail is not None and os.environ.get("STATEFRAME_TESTMAKER", "off").strip().lower() == "on":
        return rail.get("testmaker_admission")
    return None


# With document-aware extraction a run can hold dozens of obligations; the per-obligation
# summary lines after the full ones are capped so the reshow stays a bounded block.
MAX_SUMMARY_LINES = 9


def _summary_line_limit() -> int | None:
    from kernel_spec_sources import enabled

    return MAX_SUMMARY_LINES if enabled() else None


def _grouped_reshow(producer: object, runtime: object) -> tuple[tuple[_WitnessRed, ...], list[str]]:
    verdicts = tuple(red for red in producer.scheduled_product_reds(runtime) if red.obligation_id)
    visible = _render_visible_reds(tuple(red for red in verdicts if red.source == "visible_regression"))
    groups = producer.group_by_obligation(tuple(red for red in verdicts if red.source != "visible_regression"))
    reds, blocks = list(visible), list(dict.fromkeys(text for _, text in visible))
    admission = _testmaker_admission(runtime, witnesses_on=producer.mode() == "on")
    released = admission.get("released", {}) if admission is not None else {}
    owners = admission["atom_clauses"] if released else {}
    summary_limit = _summary_line_limit()
    summarized = 0
    for index, (obligation, nodes) in enumerate(groups.items()):
        if index >= FULL_RED_CLAUSES_PER_REQUEST and owners.get(obligation) not in released:
            summarized += 1
            if summary_limit is None or summarized <= summary_limit:
                blocks.append(f"[generated check, failing summary] obligation={obligation} open_nodes={len(nodes)}")
            elif summarized == summary_limit + 1:
                remaining = sum(1 for key in list(groups)[index:]
                                if owners.get(key) not in released)
                blocks.append(f"[generated check, failing summary] {remaining} more obligations fail")
            continue
        entries = [(node, _render_witness_red(producer, runtime, node)) for node in nodes]
        reds.extend(entries)
        blocks.append("\n".join(text for _, text in entries))
    return tuple(reds), blocks


def _proactive_red_blocks(producer: object, runtime: object, *, witnesses_on: bool, admission: Mapping | None
                          ) -> tuple[tuple[_WitnessRed, ...], list[str]]:
    pending = tuple(
        verdict for verdict in producer.proactive_product_reds(runtime)
        if verdict.outcome == "product_red"
        and (witnesses_on or getattr(verdict, "source", None) == "visible_regression")
    )
    if not pending or not producer.reds_are_current(runtime):
        return (), []

    visible = tuple(red for red in pending if getattr(red, "source", None) == "visible_regression")
    public = {red.receipt_id: text for red, text in _render_visible_reds(visible)}
    reds = tuple((red, public.get(red.receipt_id) or _render_witness_red(producer, runtime, red)) for red in pending)
    decoupled = getattr(producer, "decoupled", None)
    if admission is not None:
        groups = {clause: entry.get("group", clause) for clause, entry in admission["live"].items()}
        mandatory, other = _admission_red_blocks(reds, admission["atom_clauses"], groups)
        reds = (_within_red_budget(producer, runtime, other, mandatory=mandatory)
                if callable(decoupled) and decoupled() else (*mandatory, *other))
    elif callable(decoupled) and decoupled():
        reds = _within_red_budget(producer, runtime, reds)
    return reds, list(dict.fromkeys(text for _, text in reds))


def carry_witness_reds(runtime: object, messages: object, *,
                       call_purpose: object) -> tuple[_WitnessRed, ...]:
    """Project pending behavioral failures into this solver's volatile USER tail."""
    from kernel_wire_delivery import SOLVER_PURPOSES

    if runtime is None or not isinstance(messages, list) or call_purpose not in SOLVER_PURPOSES:
        return ()
    try:
        import kernel_witness_execution as producer
    except ModuleNotFoundError as error:
        if error.name != "kernel_witness_execution":
            raise
        return ()
    witnesses_on = producer.mode() == "on"
    held: list[tuple[str, str]] = []
    waiting: list[tuple[str, str]] = []
    admission = _testmaker_admission(runtime, witnesses_on=witnesses_on)
    if admission is not None:
        from kernel_testmaker import held_clause_failures, waiting_regression_failures

        held = held_clause_failures(runtime)
        waiting = waiting_regression_failures(runtime)
    if producer.red_reshow_pending(runtime) and producer.reds_are_current(runtime):
        reds, blocks = _grouped_reshow(producer, runtime)
    else:
        reds, blocks = _proactive_red_blocks(
            producer, runtime, witnesses_on=witnesses_on, admission=admission,
        )
    focus = _focused_red(runtime)
    # A check can keep its place without having a current assertion to show.
    # In that case keep ordinary failure disclosure and any pending re-show.
    if focus is not None and focus.block:
        # Only replace generated witnesses. Public and registered exact-node
        # failures, waiting regressions and held notes have separate owners.
        atoms = producer.atom_checks(runtime)
        regressions = producer.regressed_receipts(runtime)
        mandatory = tuple(
            (red, text) for red, text in reds
            if red.source == "visible_regression" or red.obligation_id in atoms
            or (red.receipt_id in regressions and red.obligation_id != focus.verdict.obligation_id)
        )
        reds = (*mandatory, (focus.verdict, focus.block))
        blocks = list(dict.fromkeys(text for _, text in reds))
    from kernel_finish_panel import apply as finish_panel

    reds, blocks = finish_panel(runtime, reds, blocks)
    from kernel_recent_commands import build as recent_commands

    if recent := recent_commands(runtime):
        blocks = [recent, *blocks]
    # Waiting returns can block completion. Name them even when active blocks
    # consume the soft note budget, without marking them delivered or using a slot.
    waiting_note = _held_note(waiting, []) if waiting else ""
    note_blocks = [*blocks, waiting_note] if waiting_note else blocks
    held_note = _held_note(held, note_blocks) if held else ""
    note = "\n".join(filter(None, (waiting_note, held_note)))
    if not blocks and not note:
        return ()

    from kernel_stateframe_framefit5 import (
        _is_volatile_tail_message,
        _split_host_greenfact,
        _split_volatile_tail_content,
        _volatile_tail_content,
    )

    tail = next((row for row in reversed(messages) if _is_volatile_tail_message(row)), None)
    if tail is None:
        messages.append({"role": "user", "content": _red_blocks_with_note(blocks, note)})
    else:
        payload, greenfact = _split_host_greenfact(_split_volatile_tail_content(tail["content"]))
        existing = _text_parts(payload)
        blocks = [text for text in blocks if not any(text in part for part in existing)]
        if note and any(note in part for part in existing):
            note = ""
        if note:
            blocks = [*blocks[:-1], _red_blocks_with_note(blocks[-1:], note)]
        if blocks:
            tail["content"] = _volatile_tail_content(payload, blocks, greenfact)
    return reds


def _focused_red(runtime: object):
    """The focused failing check for this request, or None (switch off or nothing eligible)."""
    from kernel_focused_red import enabled, refresh

    return refresh(runtime) if enabled() else None


def _red_blocks_with_note(blocks: list[str], note: str) -> str:
    text = "\n\n".join(blocks)
    return "\n".join(filter(None, (text, note)))


def _red_label(producer: object, runtime: object, verdict: object) -> str:
    """Generated-check label; a producer without regression tracking uses the plain one."""
    label = getattr(producer, "red_label", None)
    return label(runtime, verdict) if callable(label) else "generated check, failing"


def _text_parts(content: object) -> tuple[str, ...]:
    parts = content if isinstance(content, list) else (content,)
    texts = (part.get("text") if isinstance(part, Mapping) else part for part in parts)
    return tuple(text for text in texts if isinstance(text, str))


def settle_witness_reds(runtime: object, journal: object, reds: tuple[_WitnessRed, ...],
                        wire: bytes, final_body: Mapping[str, object], wire_request_id: str, *,
                        transport_attempt_id: str | None = None, response_event_id: str | None = None) -> None:
    """Settle current whole red blocks against the accepted attempt's exact USER bytes."""
    import kernel_witness_execution as producer

    confirmed = transport_attempt_id is not None and response_event_id is not None
    if not producer.reds_are_current(runtime, require_root=confirmed):
        return
    user_text = tuple(text for row in final_body["messages"] if row.get("role") == "user"
                      for text in _text_parts(row.get("content")))
    from kernel_finish_panel import is_block as is_finish_panel, note_shown as note_finish_panel

    note_finish_panel(runtime, journal, wire=wire, user_text=user_text, request_id=wire_request_id)
    reshow = producer.red_reshow_pending(runtime)
    pending = set(producer.pending_product_reds(runtime, scheduled=True))
    scheduled = None
    delivered = []
    focused = []
    checked: dict[str, tuple[int, bool]] = {}
    for verdict, block in reds:
        is_focus = _is_focus_block(block)
        if verdict not in pending:
            if not (reshow or is_focus):
                continue
            if scheduled is None:
                scheduled = set(producer.scheduled_product_reds(runtime))
            if verdict not in scheduled:
                continue
        if block not in checked:
            encoded = json.dumps(block)[1:-1].encode("ascii")
            checked[block] = len(encoded), encoded in wire and any(block in text for text in user_text)
        size, carried = checked[block]
        fields = {
            "obligation_id": verdict.obligation_id, "node_id": verdict.node_id,
            "receipt_id": verdict.receipt_id, "wire_request_id": wire_request_id, "bytes": size,
        }
        if confirmed:
            fields.update(transport_attempt_id=transport_attempt_id, response_event_id=response_event_id)
        # A re-show of a delivered testmaker red carries the same receipt.
        repeated = reshow and producer.testmaker_red_was_delivered(runtime, verdict)
        if carried:
            kind = "witness_red_reshown" if repeated else "witness_red_delivered"
            delivered.append((verdict, kind, fields))
            if is_focus:
                focused.append((verdict, block))
        else:
            kind = "witness_red_reshow_shed" if repeated else "witness_red_shed"
            _emit_to(journal, kind, level="ERROR", wire_bytes=len(wire), **fields)
    if delivered:
        producer.mark_delivered(runtime, tuple(verdict for verdict, _, _ in delivered), wire_request_id)
        for _, kind, fields in delivered:
            _emit_to(journal, kind, **fields)
    if focused:
        from kernel_focused_red import note_shown

        note_shown(runtime, journal, focused[0][1], request_id=wire_request_id, revision=focused[0][0].revision)
        if len(delivered) == len(reds) and reshow:
            # The focused block is the reshow a done deferral queued while a validated check fails.
            producer.settle_red_reshow(runtime)
            return
    if len(delivered) == len(reds) and reshow:
        if any(is_finish_panel(block) for _, block in reds):
            # The panel is the reshow: it carries every open generated failure.
            producer.settle_red_reshow(runtime)
            return
        _, blocks = _grouped_reshow(producer, runtime)
        if blocks and all(any(block in text for text in user_text) for block in blocks):
            producer.settle_red_reshow(runtime)


def _is_focus_block(block: str) -> bool:
    from kernel_focused_red import enabled, is_block

    return enabled() and is_block(block)


def identical_rerun_refused_next(runtime: object) -> bool:
    """Would the NEXT unchanged-green rerun at the current revision be refused (note_identical_green_rerun)?"""
    if (not enabled(runtime)
            or not _product_changed_from_parent(runtime, reason="first_green_disclosure_rerun")):
        return False
    counts = getattr(runtime, "_fgd_identical_reruns", None)
    if not counts or not open_counterexample_ids(runtime):
        return False
    revision = str(_product_revision(runtime, None))
    return any(key[1] == revision and int(value) >= 1 for key, value in counts.items())


def note_identical_green_rerun(runtime: object, selector: object, reused: object) -> str | None:
    """Refuse the second unchanged-green rerun when a live witness is open."""
    if (not enabled(runtime) or not reused
            or not _product_changed_from_parent(runtime, reason="first_green_disclosure_rerun")):
        return None
    identifiers = open_counterexample_ids(runtime)
    key = (str(selector), str(_product_revision(runtime, None)))
    counts = getattr(runtime, "_fgd_identical_reruns", None)
    if counts is None:
        counts = {}
        runtime._fgd_identical_reruns = counts
    count = int(counts.get(key, 0)) + 1
    counts[key] = count
    if count < 2 or not identifiers:
        return None
    body = None
    if getattr(runtime, "stateframe_live_ce_challenge_mode", "off") == "on":
        _ids_now, witnesses = disclosed_open(runtime)
        body = _disclosure_body(identifiers, witnesses)
    if body is None:
        rendered = json.dumps(list(identifiers), ensure_ascii=False, separators=(",", ":"))
        body = f"open counterexamples {rendered}"
    text = (f"{IDENTICAL_RERUN_PREFIX} {body}; "
            f"the identical green check is not new evidence — {ACTION_HINT}.")
    _emit(runtime, "first_green_disclosure_rerun_refused", selector=str(selector),
          revision=key[1], counterexample_ids=list(identifiers), repeat_number=count)
    return text


def open_counterexample_ids(runtime: object, frame: Mapping[str, object] | None = None
                            ) -> tuple[str, ...]:
    """Read the live IDs without making the disclosure depend on one arm."""
    values = []
    for name in ("open_counterexample_ids", "current_counterexample_ids"):
        value = getattr(runtime, name, None)
        if callable(value):
            try:
                value = value(frame)
            except (AttributeError, TypeError, ValueError):
                value = None
        values.extend(_ids(value))
    if values:
        return tuple(dict.fromkeys(values))
    try:
        from kernel_green_menu_open_obligation import counterexample_ids
        values.extend(counterexample_ids(runtime, frame))
    except (ImportError, AttributeError, TypeError, ValueError, OSError):
        pass
    if not values:
        try:
            from kernel_counterexample_visibility import (
                collect_counterexamples,
                counterexample_ids,
            )
            values.extend(counterexample_ids(collect_counterexamples(runtime, frame)))
        except (ImportError, AttributeError, TypeError, ValueError, OSError):
            pass
    return tuple(dict.fromkeys(str(item) for item in values if str(item).strip()))


def _is_green(value: object) -> bool:
    if getattr(value, "execution_stop", None) is not None or getattr(value, "unit_exit", 0) != 0:
        return False
    if isinstance(value, Mapping):
        if value.get("execution_stop") is not None or value.get("execution_complete", True) is not True:
            return False
        result = str(value.get("result_class", value.get("status", ""))).upper()
        code = value.get("exit_code", value.get("exit"))
        return result in _GREEN_RESULTS or (type(code) is int and code == 0)
    text = str(value)
    return bool(re.match(r"pytest exit\s+0\b", text.lstrip(), flags=re.IGNORECASE)
                or text.lstrip().upper().startswith("ALL TESTS PASSED"))


def _product_revision(runtime: object, frame: Mapping[str, object] | None) -> object:
    for name in ("product_revision", "current_revision", "revision"):
        value = getattr(runtime, name, None)
        if value not in (None, ""):
            return value
    lock = getattr(runtime, "green_lock", None)
    current = getattr(lock, "_current_revision", None)
    if callable(current):
        try:
            value = current()
            if value not in (None, ""):
                return value
        except (AttributeError, TypeError, ValueError):
            pass
    if isinstance(frame, Mapping):
        for name in ("product_revision", "current_revision", "revision"):
            if frame.get(name) not in (None, ""):
                return frame[name]
        binding = frame.get("binding")
        if isinstance(binding, Mapping):
            for name in ("product_revision", "artifact", "revision"):
                if binding.get(name) not in (None, ""):
                    return binding[name]
    binding = getattr(runtime, "binding", None)
    if callable(binding):
        try:
            value = binding()
        except (AttributeError, OSError, TypeError, ValueError):
            value = None
        if isinstance(value, Mapping):
            for name in ("product_revision", "artifact", "revision", "binding_digest"):
                if value.get(name) not in (None, ""):
                    return value[name]
            try:
                return json.dumps(value, sort_keys=True, default=str,
                                  separators=(",", ":"))
            except (TypeError, ValueError):
                pass
        if value not in (None, ""):
            return value
    return "unknown"


def _mapping(value: object) -> dict[str, object]:
    if isinstance(value, Mapping):
        return dict(value)
    converter = getattr(value, "to_dict", None)
    if callable(converter):
        try:
            value = converter()
        except (AttributeError, TypeError, ValueError):
            value = None
        if isinstance(value, Mapping):
            return dict(value)
    return {}


def _path_from(row: Mapping[str, object], material: object) -> str:
    for name in ("target_path", "resolved_path", "resolved_target_path",
                 "path", "file", "filename", "target_file"):
        value = row.get(name)
        if value not in (None, ""):
            return _normalize_path(value)
    return ""


def _read_evidence_path(row: Mapping[str, object]) -> str:
    """Return only a host-resolved source path from a successful read receipt."""
    evidence = row.get("read_evidence")
    if isinstance(evidence, Mapping):
        for name in ("path", "resolved_path", "target_path"):
            value = evidence.get(name)
            if value not in (None, ""):
                return _normalize_path(value)
    for name in ("target_path", "resolved_path", "resolved_target_path"):
        value = row.get(name)
        if value not in (None, ""):
            return _normalize_path(value)
    return ""


def _normalize_path(value: object) -> str:
    return str(value).replace("\\", "/").strip().lstrip("./")


def _is_product_path(path: object) -> bool:
    try:
        from kernel_green_lock import is_product_path
        return bool(is_product_path(path))
    except (ImportError, AttributeError, TypeError, ValueError):
        normalized = _normalize_path(path)
        parts = [item for item in normalized.split("/") if item]
        return bool(parts) and parts[0] not in {"test", "tests"} and not parts[-1].startswith("test_")


def _probe_fingerprint(row: Mapping[str, object], material: object) -> str:
    explicit = row.get("fingerprint", row.get("probe_id"))
    if explicit not in (None, ""):
        return str(explicit)
    try:
        return json.dumps({"kind": row.get("kind", row.get("tool", "probe")),
                           "material": str(material),
                           "code": row.get("code", row.get("detail", ""))},
                          sort_keys=True, default=str, separators=(",", ":"))
    except (TypeError, ValueError):
        return repr((row.get("kind"), material))


def _ids(value: object) -> list[str]:
    if isinstance(value, Mapping):
        value = value.values()
    if isinstance(value, str):
        return [value] if value.strip() else []
    if not isinstance(value, Sequence):
        return []
    result = []
    for item in value:
        if isinstance(item, Mapping):
            item = item.get("check_id", item.get("obligation_id", item.get("id", "")))
        text = str(item).strip()
        if text:
            result.append(text)
    return result


def _emit(runtime: object, event: str, **fields: object) -> None:
    _emit_to(getattr(runtime, "journal", None), event, **fields)


def _emit_to(journal: object, event: str, **fields: object) -> None:
    emit = getattr(journal, "emit", None)
    if callable(emit):
        emit(event, producer="kernel_first_green_disclosure", dispatch=False, **fields)


__all__ = [
    "ACTION_HINT", "DISCLOSURE_PREFIX", "IDENTICAL_RERUN_PREFIX", "MODE_ENV",
    "begin_challenge", "decorate_test_result", "enabled", "identical_rerun_refused_next",
    "mode", "note_action", "note_identical_green_rerun", "open_counterexample_ids", "progress_since_challenge",
]
