"""What a full request keeps: the real file choice over many random projects, checked by properties.

A named 10-byte file was once left out of every request that followed a large read, because the
read alone filled the request. No recorded request was ever full, so no comparison saw it.

Each state is built from a seed, sent through the engine's own choice (``apply_memo``, ``narrow``)
and fitting (``prepare_omission``), and the built request is compared with the state itself. The
engine's journal and records decide nothing here. Replaced are only the file and read records, the
size measure, the journal and the caller in ``_prepare_live``.

What gives way, as promised for 0.12.53:
- Small named, changed and check files are always whole. The newest reply gives way for them, by what was
  needed and at most 1,000 bytes more, and keeps 2,000 bytes.
- A loaded skill is whole while the task, the whole reply, the skills and the list of files fit the limit
  together. Above that, or when every source file is whole and leaves no room, a notice may replace it.
- Three things may shorten the reply further, by their own size: all source files when every one fits,
  files that stay from an earlier choice, and a large named or changed file while the reply keeps as much.
The tests count how often each happens.

Refusals are not proven here. Without a tokenizer the states use one limit for bytes and tokens, while the
caller has a byte limit far above its limit in tokens and can refuse in steps of its own. The stand-in
chooses files without asking ``enabled()`` and ``has_mandatory_source``. Not driven: reuse of a stored
choice, the wider room for required source, real system text and tools, a second reply in one turn,
``--target``, pages of earlier requests, pages of a long task, resuming, and text that is out of date.
Random states end at 24,000 bytes; the shipped size of 98,400 is held by the fixed states of ``REAL_SIZE``.

FULL_REQUEST_SEED=n runs one seed and never passes. A failure prints its smallest form as JSON for ``STORED``.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import random
import re
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

SEEDS, PARTS = 200, 4
BYTES_PER_TOKEN = 2.46     # how the engine counts without a tokenizer
CHARACTERS_PER_TOKEN = 4   # how the scripted server counts
FULL_SHARE = 0.85          # of the limit, with a file or a part of the newest reply left out
FULL_STATES = 0.40         # share of the states that must reach that
SMALL_BYTES, SMALL_SHARE = 8_000, 0.10  # named and changed files up to both are always whole
USEFUL_REPLY = 2_000
FRAMING = 1_000            # headers, the notice of the cut, the list of files, and a line that is not split
MAX_TRIES = 60
INDEX = "[Scoped source index]"
SKILL_HEAD, SKILL_NOTICE = "USER-PROVIDED SKILL INSTRUCTIONS: ", "[Skills omitted for budget]"
SKILLS = SKILL, _SECOND_SKILL = "keep-names", "keep-order"
NAMED, EDITED, CHECK, DATA = "pkg/value.py", "pkg/labels.py", "tests/test_core.py", "data/rows.txt"
CHECK_TOO = "tests/test_value.py"
REPLIES = ("plain", "plain", "long", "accents", "short")
STYLES = ("plain", "plain", "long", "accents", "no newline", "empty")


# ---- the state: plain JSON, so that it can be stored and made smaller ----

def random_state(seed: int) -> dict:
    pick = random.Random(seed)
    limit = pick.choice([12_000, 16_000, 24_000])
    shape = pick.choice(["mixed", "mixed", "mixed", "long lines", "large check", "many files"])
    count = 46 if shape == "many files" else pick.randint(2, 7)
    sizes = [600] if shape == "many files" else [600, 2_500, 8_000]
    files = [{"path": f"pkg/m{number:02d}.py", "size": pick.choice(sizes), "long": shape == "long lines"}
             for number in range(count)]
    steps = [{"kind": "read", "size": int(limit * pick.choice([0.3, 0.8, 1.0, 2.0]))}]
    if pick.random() < 0.15:
        steps = [{"kind": "start", "size": 0}]
    if pick.random() < 0.4:
        for _ in range(pick.randint(2, 4)):
            kind = pick.choice(["small", "output", "edit", "read"])
            size = {"small": 200, "edit": 60}.get(kind) or int(limit * pick.choice([0.5, 1.0, 2.0]))
            steps.append({"kind": kind, "size": size})
            if kind == "edit":
                steps[-1]["path"] = pick.choice([EDITED, EDITED, files[-1]["path"]])
    state = {
        "limit": limit, "counted": pick.random() < 0.3, "task_lines": pick.choice([0, 60]),
        "named_size": pick.choice([10, 10, 400]), "files": files,
        "check_size": int(limit * 0.7) if shape == "large check" else 60, "steps": steps,
        "skill": pick.choice([0, 0, 1_000, 3_000, 6_000]), "skills": pick.choice([1, 1, 2]),
        # More files the task names, and an edit of a file it names.
        "also_named": [{"path": f"pkg/n{number}.py", "size": pick.choice([40, 300, 1_000]),
                        "style": pick.choice(STYLES)} for number in range(pick.choice([0, 0, 1, 3]))],
        "check_too": pick.random() < 0.3, "edit_named": pick.random() < 0.3,
    }
    if state["also_named"] and pick.random() < 0.4:
        # A larger file before smaller ones takes nothing of what is promised to those.
        state["also_named"][0].update(size=int(limit * pick.choice([0.09, 0.2, 0.55])), style="plain")
    if pick.random() < 0.3:
        # The rest of the request and a part of the small files leave just this room for a read.
        share = pick.choice([0.0, 0.3, 0.6, 0.9, 1.1])
        state["steps"][0] = {"kind": "read", "size": _size_for(_room_beside(state, share))}
    for step in state["steps"]:
        if step["kind"] in ("read", "output"):
            step["style"] = pick.choice(REPLIES)
    return state


def _room_beside(state: dict, share: float) -> int:
    """Bytes the first request has for a reply beside the skills and this share of the small files."""
    files = _files(state)
    limit = state["limit"] / BYTES_PER_TOKEN * CHARACTERS_PER_TOKEN if state["counted"] else state["limit"]
    small = [text for path in (*_named(state), CHECK) if len(text := files[path]) <= limit * SMALL_SHARE]
    taken = 900 + 60 * len(files) + len(json.dumps(_task(state)))
    taken += (state["skill"] + 300) * state["skills"] if state["skill"] else 0
    return max(2_000, int(limit - taken - share * sum(len(json.dumps(text)) + 200 for text in small)))


def _size_for(room: int) -> int:
    """The size of a reply that takes this room in a request, where each line end takes two bytes."""
    return int(room * room / len(json.dumps(_text("READ_1", room))))


def _text(name: str, size: int, style: str = "plain") -> str:
    if style == "empty":
        return ""
    if style == "long":
        return f"{name} = '" + "x" * size + "'\n"
    rows, total = [], 0
    while total < size:
        if style == "short" and rows:
            rows.append(f"{len(rows)}\n")
            total += len(rows[-1])
            continue
        value = f"'{'é✓' * 5}'" if style == "accents" else len(rows)
        rows.append(f"{name}_{len(rows)} = {value}\n")
        total += len(rows[-1].encode())
    return "".join(rows)[:-1] if style == "no newline" else "".join(rows)


def _files(state: dict) -> dict[str, str]:
    named = "VALUE = 1\n"
    texts = {NAMED: named + (_text("NAMED", state["named_size"] - len(named))
                             if state["named_size"] > len(named) else ""),
             EDITED: "TITLE = 'a label'\n",
             CHECK: "from pkg.labels import TITLE\n" + _text("CASE", state["check_size"])}
    for row in state["files"]:
        texts[row["path"]] = _text(row["path"][4:-3].upper(), row["size"], "long" if row["long"] else "plain")
    for row in state.get("also_named", ()):
        texts[row["path"]] = _text(row["path"][4:-3].upper(), row["size"], row["style"])
    if state.get("check_too"):
        texts[CHECK_TOO] = "from pkg.value import VALUE\n"
    return texts


def _named(state: dict) -> tuple[str, ...]:
    return (NAMED, *(row["path"] for row in state.get("also_named", ())))


def _task(state: dict) -> str:
    also = "".join(f"See {path} too.\n" for path in _named(state)[1:])
    return f"Set VALUE in {NAMED} to 2.\n{also}" + "".join(
        f"- Rule {number:02d}: keep helper {number} as it is.\n" for number in range(state["task_lines"]))


# ---- the properties: only the request and what the state says ----

@dataclass(frozen=True)
class Facts:
    task: str
    files: dict[str, str]        # every file in scope with its text at the time of sending
    checks: tuple[str, ...]
    named: tuple[str, ...]
    changed: tuple[str, ...]
    reply: str                   # what the newest tool call returned
    limit: int                   # serialized bytes, or tokens when counted
    counted: bool
    skills: dict[str, str] = field(default_factory=dict)  # name and text of each loaded skill
    skills_gone: tuple[str, ...] = ()  # left out of an earlier request, so no longer loaded
    chosen: bool = False         # the engine chose files for this request
    read: bool = False           # the newest reply is a page of a file
    before: frozenset[str] = frozenset()  # files whole in the previous request, once the engine had chosen
    fixed: int = 0               # bytes of a request with the task, all skills and the whole reply only


def _contents(body: dict) -> list[str]:
    return [row["content"] for row in body["messages"] if isinstance(row.get("content"), str)]


def _shown(body: dict, text: str) -> bool:
    return any(text in content for content in _contents(body))


def page(path: str, text: str) -> str:
    """A whole file as the state offers it to the engine."""
    head = f"[Current source: {path}]"
    return f"{head}\n{text}[End source window]" if text else f"{head} (empty file)\n"


def whole_files(body: dict, files: dict[str, str]) -> set[str]:
    return {path for path, text in files.items() if _shown(body, page(path, text))}


def _used(wire: bytes, facts: Facts) -> float:
    size = len(wire) // CHARACTERS_PER_TOKEN if facts.counted else len(wire)
    return size / facts.limit


def _index(body: dict) -> tuple[dict[str, int], int, int]:
    """The files the request lists with their sizes, and the number and bytes it only counts."""
    blocks = [content[content.index(INDEX):] for content in _contents(body) if INDEX in content]
    listed, more, more_bytes = {}, 0, 0
    for line in "\n".join(blocks).splitlines():
        if match := re.match(r"- and (\d+) more .*\((\d+) bytes\)", line):
            more, more_bytes = more + int(match[1]), more_bytes + int(match[2])
        elif match := re.match(r"- (\S+) \((\d+) bytes", line):
            listed[match[1]] = int(match[2])
    return listed, more, more_bytes


def _kept(body: dict, reply: str) -> int:
    """Bytes of the longest beginning of the reply that one message holds."""
    low, high = 0, len(reply)
    while low < high:
        middle = (low + high + 1) // 2
        if _shown(body, reply[:middle]):
            low = middle
        else:
            high = middle - 1
    return len(reply[:low].encode())


def promised(facts: Facts) -> tuple[str, ...]:
    """The small files that are always whole, each by itself, whatever larger files changed.

    Named ones first, then changed ones, then checks, while they fit both bounds together. A file that
    does not fit is passed over and uses up nothing.
    """
    limit = facts.limit * (BYTES_PER_TOKEN if facts.counted else 1)
    room, paths = min(SMALL_BYTES, limit * SMALL_SHARE), []
    for path in dict.fromkeys((*facts.named, *facts.changed, *facts.checks)):
        size = len(facts.files[path].encode())
        if size <= room:
            room -= size
            paths.append(path)
    return tuple(paths)


def _limit_bytes(facts: Facts) -> float:
    return facts.limit * CHARACTERS_PER_TOKEN if facts.counted else facts.limit


def _row(content: str, role: str = "user") -> int:
    """Bytes of one more message in the request."""
    return len(json.dumps({"role": role, "content": content})) + 2


def _need(facts: Facts, files: set[str] | tuple[str, ...], skills: list[str]) -> float:
    """By how many bytes a request with the whole reply, these files and these skills is too large."""
    rest = [f"- {path} ({len(text.encode())} bytes{', changed in this run' if path in facts.changed else ''})"
            for path, text in facts.files.items() if path not in files]
    listed = _row("\n".join([INDEX, "x" * 220, *rest[:41]])) if rest else 0
    left_out = sum(_row(f"{SKILL_HEAD}{text}") for name, text in facts.skills.items() if name not in skills)
    return (facts.fixed + sum(_row(page(path, facts.files[path])) for path in files) + listed - left_out
            - _limit_bytes(facts))


def _skills_fit(facts: Facts) -> bool:
    """Whether the skills have room, by the sizes in the state alone.

    Beside them stand the task, the whole newest reply and the list of files. The small files that are
    always whole may shorten the reply, so they only count when it has no text to spare for them.
    """
    small = promised(facts)
    spare = len(facts.reply.encode()) - sum(_row(page(path, facts.files[path])) for path in small)
    return bool(facts.skills) and _need(facts, () if spare >= USEFUL_REPLY else small, list(facts.skills)) <= 0


def skill_accepted(wire: bytes, body: dict, facts: Facts) -> bool:
    """A skill is left out while every source file is whole, and it has no room beside them.

    Accepted today: docs/guide/skills.md lets a skill go before source when room is tight. Open for
    0.12.54. The tests count and print how often it happens.
    """
    missing = [text for text in facts.skills.values() if not _shown(body, text)]
    return (_skills_fit(facts) and bool(missing) and len(whole_files(body, facts.files)) == len(facts.files)
            and len(wire) + min(_row(f"{SKILL_HEAD}{text}") for text in missing) > _limit_bytes(facts))


def _skill_fault(wire: bytes, body: dict, facts: Facts) -> str:
    """A loaded skill is whole or named as left out, and no source file takes its room."""
    contents = _contents(body)
    missing = [name for name, text in facts.skills.items() if not _shown(body, text)]
    if cut := [name for name in missing if any(f"{SKILL_HEAD}{name} " in content for content in contents)]:
        return f"the text of {cut} is cut"
    if silent := [name for name in (*missing, *facts.skills_gone) if not any(
            SKILL_NOTICE in content and f"skill body {name} " in content for content in contents)]:
        return f"{silent} is missing and no notice says so"
    if missing and _skills_fit(facts) and not skill_accepted(wire, body, facts):
        whole = sorted(whole_files(body, facts.files))
        return (f"{missing} ({sum(len(facts.skills[name].encode()) for name in missing)} bytes) fits beside the "
                f"reply, now {whole[:5]} take the room")
    return ""


def files_before_reply(body: dict, facts: Facts) -> tuple[str, set[str]]:
    """Whole files, besides the small promised ones, that may shorten the newest reply, and why.

    Each is what the product does today. The tests count and print how often it happens.
    """
    whole = whole_files(body, facts.files)
    more = whole - set(promised(facts))
    large = more & {*facts.named, *facts.changed}
    if len(whole) == len(facts.files):
        return "every file fits", more
    if not facts.chosen and more & facts.before:
        return "files stay from an earlier choice", more & facts.before
    if large and _kept(body, facts.reply) >= sum(len(facts.files[path].encode()) for path in large):
        return "a large named or changed file, and the reply keeps as much", large
    return "", set()


def _reply_fault(body: dict, facts: Facts) -> str:
    """The newest reply loses only what the rest of the request needs, and a read can be read on."""
    kept = facts.reply.encode()[:_kept(body, facts.reply)].decode(errors="ignore")
    lost = facts.reply[len(kept):]
    if not lost:
        return ""
    needed = max(0, _need(facts, {*promised(facts), *files_before_reply(body, facts)[1]},
                          [name for name, text in facts.skills.items() if _shown(body, text)]))
    if (size := len(json.dumps(lost))) > needed + FRAMING:
        return (f"{size} bytes were cut and {int(needed)} had to be; {len(kept)} of {len(facts.reply)} "
                "characters are left")
    if facts.read:
        newest = [row["content"] for row in body["messages"] if row["role"] == "tool"][-1]
        on = re.search(r"Continue with: read\((.*)\)", newest)
        start = on and re.search(r"start_line=(\d+)", on[1])
        if not start or f'path="{DATA}"' not in on[1] or int(start[1]) > kept.count("\n") + 1:
            return f"the reply does not say how to read on after line {kept.count(chr(10))}: {newest[:200]!r}"
    return ""


def broken(wire: bytes, facts: Facts) -> dict[str, str]:
    """Each broken property with what is wrong; empty for a good request."""
    body, found = json.loads(wire), {}
    whole = whole_files(body, facts.files)
    listed, more, more_bytes = _index(body)
    sizes = {path: len(text.encode()) for path, text in facts.files.items()}

    lost = [line for line in facts.task.splitlines() if not _shown(body, line)]
    if lost:
        found["P1 whole task"] = f"{len(lost)} task lines are missing, first {lost[0]!r}"
    # A path that is only counted is not told to the model, so for these files a count is too little.
    gone = [path for path in (*facts.named, *facts.changed) if path not in whole and path not in listed]
    if gone:
        found["P2 named or changed file is whole or listed"] = f"neither: {gone}"
    small = promised(facts)
    kinds = {"named": facts.named, "changed": [path for path in facts.changed if path not in facts.named],
             "check": [path for path in facts.checks if path not in (*facts.named, *facts.changed)]}
    for kind, paths in kinds.items():
        if missing := [path for path in paths if path in small and path not in whole]:
            found[f"P3 small {kind} file is whole"] = (
                f"{missing} ({sum(sizes[path] for path in missing)} bytes) not whole in a request of {len(wire)} "
                f"bytes, limit {facts.limit}; listed: {[path for path in missing if path in listed]}; "
                f"changed: {list(facts.changed)}")
    unknown = [path for path in facts.files if path not in whole and path not in listed]
    faults = []
    if len(unknown) != more or sum(sizes[path] for path in unknown) != more_bytes:
        faults.append(f"{len(unknown)} files neither whole nor listed {unknown[:3]}, "
                      f"the request counts {more} files with {more_bytes} bytes")
    if both := sorted(whole & listed.keys()):
        faults.append(f"listed as not shown although whole: {both[:3]}")
    if wrong := {path: size for path, size in listed.items() if sizes.get(path) != size}:
        faults.append(f"listed with a wrong size or unknown: {wrong}")
    if faults:
        found["P5 files left out are told"] = "; ".join(faults)
    # As the engine counts them: the text of a read, the whole message of any other reply.
    kept, asked = (len(text.encode()) if facts.read else _row(text, "tool") for text in (
        facts.reply.encode()[:_kept(body, facts.reply)].decode(errors="ignore"), facts.reply))
    if kept < min(asked, USEFUL_REPLY):
        found["P6 newest reply is useful"] = f"{kept} of {asked} bytes"
    if fault := _reply_fault(body, facts):
        found["P11 the reply gives way no more than needed"] = fault
    if fault := _skill_fault(wire, body, facts):
        found["P9 loaded skill is kept"] = fault
    if _used(wire, facts) > 1:
        found["P7 within the limit"] = f"{len(wire)} bytes use {_used(wire, facts):.3f} of the limit"
    return found


def is_full(wire: bytes, facts: Facts) -> bool:
    """Near the limit, and something had to be left out."""
    body = json.loads(wire)
    return _used(wire, facts) >= FULL_SHARE and not all(
        [len(whole_files(body, facts.files)) == len(facts.files), _shown(body, facts.reply)])


# ---- the engine's choice, driven directly ----

def _slot(path: str, text: str, ordinal: int, *, read: bool = False):
    from kernel_read_receipts import ReceiptIdentity, line_digests_with_numbers
    from kernel_working_set_snapshot import SourceSlot

    raw = text.encode()
    digest, last = hashlib.sha256(raw).hexdigest(), max(1, len(text.splitlines()))
    head = (f"[read page] path={path} revision=sha256:{digest} lines=1-{last}/{last}\n0 more; complete=true\n"
            if read else f"[Current source: {path}]\n")
    digests, numbers = line_digests_with_numbers(text, 1)
    offered = head + text if read else page(path, text)
    key = ("read:" if read else "whole:") + path
    slot = SourceSlot(
        key, (key,), ReceiptIdentity(path, "sha256:" + digest, 1, last, 0, len(raw), digest, None),
        text, offered, digests, numbers,
        json.dumps({"path": path}).encode(), ordinal, 0, "DUE" if read else "OPTIONAL",
        kind="context" if read else "task_source", payload_start=len((head if text else offered).encode()))
    return replace(slot, capture_ids=("read-1",)) if read else slot


def _price(candidate, state: dict, *, keep_task: bool):
    from kernel_working_set_omission import prepare_omission
    from kernel_working_set_prepare import Measurement

    def measure(wire):
        if state["counted"]:
            return Measurement(len(wire) // CHARACTERS_PER_TOKEN, 0, "tokenize", "scripted")
        return Measurement(max(1, int(len(wire) / BYTES_PER_TOKEN)), 0, "calibrated_bytes")

    # Releases before 0.12.53 have no option to keep the task whole.
    known = inspect.signature(prepare_omission).parameters
    return prepare_omission(candidate, measure=measure, frame_index=None, newest_suffix=(), original_task=None,
                            offline_byte_limit=candidate.byte_cap,
                            **({"keep_task": keep_task} if "keep_task" in known else {}))


def _prepare(runtime, capture, snapshot, state: dict, task: str):
    """What ``_prepare_live`` does between freezing the files and sending: (result, files were chosen)."""
    import kernel_scoped_required as scoped
    import kernel_working_set_omission as omission
    from kernel_working_set_prepare import Blocked
    from kernel_working_set_stop import ReasonCode

    def blocked(result):
        return isinstance(result, Blocked)

    # Older releases have neither the measure of a loss nor the careful trial.
    measured = getattr(omission, "request_loss", None)

    def careful(candidate):
        whole = _price(candidate, state, keep_task=True)
        if measured is None or not blocked(whole[0]) and not measured(candidate, whole[1]).harmful:
            return whole
        paged = _price(candidate, state, keep_task=False)
        if blocked(paged[0]) or blocked(whole[0]):
            return whole if blocked(paged[0]) else paged
        return paged if measured(candidate, paged[1]).starved < measured(candidate, whole[1]).starved else whole

    result, dropped, _suffix = _price(snapshot, state, keep_task=False)
    harmful = False
    if measured is not None and not blocked(result):
        loss = measured(snapshot, dropped)
        harmful = loss.starved > 0 or loss.task_cut and not state["counted"]
        if harmful:
            again = careful(snapshot)
            if not blocked(again[0]) and not measured(snapshot, again[1]).harmful:
                (result, dropped, _suffix), harmful = again, False
    refused = blocked(result) and result.reason is ReasonCode.HERO_REQUIRED_SOURCE_OVER_CAP
    costs_held = getattr(scoped, "costs_held_text", None)
    held = costs_held is not None and not blocked(result) and costs_held(snapshot, measured(snapshot, dropped))
    if not (refused or harmful or held):
        return result, False
    known = inspect.signature(scoped.narrow).parameters
    outcome = scoped.narrow(runtime, capture, snapshot, snapshot, careful, is_blocked=blocked, task_text=task,
                            **({"ordinary_bytes": state["limit"]} if "ordinary_bytes" in known else {}))
    return (result if outcome is None else outcome[1][0]), outcome is not None


def _loaded_skill(size: int, count: int = 1):
    """The engine's own skill service with skills loaded from folders of the user, or None."""
    import kernel_skills
    from stateframe import skills as host

    if not size:
        return None
    # The service reads the folders again when it loads, so they last until then.
    with tempfile.TemporaryDirectory() as folder:
        records = []
        for name in SKILLS[:count]:
            path = Path(folder) / name
            path.mkdir()
            text = f"Follow the rules of {name}.\n" * (size // (24 + len(name)))
            (path / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Rules for names.\n---\n{text}",
                                           encoding="utf-8")
            records.append(host.parse_skill(path).record(trusted=False))
        service = kernel_skills.SkillRuntime(records, host.skills_digest(records), None)
        for record in records:
            service.load(record["name"])
    return service


def _tell_host_facts(runtime, facts: Facts) -> None:
    """What the engine learns about the user's words and the run's edits, by its own functions."""
    import kernel_scoped_required as scoped

    if named_files := getattr(scoped, "named_files", None):
        runtime._scoped_required_named = named_files(
            [path for path in facts.files if path not in facts.checks], facts.task, "")
    if changed_files := getattr(scoped, "changed_files", None):
        rows = [{"file": path, "turn": len(facts.changed) - age} for age, path in enumerate(facts.changed)]
        runtime._scoped_required_changed = changed_files(runtime, rows)


def requests(state: dict):
    """(request or None, facts) for each step, on one runtime as in a run."""
    import kernel_skills

    before, skills = kernel_skills._active, _loaded_skill(state.get("skill", 0), state.get("skills", 1))
    kernel_skills._active = skills
    try:
        yield from _requests(state, skills)
    finally:
        kernel_skills._active = before


def _requests(state: dict, skills):
    from kernel_scoped_required import apply_memo
    from kernel_working_set_prepare import Blocked
    from kernel_working_set_snapshot import PreparationSnapshot

    files, task, changed = _files(state), _task(state), ()
    checks = tuple(path for path in (CHECK, CHECK_TOO) if path in files)
    runtime = SimpleNamespace(_scoped_required_checks=frozenset(checks), _scoped_required_skipped={})
    capture = SimpleNamespace(journal=SimpleNamespace(emit=lambda *_a, **_k: None), request_id="r")
    tokens = int(state["limit"] / BYTES_PER_TOKEN)
    chose, before = False, frozenset()
    for turn, step in enumerate(state["steps"], 1):
        reply, read = "", None
        if step["kind"] == "edit":
            path = NAMED if state.get("edit_named") and step["path"] == EDITED else step["path"]
            files = {**files, path: files[path] + f"\nEDITED_{turn} = True\n"}
            changed = (path, *(other for other in changed if other != path))
            reply = f"applied to {path}"
        elif step["kind"] != "start":
            reply = _text(f"{step['kind'].upper()}_{turn}", step["size"], step.get("style", "plain"))
        messages = [{"role": "system", "content": "system"}, {"role": "user", "content": task}]
        if skills is not None:
            messages += [{key: row[key] for key in ("role", "content")} for row in skills.messages()]
        if reply:
            content = reply
            if step["kind"] == "read":
                read = _slot(DATA, reply, 1_000, read=True)
                content = read.page
            messages += [{"role": "assistant", "content": None, "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": step["kind"], "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "t1", "content": content}]
        loaded = {name: skills.by_name[name].body for name in skills.resident} if skills is not None else {}
        facts = Facts(task, files, checks, _named(state), changed, reply,
                      tokens if state["counted"] else state["limit"], state["counted"],
                      loaded, tuple(getattr(skills, "omitted", ())), read=read is not None)
        _tell_host_facts(runtime, facts)
        order = [*checks, *sorted(path for path in files if path not in checks)]
        slots = [_slot(path, files[path], number) for number, path in enumerate(order, 1)]
        snapshot = PreparationSnapshot(
            json.dumps({"model": "scripted", "messages": messages, "max_tokens": 100}).encode(),
            tuple([*slots, *([read] if read else [])]), "r", turn,
            state["limit"] * 4 if state["counted"] else state["limit"], prompt_limit=tokens,
            source_first=True, hero_source_evidence=True)
        offered = apply_memo(runtime, snapshot, capture)
        result, chosen = _prepare(runtime, capture, offered, state, task)
        if isinstance(result, Blocked):
            yield None, facts
            continue
        sent = json.loads(result.wire)
        facts = replace(facts, chosen=chosen, before=before, fixed=len(json.dumps(
            {"model": "scripted", "messages": messages, "max_tokens": 100})))
        if skills is not None:
            # As after a real send: a skill the request did not carry is no longer loaded.
            skills.commit_delivery(sent["messages"])
        chose = chose or chosen
        before = frozenset(whole_files(sent, files)) if chose else frozenset()
        yield result.wire, facts


def run_state(state: dict, counts: Counter | None = None) -> tuple[dict[str, str], bool]:
    """Every property a state breaks, with the step, and whether one of its requests was full."""
    found, full, counts = {}, False, Counter() if counts is None else counts
    for number, (wire, facts) in enumerate(requests(state), 1):
        if wire is None:
            found.setdefault("P0 a request is built", f"step {number}: refused")
            continue
        filled = is_full(wire, facts)
        full = full or filled
        if filled:
            counts.update({"files chosen": facts.chosen, "small files promised": bool(promised(facts)),
                           "skill has room": _skills_fit(facts)})
            body = json.loads(wire)
            if skill_accepted(wire, body, facts):
                counts["accepted: skill left out for whole files"] += 1
            if not _shown(body, facts.reply):
                counts["reply cut"] += 1
                if why := files_before_reply(body, facts)[0]:
                    counts[f"reply cut beside: {why}"] += 1
        for title, what in broken(wire, facts).items():
            found.setdefault(title, f"step {number}: {what}")
    return found, full


# ---- a failing state, made smaller ----

def _smaller(state: dict):
    def changed(**fields):
        return {**copy.deepcopy(state), **fields}

    steps, files = state["steps"], state["files"]
    if len(files) > 3:
        yield changed(files=files[:len(files) // 2])
        yield changed(files=files[len(files) // 2:])
    for number in range(len(steps)):
        if len(steps) > 1:
            yield changed(steps=steps[:number] + steps[number + 1:])
    for number in range(len(files)):
        yield changed(files=files[:number] + files[number + 1:])
    if state["task_lines"]:
        yield changed(task_lines=0)
    if state["counted"]:
        yield changed(counted=False)
    for name, none in (("skill", 0), ("skills", 1), ("also_named", []), ("check_too", False), ("edit_named", False)):
        if state.get(name, none) != none:
            yield changed(**{name: none})
    for name, least in (("named_size", 10), ("check_size", 60)):
        if state[name] > least:
            yield changed(**{name: least})
    for number, row in enumerate(files):
        if row["size"] > 600:
            yield changed(files=[*files[:number], {**row, "size": max(600, row["size"] // 2)}, *files[number + 1:]])


def shrink(state: dict, title: str, breaks=run_state) -> tuple[dict, int]:
    """The smallest state found in MAX_TRIES that still breaks the same property."""
    tries, better = 0, True
    while better and tries < MAX_TRIES:
        better = False
        for candidate in _smaller(state):
            if tries >= MAX_TRIES:
                break
            # An edit of a file that was dropped cannot be replayed.
            paths = {EDITED, *(row["path"] for row in candidate["files"])}
            if any(step.get("path", EDITED) not in paths for step in candidate["steps"]):
                continue
            tries += 1
            if title in breaks(candidate)[0]:
                state, better = candidate, True
                break
    return state, tries


def _report(failures: dict[str, list[tuple[object, dict, str]]]) -> str:
    lines = []
    for title, rows in sorted(failures.items()):
        name, state, what = rows[0]
        small, tries = shrink(state, title)
        lines += [f"{title}: {len(rows)} states, {[row[0] for row in rows][:12]}", f"  {name}: {what}",
                  f"  smallest after {tries} tries: {json.dumps(small)}",
                  f"  there: {run_state(small)[0][title]}"]
    return "\n".join(lines)


def _check(states: list[tuple[object, dict]], counts: Counter | None = None) -> tuple[int, str]:
    failures, full = {}, 0
    for name, state in states:
        found, reached = run_state(state, counts)
        full += reached
        for title, what in found.items():
            failures.setdefault(title, []).append((name, state, what))
    return full, _report(failures)


# Required on Linux for now. macOS follows in a commit of its own once it has run there.
_LINUX = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="the full request test has not run on macOS yet")


@_LINUX
@pytest.mark.parametrize("part", range(PARTS))
def test_a_full_request_keeps_what_was_promised(part):
    only = os.environ.get("FULL_REQUEST_SEED")
    seeds = [int(only)] if only else range(part, SEEDS, PARTS)
    counts = Counter()
    full, report = _check([(seed, random_state(seed)) for seed in seeds], counts)
    print(f"FULL {full} of {len(seeds)} states; full requests with: {dict(counts)}")
    assert not report, "\n" + report
    # One seed proves nothing about the others, so a variable left in the environment cannot pass.
    assert not only, f"only seed {only} ran and it is good; unset FULL_REQUEST_SEED to run all {SEEDS}"
    assert full >= FULL_STATES * len(seeds), f"did not fill the request: {full} of {len(seeds)} states"
    live = ("files chosen", "small files promised", "skill has room", "reply cut")
    idle = [name for name in live if not counts[name]]
    assert not idle, f"never happened in a full request, so nothing was proven about: {idle}"


def _state(limit: int, sizes: list[int], steps: list[dict], **fields) -> dict:
    return {"limit": limit, "counted": False, "task_lines": 0, "named_size": 10, "check_size": 60,
            "files": [{"path": f"pkg/m{number:02d}.py", "size": size, "long": False}
                      for number, size in enumerate(sizes)], "steps": steps, **fields}


_NAMED_1000 = {"path": "pkg/n0.py", "size": 1_000, "style": "plain"}

# Failures found earlier, in their smallest form.
STORED = {
    # 0.12.53 listed the named 10-byte file instead of showing it: the read alone filled the request.
    "a read larger than the request": _state(12_000, [8_000, 2_500], [{"kind": "read", "size": 24_000}]),
    # It kept to that choice: the next request, with 24 bytes to answer, showed no file at all.
    "a small edit after such a read": _state(12_000, [8_000, 600], [
        {"kind": "read", "size": 24_000}, {"kind": "edit", "size": 60, "path": EDITED}]),
    # Asked for by the release owner: the change came just before a page that fills the request.
    "a small change, then a large page": {**_state(12_000, [8_000, 8_000, 2_500], [
        {"kind": "edit", "size": 60, "path": EDITED}, {"kind": "read", "size": 24_000}]),
        "files": [{"path": f"pkg/m0{n}.py", "size": 2_500, "long": True} for n in range(5)]},
    # The next two: the reply and the skills fit together, the small named file does not fit beside them,
    # so it was only listed. 0.12.52 showed it and dropped the skills. The reply has to give way.
    "a small named file beside two skills": json.loads(
        '{"limit": 12000, "counted": false, "task_lines": 0, "named_size": 10, "files": [{"path": '
        '"pkg/m00.py", "size": 600, "long": false}, {"path": "pkg/m01.py", "size": 2500, "long": false}, '
        '{"path": "pkg/m02.py", "size": 8000, "long": false}, {"path": "pkg/m03.py", "size": 2500, "long": '
        'false}, {"path": "pkg/m04.py", "size": 8000, "long": false}, {"path": "pkg/m05.py", "size": 8000, '
        '"long": false}], "check_size": 8400, "steps": [{"kind": "read", "size": 3600}], "skill": 3000, '
        '"skills": 2, "also_named": [{"path": "pkg/n0.py", "size": 300, "style": "empty"}, {"path": '
        '"pkg/n1.py", "size": 40, "style": "plain"}, {"path": "pkg/n2.py", "size": 1000, "style": "plain"}], '
        '"check_too": false, "edit_named": false}'),
    "a small named file where the skill just fits": _state(12_000, [8_000, 600], [
        {"kind": "read", "size": 9_300, "style": "long"}], skill=1_000, also_named=[_NAMED_1000]),
    # A named file of 1,002 bytes went in first, then the sum was no longer small: 310 bytes were only listed.
    "a small named file after a larger one": _state(12_000, [2_500, 600], [
        {"kind": "read", "size": 3_600, "style": "long"}], task_lines=60, named_size=400, skill=3_000, also_named=[
            {**_NAMED_1000, "style": "no newline"}, {"path": "pkg/n1.py", "size": 300, "style": "plain"},
            {"path": "pkg/n2.py", "size": 1_000, "style": "plain"}]),
    # The file would leave the reply less text than it takes itself, so it is listed.
    "a large named file beside a large read": _state(12_000, [600], [{"kind": "read", "size": 24_000}],
                                                     also_named=[{**_NAMED_1000, "size": 7_500}]),
    # 0.12.53: an unnamed small file was shown although it cost the skill.
    "a skill beside a large changed file": json.loads(
        '{"limit": 12000, "counted": false, "task_lines": 0, "named_size": 10, "files": [{"path": '
        '"pkg/m00.py", "size": 600, "long": false}, {"path": "pkg/m01.py", "size": 600, "long": false}, '
        '{"path": "pkg/m02.py", "size": 600, "long": false}, {"path": "pkg/m03.py", "size": 2500, "long": '
        'false}, {"path": "pkg/m04.py", "size": 8000, "long": false}], "check_size": 60, "steps": [{"kind": '
        '"read", "size": 3600}, {"kind": "output", "size": 6000}, {"kind": "edit", "size": 60, "path": '
        '"pkg/m04.py"}, {"kind": "small", "size": 200}], "skill": 1000}'),
    # 0.12.53: files kept from the choice for request 1 all fitted, so request 2 did not choose again and lost
    # the skill.
    "a skill in the request after the choice": json.loads(
        '{"limit": 16000, "counted": true, "task_lines": 60, "named_size": 10, "files": [{"path": '
        '"pkg/m00.py", "size": 600, "long": false}, {"path": "pkg/m01.py", "size": 600, "long": false}, '
        '{"path": "pkg/m02.py", "size": 2500, "long": false}, {"path": "pkg/m03.py", "size": 8000, "long": '
        'false}, {"path": "pkg/m04.py", "size": 8000, "long": false}, {"path": "pkg/m05.py", "size": 8000, '
        '"long": false}], "check_size": 11200, "steps": [{"kind": "start", "size": 0}, {"kind": "read", '
        '"size": 8000}, {"kind": "output", "size": 8000}, {"kind": "output", "size": 32000}, {"kind": "read", '
        '"size": 8000}], "skill": 1000}'),
    # 0.12.53: as above, with a read that is cut.
    "a skill beside a large check file": json.loads(
        '{"limit": 16000, "counted": false, "task_lines": 0, "named_size": 10, "files": [{"path": '
        '"pkg/m00.py", "size": 2500, "long": false}, {"path": "pkg/m01.py", "size": 2500, "long": false}], '
        '"check_size": 11200, "steps": [{"kind": "read", "size": 4800}, {"kind": "small", "size": 200}, '
        '{"kind": "read", "size": 8000}, {"kind": "read", "size": 8000}, {"kind": "edit", "size": 60, "path": '
        '"pkg/labels.py"}], "skill": 1000}'),
}

# States that were once red, each as it was found.
ONCE_RED = {
    "unnamed small files cost the skill, in a draft of the fix": _state(
        16_000, [2_500, 600, 600, 8_000], [{"kind": "read", "size": 4_800}], task_lines=60, named_size=400,
        check_size=11_200, skill=6_000),
    "unnamed small files cost the skill beside a large check file": _state(
        16_000, [8_000, 600, 600, 2_500, 600, 2_500], [{"kind": "read", "size": 4_800}], counted=True,
        task_lines=60, named_size=400, check_size=11_200, skill=3_000),
    "unnamed small files cost a large skill beside a long read": _state(
        12_000, [2_500, 600, 2_500, 600, 600, 2_500, 2_500], [{"kind": "read", "size": 9_600}], counted=True,
        check_size=8_400, skill=6_000),
    "unnamed small files cost the skill beside a long task": _state(
        12_000, [600, 2_500, 2_500, 8_000, 600], [{"kind": "read", "size": 9_600}], counted=True, task_lines=60,
        skill=3_000),
    "unnamed small files cost the skill beside a longer read": _state(
        12_000, [2_500, 600, 2_500, 600, 600, 2_500, 8_000], [{"kind": "read", "size": 12_000}], counted=True,
        named_size=400, skill=3_000),
    "files kept from request 1 cost the skill in request 3": _state(
        12_000, [600, 8_000, 2_500, 600, 8_000, 8_000, 2_500], [{"kind": "read", "size": 9_600}, {"kind": "small",
        "size": 200}, {"kind": "output", "size": 6_000}], counted=True, skill=6_000),
    "files kept from request 1 cost two skills in request 2": _state(
        12_000, [600, 2_500, 2_500, 600, 8_000, 600, 600], [{"kind": "start", "size": 0}, {"kind": "edit", "size":
        60, "path": "pkg/labels.py"}, {"kind": "small", "size": 200}], task_lines=60, skill=1_000, skills=2),
    "0.12.52 refused the first request": _state(
        12_000, [8_000, 8_000, 600, 2_500, 8_000, 2_500, 2_500], [{"kind": "read", "size": 3_600}, {"kind": "read",
        "size": 12_000}, {"kind": "small", "size": 200}, {"kind": "edit", "size": 60, "path": "pkg/labels.py"},
        {"kind": "edit", "size": 60, "path": "pkg/labels.py"}], task_lines=60, named_size=400, check_size=8_400,
        skill=6_000),
    "a changed file among 46 was neither shown nor listed": _state(
        16_000, [600] * 46, [{"kind": "read", "size": 32_000}, {"kind": "edit", "size": 60, "path": "pkg/m45.py"},
        {"kind": "small", "size": 200}, {"kind": "read", "size": 32_000}, {"kind": "edit", "size": 60, "path":
        "pkg/labels.py"}], task_lines=60, skill=6_000),
    "a small named file was only listed beside two skills, with a tokenizer": _state(
        16_000, [8_000, 600, 600, 2_500, 600, 2_500], [{"kind": "read", "size": 14_603}], counted=True,
        task_lines=60, named_size=400, check_size=11_200, skill=3_000, skills=2, also_named=[{"path": "pkg/n0.py",
        "size": 1_000, "style": "empty"}, {"path": "pkg/n1.py", "size": 300, "style": "long"}, {"path": "pkg/n2.py",
        "size": 40, "style": "long"}]),
    "a small named file was only listed beside one skill": _state(
        12_000, [600, 8_000, 8_000, 600], [{"kind": "read", "size": 4_836}, {"kind": "read", "size": 24_000},
        {"kind": "read", "size": 12_000}, {"kind": "small", "size": 200}, {"kind": "output", "size": 6_000}],
        task_lines=60, named_size=400, skill=3_000),
    "an output that shares the room with 46 small files keeps just 2,000 bytes": _state(
        24_000, [600] * 46, [{"kind": "read", "size": 31_025}, {"kind": "output", "size": 48_000}, {"kind": "edit",
        "size": 60, "path": "pkg/labels.py"}], counted=True, task_lines=60),
}

# The size at which a request is full without a tokenizer in both shipped profiles.
REAL = 98_400
REAL_SIZE = {
    "large read": _state(REAL, [24_000] * 5, [{"kind": "read", "size": 120_000}], task_lines=60),
    "long output": _state(REAL, [24_000] * 5, [{"kind": "output", "size": 63_000}]),
    "large read with a skill": _state(REAL, [24_000] * 5, [
        {"kind": "read", "size": 120_000}, {"kind": "output", "size": 63_000}, {"kind": "small", "size": 200},
    ], skill=6_000),
    "named file near the bound": _state(REAL, [24_000] * 5, [{"kind": "read", "size": 120_000}], named_size=7_900),
    # As the two stored states with a small named file beside skills.
    "named file of 7,900 where the skill just fits": _state(REAL, [100_000], [{"kind": "read", "size": 84_000}],
                                                            skill=6_000, also_named=[{**_NAMED_1000, "size": 7_900}]),
    "named file of 1,000 where the skill just fits": _state(REAL, [100_000], [{"kind": "read", "size": 86_000}],
                                                            skill=6_000, also_named=[_NAMED_1000]),
    **{f"small files after a larger one, read of {size:,}": _state(
        REAL, [100_000], [{"kind": "read", "size": size}], task_lines=60, named_size=2_000, skill=6_000, also_named=[
            {**_NAMED_1000, "size": 8_500}, {"path": "pkg/n1.py", "size": 1_500, "style": "plain"},
            {"path": "pkg/n2.py", "size": 2_400, "style": "plain"}]) for size in (72_000, 73_500)},
    "large check file": _state(REAL, [24_000] * 3, [{"kind": "read", "size": 97_000}], check_size=45_000),
    "edit after a large read": _state(REAL, [30_000] * 4, [
        {"kind": "read", "size": 200_000}, {"kind": "edit", "size": 60, "path": EDITED},
        {"kind": "output", "size": 120_000}]),
}


# In these the reply and the skills fit together, but not the small files beside them.
BAND = ("a small named file beside two skills", "a small named file where the skill just fits",
        "named file of 7,900 where the skill just fits", "named file of 1,000 where the skill just fits")
FIXED = {**STORED, **ONCE_RED, **REAL_SIZE}


@_LINUX
@pytest.mark.parametrize("name", FIXED)
def test_a_known_full_request_keeps_what_was_promised(name):
    full, report = _check([(name, FIXED[name])])
    assert not report, "\n" + report
    assert full, "did not fill the request"


# ---- the properties can tell a good request from a broken one ----

FACTS = Facts(task="Set VALUE.\n- Keep the rest.\n",
              files={NAMED: "VALUE = 1\n", EDITED: "TITLE = 'new'\n", "pkg/big.py": "BIG = 1\n" * 500,
                     "pkg/other.py": "OTHER = 1\n" * 300, CHECK: "CASE = 1\n"},
              checks=(CHECK,), named=(NAMED,), changed=(EDITED,), reply="row\n" * 1_000,
              limit=7_000, counted=False, fixed=7_500, chosen=True)
SKILL_TEXT = "Keep the public names.\n" * 20
ROWS = ["- pkg/big.py (4000 bytes)", "- and 1 more editable files (3000 bytes); search to find them"]


def _body(*, task=FACTS.task, shown=(NAMED, EDITED, CHECK), rows=ROWS, reply=FACTS.reply[:3_000], extra="") -> bytes:
    messages = [{"role": "user", "content": task},
                *({"role": "user", "content": page(path, FACTS.files[path])} for path in shown),
                {"role": "user", "content": "\n".join([INDEX, *rows])}, {"role": "tool", "content": reply + extra}]
    return json.dumps({"messages": messages}).encode()


@_LINUX
@pytest.mark.parametrize("name", BAND)
def test_a_skill_that_just_fits_stays_whole_beside_a_small_file(name):
    """The reply gives way, not the skill: a notice in its place is a fault here."""
    (wire, facts), = requests(FIXED[name])
    body = json.loads(wire)
    assert _skills_fit(facts) and _need(facts, promised(facts), list(facts.skills)) > 0, "outside the band"
    assert [skill for skill, text in facts.skills.items() if not _shown(body, text)] == []
    assert set(promised(facts)) <= whole_files(body, facts.files)
    assert files_before_reply(body, facts) == ("", set()), "nothing else may shorten the reply here"


def test_the_engine_has_every_part_the_requests_are_built_with():
    """Older releases lack some of them and are still driven, but here a missing one is a fault."""
    import kernel_scoped_required as scoped
    from kernel_working_set_omission import prepare_omission, request_loss

    assert all(map(callable, (request_loss, scoped.costs_held_text, scoped.named_files, scoped.changed_files)))
    assert "keep_task" in inspect.signature(prepare_omission).parameters
    assert "ordinary_bytes" in inspect.signature(scoped.narrow).parameters
    assert _loaded_skill(1_000).omitted is not None


def test_a_good_request_breaks_no_property():
    assert broken(_body(), FACTS) == {}


@pytest.mark.parametrize(("titles", "change"), [
    (["P1 whole task"], {"task": "Set VALUE.\n"}),
    (["P2 named or changed file is whole or listed", "P3 small named file is whole", "P5 files left out are told"],
     {"shown": (EDITED, CHECK)}),
    (["P3 small named file is whole"], {"shown": (EDITED, CHECK), "rows": [*ROWS, f"- {NAMED} (10 bytes)"]}),
    (["P3 small changed file is whole"], {"shown": (NAMED, CHECK), "rows": [*ROWS, f"- {EDITED} (14 bytes)"]}),
    (["P3 small check file is whole"], {"shown": (NAMED, EDITED), "rows": [*ROWS, f"- {CHECK} (9 bytes)"]}),
    (["P5 files left out are told"], {"rows": ROWS[:1]}),
    (["P5 files left out are told"], {"rows": [*ROWS, f"- {CHECK} (9 bytes)"]}),
    (["P5 files left out are told"], {"rows": ["- pkg/big.py (12 bytes)", ROWS[1]]}),
    (["P11 the reply gives way no more than needed", "P6 newest reply is useful"], {"reply": FACTS.reply[:800]}),
    (["P7 within the limit"], {"extra": "x" * 7_000}),
], ids=["task cut", "file gone", "named only listed", "changed only listed", "check only listed",
        "count missing", "whole and listed",
        "wrong size", "reply cut", "too large"])
def test_a_broken_request_breaks_its_property(titles, change):
    assert sorted(broken(_body(**change), FACTS)) == titles


LEFT_OUT = f"{SKILL_NOTICE}\nskill body {SKILL} omitted for budget"


@pytest.mark.parametrize(("row", "fits", "good"), [
    (f"{SKILL_HEAD}{SKILL} (sha256 1)\n{SKILL_TEXT}", True, True),
    (f"{SKILL_HEAD}{SKILL} (sha256 1)\n{SKILL_TEXT[:200]}", False, False),
    ("an ordinary message", False, False),
    (LEFT_OUT, False, True),
    (LEFT_OUT, True, False),
], ids=["whole", "cut", "missing", "no room", "room taken by files"])
def test_a_loaded_skill_never_gives_way_to_a_file(row, fits, good):
    body = json.loads(_body())
    body["messages"].insert(1, {"role": "user", "content": row})
    facts = replace(FACTS, limit=9_000, skills={SKILL: SKILL_TEXT}, reply=FACTS.reply[:3_000],
                    fixed=3_000 if fits else 20_000)
    found = broken(json.dumps(body).encode(), facts)
    assert list(found) == ([] if good else ["P9 loaded skill is kept"])


READ = "".join(f"row {number}\n" for number in range(800))


def _on(line: int, path: str = DATA) -> str:
    return f'Continue with: read(path="{path}", start_line={line}). Use the returned cursor.\nCaptured source prefix:\n'


@pytest.mark.parametrize(("lines", "need", "note", "read", "good"), [
    (800, 0, "", True, True),
    (700, 0, _on(701), True, True),
    (400, 3_000, _on(401), True, True),
    (400, 0, _on(401), True, False),
    (400, 0, "", False, False),
    (400, 3_000, "", False, True),
    (400, 3_000, "", True, False),
    (400, 3_000, _on(450), True, False),
    (400, 3_000, _on(401, "pkg/other.py"), True, False),
], ids=["whole", "short cut", "needed", "cut too far", "output cut too far", "output needed", "no way on",
        "lines skipped", "another file"])
def test_a_reply_gives_way_no_more_than_needed(lines, need, note, read, good):
    kept = "".join(READ.splitlines(keepends=True)[:lines])
    body = _body(reply=kept)
    if note:
        body = body.replace(json.dumps(kept).encode(), json.dumps(note + kept).encode())
    facts = replace(FACTS, reply=READ, read=read, chosen=True)
    facts = replace(facts, fixed=int(facts.fixed + need - _need(facts, promised(facts), [])))
    assert ("P11 the reply gives way no more than needed" in broken(body, facts)) is not good


def test_what_stands_before_the_reply_is_named_and_still_bounded():
    """Files that may shorten the reply do so by their own size only."""
    late = replace(FACTS, chosen=False, before=frozenset({"pkg/other.py"}))
    body = json.loads(_body(shown=(*FACTS.checks, NAMED, EDITED, "pkg/other.py")))
    assert files_before_reply(body, late) == ("files stay from an earlier choice", {"pkg/other.py"})
    assert files_before_reply(body, FACTS) == ("", set())
    assert files_before_reply(body, replace(late, before=frozenset({NAMED}))) == ("", set()), "it was not there before"
    assert files_before_reply(json.loads(_body(shown=tuple(FACTS.files))), FACTS)[0] == "every file fits"
    large = replace(FACTS, changed=("pkg/other.py",))
    assert files_before_reply(body, large) == (
        "a large named or changed file, and the reply keeps as much", {"pkg/other.py"})
    short = json.loads(_body(shown=(CHECK, NAMED, "pkg/other.py"), reply=FACTS.reply[:2_500]))
    assert files_before_reply(short, large) == ("", set())
    assert _reply_fault(body, late) == "" and _reply_fault(body, replace(late, fixed=2_000))


def test_an_accepted_loss_of_a_skill_needs_every_file_whole_and_no_room():
    body = json.loads(_body(shown=tuple(FACTS.files)))
    body["messages"].append({"role": "user", "content": LEFT_OUT})
    wire, facts = json.dumps(body).encode(), replace(FACTS, skills={SKILL: SKILL_TEXT}, fixed=3_000)
    facts = replace(facts, limit=len(wire) + 100)
    assert skill_accepted(wire, body, facts)
    assert not skill_accepted(wire, json.loads(_body()), facts), "a file is left out"
    assert not skill_accepted(wire, body, replace(facts, limit=len(wire) + 2_000)), "the skill has room"


def test_each_small_file_is_promised_by_itself_and_a_request_with_room_is_not_full():
    beside = replace(FACTS, changed=("pkg/big.py", EDITED))
    assert promised(beside) == (NAMED, EDITED, CHECK) and broken(_body(), beside) == {}
    listed = _body(shown=(EDITED, CHECK), rows=[*ROWS, f"- {NAMED} (10 bytes)"])
    assert list(broken(listed, beside)) == ["P3 small named file is whole"]
    larger = replace(FACTS, named=("pkg/big.py", NAMED))
    assert promised(larger) == (NAMED, EDITED, CHECK), "a larger file uses up nothing"
    assert promised(replace(FACTS, limit=250)) == (NAMED, EDITED), "the sum is bounded, named files come first"
    assert is_full(_body(extra="x" * 2_000), FACTS) and not is_full(_body(), replace(FACTS, limit=70_000))
    assert "P7 within the limit" in broken(_body(), replace(FACTS, limit=700, counted=True))


def test_shrinking_keeps_the_same_property_and_stops():
    start = _state(12_000, [8_000] * 6, [{"kind": "read", "size": 9_000}, {"kind": "small", "size": 200}])
    calls = []

    def breaks(state):
        calls.append(state)
        # Another property breaks for every state; only the one asked for may lead.
        return ({"other": "", **({"asked": ""} if len(state["files"]) >= 2 else {})}, True)

    small, tries = shrink(start, "asked", breaks)
    assert len(small["files"]) == 2 and len(small["steps"]) == 1
    assert {row["size"] for row in small["files"]} == {600} and tries == len(calls) <= MAX_TRIES
