"""A copy of an older release that no longer calls a current passing result stale.

Up to 0.12.52 a request could carry this block although the required tests had passed on the files
as they are now:

    [STATEFRAME compact refusal]
    code=STALE_EVIDENCE; stale item=<check>; available refresh action=read <check>
    [/STATEFRAME compact refusal]

b38e5091 (0.12.53) leaves it out. Digests, sizes and later message numbers follow from the text, so
a comparison cannot cut the block out of the finished request. The copy leaves it out where the old
engine writes it, and the rest of the old engine then runs as released.

Only this text is left out, and only while the old engine itself reports its required tests as
satisfied. A block with another code or item, or beside a failing or missing result, stays, and the
comparison fails on it, as on every other difference.
"""
from __future__ import annotations

import shutil
from pathlib import Path

WRITER = Path("src/stateframe/engine/kernel_refusal_compact.py")
RECORD = "left-out-notices.txt"
_PATCH = '''

import re as _re

_released_render = render
_CURRENT_RESULT_CALLED_STALE = _re.compile(
    _re.escape(START) + r"\\ncode=STALE_EVIDENCE; stale item=([^;\\n]+); "
    r"available refresh action=read \\1\\n" + _re.escape(END))


def render(runtime, decision, tools):
    text = _released_render(runtime, decision, tools)
    if not _CURRENT_RESULT_CALLED_STALE.fullmatch(text) or runtime.public_test_verdict().state != "SATISFIED":
        return text
    with open({record!r}, "a", encoding="utf-8") as record:
        record.write(text.splitlines()[1] + "\\n")
    return ""
'''


def without_stale_notice(released: Path, destination: Path) -> Path:
    """Copy ``released`` to ``destination``, a new folder, and leave out the block there."""
    shutil.copytree(released, destination, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
    writer = destination / WRITER
    source = writer.read_text(encoding="utf-8")
    assert source.count("\ndef render(runtime: object, decision: object, tools: object) -> str:\n") == 1
    writer.chmod(0o644)
    writer.write_text(source + _PATCH.format(record=str(destination / RECORD)), encoding="utf-8")
    return destination


def notices_left_out(tree: Path) -> list[str]:
    """Return the blocks left out so far. None means that the comparison no longer needs this copy."""
    record = tree / RECORD
    return record.read_text(encoding="utf-8").splitlines() if record.exists() else []
