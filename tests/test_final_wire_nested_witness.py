"""A ranged read nested in a whole-file read-page carrier shares one message index.

Both capture witnesses then name the same carrier. The verifier must accept the
carrier when ANY witness validates it, whatever the order, and must still reject
a carrier that no witness validates.
"""
from __future__ import annotations

import hashlib
import json

import kernel_request_source_window as win
from kernel_read_receipts import ReceiptIdentity
from kernel_working_set_render import CarrierWitness

PATH = "pkg/mod.py"
SRC = "".join(f"line {i}\n" for i in range(1, 13))
LINES = SRC.splitlines(keepends=True)
REV = win.source_revision(SRC)


def _carrier() -> tuple[str, int]:
    n = len(LINES)
    header = (f"[read page] path={PATH} revision={REV} lines=1-{n}/{n} requested=whole "
              f"effective=lines:1-{n}@0:{len(LINES[-1])} clip=none "
              f"chars={len(SRC)} bytes={len(SRC.encode())} "
              "truncated=false decoded_with_replacement=false")
    content = f"{header}\nmore=false\n{SRC}"
    return content, len(f"{header}\nmore=false\n".encode())


def _identity(first: int, last: int) -> ReceiptIdentity:
    payload = "".join(LINES[first - 1:last]).encode()
    start = len("".join(LINES[:first - 1]).encode())
    return ReceiptIdentity(PATH, REV, first, last, start, start + len(payload),
                           hashlib.sha256(payload).hexdigest(), None)


def _witness(slot: str, first: int, last: int, content: str, base: int,
             *, sha: str | None = None) -> CarrierWitness:
    ident = _identity(first, last)
    return CarrierWitness(
        slot, (slot + "-ob",), ident, "FULL", 1, 0, len(content.encode()),
        sha or hashlib.sha256(content.encode()).hexdigest(),
        base + ident.byte_start, base + ident.byte_end, b"")


def _verify(witnesses: tuple[CarrierWitness, ...], content: str) -> dict[str, object]:
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": content}]
    plan = {
        "units": [{"path": PATH, "start_line": 1, "end_line": len(LINES)}],
        "paths": [PATH], "revisions": {PATH: REV},
        "workspace_authorization": {"scope": "s", "generation": "g"},
        "deferred_paths": [], "source_contents": {PATH: SRC},
    }
    return win.verify_final_source_delivery(
        plan, messages, sources={PATH: SRC},
        payload=json.dumps({"messages": messages}).encode(),
        verified_capture_witnesses=witnesses)


def _kinds(receipt: dict[str, object]) -> list[object]:
    return [f.get("kind") for f in receipt.get("proof_failures", [])]


def _fixture() -> tuple[str, CarrierWitness, CarrierWitness]:
    content, base = _carrier()
    whole = _witness("A", 1, len(LINES), content, base)
    nested = _witness("B", 4, 8, content, base)
    return content, whole, nested


def test_whole_then_nested_witness_is_complete() -> None:
    content, whole, nested = _fixture()
    receipt = _verify((whole, nested), content)
    assert win.source_delivery_satisfied(receipt), _kinds(receipt)


def test_nested_then_whole_witness_is_complete() -> None:
    content, whole, nested = _fixture()
    assert win.source_delivery_satisfied(_verify((nested, whole), content))


def test_whole_witness_alone_is_complete() -> None:
    content, whole, _ = _fixture()
    assert win.source_delivery_satisfied(_verify((whole,), content))


def test_nested_witness_alone_stays_partial() -> None:
    content, _, nested = _fixture()
    receipt = _verify((nested,), content)
    assert not win.source_delivery_satisfied(receipt)
    assert "final_wire_proof_missing" in _kinds(receipt)


def test_all_invalid_witnesses_still_fail() -> None:
    content, whole, nested = _fixture()
    bad = "0" * 64
    receipt = _verify((_witness("A", 1, len(LINES), content, 0, sha=bad),
                       _witness("B", 4, 8, content, 0, sha=bad)), content)
    assert not win.source_delivery_satisfied(receipt)
    assert "final_wire_proof_missing" in _kinds(receipt)
    tampered = content.replace("line 5", "line X")
    assert not win.source_delivery_satisfied(_verify((whole, nested), tampered))
