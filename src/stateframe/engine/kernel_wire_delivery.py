"""Delivered-bytes receipts for host content that must reach the model.

A journal event written when content is computed or appended to the local history proves
nothing about the wire: StateFrame rebuilds each request from its frame, and 0.12.0 runs
journaled eight clause-attach events while 0 of 314 wire requests carried the block.
Every content-attaching switch registers what it expects on the wire; the final serialized
request (the exact bytes sent) settles it: `<name>_delivered` with the delivered byte count,
or a loud `content_delivery_missed` / `content_delivery_lost`.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256

MAX_MISSES = 2          # direct marker checks expire after this many solver misses
# Main-loop requests the solver reads (a green edit is followed by TERMINAL_SUBMIT); side calls
# (design call, decide2, spec extraction, acceptance-test author) never count.
SOLVER_PURPOSES = (None, "", "ORDINARY", "TERMINAL_SUBMIT")


@dataclass
class Expectation:
    name: str
    marker: bytes
    content_bytes: int
    detail: dict[str, object] = field(default_factory=dict)
    misses: int = 0
    delivered: bool = False


@dataclass
class _RequestContent:
    text: str
    expectation: Expectation
    on_delivery: Callable[[], None] | None
    missed_requests: set[str] = field(default_factory=set)
    # Run-wide blocks only: rebuild ``source`` for the request being frozen, or drop it with None.
    revise: Callable[[str], str | None] | None = None
    source: str = ""
    settle_at_submission: bool = True


_PENDING: list[Expectation] = []
_REQUEST_CONTENT: dict[str, dict[str, _RequestContent]] = {}


def expect(name: str, marker: str, *, content_bytes: int, **detail: object) -> Expectation | None:
    """Register content that the next solver request must carry (marker = a unique substring)."""
    if not marker:
        return None
    item = Expectation(name, marker.encode("utf-8"), int(content_bytes), dict(detail))
    _PENDING.append(item)
    return item


def pending() -> tuple[Expectation, ...]:
    return (*_PENDING, *(item.expectation for item in _CARRY),
            *(item.expectation for group in _REQUEST_CONTENT.values()
              for item in group.values() if item.settle_at_submission and not item.expectation.delivered))


def reset() -> None:
    _PENDING.clear()
    reset_carry()


def _json_marker(marker: bytes) -> bytes:
    """The marker as it appears inside a JSON string (json.dumps default ensure_ascii)."""
    return json.dumps(marker.decode("utf-8"))[1:-1].encode("ascii")


def settle(wire: bytes, *, call_purpose: object, journal: object, request_id: str | None,
           submitted: bool | None = None) -> int:
    """Settle carry at submission and direct marker expectations at serialization.

    A caller supplying only final wire (no phase) checks both kinds of receipt.
    """
    if call_purpose not in SOLVER_PURPOSES:
        return 0
    emit = getattr(journal, "emit", None)
    delivered = 0
    if submitted is not False:
        delivery = _CARRIED.get(request_id)
        if delivery is None:
            # A submission that bypassed insertion still owes a receipt for its
            # offers. Freeze them before a transport retry can see later offers.
            delivery = _CarriedRequest(_offered(request_id), ())
            if request_id is not None:
                _CARRIED[request_id] = delivery
        waiting = [block for block in delivery.offered
                   if block.settle_at_submission and not block.expectation.delivered]
        if waiting:
            messages = _message_texts(wire)
            present = {id(block) for block in waiting
                       if any(block.text in message for message in messages)}
            carried = [block.expectation for block in delivery.inserted if id(block) in present]
            if carried and callable(emit):
                emit("carried_content_on_wire", dispatch=False, request_id=request_id,
                     body_sha256="sha256:" + sha256(wire).hexdigest(),
                     contents=[item.name for item in carried],
                     content_bytes=sum(item.content_bytes for item in carried))
            for block in waiting:
                item = block.expectation
                if id(block) not in present:
                    if request_id is not None:
                        if request_id in block.missed_requests:
                            continue
                        block.missed_requests.add(request_id)
                    item.misses += 1
                    if callable(emit):
                        emit("content_delivery_missed", dispatch=False, request_id=request_id,
                             content=item.name, content_bytes=item.content_bytes,
                             misses=item.misses, **item.detail)
                    continue
                item.delivered = True
                delivered += 1
                if callable(emit):
                    emit(f"{item.name}_delivered", dispatch=False, request_id=request_id,
                         content_bytes=item.content_bytes, **item.detail)
                if block.on_delivery is not None:
                    callback, block.on_delivery = block.on_delivery, None
                    callback()
            _CARRY[:] = [block for block in _CARRY if not block.expectation.delivered]
    for item in list(_PENDING) if submitted is not True else ():
        if item.marker in wire or _json_marker(item.marker) in wire:
            delivered += 1
            _PENDING.remove(item)
            item.delivered = True
            if callable(emit):
                emit(f"{item.name}_delivered", dispatch=False, request_id=request_id,
                     content_bytes=item.content_bytes, **item.detail)
            continue
        item.misses += 1
        if callable(emit):
            emit("content_delivery_missed", dispatch=False, request_id=request_id, content=item.name,
                 content_bytes=item.content_bytes, misses=item.misses, **item.detail)
        if item.misses >= MAX_MISSES:
            _PENDING.remove(item)
            if callable(emit):
                emit("content_delivery_lost", dispatch=False, request_id=request_id, content=item.name,
                     content_bytes=item.content_bytes, **item.detail)
    return delivered


__all__ = ("Expectation", "MAX_MISSES", "expect", "pending", "reset", "settle")


# Run-wide offers remain eligible until delivery. Scoped offers belong to their
# producer and request, so a missed slot can offer the same work on a new request.
@dataclass(frozen=True)
class _CarriedRequest:
    offered: tuple[_RequestContent, ...]
    inserted: tuple[_RequestContent, ...]

    def retained(self, shed: int) -> tuple[_RequestContent, ...]:
        if shed <= 0:
            return self.inserted
        # Rank by UTF-8 block size, with later offers losing ties. Preserve the
        # original order of survivors so the carrier stays reproducible.
        ranked = sorted(range(len(self.inserted)),
                        key=lambda index: (-self.inserted[index].expectation.content_bytes, -index))
        dropped = set(ranked[:shed])
        return tuple(block for index, block in enumerate(self.inserted) if index not in dropped)


_CARRY: list[_RequestContent] = []
_CARRIED: dict[str | None, _CarriedRequest] = {}


def carry(name: str, text: str, *, marker: str | None = None, request_id: str | None = None,
          on_delivery: Callable[[], None] | None = None,
          revise: Callable[[str], str | None] | None = None,
          settle_at_submission: bool = True, **detail: object) -> Expectation | None:
    """Register a complete block for a specific solver request or the next solver send."""
    text = str(text or "").strip()
    if not text:
        return None
    if not settle_at_submission and (not request_id or on_delivery is not None or revise is not None):
        raise ValueError("response-owned content must be request-local and have no submission callback")
    first = marker or text.splitlines()[0][:160]
    expectation = Expectation(name, first.encode("utf-8"), len(text.encode("utf-8")), dict(detail))
    block = _RequestContent(text, expectation, on_delivery, revise=revise, source=text,
                            settle_at_submission=settle_at_submission)
    if request_id:
        slot = _REQUEST_CONTENT.setdefault(request_id, {}).setdefault(name, block)
        return slot.expectation
    _CARRY.append(block)
    return expectation


def response_owned_block_present(name: str, text: str, wire: bytes, *, request_id: str) -> bool:
    """Confirm the fitter actually inserted the offered block in this final wire."""
    delivery = _CARRIED.get(request_id)
    if delivery is None or not any(
        not block.settle_at_submission and block.expectation.name == name and block.text == text
        for block in delivery.inserted
    ):
        return False
    return any(text in message for message in _message_texts(wire))


@dataclass
class RepeatedNotice:
    """Carry a notice on a fixed number of solver requests that actually show it."""

    text: str
    remaining: int

    def queue(self, name: str, *, request_id: str, journal: object) -> None:
        if self.remaining <= 0:
            return

        def delivered() -> None:
            self.remaining -= 1
            journal.emit(f"{name}_on_wire", dispatch=False, request_id=request_id,
                         remaining=self.remaining)

        # The scoped offer keeps its first callback, including through floor
        # fitting and transport retries. A shed block can be offered next turn.
        carry(name, self.text, request_id=request_id, on_delivery=delivered)


def _offered(request_id: str | None) -> tuple[_RequestContent, ...]:
    return (*_CARRY, *_REQUEST_CONTENT.get(request_id or "", {}).values())


def carried_pending(request_id: str | None = None) -> tuple[tuple[str, str], ...]:
    return tuple((block.expectation.name, block.text) for block in _offered(request_id))


def carried_revisers() -> tuple[Callable[[str], str | None], ...]:
    """The revision hooks of the run-wide blocks still waiting for delivery."""
    return tuple(block.revise for block in _CARRY if block.revise is not None)


def _revise_carried() -> None:
    for block in list(_CARRY):
        if block.revise is None:
            continue
        text = block.revise(block.source)
        if text is None:
            _CARRY.remove(block)
        else:
            block.text = text
            block.expectation.content_bytes = len(text.encode("utf-8"))


def _carrier_text(blocks: Sequence[_RequestContent]) -> str:
    return "\n\n".join(block.text for block in blocks)


def carrier_fitter(body: Mapping[str, object], byte_limit: int) -> Callable[[str], bool]:
    """Price scoped text against the remaining envelope after intact queued content."""
    base = _carrier_text(_CARRY)
    prefix = base + "\n\n" if base else ""
    reserved = {**body, "messages": [*body["messages"], {"role": "user", "content": prefix}]}
    headroom = byte_limit - len(json.dumps(reserved).encode("utf-8"))

    def fits(text: str) -> bool:
        return len(_json_marker(text.encode("utf-8"))) <= headroom

    return fits


def _texts(messages: object) -> tuple[str, ...]:
    if not isinstance(messages, list):
        return ()
    return tuple(content for message in messages if isinstance(message, dict)
                 and isinstance(content := message.get("content"), str))


def _message_texts(wire: bytes) -> tuple[str, ...]:
    try:
        body = json.loads(wire)
    except (ValueError, RecursionError):
        return ()
    return _texts(body.get("messages") if isinstance(body, dict) else body)


def has_carried_blocks(*, request_id: str, shed: int) -> bool:
    """Whether a frozen plan still has blocks for the allocator to fit."""
    delivery = _CARRIED.get(request_id)
    return delivery is not None and len(delivery.inserted) > shed


def carried_fits(wire: bytes, *, request_id: str, shed: int) -> bool:
    """Check that the measured envelope kept each retained block in a message."""
    delivery = _CARRIED.get(request_id)
    retained = delivery.retained(shed) if delivery is not None else ()
    if not retained:
        return True
    messages = _message_texts(wire)
    return all(any(block.text in message for message in messages) for block in retained)


def carries_offered_block(content: object) -> bool:
    """Whether message text holds a block frozen into a carried request."""
    if not isinstance(content, str) or not content:
        return False
    return any(block.text in content
               for delivery in _CARRIED.values() for block in delivery.inserted)


def append_carried(messages: object, *, request_id: str | None, call_purpose: object,
                   journal: object = None, newest_suffix: Sequence[Mapping[str, object]] = (),
                   shed: int = 0) -> bool:
    """Insert the frozen carrier, with whole-block reductions on floor retries.

    The journal argument is retained for callers that supply it. Only settlement emits receipts.
    """
    if not isinstance(messages, list) or call_purpose not in SOLVER_PURPOSES:
        return False
    delivery = _CARRIED.get(request_id)
    if delivery is None:
        _revise_carried()
        offered = _offered(request_id)
        existing = list(_texts(messages))
        inserted = []
        for block in offered:
            if not any(block.text in content for content in existing):
                inserted.append(block)
                existing.append(block.text)
        delivery = _CarriedRequest(offered, tuple(inserted))
        if request_id is not None:
            _CARRIED[request_id] = delivery

    retained = delivery.retained(shed)
    if not retained:
        return False
    text = _carrier_text(retained)
    row = {"role": "user", "content": text}
    if row in messages:
        return False

    insertion = len(messages)
    if newest_suffix:
        # The assembler protects the newest user suffix by position. Keep all
        # of it contiguous with its exchange even after host tail normalization.
        suffix = list(newest_suffix)
        for start in range(len(messages) - len(suffix), -1, -1):
            if messages[start:start + len(suffix)] == suffix:
                insertion = start
                break
    messages.insert(insertion, row)
    return True


def reset_carry() -> None:
    _CARRY.clear()
    _CARRIED.clear()
    _REQUEST_CONTENT.clear()
