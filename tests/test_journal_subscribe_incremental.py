"""Filtered journal replay costs what it delivers, not what the journal holds.

A request meter attaches to the journal once per request. Each attach used to
re-resolve the blobs of every durable row, so late attaches cost seconds. The
contract pinned here: the observer sees exactly the rows it saw before, in the
same order, while blobs of rows it never receives are not read and an already
verified prefix is not re-decoded.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import pytest

import kernel_continuation_journal as journals
import kernel_measurement as measurement
from kernel_continuation_journal import ContinuationJournal, JournalError
from kernel_request_diet import RequestTokenMeter

_KINDS = ("request_diet_applied", "request_submitted", "response_received")
_BIG = 6000  # above the 4096-byte inline threshold, so the value becomes a blob


_ORIGINAL_READ = measurement._read_journal_blob


def _count_blob_reads(monkeypatch):
    reads = []
    original = _ORIGINAL_READ

    def counted(path, blob_hash):
        reads.append(blob_hash)
        return original(path, blob_hash)

    monkeypatch.setattr(measurement, "_read_journal_blob", counted)
    return reads


def _request_round(journal, index, *, filler=3):
    """One request: filler rows with blobs, then the three rows the meter reads."""
    for slot in range(filler):
        journal.emit("tool_observation", ordinal=index * 10 + slot,
                     text=f"{index}-{slot}-" + "f" * _BIG)
    request_id = f"req-{index}"
    journal.emit("request_diet_applied", request_id=request_id, request_bytes_after=40_000 + index)
    journal.emit("request_submitted", request_id=request_id,
                 payload_utf8=f"{index}:" + "p" * _BIG)
    journal.emit("response_received", request_id=request_id,
                 accounting={"prompt_tokens": 9_000 + index, "completion_tokens": 10,
                             "total_tokens": 9_010 + index},
                 response={"usage": {"prompt_tokens": 9_000 + index}})


def _fresh_meter():
    meter = RequestTokenMeter(tokenizer=lambda _: [1] * 7, template_overhead_tokens=0)
    meter.bind_request("trial", "trial")
    return meter


def _meter_state(meter):
    return {
        "pending": list(meter._pending_bytes.items()),
        "minimum": meter._minimum_bytes_per_token,
        "samples": meter._calibration_samples,
        "ratio": meter._fallback_ratio(),
        "failures": meter._observer_failure_count,
    }


def test_filtered_attach_does_not_read_blobs_of_rows_it_never_receives(tmp_path, monkeypatch):
    with ContinuationJournal(tmp_path, "skip-blobs", {}) as journal:
        for index in range(12):
            _request_round(journal, index)
        # The first attach pays the one-time proof of the durable prefix.
        journal.subscribe("warm", lambda row: None, kinds=_KINDS)
        _request_round(journal, 12)
        reads = _count_blob_reads(monkeypatch)
        seen = []
        journal.subscribe("late", seen.append, kinds=_KINDS)
        assert {row["kind"] for row in seen} == set(_KINDS)
        # Only request_submitted rows carry a blob among the delivered kinds.
        assert len(set(reads)) <= 13  # filler blobs are never touched


def test_attach_blob_reads_do_not_grow_with_unrelated_rows(tmp_path, monkeypatch):
    counts = []
    for filler in (2, 40):
        root = tmp_path / str(filler)
        root.mkdir()
        with ContinuationJournal(root, "growth", {}) as journal:
            for index in range(6):
                _request_round(journal, index, filler=filler)
            journal.subscribe("warm", lambda row: None, kinds=_KINDS)
            journal.emit("tool_observation", text="n" * _BIG)
            reads = _count_blob_reads(monkeypatch)
            journal.subscribe("probe", lambda row: None, kinds=_KINDS)
            counts.append(len(reads))
    assert counts[0] == counts[1]


def test_prefix_is_not_decoded_again_by_a_later_attach(tmp_path, monkeypatch):
    with ContinuationJournal(tmp_path, "prefix", {}) as journal:
        for index in range(8):
            _request_round(journal, index)
        journal.subscribe("first", lambda row: None, kinds=_KINDS)
        proven = journal._sequence
        _request_round(journal, 8)
        verified = []
        original = journal._verified_indexed_envelope

        def spy(line, sequence):
            verified.append(sequence)
            return original(line, sequence)

        monkeypatch.setattr(journal, "_verified_indexed_envelope", spy)
        journal.subscribe("second", lambda row: None, kinds=_KINDS)
        # Only rows appended since the proof are decoded; the prefix is
        # re-proven by hashing its bytes, not by parsing its rows.
        rows = {record["sequence"]: record["kind"] for record in journal.records(rebuild=False)}
        decoded = set(verified)
        assert set(range(proven + 1, journal._sequence + 1)) <= decoded
        # Rows the observer never receives are not decoded once they are proven.
        assert not [seq for seq in decoded
                    if seq <= proven and rows[seq] == "tool_observation"]


def test_replay_matches_the_full_pass_in_order_and_content(tmp_path, monkeypatch):
    with ContinuationJournal(tmp_path, "parity-rows", {}) as journal:
        for index in range(15):
            _request_round(journal, index)
        journal.subscribe("prime", lambda row: None, kinds=_KINDS)
        _request_round(journal, 15)
        fast, slow = [], []
        journal.subscribe("fast", fast.append, kinds=_KINDS)
        monkeypatch.setattr(journal, "_replay_index_plan", lambda *args, **kwargs: None)
        journal.subscribe("slow", slow.append, kinds=_KINDS)
        assert fast == slow
        assert len(fast) == 16 * 3
        assert journal.subscriber_cursor("fast") == journal.subscriber_cursor("slow")


def test_meter_state_and_request_hash_match_old_path_across_requests(tmp_path, monkeypatch):
    """Drive N requests; a new meter attaches each time via the new and old path."""
    with ContinuationJournal(tmp_path, "parity-meter", {}) as journal:
        index_plan = journal._replay_index_plan
        fast_hashes, slow_hashes = [], []
        for index in range(20):
            _request_round(journal, index)

            monkeypatch.setattr(journal, "_replay_index_plan", index_plan)
            fast = _fresh_meter()
            fast.attach_journal(journal)
            monkeypatch.setattr(journal, "_replay_index_plan", lambda *a, **k: None)
            slow = _fresh_meter()
            slow.attach_journal(journal)

            assert _meter_state(fast) == _meter_state(slow)
            for meter, sink in ((fast, fast_hashes), (slow, slow_hashes)):
                body = {"model": "m", "messages": [{"role": "user", "content": "hello"}],
                        "budget": meter.journal_fields("calibrated_bytes")["fallback_bytes_per_token"],
                        "state": _meter_state(meter)}
                sink.append(hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest())
        assert fast_hashes == slow_hashes


def test_resume_replays_the_same_rows_through_either_path(tmp_path, monkeypatch):
    with ContinuationJournal(tmp_path, "resume-rows", {}) as journal:
        for index in range(6):
            _request_round(journal, index)
        journal.sync()
        path, head = journal.path, journal.head
        live = []
        journal.subscribe("live", live.append, kinds=_KINDS)

    with ContinuationJournal.resume(path, task_id="resume-rows", manifest={},
                                    expected_head=head) as journal:
        first, second, slow = [], [], []
        journal.subscribe("first", first.append, kinds=_KINDS)   # builds the proof
        first_rows = list(first)
        _request_round(journal, 6)
        journal.subscribe("second", second.append, kinds=_KINDS)  # uses the proof
        monkeypatch.setattr(journal, "_replay_index_plan", lambda *a, **k: None)
        journal.subscribe("slow", slow.append, kinds=_KINDS)
        assert first_rows == live
        assert second == slow
        assert second[:len(first_rows)] == first_rows


def test_changed_prefix_is_refused_not_trusted(tmp_path):
    with ContinuationJournal(tmp_path, "tamper", {}) as journal:
        for index in range(4):
            _request_round(journal, index, filler=1)
        journal.subscribe("proof", lambda row: None, kinds=_KINDS)
        data = journal.path.read_bytes()
        lines = data.splitlines(keepends=True)
        # Same size, different bytes, inside a row the observer would not receive.
        victim = next(i for i, line in enumerate(lines) if b'"tool_observation"' in line)
        lines[victim] = lines[victim].replace(b'"ordinal":', b'"ordinaI":', 1)
        journal.path.write_bytes(b"".join(lines))
        delivered = []
        with pytest.raises(JournalError):
            journal.subscribe("after", delivered.append, kinds=_KINDS)
        assert delivered == []
        assert journal.subscriber_cursor("after") == 0


def test_filter_change_and_unfiltered_subscribers_still_replay_everything(tmp_path):
    with ContinuationJournal(tmp_path, "filters", {}) as journal:
        for index in range(4):
            _request_round(journal, index, filler=1)
        journal.subscribe("proof", lambda row: None, kinds=_KINDS)
        everything, only_fillers = [], []
        journal.subscribe("all", everything.append)
        journal.subscribe("fillers", only_fillers.append, kinds=("tool_observation",))
        assert [row["sequence"] for row in everything] == list(range(1, journal._sequence + 1))
        assert {row["kind"] for row in only_fillers} == {"tool_observation"}
        assert len(only_fillers) == 4


def test_replay_index_is_not_checkpointed(tmp_path):
    import kernel_checkpoint

    with ContinuationJournal(tmp_path, "checkpoint", {}) as journal:
        _request_round(journal, 0)
        journal.subscribe("proof", lambda row: None, kinds=_KINDS)
        assert "_replay_index" in vars(journal)
        assert "_replay_index" not in kernel_checkpoint._journal_state(journal)


def test_attach_time_report(tmp_path, capsys):
    """Informational: attach cost per request over a journal of ~3000 rows with blobs."""
    rounds = int(os.environ.get("SF_ATTACH_BENCH_ROUNDS", "20"))
    with ContinuationJournal(tmp_path, "bench", {}) as journal:
        timings = []
        for index in range(rounds):
            _request_round(journal, index, filler=int(os.environ.get("SF_ATTACH_BENCH_FILLER", "8")))
            meter = _fresh_meter()
            started = time.perf_counter()
            meter.attach_journal(journal)
            timings.append(time.perf_counter() - started)
        with capsys.disabled():
            print(f"\nattach rows={journal._sequence} first={timings[0]:.4f}s "
                  f"median={sorted(timings)[len(timings) // 2]:.4f}s last={timings[-1]:.4f}s")
    assert journals.ContinuationJournal is ContinuationJournal


def test_per_request_meters_do_not_accumulate_as_subscribers(tmp_path):
    import gc

    with ContinuationJournal(tmp_path, "leak", {}) as journal:
        counts = []
        for index in range(30):
            _request_round(journal, index)
            meter = _fresh_meter()
            meter.attach_journal(journal)
            counts.append(journal.subscriber_count())
            del meter
            gc.collect()
        assert max(counts) <= 2
        assert journal.subscriber_count() == 0
        # A live meter still observes rows appended after earlier meters were reaped.
        live = _fresh_meter()
        live.attach_journal(journal)
        journal.emit("request_diet_applied", request_id="tail", request_bytes_after=123)
        assert live._pending_bytes.get("tail") == 123


def test_weak_subscription_does_not_keep_its_owner_alive(tmp_path):
    import gc
    import weakref

    class Owner:
        def observe(self, row):
            pass

    with ContinuationJournal(tmp_path, "weak", {}) as journal:
        owner = Owner()
        journal.subscribe("owner", owner.observe, kinds=("tick",), weak=True)
        ref = weakref.ref(owner)
        del owner
        gc.collect()
        assert ref() is None
        journal.emit("tick")  # delivery to a collected owner is a no-op
        assert journal.subscriber_count() == 0
        assert journal.subscriber_cursor("owner") == 0


def test_unsubscribe_forgets_the_name_so_it_replays_again(tmp_path):
    with ContinuationJournal(tmp_path, "unsub", {}) as journal:
        journal.emit("tick", n=1)
        first, again = [], []
        journal.subscribe("name", first.append, kinds=("tick",))
        journal.unsubscribe("name")
        assert journal.subscriber_count() == 0
        journal.subscribe("name", again.append, kinds=("tick",))
        assert [r["n"] for r in first] == [r["n"] for r in again] == [1]




def test_second_attach_reads_no_blobs_for_rows_already_verified(tmp_path, monkeypatch):
    with ContinuationJournal(tmp_path, "row-cache", {}) as journal:
        for index in range(10):
            _request_round(journal, index)
        journal.subscribe("first", lambda row: None, kinds=_KINDS)
        journal.subscribe("second", lambda row: None, kinds=_KINDS)  # verifies and remembers
        _request_round(journal, 10)
        reads = _count_blob_reads(monkeypatch)
        seen = []
        journal.subscribe("third", seen.append, kinds=_KINDS)
        assert len(seen) == 11 * 3
        # Only the one new request_submitted blob is read, not the ten before it.
        assert len(reads) <= 3




def test_attach_blob_reads_stay_flat_as_requests_accumulate(tmp_path, monkeypatch):
    with ContinuationJournal(tmp_path, "flat", {}) as journal:
        counts = []
        for index in range(25):
            _request_round(journal, index)
            reads = _count_blob_reads(monkeypatch)
            journal.subscribe(f"meter-{index}", lambda row: None, kinds=_KINDS)
            counts.append(len(reads))
            monkeypatch.undo()
        assert max(counts[5:]) <= 3


def _blob_path(journal, sequence, field):
    line = journal.path.read_bytes().splitlines()[sequence - 1]
    return journal.path.parent / "blobs" / (json.loads(line)[field]["$blob"] + ".zlib")


@pytest.mark.parametrize("restore_mtime", [False, True])
def test_blob_damaged_after_it_was_cached_is_refused(tmp_path, restore_mtime):
    with ContinuationJournal(tmp_path, "damaged-after", {}) as journal:
        rows = [journal.emit("request_submitted", request_id=f"r{i}", payload_utf8=f"{i}" * _BIG)
                for i in range(3)]
        journal.subscribe("warm", lambda row: None, kinds=("request_submitted",))
        journal.subscribe("cached", lambda row: None, kinds=("request_submitted",))
        victim = _blob_path(journal, rows[0]["sequence"], "payload_utf8")
        before = victim.stat()
        victim.write_bytes(b"x" * before.st_size)
        if restore_mtime:
            os.utime(victim, ns=(before.st_atime_ns, before.st_mtime_ns))
        delivered = []
        with pytest.raises(JournalError):
            journal.subscribe("late", delivered.append, kinds=("request_submitted",))
        assert delivered == []
