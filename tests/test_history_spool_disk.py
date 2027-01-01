"""The history spool must not leave dead index pages or inflated evidence on disk."""
from __future__ import annotations

import copy
import errno
import io
import os
import pickle
import random

import pytest

import kernel_checkpoint as checkpoint
import kernel_history_spool
from kernel_history_spool import HistorySpool, restore_image
from kernel_memfix_history import EvidenceSpool, SpoolEventMap

# Every tail and tree shape: empty, partial leaf, exact leaf, two levels, exact two levels, three levels.
LENGTHS = (0, 1, 63, 64, 65, 127, 128, 129, 4095, 4096, 4097, 4161)


def _image(spool):
    size = 1 << 20
    return [spool._read_exact(at, min(size, spool._end - at)) for at in range(0, spool._end, size)]


@pytest.mark.parametrize("length", LENGTHS)
def test_reads_iterates_and_restores_at_every_leaf_boundary(tmp_path, length):
    spool = HistorySpool(directory=tmp_path)
    spool.extend(range(length))
    assert len(spool) == length
    assert list(spool) == list(range(length))
    assert all(spool[i] == i for i in range(0, length, 37))
    if length:
        assert (spool[-1], spool[0]) == (length - 1, 0)
    restored = restore_image(HistorySpool, _image(spool), spool._snapshot())
    restored.extend(range(length, length + 70))  # the restored history keeps growing correctly
    assert list(restored) == list(range(length + 70))
    assert list(spool) == list(range(length))
    spool.close()
    restored.close()


def test_index_overhead_stays_a_small_share_of_the_records(tmp_path):
    spool = HistorySpool(directory=tmp_path)
    row = {"kind": "event", "text": "x" * 1700}
    count = 5000
    for _ in range(count):
        spool.append(row)
    records = count * (len(pickle.dumps(row, protocol=5)) + kernel_history_spool._HEADER_SIZE)
    # Writing the open leaf per append cost about 9 KB of index per row, over five times the records.
    assert spool.spool_bytes < records * 1.12
    spool.close()


def test_random_replacements_match_a_list_model(tmp_path):
    rng = random.Random(1229)
    spool, model = HistorySpool(directory=tmp_path), []
    for step in range(3000):
        if model and rng.random() < 0.3:
            index = rng.randrange(len(model))
            model[index] = f"replaced-{step}"
            spool._replace_encoded(index, pickle.dumps(model[index], protocol=5))
        else:
            model.append(step)
            spool.append(step)
        if step % 500 == 0:
            assert list(spool) == model
    assert list(spool) == model
    spool.close()


def test_a_replaced_tail_row_changes_the_snapshot_identity(tmp_path):
    # kernel_decision_cache proves "history unchanged" by comparing snapshots.
    spool = HistorySpool(directory=tmp_path)
    spool.extend(range(70))
    before = spool._snapshot()
    assert spool._snapshot() == before
    spool._replace_encoded(69, pickle.dumps("amended", protocol=5))
    assert spool._snapshot() != before
    spool.close()


def test_an_open_iteration_does_not_see_later_changes(tmp_path):
    spool = HistorySpool(directory=tmp_path)
    spool.extend(range(100))
    scan = iter(spool)
    assert next(scan) == 0
    spool._replace_encoded(99, pickle.dumps("later", protocol=5))
    spool.extend(range(100, 200))
    assert list(scan) == list(range(1, 100))
    spool.close()


@pytest.mark.parametrize(("rows", "writes"), [(10, 1), (63, 2), (127, 4), (4095, 3), (4159, 5)])
def test_a_full_disk_leaves_the_history_unchanged_and_usable(tmp_path, monkeypatch, rows, writes):
    """``writes`` is how many writes the next append needs; fail each one in turn."""
    spool = HistorySpool(directory=tmp_path)
    spool.extend(range(rows))
    authority = (spool._root, spool._height, len(spool), bytes(spool._tail))
    real, calls = os.pwrite, []

    def full(fd, data, offset):
        calls.append(1)
        if len(calls) == failing:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(fd, data, offset)

    monkeypatch.setattr(kernel_history_spool.os, "pwrite", full)
    for number in range(1, writes + 1):
        failing = number
        calls.clear()
        with pytest.raises(OSError):
            spool.append("lost")
        assert (spool._root, spool._height, len(spool), bytes(spool._tail)) == authority
    failing = 0
    calls.clear()
    spool.append(rows)
    assert len(calls) == writes
    assert list(spool) == list(range(rows + 1))
    spool.close()


def test_a_forked_writer_keeps_its_view_while_the_parent_appends(tmp_path):
    spool = HistorySpool(directory=tmp_path)
    spool.extend(range(70))
    go_read, go_write = os.pipe()
    out_read, out_write = os.pipe()
    pid = os.fork()
    if pid == 0:
        status = 1
        try:
            os.read(go_read, 1)
            try:
                spool.append("refused")
            except RuntimeError:
                status = 0 if list(spool) == list(range(70)) and len(spool._tail) == 6 * 48 else 2
            os.write(out_write, b"x")
        finally:
            os._exit(status)
    spool._replace_encoded(69, pickle.dumps("parent", protocol=5))
    spool.extend(range(70, 300))
    os.write(go_write, b"g")
    os.read(out_read, 1)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    for fd in (go_read, go_write, out_read, out_write):
        os.close(fd)
    spool.close()


def test_restore_refuses_a_tail_that_does_not_match_the_length(tmp_path):
    spool = HistorySpool(directory=tmp_path)
    spool.extend(range(70))
    snapshot = spool._snapshot()
    with pytest.raises(OSError, match="tail length"):
        restore_image(HistorySpool, _image(spool), snapshot[:-1] + (snapshot[-1][:-48],))
    spool.close()


def test_large_evidence_is_deflated_and_survives_a_checkpoint(tmp_path, monkeypatch):
    events = SpoolEventMap(directory=tmp_path)
    rows = {f"id-{n}": {"event_id": f"id-{n}", "body": f"line {n} of evidence\n" * 2000} for n in range(70)}
    rows["small"] = {"event_id": "small"}
    for key, value in rows.items():
        events.append(key, value)
    assert type(events._rows) is EvidenceSpool
    raw = sum(len(pickle.dumps(value, protocol=5)) for value in rows.values())
    assert events._rows.spool_bytes < raw / 5
    root = tmp_path / "checkpoints"
    root.mkdir(mode=0o700)
    context = {name: {} for name in ("hostfns", "participants", "framecells", "framefuncs", "cvars")}
    monkeypatch.setattr(checkpoint, "_SAVE", {"root": root, "index": {}})
    state = checkpoint.dumps(events, context)
    index = checkpoint._SAVE["index_out"]
    monkeypatch.setattr(checkpoint, "_SAVE", {"load_root": root, "load_index": index})
    restored = checkpoint._Unpickler(io.BytesIO(state), context).load()
    assert dict(restored) == rows
    clone = copy.deepcopy(events)
    assert dict(clone) == rows
    # An unchanged row is still recognised through the deflated form and is not rewritten.
    end = events._rows.spool_bytes
    events._rows._replace_encoded(3, pickle.dumps(rows["id-3"], protocol=5))
    assert events._rows.spool_bytes == end


def test_only_evidence_is_deflated():
    # kernel_host_done_facts scans the raw image of its MemfixSpool for registered secrets.
    from kernel_memfix_history import MemfixSpool

    assert not HistorySpool._compress_records
    assert not MemfixSpool._compress_records


def test_evidence_stays_plain_where_checkpoints_scan_the_spool_image(tmp_path, monkeypatch):
    row = {"body": "scannable-credential " * 1000}
    monkeypatch.setenv("STATEFRAME_WORKSPACE_OBJECTS", "on")
    plain = SpoolEventMap(directory=tmp_path)
    plain.append("a", row)
    assert b"scannable-credential" in b"".join(_image(plain._rows))
    monkeypatch.delenv("STATEFRAME_WORKSPACE_OBJECTS")
    packed = SpoolEventMap(directory=tmp_path)
    packed.append("a", row)
    assert b"scannable-credential" not in b"".join(_image(packed._rows))
    # Either image restores under either setting.
    monkeypatch.setenv("STATEFRAME_WORKSPACE_OBJECTS", "on")
    assert list(restore_image(EvidenceSpool, _image(packed._rows), packed._rows._snapshot())) == [row]
