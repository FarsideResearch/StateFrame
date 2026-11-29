"""Check side effects and user changes have separate completion evidence."""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from kernel_check_writes import CheckOutputState, CheckWrites
from kernel_done_is_submit_authority import artifact_digest
from kernel_green_partial_done import (
    CoverageContext, compile_contract, normalized_sources, read_sources, source_paths,
)


def context(parent: Path, worker: Path, brief: str, tracker: CheckWrites) -> CoverageContext:
    paths = tuple(source_paths(parent))
    return CoverageContext(
        compile_contract(brief, known_paths=paths), parent, paths,
        lambda: read_sources(worker, tuple(source_paths(worker) | set(paths))), check_writes=tracker,
    )


def test_only_the_model_net_change_earns_coverage(tmp_path):
    parent, worker = tmp_path / "parent", tmp_path / "worker"
    for root in (parent, worker):
        root.mkdir()
        (root / "app.py").write_bytes(b"initial\n")
        (root / "input.bin").write_bytes(b"\xff\x00")
    tracker = CheckWrites(worker, CheckOutputState())
    coverage = context(parent, worker, "Update app.py. Create result.json.", tracker)
    with tracker.observe(worker):
        (worker / "app.py").write_bytes(b"host\n")
        (worker / "result.json").write_bytes(b"{}\n")
        (worker / "input.bin").unlink()
    checked = coverage.assess()
    assert checked.check_only_changes and not checked.files_changed and not checked.covered
    assert {change.path for change in checked.outstanding} == {"app.py", "result.json"}
    assert checked.candidate_digest == artifact_digest(normalized_sources(coverage.snapshot()))

    (worker / "app.py").write_bytes(b"model\n")
    # A check can touch or rewrite identical bytes without taking ownership.
    with tracker.observe(worker):
        (worker / "app.py").write_bytes(b"model\n")
        (worker / "result.json").write_bytes(b'{"check": 2}\n')
    repaired = coverage.assess()
    assert repaired.files_changed and not repaired.check_only_changes
    assert [change.path for change in repaired.outstanding] == ["result.json"]
    # A real later edit to the very same output can satisfy the creation.
    (worker / "result.json").write_bytes(b'{"done": true}\n')
    assert coverage.assess().outstanding == ()


@pytest.mark.parametrize("age_ns", [0, 10_000_000_000], ids=["fresh", "stable"])
def test_check_never_hashes_the_whole_pristine_workspace_twice(tmp_path, monkeypatch, age_ns):
    import kernel_check_writes as writes

    stable = tmp_path / "source.bin"
    stable.write_bytes(b"\xff" * 131072)
    clock = max(stable.stat().st_mtime_ns, stable.stat().st_ctime_ns) + age_ns
    monkeypatch.setattr(writes.time, "time_ns", lambda: clock)
    captured = []
    read = writes._capture_worker_file

    def counted(root, path, **kwargs):
        captured.append(path)
        return read(root, path, **kwargs)

    monkeypatch.setattr(writes, "_capture_worker_file", counted)
    tracker = CheckWrites(tmp_path, CheckOutputState(), pristine=True)
    for _ in range(2):
        captured.clear()
        with tracker.observe(tmp_path):
            assert "source.bin" not in captured
            (tmp_path / "report").write_bytes(b"ok")
        assert captured.count("source.bin") == (0 if age_ns else 1)
    assert tracker.state.digests["report"] == hashlib.sha256(b"ok").hexdigest()


def test_unverified_post_check_snapshot_cannot_grant_a_change(tmp_path, monkeypatch):
    parent, worker = tmp_path / "parent", tmp_path / "worker"
    parent.mkdir()
    worker.mkdir()
    tracker = CheckWrites(worker, CheckOutputState())
    coverage = context(parent, worker, "Create result.json.", tracker)
    with tracker.observe(worker):
        (worker / "result.json").write_bytes(b"{}")

        def failed_refresh(_root):
            raise OSError("observation unavailable")

        monkeypatch.setattr("kernel_check_writes._inventory", failed_refresh)
    with pytest.raises(OSError, match="could not be verified"):
        coverage.assess()


def test_applied_same_tick_edit_remains_credited_after_identical_check_write(tmp_path, monkeypatch):
    import kernel_check_writes as writes

    parent, worker = tmp_path / "parent", tmp_path / "worker"
    for root in (parent, worker):
        root.mkdir()
        (root / "app.py").write_bytes(b"old")
    tracker = CheckWrites(worker, CheckOutputState(), pristine=True)
    coverage = context(parent, worker, "Update app.py.", tracker)
    original = tracker.previous.copy()
    # Simulate a filesystem where all three writes fall within one tick.
    monkeypatch.setattr(writes, "_inventory", lambda root: original.copy())
    monkeypatch.setattr(writes, "_digest", lambda root, path, stamp:
                        hashlib.sha256((root / path).read_bytes()).hexdigest())
    monkeypatch.setattr(writes.time, "time_ns", lambda: original["app.py"][4])
    with tracker.observe(worker):
        (worker / "app.py").write_bytes(b"one")
    assert not coverage.assess().files_changed
    (worker / "app.py").write_bytes(b"two")
    tracker.applied(["app.py"])
    with tracker.observe(worker):
        (worker / "app.py").write_bytes(b"two")
    assert coverage.assess().covered


def test_selector_receipt_reuses_only_worker_output_digests(tmp_path, monkeypatch):
    from kernel_check_writes import pytest_write_set

    worker = tmp_path / "worker"
    worker.mkdir()
    writes = CheckWrites(worker, CheckOutputState())
    mutations = []
    runtime = SimpleNamespace(_partial_done_coverage=SimpleNamespace(check_writes=writes),
                              note_mutation=lambda paths, cause: mutations.append((paths, cause)),
                              _invalidate_binding_cache=lambda: None)
    body = "sha256:" + hashlib.sha256(b"report").hexdigest()
    before = {"removed.py": body, "unchanged.py": body}
    after = {"summary.json": body, "unchanged.py": body, ".pytest_cache/key": body}

    def forbid_file_read(*args, **kwargs):
        pytest.fail("the runner already captured the exact file digests")

    monkeypatch.setattr("kernel_check_writes._capture_worker_file", forbid_file_read)
    assert pytest_write_set(runtime, tmp_path / "grading-copy", before, after) == (
        ".pytest_cache/key", "removed.py", "summary.json")
    assert not mutations and not writes.state.digests
    assert pytest_write_set(runtime, worker, before, after) == (
        ".pytest_cache/key", "removed.py", "summary.json")
    assert writes.state.digests == {"removed.py": None, "summary.json": body.removeprefix("sha256:")}
    assert mutations == [(("removed.py", "summary.json"), "host_check")]
