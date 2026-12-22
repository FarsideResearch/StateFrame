"""STATEFRAME_PLATEAU_STOP: stop cleanly when N main requests changed no product and turned nothing red."""
from __future__ import annotations

import json
import os
import shutil
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import kernel_plateau_stop as ps
import pytest
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from kernel_request_kind import PRIMARY

ROOT = Path(__file__).resolve().parents[1]


class Journal:
    """Event sink with the two journal surfaces the module touches."""

    def __init__(self, records=None):
        self.events: list[dict] = []
        if records is not None:
            self.cached_records = lambda: tuple(records)

    def emit(self, kind, **fields):
        self.events.append({"kind": kind, **fields})
        return {"event_id": f"e{len(self.events)}"}


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(ps.MODE_ENV, "on")
    monkeypatch.delenv(ps.WINDOW_ENV, raising=False)


def _walk(window, steps, *, start=0):
    """Feed (n, hash, reds) observations; return the first stop and the request it fired at."""
    for n, product, reds in steps:
        stop = window.observe(n, product, reds)
        if stop is not None:
            return n, stop
    return None, None


def _quiet(first, last, product="h0", reds=()):
    return [(n, product, frozenset(reds)) for n in range(first, last + 1)]


# --- window logic ------------------------------------------------------------------------------

def test_defaults_are_the_frozen_rule():
    assert ps.DEFAULT_WINDOW == 40
    assert ps.PlateauWindow().window == 40


def test_no_change_and_no_red_stops_after_exactly_n_requests():
    window = ps.PlateauWindow(40)
    n, stop = _walk(window, _quiet(0, 80))
    assert n == 40
    assert stop == {"request_index": 41, "last_product_change_req": 0,
                    "last_new_red_req": 0, "n_window": 40}


def test_one_request_short_of_the_window_does_not_stop():
    window = ps.PlateauWindow(40)
    assert _walk(window, _quiet(0, 39)) == (None, None)


def test_a_product_change_resets_the_window():
    window = ps.PlateauWindow(5)
    steps = _quiet(0, 3, "a") + _quiet(4, 4, "b") + _quiet(5, 40, "b")
    n, stop = _walk(window, steps)
    assert (n, stop["request_index"]) == (9, 10)
    assert stop["last_product_change_req"] == 4 and stop["last_new_red_req"] == 0


def test_a_revert_to_an_earlier_hash_is_still_a_change():
    window = ps.PlateauWindow(5)
    steps = _quiet(0, 2, "a") + _quiet(3, 3, "b") + _quiet(4, 4, "a") + _quiet(5, 30, "a")
    n, stop = _walk(window, steps)
    assert n == 9 and stop["last_product_change_req"] == 4


def test_a_new_red_resets_the_window():
    window = ps.PlateauWindow(5)
    steps = _quiet(0, 2) + _quiet(3, 3, reds={"check:t"}) + _quiet(4, 3 + 40, reds={"check:t"})
    n, stop = _walk(window, steps)
    assert n == 8 and stop["last_new_red_req"] == 3 and stop["last_product_change_req"] == 0


def test_a_red_that_stays_red_does_not_keep_resetting():
    window = ps.PlateauWindow(5)
    steps = _quiet(0, 1) + _quiet(2, 40, reds={"check:t"})
    n, stop = _walk(window, steps)
    assert n == 7 and stop["last_new_red_req"] == 2


def test_a_red_going_green_is_not_a_new_red_but_going_red_again_is():
    window = ps.PlateauWindow(5)
    steps = (_quiet(0, 1) + _quiet(2, 2, reds={"check:t"}) + _quiet(3, 4)
             + _quiet(5, 5, reds={"check:t"}) + _quiet(6, 40, reds={"check:t"}))
    n, stop = _walk(window, steps)
    assert n == 10 and stop["last_new_red_req"] == 5


def test_a_second_distinct_red_while_one_is_open_resets():
    window = ps.PlateauWindow(5)
    steps = (_quiet(0, 1) + _quiet(2, 3, reds={"a"}) + _quiet(4, 4, reds={"a", "b"})
             + _quiet(5, 40, reds={"a", "b"}))
    n, stop = _walk(window, steps)
    assert n == 9 and stop["last_new_red_req"] == 4


def test_a_change_and_a_red_in_one_step_both_record():
    window = ps.PlateauWindow(5)
    steps = _quiet(0, 1) + _quiet(2, 2, "b", {"x"}) + _quiet(3, 40, "b", {"x"})
    n, stop = _walk(window, steps)
    assert n == 7
    assert stop["last_product_change_req"] == 2 and stop["last_new_red_req"] == 2


def test_no_checks_means_only_product_changes_matter():
    window = ps.PlateauWindow(5)
    steps = _quiet(0, 2, "a") + _quiet(3, 3, "b") + _quiet(4, 40, "b")
    n, stop = _walk(window, steps)
    assert n == 8 and stop["last_new_red_req"] == 0


def test_no_checks_and_no_product_change_stops_after_n_requests():
    window = ps.PlateauWindow(7)
    n, stop = _walk(window, _quiet(0, 50))
    assert n == 7 and stop["request_index"] == 8


def test_repeating_a_boundary_is_idempotent():
    window = ps.PlateauWindow(5)
    assert window.observe(0, "a", ()) is None
    assert window.observe(3, "a", ()) is None
    assert window.observe(3, "a", ()) is None
    assert window.observe(3, "b", {"x"}) is None, "an older or equal request never re-observes"
    assert window.last_product_change_req == 0
    assert window.observe(5, "a", ())["last_product_change_req"] == 0


def test_the_first_observation_is_the_baseline_wherever_it_lands():
    window = ps.PlateauWindow(5)
    assert window.observe(12, "a", {"already-red"}) is None
    assert (window.last_product_change_req, window.last_new_red_req) == (12, 12)
    assert window.observe(16, "a", {"already-red"}) is None
    assert window.observe(17, "a", {"already-red"})["request_index"] == 18


def test_snapshot_round_trip_continues_the_same_window():
    window = ps.PlateauWindow(6)
    for n, product, reds in _quiet(0, 2) + _quiet(3, 3, "b", {"x"}) + _quiet(4, 5, "b", {"x"}):
        window.observe(n, product, reds)
    restored = ps.PlateauWindow.from_snapshot(json.loads(json.dumps(window.snapshot())))
    assert restored.snapshot() == window.snapshot()
    a = _walk(window, _quiet(6, 40, "b", {"x"}))
    b = _walk(restored, _quiet(6, 40, "b", {"x"}))
    assert a == b and a[0] == 9


@pytest.mark.parametrize("bad", [
    None, [], {}, {"window": 0}, {"window": "5"},
    {"window": 5, "last_product_change_req": -1, "last_new_red_req": 0,
     "requests": 0, "product_hash": "a", "reds": []},
    {"window": 5, "last_product_change_req": 0, "last_new_red_req": 0,
     "requests": 0, "product_hash": "a", "reds": "x"},
])
def test_a_malformed_snapshot_is_refused(bad):
    assert ps.PlateauWindow.from_snapshot(bad) is None


@pytest.mark.parametrize("value", [0, -3, True, 2.5, "4"])
def test_window_must_be_a_positive_integer(value):
    with pytest.raises(ValueError):
        ps.PlateauWindow(value)


# --- settings ----------------------------------------------------------------------------------

def test_unset_defaults_off_and_on_means_on(monkeypatch):
    monkeypatch.delenv(ps.MODE_ENV, raising=False)
    assert ps.mode() == "off" and not ps.enabled()
    monkeypatch.setenv(ps.MODE_ENV, " ON ")
    assert ps.enabled()


def test_a_bad_mode_is_refused(monkeypatch):
    monkeypatch.setenv(ps.MODE_ENV, "maybe")
    with pytest.raises(ValueError, match=ps.MODE_ENV):
        ps.mode()


def test_window_setting_defaults_to_forty_and_is_range_checked(monkeypatch):
    monkeypatch.delenv(ps.WINDOW_ENV, raising=False)
    assert ps.window_size() == 40
    monkeypatch.setenv(ps.WINDOW_ENV, "12")
    assert ps.window_size() == 12
    for bad in ("0", "1001", "x", "-1", "4.5", ""):
        monkeypatch.setenv(ps.WINDOW_ENV, bad)
        if bad == "":
            assert ps.window_size() == 40
        else:
            with pytest.raises(ValueError, match=ps.WINDOW_ENV):
                ps.window_size()


# --- product-state hash ------------------------------------------------------------------------

def _tree(path: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return path


def test_hash_is_stable_and_follows_content(tmp_path):
    root = _tree(tmp_path / "w", {"a.py": "x = 1\n", "pkg/b.py": "y = 2\n"})
    first = ps.product_hash(root)
    assert ps.product_hash(root) == first
    (root / "pkg" / "b.py").write_text("y = 3\n", encoding="utf-8")
    assert ps.product_hash(root) != first


def test_hash_sees_new_and_deleted_files(tmp_path):
    root = _tree(tmp_path / "w", {"a.py": "x = 1\n"})
    base = ps.product_hash(root)
    (root / "new.txt").write_text("n", encoding="utf-8")
    added = ps.product_hash(root)
    assert added != base
    (root / "new.txt").unlink()
    assert ps.product_hash(root) == base


def test_hash_ignores_the_directories_the_capture_ignores(tmp_path):
    root = _tree(tmp_path / "w", {"a.py": "x = 1\n"})
    base = ps.product_hash(root)
    for name in ("__pycache__/a.pyc", ".pytest_cache/v/cache", "sub/__pycache__/b.pyc", ".test-tmp/t"):
        _tree(root, {name: "junk"})
    assert ps.product_hash(root) == base


def test_hash_catches_a_same_size_rewrite_with_the_same_mtime(tmp_path):
    root = _tree(tmp_path / "w", {"a.py": "aaaa"})
    first = ps.product_hash(root)
    stamp = (root / "a.py").stat().st_mtime_ns
    (root / "a.py").write_text("bbbb", encoding="utf-8")
    os.utime(root / "a.py", ns=(stamp, stamp))
    assert ps.product_hash(root) != first


def test_hash_excludes_a_private_witness_only_while_its_bytes_match(tmp_path):
    import hashlib

    root = _tree(tmp_path / "w", {"a.py": "x = 1\n", "tests/test_w.py": "def test_w():\n    pass\n"})
    owned = {"tests/test_w.py": hashlib.sha256(b"def test_w():\n    pass\n").hexdigest()}
    without = ps.product_hash(root, private_witnesses=owned)
    only_a = ps.product_hash(_tree(tmp_path / "v", {"a.py": "x = 1\n"}))
    assert without == only_a
    (root / "tests" / "test_w.py").write_text("def test_w():\n    assert 1\n", encoding="utf-8")
    assert ps.product_hash(root, private_witnesses=owned) != without


def test_hash_matches_the_candidate_capture_notion(tmp_path):
    """Same bytes in the capture's file_hashes map mean the same product hash input."""
    import hashlib

    from kernel_bridge_evidence import capture_candidate

    root = _tree(tmp_path / "w", {"app/m.py": "x = 1\n", "docs/n.txt": "n"})
    _tree(root, {"__pycache__/m.pyc": "j"})
    dest = tmp_path / "run" / "worker" / "candidates"
    row = {"rel": "m.py", "parent_src": "", "files": None}
    monkey = pytest.MonkeyPatch()
    monkey.delenv("STATEFRAME_WORKSPACE_OBJECTS", raising=False)
    try:
        capture_candidate(str(dest), root, row, 0)
    finally:
        monkey.undo()
    record = json.loads((dest / "0000.json").read_text(encoding="utf-8"))
    assert set(record["file_hashes"]) == {"app/m.py", "docs/n.txt"}
    assert ps.file_hashes(root) == record["file_hashes"]
    assert record["file_hashes"]["app/m.py"] == hashlib.sha256(b"x = 1\n").hexdigest()


# --- red signals -------------------------------------------------------------------------------

def _receipt(selector, outcome=None, exit_code=None):
    row = {"selector": selector}
    if outcome is not None:
        row["outcome"] = outcome
    if exit_code is not None:
        row["exit_code"] = exit_code
    return row


def _witness_state(*rows, revision="r1"):
    receipts = [{"obligation_id": o, "node_id": n, "revision": revision, "outcome": out,
                 "observation": "", "receipt_id": f"w-{o}", "source": src}
                for o, n, out, src in rows]
    return {"witness_execution": {"revision": revision, "receipts": receipts}}


def test_a_failing_public_check_is_red_until_a_later_run_passes():
    runtime = SimpleNamespace(test_receipts=[_receipt("tests/test_a.py", "BEHAVIOR_FAIL")])
    assert ps.red_ids(runtime) == frozenset({"check:tests/test_a.py"})
    runtime.test_receipts.append(_receipt("tests/test_a.py", "PASS"))
    assert ps.red_ids(runtime) == frozenset()


def test_red_is_tracked_per_check_selector():
    runtime = SimpleNamespace(test_receipts=[
        _receipt("tests/a.py", "BEHAVIOR_FAIL"), _receipt("tests/b.py", "BEHAVIOR_FAIL"),
        _receipt("tests/a.py", "PASS")])
    assert ps.red_ids(runtime) == frozenset({"check:tests/b.py"})


def test_an_unexecuted_check_neither_clears_nor_creates_a_red():
    runtime = SimpleNamespace(test_receipts=[
        _receipt("tests/a.py", "BEHAVIOR_FAIL"), _receipt("tests/a.py", "INCOMPLETE"),
        _receipt("tests/z.py", "NO_PROGRESS")])
    assert ps.red_ids(runtime) == frozenset({"check:tests/a.py"})


def test_the_exit_code_decides_when_no_typed_outcome_exists():
    runtime = SimpleNamespace(test_receipts=[_receipt("c", exit_code=1), _receipt("d", exit_code=0)])
    assert ps.red_ids(runtime) == frozenset({"check:c"})


def test_a_list_selector_scope_is_a_stable_identity():
    row = {"selector_scope": ["tests/b.py", "tests/a.py"], "outcome": "BEHAVIOR_FAIL"}
    assert ps.red_ids(SimpleNamespace(test_receipts=[row])) == frozenset({"check:tests/a.py,tests/b.py"})


def test_product_red_witnesses_and_testmaker_clauses_are_red():
    state = _witness_state(("O1", "tests/test_w.py::test_one", "product_red", None),
                           ("O2", "tests/test_w.py::test_two", "pass", None),
                           ("O3", "tests/test_w.py::test_three", "setup_error", None),
                           ("V1", "tests/test_p.py::test_old", "product_red", "visible_regression"))
    runtime = SimpleNamespace(test_receipts=[], _blind_witness_state=state)
    assert ps.red_ids(runtime) == frozenset({
        "witness:O1:tests/test_w.py::test_one", "witness:V1:tests/test_p.py::test_old"})


def test_checks_and_witnesses_combine():
    state = _witness_state(("O1", "n::t", "product_red", None))
    runtime = SimpleNamespace(test_receipts=[_receipt("c", "BEHAVIOR_FAIL")], _blind_witness_state=state)
    assert ps.red_ids(runtime) == frozenset({"check:c", "witness:O1:n::t"})


def test_no_checks_and_no_witnesses_is_no_red_signal():
    assert ps.red_ids(SimpleNamespace()) == frozenset()
    assert ps.red_ids(SimpleNamespace(test_receipts=[], _blind_witness_state=None)) == frozenset()


# --- main request counting ---------------------------------------------------------------------

def _capture(journal, kind=PRIMARY):
    return SimpleNamespace(request_kind=kind, journal=journal)


def test_main_responses_are_counted_and_side_calls_are_not(on):
    journal = Journal()
    capture = _capture(journal)
    assert ps.main_requests(journal) == 0
    first = ps.response_source(capture, {})
    ps.remember(journal, {ps.SOURCE_KEY: first})
    second = ps.response_source(capture, {"choices": []})
    ps.remember(journal, {ps.SOURCE_KEY: second})
    assert (first, second) == (1, 2) and ps.main_requests(journal) == 2
    for kind in ("decide2", "testmaker", "self_plan", None):
        assert ps.response_source(_capture(journal, kind), {}) is None


def test_off_never_records(monkeypatch):
    monkeypatch.setenv(ps.MODE_ENV, "off")
    assert ps.response_source(_capture(Journal()), {}) is None


def test_the_count_survives_a_reopened_journal(on):
    records = [{"kind": "response_received", ps.SOURCE_KEY: 3},
               {"kind": "tool_call_counted"},
               {"kind": "response_received", ps.SOURCE_KEY: 4},
               {"kind": "response_received"}]
    assert ps.main_requests(Journal(records)) == 4


@pytest.mark.parametrize("bad", ["3", -1, True, 2.0, None])
def test_a_malformed_recorded_count_is_ignored(on, bad):
    assert ps.main_requests(Journal([{"kind": "response_received", ps.SOURCE_KEY: bad}])) == 0


# --- the stop gate -----------------------------------------------------------------------------

def _runtime(journal=None, **fields):
    return SimpleNamespace(journal=journal or Journal(), test_receipts=[], system_outcome=None, **fields)


def _answer(runtime, count):
    ps.remember(runtime.journal, {ps.SOURCE_KEY: count})


def test_check_does_nothing_when_off(monkeypatch, tmp_path):
    monkeypatch.setenv(ps.MODE_ENV, "off")
    root = _tree(tmp_path / "w", {"a.py": "x"})
    runtime = _runtime()
    for count in range(0, 120):
        assert ps.check(runtime, root) is False
    assert runtime.journal.events == [] and runtime.system_outcome is None


def test_check_stops_and_journals_with_the_frozen_fields(on, monkeypatch, tmp_path):
    monkeypatch.setenv(ps.WINDOW_ENV, "4")
    root = _tree(tmp_path / "w", {"a.py": "x"})
    runtime = _runtime()
    results = []
    for count in range(0, 8):
        _answer(runtime, count) if count else None
        results.append(ps.check(runtime, root))
        if results[-1]:
            break
    assert results == [False, False, False, False, True]
    (stop,) = [e for e in runtime.journal.events if e["kind"] == ps.STOP_EVENT]
    assert {k: stop[k] for k in ("request_index", "last_product_change_req",
                                 "last_new_red_req", "n_window")} == {
        "request_index": 5, "last_product_change_req": 0, "last_new_red_req": 0, "n_window": 4}
    assert stop["dispatch"] is False
    assert runtime.system_outcome == "stalled" and runtime._plateau_stopped is True


def test_check_resets_on_an_edit_and_on_a_new_red(on, monkeypatch, tmp_path):
    monkeypatch.setenv(ps.WINDOW_ENV, "4")
    root = _tree(tmp_path / "w", {"a.py": "x"})
    runtime = _runtime()
    runtime.test_receipts.append(_receipt("v", "PASS"))  # armed: the checks were green first
    outcomes = []
    for count in range(0, 14):
        if count:
            _answer(runtime, count)
        if count == 2:
            (root / "a.py").write_text("changed", encoding="utf-8")
        if count == 4:
            runtime.test_receipts.append(_receipt("c", "BEHAVIOR_FAIL"))
        outcomes.append(ps.check(runtime, root))
        if outcomes[-1]:
            break
    (stop,) = [e for e in runtime.journal.events if e["kind"] == ps.STOP_EVENT]
    assert stop["last_product_change_req"] == 2 and stop["last_new_red_req"] == 4
    assert stop["request_index"] == 9 and len(outcomes) == 9


def test_check_never_fires_twice_or_over_an_existing_outcome(on, monkeypatch, tmp_path):
    monkeypatch.setenv(ps.WINDOW_ENV, "2")
    root = _tree(tmp_path / "w", {"a.py": "x"})
    runtime = _runtime()
    runtime.system_outcome = "tool_call_cap"
    for count in range(0, 6):
        if count:
            _answer(runtime, count)
        assert ps.check(runtime, root) is False
    assert not [e for e in runtime.journal.events if e["kind"] == ps.STOP_EVENT]
    assert runtime.system_outcome == "tool_call_cap"


def test_check_defers_to_an_accepted_done(on, monkeypatch, tmp_path):
    monkeypatch.setenv(ps.WINDOW_ENV, "2")
    root = _tree(tmp_path / "w", {"a.py": "x"})
    runtime = _runtime(completion_accepted=True, v2_accepted_done=True)
    for count in range(0, 6):
        if count:
            _answer(runtime, count)
        assert ps.check(runtime, root) is False


def test_an_unreadable_workspace_fails_open_and_says_so_once(on, monkeypatch, tmp_path):
    monkeypatch.setenv(ps.WINDOW_ENV, "2")
    runtime = _runtime()
    for count in range(0, 6):
        if count:
            _answer(runtime, count)
        assert ps.check(runtime, tmp_path / "missing") is False
    errors = [e for e in runtime.journal.events if e["kind"] == ps.ERROR_EVENT]
    assert len(errors) == 1 and runtime.system_outcome is None


def test_a_broken_red_reader_fails_open(on, monkeypatch, tmp_path):
    monkeypatch.setenv(ps.WINDOW_ENV, "2")
    root = _tree(tmp_path / "w", {"a.py": "x"})
    runtime = _runtime()
    runtime.test_receipts = [object()]
    monkeypatch.setattr(ps, "red_ids", lambda _runtime: (_ for _ in ()).throw(RuntimeError("boom")))
    for count in range(0, 6):
        if count:
            _answer(runtime, count)
        assert ps.check(runtime, root) is False
    assert [e for e in runtime.journal.events if e["kind"] == ps.ERROR_EVENT]


def test_a_reopened_journal_restores_the_window(on, monkeypatch, tmp_path):
    monkeypatch.setenv(ps.WINDOW_ENV, "4")
    root = _tree(tmp_path / "w", {"a.py": "x"})
    live = _runtime()
    for count in range(0, 3):
        if count:
            _answer(live, count)
        (root / "a.py").write_text(f"v{count}", encoding="utf-8")
        assert ps.check(live, root) is False
    records = [{"kind": "response_received", ps.SOURCE_KEY: 2}] + [
        e for e in live.journal.events if e["kind"] == ps.WINDOW_EVENT]
    assert records[1:], "a change is recorded so a reopened journal can rebuild the window"
    reopened = _runtime(Journal(records))
    outcomes = []
    for count in range(2, 10):
        if count > 2:
            _answer(reopened, count)
        outcomes.append(ps.check(reopened, root))
        if outcomes[-1]:
            break
    (stop,) = [e for e in reopened.journal.events if e["kind"] == ps.STOP_EVENT]
    assert stop["last_product_change_req"] == 2 and stop["request_index"] == 7


def test_stalled_is_a_permitted_terminal_only_for_a_plateau_stop():
    from kernel_terminal_policy import terminal_category, terminal_outcome_permitted

    plain = SimpleNamespace(step_cap=5)
    stopped = SimpleNamespace(step_cap=5, _plateau_stopped=True)
    assert terminal_category("stalled", plain) == "heuristic"
    assert terminal_category("stalled", stopped) == "stuck"
    assert terminal_outcome_permitted("stalled", stopped)
    assert not terminal_outcome_permitted("blocked", stopped)


def test_an_undispatched_prepared_request_may_name_the_plateau_stop():
    from kernel_completion_owner import (
        PROVIDER_REQUEST_NOT_DISPATCHED_REASON_CODES, record_provider_request_not_dispatched,
    )

    journal = Journal()
    assert "plateau_stop" in PROVIDER_REQUEST_NOT_DISPATCHED_REASON_CODES
    record_provider_request_not_dispatched(
        SimpleNamespace(journal=journal), request_id="req-1", reason_code="plateau_stop")
    assert journal.events[0]["reason_code"] == "plateau_stop"


def test_restart_classification_covers_every_event():
    from kernel_continuation_restart import DOCUMENTED_REJECT, SAFE_TAIL

    for kind in (ps.STOP_EVENT, ps.WINDOW_EVENT, ps.ERROR_EVENT, ps.DEFERRED_EVENT):
        assert kind in SAFE_TAIL and kind not in DOCUMENTED_REJECT


# --- pending side work defers the stop ---------------------------------------------------------

class _FakeWorker:
    """The two Worker surfaces the side-work reader looks at."""

    def __init__(self, *, alive=False, queued=0):
        import queue

        self.release = threading.Event()
        self.thread = threading.Thread(target=self.release.wait, daemon=True) if alive else None
        if self.thread is not None:
            self.thread.start()
        self.ready = queue.SimpleQueue()
        for item in range(queued):
            self.ready.put(item)

    def finish(self):
        self.release.set()
        if self.thread is not None:
            self.thread.join(timeout=scaled(5))


def _testmaker_runtime(worker, **fields):
    run = SimpleNamespace(worker=worker) if worker is not None else None
    return _runtime(_testmaker_run=run, **fields)


def _boundaries(runtime, root, first, last):
    """Run check() at each boundary; return [(count, stopped)] until the first stop."""
    seen = []
    for count in range(first, last + 1):
        if count:
            _answer(runtime, count)
        seen.append((count, ps.check(runtime, root)))
        if seen[-1][1]:
            break
    return seen


def _deferred(runtime):
    return [e for e in runtime.journal.events if e["kind"] == ps.DEFERRED_EVENT]


def test_a_slow_testmaker_defers_the_stop_until_it_resolves(on, monkeypatch, tmp_path):
    monkeypatch.setenv(ps.WINDOW_ENV, "4")
    root = _tree(tmp_path / "w", {"a.py": "x"})
    worker = _FakeWorker(alive=True)
    runtime = _testmaker_runtime(worker)
    runtime.test_receipts.append(_receipt("v", "PASS"))  # armed
    try:
        seen = _boundaries(runtime, root, 0, 8)
        assert not any(stopped for _, stopped in seen) and runtime.system_outcome is None
        assert not [e for e in runtime.journal.events if e["kind"] == ps.STOP_EVENT]
        (event,) = _deferred(runtime)
        assert event["pending"] == ["testmaker"] and event["dispatch"] is False
        assert event["producer"] == ps.PRODUCER and event["request_index"] == 5
    finally:
        worker.finish()
    # Resolved: the unchanged window fires at the very next boundary with the normal fields.
    _answer(runtime, 9)
    assert ps.check(runtime, root) is True
    (stop,) = [e for e in runtime.journal.events if e["kind"] == ps.STOP_EVENT]
    assert {k: stop[k] for k in ("request_index", "last_product_change_req",
                                 "last_new_red_req", "n_window")} == {
        "request_index": 10, "last_product_change_req": 0, "last_new_red_req": 0, "n_window": 4}
    assert runtime.system_outcome == "stalled" and runtime._plateau_stopped is True
    assert len(_deferred(runtime)) == 1


def test_undelivered_testmaker_results_in_the_ready_queue_still_defer(on, monkeypatch, tmp_path):
    monkeypatch.setenv(ps.WINDOW_ENV, "2")
    root = _tree(tmp_path / "w", {"a.py": "x"})
    worker = _FakeWorker(alive=False, queued=1)  # thread done, Completed not yet drained
    runtime = _testmaker_runtime(worker)
    assert not any(stopped for _, stopped in _boundaries(runtime, root, 0, 5))
    assert _deferred(runtime)[0]["pending"] == ["testmaker"]
    worker.ready.get_nowait()
    _answer(runtime, 6)
    assert ps.check(runtime, root) is True


def test_a_finished_idle_testmaker_does_not_defer(on, monkeypatch, tmp_path):
    monkeypatch.setenv(ps.WINDOW_ENV, "2")
    root = _tree(tmp_path / "w", {"a.py": "x"})
    for worker in (_FakeWorker(), None):
        runtime = _testmaker_runtime(worker)
        seen = _boundaries(runtime, root, 0, 5)
        assert seen[-1] == (2, True) and not _deferred(runtime)


def test_deferred_is_journaled_only_when_the_pending_set_changes(on, monkeypatch, tmp_path):
    monkeypatch.setenv(ps.WINDOW_ENV, "2")
    root = _tree(tmp_path / "w", {"a.py": "x"})
    worker = _FakeWorker(alive=True)
    runtime = _testmaker_runtime(worker)
    try:
        _boundaries(runtime, root, 0, 10)
        assert len(_deferred(runtime)) == 1
        monkeypatch.setattr("kernel_side_work.pending_side_work",
                            lambda *_a, **_k: ("testmaker", "witness_authoring"))
        _boundaries(runtime, root, 11, 13)
        assert [e["pending"] for e in _deferred(runtime)] == [
            ["testmaker"], ["testmaker", "witness_authoring"]]
    finally:
        worker.finish()


def test_pending_witness_authoring_defers_the_stop(on, monkeypatch, tmp_path):
    import kernel_blind_witness as witness

    monkeypatch.setenv(ps.WINDOW_ENV, "3")
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    pending = ["O1"]
    monkeypatch.setattr(witness, "pending_witness_ids", lambda schedule, **_k: list(pending))
    root = _tree(tmp_path / "w", {"a.py": "x"})
    runtime = _runtime(_blind_witness_state={"author_schedule": {"content_sha256": "c0"}})
    seen = _boundaries(runtime, root, 0, 7)
    assert not any(stopped for _, stopped in seen)
    (event,) = _deferred(runtime)
    assert event["pending"] == ["witness_authoring"]
    pending.clear()
    _answer(runtime, 8)
    assert ps.check(runtime, root) is True
    (stop,) = [e for e in runtime.journal.events if e["kind"] == ps.STOP_EVENT]
    assert stop["request_index"] == 9 and stop["n_window"] == 3


def test_a_broken_side_work_reader_fails_open_and_says_so_once(on, monkeypatch, tmp_path):
    monkeypatch.setenv(ps.WINDOW_ENV, "2")
    root = _tree(tmp_path / "w", {"a.py": "x"})

    class Exploding:
        @property
        def thread(self):
            raise RuntimeError("boom")

    runtime = _testmaker_runtime(Exploding())
    seen = _boundaries(runtime, root, 0, 6)
    assert seen[-1] == (2, True) and not _deferred(runtime)
    errors = [e for e in runtime.journal.events if e["kind"] == ps.ERROR_EVENT]
    assert len(errors) == 1 and errors[0]["error_type"] == "RuntimeError"


def test_a_reader_that_raises_outright_never_blocks_the_stop(on, monkeypatch, tmp_path):
    monkeypatch.setenv(ps.WINDOW_ENV, "2")
    root = _tree(tmp_path / "w", {"a.py": "x"})
    monkeypatch.setattr("kernel_side_work.pending_side_work",
                        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom")))
    runtime = _runtime()
    seen = _boundaries(runtime, root, 0, 6)
    assert seen[-1] == (2, True)
    assert len([e for e in runtime.journal.events if e["kind"] == ps.ERROR_EVENT]) == 1


# --- the side-work reader ----------------------------------------------------------------------

def test_reader_testmaker_source():
    from kernel_side_work import pending_side_work

    assert pending_side_work(SimpleNamespace()) == ()
    assert pending_side_work(_testmaker_runtime(None)) == ()
    assert pending_side_work(_testmaker_runtime(_FakeWorker())) == ()
    assert pending_side_work(_testmaker_runtime(SimpleNamespace(thread=None, ready=None))) == ()
    queued = _FakeWorker(queued=2)
    assert pending_side_work(_testmaker_runtime(queued)) == ("testmaker",)
    alive = _FakeWorker(alive=True)
    try:
        assert pending_side_work(_testmaker_runtime(alive)) == ("testmaker",)
    finally:
        alive.finish()
    assert pending_side_work(_testmaker_runtime(alive)) == ()


def test_reader_witness_source(monkeypatch):
    import kernel_blind_witness as witness
    from kernel_side_work import pending_side_work

    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    ids: list[str] = []
    monkeypatch.setattr(witness, "pending_witness_ids", lambda schedule, **_k: list(ids))
    runtime = _runtime(_blind_witness_state={"author_schedule": {"content_sha256": "mine"}})
    assert pending_side_work(runtime) == ()
    ids.append("O2")
    assert pending_side_work(runtime) == ("witness_authoring",)
    ids.clear()
    # A live claim counts only when it belongs to this runtime's schedule.
    other = ("/elsewhere", "theirs", ("g1",))
    witness._ACTIVE_WITNESS_AUTHOR_CLAIMS[other] = object()
    try:
        assert pending_side_work(runtime) == ()
        witness._ACTIVE_WITNESS_AUTHOR_CLAIMS[("/here", "mine", ("g1",))] = object()
        assert pending_side_work(runtime) == ("witness_authoring",)
    finally:
        witness._ACTIVE_WITNESS_AUTHOR_CLAIMS.pop(("/here", "mine", ("g1",)), None)
        witness._ACTIVE_WITNESS_AUTHOR_CLAIMS.pop(other, None)
    # Disabled authoring never advances, so it must never hold a stop.
    ids.append("O2")
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "off")
    assert pending_side_work(runtime) == ()
    assert pending_side_work(_runtime(_blind_witness_state={})) == ()


def test_reader_labels_are_sorted_and_each_source_fails_open_alone(monkeypatch):
    import kernel_blind_witness as witness
    import kernel_side_work as sw

    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    monkeypatch.setattr(witness, "pending_witness_ids", lambda schedule, **_k: ["O1"])
    worker = _FakeWorker(alive=True)
    runtime = _testmaker_runtime(worker, _blind_witness_state={"author_schedule": {}})
    try:
        assert sw.pending_side_work(runtime) == ("testmaker", "witness_authoring")
        monkeypatch.setattr(witness, "pending_witness_ids",
                            lambda *_a, **_k: (_ for _ in ()).throw(ValueError("bad schedule")))
        errors = []
        assert sw.pending_side_work(runtime, errors.append) == ("testmaker",)
        assert [type(e).__name__ for e in errors] == ["ValueError"]
    finally:
        worker.finish()


# --- live wiring: scripted provider ------------------------------------------------------------

def _call(name, **arguments):
    return json.dumps({"choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None, "tool_calls": [{
            "id": f"call_{name}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}]}}]}).encode()


_READS = ("shop/pricing.py", "tests/test_pricing.py", "shop/__init__.py")


def _read(index):
    return _call("read", path=_READS[index % len(_READS)])


def _note(index):
    """An edit that changes the product but leaves the failing check red."""
    return _call("str_replace", path="shop/pricing.py",
                 old_str="    return round(price * percent / 100, 2)",
                 new_str=f"    return round(price * percent / 100, 2)  # note {index}")


def _failing_check():
    return _call("run_tests", target="tests/test_pricing.py")


_OTHER = {"shop/other.py": "def ok():\n    return True\n",
          "tests/test_other.py": "from shop.other import ok\n\n\ndef test_ok():\n    assert ok() is True\n"}


# The scripted provider answers the very first request itself (a read of shop/pricing.py), so the
# response for the Nth main request is `responses(N - 2)` and request 1 is always that read.
def _scripted_run(tmp_path, monkeypatch, capsys, *, switch, window, responses, max_turns=30,
                  with_check=True, extra_files=None, green_start=True):
    from _journal import measurement_events

    from stateframe import cli, profiles
    from stateframe.scripted_endpoint import Script, make_handler

    workspace = tmp_path / "repo"
    shutil.copytree(ROOT / "examples" / "discount_bug", workspace)
    if not with_check:
        shutil.rmtree(workspace / "tests")
    elif green_start:
        # Start green so the plateau window is armed from the first check run; the buggy line stays
        # (unreachable) so `_note` still has its exact text to edit.
        pricing = workspace / "shop" / "pricing.py"
        pricing.write_text(pricing.read_text(encoding="utf-8").replace(
            "    return round(price * percent / 100, 2)",
            "    if percent >= 0:\n        return round(price * (100 - percent) / 100, 2)\n"
            "    return round(price * percent / 100, 2)"), encoding="utf-8")
    for name, text in (extra_files or {}).items():
        (workspace / name).write_text(text, encoding="utf-8")
    script = Script({"tokenize": {"mode": "ok"}, "slots": [65536], "steps": [{
        "tool": "read", "arguments": {"path": "shop/pricing.py"}}]})
    bodies: list[bytes] = []

    class Provider(make_handler(script)):
        def do_POST(self):
            if self.path != "/v1/chat/completions" or not script.requests:
                return super().do_POST()
            bodies.append(self.rfile.read(int(self.headers["Content-Length"])))
            index = len(bodies) - 1
            payload = responses(index) if index < 200 else b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_ENDPOINT_REQUEST_FORMAT", "llama.cpp")
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "off")
    profile = json.loads(profiles.profile_path(profiles.LOCAL).read_bytes())
    profile["switches"][ps.MODE_ENV] = switch
    profile["switches"][ps.WINDOW_ENV] = str(window)
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    run = tmp_path / "run"
    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    command = ["run", "--repo", str(workspace), "--task", "Fix the discount calculation in shop/pricing.py.",
               "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
               "--profile", str(profile_path), "--run-dir", str(run), "--test-python", sys.executable,
               "--max-turns", str(max_turns), "--run-timeout-seconds", str(scaled(900)),
               "--no-run-environment", "--quiet"]
    if with_check:
        command += ["--check", "tests/test_pricing.py"]
    try:
        cli.main(command)
    except SystemExit:
        pass
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    output = capsys.readouterr()
    assert (run / "engine-result.json").is_file(), output.out + output.err
    terminal = json.loads((run / "engine-result.json").read_bytes())["result"]
    return bodies, measurement_events(run), terminal, run, output


def _stops(rows):
    return [row for row in rows if row.get("kind") == ps.STOP_EVENT]


def _main_requests(rows):
    return len([row for row in rows if row.get(ps.SOURCE_KEY) is not None])


@pytest.mark.host_sandbox
def test_live_quiet_run_stops_after_the_window_and_is_journaled(tmp_path, monkeypatch, capsys):
    bodies, rows, terminal, run, output = _scripted_run(
        tmp_path, monkeypatch, capsys, switch="on", window=4, responses=_read_only)
    (stop,) = _stops(rows)
    assert stop["n_window"] == 4 and stop["last_product_change_req"] == 0
    assert stop["last_new_red_req"] == 0 and stop["request_index"] == 5
    assert _main_requests(rows) == 4, output.out + output.err
    assert terminal.get("result") == "STALLED", terminal
    assert terminal.get("reason_code") == ps.TERMINAL_REASON_CODE, terminal
    assert (run / "engine-result.json").is_file()
    assert any(row.get("kind") == "provider_request_not_dispatched"
               and row.get("reason_code") == "plateau_stop" for row in rows)
    # The scripted server answers request 1 itself, so the provider sees requests 2 to 4 only.
    assert len(bodies) == 3, "the prepared fifth request never reaches the provider"
    assert not any(row.get("kind") == "unbounded_no_progress_terminal" for row in rows)


def _read_only(index):
    return _read(index)


@pytest.mark.host_sandbox
def test_live_a_check_going_red_resets_the_window(tmp_path, monkeypatch, capsys):
    """The starter check is green, so the window is armed; a second check turning red is new."""
    def responses(index):
        return {0: _call("read", path="shop/other.py"),
                1: _call("run_tests", target="tests/test_other.py"),
                2: _call("str_replace", path="shop/other.py", old_str="return True", new_str="return False"),
                3: _call("run_tests", target="tests/test_other.py")}.get(index, _read(index))

    _, rows, terminal, _, output = _scripted_run(
        tmp_path, monkeypatch, capsys, switch="on", window=4, responses=responses,
        extra_files=_OTHER)
    (stop,) = _stops(rows)
    assert stop["last_new_red_req"] == 5, output.out + output.err
    assert stop["last_product_change_req"] == 4 and stop["request_index"] == 10
    assert terminal.get("result") == "STALLED"


@pytest.mark.host_sandbox
def test_live_a_starter_red_that_stays_red_never_stops(tmp_path, monkeypatch, capsys):
    """Before the first visible green a frozen red set is the model working, not a plateau."""
    def responses(index):
        return _failing_check() if index == 1 else _read(index)

    _, rows, _, _, output = _scripted_run(
        tmp_path, monkeypatch, capsys, switch="on", window=4, responses=responses, max_turns=12,
        green_start=False)
    assert _stops(rows) == [], output.out + output.err
    assert _main_requests(rows) > 8, output.out + output.err


@pytest.mark.host_sandbox
def test_live_an_edit_resets_the_window(tmp_path, monkeypatch, capsys):
    def responses(index):
        return _note(index) if index == 2 else _read(index)

    _, rows, _, _, output = _scripted_run(
        tmp_path, monkeypatch, capsys, switch="on", window=4, responses=responses)
    (stop,) = _stops(rows)
    assert stop["last_product_change_req"] == 4, output.out + output.err
    assert stop["request_index"] == 9


@pytest.mark.host_sandbox
def test_live_a_workspace_without_checks_stops_on_product_alone(tmp_path, monkeypatch, capsys):
    def responses(index):
        return _note(index) if index == 1 else _read(index)

    _, rows, terminal, _, output = _scripted_run(
        tmp_path, monkeypatch, capsys, switch="on", window=4, responses=responses, with_check=False)
    (stop,) = _stops(rows)
    assert stop["last_new_red_req"] == 0, output.out + output.err
    assert stop["last_product_change_req"] == 3 and stop["request_index"] == 8
    assert terminal.get("result") == "STALLED"


@pytest.mark.host_sandbox
def test_live_off_is_byte_identical_to_a_window_that_never_fires(tmp_path, monkeypatch, capsys):
    def responses(index):
        return _failing_check() if index == 1 else _read(index)

    off_bodies, off_rows, off_terminal, off_run, _ = _scripted_run(
        tmp_path / "off", monkeypatch, capsys, switch="off", window=4, responses=responses, max_turns=8)
    on_bodies, on_rows, on_terminal, on_run, _ = _scripted_run(
        tmp_path / "on", monkeypatch, capsys, switch="on", window=1000, responses=responses, max_turns=8)
    assert len(off_bodies) == len(on_bodies) >= 6
    for ordinal in range(2, len(off_bodies) + 2):
        name = f"{ordinal:04d}.request.json"
        assert (off_run / "wire" / name).read_bytes() == (on_run / "wire" / name).read_bytes()
    assert off_terminal.get("result") == on_terminal.get("result")
    assert off_terminal.get("reason_code") != ps.TERMINAL_REASON_CODE
    assert on_terminal.get("reason_code") != ps.TERMINAL_REASON_CODE
    assert not _stops(off_rows) and not _stops(on_rows)
    plateau = [row for row in off_rows if "plateau" in json.dumps(row)]
    assert plateau == [], "off writes nothing"


@pytest.mark.parametrize(("name", "value"), [
    (ps.MODE_ENV, "maybe"), (ps.WINDOW_ENV, "0"), (ps.WINDOW_ENV, "1001"), (ps.WINDOW_ENV, "x"),
])
def test_runner_refuses_bad_settings(monkeypatch, name, value):
    from stateframe import runner

    for other in runner.OPT_IN_SWITCHES:
        monkeypatch.delenv(other, raising=False)
    monkeypatch.setenv(name, value)
    with pytest.raises(runner.RunError, match=name):
        runner.resolve_opt_in_switches()


@pytest.mark.parametrize(("name", "value"), [
    (ps.MODE_ENV, "on"), (ps.MODE_ENV, "off"), (ps.WINDOW_ENV, "1"), (ps.WINDOW_ENV, "1000"),
])
def test_runner_accepts_valid_settings(monkeypatch, name, value):
    from stateframe import runner

    for other in runner.OPT_IN_SWITCHES:
        monkeypatch.delenv(other, raising=False)
    monkeypatch.setenv(name, value)
    assert runner.resolve_opt_in_switches()[name] == value


def test_shipped_profile_turns_the_stop_on_with_forty():
    from stateframe import profiles

    switches = json.loads(profiles.profile_path(profiles.DEFAULT).read_bytes())["switches"]
    assert switches[ps.MODE_ENV] == "on"
    assert switches[ps.WINDOW_ENV] == "40"


# --- green gate: the window arms only after the first visible green ---------------------------

def test_a_frozen_pre_green_plateau_never_stops(on, monkeypatch, tmp_path):
    """A run building toward its first pass (checks red, product and reds frozen) is not a plateau."""
    monkeypatch.setenv(ps.WINDOW_ENV, "4")
    root = _tree(tmp_path / "w", {"a.py": "x"})
    runtime = _runtime()
    runtime.test_receipts.append(_receipt("tests/visible/test_v.py", "BEHAVIOR_FAIL"))
    for count in range(30):
        if count:
            _answer(runtime, count)
        assert ps.check(runtime, root) is False
    assert runtime.system_outcome is None
    assert not [e for e in runtime.journal.events if e["kind"] == ps.STOP_EVENT]


def test_no_executed_check_keeps_the_product_only_rule(on, monkeypatch, tmp_path):
    """With no public check run there is no green signal; the window counts as before."""
    monkeypatch.setenv(ps.WINDOW_ENV, "4")
    root = _tree(tmp_path / "w", {"a.py": "x"})
    runtime = _runtime()
    fired = None
    for count in range(30):
        if count:
            _answer(runtime, count)
        if ps.check(runtime, root):
            fired = count
            break
    assert fired == 4


def test_a_post_green_plateau_stops_a_full_window_after_first_green(on, monkeypatch, tmp_path):
    monkeypatch.setenv(ps.WINDOW_ENV, "4")
    root = _tree(tmp_path / "w", {"a.py": "x"})
    runtime = _runtime()
    runtime.test_receipts.append(_receipt("tests/visible/test_v.py", "BEHAVIOR_FAIL"))
    fired = None
    for count in range(40):
        if count:
            _answer(runtime, count)
        if count == 10:
            runtime.test_receipts.append(_receipt("tests/visible/test_v.py", "PASS"))
        if ps.check(runtime, root):
            fired = count
            break
    assert fired == 14
    (stop,) = [e for e in runtime.journal.events if e["kind"] == ps.STOP_EVENT]
    assert stop["request_index"] == 15 and stop["last_product_change_req"] == 10


def test_a_red_after_first_green_does_not_disarm(on, monkeypatch, tmp_path):
    monkeypatch.setenv(ps.WINDOW_ENV, "4")
    root = _tree(tmp_path / "w", {"a.py": "x"})
    runtime = _runtime()
    runtime.test_receipts.append(_receipt("tests/visible/test_v.py", "PASS"))
    fired = None
    for count in range(40):
        if count:
            _answer(runtime, count)
        if count == 2:
            runtime.test_receipts.append(_receipt("tests/visible/test_v.py", "BEHAVIOR_FAIL"))
        if ps.check(runtime, root):
            fired = count
            break
    assert fired == 6


def test_the_armed_flag_survives_a_snapshot_and_old_snapshots_are_armed():
    window = ps.PlateauWindow(4)
    window.observe(0, "h", (), green=False)
    assert window.armed is False and window.observe(9, "h", (), green=False) is None
    restored = ps.PlateauWindow.from_snapshot(window.snapshot())
    assert restored is not None and restored.armed is False
    legacy = window.snapshot()
    legacy.pop("armed")
    assert ps.PlateauWindow.from_snapshot(legacy).armed is True
    bad = window.snapshot()
    bad["armed"] = "yes"
    assert ps.PlateauWindow.from_snapshot(bad) is None


def test_checks_green_needs_a_run_and_no_latest_red():
    assert ps.checks_green(SimpleNamespace(test_receipts=[])) is None
    assert ps.checks_green(SimpleNamespace(test_receipts=[_receipt("a", "PASS")])) is True
    assert ps.checks_green(SimpleNamespace(test_receipts=[
        _receipt("a", "PASS"), _receipt("b", "BEHAVIOR_FAIL")])) is False
    assert ps.checks_green(SimpleNamespace(test_receipts=[
        _receipt("a", "BEHAVIOR_FAIL"), _receipt("a", "PASS")])) is True
