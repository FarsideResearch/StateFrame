"""Scoped required working set: a scope too big for the request keeps the relevant files whole."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_turn_rebuild_fresh_allocation import _run_live_turn

from stateframe.workcopy import create
from _separate_runs import separate_runs  # noqa: F401

CONTEXT = 65_536
BIG = 70_000


def _write_repo(tmp_path: Path, *, extra: int = 11, big: int = BIG, name="scoped-repo",
                files: dict | None = None, tests: bool = True):
    repo = tmp_path / name
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "answer.py").write_text("def answer():\n    return 1\n", encoding="utf-8")
    for index in range(extra):
        body = "".join(f"def f{index}_{n}():\n    return {n}\n" for n in range(big // 30))
        (repo / "app" / f"mod{index:02d}.py").write_text(body, encoding="utf-8")
    (repo / "tests" / "test_answer.py").write_text(
        "from app.answer import answer\n\ndef test_answer():\n    assert answer() == 2\n",
        encoding="utf-8")
    for relative, data in (files or {}).items():
        (repo / relative).write_bytes(data if isinstance(data, bytes) else data.encode())
    return create(repo, tmp_path / (name + "-copy"))


def _declare(files):
    def hook(_call, runtime, _args, _kwargs):
        row = dict(runtime.owner.task_row)
        row["files"] = list(files)
        row["scope_source"] = "inferred"
        row["scoped_edits"] = True
        runtime.owner.task_row = row
        runtime.owner.f2p_ids = ["tests/test_answer.py"]
    return hook


def _scope(extra=11):
    return ["app/answer.py", *[f"app/mod{i:02d}.py" for i in range(extra)]]


def _run(tmp_path, monkeypatch, repo, files, task_text=None, **kw):
    monkeypatch.setenv("STATEFRAME_CONTEXT_TOKENS", str(CONTEXT))
    import kernel_request_kind
    monkeypatch.setattr(kernel_request_kind, "guard_physical_send", lambda *a, **k: None)
    return _run_live_turn(
        tmp_path, monkeypatch, repo, task_id=kw.pop("task_id", "scoped"),
        expected_output_tokens=16_000, prepare_input_hook=_declare(files) if files else None, slots=[CONTEXT],
        script_steps=kw.pop("script_steps", [{"tool": "done", "arguments": {}}]),
        max_steps=kw.pop("max_steps", 1), stop_after=None,
        task_text=task_text or "Fix answer in app/answer.py so the public test passes.", **kw)


def _kinds(events, kind):
    return [event for event in events if event.get("kind") == kind]


def _text(request) -> str:
    return json.dumps(request["messages"])


_CACHE: dict[str, tuple] = {}


def _large(tmp_path_factory, monkeypatch_factory, mode: str):
    """One large-scope run per mode, shared by the tests that inspect it."""
    if mode not in _CACHE:
        from _pytest.monkeypatch import MonkeyPatch

        with MonkeyPatch.context() as patch:
            tmp = tmp_path_factory.mktemp(f"scoped-{mode}")
            for key, value in json.loads(
                    (Path(__file__).resolve().parents[1] / "src/stateframe/profiles/r2hc3.json"
                     ).read_text())["switches"].items():
                if key != "STATEFRAME_PROTECT_TESTS":
                    patch.setenv(key, value)
            patch.setenv("STATEFRAME_SCOPED_REQUIRED", mode)
            _CACHE[mode] = _run(tmp, patch, _write_repo(tmp), _scope(), task_id=f"scoped-{mode}")
    return _CACHE[mode]


@pytest.fixture(scope="module")
def large_on(tmp_path_factory):
    return _large(tmp_path_factory, None, "on")


@pytest.fixture(scope="module")
def large_off(tmp_path_factory):
    return _large(tmp_path_factory, None, "off")


def test_large_scope_blocks_when_the_switch_is_off(large_off):
    _outcome, events, requests, _captures, _wires = large_off

    assert not requests
    blocked, = _kinds(events, "working_set_blocked")
    assert blocked["suspension"]["reason_code"] == "HERO_REQUIRED_SOURCE_OVER_CAP"
    assert not _kinds(events, "scoped_required_selected")


def test_large_scope_dispatches_with_the_ranked_subset(large_on):
    _outcome, events, requests, _captures, _wires = large_on

    assert requests, [(e.get("kind"), e.get("reason_code")) for e in events]
    assert not _kinds(events, "working_set_blocked")
    selected = _kinds(events, "scoped_required_selected")[-1]
    assert selected["admitted"] == ["app/answer.py"]
    assert selected["reasons"]["app/answer.py"] == "a"
    assert sorted(selected["navigable"]) == [f"app/mod{i:02d}.py" for i in range(11)]
    assert selected["paged"] == []
    assert selected["floor_bytes_before"] > selected["cap"] > selected["floor_bytes_after"]
    wire = _text(requests[-1])
    assert "def answer():" in wire


def test_navigable_files_are_listed_with_size_and_the_read_tool(large_on):
    _outcome, _events, requests, _captures, _wires = large_on
    wire = _text(requests[-1])

    assert "[Scoped source index]" in wire
    assert "read tool" in wire
    assert "app/mod03.py (" in wire and " bytes)" in wire
    assert "def f3_2332():" not in wire


# ---- ranking and selection (pure, no live run) ----

def _slot(path: str, text: str, ordinal: int):
    import hashlib

    from kernel_read_receipts import ReceiptIdentity, line_digests_with_numbers
    from kernel_working_set_snapshot import SourceSlot

    revision = "sha256:" + hashlib.sha256(text.encode()).hexdigest()
    last = max(1, len(text.splitlines()))
    identity = ReceiptIdentity(path, revision, 1, last, 0, len(text.encode()),
                               revision.removeprefix("sha256:"), None)
    digests, numbers = line_digests_with_numbers(text, 1)
    key = "whole:" + path
    return SourceSlot(key, (key,), identity, text, f"[Current source: {path}]\n{text}", digests,
                      numbers, json.dumps({"path": path}).encode(), ordinal, 0, "OPTIONAL",
                      kind="task_source", payload_start=len(f"[Current source: {path}]\n"))


def _snapshot(slots, *, byte_cap=10_000):
    from kernel_working_set_snapshot import PreparationSnapshot

    body = {"model": "m", "messages": [{"role": "system", "content": "s"}]}
    return PreparationSnapshot(json.dumps(body).encode(), tuple(slots), "r", 1, byte_cap,
                               source_first=True, hero_source_evidence=True)


def _inputs(task="", check="from pkg.core import run\n"):
    from kernel_scoped_required import RankInputs

    sources = {
        "pkg/__init__.py": "",
        "pkg/core.py": "from pkg import helper\n",
        "pkg/helper.py": "",
        "pkg/named_by_task.py": "from pkg import deep\n",
        "pkg/deep.py": "",
        "pkg/rest_one.py": "",
        "pkg/rest_two.py": "",
    }
    return RankInputs(tuple(sorted(sources)), sources, {"tests/test_core.py": check}, task)


def test_ranking_orders_check_imports_then_task_names_then_imports_then_scope_order():
    from kernel_scoped_required import ranked_order

    order = ranked_order(_inputs(task="Please fix pkg/named_by_task.py today"))

    # core.py is imported by the check; named_by_task.py is named in the task; helper.py is imported
    # by core.py and deep.py by named_by_task.py. __init__.py is only imported as a package name.
    assert order[:4] == [("pkg/core.py", "a"), ("pkg/named_by_task.py", "b"),
                         ("pkg/deep.py", "c"), ("pkg/helper.py", "c")]
    tiers = [tier for _path, tier in order]
    assert tiers == sorted(tiers)
    assert [path for path, tier in order if tier == "d"] == [
        "pkg/__init__.py", "pkg/rest_one.py", "pkg/rest_two.py"]
    assert order == ranked_order(_inputs(task="Please fix pkg/named_by_task.py today"))


def test_ranking_without_imports_task_or_checks_is_scope_order():
    from kernel_scoped_required import RankInputs, ranked_order

    inputs = RankInputs(("b.txt", "a.md"), {}, {}, "")

    assert ranked_order(inputs) == [("b.txt", "d"), ("a.md", "d")]


def test_ranking_function_is_injectable():
    from kernel_scoped_required import ranked_order

    order = ranked_order(_inputs(), lambda inputs: [("pkg/rest_two.py", "a"), ("missing.py", "a")])

    assert order[0] == ("pkg/rest_two.py", "a")
    assert all(path != "missing.py" for path, _ in order)
    assert {path for path, _ in order} == set(_inputs().paths)


def _select(limit, *, byte_cap=10_000, names=("pkg/core.py", "pkg/helper.py", "pkg/rest_one.py")):
    from kernel_scoped_required import select

    slots = [_slot("tests/test_core.py", "from pkg.core import run\n", 1)]
    slots += [_slot(name, "x = 1\n" * size, number + 2)
              for number, (name, size) in enumerate(zip(names, (100, 100, 100), strict=True))]
    snap = _snapshot(slots, byte_cap=byte_cap)
    calls = []

    def trial(candidate):
        total = sum(len(slot.payload) for slot in candidate.sources)
        calls.append(total)
        return candidate if total <= limit else None

    return select(snap, frozenset({"tests/test_core.py"}), "", trial=trial), calls


def test_selection_admits_in_rank_order_while_the_request_fits():
    (selection, snap, _result), _calls = _select(limit=1300)

    assert selection.admitted == ("pkg/core.py", "pkg/helper.py")
    assert selection.navigable == ("pkg/rest_one.py",)
    assert selection.reasons["pkg/core.py"] == "a"
    assert {slot.identity.path for slot in snap.sources} == {
        "tests/test_core.py", "pkg/core.py", "pkg/helper.py"}
    assert selection.floor_bytes_before > selection.floor_bytes_after


def test_selection_fails_closed_when_the_checks_alone_do_not_fit():
    (selection, snap, result), _calls = _select(limit=5)

    assert snap is None and result is None
    assert selection.admitted == ()
    assert set(selection.navigable) == {"pkg/core.py", "pkg/helper.py", "pkg/rest_one.py"}


def test_selection_never_prices_what_cannot_fit_the_byte_cap():
    (selection, _snap, _result), calls = _select(limit=10**9, byte_cap=300)

    assert selection.admitted == ()
    assert calls == [len("from pkg.core import run\n")]


# ---- any-workspace matrix (live runs) ----

def _profile(patch, mode="on"):
    for key, value in json.loads(
            (Path(__file__).resolve().parents[1] / "src/stateframe/profiles/r2hc3.json"
             ).read_text())["switches"].items():
        if key != "STATEFRAME_PROTECT_TESTS":
            patch.setenv(key, value)
    patch.setenv("STATEFRAME_SCOPED_REQUIRED", mode)


def _real_row(patch):
    """Use the real scope inference (no --target) instead of the scripted declaration."""
    import test_turn_rebuild_fresh_allocation as harness

    original = harness.build_row

    def build(work, **kwargs):
        kwargs["target"] = None
        return original(work, **kwargs)

    patch.setattr(harness, "build_row", build)


def _cached(key, tmp_path_factory, build):
    if key not in _CACHE:
        from _pytest.monkeypatch import MonkeyPatch

        with MonkeyPatch.context() as patch:
            _CACHE[key] = build(tmp_path_factory.mktemp(key), patch)
    return _CACHE[key]


def _small(tmp, patch, mode):
    _profile(patch, mode)
    return _run(tmp, patch, _write_repo(tmp, extra=0), ["app/answer.py"], task_id=f"small-{mode}")


@pytest.fixture(scope="module")
def small_on(tmp_path_factory):
    return _cached("small-on", tmp_path_factory, lambda tmp, patch: _small(tmp, patch, "on"))


@pytest.fixture(scope="module")
def small_off(tmp_path_factory):
    return _cached("small-off", tmp_path_factory, lambda tmp, patch: _small(tmp, patch, "off"))


def _stable(value):
    """Mask per-run receipt ids, which differ between any two runs of the same request."""
    import re

    text = value.decode() if isinstance(value, bytes) else value
    # Runs share one process: an earlier run in it can leave extra receipt paragraphs for other
    # revisions of the same test. Receipts are per-run facts, so compare the request without them.
    text = re.sub(r"\b[0-9a-f]{20,24}\b", "ID", text)
    return re.sub(r"Receipt ID records .*?(?:\\n\\n|\n\n)", "", text)


def _first_main_request(requests):
    return json.dumps(requests[0], sort_keys=True)


def test_scope_that_fits_is_byte_identical_with_the_switch_off(small_on, small_off):
    _o, _events, on_requests, _c, on_wires = small_on
    _o, _events, off_requests, _c, off_wires = small_off

    assert on_requests and off_requests
    assert _stable(on_wires[0]) == _stable(off_wires[0])
    assert _stable(_first_main_request(on_requests)) == _stable(_first_main_request(off_requests))


def test_scope_that_fits_journals_the_whole_selection(small_on, small_off):
    selected, = _kinds(small_on[1], "scoped_required_selected")
    assert selected["admitted"] == ["app/answer.py"]
    assert selected["navigable"] == [] and selected["paged"] == []
    assert selected["floor_bytes_before"] == selected["floor_bytes_after"]
    assert not _kinds(small_off[1], "scoped_required_selected")
    assert "[Scoped source index]" not in _text(small_on[2][0])


def _huge(tmp, patch):
    import kernel_request_budget

    _profile(patch)
    patch.setattr(kernel_request_budget, "ENDPOINT_VERIFIED_MAX_REQUEST_BYTES", 100_000)
    work = _write_repo(tmp, extra=0, name="odd", files={"app/huge.py": "x = 1\n" * 30_000})
    return _run(tmp, patch, work, ["app/answer.py", "app/huge.py"], task_id="odd")


@pytest.fixture(scope="module")
def odd_run(tmp_path_factory):
    return _cached("odd", tmp_path_factory, _huge)


def test_huge_files_are_skipped_with_a_note_never_required(odd_run):
    _o, events, requests, _c, _w = odd_run

    assert requests and not _kinds(events, "working_set_blocked")
    selected = _kinds(events, "scoped_required_selected")[-1]
    assert selected["skipped"] == {"app/huge.py": "over_wire_limit"}
    assert selected["admitted"] == ["app/answer.py"]
    wire = _text(requests[-1])
    assert "app/huge.py (" in wire
    assert "x = 1\\n" * 300 not in wire


def _windows(tmp_path, monkeypatch, *, mode):
    from kernel_working_set_windows import whole_task_windows

    monkeypatch.setenv("STATEFRAME_SCOPED_REQUIRED", mode)
    (tmp_path / "ok.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "latin.dat").write_bytes(b"caf\xe9\n")
    row = {"files": ["ok.py", "latin.dat"]}
    runtime = SimpleNamespace(owner=SimpleNamespace(root=str(tmp_path), task_row=row))
    return runtime, whole_task_windows(runtime, [], set(), ())


def test_binary_scoped_file_is_skipped_with_a_note_when_the_switch_is_on(tmp_path, monkeypatch):
    runtime, windows = _windows(tmp_path, monkeypatch, mode="on")

    assert [slot.identity.path for slot in windows] == ["ok.py"]
    assert runtime._scoped_required_skipped == {"latin.dat": ("not_text", 5)}


def test_binary_scoped_file_keeps_the_previous_failure_when_the_switch_is_off(tmp_path, monkeypatch):
    _runtime, windows = _windows(tmp_path, monkeypatch, mode="off")

    from kernel_stateframe_action_ledger import ActionLedgerError

    with pytest.raises(ActionLedgerError):
        list(windows)


def _big_repo(tmp, patch):
    _profile(patch)
    _real_row(patch)
    repo = tmp / "big-repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "data").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "answer.py").write_text("def answer():\n    return 1\n", encoding="utf-8")
    for name in ("big_a", "big_b"):
        (repo / "app" / f"{name}.py").write_text(
            "".join(f"def {name}_{n}():\n    return {n}\n" for n in range(9_000)), encoding="utf-8")
    for number in range(5_000):
        (repo / "pkg").mkdir(exist_ok=True)
        (repo / "pkg" / f"m{number:04d}.py").write_text(f"VALUE = {number}\n", encoding="utf-8")
    with (repo / "data" / "blob.bin").open("wb") as blob:
        blob.truncate(30 * 1024 * 1024)
    (repo / "tests" / "test_answer.py").write_text(
        "from app.answer import answer\n\ndef test_answer():\n    assert answer() == 2\n",
        encoding="utf-8")
    work = create(repo, tmp / "big-copy")
    monkey_task = "Fix answer in app/answer.py so the public test passes. See app/big_a.py and app/big_b.py."
    return _run(tmp, patch, work, None, task_id="big", task_text=monkey_task)


@pytest.fixture(scope="module")
def big_run(tmp_path_factory):
    return _cached("big", tmp_path_factory, _big_repo)


def test_five_thousand_file_repo_reaches_the_first_send(big_run):
    _o, events, requests, _c, _w = big_run

    assert requests, [(e.get("kind"), e.get("reason_code")) for e in events][-8:]
    assert not _kinds(events, "working_set_blocked")
    selected = _kinds(events, "scoped_required_selected")[-1]
    assert "app/answer.py" in selected["admitted"]
    assert selected["reasons"]["app/answer.py"] == "a"
    assert {"app/big_a.py", "app/big_b.py"} <= set(selected["navigable"]) | set(selected["admitted"])
    assert selected["floor_bytes_before"] >= selected["floor_bytes_after"]


def _empty(tmp, patch):
    _profile(patch)
    _real_row(patch)
    repo = tmp / "empty-repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_answer.py").write_text(
        "from app.answer import answer\n\ndef test_answer():\n    assert answer() == 2\n",
        encoding="utf-8")
    return _run(tmp, patch, create(repo, tmp / "empty-copy"), None, task_id="empty",
                task_text="Create app/answer.py with a function answer() that returns 2.")


@pytest.fixture(scope="module")
def empty_run(tmp_path_factory):
    return _cached("empty", tmp_path_factory, _empty)


def test_greenfield_folder_has_an_empty_required_set_and_reaches_the_first_send(empty_run):
    _o, events, requests, _c, _w = empty_run

    assert requests, [(e.get("kind"), e.get("reason_code")) for e in events][-8:]
    assert not _kinds(events, "working_set_blocked")


def test_synthetic_workspaces_are_not_git_repositories(tmp_path_factory):
    for key in ("small-on", "odd", "big", "empty"):
        if key in _CACHE:
            roots = list(tmp_path_factory.getbasetemp().glob(f"{key}*/*"))
            assert roots and not any((root / ".git").exists() for root in roots)


# ---- narrow / memo / index (pure) ----

class _Journal:
    def __init__(self):
        self.events = []

    def emit(self, kind, **fields):
        self.events.append({"kind": kind, **fields})


def _world(limit, count=6):
    slots = [_slot("tests/test_core.py", "from pkg.core import run\n", 1)]
    slots += [_slot(f"pkg/{name}.py", "x = 1\n" * 100, number + 2)
              for number, name in enumerate(["core", *[f"m{i}" for i in range(count)]])]
    snap = _snapshot(slots, byte_cap=100_000)

    def trial(candidate):
        total = sum(len(slot.payload) for slot in candidate.sources)
        return ("blocked" if total > limit else "ok", [], ())

    def fresh():
        runtime = SimpleNamespace(_scoped_required_checks=frozenset({"tests/test_core.py"}),
                                  _scoped_required_skipped={})
        return runtime, SimpleNamespace(journal=_Journal(), request_id="r1")

    return snap, trial, fresh


def _narrow(snap, trial, runtime, capture):
    from kernel_scoped_required import narrow

    return narrow(runtime, capture, snap, snap, trial, is_blocked=lambda value: value == "blocked",
                  task_text="")


def test_narrow_keeps_the_ranked_subset_and_journals_it_once():
    snap, trial, fresh = _world(limit=1_300)
    runtime, capture = fresh()

    narrowed, (result, _dropped, _suffix) = _narrow(snap, trial, runtime, capture)

    assert result == "ok"
    paths = {slot.identity.path for slot in narrowed.sources}
    assert "pkg/core.py" in paths and "tests/test_core.py" in paths
    assert len(paths) == 3
    event, = capture.journal.events
    assert event["kind"] == "scoped_required_selected"
    assert event["admitted"][0] == "pkg/core.py" and event["paged"] == []
    assert "[Scoped source index]" in narrowed.source_index
    # the same selection is not journaled again
    from kernel_scoped_required import emit_selected, fits_selection

    emit_selected(runtime, capture, fits_selection(snap, runtime._scoped_required_checks))
    assert len(capture.journal.events) == 2


def test_selection_is_deterministic_across_a_resume():
    snap, trial, fresh = _world(limit=1_300)
    first_runtime, first_capture = fresh()
    second_runtime, second_capture = fresh()

    first = _narrow(snap, trial, first_runtime, first_capture)
    second = _narrow(snap, trial, second_runtime, second_capture)

    assert first[0] == second[0]
    assert first_capture.journal.events == second_capture.journal.events


def test_memo_replays_the_selection_before_any_block():
    from kernel_scoped_required import apply_memo

    snap, trial, fresh = _world(limit=1_300)
    runtime, capture = fresh()
    narrowed, _ = _narrow(snap, trial, runtime, capture)

    assert apply_memo(runtime, snap) == narrowed
    untouched_runtime, _ = fresh()
    assert apply_memo(untouched_runtime, snap) is snap


def test_narrow_lists_every_file_when_not_even_the_checks_fit():
    snap, trial, fresh = _world(limit=5)
    runtime, capture = fresh()

    narrowed, (result, _dropped, _suffix) = _narrow(snap, trial, runtime, capture)

    assert result == "ok" and narrowed.sources == ()
    event, = capture.journal.events
    assert event["kind"] == "scoped_required_selected" and event["admitted"] == []
    assert event["checks_not_shown"] == ["tests/test_core.py"]
    products = [f"pkg/{name}.py" for name in ["core", *[f"m{i}" for i in range(6)]]]
    assert sorted(event["navigable"]) == sorted(products)
    for path in (*products, "tests/test_core.py"):
        assert f"- {path} (" in narrowed.source_index
    assert "These test files are part of the public checks" in narrowed.source_index


def test_narrow_fails_closed_with_an_event_when_nothing_fits():
    snap, _trial, fresh = _world(limit=5)
    runtime, capture = fresh()

    assert _narrow(snap, lambda _candidate: ("blocked", [], ()), runtime, capture) is None
    event, = capture.journal.events
    assert event["kind"] == "scoped_required_unfit"
    assert event["scope_files"] == sorted(f"pkg/{n}.py" for n in ["core", *[f"m{i}" for i in range(6)]])
    assert event["required_bytes"] > 0


def _exception_world():
    """The checks alone are over the ordinary byte cap, as after a provider count is learned."""
    slots = [_slot("tests/test_core.py", "from pkg.core import run\n" + "# x\n" * 1_000, 1),
             _slot("pkg/core.py", "x = 1\n" * 1_000, 2)]
    runtime = SimpleNamespace(_scoped_required_checks=frozenset({"tests/test_core.py"}),
                              _scoped_required_skipped={})
    return _snapshot(slots, byte_cap=3_000), runtime, SimpleNamespace(journal=_Journal(), request_id="r1")


def test_the_exception_room_is_not_judged_by_the_ordinary_byte_cap():
    from kernel_scoped_required import narrow

    snap, runtime, capture = _exception_world()

    def sized(limit):
        return lambda candidate: (
            "blocked" if sum(len(slot.payload) for slot in candidate.sources) > limit else "ok", [], ())

    narrowed, _ = narrow(runtime, capture, snap, snap, sized(20_000), ordinary_trial=sized(2_000),
                         exception_byte_cap=20_000, is_blocked=lambda value: value == "blocked",
                         task_text="")

    assert {slot.identity.path for slot in narrowed.sources} == {"tests/test_core.py", "pkg/core.py"}


def test_narrow_leaves_out_a_file_that_would_cost_the_task_or_the_newest_reply():
    from kernel_scoped_required import narrow

    snap, runtime, capture = _exception_world()

    def trial(candidate):
        cut = [{"slot_id": "message:7", "kind": "message", "role": "tool",
                "original_bytes": 900, "retained_bytes": 0}]
        return "ok", cut if candidate.sources else [], ()

    narrowed, _ = narrow(runtime, capture, snap, snap, trial,
                         is_blocked=lambda value: value == "blocked", task_text="")

    assert narrowed.sources == ()
    assert "- pkg/core.py (" in narrowed.source_index


def test_files_left_out_earlier_stay_in_the_index_that_is_sent():
    snap, trial, fresh = _world(limit=1_300)
    runtime, capture = fresh()
    runtime._scoped_required_memo = {"navigable": ("pkg/gone.py",), "sizes": {"pkg/gone.py": 777}}
    priced = []

    def watched(candidate):
        priced.append(candidate.source_index)
        return trial(candidate)

    _narrow(snap, watched, runtime, capture)

    assert "- pkg/gone.py (777 bytes)" in priced[-1]


def test_ranking_follows_relative_imports_and_names_the_task_uses():
    from kernel_scoped_required import RankInputs, ranked_order

    sources = {"pkg/__init__.py": "from .engine import Engine\nfrom . import util\n",
               "pkg/engine.py": "", "pkg/other.py": "", "pkg/rates.py": "def apply_rate(): ...\n",
               "pkg/util.py": "def apply_rate(): ...\n"}
    order = ranked_order(RankInputs(tuple(sorted(sources)), sources,
                                    {"tests/test_x.py": "import pkg\n"},
                                    "`apply_rate` rounds the wrong way."))

    assert order == [("pkg/__init__.py", "a"), ("pkg/util.py", "c"), ("pkg/engine.py", "c"),
                     ("pkg/rates.py", "d"), ("pkg/other.py", "d")]


def _request_leaving_out(monkeypatch, *paths, text=""):
    """A request built by the host that lists ``paths``; ``text`` is ordinary content in it."""
    from kernel_scoped_required import apply_memo

    monkeypatch.setenv("STATEFRAME_SCOPED_REQUIRED", "on")
    slots = [_slot(path, "x = 1\n", number) for number, path in enumerate((*paths, "app/shown.py"), 1)]
    capture = SimpleNamespace(journal=_Journal(), request_id="r1", qualified_request=SimpleNamespace(
        body={"messages": [{"role": "user", "content": text}]}))
    memo = {"navigable": paths, "checks": {}, "sizes": {}} if paths else None
    apply_memo(SimpleNamespace(_scoped_required_memo=memo), _snapshot(slots, byte_cap=100_000), capture)
    return capture


def test_replacing_a_whole_file_that_was_not_shown_is_refused(monkeypatch):
    from kernel_scoped_required import INDEX_LIMIT, unshown_replacement_refusal

    capture = _request_leaving_out(monkeypatch, "app/tables.py")
    refusal = unshown_replacement_refusal(capture, "app/tables.py", read=False)
    assert "not shown in full" in refusal and "read app/tables.py" in refusal
    assert unshown_replacement_refusal(capture, "app/tables.py", read=True) is None
    assert unshown_replacement_refusal(capture, "app/shown.py", read=False) is None
    assert unshown_replacement_refusal(None, "app/tables.py", read=False) is None
    # Files past the index limit are only counted in the text. They are protected all the same.
    many = [f"app/f{number:03d}.py" for number in range(INDEX_LIMIT + 1)]
    capture = _request_leaving_out(monkeypatch, *many)
    assert all(unshown_replacement_refusal(capture, path, read=False) for path in many)
    assert unshown_replacement_refusal(capture, "app/shown.py", read=False) is None


def test_the_words_of_the_index_in_an_ordinary_file_refuse_nothing(monkeypatch):
    """A repository may hold a file, a task or a test that quotes the host's own list."""
    from kernel_scoped_required import navigable_index, unshown_replacement_refusal

    quoted = navigable_index([("app/shown.py", 9_000)]) + "\n- and 4 more editable files (90 bytes)"
    for paths in ((), ("app/tables.py",)):
        capture = _request_leaving_out(monkeypatch, *paths, text=quoted)
        assert unshown_replacement_refusal(capture, "app/shown.py", read=False) is None
        assert unshown_replacement_refusal(capture, "app/other.py", read=False) is None


def test_check_output_that_quotes_the_index_arrives_in_full():
    """The list is replaced by where the host keeps it. Test output may contain the same line."""
    from kernel_scoped_required import INDEX_HEADER, with_index
    from kernel_working_set_render import render_assignment

    output = f"1 failed\nbefore\n{INDEX_HEADER}\n- app/quoted.py (5 bytes)\nE   the last line of the failure"
    snapshot = replace(_snapshot([], byte_cap=100_000), public_check_output=output)
    first = with_index(snapshot, [("app/one.py", 10)])
    second = with_index(first, [("app/two.py", 20)])
    text = "\n".join(row["content"] for row in json.loads(
        render_assignment(second, {}).wire)["messages"])
    assert output + "\n" + second.source_index in text
    assert "app/two.py (20 bytes)" in text and "app/one.py" not in text
    assert with_index(second, []) == snapshot, "without files to list nothing of the list stays"


def test_navigable_index_is_bounded():
    from kernel_scoped_required import INDEX_LIMIT, navigable_index

    block = navigable_index([(f"f{i}.py", 10 + i) for i in range(INDEX_LIMIT + 25)])

    assert block.count("\n- ") == INDEX_LIMIT + 1
    assert "and 25 more editable files" in block
    assert navigable_index([]) == ""


def test_switch_is_off_by_default_and_rejects_bad_values(monkeypatch):
    from kernel_scoped_required import enabled, scoped_required_mode

    monkeypatch.delenv("STATEFRAME_SCOPED_REQUIRED", raising=False)
    assert not enabled()
    monkeypatch.setenv("STATEFRAME_SCOPED_REQUIRED", "on")
    assert enabled()
    monkeypatch.setenv("STATEFRAME_SCOPED_REQUIRED", "maybe")
    with pytest.raises(ValueError):
        scoped_required_mode()


def test_shipped_profile_turns_the_switch_on():
    profile = json.loads((Path(__file__).resolve().parents[1]
                          / "src/stateframe/profiles/r2hc3.json").read_text())
    assert profile["switches"]["STATEFRAME_SCOPED_REQUIRED"] == "on"


def _edit_after_read(ceiling):
    def run(tmp, patch):
        _profile(patch)
        # The scripted turn after the read must fit the frame ceiling like any other request.
        patch.setenv("STATEFRAME_CEILING", ceiling)
        steps = [
            {"tool": "read", "arguments": {"path": "app/mod03.py"}},
            {"tool": "str_replace", "arguments": {
                "path": "app/mod03.py", "old_str": "def f3_0():\n    return 0\n",
                "new_str": "def f3_0():\n    return 100\n"}},
            {"tool": "done", "arguments": {}},
        ]
        return _run(tmp, patch, _write_repo(tmp, big=12_000), _scope(), task_id="edit",
                    script_steps=steps, max_steps=3)
    return run


@pytest.fixture(scope="module", params=["49152", "40000"])
def edit_run(request, tmp_path_factory):
    # 40000 puts the narrowed floor at the ordinary ceiling's edge on a tokenizer-less endpoint.
    return _cached(f"edit-{request.param}", tmp_path_factory, _edit_after_read(request.param))


def test_navigable_scoped_file_is_editable_after_reading_it(edit_run):
    _o, events, requests, _c, _w = edit_run

    assert len(requests) >= 2
    assert not _kinds(events, "working_set_blocked")
    edited = [e for e in events if "app/mod03.py" in json.dumps(e) and "100" in json.dumps(e)
              and e.get("kind") not in {"working_set_response"}]
    assert edited


# ---- closure NOT_SELECTED carriers (amendment) ----

def _with_not_selected(patch, paths):
    import kernel_request_candidate as live

    real = live.candidate_source_plan

    def plan(capture, runtime):
        value = real(capture, runtime)
        value = dict(value)
        value["omissions"] = [*value.get("omissions", ()), *[
            {"path": path, "status": "NOT_SELECTED", "reason": "no ticket-relevant source selected"}
            for path in paths]]
        return value

    patch.setattr(live, "candidate_source_plan", plan)


def _not_selected_run(tmp, patch):
    _profile(patch)
    mods = [f"app/mod{i:02d}.py" for i in range(5)]
    _with_not_selected(patch, mods)
    work = _write_repo(tmp, extra=5, big=20_000, name="carriers")
    return _run(tmp, patch, work, _scope(5), task_id="carriers")


@pytest.fixture(scope="module")
def carriers_run(tmp_path_factory):
    return _cached("carriers", tmp_path_factory, _not_selected_run)


def test_not_selected_carriers_are_never_required_and_are_listed_navigable(carriers_run):
    _o, events, requests, _c, _w = carriers_run

    assert requests and not _kinds(events, "working_set_blocked")
    selected = _kinds(events, "scoped_required_selected")[0]
    assert selected["admitted"] == ["app/answer.py"]
    assert sorted(selected["navigable"]) == [f"app/mod{i:02d}.py" for i in range(5)]
    assert all(selected["reasons"][path] == "not_selected" for path in selected["navigable"])
    assert "app/mod02.py (" in _text(requests[-1])


def test_not_selected_carriers_over_the_cap_block_when_the_switch_is_off(tmp_path_factory):
    def build(tmp, patch):
        _profile(patch, "off")
        _with_not_selected(patch, [f"app/mod{i:02d}.py" for i in range(5)])
        work = _write_repo(tmp, extra=5, big=20_000, name="carriers-off")
        return _run(tmp, patch, work, _scope(5), task_id="carriers-off")

    _o, events, requests, _c, _w = _cached("carriers-off", tmp_path_factory, build)

    assert not requests
    assert _kinds(events, "working_set_blocked")


def test_not_selected_paths_ignore_rows_that_carry_selected_units():
    from kernel_scoped_required import not_selected_paths

    plan = {"units": [{"path": "a.py"}], "omissions": [
        {"path": "a.py", "status": "NOT_SELECTED"}, {"path": "b.py", "status": "not_selected"},
        {"path": "c.py", "status": "PARTIAL"}]}

    assert not_selected_paths(plan) == frozenset({"b.py"})
    assert not_selected_paths(None) == frozenset()


# ---- vendored trees are never scanned (amendment) ----

def test_declared_files_are_the_only_reads_next_to_a_huge_vendored_tree(tmp_path, monkeypatch):
    import kernel_stateframe_action_ledger as ledger
    from kernel_working_set_windows import whole_task_windows

    monkeypatch.setenv("STATEFRAME_SCOPED_REQUIRED", "on")
    (tmp_path / "ok.py").write_text("x = 1\n", encoding="utf-8")
    for tree in ("node_modules/pkg", ".venv/lib", "dist", "build", ".git/objects"):
        (tmp_path / tree).mkdir(parents=True)
        for number in range(300):
            (tmp_path / tree / f"f{number}.js").write_text("var a;\n", encoding="utf-8")
    reads = []
    real = ledger._read_open_site_file_bytes
    monkeypatch.setattr(ledger, "_read_open_site_file_bytes",
                        lambda root, path, **kw: reads.append(path) or real(root, path, **kw))
    runtime = SimpleNamespace(owner=SimpleNamespace(root=str(tmp_path), task_row={"files": ["ok.py"]}))

    assert [slot.identity.path for slot in whole_task_windows(runtime, [], set(), ())] == ["ok.py"]
    assert reads == ["ok.py"]


def test_ranking_skips_minified_bundles_cheaply():
    from kernel_scoped_required import MAX_PARSE_CHARS, RankInputs, ranked_order

    bundle = "a=1;" * (MAX_PARSE_CHARS // 4 + 10)
    order = ranked_order(RankInputs(("dist/app.min.py", "pkg/core.py"),
                                    {"dist/app.min.py": bundle, "pkg/core.py": ""},
                                    {"tests/test_x.py": "import dist.app.min\n"}, ""))

    # The oversized bundle is never parsed, so its imports promote nothing.
    assert order == [("dist/app.min.py", "a"), ("pkg/core.py", "d")]


# ---- ordering with the frame-ceiling floor exception (pure) ----

def _unfit_world():
    slots = [_slot("tests/test_core.py", "from pkg.core import run\n", 1),
             _slot("pkg/core.py", "x = 1\n" * 1000, 2), _slot("pkg/small.py", "x = 1\n", 3)]
    runtime = SimpleNamespace(_scoped_required_checks=frozenset({"tests/test_core.py"}),
                              _scoped_required_skipped={})
    return _snapshot(slots, byte_cap=100_000), runtime, SimpleNamespace(journal=_Journal(), request_id="r1")


def test_selection_blocks_when_the_top_ranked_file_does_not_fit_even_if_others_do():
    from kernel_scoped_required import select

    snap, _runtime, _capture = _unfit_world()

    def trial(candidate):
        return candidate if sum(len(slot.payload) for slot in candidate.sources) <= 500 else None

    selection, best, result = select(snap, frozenset({"tests/test_core.py"}), "", trial=trial)

    assert best is None and result is None
    assert selection.admitted == ()


def test_narrow_fits_the_ordinary_room_before_using_the_floor_exception():
    snap, trial, fresh = _world(limit=10**9)
    runtime, capture = fresh()
    from kernel_scoped_required import narrow

    def ordinary(candidate):
        total = sum(len(slot.payload) for slot in candidate.sources)
        return ("blocked" if total > 1_300 else "ok", [], ())

    narrowed, (result, _d, _s) = narrow(
        runtime, capture, snap, snap, trial, is_blocked=lambda value: value == "blocked",
        task_text="", ordinary_trial=ordinary)

    assert result == "ok"
    assert len({slot.identity.path for slot in narrowed.sources}) == 3
    assert sum(len(slot.payload) for slot in narrowed.sources) <= 1_300


def test_narrow_falls_back_to_the_exception_only_when_the_top_file_misses_the_ordinary_room():
    snap, trial, fresh = _world(limit=10**9)
    runtime, capture = fresh()
    from kernel_scoped_required import narrow

    narrowed, _ = narrow(
        runtime, capture, snap, snap, trial, is_blocked=lambda value: value == "blocked",
        task_text="", ordinary_trial=lambda candidate: ("blocked", [], ()))

    assert len({slot.identity.path for slot in narrowed.sources}) > 3
    assert not [e for e in capture.journal.events if e["kind"] == "scoped_required_unfit"]


def test_narrow_journals_unfit_only_after_both_rooms_refuse_the_top_ranked_file():
    snap, _trial, fresh = _world(limit=10**9)
    runtime, capture = fresh()
    from kernel_scoped_required import narrow

    refuse = lambda candidate: ("blocked", [], ())

    assert narrow(runtime, capture, snap, snap, refuse, is_blocked=lambda value: value == "blocked",
                  task_text="", ordinary_trial=refuse) is None
    assert [e["kind"] for e in capture.journal.events] == ["scoped_required_unfit"]


def test_narrow_keeps_files_an_earlier_pass_already_made_navigable():
    snap, trial, fresh = _world(limit=1_300)
    runtime, capture = fresh()
    runtime._scoped_required_memo = {"navigable": ("pkg/gone.py",), "sizes": {"pkg/gone.py": 777}}

    narrowed, _ = _narrow(snap, trial, runtime, capture)

    event, = capture.journal.events
    assert "pkg/gone.py" in event["navigable"] and event["reasons"]["pkg/gone.py"] == "not_selected"
    assert "pkg/gone.py (777 bytes)" in narrowed.source_index
    assert "pkg/gone.py" in runtime._scoped_required_memo["navigable"]
    assert runtime._scoped_required_memo["sizes"]["pkg/gone.py"] == 777


# ---- files changed in this run ----

def _narrow_after_changes(changed, *, limit, large=0, memo=None):
    """Ten equal files of which ``limit`` bytes fit; ``large`` makes the file ``pkg/m08.py`` that size."""
    from kernel_scoped_required import apply_memo, narrow

    slots = [_slot("tests/test_core.py", "from pkg.m00 import run\n", 1)]
    slots += [_slot(f"pkg/m{index:02d}.py", "x = 1\n" * (large // 6 if large and index == 8 else 100), index + 2)
              for index in range(10)]
    snapshot = _snapshot(slots, byte_cap=1_000_000)
    runtime = SimpleNamespace(_scoped_required_checks=frozenset({"tests/test_core.py"}),
                              _scoped_required_skipped={}, _scoped_required_changed=changed,
                              _scoped_required_memo=memo)
    capture = SimpleNamespace(journal=_Journal(), request_id="r1")

    def trial(candidate):
        return "blocked" if sum(len(slot.payload) for slot in candidate.sources) > limit else "ok", [], ()

    offered = apply_memo(runtime, snapshot, capture)
    narrowed, _outcome = narrow(runtime, capture, offered, offered, trial, task_text="",
                                is_blocked=lambda value: value == "blocked")
    shown = [slot.identity.path for slot in narrowed.sources if slot.identity.path.startswith("pkg/")]
    return shown, narrowed.source_index, runtime._scoped_required_memo


def test_a_changed_file_is_shown_before_all_others(monkeypatch):
    monkeypatch.setenv("STATEFRAME_SCOPED_REQUIRED", "on")
    before, index, memo = _narrow_after_changes((), limit=1_300)
    assert before == ["pkg/m00.py", "pkg/m01.py"] and "- pkg/m07.py (600 bytes)" in index

    after, index, _memo = _narrow_after_changes(("pkg/m07.py",), limit=1_300, memo=memo)

    assert after == ["pkg/m00.py", "pkg/m07.py"]
    assert "m07" not in index and "changed in this run" not in index


def test_changed_files_that_do_not_all_fit_leave_the_latest_and_name_the_rest(monkeypatch):
    monkeypatch.setenv("STATEFRAME_SCOPED_REQUIRED", "on")
    _shown, _index, memo = _narrow_after_changes((), limit=1_300)

    shown, index, _memo = _narrow_after_changes(
        ("pkg/m09.py", "pkg/m05.py", "pkg/m07.py"), limit=1_300, memo=memo)

    assert shown == ["pkg/m05.py", "pkg/m09.py"]
    assert "- pkg/m07.py (600 bytes, changed in this run)" in index and "- pkg/m00.py (600 bytes)" in index


def test_a_changed_file_too_large_to_show_does_not_cost_the_others_their_place(monkeypatch):
    monkeypatch.setenv("STATEFRAME_SCOPED_REQUIRED", "on")
    _shown, _index, memo = _narrow_after_changes((), limit=1_300, large=60_000)

    shown, index, _memo = _narrow_after_changes(
        ("pkg/m08.py", "pkg/m07.py"), limit=1_300, large=60_000, memo=memo)

    assert shown == ["pkg/m00.py", "pkg/m07.py"]
    assert "- pkg/m08.py (60000 bytes, changed in this run)" in index


def test_changed_files_come_from_edits_and_from_commands_the_latest_first():
    from kernel_scoped_required import changed_files

    receipts = [{"kind": "read", "turn": 9}, {"kind": "shell_effect", "turn": 4, "changed_files": [{"path": "b.py"}]},
                {"kind": "shell_effect", "turn": 7, "changed_files": [{"path": "a.py"}, {"path": "c.py"}]}]
    runtime = SimpleNamespace(owner=SimpleNamespace(_receipts=receipts))
    edits = [{"file": "a.py", "turn": 2}, {"file": "d.py", "turn": 5}, {"file": "e.py"}, "odd"]

    assert changed_files(runtime, edits, frozenset({"b.py", "c.py"})) == ("a.py", "c.py", "d.py", "b.py", "e.py")
    assert changed_files(SimpleNamespace(owner=None)) == ()


def test_a_command_over_the_whole_tree_only_counts_for_files_the_model_works_with():
    from kernel_scoped_required import changed_files

    tree = [{"path": f"pkg/m{index:03d}.py"} for index in range(200)]
    runtime = SimpleNamespace(owner=SimpleNamespace(_receipts=[
        {"kind": "shell_effect", "turn": 3, "changed_files": tree}]))

    assert changed_files(runtime, [{"file": "pkg/m150.py", "turn": 1}], frozenset({"pkg/m007.py"})) == (
        "pkg/m007.py", "pkg/m150.py")
