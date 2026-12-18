"""kernel_measurement.exact_deepcopy is a drop-in for copy.deepcopy on host-owned trees.

Every check compares against the stdlib ``copy.deepcopy`` (the 0.12.36 behaviour of each
call site): same types and values, same aliasing inside the copy, same sharing with the
source, same tuple identity rule, same exceptions, and identical pickle bytes for
``(source, copy)``. The call-site tests run each changed engine function twice, once as
shipped and once with its module's ``exact_deepcopy`` name bound back to ``copy.deepcopy``
(which is exactly the base function), and compare pickle bytes of the results.
"""
from __future__ import annotations

import collections
import copy
import dataclasses
import enum
import pickle
import random
import threading

import pytest

import kernel_measurement
from kernel_measurement import exact_deepcopy


# --------------------------------------------------------------------------- helpers

def _walk_pairs(src, a, b, pairs, seen):
    """Walk two copies of ``src`` in lockstep, recording node identities."""
    key = (id(a), id(b))
    if key in seen:
        return
    seen.add(key)
    pairs.append((src, a, b))
    assert type(a) is type(b), (type(a), type(b))
    if isinstance(a, dict):
        assert list(a) == list(b)
        src_values = list(src.values()) if isinstance(src, dict) and len(src) == len(a) else [None] * len(a)
        for (ka, va), (kb, vb), sv in zip(a.items(), b.items(), src_values):
            _walk_pairs(None, ka, kb, pairs, seen)
            _walk_pairs(sv, va, vb, pairs, seen)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        src_items = list(src) if isinstance(src, (list, tuple)) and len(src) == len(a) else [None] * len(a)
        for sv, va, vb in zip(src_items, a, b):
            _walk_pairs(sv, va, vb, pairs, seen)
    elif isinstance(a, (set, frozenset)):
        assert a == b
    elif hasattr(a, "__dict__") and not isinstance(a, type):
        _walk_pairs(getattr(src, "__dict__", None), vars(a), vars(b), pairs, seen)
    else:
        assert a == b or (a != a and b != b), (a, b)


def assert_same_graph(source, expected, actual):
    """``actual`` must be indistinguishable from ``expected`` (both copies of ``source``)."""
    pairs: list = []
    _walk_pairs(source, expected, actual, pairs, set())
    forward: dict[int, int] = {}
    backward: dict[int, int] = {}
    for src, a, b in pairs:
        # aliasing inside the copy: a bijection between node identities
        assert forward.setdefault(id(a), id(b)) == id(b)
        assert backward.setdefault(id(b), id(a)) == id(a)
        # sharing with the source: a node is the source object in both or in neither
        if src is not None:
            assert (a is src) == (b is src), (type(src), a)
    try:
        expected_bytes = pickle.dumps((source, expected), protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:  # noqa: BLE001 - unpicklable fixtures are covered by the walk only
        return
    assert pickle.dumps((source, actual), protocol=pickle.HIGHEST_PROTOCOL) == expected_bytes


def check(value):
    expected = copy.deepcopy(value)
    actual = exact_deepcopy(value)
    assert_same_graph(value, expected, actual)
    return actual


class Color(enum.IntEnum):
    RED = 1


class Text(str):
    pass


class Bag(dict):
    pass


class Items(list):
    pass


@dataclasses.dataclass
class Point:
    x: object
    y: object


class Logged:
    """Records the order in which copy.deepcopy reaches it."""

    def __init__(self, name, log):
        self.name, self.log = name, log

    def __deepcopy__(self, memo):
        self.log.append(self.name)
        return Logged(self.name, self.log)

    def __eq__(self, other):
        return isinstance(other, Logged) and other.name == self.name

    __hash__ = object.__hash__


def _random_tree(rng: random.Random, depth: int, pool: list):
    roll = rng.random()
    if pool and roll < 0.12:
        return rng.choice(pool)  # shared sub-object (aliasing)
    if depth <= 0 or roll < 0.35:
        return rng.choice([None, True, False, 0, 7, -3, 2 ** 80, 1.5, float("inf"), "", "x",
                           "receipt", "é", b"raw", Color.RED, Text("t"), 3 + 4j])
    kind = rng.randrange(7)
    if kind == 0:
        node: object = {}
        pool.append(node)
        for index in range(rng.randrange(5)):
            key = rng.choice([f"k{index}", index, ("t", index), None, 1.5, frozenset({index})])
            node[key] = _random_tree(rng, depth - 1, pool)  # type: ignore[index]
        return node
    if kind == 1:
        node = []
        pool.append(node)
        node.extend(_random_tree(rng, depth - 1, pool) for _ in range(rng.randrange(5)))
        return node
    if kind == 2:
        node = tuple(_random_tree(rng, depth - 1, pool) for _ in range(rng.randrange(4)))
        pool.append(node)
        return node
    if kind == 3:
        node = Bag(a=_random_tree(rng, depth - 1, pool))
        pool.append(node)
        return node
    if kind == 4:
        node = Items([_random_tree(rng, depth - 1, pool)])
        pool.append(node)
        return node
    if kind == 5:
        return Point(_random_tree(rng, depth - 1, pool), [1, 2])
    node = collections.OrderedDict(z=_random_tree(rng, depth - 1, pool))
    pool.append(node)
    return node


# --------------------------------------------------------------------------- the copier

def test_plain_json_tree_matches_deepcopy():
    shared = {"binding": {"product_revision": "r1", "paths": ["a.py", "b.py"]}}
    atoms = ("pytest", "-q")
    tree = {"kind": "test", "argv": atoms, "rows": [shared, shared, {"x": [atoms, atoms]}],
            "nested": {"deep": [[[{"v": 1.25}]]]}, 3: None, ("k", 1): "tuple key"}
    out = check(tree)
    assert out["argv"] is atoms  # tuple of atoms is shared, as copy.deepcopy does
    assert out["rows"][0] is out["rows"][1] and out["rows"][0] is not shared


def test_tuple_rules_and_cycles():
    inner = [1]
    tup = (inner, "a")
    check(tup)
    check(("a", ("b", ("c",))))
    loop: list = []
    loop.append(loop)
    out = check(loop)
    assert out[0] is out
    cyc: dict = {}
    cyc["self"] = cyc
    cyc["t"] = (cyc, 1)
    out = check(cyc)
    assert out["t"][0] is out
    holder: list = []
    through = (holder,)
    holder.append(through)
    out = check(through)
    assert out[0][0] is out


def test_subclasses_and_objects_fall_back_to_deepcopy():
    check({"bag": Bag(a=[1]), "items": Items([{"b": 2}]), "enum": Color.RED, "text": Text("t"),
           "point": Point([1], {"y": (2,)}), "od": collections.OrderedDict(a=[1]),
           "dd": collections.defaultdict(list, a=[1]), "fs": frozenset({1, 2}), "set": {1, 2}})


@pytest.mark.parametrize("seed", range(400))
def test_random_trees_match_deepcopy(seed):
    rng = random.Random(seed)
    check(_random_tree(rng, 5, []))


def test_exceptions_are_deepcopys_own():
    class Broken:
        def __deepcopy__(self, memo):
            raise ValueError("cannot detach")

    for value in ({"a": [threading.Lock()]}, [Broken()], ("x", {"y": Broken()})):
        with pytest.raises(Exception) as base:
            copy.deepcopy(value)
        with pytest.raises(Exception) as fast:
            exact_deepcopy(value)
        assert type(fast.value) is type(base.value)
        assert str(fast.value) == str(base.value)


def test_fallback_objects_are_reached_in_deepcopys_order():
    base_log: list = []
    fast_log: list = []

    def tree(log):
        return {Logged("k1", log): Logged("v1", log), "l": [Logged("a", log), (Logged("b", log),)],
                "d": {Logged("k2", log): [Logged("v2", log)]}}

    copy.deepcopy(tree(base_log))
    exact_deepcopy(tree(fast_log))
    assert fast_log == base_log


def test_plain_trees_never_reach_copy_deepcopy(monkeypatch):
    def forbidden(value, memo=None):
        raise AssertionError("fell back for a plain tree")

    monkeypatch.setattr(copy, "deepcopy", forbidden)
    exact_deepcopy({"a": [1, (2, "x"), {"b": None, 3: 4.5}], ("k",): b"v"})


def test_shipped_binding_is_the_fast_path():
    import sys

    assert kernel_measurement._exact_dispatch_is_stock() is True
    expected = {(3, 12): "_exact_deepcopy_classic", (3, 13): "_exact_deepcopy_classic",
                (3, 14): "_exact_deepcopy_atomic_first"}[sys.version_info[:2]]
    assert exact_deepcopy is getattr(kernel_measurement, expected)


def test_no_module_state_for_checkpoints():
    """The checkpoint pickles non-static engine module globals; the copier adds none."""
    import kernel_checkpoint

    state = kernel_checkpoint._module_state("kernel_measurement", kernel_measurement)
    assert not {"exact_deepcopy", "_exact_copy", "_exact_view_types", "_exact_fast_pass",
                "_exact_dispatch_is_stock", "_exact_stdlib_variant", "_exact_select",
                "_exact_deepcopy_classic", "_exact_deepcopy_atomic_first",
                "_ExactCopyRefused", "_exact_max_depth"} & set(state)
    for name in ("kernel_catalog", "kernel_green_coherence", "kernel_recall"):
        module = __import__(name)
        assert "exact_deepcopy" not in kernel_checkpoint._module_state(name, module)


def test_replaced_stdlib_dispatch_disables_the_fast_path(monkeypatch):
    patched = dict(copy._deepcopy_dispatch)
    patched[dict] = lambda x, memo, deepcopy=copy.deepcopy: copy._deepcopy_dict(x, memo, deepcopy)
    monkeypatch.setattr(copy, "_deepcopy_dispatch", patched)
    assert kernel_measurement._exact_dispatch_is_stock() is False


# --------------------------------------------------------------------------- receipt views

def _history_views():
    from kernel_history_receipts import ReceiptHistory, new_receipt

    history = ReceiptHistory()
    shared = {"product_revision": "r1", "files": ["a.py"]}
    for index in range(4):
        history.append({"receipt_id": f"r{index}", "kind": "test", "status": "PASS",
                        "binding": shared, "after_binding": shared,
                        "argv": ("pytest", f"tests/test_{index}.py"),
                        "observed": [{"exit_code": 0, "lines": ["ok"] * index}]})
    standalone = new_receipt({"receipt_id": "solo", "nested": {"x": [1, 2]}, "same": None})
    return history, standalone


def test_receipt_views_copy_like_their_deepcopy_method(monkeypatch):
    from kernel_history_receipts import ReceiptDict

    history, standalone = _history_views()
    rows = list(history)
    assert all(type(row) is ReceiptDict for row in rows)
    for row in rows:
        check(row)
        check(dict(row))  # the call-site shape: a plain dict whose values are views
    check([dict(row) for row in rows])
    check(standalone)
    check({"a": standalone, "b": standalone, "c": standalone["nested"]})

    def forbidden(value, memo=None):
        raise AssertionError("stock receipt views must not fall back")

    monkeypatch.setattr(copy, "deepcopy", forbidden)
    exact_deepcopy([dict(row) for row in rows])


def test_view_subclass_or_instance_override_falls_back():
    from kernel_history_receipts import ReceiptDict, new_receipt

    class Custom(ReceiptDict):
        def __deepcopy__(self, memo):
            return {"custom": True}

    view = new_receipt({"a": {"b": 1}})
    custom = Custom.__new__(Custom)
    custom._state, custom._node = view._state, view._node
    custom._sync()
    assert exact_deepcopy(custom) == {"custom": True} == copy.deepcopy(custom)
    view.__dict__["__deepcopy__"] = lambda memo: {"instance": True}
    check({"v": view})


# --------------------------------------------------------------------------- call sites

def _outcome(call):
    try:
        return "ok", call()
    except Exception as error:  # noqa: BLE001 - errors must match too
        return "error", (type(error).__name__, str(error))


def _both(monkeypatch, module, call):
    """Run ``call`` as shipped and as the base function; results (or errors) must pickle equal."""
    shipped = _outcome(call)
    with monkeypatch.context() as patch:
        patch.setattr(module, "exact_deepcopy", copy.deepcopy)
        base = _outcome(call)
    assert shipped[0] == base[0], (shipped, base)
    assert pickle.dumps(shipped, protocol=5) == pickle.dumps(base, protocol=5)
    return shipped[1]


def _receipt_rows():
    history, _ = _history_views()
    rows = list(history)
    shared = {"argv": ["pytest", "-q"]}
    plain = [{"receipt_id": "p1", "kind": "test", "execution_id": "e1", "projection": "legacy", "check": shared,
              "observed": [shared, shared], "status": "PASS"},
             {"receipt_id": "p2", "kind": "test", "execution_id": "e1", "projection": "rich", "check": shared,
              "canonical_after_binding": {"product_revision": "r2"}, "status": "PASS"},
             {"receipt_id": "p3", "kind": "check", "execution_id": "e2", "status": "FAIL", "argv": ("a", "b")},
             {"receipt_id": "p4", "status": "FAIL"}]
    return rows, plain


def test_catalog_sites_match_base(monkeypatch):
    import kernel_catalog

    rows, plain = _receipt_rows()
    for source in (rows, plain, [*plain, *rows]):
        _both(monkeypatch, kernel_catalog, lambda: kernel_catalog.coalesce_execution_receipts(source))
        for row in source:
            _both(monkeypatch, kernel_catalog, lambda: kernel_catalog._receipt_mapping(row))
            _both(monkeypatch, kernel_catalog, lambda: kernel_catalog.normalize_receipt(row))


def test_mapping_helpers_match_base(monkeypatch):
    import kernel_counterexample_visibility as visibility
    import kernel_green_coherence as coherence
    import kernel_host_facts as facts

    rows, plain = _receipt_rows()
    for module in (coherence, visibility, facts):
        for value in (*rows, *plain, Point({"a": [1]}, (2,)), {"x": rows[0]}):
            _both(monkeypatch, module, lambda: module._mapping(value))
        _both(monkeypatch, module, lambda: module._rows(rows))
        _both(monkeypatch, module, lambda: module._rows({"one": plain[0], "two": rows[1]}))
    _both(monkeypatch, visibility, lambda: visibility._value(Point([1], {"y": 2}), "x", "y"))
    # One lock for both runs: the str() fallback embeds its address, and a fresh lock per run
    # only matched when the allocator happened to reuse the address.
    lock = threading.Lock()
    _both(monkeypatch, facts, lambda: facts._copy({"a": rows[0], "lock": lock}))
    frame = {"test_receipts": [dict(row) for row in rows], "verification": {"revision": "r1"}}
    _both(monkeypatch, coherence, lambda: coherence.collapse_test_rows(frame, current_revision="r1"))


def test_project_frame_runtime_rows_copy_matches_base():
    """project_frame detaches the runtime rows once more (frozen base lines below)."""
    import kernel_green_coherence as coherence

    rows, plain = _receipt_rows()
    frame = {"test_receipts": [plain[0]], "verification": {"revision": "r1"}}
    for test_receipts in (rows, plain, [*rows, *plain]):
        runtime_rows = [row for row in coherence._rows(test_receipts) if isinstance(row, dict)]
        base_source = copy.deepcopy(dict(frame))
        base_source["test_receipts"] = [*coherence._rows(base_source.get("test_receipts")),
                                        *copy.deepcopy(runtime_rows)]
        runtime_rows = [row for row in coherence._rows(test_receipts) if isinstance(row, dict)]
        new_source = exact_deepcopy(dict(frame))
        new_source["test_receipts"] = [*coherence._rows(new_source.get("test_receipts")),
                                       *exact_deepcopy(runtime_rows)]
        assert_same_graph(frame, base_source, new_source)


def test_recall_select_matches_base(monkeypatch):
    import kernel_recall

    def run():
        store = kernel_recall.RecallStore()
        payload = {"status": "OPEN", "assertion_atoms": [{"a": 1}], "shared": [1, 2]}
        payload["alias"] = payload["shared"]
        ids = [store.append("hypothesis" if index % 2 else "finding", payload,
                            links={"files": [f"src/m{index}.py"]}, gist=f"gist {index}",
                            step=index, pinned=index == 3)
               for index in range(6)]
        store.resolve(ids[1])
        store.request(ids[4])
        view = store.select({"files": ["src/m2.py"]}, budget_tokens=200, max_items=3)
        return store.snapshot(), view, store.items()

    _both(monkeypatch, kernel_recall, run)


def test_journal_observer_copy_matches_base(monkeypatch):
    import kernel_continuation_journal as journal_module
    from types import SimpleNamespace

    record = {"kind": "check_receipt", "sequence": 3, "payload": {"rows": [{"a": 1}]},
              "argv": ("pytest", "-q")}
    record["payload"]["alias"] = record["payload"]["rows"]

    def run():
        seen = []
        journal_module.ContinuationJournal._notify_isolated(
            SimpleNamespace(), "observer", seen.append, record)
        return seen

    _both(monkeypatch, journal_module, run)


def test_conclusion_receipt_view_matches_base(monkeypatch):
    import kernel_conclusion_cache
    from types import SimpleNamespace

    rows, plain = _receipt_rows()

    def run():
        runtime = SimpleNamespace(binding=lambda: {"product_revision": "r1"},
                                  test_receipts=[*rows, *plain], owner=None, journal=None)
        view = kernel_conclusion_cache.runtime_receipt_view(runtime)
        return [dict(row) for row in view["receipts"]]

    _both(monkeypatch, kernel_conclusion_cache, run)


def test_blob_cache_hit_matches_base(monkeypatch):
    import kernel_measurement

    resolved = {"rows": [{"a": 1}, {"a": 1}], "argv": ("x", "y"), "text": "payload"}
    resolved["alias"] = resolved["rows"][0]
    blob_hash = "ab" * 32
    reference = {"$blob": blob_hash, "bytes": 10}

    def run():
        cache = {blob_hash: (10, resolved)}
        return kernel_measurement._resolve_journal_blob_value(
            {"a": reference, "b": [reference]}, "/nonexistent/events.jsonl", cache, set())

    out = _both(monkeypatch, kernel_measurement, run)
    assert out["a"] is not out["b"][0] and out["a"]["alias"] is out["a"]["rows"][0]


def test_coverage_checks_and_memfix_cache_match_base(monkeypatch, tmp_path):
    import kernel_memfix_history
    import kernel_stateframe_runtime as runtime_module
    from types import SimpleNamespace

    rows, plain = _receipt_rows()
    fake = SimpleNamespace(test_receipts=rows, probe_receipts=plain,
                           host_check_receipts=[Point({"a": 1}, [2])], host_repair_check_receipts=())
    fake.host_check_receipts[0].to_dict = lambda: {"converted": [1, 2]}
    _both(monkeypatch, runtime_module,
          lambda: runtime_module.StateFrameRuntime._coverage_public_checks(fake))

    def memfix():
        spool = tmp_path / f"spool{len(list(tmp_path.iterdir()))}"
        spool.mkdir()
        events = kernel_memfix_history.SpoolEventMap(directory=spool)
        value = {"evidence": [{"x": 1}], "shared": None}
        value["shared"] = value["evidence"]
        events.append("e1", value)
        return events["e1"], events["e1"]

    _both(monkeypatch, kernel_memfix_history, memfix)


def test_artifact_policy_cache_hit_matches_base(monkeypatch):
    import kernel_test_artifact_policy as policy

    files = {"tests/test_a.py": {"sha256": "0" * 64, "lines": [1, 2]}, "src/a.py": ("x", "y")}
    files["alias.py"] = files["tests/test_a.py"]
    key = ("group", "rev", ())
    with policy._FILTERED_BINDING_CACHE_LOCK:
        policy._FILTERED_BINDING_CACHE[key] = (files, "rev", 10)
        policy._FILTERED_BINDING_CACHE_BYTES += 10
    try:
        _both(monkeypatch, policy, lambda: policy._filtered_group_cache_get(key))
    finally:
        with policy._FILTERED_BINDING_CACHE_LOCK:
            policy._drop_filtered_group_cache_entry(key)


def test_working_set_snapshot_id_matches_base(monkeypatch):
    import kernel_working_sets

    rows, plain = _receipt_rows()
    context = {"test_receipts": [*rows, *plain], "check_runs": plain,
               "requirements_ledger": {"current_revision": "r1", "checks": [{"id": "c"}]}}
    _both(monkeypatch, kernel_working_sets, lambda: kernel_working_sets.snapshot_id(context))
