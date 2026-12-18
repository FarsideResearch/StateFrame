"""exact_deepcopy contract: copy.deepcopy's outcome on every input, error paths included.

The fast pass copies only exact NoneType/bool/int/float/str/bytes (shared), exact dict, list
and tuple, and stock history receipt views; everything else, every deep tree and every deep
call stack goes to the stdlib algorithm from the top. These tests pin each part of that
contract against the stdlib: id reuse while copying (keep-alive), the memo a hook sees,
RecursionError at every nesting depth and stack depth, the journal's poisoning outcome on a
deep tool argument, and the exact-type dispatch (each ``*_as_*``/``*_atomic`` shape is a copier
mistake that the stdlib would not make).
"""
from __future__ import annotations

import collections
import copy
import gc
import pickle
import sys
from types import SimpleNamespace

import pytest

import kernel_measurement
from kernel_measurement import exact_deepcopy
from test_exact_deepcopy import _history_views, assert_same_graph


def _outcome(copier, value):
    try:
        return "ok", copier(value)
    except Exception as error:  # noqa: BLE001 - errors are part of the contract
        return "error", (type(error).__name__, str(error))


def _at_stack_offset(offset, call):
    """Run ``call`` ``offset`` frames deeper than the caller."""
    if offset:
        return _at_stack_offset(offset - 1, call)
    return call()


# --------------------------------------------------------------------------- F1: keep-alive

class _FreesTheFirstItem:
    """A hook that frees an already-copied original and allocates look-alike dicts."""

    def __init__(self, source, collect):
        self.source, self.collect = source, collect

    def __deepcopy__(self, memo):
        self.source[0] = None
        if self.collect:
            gc.collect()
        self.source.extend({"fresh": index} for index in range(20))
        return "hook-copy"


def _hook_frees_original(copier, n, collect):
    source: list = [{"victim": n}]
    source.append(_FreesTheFirstItem(source, collect))
    return copier(source)


@pytest.mark.parametrize("collect", [False, True])
def test_a_hook_freeing_an_original_cannot_hand_its_copy_to_a_new_object(collect):
    for n in range(300):
        expected = _hook_frees_original(copy.deepcopy, n, collect)
        actual = _hook_frees_original(exact_deepcopy, n, collect)
        assert actual == expected, (n, actual[:4])


def _gc_frees_original(copier, seed):
    """A gc callback (no hook in the tree) frees a copied original mid-copy."""
    source: list = [{"victim": seed}]
    source.extend([{"pad": seed, "i": index}] for index in range(400))
    armed = [True]

    def callback(phase, info):
        if phase == "start" and armed[0]:
            armed[0] = False
            source[0] = None
            source.extend({"fresh": index} for index in range(40))

    gc.collect()
    threshold = gc.get_threshold()
    gc.callbacks.append(callback)
    gc.set_threshold(64, threshold[1], threshold[2])
    try:
        return copier(source), armed[0]
    finally:
        gc.callbacks.remove(callback)
        gc.set_threshold(*threshold)


@pytest.mark.parametrize("seed", range(20))
def test_a_plain_tree_freed_mid_copy_matches_deepcopy(seed):
    expected, missed = _gc_frees_original(copy.deepcopy, seed)
    actual, missed_too = _gc_frees_original(exact_deepcopy, seed)
    if missed or missed_too:
        pytest.skip("the collector did not run during the copy")
    assert [row for row in actual if isinstance(row, dict) and "victim" in row] == \
        [row for row in expected if isinstance(row, dict) and "victim" in row]
    assert actual == expected


class _SeesMemo:
    def __init__(self, log):
        self.log = log

    def __deepcopy__(self, memo):
        keep = memo.get(id(memo))
        self.log.append((len(memo), keep is not None, len(keep or ()),
                         sorted(type(value).__name__ for key, value in memo.items()
                                if key != id(memo))))
        return "seen"


@pytest.mark.parametrize("make", [
    lambda log: [{"a": [1]}, (2, [3]), _SeesMemo(log)],
    lambda log: {"x": _SeesMemo(log), "y": [_SeesMemo(log), {"z": ("t", [4])}]},
    lambda log: ([{"a": 1}], _SeesMemo(log)),
    lambda log: _SeesMemo(log),
])
def test_hooks_see_deepcopys_memo(make):
    base_log: list = []
    fast_log: list = []
    copy.deepcopy(make(base_log))
    exact_deepcopy(make(fast_log))
    assert fast_log == base_log


# --------------------------------------------------------------------------- F2: depth

def _nested_list(depth):
    value: object = ["leaf"]
    for _ in range(depth - 1):
        value = [value]
    return value


def _nested_dict(depth):
    value: object = {"leaf": 1}
    for _ in range(depth - 1):
        value = {"x": value}
    return value


def _nested_mixed(depth):
    value: object = ["leaf"]
    for level in range(depth - 1):
        value = ({"k": value}, [value, "s"], (value, [1]))[level % 3]
    return value


@pytest.mark.parametrize("build", [_nested_list, _nested_dict, _nested_mixed])
@pytest.mark.parametrize("offset", range(4))
def test_every_nesting_depth_ends_like_deepcopy(build, offset):
    mismatches = []
    for depth in range(400, 1101):
        value = build(depth)
        base = _at_stack_offset(offset, lambda: _outcome(copy.deepcopy, value))
        fast = _at_stack_offset(offset, lambda: _outcome(exact_deepcopy, value))
        if base[0] != fast[0] or (base[0] == "error" and base[1] != fast[1]):
            mismatches.append((depth, base[0], fast[0]))
    assert not mismatches, mismatches[:5]


def _stack_depth():
    frame, depth = sys._getframe(), 0
    while frame is not None:
        frame, depth = frame.f_back, depth + 1
    return depth


def _guarded(offset, copier, value):
    """_outcome at a stack offset; a RecursionError before the copier starts is an outcome too."""
    try:
        return _at_stack_offset(offset, lambda: _outcome(copier, value))
    except RecursionError as error:
        return "outer_error", str(error)


@pytest.mark.parametrize("build", [_nested_list, _nested_dict, _nested_mixed])
def test_a_deep_call_stack_ends_like_deepcopy(build):
    """Copies made with little stack left: the fast pass must never outlast the stdlib."""
    limit = sys.getrecursionlimit()
    mismatches = []
    for depth in (1, 2, 5, 13, 30, 63, 64, 65, 120):
        value = build(depth)
        for left in range(1, 360, 1):
            offset = limit - _stack_depth() - left
            if offset < 0:
                continue
            base = _guarded(offset, copy.deepcopy, value)
            fast = _guarded(offset, exact_deepcopy, value)
            if base[0] != fast[0] or (base[0] != "ok" and base[1] != fast[1]):
                mismatches.append((depth, left, base[0], fast[0]))
    assert not mismatches, mismatches[:5]


def _journal_outcome(tmp_path, name, depth, monkeypatch, base):
    import kernel_continuation_journal as journal_module

    with monkeypatch.context() as patch:
        if base:
            patch.setattr(journal_module, "exact_deepcopy", copy.deepcopy)
        (tmp_path / name).mkdir()
        journal = journal_module.ContinuationJournal(tmp_path / name, "deep-task", {})
        try:
            first = _outcome(lambda _: journal.emit(
                "read_attempt", arguments={"path": "a.py", "x": _nested_list(depth)}), None)
            second = _outcome(lambda _: journal.emit("note", text="after"), None)
        finally:
            try:
                journal.close()
            except Exception:  # noqa: BLE001 - a poisoned writer may refuse to close
                pass
        kinds = [line.split('"kind":', 1)[1].split(",", 1)[0]
                 for line in open(journal.path, encoding="utf-8") if '"kind":' in line]
    strip = (lambda outcome: outcome[0] if outcome[0] == "ok" else outcome)
    return strip(first), strip(second), kinds, bool(getattr(journal, "_poisoned", False))


@pytest.mark.parametrize("lo, hi", [(400, 575), (575, 750), (750, 925), (925, 1101)])
def test_deep_tool_arguments_poison_the_journal_like_base(tmp_path, monkeypatch, lo, hi):
    mismatches = []
    for depth in range(lo, hi):
        base = _journal_outcome(tmp_path, f"b{depth}", depth, monkeypatch, base=True)
        fast = _journal_outcome(tmp_path, f"f{depth}", depth, monkeypatch, base=False)
        if base != fast:
            mismatches.append((depth, base, fast))
    assert not mismatches, mismatches[:3]


# --------------------------------------------------------------------------- F3: project_frame

@pytest.mark.parametrize("reuse", [True, False])
@pytest.mark.parametrize("receipts", [
    lambda: {"id": "t1", "status": "PASS", "selector": "tests/test_a.py", "detail": {"log": ["x"]}},
    lambda: [{"id": "t1", "status": "PASS", "selector": "tests/test_a.py", "detail": {"log": ["x"]}}],
    lambda: {"first": {"status": "PASS", "selector": "tests/test_a.py", "detail": {"log": ["x"]}}},
])
def test_project_frame_never_shares_runtime_receipts(monkeypatch, reuse, receipts):
    import kernel_green_coherence as coherence
    import kernel_wire_truth_gate

    monkeypatch.setattr(kernel_wire_truth_gate, "assembly_reuse_enabled", lambda: reuse)
    runtime = SimpleNamespace(test_receipts=receipts())
    before = pickle.dumps(runtime.test_receipts)
    out = coherence.project_frame({"verification": {"revision": "r1"}}, runtime=runtime)

    def mutate(node):
        if isinstance(node, dict):
            for value in list(node.values()):
                mutate(value)
            node["__probe__"] = True
        elif isinstance(node, list):
            for value in node:
                mutate(value)
            node.append("__probe__")

    mutate(out)
    assert pickle.dumps(runtime.test_receipts) == before


# --------------------------------------------------------------------------- F4: exact types

class IntSub(int):
    pass


class StrSub(str):
    pass


class FloatSub(float):
    pass


class BytesSub(bytes):
    pass


class Bag(dict):
    pass


_NOT_ATOMIC = [
    ("bytearray", lambda: bytearray(b"buffer")),
    ("int_subclass", lambda: IntSub(7)),
    ("str_subclass", lambda: StrSub("s")),
    ("float_subclass", lambda: FloatSub(1.5)),
    ("bytes_subclass", lambda: BytesSub(b"b")),
    ("complex", lambda: 3 + 4j),
    ("set", lambda: {1, 2}),
]
_CONTAINERS = [
    ("list", lambda v: [v, 1]),
    ("dict_value", lambda v: {"k": v}),
    ("tuple", lambda v: (v, [1])),
    ("nested", lambda v: {"a": [{"b": (v,)}]}),
]


@pytest.mark.parametrize("name, make", _NOT_ATOMIC, ids=[n for n, _ in _NOT_ATOMIC])
@pytest.mark.parametrize("where, wrap", _CONTAINERS, ids=[n for n, _ in _CONTAINERS])
def test_only_exact_scalars_are_shared(name, make, where, wrap):
    value = make()
    tree = wrap(value)
    expected = copy.deepcopy(tree)
    actual = exact_deepcopy(tree)
    assert_same_graph(tree, expected, actual)

    def find(node):
        if node is value or (type(node) is type(value) and node == value):
            return node
        if isinstance(node, dict):
            node = list(node.values())
        if isinstance(node, (list, tuple)):
            for item in node:
                found = find(item)
                if found is not None:
                    return found
        return None

    assert (find(actual) is value) == (find(expected) is value)
    assert type(find(actual)) is type(value)


_MAPPINGS = [
    ("ordereddict", lambda: collections.OrderedDict(b=[1], a={"c": 2})),
    ("defaultdict", lambda: collections.defaultdict(list, a=[1])),
    ("counter", lambda: collections.Counter(a=2)),
    ("dict_subclass", lambda: Bag(a=[1])),
]


@pytest.mark.parametrize("name, make", _MAPPINGS, ids=[n for n, _ in _MAPPINGS])
@pytest.mark.parametrize("where, wrap", _CONTAINERS, ids=[n for n, _ in _CONTAINERS])
def test_dict_subclasses_keep_their_type_and_factory(name, make, where, wrap):
    tree = wrap(make())
    expected = copy.deepcopy(tree)
    actual = exact_deepcopy(tree)
    assert_same_graph(tree, expected, actual)
    assert repr(actual) == repr(expected)

    def factories(node):
        if isinstance(node, collections.defaultdict):
            yield node.default_factory
        if isinstance(node, dict):
            node = list(node.values())
        if isinstance(node, (list, tuple)):
            for item in node:
                yield from factories(item)

    assert list(factories(actual)) == list(factories(expected))


def _view_trees():
    history, standalone = _history_views()
    row = next(iter(history))
    nested = standalone["nested"]
    return [
        ("same_view_twice", [standalone, standalone]),
        ("node_and_view", [standalone._node, standalone]),
        ("view_and_node", [standalone, standalone._node]),
        ("view_and_child_view", {"a": standalone, "b": nested}),
        ("child_node_and_view", {"a": nested._node, "b": standalone}),
        ("history_row_twice", (row, [row])),
        ("dict_of_views", dict(row)),
    ]


@pytest.mark.parametrize("index", range(7))
def test_receipt_view_aliasing_matches_deepcopy(index):
    name, tree = _view_trees()[index]
    expected = copy.deepcopy(tree)
    actual = exact_deepcopy(tree)
    assert_same_graph(tree, expected, actual)


@pytest.mark.parametrize("make", [
    lambda: (lambda t: [t, t])(([1], "a")),
    lambda: (lambda t: {"a": t, "b": [t]})(({"x": 1},)),
    lambda: (lambda t: (t, t))(([2],)),
])
def test_a_repeated_tuple_stays_one_object(make):
    tree = make()
    expected = copy.deepcopy(tree)
    actual = exact_deepcopy(tree)
    assert_same_graph(tree, expected, actual)


def test_the_fast_pass_refuses_anything_outside_the_list():
    """Contract: any node outside the fast list sends the WHOLE copy to the stdlib."""
    for tree in ({"a": [1, bytearray(b"x")]}, [IntSub(1)], (Bag(),), [[[{"k": StrSub("v")}]]]):
        assert kernel_measurement._exact_fast_pass(tree) is kernel_measurement._ExactCopyRefused
    for tree in ({"a": [1, (2, None)], b"k": 1.5}, [True, "x", b"y"], ()):
        assert kernel_measurement._exact_fast_pass(tree) is not kernel_measurement._ExactCopyRefused


def test_deep_trees_and_deep_stacks_are_refused():
    limit_depth = kernel_measurement._exact_max_depth()
    assert kernel_measurement._exact_fast_pass(_nested_list(limit_depth)) == _nested_list(limit_depth)
    assert kernel_measurement._exact_fast_pass(_nested_list(limit_depth + 1)) \
        is kernel_measurement._ExactCopyRefused
    left = 4 * limit_depth + 60
    offset = sys.getrecursionlimit() - _stack_depth() - left
    assert _at_stack_offset(offset, lambda: kernel_measurement._exact_fast_pass([1])) \
        is kernel_measurement._ExactCopyRefused


def _cycle_through_tuple_in_list():
    inner: list = []
    outer = (inner, "t")
    inner.append(outer)
    return [outer, inner]


def _cycle_through_tuple_in_dict():
    holder: dict = {}
    pair = (holder, 1)
    holder["self"] = pair
    return {"pair": pair, "holder": holder}


def _two_tuple_cycle():
    first: list = []
    second: list = []
    a = (first, second)
    first.append(a)
    second.append((a,))
    return [a, first, second]


@pytest.mark.parametrize("make", [_cycle_through_tuple_in_list, _cycle_through_tuple_in_dict,
                                  _two_tuple_cycle])
def test_cycles_through_tuples_match_deepcopy(make):
    tree = make()
    expected = copy.deepcopy(tree)
    actual = exact_deepcopy(tree)
    assert_same_graph(tree, expected, actual)


def _self_list():
    value: list = [1]
    value.append(value)
    return value


@pytest.mark.parametrize("make", [
    lambda: (lambda shared: [shared, shared])([1, {"a": 2}]),
    lambda: (lambda shared: {"a": shared, "b": [shared]})(["x"]),
    lambda: (lambda shared: ({"k": shared}, [shared, (shared,)]))([[]]),
    _self_list,
])
def test_shared_and_cyclic_lists_match_deepcopy(make):
    tree = make()
    expected = copy.deepcopy(tree)
    actual = exact_deepcopy(tree)
    assert_same_graph(tree, expected, actual)


def _levels(node):
    if isinstance(node, dict):
        return 1 + max((_levels(value) for value in node.values()), default=0)
    if isinstance(node, (list, tuple)):
        return 1 + max((_levels(value) for value in node), default=0)
    return 0


@pytest.mark.parametrize("wrapper", ["list", "dict"])
def test_a_receipt_view_counts_as_a_level(wrapper):
    """The stdlib spends extra frames on a view; the fast pass's depth bound counts it."""
    _, standalone = _history_views()
    limit = kernel_measurement._exact_max_depth()
    node_levels = _levels(standalone._node)

    def wrap(count):
        tree: object = standalone
        for _ in range(count):
            tree = [tree] if wrapper == "list" else {"w": tree}
        return tree

    # the view at depth d puts its node's deepest container at d + 1 + node_levels
    assert kernel_measurement._exact_fast_pass(wrap(limit - 1 - node_levels)) \
        is kernel_measurement._ExactCopyRefused
    assert kernel_measurement._exact_fast_pass(wrap(limit - 2 - node_levels)) \
        is not kernel_measurement._ExactCopyRefused


# --------------------------------------------------------------------------- F6: gc traffic

def _gc_allocations(copier, value):
    """Tracked-object allocations counted by the collector while ``copier`` copies ``value``."""
    keep = []
    threshold = gc.get_threshold()
    gc.collect()
    gc.set_threshold(10 ** 8, threshold[1], threshold[2])
    try:
        before = gc.get_count()[0]
        keep.append(copier(value))
        return gc.get_count()[0] - before
    finally:
        gc.set_threshold(*threshold)


def _dict_cycle():
    value: dict = {"a": 1}
    value["self"] = value
    return value


def _mutual_cycle():
    first: dict = {}
    second: list = [first]
    first["back"] = second
    return {"first": first, "second": second}


def _gc_shapes():
    history, standalone = _history_views()
    rows = list(history)
    shared = {"x": [1]}
    cyclic: list = [1]
    cyclic.append(cyclic)
    return {
        "scalar": "text", "int": 7, "none": None, "bytes": b"x",
        "flat_dict": {"a": 1, "b": "x"}, "nested": {"a": [1, {"b": [2, 3]}], "c": {"d": None}},
        "empty_list": [], "empty_dict": {}, "empty_tuple": (), "tuple_atomic": ("a", 1),
        "tuple_list": ([1], "a"), "list_of_tuples": [("a", [1]), ("b", 2), ((1, 2), [3])],
        "shared": [shared, shared, {"k": shared}], "cycle": cyclic,
        "view_root": standalone, "view_twice": [standalone, standalone],
        "dict_of_views": dict(rows[0]), "rows": [dict(row) for row in rows], "history_rows": rows,
        "deep20": _nested_list(20), "refused_bytearray": [bytearray(b"x")],
        "dict_cycle": _dict_cycle(), "mutual_cycle": _mutual_cycle(),
    }


@pytest.mark.parametrize("name", sorted(_gc_shapes()))
def test_the_collector_sees_the_same_allocations_as_deepcopy(name):
    """Equal tracked allocations keep collections, and the weak receipt caches they clear,
    on the stdlib's schedule (a copier that allocated less changed history decode counts)."""
    value = _gc_shapes()[name]
    copy.deepcopy(value), exact_deepcopy(value)  # one-time lookups happen outside the count
    assert _gc_allocations(exact_deepcopy, value) == _gc_allocations(copy.deepcopy, value)


@pytest.mark.parametrize("make", [lambda: _nested_list(200), _cycle_through_tuple_in_list])
def test_known_gc_residuals_stay_within_one_allocation(make):
    """Known residuals: a tree deeper than the fast pass's limit (refused at that depth and
    copied again by the stdlib) and a cycle through a tuple leave the collector's counter one
    higher than the stdlib. Neither shape occurs in JSON receipts or journal rows."""
    value = make()
    copy.deepcopy(value), exact_deepcopy(value)
    base = _gc_allocations(copy.deepcopy, value)
    assert base <= _gc_allocations(exact_deepcopy, value) <= base + 1


@pytest.mark.parametrize("make", [_self_list, _dict_cycle, _mutual_cycle,
                                  _cycle_through_tuple_in_list, _two_tuple_cycle])
def test_the_fast_pass_copies_cycles_itself(make):
    tree = make()
    result = kernel_measurement._exact_fast_pass(tree)
    assert result is not kernel_measurement._ExactCopyRefused
    assert_same_graph(tree, copy.deepcopy(tree), result)


class _Opaque:
    pass


class Items(list):
    pass


@pytest.mark.parametrize("make", [
    lambda: bytearray(b"x"), lambda: IntSub(1), lambda: StrSub("s"), lambda: FloatSub(1.0),
    lambda: BytesSub(b"b"), lambda: 1 + 2j, lambda: {1}, lambda: frozenset({1}), lambda: _Opaque(),
    lambda: Items([1]), lambda: Bag(a=1), lambda: collections.OrderedDict(a=1),
    lambda: collections.defaultdict(list), lambda: range(3), lambda: type, lambda: len,
])
@pytest.mark.parametrize("where, wrap", _CONTAINERS, ids=[n for n, _ in _CONTAINERS])
def test_any_node_outside_the_list_refuses_the_whole_copy(make, where, wrap):
    assert kernel_measurement._exact_fast_pass(wrap(make())) is kernel_measurement._ExactCopyRefused


@pytest.mark.parametrize("where, wrap", _CONTAINERS, ids=[n for n, _ in _CONTAINERS])
def test_list_subclasses_keep_their_type(where, wrap):
    tree = wrap(Items([{"a": 1}, [2]]))
    expected = copy.deepcopy(tree)
    actual = exact_deepcopy(tree)
    assert_same_graph(tree, expected, actual)
    assert repr(actual) == repr(expected)


@pytest.mark.parametrize("root", ["text", 7, None, b"x", 1.5, True, "view"])
def test_scalar_and_view_roots_skip_the_fast_pass(monkeypatch, root):
    if root == "view":
        _, root = _history_views()
    calls = []
    real = kernel_measurement._exact_fast_pass
    monkeypatch.setattr(kernel_measurement, "_exact_fast_pass",
                        lambda value: calls.append(value) or real(value))
    assert_same_graph(root, copy.deepcopy(root), exact_deepcopy(root))
    assert calls == []


@pytest.mark.parametrize("where, wrap", _CONTAINERS, ids=[n for n, _ in _CONTAINERS])
def test_a_view_with_an_instance_hook_uses_that_hook(where, wrap):
    from kernel_history_receipts import new_receipt

    view = new_receipt({"a": {"b": 1}})
    view.__dict__["__deepcopy__"] = lambda memo: {"instance": True}
    tree = wrap(view)
    expected = copy.deepcopy(tree)
    actual = exact_deepcopy(tree)
    assert_same_graph(tree, expected, actual)
    assert kernel_measurement._exact_fast_pass(tree) is kernel_measurement._ExactCopyRefused
