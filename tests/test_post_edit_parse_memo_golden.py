"""Golden test: post-edit findings and pickled tracker bytes match a FROZEN copy of the
original (uncached, raw ast.parse) functions from the base release.

The frozen functions below are copied verbatim from the base tree (only renamed with a
``_frozen_`` prefix and pointed at each other). They must never be updated to follow the
live module; if behavior is meant to change, that is a different change.
The scope/visitor helpers they call (``_UndefinedNamePass``, ``_collect_bindings``, the
stub-gate walkers, ``_decorator_name``) are unchanged from the base release.

Only the parse may be shared. Every case compares pickled bytes, because pickle
records object identity: a result object reused across calls changes checkpoint bytes.
"""
from __future__ import annotations

import ast
import pickle
from collections.abc import Iterable, Mapping
from pathlib import Path

import kernel_empirical_fixes as fixes
import kernel_frame_edit_integrity as integrity_mod
import kernel_parse_cache as cache
import kernel_post_edit_checks as pec
import kernel_stub_gate as gate
import pytest
from kernel_post_edit_checks import (
    Finding, _PREDEFINED_MODULE_NAMES, _Scope, _UndefinedNamePass, _collect_bindings,
    _local_module_path, _relative_file, _resolve_import,
)


def _frozen_source_tree(source: str) -> ast.Module | None:
    try:
        return ast.parse(source)
    except (SyntaxError, TypeError, ValueError):
        return None


def _frozen_definition_lines(source: str, names: Iterable[str]) -> dict[str, int]:
    tree = _frozen_source_tree(source)
    if tree is None:
        return {}
    wanted = set(names)
    result: dict[str, int] = {}

    def visit(body: list[ast.stmt], prefix: tuple[str, ...] = ()) -> None:
        for node in body:
            if isinstance(node, pec._DEFINITION_TYPES):
                qualified = ".".join((*prefix, node.name))
                if qualified in wanted:
                    result[qualified] = int(getattr(node, "lineno", 1))
                visit(node.body, (*prefix, node.name))

    visit(tree.body)
    return result


def _frozen_top_level_symbols(source: str) -> set[str]:
    tree = _frozen_source_tree(source)
    if tree is None:
        return set()
    names = set(_PREDEFINED_MODULE_NAMES)
    module_scope = _Scope("module", None)
    _collect_bindings(tree, module_scope)
    names.update(module_scope.bindings)
    return names


def _frozen_import_findings(source: str, path: Path, checkout: Path,
                            overrides: Mapping[str, str | None]) -> set[Finding]:
    tree = _frozen_source_tree(source)
    if tree is None:
        return set()
    findings: set[Finding] = set()
    current_file = _relative_file(path, checkout)

    def source_for(module_path: Path) -> str | None:
        relative = _relative_file(module_path, checkout)
        if relative in overrides:
            return overrides[relative]
        try:
            return module_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return None

    for node in ast.walk(tree):
        module = None
        level = 0
        if isinstance(node, ast.Import):
            for alias in node.names:
                local_module = _local_module_path(checkout, alias.name)
                if local_module is not None and source_for(local_module) is None:
                    findings.add(Finding(current_file, int(node.lineno), "import_error", alias.name))
                elif local_module is not None:
                    continue
                else:
                    parts = alias.name.split(".")
                    for index in range(len(parts) - 1, 0, -1):
                        prefix = ".".join(parts[:index])
                        package = _local_module_path(checkout, prefix)
                        if package is not None and package.name == "__init__.py":
                            findings.add(Finding(current_file, int(node.lineno),
                                                 "import_error", alias.name))
                            break
            continue
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            level = int(node.level or 0)
            resolved = _resolve_import(module, path, level, checkout)
            local_module = _local_module_path(checkout, resolved)
            if local_module is None:
                continue
            imported_source = source_for(local_module)
            if imported_source is None:
                findings.add(Finding(current_file, int(node.lineno), "import_error", resolved))
                continue
            symbols = _frozen_top_level_symbols(imported_source)
            for alias in node.names:
                submodule = _local_module_path(checkout, f"{resolved}.{alias.name}")
                if (alias.name != "*" and alias.name not in symbols
                        and submodule is None):
                    findings.add(Finding(current_file, int(node.lineno), "import_error",
                                         f"{resolved}.{alias.name}"))
    return findings


def _frozen_unimplemented_functions(source: str) -> list[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    found: list[str] = []

    def visit(body: list[ast.stmt], prefix: str) -> None:
        for child in gate._live_definitions(body):
            if isinstance(child, ast.ClassDef):
                visit(child.body, f"{prefix}{child.name}.")
            else:
                name = f"{prefix}{child.name}"
                own = [n for n in ast.walk(child) if gate._raises_not_implemented(n)
                       and gate._owner(child, n) is child]
                if own:
                    found.append(name)
                visit(child.body, f"{name}.")

    visit(tree.body, "")
    return found


def _frozen_duplicate_definitions(source: str) -> list[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    duplicates: list[str] = []

    def visit(body: list[ast.stmt], prefix: str, binding_scope: bool) -> None:
        definitions = gate._definitions_in_scope(body)
        if binding_scope:
            counts: dict[str, int] = {}
            for definition in definitions:
                counts[definition.name] = counts.get(definition.name, 0) + 1
            seen: set[str] = set()
            for definition in definitions:
                qualified = f"{prefix}{definition.name}"
                if counts[definition.name] > 1 and qualified not in seen:
                    duplicates.append(qualified)
                    seen.add(qualified)
        for child in definitions:
            qualified = f"{prefix}{child.name}"
            if isinstance(child, ast.ClassDef):
                visit(child.body, f"{qualified}.", True)
            else:
                visit(child.body, f"{qualified}.", False)

    visit(tree.body, "", True)
    return duplicates


def _frozen_duplicate_decorator_findings(source: str, *, file: str = "") -> list[dict[str, object]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, TypeError, ValueError):
        return []
    findings: list[dict[str, object]] = []
    for node in ast.walk(tree):
        if not isinstance(node, integrity_mod._DEFINITION_TYPES):
            continue
        counts: dict[str, int] = {}
        for decorator in getattr(node, "decorator_list", ()):
            name = integrity_mod._decorator_name(decorator)
            counts[name] = counts.get(name, 0) + 1
        for name, count in sorted(counts.items()):
            if count > 1:
                findings.append({
                    "file": file,
                    "line": int(getattr(node, "lineno", 1)),
                    "kind": "duplicate_decorator",
                    "symbol": str(getattr(node, "name", "<definition>")),
                    "decorator": name,
                    "count": count,
                })
    return sorted(findings, key=lambda row: (
        int(row["line"]), str(row["symbol"]), str(row["decorator"])))


def _frozen_static_findings(source: str, path: Path, checkout: Path,
                            overrides: Mapping[str, str | None]) -> set[Finding]:
    relative = _relative_file(path, checkout)
    tree = _frozen_source_tree(source)
    findings: set[Finding] = set()
    if tree is not None:
        for finding in _UndefinedNamePass(tree).run():
            findings.add(Finding(relative, finding.line, finding.kind, finding.symbol))
        duplicate_names = [name for name in _frozen_duplicate_definitions(source) if "." not in name]
        duplicate_lines = _frozen_definition_lines(source, duplicate_names)
        for name in duplicate_names:
            findings.add(Finding(relative, duplicate_lines.get(name, 1),
                                 "duplicate_def", name))
        stub_names = _frozen_unimplemented_functions(source)
        stub_lines = _frozen_definition_lines(source, stub_names)
        for name in stub_names:
            findings.add(Finding(relative, stub_lines.get(name, 1), "live_stub", name))
        if integrity_mod.enabled():
            for row in _frozen_duplicate_decorator_findings(source, file=relative):
                findings.add(Finding(
                    relative, int(row["line"]), "duplicate_decorator",
                    str(row["symbol"]), str(row["decorator"]), int(row["count"]),
                ))
        findings.update(_frozen_import_findings(source, path, checkout, overrides))
    return findings


A = ("import os\nimport pkg.missing\nimport pkg.other.deep\nfrom helper import present, absent\n\n\n"
     "class K:\n    def todo(self):\n        raise NotImplementedError\n\n"
     "    @functools.wraps(os.fspath)\n    @functools.wraps(os.fspath)\n    def wrapped(self):\n"
     "        return undefined_in_k\n\n\n"
     "def dup():\n    return 1\n\n\ndef dup():\n    return missing_one\n\n\n"
     "@property\n@property\ndef twice():\n    return 2\n")
B = ("import helper\nimport pkg.missing\n\n\ndef dup():\n    return 1\n\n\ndef dup():\n    return 2\n\n\n"
     "class K:\n    def todo(self):\n        return missing_two\n\n    def other(self):\n"
     "        raise NotImplementedError\n")
C = "def only():\n    return missing_three\n"
SYNTAX_ERR = "def broken(:\n"
D = ("@None\n@None\ndef kw():\n    return 1\n\n\nclass Outer:\n    class Inner:\n"
     "        def stub(self):\n            raise NotImplementedError\n\n"
     "    @a.b[0]\n    @a.b[0]\n    def sub(self):\n        return nowhere\n\n\n"
     "class Outer:\n    pass\n")
# One-character names: the stub gate formats them with an f-string, which makes
# a fresh object even for a single character (round-2 finding R1).
ONE_CHAR = ("def f():\n    pass\n\n\ndef f():\n    pass\n\n\ndef g():\n    raise NotImplementedError\n\n\n"
            "class C:\n    def h(self):\n        raise NotImplementedError\n\n\n"
            "class C:\n    pass\n\n\ndef _():\n    raise NotImplementedError\n")
# Constant and expression decorators: unparsing shares some results (True, ...)
# and makes others fresh (1, -1, strings), exactly as a fresh parse does (R2).
CONST_DECORATORS = "".join(
    f"@{expr}\n@{expr}\ndef d{index}():\n    return 0\n\n\n"
    for index, expr in enumerate([
        "True", "False", "None", "...", "1", "-1", "1.5", "'s'", "b'x'", "f'x{y}'",
        "(lambda f: f)", "x[0]", "x if y else z", "\u03a9", "a.b",
    ]))
# String constants everywhere: a shared tree must never leak them into results.
CONSTANTS = ("__all__ = ['d\u00e9lta', 'x', 'only']\n\n\n"
             "@register('name', b'raw')\n@register('name', b'raw')\ndef only(value='default'):\n"
             "    return f'{value}{missing_const!r}'\n")
CHAIN_VERSIONS = [A, B, A, B, A, C, A, SYNTAX_ERR, A, B, B, A, "", A,
                  ONE_CHAR, "x = 1\n", ONE_CHAR, CONST_DECORATORS, "x = 1\n", CONST_DECORATORS,
                  CONSTANTS, ONE_CHAR, CONSTANTS]


def _reset():
    cache.clear()


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    _reset()
    monkeypatch.delenv(pec.MODE_ENV, raising=False)
    monkeypatch.delenv("STATEFRAME_FRAME_EDIT_INTEGRITY", raising=False)
    monkeypatch.setattr(pec, "import_status", lambda *a, **k: None)
    yield
    _reset()


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "co"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "helper.py").write_text("present = 1\n", encoding="utf-8")
    (root / "target.py").write_text("x = 1\n", encoding="utf-8")
    return root


def _chain(checkout, pairs):
    tracker = pec.PostEditTracker(checkout)
    path = checkout / "target.py"
    rows = []
    for before, after in pairs:
        rows.append(tracker.evaluate(path, before, after))
    return tracker, rows


def _frozen_chain(checkout, pairs, monkeypatch):
    _reset()
    with monkeypatch.context() as frozen:
        frozen.setattr(pec, "_static_findings", _frozen_static_findings)
        return _chain(checkout, pairs)


def _pairs(versions=CHAIN_VERSIONS):
    versions = [None, *versions]
    return list(zip(versions, versions[1:]))


@pytest.mark.parametrize("integrity", ["off", "on"])
def test_static_findings_match_frozen_base_including_set_order(checkout, monkeypatch, integrity):
    monkeypatch.setenv("STATEFRAME_FRAME_EDIT_INTEGRITY", integrity)
    path = checkout / "target.py"
    for _ in range(2):  # cold, then fully warm
        for source in CHAIN_VERSIONS:
            got = pec._static_findings(source, path, checkout, {})
            want = _frozen_static_findings(source, path, checkout, {})
            assert got == want
            assert sorted(got) == sorted(want)
            # Same-process set iteration order is part of the pickled bytes.
            assert list(got) == list(want)
            assert [f.as_dict() for f in sorted(got)] == [f.as_dict() for f in sorted(want)]


@pytest.mark.parametrize("integrity", ["off", "on"])
def test_revert_chain_tracker_pickle_is_byte_identical_to_frozen_base(
        checkout, monkeypatch, integrity):
    monkeypatch.setenv("STATEFRAME_FRAME_EDIT_INTEGRITY", integrity)
    pairs = _pairs()
    tracker, rows = _chain(checkout, pairs)
    new_bytes = pickle.dumps(tracker.__dict__)
    base_tracker, base_rows = _frozen_chain(checkout, pairs, monkeypatch)
    assert rows == base_rows
    assert pickle.dumps(base_tracker.__dict__) == new_bytes
    assert pickle.loads(new_bytes)["active"] == tracker.active


def test_simple_revert_chain_does_not_share_findings_between_active_and_resolved(
        checkout, monkeypatch):
    # A -> B -> A -> B -> A: the same content findings reappear and resolve.
    pairs = list(zip([A, B, A, B], [B, A, B, A]))
    tracker, _ = _chain(checkout, pairs)
    shared = {id(f) for f in tracker.active} & {id(f) for f in tracker.resolved_emitted}
    assert not shared
    new_bytes = pickle.dumps(tracker.__dict__)
    base_tracker, _ = _frozen_chain(checkout, pairs, monkeypatch)
    assert pickle.dumps(base_tracker.__dict__) == new_bytes


@pytest.mark.parametrize("integrity", ["off", "on"])
@pytest.mark.parametrize("source", [
    "def f():\n    pass\n\n\ndef f():\n    pass\n",
    "def g():\n    raise NotImplementedError\n",
    "class C:\n    def g(self):\n        raise NotImplementedError\n",
    "def _():\n    raise NotImplementedError\n\n\ndef _():\n    raise NotImplementedError\n",
    "def \u00e9():\n    raise NotImplementedError\n",
], ids=["dup_f", "stub_g", "method_g", "underscore", "non_ascii"])
def test_one_character_names_pickle_like_base_after_revert(checkout, monkeypatch, integrity, source):
    # Round-2 R1: src -> other -> src must not hand the same 1-char symbol to
    # both ``active`` and ``resolved_emitted``.
    monkeypatch.setenv("STATEFRAME_FRAME_EDIT_INTEGRITY", integrity)
    pairs = [("", source), (source, "x = 1\n"), ("x = 1\n", source), (source, "x = 2\n"),
             ("x = 2\n", source)]
    tracker, rows = _chain(checkout, pairs)
    new_bytes = pickle.dumps(tracker.__dict__)
    base_tracker, base_rows = _frozen_chain(checkout, pairs, monkeypatch)
    assert rows == base_rows
    assert pickle.dumps(base_tracker.__dict__) == new_bytes


@pytest.mark.parametrize("expr", [
    "True", "False", "None", "...", "1", "7", "-1", "1.5", "'s'", "b'x'", "f'x{y}'",
    "x[0]", "(lambda f: f)", "a.b", "a.b()", "deco", "\u03a9",
])
def test_constant_decorators_pickle_like_base_after_revert(checkout, monkeypatch, expr):
    # Round-2 R2: decorator text sharing must follow whatever unparsing does.
    monkeypatch.setenv("STATEFRAME_FRAME_EDIT_INTEGRITY", "on")
    source = (f"@{expr}\n@{expr}\ndef a():\n    return 0\n\n\n"
              f"@{expr}\n@{expr}\ndef b():\n    return 0\n")
    pairs = [("", source), (source, "x = 1\n"), ("x = 1\n", source), (source, "x = 1\n"),
             ("x = 1\n", source)]
    tracker, rows = _chain(checkout, pairs)
    new_bytes = pickle.dumps(tracker.__dict__)
    base_tracker, base_rows = _frozen_chain(checkout, pairs, monkeypatch)
    assert rows == base_rows
    assert any(f.kind == "duplicate_decorator" for f in tracker.active | tracker.resolved_emitted)
    assert pickle.dumps(base_tracker.__dict__) == new_bytes


def test_helper_functions_match_frozen_base():
    for source in [*CHAIN_VERSIONS, "def f():\n    def g():\n        pass\n", "\x00", "if:\n"]:
        try:
            want = (_frozen_unimplemented_functions(source), _frozen_duplicate_definitions(source),
                    _frozen_duplicate_decorator_findings(source, file="t.py"))
        except Exception as exc:  # exception parity, not just values
            with pytest.raises(type(exc)):
                gate.unimplemented_functions(source)
            continue
        got = (gate.unimplemented_functions(source), gate.duplicate_definitions(source),
               integrity_mod.duplicate_decorator_findings(source, file="t.py"))
        assert got == want
        names = ["K", "K.todo", "dup", "only", "nope", "f", "C.h"]
        assert pec._definition_lines(source, names) == _frozen_definition_lines(source, names)
        assert pec._top_level_symbols(source) == _frozen_top_level_symbols(source)


@pytest.mark.parametrize("integrity", ["off", "on"])
def test_random_edit_walks_pickle_identically_to_frozen_base(checkout, monkeypatch, integrity):
    import random
    monkeypatch.setenv("STATEFRAME_FRAME_EDIT_INTEGRITY", integrity)
    pool = [A, B, C, D, SYNTAX_ERR, "", "x = 1\n", ONE_CHAR, CONST_DECORATORS, CONSTANTS]
    rng = random.Random(20260617)
    for _ in range(25):
        versions = [None] + [rng.choice(pool) for _ in range(14)]
        pairs = list(zip(versions, versions[1:]))
        _reset()
        tracker, rows = _chain(checkout, pairs)
        new_bytes = pickle.dumps(tracker.__dict__)
        base_tracker, base_rows = _frozen_chain(checkout, pairs, monkeypatch)
        assert rows == base_rows
        assert pickle.dumps(base_tracker.__dict__) == new_bytes


# ---------------------------------------------------------------- R4: other users of _source_tree

def _card_calls(cards, sources):
    """What the runtime keeps from pattern cards across consecutive edits."""
    kept = []
    previous = ()
    for index, (before, after) in enumerate(zip(sources, sources[1:]), start=1):
        kept.append(cards.build_revision_facts({"m.py": before}, {"m.py": after},
                                               step=index, revision=index))
        state = cards.render_live_state({"m.py": before}, {"m.py": after}, (), {}, step=index,
                                        revision=index,
                                        metadata={"subject": "m.py", "boundary": "public"},
                                        previous=previous)
        previous = tuple(state.get("interventions", ())) if isinstance(state, dict) else ()
        kept.append(state)
    return kept


def test_pattern_cards_keep_fresh_trees_and_base_pickle_bytes(monkeypatch):
    # Round-2 R4: kernel_pattern_cards imports ``_source_tree``; constants it keeps
    # (``__all__`` entries) must stay distinct objects per parse, as in base.
    import kernel_pattern_cards as cards
    monkeypatch.setenv("STATEFRAME_PATTERN_CARDS", "live")
    first = "__all__ = ['d\u00e9lta', 'kept']\n\n\ndef d\u00e9lta():\n    return 1\n\n\ndef kept():\n    return 2\n"
    second = "__all__ = ['kept']\n\n\ndef kept():\n    return 2\n"
    sources = [first, second, first, second, first]
    assert cards._source_tree(first) is not cards._source_tree(first)
    assert pec._source_tree(first) is not pec._source_tree(first)
    got = pickle.dumps(_card_calls(cards, sources))
    _reset()
    with monkeypatch.context() as frozen:
        frozen.setattr(cards, "_source_tree", _frozen_source_tree)
        want = pickle.dumps(_card_calls(cards, sources))
    assert got == want


# ---------------------------------------------------------------- R5: recursion threshold

def _max_ok(call, make, low=10, high=3000):
    """Largest nesting depth ``call(make(n))`` handles without RecursionError."""
    while high - low > 1:
        middle = (low + high) // 2
        try:
            call(make(middle))
        except RecursionError:
            high = middle
        else:
            low = middle
    return low


@pytest.mark.parametrize("make", [
    lambda n: "x = " + "-" * n + "a\n",
    lambda n: "x = a" + ".b" * n + "\n",
    lambda n: "x = " + "a + " * n + "a\n",
    lambda n: "def g():\n    raise NotImplementedError(" + "a + " * n + "a)\n",
], ids=["unary", "attr", "binop", "binop_in_stub"])
def test_post_edit_adds_no_stack_frames_above_the_visitors(checkout, monkeypatch, make):
    # Round-2 R5: evaluate must fail on exactly the same nesting depth as base.
    # The reference is evaluate driving the frozen base ``_static_findings``,
    # so any frame added between evaluate and the recursive visitors shows up.
    path = checkout / "target.py"

    def direct(source):
        _UndefinedNamePass(ast.parse(source)).run()

    def via_evaluate(source):
        pec.PostEditTracker(checkout).evaluate(path, None, source)

    def via_evaluate_warm(source):
        cache.parse(source)  # the analysis below then runs on a shared-tree hit
        pec.PostEditTracker(checkout).evaluate(path, None, source)

    assert _max_ok(direct, make) < 2999  # the probe really reaches the recursion limit
    live = _max_ok(via_evaluate, make)
    warm = _max_ok(via_evaluate_warm, make)
    with monkeypatch.context() as frozen:
        frozen.setattr(pec, "_static_findings", _frozen_static_findings)
        base = _max_ok(via_evaluate, make)
    assert live == warm == base


# ---------------------------------------------------------------- structural guard

_IDENTIFIER_FIELDS = {"id", "name", "attr", "arg", "module", "names", "asname"}


def _tree_owned_strings(shared: ast.AST, fresh: ast.AST) -> dict[int, object]:
    """Objects in ``shared`` that a fresh parse would NOT return again (by identity)."""
    owned: dict[int, object] = {}
    for left, right in zip(ast.walk(shared), ast.walk(fresh)):
        for (field_name, a), (_, b) in zip(ast.iter_fields(left), ast.iter_fields(right)):
            values = list(zip(a, b)) if isinstance(a, list) else [(a, b)]
            for x, y in values:
                if isinstance(x, (str, bytes)) and x is not y:
                    owned[id(x)] = x
    return owned


def _strings_in(root: object) -> dict[int, object]:
    found: dict[int, object] = {}
    pending, seen = [root], set()
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, (str, bytes)):
            found[id(value)] = value
        elif isinstance(value, dict):
            pending.extend(value.keys())
            pending.extend(value.values())
        elif isinstance(value, (list, tuple, set, frozenset)):
            pending.extend(value)
        elif hasattr(value, "__dict__") and not isinstance(value, type):
            pending.append(vars(value))
    return found


@pytest.mark.parametrize("integrity", ["off", "on"])
def test_no_tree_owned_object_reaches_any_post_edit_result(checkout, monkeypatch, integrity):
    # The design rule behind parity: only the parse is shared, and results take
    # nothing from the shared tree except parser-interned identifiers.
    monkeypatch.setenv("STATEFRAME_FRAME_EDIT_INTEGRITY", integrity)
    path = checkout / "target.py"
    tracker = pec.PostEditTracker(checkout)
    for source in CHAIN_VERSIONS:
        results = [
            tracker.evaluate(path, source, source + "\n"),
            tracker.evaluate(path, "", source),
            pec._static_findings(source, path, checkout, {}),
            gate.unimplemented_functions(source),
            gate.duplicate_definitions(source),
            integrity_mod.duplicate_decorator_findings(source, file="t.py"),
            integrity_mod.new_duplicate_decorator_findings("", source, file="t.py"),
            fixes.structure_facts_for_edit("", source, path="t.py"),
            fixes.structure_facts_for_edit(source, "", path="t.py"),
            fixes._structure_locations_in_source(source, None, "only"),
            tracker.__dict__,
        ]
        try:
            shared = cache.parse(source)
        except SyntaxError:
            continue
        owned = _tree_owned_strings(shared, ast.parse(source))
        leaked = [value for key, value in _strings_in(results).items() if key in owned]
        assert not leaked, leaked
