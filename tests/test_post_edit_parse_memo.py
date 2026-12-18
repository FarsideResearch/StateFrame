"""Post-edit analysis parses each distinct source once through the shared parse cache.

Only the parse is shared. Findings, symbol lists and facts are rebuilt from the
tree on every call by the original code, so no verdict or object identity can
change. Every equivalence case compares against the same code with every parse
done fresh by ``ast.parse``.
"""
from __future__ import annotations

import ast
import json
import pickle
from pathlib import Path

import kernel_empirical_fixes as fixes
import kernel_parse_cache as cache
import kernel_post_edit_checks as pec
import kernel_stub_gate as stub_gate
import pytest

CLEAN = "def keep():\n    return 1\n"
UNDEFINED = "def keep():\n    return missing_name\n"
DUP = "def a():\n    return 1\n\n\ndef a():\n    return 2\n"
STUB = "def todo():\n    raise NotImplementedError\n"
DECORATED = ("class K:\n    @property\n    @property\n    def v(self):\n        return 1\n"
             "\n\n@staticmethod\ndef stray():\n    return 2\n")
SYNTAX = "def broken(:\n    pass\n"
IMPORTS = "import helper\nfrom helper import present, absent\nimport nothere.deep\n"
UNICODE = "def f():\n    return '\u00e9\u4e2d'\n\n\ndef f():\n    return undefined_\u00e9\n"
CORPUS = [CLEAN, UNDEFINED, DUP, STUB, DECORATED, SYNTAX, IMPORTS, UNICODE, "", "x = 1\n"]


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    cache.clear()
    monkeypatch.delenv(pec.MODE_ENV, raising=False)
    monkeypatch.delenv("STATEFRAME_FRAME_EDIT_INTEGRITY", raising=False)
    # Sandbox import probes are out of scope: no code is executed here.
    monkeypatch.setattr(pec, "import_status", lambda *a, **k: None)
    yield
    cache.clear()


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "co"
    root.mkdir()
    (root / "helper.py").write_text("present = 1\n", encoding="utf-8")
    (root / "target.py").write_text(CLEAN, encoding="utf-8")
    return root


def _uncached(monkeypatch):
    """Reference mode: every parse is a fresh ast.parse and nothing is shared."""
    monkeypatch.setattr(cache, "parse", lambda source, filename="<unknown>", **k: ast.parse(
        source, filename=filename))
    monkeypatch.setattr(cache, "derived", lambda kind, source, filename, build: build(
        ast.parse(source, filename=filename)))


def _run(checkout, pairs):
    tracker = pec.PostEditTracker(checkout)
    path = checkout / "target.py"
    out = []
    for before, after in pairs:
        out.append(json.dumps(tracker.evaluate(path, before, after), sort_keys=True))
        out.append(json.dumps(fixes.structure_facts_for_edit(before, after, path="target.py"),
                              sort_keys=True))
    return out, pickle.dumps(tracker.__dict__)


@pytest.mark.parametrize("integrity", ["off", "on"])
def test_verdicts_and_tracker_bytes_identical_to_uncached_reference(checkout, monkeypatch, integrity):
    monkeypatch.setenv("STATEFRAME_FRAME_EDIT_INTEGRITY", integrity)
    pairs = [(a, b) for a in [None, *CORPUS] for b in CORPUS]
    cached = _run(checkout, pairs)
    cached_again = _run(checkout, pairs)  # fully warm
    with monkeypatch.context() as ref:
        _uncached(ref)
        reference = _run(checkout, pairs)
    assert cached == reference
    assert cached_again == reference


def test_chained_edits_parse_each_distinct_source_once(checkout, monkeypatch):
    calls = []
    real = ast.parse
    monkeypatch.setattr(ast, "parse", lambda source, *a, **k: (calls.append(source), real(source, *a, **k))[1])
    tracker = pec.PostEditTracker(checkout)
    path = checkout / "target.py"
    versions = [CLEAN, UNDEFINED, DUP, STUB, DECORATED]
    for before, after in zip(versions, versions[1:]):
        tracker.evaluate(path, before, after)
        fixes.structure_facts_for_edit(before, after, path="target.py")
    # One parse per distinct version (the local helper module has no imports of its own).
    assert len(calls) == len(versions)
    assert sorted(calls) == sorted(versions)


def test_sibling_module_is_parsed_once_across_edits(checkout, monkeypatch):
    calls = []
    real = ast.parse
    monkeypatch.setattr(ast, "parse", lambda source, *a, **k: (calls.append(source), real(source, *a, **k))[1])
    tracker = pec.PostEditTracker(checkout)
    path = checkout / "target.py"
    versions = [IMPORTS, IMPORTS + "x = 1\n", IMPORTS + "x = 2\n"]
    for before, after in zip(versions, versions[1:]):
        tracker.evaluate(path, before, after)
    assert calls.count("present = 1\n") == 1  # helper.py, imported by every version


def test_only_the_parse_is_shared_analysis_reruns_every_call(checkout, monkeypatch):
    # No result memo: identity of every handed-out object is built per call, as before.
    runs = []
    real = pec._UndefinedNamePass.run
    monkeypatch.setattr(pec._UndefinedNamePass, "run", lambda self: (runs.append(1), real(self))[1])
    path = checkout / "target.py"
    first = pec._static_findings(UNDEFINED, path, checkout, {})
    second = pec._static_findings(UNDEFINED, path, checkout, {})
    assert len(runs) == 2
    assert first == second and first
    assert all(a is not b for a, b in zip(sorted(first), sorted(second)))


def test_post_edit_retains_nothing_beyond_the_bounded_tree_cache(checkout):
    # Round-2 R3: no per-version derived index/memo. Many distinct versions leave
    # only parse-cache trees, which the existing byte/count budget bounds.
    path = checkout / "target.py"
    tracker = pec.PostEditTracker(checkout)
    previous = None
    for index in range(80):
        source = "".join(f"def f{index}_{n}():\n    return missing_{n}\n" for n in range(50))
        tracker.evaluate(path, previous, source)
        previous = source
    stats = cache.stats()
    assert stats["derived"] == 0
    assert not [name for name in vars(pec) if "MEMO" in name.upper()]
    assert stats["trees"] <= cache.MAX_TREES


def test_source_tree_used_by_other_modules_stays_a_fresh_parse():
    # Round-2 R4: kernel_pattern_cards imports ``_source_tree``; it must not
    # start receiving shared trees through this change.
    assert pec._source_tree(CLEAN) is not pec._source_tree(CLEAN)
    assert pec._source_tree(SYNTAX) is None
    assert pec._shared_tree(CLEAN) is pec._shared_tree(CLEAN)
    assert pec._shared_tree(SYNTAX) is None


def test_syntax_error_is_not_cached_and_gives_same_fact(monkeypatch):
    first = [fixes.structure_facts_for_edit(CLEAN, SYNTAX, path="a.py") for _ in range(3)]
    assert cache.stats()["trees"] == 0  # a SyntaxError is never retained
    with monkeypatch.context() as ref:
        _uncached(ref)
        expected = fixes.structure_facts_for_edit(CLEAN, SYNTAX, path="a.py")
    assert first == [expected] * 3
    assert expected[0]["kind"] == "SYNTAX_ERROR"
    assert pec._static_findings(SYNTAX, Path("/c/t.py"), Path("/c"), {}) == set()


def test_import_findings_follow_the_filesystem(checkout):
    path = checkout / "target.py"
    first = pec._static_findings(IMPORTS, path, checkout, {})
    assert any(f.kind == "import_error" and f.symbol == "helper.absent" for f in first)
    (checkout / "helper.py").write_text("present = 1\nabsent = 2\n", encoding="utf-8")
    second = pec._static_findings(IMPORTS, path, checkout, {})
    assert not any(f.symbol == "helper.absent" for f in second)
    (checkout / "helper.py").unlink()
    third = pec._static_findings(IMPORTS, path, checkout, {})
    assert not any(f.symbol == "helper.absent" for f in third)  # no longer a local module


def test_integrity_switch_and_file_label_are_read_every_call(checkout, monkeypatch):
    path = checkout / "target.py"
    other = checkout / "other.py"
    off = pec._static_findings(DECORATED, path, checkout, {})
    monkeypatch.setenv("STATEFRAME_FRAME_EDIT_INTEGRITY", "on")
    on = pec._static_findings(DECORATED, path, checkout, {})
    assert {f.kind for f in on} - {f.kind for f in off} == {"duplicate_decorator"}
    relabeled = pec._static_findings(DECORATED, other, checkout, {})
    assert {f.file for f in on} == {"target.py"}
    assert {f.file for f in relabeled} == {"other.py"}
    monkeypatch.setenv("STATEFRAME_FRAME_EDIT_INTEGRITY", "bogus")
    with pytest.raises(ValueError):
        pec._static_findings(DECORATED, path, checkout, {})


def test_callers_cannot_poison_later_results(checkout):
    path = checkout / "target.py"
    first = pec._static_findings(UNDEFINED, path, checkout, {})
    expected = set(first)
    first.clear()
    first.add(pec.Finding("x", 1, "bogus", "y"))
    assert pec._static_findings(UNDEFINED, path, checkout, {}) == expected
    lines = pec._definition_lines(DUP, ["a"])
    lines.clear()
    assert pec._definition_lines(DUP, ["a"]) == {"a": 5}
    symbols = pec._top_level_symbols(CLEAN)
    symbols.add("poison")
    assert "poison" not in pec._top_level_symbols(CLEAN)
    names = stub_gate.unimplemented_functions(STUB)
    names.append("poison")
    assert stub_gate.unimplemented_functions(STUB) == ["todo"]


def test_shared_tree_is_never_mutated_by_analysis(checkout, monkeypatch):
    monkeypatch.setenv("STATEFRAME_FRAME_EDIT_INTEGRITY", "on")
    path = checkout / "target.py"
    for source in CORPUS:
        if source is SYNTAX:
            continue
        before = ast.dump(cache.parse(source), include_attributes=True)
        pec.PostEditTracker(checkout).evaluate(path, source, source)
        stub_gate.unimplemented_functions(source)
        stub_gate.duplicate_definitions(source)
        fixes.structure_facts_for_edit(source, source, path="target.py")
        assert ast.dump(cache.parse(source), include_attributes=True) == before


def test_definition_lines_match_original_walk():
    source = "class A:\n    def m(self):\n        pass\n\n    def m(self):\n        pass\n\n\ndef f():\n    def g():\n        pass\n"
    assert pec._definition_lines(source, ["A.m", "f.g", "f", "nope"]) == {
        "A.m": 5, "f": 9, "f.g": 10}
    assert pec._definition_lines(SYNTAX, ["x"]) == {}


def test_stub_gate_functions_share_the_tree():
    stub_gate.unimplemented_functions(STUB)
    stub_gate.duplicate_definitions(STUB)
    stats = cache.stats()
    assert (stats["tree_misses"], stats["tree_hits"]) == (1, 1)
    assert stub_gate.unimplemented_functions(STUB) == ["todo"]
    assert stub_gate.unimplemented_functions(SYNTAX) == []
    assert stub_gate.duplicate_definitions(DUP) == ["a"]
