"""Unit tests for the static import graph that selects impacted tests."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import kernel_import_graph as kig
import pytest
from kernel_import_graph import (
    ImportGraph,
    build_graph,
    impacted_tests,
    tree_hash,
    update_graph,
)

# The scale test skips unless SCALE_GEN_REPO names the generator.
GEN_REPO = Path(os.environ.get("SCALE_GEN_REPO", "/nonexistent/gen_repo.py"))


def _write(root: Path, rel: str, body: str = "") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body), encoding="utf-8")


def _all_test_rels(graph: ImportGraph) -> list[str]:
    return [rel for rel in graph.modules.values() if rel.startswith("tests/")]


def test_absolute_imports_and_module_naming(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/a.py", "import pkg.b\n")
    _write(tmp_path, "pkg/b.py", "X = 1\n")
    _write(tmp_path, "tests/test_a.py", "from pkg.a import anything\n")

    graph = build_graph(tmp_path)

    assert graph.modules["pkg"] == "pkg/__init__.py"
    assert graph.modules["pkg.a"] == "pkg/a.py"
    assert graph.modules["tests.test_a"] == "tests/test_a.py"
    assert "pkg.b" in graph.edges["pkg.a"]
    # Importing pkg.a from the test also loads the pkg package (prefix dependency).
    assert graph.edges["tests.test_a"] == frozenset({"pkg", "pkg.a"})
    assert graph.unparsable == frozenset()


def test_from_import_submodule_versus_name(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "thing = 1\n")
    _write(tmp_path, "pkg/sub.py", "VALUE = 1\n")
    _write(tmp_path, "pkg/by_module.py", "from pkg import sub\n")
    _write(tmp_path, "pkg/by_name.py", "from pkg import thing\n")
    _write(tmp_path, "pkg/star.py", "from pkg.sub import *\n")

    graph = build_graph(tmp_path)

    # `sub` is a submodule, so the edge lands on pkg.sub (and the pkg package).
    assert graph.edges["pkg.by_module"] == frozenset({"pkg", "pkg.sub"})
    # `thing` is a name defined in pkg/__init__.py, so only the package is a dependency.
    assert graph.edges["pkg.by_name"] == frozenset({"pkg"})
    assert graph.edges["pkg.star"] == frozenset({"pkg", "pkg.sub"})


def test_relative_imports_resolve_against_package(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/top.py", "Y = 2\n")
    _write(tmp_path, "pkg/sub/__init__.py", "")
    _write(tmp_path, "pkg/sub/sib.py", "Z = 3\n")
    _write(
        tmp_path,
        "pkg/sub/mod.py",
        """
        from . import sib
        from ..top import Y
        from .. import top as _top_alias
        """,
    )

    graph = build_graph(tmp_path)

    assert {"pkg.sub", "pkg.sub.sib"} <= graph.edges["pkg.sub.mod"]
    assert "pkg.top" in graph.edges["pkg.sub.mod"]
    assert "pkg" in graph.edges["pkg.sub.mod"]


def test_relative_import_above_top_level_is_ignored(tmp_path: Path) -> None:
    _write(tmp_path, "loose.py", "from .... import nothing\nfrom .... import x\n")
    graph = build_graph(tmp_path)
    assert graph.edges["loose"] == frozenset()


def test_src_layout_strips_prefix(tmp_path: Path) -> None:
    _write(tmp_path, "src/mypkg/__init__.py", "")
    _write(tmp_path, "src/mypkg/core.py", "X = 1\n")
    _write(tmp_path, "tests/test_core.py", "from mypkg.core import X\n")

    graph = build_graph(tmp_path)

    assert graph.modules["mypkg.core"] == "src/mypkg/core.py"
    assert "mypkg.core" in graph.edges["tests.test_core"]
    assert "src.mypkg.core" not in graph.modules


def test_cycle_terminates_and_impacts_both_sides(tmp_path: Path) -> None:
    _write(tmp_path, "a.py", "import b\n")
    _write(tmp_path, "b.py", "import a\n")
    _write(tmp_path, "tests/test_a.py", "import a\n")
    _write(tmp_path, "tests/test_unrelated.py", "import other\n")
    _write(tmp_path, "other.py", "")
    graph = build_graph(tmp_path)

    impacted, approximate = impacted_tests(graph, _all_test_rels(graph), ["b.py"])

    assert impacted == frozenset({"tests/test_a.py"})
    assert approximate is False


def test_deep_chain_is_impacted_and_unrelated_is_not(tmp_path: Path) -> None:
    depth = 30
    for i in range(depth):
        _write(tmp_path, f"m{i}.py", f"import m{i + 1}\n")
    _write(tmp_path, f"m{depth}.py", "")
    _write(tmp_path, "tests/test_chain.py", "import m0\n")
    _write(tmp_path, "tests/test_unrelated.py", "import lonely\n")
    _write(tmp_path, "lonely.py", "")
    graph = build_graph(tmp_path)

    impacted, approximate = impacted_tests(graph, _all_test_rels(graph), [f"m{depth}.py"])

    assert impacted == frozenset({"tests/test_chain.py"})
    assert approximate is False


def test_touched_test_file_is_always_impacted(tmp_path: Path) -> None:
    _write(tmp_path, "tests/test_only.py", "X = 1\n")
    graph = build_graph(tmp_path)
    impacted, approximate = impacted_tests(graph, _all_test_rels(graph), ["tests/test_only.py"])
    assert impacted == frozenset({"tests/test_only.py"})
    assert approximate is False


def test_unknown_touched_file_is_approximate_with_proximity(tmp_path: Path) -> None:
    _write(tmp_path, "kernel_x.py", "X = 1\n")
    _write(tmp_path, "tests/kernel_x/test_other.py", "Y = 1\n")
    _write(tmp_path, "tests/test_kernel_x.py", "Y = 1\n")
    _write(tmp_path, "tests/test_nothing.py", "Y = 1\n")
    graph = build_graph(tmp_path)

    impacted, approximate = impacted_tests(
        graph, _all_test_rels(graph), ["config/kernel_x.toml"]
    )

    assert approximate is True
    assert impacted == frozenset({"tests/kernel_x/test_other.py", "tests/test_kernel_x.py"})


def test_unparsable_test_file_sets_approximate(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/kernel_y.py", "VALUE = 1\n")
    _write(tmp_path, "tests/test_broken.py", "def (:\n")
    _write(tmp_path, "tests/test_good.py", "from pkg.kernel_y import VALUE\n")
    graph = build_graph(tmp_path)

    assert graph.unparsable == frozenset({"tests/test_broken.py"})
    impacted, approximate = impacted_tests(
        graph, _all_test_rels(graph), ["pkg/kernel_y.py"]
    )

    assert approximate is True
    assert "tests/test_good.py" in impacted


def test_unparsable_product_file_is_recorded_with_empty_edges(tmp_path: Path) -> None:
    _write(tmp_path, "bad.py", "class (\n")
    _write(tmp_path, "good.py", "import bad\n")
    graph = build_graph(tmp_path)
    assert graph.unparsable == frozenset({"bad.py"})
    assert graph.edges["bad"] == frozenset()
    assert graph.edges["good"] == frozenset({"bad"})


def test_scanning_never_executes_analyzed_code(tmp_path: Path) -> None:
    marker = tmp_path / "executed.marker"
    _write(
        tmp_path,
        "side_effects.py",
        f"""
        open({str(marker)!r}, "w").write("ran")
        raise SystemExit(3)
        """,
    )
    _write(tmp_path, "tests/test_side.py", "import side_effects\n")

    graph = build_graph(tmp_path)

    assert not marker.exists()
    assert graph.edges["tests.test_side"] == frozenset({"side_effects"})


def test_skipped_directories_are_not_modules(tmp_path: Path) -> None:
    for skipped in (".git", "__pycache__", ".venv", "venv", "env", "node_modules", "site-packages", ".tox"):
        _write(tmp_path, f"{skipped}/ghost.py", "x = 1\n")
    _write(tmp_path, "real.py", "x = 1\n")
    graph = build_graph(tmp_path)
    assert set(graph.modules) == {"real"}


def test_missing_root_yields_empty_graph(tmp_path: Path) -> None:
    graph = build_graph(tmp_path / "does-not-exist")
    assert graph.modules == {}
    assert graph.edges == {}
    assert graph.unparsable == frozenset()


def test_tree_hash_tracks_content_and_ignores_skipped_dirs(tmp_path: Path) -> None:
    _write(tmp_path, "a.py", "X = 1\n")
    first = tree_hash(tmp_path)
    assert first == tree_hash(tmp_path)
    _write(tmp_path, ".venv/lib.py", "Y = 2\n")
    assert tree_hash(tmp_path) == first
    _write(tmp_path, "a.py", "X = 2\n")
    assert tree_hash(tmp_path) != first


def test_cache_warm_hit_does_not_reparse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path / "repo", "pkg/__init__.py", "")
    _write(tmp_path / "repo", "pkg/a.py", "import pkg.b\n")
    _write(tmp_path / "repo", "pkg/b.py", "X = 1\n")
    cache = tmp_path / "cache"
    calls: list[str] = []
    real_parse = kig._parse_file

    def counting_parse(path: Path, rel: str, name: str, is_pkg: bool):  # type: ignore[no-untyped-def]
        calls.append(rel)
        return real_parse(path, rel, name, is_pkg)

    monkeypatch.setattr(kig, "_parse_file", counting_parse)
    cold = build_graph(tmp_path / "repo", cache_dir=cache)
    assert len(calls) == 3
    expected_file = cache / f"import-graph-{cold.tree_hash}.json"
    assert expected_file.is_file()

    calls.clear()
    warm = build_graph(tmp_path / "repo", cache_dir=cache)
    assert calls == []
    assert warm == cold


@pytest.mark.parametrize(
    "garbage",
    ["{not json", "[]", json.dumps({"schema": 1, "tree_hash": "x"}), json.dumps({"schema": 999})],
)
def test_corrupt_cache_is_ignored_and_rebuilt(tmp_path: Path, garbage: str) -> None:
    _write(tmp_path / "repo", "a.py", "import b\n")
    _write(tmp_path / "repo", "b.py", "")
    cache = tmp_path / "cache"
    expected = build_graph(tmp_path / "repo")
    cache.mkdir()
    (cache / f"import-graph-{expected.tree_hash}.json").write_text(garbage, encoding="utf-8")

    rebuilt = build_graph(tmp_path / "repo", cache_dir=cache)

    assert rebuilt == expected
    stored = json.loads((cache / f"import-graph-{expected.tree_hash}.json").read_text(encoding="utf-8"))
    assert stored["tree_hash"] == expected.tree_hash
    leftovers = [p.name for p in cache.iterdir() if p.suffix == ".tmp"]
    assert leftovers == []


def test_update_graph_after_edit_matches_full_build(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/a.py", "import pkg.b\n")
    _write(tmp_path, "pkg/b.py", "")
    _write(tmp_path, "pkg/c.py", "")
    before = build_graph(tmp_path)
    assert before.edges["pkg.a"] == frozenset({"pkg", "pkg.b"})

    _write(tmp_path, "pkg/a.py", "import pkg.c\n")
    updated = update_graph(before, tmp_path, ["pkg/a.py"])

    assert updated.edges["pkg.a"] == frozenset({"pkg", "pkg.c"})
    assert updated.tree_hash != before.tree_hash
    assert updated == build_graph(tmp_path)


def test_update_graph_handles_added_and_deleted_modules(tmp_path: Path) -> None:
    _write(tmp_path, "a.py", "import ghost\n")
    _write(tmp_path, "gone.py", "")
    before = build_graph(tmp_path)
    assert before.edges["a"] == frozenset()

    _write(tmp_path, "ghost.py", "")
    (tmp_path / "gone.py").unlink()
    updated = update_graph(before, tmp_path, ["ghost.py", "gone.py"])

    assert updated.edges["a"] == frozenset({"ghost"})
    assert "gone" not in updated.modules
    assert updated == build_graph(tmp_path)


def test_update_graph_ignores_non_module_paths_and_escapes(tmp_path: Path) -> None:
    _write(tmp_path, "a.py", "")
    before = build_graph(tmp_path)
    updated = update_graph(before, tmp_path, ["README.md", "../escape.py", ""])
    assert updated == before


def test_update_graph_tracks_unparsable_transitions(tmp_path: Path) -> None:
    _write(tmp_path, "a.py", "X = 1\n")
    before = build_graph(tmp_path)
    _write(tmp_path, "a.py", "def (:\n")
    broken = update_graph(before, tmp_path, ["a.py"])
    assert broken.unparsable == frozenset({"a.py"})
    _write(tmp_path, "a.py", "import a2\n")
    _write(tmp_path, "a2.py", "")
    fixed = update_graph(broken, tmp_path, ["a.py"])
    assert fixed.unparsable == frozenset()
    assert fixed == build_graph(tmp_path)


def test_impacted_tests_accepts_windows_style_and_dot_prefixed_paths(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/mod.py", "X = 1\n")
    _write(tmp_path, "tests/test_mod.py", "from pkg.mod import X\n")
    graph = build_graph(tmp_path)
    impacted, approximate = impacted_tests(
        graph, ["./tests/test_mod.py"], [".\\pkg\\mod.py"]
    )
    assert impacted == frozenset({"tests/test_mod.py"})
    assert approximate is False


def test_empty_touched_returns_nothing(tmp_path: Path) -> None:
    _write(tmp_path, "tests/test_x.py", "")
    graph = build_graph(tmp_path)
    assert impacted_tests(graph, ["tests/test_x.py"], []) == (frozenset(), False)


@pytest.mark.skipif(os.environ.get("SF_SCALE") != "1", reason="set SF_SCALE=1 to run the scale test")
def test_scale_cold_warm_and_impact_fraction(tmp_path: Path) -> None:
    if not GEN_REPO.is_file():
        pytest.skip(f"generator missing: {GEN_REPO}")
    repo = tmp_path / "synth"
    subprocess.run(
        [sys.executable, str(GEN_REPO), str(repo), "--modules", "5000", "--tests-per-module", "2"],
        check=True,
        capture_output=True,
        text=True,
    )
    cache = tmp_path / "cache"

    start = time.perf_counter()
    cold = build_graph(repo, cache_dir=cache)
    cold_seconds = time.perf_counter() - start

    start = time.perf_counter()
    warm = build_graph(repo, cache_dir=cache)
    warm_seconds = time.perf_counter() - start

    print(f"\nscale: cold={cold_seconds:.2f}s warm={warm_seconds:.2f}s")
    assert warm == cold
    assert cold_seconds < 20
    assert warm_seconds < 1

    tests = _all_test_rels(cold)
    assert len(tests) == 5000
    # The highest-index module is imported by nothing, so it is a true leaf.
    leaf = "synth.pkg_49.mod_4999"
    assert leaf in cold.modules
    impacted, approximate = impacted_tests(cold, tests, [cold.modules[leaf]])
    print(f"scale: leaf impacted={len(impacted)} of {len(tests)} test files")
    assert approximate is False
    assert len(impacted) < len(tests) * 0.01


def test_cache_dir_accepts_str(tmp_path: Path) -> None:
    _write(tmp_path / "repo", "a.py", "")
    graph = build_graph(str(tmp_path / "repo"), cache_dir=str(tmp_path / "cache"))
    assert graph.modules == {"a": "a.py"}
    assert (tmp_path / "cache" / f"import-graph-{graph.tree_hash}.json").is_file()


def test_bare_name_import_resolves_through_sys_path_root(tmp_path: Path) -> None:
    # Engine dirs are put on sys.path, so `from kernel_x import f` names the module directly.
    _write(tmp_path, "src/stateframe/__init__.py", "")
    _write(tmp_path, "src/stateframe/engine/__init__.py", "")
    _write(tmp_path, "src/stateframe/engine/kernel_x.py", "def f():\n    return 1\n")
    _write(tmp_path, "tests/test_x.py", "from kernel_x import f\n")
    _write(tmp_path, "tests/test_other.py", "import unrelated\n")
    _write(tmp_path, "unrelated.py", "")
    graph = build_graph(tmp_path)

    assert "stateframe.engine.kernel_x" in graph.edges["tests.test_x"]
    impacted, approximate = impacted_tests(
        graph, _all_test_rels(graph), ["src/stateframe/engine/kernel_x.py"]
    )
    assert impacted == frozenset({"tests/test_x.py"})
    assert approximate is False


def test_dotted_import_resolves_under_unknown_source_root(tmp_path: Path) -> None:
    _write(tmp_path, "src_root/pkg/__init__.py", "")
    _write(tmp_path, "src_root/pkg/mod.py", "X = 1\n")
    _write(tmp_path, "tests/test_m.py", "from pkg.mod import X\n")
    graph = build_graph(tmp_path)

    assert graph.edges["tests.test_m"] >= {"src_root.pkg.mod"}
    impacted, _approximate = impacted_tests(graph, _all_test_rels(graph), ["src_root/pkg/mod.py"])
    assert "tests/test_m.py" in impacted


def test_own_package_match_is_preferred_over_other_packages(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/a/__init__.py", "")
    _write(tmp_path, "pkg/a/helper.py", "")
    _write(tmp_path, "pkg/a/user.py", "import helper\n")
    _write(tmp_path, "other/helper.py", "")
    graph = build_graph(tmp_path)

    assert graph.edges["pkg.a.user"] == frozenset({"pkg.a.helper"})


def test_ambiguous_bare_name_adds_every_match(tmp_path: Path) -> None:
    _write(tmp_path, "a/leaf.py", "")
    _write(tmp_path, "b/leaf.py", "")
    _write(tmp_path, "tests/test_leaf.py", "from leaf import f\n")
    graph = build_graph(tmp_path)

    assert graph.edges["tests.test_leaf"] == frozenset({"a.leaf", "b.leaf"})
    impacted, approximate = impacted_tests(graph, _all_test_rels(graph), ["b/leaf.py"])
    assert impacted == frozenset({"tests/test_leaf.py"})
    assert approximate is False


def test_unparsable_module_reachable_from_test_sets_approximate(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/bad.py", "def (:\n")
    _write(tmp_path, "pkg/good.py", "import pkg.bad\n")
    _write(tmp_path, "tests/test_good.py", "import pkg.good\n")
    _write(tmp_path, "pkg/unrelated.py", "X = 1\n")
    _write(tmp_path, "tests/test_unrelated.py", "import pkg.unrelated\n")
    graph = build_graph(tmp_path)

    _impacted, approximate = impacted_tests(graph, _all_test_rels(graph), ["pkg/unrelated.py"])
    assert approximate is True


def test_unparsable_module_not_reachable_keeps_exact(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/lonely_bad.py", "def (:\n")
    _write(tmp_path, "pkg/unrelated.py", "X = 1\n")
    _write(tmp_path, "tests/test_unrelated.py", "import pkg.unrelated\n")
    graph = build_graph(tmp_path)

    impacted, approximate = impacted_tests(graph, _all_test_rels(graph), ["pkg/unrelated.py"])
    assert impacted == frozenset({"tests/test_unrelated.py"})
    assert approximate is False


def test_touched_unparsable_product_module_sets_approximate(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/bad.py", "def (:\n")
    _write(tmp_path, "tests/test_x.py", "X = 1\n")
    graph = build_graph(tmp_path)

    _impacted, approximate = impacted_tests(graph, _all_test_rels(graph), ["pkg/bad.py"])
    assert approximate is True


def test_schema_v1_cache_is_rejected(tmp_path: Path) -> None:
    _write(tmp_path / "repo", "a.py", "")
    cache = tmp_path / "cache"
    expected = build_graph(tmp_path / "repo")
    cache.mkdir()
    stale = {"schema": 1, "tree_hash": expected.tree_hash, "modules": {"a": "a.py"}, "edges": {"a": []}, "unparsable": []}
    (cache / f"import-graph-{expected.tree_hash}.json").write_text(json.dumps(stale), encoding="utf-8")

    rebuilt = build_graph(tmp_path / "repo", cache_dir=cache)

    assert rebuilt == expected
    assert json.loads((cache / f"import-graph-{expected.tree_hash}.json").read_text(encoding="utf-8"))["schema"] == 2
