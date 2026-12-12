"""Optional-extra requirements for tests: ``@pytest.mark.requires_extra("repomap")``.

A test that needs an optional dependency set declares it, so a venv without that extra fails at COLLECTION with
the install command instead of failing (or silently skipping) mid-test. The single explicit opt-out is the
``STATEFRAME_TEST_SKIP_EXTRAS`` environment variable (comma-separated extra names): the marked tests are then
skipped with a reason and the terminal summary prints a warning. The release gate refuses runs where it is set.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

OPT_OUT_ENV = "STATEFRAME_TEST_SKIP_EXTRAS"
MARKER = "requires_extra"
_SRC = str(Path(__file__).resolve().parents[1] / "src")


def _repomap_modules() -> tuple[str, ...]:
    """tree-sitter plus every grammar module the product's ts_grammars adapter would import."""
    if _SRC not in sys.path:
        sys.path.insert(0, _SRC)
    from stateframe import ts_grammars

    return ("tree_sitter", *sorted({module for module, _ in ts_grammars.GRAMMARS.values()}))


# extra name -> callable returning the importable modules that the extra provides
EXTRA_MODULES = {"repomap": _repomap_modules}


def missing_modules(extra: str) -> list[str]:
    return [name for name in EXTRA_MODULES[extra]() if importlib.util.find_spec(name) is None]


def opted_out_extras(environ: dict[str, str] | None = None) -> set[str]:
    raw = (os.environ if environ is None else environ).get(OPT_OUT_ENV, "")
    names = {part.strip() for part in raw.split(",") if part.strip()}
    unknown = sorted(names - set(EXTRA_MODULES))
    if unknown:
        raise pytest.UsageError(f"{OPT_OUT_ENV} names unknown extra(s) {unknown}; known: {sorted(EXTRA_MODULES)}")
    return names


def configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", f"{MARKER}(name): needs the optional dependency extra `name` (pip install -e .[name]); "
                   f"a venv without it fails at collection unless {OPT_OUT_ENV} lists it")
    config._extras_skipped = {}


def _required_extras(item: pytest.Item) -> list[str]:
    names = []
    for mark in item.iter_markers(MARKER):
        if len(mark.args) != 1 or mark.kwargs or mark.args[0] not in EXTRA_MODULES:
            raise pytest.UsageError(
                f"{item.nodeid}: {MARKER} takes one known extra name {sorted(EXTRA_MODULES)}, got {mark.args}")
        names.append(mark.args[0])
    return names


def collect(items: list[pytest.Item], config: pytest.Config) -> None:
    wanted: dict[str, list[pytest.Item]] = {}
    for item in items:
        for extra in _required_extras(item):
            wanted.setdefault(extra, []).append(item)
    opted_out = opted_out_extras()
    config._extras_opted_out = opted_out
    for extra, marked in sorted(wanted.items()):
        missing = missing_modules(extra)
        if not missing:
            continue
        if extra not in opted_out:
            raise pytest.UsageError(
                f"{len(marked)} collected test(s) need the optional extra '{extra}' but it is not installed "
                f"(missing: {', '.join(missing)}). Install it with: pip install -e .[{extra}]  "
                f"(explicit opt-out: {OPT_OUT_ENV}={extra}).")
        reason = f"optional extra '{extra}' not installed ({OPT_OUT_ENV}); missing: {', '.join(missing)}"
        for item in marked:
            item.add_marker(pytest.mark.skip(reason=reason))
        config._extras_skipped[extra] = len(marked)


def terminal_summary(terminalreporter, config: pytest.Config) -> None:
    opted_out = getattr(config, "_extras_opted_out", None)
    if not opted_out:
        return
    skipped = getattr(config, "_extras_skipped", {})
    detail = ", ".join(f"{extra}: {skipped.get(extra, 0)} test(s) skipped" for extra in sorted(opted_out))
    terminalreporter.write_line(f"WARNING {OPT_OUT_ENV} is set ({detail}); the release gate refuses this run.",
                                yellow=True, bold=True)
