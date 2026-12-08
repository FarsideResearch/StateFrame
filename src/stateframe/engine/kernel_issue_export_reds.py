"""Treat a missing task-named export as an open red at the done gate.

The witness sandbox classifies every collect/setup error as a construction
defect, so a test that cannot import a name the product has not created yet
looks clean. When the task itself names that export and the workspace really
lacks it, the done gate must refuse instead.
"""

from __future__ import annotations

import ast
import logging
import re
from pathlib import Path

if __package__:
    from . import kernel_witness_execution
    from .kernel_issue_exports import extract_public_exports
else:
    import kernel_witness_execution
    from kernel_issue_exports import extract_public_exports

_LOGGER = logging.getLogger(__name__)
_DOTTED = r"[\w.]+"
_IMPORT_ERROR = re.compile(rf"ImportError: cannot import name '(?P<name>\w+)' from '(?P<module>{_DOTTED})'")
_MODULE_ERROR = re.compile(rf"ModuleNotFoundError: No module named '(?P<module>{_DOTTED})'")
_ATTRIBUTE_ERROR = re.compile(rf"AttributeError: module '(?P<module>{_DOTTED})' has no attribute '(?P<name>\w+)'")
_MAX_SOURCE = 2_000_000


class _Workspace:
    """Static, import-free view of the product tree's modules and top-level names."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.roots = [self.root] + ([self.root / "src"] if (self.root / "src").is_dir() else [])
        self._parsed: dict[str, frozenset[str] | None] = {}

    def module_file(self, module: str) -> Path | None:
        parts = module.split(".")
        for base in self.roots:
            for candidate in (base.joinpath(*parts).with_suffix(".py"), base.joinpath(*parts, "__init__.py")):
                if candidate.is_file() and candidate.resolve().is_relative_to(self.root):
                    return candidate
            if base.joinpath(*parts).is_dir():
                return base.joinpath(*parts)  # namespace package
        return None

    def module_exists(self, module: str) -> bool:
        return self.module_file(module) is not None

    def _names(self, module: str) -> frozenset[str] | None:
        if module not in self._parsed:
            self._parsed[module] = self._read_names(module)
        return self._parsed[module]

    def _read_names(self, module: str) -> frozenset[str] | None:
        """Top-level bindings, or None when the module cannot be read statically (wildcards, __getattr__)."""
        path = self.module_file(module)
        if path is None:
            return None
        if path.is_dir():
            return frozenset()
        try:
            if path.stat().st_size > _MAX_SOURCE:
                return None
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError, ValueError, RecursionError):
            return None
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
                if node.name == "__getattr__":
                    return None
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    if alias.name == "*":
                        return None
                    names.add((alias.asname or alias.name).partition(".")[0])
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
        return frozenset(names)

    def has_name(self, module: str, name: str) -> bool:
        names = self._names(module)
        return names is None or name in names or self.module_exists(f"{module}.{name}")

    def confirmed_missing(self, module: str, name: str) -> bool:
        """True only when the module is readable here and truly lacks the name."""
        names = self._names(module)
        return names is not None and name not in names and not self.module_exists(f"{module}.{name}")


def _missing(observation: str) -> tuple[str, str] | None:
    """Return (module, name); an empty name means the module itself is missing."""
    text = observation.removeprefix(kernel_witness_execution.CONSTRUCTION_PREFIX)
    if match := _IMPORT_ERROR.match(text):
        return match["module"], match["name"]
    if match := _ATTRIBUTE_ERROR.match(text):
        return match["module"], match["name"]
    if match := _MODULE_ERROR.match(text):
        return match["module"], ""
    return None


def missing_exports(runtime: object, task_text: str | None) -> list[str]:
    """Facts naming task-promised exports that current construction defects cannot import."""
    if not isinstance(task_text, str) or not task_text.strip():
        return []
    witness = kernel_witness_execution
    verdicts = [row for row in witness.current_verdicts(runtime) if witness.is_construction_defect(row)]
    if not verdicts or not witness.reds_are_current(runtime):
        return []
    root = getattr(getattr(runtime, "owner", None), "root", None) or getattr(runtime, "root", None)
    if root is None:
        return []
    workspace = _Workspace(Path(root))
    try:
        named = extract_public_exports(
            task_text, workspace.module_exists, lambda: "", workspace.has_name,
        )
    except (ValueError, RecursionError):  # extraction is advisory
        _LOGGER.warning("Issue export extraction failed")
        return []
    exports = {(module, symbol) for module, symbol in named if symbol}
    modules = {module for module, _ in named}
    facts: dict[str, None] = {}
    for verdict in verdicts:
        missing = _missing(verdict.observation)
        if missing is None:
            continue
        module, name = missing
        named_export = (module, name) in exports and workspace.confirmed_missing(module, name)
        named_module = f"{module}.{name}" in modules and not workspace.module_exists(f"{module}.{name}")
        if name and (named_export or named_module):
            facts[f"{module} does not export {name} (named in the task)"] = None
            # Python reports only the first missing name of an import; list the
            # module's other task-named exports that are also absent.
            for other_module, other in sorted(exports):
                if other_module == module and workspace.confirmed_missing(module, other):
                    facts[f"{module} does not export {other} (named in the task)"] = None
        elif not name and module in modules and not workspace.module_exists(module):
            parent, _, leaf = module.rpartition(".")
            facts[f"{parent} does not export {leaf} (named in the task)" if parent
                  else f"{module} is not importable (named in the task)"] = None
    return list(facts)
