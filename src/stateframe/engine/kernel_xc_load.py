"""Project ship-tree import failures and check clean modules for static defects.

UnknownAttribute reuses chains.seam_violations' inherited class-surface
resolver, with lexical receiver bindings and dynamic-class abstention.

An otherwise undefined name in a try body is silent when a handler explicitly
catches NameError or the name may be bound by an import or dynamic namespace.
Broad handlers get the swallow wording if none re-raises the exception.
Other undefined reads get the normal wording. An incomplete check produces an
XC_ERROR for the delivery hook to journal as xc_check_error, never a pass.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import io
import os
import re
import stat
import time
import tokenize
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from subprocess import TimeoutExpired

if __package__:
    from .chains import class_attribute_surface
    from .kernel_mg_red_owner import _product_path as _owner_path
    from .kernel_mg_red_owner import _scope as _owner_symbol
    from .kernel_mg_runnable_probe import (
        _import_roots,
        _Imports,
        _module_parts,
        _product_path,
    )
    from .kernel_planned_artifacts import PythonResolver, Resolution
    from .kernel_ship_tree_smoke import ShipTreeSmokeResult, local_import_shadows
    from .kernel_xc_deliver import _relative_paths
else:
    from chains import class_attribute_surface
    from kernel_mg_red_owner import _product_path as _owner_path
    from kernel_mg_red_owner import _scope as _owner_symbol
    from kernel_mg_runnable_probe import (
        _import_roots,
        _Imports,
        _module_parts,
        _product_path,
    )
    from kernel_planned_artifacts import PythonResolver, Resolution
    from kernel_ship_tree_smoke import ShipTreeSmokeResult, local_import_shadows
    from kernel_xc_deliver import _relative_paths

SWITCH = "STATEFRAME_XC_LOAD"
_WALL_SECONDS = 20
_SOURCE_BYTES = 1 << 20
_TEST_PARTS = {"__tests__", "_witness", "backups", "spec", "specs", "conftest"}
_NORMALIZE = re.compile(r"0x[0-9a-f]+|\d+", re.IGNORECASE)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_IMPLICIT = frozenset(dir(builtins)) | {
    "__file__", "__cached__", "__name__", "__package__", "__loader__", "__spec__",
    "__builtins__", "__annotations__", "__annotate__", "__doc__", "__class__",
}
_DYNAMIC_CALLS = {
    "getattr", "hasattr", "setattr", "delattr", "__getattr__", "__getattribute__", "__setattr__", "__delattr__",
}
_DYNAMIC_MUTATIONS = {"setattr", "delattr", "__setattr__", "__delattr__"}
_DYNAMIC_CLASS = {
    "__getattr__", "__getattribute__", "__setattr__", "__delattr__", "__new__", "__init_subclass__",
    "__class__", "__dict__",
}
_CLASS_DECORATORS = {("dataclasses", "dataclass"), ("functools", "total_ordering")}
_METHOD_DECORATORS = {("builtins", name) for name in ("classmethod", "staticmethod", "property")}
_NAMED_TUPLE_ATTRS = set(dir(tuple)) | {
    "_fields", "_field_defaults", "_make", "_asdict", "_replace", "__match_args__",
}
_ERROR = re.compile(r"^([\w.]+):\s?(.*)$", re.DOTALL)
_FRAME = re.compile(r'^\s*File "([^"\n]+)", line (\d+)', re.MULTILINE)
_SYNTAX_LOCATION = re.compile(r"\(([^()]+), line (\d+)\)$")
_MISSING_NAME = re.compile(r"cannot import name '([\w]+)' from '(.*?)'")
_MISSING_MODULE = re.compile(r"No module named '([\w.]+)'")
_RESOLVER_EXPORTS = re.compile(r"module ([\w.]+) lacks exports (\[.*\])")


class _LocalImportResolver(PythonResolver):
    def _external_importable(self, module: str) -> bool:
        # The engine interpreter has no authority over product dependencies.
        # find_spec on a dotted name can also import its parent.
        return True

    def module_path(self, module: str) -> Path | None:
        path = super().module_path(module)
        return path if path is not None and _product(self.root, str(path)) is not None else None


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Read the opt-in switch, defaulting to off."""
    source = os.environ if environ is None else environ
    return source.get(SWITCH, "off").strip().lower() in {"on", "1", "true"}


def _product(root: Path, value: str) -> Path | None:
    path = _product_path(root, value)
    if path is None or not _owner_path(path):
        return None
    if any(part.lower() in _TEST_PARTS or part.lower().startswith("test_")
           or part.lower().endswith("_test") for part in path.with_suffix("").parts):
        return None
    try:
        return path if stat.S_ISREG((root / path).stat().st_mode) else None
    except (FileNotFoundError, NotADirectoryError):
        return None


def _error(reason: str) -> dict:
    return {"check": "load", "kind": "XC_ERROR", "reason": reason}


def _record(path: Path, source: _Source, line: int, kind: str, selector: str, observed: str) -> dict:
    module = path.as_posix()
    symbol = _owner_symbol(source.tree, line) if source.tree is not None else ""
    observed = observed[:240]
    normalized = _NORMALIZE.sub("", observed)
    signature = hashlib.sha256(
        f"load|{kind}|{module}|{symbol}|{normalized}".encode("utf-8", errors="surrogatepass")
    ).hexdigest()
    start = max(0, line - 3)
    return {
        "check": "load", "kind": kind, "module": module, "symbol": symbol, "line": line,
        "selector": selector, "observed": observed, "span": "".join(source.lines[start:start + 6]),
        "signature": signature,
    }


@dataclass
class _Source:
    path: Path
    lines: list[str]
    tree: ast.Module | None
    index: _Bindings | None = None


@dataclass(eq=False)
class _Scope:
    node: ast.AST
    source: _Source
    parent: _Scope | None
    bindings: dict[str, list[ast.AST]] = field(default_factory=dict)
    globals: set[str] = field(default_factory=set)
    nonlocals: set[str] = field(default_factory=set)
    direct: set[ast.stmt] = field(default_factory=set)
    children: list[_Scope] = field(default_factory=list)
    attributes: list[ast.Attribute] = field(default_factory=list)
    loads: list[ast.Name] = field(default_factory=list)
    calls: list[ast.Call] = field(default_factory=list)
    uncertain: bool = False

    def bind(self, name: str, node: ast.AST) -> None:
        self.bindings.setdefault(name, []).append(node)

    def lookup(self, name: str, *, skip_class: bool = False) -> tuple[_Scope, list[ast.AST]] | None:
        if not skip_class or not isinstance(self.node, ast.ClassDef):
            if self.parent is not None and name in self.globals:
                return self.source.index.module.lookup(name) if self.source.index else None
            if name not in self.nonlocals and name in self.bindings:
                return self, self.bindings[name]
        return self.parent.lookup(name, skip_class=True) if self.parent is not None else None


def _spelling(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _is_patch(call: ast.Call) -> bool:
    func = call.func
    return (_spelling(func) == "patch"
            or (isinstance(func, ast.Attribute) and func.attr == "object" and _spelling(func.value) == "patch"))


_INERT_ANNOTATION_NAMES = frozenset({
    "bool", "bytes", "complex", "dict", "float", "frozenset", "int", "list", "object", "set", "str", "tuple", "type",
})


def _inert_annotation(node: ast.expr, import_bound: set[str]) -> bool:
    """Whether evaluating an annotation can only read names that are certainly bound.

    Allowed: constants, builtin type names, names bound by imports that already ran,
    attribute chains and subscripts on those (``typing.Final[str]``), tuples and
    ``X | Y`` unions of the same. Anything else (calls, unknown names) is uncertain.
    """
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Name):
        return node.id in _INERT_ANNOTATION_NAMES or node.id in import_bound
    if isinstance(node, ast.Attribute):
        return _inert_annotation(node.value, import_bound)
    if isinstance(node, ast.Subscript):
        return _inert_annotation(node.value, import_bound) and _inert_annotation(node.slice, import_bound)
    if isinstance(node, ast.Tuple):
        return all(_inert_annotation(element, import_bound) for element in node.elts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _inert_annotation(node.left, import_bound) and _inert_annotation(node.right, import_bound)
    return False


def _package(path: Path) -> tuple[str, ...]:
    parts = _module_parts(path)
    return parts if path.name == "__init__.py" else parts[:-1]


def _from_module(node: ast.ImportFrom, path: Path) -> tuple[str, ...] | None:
    parts = tuple(node.module.split(".")) if node.module else ()
    if not node.level:
        return parts
    package = _package(path)
    return (*package[:len(package) - node.level + 1], *parts) if node.level <= len(package) else None


class _Bindings(ast.NodeVisitor):
    """Index Python lexical bindings and the sites that can depend on them."""

    def __init__(self, source: _Source) -> None:
        assert source.tree is not None
        self.module = _Scope(source.tree, source, None, direct=set(source.tree.body))
        self.scope = self.module
        self.scopes: dict[ast.AST, _Scope] = {source.tree: self.module}
        self.dynamic_aliases = set(_DYNAMIC_CALLS)
        self.mutation_aliases = {name: name for name in _DYNAMIC_MUTATIONS}
        self.patch_aliases = {"patch"}
        self.parents = {child: node for node in ast.walk(source.tree) for child in ast.iter_child_nodes(node)}
        self.visit(source.tree)
        for scope in self.scopes.values():
            for name in scope.globals & scope.bindings.keys():
                self.module.bindings.setdefault(name, []).extend(scope.bindings[name])
            for name in scope.nonlocals & scope.bindings.keys():
                if (outer := scope.lookup(name)) is not None:
                    outer[1].extend(scope.bindings[name])
        if {"__builtins__", "__path__"} & self.module.bindings.keys():
            self.module.uncertain = True

    def _body(self, node: ast.AST, body: Sequence[ast.stmt] = ()) -> None:
        outer = self.scope
        scope = self.scope = _Scope(node, self.module.source, outer, direct=set(body))
        outer.children.append(scope)
        self.scopes[node] = scope
        for param in getattr(node, "type_params", ()):
            scope.bind(param.name, param)
        if isinstance(node, (*_FUNCTIONS, ast.Lambda)):
            args = node.args
            parameters = [*args.posonlyargs, *args.args, *args.kwonlyargs]
            parameters.extend(arg for arg in (args.vararg, args.kwarg) if arg is not None)
            for arg in parameters:
                scope.bind(arg.arg, arg)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        outer = self.scope
        outer.bind(node.name, node)
        for expr in (*node.decorator_list, *node.args.defaults, *node.args.kw_defaults):
            if expr is not None:
                self.visit(expr)
        self._body(node, node.body)
        for stmt in node.body:
            self.visit(stmt)
        self.scope = outer

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        outer = self.scope
        outer.bind(node.name, node)
        for expr in (*node.decorator_list, *node.keywords):
            self.visit(expr)
        if not getattr(node, "type_params", ()):
            for base in node.bases:
                self.visit(base)
        self._body(node, node.body)
        for stmt in node.body:
            self.visit(stmt)
        self.scope = outer

    def visit_Lambda(self, node: ast.Lambda) -> None:
        outer = self.scope
        for expr in (*node.args.defaults, *node.args.kw_defaults):
            if expr is not None:
                self.visit(expr)
        self._body(node)
        self.visit(node.body)
        self.scope = outer

    def visit_ListComp(self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> None:
        outer = self.scope
        first, *remaining = node.generators
        self.visit(first.iter)
        self._body(node)
        self.visit(first.target)
        for condition in first.ifs:
            self.visit(condition)
        for generator in remaining:
            self.visit(generator)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)
        self.scope = outer

    visit_SetComp = visit_DictComp = visit_GeneratorExp = visit_ListComp

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        scope = self.scope
        while isinstance(scope.node, _COMPREHENSIONS) and scope.parent is not None:
            scope = scope.parent
        if isinstance(node.target, ast.Name):
            scope.bind(node.target.id, node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self.scope.loads.append(node)
        else:
            self.scope.bind(node.id, node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        # Annotations can be postponed or evaluated in a separate type scope.
        self.visit(node.target)
        if node.value is not None:
            self.visit(node.value)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.scope.bind(target.id, node)
            else:
                self.visit(target)
        self.visit(node.value)

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        # PEP 695 aliases are lazy, with their own type parameter scope.
        self.visit(node.name)

    def visit_Import(self, node: ast.Import | ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == "*" or (isinstance(node, ast.ImportFrom) and node.module == "builtins"
                                     and alias.name in {"exec", "globals", "locals", "vars"}):
                self.module.uncertain = True
            if alias.name != "*":
                self.scope.bind(alias.asname or alias.name.split(".")[0], node)
            if isinstance(node, ast.ImportFrom) and alias.asname:
                if node.module == "builtins" and alias.name in _DYNAMIC_CALLS:
                    self.dynamic_aliases.add(alias.asname)
                    if alias.name in _DYNAMIC_MUTATIONS:
                        self.mutation_aliases[alias.asname] = alias.name
                if node.module in {"mock", "unittest.mock"} and alias.name == "patch":
                    self.patch_aliases.add(alias.asname)

    visit_ImportFrom = visit_Import

    def visit_Global(self, node: ast.Global) -> None:
        self.scope.globals.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.scope.nonlocals.update(node.names)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.scope.bind(node.name, node)
        self.generic_visit(node)

    def visit_MatchAs(self, node: ast.MatchAs | ast.MatchStar) -> None:
        if node.name:
            self.scope.bind(node.name, node)
        self.generic_visit(node)

    visit_MatchStar = visit_MatchAs

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        if node.rest:
            self.scope.bind(node.rest, node)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.scope.attributes.append(node)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        self.scope.calls.append(node)
        operation = _spelling(node.func)
        if operation in {"exec", "globals", "locals", "vars"}:
            self.module.uncertain = True
        self.generic_visit(node)

    def dynamic_call(self, node: ast.Call) -> bool:
        return _spelling(node.func) in self.dynamic_aliases

    def patch_call(self, node: ast.Call) -> bool:
        return _is_patch(node) or _spelling(node.func) in self.patch_aliases


class _Repo:
    """Resolve ordinary Python modules and class bindings without executing them."""

    def __init__(self, root: Path, path: Path, deadline: float) -> None:
        self.root = root
        self.roots = _import_roots(path)
        self.deadline = deadline
        self.sources: dict[Path, _Source | None] = {}
        self.locations: dict[tuple[str, ...], tuple[Path | None, tuple[Path, ...]]] = {}
        self.members: dict[_Scope, set[str] | None] = {}
        self.instance_types: dict[_Scope, dict[str, _Scope]] = {}
        self.opaque_classes: set[_Scope] = set()
        self.imports: dict[Path, set[Path]] = {}

    def source(self, path: Path) -> _Source | None:
        if path not in self.sources:
            self.sources[path] = self._read(path)
        return self.sources[path]

    def _read(self, path: Path) -> _Source | None:
        self.check_time()
        try:
            with (self.root / path).open("rb") as handle:
                raw = handle.read(_SOURCE_BYTES + 1)
            if len(raw) > _SOURCE_BYTES:
                return None
            encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
            lines = io.StringIO(raw.decode(encoding), newline="").readlines()
        except (SyntaxError, UnicodeError, LookupError):
            return None
        try:
            tree = ast.parse(raw, filename=path.as_posix())
        except (SyntaxError, ValueError):
            tree = None
        return _Source(path, lines, tree)

    def check_time(self) -> None:
        if time.monotonic() >= self.deadline:
            raise TimeoutError

    def index(self, path: Path) -> _Bindings | None:
        source = self.source(path)
        if source is None or source.tree is None:
            return None
        if source.index is None:
            source.index = _Bindings(source)
        return source.index

    def location(self, parts: tuple[str, ...]) -> tuple[Path | None, tuple[Path, ...]]:
        if not parts:
            return None, self.roots
        if parts not in self.locations:
            _, bases = self.location(parts[:-1])
            namespaces = []
            for base in bases:
                stem = base / parts[-1]
                init = stem / "__init__.py"
                if (self.root / init).is_file():
                    known = _product(self.root, init.as_posix())
                    result = (known, (stem,)) if known is not None else (None, ())
                    break
                module = stem.with_suffix(".py")
                if (self.root / module).is_file():
                    result = _product(self.root, module.as_posix()), ()
                    break
                if (self.root / stem).is_dir() and (self.root / stem).resolve() == self.root / stem:
                    namespaces.append(stem)
            else:
                result = None, tuple(namespaces)
            self.locations[parts] = result
        return self.locations[parts]

    def load_imports(self, path: Path, blocked: set[Path]) -> set[Path]:
        """Follow imports through inert setup until an uncertain statement or a failed import."""
        if path in self.imports:
            return self.imports[path]
        visited: set[Path] = set()
        pending = [path]
        while pending:
            self.check_time()
            current = pending.pop()
            if current in visited:
                continue
            visited.add(current)
            pending.extend(self._leading_imports(current, blocked))
        self.imports[path] = visited - {path}
        return self.imports[path]

    def _leading_imports(self, path: Path, blocked: set[Path]) -> Iterator[Path]:
        source = self.source(path)
        if source is None or source.tree is None:
            return
        package = _package(path)
        literal_bindings: set[str] = set()
        annotations_rebound = False
        # Names bound by imports that already ran: an annotation built only from
        # them (typing.Final[str], Optional[int], int | None) evaluates safely.
        import_bound: set[str] = set()
        postponed = any(
            isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__"
            and any(alias.name == "annotations" for alias in stmt.names)
            for stmt in source.tree.body
        )
        for stmt in source.tree.body:
            if isinstance(stmt, ast.Pass) or (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)):
                continue
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and isinstance(stmt.value, ast.Constant):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                target_names = [target.id for target in targets if isinstance(target, ast.Name)]
                if len(target_names) != len(targets) or {
                    "__builtins__", "__getattr__", "__name__", "__package__", "__path__", "__spec__",
                }.intersection(target_names):
                    return
                rebinds_annotations = "__annotations__" in target_names
                if isinstance(stmt, ast.AnnAssign):
                    # On interpreters with eager annotations, both evaluating the
                    # annotation and storing it must be safe to reach the import.
                    inert = postponed or _inert_annotation(stmt.annotation, import_bound)
                    if annotations_rebound or rebinds_annotations or not inert:
                        return
                annotations_rebound |= rebinds_annotations
                literal_bindings.update(target_names)
                continue
            if isinstance(stmt, ast.Import):
                names = [tuple(alias.name.split(".")) for alias in stmt.names]
            elif isinstance(stmt, ast.ImportFrom) and (parts := _from_module(stmt, path)) is not None:
                # Importing from the package under initialization reads a
                # bound attribute before trying the identically named child.
                bound = literal_bindings if path.name == "__init__.py" and parts == package else ()
                names = [parts]
                names.extend((*parts, alias.name) for alias in stmt.names if alias.name != "*" and alias.name not in bound)
            else:
                return
            annotations_rebound |= any(
                (alias.asname or alias.name.partition(".")[0]) in {"*", "__annotations__", "__builtins__"}
                for alias in stmt.names
            )
            import_bound.update(
                alias.asname or alias.name.partition(".")[0] for alias in stmt.names if alias.name != "*"
            )
            for parts in names:
                for size in range(1, len(parts) + 1):
                    prefix = parts[:size]
                    if prefix == package[:size]:
                        # The enclosing package is already initializing when
                        # this body runs. It is not an explicit dependency.
                        continue
                    provider = self.location(prefix)[0]
                    if provider is not None:
                        yield provider
                        if provider in blocked:
                            return

    def reference(self, expr: ast.AST, scope: _Scope,
                  active: frozenset[tuple[_Scope, str]] = frozenset()) -> _Scope | tuple[str, ...] | None:
        if isinstance(expr, ast.Name):
            known = scope.lookup(expr.id)
            if known is not None:
                return self._binding(*known, expr.id, active)
            return ("builtins", expr.id) if expr.id in _IMPLICIT else None
        if isinstance(expr, ast.Attribute):
            owner = self.reference(expr.value, scope, active)
            if isinstance(owner, _Scope):
                return self._binding(owner, owner.bindings.get(expr.attr, []), expr.attr, active)
            if isinstance(owner, tuple):
                return self._export(owner, expr.attr, active)
        return None

    def _binding(self, scope: _Scope, sites: list[ast.AST], name: str,
                 active: frozenset[tuple[_Scope, str]]) -> _Scope | tuple[str, ...] | None:
        if len(sites) != 1 or sites[0] not in scope.direct or (scope, name) in active:
            return None
        if scope.source.index is None or scope.source.index.module.uncertain:
            return None
        node = sites[0]
        if isinstance(node, ast.ClassDef):
            return scope.source.index.scopes[node]
        if isinstance(node, ast.Assign) and isinstance(scope.node, ast.Module):
            return self.reference(node.value, scope, active | {(scope, name)})
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = tuple(alias.name.split("."))
                if alias.asname == name:
                    return parts
                if not alias.asname and parts[0] == name:
                    return parts[:1]
        if isinstance(node, ast.ImportFrom):
            parts = _from_module(node, scope.source.path)
            if parts is None:
                return None
            for alias in node.names:
                if (alias.asname or alias.name) == name:
                    return self._export(parts, alias.name, active | {(scope, name)})
        return None

    def _export(self, parts: tuple[str, ...], name: str,
                active: frozenset[tuple[_Scope, str]]) -> _Scope | tuple[str, ...] | None:
        path, package = self.location(parts)
        if path is not None:
            index = self.index(path)
            if index is None or index.module.uncertain or "__getattr__" in index.module.bindings:
                return None
            if name in index.module.bindings:
                return self._binding(index.module, index.module.bindings[name], name, active)
        qualified = (*parts, name)
        if path is None and not package:
            return qualified  # External references are never treated as product classes.
        child, namespace = self.location(qualified)
        return qualified if child is not None or namespace else None

    def class_members(self, cls: _Scope) -> set[str] | None:
        if cls not in self.members:
            self.members[cls] = class_attribute_surface(cls, self._direct_class_surface)
        return self.members[cls]

    def instance_type(self, cls: _Scope, attr: str) -> _Scope | None:
        if cls not in self.instance_types:
            self.instance_types[cls] = _instance_types(self, cls)
        return self.instance_types[cls].get(attr)

    def _direct_class_surface(self, cls: _Scope | tuple[str, ...] | None) -> tuple[
        set[str], Sequence[_Scope | tuple[str, ...] | None],
    ] | None:
        self.check_time()
        if not isinstance(cls, _Scope):
            members = _stdlib_members(cls)
            return (members, ()) if members is not None else None
        node, parent = cls.node, cls.parent
        if (not isinstance(node, ast.ClassDef) or parent is None or cls.source.index is None
                or cls in self.opaque_classes or node.keywords or _DYNAMIC_CLASS.intersection(cls.bindings)):
            return None
        decorators = [self.reference(dec.func if isinstance(dec, ast.Call) else dec, parent)
                      for dec in node.decorator_list]
        if any(decorator not in _CLASS_DECORATORS for decorator in decorators):
            return None
        members = set(cls.bindings) | set(dir(object)) | set(dir(type)) | {"__weakref__"}
        if ("dataclasses", "dataclass") in decorators:
            members.update({"__dataclass_fields__", "__dataclass_params__", "__match_args__"})
        for stmt in node.body:
            if isinstance(stmt, (*_FUNCTIONS, ast.ClassDef, ast.Pass)):
                continue
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                continue
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                if any(not isinstance(target, ast.Name) for target in targets):
                    return None
                if any(target.id == "__slots__" for target in targets):
                    slots = _slots(stmt.value)
                    if slots is None:
                        return None
                    members.update(slots)
                elif not self._class_value(stmt.value, cls):
                    return None
                continue
            # An arbitrary class-body statement can inject a descriptor or mutate its namespace.
            return None
        for child in ast.walk(node):
            if isinstance(child, ast.Call) and (cls.source.index.dynamic_call(child)
                                                or cls.source.index.patch_call(child)):
                return None
            if isinstance(child, ast.Attribute) and (child.attr == "__dict__" or (
                isinstance(child.ctx, (ast.Store, ast.Del)) and child.attr in _DYNAMIC_CLASS
            )):
                return None
        for method in (stmt for stmt in node.body if isinstance(stmt, _FUNCTIONS)):
            decorators = [self.reference(decorator, cls) for decorator in method.decorator_list]
            for decorator, reference in zip(method.decorator_list, decorators, strict=True):
                if reference in _METHOD_DECORATORS:
                    continue
                if not (isinstance(decorator, ast.Attribute) and decorator.attr in {"setter", "getter", "deleter"}
                        and isinstance(decorator.value, ast.Name) and decorator.value.id == method.name):
                    return None
            receiver = _receiver(method)
            if receiver is not None and ("builtins", "staticmethod") not in decorators:
                members.update(child.attr for child in ast.walk(method)
                               if isinstance(child, ast.Attribute) and isinstance(child.ctx, ast.Store)
                               and isinstance(child.value, ast.Name) and child.value.id == receiver.arg)
        return members, tuple(self.reference(expr, parent) for expr in node.bases)

    def _class_value(self, value: ast.AST | None, cls: _Scope) -> bool:
        if value is None:
            return True
        if isinstance(value, ast.Call):
            reference = self.reference(value.func, cls)
            if reference == ("logging", "getLogger"):
                arguments = (*value.args, *(keyword.value for keyword in value.keywords))
                return all(isinstance(arg, ast.Constant) or (isinstance(arg, ast.Name) and arg.id == "__name__")
                           for arg in arguments)
            return reference == ("dataclasses", "field")
        try:
            ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return False
        return True


def _slots(value: ast.AST | None) -> set[str] | None:
    if value is None:
        return None
    try:
        literal = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return None
    if isinstance(literal, str):
        return {literal}
    if isinstance(literal, (list, tuple, set, dict)) and all(isinstance(item, str) for item in literal):
        return set(literal)
    return None


def _stdlib_members(reference: tuple[str, ...] | None) -> set[str] | None:
    if reference == ("typing", "NamedTuple"):
        return _NAMED_TUPLE_ATTRS
    if reference == ("enum", "Enum"):
        return set(dir(Enum)) | set(vars(Enum)) | set(dir(type(Enum))) | {"name", "value", "__members__"}
    if reference is not None and reference[:1] == ("builtins",) and len(reference) == 2:
        value = getattr(builtins, reference[1], None)
        if value is object or (isinstance(value, type) and issubclass(value, BaseException)):
            return set(dir(value))
    return None


def _receiver(node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.arg | None:
    args = (*node.args.posonlyargs, *node.args.args)
    return args[0] if args else None


def _has_default(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, arg: ast.arg) -> bool:
    args = (*node.args.posonlyargs, *node.args.args)
    if arg in args[len(args) - len(node.args.defaults):]:
        return True
    return any(param is arg and default is not None
               for param, default in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True))


def _annotation_class(repo: _Repo, scope: _Scope, annotation: ast.expr | None) -> _Scope | None:
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            annotation = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return None
        index = scope.source.index
        assert index is not None
        scope = index.module
    ref = repo.reference(annotation, scope) if annotation is not None else None
    return ref if isinstance(ref, _Scope) else None


def _parameter_class(repo: _Repo, owner: _Scope, arg: ast.arg) -> _Scope | None:
    node = owner.node
    if (not isinstance(node, (*_FUNCTIONS, ast.Lambda)) or arg in (node.args.vararg, node.args.kwarg)
            or _has_default(node, arg)):
        return None
    return _annotation_class(repo, owner.parent or owner, arg.annotation)


def _instance_receiver(repo: _Repo, scope: _Scope, target: ast.AST) -> tuple[_Scope, _Scope, bool] | None:
    if not isinstance(target, ast.Name) or (binding := scope.lookup(target.id)) is None:
        return None
    method, sites = binding
    cls = method.parent
    if (cls is None or not isinstance(cls.node, ast.ClassDef) or method.node not in cls.direct
            or not isinstance(method.node, _FUNCTIONS)):
        return None
    receiver = _receiver(method.node)
    if receiver not in sites:
        return None
    decorators = [repo.reference(dec, cls) for dec in method.node.decorator_list]
    if ("builtins", "staticmethod") in decorators:
        return None
    return cls, method, sites == [receiver] and ("builtins", "classmethod") not in decorators


def _assigned_class(repo: _Repo, scope: _Scope, stmt: ast.AST | None, *, declaration: bool) -> _Scope | None:
    if isinstance(stmt, ast.AnnAssign):
        index = scope.source.index
        assert index is not None
        annotation_scope = scope if isinstance(scope.node, ast.ClassDef) else index.module
        annotated = _annotation_class(repo, annotation_scope, stmt.annotation)
        if stmt.value is None:
            return annotated if declaration else None
        if annotated is None:
            return None
    elif isinstance(stmt, ast.Assign):
        annotated = None
    else:
        return None
    value = stmt.value
    if isinstance(value, ast.Call):
        ref = repo.reference(value.func, scope)
        inferred = ref if isinstance(ref, _Scope) else None
    elif isinstance(value, ast.Name) and (binding := scope.lookup(value.id)) is not None:
        owner, sites = binding
        inferred = (_parameter_class(repo, owner, sites[0])
                    if len(sites) == 1 and isinstance(sites[0], ast.arg) else None)
    else:
        inferred = None
    return inferred if annotated is None or annotated is inferred else None


def _instance_types(repo: _Repo, cls: _Scope) -> dict[str, _Scope]:
    """Only one agreed product type survives across declarations and writes."""
    index = cls.source.index
    assert index is not None
    evidence: dict[str, set[_Scope | None]] = {}
    for name, sites in cls.bindings.items():
        for site in sites:
            stmt = index.parents.get(site)
            annotated = (_assigned_class(repo, cls, stmt, declaration=True)
                         if isinstance(stmt, ast.AnnAssign) and stmt in cls.direct else None)
            evidence.setdefault(name, set()).add(annotated)
    pending = list(cls.children)
    while pending:
        repo.check_time()
        scope = pending.pop()
        pending.extend(scope.children)
        for attr in scope.attributes:
            if not isinstance(attr.ctx, (ast.Store, ast.Del)):
                continue
            receiver = _instance_receiver(repo, scope, attr.value)
            if receiver is None or receiver[0] is not cls:
                continue
            _, method, stable = receiver
            stmt = index.parents.get(attr)
            declared_in_init = isinstance(method.node, _FUNCTIONS) and method.node.name == "__init__"
            assigned = _assigned_class(repo, scope, stmt, declaration=declared_in_init) if stable else None
            evidence.setdefault(attr.attr, set()).add(assigned)
    return {attr: target for attr, types in evidence.items()
            if len(types) == 1 and (target := next(iter(types))) is not None}


def _target_class(repo: _Repo, scope: _Scope, target: ast.AST, *, check_owner: bool = True) -> _Scope | None:
    if isinstance(target, ast.Attribute):
        receiver = _instance_receiver(repo, scope, target.value)
        if receiver is not None:
            cls, _, stable = receiver
            if stable and (not check_owner or repo.class_members(cls) is not None):
                return repo.instance_type(cls, target.attr)
            return None
    if isinstance(target, ast.Name):
        binding = scope.lookup(target.id)
        if binding is not None:
            owner, sites = binding
            node = owner.node
            if len(sites) == 1 and isinstance(sites[0], ast.arg) and isinstance(node, (*_FUNCTIONS, ast.Lambda)):
                arg = sites[0]
                cls = owner.parent
                if (cls is not None and isinstance(cls.node, ast.ClassDef) and node in cls.direct
                        and isinstance(node, _FUNCTIONS) and _receiver(node) is arg
                        and all(repo.reference(dec, cls) != ("builtins", "staticmethod")
                                for dec in node.decorator_list)):
                    return cls
                return _parameter_class(repo, owner, arg)
    ref = repo.reference(target, scope)
    return ref if isinstance(ref, _Scope) else None


def _mutated_classes(repo: _Repo, index: _Bindings, replaced_fields: set[tuple[_Scope, str]]) -> set[_Scope]:
    uncertain_types: set[_Scope] = set()
    for scope in index.scopes.values():
        repo.check_time()
        for node in scope.attributes:
            if isinstance(node.ctx, (ast.Store, ast.Del)) or node.attr == "__dict__":
                target = _target_class(repo, scope, node.value, check_owner=False)
                if target is not None:
                    receiver = _instance_receiver(repo, scope, node.value)
                    own_write = (isinstance(node.ctx, (ast.Store, ast.Del)) and receiver is not None
                                 and receiver[0] is target and receiver[2])
                    known_instance_write = not own_write and (
                        isinstance(node.ctx, ast.Store) and node.attr not in _DYNAMIC_CLASS
                        and (receiver is None or receiver[2])
                        and not isinstance(repo.reference(node.value, scope), _Scope)
                        and node.attr in (repo.class_members(target) or ())
                    )
                    if known_instance_write:
                        if repo.instance_type(target, node.attr) is not None:
                            replaced_fields.add((target, node.attr))
                    elif not own_write:
                        uncertain_types.add(target)
                if isinstance(node.ctx, (ast.Store, ast.Del)):
                    binding = repo.reference(node, scope)
                    if isinstance(binding, _Scope):
                        uncertain_types.add(binding)
        for call in scope.calls:
            if index.dynamic_call(call) and call.args:
                if _spelling(call.func) in index.mutation_aliases:
                    target = _target_class(repo, scope, call.args[0], check_owner=False)
                    if target is not None:
                        uncertain_types.add(target)
                ref = repo.reference(call.args[0], scope)
                if isinstance(ref, _Scope):
                    uncertain_types.add(ref)
                elif isinstance(ref, tuple) and len(call.args) > 1:
                    attr = call.args[1]
                    if isinstance(attr, ast.Constant) and isinstance(attr.value, str):
                        binding = repo._export(ref, attr.value, frozenset())
                        if isinstance(binding, _Scope):
                            uncertain_types.add(binding)
    return uncertain_types


def _try_body_handlers(index: _Bindings, node: ast.AST) -> Iterator[ast.ExceptHandler]:
    parent = index.parents.get(node)
    while parent is not None and not isinstance(parent, (*_FUNCTIONS, ast.Lambda, ast.ClassDef)):
        if isinstance(parent, (ast.Try, ast.TryStar)) and node in parent.body:
            yield from parent.handlers
        node, parent = parent, index.parents.get(parent)


def _handler_types(handler: ast.ExceptHandler) -> set[str]:
    if handler.type is None:
        return set()
    types = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return {_spelling(expr) for expr in types}


def _guarded(index: _Bindings, node: ast.AST, exceptions: set[str]) -> bool:
    catch_types = exceptions | {"BaseException", "Exception"}
    return any(handler.type is None or _handler_types(handler) & catch_types
               for handler in _try_body_handlers(index, node))


def _reraises(handler: ast.ExceptHandler) -> bool:
    stack: list[tuple[ast.AST, bool]] = [(stmt, True) for stmt in handler.body]
    while stack:
        node, original_exception = stack.pop()
        if isinstance(node, ast.Raise):
            if node.exc is None and original_exception:
                return True
            if isinstance(node.exc, ast.Name) and node.exc.id == handler.name:
                return True
        if not isinstance(node, (*_FUNCTIONS, ast.Lambda, ast.ClassDef)):
            # A bare raise in an inner except concerns its own exception.
            original_exception = original_exception and not isinstance(node, ast.ExceptHandler)
            stack.extend((child, original_exception) for child in ast.iter_child_nodes(node))
    return False


def _undefined_observation(index: _Bindings, node: ast.Name) -> str | None:
    broad_handlers = []
    for handler in _try_body_handlers(index, node):
        types = _handler_types(handler)
        if "NameError" in types:
            return None
        if handler.type is None or types & {"BaseException", "Exception"}:
            broad_handlers.append(handler)
    if broad_handlers and not any(_reraises(handler) for handler in broad_handlers):
        return f"name {node.id!r} is undefined; the surrounding except swallows the NameError"
    return f"name {node.id!r} is not defined"


def _injected_names(repo: _Repo, index: _Bindings) -> set[str]:
    # A setter's target could be this module. Limit abstention to the names
    # it can introduce without changing attribute analysis.
    names: set[str] = set()
    for scope in index.scopes.values():
        repo.check_time()
        for call in scope.calls:
            operation = index.mutation_aliases.get(_spelling(call.func))
            if operation == "__setattr__" and isinstance(call.func, ast.Attribute) and len(call.args) == 2:
                target, name = call.func.value, call.args[0]
            elif operation in {"setattr", "__setattr__"} and len(call.args) >= 2:
                target, name = call.args[:2]
            else:
                continue
            if (isinstance(name, ast.Constant) and isinstance(name.value, str)
                    and _target_class(repo, scope, target) is None):
                names.add(name.value)
    return names


def _static(repo: _Repo, path: Path, implicit: set[str]) -> list[dict]:
    index = repo.index(path)
    source = repo.source(path)
    if index is None or source is None or index.module.uncertain:
        return []
    results = []
    seen_attributes: set[tuple[int, _Scope, str]] = set()
    patched = any(index.patch_call(call) for scope in index.scopes.values() for call in scope.calls)
    injected = _injected_names(repo, index)
    for scope in index.scopes.values():
        repo.check_time()
        for node in scope.loads:
            if (node.id not in implicit and node.id not in injected and scope.lookup(node.id) is None
                    and (node.id != "__path__" or path.name != "__init__.py")
                    and (observed := _undefined_observation(index, node)) is not None):
                results.append(_record(path, source, node.lineno, "UndefinedName", "static", observed))
                repo.check_time()
        if patched or any(index.dynamic_call(call) or _spelling(call.func) in {"isinstance", "issubclass"}
                          for call in scope.calls):
            continue
        for node in scope.attributes:
            if not isinstance(node.ctx, ast.Load) or _guarded(index, node, {"AttributeError"}):
                continue
            cls = _target_class(repo, scope, node.value)
            if cls is None:
                continue
            members = repo.class_members(cls)
            key = node.lineno, cls, node.attr
            if members is not None and node.attr not in members and key not in seen_attributes:
                seen_attributes.add(key)
                symbol = _owner_symbol(source.tree, node.lineno) if source.tree is not None else ""
                label = f"{symbol}: " if symbol else ""
                results.append(_record(path, source, node.lineno, "UnknownAttribute", "static",
                                       f"{label}{cls.node.name} has no attribute {node.attr!r}"))
                repo.check_time()
    return results


def _import_owner(repo: _Repo, path: Path, resolver: PythonResolver, hint: Resolution,
                  kind: str, observed: str) -> int | None:
    """Use a local resolver hint only when it matches the executed exception."""
    source = repo.source(path)
    if hint.importable is not False or source is None or source.tree is None:
        return None
    missing_name = _MISSING_NAME.match(observed) if kind == "ImportError" else None
    missing_module = _MISSING_MODULE.match(observed) if kind == "ModuleNotFoundError" else None
    if missing_name:
        name, module = missing_name.groups()
        # The shared execution may have imported a src-layout file as
        # src.pkg.module. Compare the canonical name of its local provider.
        if (provider := resolver.module_path(module)) is None:
            return None
        module = resolver.module_for_path(provider)
        if not any(match[1] == module and repr(name) in match[2] for error in hint.import_errors
                   if (match := _RESOLVER_EXPORTS.fullmatch(error)) is not None):
            return None
    elif missing_module:
        module = missing_module[1]
        if f"missing internal module {module}" not in hint.import_errors:
            return None
        name = None
    else:
        return None
    matches = {
        node.lineno for node in ast.walk(source.tree)
        if isinstance(node, ast.ImportFrom)
        and resolver.module_name_for_import(node.module or "", source_path=path, level=node.level) == module
        and (name is None or any(alias.name == name for alias in node.names))
    }
    return next(iter(matches)) if len(matches) == 1 else None


def _executed(repo: _Repo, path: Path, error: str, resolver: PythonResolver) -> tuple[dict, bool] | None:
    # Ship-tree also records static findings in failures. Only its exception
    # receipts describe an executed failure.
    source = repo.source(path)
    if source is None:
        return _error("load source unavailable"), False
    if error in local_import_shadows("".join(source.lines)):
        return None
    frames = [item.groups() for item in _FRAME.finditer(error)] if error.startswith("Traceback (") else []
    match = _ERROR.match(error.splitlines()[-1] if frames else error)
    if match is None:
        return _error("invalid import receipt"), False
    kind, observed = match.groups()
    location = _SYNTAX_LOCATION.search(observed) if kind in {
        "SyntaxError", "IndentationError", "TabError",
    } else None
    if location is not None:
        filename, line = location.groups()
        frames.append((filename, line))
        observed = observed[:location.start()].rstrip()
    detail = _relative_paths(observed, repo.root)
    for filename, line in reversed(frames):
        owner = _product(repo.root, filename)
        if owner is None and location is not None and filename == path.name:
            owner = path
        if (owner is not None and (owner_source := repo.source(owner)) is not None
                and 1 <= int(line) <= len(owner_source.lines)):
            return _record(owner, owner_source, int(line), kind, _selector(path), detail), True
    line = None
    if kind in {"ImportError", "ModuleNotFoundError"}:
        # A shadowed candidate is not a hint. Resolve the canonical path
        # even if the failure came from outside the changed-file set.
        with suppress(ValueError, RecursionError):
            hint = resolver.resolve_path(path.relative_to(_import_roots(path)[0]))
            if hint.path == path.as_posix():
                line = _import_owner(repo, path, resolver, hint, kind, observed)
    return _record(path, source, line or 1, kind, _selector(path), detail), line is not None


def _dedupe_executed(reports: list[tuple[_Repo, Path, dict, bool]], blocked: set[Path]) -> list[dict]:
    by_error: dict[tuple[str, str], list[tuple[_Repo, Path, bool]]] = {}
    for repo, path, report, located in reports:
        error = report["kind"], _NORMALIZE.sub("", report["observed"])
        by_error.setdefault(error, []).append((repo, Path(report["module"]) if located else path, located))

    owners: dict[tuple[str, int, str, str], dict] = {}
    for repo, path, report, located in reports:
        error = report["kind"], _NORMALIZE.sub("", report["observed"])
        matches = by_error[error]
        # The shared importer can return just the exception text. Suppress a
        # fallback only when another matching receipt identifies a dependency.
        # Keep both receipts when a cycle leaves the owner ambiguous.
        if not located and len(matches) > 1:
            imports = repo.load_imports(path, blocked)
            package = _package(path)
            # An initializer can fail before a submodule runs. If it imports
            # the submodule itself, the explicit edge supplies the direction.
            dependencies = imports | {repo.location(package[:size])[0] for size in range(1, len(package) + 1)}
            if any(
                (other in imports and precise)
                or (other != path and other in dependencies and path not in other_repo.load_imports(other, blocked))
                for other_repo, other, precise in matches
            ):
                continue
        owners.setdefault((report["module"], report["line"], *error), report)
    return list(owners.values())


def _selector(path: Path) -> str:
    return f"import {'.'.join(_module_parts(path))}"


def check(root: Path, changed: Sequence[str], *, ship_tree_smoke: Callable[[], ShipTreeSmokeResult],
          environ: Mapping[str, str] | None = None) -> list[dict]:
    """Project import failures and static findings, with an XC_ERROR for incomplete checks."""
    if not enabled(environ):
        return []
    try:
        root = root.resolve(strict=True)
        paths = sorted({path for value in changed if (path := _product(root, value)) is not None})
        if not paths:
            return []
        deadline = time.monotonic() + _WALL_SECONDS
        resolver = _LocalImportResolver(root, (root / "src",))
        if time.monotonic() >= deadline:
            return [_error("load deadline reached")]
        result = ship_tree_smoke()
        checked = set(result.checked)
        complete = result.probe_complete
        if complete is None:
            # Without a completion flag, require terminal failures for the entire
            # requested scope. Only explicit completion can certify clean imports.
            complete = (result.status == "FAIL" and not result.environment
                        and checked == {path for path, _ in result.failures})
        if (not complete or result.status not in {"PASS", "FAIL", "ENVIRONMENT"}
                or any(path.as_posix() not in checked for path in paths)):
            return [_error("import runner did not complete")]
        blocked = {path for path, _ in (*result.failures, *result.environment)}
        clean = checked - blocked
        examined = set(paths)
        executed: list[tuple[_Repo, Path, dict, bool]] = []
        if result.blocking:
            examined.update(path for value, _ in result.failures if (path := _product(root, value)) is not None)
        deadline = time.monotonic() + _WALL_SECONDS

        repos: dict[tuple[Path, Path], _Repo] = {}
        for path in sorted(examined):
            roots = _import_roots(path)
            if roots not in repos:
                repos[roots] = _Repo(root, path, deadline)

        if result.blocking:
            for value, error in result.failures:
                path = _product(root, value)
                if path is not None:
                    repo = repos[_import_roots(path)]
                    if receipt := _executed(repo, path, error, resolver):
                        failure, located = receipt
                        if failure["kind"] == "XC_ERROR":
                            return [failure]
                        executed.append((repo, path, failure, located))
        failures = _dedupe_executed(executed, {Path(path) for path in blocked})

        static_paths = []
        static_incomplete = False
        mutation_sources: dict[_Repo, set[Path]] = {}
        for path in paths:
            if path.as_posix() not in clean:
                continue
            repo = repos[_import_roots(path)]
            source = repo.source(path)
            if source is None or source.tree is None:
                static_incomplete = True
                continue
            dependencies = _Imports(root, path, source.tree).hashes
            sources = mutation_sources.setdefault(repo, set())
            sources.add(path)
            sources.update(dependency for dependency, digest in dependencies.items() if digest is not None)
            static_paths.append((repo, path))
        for repo, sources in mutation_sources.items():
            mutated = set()
            replaced_fields: set[tuple[_Scope, str]] = set()
            for path in sorted(sources):
                if (index := repo.index(path)) is not None:
                    mutated.update(_mutated_classes(repo, index, replaced_fields))
            # Use the original types during mutation discovery, then discard
            # replaced collaborators before checking any reads.
            for cls, attr in replaced_fields:
                del repo.instance_types[cls][attr]
            repo.opaque_classes.update(mutated)
            # Mutation discovery consults the original surfaces. Resolve them
            # again with opaque classes and their descendants accounted for.
            if mutated:
                repo.members.clear()
        for repo, path in static_paths:
            failures.extend(_static(repo, path, _IMPLICIT))
        if time.monotonic() >= deadline:
            return [_error("load deadline reached")]
        failures.sort(key=lambda row: (row["module"], row["line"], row["kind"]))
        if static_incomplete:
            failures.append(_error("load source unavailable"))
        return failures
    except (TimeoutError, TimeoutExpired):
        return [_error("load timed out")]
    except OSError:
        return [_error("load filesystem error")]
    except Exception:  # noqa: BLE001 - only the completed checks can offer model evidence
        return [_error("load execution failed")]
