"""Conservative standard-library checks for package names and known in-package calls."""
from __future__ import annotations

import ast
import builtins
import os
import symtable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence


_TEST_PARTS = {"test", "tests", "testing"}
_MAX_FILES = 20_000
_MAX_FILE_BYTES = 4 * 1024 * 1024
_MAX_TOTAL_BYTES = 128 * 1024 * 1024
_IMPLICIT_MODULE_NAMES = {
    "__builtins__", "__cached__", "__doc__", "__file__", "__loader__",
    "__name__", "__package__", "__path__", "__spec__",
}


@dataclass(frozen=True, order=True)
class Finding:
    path: str
    line: int
    name: str
    kind: str

    def as_dict(self) -> dict[str, object]:
        return {"path": self.path, "line": self.line, "name": self.name, "kind": self.kind}


@dataclass
class _Module:
    name: str
    path: Path
    relative_path: str
    source: str
    tree: ast.Module
    table: symtable.SymbolTable
    bindings: set[str]
    type_only_bindings: set[str] = field(default_factory=set)
    module_aliases: dict[str, str] = field(default_factory=dict)
    class_aliases: dict[str, str] = field(default_factory=dict)
    imported_names: dict[str, tuple[str, str]] = field(default_factory=dict)
    ambiguous_imports: set[str] = field(default_factory=set)
    star_import: bool = False
    unknown_globals: bool = False
    exports: set[str] = field(default_factory=set)
    exports_unknown: bool = False
    exports_line: int = 1


@dataclass
class _Class:
    key: str
    name: str
    module: _Module
    node: ast.ClassDef
    methods: set[str]
    bases: list[str]
    attrs: set[str]
    field_types: dict[str, set[str]] = field(default_factory=dict)
    ambiguous_fields: set[str] = field(default_factory=set)
    unsafe: bool = False
    dynamic: bool = False
    abstract: bool = False


def _is_test_path(path: Path) -> bool:
    parts = [part.lower() for part in path.parts]
    return (any(part in _TEST_PARTS or part.startswith("test_") or part.endswith("_test")
                for part in parts)
            or path.name.lower().startswith("test_")
            or path.name.lower().endswith("_test.py"))


def _source_files(roots: Sequence[Path]) -> tuple[Path, ...]:
    files: set[Path] = set()
    for raw_root in roots:
        raw_path = Path(raw_root)
        if raw_path.is_symlink():
            continue
        root = Path(raw_root).resolve(strict=True)
        if root.is_file():
            if (root.suffix == ".py" and not _is_test_path(Path(root.name))
                    and root.stat().st_size <= _MAX_FILE_BYTES):
                files.add(root)
            if len(files) > _MAX_FILES:
                raise ValueError("package exceeds the static-check file limit")
            continue
        if not root.is_dir():
            continue
        for current, directories, names in os.walk(root, followlinks=False):
            current_path = Path(current)
            directories[:] = sorted(
                name for name in directories
                if not name.startswith(".") and name != "__pycache__"
                and not _is_test_path((current_path / name).relative_to(root))
                and not (current_path / name).is_symlink())
            for name in names:
                candidate = current_path / name
                if (not name.endswith(".py") or _is_test_path(candidate.relative_to(root))
                        or candidate.is_symlink()):
                    continue
                try:
                    candidate.resolve(strict=True).relative_to(root)
                except (OSError, ValueError):
                    continue
                files.add(candidate)
                if len(files) > _MAX_FILES:
                    raise ValueError("package exceeds the static-check file limit")
    return tuple(sorted(files))


def _module_name(package_name: str, root: Path, path: Path) -> str:
    if root.is_file():
        return package_name
    relative = path.relative_to(root)
    parts = list(relative.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join((package_name, *parts)) if parts else package_name


def _module_statements(body: Sequence[ast.stmt]) -> Iterable[ast.stmt]:
    """Include conditional module definitions without descending into nested scopes."""
    for node in body:
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for attribute in ("body", "orelse", "finalbody"):
            nested = getattr(node, attribute, ())
            if isinstance(nested, list):
                yield from _module_statements(nested)
        for handler in getattr(node, "handlers", ()):
            yield from _module_statements(handler.body)
        for case in getattr(node, "cases", ()):
            yield from _module_statements(case.body)


def _all_strings(node: ast.AST) -> set[str] | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        result: set[str] = set()
        for item in node.elts:
            values = _all_strings(item)
            if values is None:
                return None
            result.update(values)
        return result
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _all_strings(node.left)
        right = _all_strings(node.right)
        if left is not None and right is not None:
            return left | right
    return None


def _module_exports(tree: ast.Module) -> tuple[set[str], bool, int]:
    exports: set[str] = set()
    saw_all = False
    unknown = False
    first_line = 1
    for node in _module_statements(tree.body):
        value: ast.AST | None = None
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == "__all__" for target in targets):
                value = node.value
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            value = node.value
        if value is None:
            continue
        if not saw_all:
            first_line = node.lineno
        saw_all = True
        names = _all_strings(value)
        if names is None:
            unknown = True
        else:
            exports.update(names)
    return exports, unknown or (saw_all and not exports), first_line


def _nested_global_assignments(table: symtable.SymbolTable) -> set[str]:
    assigned: set[str] = set()
    pending = list(table.get_children())
    while pending:
        current = pending.pop()
        for symbol in current.get_symbols():
            if symbol.is_declared_global() and symbol.is_assigned():
                assigned.add(symbol.get_name())
        pending.extend(current.get_children())
    return assigned


def _type_checking_branch(test: ast.AST) -> str | None:
    negated = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
    candidate = test.operand if negated else test
    is_type_checking = isinstance(candidate, ast.Name) and candidate.id == "TYPE_CHECKING"
    is_type_checking = is_type_checking or (
        isinstance(candidate, ast.Attribute) and candidate.attr == "TYPE_CHECKING"
        and isinstance(candidate.value, ast.Name) and candidate.value.id == "typing")
    if not is_type_checking:
        return None
    return "orelse" if negated else "body"


def _type_checking_import_names(body: Sequence[ast.stmt]) -> set[str]:
    names: set[str] = set()

    def visit(statements: Sequence[ast.stmt], *, type_only: bool = False) -> None:
        for node in statements:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(node, ast.If):
                branch = _type_checking_branch(node.test)
                if branch == "body":
                    visit(node.body, type_only=True)
                    visit(node.orelse, type_only=type_only)
                elif branch == "orelse":
                    visit(node.body, type_only=type_only)
                    visit(node.orelse, type_only=True)
                else:
                    visit(node.body, type_only=type_only)
                    visit(node.orelse, type_only=type_only)
                continue
            if type_only and isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    names.add(alias.asname or (
                        alias.name.split(".", 1)[0] if isinstance(node, ast.Import)
                        else alias.name))
            for field_name in ("body", "orelse", "finalbody"):
                nested = getattr(node, field_name, ())
                if isinstance(nested, list):
                    visit(nested, type_only=type_only)
            for handler in getattr(node, "handlers", ()):
                visit(handler.body, type_only=type_only)
            for case in getattr(node, "cases", ()):
                visit(case.body, type_only=type_only)

    visit(body)
    return names


def _module_runtime_bindings(tree: ast.Module, *, include_type_only: bool = False) -> set[str]:
    class BindingCollector(ast.NodeVisitor):
        def __init__(self) -> None:
            self.names: set[str] = set()

        def visit_Name(self, node: ast.Name) -> None:
            if isinstance(node.ctx, ast.Store):
                self.names.add(node.id)

        def visit_Import(self, node: ast.Import) -> None:
            self.names.update(alias.asname or alias.name.split(".", 1)[0]
                              for alias in node.names)

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            self.names.update(alias.asname or alias.name for alias in node.names
                              if alias.name != "*")

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.names.add(node.name)
            self._visit_definition_expressions(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.names.add(node.name)
            self._visit_definition_expressions(node)

        def _visit_definition_expressions(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            for decorator in node.decorator_list:
                self.visit(decorator)
            self._visit_defaults(node.args)

        def _visit_defaults(self, args: ast.arguments) -> None:
            for value in (*args.defaults, *args.kw_defaults):
                if value is not None:
                    self.visit(value)

        def visit_Lambda(self, node: ast.Lambda) -> None:
            self._visit_defaults(node.args)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.names.add(node.name)
            for decorator in node.decorator_list:
                self.visit(decorator)
            for base in node.bases:
                self.visit(base)
            for keyword in node.keywords:
                self.visit(keyword.value)

        def visit_If(self, node: ast.If) -> None:
            branch = None if include_type_only else _type_checking_branch(node.test)
            self.visit(node.test)
            if branch == "body":
                for statement in node.orelse:
                    self.visit(statement)
            elif branch == "orelse":
                for statement in node.body:
                    self.visit(statement)
            else:
                for statement in (*node.body, *node.orelse):
                    self.visit(statement)

        def _visit_comprehension(self, generators: Sequence[ast.comprehension],
                                 values: Sequence[ast.AST]) -> None:
            if generators:
                self.visit(generators[0].iter)
            for index, generator in enumerate(generators):
                if index:
                    self.visit(generator.iter)
                for condition in generator.ifs:
                    self.visit(condition)
            for value in values:
                self.visit(value)

        def visit_ListComp(self, node: ast.ListComp) -> None:
            self._visit_comprehension(node.generators, (node.elt,))

        def visit_SetComp(self, node: ast.SetComp) -> None:
            self._visit_comprehension(node.generators, (node.elt,))

        def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
            self._visit_comprehension(node.generators, (node.elt,))

        def visit_DictComp(self, node: ast.DictComp) -> None:
            self._visit_comprehension(node.generators, (node.key, node.value))

        def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
            if node.name:
                self.names.add(node.name)
            if node.type is not None:
                self.visit(node.type)
            for statement in node.body:
                self.visit(statement)

        def visit_MatchAs(self, node: ast.MatchAs) -> None:
            if node.name:
                self.names.add(node.name)
            if node.pattern is not None:
                self.visit(node.pattern)

        def visit_MatchStar(self, node: ast.MatchStar) -> None:
            if node.name:
                self.names.add(node.name)

        def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
            if node.rest:
                self.names.add(node.rest)
            self.generic_visit(node)

    collector = BindingCollector()
    collector.visit(tree)
    return collector.names


def possible_module_bindings(tree: ast.Module) -> set[str] | None:
    """Conservative names for a failed import. Dynamic namespaces remain unknown."""
    names = _module_runtime_bindings(tree, include_type_only=True)
    names.update(_IMPLICIT_MODULE_NAMES)
    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            names.update(node.names)
        if isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
            return None
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in {"exec", "globals"}):
            return None
    return None if "__getattr__" in names else names


def _load_modules(package_name: str, roots: Sequence[Path], workspace_root: Path | None) -> dict[str, _Module]:
    files = _source_files(roots)
    modules: dict[str, _Module] = {}
    total_bytes = 0
    resolved_roots = tuple(Path(root).resolve(strict=True) for root in roots)
    for path in files:
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if len(data) > _MAX_FILE_BYTES:
            continue
        total_bytes += len(data)
        if total_bytes > _MAX_TOTAL_BYTES:
            raise ValueError("package exceeds the static-check byte limit")
        try:
            source = data.decode("utf-8")
            tree = ast.parse(source, filename=str(path))
            table = symtable.symtable(source, str(path), "exec")
        except (UnicodeError, SyntaxError, ValueError):
            continue
        root = next((candidate for candidate in resolved_roots
                     if path.resolve(strict=True).is_relative_to(candidate)), path.parent)
        module = _module_name(package_name, root, path)
        if workspace_root is not None:
            try:
                relative = path.resolve(strict=True).relative_to(workspace_root).as_posix()
            except (OSError, ValueError):
                relative = path.name
        else:
            relative = path.name if root.is_file() else path.relative_to(root).as_posix()
        bindings = {
            symbol.get_name() for symbol in table.get_symbols()
            if symbol.is_assigned() or symbol.is_imported()
        }
        runtime_bindings = _module_runtime_bindings(tree)
        bindings.update(runtime_bindings)
        bindings.update(_nested_global_assignments(table))
        bindings.update(_IMPLICIT_MODULE_NAMES)
        type_only_bindings = _type_checking_import_names(tree.body)
        type_only_bindings.difference_update(runtime_bindings)
        type_only_bindings.difference_update(_nested_global_assignments(table))
        bindings.difference_update(type_only_bindings)
        exports, exports_unknown, exports_line = _module_exports(tree)
        module_row = _Module(module, path, relative, source, tree, table, bindings,
                             type_only_bindings=type_only_bindings,
                             exports=exports, exports_unknown=exports_unknown,
                             exports_line=exports_line)
        module_row.star_import = any(
            isinstance(node, ast.ImportFrom)
            and any(alias.name == "*" for alias in node.names)
            for node in _module_statements(tree.body))
        module_row.unknown_globals = module_row.star_import or any(
            isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "exec" for node in _module_statements(tree.body))
        modules[module] = module_row
    return modules


def _relative_import(module: _Module, node: ast.ImportFrom) -> str:
    package = module.name if module.path.name == "__init__.py" else module.name.rpartition(".")[0]
    if node.level <= 0:
        return node.module or ""
    parent_parts = package.split(".")
    keep = max(0, len(parent_parts) - node.level + 1)
    prefix = parent_parts[:keep]
    if node.module:
        prefix.extend(node.module.split("."))
    return ".".join(prefix)


def _class_nodes(module: _Module) -> list[tuple[str, ast.ClassDef]]:
    rows: list[tuple[str, ast.ClassDef]] = []

    def walk(body: Sequence[ast.stmt], parents: tuple[str, ...] = ()) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                parts = (*parents, node.name)
                rows.append((".".join((module.name, *parts)), node))
                walk(node.body, parts)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Nested classes in functions are not package-level API types.
                continue
            elif isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With,
                                   ast.AsyncWith, ast.Try, ast.TryStar, ast.Match)):
                for field_name in ("body", "orelse", "finalbody"):
                    branch = getattr(node, field_name, ())
                    if isinstance(branch, list):
                        walk(branch, parents)
                for handler in getattr(node, "handlers", ()):
                    walk(handler.body, parents)
                for case in getattr(node, "cases", ()):
                    walk(case.body, parents)

    walk(module.tree.body)
    return rows


def _dotted(node: ast.AST) -> tuple[str, ...] | None:
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Attribute):
        prefix = _dotted(node.value)
        return (*prefix, node.attr) if prefix is not None else None
    return None


def _resolve_local_module(module: _Module, name: str, modules: Mapping[str, _Module]) -> str | None:
    candidates = (name, module.name.rpartition(".")[0] + "." + name,
                  module.name.split(".", 1)[0] + "." + name)
    return next((candidate for candidate in candidates if candidate in modules), None)


def _resolve_imported_class(module_name: str, name: str,
                            modules: Mapping[str, _Module],
                            classes: Mapping[str, _Class],
                            seen: set[tuple[str, str]] | None = None) -> str | None:
    key = module_name + "." + name
    if key in classes:
        return key
    if seen is None:
        seen = set()
    pair = (module_name, name)
    if pair in seen:
        return None
    seen.add(pair)
    module = modules.get(module_name)
    if module is None:
        return None
    if name in module.ambiguous_imports:
        return None
    target = module.class_aliases.get(name)
    if target in classes:
        return target
    imported = module.imported_names.get(name)
    if imported is None or not imported[1]:
        return None
    return _resolve_imported_class(imported[0], imported[1], modules, classes, seen)


def _build_import_aliases(modules: Mapping[str, _Module], classes: Mapping[str, _Class]) -> None:
    for module in modules.values():
        import_sources: dict[str, set[tuple[str, str]]] = {}
        for node in _module_statements(module.tree.body):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    target = alias.name if alias.asname else alias.name.split(".", 1)[0]
                    import_sources.setdefault(bound, set()).add((alias.name, ""))
                    resolved = _resolve_local_module(module, target, modules)
                    if resolved is not None:
                        module.module_aliases[bound] = resolved
                    module.imported_names[bound] = (alias.name, "")
            elif isinstance(node, ast.ImportFrom):
                base = _relative_import(module, node)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    bound = alias.asname or alias.name
                    target_module = base
                    import_sources.setdefault(bound, set()).add((target_module, alias.name))
                    class_key = target_module + "." + alias.name
                    if class_key in classes:
                        module.class_aliases[bound] = class_key
                    else:
                        child_module = target_module + "." + alias.name
                        resolved = child_module if child_module in modules else (
                            target_module if target_module in modules and alias.name == "__init__" else None)
                        if resolved is not None:
                            module.module_aliases[bound] = resolved
                    module.imported_names[bound] = (target_module, alias.name)
        module.ambiguous_imports.update(
            name for name, sources in import_sources.items() if len(sources) > 1)
        for name in module.ambiguous_imports:
            module.class_aliases.pop(name, None)

    for _ in range(len(modules)):
        changed = False
        for module in modules.values():
            for node in _module_statements(module.tree.body):
                if not isinstance(node, ast.ImportFrom):
                    continue
                base = _relative_import(module, node)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    bound = alias.asname or alias.name
                    if bound in module.ambiguous_imports:
                        continue
                    target = _resolve_imported_class(base, alias.name, modules, classes)
                    if target is not None and module.class_aliases.get(bound) != target:
                        module.class_aliases[bound] = target
                        changed = True
        if not changed:
            break


def _resolve_class_expr(node: ast.AST | None, module: _Module,
                        classes: Mapping[str, _Class]) -> str | None:
    if node is None:
        return None
    parts = _dotted(node)
    if not parts:
        return None
    first, *tail = parts
    direct = (None if first in module.ambiguous_imports
              else module.class_aliases.get(first))
    if direct is None:
        local = module.name + "." + first
        if local in classes:
            direct = local
    if direct is not None:
        candidate = direct + ("." + ".".join(tail) if tail else "")
        return candidate if candidate in classes else None
    target_module = (None if first in module.ambiguous_imports
                     else module.module_aliases.get(first))
    if target_module is None:
        root = module.name.split(".", 1)[0]
        if first == root:
            target_module = root
    if target_module is not None:
        candidate = ".".join((target_module, *tail))
        return candidate if candidate in classes else None
    return None


def _annotation_class(annotation: ast.AST | None, module: _Module,
                      classes: Mapping[str, _Class]) -> str | None:
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            annotation = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return None
    return _resolve_class_expr(annotation, module, classes)


def _base_name(node: ast.AST) -> str | None:
    parts = _dotted(node)
    return parts[-1] if parts else None


def _mark_class_safety(classes: Mapping[str, _Class], modules: Mapping[str, _Module]) -> None:
    for cls in classes.values():
        own_names = {node.name for node in cls.node.body if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        cls.methods.update(own_names)
        for node in cls.node.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        cls.attrs.add(target.id)
                    elif isinstance(target, ast.Attribute):
                        cls.attrs.add(target.attr)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in {"__getattr__", "__getattribute__"}:
                    cls.dynamic = True
                if any(_base_name(decorator) == "abstractmethod"
                       for decorator in node.decorator_list):
                    cls.abstract = True
        for node in ast.walk(cls.node):
            if isinstance(node, ast.Call):
                call_name = _base_name(node.func)
                if call_name == "setattr":
                    cls.dynamic = True
                if call_name == "vars" and node.args and isinstance(node.args[0], ast.Name):
                    cls.dynamic = True
            if (isinstance(node, ast.Attribute) and node.attr == "__dict__"):
                cls.dynamic = True
            if isinstance(node, ast.FunctionDef) and node.name in {"__getattr__", "__getattribute__"}:
                cls.dynamic = True
        for base in cls.node.bases:
            base_name = _base_name(base)
            resolved = _resolve_class_expr(base, cls.module, classes)
            if base_name == "object":
                cls.bases.append("builtins.object")
            elif resolved is not None:
                cls.bases.append(resolved)
            elif base_name in {"Protocol", "ABC", "ABCMeta"}:
                cls.unsafe = True
                cls.abstract = True
            else:
                imported = cls.module.imported_names.get(base_name or "")
                if imported is None:
                    cls.unsafe = True
                    continue
                import_module, imported_name = imported
                external_tail = imported_name or import_module.rpartition(".")[2]
                if (import_module in {"typing", "typing_extensions"}
                        and external_tail == "Protocol") or (
                        import_module == "abc" and external_tail in {"ABC", "ABCMeta"}):
                    cls.unsafe = True
                    cls.abstract = True
                else:
                    cls.unsafe = True
        for keyword in cls.node.keywords:
            if keyword.arg == "metaclass" and _base_name(keyword.value) in {"ABCMeta", "ProtocolMeta"}:
                cls.unsafe = True
                cls.abstract = True

    changed = True
    while changed:
        changed = False
        for cls in classes.values():
            for base_key in cls.bases:
                parent = classes.get(base_key)
                if parent is not None:
                    if parent.unsafe or parent.dynamic or parent.abstract:
                        if not cls.unsafe:
                            cls.unsafe = True
                            changed = True
                    before = len(cls.methods)
                    cls.methods.update(parent.methods)
                    cls.attrs.update(parent.attrs)
                    if len(cls.methods) != before:
                        changed = True
            if "builtins.object" in cls.bases:
                cls.methods.update(dir(object))
            elif not cls.node.bases:
                cls.methods.update(dir(object))

    direct_children: dict[str, list[_Class]] = {key: [] for key in classes}
    for child in classes.values():
        for base_key in child.bases:
            if base_key in direct_children:
                direct_children[base_key].append(child)
    for cls in classes.values():
        children = direct_children[cls.key]
        if not children:
            continue
        missing_self_calls: set[str] = set()
        for method in (node for node in cls.node.body
                       if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))):
            if any(_base_name(decorator) == "staticmethod" for decorator in method.decorator_list):
                continue
            self_name = method.args.args[0].arg if method.args.args else "self"
            for node in ast.walk(method):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == self_name
                        and node.func.attr not in cls.methods and node.func.attr not in cls.attrs):
                    missing_self_calls.add(node.func.attr)
        if missing_self_calls and all(
                all(name in child.methods or name in child.attrs for child in children)
                for name in missing_self_calls):
            cls.abstract = True


def _constructor_fields(classes: Mapping[str, _Class]) -> None:
    for cls in classes.values():
        methods = [node for node in cls.node.body
                   if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and node.name == "__init__"]
        if not methods:
            continue
        initializer = methods[0]
        if not initializer.args.args:
            continue
        self_name = initializer.args.args[0].arg
        params: dict[str, str] = {}
        all_args = (*initializer.args.posonlyargs, *initializer.args.args,
                    *initializer.args.kwonlyargs)
        for arg in all_args:
            resolved = _annotation_class(arg.annotation, cls.module, classes)
            if resolved is not None:
                params[arg.arg] = resolved
        for node in ast.walk(initializer):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not initializer:
                continue
            targets: Sequence[ast.AST] = ()
            value: ast.AST | None = None
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign):
                targets, value = (node.target,), node.value
            pending_targets = list(targets)
            flattened: list[ast.AST] = []
            while pending_targets:
                target = pending_targets.pop()
                if isinstance(target, (ast.Tuple, ast.List)):
                    pending_targets.extend(target.elts)
                else:
                    flattened.append(target)
            for target in flattened:
                if not isinstance(target, ast.Attribute) or not isinstance(target.value, ast.Name):
                    continue
                if target.value.id != self_name:
                    continue
                field_name = target.attr
                cls.attrs.add(field_name)
                if isinstance(value, ast.Name) and value.id in params:
                    cls.field_types.setdefault(field_name, set()).add(params[value.id])
                else:
                    cls.ambiguous_fields.add(field_name)


def _function_local_bindings(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    class LocalBindings(ast.NodeVisitor):
        def __init__(self) -> None:
            self.names: set[str] = set()

        def visit_Name(self, item: ast.Name) -> None:
            if isinstance(item.ctx, ast.Store):
                self.names.add(item.id)

        def visit_Import(self, item: ast.Import) -> None:
            self.names.update(alias.asname or alias.name.split(".", 1)[0]
                              for alias in item.names)

        def visit_ImportFrom(self, item: ast.ImportFrom) -> None:
            self.names.update(alias.asname or alias.name for alias in item.names
                              if alias.name != "*")

        def visit_Global(self, item: ast.Global) -> None:
            self.names.update(item.names)

        def visit_Nonlocal(self, item: ast.Nonlocal) -> None:
            self.names.update(item.names)

        def visit_FunctionDef(self, item: ast.FunctionDef) -> None:
            self.names.add(item.name)
            self._visit_header(item)

        def visit_AsyncFunctionDef(self, item: ast.AsyncFunctionDef) -> None:
            self.names.add(item.name)
            self._visit_header(item)

        def _visit_header(self, item: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            for decorator in item.decorator_list:
                self.visit(decorator)
            for value in (*item.args.defaults,
                          *[part for part in item.args.kw_defaults if part is not None]):
                self.visit(value)

        def visit_ClassDef(self, item: ast.ClassDef) -> None:
            self.names.add(item.name)
            for expression in (*item.decorator_list, *item.bases):
                self.visit(expression)
            for keyword in item.keywords:
                self.visit(keyword.value)

        def visit_Lambda(self, item: ast.Lambda) -> None:
            return

        def visit_ExceptHandler(self, item: ast.ExceptHandler) -> None:
            if item.name:
                self.names.add(item.name)
            if item.type is not None:
                self.visit(item.type)
            for statement in item.body:
                self.visit(statement)

        def visit_MatchAs(self, item: ast.MatchAs) -> None:
            if item.name:
                self.names.add(item.name)
            if item.pattern is not None:
                self.visit(item.pattern)

        def visit_MatchStar(self, item: ast.MatchStar) -> None:
            if item.name:
                self.names.add(item.name)

    visitor = LocalBindings()
    for argument in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
        visitor.names.add(argument.arg)
    if node.args.vararg is not None:
        visitor.names.add(node.args.vararg.arg)
    if node.args.kwarg is not None:
        visitor.names.add(node.args.kwarg.arg)
    for statement in node.body:
        visitor.visit(statement)
    return visitor.names


def _child_table(parent: symtable.SymbolTable, name: str, line: int,
                 used: dict[tuple[str, int, str, str, int, str], int]) -> symtable.SymbolTable | None:
    children = parent.get_children()
    exact = [child for child in children
             if child.get_name() == name and child.get_lineno() == line]
    candidates = exact or [child for child in children if child.get_name() == name]
    if not candidates:
        return None
    key = (parent.get_name(), parent.get_lineno(), parent.get_type(),
           candidates[0].get_name(), candidates[0].get_lineno(), candidates[0].get_type())
    index = used.get(key, 0)
    if index >= len(candidates):
        return None
    chosen = candidates[index]
    used[key] = index + 1
    return chosen


def _definition_child_table(parent: symtable.SymbolTable, node: ast.AST, name: str,
                            line: int,
                            used: dict[tuple[str, int, str, str, int, str], int]
                            ) -> symtable.SymbolTable | None:
    type_parameters = getattr(node, "type_params", ())
    if type_parameters:
        parameter_scope = _child_table(parent, name, line, used)
        if parameter_scope is not None and parameter_scope.get_type() in {
                "type parameter", "type parameters"}:
            return _child_table(parameter_scope, name, line, used)
        return None
    return _child_table(parent, name, line, used)


class _UndefinedNames(ast.NodeVisitor):
    def __init__(self, module: _Module, builtins_set: set[str]) -> None:
        self.module = module
        self.builtins = builtins_set
        self.table = module.table
        self.used_tables: dict[tuple[str, int, str, str, int, str], int] = {}
        self.name_cache: dict[tuple[int, str], bool] = {}
        self.findings: set[Finding] = set()
        self.annotation_depth = 0
        self.annotation_type_parameters: set[str] = set()
        self.type_checking_depth = 0

    def _is_defined(self, name: str) -> bool:
        if name in self.builtins or name in _IMPLICIT_MODULE_NAMES:
            return True
        if self.annotation_depth and name in self.annotation_type_parameters:
            return True
        if name in self.module.type_only_bindings:
            if self.annotation_depth or self.type_checking_depth:
                return True
            try:
                symbol = self.table.lookup(name)
            except KeyError:
                return False
            return (self.table.get_type() != "module"
                    and not symbol.is_global()
                    and (symbol.is_local() or symbol.is_parameter() or symbol.is_imported()
                         or symbol.is_free() or symbol.is_nonlocal()))
        cache_key = (id(self.table), name)
        cached = self.name_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            symbol = self.table.lookup(name)
        except KeyError:
            defined = name in self.module.bindings or self.module.unknown_globals
        else:
            defined = (symbol.is_local() or symbol.is_parameter() or symbol.is_imported()
                       or symbol.is_free() or symbol.is_nonlocal())
            if not defined and symbol.is_global():
                defined = name in self.module.bindings or self.module.unknown_globals
        self.name_cache[cache_key] = defined
        return defined

    def _check_name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and not self._is_defined(node.id):
            self.findings.add(Finding(self.module.relative_path, node.lineno, node.id,
                                      "undefined_name"))

    def visit_Name(self, node: ast.Name) -> None:
        self._check_name(node)

    def visit_If(self, node: ast.If) -> None:
        branch = _type_checking_branch(node.test)
        self.visit(node.test)
        if branch is None:
            for statement in (*node.body, *node.orelse):
                self.visit(statement)
            return

        type_only_body = node.body if branch == "body" else node.orelse
        runtime_body = node.orelse if branch == "body" else node.body
        self.type_checking_depth += 1
        try:
            for statement in type_only_body:
                self.visit(statement)
        finally:
            self.type_checking_depth -= 1
        for statement in runtime_body:
            self.visit(statement)

    def _annotation(self, node: ast.AST | None, *, parse_strings: bool = True) -> None:
        self.annotation_depth += 1
        try:
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if not parse_strings:
                    return
                try:
                    parsed = ast.parse(node.value, mode="eval").body
                except SyntaxError:
                    return
                ast.increment_lineno(parsed, node.lineno - 1)
                self._annotation(parsed, parse_strings=parse_strings)
            elif isinstance(node, ast.Subscript):
                self._annotation(node.value, parse_strings=parse_strings)
                base = _base_name(node.value)
                if base == "Literal":
                    self._annotation(node.slice, parse_strings=False)
                elif base == "Annotated" and isinstance(node.slice, ast.Tuple):
                    if node.slice.elts:
                        self._annotation(node.slice.elts[0], parse_strings=parse_strings)
                    for item in node.slice.elts[1:]:
                        self._annotation(item, parse_strings=False)
                else:
                    self._annotation(node.slice, parse_strings=parse_strings)
            elif isinstance(node, ast.AST) and not isinstance(node, (ast.Load, ast.Store, ast.Del)):
                if isinstance(node, ast.Name):
                    self.visit(node)
                else:
                    for _, value in ast.iter_fields(node):
                        if isinstance(value, ast.AST):
                            self._annotation(value, parse_strings=parse_strings)
                        elif isinstance(value, list):
                            for item in value:
                                if isinstance(item, ast.AST):
                                    self._annotation(item, parse_strings=parse_strings)
        finally:
            self.annotation_depth -= 1

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._annotation(node.annotation)
        self.visit(node.target)
        if node.value is not None:
            self.visit(node.value)

    def _visit_arguments_in_parent(self, args: ast.arguments) -> None:
        for value in (*args.defaults, *[item for item in args.kw_defaults if item is not None]):
            self.visit(value)
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
            self._annotation(arg.annotation)
        if args.vararg:
            self._annotation(args.vararg.annotation)
        if args.kwarg:
            self._annotation(args.kwarg.annotation)

    def _enter_scope(self, node: ast.AST, name: str, body: Sequence[ast.stmt]) -> None:
        parent = self.table
        child = _definition_child_table(
            parent, node, name, getattr(node, "lineno", 0), self.used_tables)
        if child is None:
            return
        self.table = child
        for statement in body:
            self.visit(statement)
        self.table = parent

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        previous_type_parameters = self.annotation_type_parameters
        self.annotation_type_parameters = previous_type_parameters | {
            parameter.name for parameter in getattr(node, "type_params", ())
            if isinstance(getattr(parameter, "name", None), str)
        }
        try:
            for parameter in getattr(node, "type_params", ()):
                self._annotation(getattr(parameter, "bound", None))
                self._annotation(getattr(parameter, "default_value", None))
            self._visit_arguments_in_parent(node.args)
            self._annotation(node.returns)
        finally:
            self.annotation_type_parameters = previous_type_parameters
        self._enter_scope(node, node.name, node.body)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        previous_type_parameters = self.annotation_type_parameters
        self.annotation_type_parameters = previous_type_parameters | {
            parameter.name for parameter in getattr(node, "type_params", ())
            if isinstance(getattr(parameter, "name", None), str)
        }
        try:
            for parameter in getattr(node, "type_params", ()):
                self._annotation(getattr(parameter, "bound", None))
                self._annotation(getattr(parameter, "default_value", None))
            for base in node.bases:
                self.visit(base)
            for keyword in node.keywords:
                self.visit(keyword.value)
        finally:
            self.annotation_type_parameters = previous_type_parameters
        self._enter_scope(node, node.name, node.body)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._visit_arguments_in_parent(node.args)
        parent = self.table
        child = _child_table(parent, "lambda", node.lineno, self.used_tables)
        if child is None:
            return
        else:
            self.table = child
            self.visit(node.body)
            self.table = parent

    def _comprehension(self, node: ast.AST, name: str,
                       generators: Sequence[ast.comprehension], values: Sequence[ast.AST]) -> None:
        if generators:
            self.visit(generators[0].iter)
        parent = self.table
        child = _child_table(parent, name, getattr(node, "lineno", 0), self.used_tables)
        if child is not None:
            self.table = child
        for index, generator in enumerate(generators):
            if index:
                self.visit(generator.iter)
            self.visit(generator.target)
            for condition in generator.ifs:
                self.visit(condition)
        for value in values:
            self.visit(value)
        self.table = parent

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._comprehension(node, "listcomp", node.generators, (node.elt,))

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._comprehension(node, "setcomp", node.generators, (node.elt,))

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._comprehension(node, "genexpr", node.generators, (node.elt,))

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._comprehension(node, "dictcomp", node.generators, (node.key, node.value))


def _check_undefined(module: _Module) -> set[Finding]:
    findings: set[Finding] = set()
    if not module.unknown_globals:
        visitor = _UndefinedNames(module, set(dir(builtins)))
        visitor.visit(module.tree)
        findings.update(visitor.findings)
    if module.exports and not module.exports_unknown and not module.unknown_globals:
        dynamic_getattr = any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                              and node.name == "__getattr__" for node in module.tree.body)
        if not dynamic_getattr:
            for name in module.exports - module.bindings - set(dir(builtins)):
                findings.add(Finding(module.relative_path, module.exports_line, name,
                                     "undefined_export"))
    return findings


class _LocalTypes(ast.NodeVisitor):
    def __init__(self, module: _Module, classes: Mapping[str, _Class],
                 initial: Mapping[str, set[str]], shadowed_names: set[str]) -> None:
        self.module = module
        self.classes = classes
        self.types = {name: set(values) for name, values in initial.items()}
        self.ambiguous: set[str] = set()
        self.shadowed_names = set(shadowed_names)
        self._root: ast.AST | None = None

    def _assign_target(self, target: ast.AST, value: ast.AST | None,
                       annotation: ast.AST | None = None) -> None:
        if isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                self._assign_target(item, None)
            return
        if not isinstance(target, ast.Name):
            return
        name = target.id
        callee = _dotted(value.func) if isinstance(value, ast.Call) else None
        shadowed_constructor = bool(callee and callee[0] in self.shadowed_names)
        inferred = (None if shadowed_constructor else
                    _resolve_class_expr(value.func, self.module, self.classes)
                    if isinstance(value, ast.Call) else
                    _annotation_class(annotation, self.module, self.classes))
        if inferred is None:
            self.types.pop(name, None)
            self.ambiguous.add(name)
        elif name not in self.ambiguous:
            self.types.setdefault(name, set()).add(inferred)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node is self._root:
            self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        if node is self._root:
            self.generic_visit(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._assign_target(target, node.value)
        self.visit(node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._assign_target(node.target, node.value, node.annotation)
        self.visit(node.value) if node.value is not None else None

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._assign_target(node.target, node.value)
        self.visit(node.value)

    def visit_For(self, node: ast.For) -> None:
        self._assign_target(node.target, None)
        self.generic_visit(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._assign_target(node.target, None)
        self.generic_visit(node)

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            self._assign_target(item.optional_vars, None)
        self.generic_visit(node)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        for item in node.items:
            self._assign_target(item.optional_vars, None)
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self._assign_target(ast.Name(id=node.name, ctx=ast.Store()), None)
        self.generic_visit(node)


class _AttributeCalls(ast.NodeVisitor):
    def __init__(self, module: _Module, classes: Mapping[str, _Class],
                 module_types: Mapping[str, set[str]], findings: set[Finding]) -> None:
        self.module = module
        self.classes = classes
        self.module_types = module_types
        self.findings = findings
        self.current_class: _Class | None = None
        self._function_depth = 0

    def _constructor(self, node: ast.AST) -> str | None:
        return _resolve_class_expr(node, self.module, self.classes)

    def _infer(self, node: ast.AST) -> set[str] | None:
        if isinstance(node, ast.Name):
            local_types = getattr(self, "_local_types", {})
            ambiguous = getattr(self, "_ambiguous_locals", set())
            if node.id in ambiguous:
                return None
            if node.id in local_types:
                return set(local_types[node.id])
            if self.current_class is not None:
                if node.id in {"self", "cls"}:
                    return {self.current_class.key}
            if node.id in self.module_types:
                return set(self.module_types[node.id])
            return None
        if isinstance(node, ast.Attribute):
            owner = self._infer(node.value)
            if not owner:
                return None
            result: set[str] = set()
            for key in owner:
                cls = self.classes.get(key)
                if cls is None or node.attr in cls.ambiguous_fields:
                    return None
                result.update(cls.field_types.get(node.attr, set()))
            return result or None
        return None

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        key = self.module.name + "." + node.name
        # Nested classes are intentionally omitted from receiver inference.
        cls = self.classes.get(key)
        if cls is None:
            return
        previous = self.current_class
        self.current_class = cls
        for statement in node.body:
            self.visit(statement)
        self.current_class = previous

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if self._function_depth:
            return
        self._function_depth += 1
        is_static = any(_base_name(decorator) == "staticmethod" for decorator in node.decorator_list)
        self_name = (node.args.args[0].arg if self.current_class is not None
                     and node.args.args and not is_static else None)
        initial: dict[str, set[str]] = {name: set(values) for name, values in self.module_types.items()}
        ambiguous: set[str] = set()
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            if arg.arg == self_name and self.current_class is not None:
                initial[arg.arg] = {self.current_class.key}
                continue
            resolved = _annotation_class(arg.annotation, self.module, self.classes)
            if resolved is not None:
                initial.setdefault(arg.arg, set()).add(resolved)
            else:
                ambiguous.add(arg.arg)
        visitor = _LocalTypes(self.module, self.classes, initial,
                              _function_local_bindings(node))
        visitor._root = node
        for statement in node.body:
            visitor.visit(statement)
        self._local_types = visitor.types
        self._ambiguous_locals = visitor.ambiguous | ambiguous
        for statement in node.body:
            self.visit(statement)
        del self._local_types
        del self._ambiguous_locals
        self._function_depth -= 1

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Attribute):
            receiver = node.func.value
            inferred = self._infer(receiver)
            if inferred:
                known = [self.classes.get(key) for key in inferred]
                safe = [cls for cls in known if cls is not None and not cls.unsafe
                        and not cls.dynamic and not cls.abstract]
                if safe and len(safe) == len(known) and all(node.func.attr not in cls.methods
                                                              and node.func.attr not in cls.attrs
                                                              for cls in safe):
                    self.findings.add(Finding(self.module.relative_path, node.lineno,
                                              node.func.attr, "unknown_method"))
        self.generic_visit(node)


def _module_instance_types(module: _Module, classes: Mapping[str, _Class]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for node in module.tree.body:
        targets: Sequence[ast.AST] = ()
        value: ast.AST | None = None
        annotation: ast.AST | None = None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value, annotation = (node.target,), node.value, node.annotation
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            resolved = (_resolve_class_expr(value.func, module, classes)
                        if isinstance(value, ast.Call) else _annotation_class(annotation, module, classes))
            if resolved is not None:
                result.setdefault(target.id, set()).add(resolved)
    return result


def check_package(package_name: str, package_roots: Iterable[str | Path], *,
                  workspace_root: str | Path | None = None) -> tuple[Finding, ...]:
    """Analyze Python modules in one local package without importing workspace code."""
    roots = tuple(Path(path) for path in package_roots)
    workspace = Path(workspace_root).resolve(strict=True) if workspace_root is not None else None
    modules = _load_modules(package_name, roots, workspace)
    classes: dict[str, _Class] = {}
    for module in modules.values():
        for key, node in _class_nodes(module):
            methods = {child.name for child in node.body
                       if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))}
            attrs = {target.id for child in node.body
                     for target in ((child.targets if isinstance(child, ast.Assign)
                                     else [child.target]) if isinstance(child, (ast.Assign, ast.AnnAssign))
                                    else ()) if isinstance(target, ast.Name)}
            classes[key] = _Class(key, node.name, module, node, methods, [], attrs)
    _build_import_aliases(modules, classes)
    _mark_class_safety(classes, modules)
    _constructor_fields(classes)
    findings: set[Finding] = set()
    for module in modules.values():
        findings.update(_check_undefined(module))
        module_types = _module_instance_types(module, classes)
        calls = _AttributeCalls(module, classes, module_types, findings)
        calls.visit(module.tree)
    return tuple(sorted(findings))


__all__ = ["Finding", "check_package"]
