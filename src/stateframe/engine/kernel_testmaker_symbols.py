"""Resolve the local declarations a generated test touches in a pinned source tree."""

from __future__ import annotations

import ast
import inspect
from dataclasses import dataclass
from functools import cache
from pathlib import Path

if __package__:
    from .kernel_testmaker_source import Function, Source, read_source
else:
    from kernel_testmaker_source import Function, Source, read_source

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_DYNAMIC_NAMES = {
    "__getattr__",
    "__getattribute__",
    "__setattr__",
    "__new__",
    "__path__",
}
_DYNAMIC_CALLS = {"exec", "eval", "globals", "locals", "vars", "setattr", "delattr"}


@dataclass(frozen=True, slots=True)
class Declaration:
    name: str
    source: Source
    node: Function | ast.ClassDef


@dataclass(frozen=True, slots=True)
class Module:
    name: str
    source: Source


@dataclass(frozen=True, slots=True)
class Receiver:
    owner: Declaration


@dataclass(frozen=True, slots=True)
class Missing:
    name: str
    source: Source
    node: ast.AST | None = None


Symbol = Module | Declaration | Receiver | Missing | None


def dotted(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and (owner := dotted(node.value)):
        return f"{owner}.{node.attr}"
    return ""


def bindings(body: list[ast.stmt]) -> tuple[dict[str, ast.stmt], bool]:
    """Index explicit bindings and identify scopes that can synthesize more."""
    names: dict[str, ast.stmt] = {}
    complete = True
    for node in body:
        if isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
            names[node.name] = node
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    complete = False
                else:
                    name = (
                        alias.name.split(".")[0]
                        if isinstance(node, ast.Import)
                        else alias.name
                    )
                    names[alias.asname or name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    names[target.id] = node
                else:
                    complete = False
            if node.value is not None and any(
                isinstance(expr, ast.Call) and dotted(expr.func) in _DYNAMIC_CALLS
                for expr in ast.walk(node.value)
            ):
                complete = False
        elif not isinstance(node, ast.Pass) and not (
            isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        ):
            complete = False
    return names, complete and not _DYNAMIC_NAMES.intersection(names)


class Symbols:
    def __init__(self, root: Path):
        self.root = root
        # These caches belong to one candidate and one snapshot.
        self.module = cache(self._module)
        self.member = cache(self._member)
        self.active: set[tuple[str, str]] = set()

    def _module(self, name: str) -> Module | None:
        if not all(part.isidentifier() for part in name.split(".")):
            return None
        relative = name.replace(".", "/")
        locations = [
            f"{base}{relative}{suffix}"
            for base in ("", "src/")
            for suffix in ("/__init__.py", ".py")
            if (self.root / f"{base}{relative}{suffix}").exists()
        ]
        if len(locations) != 1:
            return None
        source = read_source(self.root, locations[0])
        return Module(name, source) if source else None

    def import_module(self, name: str) -> Module | Missing | None:
        module = self.module(name)
        if module is not None or "." not in name:
            return module
        owner, leaf = name.rsplit(".", 1)
        parent = self.import_module(owner)
        if isinstance(parent, Missing):
            return parent
        if isinstance(parent, Module) and self._closed_module(parent, leaf):
            return Missing(name, parent.source)
        return None

    def _closed_module(self, module: Module, member: str) -> bool:
        _, complete = bindings(module.source.tree.body)
        if not complete:
            return False
        if Path(module.source.path).name != "__init__.py":
            return True
        parent = self.root / module.source.path
        # Unreadable, compiled and namespace submodules leave absence unknown.
        try:
            return not any(
                child.name == member or child.name.startswith(f"{member}.")
                for child in parent.parent.iterdir()
            )
        except OSError:
            return False

    def _member(self, module: Module, name: str) -> Symbol:
        key = (module.name, name)
        if key in self.active:
            return None
        self.active.add(key)
        try:
            return self._resolve_member(module, name)
        finally:
            self.active.remove(key)

    def _resolve_member(self, module: Module, name: str) -> Symbol:
        names, complete = bindings(module.source.tree.body)
        qualified = f"{module.name}.{name}"
        node = names.get(name)
        if node is not None and not complete:
            return None
        if isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
            return Declaration(qualified, module.source, node)
        if isinstance(node, ast.Import):
            alias = next(
                item
                for item in node.names
                if (item.asname or item.name.split(".")[0]) == name
            )
            return self.module(alias.name if alias.asname else name)
        if isinstance(node, ast.ImportFrom):
            alias = next(
                item for item in node.names if (item.asname or item.name) == name
            )
            target = self.import_base(module, node)
            if target == module and alias.name == name:
                return self.module(qualified)
            return self.member(target, alias.name) if target else None
        if node is not None:
            return None
        child = (
            self.module(qualified)
            if module.source.path.endswith("/__init__.py")
            else None
        )
        if child is not None:
            return child
        return (
            Missing(qualified, module.source)
            if self._closed_module(module, name)
            else None
        )

    def import_base(self, module: Module, node: ast.ImportFrom) -> Module | None:
        if not node.level:
            return self.module(node.module or "")
        package = module.name.split(".")
        if not module.source.path.endswith("/__init__.py"):
            package.pop()
        if node.level > len(package):
            return None
        base = package[: len(package) - node.level + 1]
        return self.module(".".join([*base, *([node.module] if node.module else [])]))

    def qualified(self, name: str) -> Symbol:
        pieces = name.split(".")
        for end in range(len(pieces), 0, -1):
            if (module := self.module(".".join(pieces[:end]))) is None:
                continue
            symbol: Symbol = module
            for piece in pieces[end:]:
                symbol = self.attribute(symbol, piece)
            return symbol
        return None

    def attribute(self, owner: Symbol, name: str) -> Symbol:
        if isinstance(owner, Module):
            return self.member(owner, name)
        if isinstance(owner, Receiver):
            return self.class_member(owner.owner, name, instance=True)
        if isinstance(owner, Declaration) and isinstance(owner.node, ast.ClassDef):
            return self.class_member(owner, name, instance=False)
        return None

    def class_member(self, owner: Declaration, name: str, *, instance: bool) -> Symbol:
        node = owner.node
        assert isinstance(node, ast.ClassDef)
        names, complete = bindings(node.body)
        member = names.get(name)
        if not self.plain_class(owner):
            return None
        if isinstance(member, _FUNCTIONS) and complete:
            return Declaration(f"{owner.name}.{name}", owner.source, member)
        if member is not None:
            return None
        if instance and not _instance_members_known(node, name):
            return None
        if complete and not name.startswith("__"):
            return Missing(f"{owner.name}.{name}", owner.source, node)
        return None

    def plain_class(self, owner: Declaration) -> bool:
        node = owner.node
        assert isinstance(node, ast.ClassDef)
        module_bindings, _ = bindings(owner.source.tree.body)
        return (
            not node.keywords
            and (
                not node.bases
                or "object" not in module_bindings
                and all(
                    isinstance(base, ast.Name) and base.id == "object"
                    for base in node.bases
                )
            )
            and (not node.decorator_list or self.dataclass(owner))
        )

    def dataclass(self, owner: Declaration) -> bool:
        node = owner.node
        assert isinstance(node, ast.ClassDef)
        if len(node.decorator_list) != 1:
            return False
        decorator = node.decorator_list[0]
        if isinstance(decorator, ast.Call):
            if decorator.args or decorator.keywords:
                return False
            decorator = decorator.func
        return self._stdlib_alias(owner, dotted(decorator), "dataclasses", "dataclass")

    def _stdlib_alias(
        self, owner: Declaration, name: str, package: str, symbol: str
    ) -> bool:
        if self.module(package) is not None:
            return False
        names, _ = bindings(owner.source.tree.body)
        head, _, tail = name.partition(".")
        node = names.get(head)
        if node is None or node.lineno >= owner.node.lineno:
            return False
        if isinstance(node, ast.Import):
            return tail == symbol and any(
                alias.name == package and (alias.asname or package) == head
                for alias in node.names
            )
        return (
            not tail
            and isinstance(node, ast.ImportFrom)
            and node.level == 0
            and (
                node.module == package
                and any(
                    alias.name == symbol and (alias.asname or symbol) == name
                    for alias in node.names
                )
            )
        )

    def constructor(self, owner: Declaration) -> inspect.Signature | None:
        node = owner.node
        assert isinstance(node, ast.ClassDef)
        names, complete = bindings(node.body)
        if not complete or not self.plain_class(owner):
            return None
        init = names.get("__init__")
        if isinstance(init, _FUNCTIONS):
            return (
                _signature(init.args, bound=True) if not init.decorator_list else None
            )
        if init is not None:
            return None
        if self.dataclass(owner):
            return self._dataclass_signature(owner)
        return inspect.Signature()

    def _dataclass_signature(self, owner: Declaration) -> inspect.Signature | None:
        node = owner.node
        assert isinstance(node, ast.ClassDef)
        fields = []
        for item in node.body:
            if not isinstance(item, ast.AnnAssign) or not isinstance(
                item.target, ast.Name
            ):
                continue
            annotation = (
                item.annotation.value
                if isinstance(item.annotation, ast.Subscript)
                else item.annotation
            )
            if self._stdlib_alias(owner, dotted(annotation), "typing", "ClassVar"):
                continue
            if isinstance(annotation, ast.Constant) or self._stdlib_alias(
                owner, dotted(annotation), "dataclasses", "KW_ONLY"
            ):
                return None
            has_default = item.value is not None
            if isinstance(item.value, ast.Call):
                field = item.value
                if (
                    not self._stdlib_alias(
                        owner, dotted(field.func), "dataclasses", "field"
                    )
                    or field.args
                    or any(
                        kw.arg not in {"default", "default_factory", "init"}
                        for kw in field.keywords
                    )
                ):
                    return None
                options = {kw.arg: kw.value for kw in field.keywords}
                init = options.pop("init", ast.Constant(value=True))
                if (
                    not isinstance(init, ast.Constant)
                    or type(init.value) is not bool
                    or len(options) > 1
                ):
                    return None
                if init.value is False:
                    continue
                has_default = bool(options)
            fields.append(
                inspect.Parameter(
                    item.target.id,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    default=None if has_default else inspect.Parameter.empty,
                )
            )
        try:
            return inspect.Signature(fields)
        except ValueError:
            return None


def _instance_members_known(node: ast.ClassDef, name: str) -> bool:
    for method in node.body:
        if not isinstance(method, _FUNCTIONS):
            continue
        if method.decorator_list:
            return False
        positional = method.args.posonlyargs + method.args.args
        receiver = positional[0].arg if positional else ""
        for item in ast.walk(method):
            if isinstance(item, ast.Attribute) and (
                item.attr in {"__dict__", "__class__"}
                or item.attr == name
                and isinstance(item.ctx, (ast.Store, ast.Del))
            ):
                return False
            if isinstance(item, ast.Call) and (
                dotted(item.func) in _DYNAMIC_CALLS
                or any(
                    isinstance(arg, ast.Name) and arg.id == receiver
                    for arg in [
                        *item.args,
                        *(keyword.value for keyword in item.keywords),
                    ]
                )
            ):
                return False
    return True


def _signature(args: ast.arguments, *, bound: bool) -> inspect.Signature | None:
    positional = args.posonlyargs + args.args
    defaults = [inspect.Parameter.empty] * (len(positional) - len(args.defaults)) + [
        None for _ in args.defaults
    ]
    parameters = [
        inspect.Parameter(
            arg.arg,
            inspect.Parameter.POSITIONAL_ONLY
            if index < len(args.posonlyargs)
            else inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=default,
        )
        for index, (arg, default) in enumerate(zip(positional, defaults))
        if not (bound and index == 0)
    ]
    if bound and not positional and args.vararg is None:
        return None
    if args.vararg:
        parameters.append(
            inspect.Parameter(args.vararg.arg, inspect.Parameter.VAR_POSITIONAL)
        )
    parameters.extend(
        inspect.Parameter(
            arg.arg,
            inspect.Parameter.KEYWORD_ONLY,
            default=inspect.Parameter.empty if default is None else None,
        )
        for arg, default in zip(args.kwonlyargs, args.kw_defaults)
    )
    if args.kwarg:
        parameters.append(
            inspect.Parameter(args.kwarg.arg, inspect.Parameter.VAR_KEYWORD)
        )
    return inspect.Signature(parameters)


def signature(declaration: Declaration, *, bound: bool) -> inspect.Signature | None:
    node = declaration.node
    if not isinstance(node, _FUNCTIONS) or node.decorator_list:
        return None
    return _signature(node.args, bound=bound)
