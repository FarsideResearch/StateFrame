"""Classify stable reds caused by a generated test's uncreated identifier."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

if __package__:
    from .kernel_testmaker_source import product_path, read_source, test_function
else:
    from kernel_testmaker_source import product_path, read_source, test_function

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_IDENTIFIERS = {"id", "identifier", "key", "name"}
_CREATORS = {"create", "add", "register"}
_PLACEHOLDERS = {
    "absent",
    "bogus",
    "fake",
    "ghost",
    "invalid",
    "missing",
    "nonexistent",
    "placeholder",
    "unknown",
    "unregistered",
}
_PLACEHOLDER_PHRASE = re.compile(
    r"\b(?:does not exist|no such|non existent|not found)\b"
)
_IDENTIFIER_TEXT = re.compile(r"[\w./:@ -]+")
_SCOPES = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_BRANCHES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.Match,
    getattr(ast, "TryStar", ast.Try),
)


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", _CAMEL_BOUNDARY.sub("_", text).casefold())


def _name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _reference(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and (parent := _reference(node.value)):
        return f"{parent}.{node.attr}"
    return ""


def _position(node: ast.expr | ast.stmt) -> tuple[int, int]:
    return node.lineno, node.col_offset


def _end(node: ast.expr | ast.stmt) -> tuple[int, int]:
    return node.end_lineno, node.end_col_offset


def _creator_aliases(node: ast.ImportFrom) -> set[str]:
    return {
        alias.asname
        for alias in node.names
        if alias.asname and _CREATORS.intersection(_words(alias.name))
    }


@dataclass(frozen=True)
class _Value:
    text: str | None = None
    created: bool = False
    identifier: bool = False


class _Setup(ast.NodeVisitor):
    def __init__(self, call: ast.Call, aliases: set[str]):
        self.stop = _position(call)
        self.aliases = aliases.copy()
        self.bindings: dict[str, _Value] = {}
        self.binding_sites: dict[str, ast.AST] = {}
        self.created: set[str] = set()
        self.maybe_created: set[str] = set()
        self.conditional = 0

    def visit(self, node: ast.AST):
        if isinstance(node, _SCOPES) or (
            isinstance(node, (ast.expr, ast.stmt)) and _position(node) >= self.stop
        ):
            return
        conditional = isinstance(node, _BRANCHES)
        self.conditional += conditional
        super().visit(node)
        self.conditional -= conditional

    def value(self, node: ast.expr) -> _Value:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return _Value(text=node.value)
        if isinstance(node, ast.Await):
            return self.value(node.value)
        if isinstance(node, ast.Call) and self._creator(node.func):
            return _Value(created=True)
        value = self.bindings.get(_reference(node))
        if value is None:
            value = _Value(
                created=isinstance(node, (ast.Attribute, ast.Subscript))
                and self.value(node.value).created
            )
        return replace(
            value,
            identifier=value.identifier
            or bool(_IDENTIFIERS.intersection(_words(_name(node)))),
        )

    def _creator(self, node: ast.expr) -> bool:
        name = _name(node)
        return bool(_CREATORS.intersection(_words(name))) or (
            isinstance(node, ast.Name) and name in self.aliases
        )

    def _call_value(self, node: ast.expr) -> tuple[object, ...] | None:
        if isinstance(node, ast.Constant):
            return type(node.value), node.value
        if reference := _reference(node):
            if (text := self.value(node).text) is not None:
                return str, text
            sites = tuple(
                self.binding_sites.get(_reference(part))
                for part in ast.walk(node)
                if isinstance(part, (ast.Name, ast.Attribute))
            )
            return reference, sites
        return None

    def call_key(self, call: ast.Call) -> tuple[object, ...] | None:
        if not _reference(call.func) or any(kw.arg is None for kw in call.keywords):
            return None
        args = tuple(map(self._call_value, call.args))
        kwargs = tuple((kw.arg, self._call_value(kw.value)) for kw in call.keywords)
        if None in args or any(value is None for _, value in kwargs):
            return None
        return self._call_value(call.func), args, kwargs

    def visit_Import(self, node: ast.Import | ast.ImportFrom):
        for alias in node.names:
            self.binding_sites[alias.asname or alias.name.split(".", 1)[0]] = node

    def visit_ImportFrom(self, node: ast.ImportFrom):
        self.visit_Import(node)
        self.aliases.update(_creator_aliases(node))

    def visit_Call(self, node: ast.Call):
        self.generic_visit(node)
        if _end(node) <= self.stop and self._creator(node.func):
            created = self.maybe_created if self.conditional else self.created
            for arg in [*node.args, *(keyword.value for keyword in node.keywords)]:
                if (text := self.value(arg).text) is not None:
                    created.add(text)

    def _bind(self, target: ast.expr, value: _Value):
        if isinstance(target, (ast.List, ast.Tuple)):
            for item in target.elts:
                self._bind(item, _Value(created=value.created))
        elif ref := _reference(target):
            self.aliases.discard(ref)
            self.bindings[ref] = _Value() if self.conditional else value
            self.binding_sites[ref] = target

    def visit_Assign(self, node: ast.Assign):
        self.generic_visit(node)
        if _end(node) <= self.stop:
            value = self.value(node.value)
            for target in node.targets:
                self._bind(target, value)

    def visit_AnnAssign(self, node: ast.AnnAssign):
        self.generic_visit(node)
        if node.value is not None and _end(node) <= self.stop:
            self._bind(node.target, self.value(node.value))

    def visit_NamedExpr(self, node: ast.NamedExpr):
        self.generic_visit(node)
        if _end(node) <= self.stop:
            self._bind(node.target, self.value(node.value))

    def visit_AugAssign(self, node: ast.AugAssign):
        self.generic_visit(node)
        if _end(node) <= self.stop:
            self._bind(node.target, _Value())

    def visit_For(self, node: ast.For | ast.AsyncFor):
        self.visit(node.iter)
        self._bind(node.target, _Value())
        for stmt in [*node.body, *node.orelse]:
            self.visit(stmt)

    visit_AsyncFor = visit_For


def _trigger(nodes: list[ast.AST], line: int, column: int | None) -> ast.Call | None:
    calls = [
        node
        for node in nodes
        if isinstance(node, ast.Call) and node.lineno <= line <= node.end_lineno
    ]
    if column is not None:
        direct = [
            node for node in calls if _position(node) <= (line, column) < _end(node)
        ]
        if direct:
            start = max(map(_position, direct))
            calls = [node for node in direct if _position(node) == start]
    return calls[0] if len(calls) == 1 else None


def _completed_call(stmt: ast.stmt) -> ast.Call | None:
    if isinstance(stmt, ast.Assert):
        expr = stmt.test
    elif isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Expr)):
        expr = stmt.value
    else:
        return None
    if isinstance(expr, ast.Compare):
        expr = expr.left
    return expr if isinstance(expr, ast.Call) else None


def _input_label(
    body: list[ast.stmt], call: ast.Call, aliases: set[str]
) -> tuple[str, tuple[str, ...]]:
    setup = _Setup(call, aliases)
    completed = set()
    for stmt in body:
        if _position(stmt) >= setup.stop:
            break
        if not isinstance(
            stmt,
            (
                ast.Assign,
                ast.AnnAssign,
                ast.Assert,
                ast.Expr,
                ast.Import,
                ast.ImportFrom,
                ast.Pass,
            ),
        ):
            completed.clear()
        # Only a direct call in an earlier statement is known to have finished.
        if (
            _end(stmt) <= setup.stop
            and (prior := _completed_call(stmt)) is not None
            and (key := setup.call_key(prior)) is not None
        ):
            completed.add(key)
        setup.visit(stmt)
    if completed and setup.call_key(call) in completed:
        return "N", ()
    inputs = [(arg, "") for arg in call.args] + [
        (keyword.value, keyword.arg or "") for keyword in call.keywords
    ]
    candidates = set()
    unresolved = False
    uncreated = set()
    for arg, keyword in inputs:
        value = setup.value(arg)
        identifier = value.identifier or bool(
            _IDENTIFIERS.intersection(_words(keyword))
        )
        if value.created:
            candidates.add("N")
        elif value.text is None:
            if not isinstance(arg, ast.Constant):
                unresolved = True
                if identifier:
                    candidates.add("UNKNOWN")
        elif (
            _IDENTIFIER_TEXT.fullmatch(value.text)
            and (words := _words(value.text))
            and (
                identifier
                or _IDENTIFIERS.intersection(words)
                or _PLACEHOLDERS.intersection(words)
                or _PLACEHOLDER_PHRASE.search(" ".join(words))
            )
        ):
            if value.text in setup.created:
                candidates.add("N")
            elif value.text in setup.maybe_created:
                candidates.add("UNKNOWN")
            else:
                candidates.add("Y")
                uncreated.add(value.text)
    if len(candidates) == 1:
        return candidates.pop(), tuple(sorted(uncreated))
    return ("UNKNOWN" if candidates or unresolved else "N"), ()


def _class_names(nodes: Iterable[ast.AST], prefix: str = "") -> Iterator[str]:
    for node in nodes:
        if isinstance(node, ast.ClassDef):
            name = prefix + node.name
            yield name
            yield from _class_names(node.body, name + ".")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield from _class_names(node.body, prefix + node.name + ".<locals>.")
        else:
            yield from _class_names(ast.iter_child_nodes(node), prefix)


@dataclass(frozen=True, slots=True)
class FailureSite:
    """Pytest call-phase location and exact exception class provenance."""

    origin: tuple[str, str] | bool | None
    line: int | None
    column: int | None

    @classmethod
    def from_report(cls, phase: Mapping[str, object]) -> FailureSite:
        origin = phase.get("exception_origin")
        source = None
        if isinstance(origin, list) and len(origin) == 2:
            path, name = origin
            if isinstance(path, str) and isinstance(name, str):
                source = (path, name)
        elif origin is False:
            source = False
        line, column = phase.get("failure_line"), phase.get("failure_column")
        return cls(
            source,
            line if type(line) is int and line > 0 else None,
            column if type(column) is int and column >= 0 else None,
        )


@dataclass(frozen=True, slots=True)
class DomainInput:
    label: str
    exception: str = ""
    identifiers: tuple[str, ...] = ()


def _body_nodes(nodes: Iterable[ast.AST]) -> Iterator[ast.AST]:
    for node in nodes:
        if not isinstance(node, _SCOPES):
            yield node
            yield from _body_nodes(ast.iter_child_nodes(node))


class DomainErrors:
    """Analyze one execution source against its product snapshot."""

    def __init__(self, tree: Path, source: str):
        self.tree = tree
        self.module = ast.parse(source)
        self.aliases = {
            alias
            for node in self.module.body
            if isinstance(node, ast.ImportFrom)
            for alias in _creator_aliases(node)
        }
        self.classes: dict[str, set[str] | None] = {}

    def evidence(self, test: str, failure: FailureSite, exc_type: str) -> DomainInput:
        if failure.origin is False:
            return DomainInput("N")
        if not isinstance(failure.origin, tuple):
            return DomainInput("UNKNOWN")
        path, qualname = failure.origin
        if not product_path(path):
            return DomainInput("N")
        if qualname.rsplit(".", 1)[-1] != exc_type:
            return DomainInput("UNKNOWN")
        if path not in self.classes:
            product = read_source(self.tree, path)
            self.classes[path] = (
                set(_class_names(product.tree.body)) if product else None
            )
        names = self.classes[path]
        if names is None:
            return DomainInput("UNKNOWN")
        if qualname not in names:
            return DomainInput("N")
        function = test_function(self.module, test)
        if function is None or failure.line is None:
            return DomainInput("UNKNOWN")
        nodes = list(_body_nodes(function.body))
        if any(
            isinstance(node, ast.Raise)
            and node.lineno == failure.line
            and (failure.column is None or failure.column == node.col_offset)
            for node in nodes
        ):
            return DomainInput("N")
        call = _trigger(nodes, failure.line, failure.column)
        if call is None:
            return DomainInput("UNKNOWN")
        label, identifiers = _input_label(function.body, call, self.aliases)
        return DomainInput(label, exc_type, identifiers)


_SUCCESS = re.compile(
    r"\b(?:accept\w*|allow\w*|succeed\w*|support\w*|handle\w*|fallback|default|"
    r"return\w*|creat\w*|work\w*)\b|\b(?:without|instead of) (?:rais\w*|error\w*)\b",
    re.IGNORECASE,
)
_INPUT_TERMS = _PLACEHOLDERS | {
    "uncreated",
    "unset",
    "unrecognized",
    "unrecognised",
    "unseen",
    "unavailable",
}


def domain_label(evidence: tuple[DomainInput, ...], clause: str) -> str:
    words = set(_words(clause))
    if not evidence or not words:
        return "UNKNOWN"
    labels = set()
    for failure in evidence:
        label = failure.label
        if label == "Y" and (
            words.intersection(_words(failure.exception))
            or (
                _SUCCESS.search(clause)
                and (
                    words.intersection(_INPUT_TERMS)
                    or _PLACEHOLDER_PHRASE.search(" ".join(_words(clause)))
                    or any(
                        re.search(rf"(?<!\w){re.escape(value)}(?!\w)", clause)
                        for value in failure.identifiers
                    )
                    or {"any", "arbitrary", "all"}.intersection(words)
                    and _IDENTIFIERS.intersection(words)
                )
            )
        ):
            label = "N"
        labels.add(label)
    # A test can have several stable failing parameter cases across both runs.
    return "N" if "N" in labels else "Y" if labels == {"Y"} else "UNKNOWN"
