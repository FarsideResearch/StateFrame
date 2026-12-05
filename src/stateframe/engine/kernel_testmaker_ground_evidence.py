"""Public literal evidence for generated-test assertions."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import cached_property

_NUMBER = re.compile(
    r"(?<![\w.+-])[+-]?(?:0x[\da-f_]+|0o[0-7_]+|0b[01_]+"
    r"|(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9][0-9_]*)(?:\.[0-9_]*)?"
    r"|\.[0-9][0-9_]*)(?:e[+-]?[0-9][0-9_]*)?)"
    r"(?!\w|\.[0-9])",
    re.IGNORECASE,
)
_LIST_INDEX = re.compile(r"(?m)^[ \t]*\d+\.[ \t]+")
_SOURCE_HEADER = re.compile(r"(?m)^=== [^\n]+ ===\n")
_EMPTY_STRING = re.compile(r"(?<!['\"])(?:''|\"\")(?!['\"])")


@dataclass(frozen=True, slots=True)
class EmptyContainer:
    spelling: str


@dataclass(frozen=True, slots=True)
class ExceptionName:
    name: str


Literal = str | bytes | int | float | bool | None | EmptyContainer | ExceptionName
Invocation = tuple[str, tuple, tuple]


def normalized(value: Literal) -> tuple[type, object]:
    if type(value) in (int, float):
        return Decimal, Decimal(str(value))
    if isinstance(value, str):
        return str, " ".join(value.split())
    return type(value), value


def literal(node: ast.AST) -> tuple[Literal, ...] | None:
    if isinstance(node, ast.Constant) and (
        node.value is None or type(node.value) in (str, bytes, int, float, bool)
    ):
        return (node.value,)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = node.operand
        if isinstance(operand, ast.Constant) and type(operand.value) in (int, float):
            return (-operand.value if isinstance(node.op, ast.USub) else operand.value,)
    if isinstance(node, (ast.List, ast.Tuple, ast.Dict)) and not any(
        ast.iter_child_nodes(node)
    ):
        return (
            EmptyContainer(
                {ast.List: "[]", ast.Tuple: "()", ast.Dict: "{}"}[type(node)]
            ),
        )
    return None


def imports(node: ast.stmt) -> dict[str, str]:
    if isinstance(node, ast.Import):
        return {
            item.asname or item.name.split(".")[0]: item.name
            if item.asname
            else item.name.split(".")[0]
            for item in node.names
        }
    if isinstance(node, ast.ImportFrom) and node.module and not node.level:
        return {
            item.asname or item.name: f"{node.module}.{item.name}"
            for item in node.names
        }
    return {}


def qualified(node: ast.expr, aliases: dict[str, str]) -> str:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, "")
    if isinstance(node, ast.Attribute) and (base := qualified(node.value, aliases)):
        return f"{base}.{node.attr}"
    return ""


def _argument(node: ast.expr) -> tuple | None:
    if values := literal(node):
        return normalized(values[0])
    if isinstance(node, (ast.List, ast.Tuple)):
        items = tuple(map(_argument, node.elts))
        if None not in items:
            return type(node), items
    return None


def invocation(node: ast.expr, symbol: str) -> Invocation | None:
    if not isinstance(node, ast.Call) or not symbol:
        return None
    args = tuple(map(_argument, node.args))
    keywords = {kw.arg: _argument(kw.value) for kw in node.keywords}
    if None in args or None in keywords or None in keywords.values():
        return None
    return symbol, args, tuple(sorted(keywords.items()))


def _visible_literals(
    source: str,
) -> Iterator[tuple[tuple[type, object], Invocation | None]]:
    try:
        module = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return
    aliases: dict[str, str] = {}
    for node in module.body:
        aliases.update(imports(node))
    # Keep an exact public comparison attached to its input. Reuse of that
    # output for a different input needs an independent public occurrence.
    outputs: dict[ast.AST, Invocation] = {}
    nodes = list(ast.walk(module))
    for node in nodes:
        if not isinstance(node, ast.Compare):
            continue
        for left, right in zip((node.left, *node.comparators), node.comparators):
            for actual, expected in ((left, right), (right, left)):
                if isinstance(actual, ast.Call) and (
                    call := invocation(actual, qualified(actual.func, aliases))
                ):
                    for part in ast.walk(expected):
                        outputs[part] = call
    signed = {
        node.operand
        for node in nodes
        if isinstance(node, ast.UnaryOp) and literal(node)
    }
    for node in nodes:
        if node in signed:
            continue
        if values := literal(node):
            for value in values:
                yield normalized(value), outputs.get(node)


def _comments(source: str) -> Iterator[str]:
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                yield token.string
    except (SyntaxError, tokenize.TokenError):
        return


@dataclass(frozen=True)
class PublicEvidence:
    clause: str
    issue: str
    visible: str

    @cached_property
    def _text(self) -> str:
        comments = (
            comment
            for source in _SOURCE_HEADER.split(self.visible)
            for comment in _comments(source)
        )
        parts = (
            _LIST_INDEX.sub("", self.issue),
            _LIST_INDEX.sub("", self.clause),
            *comments,
        )
        return "\n".join(" ".join(part.split()) for part in parts)

    @cached_property
    def _numbers(self) -> set[Decimal]:
        numbers = set()
        for match in _NUMBER.finditer(self._text):
            token = match[0]
            try:
                if token.lstrip("+-").lower().startswith(("0x", "0b", "0o")):
                    numbers.add(Decimal(int(token, 0)))
                else:
                    numbers.add(Decimal(token.replace(",", "")))
            except (InvalidOperation, ValueError):
                continue
        return numbers

    @cached_property
    def _visible(self) -> dict[tuple[type, object], set[Invocation | None]]:
        index: dict[tuple[type, object], set[Invocation | None]] = {}
        for source in _SOURCE_HEADER.split(self.visible):
            for value, origin in _visible_literals(source):
                index.setdefault(value, set()).add(origin)
        return index

    def mentions(self, value: Literal, call: Invocation | None = None) -> bool:
        if value is None or isinstance(value, bool):
            names = "none|null" if value is None else str(value)
            return bool(re.search(rf"\b(?:{names})\b", self.clause, re.IGNORECASE))
        if isinstance(value, ExceptionName):
            name = re.escape(value.name)
            return bool(
                re.search(rf"(?<!\w){name}(?!\w)", self._text + "\n" + self.visible)
            )
        kind, spelling = normalized(value)
        if kind is Decimal:
            if spelling in self._numbers:
                return True
        elif isinstance(value, EmptyContainer):
            if re.search(r"\s*".join(map(re.escape, value.spelling)), self._text):
                return True
        elif isinstance(value, str):
            if not spelling:
                if _EMPTY_STRING.search(self._text):
                    return True
            elif re.search(rf"(?<!\w){re.escape(spelling)}(?!\w)", self._text):
                return True
        elif isinstance(value, bytes) and repr(value) in self._text:
            return True
        return any(
            origin is None or call is None or origin[0] != call[0] or origin == call
            for origin in self._visible.get((kind, spelling), ())
        )
