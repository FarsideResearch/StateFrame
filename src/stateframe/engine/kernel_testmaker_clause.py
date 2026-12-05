"""Interpret only exact generated-test API bindings and structured clause examples."""

from __future__ import annotations

import ast
import inspect
import re

if __package__:
    from .kernel_testmaker_symbols import Declaration, Missing, Module, Symbols, dotted
else:
    from kernel_testmaker_symbols import Declaration, Missing, Module, Symbols, dotted

_DOTTED = re.compile(r"(?<![\w.])(?:[^\W\d]\w*\.)+[^\W\d]\w*(?!\w|\.[^\W\d])")
_CODE = re.compile(r"`([^`\n]+)`")
_KEYWORD = re.compile(
    r"`(\w+)`\s+(?:keyword|parameter|argument)\b|"
    r"\b(?:keyword|parameter|argument)\s+`(\w+)`",
    re.IGNORECASE,
)


class Clause:
    def __init__(self, quote: str, symbols: Symbols):
        self.symbols = symbols
        self.surfaces = set(_DOTTED.findall(quote))
        self.calls: list[ast.Call] = []
        self.examples: list[ast.Compare] = []
        self.keywords = {before or after for before, after in _KEYWORD.findall(quote)}
        for snippet in _CODE.findall(quote):
            if snippet.isidentifier():
                self.surfaces.add(snippet)
                continue
            try:
                expr = ast.parse(snippet, mode="eval").body
            except (SyntaxError, ValueError, RecursionError):
                continue
            if (
                isinstance(expr, ast.Call)
                and not any(isinstance(arg, ast.Starred) for arg in expr.args)
                and all(kw.arg is not None for kw in expr.keywords)
            ):
                self.calls.append(expr)
            elif (
                isinstance(expr, ast.Compare)
                and _literal_example(expr)
                and re.fullmatch(
                    r"(?:\s*\d+\.\s+)?(?:Example:\s*)?`"
                    + re.escape(snippet)
                    + r"`\.?\s*",
                    quote,
                    flags=re.IGNORECASE,
                )
            ):
                self.examples.append(expr)

        # A single explicit local callable is an exact binding. Several references
        # to other operations make the clause-to-entry relationship ambiguous.
        qualified = {name for name in self.surfaces if "." in name}
        declarations = {
            item.name: item
            for name in sorted(qualified)
            if isinstance(item := symbols.qualified(name), Declaration)
        }
        self.entry = (
            next(iter(declarations.values()))
            if len(declarations) == 1
            and all(
                isinstance(symbols.qualified(name), (Declaration, Module))
                for name in qualified
            )
            else None
        )

    def _names(self, surface: str, symbol: Declaration | Missing) -> bool:
        if surface == symbol.name:
            return True
        if "." not in surface:
            return surface == symbol.name.rsplit(".", 1)[-1]
        resolved = self.symbols.qualified(surface)
        return isinstance(resolved, type(symbol)) and resolved.name == symbol.name

    def requests_missing(self, missing: Missing) -> bool:
        return any(
            self._names(surface, missing) or surface.startswith(missing.name + ".")
            for surface in self.surfaces
        )

    def requests_shape(
        self,
        declaration: Declaration,
        call: ast.Call,
        spec: inspect.Signature,
    ) -> bool:
        if any(
            self._names(dotted(public.func), declaration)
            and _shape(public) == _shape(call)
            for public in self.calls
        ):
            return True
        if self.entry != declaration:
            return False
        keywords = {kw.arg for kw in call.keywords if kw.arg is not None}
        added = keywords - spec.parameters.keys()
        if not added or not added <= self.keywords:
            return False
        try:
            spec.bind(*call.args, **dict.fromkeys(keywords - added))
        except TypeError:
            return False
        return True

    def contradicts_example(
        self,
        entry: Declaration,
        call: ast.Call,
        literal: ast.expr | None,
    ) -> bool:
        observed = _literal_key(literal) if literal is not None else None
        if (
            observed is None
            or isinstance(entry.node, ast.ClassDef)
            or self.symbols.module(entry.name.rpartition(".")[0]) is None
        ):
            return False
        return any(
            isinstance(example.left, ast.Call)
            and "." in dotted(example.left.func)
            and self._names(dotted(example.left.func), entry)
            and _literal_args(example.left) == _literal_args(call)
            and _literal_key(example.comparators[0]) != observed
            for example in self.examples
        )


def _shape(call: ast.Call) -> tuple[int, frozenset[str | None]]:
    return len(call.args), frozenset(keyword.arg for keyword in call.keywords)


def _literal_key(node: ast.expr) -> tuple[type, object] | None:
    if isinstance(node, ast.Constant) and type(node.value) in (
        str,
        int,
        float,
        bool,
        type(None),
    ):
        return type(node.value), node.value
    return None


def _literal_example(expr: ast.Compare) -> bool:
    return (
        isinstance(expr.left, ast.Call)
        and bool(dotted(expr.left.func))
        and len(expr.ops) == 1
        and isinstance(expr.ops[0], ast.Eq)
        and _literal_key(expr.comparators[0]) is not None
        and _literal_args(expr.left) is not None
    )


def _literal_args(call: ast.Call) -> tuple | None:
    args = tuple(_literal_key(arg) for arg in call.args)
    kwargs = tuple(
        sorted(
            (
                (keyword.arg or "", _literal_key(keyword.value))
                for keyword in call.keywords
            ),
            key=lambda item: item[0],
        )
    )
    if None in args or any(not key or value is None for key, value in kwargs):
        return None
    return args, kwargs
