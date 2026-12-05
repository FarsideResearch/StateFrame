"""Check the expectation at each executed generated-test assertion failure."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from .kernel_testmaker_domain import FailureSite
    from .kernel_testmaker_exec import AssertionFailure
    from .kernel_testmaker_ground_evidence import (
        ExceptionName,
        Invocation,
        Literal,
        PublicEvidence,
        imports,
        invocation,
        literal,
        qualified,
    )
    from .kernel_testmaker_source import test_function
    from .kernel_testmaker_symbols import Symbols
else:
    from kernel_testmaker_domain import FailureSite
    from kernel_testmaker_exec import AssertionFailure
    from kernel_testmaker_ground_evidence import (
        ExceptionName,
        Invocation,
        Literal,
        PublicEvidence,
        imports,
        invocation,
        literal,
        qualified,
    )
    from kernel_testmaker_source import test_function
    from kernel_testmaker_symbols import Symbols

_PURE = frozenset(
    {
        "abs",
        "all",
        "any",
        "bool",
        "bytes",
        "dict",
        "divmod",
        "float",
        "frozenset",
        "int",
        "len",
        "list",
        "max",
        "min",
        "ord",
        "pow",
        "repr",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
    }
)
_PURE_METHODS = frozenset(
    {
        "capitalize",
        "casefold",
        "count",
        "endswith",
        "find",
        "format",
        "get",
        "index",
        "join",
        "lower",
        "lstrip",
        "replace",
        "rfind",
        "rsplit",
        "rstrip",
        "split",
        "startswith",
        "strip",
        "swapcase",
        "title",
        "upper",
    }
)
_BINARY_ASSERTIONS = {
    "assertEqual": ("first", "second"),
    "assertNotEqual": ("first", "second"),
    "assertAlmostEqual": ("first", "second"),
    "assertNotAlmostEqual": ("first", "second"),
    "assertGreater": ("a", "b"),
    "assertGreaterEqual": ("a", "b"),
    "assertLess": ("a", "b"),
    "assertLessEqual": ("a", "b"),
    "assertIs": ("expr1", "expr2"),
    "assertIsNot": ("expr1", "expr2"),
    "assertIn": ("member", "container"),
    "assertNotIn": ("member", "container"),
    "assertListEqual": ("list1", "list2"),
    "assertTupleEqual": ("tuple1", "tuple2"),
    "assertDictEqual": ("d1", "d2"),
    "assertSetEqual": ("set1", "set2"),
    "assertSequenceEqual": ("seq1", "seq2"),
    "assertCountEqual": ("first", "second"),
    "assertRegex": ("text", "expected_regex"),
    "assertNotRegex": ("text", "unexpected_regex"),
}
_UNARY_ASSERTIONS: dict[str, Literal] = {
    "assertTrue": True,
    "assertFalse": False,
    "assertIsNone": None,
    "assertIsNotNone": None,
}
_RAISES = {"assertRaises", "assertRaisesRegex", "assertRaisesRegexp"}
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_COMPUTATIONS = (
    ast.BinOp,
    ast.UnaryOp,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.Subscript,
    ast.Slice,
    ast.FormattedValue,
    ast.JoinedStr,
    ast.Starred,
)

@dataclass(frozen=True, slots=True)
class _Value:
    literals: tuple[Literal, ...] = ()
    known: bool = True
    product: bool = False
    call: Invocation | None = None
    mutable: bool = False


_UNKNOWN = _Value(known=False)


def _combine(values: list[_Value], *, mutable: bool = False) -> _Value:
    return _Value(
        tuple(item for value in values for item in value.literals),
        all(value.known for value in values),
        any(value.product for value in values),
        mutable=mutable or any(value.mutable for value in values),
    )


def _argument(call: ast.Call, position: int, name: str) -> ast.expr | None:
    if position < len(call.args):
        return call.args[position]
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def _covers(node: ast.expr | ast.stmt, site: FailureSite) -> bool:
    line = site.line
    if line is None or not node.lineno <= line <= node.end_lineno:
        return False
    if site.column is None:
        return True
    return (
        (node.lineno, node.col_offset)
        <= (line, site.column)
        < (node.end_lineno, node.end_col_offset)
    )


def _exceptions(node: ast.expr | None) -> _Value:
    if isinstance(node, ast.Name):
        return _Value((ExceptionName(node.id),))
    if isinstance(node, ast.Attribute):
        return _Value((ExceptionName(node.attr),))
    if isinstance(node, ast.Tuple) and node.elts:
        return _combine([_exceptions(item) for item in node.elts])
    return _UNKNOWN


class _Bindings:
    def __init__(self, symbols: Symbols):
        self.symbols = symbols
        self.aliases: dict[str, str] = {}
        self.values: dict[str, _Value] = {}

    def _product(self, symbol: str) -> bool:
        while symbol:
            if self.symbols.module(symbol) is not None:
                return True
            symbol = symbol.rpartition(".")[0]
        return False

    def _call(self, node: ast.Call) -> _Value:
        symbol = qualified(node.func, self.aliases)
        if self._product(symbol):
            return _Value(product=True, call=invocation(node, symbol))
        if isinstance(node.func, ast.Attribute) and self.value(node.func.value).product:
            return _Value(product=True)
        args = [*node.args, *(kw.value for kw in node.keywords)]
        builtin = symbol[9:] if symbol.startswith("builtins.") else ""
        if isinstance(node.func, ast.Name) and node.func.id not in self.values:
            builtin = node.func.id
        if builtin in _PURE:
            return _combine(
                [self.value(arg) for arg in args],
                mutable=builtin in {"dict", "list", "set", "sorted"},
            )
        if symbol == "pytest.approx":
            return _combine([self.value(arg) for arg in args])
        if isinstance(node.func, ast.Attribute) and node.func.attr in _PURE_METHODS:
            return _combine(
                [self.value(node.func.value), *(self.value(arg) for arg in args)]
            )
        return _UNKNOWN

    def value(self, node: ast.expr | None) -> _Value:
        if node is None:
            return _UNKNOWN
        if values := literal(node):
            return _Value(
                values, mutable=isinstance(node, (ast.List, ast.Set, ast.Dict))
            )
        if isinstance(node, ast.Name):
            return self.values.get(node.id, _UNKNOWN)
        if isinstance(node, ast.Call):
            return self._call(node)
        if isinstance(node, ast.Attribute):
            return (
                _Value(product=True)
                if (
                    self.value(node.value).product
                    or self._product(qualified(node, self.aliases))
                )
                else _UNKNOWN
            )
        if isinstance(node, (ast.Await, ast.NamedExpr)):
            return self.value(node.value)
        if isinstance(node, _COMPUTATIONS):
            return _combine(
                [
                    self.value(child)
                    for child in ast.iter_child_nodes(node)
                    if isinstance(child, ast.expr)
                ],
                mutable=isinstance(node, (ast.List, ast.Set, ast.Dict)),
            )
        return _UNKNOWN

    def _store(self, name: str, value: _Value) -> None:
        self.aliases.pop(name, None)
        self.values[name] = value

    def _invalidate(self, node: ast.AST) -> None:
        for child in ast.walk(node):
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                for name in imports(child):
                    self._store(name, _UNKNOWN)
            if isinstance(child, ast.Name):
                value = self.values.get(child.id, _UNKNOWN)
                if isinstance(child.ctx, (ast.Store, ast.Del)):
                    self._store(child.id, _UNKNOWN)
                elif value.mutable:
                    # A branch or opaque call may mutate a container through an alias.
                    for name, alias in self.values.copy().items():
                        if alias is value:
                            self._store(name, _UNKNOWN)

    def _invalidate_call_arguments(self, node: ast.AST | None) -> None:
        if node is None:
            return
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                value = self._call(child)
                if not value.known or value.product:
                    self._invalidate(child)

    def statements(self, body: list[ast.stmt], line: int) -> None:
        for node in body:
            if node.lineno > line:
                break
            if node.end_lineno >= line:
                # Only follow the block containing the actual failure site.
                for field in ("body", "orelse", "finalbody"):
                    block = getattr(node, field, [])
                    if block and block[0].lineno <= line <= block[-1].end_lineno:
                        if isinstance(
                            node,
                            (ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar),
                        ):
                            self._invalidate(node)
                        self.statements(block, line)
                        break
                else:
                    if isinstance(node, (ast.Try, ast.TryStar, ast.Match)):
                        self._invalidate(node)
                break
            if aliases := imports(node):
                for name in aliases:
                    self._store(name, _UNKNOWN)
                self.aliases.update(aliases)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                self._invalidate_call_arguments(node.value)
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                value = self.value(node.value)
                for target in targets:
                    if isinstance(target, ast.Name):
                        self._store(target.id, value)
                    else:
                        self._invalidate(target)
            elif isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
                self._store(node.name, _UNKNOWN)
            elif isinstance(node, (ast.Assert, ast.Expr)):
                self._invalidate_call_arguments(node)
            else:
                self._invalidate(node)


class Grounding:
    """Use the recorded failure position and trace expectation inputs without running test code."""

    def __init__(self, workspace: Path, clause: str, issue: str, visible: str):
        self.symbols = Symbols(workspace)
        self.public = PublicEvidence(clause, issue, visible)

    def _grounded(self, value: _Value, call: Invocation | None = None) -> bool:
        return value.known and all(
            self.public.mentions(item, call) for item in value.literals
        )

    def _comparison(self, left: _Value, right: _Value) -> bool:
        if left.product and not right.product:
            return self._grounded(right, left.call)
        if right.product and not left.product:
            return self._grounded(left, right.call)
        return self._grounded(left) and self._grounded(right)

    def _assertion(
        self, node: ast.expr, bindings: _Bindings, *, truth: bool = True
    ) -> bool:
        if isinstance(node, ast.Compare):
            return all(
                self._comparison(bindings.value(left), bindings.value(right))
                for left, right in zip((node.left, *node.comparators), node.comparators)
            )
        if isinstance(node, ast.BoolOp):
            return all(
                self._assertion(item, bindings, truth=truth) for item in node.values
            )
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return self._assertion(node.operand, bindings, truth=not truth)
        value = bindings.value(node)
        return (value.product or self._grounded(value)) and self.public.mentions(truth)

    def _check_call(self, node: ast.Call, bindings: _Bindings) -> bool:
        name = node.func.attr if isinstance(node.func, ast.Attribute) else ""
        if qualified(node.func, bindings.aliases) == "pytest.raises" or name in _RAISES:
            exception = _exceptions(_argument(node, 0, "expected_exception"))
            match = (
                next((kw.value for kw in node.keywords if kw.arg == "match"), None)
                if name not in _RAISES
                else _argument(node, 1, "expected_regex")
                if name != "assertRaises"
                else None
            )
            return self._grounded(exception) and (
                match is None or self._grounded(bindings.value(match))
            )
        if name in _UNARY_ASSERTIONS:
            return self.public.mentions(_UNARY_ASSERTIONS[name])
        if name in _BINARY_ASSERTIONS:
            left, right = _BINARY_ASSERTIONS[name]
            operands_grounded = self._comparison(
                bindings.value(_argument(node, 0, left)),
                bindings.value(_argument(node, 1, right)),
            )
            if name in {"assertAlmostEqual", "assertNotAlmostEqual"}:
                options = [_argument(node, 2, "places"), _argument(node, 4, "delta")]
                return operands_grounded and all(
                    value is None or self._grounded(bindings.value(value))
                    for value in options
                )
            return operands_grounded
        return False

    def _failure(
        self, module: ast.Module, selector: str, failure: AssertionFailure
    ) -> bool:
        site, exception, product_exception = failure
        ordinary_assertion = exception == "AssertionError" and not product_exception
        if site is None or site.line is None:
            return not ordinary_assertion and exception != "Failed"
        function = test_function(module, selector)
        if function is None:
            return not ordinary_assertion and exception != "Failed"
        bindings = _Bindings(self.symbols)
        bindings.statements(
            module.body, max(node.end_lineno for node in module.body) + 1
        )
        for arg in ast.walk(function.args):
            if isinstance(arg, ast.arg):
                bindings._store(arg.arg, _UNKNOWN)
        bindings.statements(function.body, site.line)
        nodes = list(ast.walk(function))
        if ordinary_assertion:
            assertions = [
                node
                for node in nodes
                if isinstance(node, ast.Assert) and _covers(node, site)
            ]
            if assertions:
                return all(self._assertion(node.test, bindings) for node in assertions)
        contexts = []
        for node in nodes:
            if isinstance(node, (ast.With, ast.AsyncWith)) and _covers(node, site):
                contexts.extend(
                    item.context_expr
                    for item in node.items
                    if isinstance(item.context_expr, ast.Call)
                )
        for call in reversed(contexts):
            if qualified(call.func, bindings.aliases) == "pytest.raises" or (
                isinstance(call.func, ast.Attribute) and call.func.attr in _RAISES
            ):
                return self._check_call(call, bindings)
        if not ordinary_assertion and exception != "Failed":
            return True
        calls = [
            node
            for node in nodes
            if isinstance(node, ast.Call)
            and _covers(node, site)
            and (
                qualified(node.func, bindings.aliases) == "pytest.raises"
                or isinstance(node.func, ast.Attribute)
                and node.func.attr.startswith("assert")
            )
        ]
        return bool(calls) and all(self._check_call(node, bindings) for node in calls)

    def accepts(
        self, source: str, selector: str, failures: tuple[AssertionFailure, ...]
    ) -> bool:
        try:
            module = ast.parse(source)
            return all(self._failure(module, selector, failure) for failure in failures)
        except (SyntaxError, ValueError, RecursionError):
            return False
