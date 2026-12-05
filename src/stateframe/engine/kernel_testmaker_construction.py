"""Refuse proven construction errors in an exact generated pytest node."""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

if __package__:
    from .kernel_testmaker_atoms import Span, clause_span
    from .kernel_testmaker_chain import _test_nodes
    from .kernel_testmaker_clause import Clause
    from .kernel_testmaker_source import Function
    from .kernel_testmaker_symbols import (
        Declaration,
        Missing,
        Module,
        Receiver,
        Symbol,
        Symbols,
        dotted,
        signature,
    )
else:
    from kernel_testmaker_atoms import Span, clause_span
    from kernel_testmaker_chain import _test_nodes
    from kernel_testmaker_clause import Clause
    from kernel_testmaker_source import Function
    from kernel_testmaker_symbols import (
        Declaration,
        Missing,
        Module,
        Receiver,
        Symbol,
        Symbols,
        dotted,
        signature,
    )

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_MAX_STEPS = 4096
_MUTATES_BINDINGS = {"delattr", "setattr", "exec", "eval", "patch", "patch.object"}


@dataclass(frozen=True, slots=True)
class Operation:
    entry: Declaration
    call: ast.Call


@dataclass(frozen=True, slots=True)
class Value:
    symbol: Symbol = None
    operation: Operation | None = None
    helper: Helper | None = None
    bound: bool = False
    literal: bool = False


@dataclass(frozen=True, slots=True)
class Helper:
    function: Function
    scope: dict[str, Value]


_UNKNOWN = Value()


@dataclass(frozen=True, slots=True)
class Finding:
    kind: str
    test_node: ast.AST
    name: str
    declaration: str

    def reason(self, node: str, digest: str, span: Span) -> str:
        location = (
            f"{node}:{self.test_node.lineno}-{self.test_node.end_lineno}@{digest}"
        )
        issue = (
            f"{span.source_id}:{span.start_byte}-{span.end_byte}@{span.source_sha256}"
        )
        return f"{self.kind} {self.name} | test {location} | declaration {self.declaration} | clause {issue}"


class _Stopped(Exception):
    """Static evaluation encountered the first construction error or an unknown prerequisite."""

    def __init__(self, finding: Finding | None = None):
        super().__init__()
        self.finding = finding


class _Walk:
    def __init__(self, symbols: Symbols, clause: Clause):
        self.symbols = symbols
        self.clause = clause
        self.steps = 0
        self.helpers: set[Function] = set()
        self.observations: list[tuple[Operation, ast.expr | None]] = []
        self.uncertain_observation = False
        self.calls = 0

    def _step(self) -> None:
        self.steps += 1
        if self.steps > _MAX_STEPS:
            raise _Stopped

    def _missing(self, symbol: Symbol, node: ast.AST, kind: str) -> Symbol:
        if isinstance(symbol, Missing):
            if self.clause.requests_missing(symbol):
                # A requested missing surface is eligible. We cannot infer anything
                # about operations that would run only after that prerequisite.
                raise _Stopped
            raise _Stopped(
                Finding(kind, node, symbol.name, symbol.source.location(symbol.node))
            )
        return symbol

    def _imports(
        self, stmt: ast.Import | ast.ImportFrom, env: dict[str, Value]
    ) -> None:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                module = self._missing(
                    self.symbols.import_module(alias.name), stmt, "wrong_import"
                )
                head = alias.name.split(".")[0]
                env[alias.asname or head] = Value(
                    module if alias.asname else self.symbols.module(head)
                )
            return
        if any(alias.name == "*" for alias in stmt.names):
            env.clear()
            return
        base = self.symbols.import_module(stmt.module or "") if not stmt.level else None
        for alias in stmt.names:
            # Preserve a request for an exact surface in a missing submodule.
            if isinstance(base, Missing):
                target: Symbol = Missing(f"{stmt.module}.{alias.name}", base.source)
            else:
                target = (
                    self.symbols.member(base, alias.name)
                    if isinstance(base, Module)
                    else None
                )
            env[alias.asname or alias.name] = Value(
                self._missing(target, stmt, "wrong_import")
            )

    def statements(self, body: list[ast.stmt], env: dict[str, Value]) -> Value:
        for stmt in body:
            self._step()
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                self._imports(stmt, env)
            elif isinstance(stmt, _FUNCTIONS):
                env[stmt.name] = (
                    Value(helper=Helper(stmt, env))
                    if not stmt.decorator_list
                    else _UNKNOWN
                )
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                value = self.expression(stmt.value, env)
                targets = (
                    stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                )
                for target in targets:
                    self._assign(target, value, env)
            elif isinstance(stmt, ast.Assert):
                self._observe(stmt.test, env)
            elif isinstance(stmt, ast.Expr):
                self.expression(stmt.value, env)
            elif isinstance(stmt, ast.Return):
                return self.expression(stmt.value, env)
            elif isinstance(stmt, ast.Pass):
                continue
            elif isinstance(stmt, ast.ClassDef):
                env[stmt.name] = _UNKNOWN
            else:
                # Control flow, fixture manipulation and nonlocal bindings can
                # change both names and which operations the node reaches.
                env.clear()
                self.uncertain_observation = True
        return _UNKNOWN

    def _assign(self, target: ast.expr, value: Value, env: dict[str, Value]) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = value
        else:
            # Unpacking and writes through a receiver can alias existing bindings.
            env.clear()
            self.uncertain_observation = True

    def expression(self, node: ast.expr | None, env: dict[str, Value]) -> Value:
        self._step()
        if isinstance(node, ast.Name):
            return env.get(node.id, _UNKNOWN)
        if isinstance(node, ast.Constant):
            return Value(literal=True)
        if isinstance(node, ast.Attribute):
            owner = self.expression(node.value, env)
            member = self._missing(
                self.symbols.attribute(owner.symbol, node.attr), node, "absent_member"
            )
            return Value(member, bound=isinstance(owner.symbol, Receiver))
        if isinstance(node, ast.Call):
            return self._call(node, env)
        if isinstance(node, ast.Await):
            return self.expression(node.value, env)
        if isinstance(node, ast.Subscript):
            self.expression(node.value, env)
            self.expression(node.slice, env)
            return _UNKNOWN
        if isinstance(node, ast.NamedExpr):
            value = self.expression(node.value, env)
            self._assign(node.target, value, env)
            return value
        if isinstance(
            node, (ast.BinOp, ast.UnaryOp, ast.Tuple, ast.List, ast.Set, ast.Dict)
        ):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.expr):
                    self.expression(child, env)
        return _UNKNOWN

    def _call(self, node: ast.Call, env: dict[str, Value]) -> Value:
        self.calls += 1
        reference = dotted(node.func)
        if reference in _MUTATES_BINDINGS or reference.rpartition(".")[2] in {
            "delattr",
            "setattr",
        }:
            raise _Stopped
        target = self.expression(node.func, env)
        args = [self.expression(arg, env) for arg in node.args]
        keyword_values = [self.expression(kw.value, env) for kw in node.keywords]
        if any(isinstance(arg, ast.Starred) for arg in node.args) or any(
            kw.arg is None for kw in node.keywords
        ):
            return _UNKNOWN
        kwargs = {
            kw.arg: value
            for kw, value in zip(node.keywords, keyword_values)
            if kw.arg is not None
        }
        if target.helper is not None:
            return self._helper(target.helper, args, kwargs)
        decl = target.symbol
        if not isinstance(decl, Declaration):
            return _UNKNOWN
        constructor = isinstance(decl.node, ast.ClassDef)
        spec = (
            self.symbols.constructor(decl)
            if constructor
            else signature(decl, bound=target.bound)
        )
        if spec is None:
            return _UNKNOWN
        try:
            spec.bind(*args, **kwargs)
        except TypeError:
            if self.clause.requests_shape(decl, node, spec):
                raise _Stopped from None
            raise _Stopped(
                Finding(
                    "incompatible_arguments",
                    node,
                    decl.name,
                    decl.source.location(decl.node),
                )
            ) from None
        return Value(Receiver(decl) if constructor else None, Operation(decl, node))

    def _helper(
        self,
        helper: Helper,
        args: list[Value],
        kwargs: dict[str, Value],
    ) -> Value:
        function = helper.function
        if function in self.helpers or len(self.helpers) >= 12:
            return _UNKNOWN
        params = function.args
        names = [arg.arg for arg in params.args]
        # Interpret straightforward helper bodies without guessing defaults or scopes.
        if (
            params.posonlyargs
            or params.kwonlyargs
            or params.vararg
            or params.kwarg
            or len(args) > len(names)
            or set(names[: len(args)]) & kwargs.keys()
            or set(names) != set(names[: len(args)]) | kwargs.keys()
        ):
            return _UNKNOWN
        locals_ = {**helper.scope, **dict(zip(names, args)), **kwargs}
        for item in _local_names(function.body):
            if item not in names:
                locals_[item] = _UNKNOWN
        self.helpers.add(function)
        try:
            return self.statements(function.body, locals_)
        finally:
            self.helpers.remove(function)

    def _observe(self, expr: ast.expr, env: dict[str, Value]) -> None:
        terms = []
        if isinstance(expr, ast.Compare):
            terms = [expr.left, expr.comparators[0]]
        elif isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
            terms = [expr.operand]
        else:
            terms = [expr]
        values = [self.expression(term, env) for term in terms]
        expected = (
            expr.comparators[0]
            if isinstance(expr, ast.Compare)
            and len(expr.ops) == 1
            and isinstance(expr.ops[0], ast.Eq)
            else None
        )
        operations = [
            value.operation for value in values if value.operation is not None
        ]
        if not operations or any(
            value.operation is None and not value.literal for value in values
        ):
            self.uncertain_observation = True
        self.observations.extend(
            (operation, expected if operation is values[0].operation else None)
            for operation in operations
        )

    def mismatch(self) -> Finding | None:
        if self.uncertain_observation or not self.observations:
            return None
        if len({op.entry.name for op, _ in self.observations}) != 1:
            return None
        if (expected := self.clause.entry) is not None:
            actual = self.observations[0][0]
            if actual.entry.name != expected.name:
                return Finding(
                    "wrong_operation",
                    actual.call,
                    f"{actual.entry.name} != {expected.name}",
                    f"{actual.entry.source.location(actual.entry.node)} / {expected.source.location(expected.node)}",
                )
        if self.calls == 1:
            for operation, literal in self.observations:
                if self.clause.contradicts_example(
                    operation.entry, operation.call, literal
                ):
                    return Finding(
                        "wrong_expectation",
                        operation.call,
                        operation.entry.name,
                        operation.entry.source.location(operation.entry.node),
                    )
        return None


def _local_names(body: list[ast.stmt]) -> set[str]:
    names = set()
    for stmt in body:
        if isinstance(stmt, (*_FUNCTIONS, ast.ClassDef)):
            names.add(stmt.name)
            continue
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(
                node.ctx, (ast.Store, ast.Del)
            ):
                names.add(node.id)
            elif isinstance(node, ast.Import):
                names.update(
                    alias.asname or alias.name.split(".")[0] for alias in node.names
                )
            elif isinstance(node, ast.ImportFrom):
                names.update(alias.asname or alias.name for alias in node.names)
    return names


def construction_refusal(
    candidate: Mapping[str, object], root: Path, issue_text: str
) -> str | None:
    """Return a span-backed refusal or allow the candidate when evidence is incomplete."""
    source, operands, clause = (
        candidate.get(key) for key in ("test_source", "operands", "clause")
    )
    if (
        not isinstance(source, Mapping)
        or not isinstance(operands, list)
        or len(operands) != 1
        or not isinstance(operands[0], Mapping)
        or not isinstance(clause, str)
        or not re.fullmatch(r"[0-9]{1,10}", clause)
    ):
        return None
    code, path, node = source.get("code"), source.get("path"), operands[0].get("symbol")
    if (
        not isinstance(code, str)
        or not isinstance(path, str)
        or not isinstance(node, str)
        or not node.startswith(f"{path}::")
        or len(code) > 1024 * 1024
    ):
        return None
    try:
        span = clause_span(issue_text, int(clause))
        if span is None or candidate.get("source") != asdict(span):
            return None
        module = ast.parse(code)
        tests = list(_test_nodes(module.body))
        if len(tests) != 1 or tests[0][0] != node[len(path) + 2 :]:
            return None
        selected = tests[0][1]
        symbols = Symbols(root)
        walk = _Walk(symbols, Clause(span.quote, symbols))
        env: dict[str, Value] = {}
        try:
            walk.statements(module.body, env)
            if selected.decorator_list:
                return None
            env = env.copy()
            env.update(dict.fromkeys(_local_names(selected.body), _UNKNOWN))
            env.update(
                dict.fromkeys(
                    (
                        arg.arg
                        for arg in [
                            *selected.args.posonlyargs,
                            *selected.args.args,
                            *selected.args.kwonlyargs,
                        ]
                    ),
                    _UNKNOWN,
                )
            )
            walk.statements(selected.body, env)
            finding = walk.mismatch()
        except _Stopped as stop:
            finding = stop.finding
        if finding is not None:
            return finding.reason(node, sha256(code.encode("utf-8")).hexdigest(), span)
    except (OSError, RecursionError, SyntaxError, ValueError):
        return None
    return None


def isolated_candidate(
    path: str,
    name: str,
    code: str,
    number: int,
    issue: str,
) -> dict[str, object] | None:
    """Bind a producer's already isolated module to its verified issue span."""
    span = clause_span(issue, number)
    if span is None:
        return None
    return {
        "clause": str(number),
        "source": asdict(span),
        "operands": [{"label": "pytest_node", "symbol": f"{path}::{name}"}],
        "test_source": {"path": path, "code": code, "framework": "pytest"},
    }
