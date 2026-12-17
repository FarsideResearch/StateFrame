"""Small pure fact sandbox for the host check validator.

The validator may ask for concrete facts that a careful reader would compute
rather than guess (the weekday of a date, a day count, an arithmetic result).
This module answers those requests from the request text alone. It never
imports, reads or executes product code, tests or checks, never touches the
file system and never calls a model, so an answer depends only on its input.

Fact kinds are registered in ``FACT_KINDS``. A new kind is one pure function
from the request mapping to a short answer string; it raises ``FactError`` when
the request is malformed. Unknown kinds are answered "not available".
"""
from __future__ import annotations

import ast
import datetime
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction

MAX_FACTS = 8
MAX_EXPRESSION_CHARS = 200
MAX_EXPRESSION_NODES = 64
MAX_EXPONENT = 64
MAX_RESULT_DIGITS = 200
MAX_DAY_SPAN = 200 * 366
NOT_AVAILABLE = "not available"
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


class FactError(ValueError):
    """A fact request that cannot be answered from its own text."""


def _date(value: object) -> datetime.date:
    if not isinstance(value, str):
        raise FactError("a date must be written YYYY-MM-DD")
    value = value.strip()
    if len(value) != 10 or value[4] != "-" or value[7] != "-":
        raise FactError("a date must be written YYYY-MM-DD")
    try:
        return datetime.date.fromisoformat(value)
    except ValueError as error:
        raise FactError("not a calendar date") from error


def _day_count(value: object) -> int:
    if type(value) is int:
        days = value
    elif isinstance(value, str):
        raw = value.strip()
        digits = raw[1:] if raw.startswith(("+", "-")) else raw
        if not digits.isascii() or not digits.isdigit() or len(digits) > len(str(MAX_DAY_SPAN)):
            raise FactError("days must be a whole number")
        days = int(raw)
    else:
        raise FactError("days must be a whole number")
    if abs(days) > MAX_DAY_SPAN:
        raise FactError("day count out of range")
    return days


def _weekday_text(day: datetime.date) -> str:
    return f"{_WEEKDAYS[day.weekday()]} (weekday() {day.weekday()} with Monday=0; isoweekday() {day.isoweekday()})"


def weekday(request: Mapping[str, object]) -> str:
    day = _date(request.get("date"))
    return f"{day.isoformat()} is a {_weekday_text(day)}"


def date_add_days(request: Mapping[str, object]) -> str:
    start = _date(request.get("date"))
    days = _day_count(request.get("days"))
    try:
        result = start + datetime.timedelta(days=days)
    except OverflowError as error:
        raise FactError("date out of range") from error
    return f"{start.isoformat()} plus {days} days is {result.isoformat()}, a {_weekday_text(result)}"


def days_between(request: Mapping[str, object]) -> str:
    start = _date(request.get("start"))
    end = _date(request.get("end"))
    return f"from {start.isoformat()} to {end.isoformat()} is {(end - start).days} days"


_BINARY = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_UNARY = (ast.UAdd, ast.USub)


def _number(node: ast.Constant, expression: str) -> Fraction:
    value = node.value
    if type(value) is int:
        return _bounded(Fraction(value))
    if type(value) is float:
        # The parser already rounded the float (possibly to zero). Use its
        # original spelling and bound powers of ten before constructing it.
        literal = ast.get_source_segment(expression, node)
        if not literal:
            raise FactError("missing numeric literal")
        exponent = literal.lower().partition("e")[2]
        if exponent and abs(int(exponent)) > MAX_RESULT_DIGITS:
            raise FactError("exponent out of range")
        return _bounded(Fraction(literal))
    raise FactError("only numbers are allowed")


def _bounded(value: Fraction) -> Fraction:
    if (len(str(abs(value.numerator))) > MAX_RESULT_DIGITS
            or len(str(value.denominator)) > MAX_RESULT_DIGITS):
        raise FactError("result too large")
    return value


def _evaluate(node: ast.AST, expression: str) -> Fraction:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, expression)
    if isinstance(node, ast.Constant):
        return _number(node, expression)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, _UNARY):
        operand = _evaluate(node.operand, expression)
        return -operand if isinstance(node.op, ast.USub) else operand
    if isinstance(node, ast.BinOp) and isinstance(node.op, _BINARY):
        left, right = _evaluate(node.left, expression), _evaluate(node.right, expression)
        op = node.op
        if isinstance(op, ast.Add):
            return _bounded(left + right)
        if isinstance(op, ast.Sub):
            return _bounded(left - right)
        if isinstance(op, ast.Mult):
            return _bounded(left * right)
        if isinstance(op, ast.Pow):
            if right.denominator != 1 or abs(right.numerator) > MAX_EXPONENT:
                raise FactError("exponent must be a whole number up to 64")
            if left == 0 and right < 0:
                raise FactError("division by zero")
            if len(str(abs(left.numerator))) * max(1, abs(right.numerator)) > MAX_RESULT_DIGITS * 2:
                raise FactError("result too large")
            return _bounded(left ** int(right))
        if right == 0:
            raise FactError("division by zero")
        if isinstance(op, ast.Div):
            return _bounded(left / right)
        if isinstance(op, ast.FloorDiv):
            return _bounded(Fraction(left // right))
        return _bounded(left % right)
    raise FactError("only + - * / // % ** and parentheses on numbers are allowed")


def _render_number(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator} (about {float(value):.12g})"


def arithmetic(request: Mapping[str, object]) -> str:
    expression = request.get("expression")
    if not isinstance(expression, str) or not expression.strip():
        raise FactError("an expression is required")
    expression = expression.strip()
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise FactError("expression too long")
    # Only echo arithmetic in the host-computed section, never comments
    # or arbitrary strings supplied with a fact request.
    if any(char not in "0123456789.eE_+-*/%() \t" for char in expression):
        raise FactError("not an arithmetic expression")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError) as error:
        raise FactError("not an arithmetic expression") from error
    if sum(1 for _ in ast.walk(tree)) > MAX_EXPRESSION_NODES:
        raise FactError("expression too long")
    try:
        value = _evaluate(tree, expression)
    except (OverflowError, RecursionError, ZeroDivisionError) as error:
        raise FactError("result out of range") from error
    return f"{expression} = {_render_number(value)}"


# Registered fact kinds. Each function is pure: request mapping in, one line out.
FACT_KINDS: dict[str, Callable[[Mapping[str, object]], str]] = {
    "weekday": weekday,
    "date_add_days": date_add_days,
    "days_between": days_between,
    "arithmetic": arithmetic,
}


def fact_kinds() -> tuple[str, ...]:
    return tuple(FACT_KINDS)


def compute(requests: object) -> list[str]:
    """Answer at most ``MAX_FACTS`` distinct requests, one line each, in request order."""
    if not isinstance(requests, Sequence) or isinstance(requests, (str, bytes, bytearray)):
        return []
    lines: list[str] = []
    seen: set[str] = set()
    for request in requests:
        if len(lines) >= MAX_FACTS:
            break
        if not isinstance(request, Mapping):
            continue
        key = repr(sorted((str(name), repr(value)) for name, value in request.items()))
        if key in seen:
            continue
        seen.add(key)
        kind = request.get("kind")
        label = kind if isinstance(kind, str) and kind.strip() else "unnamed"
        label = " ".join(label.split())[:40]
        handler = FACT_KINDS.get(label)
        if handler is None:
            lines.append(f"{label}: {NOT_AVAILABLE}")
            continue
        try:
            lines.append(f"{label}: {handler(request)}")
        except FactError as error:
            lines.append(f"{label}: {NOT_AVAILABLE} ({error})")
    return lines


__all__ = ["FACT_KINDS", "MAX_FACTS", "NOT_AVAILABLE", "FactError", "compute", "fact_kinds"]
