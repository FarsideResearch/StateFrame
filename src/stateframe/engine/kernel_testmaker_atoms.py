"""Ground generated pytest functions in public issue text for atom admission."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final

from stateframe.engine.kernel_decomp_atoms import (
    TESTMAKER_GENERATOR_VERSION,
    atom_witness_path,
)
from stateframe.engine.kernel_testmaker_chain import _symbol, _test_nodes

if TYPE_CHECKING:
    from kernel_testmaker_filters import LabeledTest

_CLAUSE: Final = re.compile(
    r"^\s*(\d+)\.\s+(.+?)(?=^\s*\d+\.\s|^#|\Z)", re.MULTILINE | re.DOTALL
)
_ISSUE_SOURCE: Final = "issue"
_GENERATED_DIRECTORY: Final = "tests/stateframe_generated"
_Function = ast.FunctionDef | ast.AsyncFunctionDef
_Definition = _Function | ast.ClassDef


@dataclass(frozen=True, slots=True)
class Span:
    """The full regex match, bound to exact byte offsets in a UTF-8 issue."""

    source_id: str
    source_sha256: str
    start_byte: int
    end_byte: int
    quote: str


def clause_span(issue_text: str, clause_number: int) -> Span | None:
    """Find the clause's raw match, using the last duplicate as the JIT matcher does."""
    match = None
    for candidate in _CLAUSE.finditer(issue_text):
        if int(candidate[1]) == clause_number:
            match = candidate
    if match is None or not match[2].strip():
        return None

    quote = match[0]
    start_byte = len(issue_text[:match.start()].encode("utf-8"))
    return Span(
        source_id=_ISSUE_SOURCE,
        source_sha256=hashlib.sha256(issue_text.encode("utf-8")).hexdigest(),
        start_byte=start_byte,
        end_byte=start_byte + len(quote.encode("utf-8")),
        quote=quote,
    )


def _generated_path(path: str) -> str:
    """Qualify a module filename or check a prequalified generated path."""
    if "/" not in path:
        path = f"{_GENERATED_DIRECTORY}/{path}"
    if (
        not path.startswith(f"{_GENERATED_DIRECTORY}/")
        or not path.endswith(".py")
        or not path.isprintable()
        or any(char in path for char in "\\:")
        or any(part in {"", ".", ".."} for part in path.split("/"))
    ):
        raise ValueError("invalid generated test path")
    return path


def _test_blocks(
    body: list[ast.stmt], tests: set[_Function], parents: tuple[ast.ClassDef, ...] = (),
) -> Iterator[tuple[_Function, tuple[_Definition, ...]]]:
    """Find the class definitions that enclose each collected function."""
    for node in body:
        if isinstance(node, ast.ClassDef):
            yield from _test_blocks(node.body, tests, (*parents, node))
        elif isinstance(node, _Function) and node in tests:
            yield node, (*parents, node)


def _definition_lines(node: _Definition, lines: list[str]) -> slice:
    start = node.lineno - 1
    if node.decorator_list:
        start = node.decorator_list[0].lineno - 1
        # The first expression can start on a later line in a parenthesized decorator.
        while not lines[start].lstrip(" \t\f").startswith("@"):
            start -= 1
    return slice(start, node.end_lineno)


def _single_test_modules(code: str) -> dict[str, str]:
    try:
        tree = ast.parse(code)
        definitions = list(_test_nodes(tree.body))
        blocks = dict(_test_blocks(tree.body, {test for _, test in definitions}))
    except (SyntaxError, ValueError, RecursionError):
        return {}

    lines = io.StringIO(code, newline="").readlines()
    selector_counts = Counter(name for name, _ in definitions)
    modules: dict[str, str] = {}
    for name, test in definitions:
        block = blocks[test]
        if selector_counts[name] != 1 or not test.name.startswith("test_"):
            continue
        if any(
            _symbol(decorator) == "parametrize"
            for definition in block
            for decorator in definition.decorator_list
        ):
            # The witness rail addresses a plain node ID without a parameter suffix.
            continue
        kept = set(block)
        removed = {
            next(node for node in sibling if node not in kept)
            for other, sibling in blocks.items()
            if other is not test
        }
        isolated = lines.copy()
        for node in removed:
            line_slice = _definition_lines(node, lines)
            isolated[line_slice] = [""] * (line_slice.stop - line_slice.start)
        modules[name] = "".join(isolated)
    return modules


def build_atoms(
    issue_text: str,
    clause_number: int,
    labeled: Sequence[LabeledTest],
    codes: Mapping[str, tuple[str, str]],
) -> list[dict[str, object]]:
    """Give each isolatable labeled function its own witness file and pytest selector."""
    span = clause_span(issue_text, clause_number)
    if span is None:
        return []

    clause = str(clause_number)
    source = asdict(span)
    records: list[dict[str, object]] = []
    generations: dict[str, tuple[str, dict[str, str]]] = {}
    for test in labeled:
        if test.gen not in generations:
            path, code = codes[test.gen]
            if not code.strip():
                raise ValueError("generated test source must be nonblank")
            generations[test.gen] = _generated_path(path), _single_test_modules(code)
        original_path, modules = generations[test.gen]
        if (code := modules.get(test.name)) is None:
            continue
        code_digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
        original_node = f"{original_path}::{test.name}"
        identity = json.dumps((clause, original_node, code_digest), separators=(",", ":"))
        atom_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        path = atom_witness_path(atom_id)
        records.append({
            "atom_id": atom_id,
            "clause": clause,
            "source": source.copy(),
            "kind": "value",
            "operands": [{"label": "pytest_node", "symbol": f"{path}::{test.name}"}],
            "expected": {"value": "pass", "basis": source.copy()},
            "revision": span.source_sha256,
            "test_source": {"path": path, "code": code, "framework": "pytest"},
            "validity": {
                "generator_version": TESTMAKER_GENERATOR_VERSION,
                "labels": {
                    "f_iface": test.f_iface,
                    "iface_src": test.iface_src,
                    "f_agree": test.f_agree,
                    "f_visible": test.f_visible,
                    "f_domain_err": test.f_domain_err,
                },
                "kept": test.kept,
            },
        })
    return records
