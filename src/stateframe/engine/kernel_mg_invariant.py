"""Offer issue invariants that name write sites in a product module's first applied edit."""

from __future__ import annotations

import ast
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import suppress
from hashlib import sha256
from pathlib import PurePosixPath
from typing import Final

from kernel_design_clauses import eligible
from kernel_mg_text import byte_len, clause_room, clip, fit_clause, path_label

SWITCH: Final = "STATEFRAME_MG_INVARIANT"
MAX_BLOCK_BYTES: Final = 400

_CLAUSE = re.compile(
    r"^[ \t]{0,3}(\d+)[.)][ \t]+(.*?)"
    r"(?=^[ \t]{0,3}(?:\d+[.)][ \t]|#)|\n[ \t\r]*\n(?=\S)|\Z)",
    re.M | re.S,
)
_INVARIANT = re.compile(
    r"\b(?:never|always|must\s+not|cannot|may\s+not|atomic(?:ally)?|immutable|"
    r"unchanged|exactly\s+(?:once|one)|only\s+once)\b",
    re.I,
)
_MUTATORS = frozenset({
    "add", "append", "appendleft", "clear", "difference_update", "discard", "extend", "extendleft",
    "insert", "intersection_update", "pop", "popleft", "popitem", "remove", "reverse", "rotate",
    "setdefault", "sort", "symmetric_difference_update", "update", "__delitem__", "__setitem__",
})


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    source = os.environ if environ is None else environ
    return source.get(SWITCH, "off").strip().lower() in {"on", "1", "true"}


def _relative_product_path(root: str | os.PathLike[str], path: str) -> str | None:
    if "\\" in path or "\0" in path or path.splitlines() != [path]:
        return None
    candidate = PurePosixPath(path)
    if ".." in candidate.parts:
        return None
    if candidate.is_absolute():
        try:
            candidate = candidate.relative_to(os.path.abspath(root))
        except ValueError:
            return None
    if (candidate.suffix != ".py" or candidate.parts[0].startswith("@")
            or {"test", "tests"}.intersection(candidate.parts)
            or candidate.name == "conftest.py" or candidate.name.startswith("test_")
            or candidate.stem.endswith("_test")):
        return None
    return candidate.as_posix()


def _self_attribute(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Subscript):
        return _self_attribute(expr.value)
    if isinstance(expr, ast.Attribute):
        if isinstance(expr.value, ast.Name) and expr.value.id == "self":
            return f"self.{expr.attr}"
        parent = _self_attribute(expr.value)
        if parent:
            return parent if isinstance(expr.value, ast.Subscript) else f"{parent}.{expr.attr}"
    return None


class _Writes(ast.NodeVisitor):
    def __init__(self) -> None:
        self.attributes: set[str] = set()

    def _record(self, expr: ast.expr) -> None:
        attribute = _self_attribute(expr)
        if attribute:
            self.attributes.add(attribute)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self._record(node)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self._record(node)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Attribute) and node.func.attr in _MUTATORS:
            self._record(node.func.value)
        self.generic_visit(node)

    def _skip_scope(self, node: ast.AST) -> None:
        return

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = visit_Lambda = _skip_scope


def _sites(source: str) -> list[tuple[str, str]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []

    sites: set[tuple[str, str]] = set()

    def walk(node: ast.AST, scope: tuple[str, ...] = (), *, in_class: bool = False) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                walk(child, (*scope, child.name), in_class=True)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                positional = child.args.posonlyargs + child.args.args
                if in_class and positional and positional[0].arg == "self":
                    writes = _Writes()
                    for statement in child.body:
                        writes.visit(statement)
                    method = ".".join((*scope, child.name))
                    sites.update((method, attribute) for attribute in writes.attributes)
                walk(child, (*scope, child.name, "<locals>"))
            else:
                walk(child, scope, in_class=in_class)

    walk(tree)
    return sorted(sites)


def _name_pattern(name: str) -> str:
    spaced = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", name)
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", spaced)
    words = spaced.replace("_", " ").split()
    forms = [re.escape(name)]
    if words:
        forms.append(r"\s+".join(map(re.escape, words)))
    return r"(?<!\w)(?:" + "|".join(forms) + r")(?!\w)"


def _format_block(path: str, number: str, claim: str, sites: Iterator[tuple[str, str]]) -> str | None:
    first = next(sites, None)
    if first is None:
        return None
    last_method, attribute = first
    write = f"{last_method}: {attribute}"
    header = "[INVARIANT FOR {}]"
    clause_prefix = f"\nIssue clause {number}: "
    writes_prefix = " Writes here: "
    room = MAX_BLOCK_BYTES - byte_len(header.format("") + clause_prefix + writes_prefix + ".")
    evidence_room = room - clause_room(number)
    label = path_label(path, max(48, evidence_room - byte_len(write)))
    write = clip(write, evidence_room - byte_len(label))
    excerpt = fit_clause(claim, number, room - byte_len(label + write))
    prefix = header.format(label) + clause_prefix + excerpt + writes_prefix
    remaining = MAX_BLOCK_BYTES - byte_len(prefix + write + ".")
    parts = [write]
    for method, attribute in sites:
        if method == last_method:
            part = f" {attribute}"
        else:
            part = f"; {method}: {attribute}"
        size = byte_len(part)
        if size <= remaining:
            parts.append(part)
            remaining -= size
            last_method = method
    return prefix + "".join(parts) + "."


def render(
    root: str | os.PathLike[str], path: str, new_source: str, issue: str,
) -> tuple[str, str, str, str] | None:
    """Return a whole block, marker, node key and content hash from the applied source and issue."""
    relative = _relative_product_path(root, path)
    if relative is None or not eligible("edit", relative):
        return None
    claims = {
        match[1]: match[2].rstrip("\r\n")
        for match in _CLAUSE.finditer(issue) if _INVARIANT.search(match[2])
    }
    if not claims:
        return None
    sites = []
    for method, attribute in _sites(new_source):
        names = (*method.split(".")[-2:], *attribute.split(".")[1:])
        pattern = re.compile("|".join(map(_name_pattern, names)), re.I)
        sites.append((method, attribute, pattern))

    for number, claim in sorted(claims.items()):
        matching = ((method, attr) for method, attr, pattern in sites if pattern.search(claim))
        block = _format_block(relative, clip(number, 24), claim, matching)
        if block:
            marker = block.partition("\n")[0]
            return block, marker, f"invariant:{relative}", sha256(block.encode("utf-8")).hexdigest()
    return None


def hook_invariant(measurement, d, brief, root, tool, path, new_source) -> None:
    """Offer after the first successful edit. The caller supplies the entire applied module source."""
    try:
        if not enabled():
            return
        relative = _relative_product_path(root, str(path or "").strip())
        if relative is None or not eligible(tool, relative):
            return
        fired = getattr(measurement, "mg_invariant_fired", None)
        if fired is None:
            fired = measurement.mg_invariant_fired = set()
        if relative in fired:
            return
        # A first applied edit counts even when it has no matching invariant.
        fired.add(relative)
        issue = str(d.get("_bridge_ordinary_brief") or d.get("msg") or brief or "")
        rendered = render(root, relative, str(new_source or ""), issue)
        if rendered is None:
            return

        import kernel_mg_slot

        block, marker, node_key, node_hash = rendered
        kernel_mg_slot.offer("mg_invariant", block, marker, 3, node_key, node_hash, measurement)
        measurement.journal.emit("mg_invariant_offered", path=relative, tool=tool,
                                 block_bytes=len(block.encode("utf-8")))
    except Exception as error:  # noqa: BLE001 - Advisory failures cannot interrupt an applied edit.
        with suppress(Exception):
            measurement.journal.emit("mg_invariant_failed", error_type=type(error).__name__)
