"""Read bounded Python declarations without importing the product or following links."""

from __future__ import annotations

import ast
import io
import os
import tokenize
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

if __package__:
    from .kernel_host_done_facts import _open_regular_nofollow
else:
    from kernel_host_done_facts import _open_regular_nofollow

Function = ast.FunctionDef | ast.AsyncFunctionDef
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_LIMIT = 1024 * 1024


@dataclass(frozen=True, slots=True)
class Source:
    path: str
    digest: str
    tree: ast.Module

    def location(self, node: ast.AST | None = None) -> str:
        first = getattr(node, "lineno", 1)
        last_node = (
            node if node is not None else next(iter(reversed(self.tree.body)), None)
        )
        last = getattr(last_node, "end_lineno", first)
        return f"{self.path}:{first}-{last}@{self.digest}"


def product_path(path: str) -> bool:
    relative = Path(path)
    return not (
        relative.suffix != ".py"
        or {"test", "tests"}.intersection(relative.parts[:-1])
        or any(part.startswith(".") for part in relative.parts)
        or relative.name.startswith("test_")
        or relative.name.endswith("_test.py")
        or relative.name in {"test.py", "conftest.py"}
    )


def read_source(root: Path, path: str) -> Source | None:
    if not product_path(path):
        return None
    try:
        with os.fdopen(_open_regular_nofollow(root, path), "rb") as file:
            data = file.read(_LIMIT + 1)
        if len(data) > _LIMIT:
            return None
        encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
        return Source(path, sha256(data).hexdigest(), ast.parse(data.decode(encoding)))
    except (OSError, SyntaxError, ValueError, RecursionError):
        return None


def test_function(module: ast.Module, selector: str) -> Function | None:
    body = module.body
    *classes, name = selector.split("::")
    for name_part in classes:
        owners = [
            node
            for node in body
            if isinstance(node, ast.ClassDef) and node.name == name_part
        ]
        if len(owners) != 1:
            return None
        body = owners[0].body
    matches = [
        node for node in body if isinstance(node, _FUNCTIONS) and node.name == name
    ]
    return matches[0] if len(matches) == 1 else None


test_function.__test__ = False
