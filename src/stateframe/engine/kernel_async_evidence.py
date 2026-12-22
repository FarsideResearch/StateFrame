"""Recover only a consumed asyncio assertion missed by ordinary witness evidence.

This recognizer never loads a project module or modifies an authored test.
Unknown bindings and other coroutine protocols contribute no evidence.
"""
from __future__ import annotations

import ast
import copy
import os
import stat
import sys
import tomllib
from importlib.machinery import all_suffixes
from pathlib import Path

from stateframe.test_runners import PYTEST_CONFIG_FILES

if __package__:
    from . import kernel_blind_witness as witness
else:
    import kernel_blind_witness as witness


def _plain_utf8(source: str) -> bool:
    if source.startswith("\ufeff"):
        return False
    # A Python encoding declaration must be a comment on line one or two.
    # After the first line of code, even a standalone comment is ordinary text.
    header = source.replace("\r\n", "\n").replace("\r", "\n").split("\n", 2)[:2]
    for line in header:
        line = line.lstrip(" \t\f")
        if not line:
            continue
        if not line.startswith("#"):
            break
        if "coding:" in line or "coding=" in line:
            return False
    return True


def _plain(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    args = function.args
    return not (function.decorator_list or function.returns or getattr(function, "type_params", ())
                or args.posonlyargs or args.args or args.vararg or args.kwonlyargs or args.kwarg)


def _runner_binding(node: ast.stmt, target: ast.expr) -> str | None:
    match node, target:
        case (ast.Import(names=[ast.alias(name="asyncio", asname=alias)]),
              ast.Attribute(value=ast.Name(id=name), attr="run")) if name == (alias or "asyncio"):
            return name
        case (ast.ImportFrom(module="asyncio", level=0, names=[ast.alias(name="run", asname=alias)]),
              ast.Name(id=name)) if name == (alias or "run"):
            return name
    return None


def _comparison(helper: ast.AsyncFunctionDef) -> tuple[ast.Assert, ast.Call, bool] | None:
    """The last comparison must use the call itself or its immediately assigned result."""
    check = helper.body[-1]
    if not isinstance(check, ast.Assert) or check.msg is not None:
        return None
    match check.test:
        case ast.Compare(left=value, ops=[ast.Eq()], comparators=[ast.Constant()]):
            pass
        case _:
            return None
    local = None
    if len(helper.body) == 2:
        match helper.body[0]:
            case ast.Assign(targets=[ast.Name(id=local)], value=rhs) if isinstance(value, ast.Name) and value.id == local:
                value = rhs
            case _:
                return None
    elif len(helper.body) != 1:
        return None
    call = value.value if isinstance(value, ast.Await) else value
    if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
            or call.func.id == local or call.keywords
            or not all(isinstance(arg, ast.Constant) for arg in call.args)):
        return None
    return check, call, isinstance(value, ast.Await)


def _exists(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _regular_source(path: Path) -> bytes | None:
    limit = witness.MAX_WITNESS_OUTPUT_BYTES
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > limit or path.resolve(strict=True) != path:
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            return None
        data = stream.read(limit + 1)
    return data if len(data) == info.st_size else None


def _custom_collection(folder: Path) -> bool:
    for config in (*witness._PYTEST_TOML_FILES, *PYTEST_CONFIG_FILES):
        path = folder / config
        if not _exists(path):
            continue
        if config != "pyproject.toml":
            return True
        data = _regular_source(path)
        if data is None:
            return True
        tool = tomllib.loads(data.decode("utf-8")).get("tool", {})
        if not isinstance(tool, dict) or "pytest" in tool:
            return True
    return False


def _product_source(root: Path, module: str) -> bytes | None:
    """Require one regular public module and no competing local import or test setup."""
    src = root / "src"
    tests = root / "tests"
    folders = (root, src, tests, tests / "_witness")
    # The witness runner puts src and root on sys.path. Collection can add a test parent.
    suffixes = ("", *all_suffixes())
    found = []
    for folder in folders:
        if not _exists(folder):
            continue
        if not stat.S_ISDIR(folder.lstat().st_mode) or _custom_collection(folder):
            return None
        if folder in (tests, tests / "_witness") and _exists(folder / "__init__.py"):
            return None
        for name in ("asyncio", module, "conftest"):
            for suffix in suffixes:
                path = folder / (name + suffix)
                if _exists(path):
                    found.append(path)
    # Match the public API scan. Decline a second module, package or runner shadow.
    base = src if src.is_dir() and not _exists(src / "__init__.py") else root
    source = base / f"{module}.py"
    return _regular_source(source) if found == [source] else None


def _definitions(data: bytes) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    """Decline executable module setup, including decorators and computed defaults."""
    tree = ast.parse(data)
    compile(tree, "<product>", "exec", dont_inherit=True)
    definitions = {}
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if (not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                or node.name.startswith("__") or node.name in definitions
                or node.decorator_list or getattr(node, "type_params", ())):
            return {}
        args = node.args
        if (any(v is not None and not isinstance(v, ast.Constant) for v in (*args.defaults, *args.kw_defaults))
                or any(a is not None and not isinstance(a, (ast.Constant, ast.Name))
                       for a in [node.returns, *(n.annotation for n in ast.walk(args) if isinstance(n, ast.arg))])):
            return {}
        definitions[node.name] = node
    return definitions


def _observed_assertion(
    tree: ast.Module, test: ast.FunctionDef, root: Path, api: str,
) -> ast.Assert | None:
    """Resolve the runner, one helper and a direct call to an enrolled public definition."""
    if not _plain(test) or test not in tree.body:
        return None
    match test.body:
        case [ast.AsyncFunctionDef() as helper, ast.Expr(value=ast.Call() as runner)]:
            pass
        case [ast.Expr(value=ast.Call() as runner)]:
            helpers = [node for node in tree.body if isinstance(node, ast.AsyncFunctionDef)]
            if len(helpers) != 1:
                return None
            helper = helpers[0]
        case _:
            return None
    if not _plain(helper) or runner.keywords:
        return None
    match runner.args:
        case [ast.Call(func=ast.Name(id=name), args=[], keywords=[])] if name == helper.name:
            pass
        case _:
            return None

    imports = [node for node in tree.body if node is not test and node is not helper]
    if len(imports) != 2:
        return None
    runner_node, product = imports
    if _runner_binding(product, runner.func):
        runner_node, product = product, runner_node
    binding = _runner_binding(runner_node, runner.func)
    if not binding or not isinstance(product, ast.ImportFrom) or product.level:
        return None
    module = product.module
    if (not module or not module.isidentifier() or module.startswith(("_", "test_"))
            or module.endswith("_test") or module in sys.stdlib_module_names or module in sys.modules
            or module in {"tests", "test", "conftest", "pytest", "pluggy", "packaging"}):
        return None
    aliases = {item.asname or item.name: item.name for item in product.names}
    if len({test.name, helper.name, binding, *aliases}) != 3 + len(product.names):
        return None
    # A second collected name or a pytest hook can change what runs at collection.
    if any(name.startswith(("test", "pytest", "__", "setup_", "teardown_"))
           for name in (helper.name, binding, *aliases)):
        return None
    observed = _comparison(helper)
    if observed is None:
        return None
    check, call, awaited = observed
    assert isinstance(call.func, ast.Name)
    symbol = aliases.get(call.func.id)
    if not symbol or symbol.startswith("_") or not symbol.isidentifier():
        return None
    prefix = f"def {module}.{symbol}("
    entries = [line for line in api.splitlines() if line.startswith(prefix)]
    if len(entries) != 1:
        return None
    data = _product_source(root, module)
    if not data or not _plain_utf8(data.decode("utf-8")):
        return None
    definitions = _definitions(data)
    if any(name not in definitions for name in aliases.values()):
        return None
    function = definitions[symbol]
    args = function.args
    positional = len(args.posonlyargs) + len(args.args)
    if (awaited != isinstance(function, ast.AsyncFunctionDef)
            or not positional - len(args.defaults) <= len(call.args) <= positional
            or None in args.kw_defaults
            or any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(function))):
        return None
    signature = prefix + witness._render_params(args) + ")"
    return check if entries[0].split(" — ", 1)[0].split(" -> ", 1)[0] == signature else None


def recover_async_witness(response: object, obligation_id: str, *, root: Path, api: str) -> str | None:
    """Try one complete, otherwise missing response. Leave review and storage to the caller."""
    if not api or not witness._ID.fullmatch(obligation_id):
        return None
    try:
        text, finish_reason = witness._response_source_and_finish(response)
        if (not text or finish_reason not in (None, "stop", "tool_calls")
                or len(text.encode("utf-8")) > witness.MAX_WITNESS_OUTPUT_BYTES):
            return None
        source = witness._python_source(text)
        if not source or not _plain_utf8(source):
            return None
        parsed = witness._python_response_module(source)
        if parsed is None or parsed[0] != source:
            return None
        source, tree, candidates = parsed
        if len(candidates) != 1:
            return None
        test, owner = candidates[0]
        if owner is not None or not isinstance(test, ast.FunctionDef):
            return None
        ids = witness._test_id_tokens(test, owner)
        if ids and ids != {obligation_id}:
            return None
        ordinary = witness._test_evidence(tree, test)
        if ordinary is None or witness.vacuous_reason(ordinary, test.name) is None:
            return None
        assertion = _observed_assertion(tree, test, root, api)
        if assertion is None:
            return None
        # Expose just this assertion to the ordinary walker. The view is never compiled or written.
        view = copy.copy(test)
        view.body = [*test.body, assertion]
        evidence = witness._test_evidence(tree, view)
        if evidence is not None and witness.vacuous_reason(evidence, test.name) is None:
            return source
    except (OSError, RuntimeError, SyntaxError, ValueError):
        return None
    return None
