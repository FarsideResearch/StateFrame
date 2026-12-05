#!/usr/bin/env python3
"""Check or refresh the configuration catalog against its source readers.

Use --inventory to locate readers when adding a setting. Metadata such as help
and project trust must be reviewed by a maintainer before a setting is added.
Defaults describe an ordinary run with the shipped profile. A null default
indicates that the runtime derives a value or leaves it unset.
"""
from __future__ import annotations

import argparse
import ast
import csv
import gc
import json
import math
import operator
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
PACKAGE = SOURCE / "stateframe"
CATALOG = PACKAGE / "config" / "catalog.json"
ENV_NAME = re.compile(r"(?:(?:STATEFRAME|REACT|OTEL)_[A-Z][A-Z0-9_]*|LLAMA_CPP_TOKENIZE_URL)\Z")
KEY_NAME = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*\Z")
RELEASE_VERSION = re.compile(r"\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.-]+)?\Z")
READ_CALLS = frozenset({
    "get", "getenv", "_switch", "_switch_value", "_binary_switch", "load_tolerant_seconds",
    "_positive_env", "_env_int", "nonnegative_env_int", "_env_positive",
    "_env_integer", "_env_limit", "_ratio", "integer", "number",
    "truth_enabled", "switch_enabled", "optional_module",
})
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.FloorDiv: operator.floordiv, ast.Div: operator.truediv, ast.Pow: operator.pow,
          ast.LShift: operator.lshift}
BUILTINS = {"str": str, "int": int, "float": float, "max": max, "min": min}
TRUE_SPELLINGS = frozenset({"on", "1", "true", "yes"})
UNRESOLVED = object()
FIELDS = (
    "key", "env", "cli", "old_env", "old_cli", "replaced_by", "type", "choices",
    "default", "meaning", "help", "class", "status", "reason", "flip_release",
    "since", "needs", "section", "project_safe", "cost_note",
)


def _name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _assignments(tree):
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    yield target.id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            yield node.target.id, node.value


def _call_argument(node, index, keyword):
    if len(node.args) > index:
        return node.args[index]
    return next((item.value for item in node.keywords if item.arg == keyword), None)


def _literal(node, symbols):
    """Resolve static literals, never execute a source module under inspection."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return symbols.get(node.id, UNRESOLVED)
    if isinstance(node, ast.Attribute):
        return symbols.get(ast.unparse(node), UNRESOLVED)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        values = [_literal(item, symbols) for item in node.elts]
        if all(value is not UNRESOLVED for value in values):
            return tuple(values)
    if isinstance(node, ast.Dict) and all(key is not None for key in node.keys):
        items = [(_literal(key, symbols), _literal(value, symbols)) for key, value in zip(node.keys, node.values)]
        if all(type(key) in (str, int, bool) and value is not UNRESOLVED for key, value in items):
            return dict(items)
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        left, right = _literal(node.left, symbols), _literal(node.right, symbols)
        if type(left) in (int, float) and type(right) in (int, float):
            try:
                return BINARY[type(node.op)](left, right)
            except ArithmeticError:
                pass
    if isinstance(node, ast.Call) and node.args and not node.keywords:
        name = _name(node.func)
        if (name in {"get", "getenv"} and isinstance(node.func, ast.Attribute)
                and (name == "getenv" or _looks_like_env(node.func.value))
                and isinstance(_literal(node.args[0], symbols), str)):
            return _literal(node.args[1], symbols) if len(node.args) > 1 else None
        if name == "frozenset" and len(node.args) == 1:
            return _literal(node.args[0], symbols)
        convert = BUILTINS.get(name)
        if convert:
            values = [_literal(arg, symbols) for arg in node.args]
            if all(type(value) in (str, int, float, bool) for value in values):
                try:
                    return convert(*values)
                except (ValueError, TypeError):
                    pass
    if isinstance(node, ast.UnaryOp):
        try:
            return ast.literal_eval(node)
        except ValueError:
            pass
    return UNRESOLVED


def _env_name(value):
    return isinstance(value, str) and ENV_NAME.fullmatch(value) is not None


def _static_key(node, symbols):
    if isinstance(node, (ast.Constant, ast.Name, ast.Attribute)):
        value = _literal(node, symbols)
        if _env_name(value):
            return value
    return None


@dataclass(frozen=True)
class Reader:
    path: Path
    line: int
    default: object = UNRESOLVED
    choices: tuple[str, ...] = ()
    source: str = ""


class SourceFile:
    def __init__(self, path, text):
        self.path = path
        self.lines = text.splitlines()
        self.tree = ast.parse(text, filename=str(path))
        self.symbols = dict(_assignments(self.tree))
        self.constants = {}
        self.parents = {}

    def resolve_constants(self, imports):
        self.constants.update(imports)
        for name, node in self.symbols.items():
            value = _literal(node, self.constants)
            if value is not UNRESOLVED:
                self.constants[name] = value

    def _reader(self, node, default=UNRESOLVED, choices=()):
        return Reader(self.path, node.lineno, default, choices, self.lines[node.lineno - 1].strip())

    def readers(self):
        nodes = tuple(ast.walk(self.tree))
        self.parents = {child: parent for parent in nodes for child in ast.iter_child_nodes(parent)}
        wrappers = self._wrappers(nodes)
        for node in nodes:
            if isinstance(node, ast.Call) and (node.args or node.keywords):
                yield from self._call_readers(node, wrappers)
            elif isinstance(node, (ast.For, ast.comprehension)):
                yield from self._loop_readers(node)
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
                key = _static_key(node.slice, self.constants)
                if key:
                    yield key, self._reader(node)
            elif isinstance(node, ast.Compare):
                left = node.left
                for op, right in zip(node.ops, node.comparators):
                    if isinstance(op, (ast.In, ast.NotIn)):
                        key = _static_key(left, self.constants)
                        if key and _looks_like_env(right):
                            yield key, self._reader(node, None)
                    left = right

        self.parents.clear()

    def _wrappers(self, nodes):
        """Find local helpers that take a setting name and read it from a mapping."""
        wrappers = {}
        for node in nodes:
            if not (isinstance(node, ast.Call) and node.args
                    and _name(node.func) in ("get", "getenv") and isinstance(node.args[0], ast.Name)):
                continue
            if _name(node.func) == "get" and (not isinstance(node.func, ast.Attribute)
                                                or not _looks_like_env(node.func.value)):
                continue
            function = self._function(node)
            if function is None:
                continue
            formals = [*function.args.posonlyargs, *function.args.args]
            for index, formal in enumerate(formals):
                if formal.arg == node.args[0].id:
                    fallback = node.args[1] if len(node.args) > 1 else None
                    wrappers.setdefault(function.name, (function, index, fallback, node))
                    break
        return wrappers

    def _function(self, node):
        while node is not None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node
            node = self.parents.get(node)
        return None

    def _local_key(self, key, node):
        if not isinstance(key, ast.Name):
            return None
        function = self._function(node)
        if function is not None:
            for name, value in _assignments(function):
                if name == key.id and value.lineno < node.lineno:
                    return _static_key(value, self.constants)
        return None

    def _loop_readers(self, node):
        values = _literal(node.iter, self.constants)
        if not isinstance(values, (tuple, list, set)):
            return
        target = node.target
        keys = []
        for value in values:
            if isinstance(target, ast.Name) and _env_name(value):
                keys.append((target.id, value))
            elif isinstance(target, (ast.List, ast.Tuple)) and isinstance(value, (list, tuple)):
                keys.extend((name.id, key) for name, key in zip(target.elts, value)
                            if isinstance(name, ast.Name) and _env_name(key))
        if not keys:
            return
        scope = node if isinstance(node, ast.For) else self.parents[node]
        for call in ast.walk(scope):
            if (isinstance(call, ast.Call) and call.args and isinstance(call.func, ast.Attribute)
                    and _name(call.func) in ("get", "getenv") and _looks_like_env(call.func.value)):
                default = _literal(call.args[1], self.constants) if len(call.args) > 1 else None
                for variable, key in keys:
                    if isinstance(call.args[0], ast.Name) and call.args[0].id == variable:
                        yield key, self._reader(call, default)

    def _call_readers(self, node, wrappers):
        name = _name(node.func)
        if name not in READ_CALLS and name not in wrappers and name != "pop":
            return
        index = wrappers[name][1] if name in wrappers else 0
        key_parameter = "key"
        if name in wrappers:
            function = wrappers[name][0]
            formals = [*function.args.posonlyargs, *function.args.args]
            if index >= len(formals):
                return
            key_parameter = formals[index].arg
        key_argument = _call_argument(node, index, key_parameter)
        if key_argument is None:
            return
        key = _static_key(key_argument, self.constants) or self._local_key(key_argument, node)
        if not key:
            return
        if name == "pop":
            if (isinstance(node.func, ast.Attribute) and _looks_like_env(node.func.value)
                    and not isinstance(self.parents.get(node), ast.Expr)):
                yield key, self._reader(node, None)
        elif name in ("get", "getenv"):
            default_argument = _call_argument(node, 1, "default")
            default = _literal(default_argument, self.constants) if default_argument is not None else None
            default, choices = self._use(node, default)
            yield key, self._reader(node, default, choices)
        elif name in wrappers:
            function, _, fallback, read = wrappers[name]
            formals = [*function.args.posonlyargs, *function.args.args]
            values = self.constants.copy()
            for formal, arg in zip(formals[-len(function.args.defaults):], function.args.defaults):
                values[formal.arg] = _literal(arg, self.constants)
            for formal, arg in zip(formals, node.args):
                values[formal.arg] = _literal(arg, self.constants)
            for formal, arg in zip(function.args.kwonlyargs, function.args.kw_defaults):
                values[formal.arg] = _literal(arg, self.constants)
            for arg in node.keywords:
                if arg.arg:
                    values[arg.arg] = _literal(arg.value, self.constants)
            default = _literal(fallback, values) if fallback is not None else None
            default, choices = self._use(read, default, values)
            if default is None:
                positional = [arg for formal, arg in zip(formals, node.args) if formal.arg == "default"]
                if positional:
                    default = _literal(positional[0], self.constants)
                elif name in READ_CALLS:
                    default = self._helper_default(name, node)
            yield key, self._reader(node, default, choices)
        else:
            default = self._helper_default(name, node)
            yield key, self._reader(node, default)

    def _helper_default(self, name, node):
        for arg in node.keywords:
            if arg.arg == "default":
                return _literal(arg.value, self.constants)
        if name in ("_binary_switch", "_switch"):
            if len(node.args) == 3:
                return _literal(node.args[2], self.constants)
            if self.path.name == "kernel_host_cache.py" and len(node.args) == 2:
                return _literal(node.args[1], self.constants)
            return "off"
        if name in ("truth_enabled", "switch_enabled", "_switch_value"):
            return "off"
        if name in ("load_tolerant_seconds", "_positive_env", "_env_int",
                    "_env_limit", "_ratio", "integer", "number") and len(node.args) > 1:
            return _literal(node.args[1], self.constants)
        return None

    def _use(self, node, default, symbols=None):
        symbols = self.constants if symbols is None else symbols
        parent = self.parents.get(node)
        value = node
        if isinstance(parent, ast.BoolOp) and isinstance(parent.op, ast.Or) and parent.values[0] is value:
            fallback = _literal(parent.values[1], symbols)
            if fallback is not UNRESOLVED and default in (None, ""):
                default = fallback
            value, parent = parent, self.parents.get(parent)
        if isinstance(parent, ast.Call) and parent.args and parent.args[0] is value:
            name = _name(parent.func)
            if name in ("str", "int", "float") and default is not None and default is not UNRESOLVED:
                try:
                    default = BUILTINS[name](default)
                except (TypeError, ValueError):
                    pass
                value, parent = parent, self.parents.get(parent)
            elif name == "number" and len(parent.args) == 2 and default is None:
                fallback = _literal(parent.args[1], symbols)
                if fallback is not UNRESOLVED:
                    default = fallback
        while isinstance(parent, ast.Attribute) and parent.attr in ("strip", "lower", "upper", "casefold"):
            call = self.parents.get(parent)
            if not isinstance(call, ast.Call) or call.args or call.keywords:
                break
            if isinstance(default, str):
                default = getattr(default, parent.attr)()
            value, parent = call, self.parents.get(call)
        if isinstance(parent, ast.BoolOp) and isinstance(parent.op, ast.Or) and parent.values[0] is value:
            fallback = _literal(parent.values[1], symbols)
            if fallback is not UNRESOLVED and default in (None, ""):
                default = fallback
            value, parent = parent, self.parents.get(parent)
        if isinstance(parent, ast.Call) and parent.args == [value]:
            name = _name(parent.func)
            if name in ("int", "float"):
                try:
                    default = (int if name == "int" else float)(default)
                except (TypeError, ValueError):
                    pass
        if isinstance(parent, ast.Compare) and parent.left is value:
            choices = self._comparison_choices(parent)
            if default in (None, "") and choices in (("off", "on"), ("0", "1"), ("false", "true")):
                compared = _literal(parent.comparators[0], symbols)
                return (choices[1] if compared == choices[0] else choices[0]), choices
            if default in (None, "") and choices and TRUE_SPELLINGS.issuperset(choices):
                return "off", ("off", "on")
            return default, choices
        if isinstance(parent, (ast.Assign, ast.AnnAssign)):
            targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
            if len(targets) == 1 and isinstance(targets[0], ast.Name):
                return self._assigned_use(parent, targets[0].id, default, symbols)
        return default, ()

    def _assigned_use(self, assignment, name, default, symbols):
        parent = self.parents[assignment]
        siblings = next((getattr(parent, field) for field in ("body", "orelse", "finalbody")
                         if assignment in getattr(parent, field, ())), ())
        choices = ()
        for sibling in siblings[siblings.index(assignment) + 1:] if siblings else ():
            test = sibling.test if isinstance(sibling, ast.If) else None
            compare = test if isinstance(test, ast.Compare) else (
                sibling.value.test if isinstance(sibling, ast.Return) and isinstance(sibling.value, ast.IfExp)
                else sibling.value if isinstance(sibling, ast.Return) else None)
            if isinstance(compare, ast.BoolOp):
                compare = next((item for item in compare.values if isinstance(item, ast.Compare)
                                and _name(item.left) == name), None)
            if isinstance(compare, ast.Compare) and _name(compare.left) == name:
                candidate = self._comparison_choices(compare)
                if candidate and (default in candidate or default is None):
                    choices = candidate
                if default in (None, "") and candidate and TRUE_SPELLINGS.issuperset(candidate):
                    default, choices = "off", ("off", "on")
                if default is None and isinstance(sibling, ast.If) and len(compare.ops) == 1:
                    op, operand = compare.ops[0], _literal(compare.comparators[0], symbols)
                    absent = isinstance(op, (ast.Is, ast.Eq)) and operand is None
                    absent |= isinstance(op, ast.In) and isinstance(operand, (tuple, set, list)) and None in operand
                    if absent and len(sibling.body) == 1:
                        statement = sibling.body[0]
                        fallback = UNRESOLVED
                        if isinstance(statement, ast.Return) or (
                                isinstance(statement, ast.Assign)
                                and len(statement.targets) == 1 and _name(statement.targets[0]) == name):
                            fallback = _literal(statement.value, symbols)
                        if fallback is not UNRESOLVED:
                            default = fallback
            if isinstance(sibling, ast.Assign) and any(_name(target) == name for target in sibling.targets):
                break
        return default, choices

    def _comparison_choices(self, node):
        if len(node.ops) != 1:
            return ()
        op = node.ops[0]
        value = _literal(node.comparators[0], self.constants)
        if isinstance(op, (ast.Eq, ast.NotEq)) and value in ("on", "off", "1", "0", "true", "false"):
            pairs = {"on": ("off", "on"), "off": ("off", "on"),
                     "1": ("0", "1"), "0": ("0", "1"),
                     "true": ("false", "true"), "false": ("false", "true")}
            return pairs[value]
        if (isinstance(op, (ast.In, ast.NotIn)) and isinstance(value, (set, tuple, list))
                and value and all(isinstance(item, str) for item in value)):
            return tuple(sorted(value))
        return ()


def _looks_like_env(node):
    if isinstance(node, ast.Call) and _name(node.func) == "_source":
        return True
    name = _name(node)
    return name in {"environ", "env", "source", "environment", "settings", "switches"} or name.endswith("_env")


def _module(path):
    parts = path.relative_to(SOURCE).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imports(source, modules):
    imports = {}
    module = _module(source.path)
    package = module if source.path.name == "__init__.py" else module.rpartition(".")[0]
    for node in source.tree.body:
        if isinstance(node, ast.ImportFrom):
            prefix = package.split(".")[:len(package.split(".")) + 1 - node.level] if node.level else []
            name = ".".join([*prefix, *([node.module] if node.module else [])])
            target = modules.get(name) or modules.get("stateframe.engine." + name)
            if target:
                for alias in node.names:
                    if alias.name in target.constants:
                        imports[alias.asname or alias.name] = target.constants[alias.name]
            for alias in node.names:
                target = modules.get(f"{name}.{alias.name}")
                if target:
                    for field, value in target.constants.items():
                        if "." not in field:
                            imports[f"{alias.asname or alias.name}.{field}"] = value
        elif isinstance(node, ast.Import):
            for alias in node.names:
                target = modules.get(alias.name) or modules.get("stateframe.engine." + alias.name)
                if target:
                    for field, value in target.constants.items():
                        if "." not in field:
                            imports[f"{alias.asname or alias.name}.{field}"] = value
    return imports


def source_readers():
    # The collected syntax trees form a temporary graph. Avoid rescanning it on
    # each generation of the garbage collector while building the inventory.
    collect = gc.isenabled()
    gc.disable()
    try:
        return _collect_source_readers()
    finally:
        if collect:
            gc.enable()


def _collect_source_readers():
    modules = {}
    for path in sorted(SOURCE.rglob("*.py")):
        content = path.read_text(encoding="utf-8")
        if (
            "STATEFRAME_" in content or "REACT_" in content or "OTEL_" in content
            or "LLAMA_CPP_TOKENIZE_URL" in content or "os.environ" in content or "getenv" in content
            or path.name in {"kernel_pilot.py", "kernel_source_delivery.py"}
        ):
            modules[_module(path)] = SourceFile(path, content)
    for source in modules.values():
        source.resolve_constants({})
    for source in modules.values():
        source.resolve_constants(_imports(source, modules))
    readers = defaultdict(list)
    for source in modules.values():
        for key, reader in source.readers():
            if reader not in readers[key]:
                readers[key].append(reader)
    return readers, modules


def _registries():
    engine = json.loads((PACKAGE / "engine" / "switch-registry.json").read_text())["switches"]
    telemetry = json.loads((PACKAGE / "otel" / "switch-registry.json").read_text())["switches"]
    return {name for name in engine if _env_name(name)}, {
        row["env"]: row for row in telemetry
        if _env_name(row.get("env"))
        and row["support"] != "unsupported_fixed_diagnostic"
    }


# The engine registry includes these bookkeeping names because it also tracks
# loaded constants and writers. Neither is a concrete setting read from input.
REGISTRY_ONLY = {
    "STATEFRAME_HOOK_EVENT",  # exported to hook processes
    "STATEFRAME_TASK_",       # namespace checked when preserving task policy
}


def _table_readers(readers, modules):
    """Expand names that the implementation reads through its own tables."""
    from stateframe import routes
    from stateframe.config.resolver import REASONING_BUDGET_SETTINGS
    from stateframe.engine import kernel_model_profile

    def add(module, name, default=UNRESOLVED, choices=(), symbol=None):
        source = modules[module]
        node = source.symbols.get(symbol)
        readers[name].append(Reader(source.path, node.lineno if node else 1, default, tuple(choices),
                                    symbol or "Generated environment name"))

    def table(module, symbol, default, choices=()):
        source = modules[module]
        values = source.constants[symbol]
        for name in (values.values() if isinstance(values, dict) else values):
            if _env_name(name):
                add(module, name, default, choices, symbol)

    for env, default in REASONING_BUDGET_SETTINGS.values():
        add("stateframe.config.resolver", env, default, symbol="REASONING_BUDGET_SETTINGS")

    engine = "stateframe.engine."
    for path, symbol in (("kernel_v46_mechanism_wiring", "FLAGS"),
                         ("kernel_plain_hooks", "SWITCHES")):
        table(engine + path, symbol, "off", ("off", "on"))

    module = engine + "kernel_silent_off_organs"
    for name, default in modules[module].constants["_SWITCHES"].values():
        add(module, name, "on" if default else "off", ("off", "on"), "_SWITCHES")

    module = engine + "kernel_model_profile"
    with patch.dict(os.environ, {}, clear=True):
        model_profile = kernel_model_profile.model_profile()
    for relaxation, names in kernel_model_profile._ALIASES.items():
        for name in names:
            add(module, name, "on" if model_profile.enabled(relaxation) else "off",
                ("off", "on"), "RELAXATION_ENV")

    table(engine + "kernel_model_ids", "_ROLE_OVERRIDE_ENV", None)
    table(engine + "kernel_model_policy", "_SERVED_MODEL_KEYS", None)
    table(engine + "kernel_host_cache", "_PER_CACHE_SWITCHES", "on", ("off", "on"))
    table(engine + "probes.history_compaction", "_CONTEXT_ENV_NAMES", None)

    module = engine + "kernel_lean"
    registry = modules[module].symbols["LEAN_STACK"]
    for slot in registry.elts:
        name, default = (_literal(item, modules[module].constants) for item in slot.args[1:3])
        choices = ("auto", "off", "on") if default == "auto" else ("off", "on")
        add(module, name, default, choices, "LEAN_STACK")

    module = engine + "kernel_callsite_census"
    source = modules[module]
    default = next(_literal(value, source.constants) for node in source.tree.body
                   if isinstance(node, ast.FunctionDef) and node.name == "_workspace_mode"
                   for name, value in _assignments(node) if name == "default")
    for symbol in ("MODE_ENV", "EDIT_MODE_ENV"):
        add(module, source.constants[symbol], default, ("off", "on"), symbol)

    module = engine + "kernel_probe"
    for symbol in ("_META_FD_ENV", "_SNAPSHOT_ROOT_ENV"):
        # The reader is in the child script rendered in this module.
        add(module, modules[module].constants[symbol], None, symbol=symbol)

    module = engine + "kernel_test_run_spans"
    source = modules[module]
    # The test process reads the descriptor in a generated bootstrap script.
    for node in ast.walk(source.tree):
        if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and "_os.environ.pop(_fd_name)" in node.value):
            script = SourceFile(source.path, node.value)
            script.resolve_constants({})
            for name, read in script.readers():
                readers[name].append(Reader(source.path, node.lineno + read.line - 1,
                                            read.default, read.choices, read.source))

    for role in routes.ROLES:
        for field in routes.FIELDS:
            name = f"STATEFRAME_ROUTE_{role.upper()}_{field.upper()}"
            add("stateframe.routes", name, None, symbol="FIELDS")

    source = modules[engine + "kernel_exec_tracker"]
    for name, default in source.constants["PARALLEL_TIMING_DEFAULTS"].items():
        add(engine + "kernel_exec_tracker", name, default, symbol="PARALLEL_TIMING_DEFAULTS")

    table("stateframe.otel.config", "_UNSUPPORTED_ENV", None)

    source = modules[engine + "kernel_parallel_records"]
    options = source.symbols["PARALLEL_LIMIT_OPTIONS"].args[0].generators[0].iter
    limits = next(node for node in source.tree.body if isinstance(node, ast.ClassDef)
                  and node.name == "ParallelLimits")
    values = dict(_assignments(limits))
    for setting, _, name in ast.literal_eval(options):
        default = _literal(values[setting], source.constants)
        if default is UNRESOLVED:
            factory = values[setting].keywords[0].value.id
            if factory != "_default_check_permits":
                raise ValueError(f"{name}: unrecognized default factory {factory!r}")
            # The actual limit is derived from the current host's CPU count.
            default = None
        add(engine + "kernel_parallel_records", name, default, symbol="PARALLEL_LIMIT_OPTIONS")


def _computed_defaults(modules):
    """Source constants for readers whose default is computed outside the lookup."""
    references = {
        "STATEFRAME_CONTEXT_TOKENS": ("runner", "DEFAULT_CONTEXT_TOKENS"),
        "STATEFRAME_PROMPT_BUDGET": ("runner", "DEFAULT_PROMPT_BUDGET"),
        "STATEFRAME_STARTUP_PROBE_SECONDS": ("runner", "STARTUP_PROBE_SECONDS"),
        "STATEFRAME_HARNESS_VERSION": ("engine.kernel_verdict_identity", "DEFAULT_HARNESS_VERSION"),
        "STATEFRAME_PROVIDER_LIVENESS_S": ("engine.kernel_bounded_http", "DEFAULT_PROVIDER_LIVENESS_S"),
        "STATEFRAME_SEND_STALL_S": ("engine.kernel_bounded_http", "DEFAULT_SEND_STALL_S"),
        "STATEFRAME_HEADCARRY_MAX_BYTES": ("engine.kernel_stateframe_headcarry", "DEFAULT_BYTE_BUDGET"),
        "STATEFRAME_STABLE_WIRE_HEADROOM": ("engine.kernel_stable_wire", "DEFAULT_HEADROOM_TOKENS"),
        "STATEFRAME_ENDPOINT_MAX_JSON_BYTES": ("endpoint", "MAX_JSON_BYTES"),
        "STATEFRAME_LOG_LEVEL": ("engine.kernel_reason_log", "DEFAULT_LEVEL"),
        "STATEFRAME_POSTGREEN_BUDGET_K": ("engine.kernel_postgreen_budget", "DEFAULT_K"),
        "STATEFRAME_POSTGREEN_NO_PROGRESS_N": ("engine.kernel_postgreen_no_progress", "DEFAULT_THRESHOLD"),
        "STATEFRAME_TOKENLAB_POSTGREEN_NO_PROGRESS_N": (
            "engine.kernel_tokenlab_postgreen_no_progress", "DEFAULT_THRESHOLD"),
        "STATEFRAME_LEAN_PRESENTATION_K": ("engine.kernel_lean_presentation", "DEFAULT_EXCHANGES"),
        "STATEFRAME_LEAN_PRESENTATION_T": ("engine.kernel_lean_presentation", "DEFAULT_TOKENS"),
        "STATEFRAME_LEAN_PRESENTATION_TOKENS": ("engine.kernel_lean_presentation", "DEFAULT_TOKENS"),
        "STATEFRAME_LEAN_SOURCE_TOKENS": ("engine.kernel_lean_presentation", "DEFAULT_SOURCE_TOKENS"),
        "STATEFRAME_ZERO_PROGRESS_NUDGE_STEP": ("engine.kernel_lean", "DEFAULT_ZERO_PROGRESS_STEP"),
        "STATEFRAME_EDIT_PROTOCOL": ("engine.kernel_edit_protocol_switch", "LEGACY_SAFE"),
        "REACT_REASONING_BUDGET_TOKENS": (
            "config.resolver", "DEFAULT_REASONING_BUDGET_TOKENS"),
    }
    defaults = {env: modules["stateframe." + module].constants[symbol]
                for env, (module, symbol) in references.items()}
    # These readers inherit a run-specific value, so the catalog leaves the
    # carrier unset until a caller supplies a concrete override.
    defaults.update({
        "STATEFRAME_COMPLETION_ROOT_FUEL": None,
        "STATEFRAME_MECHANISM_ADMISSION_REQUIRED": None,
        "STATEFRAME_PER_REQUEST_TIMEOUT_S": None,
        # These are runtime or provider facts, not fixed values from a profile.
        "REACT_CHAT_TEMPLATE": None,
        "REACT_DB_NAME": None,
        "REACT_DECOY_KIND": None,
        "REACT_ENVIRONMENT_REVISION": None,
        "REACT_MODEL": None,
        "REACT_QUANTIZATION": None,
        "REACT_REASONING_EFFORT": None,
        "REACT_SIDE_CALL_REASONING_EFFORT": None,
        "REACT_RUN_ID": None,
        "REACT_SERVED_MODEL": None,
        "REACT_SERVER_BUILD": None,
        "REACT_SLOT_ID": None,
        "REACT_TAG": "",
        "REACT_TOKENIZER": None,
        "REACT_TOKENIZER_MODEL": None,
    })
    defaults["STATEFRAME_LOG_LEVEL"] = defaults["STATEFRAME_LOG_LEVEL"].lower()
    profile = modules["stateframe.engine.kernel_model_profile"]
    budgets = next(node for node in profile.tree.body if isinstance(node, ast.FunctionDef)
                   and node.name == "frame_budgets")
    defaults.update({env: ast.literal_eval(node) for env, node in zip(
        ("STATEFRAME_TARGET", "STATEFRAME_CEILING"), budgets.args.kw_defaults[:2])})
    runner = modules["stateframe.runner"]
    defaults.update({name: value for name, value in runner.constants["CHECKPOINT_ENV"].items() if value})
    pilot = modules["stateframe.engine.kernel_pilot"]
    retry_policy = next(node for node in pilot.tree.body if isinstance(node, ast.ClassDef)
                        and node.name == "RetryPolicy")
    defaults["STATEFRAME_TRANSPORT_MAX_ATTEMPTS"] = _literal(
        dict(_assignments(retry_policy))["transport_attempts"], pilot.constants)
    router = modules["stateframe.engine.kernel_stateframe_model_router"]
    config_reader = next(node for node in router.tree.body if isinstance(node, ast.FunctionDef)
                         and node.name == "config_from_env")
    lease_default = dict(_assignments(config_reader))["lease_default"]
    while isinstance(lease_default, ast.Call) and _name(lease_default.func) == "get":
        lease_default = lease_default.args[1]
    defaults["STATEFRAME_MODEL_ROUTER_LEASE_ACTIONS"] = _literal(lease_default, router.constants)
    return defaults


def _cli_actions():
    from stateframe.cli import build_parser

    parser = build_parser(config_aliases=False, defer_run_model=True)
    commands = next(action.choices for action in parser._actions
                    if isinstance(action, argparse._SubParsersAction))
    return {action.option_strings[0]: action
            for name in ("resume", "chat", "run") for action in commands[name]._actions
            if action.option_strings and action.option_strings[0].startswith("--")}


def _effective_defaults(modules):
    from stateframe import profiles
    from stateframe.cli import _default_tool_settings
    from stateframe.runner import (
        _CONFIG_TOOL_ATTRIBUTES,
        resolve_context,
        resolve_opt_in_switches,
    )

    computed = _computed_defaults(modules)
    shipped = profiles.load(profiles.DEFAULT)
    computed.update(shipped)
    with patch.dict(os.environ, {}, clear=True):
        computed.update(resolve_opt_in_switches(profile=shipped))
    computed["STATEFRAME_PROMPT_BUDGET"] = resolve_context(shipped, environment={})[1]
    settings = _default_tool_settings("run")
    for flag, attr in _CONFIG_TOOL_ATTRIBUTES.items():
        value = getattr(settings, attr)
        computed[flag] = list(value) if isinstance(value, tuple) else value
    return computed


def _normalized(value, kind):
    if value is None or kind in {"str", "enum", "env", "list[str]"}:
        return value
    if kind == "bool" and isinstance(value, str):
        if value.lower() in {"on", "true", "yes", "1"}:
            return True
        if value.lower() in {"off", "false", "no", "0", ""}:
            return False
        return value
    target = {"int": int, "float": float}.get(kind) if isinstance(kind, str) else None
    if target and value == "":
        return None
    if target and (type(value) in (str, int) or kind == "float" and type(value) is float):
        try:
            return target(value)
        except (ValueError, OverflowError):
            return value
    return value


def _default_rank(read):
    # The setting's own fallback takes precedence over forwarded values and
    # generic recorded-spec readers that leave the decision to their caller.
    return (
        read.default not in (None, ""),
        read.source in {"PARALLEL_LIMIT_OPTIONS", "PARALLEL_TIMING_DEFAULTS"},
        "environ.get(" in read.source or "os.getenv(" in read.source,
        "probes" not in read.path.parts,
    )


def effective_default(env, readers, kind, telemetry, computed):
    if env in telemetry:
        return _normalized(telemetry[env]["default"], kind)
    if env in computed:
        return _normalized(computed[env], kind)
    present = [read for read in readers.get(env, ()) if read.default is not UNRESOLVED]
    if not present:
        return UNRESOLVED
    read = max(present, key=_default_rank)
    if type(read.default) is float and not math.isfinite(read.default):
        # Some readers use non-finite numbers internally to represent absence.
        return None
    return _normalized(read.default, kind)


def validate(rows, readers, engine, telemetry, computed, *, refresh=False, cli_actions=None):
    errors = []
    envs = set()
    keys = set()
    seen_envs = set()
    seen_flags = set()
    valid_rows = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != set(FIELDS):
            errors.append("catalog entry must contain exactly the declared fields")
            continue
        name = row["env"]
        key = row["key"]
        flag = row["cli"]
        if (name is not None and not (_env_name(name) or name in telemetry)
                or not name and not flag or not isinstance(key, str) or not KEY_NAME.fullmatch(key)):
            errors.append(f"{name}: invalid environment name or key {key!r}")
            continue
        if name is not None and name in envs or key in keys:
            errors.append(f"{name}: duplicate environment name or key {key!r}")
        if any(not isinstance(row[field], list) or any(not isinstance(item, str) for item in row[field])
               for field in ("old_env", "old_cli", "needs")):
            errors.append(f"{name}: old_env, old_cli and needs must be lists of strings")
            continue
        valid_rows.append(row)
        keys.add(key)
        if name is not None:
            envs.add(name)
        for spelling in filter(None, (name, *row["old_env"])):
            if not (_env_name(spelling) or spelling in telemetry) or spelling in seen_envs:
                errors.append(f"{name}: invalid or duplicate environment spelling {spelling!r}")
            seen_envs.add(spelling)
        for spelling in filter(None, (flag, *row["old_cli"])):
            if not re.fullmatch(r"--[a-z][a-z0-9-]*", spelling) or spelling in seen_flags:
                errors.append(f"{key}: invalid or duplicate CLI spelling {spelling!r}")
            seen_flags.add(spelling)
        section = row["section"]
        if type(section) is not int or not 1 <= section <= 14:
            errors.append(f"{name}: section must be an integer from 1 to 14")
        if type(row["project_safe"]) is not bool:
            errors.append(f"{name}: project_safe must be a boolean")
        if row["class"] not in ("user", "advanced", "experimental", "internal"):
            errors.append(f"{name}: unknown class")
        if row["status"] not in ("on", "opt-in", "staged"):
            errors.append(f"{name}: unknown status")
        if row["status"] == "staged" and not (
                isinstance(row["flip_release"], str) and RELEASE_VERSION.fullmatch(row["flip_release"])
                and isinstance(row["reason"], str) and row["reason"].strip()):
            errors.append(f"{name}: staged setting requires a reason and flip release")
        for field in ("meaning", "help", "reason", "since"):
            if not isinstance(row[field], str) or not row[field].strip():
                errors.append(f"{name}: {field} must contain text")
        kind, default, choices = row["type"], row["default"], row["choices"]
        expected_type = ({"bool": bool, "int": int, "float": float, "str": str, "enum": str,
                          "env": str, "list[str]": list}.get(kind)
                         if isinstance(kind, str) else None)
        if expected_type is None or (default is not None and type(default) is not expected_type):
            errors.append(f"{name}: default does not match type {kind!r}")
        bounds = (kind in {"int", "float"} and isinstance(choices, dict) and choices
                  and choices.keys() <= {"min", "max"}
                  and all(type(value) in {int, float} and math.isfinite(value) for value in choices.values()))
        if not (bounds or isinstance(choices, list)) or (kind == "enum" and (
                not choices or any(not isinstance(choice, str) for choice in choices))):
            errors.append(f"{name}: invalid choices for {kind!r}")
        if kind == "float" and type(default) is float and not math.isfinite(default):
            errors.append(f"{name}: default must be finite")
        matching = next((item for item in (name, *row["old_env"]) if item in readers or item in telemetry), name)
        actual = effective_default(matching, readers, kind, telemetry, computed)
        if matching == "STATEFRAME_CHALLENGE_BUDGET" and actual == "off":
            actual = 0
        if matching == "STATEFRAME_EDIT_SCOPE_WIDEN":
            actual = {"off": "scoped", "on": "widen"}.get(actual, actual)
        if matching == "STATEFRAME_CHECKPOINT" and actual == "on":
            actual = "save"
        if cli_actions is not None and name is None:
            action = next((cli_actions[item] for item in (flag, *row["old_cli"]) if item in cli_actions), None)
            if action is not None:
                actual = _cli_default(action, computed)
        if actual is UNRESOLVED:
            if matching in readers or matching in engine:
                errors.append(f"{name}: could not resolve the source default")
        elif type(actual) is not type(default) or actual != default:
            if refresh:
                row["default"] = actual
            else:
                errors.append(f"{name}: catalog default {default!r} != source default {actual!r}")
        if kind == "enum" and row["default"] is not None and row["default"] not in choices:
            errors.append(f"{name}: default {row['default']!r} is outside the supported choices")

    live = (set(readers) | telemetry.keys()) - REGISTRY_ONLY
    for name in sorted(engine - live - REGISTRY_ONLY):
        errors.append(f"{name}: engine registry lists a setting without a source reader")
    for name in sorted(live - seen_envs):
        errors.append(f"{name}: source read has no catalog entry")
    for row in valid_rows:
        if not live.intersection((row["env"], *row["old_env"])) and (
                cli_actions is None or not cli_actions.keys() & {row["cli"], *row["old_cli"]}):
            errors.append(f"{row['env'] or row['cli']}: catalog entry has no source reader")
        for key in row["needs"]:
            if key not in keys:
                errors.append(f"{row['env']}: unknown dependency {key}")
    if cli_actions is not None:
        errors.extend(f"{flag}: CLI option has no catalog entry" for flag in sorted(cli_actions.keys() - seen_flags))
    return errors


def _cli_default(action, computed):
    flag = action.option_strings[0]
    if flag == "--max-turns":
        return int(computed["REACT_STEPS"])
    if flag in {"--no-project-hooks", "--no-powerups"}:
        return not action.default
    return computed.get(flag, action.default)


def _check_renames(rows):
    installed = PACKAGE / "config" / "renames.tsv"
    by_key = {row["key"]: row for row in rows}
    with installed.open(encoding="utf-8", newline="") as stream:
        errors = []
        for rename in csv.DictReader(stream, delimiter="\t"):
            key = rename["new_key"]
            row = by_key.get(key)
            if row is not None and row["class"] == "internal":
                errors.append(f"{key}: internal settings cannot be renamed")
            for field in ("env", "cli"):
                current, previous = rename["new_" + field], rename["old_" + field]
                if current and (row is None or row[field] != current
                                or previous != current and previous not in row["old_" + field]):
                    errors.append(f"{key}: {field} rename has no matching catalog entry")
        return errors


def check_bindings(rows, cli_actions):
    """Require supported inputs to have a usable TOML path to a consumer."""
    from stateframe import runner
    from stateframe.config.resolver import _host_grant_carrier
    from stateframe.otel.config import operator_carriers

    by_env = {name: row for row in rows for name in (row["env"], *row["old_env"]) if name}
    by_flag = {flag: row for row in rows for flag in (row["cli"], *row["old_cli"]) if flag}
    # Only trace transport is supported. The three signal-neutral readers below
    # remain lower-priority standard environment fallbacks for the same setting.
    trace_fallbacks = {
        f"OTEL_EXPORTER_OTLP_{suffix}": f"OTEL_EXPORTER_OTLP_TRACES_{suffix}"
        for suffix in ("PROTOCOL", "COMPRESSION", "TIMEOUT")
    }
    telemetry = {trace_fallbacks.get(name, name) for name in operator_carriers()}
    operator_env = (set(runner.SHELL_SETTINGS) | set(runner.USER_ENV) | set(runner.OPT_IN_SWITCHES)
                    | set(runner.OPERATOR_CONTEXT_SETTINGS) | telemetry) - runner.INTERNAL_BENCHMARK_SWITCHES.keys()
    errors = [f"{name}: supported operator environment setting needs a public TOML entry"
              for name in sorted(operator_env)
              if name not in by_env or by_env[name]["class"] == "internal"]
    errors.extend(f"{flag}: supported operator flag needs a public TOML entry"
                  for flag in sorted(runner._CONFIG_TOOL_ATTRIBUTES)
                  if flag not in by_flag or by_flag[flag]["class"] == "internal")
    carriers = {name for name in runner._configuration_carriers() if not _host_grant_carrier(name)}
    carriers.update(operator_carriers())
    for row in rows:
        if row["class"] != "internal" and not (
                carriers.intersection((row["env"], *row["old_env"]))
                or cli_actions.keys() & {row["cli"], *row["old_cli"]}):
            errors.append(f"{row['key']}: public TOML setting has no product binding")
    return errors


def sync_reference(*, write):
    from stateframe.config.cli import render_guide, render_template

    artifacts = {
        ROOT / "docs/guide/configuration.md": render_guide(),
        ROOT / "examples/stateframe.toml": render_template(),
    }
    errors = []
    for path, expected in artifacts.items():
        actual = path.read_text(encoding="utf-8") if path.exists() else None
        if actual == expected:
            continue
        if write:
            path.write_text(expected, encoding="utf-8")
        else:
            errors.append(f"{path.relative_to(ROOT)} differs; run tools/gen_config_catalog.py --write")
    return errors


def render(rows):
    """One field per line, with stable record and field order."""
    ordered = [{field: row[field] for field in FIELDS}
               for row in sorted(rows, key=lambda entry: entry["key"])]
    return json.dumps(ordered, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _inventory(readers, names):
    for name in names:
        for read in readers.get(name, ()):
            default = "?" if read.default is UNRESOLVED else repr(read.default)
            print(f"{name} {default} {read.path.relative_to(SOURCE)}:{read.line} {read.source}")
        if name not in readers:
            print(f"{name} ?")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="check the catalog (default)")
    action.add_argument("--write", "--refresh", action="store_true", help="refresh generated defaults and ordering")
    action.add_argument("--inventory", action="store_true", help="list source readers")
    parser.add_argument("names", nargs="*", help="environment names to list with --inventory")
    args = parser.parse_args(argv)
    if args.names and not args.inventory:
        parser.error("names require --inventory")
    readers, modules = source_readers()
    _table_readers(readers, modules)
    engine, telemetry = _registries()
    if args.inventory:
        _inventory(readers, args.names or sorted(set(readers) | engine | set(telemetry)))
        return 0
    computed = _effective_defaults(modules)
    cli_actions = _cli_actions()
    try:
        original = CATALOG.read_text(encoding="utf-8")
        rows = json.loads(original)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{CATALOG.relative_to(ROOT)}: {error}\n")
    if not isinstance(rows, list):
        parser.exit(1, "configuration catalog must be a JSON array\n")
    errors = validate(rows, readers, engine, telemetry, computed, refresh=args.write, cli_actions=cli_actions)
    errors.extend(_check_renames(rows))
    if args.write and not errors:
        errors = validate(rows, readers, engine, telemetry, computed, cli_actions=cli_actions)
    if not errors:
        errors = check_bindings(rows, cli_actions)
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    updated = render(rows)
    if args.write:
        if updated != original:
            CATALOG.write_text(updated, encoding="utf-8")
    elif updated != original:
        parser.exit(1, "catalog order or formatting differs; run tools/gen_config_catalog.py --write\n")
    if errors := sync_reference(write=args.write):
        parser.exit(1, "\n".join(errors) + "\n")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(SOURCE))
    sys.exit(main())
