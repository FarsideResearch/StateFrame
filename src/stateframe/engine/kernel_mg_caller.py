"""Offer a source-backed caller relation at a Python file's first applied edit."""
from __future__ import annotations

import ast
import os
import tokenize
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path, PurePosixPath

from kernel_design_clauses import EDIT_TOOLS
from kernel_mg_text import byte_len, clip, path_label
from kernel_product_manifest import DEFAULT_EXCLUDED_DIRS

SWITCH = "STATEFRAME_MG_CALLER"
_STATE = "_mg_caller_edited_paths"
_LIMIT = 400
_EXCLUDED_DIRS = DEFAULT_EXCLUDED_DIRS | {"tests", "_witness"}
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_DEFINITIONS = (*_FUNCTIONS, ast.ClassDef)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_SCOPES = (*_DEFINITIONS, ast.Lambda, *_COMPREHENSIONS)
_Function = ast.FunctionDef | ast.AsyncFunctionDef
_Definition = _Function | ast.ClassDef
_Symbol = tuple[str, str]


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return env.get(SWITCH, "off").strip().lower() in {"on", "1", "true"}


def _excluded_dir(name: str) -> bool:
    return name.startswith(".") or name.casefold() in _EXCLUDED_DIRS


def _product(path: str) -> bool:
    relative = PurePosixPath(path)
    name = relative.name
    return (path.isprintable() and relative.as_posix() == path and not path.startswith(("/", "@"))
            and name.endswith(".py") and name not in {".py", "conftest.py"}
            and not name.startswith((".", "test_")) and not name.endswith("_test.py")
            and not any(_excluded_dir(part) for part in relative.parts[:-1]))


def _parse(source: str) -> ast.Module | None:
    try:
        return ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return None


def _trees(root: Path, path: str, edited: ast.Module) -> Iterator[tuple[str, ast.Module]]:
    yield path, edited
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [name for name in dirs if not _excluded_dir(name)]
        for name in files:
            source = Path(directory, name)
            relative = source.relative_to(root).as_posix()
            if relative == path or not _product(relative):
                continue
            try:
                if source.is_symlink() or not source.is_file():
                    continue
                with tokenize.open(source) as stream:
                    tree = _parse(stream.read())
            except (OSError, SyntaxError, UnicodeError):
                continue
            if tree is not None:
                yield relative, tree


def _nodes(body: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """Walk one lexical scope, leaving nested definitions to their own scope."""
    stack = list(reversed(list(body)))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, _SCOPES):
            stack.extend(reversed(list(ast.iter_child_nodes(node))))


def _names(node: ast.AST) -> tuple[str, ...]:
    if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
        return (node.id,)
    if isinstance(node, (*_DEFINITIONS, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
        return (node.name,)
    if isinstance(node, ast.MatchMapping) and node.rest:
        return (node.rest,)
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return tuple(alias.asname or alias.name.split(".")[0] for alias in node.names)
    if isinstance(node, _COMPREHENSIONS):
        return tuple(child.target.id for child in ast.walk(node)
                     if isinstance(child, ast.NamedExpr) and isinstance(child.target, ast.Name))
    return ()


def _chain(node: ast.AST | None) -> tuple[str, ...]:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return (node.id, *reversed(parts)) if isinstance(node, ast.Name) else ()


def _args(function: _Function) -> list[ast.arg]:
    args = function.args
    return [*args.posonlyargs, *args.args, *args.kwonlyargs,
            *(arg for arg in (args.vararg, args.kwarg) if arg is not None)]


def _definitions(body: list[ast.stmt], counts: Counter[str]) -> dict[str, _Definition]:
    return {node.name: node for node in body if isinstance(node, _DEFINITIONS) and counts[node.name] == 1}


def _bindings(body: list[ast.stmt], args: Iterable[str] = ()) -> Counter[str]:
    counts = Counter(args)
    counts.update(name for node in _nodes(body) for name in _names(node))
    return counts


@dataclass(frozen=True)
class _Import:
    target: tuple[str, ...]
    basis: str
    line: int
    required: tuple[str, ...] = ()


def _imports(body: list[ast.stmt], package: tuple[str, ...], counts: Counter[str]) -> dict[str, _Import]:
    if "*" in counts:
        return {}
    imports = {}
    for node in body:
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        prefix = ()
        if isinstance(node, ast.ImportFrom):
            if node.level > len(package):
                continue
            if node.level:
                prefix = package[:len(package) - node.level + 1]
            if node.module:
                prefix += tuple(node.module.split("."))
        for alias in node.names:
            parts = tuple(alias.name.split("."))
            name = alias.asname or parts[0]
            if counts[name] != 1:
                continue
            line = node.end_lineno or node.lineno
            if isinstance(node, ast.ImportFrom):
                basis = f"from {'.' * node.level}{node.module or ''} import {ast.unparse(alias)}"
                imports[name] = _Import(prefix + parts, basis, line)
            elif alias.asname:
                imports[name] = _Import(parts, f"import {ast.unparse(alias)}", line)
            else:
                imports[name] = _Import(parts[:1], f"import {alias.name}", line, parts[1:])
    return imports


def _imported(chain: tuple[str, ...], imports: dict[str, _Import], line: int = 0) -> _Import | None:
    entry = imports.get(chain[0]) if chain else None
    if entry and (not line or entry.line < line) and chain[1:len(entry.required) + 1] == entry.required:
        return entry
    return None


@dataclass
class _Module:
    package: tuple[str, ...]
    imports: dict[str, _Import]
    definitions: dict[str, _Definition]
    members: dict[str, dict[str, _Definition]]


class _Index:
    def __init__(self, trees: Iterable[tuple[str, ast.Module]]) -> None:
        self.paths: dict[tuple[str, ...], list[str]] = defaultdict(list)
        self.modules: dict[str, _Module] = {}
        self.symbols: dict[_Symbol, _Definition] = {}
        for path, tree in trees:
            parts = PurePosixPath(path[:-3]).parts
            is_package = parts[-1] == "__init__"
            name = parts[:-1] if is_package else parts
            self.paths[name].append(path)
            if len(name) > 1 and name[0] == "src":
                self.paths[name[1:]].append(path)
            package = name if is_package else name[:-1]
            counts = _bindings(tree.body)
            definitions = _definitions(tree.body, counts)
            members = {}
            for symbol, definition in definitions.items():
                self.symbols[path, symbol] = definition
                if isinstance(definition, ast.ClassDef):
                    methods = _definitions(definition.body, _bindings(definition.body))
                    members[symbol] = methods
                    for method, node in methods.items():
                        if isinstance(node, _FUNCTIONS):
                            self.symbols[path, f"{symbol}.{method}"] = node
            self.modules[path] = _Module(package, _imports(tree.body, package, counts), definitions, members)

    def resolve(self, entry: _Import, suffix: tuple[str, ...]) -> _Symbol | None:
        seen: dict[_Symbol, int] = {}
        while True:
            chain = entry.target + suffix
            limit = len(entry.target) + len(entry.required)
            for split in range(min(len(chain) - 1, limit), 0, -1):
                options = self.paths.get(chain[:split])
                if not options:
                    continue
                if len(options) != 1:
                    return None
                path = options[0]
                remainder = chain[split:]
                symbol = path, ".".join(remainder)
                if symbol in self.symbols and all(not piece.startswith("_") for piece in remainder):
                    return symbol
                alias = _imported(remainder, self.modules[path].imports)
                if alias is None:
                    return None
                # A re-export can grow the chain on each pass through the same binding.
                binding = path, remainder[0]
                if binding in seen and len(remainder) >= seen[binding]:
                    return None
                seen[binding] = len(remainder)
                entry, suffix = alias, remainder[1:]
                break
            else:
                return None


def _receiver(method: _Function) -> str:
    if any(_chain(dec)[-1:] in {("staticmethod",), ("classmethod",)} for dec in method.decorator_list):
        return ""
    args = [*method.args.posonlyargs, *method.args.args]
    return args[0].arg if args else ""


def _annotation(node: ast.expr | None) -> ast.expr | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        tree = _parse(node.value)
        if tree and len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
            return tree.body[0].value
    return node


def _fields(index: _Index, methods: dict[str, _Definition],
            imports: dict[str, _Import]) -> dict[str, tuple[_Symbol, str]]:
    constructor = methods.get("__init__")
    if not isinstance(constructor, _FUNCTIONS) or not (receiver := _receiver(constructor)):
        return {}
    written = _bindings(constructor.body)
    if receiver in written:
        return {}
    parameters = (*constructor.args.posonlyargs, *constructor.args.args, *constructor.args.kwonlyargs)
    annotations = {arg.arg: _annotation(arg.annotation) for arg in parameters if arg.arg not in written}
    mutations: Counter[str] = Counter()
    for method in methods.values():
        if isinstance(method, _FUNCTIONS) and (owner := _receiver(method)):
            for node in _nodes(method.body):
                if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
                    chain = _chain(node)
                    if len(chain) == 2 and chain[0] == owner:
                        mutations[chain[1]] += 1
    fields = {}
    for node in constructor.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or not isinstance(node.value, ast.Name):
            continue
        annotation = annotations.get(node.value.id)
        chain = _chain(annotation)
        imported = _imported(chain, imports, constructor.lineno)
        if imported is None or annotation is None:
            continue
        symbol = index.resolve(imported, chain[1:])
        if symbol is None or not isinstance(index.symbols[symbol], ast.ClassDef):
            continue
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            field = _chain(target)
            if len(field) == 2 and field[0] == receiver and mutations[field[1]] == 1:
                basis = f"{node.value.id}: {ast.unparse(annotation)}; {imported.basis}"
                fields[field[1]] = symbol, basis
    return fields


def _writes(definition: _Definition) -> str:
    body = definition.body
    if isinstance(definition, ast.ClassDef):
        constructor = _definitions(body, _bindings(body)).get("__init__")
        body = constructor.body if isinstance(constructor, _FUNCTIONS) else []
    targets = set()
    for node in _nodes(body):
        if isinstance(node, ast.Assign):
            assignments = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and node.value is not None:
            assignments = [node.target]
        else:
            continue
        for target in assignments:
            targets.update(ast.unparse(item) for item in ast.walk(target)
                           if isinstance(item, (ast.Attribute, ast.Subscript)) and isinstance(item.ctx, ast.Store))
    return ", ".join(sorted(targets))


@dataclass(frozen=True)
class _Evidence:
    consumer: _Symbol
    definition: _Symbol
    expression: str
    targets: str
    basis: str

    def rank(self, path: str) -> tuple[bool, bool, _Symbol, _Symbol, str, str, str]:
        return (self.definition[0] != path, not self.targets, self.consumer, self.definition,
                self.basis, self.targets, self.expression)


def _returns(index: _Index, consumer: _Symbol, member: _Function, imports: dict[str, _Import],
             package: tuple[str, ...], fields: dict[str, tuple[_Symbol, str]], focus: str,
             writes: dict[_Symbol, str]) -> Iterator[_Evidence]:
    path, _ = consumer
    counts = _bindings(member.body, (arg.arg for arg in _args(member)))
    receiver = _receiver(member)
    if receiver and counts[receiver] != 1:
        fields = {}
    # Module imports are already in scope when a top-level function executes.
    imports = {name: replace(entry, line=0) for name, entry in imports.items() if name not in counts}
    if "*" in counts:
        return
    imports.update(_imports(member.body, package, counts))
    for node in _nodes(member.body):
        if not isinstance(node, ast.Return) or node.value is None:
            continue
        call = node.value.value if isinstance(node.value, ast.Await) else node.value
        if not isinstance(call, ast.Call):
            continue
        chain = _chain(call.func)
        if len(chain) == 3 and chain[0] == receiver and chain[1] in fields and not chain[2].startswith("_"):
            (target_path, owner), annotation = fields[chain[1]]
            target = target_path, f"{owner}.{chain[2]}"
            basis = f"{receiver}.{chain[1]} <- {annotation}"
        elif (imported := _imported(chain, imports, call.lineno)) is not None:
            target = index.resolve(imported, chain[1:])
            basis = imported.basis
        else:
            continue
        if target is None or target not in index.symbols or target[0] == path or focus not in {path, target[0]}:
            continue
        if target not in writes:
            writes[target] = _writes(index.symbols[target])
        if target[0] == focus or writes[target]:
            yield _Evidence(consumer, target, ast.unparse(node.value), writes[target], basis)


def _evidence(index: _Index, focus: str) -> Iterator[_Evidence]:
    writes: dict[_Symbol, str] = {}
    for path, module in index.modules.items():
        for name, definition in module.definitions.items():
            if isinstance(definition, _FUNCTIONS):
                yield from _returns(index, (path, name), definition, module.imports, module.package, {}, focus, writes)
                continue
            members = module.members[name]
            class_names = _bindings(definition.body)
            imports = {key: entry for key, entry in module.imports.items() if key not in class_names}
            fields = _fields(index, members, imports)
            for method, member in members.items():
                if isinstance(member, _FUNCTIONS):
                    yield from _returns(index, (path, f"{name}.{method}"), member, module.imports,
                                        module.package, fields, focus, writes)


_BODY = "At {}, the source returns {}. In {}, the source writes {}. Binding basis: {}."
_HEADER = "[CALLER FOR {}]"


def _fit_location(location: str, limit: int) -> str:
    path, separator, symbol = location.rpartition("::")
    if byte_len(location) <= limit:
        return location
    symbol = clip(symbol, limit // 2)
    return path_label(path, limit - byte_len(separator + symbol)) + separator + symbol


def _fit(path: str, parts: tuple[str, ...]) -> tuple[str, str]:
    room = _LIMIT - byte_len(_HEADER.format("") + "\n" + _BODY.format(*("",) * len(parts)))
    sizes = list(map(byte_len, parts))
    label = path_label(path, max(room // 2, room - sum(sizes)))
    header = _HEADER.format(label)
    fields = list(parts)
    remaining = room - byte_len(label)
    # Short fields free their unused share for the longer ones.
    for count, index in enumerate(sorted(range(len(parts)), key=sizes.__getitem__)):
        limit = remaining // (len(parts) - count)
        fit = _fit_location if index in {0, 2} else clip
        fields[index] = fit(parts[index], limit)
        remaining -= byte_len(fields[index])
    return header + "\n" + _BODY.format(*fields), header


def render(root: str | os.PathLike[str], path: str, new_source: str) -> tuple[str, str, str, str] | None:
    """Return one block, its header marker, and its node key and content hash."""
    if not _product(path):
        return None
    try:
        workspace = Path(root).resolve()
        target = workspace / path
        if not workspace.is_dir() or target.resolve() != target or (target.exists() and not target.is_file()):
            return None
    except (OSError, RuntimeError, ValueError):
        return None
    edited = _parse(new_source)
    if edited is None:
        return None
    evidence = min(_evidence(_Index(_trees(workspace, path, edited)), path),
                   key=lambda item: item.rank(path), default=None)
    if evidence is None:
        return None
    parts = ("::".join(evidence.consumer), evidence.expression, "::".join(evidence.definition),
             evidence.targets or "no attribute or subscript targets", evidence.basis)
    block, header = _fit(path, parts)
    return block, header, f"caller:{path}", sha256(block.encode("utf-8")).hexdigest()


def hook_caller(measurement, d, brief, root, tool, path, new_source) -> None:
    """Call after an applied write, with the complete new file contents."""
    try:
        if not enabled() or tool not in EDIT_TOOLS:
            return
        workspace = Path(root).resolve()
        target = Path(path)
        if target.is_absolute():
            if not target.is_relative_to(workspace):
                return
            target = target.relative_to(workspace)
        relative = target.as_posix()
        if not _product(relative):
            return
        fired = getattr(measurement, _STATE, None)
        if fired is None:
            fired = set()
            setattr(measurement, _STATE, fired)
        if relative in fired:
            return
        fired.add(relative)
        offer = render(workspace, relative, new_source)
        if offer is None:
            return
        from kernel_mg_slot import offer as offer_block

        block, marker, node_key, node_hash = offer
        offer_block("mg_caller", block, marker, 3, node_key, node_hash, measurement)
        measurement.journal.emit("mg_caller_offered", path=relative, tool=tool, block_bytes=len(block.encode("utf-8")))
    except Exception as error:  # noqa: BLE001 - advisory evidence must not interrupt the run
        try:
            measurement.journal.emit("mg_caller_failed", error_type=type(error).__name__)
        except Exception:  # noqa: BLE001 - the journal is advisory here too
            return
