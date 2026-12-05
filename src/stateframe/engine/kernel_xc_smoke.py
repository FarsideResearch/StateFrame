"""Exercise public Python entries with collaborators retained from visible passing tests."""

from __future__ import annotations

import ast
import asyncio
import builtins
import contextlib
import gc
import hashlib
import importlib
import inspect
import json
import os
import re
import signal
import stat
import sys
import tempfile
import time
import tokenize
import types
import uuid
from collections import deque
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from subprocess import TimeoutExpired
from unittest.mock import NonCallableMock

SWITCH = "STATEFRAME_XC_SMOKE"
_BUDGET = 20
_LAUNCHER = "/tmp/sf_launch.py"
_ERRORS = (NameError, UnboundLocalError, AttributeError, ImportError, ModuleNotFoundError, TypeError)
_ERROR_NAMES = frozenset(error.__name__ for error in _ERRORS)
_TEST_DIRS = {"test", "tests", "testing", "visible_tests", "spec", "specs", "probes"}
_EXCLUDED = {"_witness", "backups", "venv", "env", "virtualenv", "site-packages", "dist-packages"}
_DYNAMIC = {"getattr", "setattr", "delattr", "hasattr", "__getattr__", "__getattribute__", "__setattr__"}
_DESCRIPTORS = {"__get__", "__set__", "__delete__", *_DYNAMIC}
_MISSING = object()
_EMPTY = inspect.Parameter.empty
_IMMUTABLE = {type(None), bool, int, float, complex, str, bytes, tuple, frozenset, range,
              types.EllipsisType, types.NotImplementedType}
_CHILD_ERRORS = {"deadline": "smoke deadline reached", "module_import": "smoke module import failed",
                 "module_timeout": "smoke module import timed out"}

# The sandbox has a private /tmp. Send the trusted plugin source over stdin rather
# than adding a read grant or exposing a host temporary directory to the project.
_BOOTSTRAP = f"""\
import asyncio, json, runpy, site, sys, types
from pathlib import Path

# The event loop's private socketpair must be opened before socket creation is
# disabled. The pair is already connected and cannot reach any other endpoint.
loop = asyncio.new_event_loop()
if sys.platform == "linux":
    launcher = Path(sys.argv[1])
    if str(launcher) != {_LAUNCHER!r} or launcher.is_symlink():
        raise SystemExit("unexpected sandbox launcher")
    runpy.run_path(str(launcher))["install_syscall_filter"](network_none=True)
payload = json.load(sys.stdin)
site.main()
import pytest
runtime = types.ModuleType("_sf_xc_smoke_runtime")
sys.modules[runtime.__name__] = runtime
exec(compile(payload["runtime"], "<smoke runtime>", "exec"), runtime.__dict__)
plugin = types.ModuleType("_sf_xc_smoke_plugin")
plugin.payload = payload
plugin.loop = loop
exec(compile(payload["plugin"], "<smoke plugin>", "exec"), plugin.__dict__)
root = Path(payload["root"])
sys.path[:0] = [str(root / "src"), str(root)]
status = pytest.main(
    ["-p", "no:cacheprovider", "-o", "addopts=", "-q", *payload["tests"]],
    plugins=[plugin],
)
if status in (0, 1) and plugin.recorder.finished:
    receipt = {{"failures": plugin.recorder.failures, "error": plugin.recorder.error}}
    print("\\n" + payload["receipt"] + json.dumps(receipt), flush=True)
raise SystemExit(status)
"""

_PLUGIN = """\
import pytest
from _sf_xc_smoke_runtime import _Recorder

recorder = _Recorder(payload, pytest.MonkeyPatch, loop)
pytest_ignore_collect = recorder.ignore
pytest_collection_modifyitems = recorder.select
pytest_collection_finish = recorder.collected
pytest_sessionfinish = recorder.finish

@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_call(item):
    with recorder.locals(item):
        return (yield)

@pytest.hookimpl(tryfirst=True)
def pytest_runtest_teardown(item):
    recorder.teardown(item)

@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    recorder.report(item, report)
    return report
"""


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Read the opt-in switch, defaulting to off."""
    source = os.environ if environ is None else environ
    return source.get(SWITCH, "off").strip().lower() in {"on", "1", "true"}


def _relative(root: Path, value: str | Path) -> Path | None:
    path = root / value
    try:
        relative = path.relative_to(root)
        parts = {part.casefold() for part in relative.parts}
        if (parts & _EXCLUDED or any(part.startswith(".") for part in relative.parts)
                or path.suffix != ".py" or path.resolve() != path or not stat.S_ISREG(path.stat().st_mode)):
            return None
    except (FileNotFoundError, NotADirectoryError, ValueError):
        return None
    return relative


def _is_test(path: Path) -> bool:
    name = path.name.casefold()
    return (any(part.casefold() in _TEST_DIRS for part in path.parts[:-1])
            or name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py")


def _error(reason: str) -> list[dict]:
    return [{"check": "smoke", "kind": "XC_ERROR", "reason": reason}]


def _read_receipt(output: str, receipt: str) -> list[dict]:
    raw = next((line[len(receipt):] for line in output.splitlines() if line.startswith(receipt)), None)
    if raw is None:
        return _error("missing smoke receipt")
    try:
        data = json.loads(raw)
    except ValueError:
        return _error("invalid smoke receipt")
    if not isinstance(data, dict) or set(data) != {"failures", "error"}:
        return _error("invalid smoke receipt")
    error = data["error"]
    if error is not None:
        return _error(_CHILD_ERRORS.get(error, "invalid smoke receipt") if isinstance(error, str)
                      else "invalid smoke receipt")
    failures = data["failures"]
    text_fields = {"kind", "module", "symbol", "selector", "observed", "span", "signature"}
    if not isinstance(failures, list) or any(
        not isinstance(row, dict) or row.get("check") != "smoke"
        or type(row.get("line")) is not int or row["line"] < 1
        or any(not isinstance(row.get(field), str) for field in text_fields)
        or row["kind"] not in _ERROR_NAMES
        for row in failures
    ):
        return _error("invalid smoke receipt")
    return failures


def check(
    root: Path, changed: Sequence[str], test_paths: Sequence[str], *, environ: Mapping[str, str] | None = None,
) -> list[dict]:
    """Return failures from a bounded read-only pytest session, or an XC_ERROR."""
    deadline = time.monotonic() + _BUDGET
    if not enabled(environ):
        return []
    try:
        if __package__:
            from . import kernel_execution_policy as policy
            from .kernel_mg_runnable_probe import _module_parts, _product_path
            from .kernel_test_python import selected_test_python
        else:
            import kernel_execution_policy as policy
            from kernel_mg_runnable_probe import _module_parts, _product_path
            from kernel_test_python import selected_test_python

        root = root.resolve(strict=True)
        modules = sorted({path for value in changed if (path := _relative(root, value)) is not None
                          and not _is_test(path) and _product_path(root, value) is not None})
        tests = dict.fromkeys(path.as_posix() for value in test_paths
                              if (path := _relative(root, value)) is not None
                              and path.name.casefold() != "conftest.py")
        if not modules or not tests:
            return []
        if not policy.capability_report().path_contained:
            return _error("sandbox unavailable")
        receipt = f"XC_SMOKE_{uuid.uuid4().hex} "
        with tempfile.TemporaryDirectory(prefix="stateframe-smoke-", dir="/tmp") as scratch:
            plugin = Path(scratch) / "recorder.py"
            plugin.write_text(_PLUGIN, encoding="utf-8")
            payload = json.dumps({
                "root": str(root), "modules": [(path.as_posix(), ".".join(_module_parts(path))) for path in modules],
                "tests": list(tests), "runtime": Path(__file__).read_text(encoding="utf-8"),
                "plugin": plugin.read_text(encoding="utf-8"), "receipt": receipt, "deadline": deadline - 1,
            })
            timeout = deadline - time.monotonic()
            if timeout <= 0:
                return _error("smoke deadline reached")
            result = policy.run_sandboxed(
                [selected_test_python(), "-I", "-S", "-B", "-X", "pycache_prefix=/dev/null",
                 "-c", _BOOTSTRAP, _LAUNCHER],
                root, input_data=payload, env={"PATH": os.defpath}, timeout=timeout,
                cpu_seconds=_BUDGET, output_limit=256 * 1024, readonly_workspace=True,
            )
        if result.timed_out:
            return _error("smoke timed out")
        if result.completed.returncode not in (0, 1):
            return _error("smoke harness failed")
        if time.monotonic() >= deadline:
            return _error("smoke deadline reached")
        return _read_receipt(result.completed.stdout, receipt)
    except (TimeoutError, TimeoutExpired):
        return _error("smoke timed out")
    except OSError:
        return _error("smoke filesystem error")
    except Exception:  # noqa: BLE001 - only the completed checks can offer model evidence
        return _error("smoke execution failed")


def _walk(roots):
    """Walk instance state without invoking properties, iteration hooks or repr."""
    queue = deque(roots)
    seen = set()
    while queue:
        value, unordered = queue.popleft()
        if id(value) in seen:
            continue
        seen.add(id(value))
        cls = type(value)
        if issubclass(cls, (type, types.ModuleType, types.FunctionType, types.MethodType,
                            types.FrameType, types.CodeType, types.TracebackType)):
            continue
        if cls.__module__.startswith(("_pytest.", "pytest.", "pluggy.")):
            yield value, unordered
            continue
        yield value, unordered
        # A set has no stable first member. Its members can still supply a type
        # when there is only one instance of that type in the unordered graph.
        unordered = unordered or isinstance(value, (set, frozenset))
        queue.extend((child, unordered) for child in gc.get_referents(value))


def _definitions(node):
    """Find definitions in the current namespace, including those under control flow."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            yield child
        else:
            yield from _definitions(child)


def _definition_index(scope, prefix=""):
    for node in _definitions(scope):
        name = prefix + node.name
        yield name, node
        yield from _definition_index(node, name + ".")


def _resolve(expression, namespace):
    """Resolve a dotted name from raw namespaces without evaluating annotations."""
    if isinstance(expression, ast.Name):
        return namespace.get(expression.id, _MISSING)
    if isinstance(expression, ast.Attribute):
        owner = _resolve(expression.value, namespace)
        if isinstance(owner, (types.ModuleType, type)):
            return vars(owner).get(expression.attr, _MISSING)
    return _MISSING


def _annotation(value, namespace):
    if isinstance(value, str):
        expression = ast.parse(value, mode="eval").body
        if isinstance(expression, ast.Constant) and isinstance(expression.value, str):
            expression = ast.parse(expression.value, mode="eval").body
        return _resolve(expression, namespace)
    return value


def _signature(fn):
    if sys.version_info >= (3, 14):
        import annotationlib

        return inspect.signature(fn, follow_wrapped=False, annotation_format=annotationlib.Format.STRING)
    return inspect.signature(fn, follow_wrapped=False)


@dataclass
class _Source:
    tree: ast.Module
    lines: list[str]
    definitions: dict[str, ast.AST | None]
    conditional_imports: set[str]
    import_guards: list[tuple[int, int]]
    star_import: bool

    @classmethod
    def read(cls, path: Path):
        with tokenize.open(path) as source:
            text = source.read()
        tree = ast.parse(text)
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        imports = [node for node in parents if isinstance(node, (ast.Import, ast.ImportFrom))]
        guarded = [node for node in imports
                   if not isinstance(parents[node], (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef))]
        conditional = {
            alias.asname or alias.name.partition(".")[0]
            for node in guarded for alias in node.names
        }
        guards = set()
        for node in guarded:
            ancestor = parents[node]
            while not isinstance(ancestor, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if isinstance(ancestor, ast.stmt):
                    guards.add((ancestor.lineno, ancestor.end_lineno))
                ancestor = parents[ancestor]
        definitions = {}
        for name, node in _definition_index(tree):
            definitions[name] = None if name in definitions else node
        return cls(tree, text.split("\n"), definitions, conditional, sorted(guards),
                   any(alias.name == "*" for node in imports for alias in node.names))

    def definition(self, qualname):
        return self.definitions.get(qualname)

    def statement(self, line, code):
        if (self.star_import or code.co_name in _DESCRIPTORS
                or any(start <= line <= end for start, end in self.import_guards)):
            return None
        scope = self.definition(code.co_qualname.replace(".<locals>.", "."))
        if scope is None and code.co_name != "<module>":
            return None
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
            not isinstance(decorator, ast.Name) or decorator.id not in {"staticmethod", "classmethod"}
            for decorator in scope.decorator_list
        ):
            return None
        return min(
            (node for node in reversed(list(ast.walk(scope or self.tree))) if isinstance(node, ast.stmt)
             and node.lineno <= line <= node.end_lineno),
            key=lambda node: node.end_lineno - node.lineno,
            default=None,
        )


def _mock(value):
    cls = type(value)
    return issubclass(cls, NonCallableMock) or (issubclass(cls, type) and NonCallableMock in value.__mro__)


def _operand(expression, frame):
    """Inspect the straightforward member paths in a failing statement."""
    if isinstance(expression, ast.Name):
        return frame.f_locals.get(expression.id, frame.f_globals.get(expression.id,
                                                                     frame.f_builtins.get(expression.id, _MISSING)))
    if isinstance(expression, ast.Attribute):
        owner = _operand(expression.value, frame)
        if owner is not _MISSING:
            member = inspect.getattr_static(owner, expression.attr, _MISSING)
            if type(member) is types.MemberDescriptorType and not isinstance(owner, type):
                try:
                    return member.__get__(owner)
                except AttributeError:
                    return _MISSING
            return member
    return _MISSING


def _descriptor(value):
    return (type(value) not in (types.FunctionType, staticmethod, classmethod,
                                types.WrapperDescriptorType, types.MethodDescriptorType)
            and inspect.getattr_static(type(value), "__get__", _MISSING) is not _MISSING)


def _certain(product, source, line, frame, raised):
    if (statement := source.statement(line, frame.f_code)) is None:
        return False
    for node in ast.walk(statement):
        if isinstance(node, ast.Name) and node.id in source.conditional_imports | _DYNAMIC:
            return False
        if isinstance(node, ast.Attribute):
            owner = _operand(node.value, frame)
            if owner is _MISSING:
                if type(raised) is AttributeError and raised.name == node.attr:
                    owner = raised.obj
                elif type(raised) not in (NameError, UnboundLocalError) or not any(
                    isinstance(part, ast.Name) and part.id == raised.name for part in ast.walk(node.value)
                ):
                    return False
            if node.attr in _DYNAMIC or product.dynamic(owner):
                return False
        if not isinstance(node, (ast.Name, ast.Attribute)):
            continue
        value = _operand(node, frame)
        if _mock(value) or any(value is getattr(builtins, name, None) for name in ("getattr", "setattr", "delattr")):
            return False
        if isinstance(node, ast.Attribute) and _descriptor(value):
            return False
        fn = value.__func__ if type(value) in (staticmethod, classmethod, types.MethodType) else value
        if type(fn) is types.FunctionType:
            relative = _relative(product.root, fn.__code__.co_filename)
            if relative is not None and product.path(relative) is None:
                return False
    return True


class _Product:
    def __init__(self, root, tests):
        self.root = root
        self.tests = tests
        self.sources = {}
        self.classes = {}

    def path(self, filename):
        relative = _relative(self.root, filename)
        if relative is not None and relative not in self.tests and not _is_test(relative):
            return relative
        return None

    def source(self, path):
        if path not in self.sources:
            self.sources[path] = _Source.read(self.root / path)
        return self.sources[path]

    def class_node(self, cls):
        if type(cls) is not type:
            return None
        if cls not in self.classes:
            self.classes[cls] = self._class_node(cls)
        return self.classes[cls]

    def _class_node(self, cls):
        module = sys.modules.get(cls.__module__)
        if module is None or not (path := self.path(vars(module).get("__file__", ""))):
            return None
        source = self.source(path)
        node = source.definition(cls.__qualname__)
        if not isinstance(node, ast.ClassDef) or source.star_import:
            return None
        namespace = {**vars(builtins), **vars(module)}
        if _resolve(ast.parse(cls.__qualname__, mode="eval").body, namespace) is not cls:
            return None
        if (node.keywords or any(_resolve(decorator.func if isinstance(decorator, ast.Call) else decorator,
                                         namespace) is not dataclass for decorator in node.decorator_list)
                or any(isinstance(name, ast.Name) and name.id in source.conditional_imports
                       for base in node.bases for name in ast.walk(base))):
            return None
        bases = tuple(_resolve(base, namespace) for base in node.bases) or (object,)
        if bases != cls.__bases__ or any(not self._known_base(base) for base in bases):
            return None
        return node

    def _known_base(self, base):
        if type(base) is not type:
            return False
        module = sys.modules.get(base.__module__)
        if module is None:
            return False
        filename = vars(module).get("__file__", "")
        if filename and Path(filename).is_relative_to(self.root):
            return self.class_node(base) is not None
        return _resolve(ast.parse(base.__qualname__, mode="eval").body, vars(module)) is base

    def dynamic(self, value):
        if isinstance(value, types.ModuleType):
            return "__getattr__" in vars(value)
        cls = value if isinstance(value, type) else type(value)
        if type(cls) is not type or issubclass(cls, NonCallableMock):
            return True
        if any(_DYNAMIC.intersection(vars(base)) for base in cls.__mro__
               if vars(builtins).get(base.__name__) is not base):
            return True
        module = sys.modules.get(cls.__module__)
        if module is not None and self.path(vars(module).get("__file__", "")):
            node = self.class_node(cls)
            return node is None or any(self._sets_receiver(method) for method in _definitions(node))
        return False

    @staticmethod
    def _sets_receiver(method):
        if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return False
        parameters = [*method.args.posonlyargs, *method.args.args]
        return bool(parameters) and any(
            isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Name)
            and node.args[0].id == parameters[0].arg
            and ((isinstance(node.func, ast.Name) and node.func.id in {"setattr", "delattr"})
                 or (isinstance(node.func, ast.Attribute) and node.func.attr in {"setattr", "delattr"}))
            for node in ast.walk(method)
        )

    def failure(self, error, selector):
        trace = error.__traceback__
        if trace is None or trace.tb_next is None:
            return None
        # Require the actual raising frame to be product code. Also check the
        # route there for a descriptor or test replacement which delegated to it.
        owner = None
        trace = trace.tb_next
        while trace is not None:
            frame, line = trace.tb_frame, trace.tb_lineno
            path = self.path(frame.f_code.co_filename)
            if path is None:
                owner = None
            else:
                source = self.source(path)
                if not _certain(self, source, line, frame, error if trace.tb_next is None else None):
                    return None
                owner = path, source, frame, line
            trace = trace.tb_next
        if owner is None:
            return None
        path, source, frame, line = owner
        if type(error) is AttributeError and error.name is not None and (
            self.dynamic(error.obj) or inspect.getattr_static(error.obj, error.name, _MISSING) is not _MISSING
        ):
            return None
        kind = type(error).__name__
        symbol = frame.f_code.co_qualname if frame.f_code.co_name != "<module>" else ""
        observed = str(error)[:240]
        normalized = re.sub(r"0x[\da-f]+|\d+", "", observed, flags=re.IGNORECASE)
        signature = hashlib.sha256(f"smoke|{kind}|{path.as_posix()}|{symbol}|{normalized}".encode()).hexdigest()
        return {"check": "smoke", "kind": kind, "module": path.as_posix(), "symbol": symbol, "line": line,
                "selector": selector, "observed": observed, "span": "\n".join(source.lines[max(0, line - 3):line + 3]),
                "signature": signature}


class _Pool:
    def __init__(self, product, monkeypatch_type):
        self.product = product
        self.monkeypatch_type = monkeypatch_type
        self.instances = {}
        self.fixtures = {}

    def snapshot(self, fixtures, locals_):
        instances, unordered = {}, {}
        roots = [*(fixtures.values()), *(locals_.values())]
        for value, without_order in _walk((value, False) for value in roots):
            if type(value) is self.monkeypatch_type and (value._setattr or value._setitem):
                return {}, {}
            if self.product.class_node(type(value)) is not None:
                target = unordered if without_order else instances
                if without_order and type(value) in target:
                    target[type(value)] = None
                else:
                    target.setdefault(type(value), value)
        for cls, value in unordered.items():
            if value is not None:
                instances.setdefault(cls, value)
        named = {name: value for name, value in fixtures.items() if self.product.class_node(type(value)) is not None}
        return instances, named

    def bind(self, fn, prefix, owner=None):
        if "__signature__" in vars(fn):
            return None
        signature = _signature(fn)
        args, kwargs, labels = list(prefix), {}, []
        namespace = fn.__globals__ if owner is None else {**fn.__globals__, **vars(owner)}
        path = self.product.path(fn.__code__.co_filename)
        if path is None or (source := self.product.source(path)).star_import:
            return None
        for param in list(signature.parameters.values())[len(prefix):]:
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD) or param.default is not _EMPTY:
                continue
            if param.annotation is _EMPTY:
                value = self.fixtures.get(param.name, _MISSING)
                label = f"<fixture {param.name}>"
            else:
                if isinstance(param.annotation, str) and source.conditional_imports.intersection(
                    re.findall(r"\b\w+\b", param.annotation)
                ):
                    return None
                if (isinstance(param.annotation, type)
                        and any(namespace.get(name) is param.annotation for name in source.conditional_imports)):
                    return None
                cls = _annotation(param.annotation, namespace)
                if self.product.class_node(cls) is None:
                    return None
                exact = self.instances.get(cls, _MISSING)
                value = exact if exact is not _MISSING else next(
                    (obj for candidate, obj in self.instances.items() if cls in candidate.__mro__), _MISSING,
                )
                label = type(value).__qualname__
            if value is _MISSING:
                return None
            labels.append(label)
            if param.kind == param.POSITIONAL_ONLY:
                args.append(value)
            else:
                kwargs[param.name] = value
        signature.bind(*args, **kwargs)
        return args, kwargs, ", ".join(labels)


class _CallTimeout(BaseException):
    pass


def _expired(signum, frame):
    raise _CallTimeout


@contextlib.contextmanager
def _alarm(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _CallTimeout
    handler = signal.getsignal(signal.SIGALRM)
    previous = signal.setitimer(signal.ITIMER_REAL, 0)
    try:
        signal.signal(signal.SIGALRM, _expired)
        signal.setitimer(signal.ITIMER_REAL, min(2, remaining))
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, *previous)


def _function(value, path, qualname, node, product):
    if not isinstance(value, types.FunctionType) or value.__qualname__ != qualname:
        return False
    return (product.path(value.__code__.co_filename) == path
            and node.lineno == value.__code__.co_firstlineno
            and not node.decorator_list)


def _invoke(product, deadline, target, binding, selector, *, receiver=_MISSING, loop=None):
    try:
        args, kwargs, labels = binding
        with _alarm(deadline):
            values = (args, kwargs) if receiver is _MISSING else (receiver, args, kwargs)
            originals = set()
            for value, _ in _walk([(values, False)]):
                if _mock(value):
                    return None, None
                if type(value) not in _IMMUTABLE:
                    originals.add(id(value))
            copied = deepcopy(values)
            if any(id(value) in originals or _mock(value) for value, _ in _walk([(copied, False)])):
                return None, None
            if receiver is _MISSING:
                args, kwargs = copied
            else:
                copied_receiver, args, kwargs = copied
                if type(copied_receiver) is not type(receiver):
                    return None, None
                args.insert(0, copied_receiver)
            original_args, original_kwargs = values[-2:]
            copied_args = args if receiver is _MISSING else args[1:]
            if (any(type(before) is not type(after) for before, after in zip(original_args, copied_args, strict=True))
                    or any(type(value) is not type(kwargs[key]) for key, value in original_kwargs.items())):
                return None, None
            try:
                if loop is not None:
                    loop.run_until_complete(target(*args, **kwargs))
                elif isinstance(target, type):
                    return target(*args, **kwargs), None
                else:
                    target(*args, **kwargs)
            except _ERRORS as error:
                failure = (product.failure(error, f"{selector}({labels})") if type(error) in _ERRORS else None)
                return None, failure
            except BaseException:  # noqa: BLE001 - Domain failures and interrupted calls carry no evidence.
                return None, None
    except (Exception, _CallTimeout, SystemExit, KeyboardInterrupt):  # noqa: BLE001 - Calls are advisory.
        return None, None
    return None, None


class _Recorder:
    def __init__(self, payload, monkeypatch_type, loop):
        self.root = Path(payload["root"])
        self.tests = {Path(path) for path in payload["tests"]}
        self.product = _Product(self.root, self.tests)
        self.pool = _Pool(self.product, monkeypatch_type)
        self.loop = loop
        self.deadline = payload["deadline"]
        self.modules = payload["modules"]
        self.order = {}
        self.choices = ({}, {})
        self.captured = {}
        self.passing = set()
        self.local_values = {}
        self.failures = []
        self.finished = False
        self.error = None

    def ignore(self, collection_path):
        path = collection_path.relative_to(self.root) if collection_path.is_relative_to(self.root) else None
        if path is None or any(part.casefold() in _EXCLUDED for part in path.parts):
            return True
        if collection_path.is_file() and path not in self.tests:
            return True
        return None

    def select(self, session, config, items):
        selected, rejected = [], []
        for item in items:
            allowed = item.path.is_relative_to(self.root) and item.path.relative_to(self.root) in self.tests
            (selected if allowed else rejected).append(item)
        items[:] = selected
        if rejected:
            config.hook.pytest_deselected(items=rejected)

    def collected(self, session):
        self.order = {item: index for index, item in enumerate(session.items)}

    @contextlib.contextmanager
    def locals(self, item):
        previous = sys.getprofile()
        function = inspect.unwrap(getattr(item, "obj", None))
        code = getattr(function, "__code__", None)

        def profile(frame, event, arg):
            if event == "return" and frame.f_code is code:
                self.local_values[item] = dict(frame.f_locals)
            if previous is not None:
                previous(frame, event, arg)

        sys.setprofile(profile)
        try:
            yield
        finally:
            sys.setprofile(previous)

    def teardown(self, item):
        local_values = self.local_values.pop(item, {})
        if item not in self.passing:
            return
        try:
            self.captured[item] = self.pool.snapshot(getattr(item, "funcargs", {}), local_values)
        except Exception:  # noqa: BLE001 - A snapshot can be incomplete.
            self.captured.pop(item, None)

    def report(self, item, report):
        if report.when == "call" and report.passed and not hasattr(report, "wasxfail"):
            self.passing.add(item)
        if report.when != "teardown":
            return
        self.passing.discard(item)
        snapshot = self.captured.pop(item, None)
        if snapshot is None or not report.passed or item not in self.order:
            return
        for choices, candidates in zip(self.choices, snapshot, strict=True):
            for position, (key, value) in enumerate(candidates.items()):
                rank = self.order[item], position
                if key not in choices or rank < choices[key][0]:
                    choices[key] = rank, value

    def finish(self, session, exitstatus):
        if exitstatus not in (0, 1):
            return
        for destination, choices in zip((self.pool.instances, self.pool.fixtures), self.choices, strict=True):
            for key, (_, value) in sorted(choices.items(), key=lambda entry: entry[1][0]):
                destination[key] = value
        for filename, name in self.modules:
            if time.monotonic() >= self.deadline:
                break
            path = Path(filename)
            try:
                with _alarm(self.deadline):
                    roots = [str(self.root / "src"), str(self.root)]
                    if path.parts[0] != "src":
                        roots.reverse()
                    sys.path[:0] = roots
                    try:
                        module = importlib.import_module(name)
                    finally:
                        del sys.path[:len(roots)]
                    if self.product.path(vars(module).get("__file__", "")) != path:
                        self.error = "module_import"
                        break
                    source = self.product.source(path)
                    entries = sorted({node.name for node in _definitions(source.tree) if not node.name.startswith("_")})
                self.entries(vars(module), entries, source, path)
            except _CallTimeout:
                self.error = "module_timeout"
                break
            except (Exception, SystemExit, KeyboardInterrupt):  # noqa: BLE001 - incomplete module scan
                self.error = "module_import"
                break
        if time.monotonic() >= self.deadline:
            self.error = "deadline"
        self.finished = True

    def entries(self, namespace, names, source, path, owner=None, receiver=_MISSING):
        for name in names:
            if time.monotonic() >= self.deadline:
                return
            qualname = name if owner is None else f"{owner.__qualname__}.{name}"
            node = source.definition(qualname)
            value = namespace.get(name, _MISSING)
            try:
                if isinstance(node, ast.ClassDef) and self.product.class_node(value) is node:
                    self.smoke_class(value, node, source, path)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.smoke_function(value, node, path, qualname, owner, receiver)
            except (Exception, _CallTimeout, SystemExit, KeyboardInterrupt):  # noqa: BLE001, S112 - Advisory.
                continue

    def smoke_class(self, cls, node, source, path):
        receiver = self.pool.instances.get(cls, _MISSING)
        if receiver is _MISSING:
            initializer = inspect.getattr_static(cls, "__init__")
            if initializer is object.__init__:
                binding = [], {}, ""
            elif isinstance(initializer, types.FunctionType):
                bound = self.pool.bind(initializer, [_MISSING], cls)
                binding = (bound[0][1:], bound[1], bound[2]) if bound is not None else None
            else:
                return
            if binding is None:
                return
            allocator = inspect.getattr_static(cls, "__new__")
            if allocator is not object.__new__:
                if (type(allocator) is not staticmethod or type(allocator.__func__) is not types.FunctionType
                        or self.product.path(allocator.__func__.__code__.co_filename) is None):
                    return
                _signature(allocator.__func__).bind(cls, *binding[0], **binding[1])
            receiver, failure = _invoke(self.product, self.deadline, cls, binding, cls.__qualname__)
            if failure:
                self.failures.append(failure)
            if type(receiver) is not cls:
                return
        names = sorted({child.name for child in _definitions(node) if not child.name.startswith("_")})
        self.entries(vars(cls), names, source, path, cls, receiver)

    def smoke_function(self, value, node, path, qualname, owner, receiver):
        prefix = []
        copy_receiver = _MISSING
        if owner is not None:
            if type(value) in (staticmethod, classmethod):
                descriptor = type(value)
                if (len(node.decorator_list) != 1 or not isinstance(node.decorator_list[0], ast.Name)
                        or node.decorator_list[0].id != descriptor.__name__):
                    return
                value = value.__func__
                if (not isinstance(value, types.FunctionType) or value.__qualname__ != qualname
                        or self.product.path(value.__code__.co_filename) != path
                        or value.__code__.co_firstlineno != node.decorator_list[0].lineno):
                    return
                if descriptor is classmethod:
                    prefix = [owner]
            else:
                copy_receiver = receiver
                prefix = [receiver]
                if not _function(value, path, qualname, node, self.product):
                    return
        elif not _function(value, path, qualname, node, self.product):
            return
        binding = self.pool.bind(value, prefix, owner)
        if binding is None or inspect.isasyncgenfunction(value) or inspect.isgeneratorfunction(value):
            return
        if copy_receiver is not _MISSING:
            binding = binding[0][1:], binding[1], binding[2]
        asynchronous = inspect.iscoroutinefunction(value)
        if asynchronous and (self.loop.is_closed() or asyncio.all_tasks(self.loop)):
            return
        _, failure = _invoke(self.product, self.deadline, value, binding, qualname, receiver=copy_receiver,
                             loop=self.loop if asynchronous else None)
        if failure:
            self.failures.append(failure)
