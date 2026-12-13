"""Every executable Python module in release artifacts needs an explicit review."""

from __future__ import annotations

import ast
from itertools import product
from pathlib import Path, PurePosixPath
import sys
import tarfile
import zipfile

import pytest


# Paths are relative to the wheel root or the sdist's project root. A main
# block is allowed only for the purpose recorded here; batch drivers live in
# maintainer task driver and are deliberately absent from both release artifacts.
ALLOWLIST = {
    "scripts/build_wheelhouse.py": "sdist installer dependency build tool",
    "tools/macos-mutations/build.py": "local Apple silicon guest build tool",
    "tools/macos-mutations/guest.py": "single-job init inside the offline guest",
    "tools/macos-mutations/verify.py": "installed guest verification on disposable files",
    "stateframe/__main__.py": "python -m stateframe command (guarded so package import checks can load it)",
    "stateframe/_child.py": "isolated engine child process",
    "stateframe/cli.py": "registered stateframe command",
    "stateframe/engine/blame_channel.py": "diagnostic command",
    "stateframe/engine/capability_release_runner.py": "release capability runner",
    "stateframe/engine/chains.py": "seam manifest diagnostic",
    "stateframe/engine/detreason/diagnosis.py": "operator diagnosis command",
    "stateframe/engine/detreason/plan_synth.py": "operator plan diagnostic",
    "stateframe/engine/detreason/priors.py": "operator prior diagnostic",
    "stateframe/engine/detreason/skeptic.py": "manual audit driver",
    "stateframe/engine/experiment_protocol.py": "experiment protocol command",
    "stateframe/engine/fixer.py": "direct fixer command",
    "stateframe/engine/kernel_bolt.py": "kernel self-test",
    "stateframe/engine/kernel_bounded_http.py": "HTTP and probe child process",
    "stateframe/engine/kernel_exec_supervisor.py": "execution supervisor child process",
    "stateframe/engine/kernel_fanout_continuation.py": "fanout continuation diagnostic command",
    "stateframe/engine/kernel_hook_driver.py": "sandbox hook child process",
    "stateframe/engine/kernel_hook_wiring.py": "pinned hook audit bundle writer",
    "stateframe/engine/kernel_liveness.py": "liveness diagnostic",
    "stateframe/engine/kernel_release_switch_registry.py": "release registry maintenance command",
    "stateframe/engine/kernel_stateframe_thinking_router.py": "operator routing command",
    # Stdlib-only, run with `python -I` by kernel_test_isolation via launcher_command:
    # runs the check argv in the disposable copy, forwards signals, removes the copy.
    "stateframe/engine/kernel_workspace_copy.py": "read-only workspace copy launcher child process",
    "stateframe/engine/probes/apply_corpus_fixes.py": "explicit corpus repair command",
    "stateframe/engine/prompt_ledger.py": "ledger diagnostic command",
    "stateframe/engine/protected_tree_guard.py": "protected tree check command",
    "stateframe/engine/sf_launch.py": "sandbox launch child process",
    "stateframe/engine/sf_mutate_boot.py": "sandbox mutation boot gate and unit runner child process",
    "stateframe/engine/sf_mutate_fetch.py": "bounded mutation HTTP broker child process",
    "stateframe/engine/sidekick.py": "sidekick self-test",
    "stateframe/engine/symbol_registry.py": "symbol registry command",
    "stateframe/parallel_journal.py": "parallel journal helper process",
    "stateframe/outer_checks.py": "outer check helper process",
    "stateframe/scripted_endpoint.py": "offline example endpoint command",
}


# Process entry points must retain their launch sites, not merely an import or
# a digest/staging reference. Operator commands above are launched externally.
# The bounded HTTP and outer-check helpers relaunch their own file by __file__.
PROCESS_LAUNCH_SITES = {
    "stateframe/_child.py": (
        "stateframe/runner.py", "stateframe._child", "subprocess.Popen"),
    "stateframe/engine/kernel_bounded_http.py": (
        "stateframe/engine/kernel_bounded_http.py",
        "--http-child", "subprocess.Popen"),
    "stateframe/engine/kernel_exec_supervisor.py": (
        "stateframe/engine/kernel_exec_session.py",
        "kernel_exec_supervisor.py", "subprocess.Popen"),
    "stateframe/engine/kernel_hook_driver.py": (
        "stateframe/engine/kernel_hook_exec.py",
        "kernel_hook_driver.py", "session.run"),
    "stateframe/engine/sf_launch.py": (
        "stateframe/engine/kernel_exec_supervisor.py",
        "/sf/boot/sf_launch.py", "subprocess.Popen"),
    "stateframe/engine/sf_mutate_boot.py": (
        "stateframe/engine/kernel_mutate_exec.py",
        "/sf/boot/sf_mutate_boot.py", "self._session._spawn"),
    "stateframe/engine/sf_mutate_fetch.py": (
        "stateframe/engine/sf_mutate_boot.py",
        "sf_mutate_fetch.py", "runpy.run_path"),
    "stateframe/parallel_journal.py": (
        "stateframe/parallel_journal.py",
        "--", "subprocess.Popen"),
    "stateframe/outer_checks.py": (
        "stateframe/outer_checks.py",
        "--helper", "subprocess.Popen"),
}


def _is_main_guard(node: ast.AST) -> bool:
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    test = node.test
    return (
        len(test.ops) == len(test.comparators) == 1
        and isinstance(test.ops[0], ast.Eq)
        and (
            isinstance(test.left, ast.Name)
            and test.left.id == "__name__"
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value == "__main__"
        )
    )


def unlisted_mains(sources: dict[str, bytes]) -> list[str]:
    violations = []
    for name, source in sorted(sources.items()):
        tree = ast.parse(source, filename=name)
        if any(_is_main_guard(node) for node in ast.walk(tree)) and name not in ALLOWLIST:
            violations.append(name)
    return violations


def _artifact_sources(wheel: Path, sdist: Path) -> tuple[dict[str, bytes], dict[str, bytes]]:
    with zipfile.ZipFile(wheel) as archive:
        wheel_sources = {
            name: archive.read(name)
            for name in archive.namelist()
            if name.endswith(".py")
        }
    with tarfile.open(sdist, "r:gz") as archive:
        root = archive.getnames()[0].split("/", 1)[0] + "/"
        sdist_sources = {
            name.removeprefix(root).removeprefix("src/"): archive.extractfile(name).read()
            for name in archive.getnames()
            if name.endswith(".py")
        }
    return wheel_sources, sdist_sources


def missing_launch_sites(
    sources: dict[str, bytes], sites: dict[str, tuple[str, str, str]],
) -> list[str]:
    """Require the reviewed entry point in the launch's script position.

    This is a deliberately small, fail-closed source check, not a Python evaluator.
    Follow local bindings and the path/argv builders used by the reviewed sites;
    do not count arbitrary function arguments, unrelated scopes or launch options.
    """
    missing = []
    for name, (caller, target, launch) in sites.items():
        tree = ast.parse(sources.get(caller, b""), filename=caller)
        targets = {node.value for node in ast.walk(tree)
                   if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        live = _LaunchBindings(launch, name).check(tree.body, {"__file__": {caller}})
        if (not live and name == "stateframe/_child.py" and caller == "stateframe/runner.py"
                and launch == "subprocess.Popen"):
            live = _runner_child_launch_is_live(tree, target)
        if target not in targets or not live:
            missing.append(name)
    return missing


# Unknown scalars/argv entries remain opaque; unsupported expressions cannot
# manufacture launch evidence. Sets retain alternatives at control-flow joins.
_Value = str | tuple[str | None, ...] | None
_Bindings = dict[str, set[_Value]]
_PYTHON = "<python interpreter>"


class _LaunchBindings:
    def __init__(self, launch: str, entry: str) -> None:
        self.launch = launch
        self.entry = entry

    def values(self, node: ast.AST, bindings: _Bindings) -> set[_Value]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return {node.value}
        if ast.unparse(node) in {"sys.executable", "options.python"}:
            return {_PYTHON}
        if isinstance(node, ast.Attribute) and node.attr == "parent":
            return {str(PurePosixPath(value).parent) if isinstance(value, str) else None
                    for value in self.values(node.value, bindings)}
        if isinstance(node, (ast.Name, ast.Attribute)):
            return bindings.get(ast.unparse(node), {None})
        if isinstance(node, (ast.List, ast.Tuple)):
            sequences: set[_Value] = {()}
            for item in node.elts:
                expanded: set[_Value] = set()
                starred = isinstance(item, ast.Starred)
                for sequence, value in product(sequences, self.values(
                    item.value if starred else item, bindings,
                )):
                    assert isinstance(sequence, tuple)
                    suffix = (value if isinstance(value, tuple) else (None,)) if starred else (
                        value if isinstance(value, str) else None,
                    )
                    expanded.add(sequence + suffix)
                if len(expanded) > 64:
                    return {None}
                sequences = expanded
            return sequences
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Div)):
            result: set[_Value] = set()
            for left, right in product(self.values(node.left, bindings), self.values(node.right, bindings)):
                if isinstance(node.op, ast.Add) and isinstance(left, tuple) and isinstance(right, tuple):
                    result.add(left + right)
                elif isinstance(left, str) and isinstance(right, str):
                    result.add(str(PurePosixPath(left) / right) if isinstance(node.op, ast.Div)
                               else left + right)
                else:
                    result.add(None)
            return result
        if isinstance(node, ast.IfExp):
            return self.values(node.body, bindings) | self.values(node.orelse, bindings)
        if isinstance(node, ast.Call):
            if ast.unparse(node.func) in {"str", "Path", "os.path.realpath"} and len(node.args) == 1:
                return self.values(node.args[0], bindings)
            if isinstance(node.func, ast.Attribute):
                if node.func.attr == "with_name" and len(node.args) == 1:
                    return {str(PurePosixPath(base).with_name(name))
                            if isinstance(base, str) and isinstance(name, str) else None
                            for base, name in product(self.values(node.func.value, bindings),
                                                      self.values(node.args[0], bindings))}
                if node.func.attr == "resolve" and not node.args:
                    return self.values(node.func.value, bindings)
        return {None}

    def launches(self, value: _Value) -> bool:
        def is_entry(path: str | None) -> bool:
            return isinstance(path, str) and PurePosixPath(path).name == PurePosixPath(self.entry).name

        if self.launch == "runpy.run_path":
            return isinstance(value, str) and is_entry(value)
        if not isinstance(value, tuple):
            return False
        for index, token in enumerate(value):
            if token not in {_PYTHON, "python", "python3"}:
                continue
            # A wrapped Python command must follow the wrapper's '--' delimiter.
            if index and value[index - 1] != "--":
                continue
            tail = list(value[index + 1:])
            while tail and tail[0] in {"-I", "-B", "-S", "-u"}:
                tail.pop(0)
            if tail and is_entry(tail[0]):
                return True
            if len(tail) >= 2 and tail[0] == "-m" and isinstance(tail[1], str):
                if tail[1] == self.entry.removesuffix(".py").replace("/", "."):
                    return True
        return False

    @staticmethod
    def replace_aliases(bindings: _Bindings, old: set[_Value], new: set[_Value]) -> None:
        for key, values in list(bindings.items()):
            if values & old:
                bindings[key] = (values - old) | new

    def check(self, statements: list[ast.stmt], bindings: _Bindings) -> bool:
        found = False
        for statement in statements:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                local = bindings.copy()
                # A local binding shadows an outer binding throughout the function,
                # including before its assignment. Nested bodies have their own scope.
                pending: list[ast.AST] = [*statement.body, statement.args]
                while pending:
                    node = pending.pop()
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        local.pop(node.name, None)
                        continue
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                        local.pop(node.id, None)
                    if isinstance(node, ast.arg):
                        local.pop(node.arg, None)
                        if node.arg == "python":
                            # outer_checks receives the selected test interpreter.
                            local[node.arg] = {_PYTHON}
                    pending.extend(ast.iter_child_nodes(node))
                found |= self.check(statement.body, local)
                continue
            if isinstance(statement, ast.ClassDef):
                local = bindings.copy()
                # Only constructor-assigned instance paths are shared between methods.
                for method in statement.body:
                    if isinstance(method, ast.FunctionDef) and method.name == "__init__":
                        instance = bindings.copy()
                        self.check(method.body, instance)
                        local.update({key: value for key, value in instance.items()
                                      if key.startswith("self.")})
                found |= self.check(statement.body, local)
                continue
            # Inspect this statement's expressions, excluding nested statement bodies.
            pending = list(ast.iter_child_nodes(statement))
            while pending:
                node = pending.pop()
                if isinstance(node, (ast.stmt, ast.Lambda)):
                    continue
                if (isinstance(node, ast.Call) and ast.unparse(node.func) == self.launch):
                    argument = node.args[0] if node.args else next(
                        (kw.value for kw in node.keywords if kw.arg in {"args", "path_name"}),
                        None,
                    )
                    if argument is not None and any(
                        self.launches(value) for value in self.values(argument, bindings)
                    ):
                        found = True
                pending.extend(ast.iter_child_nodes(node))
            if isinstance(statement, (ast.Assign, ast.AnnAssign)):
                value = self.values(statement.value, bindings) if statement.value else {None}
                targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
                for target in targets:
                    if isinstance(target, (ast.Tuple, ast.List)):
                        for item in target.elts:
                            bindings[ast.unparse(item)] = {None}
                        # Reviewed sandbox builder returns (wrapped argv, environment).
                        # It preserves argv in both bwrap and sandbox-exec modes.
                        if (isinstance(statement.value, ast.Call)
                                and ast.unparse(statement.value.func) == "capability_command"
                                and statement.value.args and len(target.elts) == 2):
                            bindings[ast.unparse(target.elts[0])] = self.values(
                                statement.value.args[0], bindings)
                    else:
                        if isinstance(target, ast.Subscript):
                            key = ast.unparse(target.value)
                            old = bindings.get(key, {None})
                            updated: set[_Value] = set()
                            try:
                                index = ast.literal_eval(target.slice)
                            except (ValueError, TypeError):
                                index = None
                            for sequence, item in product(old, value):
                                if (isinstance(sequence, tuple) and type(index) is int
                                        and -len(sequence) <= index < len(sequence)):
                                    items = list(sequence)
                                    items[index] = item if isinstance(item, str) else None
                                    updated.add(tuple(items))
                                else:
                                    updated.add(None)
                            self.replace_aliases(bindings, old, updated)
                        else:
                            bindings[ast.unparse(target)] = value
            elif isinstance(statement, ast.AugAssign):
                key = ast.unparse(statement.target)
                bindings[key] = self.values(ast.BinOp(
                    left=statement.target, op=statement.op, right=statement.value,
                ), bindings)
            else:
                if (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                        and isinstance(statement.value.func, ast.Attribute)):
                    # Unknown in-place argv edits cannot preserve a launch witness.
                    receiver = ast.unparse(statement.value.func.value)
                    old = {value for value in bindings.get(receiver, set())
                           if isinstance(value, tuple)}
                    self.replace_aliases(bindings, old, {None})
                # Explore branches separately, then retain possible reaching values.
                branches = []
                if isinstance(statement, (ast.With, ast.AsyncWith)):
                    found |= self.check(statement.body, bindings)
                    continue
                for field in ("body", "orelse", "finalbody"):
                    body = getattr(statement, field, None)
                    if isinstance(body, list) and body:
                        branch = bindings.copy()
                        found |= self.check(body, branch)
                        branches.append(branch)
                for handler in getattr(statement, "handlers", []):
                    branch = bindings.copy()
                    found |= self.check(handler.body, branch)
                    branches.append(branch)
                if branches:
                    if isinstance(statement, ast.If) and not statement.orelse:
                        branches.append(bindings.copy())
                    for key in set().union(*(branch.keys() for branch in branches)):
                        bindings[key] = set().union(*(branch.get(key, set()) for branch in branches))
        return found


def _runner_child_launch_is_live(tree: ast.Module, target: str) -> bool:
    """Follow runner's delegated Linux bootstrap to the reviewed child file."""
    functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    launcher = functions.get("_engine_child_launch")
    driver = functions.get("drive")
    if launcher is None or driver is None:
        return False

    bindings = {"__file__": {"stateframe/runner.py"}}
    _LaunchBindings("subprocess.Popen", "stateframe/_child.py").check(tree.body, bindings)
    if "stateframe/_child.py" not in bindings.get("CHILD", set()):
        return False

    bootstrap_witness = False
    linux_return_witness = False
    direct_command_witness = False
    direct_return_witness = False
    for node in ast.walk(launcher):
        if isinstance(node, ast.Assign):
            assigned = {name.id for target_node in node.targets for name in ast.walk(target_node)
                        if isinstance(name, ast.Name)}
            if "bootstrap" in assigned and isinstance(node.value, ast.JoinedStr):
                literal = "".join(part.value for part in node.value.values
                                  if isinstance(part, ast.Constant) and isinstance(part.value, str))
                expressions = {ast.unparse(part.value) for part in node.value.values
                               if isinstance(part, ast.FormattedValue)}
                bootstrap_witness = (
                    "runpy.run_path(" in literal and "run_name='__main__'" in literal
                    and "str(CHILD)" in expressions
                )
            if "command" in assigned and isinstance(node.value, ast.List):
                command = [ast.unparse(item) for item in node.value.elts]
                direct_command_witness |= command[:3] == ["str(options.python)", "'-B'", "str(CHILD)"]
        elif isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple) and node.value.elts:
            command = node.value.elts[0]
            if isinstance(command, ast.List):
                items = command.elts
                linux_return_witness |= (
                    len(items) >= 5 and isinstance(items[1], ast.Constant) and items[1].value == "-B"
                    and isinstance(items[2], ast.Constant) and items[2].value == "-c"
                    and isinstance(items[3], ast.Name) and items[3].id == "bootstrap"
                    and isinstance(items[4], ast.Constant) and items[4].value == target
                )
            elif isinstance(command, ast.Name) and command.id == "command":
                direct_return_witness = True

    def binds_command(node: ast.AST) -> bool:
        return any(isinstance(name, ast.Name) and name.id == "command" for name in ast.walk(node))

    def executable_nodes(statement: ast.stmt):
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        pending = [statement]
        while pending:
            node = pending.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            yield node
            pending.extend(reversed(list(ast.iter_child_nodes(node))))

    helper_binding_index = next((index for index, node in enumerate(driver.body)
                                 if isinstance(node, ast.Assign)
                                 and node.targets and binds_command(node.targets[0])
                                 and isinstance(node.value, ast.Call)
                                 and ast.unparse(node.value.func) == "_engine_child_launch"), None)
    launch_site = next(
        ((index, node) for index, statement in enumerate(driver.body)
         for node in executable_nodes(statement)
         if isinstance(node, ast.Call) and ast.unparse(node.func) == "subprocess.Popen"
         and node.args and isinstance(node.args[0], ast.Name) and node.args[0].id == "command"),
        None,
    )
    if helper_binding_index is None or launch_site is None:
        return False
    popen_index, popen = launch_site
    if helper_binding_index >= popen_index:
        return False

    def rebinds_command(node: ast.AST) -> bool:
        if isinstance(node, (ast.Assign, ast.Delete)):
            return any(binds_command(target) for target in node.targets)
        if isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            return binds_command(node.target)
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and binds_command(node.func.value))

    # Inspect the launch's enclosing block up to the call itself, including
    # nested statements that can overwrite argv before it is evaluated.
    launch_start = (popen.lineno, popen.col_offset)
    command_survives = not any(
        rebinds_command(node) and (node.end_lineno, node.end_col_offset) <= launch_start
        for statement in driver.body[helper_binding_index + 1:popen_index + 1]
        for node in executable_nodes(statement)
    )
    return (bootstrap_witness and linux_return_witness and direct_command_witness
            and direct_return_witness and command_survives)


@pytest.mark.parametrize("position", ["driver-body", "before-popen", "after-popen"])
def test_runner_launch_tracks_command_overwrites_at_popen(position: str) -> None:
    repo = Path(__file__).resolve().parents[1]
    caller, target, launch = PROCESS_LAUNCH_SITES["stateframe/_child.py"]
    tree = ast.parse((repo / "src" / caller).read_bytes(), filename=caller)
    driver = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == "drive")
    if position != "driver-body":
        block = next(
            node.body for node in driver.body if isinstance(node, ast.With)
            and any(isinstance(child, ast.Call) and ast.unparse(child.func) == launch
                    for child in ast.walk(node))
        )
        insertion = next(
            index for index, node in enumerate(block)
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == launch
        )
        if position == "after-popen":
            insertion += 1
    else:
        block = driver.body
        insertion = 1 + next(
            index for index, node in enumerate(block)
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "_engine_child_launch"
        )
    block.insert(insertion, ast.Assign(
        targets=[ast.Name(id="command", ctx=ast.Store())],
        value=ast.List(elts=[ast.Constant(value=value)
                             for value in ("python", "-c", "pass")],
                       ctx=ast.Load()),
    ))

    expected = [] if position == "after-popen" else ["stateframe/_child.py"]
    assert missing_launch_sites(
        {caller: ast.unparse(ast.fix_missing_locations(tree)).encode()},
        {"stateframe/_child.py": (caller, target, launch)},
    ) == expected


def test_launch_sites_require_live_code_not_comments_or_imports() -> None:
    sites = {"child.py": ("caller.py", "child.py", "subprocess.Popen")}
    for source in (
        b"",  # absent caller
        b"import child\n",
        b"# subprocess.Popen(['python', 'child.py'])\n",
        b"path = 'child.py'\n",  # staging/digest reference without a launch
        b"subprocess.Popen(['python', 'other.py'])\n",
    ):
        assert missing_launch_sites({"caller.py": source}, sites) == ["child.py"]
    assert missing_launch_sites({}, sites) == ["child.py"]
    assert missing_launch_sites(
        {"caller.py": b"subprocess.Popen(['python', 'child.py'])\n"}, sites,
    ) == []


def test_launch_sites_reject_unrelated_target_and_launch() -> None:
    sites = {"child.py": ("caller.py", "child.py", "subprocess.Popen")}
    source = b"path = 'child.py'; subprocess.Popen(['python', 'other.py'])"
    assert missing_launch_sites({"caller.py": source}, sites) == ["child.py"]


@pytest.mark.parametrize("source", [
    "path = 'child.py'; argv = ['python', path]; subprocess.Popen(argv)",
    "path = 'child.py'; subprocess.Popen(args=['python', path])",
    "path = Path(__file__).with_name('child.py').resolve(); runpy.run_path(str(path))",
    "argv = ['python', 'child.py']; argv = [*wrapper, '--', *argv]; subprocess.Popen(argv)",
    "class Runner:\n"
    " def __init__(self):\n  self.path = 'child.py'\n"
    " def run(self):\n  subprocess.Popen(['python', self.path])\n",
])
def test_launch_sites_follow_bound_arguments(source: str) -> None:
    launch = "runpy.run_path" if "runpy.run_path" in source else "subprocess.Popen"
    sites = {"child.py": ("caller.py", "child.py", launch)}
    assert missing_launch_sites({"caller.py": source.encode()}, sites) == []


@pytest.mark.parametrize("source", [
    "path = 'child.py'; path = 'other.py'; subprocess.Popen(['python', path])",
    "subprocess.Popen(['python', path]); path = 'child.py'",
    "subprocess.Popen(['python', 'other.py'], cwd='child.py')",
    "subprocess.Popen(['python', 'other.py', 'child.py'])",
    "subprocess.Popen(['python', '-c', 'pass', 'child.py'])",
    "subprocess.Popen(['node', 'child.py'])",
    "subprocess.Popen(['python', 'other.py'] + ['python', 'child.py'])",
    "path = 'child.py'; subprocess.Popen(replace(path))",
    "argv = ['python', 'child.py']; argv[1] = 'other.py'; subprocess.Popen(argv)",
    "argv = ['python', 'child.py']; alias = argv; alias.clear(); subprocess.Popen(argv)",
    "def unrelated():\n path = 'child.py'\n"
    "def launch():\n subprocess.Popen(['python', path])\n",
    "path = 'child.py'\ndef launch(path):\n subprocess.Popen(['python', path])\n",
    "path = 'child.py'\ndef launch():\n"
    " subprocess.Popen(['python', path])\n path = 'other.py'\n",
    "path = 'child.py'\nif flag:\n path = 'other.py'\nelse:\n path = 'another.py'\n"
    "subprocess.Popen(['python', path])\n",
    "class Runner:\n"
    " def __init__(self):\n  path = 'child.py'\n"
    " def run(self):\n  subprocess.Popen(['python', path])\n",
])
def test_launch_sites_reject_disconnected_bindings(source: str) -> None:
    sites = {"child.py": ("caller.py", "child.py", "subprocess.Popen")}
    assert missing_launch_sites({"caller.py": source.encode()}, sites) == ["child.py"]


@pytest.mark.parametrize("name", PROCESS_LAUNCH_SITES)
@pytest.mark.parametrize("target_as_data", [False, True])
def test_every_process_launch_requires_its_target_argument(name: str, target_as_data: bool) -> None:
    caller, target, launch = PROCESS_LAUNCH_SITES[name]
    repo = Path(__file__).resolve().parents[1]
    tree = ast.parse((repo / "src" / caller).read_bytes(), filename=caller)
    calls = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call) and ast.unparse(node.func) == launch]
    assert calls, f"missing reviewed launch call: {caller} {launch}"
    assert missing_launch_sites(
        {caller: ast.unparse(tree).encode()}, {name: PROCESS_LAUNCH_SITES[name]},
    ) == []
    for call in calls:
        assert call.args, f"review command argument binding for {caller} {launch}"
        argv = ["python", "other.py"]
        if target_as_data:
            argv.extend([target, PurePosixPath(name).name])
        call.args[0] = ast.List(elts=[ast.Constant(item) for item in argv], ctx=ast.Load())
    # Leave target evidence present, just as in the reviewer's counterexample.
    tree.body.append(ast.Expr(value=ast.Constant(target)))
    assert missing_launch_sites(
        {caller: ast.unparse(ast.fix_missing_locations(tree)).encode()},
        {name: PROCESS_LAUNCH_SITES[name]},
    ) == [name]


def _workspace_copy_launch_reaches_factory(entry: Path, root: Path,
                                           monkeypatch: pytest.MonkeyPatch) -> bool:
    """Observe the final production argv after container routing and copy construction."""
    from stateframe.engine import kernel_execution_boundary as boundary
    from stateframe.engine import kernel_execution_policy as policy

    detected = boundary.Detection("container", ("mount:docker",), {"pid": "4026533000"}, 1)
    monkeypatch.setattr(boundary, "_active_boundary", boundary.Boundary(boundary.BACKEND_CONTAINER, detected))
    root.mkdir()
    command = [sys.executable, "-c", "pass"]
    launched = []

    class ObservedLaunch(Exception):
        pass

    def observe(argv, **kwargs):
        launched.extend(argv)
        raise ObservedLaunch

    # This is the same call site as subprocess.Popen. Stopping there keeps the
    # probe independent of child scheduling while exercising the real builders.
    with pytest.raises(ObservedLaunch):
        policy.sandboxed_popen(command, root, readonly_workspace=True, popen_factory=observe)
    return (len(launched) >= 6 + len(command)
            and launched[:4] == [str(Path(sys.executable).resolve()), "-I", str(entry), "run"]
            and launched[5] == "--" and launched[-len(command):] == command)


# This entry's argv crosses module boundaries before it reaches the process
# factory. Its registration requires a live probe of that argument position.
RUNTIME_LAUNCH_SITES = {
    "stateframe/engine/kernel_workspace_copy.py": _workspace_copy_launch_reaches_factory,
}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="container execution requires Linux")
@pytest.mark.parametrize("name,probe", RUNTIME_LAUNCH_SITES.items())
def test_runtime_launch_site_reaches_process_factory(name, probe, tmp_path, monkeypatch):
    entry = (Path(__file__).resolve().parents[1] / "src" / name).resolve()
    assert probe(entry, tmp_path / "workspace", monkeypatch)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="container execution requires Linux")
@pytest.mark.parametrize("wrong_command", ["unused-builder", "target-as-data"])
def test_workspace_copy_launch_rejects_dead_or_unrelated_command(wrong_command, tmp_path, monkeypatch):
    from stateframe.engine import kernel_test_isolation, kernel_workspace_copy

    entry = Path(kernel_workspace_copy.__file__).resolve()
    if wrong_command == "unused-builder":
        # The real launcher builder still exists but the container caller bypasses it.
        def bypass(command, clean, *args):
            return command, clean

        monkeypatch.setattr(kernel_test_isolation, "_container_command", bypass)
    else:
        # Merely mentioning the audited file as data must not prove execution.
        def wrong_builder(copy_dir, command):
            return [sys.executable, "-c", "pass", str(entry), "run", str(copy_dir), "--", *command]

        monkeypatch.setattr(kernel_workspace_copy, "launcher_command", wrong_builder)
    assert not _workspace_copy_launch_reaches_factory(entry, tmp_path / "workspace", monkeypatch)


def test_allowlisted_mains_retain_entry_points_and_process_launch_sites() -> None:
    repo = Path(__file__).resolve().parents[1]
    sources = {
        path.relative_to(repo / "src").as_posix(): path.read_bytes()
        for path in (repo / "src" / "stateframe").rglob("*.py")
    }
    sources.update({name: (repo / name).read_bytes()
                    for name in ALLOWLIST if name.startswith(("scripts/", "tools/macos-mutations/"))})
    unlisted = unlisted_mains(sources)
    assert not unlisted, f"unreviewed main blocks: {unlisted}"
    stale = [name for name in ALLOWLIST if name not in sources or not any(
        _is_main_guard(node) for node in ast.walk(ast.parse(sources[name], filename=name)))]
    assert not stale, f"allowlisted entry points missing their main block: {stale}"

    process_entries = {name for name, purpose in ALLOWLIST.items() if purpose.endswith("process")}
    assert process_entries == set(PROCESS_LAUNCH_SITES) | set(RUNTIME_LAUNCH_SITES), (
        "child processes need reviewed launch sites"
    )
    missing = missing_launch_sites(sources, PROCESS_LAUNCH_SITES)
    assert not missing, f"allowlisted child processes missing launch sites: {missing}"


def test_shipped_main_allowlist(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "_build"))
    import sf_backend

    wheel = tmp_path / sf_backend.build_wheel(str(tmp_path))
    sdist = tmp_path / sf_backend.build_sdist(str(tmp_path))
    wheel_sources, sdist_sources = _artifact_sources(wheel, sdist)
    assert wheel_sources and sdist_sources
    wheel_violations = unlisted_mains(wheel_sources)
    sdist_violations = unlisted_mains(sdist_sources)
    assert not wheel_violations, f"wheel has unreviewed main blocks: {wheel_violations}"
    assert not sdist_violations, f"sdist has unreviewed main blocks: {sdist_violations}"
