"""Static guard: every product git spawn must pass env built by scrubbed_git_env.

An inherited GIT_DIR (for example under `git bisect run`) redirects a git child away from its
`-C <dir>` into the enclosing repository. A git subprocess call is any subprocess.{run,Popen,
check_output,call,check_call} whose argv is a list/tuple literal starting with "git" (or a name
bound to shutil.which("git")), whose argv name is bound to such a literal in the same function,
that sits in a function named like a git runner, or that sits in a module-local runner helper
which some caller hands a git argv literal. Each must pass env=<expr> where the expression calls
scrubbed_git_env, names a local bound from it, or calls a module function that returns it.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

from stateframe.engine.kernel_git_view import hardened_git_env

SRC = Path(__file__).resolve().parents[1] / "src" / "stateframe"
SPAWNERS = frozenset({"run", "Popen", "check_output", "call", "check_call"})
# The first drops inherited git variables, the second builds a closed environment from nothing.
HELPERS = frozenset({"scrubbed_git_env", "hardened_git_env"})
# No exemptions today. Sandboxed runners (run_sandboxed, run_probe) build their own allowlisted
# environ and are not subprocess.* calls, so they never reach this scan.
ALLOWLIST: frozenset[tuple[str, str]] = frozenset()


def _is_git_head(node: ast.AST) -> bool:
    return ((isinstance(node, ast.Constant) and node.value == "git")
            or (isinstance(node, ast.Name) and node.id == "git"))


def _is_git_argv(node: ast.AST | None) -> bool:
    if isinstance(node, (ast.List, ast.Tuple)) and node.elts:
        return _is_git_head(node.elts[0])
    if isinstance(node, ast.BinOp):
        return _is_git_argv(node.left)
    return False


def _calls_helper(node: ast.AST) -> bool:
    return any(isinstance(sub, ast.Call) and _name(sub.func) in HELPERS for sub in ast.walk(node))


def _name(func: ast.AST) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _functions(tree: ast.AST) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]


def _bindings(fn: ast.AST) -> dict[str, list[ast.AST]]:
    bound: dict[str, list[ast.AST]] = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    bound.setdefault(target.id, []).append(node.value)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name) and node.value:
            bound.setdefault(node.target.id, []).append(node.value)
    return bound


def _spawns(fn: ast.AST, aliases: set[str]):
    for node in ast.walk(fn):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in SPAWNERS and isinstance(node.func.value, ast.Name)
                and node.func.value.id in aliases):
            yield node


def violations() -> list[str]:
    found: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "subprocess" not in text:
            continue
        tree = ast.parse(text)
        aliases = {"subprocess"} | {alias.asname for node in ast.walk(tree) if isinstance(node, ast.Import)
                                    for alias in node.names if alias.name == "subprocess" and alias.asname}
        functions = _functions(tree)
        scrubbing_factories = {fn.name for fn in functions if _calls_helper(fn)}
        runners = {_name(node.func) for node in ast.walk(tree)
                   if isinstance(node, ast.Call) and node.args and _is_git_argv(node.args[0])
                   and _name(node.func) not in SPAWNERS}
        for fn in functions:
            spawns = [call for call in _spawns(fn, aliases) if call.args or call.keywords]
            if not spawns:
                continue
            bound = _bindings(fn)
            git_runner = "git" in fn.name.lower() or fn.name in runners
            for call in spawns:
                argv = call.args[0] if call.args else None
                is_git = git_runner or _is_git_argv(argv) or (
                    isinstance(argv, ast.Name) and any(_is_git_argv(value) for value in bound.get(argv.id, ())))
                if not is_git:
                    continue
                env = next((kw.value for kw in call.keywords if kw.arg == "env"), None)
                ok = env is not None and (
                    _calls_helper(env)
                    or (isinstance(env, ast.Name) and any(_calls_helper(value) for value in bound.get(env.id, ())))
                    or (isinstance(env, ast.Call) and _name(env.func) in scrubbing_factories))
                rel = str(path.relative_to(SRC))
                entry = f"{rel}:{call.lineno} {fn.name}"
                if not ok and (rel, fn.name) not in ALLOWLIST and entry not in found:
                    found.append(entry)
    return found


def test_every_git_spawn_scrubs_inherited_git_vars():
    assert violations() == []


def test_the_closed_git_environment_inherits_nothing(monkeypatch):
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_CONFIG_COUNT", "GIT_SSH_COMMAND", "UNRELATED"):
        monkeypatch.setenv(name, "/planted")
    environment = hardened_git_env("/nonexistent-home")
    assert "/planted" not in environment.values()
    assert not environment.keys() & {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_CONFIG_COUNT", "UNRELATED"}


def test_guard_detects_an_unscrubbed_git_call(tmp_path, monkeypatch):
    sample = tmp_path / "stateframe"
    sample.mkdir()
    (sample / "bad.py").write_text(
        "import subprocess\n"
        "def head(root):\n"
        "    cmd = ['git', '-C', root, 'rev-parse', 'HEAD']\n"
        "    return subprocess.run(cmd, capture_output=True)\n"
        "def runner(argv):\n"
        "    return subprocess.run(argv)\n"
        "def caller(root):\n"
        "    return runner(['git', 'status'])\n"
        "def fine(root):\n"
        "    return subprocess.run(['git', 'status'], env=scrubbed_git_env())\n")
    monkeypatch.setattr(sys.modules[__name__], "SRC", sample)
    assert violations() == ["bad.py:4 head", "bad.py:6 runner"]
