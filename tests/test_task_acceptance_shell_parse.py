"""The no-check acceptance `parses` item checks .sh files in pure Python: no process is started."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from stateframe.engine import kernel_task_acceptance as acceptance

GOOD = [
    "echo hi\n",
    "if [ -f x ]; then\n  echo a\nelif true; then echo b\nelse\n  echo c\nfi\n",
    "for i in 1 2; do echo $i; done\n",
    "while true\ndo\n break\ndone\n",
    "until false; do :; done\n",
    'f() {\n  echo "$(date)"\n}\n',
    "case $x in\n a|b) echo a ;;\n *) echo z ;;\nesac\n",
    "if x; then\n  case y in\n   (a) echo;;\n  esac\nfi\n",
    "cat <<EOF\nif (\nEOF\necho ok\n",
    "cat <<'X'\nx\n",  # bash -n only warns about an open here-document
    "echo \"a b\" # comment with ' quote\n",
    "(( x = 1 + 2 ))\n",
    "x=$(echo $(echo hi))\n",
    "echo } {\n",
    '[[ -n "$a" ]] && echo yes || echo no\n',
    "{ echo a; echo b; } > f\n",
    "echo \\'\n",
]
BAD = [
    "if then\n",
    "echo 'unterminated\n",
    "if true; then echo\n",
    "done\n",
    "for i in 1; do echo\n",
    "case x in a) echo;;\n",
]


@pytest.mark.parametrize("text", GOOD)
def test_valid_shell_parses(tmp_path, text):
    (tmp_path / "a.sh").write_text(text)
    assert acceptance.parses(tmp_path, "a.sh")[0] is True


@pytest.mark.parametrize("text", BAD)
def test_broken_shell_is_rejected(tmp_path, text):
    (tmp_path / "a.sh").write_text(text)
    ok, why = acceptance.parses(tmp_path, "a.sh")
    assert ok is False and why


def test_acceptance_module_starts_no_process():
    tree = ast.parse(Path(acceptance.__file__).read_text())
    names = {alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
             for alias in node.names}
    modules = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert "subprocess" not in names | modules
