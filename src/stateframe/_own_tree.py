"""Make an isolated Python subprocess import the running process's own stateframe tree.

Probes run with ``-P`` (or an allowlisted environment without PYTHONPATH) so a workspace module can
never shadow ours. That also hides stateframe whenever it is importable only through PYTHONPATH (a
source checkout or a test gate). The parent therefore passes its own import root explicitly and the
child puts it at ``sys.path[0]``, so the child loads exactly the tree the engine runs from: never the
workspace, never a different installed copy.
"""
from __future__ import annotations

import os
from pathlib import Path

OWN_TREE_FLAG = "--stateframe-own-tree"

# Prepended to ``-c`` code. Consumes ``OWN_TREE_FLAG <root>`` from argv so the probe body never sees it.
PRELUDE = (
    "import sys as _sf_sys\n"
    f"if _sf_sys.argv[1:2] == [{OWN_TREE_FLAG!r}] and len(_sf_sys.argv) > 2:\n"
    "    _sf_sys.path.insert(0, _sf_sys.argv[2])\n"
    "    STATEFRAME_OWN_ROOT = _sf_sys.argv[2]\n"
    "    del _sf_sys.argv[1:3]\n"
    "else:\n"
    "    STATEFRAME_OWN_ROOT = None\n"
    "del _sf_sys\n"
)


def own_import_root() -> str:
    """The sys.path entry holding this ``stateframe`` package.

    For a source checkout or install this is the directory containing ``stateframe/``. For a
    zipapp, ``__file__`` looks like ``/x/app.pyz/stateframe/_own_tree.py`` and the root is the
    archive path, which zipimport accepts on ``sys.path`` as is.
    """
    package = Path(os.path.abspath(__file__)).parent
    if package.is_dir():
        package = package.resolve()
    return os.fspath(package.parent)


def own_tree_command(python: str, flags: tuple[str, ...], code: str) -> list[str]:
    """``[python, *flags, -c, PRELUDE + code, OWN_TREE_FLAG, root]``."""
    return [python, *flags, "-c", PRELUDE + code, OWN_TREE_FLAG, own_import_root()]
