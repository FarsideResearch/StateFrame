"""Restore recorded HERO workspaces with their original Python filenames."""
from pathlib import Path
import shutil


def copy_workspace(source: Path, target: Path) -> None:
    shutil.copytree(source, target)
    # The .txt suffix keeps checked-in payloads out of changed-test selection.
    for path in target.rglob("*.py.txt"):
        path.rename(path.with_suffix(""))
