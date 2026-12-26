"""Install the shipped core dependencies from the verified local wheelhouse."""

import subprocess
import sys
from pathlib import Path


def core_install_args(source: Path) -> list[str]:
    wheelhouse = source / "wheelhouse"
    result = subprocess.run(
        [sys.executable, str(source / "scripts/build_wheelhouse.py"),
         "--output", str(wheelhouse), "--print-requirements", "--no-default-extras"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0 and result.stdout.strip(), result.stdout + result.stderr
    return ["--no-index", "--find-links", str(wheelhouse),
            *result.stdout.splitlines()]
