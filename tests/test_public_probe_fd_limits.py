"""A public probe must reach its behavioral assertion under the real launcher limits."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the public probe runner uses Linux seccomp")


@pytest.mark.parametrize("value,expected", [(4, "PROBE_GREEN"), (2, "PROBE_RED")])
def test_product_probe_runs_one_real_test_under_the_launcher_cap(tmp_path: Path, value, expected):
    from _sandbox_capability import require_host_user_namespace
    from kernel_execution_policy import DEFAULT_NOFILE
    from kernel_public_probe_execution import execute_probe

    require_host_user_namespace(tmp_path)
    root, output = tmp_path / "repo", tmp_path / "output"
    root.mkdir()
    output.mkdir()
    source = f"def answer():\n    return {value}\n"
    (root / "model.py").write_text(source)
    digest = hashlib.sha256(source.encode()).hexdigest()

    check = (
        "def test_public_answer():\n"
        "    import resource\n"
        "    from model import answer\n"
        "    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)\n"
        f"    assert 0 < soft <= hard <= {DEFAULT_NOFILE}\n"
        "    assert answer() == 4, 'public answer differs'\n"
    )
    receipt = execute_probe(root, {"model.py":"sha256:" + digest}, check, output)
    assert receipt["result"] == expected
    assert receipt["authority"] == "UNVERIFIED_MODEL_PROPOSAL"
    assert receipt["candidate_file_hashes"] == {"model.py":digest}
    assert not receipt["timeout"]
    if expected == "PROBE_GREEN":
        assert receipt["exit_code"] == 0 and "1 passed" in receipt["output"]
    else:
        assert receipt["exit_code"] == 1 and "1 failed" in receipt["output"]
        assert "AssertionError: public answer differs" in receipt["output"]
    assert (root / "model.py").read_text() == source


@pytest.mark.parametrize("soft,hard,expected", [(64, 96, 64), (512, 1024, 256)])
def test_inner_probe_preserves_stricter_limit_and_caps_roomier_hosts(tmp_path: Path, soft, hard, expected):
    import resource

    from kernel_public_probe_sandbox import RUNNER_SOURCE

    parent_hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    if parent_hard != resource.RLIM_INFINITY and parent_hard < hard:
        pytest.skip(f"host hard descriptor ceiling is below test input {hard}")
    test = tmp_path / "test_observed_limit.py"
    test.write_text("import resource\n\ndef test_observed_limit():\n"
                    f"    assert resource.getrlimit(resource.RLIMIT_NOFILE) == ({expected}, {expected})\n")
    script = (f"import resource\nresource.setrlimit(resource.RLIMIT_NOFILE, ({soft}, {hard}))\n"
              + RUNNER_SOURCE)
    environment = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD":"1"}
    process = subprocess.run([sys.executable, "-I", "-c", script, "-q", "-c", os.devnull,
                              "-p", "no:cacheprovider", str(test)],
                             cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=20)
    assert process.returncode == 0, process.stdout + process.stderr
    assert "1 passed" in process.stdout
