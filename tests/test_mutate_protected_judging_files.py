"""With --protect-tests all, a mutation unit cannot rewrite a file that judges the run.

The judging files here are not named ``test_*.py``, ``conftest.py`` or under ``tests/``, so only
the protected list that the host copies from the run row can stop the edit.
"""
import sys

import pytest

from stateframe import mutate_host, workcopy
from stateframe.task_row import build_row


@pytest.mark.skipif(sys.platform != "linux", reason="the host starts mutations without a guest only on Linux")
def test_mutation_host_protects_the_runs_judging_files(tmp_path, monkeypatch):
    import kernel_mutate_runtime

    original = tmp_path / "repo"
    (original / "pkg").mkdir(parents=True)
    (original / "pkg/app.py").write_text("VALUE = 1\n")
    (original / "pkg/value_test.py").write_text("def test_value():\n    assert True\n")
    (original / "verify.sh").write_text("exit 0\n")
    run = tmp_path / "run"
    run.mkdir()
    work = workcopy.create(original, run / "workspace")
    row = build_row(work, task="Change the value in pkg/app.py.", runner_kind="generic",
                    test_command=["bash", "verify.sh"], protect_tests="all")
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    runtime = mutate_host.start(
        {"mutations": {"level": "authored", "write_globs": ["**/*"]}, "run_identity_seed": "b" * 32,
         "tool_settings": {}, "public_row": row}, run)
    try:
        def replace(name):
            return runtime.apply_edit_proposals(name, [{
                "op": "replace", "path": name, "base_sha256": runtime.file_digest(work.copy / name),
                "text": "changed\n"}], cleanup_ok=True)

        for name in ("pkg/value_test.py", "verify.sh"):
            before = (work.copy / name).read_bytes()
            with pytest.raises(ValueError, match="protected test cannot be edited"):
                replace(name)
            assert (work.copy / name).read_bytes() == before
        # The same grant does write a product file, so the refusals above are about protection.
        replace("pkg/app.py")
        assert (work.copy / "pkg/app.py").read_text() == "changed\n"
    finally:
        kernel_mutate_runtime.install(None)
