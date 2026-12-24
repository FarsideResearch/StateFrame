"""Real outer checks must acknowledge containment after ordinary completion."""

import subprocess
import sys

import pytest

from _timeouts import scaled
from stateframe import outer_checks, runner
from stateframe.parallel_host import _manual_orphan_error
from stateframe.redaction import redact_output_text


@pytest.mark.host_sandbox
@pytest.mark.parametrize("exit_code", [0, 7])
def test_outer_check_reports_normal_completion_and_cleanup(tmp_path, exit_code):
    (tmp_path / "check.py").write_text(
        f"import sys\nprint('check-value={exit_code}')\nsys.exit({exit_code})\n",
        encoding="utf-8",
    )

    result = outer_checks.run(
        f"{sys.executable} check.py", tmp_path, python=sys.executable,
        test_python=sys.executable, runner_kind="generic", capture_output=True,
        timeout_s=scaled(20),
    )

    assert result["exit_code"] == exit_code
    assert result["passed"] is (exit_code == 0)
    assert result["output"] == f"check-value={exit_code}\n"
    assert result["process_group_killed"] is True


@pytest.mark.parametrize("packets,text", (
    ([{"error": "containment unverified: x: still running: node (pid 71); the check itself had ended with exit 0"},
      {"cleanup_ok": False}],
     "outer check containment unverified: x: still running: node (pid 71); the check itself had ended with exit 0"),
    ([{"error": "containment unverified: x: still running: node (pid 71)"}, {"cleanup_ok": True}],
     "outer check containment unverified: x: still running: node (pid 71)"),
    ([{"cleanup_ok": False}], "outer check containment unverified: helper did not acknowledge cleanup"),
))
def test_an_unconfirmed_cleanup_is_refused_with_what_is_known(tmp_path, packets, text):
    helper = tmp_path / "helper"
    helper.write_text(f"#!{sys.executable}\nimport json\nfor packet in {packets!r}:\n    print(json.dumps(packet))\n")
    helper.chmod(0o755)
    with pytest.raises(outer_checks.CheckCleanupError) as refused:
        outer_checks.run("true", tmp_path, python=str(helper), runner_kind="generic", timeout_s=scaled(20))
    assert str(refused.value) == text


@pytest.mark.parametrize("submitted", (True, False))
def test_the_refusal_of_a_finished_run_says_where_the_change_is(tmp_path, submitted):
    repo, run = tmp_path / "my project", tmp_path / "run"
    message = redact_output_text(str(runner._cleanup_refusal(  # as the command line prints it
        runner.CheckCleanupUnverified("still running: node (pid 71)"), run, repo, submitted=submitted)))
    assert "still running: node (pid 71)" in message and "Your project was not changed" in message
    assert f"cd '{repo}' && git apply {run / 'final.diff'}" in message
    assert (f"stateframe resume {run}" in message) is not submitted


@pytest.mark.parametrize("name", ("project", "my project", "Ann's \"big\" $HOME; project"))
def test_the_printed_command_applies_the_change(tmp_path, name):
    """Run exactly what the user reads, after the output filter, for awkward folder names too."""
    repo, run = tmp_path / name, tmp_path / f"run of {name}"
    repo.mkdir()
    run.mkdir()
    (repo / "app.py").write_text("VALUE = 1\n")
    (run / "final.diff").write_text("--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n")
    message = redact_output_text("stateframe: error: " + str(runner._cleanup_refusal(
        runner.CheckCleanupUnverified("still running: node (pid 71)"), run, repo, submitted=True)))
    command = next(line for line in message.splitlines() if line.startswith("  cd "))

    done = subprocess.run(["sh", "-c", command], cwd=tmp_path, capture_output=True, text=True)

    assert done.returncode == 0, command + done.stderr
    assert (repo / "app.py").read_text() == "VALUE = 2\n"


@pytest.mark.parametrize("message", (
    str(_manual_orphan_error(71, [72, 71])),
    "the server's context slot holds 4,096 tokens; StateFrame needs 65,536 per slot. Restart the server with a "
    "larger context, or set X to the slot size your server has. For llama.cpp use 65536 x the number of slots as "
    "the value of --ctx-size",
    "skill x is already installed; to replace it, use --force",
    "the number of days must be zero or more: --older-than",
    "the number of runs to keep must be zero or more: --keep-last",
))
def test_the_output_filter_leaves_our_own_advice_readable(message):
    assert redact_output_text("stateframe: error: " + message) == "stateframe: error: " + message
