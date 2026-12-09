"""L0 wire parity checks against the unmodified base checkout."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import threading
import time

import pytest

from stateframe.scripted_endpoint import Script, ScriptStepUnavailable, serve
from _hero_profile import historical_profile_args
from fixtures.process_signals import record_identity, signal_run_owned, signal_run_verified
import mutate_leftovers
from tools.pinned_tree import pinned_tree
from tools.released_green_recall import released_green_request_with_recall


mutation_root = mutate_leftovers.mutation_root
CURRENT = Path(__file__).resolve().parents[1]
EXAMPLES = {
    "discount_bug": "Fix the pricing code so the tests pass.",
    "tiny_site": "Create the product page and run its tests.",
    "brief_to_report": "Turn the brief into the requested report and verify it.",
}


@pytest.fixture(scope="module")
def baseline_tree(tmp_path_factory):
    return pinned_tree("6063b3c49949ddacc61976bb262edfed5323bd52", tmp_path_factory)


def _parity_environment(checkout: Path, stable_head: str, trace: Path,
                        mutation_value: str | None = None) -> dict[str, str]:
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("STATEFRAME_", "KERNEL_", "DS_", "REACT_", "PILOT_", "UNIT_PLAN_"))
        and key != "SF_TEST_PARITY_BASELINE"
    }
    environment.update({
        "PYTHONHASHSEED": "0",
        "PYTHONPATH": os.pathsep.join((
            str(checkout / "src"),
            str(checkout / "src" / "stateframe" / "engine"),
            str(checkout / "tests"),
        )),
        "STATEFRAME_HOME": str(trace.with_name(f"{trace.stem}-stateframe-home")),
        "STATEFRAME_STABLE_TOOL_HEAD": stable_head,
    })
    if mutation_value is not None:
        environment["STATEFRAME_MUTATIONS"] = mutation_value
    return environment


def _write_trace_launchers(launcher: Path, wrapper: Path) -> None:
    launcher.write_text(
        "import secrets, subprocess, sys\n"
        "_sequence = 0\n"
        "def fixed_hex(size=32):\n"
        "    global _sequence\n"
        "    _sequence += 1\n"
        "    return format(_sequence, 'x').zfill(size * 2)[-size * 2:]\n"
        "secrets.token_hex = fixed_hex\n"
        "from stateframe import cli\n"
        "wrapper, trace, child_pid, *args = sys.argv[1:]\n"
        "original_popen = subprocess.Popen\n"
        "def traced_popen(command, *positional, **keywords):\n"
        "    if len(command) == 5 and list(command[1:3]) == ['-B', '-c'] and command[4] == 'stateframe._child':\n"
        "        import ast, os, re\n"
        "        child_path, run_path = ast.literal_eval(re.search(r'sys\\.argv=(\\[.*?\\]);', command[3]).group(1))\n"
        "        command = [os.path.join(keywords.get('cwd') or '.', command[0]), '-B', child_path, run_path]\n"
        "        keywords['cwd'] = run_path\n"
        "    if len(command) >= 4 and str(command[2]).endswith('_child.py'):\n"
        "        process = original_popen([command[0], command[1], wrapper, command[2], command[3], trace], *positional, **keywords)\n"
        "        open(child_pid, 'w').write(str(process.pid))\n"
        "        return process\n"
        "    return original_popen(command, *positional, **keywords)\n"
        "subprocess.Popen = traced_popen\n"
        "raise SystemExit(cli.main(args))\n",
        encoding="utf-8",
    )
    wrapper.write_text(
        "import json, os, runpy, stat, sys\n"
        "child, run, trace = sys.argv[1:]\n"
        "sys.path.insert(0, os.path.dirname(child))\n"
        "sys.argv = [child, run]\n"
        "def record_bundle_mode(stage):\n"
        "    path = os.path.join(run, 'hook-bundle')\n"
        "    try: mode = oct(stat.S_IMODE(os.stat(path).st_mode))\n"
        "    except OSError as error: mode = type(error).__name__\n"
        "    with open(trace + '.bundle-mode', 'a') as output: output.write(stage + '=' + mode + '\\n')\n"
        "record_bundle_mode('before')\n"
        "try: runpy.run_path(child, run_name='__main__')\n"
        "finally:\n"
        "    record_bundle_mode('after')\n"
        "    open(trace, 'w').write(json.dumps(sorted(sys.modules)))\n",
        encoding="utf-8",
    )


def _remove_generated_run(run: Path) -> None:
    # Receipt IDs include the absolute run path, so both captures use this fixture path.
    for directory, children, _files in os.walk(run):
        Path(directory).chmod(0o700)
        for child in children:
            path = Path(directory) / child
            if not path.is_symlink():
                path.chmod(0o700)
    shutil.rmtree(run)


def _run(checkout: Path, repo: Path, run: Path, example: str, stable_head: str,
         hooks: Path, launcher: Path, wrapper: Path, trace: Path,
         mutation_value: str | None = None, *, profile_reference: Path | None = None):
    script_path = CURRENT / "examples" / f"{example}.script.json"
    script = Script(json.loads(script_path.read_text(encoding="utf-8")))
    environment = _parity_environment(checkout, stable_head, trace, mutation_value)
    profile_args = (historical_profile_args(checkout, profile_reference, environment)
                    if profile_reference is not None else [])
    server = serve(script)
    try:
        result = subprocess.run([
            sys.executable, str(launcher), str(wrapper), str(trace), str(trace) + ".child", "run",
            "--repo", str(repo), "--task", EXAMPLES[example],
            "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
            "--model", "scripted", "--run-dir", str(run), "--test-python", sys.executable,
            "--max-turns", "32", "--quiet", "--hooks", str(hooks), *profile_args,
        ], env=environment, capture_output=True, text=True, timeout=600)
        mode_trace = Path(str(trace) + ".bundle-mode")
        mode_detail = mode_trace.read_text(encoding="utf-8") if mode_trace.exists() else ""
        assert result.returncode == 0, result.stdout + result.stderr + mode_detail
        script.assert_consumed()
        requests = [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]
        assert requests
        sends = [json.loads(line) for line in (run / "sends.jsonl").read_text().splitlines()]
        assert [(row["request_bytes"], row["request_sha256"]) for row in sends] == [
            (len(raw), hashlib.sha256(raw).hexdigest()) for raw in requests]
        modules = set(json.loads(trace.read_text(encoding="utf-8")))
        return requests, modules
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def run_assets(tmp_path):
    hook = tmp_path / "observer.py"
    hook.write_text("pass\n", encoding="utf-8")
    hooks = tmp_path / "hooks.json"
    hooks.write_text(json.dumps({"schema": "stateframe-hooks/1", "hooks": [{
        "name": "observe", "event": "post_tool", "argv": [sys.executable, "observer.py"],
        "files": ["observer.py"],
    }]}), encoding="utf-8")
    launcher, wrapper = tmp_path / "launcher.py", tmp_path / "wrapper.py"
    _write_trace_launchers(launcher, wrapper)
    return hooks, launcher, wrapper


def _assert_mutation_modules_absent(modules):
    assert not any(name.startswith("kernel_mutate") or name.endswith(".mutate_host")
                   or name == "mutate_host" for name in modules)


def _expected_mutation_requests(released, stable_head):
    if stable_head == "on":
        return released
    from kernel_cache_layout_view import inspect_layout

    first = json.loads(released[0])
    recall, = (tool for tool in first["tools"] if tool["function"]["name"] == "recall_generated_artifact")
    expected = list(released)
    green = []
    for index, raw in enumerate(released):
        _, payload, _, _ = inspect_layout(json.loads(raw)["messages"])
        frame = payload["state"]["framefit5"]
        if frame["last_verdict"]["status"] == "PASS":
            assert frame["owner_protocol"]["route"] == "repair"
            expected[index] = released_green_request_with_recall(raw, recall)
            assert expected[index] != raw
            green.append(index)
    # Each example checks the edit and closes on its final two requests.
    assert green == [len(released) - 2, len(released) - 1]
    return expected


def test_cached_recall_updates_only_the_bound_menu_and_keeps_the_released_schema():
    recall = {"type": "function", "function": {
        "name": "recall_generated_artifact", "description": "Read the saved draft."}}
    done, grep = ({"type": "function", "function": {"name": name}} for name in ("done", "grep"))
    path = ["state", "framefit5", "owner_protocol", "admitted_actions"]

    def wire(tools, actions):
        # Another field legitimately contains the same two names.
        overlay = {"layout": "stateframe_final_cache_1", "schema": "stateframe-authority-overlay/1",
                   "fields": [{"path": ["other"], "value": ["done", "grep"]},
                              {"path": path, "value": actions}]}
        tail = {"role": "user", "name": overlay["layout"], "content":
                "[StateFrame authority]\n" + json.dumps(overlay, separators=(",", ":"))}
        return json.dumps({"messages": [tail], "tools": tools}).encode()

    old = wire([done, grep], ["done", "grep"])
    expected = wire([done, recall, grep], ["done", "recall_generated_artifact", "grep"])
    assert released_green_request_with_recall(old, recall) == expected
    assert released_green_request_with_recall(expected, recall) == expected
    with pytest.raises(AssertionError):
        released_green_request_with_recall(expected.replace(b"Read the saved draft.", b"Other."), recall)
    with pytest.raises(AssertionError):
        released_green_request_with_recall(wire([done, grep], ["grep", "done"]), recall)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("example", tuple(EXAMPLES))
@pytest.mark.parametrize("stable_head", ("off", "on"))
@pytest.mark.parametrize("mutation_mode", ("unset", "off"))
def test_mutation_l0_request_bytes_and_stable_tool_head_parity(
        baseline_tree, mutation_root, tmp_path, run_assets, example, stable_head, mutation_mode):
    assert (baseline_tree / "src/stateframe/runner.py").is_file()
    repo = tmp_path / "parity-repo"
    run = tmp_path / "parity-run"
    shutil.copytree(CURRENT / "examples" / example, repo)
    hooks, launcher, wrapper = run_assets

    base = _run(baseline_tree, repo, run, example, stable_head, hooks,
                launcher, wrapper, tmp_path / "base-modules.json", profile_reference=baseline_tree)
    shutil.rmtree(repo)
    _remove_generated_run(run)
    shutil.copytree(CURRENT / "examples" / example, repo)
    current = _run(CURRENT, repo, run, example, stable_head, hooks,
                   launcher, wrapper, tmp_path / "current-modules.json",
                   mutation_value="off" if mutation_mode == "off" else None,
                   profile_reference=baseline_tree)
    assert current[0] == _expected_mutation_requests(base[0], stable_head)
    _assert_mutation_modules_absent(current[1])
    mutate_leftovers.sweep_and_assert(mutation_root)


@pytest.mark.host_sandbox
def test_shipped_profile_leaves_mutations_inactive(mutation_root, tmp_path, run_assets):
    repo = tmp_path / "parity-repo"
    run = tmp_path / "parity-run"
    hooks, launcher, wrapper = run_assets
    example = "discount_bug"
    shutil.copytree(CURRENT / "examples" / example, repo)
    default = _run(CURRENT, repo, run, example, "on", hooks,
                   launcher, wrapper, tmp_path / "default-modules.json")
    shutil.rmtree(repo)
    _remove_generated_run(run)
    shutil.copytree(CURRENT / "examples" / example, repo)
    disabled = _run(CURRENT, repo, run, example, "on", hooks,
                    launcher, wrapper, tmp_path / "disabled-modules.json", mutation_value="off")
    assert default[0] == disabled[0]
    _assert_mutation_modules_absent(default[1])
    _assert_mutation_modules_absent(disabled[1])
    mutate_leftovers.sweep_and_assert(mutation_root)


def _resume_run(checkout: Path, repo: Path, run: Path, stable_head: str,
                hooks: Path, launcher: Path, wrapper: Path, trace: Path,
                mutation_value: str | None = None, *, profile_reference: Path):
    class InterruptedScript(Script):
        def __init__(self):
            super().__init__(json.loads((CURRENT / "examples/discount_bug.script.json")
                                        .read_text(encoding="utf-8")))
            self.waiting = threading.Event()
            self.release = threading.Event()

        def next_call(self, offered):
            if self.position == 2 and not self.release.is_set():
                self.waiting.set()
                if not self.release.wait(600):
                    raise TimeoutError("resume parity barrier was not released")
                raise ScriptStepUnavailable("request interrupted before a response")
            return super().next_call(offered)

    script = InterruptedScript()
    environment = _parity_environment(checkout, stable_head, trace, mutation_value)
    profile_args = historical_profile_args(checkout, profile_reference, environment)
    server = serve(script)
    child_pid = Path(str(trace) + ".child")
    command = [sys.executable, str(launcher), str(wrapper), str(trace), str(child_pid), "run",
               "--repo", str(repo), "--task", EXAMPLES["discount_bug"],
               "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
               "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", "16",
               "--quiet", "--hooks", str(hooks), *profile_args]
    launched_at = time.time()
    process = subprocess.Popen(command, env=environment, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    output_collected = False
    try:
        if not script.waiting.wait(600):
            if process.poll() is None:
                raise AssertionError("first attempt did not reach interrupted request before timeout")
            stdout, stderr = process.communicate(timeout=10)
            output_collected = True
            raise AssertionError(
                "first attempt exited before reaching interrupted request "
                f"(exit={process.returncode})\n{stdout}{stderr}"
            )
        original = [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))
                    if path.with_name(path.name.replace(".request.", ".response.")).exists()]
        assert len(original) == 2
        pid = int(child_pid.read_text(encoding="ascii"))
        identity = record_identity(pid, launched_after=launched_at,
                                   command_fragment="_child")
        signal_run_verified(run, pid, identity, signal.SIGKILL,
                            deadline=time.monotonic() + 30,
                            what="interrupted parity request")
        script.release.set()
        process.communicate(timeout=30)
        resumed = subprocess.run(
            [sys.executable, str(launcher), str(wrapper), str(trace), str(child_pid),
             "resume", str(run), "--endpoint",
             f"http://127.0.0.1:{server.server_port}/v1"],
            env=environment, capture_output=True, text=True, timeout=600)
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        script.assert_consumed()
        rebuilt = [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]
        return original, rebuilt, set(json.loads(trace.read_text(encoding="utf-8")))
    finally:
        script.release.set()
        if process.poll() is None:
            signal_run_owned(run, process, signal.SIGKILL, deadline=time.monotonic(),
                             what="parity cleanup", require_checkpoint_saved=False)
        if not output_collected:
            process.communicate(timeout=10)
        server.shutdown()
        server.server_close()


@pytest.mark.host_sandbox
@pytest.mark.parametrize("stable_head", ("off", "on"))
@pytest.mark.parametrize("mutation_mode", ("unset", "off"))
def test_mutation_l0_resume_selection_parity(baseline_tree, mutation_root, tmp_path, run_assets,
                                              stable_head, mutation_mode):
    hooks, launcher, wrapper = run_assets
    repo = tmp_path / "parity-repo"
    run = tmp_path / "parity-run"
    shutil.copytree(CURRENT / "examples/discount_bug", repo)
    baseline = _resume_run(baseline_tree, repo, run, stable_head,
                           hooks, launcher, wrapper, tmp_path / "baseline-modules.json",
                           profile_reference=baseline_tree)
    shutil.rmtree(repo)
    _remove_generated_run(run)
    shutil.copytree(CURRENT / "examples/discount_bug", repo)
    current = _resume_run(CURRENT, repo, run, stable_head,
                          hooks, launcher, wrapper, tmp_path / "current-modules.json",
                          mutation_value="off" if mutation_mode == "off" else None,
                          profile_reference=baseline_tree)
    assert current[0] == baseline[0] == baseline[1][:2] == current[1][:2]
    assert current[1] == _expected_mutation_requests(baseline[1], stable_head)
    _assert_mutation_modules_absent(current[2])
    mutate_leftovers.sweep_and_assert(mutation_root)
