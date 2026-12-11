"""L0 wire parity checks against the historical and adjacent public releases."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import mutate_leftovers
import pytest
from _hero_profile import historical_profile_args
from fixtures.process_signals import (
    record_identity,
    signal_run_owned,
    signal_run_verified,
)
from tools.front_door_notice import expected_current_request
from tools.pinned_tree import pinned_tree
from tools.released_green_recall import released_green_request_with_recall

from stateframe.replay_tape import first_difference
from stateframe.scripted_endpoint import Script, ScriptStepUnavailable, serve

mutation_root = mutate_leftovers.mutation_root
CURRENT = Path(__file__).resolve().parents[1]
PUBLIC_RELEASE = "3bdb42fd25c0a87b67d444f9e17f9a3f2ed4469f"  # 0.12.8
PROFILE = Path("src/stateframe/profiles/r2hc3.json")
REGISTRY = Path("src/stateframe/engine/switch-registry.json")
RETIRED_GAPS = {
    "STATEFRAME_GAPS_FAILURE_CARDS": "on",
    "STATEFRAME_GAPS_GUIDANCE_MODELS": "",
    "STATEFRAME_GAPS_HYPOTHESIS_GUIDANCE": "on",
    "STATEFRAME_GAPS_NAVIGATION": "on",
    "STATEFRAME_GAPS_SURFACE_COVERAGE": "on",
}
EXAMPLES = {
    "discount_bug": "Fix the pricing code so the tests pass.",
    "tiny_site": "Create the product page and run its tests.",
    "brief_to_report": "Turn the brief into the requested report and verify it.",
}


@pytest.fixture(scope="module")
def baseline_tree(tmp_path_factory):
    return pinned_tree("6063b3c49949ddacc61976bb262edfed5323bd52", tmp_path_factory)


@pytest.fixture(scope="module")
def published_tree(tmp_path_factory):
    return pinned_tree(PUBLIC_RELEASE, tmp_path_factory)


def _shared_profile(baseline: Path, published: Path, path: Path) -> Path:
    profile = json.loads((baseline / PROFILE).read_bytes())
    switches = profile["switches"]
    original_registry = set(json.loads((baseline / REGISTRY).read_bytes())["switches"])
    for checkout in (published, CURRENT):
        registry = set(json.loads((checkout / REGISTRY).read_bytes())["switches"])
        retired = switches.keys() & (original_registry - registry)
        assert {name: switches[name] for name in retired} == RETIRED_GAPS
    for name in RETIRED_GAPS:
        del switches[name]
    path.write_text(json.dumps(profile), encoding="utf-8")
    return path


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
        "import os, secrets, subprocess, sys\n"
        "from pathlib import Path\n"
        "_sequence = 0\n"
        "def fixed_hex(size=32):\n"
        "    global _sequence\n"
        "    _sequence += 1\n"
        "    return format(_sequence, 'x').zfill(size * 2)[-size * 2:]\n"
        "secrets.token_hex = fixed_hex\n"
        "from stateframe import cli\n"
        "source = Path(os.environ['PYTHONPATH'].split(os.pathsep)[0]).resolve()\n"
        "assert Path(cli.__file__).resolve().is_relative_to(source), (cli.__file__, source)\n"
        "wrapper, trace, child_pid, *args = sys.argv[1:]\n"
        "original_popen = subprocess.Popen\n"
        "def traced_popen(command, *positional, **keywords):\n"
        "    if len(command) == 5 and list(command[1:3]) == ['-B', '-c'] and command[4] == 'stateframe._child':\n"
        "        import ast, os, re\n"
        "        child_path, run_path = ast.literal_eval(re.search(r'sys\\.argv=(\\[.*?\\]);', command[3]).group(1))\n"
        "        command = [os.path.join(keywords.get('cwd') or '.', command[0]), '-B', child_path, run_path]\n"
        "        keywords['cwd'] = run_path\n"
        "    if len(command) >= 4 and str(command[2]).endswith('_child.py'):\n"
        "        process = original_popen([command[0], command[1], wrapper, command[2], command[3], trace, str(source)], *positional, **keywords)\n"
        "        open(child_pid, 'w').write(str(process.pid))\n"
        "        return process\n"
        "    return original_popen(command, *positional, **keywords)\n"
        "subprocess.Popen = traced_popen\n"
        "raise SystemExit(cli.main(args))\n",
        encoding="utf-8",
    )
    wrapper.write_text(
        "import json, os, runpy, stat, sys\n"
        "from pathlib import Path\n"
        "child, run, trace, source = sys.argv[1:]\n"
        "source = Path(source)\n"
        "assert Path(child).resolve().is_relative_to(source), (child, source)\n"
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
         mutation_value: str | None = None, *, profile_reference: Path | None = None,
         shared_profile: Path | None = None):
    script_path = CURRENT / "examples" / f"{example}.script.json"
    script = Script(json.loads(script_path.read_text(encoding="utf-8")))
    environment = _parity_environment(checkout, stable_head, trace, mutation_value)
    profile_args = (historical_profile_args(checkout, profile_reference, environment)
                    if profile_reference is not None else [])
    if shared_profile is not None:
        profile_args = ["--profile", str(shared_profile)]
    server = serve(script)
    try:
        result = subprocess.run([
            sys.executable, str(launcher), str(wrapper), str(trace), str(trace) + ".child", "run",
            "--repo", str(repo), "--task", EXAMPLES[example],
            "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
            "--model", "scripted", "--run-dir", str(run), "--test-python", sys.executable,
            "--max-turns", "32", "--quiet", "--hooks", str(hooks), *profile_args,
        ], check=False, env=environment, capture_output=True, text=True, timeout=600)
        mode_trace = Path(str(trace) + ".bundle-mode")
        mode_detail = mode_trace.read_text(encoding="utf-8") if mode_trace.exists() else ""
        assert result.returncode == 0, result.stdout + result.stderr + mode_detail
        script.assert_consumed()
        requests = [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]
        assert requests
        sends = [json.loads(line) for line in (run / "sends.jsonl").read_text().splitlines()]
        assert [(row["request_bytes"], row["request_sha256"]) for row in sends] == [
            (len(raw), hashlib.sha256(raw).hexdigest()) for raw in requests]
        assert requests == script.request_bytes, "wire capture differs from provider requests"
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


def _assert_request_bytes(expected: list[bytes], actual: list[bytes], label: str) -> None:
    assert len(expected) == len(actual), f"{label}: {len(expected)} vs {len(actual)} requests"
    for number, (reference, observed) in enumerate(zip(expected, actual, strict=True), 1):
        assert reference == observed, f"{label}, request {number}: {first_difference(reference, observed)}"


def _assert_adjacent_requests(released: list[bytes], current: list[bytes], task: str) -> None:
    projected = [expected_current_request(raw, task) for raw in released]
    _assert_request_bytes(projected, current, "0.12.8/current shared profile")


def _tool_names(raw: bytes) -> tuple[str, ...]:
    return tuple(tool["function"]["name"] for tool in json.loads(raw)["tools"])


def _assert_disabled_run(run: Path, checkout: Path, requests: list[bytes], stable_head: str) -> None:
    spec = json.loads((run / "spec.json").read_bytes())
    assert Path(spec["engine_dir"]).resolve() == (checkout / "src/stateframe/engine").resolve()
    assert spec["environment"]["STATEFRAME_STABLE_TOOL_HEAD"] == stable_head
    assert "mutations" not in spec and not (run / "mutations").exists()
    assert all("mutate" not in _tool_names(raw) for raw in requests)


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


@pytest.mark.parametrize("stable_head", ("off", "on"))
def test_mutation_l0_adjacent_parity_rejects_tool_head_changes(stable_head):
    task = EXAMPLES["discount_bug"]
    notice = "[host] Available now: done().\n\n[contract] ASK_ONE: goal="
    menus = [("done", "read"), ("done", "read" if stable_head == "on" else "grep")]

    def request(goal, menu):
        return json.dumps({
            "messages": [{"role": "user", "content": f"{notice}{goal}; done=test suite"}],
            "tools": [{"type": "function", "function": {"name": name}} for name in menu],
        }).encode()

    public = [request(task, menu) for menu in menus]
    current = [request("the task above", menu) for menu in menus]
    assert [expected_current_request(body, task) for body in public] == current
    _assert_resume_notice_preserves_receipts_and_unrelated_text()
    with pytest.raises(AssertionError, match=r"request 2: .*mutate"):
        _assert_adjacent_requests(public, [current[0], request("the task above", (*menus[1], "mutate"))], task)
    with pytest.raises(AssertionError, match="2 vs 1 requests"):
        _assert_adjacent_requests(public, current[:1], task)
    with pytest.raises(AssertionError, match=r"request 2: .*different check"):
        _assert_adjacent_requests(public, [current[0], current[1].replace(b"test suite", b"different check")], task)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("example", tuple(EXAMPLES))
@pytest.mark.parametrize("stable_head", ("off", "on"))
@pytest.mark.parametrize("mutation_mode", ("unset", "off"))
def test_mutation_l0_request_bytes_and_stable_tool_head_parity(
        baseline_tree, published_tree, mutation_root, tmp_path, run_assets,
        example, stable_head, mutation_mode):
    repo = tmp_path / "parity-repo"
    run = tmp_path / "parity-run"
    hooks, launcher, wrapper = run_assets
    shared_profile = _shared_profile(baseline_tree, published_tree, tmp_path / "shared-profile.json")
    requests = {}
    for label, checkout, profile, mutation in (
        ("historical", baseline_tree, None, None),
        ("historical-shared", baseline_tree, shared_profile, None),
        ("published", published_tree, shared_profile, None),
        ("current", CURRENT, shared_profile, "off" if mutation_mode == "off" else None),
    ):
        shutil.copytree(CURRENT / "examples" / example, repo)
        requests[label], modules = _run(
            checkout, repo, run, example, stable_head, hooks, launcher, wrapper,
            tmp_path / f"{label}-modules.json", mutation, profile_reference=baseline_tree,
            shared_profile=profile,
        )
        _assert_mutation_modules_absent(modules)
        _assert_disabled_run(run, checkout, requests[label], stable_head)
        run.rename(tmp_path / label)
        shutil.rmtree(repo)

    _assert_request_bytes(requests["historical"], requests["historical-shared"], "0.8.20 original/shared profile")
    _assert_adjacent_requests(requests["published"], requests["current"], EXAMPLES[example])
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


def _resume_front_door_request(released: bytes, task: str) -> bytes:
    """Apply 62fb5c54's existing wording projection under the first-check receipt."""
    request = json.loads(released)
    receipt = re.compile(
        r"\AReceipt [0-9a-f]{20} records test_subprocess_completed/FAIL for sha256:[0-9a-f]{64}; "
        r"cite this receipt for that observation, not as proof of other requirements\.\n\n"
        r"(?=\[host\] Available now:)"
    )
    carriers = [
        (message, match.group())
        for message in request["messages"]
        if message["role"] == "user" and isinstance(message.get("content"), str)
        if (match := receipt.match(message["content"]))
    ]
    if not carriers:
        return expected_current_request(released, task)
    [(carrier, prefix)] = carriers
    assert json.dumps(request).encode("utf-8") == released
    # The host integrates both notices in one user message. Keep the complete
    # real receipt verbatim and give the existing projection only its host suffix.
    suffix = {"messages": [{"role": "user", "content": carrier["content"][len(prefix):]}]}
    projected = expected_current_request(json.dumps(suffix).encode("utf-8"), task)
    carrier["content"] = prefix + json.loads(projected)["messages"][0]["content"]
    return json.dumps(request).encode("utf-8")


def _assert_resume_notice_preserves_receipts_and_unrelated_text():
    task = EXAMPLES["discount_bug"]
    prefix = (f"Receipt {'a' * 20} records test_subprocess_completed/FAIL for sha256:{'b' * 64}; "
              "cite this receipt for that observation, not as proof of other requirements.\n\n")
    notice = "[host] Available now: done().\n\n[contract] ASK_ONE: goal="

    def wire(goal: str, header: str = prefix) -> bytes:
        content = f"{header}{notice}{goal}; done=test suite"
        return json.dumps({"messages": [{"role": "user", "content": content}]}).encode()

    projected = _resume_front_door_request(wire(task), task)
    assert projected == wire("the task above")
    assert _resume_front_door_request(wire(task), "unrelated task") == wire(task)
    other = wire(task, prefix.replace("/FAIL", "/PASS"))
    assert _resume_front_door_request(other, task) == other
    with pytest.raises(AssertionError, match="request 1:"):
        _assert_request_bytes([projected], [projected.replace(b"a" * 20, b"c" * 20)], "receipt")


def _resume_run(checkout: Path, repo: Path, run: Path, stable_head: str,
                hooks: Path, launcher: Path, wrapper: Path, trace: Path,
                mutation_value: str | None = None, *, profile_reference: Path,
                shared_profile: Path | None = None):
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
    profile_args = (historical_profile_args(checkout, profile_reference, environment)
                    if shared_profile is None else ["--profile", str(shared_profile)])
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
        deadline = time.monotonic() + 600
        while not script.waiting.is_set():
            if process.poll() is not None:
                stdout, stderr = process.communicate(timeout=10)
                output_collected = True
                raise AssertionError(
                    "first attempt exited before reaching interrupted request "
                    f"(exit={process.returncode})\n{stdout}{stderr}"
                )
            remaining = deadline - time.monotonic()
            assert remaining > 0, "first attempt did not reach interrupted request before timeout"
            script.waiting.wait(min(0.1, remaining))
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
            check=False, env=environment, capture_output=True, text=True, timeout=600)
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
def test_mutation_l0_resume_selection_parity(baseline_tree, published_tree, mutation_root, tmp_path,
                                              run_assets, stable_head, mutation_mode):
    hooks, launcher, wrapper = run_assets
    repo = tmp_path / "parity-repo"
    run = tmp_path / "parity-run"
    shared_profile = _shared_profile(baseline_tree, published_tree, tmp_path / "shared-profile.json")
    requests = {}
    effects = {}
    for label, checkout, profile, mutation in (
        ("historical", baseline_tree, None, None),
        ("historical-shared", baseline_tree, shared_profile, None),
        ("published", published_tree, shared_profile, None),
        ("current", CURRENT, shared_profile, "off" if mutation_mode == "off" else None),
    ):
        shutil.copytree(CURRENT / "examples/discount_bug", repo)
        original, rebuilt, modules = _resume_run(
            checkout, repo, run, stable_head, hooks, launcher, wrapper,
            tmp_path / f"{label}-modules.json", mutation, profile_reference=baseline_tree,
            shared_profile=profile,
        )
        _assert_request_bytes(original, rebuilt[:2], f"{label} original/resumed request prefix")
        _assert_mutation_modules_absent(modules)
        _assert_disabled_run(run, checkout, rebuilt, stable_head)
        summary = json.loads((run / "summary.json").read_bytes())
        assert summary["engine_result"] == "SUBMITTED"
        assert summary["check_outcome"] == "pass"
        assert summary["product_files_changed"] == ["shop/pricing.py"]
        assert not summary["test_files_changed"]
        assert (run / "final.diff").read_bytes()
        file = Path("shop/pricing.py")
        pricing = (run / "workspace" / file).read_bytes()
        assert pricing != (repo / file).read_bytes()
        effects[label] = pricing
        requests[label] = original, rebuilt
        run.rename(tmp_path / label)
        repo.rename(tmp_path / f"{label}-repo")

    for index, phase in enumerate(("interrupted prefix", "complete replay")):
        _assert_request_bytes(requests["historical"][index], requests["historical-shared"][index],
                              f"0.8.20 original/shared profile {phase}")
        public = requests["published"][index]
        projected = [_resume_front_door_request(public[0], EXAMPLES["discount_bug"]), *public[1:]]
        _assert_request_bytes(projected, requests["current"][index], f"0.12.8/current {phase}")
    assert effects["historical"] == effects["historical-shared"] == effects["published"] == effects["current"]
    mutate_leftovers.sweep_and_assert(mutation_root)
