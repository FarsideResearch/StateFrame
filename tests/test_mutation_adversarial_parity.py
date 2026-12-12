"""Mutation-off wire parity across releases and against a same-tree absent layer.

The control is the same tree started with the mutation layer unimportable in the engine
child, so any byte the layer adds while nominally inactive shows up as a parity failure.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

import mutate_leftovers
import pytest
from _hero_profile import RETIRED_NEVER_ACTING_SWITCHES, historical_profile_args
from _timeouts import scaled
from engine_run import run_monitored, start_monitored
from fixtures.process_signals import record_identity, signal_run_verified
from tools.adjacent_release import (
    ADJACENT_RELEASE,
    PROFILE_PATH,
    SWITCH_REGISTRY,
    write_shared_profile,
)
from tools.front_door_notice import expected_current_request
from tools.pinned_tree import pinned_tree
from tools.released_green_recall import released_green_request_with_recall

from stateframe.replay_tape import first_difference
from stateframe.scripted_endpoint import Script, ScriptStepUnavailable, serve

mutation_root = mutate_leftovers.mutation_root
CURRENT = Path(__file__).resolve().parents[1]
PUBLIC_RELEASE = "3bdb42fd25c0a87b67d444f9e17f9a3f2ed4469f"  # 0.12.8
EXAMPLES = {
    "discount_bug": "Fix the pricing code so the tests pass.",
    "tiny_site": "Create the product page and run its tests.",
    "brief_to_report": "Turn the brief into the requested report and verify it.",
}
# One scripted example run takes a few minutes on a loaded host; the monitor kills only a
# run whose durable state stops moving, with windows scaled by host load.
ENGINE_EXPECTED_SECONDS = scaled(240.0)
# The module whose import the control and candidate probes compare after each run.
MUTATION_PROBE_MODULE = "kernel_mutate_runtime"


# Every source module whose name carries this stem belongs to the mutation layer.
MUTATION_MODULE_PATTERN = re.compile(r"mutat", re.IGNORECASE)


@pytest.fixture(scope="module")
def baseline_tree(tmp_path_factory):
    return pinned_tree("6063b3c49949ddacc61976bb262edfed5323bd52", tmp_path_factory)


@pytest.fixture(scope="module")
def published_tree(tmp_path_factory):
    return pinned_tree(PUBLIC_RELEASE, tmp_path_factory)


@pytest.fixture(scope="module")
def adjacent_tree(tmp_path_factory):
    return pinned_tree(ADJACENT_RELEASE, tmp_path_factory)


def _mutation_layer_modules(source: Path = CURRENT / "src" / "stateframe") -> frozenset[str]:
    """Derive the mutation layer from the source tree, so a new module is blocked automatically."""
    return frozenset(path.stem for path in source.rglob("*.py")
                     if "__pycache__" not in path.parts and MUTATION_MODULE_PATTERN.search(path.stem))


MUTATION_LAYER = _mutation_layer_modules()


def _is_mutation_module(name: str) -> bool:
    """Match the layer imported top-level from the engine path or under the stateframe package."""
    return name.rpartition(".")[2] in MUTATION_LAYER


def _wait_for_barrier(event: threading.Event, process) -> None:
    """Wait for the scripted barrier while the monitored run is alive and progressing."""
    while not event.wait(0.1):
        returncode = process.poll()  # raises EngineRunTimeout when the run stops progressing
        if returncode is not None and not event.is_set():
            raise AssertionError(
                "first attempt exited before reaching interrupted request "
                f"(exit={returncode})\n{process.stdout_text}{process.stderr_text}")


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


def _write_trace_launcher(launcher: Path) -> None:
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
        "        import ast, re\n"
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


def _wrapper_source(*, block_mutations: bool, probe_mutations: bool = True) -> str:
    """Run the engine child, record its modules, then probe the mutation layer.

    The control variant installs a meta-path finder before the child starts that makes every
    mutation-layer module unimportable and logs each refused name to ``<trace>.blocked``.
    """
    blocker = (
        "import importlib.abc\n"
        "class MutationLayerAbsent(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        f"        if fullname.rpartition('.')[2] in {sorted(MUTATION_LAYER)!r}:\n"
        "            with open(trace + '.blocked', 'a') as output: output.write(fullname + '\\n')\n"
        "            raise ModuleNotFoundError(f'mutation layer absent: {fullname}', name=fullname)\n"
        "        return None\n"
        "sys.meta_path.insert(0, MutationLayerAbsent())\n"
    ) if block_mutations else ""
    probe = (
        "    with open(trace + '.probe', 'a') as output:\n"
        "        output.write('probe\\n')\n"
        "        output.flush()\n"
        "        try:\n"
        f"            __import__({MUTATION_PROBE_MODULE!r})\n"
        "        except ImportError:\n"
        "            output.write('ImportError\\n')\n"
        "        else:\n"
        "            output.write('imported\\n')\n"
    ) if probe_mutations else ""
    return (
        "import json, os, runpy, stat, sys\n"
        "from pathlib import Path\n"
        "child, run, trace, source = sys.argv[1:]\n"
        "source = Path(source)\n"
        "assert Path(child).resolve().is_relative_to(source), (child, source)\n"
        + blocker +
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
        "    open(trace, 'w').write(json.dumps(sorted(sys.modules)))\n"
        + probe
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
        result = run_monitored([
            sys.executable, str(launcher), str(wrapper), str(trace), str(trace) + ".child", "run",
            "--repo", str(repo), "--task", EXAMPLES[example],
            "--profile", "r2hc3", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
            "--model", "scripted", "--run-dir", str(run), "--test-python", sys.executable,
            "--max-turns", "32", "--quiet", "--hooks", str(hooks), *profile_args,
        ], env=environment, run_dir=run, expected_seconds=ENGINE_EXPECTED_SECONDS,
            watch_paths=(run / "engine.log",), step=f"{example} parity run ({checkout.name})")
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
    launcher = tmp_path / "launcher.py"
    wrapper, control_wrapper = tmp_path / "wrapper.py", tmp_path / "control-wrapper.py"
    _write_trace_launcher(launcher)
    wrapper.write_text(_wrapper_source(block_mutations=False), encoding="utf-8")
    control_wrapper.write_text(_wrapper_source(block_mutations=True), encoding="utf-8")
    return hooks, launcher, wrapper, control_wrapper


def _assert_mutation_modules_absent(modules):
    assert not any(_is_mutation_module(name) for name in modules)


def _assert_request_bytes(expected: list[bytes], actual: list[bytes], label: str) -> None:
    assert len(expected) == len(actual), f"{label}: {len(expected)} vs {len(actual)} requests"
    for number, (reference, observed) in enumerate(zip(expected, actual, strict=True), 1):
        assert reference == observed, f"{label}, request {number}: {first_difference(reference, observed)}"


def _assert_adjacent_requests(released: list[bytes], current: list[bytes], task: str) -> None:
    projected = [expected_current_request(raw, task) for raw in released]
    _assert_request_bytes(projected, current, "0.12.8/0.12.9 shared profile")


def _tool_names(raw: bytes) -> tuple[str, ...]:
    return tuple(tool["function"]["name"] for tool in json.loads(raw)["tools"])


def _assert_disabled_run(run: Path, checkout: Path, requests: list[bytes], stable_head: str) -> None:
    spec = json.loads((run / "spec.json").read_bytes())
    assert Path(spec["engine_dir"]).resolve() == (checkout / "src/stateframe/engine").resolve()
    assert spec["environment"]["STATEFRAME_STABLE_TOOL_HEAD"] == stable_head
    assert "mutations" not in spec and not (run / "mutations").exists()
    assert all("mutate" not in _tool_names(raw) for raw in requests)


def _effects(run: Path) -> tuple[bytes, int]:
    summary = json.loads((run / "summary.json").read_bytes())
    assert summary["check_outcome"] == "pass" and summary["succeeded"] is True
    assert summary["runtime_outcome"] == "completed"
    hooks = [json.loads(line) for line in (run / "hook-tape.jsonl").read_text().splitlines()]
    intents = {row["record_id"] for row in hooks if row["kind"] == "intent"}
    completed = [row for row in hooks if row["kind"] == "complete"]
    assert len(intents) == len(completed) and intents == {row["record_id"] for row in completed}
    assert all(row["result"]["executed"] and row["result"]["cleanup_ok"]
               and row["result"]["outcome"]["exit_code"] == 0 for row in completed)
    diff = (run / "final.diff").read_bytes()
    assert diff and completed
    return diff, len(completed)


def _probe_lines(trace: Path) -> list[str]:
    return Path(str(trace) + ".probe").read_text(encoding="utf-8").splitlines()


def _assert_layer_absent_in_control(trace: Path, runs: int) -> None:
    """The control child loaded no mutation module and could not import one when asked."""
    assert _probe_lines(trace) == ["probe", "ImportError"] * runs
    blocked = Path(str(trace) + ".blocked").read_text(encoding="utf-8").splitlines()
    # Only the closing probe reached the finder: the engine never tried to load the layer.
    assert blocked == [MUTATION_PROBE_MODULE] * runs


def _assert_layer_present_in_candidate(trace: Path, runs: int) -> None:
    """The candidate child had the mutation layer importable, so the control really differs."""
    assert _probe_lines(trace) == ["probe", "imported"] * runs
    assert not Path(str(trace) + ".blocked").exists()


def _assert_wire_parity(candidate: list[bytes], control: list[bytes]) -> None:
    """Every candidate request must equal the absent-layer control byte for byte."""
    assert len(candidate) == len(control), (len(candidate), len(control))
    for index, (got, want) in enumerate(zip(candidate, control)):
        if got != want:
            at = next((n for n, (a, b) in enumerate(zip(got, want)) if a != b),
                      min(len(got), len(want)))
            raise AssertionError(
                f"request {index + 1} differs from the absent-layer control at byte {at}: "
                f"candidate {got[max(0, at - 80):at + 80]!r} control {want[max(0, at - 80):at + 80]!r}")


def test_mutation_layer_block_set_covers_every_mutation_module(tmp_path):
    """The control blocks every mutation module in the tree, including ones added later."""
    assert {"kernel_mutate_runtime", "mutate_host", MUTATION_PROBE_MODULE} <= MUTATION_LAYER
    source = CURRENT / "src" / "stateframe"
    every_stem = {path.stem for path in source.rglob("*.py") if "__pycache__" not in path.parts}
    assert {stem for stem in every_stem if "mutat" in stem.lower()} == MUTATION_LAYER
    # A newly shipped module is picked up by derivation, not by editing a list.
    added = tmp_path / "stateframe" / "engine" / "kernel_mutate_future.py"
    added.parent.mkdir(parents=True)
    added.write_text("", encoding="utf-8")
    assert "kernel_mutate_future" in _mutation_layer_modules(tmp_path / "stateframe")
    blocker = _wrapper_source(block_mutations=True)
    assert all(repr(name) in blocker for name in MUTATION_LAYER)
    assert "MutationLayerAbsent" not in _wrapper_source(block_mutations=False)


def test_parity_comparison_catches_one_extra_mutation_byte():
    """A single byte added at L0 must fail the comparison, so parity cannot pass vacuously."""
    request = json.dumps({"model": "scripted", "messages": [
        {"role": "system", "content": "StateFrame state"},
        {"role": "user", "content": "Fix the pricing code so the tests pass."},
    ], "tools": [{"type": "function", "function": {"name": "done"}}]}).encode()
    control = [request, request + b" "]
    _assert_wire_parity(list(control), control)
    mutated = json.loads(request)
    mutated["messages"][0]["content"] += "!"
    with pytest.raises(AssertionError) as first:
        _assert_wire_parity([json.dumps(mutated).encode(), control[1]], control)
    with pytest.raises(AssertionError) as second:
        _assert_wire_parity([control[0], control[1] + b"\n"], control)
    with pytest.raises(AssertionError) as short:
        _assert_wire_parity(control[:1], control)
    assert "request 2 differs" in str(second.value)
    assert "(1, 2)" in str(short.value)
    # The witness: the one extra mutation byte in request 1 is reported at request 1.
    assert "request 1 differs from the absent-layer control" in str(first.value)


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


def test_shared_profile_rejects_an_unexpected_registry_retirement(tmp_path):
    historical, published = (tmp_path / label for label in ("historical", "published"))
    switches = dict.fromkeys(RETIRED_NEVER_ACTING_SWITCHES, "on")
    switches["STATEFRAME_GAPS_GUIDANCE_MODELS"] = ""
    retained = "STATEFRAME_TEST_RETAINED"
    switches[retained] = "off"
    profile = historical / PROFILE_PATH
    profile.parent.mkdir(parents=True)
    profile.write_text(json.dumps({"switches": switches}))
    for checkout, registry in ((historical, list(switches)), (published, [retained])):
        path = checkout / SWITCH_REGISTRY
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"switches": registry}))
    shared = write_shared_profile(historical, tmp_path / "shared.json", published)
    assert json.loads(shared.read_bytes())["switches"] == {retained: "off"}
    assert json.loads(profile.read_bytes())["switches"] == switches
    (published / SWITCH_REGISTRY).write_text('{"switches": []}')
    path = tmp_path / "invalid.json"
    with pytest.raises(AssertionError, match="published"):
        write_shared_profile(historical, path, published)
    assert not path.exists()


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
    with pytest.raises(AssertionError, match=r"request 2: .*mutate"):
        _assert_adjacent_requests(public, [current[0], request("the task above", (*menus[1], "mutate"))], task)
    with pytest.raises(AssertionError, match="2 vs 1 requests"):
        _assert_adjacent_requests(public, current[:1], task)
    with pytest.raises(AssertionError, match=r"request 2: .*different check"):
        _assert_adjacent_requests(public, [current[0], current[1].replace(b"test suite", b"different check")], task)
    _assert_resume_notice_preserves_receipts_and_unrelated_text()


@pytest.mark.host_sandbox
@pytest.mark.parametrize("example", tuple(EXAMPLES))
@pytest.mark.parametrize("stable_head", ("off", "on"))
@pytest.mark.parametrize("mutation_mode", ("unset", "off"))
def test_mutation_l0_request_bytes_match_pinned_releases(
        baseline_tree, published_tree, adjacent_tree, mutation_root, tmp_path, run_assets,
        example, stable_head, mutation_mode):
    repo = tmp_path / "parity-repo"
    run = tmp_path / "parity-run"
    hooks, launcher, _, _ = run_assets
    wrapper = tmp_path / "release-wrapper.py"
    wrapper.write_text(_wrapper_source(block_mutations=False, probe_mutations=False), encoding="utf-8")
    shared_profile = write_shared_profile(
        baseline_tree, tmp_path / "shared-profile.json", published_tree, adjacent_tree, CURRENT)
    mutation_value = "off" if mutation_mode == "off" else None
    requests, effects = {}, {}
    for label, checkout, profile, mutation in (
        ("historical", baseline_tree, None, None),
        ("historical-shared", baseline_tree, shared_profile, None),
        ("published", published_tree, shared_profile, None),
        ("adjacent", adjacent_tree, shared_profile, mutation_value),
        ("current", CURRENT, shared_profile, mutation_value),
    ):
        shutil.copytree(CURRENT / "examples" / example, repo)
        requests[label], modules = _run(
            checkout, repo, run, example, stable_head, hooks, launcher, wrapper,
            tmp_path / f"{label}-modules.json", mutation, profile_reference=baseline_tree,
            shared_profile=profile,
        )
        _assert_mutation_modules_absent(modules)
        _assert_disabled_run(run, checkout, requests[label], stable_head)
        effects[label] = _effects(run)
        run.rename(tmp_path / label)
        shutil.rmtree(repo)

    _assert_request_bytes(requests["historical"], requests["historical-shared"], "0.8.20 original/shared profile")
    _assert_adjacent_requests(requests["published"], requests["adjacent"], EXAMPLES[example])
    _assert_request_bytes(requests["adjacent"], requests["current"], "0.12.9/0.12.10 shared profile")
    for label in ("historical-shared", "published", "adjacent", "current"):
        assert effects[label] == effects["historical"], label
    mutate_leftovers.sweep_and_assert(mutation_root)


@pytest.mark.host_sandbox
@pytest.mark.parametrize("example", tuple(EXAMPLES))
@pytest.mark.parametrize("stable_head", ("off", "on"))
@pytest.mark.parametrize("mutation_mode", ("unset", "off"))
def test_mutation_l0_request_bytes_and_stable_tool_head_parity(
        mutation_root, tmp_path, run_assets, example, stable_head, mutation_mode):
    repo = tmp_path / "parity-repo"
    run = tmp_path / "parity-run"
    shutil.copytree(CURRENT / "examples" / example, repo)
    hooks, launcher, wrapper, control_wrapper = run_assets

    control_trace = tmp_path / "control-modules.json"
    control = _run(CURRENT, repo, run, example, stable_head, hooks,
                   launcher, control_wrapper, control_trace)
    shutil.rmtree(repo)
    run.rename(tmp_path / "control")
    shutil.copytree(CURRENT / "examples" / example, repo)
    candidate_trace = tmp_path / "candidate-modules.json"
    candidate = _run(CURRENT, repo, run, example, stable_head, hooks,
                     launcher, wrapper, candidate_trace,
                     mutation_value="off" if mutation_mode == "off" else None)
    _assert_layer_absent_in_control(control_trace, runs=1)
    _assert_layer_present_in_candidate(candidate_trace, runs=1)
    _assert_wire_parity(candidate[0], control[0])
    _assert_mutation_modules_absent(control[1])
    _assert_mutation_modules_absent(candidate[1])
    mutate_leftovers.sweep_and_assert(mutation_root)


@pytest.mark.host_sandbox
def test_shipped_profile_leaves_mutations_inactive(mutation_root, tmp_path, run_assets):
    repo = tmp_path / "parity-repo"
    run = tmp_path / "parity-run"
    hooks, launcher, wrapper, _control_wrapper = run_assets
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
                mutation_value: str | None = None, *, profile_reference: Path | None = None,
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
                if not self.release.wait(scaled(600)):
                    raise TimeoutError("resume parity barrier was not released")
                raise ScriptStepUnavailable("request interrupted before a response")
            return super().next_call(offered)

    script = InterruptedScript()
    environment = _parity_environment(checkout, stable_head, trace, mutation_value)
    profile_args = (historical_profile_args(checkout, profile_reference, environment)
                    if profile_reference is not None else [])
    if shared_profile is not None:
        profile_args = ["--profile", str(shared_profile)]
    server = serve(script)
    child_pid = Path(str(trace) + ".child")
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    command = [sys.executable, str(launcher), str(wrapper), str(trace), str(child_pid), "run",
               "--repo", str(repo), "--task", EXAMPLES["discount_bug"],
               "--profile", "r2hc3", "--endpoint", endpoint, "--model", "scripted",
               "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", "16",
               "--quiet", "--hooks", str(hooks), *profile_args]
    launched_at = time.time()
    process = start_monitored(command, env=environment, run_dir=run,
                              expected_seconds=ENGINE_EXPECTED_SECONDS,
                              watch_paths=(run / "engine.log",),
                              step=f"interrupted parity run ({checkout.name})")
    try:
        _wait_for_barrier(script.waiting, process)
        original = [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))
                    if path.with_name(path.name.replace(".request.", ".response.")).exists()]
        assert len(original) == 2
        pid = int(child_pid.read_text(encoding="ascii"))
        identity = record_identity(pid, launched_after=launched_at,
                                   command_fragment="_child")
        signal_run_verified(run, pid, identity, signal.SIGKILL,
                            deadline=time.monotonic() + scaled(30),
                            what="interrupted parity request")
        script.release.set()
        # The parent records the killed child and exits; the monitor bounds it by progress.
        process.wait()
        resumed = run_monitored(
            [sys.executable, str(launcher), str(wrapper), str(trace), str(child_pid),
             "resume", str(run), "--endpoint", endpoint],
            env=environment, run_dir=run, expected_seconds=ENGINE_EXPECTED_SECONDS,
            watch_paths=(run / "engine.log",), step=f"resumed parity run ({checkout.name})")
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        script.assert_consumed()
        rebuilt = [path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))]
        return original, rebuilt, set(json.loads(trace.read_text(encoding="utf-8")))
    finally:
        script.release.set()
        process.close()
        server.shutdown()
        server.server_close()


@pytest.mark.host_sandbox
@pytest.mark.parametrize("stable_head", ("off", "on"))
@pytest.mark.parametrize("mutation_mode", ("unset", "off"))
def test_mutation_l0_resume_selection_parity(mutation_root, tmp_path, run_assets,
                                              stable_head, mutation_mode):
    hooks, launcher, wrapper, control_wrapper = run_assets
    repo = tmp_path / "parity-repo"
    run = tmp_path / "parity-run"
    shutil.copytree(CURRENT / "examples/discount_bug", repo)
    control_trace = tmp_path / "control-modules.json"
    control = _resume_run(CURRENT, repo, run, stable_head,
                          hooks, launcher, control_wrapper, control_trace)
    shutil.rmtree(repo)
    run.rename(tmp_path / "control")
    shutil.copytree(CURRENT / "examples/discount_bug", repo)
    candidate_trace = tmp_path / "candidate-modules.json"
    candidate = _resume_run(CURRENT, repo, run, stable_head,
                            hooks, launcher, wrapper, candidate_trace,
                            mutation_value="off" if mutation_mode == "off" else None)
    # SIGKILL skips the first child's closing probe, so only the resumed child reports one;
    # the control finder still covered the killed child from its first import.
    _assert_layer_absent_in_control(control_trace, runs=1)
    _assert_layer_present_in_candidate(candidate_trace, runs=1)
    _assert_wire_parity(candidate[0], control[0])
    assert control[1][:2] == control[0] and candidate[1][:2] == candidate[0]
    _assert_wire_parity(candidate[1], control[1])
    _assert_mutation_modules_absent(control[2])
    _assert_mutation_modules_absent(candidate[2])
    mutate_leftovers.sweep_and_assert(mutation_root)


def _assert_recorded_resume_requests(run: Path, requests: list[bytes]) -> None:
    sends = [json.loads(line) for line in (run / "sends.jsonl").read_text().splitlines()]
    assert [(row["request_bytes"], row["request_sha256"]) for row in sends] == [
        (len(raw), hashlib.sha256(raw).hexdigest()) for raw in requests]


@pytest.mark.host_sandbox
@pytest.mark.parametrize("stable_head", ("off", "on"))
@pytest.mark.parametrize("mutation_mode", ("unset", "off"))
def test_mutation_l0_resume_selection_matches_pinned_releases(
        baseline_tree, published_tree, adjacent_tree, mutation_root, tmp_path, run_assets,
        stable_head, mutation_mode):
    hooks, launcher, _, _ = run_assets
    wrapper = tmp_path / "release-wrapper.py"
    wrapper.write_text(_wrapper_source(block_mutations=False, probe_mutations=False), encoding="utf-8")
    repo = tmp_path / "parity-repo"
    run = tmp_path / "parity-run"
    shared_profile = write_shared_profile(
        baseline_tree, tmp_path / "shared-profile.json", published_tree, adjacent_tree, CURRENT)
    mutation_value = "off" if mutation_mode == "off" else None
    requests = {}
    effects = {}
    for label, checkout, profile, mutation in (
        ("historical", baseline_tree, None, None),
        ("historical-shared", baseline_tree, shared_profile, None),
        ("published", published_tree, shared_profile, None),
        ("adjacent", adjacent_tree, shared_profile, mutation_value),
        ("current", CURRENT, shared_profile, mutation_value),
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
        _assert_recorded_resume_requests(run / "attempts/1", original)
        _assert_recorded_resume_requests(run, rebuilt)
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
        _assert_request_bytes(projected, requests["adjacent"][index], f"0.12.8/0.12.9 {phase}")
        _assert_request_bytes(requests["adjacent"][index], requests["current"][index],
                              f"0.12.9/0.12.10 {phase}")
    for label in ("historical-shared", "published", "adjacent", "current"):
        assert effects[label] == effects["historical"], label
    mutate_leftovers.sweep_and_assert(mutation_root)
