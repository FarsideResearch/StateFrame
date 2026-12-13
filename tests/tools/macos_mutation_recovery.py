"""Standalone Apple silicon kill/resume check. Use the matching installed Python and Node."""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import stateframe
from stateframe.scripted_endpoint import Script, serve

TESTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TESTS), str(Path(stateframe.__file__).resolve().parent / "engine")]
from fixtures.process_signals import (
    record_identity,
    signal_run_owned,
    signal_run_verified,
)
from kernel_mutate_vz import _capacity


def rows(path):
    if not path.exists():
        return []
    data = path.read_bytes()
    return [json.loads(line) for line in data.split(b"\n")[:-1]]


def step(op, unit, args):
    fields = {"op": op, "args": json.dumps(args)}
    if unit:
        fields["id"] = unit
    return {"tool": "mutate", "required": True, "arguments": fields}


def scenario():
    code = ("import time\n"
            "def handle(input, ctx):\n"
            "    if input.get('slow'): time.sleep(20)\n"
            "    return {'value': 7}\n")
    manifest = {"schema": "stateframe-mutation-unit/1", "name": "slow_reader", "revision": 1,
                "parent": None, "entry": "main.py", "summary": "Read one value", "kind": "reader",
                "input_schema": {"type": "object"}, "output_schema": {"type": "object"},
                "requires": {"network": False, "writes": False},
                "smoke": [{"input": {}, "expect": {"value": 7}}],
                "limits": {"wall_s": 25, "cpu_s": 5, "mem_mb": 256}}
    return Script({"model": "scripted", "tokenize": {"mode": "ok"}, "steps": [
        step("catalog", "", {}),
        step("use", "file_facts", {"input": {"input_id": "in0"}, "inputs": ["sample.txt"]}),
        step("enter", "slow_reader", {"goal": "Read a value"}),
        step("submit", "", {"manifest": manifest, "files": {"main.py": code}}),
        step("use", "slow_reader", {"input": {"slow": True}}),
        {"tool": "edit", "required": True, "arguments": {
            "path": "reader.mjs", "function_source": "export const size = 13;\n",
            "why": "Save the verified file_facts size after recovering."}},
        {"tool": "run_tests", "required": True,
         "arguments": {"target": "@check", "why": "Verify the exported size."}},
        {"tool": "done", "required": True, "arguments": {"summary": "Checkpoint recovered."}},
    ]})


def use_ids(run):
    return {row["call_id"]: row["args"]["id"] for row in rows(run / "tool-tape.jsonl")
            if row["kind"] == "intent" and row.get("tool") == "mutate" and row["args"].get("op") == "use"}


def engine_identity(runner, run, started):
    # Only consider live children of this driver and require the exact private run path.
    pgrep = shutil.which("pgrep", path=os.defpath)
    if pgrep is None:
        raise RuntimeError("pgrep is unavailable on the system executable path")
    children = subprocess.check_output([pgrep, "-P", str(runner.pid)], text=True).split()
    matches = []
    for child in children:
        try:
            identity = record_identity(int(child), launched_after=started, command_fragment="_child.py")
        except (ProcessLookupError, RuntimeError):
            continue
        if str(run) in identity.command.split() and runner.poll() is None:
            matches.append(identity)
    if len(matches) != 1:
        raise RuntimeError("cannot identify the owned engine child")
    return matches[0]


def interrupt(runner, run, runtime, started, parallel):
    deadline = time.monotonic() + 210
    ledger = None
    while time.monotonic() < deadline:
        if runner.poll() is not None:
            raise RuntimeError("runner exited before interruption")
        if ledger is None and (run / "spec.json").is_file():
            seed = json.loads((run / "spec.json").read_text())["run_identity_seed"]
            ledger = runtime / seed / "launches.jsonl"
        if ledger is not None:
            calls = use_ids(run)
            events = rows(ledger)
            if (events and events[-1]["state"] == "RELEASED" and events[-1]["role"] == "payload"
                    and calls.get(events[-1]["call"]) == "slow_reader"
                    and any(r["event"] == "checkpoint_saved" for r in rows(run / "checkpoints/events.jsonl"))):
                break
        time.sleep(0.05)
    else:
        raise RuntimeError("no active payload and checkpoint")
    if parallel:
        # A complete independent call must fit inside the slow guest's lifetime.
        from kernel_mutate_policy import MutationPolicy
        from kernel_mutate_records import Journal
        from kernel_mutate_runtime import MutationRuntime
        from kernel_tool_tape import configure_replay

        other = run.parent / "parallel"
        other.mkdir()
        configure_replay(other, active=False)
        scratch = other / "rt"
        scratch.mkdir()
        (other / "sample.txt").write_text("different")
        unit = MutationRuntime(level="prebuilt", run_dir=other, repo=other, journal=Journal(other),
                               policy=MutationPolicy(level="prebuilt"), runtime_root=scratch)
        try:
            reply = unit.dispatch(step("use", "file_facts", {
                "input": {"input_id": "in0"}, "inputs": ["sample.txt"]})["arguments"], "parallel")
            if not reply.startswith("[untrusted ") or json.loads(reply.split("\n", 1)[1])["size_bytes"] != 9:
                raise RuntimeError("concurrent reader failed: " + reply[:180])
        finally:
            unit.close()
        if scratch.exists():
            raise RuntimeError("second runtime remained")
        print("verified concurrent file_facts in a separate runtime", flush=True)
    else:
        time.sleep(0.5)
    identity = engine_identity(runner, run, started)
    if rows(ledger)[-1] != events[-1]:
        raise RuntimeError("slow guest no longer active")
    _interrupt_engine(run, identity, deadline)
    if runner.wait(timeout=60) == 0:
        raise RuntimeError("interrupted run unexpectedly succeeded")
    print("verified engine termination during payload", flush=True)


def _interrupt_engine(run, identity, deadline):
    signal_run_verified(run, identity.pid, identity, signal.SIGKILL, deadline=deadline, what="Mac mutation check")


def _cleanup_runner(run, runner):
    if runner.poll() is None:
        # Failure-only teardown can precede the first save. The planned interrupt above requires one.
        try:
            signal_run_owned(run, runner, signal.SIGTERM, deadline=time.monotonic(),
                             what="Mac mutation check cleanup", require_checkpoint_saved=False)
        except ProcessLookupError:
            # The held child exited between the poll and the ownership check.
            pass
        runner.wait(timeout=30)


def verify(root, parallel):
    repo = root / "repo"
    repo.mkdir()
    (repo / "reader.mjs").write_text("export const size = 0;\n")
    (repo / "reader.test.mjs").write_text('import assert from "node:assert/strict";\n'
                                          'import {size} from "./reader.mjs";\nassert.equal(size, 13);\n')
    (repo / "sample.txt").write_text("first\nsecond\n")
    run = root / "run"
    home = root / "home"
    runtime = home / "rt/mutations"
    environment = {key: os.environ[key] for key in ("PATH", "HOME", "TMPDIR") if key in os.environ}
    environment["STATEFRAME_HOME"] = str(home)
    script = scenario()
    server = serve(script)
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    cli = [sys.executable, "-I", "-m", "stateframe"]
    command = [*cli, "run", "--repo", str(repo), "--run-dir", str(run), "--endpoint", endpoint,
               "--model", "scripted", "--profile", "r2hc3", "--mutations", "authored",
               "--runner-kind", "generic", "--shell", "off",
               "--test-command", "node --test reader.test.mjs", "--protect-tests", "all",
               "--edit", "reader.mjs", "--max-turns", "12",
               "--task", "Use file_facts on sample.txt, create and use slow_reader, then export size in reader.mjs."]
    try:
        with (root / "runner.log").open("x") as log:
            started = time.time()
            runner = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
            try:
                interrupt(runner, run, runtime, started, parallel)
            finally:
                _cleanup_runner(run, runner)
        with (root / "resume.log").open("x") as log:
            resumed_at = time.monotonic()
            subprocess.run([*cli, "resume", str(run), "--endpoint", endpoint, "--keep-checkpoints"],
                           env=environment, stdout=log, stderr=subprocess.STDOUT, timeout=180, check=True)
        elapsed = json.loads((run / "engine-result.json").read_bytes())["seconds"]
        if not 0 <= elapsed <= time.monotonic() - resumed_at + 1:
            raise RuntimeError("invalid resumed attempt duration")
        script.assert_consumed()
        summary = json.loads((run / "summary.json").read_bytes())
        if summary["tests_before"]["exit_code"] == 0 or summary["tests_after"]["exit_code"] != 0:
            raise RuntimeError("post-resume change did not pass the original failing check")
        restored = [r for r in rows(run / "checkpoints/events.jsonl") if r["event"] == "checkpoint_restored"]
        calls = use_ids(run)
        if len(restored) != 1 or sorted(calls.values()) != ["file_facts", "slow_reader"]:
            raise RuntimeError("missing checkpoint or duplicate call")
        receipt = summary["resume"]
        if (not receipt["faithful"] or receipt.get("restored_exchanges") != restored[0]["sends"]
                or receipt["recorded_exchanges"] != restored[0]["sends"] + receipt["replayed"]
                or receipt["replayed"] < 1):
            raise RuntimeError("checkpoint and replay counts disagree")
        journal = rows(run / "mutations/journal.jsonl")
        for call, name in calls.items():
            kinds = [row["kind"] for row in journal if row.get("call") == call]
            expected = "TERMINAL" if name == "file_facts" else "INTERRUPTED"
            if kinds.count("ADMISSION") != 1 or [k for k in kinds if k in ("TERMINAL", "INTERRUPTED")] != [expected]:
                raise RuntimeError(f"{name} was lost or repeated")
        if any(runtime.iterdir()):
            raise RuntimeError("unresolved runtime")
        print("verified checkpoint restore, one completed call, one interruption and no remaining runtime")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parallel", action="store_true", help="exercise a second run while the first is active")
    options = parser.parse_args()
    if sys.platform != "darwin" or (options.parallel and _capacity() < 2):
        raise SystemExit("requires a Mac with capacity for the requested guest count")
    directory = Path(tempfile.mkdtemp(prefix="sf-mac-resume-")).resolve()
    print("private evidence directory", directory, flush=True)
    verify(directory, options.parallel)
