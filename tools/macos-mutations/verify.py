"""Exercise authored edits locally, or opt in to an example.com fetch with --web."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
import uuid

import stateframe

# Mirror the standalone engine child, including its absolute sibling imports.
sys.path.insert(0, str(Path(stateframe.__file__).resolve().parent / "engine"))
from kernel_mutate_edits import EditConflict, MutationEdits
from kernel_mutate_policy import MutationPolicy
from kernel_mutate_records import Journal
from kernel_mutate_runtime import MutationRuntime
from kernel_mutate_qualify import qualify
from kernel_tool_tape import configure_replay


def exercise(root):
    configure_replay(root, active=False)
    repo = root / "workspace"
    repo.mkdir()
    (repo / "sample.bin").write_bytes(b"abc")
    scratch = root / "runtime"
    scratch.mkdir()
    runtime = MutationRuntime(level="authored", run_dir=root, repo=repo, journal=Journal(root),
                              policy=MutationPolicy(level="authored", read_globs=("sample.bin",),
                                                    write_globs=("note.txt", "NOTE.txt")),
                              runtime_root=scratch, protected_paths={"tests/check.py"})

    def invoke(op, args, unit=""):
        fields = {"op": op, "args": json.dumps(args)}
        if unit:
            fields["id"] = unit
        response = runtime.dispatch(fields, "mc" + uuid.uuid4().hex)
        print(op, response[:350])
        if response.startswith("REFUSED"):
            raise RuntimeError("mutation was refused")
        return response

    try:
        invoke("enter", {"goal": "count bytes", "inputs": ["sample.bin"]}, "byte_counter")
        invoke("submit", {"code": "def handle(input, ctx):\n"
                                  "    return {'bytes':len(ctx.input_bytes(input['input_id']))}\n",
                          "expect": {"bytes": 3}})
        observation = invoke("use", {"input": {"input_id": "in0"}, "inputs": ["sample.bin"]}, "byte_counter")
        if json.loads(observation.split("\n", 1)[1]) != {"bytes": 3}:
            raise RuntimeError("unexpected byte count")
        invoke("enter", {"goal": "write a note", "needs": {"writes": True}}, "write_note")
        invoke("submit", {"code": "def handle(input, ctx):\n"
                                  "    if 'path' in input:\n"
                                  "        ctx.propose_edit('create', input['path'], 'original')\n"
                                  "    return {'ok': True}\n", "expect": {"ok": True}})
        for path in ("blocked.txt", "note.txt"):
            call = "mc" + uuid.uuid4().hex
            message = runtime.dispatch({"op": "use", "id": "write_note",
                                        "args": json.dumps({"input": {"path": path}})}, call)
            if path == "blocked.txt":
                if not message.startswith("REFUSED") or (repo / path).exists():
                    raise RuntimeError("out-of-scope write was not refused")
            elif runtime.edit_state(call) != "COMMITTED" or (repo / path).read_text() != "original":
                raise RuntimeError("authorized write failed: " + message[:200])
            print("verified write scope", path)
        edits = MutationEdits(runtime)
        note = repo / "note.txt"
        for op, content in (("replace", "changed"), ("delete", None)):
            digest = hashlib.sha256(note.read_bytes()).hexdigest() if note.exists() else None
            proposal = {"op": op, "path": "note.txt", "base_sha256": digest, "text": content}
            if op == "replace":
                try:
                    edits.stage("alias", [dict(proposal, path="NOTE.txt")])
                except EditConflict:
                    pass
                else:
                    raise RuntimeError("noncanonical edit admitted")
            staged = edits.stage("mc" + uuid.uuid4().hex, [proposal])
            if not edits.commit(staged, cleanup_ok=True).committed:
                raise RuntimeError("edit was not committed")
            if (note.read_text() if note.exists() else None) != content:
                raise RuntimeError("wrong edit result")
            print("verified", op)
    finally:
        runtime.close()
    if scratch.exists():
        raise RuntimeError("runtime cleanup did not complete")
    print("verified runtime cleanup")


def benchmark(root):
    """Time complete calls and the physical launches charged to each call."""
    configure_replay(root, active=False)
    repo = root / "workspace"
    repo.mkdir()
    (repo / "sample.txt").write_bytes(b"hello\nworld\n")
    scratch = root / "runtime"
    scratch.mkdir()
    journal = Journal(root)
    policy = MutationPolicy(level="prebuilt", read_globs=("sample.txt",))
    runtime = MutationRuntime(level=policy.level, run_dir=root, repo=repo, journal=journal,
                              policy=policy, runtime_root=scratch)
    try:
        args = json.dumps({"input": {"input_id": "in0"}, "inputs": ["sample.txt"]})
        for index in range(3):
            offset = len(journal.events())
            started = time.monotonic()
            reply = runtime.dispatch({"op": "use", "id": "file_facts", "args": args}, f"sample{index}")
            elapsed = time.monotonic() - started
            if (not reply.startswith("[untrusted mutation observation ")
                    or json.loads(reply.split("\n", 1)[1])["size_bytes"] != 12):
                raise RuntimeError("file_facts failed: " + reply[:160])
            records = journal.events()[offset:]
            launches = [round(row["amount"], 3) for row in records
                        if row["kind"] == "BUDGET_SETTLE" and row["id"].endswith(":payload_wall_s")]
            if not launches or not any(row["kind"] == "CLEANUP_VERIFIED" for row in records):
                raise RuntimeError("missing launch evidence")
            print(json.dumps({"call": index + 1, "elapsed_s": round(elapsed, 3), "launch_s": launches}), flush=True)
    finally:
        runtime.close()
    if scratch.exists():
        raise RuntimeError("benchmark runtime cleanup did not complete")


def exercise_web(root):
    """Exercise real broker handoff and denial with a fixed public destination."""
    configure_replay(root, active=False)
    repo = root / "workspace"
    repo.mkdir()
    scratch = root / "runtime"
    scratch.mkdir()
    journal = Journal(root)
    runtime = MutationRuntime(level="prebuilt", run_dir=root, repo=repo, journal=journal,
                              policy=MutationPolicy(level="prebuilt", network="public-web",
                                                    domains=("example.com",)), runtime_root=scratch)
    try:
        for call, host in (("denied", "example.invalid"), ("allowed", "example.com")):
            fields = {"op": "use", "id": "html_extract",
                      "args": json.dumps({"input": {"url": f"https://{host}/"}})}
            observation = runtime.dispatch(fields, call)
            if not observation.startswith("[untrusted mutation observation "):
                raise RuntimeError("html_extract failed: " + observation[:160])
            result = json.loads(observation.split("\n", 1)[1])
            records = [row for row in journal.events() if row.get("call") == call]
            fetches = [row for row in records if row["kind"] == "BROKER_COMPLETE"]
            if len(fetches) != 1 or sum(r["kind"] == "BROKER_INTENT" for r in records) != 1:
                raise RuntimeError("missing or duplicate broker evidence")
            fetch = fetches[0]
            if call == "denied":
                if fetch["error"] != "domain_not_allowed" or fetch["bytes"] or result["error"] != "fetch_error":
                    raise RuntimeError("domain restriction did not hold")
            elif (fetch["status"] != 200 or not fetch["bytes"] or result["error"]
                  or result["title"] != "Example Domain" or "documentation" not in result["text"]
                  or not isinstance(result["links"], list)):
                print("status", fetch["status"], "bytes", fetch["bytes"], "error", fetch["error"], result["error"])
                raise RuntimeError("public HTML did not match the example.com fixture")
            print("verified", host, fetch["error"] or fetch["status"], fetch["bytes"], "bytes")
    finally:
        runtime.close()
    if scratch.exists():
        raise RuntimeError("web runtime cleanup did not complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--web", action="store_true", help="fetch https://example.com/ with html_extract")
    modes.add_argument("--benchmark", action="store_true", help="time three file_facts calls in fresh guests")
    options = parser.parse_args()
    if sys.platform != "darwin" or not qualify(Path.home() / ".stateframe").ok:
        raise SystemExit("Run stateframe mutations selftest on the Mac first")
    with tempfile.TemporaryDirectory() as temporary:
        run = benchmark if options.benchmark else exercise_web if options.web else exercise
        run(Path(temporary).resolve())
