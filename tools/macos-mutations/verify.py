"""Exercise authored mutations and APFS edits on disposable local files."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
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


if __name__ == "__main__":
    if sys.platform != "darwin" or not qualify(Path.home() / ".stateframe").ok:
        raise SystemExit("Run stateframe mutations selftest on the Mac first")
    with tempfile.TemporaryDirectory() as temporary:
        exercise(Path(temporary).resolve())
