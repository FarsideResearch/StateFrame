"""Compare provider request bytes with the releases preceding each opt-out."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from tools.pinned_tree import pinned_tree
from _stateframe_home import isolated_stateframe_home


def _provider_hashes(tree, work, allocator="off", hero_source_evidence=None, profile=None,
                     stable_wire=None):
    driver = '''
import hashlib, json, os, secrets, shutil, sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from stateframe import cli, profiles, runner
from stateframe.scripted_endpoint import Script, serve
from test_request_determinism import EXAMPLES

with pytest.MonkeyPatch.context() as patch:
    if sys.argv[3] == "default":
        patch.delenv("STATEFRAME_WORKING_SET_ALLOCATOR", raising=False)
    else:
        patch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", sys.argv[3])
    patch.setenv("SF_LAB_DETFIX3", "on")
    patch.setenv("STATEFRAME_PROVIDER", "llama.cpp")
    patch.setenv("STATEFRAME_FL_CHECKPOINT_CAPTURE", "off")
    load_profile = profiles.load

    def load_off_profile(name):
        switches = load_profile(sys.argv[4] or name)
        disabled = []
        if sys.argv[3] == "off":
            disabled += ["STATEFRAME_WORKING_SET_STABLE_FIRST", "STATEFRAME_CONSTANT_TOOL_MENU"]
        for switch in disabled:
            if switch in switches:
                switches[switch] = "off"
        return switches

    patch.setattr(profiles, "load", load_off_profile)
    patch.setattr(runner, "secrets", SimpleNamespace(
        token_hex=lambda n: "0123456789abcdef" * 2 if n == 16 else secrets.token_hex(n),
    ))
    runner.test_interpreter.choose = lambda *args, **kwargs: (sys.executable, "parity test interpreter")

    work = Path(sys.argv[1])
    repo, run_dir = work / "repo", work / "run"
    shutil.copytree("examples/discount_bug", repo)
    request_log = work / "provider-requests.jsonl"
    document = json.loads(Path("examples/discount_bug.script.json").read_text())
    script = Script({**document, "request_log": str(request_log)})
    server = serve(script)
    try:
        cli.main([
            "run", "--repo", str(repo), "--task", EXAMPLES["discount_bug"],
            "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
            "--model", "scripted", "--run-dir", str(run_dir), "--test-python", sys.executable,
            # Native checks already use -q. A second -q drops the elapsed-time
            # footer before HERO carries the check output verbatim.
            "--test-env", "PYTEST_ADDOPTS=-q", "--quiet", "--json",
        ])
    finally:
        server.shutdown()
        server.server_close()
    script.assert_consumed()
    assert json.loads((run_dir / "engine-result.json").read_text())["result"]["result"] == "SUBMITTED"
    spec = json.loads((run_dir / "spec.json").read_text())
    stable = os.environ.get("STATEFRAME_STABLE_WIRE")
    if stable is not None:
        assert spec["environment"]["STATEFRAME_STABLE_WIRE"] == stable
    capabilities = spec["provider_capabilities"]
    assert capabilities and all(row["dialect"] == "llama.cpp" for row in capabilities.values())
    arrived = [json.loads(line) for line in request_log.read_text().splitlines()]
    wires = sorted((run_dir / "wire").glob("*.request.json"))
    assert arrived == [json.loads(path.read_bytes()) for path in wires]
    hashes = [json.loads(line)["request_sha256"]
              for line in (run_dir / "sends.jsonl").read_text().splitlines() if line.strip()]
    assert len(hashes) == len(document["steps"])
    assert hashes == [hashlib.sha256(path.read_bytes()).hexdigest() for path in wires]
    Path(sys.argv[2]).write_text(json.dumps(hashes))
'''
    work.mkdir(parents=True, exist_ok=True)
    destination = work / "hashes.json"
    env = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    env["STATEFRAME_HOME"] = isolated_stateframe_home()
    if stable_wire is not None:
        env["STATEFRAME_STABLE_WIRE"] = stable_wire
    if hero_source_evidence is not None:
        env["STATEFRAME_HERO_SOURCE_EVIDENCE"] = hero_source_evidence
    env["PYTHONPATH"] = os.pathsep.join(str(tree / path) for path in
        ("src", "src/stateframe/engine", "tests"))
    try:
        result = subprocess.run(
            [sys.executable, "-c", driver, str(work / "run"), str(destination), allocator,
             str(profile) if profile is not None else ""],
            cwd=tree, env=env, capture_output=True, text=True, timeout=600, check=False)
    except subprocess.TimeoutExpired:
        pytest.fail("provider request parity scenario did not complete", pytrace=False)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    hashes = json.loads(destination.read_text())
    assert hashes
    return hashes


# Each worker sees one immutable checkout per test session. Reuse the measured
# trace across direct-call parity wrappers as well as parametrized comparisons.
_PROVIDER_HASH_CACHE: dict[tuple[Path, Path, str | None], tuple[str, ...]] = {}


def _cached_provider_hashes(tree, tmp_path_factory, profile, *, stable_wire=None):
    tree = tree.resolve()
    key = tree, profile.resolve(), stable_wire
    if key not in _PROVIDER_HASH_CACHE:
        # With the allocator off, the current active profile still enables
        # independent newer features. Replay the predecessor's actual profile.
        current = Path(__file__).resolve().parents[1]
        _PROVIDER_HASH_CACHE[key] = tuple(_provider_hashes(
            tree, tmp_path_factory.mktemp("off-provider-parity"), profile=profile,
            hero_source_evidence="off" if tree == current else None, stable_wire=stable_wire))
    return _PROVIDER_HASH_CACHE[key]


def allocator_off_wires(tmp_path_factory, *, stable_wire=None):
    base = pinned_tree("56af0dc6d6c7b632808070e137b9d95f66db882e", tmp_path_factory)
    current = Path(__file__).resolve().parents[1]
    profile = base / "src/stateframe/profiles/r2hc3.json"
    return (_cached_provider_hashes(base, tmp_path_factory, profile, stable_wire=stable_wire),
            _cached_provider_hashes(current, tmp_path_factory, profile, stable_wire=stable_wire))


def test_off_provider_bytes_match_release_before_allocator(tmp_path, tmp_path_factory):
    release, current = allocator_off_wires(tmp_path_factory)
    assert release and current == release


@pytest.mark.host_sandbox
def test_hero_source_evidence_off_matches_public_release_provider_bytes(tmp_path, tmp_path_factory):
    base = pinned_tree("1955adc4b7c1ee323dbeb42e8f7d03762d0e1f6e", tmp_path_factory)
    current = Path(__file__).resolve().parents[1]
    # Hold the public profile and the allocator constant while isolating the
    # new default. The predecessor predates the HERO switch.
    profile = base / "src/stateframe/profiles/r2hc3.json"
    release_hashes = _provider_hashes(base, tmp_path / "base", allocator="on", profile=profile)
    current_hashes = _provider_hashes(current, tmp_path / "current", allocator="on",
                                      hero_source_evidence="off", profile=profile)
    assert len(release_hashes) == 4
    assert current_hashes == release_hashes


def test_off_parity_direct_callers_share_trace_results(tmp_path, monkeypatch):
    from types import SimpleNamespace
    module = sys.modules[__name__]
    calls = []
    reference = tmp_path / "reference"
    current = Path(__file__).resolve().parents[1]

    def hashes(tree, work, *, profile, hero_source_evidence, stable_wire):
        calls.append((tree, profile, hero_source_evidence, stable_wire))
        return ["trace-sha256"]

    monkeypatch.setattr(module, "_provider_hashes", hashes)
    monkeypatch.setattr(module, "pinned_tree", lambda *_: reference)
    monkeypatch.setattr(module, "_PROVIDER_HASH_CACHE", {}, raising=False)
    factory = SimpleNamespace(mktemp=lambda _: tmp_path)
    for _ in range(2):
        test_off_provider_bytes_match_release_before_allocator(tmp_path, factory)
    assert allocator_off_wires(factory, stable_wire="on") == (("trace-sha256",), ("trace-sha256",))
    profile = reference / "src/stateframe/profiles/r2hc3.json"
    assert calls == [(reference, profile, None, None), (current, profile, "off", None),
                     (reference, profile, None, "on"), (current, profile, "off", "on")]
