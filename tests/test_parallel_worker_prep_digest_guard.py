import inspect
import json
import shutil
import subprocess
from pathlib import Path
from urllib.request import urlopen

import pytest

from tests import test_parallel_worker_prep as parity
from tests.test_parallel_worker_prep import _assert_wire_bytes

_OFF_REQUEST = (
    Path(__file__).resolve().parent
    / "fixtures/parallel/off_wire_main_b520a637/0001.request.json"
)


def test_identical_off_request_replay_passes_digest_guard():
    expected = _OFF_REQUEST.read_bytes()

    _assert_wire_bytes(expected, expected, send=1, name="initial")


def test_off_request_content_change_fails_digest_guard():
    expected = _OFF_REQUEST.read_bytes()
    changed = expected.replace(b"Fix the pricing code", b"Fix the pricing task", 1)

    assert changed != expected
    with pytest.raises(AssertionError, match="first differing byte"):
        _assert_wire_bytes(expected, changed, send=1, name="initial")


@pytest.mark.parametrize(
    ("original", "changed"),
    [
        ('Preserve {"edit_receipt":"0123456789abcdef0123"} verbatim.',
         'Preserve {"edit_receipt":"fedcba9876543210fedc"} verbatim.'),
        ("Preserve `exit 0 | 1.28s | standard` verbatim.",
         "Preserve `exit 0 | 0.64s | standard` verbatim."),
    ],
    ids=["task-receipt-literal", "task-duration-literal"],
)
def test_release_comparison_rejects_off_task_changes(tmp_path, original, changed):
    baseline, candidate = (tmp_path / name for name in ("baseline", "candidate"))
    for run, task in ((baseline, original), (candidate, changed)):
        wire = run / "wire"
        wire.mkdir(parents=True)
        (wire / "0001.request.json").write_text(json.dumps({
            "messages": [{"role": "user", "content": task}],
        }))

    with pytest.raises(AssertionError, match=r"component messages\[0\]\.content"):
        parity._assert_wire_parity(baseline, "http://127.0.0.1:30001/v1",
                                   candidate, "http://127.0.0.1:30002/v1")


def test_off_grep_does_not_suggest_a_definition_deleted_before_first_lookup(tmp_path, monkeypatch):
    from kernel_bolt import KernelBolt

    assert "eager_symbols" not in inspect.signature(KernelBolt).parameters

    monkeypatch.setenv("KERNEL_INTERVENTIONS", "1")
    monkeypatch.setenv("STATEFRAME_WORKSPACE_OBJECTS", "off")
    monkeypatch.setenv("STATEFRAME_TURN_REPO_INTEL", "off")
    monkeypatch.setenv("STATEFRAME_TURN_INDEXED_READS", "off")
    monkeypatch.setenv("STATEFRAME_REPEAT_GATE", "on")
    source = tmp_path / "answer.py"
    source.write_text("def removed(): pass\n")
    bolt = KernelBolt(tmp_path, "", "lookup")
    assert bolt.trace[0] == {
        "cylinder": "liveness", "event": "ORGAN_DISARMED",
        "detail": "organ=bolt.symbol status=deferred until first unresolved grep", "turn": None,
    }
    source.write_text("def replacement(): pass\n")

    assert bolt.observe("grep removed", "(no matches)") == "(no matches)"
    assert "`replacement` EXISTS" in bolt.observe("grep replacement", "(no matches)")


def test_historical_off_comparison_uses_the_release_profile_on_both_sides(tmp_path, monkeypatch):
    from stateframe import profiles

    # Plant a change outside the cache switches that the historical wire case pins.
    switch = "STATEFRAME_REPEAT_GATE"
    shipped = json.loads((profiles.HERE / "r2hc3.json").read_text())
    assert shipped["switches"][switch] == "on"
    shipped["switches"][switch] = "off"
    candidate_profiles = tmp_path / "candidate-profiles"
    candidate_profiles.mkdir()
    (candidate_profiles / "r2hc3.json").write_text(json.dumps(shipped))
    monkeypatch.setattr(profiles, "HERE", candidate_profiles)
    shipped_control = parity._write_off_cache_profile(candidate_profiles)
    assert profiles.load(str(shipped_control))[switch] == "off"

    class HistoricalProfileChecked(Exception):
        pass

    def check_selected_profile(_python, _script, _repo, run, *, parallel_off, profile, **_kwargs):
        assert Path(profile) == tmp_path / "r2hc3-off.json"
        assert profiles.load(profile)[switch] == "on"
        if run.name == "new-run":
            assert parallel_off
            raise HistoricalProfileChecked
        assert not parallel_off
        return run, "http://127.0.0.1:30001/v1"

    isolate_release_test(monkeypatch, check_selected_profile)

    with pytest.raises(HistoricalProfileChecked):
        parity.test_default_parallel_off_wire_and_public_artifacts_match_merged_main(tmp_path)


def isolate_release_test(monkeypatch, run_engine):
    original_run = subprocess.run

    def arrange_release(root, release):
        examples = release / "examples"
        shutil.copytree(root / "examples/discount_bug", examples / "discount_bug")
        shutil.copy2(root / "examples/discount_bug.script.json", examples)
        profile = release / "src/stateframe/profiles/r2hc3.json"
        profile.parent.mkdir(parents=True)
        profile.write_text(json.dumps({
            "schema": "stateframe-product-profile/1",
            "switches": {"PYTHONHASHSEED": "0", "STATEFRAME_REPEAT_GATE": "on"},
        }))
        record = release / "src/stateframe/engine/ENGINE_SOURCE.json"
        record.parent.mkdir()
        record.write_text(json.dumps({"source_hash": "1" * 64, "shipped_hash": "2" * 64}))

    def setup(command, **kwargs):
        if command[1:3] == ["-m", "venv"]:
            return subprocess.CompletedProcess(command, 0, "", "")
        return original_run(command, **kwargs)

    # The synthetic released runs below carry none of the real intended-change sites, so the
    # commit-cited rows (which must each match the real released wire) would fire first and mask
    # the guard under test. The rows themselves are pinned by their own tests in that module.
    monkeypatch.setattr(parity, "_INTENDED_WIRE_CHANGES", ())
    monkeypatch.setattr(parity, "_INTENDED_SPEC_CHANGES", ())
    monkeypatch.setattr(parity, "_archive_off_release", arrange_release)
    monkeypatch.setattr(subprocess, "run", setup)
    monkeypatch.setattr(parity, "_install_release_package", lambda *_args: None)
    monkeypatch.setattr(parity, "_directory_effect_record", lambda *_args: {
        "exit_code": 0,
        "post_manifest_digest": "stable",
        "observation": "files changed by this command: created: generated",
    })
    monkeypatch.setattr(parity, "_read_child_environment",
                        lambda *_args, **_kwargs: {"PYTHONHASHSEED": "0"})
    monkeypatch.setattr(parity, "_run_scripted_engine", run_engine)


def test_release_parity_checks_wire_before_reading_artifacts(tmp_path, monkeypatch):
    def write_wire(_python, _script, _repo, run, **_kwargs):
        task = "Changed task" if run.name == "new-run" else "Original task"
        (run / "wire").mkdir(parents=True)
        (run / "wire/0001.request.json").write_text(json.dumps({
            "messages": [{"role": "user", "content": task}],
        }))
        return run, "http://127.0.0.1:30001/v1"

    isolate_release_test(monkeypatch, write_wire)

    with pytest.raises(AssertionError, match=r"component messages\[0\]\.content") as error:
        parity.test_default_parallel_off_wire_and_public_artifacts_match_merged_main(tmp_path)
    assert "component messages[0].content" in str(error.value)


def test_default_off_comparison_detects_changed_profile_provenance(tmp_path, monkeypatch):
    root = Path(parity.__file__).resolve().parents[1]

    def write_run(_python, _script, _repo, run, *, profile, endpoint, env_overrides=None, **_kwargs):
        candidate = run.name == "new-run"
        (run / "wire").mkdir(parents=True)
        (run / "wire/0001.request.json").write_text('{"messages":[]}')
        origin = endpoint.removesuffix("/v1")
        capability = {"dialect": "llama.cpp", "props_status": 200}
        environment = {"PYTHONHASHSEED": "0"}
        sources = {"PYTHONHASHSEED": f"profile:{profile}"}
        if candidate:
            defaults = {
                "STATEFRAME_A9_BYTE_WALL_RECOVERY": "off",
                "STATEFRAME_BYTE_WALL_DEGRADE": "off",
            }
            overrides = env_overrides or {}
            environment.update({**defaults, **overrides})
            sources.update(dict.fromkeys(defaults, "runner:default-off"))
            sources.update({key: f"ambient:{key}" for key in overrides})
            with urlopen(f"{origin}/props", timeout=15) as response:
                capability["context_tokens"] = json.load(response)["default_generation_settings"]["n_ctx"]
            sources["PYTHONHASHSEED"] = "profile:r2hc3"
        spec = {
            "profile": profile,
            "engine_source": parity._expected_build_metadata(root if candidate else tmp_path / "main-base"),
            "environment": environment,
            "environment_sources": sources,
            "provider_capabilities": {origin: capability},
        }
        (run / "spec.json").write_text(json.dumps(spec))
        return run, endpoint

    isolate_release_test(monkeypatch, write_run)

    with pytest.raises(AssertionError, match=r"default-off run spec values differ at environment_sources\.PYTHONHASHSEED"):
        parity.test_default_parallel_off_wire_and_public_artifacts_match_merged_main(tmp_path)


def test_default_off_spec_rejects_capabilities_bound_to_the_wrong_loopback_port(tmp_path):
    capability = {"dialect": "llama.cpp", "props_status": 200}
    released = {"provider_capabilities": {"http://127.0.0.1:30001": capability}}
    candidate = {"provider_capabilities": {"http://127.0.0.1:39999": capability}}

    with pytest.raises(AssertionError, match="default-off run spec values differ"):
        parity._assert_default_off_spec_parity(
            released, candidate, tmp_path / "released", "http://127.0.0.1:30001/v1",
            tmp_path / "candidate", "http://127.0.0.1:30002/v1",
        )


def test_default_off_result_rejects_a_corrupt_delivery_manifest_digest(tmp_path):
    from kernel_delivery_manifest import build_manifest

    manifest = build_manifest(phase="submitted", files_changed=[], claims=[], receipts=[],
                              open_items=[], payload={})
    corrupt = {**manifest, "manifest_id": "sha256:" + "0" * 64}
    assert manifest["manifest_id"] != corrupt["manifest_id"]
    released = {"result": {"delivery_manifest": manifest}, "seconds": 0.5, "exit_status": 0}
    candidate = {**released, "result": {"delivery_manifest": corrupt}}

    parity._assert_default_off_result_parity(
        released, released, tmp_path / "released", "http://127.0.0.1:30001/v1",
        tmp_path / "candidate", "http://127.0.0.1:30002/v1",
    )
    with pytest.raises(AssertionError, match="invalid delivery manifest digest"):
        parity._assert_default_off_result_parity(
            released, candidate, tmp_path / "released", "http://127.0.0.1:30001/v1",
            tmp_path / "candidate", "http://127.0.0.1:30002/v1",
        )
    with pytest.raises(AssertionError, match="invalid delivery manifest digest"):
        parity._assert_default_off_result_parity(
            candidate, candidate, tmp_path / "released", "http://127.0.0.1:30001/v1",
            tmp_path / "candidate", "http://127.0.0.1:30002/v1",
        )


def test_default_off_result_rejects_a_corrupt_reference_delivery_manifest_digest(tmp_path):
    from kernel_delivery_manifest import build_manifest

    valid = build_manifest(phase="submitted", files_changed=[], claims=[], receipts=[],
                           open_items=[], payload={})
    corrupt = {**valid, "manifest_id": "sha256:" + "0" * 64}
    released = {"result": {"delivery_manifest": corrupt}, "seconds": 0.5, "exit_status": 0}
    candidate = {"result": {"delivery_manifest": valid}, "seconds": 0.5, "exit_status": 0}

    with pytest.raises(AssertionError, match="invalid delivery manifest digest"):
        parity._assert_default_off_result_parity(
            released, candidate, tmp_path / "released", "http://127.0.0.1:30001/v1",
            tmp_path / "candidate", "http://127.0.0.1:30002/v1",
        )


def test_default_off_result_bytes_rejects_a_corrupt_reference_delivery_manifest_digest():
    from kernel_delivery_manifest import build_manifest

    valid = build_manifest(phase="submitted", files_changed=[], claims=[], receipts=[],
                           open_items=[], payload={})
    corrupt = {**valid, "manifest_id": "sha256:" + "0" * 64}
    released = {"result": {"delivery_manifest": corrupt}, "seconds": 0.5, "exit_status": 0}
    candidate = {"result": {"delivery_manifest": valid}, "seconds": 0.5, "exit_status": 0}

    with pytest.raises(AssertionError, match="invalid delivery manifest digest"):
        parity._assert_default_off_result_bytes_parity(
            json.dumps(released, separators=(",", ":")).encode(),
            json.dumps(candidate, separators=(",", ":")).encode(),
        )
