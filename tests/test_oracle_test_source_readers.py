"""Unit coverage for the grading, worker, and public test source boundaries."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from build_tasks import swebench_adapter as adapter
import check_selection
from kernel_boundary_checks import public_material_from_row
from kernel_conclusion_cache import premise_context
from kernel_findings import _source_texts
from kernel_frame_clarity import bootstrap_message
from kernel_information_policy import InformationPolicy
from kernel_obligations import compile_obligation_graph
from kernel_oracle_grounding import public_material
from kernel_probe_gate import ProbeGate
from kernel_public_evidence import public_test_sources
from kernel_public_probe import public_bundle
from kernel_public_review import PublicReview
import kernel_stateframe_runtime as runtime_module
from kernel_stateframe_runtime import StateFrameRuntime
from probes import react_repair
from stateframe.task_row import build_row
from task_manifest import load_task_manifest


TEST_PATH = "tests/test_candidate.py"
ORACLE_NAME = "test_oracle_78ade260"
ORACLE_SOURCE = f"def {ORACLE_NAME}():\n    assert True\n"
PUBLIC_SOURCE = "def test_public_example():\n    assert True\n"
PRIVATE_ROW = {
    "source_dataset": "external",
    "base_commit": "a" * 40,
    "test_path": TEST_PATH,
    "test_src": ORACLE_SOURCE,
    "oracle_test_src": ORACLE_SOURCE,
    "test_source": ORACLE_SOURCE,
    "public_test_src": ORACLE_SOURCE,
}


@pytest.fixture(params=["unmarked", "false", "string", "legacy", "canonical"])
def inline_source(request):
    row = dict(PRIVATE_ROW)
    expected = None
    if request.param in {"false", "string"}:
        row["test_src_public"] = False if request.param == "false" else "true"
    elif request.param == "legacy":
        row.update(test_src=PUBLIC_SOURCE, test_src_public=True)
        expected = PUBLIC_SOURCE
    elif request.param == "canonical":
        row["public_test_source"] = PUBLIC_SOURCE
        expected = PUBLIC_SOURCE
    return row, expected


def test_public_test_sources_requires_provenance(inline_source):
    row, expected = inline_source
    assert public_test_sources(row) == ({TEST_PATH: expected} if expected else {})


def test_declared_tests_are_public_independently_of_inline_source():
    row = {**PRIVATE_ROW, "public_tests": {TEST_PATH: PUBLIC_SOURCE}}
    assert public_test_sources(row) == {TEST_PATH: PUBLIC_SOURCE}
    assert public_material_from_row(row)[2] == {TEST_PATH: PUBLIC_SOURCE}
    assert _source_texts(row) == [PUBLIC_SOURCE]


@pytest.mark.parametrize("provenance", [{}, {"test_src_public": True}, {"source_dataset": ""}])
def test_build_reader_boundaries_only_promote_public_sources(provenance):
    row = {
        **PRIVATE_ROW,
        "repo": "build",
        "fn": "_candidate",
        "rel": "candidate.py",
        "parent_src": "VALUE = 1",
        "msg": "Fix candidate.py",
        **provenance,
    }
    is_public = bool(provenance.get("test_src_public") is True or provenance.get("source_dataset") == "")
    if is_public:
        row.pop("oracle_test_src")
        row["test_src"] = PUBLIC_SOURCE

    manifest_tests = load_task_manifest(row).agent_payload()["public_tests"]
    review = PublicReview(SimpleNamespace())
    review._public_probe_row = row
    graph = compile_obligation_graph(row, include_units=False)
    if is_public:
        assert manifest_tests[0]["source"] == PUBLIC_SOURCE
        assert public_bundle(row)["existing_public_tests"] == PUBLIC_SOURCE
        assert PUBLIC_SOURCE in review._public_test_material().values()
        assert any("test_public_example" in item.key for item in graph.obligations)
    else:
        assert manifest_tests == []
        with pytest.raises(ValueError, match="explicit public"):
            public_bundle(row)
        assert review._public_test_material() == {}
        assert not graph.obligations


def test_probe_gate_frame_only_accepts_public_test_source(inline_source):
    row, expected = inline_source
    gate = ProbeGate.from_frame({"task_row": row})
    assert gate.public_test_source == expected


def test_grounding_filters_inline_sources_in_nested_evidence(inline_source):
    row, expected = inline_source
    source = {key: value for key, value in row.items()
              if key in {"test_src", "test_src_public", "oracle_test_src", "public_test_source"}}
    source["sources"] = [source]
    ticket, material = public_material(ticket=source, sources={"sources": [source]})
    assert ORACLE_NAME not in ticket
    assert ORACLE_NAME not in material
    assert ("test_public_example" in ticket) is (expected is not None)
    assert ("test_public_example" in material) is (expected is not None)


def test_bootstrap_only_renders_public_test_source(inline_source):
    row, expected = inline_source
    result = bootstrap_message(row, path="pkg/candidate.py", source="", frame={})
    assert ORACLE_NAME not in result
    assert ("PUBLIC_TEST_SOURCE:" in result) == bool(expected)
    if expected:
        assert expected.strip() in result


@pytest.mark.parametrize("container", [None, "kernel_findings", "findings_input", "row", "task_row"])
def test_findings_source_reader_requires_provenance(inline_source, container):
    row, expected = inline_source
    assert _source_texts({container: row} if container else row) == (
        [expected] if expected else [])


def test_runtime_findings_copy_labels_only_public_source(inline_source):
    row, expected = inline_source
    receiver = SimpleNamespace(step_ledger=None, test_receipts=[{"result": "pass"}])
    findings = StateFrameRuntime._working_view_findings(receiver, {**row, "msg": "Ticket"})
    assert findings.pop("test_outcomes") == [{"result": "pass"}]
    assert findings.pop("msg") == "Ticket"
    assert findings == ({"public_test_source": expected} if expected else {})


def test_boundary_compiler_reads_only_public_test_source(inline_source):
    row, expected = inline_source
    assert public_material_from_row(row)[2] == ({TEST_PATH: expected} if expected else {})


def test_conclusion_premise_ignores_private_source(inline_source):
    row, expected = inline_source
    owner = SimpleNamespace(task_row=row, f2p_ids=[TEST_PATH])
    result = premise_context(SimpleNamespace(owner=owner))
    owner.task_row = {"public_test_source": expected}
    assert result == premise_context(SimpleNamespace(owner=owner))


def test_candidate_and_verification_digests_use_only_public_source(
    monkeypatch, tmp_path, inline_source,
):
    row, expected = inline_source
    calls = []
    original_digest = runtime_module.digest

    def capture(document):
        calls.append(document)
        return original_digest(document)

    monkeypatch.setattr(runtime_module, "digest", capture)
    runtime = SimpleNamespace(
        owner=SimpleNamespace(root=tmp_path, task_row=row, f2p_ids=[]),
        disposition_v2=True, progress_guard=False, test_receipts=[], binding=lambda: {},
        journal=SimpleNamespace(emit=lambda *_args, **_kwargs: None),
    )
    StateFrameRuntime._v2_candidate_key(runtime)
    StateFrameRuntime.redundant_verification(runtime, "")
    assert [call["public_tests"] for call in calls if "public_tests" in call] == [
        {"public_test_source": expected} if expected else {},
    ] * 2


def test_runtime_assessment_context_requires_provenance(inline_source):
    row, expected = inline_source
    runtime = SimpleNamespace(
        owner=SimpleNamespace(task_row=row),
        _starter_conflict_ticket=lambda: "",
    )
    assert StateFrameRuntime._oracle_assessment_context(runtime)["sources"] == expected
    runtime.owner.task_row = {}
    bundle = SimpleNamespace(provenance=row)
    assert StateFrameRuntime._oracle_assessment_context(runtime, bundle)["sources"] == expected


def test_host_bundle_does_not_read_runner_path_as_public(monkeypatch, tmp_path, inline_source):
    import kernel_obligation_assess

    row, expected = inline_source
    path = tmp_path / TEST_PATH
    path.parent.mkdir()
    path.write_text(ORACLE_SOURCE, encoding="utf-8")
    captured = []
    static = SimpleNamespace(path="check_bundle")

    def augment(bundle, root, *, public_test_source, journal):
        captured.append(public_test_source)
        return bundle

    monkeypatch.setattr(kernel_obligation_assess, "load_check_bundle", lambda *a, **kw: static)
    monkeypatch.setattr(kernel_obligation_assess, "augment_input_preservation_bundle", augment)
    runtime = SimpleNamespace(
        owner=SimpleNamespace(root=tmp_path, task_row=row, task_id="task"),
        journal=object(), stateframe_host_closure_mode="on", stateframe_static_bundles_mode="on",
        _journal_host_bundle_source=lambda *_args: None,
    )
    assert StateFrameRuntime._host_check_bundle(runtime) is static
    assert captured == [expected]


def test_probe_gate_bootstrap_and_refresh_verify_source_provenance(
    tmp_path, monkeypatch, isolated_pilot_context,
):
    monkeypatch.setenv("KERNEL_INTERVENTIONS", "0")
    monkeypatch.setenv("STATEFRAME_PROBE_GATE", "on")
    owner = SimpleNamespace(root=tmp_path, task_row=dict(PRIVATE_ROW), task_id="task")
    runtime = StateFrameRuntime(
        owner, output=tmp_path / "journal", target=None, model="scripted",
        tools=[], temperature=0, source_resolver=lambda *_args: None,
    )
    assert runtime.probe_gate.public_test_source is None
    runtime._configure_probe_gate({}, "", [])
    assert runtime.probe_gate.public_test_source is None
    owner.task_row.update(test_src=PUBLIC_SOURCE, test_src_public=True)
    runtime._configure_probe_gate({}, "", [])
    assert runtime.probe_gate.public_test_source == PUBLIC_SOURCE


@pytest.mark.parametrize("symptom", ["ON", "OFF"])
def test_worker_projection_drops_oracle_in_both_policy_modes(monkeypatch, symptom):
    monkeypatch.setenv("INITIAL_ORACLE_SYMPTOM", symptom)
    row = {**PRIVATE_ROW, "repo": "build"}
    worker = InformationPolicy(row).worker_row(row)
    assert {"test_src", "oracle_test_src", "public_test_src", "test_source"}.isdisjoint(worker)
    assert row["oracle_test_src"] == ORACLE_SOURCE
    row.update(test_src=PUBLIC_SOURCE, test_src_public=True)
    worker = InformationPolicy(row).worker_row(row)
    assert worker["test_src_public"] is True
    assert worker["test_src"] == PUBLIC_SOURCE
    assert "oracle_test_src" not in worker


def test_strict_row_filter_keeps_only_labeled_legacy_source():
    row = {**PRIVATE_ROW, "test_patch": ORACLE_SOURCE, "FAIL_TO_PASS": [ORACLE_NAME]}
    private = {"test_src", "oracle_test_src", "test_patch", "FAIL_TO_PASS"}
    assert private.isdisjoint(react_repair._strict_worker_task_row(row))
    row.update(test_src=PUBLIC_SOURCE, test_src_public=True)
    assert react_repair._strict_worker_task_row(row)["test_src"] == PUBLIC_SOURCE


def test_legacy_build_spec_is_labeled_and_materialized(tmp_path):
    row = {"repo": "build", "fn": "_candidate", "test_src": PUBLIC_SOURCE}
    worker = InformationPolicy(row).worker_row(row)
    assert worker["test_src_public"] is True
    assert "test_src_public" not in row
    path = react_repair._materialize_build_test(tmp_path, worker, "_candidate")
    assert path == "tests/test_candidate_build.py"
    assert public_test_sources(worker) == {path: PUBLIC_SOURCE}
    assert (tmp_path / path).read_text() == PUBLIC_SOURCE
    assert check_selection.overlay_fix_tests(tmp_path, row) == 1


def test_cli_marks_declared_check_source_public():
    class MemoryWork:
        baseline = {"candidate.py": "VALUE = 1\n", TEST_PATH: PUBLIC_SOURCE}
        large_files = {}

        def text_files(self, wanted=None, large=None):
            return self.baseline

    row = build_row(MemoryWork(), task="Fix candidate.py", checks=[TEST_PATH], protect_tests="off")
    assert row["test_src_public"] is True
    assert row["test_src"] == PUBLIC_SOURCE


@pytest.mark.parametrize("multifile", [False, True])
def test_adapter_runner_reaches_grading_only(tmp_path, monkeypatch, multifile):
    base = tmp_path / "base"
    gold = tmp_path / "gold"
    paths = ["candidate.py", "companion.py"] if multifile else ["candidate.py"]
    patches = []
    for path in paths:
        function = path.removesuffix(".py")
        parent_text = f"def {function}():\n    return 0\n"
        fixed_text = f"def {function}():\n    return 1\n"
        for world, text in ((base, parent_text), (gold, fixed_text)):
            world.mkdir(exist_ok=True)
            (world / path).write_text(text, encoding="utf-8")
        patches.append(
            f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n"
            f"@@ -1,2 +1,2 @@\n def {function}():\n-    return 0\n+    return 1\n"
        )
    test = gold / TEST_PATH
    test.parent.mkdir()
    test.write_text(
        f"from candidate import candidate\n\ndef {ORACLE_NAME}():\n    assert candidate() == 1\n",
        encoding="utf-8",
    )
    instance = adapter.SWEInstance(
        "fixture", "example/project", "b" * 40, "".join(patches),
        "Make candidate return one.", (f"{TEST_PATH}::{ORACLE_NAME}",), (),
    )
    workspace = adapter.MaterializedWorkspace(instance.instance_id, base, gold, paths[0], "cache")
    row = adapter.convert_instance(instance, materializer=SimpleNamespace(materialize=lambda _: workspace))
    assert "test_src" not in row
    assert ORACLE_NAME in row["oracle_test_src"]
    verified = adapter.verify_instance(row, workspace=workspace, python_executable=sys.executable)
    assert verified.parent.returncode != 0
    assert verified.gold.returncode == 0, verified.gold

    monkeypatch.setattr(check_selection, "_swebench_workspace", lambda _: tmp_path)
    worker = InformationPolicy(row).worker_row(row)
    assert public_test_sources(worker) == {}
    assert react_repair._public_check_ids(worker, row.get("fn", "candidate")) == []
    root = tmp_path / "worker"
    react_repair._materialize_external_parent(root, {**worker, "path": paths[0],
                                                    "parent_src": (base / paths[0]).read_text()})
    assert (base / row["test_path"]).is_file()
    assert not (root / row["test_path"]).exists()
    assert check_selection.overlay_fix_tests(root, row) == 1
    checks = check_selection.fail_to_pass_ids(row)
    assert len(checks) == 1
    assert ORACLE_NAME in (root / checks[0].split("::")[0]).read_text()
