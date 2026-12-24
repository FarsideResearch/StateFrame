"""A finish is not reported as verified or saved when its own records disagree."""
import hashlib
from types import SimpleNamespace

from kernel_required_tests import VisibleCases
from stateframe import outcomes

_DIGEST = "sha256:" + "a" * 64
_SEAL = "sha256:" + "b" * 64


def _summary(**overrides):
    summary = {
        "engine_terminal": {"result": "SUBMITTED",
                            "submission": {"stored": True, "seal_id": _SEAL, "artifact_digest": _DIGEST}},
        "child_exit_code": 0, "runner_kind": "pytest", "candidate_captured": True,
        "candidate_sha256": "c" * 64, "candidate_artifact_digest": _DIGEST,
        "files_changed": ["app.py"],
        "tests_after": {"candidate_sha256": "c" * 64, "passed": True, "exit_code": 0,
                        "execution_complete": True},
    }
    summary.update(overrides)
    summary.update(outcomes.project(summary))
    return summary


def test_passed_record_with_a_failing_exit_code_is_not_a_pass():
    assert _summary()["check_outcome"] == "pass"
    conflicted = _summary(tests_after={"candidate_sha256": "c" * 64, "passed": True, "exit_code": 1,
                                       "execution_complete": True})
    assert conflicted["check_outcome"] == "fail"
    assert outcomes.exit_code(conflicted) != 0


def test_artifact_other_than_the_sealed_one_is_not_reported_saved():
    assert _summary()["artifact"] == "saved"
    assert _summary(candidate_artifact_digest="sha256:" + "d" * 64)["artifact"] == "partial"


def test_required_case_run_on_other_files_than_the_submission_does_not_count(tmp_path, monkeypatch):
    start = {"app.py": b"VALUE = 0\n", "helper.py": b"FACTOR = 1\n",
             "tests/test_a.py": b"def test_value():\n    pass\n"}
    (tmp_path / "tests").mkdir()
    for name, data in start.items():
        (tmp_path / name).write_bytes(data)
    inputs = {name: hashlib.sha256(data).hexdigest() for name, data in start.items()}
    (tmp_path / "app.py").write_bytes(b"VALUE = 1\n")

    def verdict(submitted):
        cases = VisibleCases(tmp_path, ("tests/test_a.py::test_value",), inputs, (), ())
        # The case itself passes; only the files it ran on are under test here.
        monkeypatch.setattr(cases, "_evaluate", lambda *_args, **_kwargs: ("", set()))
        return cases.verify(SimpleNamespace(_visible_submission_sources=lambda: submitted))

    assert verdict({"app.py": "VALUE = 1\n"}) == ""
    # The workspace also changed a file that the submission does not carry.
    (tmp_path / "helper.py").write_bytes(b"FACTOR = 2\n")
    assert "checked inputs differ from the submitted candidate" in verdict({"app.py": "VALUE = 1\n"})
