"""Native checks distinguish a missing local export from setup failures."""
import json
from pathlib import Path

import pytest
from enginecheck import Scenario, run


def _step(tool, **arguments):
    return {"tool": tool, "arguments": arguments, "required": True}


@pytest.mark.host_sandbox
@pytest.mark.parametrize("enabled", [True, False], ids=["truthful-import", "legacy"])
def test_local_public_export_failure_reaches_the_model_and_can_be_fixed(tmp_path, enabled):
    mode = "on" if enabled else "off"
    profile = json.loads(
        (Path(__file__).resolve().parents[1] / "src/stateframe/profiles/r2hc3.json").read_bytes(),
    )
    profile["switches"]["STATEFRAME_TOKENLAB_TRUTHFUL_EXIT2"] = mode
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile))
    scenario = Scenario(
        files={
            "reporting/__init__.py": b'"""Public reporting API."""\n',
            "reporting/report.py": b"def create_report():\n    return 'ready'\n",
            "tests/test_public_api.py": (
                b"from reporting import create_report\n\n\n"
                b"def test_create_report():\n    assert create_report() == 'ready'\n"
            ),
        },
        task="Export create_report from reporting for consumers of the public API.",
        steps=[
            _step("run_tests", target="tests/"),
            _step("str_replace", path="reporting/__init__.py",
                  old_str='"""Public reporting API."""',
                  new_str='"""Public reporting API."""\nfrom .report import create_report'),
            _step("run_tests", target="tests/"),
            _step("done", summary="Exported the public report creator and verified its tests."),
        ],
        switches={
            "STATEFRAME_SPEC_OBLIGATIONS": "off",
            "STATEFRAME_SPEC_WITNESSES": "off",
        },
        max_turns=8,
        cli_args=("--profile", str(profile_path)),
    )
    trace = run(scenario, tmp_path)
    assert trace.exit_code == 0, trace.output
    sealed = json.loads((trace.run_dir / "spec.json").read_bytes())
    assert sealed["environment"]["STATEFRAME_TOKENLAB_TRUTHFUL_EXIT2"] == mode
    observations = [
        str(row.get("content") or "")
        for body in trace.request_json for row in body["messages"] if row.get("role") == "tool"
    ]
    failing = next(row for row in observations if "cannot import name 'create_report'" in row)
    if enabled:
        assert "outcome=BEHAVIOR_FAIL reached_observation=True failure_phase=OBSERVATION" in failing
        assert "reporting/__init__.py" in failing
        assert "LOCAL PRODUCT IMPORT FAILED" in failing
        assert "outcome=ENVIRONMENT" not in failing
    else:
        assert "outcome=ENVIRONMENT reached_observation=False failure_phase=IMPORT" in failing
    assert "failure_phases=" not in failing
    assert any("outcome=PASS" in row for row in observations)

@pytest.mark.parametrize("kind", [
    "valid", "module-not-found", "outside", "vendored", "circular", "unknown-origin",
    "other-local-file", "mixed-collection",
])
def test_export_classification_requires_a_single_bound_local_origin(tmp_path, kind):
    from kernel_tokenlab_exit2 import missing_local_export

    root = tmp_path / "repo"
    relative = "reporting/__init__.py"
    if kind == "vendored":
        relative = "venv/lib/site-packages/" + relative
    elif kind == "other-local-file":
        relative = "other/__init__.py"
    origin = (tmp_path if kind == "outside" else root) / relative
    origin.parent.mkdir(parents=True)
    origin.write_text('"""An existing module."""\n')
    error = f"ImportError: cannot import name 'create_report' from 'reporting' ({origin})"
    if kind == "module-not-found":
        error = "ModuleNotFoundError: No module named 'unavailable_dependency'"
    elif kind == "circular":
        error = error.replace("from 'reporting'", "from partially initialized module 'reporting'")
    elif kind == "unknown-origin":
        error = error.replace(str(origin), "unknown location")
    output = "____ ERROR collecting tests/test_api.py ____\nE   " + error
    if kind == "mixed-collection":
        output += "\n____ ERROR collecting tests/test_other.py ____\nE   SyntaxError: invalid syntax"
    classified = missing_local_export(output, root=root)
    if kind == "valid":
        assert classified == {
            "module": "reporting", "missing_symbol": "create_report", "path": "reporting/__init__.py",
        }
    else:
        assert classified is None
