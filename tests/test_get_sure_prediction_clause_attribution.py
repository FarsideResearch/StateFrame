"""A scratch check only settles clauses it identifies."""

import subprocess
import sys

import pytest
from kernel_stateframe_get_sure import build_table, predict_candidate, predict_runtime


@pytest.mark.parametrize(
    ("exit_code", "public_status"), [(0, "PASS"), (1, "FAIL"), (2, "FAIL")]
)
def test_public_result_stays_separate_from_clause_evidence(
    tmp_path, exit_code, public_status
):
    root = tmp_path / "workspace"
    root.mkdir()
    source = root / "example.txt"
    source.write_text("old value\nregressed neighbor\n", encoding="utf-8")
    table = build_table(["Update the value.", "Preserve the neighbor."], revision="r1")

    def public_runner(scratch, selectors):
        assert selectors == ("reported_behavior",)
        assert (scratch / source.name).read_text(
            encoding="utf-8"
        ) == "new value\nregressed neighbor\n"
        return {"exit_code": exit_code}

    result = predict_candidate(
        root,
        {"path": source.name, "old_str": "old value", "new_str": "new value"},
        table,
        public_runner=public_runner,
        selectors=("reported_behavior",),
    )

    assert result["prediction_status"] == public_status
    assert result["public_tests"]["status"] == public_status
    assert result["public_tests"]["exit_code"] == exit_code
    assert result["workspace_unchanged"]
    assert source.read_text(encoding="utf-8") == "old value\nregressed neighbor\n"
    assert [(row["id"], row["verdict"]) for row in result["clauses"]] == [
        ("C1", "UNPROBED"),
        ("C2", "UNPROBED"),
    ]


def test_runtime_prediction_uses_only_exact_clause_associations(tmp_path):
    from types import SimpleNamespace

    root = tmp_path / "workspace"
    root.mkdir()

    def clause_runner(_scratch, _candidate, clauses):
        assert [row["id"] for row in clauses] == ["C1", "C2", "C3"]
        return [
            {
                "clause_id": "C1",
                "status": "FAIL",
                "observed": "red",
                "expected": "green",
            },
            {"clause_id": "C2", "status": "PASS", "receipt_id": "bound-green"},
            {"status": "FAIL", "detail": "unattributed failure"},
            {"clause_id": "C99", "status": "FAIL", "detail": "unknown clause"},
        ]

    runtime = SimpleNamespace(
        root=root,
        owner=SimpleNamespace(
            task_row={
                "ticket": ["Correct the date.", "Keep the label.", "Retain ordering."]
            },
        ),
        get_sure_clause_runner=clause_runner,
        get_sure_public_runner=lambda *_args: {"exit_code": 1},
    )

    result = predict_runtime(runtime, {})

    assert result["public_tests"]["status"] == "FAIL"
    assert [(row["id"], row["verdict"]) for row in result["clauses"]] == [
        ("C1", "VIOLATED"),
        ("C2", "SATISFIED"),
        ("C3", "UNPROBED"),
    ]
    assert result["clauses"][0]["witness"]["observed"] == "red"
    assert result["clauses"][1]["receipt_id"] == "bound-green"


def test_unattributed_clause_check_leaves_a_single_clause_unknown(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    table = build_table("Preserve the label.", revision="r1")

    result = predict_candidate(
        root,
        {},
        table,
        clause_runner=lambda *_args: {"status": "FAIL", "receipt_id": "unknown"},
    )

    assert result["clauses"][0]["verdict"] == "UNPROBED"


@pytest.mark.parametrize(
    "receipt",
    [
        {"revision": "old", "status": "PASS"},
        {"receipt": {"revision": "old", "status": "FAIL"}},
        {"status": "ENVIRONMENT_ERROR"},
        {"status": "NOT_RUN", "exit_code": 2},
    ],
)
def test_stale_or_unexecuted_clause_cannot_settle_prediction(tmp_path, receipt):
    root = tmp_path / "workspace"
    root.mkdir()
    table = build_table("Preserve the label.", revision="current")
    result = predict_candidate(
        root,
        {},
        table,
        clause_runner=lambda *_args: {
            "clause_id": "C1",
            "receipt_id": "probe",
            **receipt,
        },
    )
    assert result["clauses"][0]["verdict"] == "UNPROBED"


def test_scratch_pytest_green_does_not_credit_a_regressed_neighbor(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    root = tmp_path / "workspace"
    root.mkdir()
    module = root / "pricing.py"
    module.write_text("reported = 10\nneighbor = 0\n", encoding="utf-8")
    (root / "test_pricing.py").write_text(
        "from pricing import reported, neighbor\n\n"
        "def test_reported():\n"
        "    assert reported == 20\n\n"
        "def test_neighbor():\n"
        "    assert neighbor == 10\n",
        encoding="utf-8",
    )
    table = build_table(
        ["Update the reported price.", "Preserve the neighbor price."], revision="r1"
    )

    def check_reported_price(scratch, selectors):
        pytest_result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                *selectors,
            ],
            cwd=scratch,
            capture_output=True,
            check=False,
            timeout=20,
        )
        assert pytest_result.returncode == 0, pytest_result.stdout
        return {"exit_code": pytest_result.returncode}

    result = predict_candidate(
        root,
        {"path": "pricing.py", "old_str": "reported = 10", "new_str": "reported = 20"},
        table,
        public_runner=check_reported_price,
        selectors=("test_pricing.py::test_reported",),
    )

    assert result["public_tests"]["status"] == "PASS"
    assert [row["verdict"] for row in result["clauses"]] == ["UNPROBED", "UNPROBED"]
