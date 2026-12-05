"""Contract tests for generated pytest atoms and their public grounding."""

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from kernel_blind_witness import witness_paths
from kernel_decomp_atoms import admit_atoms, atom_witness_path, atom_witness_slot
from kernel_testmaker_atoms import build_atoms, clause_span

CLAUSE = 342
ISSUE = f"# Example\n\n{CLAUSE}. Return the stated value.\n{CLAUSE + 1}. Keep the result stable."
PATH_A = "tests/stateframe_generated/test_sample_a.py"
PATH_B = "tests/stateframe_generated/test_sample_b.py"
CODE_A = (
    "def test_o1_first():\r\n"
    "    assert 1 == 2\r\n"
    "\r\n"
    "def test_o1_second():\r\n"
    "    assert True"
)
ISOLATED_A = (
    "def test_o1_first():\r\n    assert 1 == 2\r\n\r\n",
    "\r\ndef test_o1_second():\r\n    assert True",
)
CODE_B = "def test_o1_first():\n    assert 2 == 3\n"


@dataclass(frozen=True)
class _Label:
    gen: str
    name: str
    f_iface: str = "named"
    iface_src: str = "issue;repo"
    f_agree: str = "Y"
    f_visible: str = "UNKNOWN"
    kept: bool = True
    f_domain_err: str = "UNKNOWN"


@pytest.fixture(scope="module")
def validator() -> Draft202012Validator:
    fixture = Path(__file__).parent / "fixtures" / "testmaker" / "decomp-atoms.schema.json"
    schema = json.loads(fixture.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def test_span_preserves_raw_match_and_uses_utf8_byte_offsets() -> None:
    prefix = "# Café ☃\r\n"
    quote = f"\r\n  {CLAUSE}.\tα first\r\n    συνέχεια\r\n"
    issue = prefix + quote + f"\r\n{CLAUSE + 1}. β second\r\n# End\r\n"

    span = clause_span(issue, CLAUSE)

    assert span is not None
    content = issue.encode("utf-8")
    assert span.source_id == "issue"
    assert span.source_sha256 == hashlib.sha256(content).hexdigest()
    assert span.start_byte == len(prefix.encode("utf-8"))
    assert span.end_byte == len((prefix + quote).encode("utf-8"))
    assert span.quote == quote
    assert content[span.start_byte:span.end_byte] == quote.encode("utf-8")


def test_span_handles_duplicate_numbers_headings_and_end_of_input() -> None:
    issue = f"{CLAUSE}. first\n{CLAUSE}. duplicate\n# Heading\n{CLAUSE + 1}. last"

    duplicate = clause_span(issue, CLAUSE)
    last = clause_span(issue, CLAUSE + 1)

    assert duplicate is not None
    assert duplicate.quote == f"{CLAUSE}. duplicate\n"
    assert last is not None
    assert last.quote == f"{CLAUSE + 1}. last"
    assert last.end_byte == len(issue.encode("utf-8"))


def test_missing_clause_cannot_produce_ungrounded_records() -> None:
    assert clause_span("No numbered entry.", CLAUSE) is None
    assert clause_span(f"{CLAUSE}. \n  ", CLAUSE) is None
    assert build_atoms("No numbered entry.", CLAUSE, [_Label("a", "test_o1_first")], {}) == []


def test_kept_and_unkept_functions_form_valid_atoms(
    validator: Draft202012Validator,
) -> None:
    kept = _Label("a", "test_o1_first")
    unkept = _Label("a", "test_o1_second", "N", "", "N", "Y", False)
    independent = _Label("b", "test_o1_first")

    records = build_atoms(
        ISSUE,
        CLAUSE,
        [kept, unkept, independent],
        {"a": ("test_sample_a.py", CODE_A), "b": (PATH_B, CODE_B)},
    )

    assert len(records) == 3
    assert len({record["atom_id"] for record in records}) == 3
    public_sources = {"issue": ISSUE}
    for record, row, code in zip(
        json.loads(json.dumps(records)),
        (kept, unkept, independent),
        (*ISOLATED_A, CODE_B),
        strict=True,
    ):
        validator.validate(record)
        path = atom_witness_path(record["atom_id"])
        assert "recipe" not in record
        assert record["clause"] == str(CLAUSE)
        assert record["operands"] == [{"label": "pytest_node", "symbol": f"{path}::{row.name}"}]
        assert record["test_source"] == {"path": path, "code": code, "framework": "pytest"}
        span = record["source"]
        content = public_sources[span["source_id"]].encode("utf-8")
        assert span["source_sha256"] == hashlib.sha256(content).hexdigest()
        assert record["revision"] == span["source_sha256"]
        assert content[span["start_byte"]:span["end_byte"]] == span["quote"].encode("utf-8")
        assert record["expected"] == {"value": "pass", "basis": span}
        assert record["validity"] == {
            "generator_version": "testmaker-2l",
            "labels": {
                "f_iface": row.f_iface,
                "iface_src": row.iface_src,
                "f_agree": row.f_agree,
                "f_visible": row.f_visible,
                "f_domain_err": row.f_domain_err,
            },
            "kept": row.kept,
        }


def test_identity_is_stable_and_bound_to_clause_node_and_source() -> None:
    row = _Label("a", "test_o1_first")
    default_code = {"a": (PATH_A, CODE_A)}
    baseline = build_atoms(ISSUE, CLAUSE, [row], default_code)[0]["atom_id"]

    identity = json.dumps(
        (str(CLAUSE), f"{PATH_A}::{row.name}", hashlib.sha256(ISOLATED_A[0].encode()).hexdigest()),
        separators=(",", ":"),
    )
    assert baseline == hashlib.sha256(identity.encode()).hexdigest()
    assert baseline == build_atoms(
        ISSUE, CLAUSE, [replace(row, kept=False)], {"a": ("test_sample_a.py", CODE_A)}
    )[0]["atom_id"]
    assert baseline == build_atoms(
        ISSUE, CLAUSE, [row], {"a": (PATH_A, CODE_A.replace("assert True", "assert False\r\n"))}
    )[0]["atom_id"]
    alternatives = (
        build_atoms(ISSUE, CLAUSE + 1, [row], default_code),
        build_atoms(ISSUE, CLAUSE, [replace(row, name="test_o1_second")], default_code),
        build_atoms(ISSUE, CLAUSE, [row], {"a": (PATH_B, CODE_A)}),
        build_atoms(ISSUE, CLAUSE, [row], {"a": (PATH_A, CODE_A.replace("1 == 2", "1 == 3"))}),
    )
    assert all(records[0]["atom_id"] != baseline for records in alternatives)


@pytest.mark.parametrize(
    "path",
    [
        "/test_sample.py",
        "tests/test_sample.py",
        "tests/stateframe_generated/../test_sample.py",
        "tests/stateframe_generated//test_sample.py",
        "test_sample.py::test_o1_first",
        "test_sample.txt",
    ],
)
def test_noncanonical_or_external_test_paths_are_rejected(path: str) -> None:
    with pytest.raises(ValueError, match="invalid generated test path"):
        build_atoms(ISSUE, CLAUSE, [_Label("a", "test_o1_first")], {"a": (path, CODE_A)})


def test_generated_records_register_distinct_witness_selectors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STATEFRAME_DECOMP_ATOMS", "on")
    code = (
        "class TestGroup:\n"
        "    def test_o1_first(self):\n"
        "        assert False\n"
        "\n"
        "    def test_o1_second(self):\n"
        "        assert True\n"
    )
    rows = [_Label("a", "TestGroup::test_o1_first"), _Label("a", "TestGroup::test_o1_second")]
    records = build_atoms(ISSUE, CLAUSE, rows, {"a": (PATH_A, code)})
    state = {}

    admission = admit_atoms(state, records, {"issue": ISSUE}, journal=None)

    assert admission.refused == []
    assert admission.registered == [record["atom_id"] for record in records]
    assert witness_paths(state) == {
        atom_witness_slot(record["atom_id"]): record["test_source"]["path"] for record in records
    }


def test_each_witness_file_collects_one_node_and_preserves_shared_code(tmp_path: Path) -> None:
    shared = (
        '"""Fixture module with café."""\n'
        "import pytest\n"
        "from unittest import TestCase\n"
        "\n"
        "VALUE: int = 7  # preserve this comment\n"
        "\n"
        "class Helper:\n"
        "    def check(self):\n"
        "        return VALUE\n"
        "\n"
        "@pytest.fixture()\n"
        "def value():\n"
        "    return Helper().check()\n"
        "\n"
    )
    free_test = (
        "@(\n"
        '    pytest.mark.usefixtures("value")\n'
        ")\n"
        "def test_o1_free(value):\n"
        "    assert value == VALUE\n"
        "\n"
    )
    class_header = (
        "class TestGroup:\n"
        "    @pytest.fixture\n"
        "    def expected(self, value):\n"
        "        return value\n"
        "\n"
    )
    first_method = (
        "    def test_o1_first(self, expected):\n"
        "        assert expected == VALUE\n"
        "\n"
    )
    second_method = (
        "    @pytest.mark.usefixtures(\n"
        '        "expected",\n'
        "    )\n"
        "    def test_o1_second(self):\n"
        "        assert Helper().check() == VALUE\n"
        "\n"
    )
    unittest_class = (
        "class Case(TestCase):\n"
        "    def setUp(self):\n"
        "        self.value = Helper().check()\n"
        "\n"
        "    def tearDown(self):\n"
        "        assert self.value == VALUE\n"
        "\n"
        "    def test_o1_case(self):\n"
        "        self.assertEqual(self.value, VALUE)\n"
    )
    code = shared + free_test + class_header + first_method + second_method + unittest_class
    expected = {
        "test_o1_free": shared + free_test + "\n",
        "TestGroup::test_o1_first": shared + "\n" + class_header + first_method + "\n",
        "TestGroup::test_o1_second": shared + "\n" + class_header + "\n" + second_method,
        "Case::test_o1_case": shared + "\n\n" + unittest_class,
    }
    records = json.loads(json.dumps(build_atoms(
        ISSUE, CLAUSE, [_Label("a", name) for name in expected], {"a": (PATH_A, code)}
    )))
    assert len(records) == len(expected)
    paths, selectors = [], []
    for record, (name, isolated) in zip(records, expected.items(), strict=True):
        source = record["test_source"]
        path = atom_witness_path(record["atom_id"])
        assert source["path"] == path
        assert source["code"] == isolated
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source["code"].encode("utf-8"))
        paths.append(path)
        selectors.append(record["operands"][0]["symbol"])
        assert selectors[-1] == f"{path}::{name}"

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--collect-only", *paths],
        cwd=tmp_path,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": ""},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert [line for line in result.stdout.splitlines() if "::" in line] == selectors


def test_unusable_test_does_not_prevent_other_atoms() -> None:
    code = (
        "import pytest\n"
        '@pytest.mark.parametrize("value", [1, 2])\n'
        "def test_o1_many(value):\n"
        "    assert value\n"
        "\n"
        "def test_o1_plain():\n"
        "    assert True\n"
    )
    records = build_atoms(
        ISSUE,
        CLAUSE,
        [_Label("a", "test_o1_many"), _Label("b", "test_o1_invalid"), _Label("a", "test_o1_plain")],
        {"a": (PATH_A, code), "b": (PATH_B, "def test_o1_invalid(:\n")},
    )

    [record] = records
    assert record["operands"][0]["symbol"].endswith("::test_o1_plain")
