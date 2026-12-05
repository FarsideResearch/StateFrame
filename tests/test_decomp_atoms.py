"""Public grounding, exact-node rendering, and atom receipt continuity."""
from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import kernel_decomp_atoms as atoms
import kernel_witness_execution as execution
import pytest
from detreason.relations import RELATION_TYPES, Relation
from kernel_first_green_disclosure import carry_witness_reds, settle_witness_reds

from stateframe import profiles
from stateframe.config import catalog

PUBLIC = {
    "brief": "§ Separate instances. A rejected update raises ValueError and leaves items unchanged. "
             "Retry with a valid value and observe the updated items."
}


def _span(quote):
    source = PUBLIC["brief"].encode("utf-8")
    start = source.index(quote.encode("utf-8"))
    return atoms.PublicSpan("brief", hashlib.sha256(source).hexdigest(),
                            start, start + len(quote.encode("utf-8")), quote)


def _atom():
    trigger_basis = _span("A rejected update raises ValueError and leaves items unchanged.")
    retry = atoms.RetryStep("state.update(2)", atoms.ExpectedResult("succeeds", None),
                           "state.items", [0, 2],
                           _span("Retry with a valid value and observe the updated items."))
    recipe = atoms.StateSequence(("sample",), "sample.Buffer()", "state.items", "state.update(-1)",
                                 atoms.ExpectedResult("raises", "ValueError"), "state.items", retry)
    return atoms.Atom(
        "a1", "1", _span(PUBLIC["brief"]), "state_sequence",
        (atoms.Operand("trigger", "sample.py::Buffer.update"), atoms.Operand("observation")),
        atoms.Expectation("unchanged", trigger_basis), "grounding-revision", recipe,
        (Relation("sample.py::Buffer", "contains", "sample.py::Buffer.update", "code-index"),),
    )


CODE = "# café\r\nfrom sample import value\r\n\r\ndef test_value():\r\n    assert value() == 2"
CODE_PATH = "tests/_witness/test_W_O2.py"
CODE_PUBLIC = {"brief": "§ Clause one. The value is 2. Another clause."}
LABELS = {"Label": "Opaque café", "flag": False, "rank": 7, "weight": 0.25}


def _code_atom(code=CODE):
    source = CODE_PUBLIC["brief"]
    prefix = "§ Clause one. "
    start = len(prefix.encode("utf-8"))
    end = len((prefix + "The value is 2.").encode("utf-8"))
    clause = atoms.PublicSpan.from_source("brief", source, start, end)
    return atoms.Atom(
        "a2", "2", clause, "value", (), atoms.Expectation(2, clause), "grounding-revision",
        test_source=atoms.TestSource(CODE_PATH, code, "pytest"),
        validity=atoms.Validity("build-3", LABELS, True),
    )


class _Journal:
    def __init__(self, path=None):
        self.path = path
        self.events = []

    def emit(self, name, **fields):
        self.events.append((name, fields))


def test_schema_and_typed_records_round_trip():
    from jsonschema import Draft202012Validator

    path = Path(__file__).resolve().parents[1] / "docs/guide/decomp-atoms.schema.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    assert set(schema["$defs"]["edge"]["properties"]["relation_type"]["enum"]) == RELATION_TYPES

    atom = _atom()
    for candidate in (atom, replace(atom, kind="value", expected=replace(atom.expected, value=None), recipe=None),
                      replace(atom, kind="relation", recipe=None)):
        record = json.loads(json.dumps(candidate.to_record()))
        validator.validate(record)
        assert atoms.parse_atom(record, PUBLIC) == candidate
    del record["expected"]["basis"]
    assert not validator.is_valid(record)
    assert validator.is_valid({
        "atom": "a1", "node": "tests/_witness/test_W_O1.py::test_O1_behavior",
        "revision": "current", "source_digest": "1" * 64,
        "receipt": "witness-receipt:example", "observation": "construction: ImportError: dependency",
    })
    code_atom = _code_atom()
    for kind in ("value", "relation", "state_sequence"):
        candidate = replace(code_atom, kind=kind)
        record = json.loads(json.dumps(candidate.to_record()))
        validator.validate(record)
        assert atoms.parse_atom(record, CODE_PUBLIC) == candidate
    assert not validator.is_valid({**record, "recipe": _atom().to_record()["recipe"]})
    assert not validator.is_valid({**record, "test_source": {**record["test_source"], "framework": "other"}})
    assert not validator.is_valid({**record, "validity": {**record["validity"], "labels": {"label": None}}})
    assert not validator.is_valid({**record, "validity": {**record["validity"], "kept": 1}})
    assert not validator.is_valid({key: value for key, value in record.items() if key != "test_source"})


def test_one_host_span_grounds_the_clause_and_expected_value():
    atom = _code_atom()
    span = atom.source
    doc = CODE_PUBLIC[span.source_id].encode("utf-8")
    assert span.start_byte > CODE_PUBLIC[span.source_id].index(span.quote)
    assert doc[span.start_byte:span.end_byte] == b"The value is 2."
    assert span.source_sha256 == hashlib.sha256(doc).hexdigest()
    assert span == atom.expected.basis
    assert atoms.parse_atom(atom.to_record(), CODE_PUBLIC) == atom
    with pytest.raises(ValueError, match="frozen source span"):
        atoms.parse_atom(atom.to_record(), {"brief": CODE_PUBLIC["brief"] + " revised"})


def test_whole_clause_span_can_also_ground_the_recipe_retry():
    atom = _atom()
    document = "§ Clause one. " + atom.expected.basis.quote + " " + atom.recipe.retry.basis.quote
    public = {"brief": document}
    clause = atoms.PublicSpan.from_source("brief", document, len("§ Clause one. ".encode()), len(document.encode()))
    recipe = replace(atom.recipe, retry=replace(atom.recipe.retry, basis=clause))
    atom = replace(atom, source=clause, expected=replace(atom.expected, basis=clause), recipe=recipe)
    assert atoms.parse_atom(atom.to_record(), public) == atom
    assert atoms.render_atom(atom, "O1", public).source == atoms.render_state_sequence(atom, "O1", public).source


@pytest.mark.parametrize("field", ["source", "basis"])
def test_code_form_requires_both_grounding_fields(field):
    record = _code_atom().to_record()
    holder = record if field == "source" else record["expected"]
    del holder[field]
    with pytest.raises(ValueError, match="public basis"):
        atoms.parse_atom(record, CODE_PUBLIC)


@pytest.mark.parametrize("path", [
    "/tests/_witness/test_W_O2.py", "tests/_witness/../_witness/test_W_O2.py",
    "tests//_witness/test_W_O2.py", r"tests\_witness\test_W_O2.py", "tests/test_W_O2.py",
    "tests/_witness/test_value.py",
])
def test_code_form_refuses_paths_outside_executor_rules(path):
    atom = _code_atom()
    with pytest.raises(atoms.AtomRefused) as refused:
        atoms.render_atom(replace(atom, test_source=replace(atom.test_source, path=path)), "O2", CODE_PUBLIC)
    assert refused.value.reason == "invalid_test_path"


@pytest.mark.parametrize("source", ["def test_value(:\n", "return 2\n", "\x00", "# coding: missing_codec\n"])
def test_code_form_compiles_before_rendering(source):
    with pytest.raises(atoms.AtomRefused) as refused:
        atoms.render_atom(_code_atom(source), "O2", CODE_PUBLIC)
    assert refused.value.reason == "invalid_test_syntax"


def test_code_form_refuses_unsupported_framework():
    atom = _code_atom()
    atom = replace(atom, test_source=replace(atom.test_source, framework="other"))
    with pytest.raises(atoms.AtomRefused, match="unsupported_framework"):
        atoms.render_atom(atom, "O2", CODE_PUBLIC)


@pytest.mark.parametrize("authored", [False, True])
def test_discarded_validity_is_refused_and_journaled(authored, monkeypatch):
    monkeypatch.setenv("STATEFRAME_DECOMP_ATOMS", "on")
    # Invalid Python demonstrates that the kept gate runs before source compilation.
    original, public = (_code_atom("return 2\n"), CODE_PUBLIC) if authored else (_atom(), PUBLIC)
    candidate = replace(original, validity=atoms.Validity("build-3", LABELS, False))
    atom = atoms.parse_atom(candidate.to_record(), public)
    journal = _Journal()
    with pytest.raises(atoms.AtomRefused) as refused:
        atoms.render_atom(atom, "O2", public, journal=journal)
    assert refused.value.reason == "validity_not_kept"
    assert journal.events == [("decomp_atom_refused", {"atom": atom.atom_id, "reason": "validity_not_kept"})]


@pytest.mark.parametrize("bad_label", [None, [], {"key": True}, float("inf")])
def test_invalid_validity_labels_are_refused(bad_label):
    with pytest.raises(ValueError, match="validity labels"):
        atoms.Validity("build-3", {"label": bad_label}, True)


@pytest.mark.parametrize("section", ["expected", "retry"])
def test_recipe_rejects_missing_public_basis(section):
    record = json.loads(json.dumps(_atom().to_record()))
    holder = record["expected"] if section == "expected" else record["recipe"]["retry"]
    del holder["basis"]
    with pytest.raises(ValueError, match="public basis"):
        atoms.parse_atom(record, PUBLIC)


def test_public_spans_must_match_frozen_source_bytes():
    atom = _atom()
    with pytest.raises(ValueError, match="frozen source span"):
        atoms.render_state_sequence(atom, "O1", {"brief": PUBLIC["brief"] + " "})
    forged = replace(atom.expected.basis, quote="X" + atom.expected.basis.quote[1:])
    with pytest.raises(ValueError, match="frozen source span"):
        atoms.render_state_sequence(replace(atom, expected=replace(atom.expected, basis=forged)), "O1", PUBLIC)


def test_renderer_is_deterministic_and_collects_one_test_body():
    atom = _atom()
    recipe = replace(atom.recipe, imports=("sample", "types", "sample"))
    first = atoms.render_state_sequence(replace(atom, recipe=recipe), "O1", PUBLIC)
    other = replace(recipe, imports=("types", "sample"))
    second = atoms.render_state_sequence(replace(atom, recipe=other), "O1", PUBLIC)
    assert first == second
    assert first.node_id == "tests/_witness/test_W_O1.py::test_O1_behavior"
    assert first.source_digest == hashlib.sha256(first.source.encode()).hexdigest()
    module = ast.parse(first.source)
    assert [node.name for node in module.body if isinstance(node, ast.FunctionDef)
            and node.name.startswith("test_")] == ["test_O1_behavior"]
    assert sum(isinstance(node, ast.Assert) for node in ast.walk(module)) == 1
    no_retry = atoms.render_state_sequence(replace(atom, recipe=replace(recipe, retry=None)), "O1", PUBLIC)
    assert "update(2)" not in no_retry.source


def test_catalog_defaults_decomp_atoms_on():
    assert [entry.default for entry in catalog.load() if entry.env == "STATEFRAME_DECOMP_ATOMS"] == ["on"]


def test_shipped_profile_explicitly_enables_decomp_atoms():
    assert profiles.load(profiles.DEFAULT)["STATEFRAME_DECOMP_ATOMS"] == "on"


@pytest.mark.parametrize("switch_value", [None, "off"], ids=["unset", "off"])
def test_disabled_atoms_leave_inputs_untouched(monkeypatch, switch_value):
    def forbidden():
        pytest.fail("disabled atom flow inspected its inputs")
        yield

    switch_name = "STATEFRAME_DECOMP_ATOMS"
    if switch_value is None:
        monkeypatch.delenv(switch_name, raising=False)
    else:
        monkeypatch.setenv(switch_name, switch_value)

    state = {"unrelated": "preserve"}
    journal = _Journal()
    assert not atoms.enabled()
    assert atoms.admit_atoms(state, forbidden(), {}, journal=journal) == atoms.AdmitResult([], [])
    assert atoms.stale_atoms(state, current_revision="r1") == ()
    assert state == {"unrelated": "preserve"}
    assert journal.events == []


@pytest.fixture
def rail(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_DECOMP_ATOMS", "on")
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "off")
    monkeypatch.setenv("STATEFRAME_WITNESS_DECOUPLED", "off")
    root = tmp_path / "workspace"
    root.mkdir()
    journal = _Journal(tmp_path / "events.jsonl")
    return SimpleNamespace(
        owner=SimpleNamespace(root=root), journal=journal, _blind_witness_state={},
    )


def _admit(rail, atom, sources=CODE_PUBLIC):
    return atoms.admit_atoms(rail._blind_witness_state, [atom.to_record()], sources, journal=rail.journal)


def _events(rail, name):
    return [row for event, row in rail.journal.events if event == name]


def _execute(rail):
    return execution.execute_current(rail.owner.root, rail._blind_witness_state, rail.journal)


def _carry(rail, request=None):
    body = {"messages": [{"role": "user", "content": "Continue."}]}
    reds = carry_witness_reds(rail, body["messages"], call_purpose="ORDINARY")
    wire = json.dumps(body).encode()
    if request is not None:
        settle_witness_reds(rail, rail.journal, reds, wire, body, request)
    return reds, wire


@pytest.mark.host_sandbox
def test_construction_can_be_resubmitted_by_digest(rail):
    state = rail._blind_witness_state
    broken = _code_atom("from sample import missing\n\ndef test_value():\n    assert missing() == 2\n")
    (rail.owner.root / "sample.py").write_text("def value():\n    return 2\n")
    empty_wire = _carry(rail)[1]
    assert _admit(rail, broken).registered == [broken.atom_id]
    _execute(rail)
    assert _carry(rail) == ((), empty_wire)
    defect, = execution.list_construction_defects(rail)
    classified, = _events(rail, "witness_construction_error")
    assert classified["error_type"] == "ImportError"
    assert defect["observation"].startswith(execution.CONSTRUCTION_PREFIX + "ImportError:")
    assert defect["source_digest"] == hashlib.sha256(broken.test_source.code.encode()).hexdigest()
    broken_verdict, = execution.current_verdicts(rail)
    with pytest.raises(ValueError, match="current revision"):
        atoms.bind_receipt(state, broken_verdict)

    frozen_state = json.loads(json.dumps(state))
    assert _admit(rail, broken) == atoms.AdmitResult([], [])
    assert state == frozen_state
    assert _carry(rail) == ((), empty_wire)
    assert len(_events(rail, "decomp_atom_routed")) == 1

    repaired = _code_atom()
    assert _admit(rail, repaired).registered == [repaired.atom_id]
    assert execution.list_construction_defects(rail) == ()
    assert atoms.stale_atoms(state, current_revision=defect["revision"]) == (repaired.atom_id,)
    _execute(rail)
    assert _carry(rail) == ((), empty_wire)
    passed, = execution.current_verdicts(rail)
    receipt = atoms.bind_receipt(state, passed)
    assert receipt.outcome == "pass"
    assert receipt.revision == defect["revision"]
    assert receipt.source_digest != defect["source_digest"]
    assert state["blind_witnesses"]["O2"]["sha256"] == receipt.source_digest
    assert [row["route"] for row in _events(rail, "decomp_atom_routed")] == ["construction", "pass"]
    assert atoms.stale_atoms(state, current_revision=passed.revision) == ()


@pytest.mark.host_sandbox
@pytest.mark.parametrize("parameterized", [False, True])
def test_code_form_delivers_exact_red_once_and_binds_pass(rail, parameterized):
    from jsonschema import Draft202012Validator

    code = CODE
    suffix = ""
    if parameterized:
        code = ('import pytest\nfrom sample import value\n\n@pytest.mark.parametrize("expected", [2])\n'
                'def test_value(expected):\n    assert value() == expected\n')
        suffix = "[2]"
    atom = _code_atom(code)
    product = rail.owner.root / "sample.py"
    product.write_text("def value():\n    return 1\n")
    empty_wire = _carry(rail)[1]
    assert _admit(rail, atom) == atoms.AdmitResult([atom.atom_id], [])
    # Rehydrate the JSON-shaped registry before the first frozen execution.
    state = rail._blind_witness_state = json.loads(json.dumps(rail._blind_witness_state))
    _execute(rail)
    (red,), wire = _carry(rail, "request-1")
    verdict, _ = red
    assert verdict.node_id == f"{CODE_PATH}::test_value{suffix}"
    header = f"[generated check, failing] obligation={atom.atom_id} node={verdict.node_id}"
    assert wire.count(header.encode() + b"\\n") == 1
    assert _carry(rail, "request-2") == ((), empty_wire)
    assert len(_events(rail, "witness_red_delivered")) == 1
    red_receipt = atoms.bind_receipt(state, verdict)
    assert red_receipt.validity == atom.validity
    frozen = Path(state["witness_frozen"][atom.atom_id]["frozen"])
    assert frozen.read_bytes() == code.encode("utf-8")
    assert not (rail.owner.root / CODE_PATH).exists()

    product.write_text("def value():\n    return 2\n")
    _execute(rail)
    assert _carry(rail) == ((), empty_wire)
    passed, = execution.current_verdicts(rail)
    receipt = atoms.bind_receipt(state, passed)
    assert receipt.outcome == "pass"
    assert receipt.node_id == red_receipt.node_id
    assert receipt.revision != red_receipt.revision
    assert receipt.source_digest == red_receipt.source_digest
    assert receipt.validity == atom.validity
    schema = Path(__file__).resolve().parents[1] / "docs/guide/decomp-atoms.schema.json"
    Draft202012Validator(json.loads(schema.read_text(encoding="utf-8"))).validate(asdict(receipt))
    with pytest.raises(ValueError, match="current revision"):
        atoms.bind_receipt(state, verdict)


@pytest.mark.host_sandbox
def test_exact_executor_reruns_same_sequence_red_after_each_edit(rail):
    atom = _atom()
    state = rail._blind_witness_state
    product = rail.owner.root / "sample.py"
    fixture = """\
class Buffer:
    def __init__(self):
        self.items = [0]
    def update(self, value):
        if value < 0:
            {failure}
        self.items[:] = [0, value]
        return 42
"""
    product.write_text(fixture.format(failure="self.items.append(value); raise ValueError(value)"))
    assert _admit(rail, atom, PUBLIC).registered == [atom.atom_id]
    _execute(rail)
    _carry(rail, "initial-red")
    first, = execution.current_verdicts(rail)
    product.write_text(fixture.format(failure="self.items[:] = [value]; raise ValueError(value)"))
    next_revision = execution._tree_revision(rail.owner.root)
    assert atoms.stale_atoms(state, current_revision=next_revision) == (atom.atom_id,)
    _execute(rail)
    _carry(rail, "red-after-edit")
    second, = execution.current_verdicts(rail)
    assert atoms.stale_atoms(state, current_revision=next_revision) == ()
    assert [row.outcome for row in (first, second)] == ["product_red", "product_red"]
    assert first.node_id == second.node_id
    assert first.receipt_id != second.receipt_id
    assert second.revision == next_revision
    assert len(_events(rail, "witness_red_delivered")) == 2

    product.write_text(fixture.format(failure="raise ValueError(value)"))
    _execute(rail)
    _carry(rail)
    passed, = execution.current_verdicts(rail)
    assert passed.node_id == first.node_id
    assert atoms.bind_receipt(state, passed).outcome == "pass"
    assert not execution.pending_product_reds(rail)


def test_refused_atoms_add_zero_wire_bytes_and_leave_other_records_admissible(rail):
    state = rail._blind_witness_state
    good = _code_atom()
    discard = replace(good, validity=replace(good.validity, kept=False))
    wire = _carry(rail)[1]
    result = _admit(rail, discard)
    assert result.registered == []
    assert [(row.atom_id, row.reason) for row in result.refused] == [(good.atom_id, "validity_not_kept")]
    assert state == {}
    assert _carry(rail) == ((), wire)
    assert _events(rail, "decomp_atom_refused") == [{"atom": good.atom_id, "reason": "validity_not_kept"}]

    invalid = {"atom_id": "invalid"}
    forged = replace(good.source, quote="X" + good.source.quote[1:])
    ungrounded = replace(good, atom_id="ungrounded", expected=replace(good.expected, basis=forged))
    result = atoms.admit_atoms(
        state, [invalid, ungrounded.to_record(), good.to_record()], CODE_PUBLIC, journal=rail.journal,
    )
    assert result.registered == [good.atom_id]
    assert [(row.atom_id, row.reason) for row in result.refused] == [
        ("invalid", "invalid_record"), ("ungrounded", "invalid_grounding"),
    ]


@pytest.mark.parametrize("code", [
    "def helper():\n    pass\n",
    "def test_value():\n    pass\n\ndef test_other():\n    pass\n",
])
def test_code_form_requires_one_static_selector(rail, code):
    result = _admit(rail, _code_atom(code))
    refused, = result.refused
    assert refused.reason == "selector_count"
    assert rail._blind_witness_state == {}


@pytest.mark.host_sandbox
def test_admitted_selector_with_multiple_cases_never_runs_test_body(rail):
    code = ('import pytest\n@pytest.mark.parametrize("value", [1, 2])\n'
            'def test_value(value):\n    assert False\n')
    atom = _code_atom(code)
    wire = _carry(rail)[1]
    assert _admit(rail, atom).registered == [atom.atom_id]
    _execute(rail)
    assert _carry(rail) == ((), wire)
    assert not execution.list_construction_defects(rail)
    verdict, = execution.current_verdicts(rail)
    assert verdict.outcome == "setup_error"
    assert _events(rail, "decomp_atom_routed")[0]["route"] == "unresolved"


def test_collision_and_disabled_registry_preserve_other_witnesses(rail, monkeypatch):
    from kernel_blind_witness import witness_paths

    state = rail._blind_witness_state
    existing = {"path": CODE_PATH, "status": "authored", "sha256": "1" * 64}
    state["blind_witnesses"] = {"O2": existing}
    assert _admit(rail, _code_atom()).refused[0].reason == "witness_slot_taken"
    assert state == {"blind_witnesses": {"O2": existing}}
    atom = _atom()
    assert _admit(rail, atom, PUBLIC).registered == [atom.atom_id]
    assert len(witness_paths(state)) == 2
    monkeypatch.setenv("STATEFRAME_DECOMP_ATOMS", "off")
    assert witness_paths(state) == {"O2": CODE_PATH}


def test_admission_preserves_recovered_witnesses(rail):
    from kernel_blind_witness import witness_paths

    state = rail._blind_witness_state
    state["events"] = [{"event": "blind_witness_authored", "id": "O1",
                        "path": "tests/_witness/test_W_O1.py", "sha256": "1" * 64}]
    atom = _code_atom()
    assert _admit(rail, atom).registered == [atom.atom_id]
    assert witness_paths(state) == {"O1": "tests/_witness/test_W_O1.py", "O2": CODE_PATH}


def test_atom_witness_path_is_stable_canonical_and_distinct():
    import kernel_decomp_atoms as atoms
    import kernel_blind_witness as witnesses

    path = atoms.atom_witness_path("atom-1")
    assert path == atoms.atom_witness_path("atom-1")
    assert path != atoms.atom_witness_path("atom-2")
    assert witnesses.is_witness_path(path)
    assert witnesses._canonical_witness_relative(path)
    assert path == f"tests/_witness/test_W_{atoms.atom_witness_slot('atom-1')}.py"
