"""Typed public-clause atoms and TESTMAKER's exact-node handoff."""
from __future__ import annotations

import ast
import hashlib
import json
import keyword
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Literal

if __package__:
    from . import kernel_blind_witness as witnesses
    from . import kernel_witness_execution as execution
    from .detreason.relations import Relation
    from .kernel_obligation_seed import SourceSpan
else:
    import kernel_blind_witness as witnesses
    import kernel_witness_execution as execution
    from detreason.relations import Relation
    from kernel_obligation_seed import SourceSpan

JSONValue = None | bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"]
AtomKind = Literal["value", "relation", "state_sequence"]
ValidityLabel = str | bool | int | float
TESTMAKER_GENERATOR_VERSION = "testmaker-2l"
RefusalReason = Literal[
    "validity_not_kept", "invalid_test_path", "unsupported_framework", "invalid_test_syntax",
    "invalid_record", "invalid_grounding", "selector_count", "missing_test_source",
    "witness_slot_taken",
]


class AtomRefused(ValueError):
    def __init__(self, reason: RefusalReason, atom_id: str = ""):
        super().__init__(reason)
        self.reason = reason
        self.atom_id = atom_id


def _refusal(atom_id: str, reason: RefusalReason, journal: object) -> AtomRefused:
    emit = getattr(journal, "emit", None)
    if callable(emit):
        emit("decomp_atom_refused", atom=atom_id, reason=reason)
    return AtomRefused(reason, atom_id)


def enabled() -> bool:
    return execution.decomp_atoms_enabled()


def _require_text(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")


def _require_digest(value: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("source digest must be a SHA-256 hex digest")


def _sha256(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()


@dataclass(frozen=True, slots=True)
class PublicSpan(SourceSpan):
    quote: str

    def __post_init__(self) -> None:
        SourceSpan.__post_init__(self)
        _require_text(self.quote, "public quote")
        if len(self.quote.encode("utf-8")) != self.end_byte - self.start_byte:
            raise ValueError("public quote length differs from its byte span")

    @classmethod
    def from_source(cls, source_id: str, source: str, start_byte: int, end_byte: int) -> PublicSpan:
        """Build a span from host-owned text and whole-clause UTF-8 byte offsets."""
        content = source.encode("utf-8")
        if (type(start_byte) is not int or type(end_byte) is not int
                or not 0 <= start_byte < end_byte <= len(content)):
            raise ValueError("public clause lies outside the source document")
        return cls(source_id, _sha256(content), start_byte, end_byte,
                   content[start_byte:end_byte].decode("utf-8"))

    def verify(self, public_sources: Mapping[str, str]) -> None:
        source = public_sources.get(self.source_id)
        if source is None:
            raise ValueError("public source is unavailable")
        content = source.encode("utf-8")
        if (_sha256(content) != self.source_sha256
                or content[self.start_byte:self.end_byte] != self.quote.encode("utf-8")):
            raise ValueError("public quote differs from the frozen source span")


@dataclass(frozen=True, slots=True)
class Operand:
    label: str
    symbol: str | None = None

    def __post_init__(self) -> None:
        _require_text(self.label, "operand label")
        if self.symbol is not None:
            _require_text(self.symbol, "operand symbol")


def _json_literal(value: JSONValue) -> str:
    # Round-trip to Python literal types, including a canonical dictionary key order.
    return repr(json.loads(json.dumps(value, sort_keys=True, allow_nan=False)))


@dataclass(frozen=True, slots=True)
class Expectation:
    value: JSONValue
    basis: PublicSpan

    def __post_init__(self) -> None:
        if not isinstance(self.basis, PublicSpan):
            raise TypeError("expected value requires a public basis")
        _json_literal(self.value)


def _dotted_name(name: str) -> bool:
    return isinstance(name, str) and all(
        part.isidentifier() and not keyword.iskeyword(part) for part in name.split(".")
    )


@dataclass(frozen=True, slots=True)
class ExpectedResult:
    kind: Literal["returns", "raises", "succeeds"]
    value: JSONValue

    def __post_init__(self) -> None:
        if self.kind == "raises":
            if not isinstance(self.value, str) or not _dotted_name(self.value):
                raise ValueError("expected exception must be a Python name")
        elif self.kind == "succeeds":
            if self.value is not None:
                raise ValueError("success without a return expectation requires a null value")
        elif self.kind != "returns":
            raise ValueError("unknown expected result kind")
        _json_literal(self.value)


def _expression(source: str) -> str:
    _require_text(source, "recipe expression")
    try:
        tree = ast.parse(f"(\n{source}\n)", mode="eval")
        compile(tree, "<state sequence>", "eval")
    except SyntaxError as error:
        raise ValueError("invalid recipe expression") from error
    return f"({ast.unparse(tree)})"


@dataclass(frozen=True, slots=True)
class RetryStep:
    operation: str
    expected_result: ExpectedResult
    after_observation: str
    expected_state: JSONValue
    basis: PublicSpan

    def __post_init__(self) -> None:
        if not isinstance(self.basis, PublicSpan):
            raise TypeError("retry requires a public basis")
        if not isinstance(self.expected_result, ExpectedResult):
            raise TypeError("retry requires an expected result")
        _expression(self.operation)
        _expression(self.after_observation)
        _json_literal(self.expected_state)


@dataclass(frozen=True, slots=True)
class StateSequence:
    imports: tuple[str, ...]
    setup: str
    before_observation: str
    trigger: str
    expected_result: ExpectedResult
    after_observation: str
    retry: RetryStep | None = None

    def __post_init__(self) -> None:
        if any(not _dotted_name(name) or name.split(".")[0] == "state"
               or name.startswith("_atom_") for name in self.imports):
            raise ValueError("recipe imports must be dotted module names outside reserved bindings")
        if not isinstance(self.expected_result, ExpectedResult):
            raise TypeError("trigger requires an expected result")
        if self.retry is not None and not isinstance(self.retry, RetryStep):
            raise ValueError("invalid retry step")
        for expression in (self.setup, self.before_observation, self.trigger, self.after_observation):
            _expression(expression)


def _state_comparison(value: JSONValue) -> tuple[str, str]:
    if value == "unchanged":
        return "_atom_after", "_atom_before"
    if value == "changed":
        return "_atom_after != _atom_before", "True"
    if isinstance(value, dict) and value.keys() == {"equals"}:
        return "_atom_after", _json_literal(value["equals"])
    raise ValueError("expected state must be unchanged, changed, or an equals literal")


@dataclass(frozen=True, slots=True)
class TestSource:
    path: str
    code: str
    framework: Literal["pytest"]


@dataclass(frozen=True, slots=True)
class Validity:
    generator_version: str
    labels: dict[str, ValidityLabel]
    kept: bool

    def __post_init__(self) -> None:
        if not isinstance(self.generator_version, str) or type(self.kept) is not bool:
            raise ValueError("validity requires a generator version string and a boolean kept flag")
        if not isinstance(self.labels, dict) or any(
            not isinstance(key, str) or type(value) not in (str, bool, int, float)
            or (isinstance(value, float) and not math.isfinite(value))
            for key, value in self.labels.items()
        ):
            raise ValueError("validity labels must be a JSON object of strings, booleans, or numbers")
        object.__setattr__(self, "labels", self.labels.copy())


@dataclass(frozen=True, slots=True)
class Atom:
    atom_id: str
    clause: str
    source: PublicSpan
    kind: AtomKind
    operands: tuple[Operand, ...]
    expected: Expectation
    revision: str
    recipe: StateSequence | None = None
    edges: tuple[Relation, ...] = ()
    test_source: TestSource | None = None
    validity: Validity | None = None

    def __post_init__(self) -> None:
        for field in ("atom_id", "clause", "revision"):
            _require_text(getattr(self, field), field)
        if not re.fullmatch(r"[A-Za-z0-9_.:-]+", self.atom_id):
            raise ValueError("invalid atom id")
        if not isinstance(self.source, PublicSpan) or not isinstance(self.expected, Expectation):
            raise TypeError("atom requires a public source and a grounded expected value")
        if self.kind not in ("value", "relation", "state_sequence"):
            raise ValueError("invalid atom kind")
        if self.validity is not None and not isinstance(self.validity, Validity):
            raise TypeError("invalid atom validity")
        if self.test_source is not None:
            if not isinstance(self.test_source, TestSource) or self.recipe is not None:
                raise ValueError("test source and recipe are mutually exclusive")
        elif self.kind == "state_sequence":
            if not isinstance(self.recipe, StateSequence):
                raise ValueError("state sequence atom requires a recipe or test source")
            _state_comparison(self.expected.value)
        elif self.recipe is not None:
            raise ValueError("invalid atom kind or recipe")

    def to_record(self) -> dict[str, object]:
        """Return a record ready for JSON serialization."""
        record = asdict(self)
        for field in ("test_source", "validity"):
            if record[field] is None:
                del record[field]
        return record


def _verify_grounding(atom: Atom, public_sources: Mapping[str, str]) -> None:
    spans = [atom.source, atom.expected.basis]
    if atom.recipe is not None and atom.recipe.retry is not None:
        spans.append(atom.recipe.retry.basis)
    for span in dict.fromkeys(spans):
        span.verify(public_sources)


def validate_atom(atom: Atom, public_sources: Mapping[str, str], *, journal: object = None) -> None:
    """Apply the public grounding and validity gates before rendering a test."""
    _verify_grounding(atom, public_sources)
    if atom.validity is not None and not atom.validity.kept:
        raise _refusal(atom.atom_id, "validity_not_kept", journal)


def _parse_recipe(*, imports, setup, before_observation, trigger, expected_result,
                  after_observation, retry=None) -> StateSequence:
    if not isinstance(imports, (list, tuple)):
        raise TypeError("recipe imports must be an array")
    retry_step = None
    if retry is not None:
        retry_step = RetryStep(**{
            **retry,
            "expected_result": ExpectedResult(**retry["expected_result"]),
            "basis": PublicSpan(**retry["basis"]),
        })
    return StateSequence(tuple(imports), setup, before_observation, trigger,
                         ExpectedResult(**expected_result), after_observation, retry_step)


def parse_atom(record: Mapping[str, object], public_sources: Mapping[str, str] | None = None) -> Atom:
    """Decode an atom record and verify its public grounding when supplied."""
    try:
        expected = record["expected"]
        recipe = record.get("recipe")
        if not isinstance(record["operands"], (list, tuple)) or not isinstance(record.get("edges", ()), (list, tuple)):
            raise TypeError("operands and edges must be arrays")
        atom = Atom(**{
            **record,
            "source": PublicSpan(**record["source"]),
            "operands": tuple(Operand(**row) for row in record["operands"]),
            "expected": Expectation(**{**expected, "basis": PublicSpan(**expected["basis"])}),
            "recipe": _parse_recipe(**recipe) if recipe is not None else None,
            "edges": tuple(Relation(**row) for row in record.get("edges", ())),
            "test_source": TestSource(**record["test_source"]) if "test_source" in record else None,
            "validity": Validity(**record["validity"]) if "validity" in record else None,
        })
    except (KeyError, TypeError) as error:
        raise ValueError("invalid atom record or missing public basis") from error
    if public_sources is not None:
        _verify_grounding(atom, public_sources)
    return atom


@dataclass(frozen=True, slots=True)
class TestFile:
    atom_id: str
    witness_id: str
    source: str
    authored_path: str | None = None
    test_name: str | None = None
    assertion_line: int = 0

    def __post_init__(self) -> None:
        _require_text(self.atom_id, "atom id")
        if not isinstance(self.witness_id, str) or re.fullmatch(r"O[1-9][0-9]*", self.witness_id) is None:
            raise ValueError("invalid witness id")
        _require_text(self.source, "test source")

    @property
    def path(self) -> str:
        return self.authored_path or f"tests/_witness/test_W_{self.witness_id}.py"

    @property
    def node_id(self) -> str:
        return f"{self.path}::{self.test_name or f'test_{self.witness_id}_behavior'}"

    @property
    def source_digest(self) -> str:
        return _sha256(self.source.encode("utf-8"))

    def witness_record(self) -> dict[str, str]:
        return {
            "path": self.path, "sha256": self.source_digest, "status": "authored",
            "decomp_atom": self.atom_id, "source": self.source,
        }


def render_atom(atom: Atom, witness_id: str, public_sources: Mapping[str, str], *,
                journal: object = None) -> TestFile:
    """Render a recipe or select the test in unchanged authored Python bytes."""
    validate_atom(atom, public_sources, journal=journal)
    return _render_atom(atom, witness_id, journal)


def _render_atom(atom: Atom, witness_id: str, journal: object) -> TestFile:
    if atom.test_source is None:
        if atom.recipe is None:
            raise _refusal(atom.atom_id, "missing_test_source", journal)
        return _render_sequence(atom, witness_id, atom.recipe)

    source = atom.test_source
    if source.framework != "pytest":
        raise _refusal(atom.atom_id, "unsupported_framework", journal)
    if not witnesses.is_witness_path(source.path) or not witnesses._canonical_witness_relative(source.path):
        raise _refusal(atom.atom_id, "invalid_test_path", journal)
    try:
        _require_text(source.code, "test source")
        encoded = source.code.encode("utf-8")
        compile(encoded, source.path, "exec", dont_inherit=True)
        tree = ast.parse(encoded, filename=source.path)
    except (SyntaxError, ValueError, OverflowError, RecursionError) as error:
        raise _refusal(atom.atom_id, "invalid_test_syntax", journal) from error
    candidates = witnesses._python_test_candidates(tree)
    if candidates is None or len(candidates) != 1:
        raise _refusal(atom.atom_id, "selector_count", journal)
    (test, test_class), = candidates
    name = f"{test_class.name}::{test.name}" if test_class else test.name
    line = min((node.lineno for node in ast.walk(test) if isinstance(node, ast.Assert)), default=test.lineno)
    return TestFile(atom.atom_id, witness_id, source.code, source.path, name, line)


_ATTEMPT = """\
def _atom_attempt(operation, expected_error=(), *, observe_result=True):
    try:
        value = operation()
    except expected_error:
        return ("raises", None)
    return ("returns", _atom_snapshot(value) if observe_result else None)
"""


def _render_result(operation: str, expected: ExpectedResult) -> tuple[str, str]:
    call = f"_atom_attempt(lambda: {_expression(operation)}"
    if expected.kind == "raises":
        return f"{call}, {expected.value})", '("raises", None)'
    if expected.kind == "succeeds":
        return f"{call}, observe_result=False)", '("returns", None)'
    return f"{call})", f'("returns", {_json_literal(expected.value)})'


def render_state_sequence(atom: Atom, witness_id: str, public_sources: Mapping[str, str], *,
                          journal: object = None) -> TestFile:
    """Render one isolated pytest node without running or writing anything."""
    validate_atom(atom, public_sources, journal=journal)
    recipe = atom.recipe
    if recipe is None:
        raise ValueError("rendering requires a state sequence atom")
    return _render_sequence(atom, witness_id, recipe)


def _render_sequence(atom: Atom, witness_id: str, recipe: StateSequence) -> TestFile:
    node = f"test_{witness_id}_behavior"
    imports = [f"import {module}" for module in sorted(set(recipe.imports))]
    trigger, expected_result = _render_result(recipe.trigger, recipe.expected_result)
    actual_state, expected_state = _state_comparison(atom.expected.value)
    actual = ["_atom_result", actual_state]
    expected = [expected_result, expected_state]
    body = [
        "state, _atom_before = _atom_initial_state",
        f"_atom_result = {trigger}",
        f"_atom_after = _atom_snapshot({_expression(recipe.after_observation)})",
    ]
    if recipe.retry is not None:
        retry = recipe.retry
        operation, expected_retry = _render_result(retry.operation, retry.expected_result)
        body.extend([
            f"_atom_retry_result = {operation}",
            f"_atom_after_retry = _atom_snapshot({_expression(retry.after_observation)})",
        ])
        actual.extend(["_atom_retry_result", "_atom_after_retry"])
        expected.extend([expected_retry, _json_literal(retry.expected_state)])
    body.append(f"assert ({', '.join(actual)}) == ({', '.join(expected)})")
    source = "\n".join([
        "from copy import deepcopy as _atom_snapshot",
        "from pytest import fixture as _atom_fixture",
        *imports,
        "",
        "",
        _ATTEMPT,
        "",
        "@_atom_fixture",
        "def _atom_initial_state():",
        f"    state = {_expression(recipe.setup)}",
        f"    return state, _atom_snapshot({_expression(recipe.before_observation)})",
        "",
        "",
        f"def {node}(_atom_initial_state):",
        *("    " + line for line in body),
        "",
    ])
    return TestFile(atom.atom_id, witness_id, source, test_name=node,
                    assertion_line=len(source.splitlines()))


@dataclass(frozen=True, slots=True)
class AdmitResult:
    registered: list[str]
    refused: list[AtomRefused]


def admit_atoms(state: dict, records: Iterable[Mapping[str, object]],
                public_sources: Mapping[str, str], *, journal: object) -> AdmitResult:
    """Admit grounded, kept TESTMAKER records to the shared witness rail.

    Return newly registered atom IDs and per-record refusals. An already
    registered digest is a no-op, as is a second TESTMAKER sample for an
    admitted clause and qualified test name. A new digest replaces the same
    atom's registration. With the switch off, inputs are left untouched.
    """
    result = AdmitResult([], [])
    if not enabled():
        return result

    for record in records:
        try:
            atom = _admission_atom(record, public_sources, journal)
            if _register_rendered_atom(state, atom, journal):
                result.registered.append(atom.atom_id)
        except AtomRefused as error:
            result.refused.append(error)
    return result


def _admission_atom(record: Mapping[str, object], public_sources: Mapping[str, str],
                    journal: object) -> Atom:
    ident = record.get("atom_id") if isinstance(record, Mapping) else ""
    try:
        atom = parse_atom(record)
    except (TypeError, ValueError, OverflowError, RecursionError) as error:
        raise _refusal(ident if isinstance(ident, str) else "", "invalid_record", journal) from error
    try:
        validate_atom(atom, public_sources, journal=journal)
    except AtomRefused:
        raise
    except (TypeError, ValueError) as error:
        raise _refusal(atom.atom_id, "invalid_grounding", journal) from error
    return atom


def atom_witness_slot(atom_id: str) -> str:
    """Content-derived witness ID for an atom: stable across repairs, lock-free.

    Separate from the small sequential obligation IDs used by blind witnesses.
    """
    return f"O{int(_sha256(atom_id.encode())[:32], 16) + 1}"


def atom_witness_path(atom_id: str) -> str:
    """Canonical host-owned test path for an atom's single generated test."""
    return f"tests/_witness/test_W_{atom_witness_slot(atom_id)}.py"


def _register_rendered_atom(state: dict, atom: Atom, journal: object) -> bool:
    ident = atom.atom_id
    # Recipe slots are stable across repairs and separate from sequential blind witness IDs.
    recipe_slot = atom_witness_slot(ident)
    test = _render_atom(atom, recipe_slot, journal)
    if test.authored_path is not None:
        filename = test.path.rsplit("/", 1)[-1]
        test = replace(test, witness_id=filename.removeprefix("test_W_").removesuffix(".py"))
    bindings = execution.atom_checks(state)
    previous = bindings.get(ident, {})
    record = test.witness_record()
    if previous.get("sha256") == record["sha256"]:
        return False

    basis = atom.expected.basis
    public_basis = f"{basis.source_sha256}:{basis.start_byte}:{basis.end_byte}"
    if (test.authored_path is not None and atom.validity is not None
            and atom.validity.generator_version == TESTMAKER_GENERATOR_VERSION):
        # Samples of the same clause can author the same qualified pytest name
        # in different modules. Keep the first admitted binding and its bytes.
        selector = test.node_id.partition("::")[2]
        if any(other != ident and binding["public_basis"] == public_basis
               and binding["node"].partition("::")[2] == selector
               and (binding.get("validity") or {}).get("generator_version") == TESTMAKER_GENERATOR_VERSION
               for other, binding in bindings.items()):
            return False

    witness_records = witnesses._witness_records(state)
    for slot in {ident, test.witness_id}:
        existing = witness_records.get(slot)
        if existing is not None and (
            not isinstance(existing, Mapping) or existing.get("decomp_atom") != ident
        ):
            raise _refusal(ident, "witness_slot_taken", journal)
    if any(other != ident and binding["path"] == test.path for other, binding in bindings.items()):
        raise _refusal(ident, "witness_slot_taken", journal)

    execution.register_atom_check(
        state, atom=ident, node=test.node_id, source_digest=record["sha256"],
        public_basis=public_basis,
        assertion_line=test.assertion_line, witness_id=test.witness_id,
        validity=asdict(atom.validity) if atom.validity is not None else None,
    )
    if state.get(witnesses.WITNESS_STATE_KEY) is not witness_records or not isinstance(witness_records, dict):
        state[witnesses.WITNESS_STATE_KEY] = dict(witness_records)
    witnesses._store_record(state, test.witness_id, record)
    old_slot = previous.get("witness_id")
    old_record = witness_records.get(old_slot)
    if (old_slot != test.witness_id and isinstance(old_record, Mapping)
            and old_record.get("decomp_atom") == ident):
        del state[witnesses.WITNESS_STATE_KEY][old_slot]
    return True


@dataclass(frozen=True, slots=True)
class AtomReceipt:
    atom_id: str
    node_id: str
    revision: str
    source_digest: str
    outcome: Literal["pass", "product_red"]
    witness_receipt_id: str
    validity: Validity | None = None

    def __post_init__(self) -> None:
        for field in ("atom_id", "node_id", "revision", "witness_receipt_id"):
            _require_text(getattr(self, field), field)
        _require_digest(self.source_digest)
        if self.outcome not in ("pass", "product_red"):
            raise ValueError("atom receipt requires a reached test verdict")


def bind_receipt(state: dict, verdict: execution.WitnessVerdict) -> AtomReceipt:
    """Project a current routed verdict with its admitted source digest and validity."""
    binding = execution.atom_checks(state).get(verdict.obligation_id, {})
    if ("witness_id" not in binding or verdict not in execution.current_verdicts(state)
            or verdict.outcome not in ("pass", "product_red")):
        raise ValueError("witness verdict does not establish this atom on the current revision")
    validity = binding.get("validity")
    return AtomReceipt(verdict.obligation_id, verdict.node_id, verdict.revision, binding["sha256"],
                       verdict.outcome, verdict.receipt_id, Validity(**validity) if validity is not None else None)


def stale_atoms(state: dict, *, current_revision: str) -> tuple[str, ...]:
    """Return admitted IDs missing a reached receipt on the requested revision."""
    if not enabled():
        return ()
    reached = {row.obligation_id for row in execution.current_verdicts(state)
               if row.revision == current_revision and row.outcome in ("pass", "product_red")}
    return tuple(ident for ident, binding in execution.atom_checks(state).items()
                 if "witness_id" in binding and ident not in reached)
