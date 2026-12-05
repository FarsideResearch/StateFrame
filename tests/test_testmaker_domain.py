"""Keep product-defined domain failures tied to the input and execution site."""

import sys
from textwrap import dedent, indent

import pytest
from kernel_testmaker_domain import DomainErrors, FailureSite, domain_label
from kernel_testmaker_exec import execute
from kernel_testmaker_filters import InterfaceSources, label


@pytest.fixture
def product(tmp_path):
    (tmp_path / "subject.py").write_text(
        "class UnknownEntry(Exception):\n    pass\n"
        "DynamicError = type('DynamicError', (Exception,), {})\n"
        "def lookup(key):\n    raise UnknownEntry(key)\n",
        encoding="utf-8",
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_helper.py").write_text(
        "class UnknownEntry(Exception):\n    pass\n", encoding="utf-8"
    )
    return tmp_path


def _input(product, body, origin=("subject.py", "UnknownEntry"), call_index=0):
    source = "def test_o1_lookup():\n" + indent(body, "    ")
    calls = [
        (line, text)
        for line, text in enumerate(source.splitlines(), 1)
        if "lookup(" in text and not text.startswith("def ")
    ]
    line, text = calls[call_index]
    return DomainErrors(product, source).evidence(
        "test_o1_lookup",
        FailureSite(origin, line, text.index("lookup(")),
        origin[1] if isinstance(origin, tuple) else "UnknownEntry",
    )


@pytest.mark.parametrize(
    ("body", "value"),
    [
        ("lookup('no-such-entry')", "Y"),
        ("assert verify(lookup('unknown-key'))", "Y"),
        ("lookup(entry_id='abc123')", "Y"),
        ("key = 'missing-key'\nlookup(key)", "Y"),
        ("lookup('missing-key')\nregister('missing-key')", "Y"),
        ("add('missing-key'); lookup('missing-key')", "N"),
        ("key = 'missing-key'\nregister(entry_id=key)\nlookup(key)", "N"),
        ("key = create_entry()\nlookup(entry_id=key)", "N"),
        ("entry = create_entry()\nlookup(entry_id=entry.id)", "N"),
        ("entry = create_entry()\nlookup(entry_id=entry['id'])", "N"),
        (
            "from subject import register as seed\nseed('missing-key')\nlookup('missing-key')",
            "N",
        ),
        ("lookup('ordinary payload')", "N"),
        ("lookup(entry_id=compute())", "UNKNOWN"),
        ("if condition():\n    key = 'unknown-key'\nlookup(key)", "UNKNOWN"),
        (
            "if condition():\n    register('missing-key')\nlookup('missing-key')",
            "UNKNOWN",
        ),
        ("key = 'unknown-key'\nfor key in entries:\n    lookup(key)", "UNKNOWN"),
    ],
)
def test_uncreated_identifier(product, body, value):
    assert (
        domain_label((_input(product, body),), "Return the configured record.") == value
    )


@pytest.mark.parametrize(
    ("before", "value"),
    [
        ("unit = obtain()\nunit.lookup('missing-key')", "N"),
        ("unit = obtain()\nassert unit.lookup(key) == 3", "N"),
        ("unit = obtain()\ncondition() and unit.lookup(key)", "Y"),
        ("unit = obtain()\nwith guard():\n    unit.lookup(key)", "Y"),
        ("unit = obtain()\nunit.lookup(key)\nunit = obtain()", "Y"),
        ("unit = obtain()\nunit.lookup(key)\nassert (unit := obtain())", "Y"),
        ("unit = obtain()\nunit.lookup(key, mode=1)", "Y"),
        ("other.lookup(key)\nunit = obtain()", "Y"),
    ],
)
def test_only_completed_matching_calls_establish_input(product, before, value):
    body = f"key = 'missing-key'\n{before}\nunit.lookup(key)"
    evidence = _input(product, body, call_index=-1)
    assert domain_label((evidence,), "Return the configured record.") == value


@pytest.mark.parametrize(
    ("clause", "origin", "value"),
    [
        ("Accept an UNKNOWN identifier.", ("subject.py", "UnknownEntry"), "N"),
        ("Accept UnknownEntry values.", ("subject.py", "UnknownEntry"), "N"),
        (
            "Return a default value for missing keys.",
            ("subject.py", "UnknownEntry"),
            "N",
        ),
        (
            "Return a fallback record for 'missing-id'.",
            ("subject.py", "UnknownEntry"),
            "N",
        ),
        (
            "Return the configured record.",
            ("tests/test_helper.py", "UnknownEntry"),
            "N",
        ),
        ("Return the configured record.", ("subject.py", "DynamicError"), "N"),
        ("Return the configured record.", False, "N"),
        ("Return the configured record.", None, "UNKNOWN"),
        ("", ("subject.py", "UnknownEntry"), "UNKNOWN"),
    ],
)
def test_clause_and_exception_provenance(product, clause, origin, value):
    assert (
        domain_label((_input(product, "lookup('missing-id')", origin),), clause)
        == value
    )


def test_one_domain_failure_does_not_hide_another(product):
    body = "lookup('missing-id')"
    evidence = (_input(product, body), _input(product, body, False))
    assert domain_label(evidence, "Return the configured record.") == "N"


def test_explicit_raise_does_not_make_a_domain_failure(product):
    analysis = DomainErrors(
        product, "def test_o1_lookup():\n    raise UnknownEntry('missing-id')\n"
    )
    assert (
        analysis.evidence(
            "test_o1_lookup",
            FailureSite(("subject.py", "UnknownEntry"), 2, 4),
            "UnknownEntry",
        ).label
        == "N"
    )


def test_pytest_provenance_is_carried_into_lenient_admission(product, monkeypatch):
    monkeypatch.delenv("STATEFRAME_TESTMAKER_FILTER", raising=False)
    result = execute(
        product,
        "test_generated.py",
        dedent("""
        from subject import lookup
        def test_o1_lookup():
            assert lookup('missing-id') == 3
        def test_o2_ordinary():
            assert lookup('ordinary payload') == 3
        def test_o3_assertion():
            assert False
    """),
        python=sys.executable,
    )
    rows = label(
        {"a": result},
        None,
        InterfaceSources(
            "8. Return the configured record.\n9. Accept missing keys.",
            "",
            set(),
            clause_text="Return the configured record.",
        ),
    )
    assert [(row.verdict, row.f_domain_err, row.kept) for row in rows] == [
        ("RED", "Y", False),
        ("RED", "N", True),
        ("RED", "N", True),
    ]
    allowed = label(
        {"a": result}, None, InterfaceSources("Accept missing keys.", "", set())
    )
    assert all(row.kept for row in allowed)


def test_keeps_failure_after_completed_operation(tmp_path, monkeypatch):
    monkeypatch.delenv("STATEFRAME_TESTMAKER_FILTER", raising=False)
    package = tmp_path / "sample"
    package.mkdir()
    (package / "__init__.py").write_text(
        dedent("""
        class RepeatOperation(Exception):
            pass

        class Unit:
            def __init__(self, amount):
                self.remaining = amount
                self.seen = set()

            def apply(self, amount, *, key):
                if key in self.seen:
                    raise RepeatOperation(key)
                self.remaining -= amount
                self.seen.add(key)
                return self.remaining
        """),
        encoding="utf-8",
    )
    result = execute(
        tmp_path,
        "test_generated.py",
        dedent("""
        from sample import Unit

        def test_o1_case():
            key = "sample-1"
            unit = Unit(5)
            assert unit.remaining == 5
            assert unit.apply(5, key=key) == 0
            assert unit.remaining == 0
            assert unit.apply(5, key=key) == 0
            assert unit.remaining == 0
        """),
        python=sys.executable,
    )
    (row,) = label(
        {"a": result},
        None,
        InterfaceSources("Return the same result on retry.", "", set()),
    )
    assert (row.verdict, row.exc_type) == ("RED", "RepeatOperation")
    assert (row.f_domain_err, row.kept) == ("N", True)
