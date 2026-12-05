"""Acceptance cases for the deterministic TESTMAKER construction gate."""

import sys
from textwrap import dedent

import pytest
from kernel_testmaker_atoms import build_atoms
from kernel_testmaker_exec import execute
from kernel_testmaker_filters import (
    InterfaceSources,
    LabeledTest,
    label,
    precision_refusal,
)


@pytest.fixture
def snapshot(tmp_path):
    package = tmp_path / "surface"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from .core import Device as Device, configure as configure\n", encoding="utf-8"
    )
    (package / "core.py").write_text(
        dedent("""
        from dataclasses import dataclass, field

        class Device:
            def __init__(self, label, /, *, active=False):
                self.label = label

            def observe(self):
                return 3

        class Alternate:
            def observe(self):
                return 6

        @dataclass
        class Reading:
            value: int
            offset: int = field(default=0)

        def configure(value, /, *, limit=1):
            return value
    """),
        encoding="utf-8",
    )
    (package / "dynamic.py").write_text(
        "def __getattr__(name):\n    return make_value(name)\n", encoding="utf-8"
    )
    return tmp_path


def _atom(clause, source, *, kept=True):
    issue = f"# Public request\n\n7. {clause}\n"
    row = LabeledTest("a", "test_o1_case", 1, "RED", "", "N", "", "Y", "N", kept)
    (atom,) = build_atoms(issue, 7, [row], {"a": ("test_generated.py", dedent(source))})
    return atom, issue


@pytest.mark.parametrize(
    ("clause", "source", "refusal"),
    [
        (
            "Make the result observable.",
            """
            from surface import invented
            def test_o1_case():
                assert invented() == 4
            """,
            "wrong_import surface.invented",
        ),
        (
            "Make the result observable.",
            """
            from surface.absent import observe
            def test_o1_case():
                assert observe() == 4
            """,
            "wrong_import surface.absent.observe",
        ),
        (
            "Expose `surface.invented` as a callable API.",
            """
            from surface import invented as public_entry
            def test_o1_case():
                assert public_entry() == 4
            """,
            None,
        ),
        (
            "Expose `surface.absent.observe` as a callable API.",
            """
            from surface.absent import observe
            def test_o1_case():
                assert observe() == 4
            """,
            None,
        ),
        (
            "Expose `surface.invented` and make `surface.Device.observe` report the result.",
            """
            from surface import Device, invented
            def test_o1_case():
                assert Device(invented()).observe() == 4
            """,
            None,
        ),
        (
            "Make `surface.Device.observe` stable.",
            """
            from surface import Device as Export
            def test_o1_case():
                assert Export("demo").observe() == 4
            """,
            None,
        ),
        (
            "Make observation stable.",
            """
            from surface import Device
            def test_o1_case():
                assert Device(label="demo").observe() == 4
            """,
            "incompatible_arguments surface.core.Device",
        ),
        (
            "Accept `surface.Device(label='demo')`.",
            """
            from surface import Device
            def test_o1_case():
                assert Device(label="demo").label == "demo"
            """,
            None,
        ),
        (
            "Accept an `enabled` keyword in `surface.Device`.",
            """
            from surface import Device
            def test_o1_case():
                assert Device("demo", enabled=True).observe() == 4
            """,
            None,
        ),
        (
            "Accept an `enabled` keyword in `surface.Device`.",
            """
            from surface import Device
            def test_o1_case():
                assert Device(enabled=True).observe() == 4
            """,
            "incompatible_arguments surface.core.Device",
        ),
        (
            "Make the reading available.",
            """
            from surface.core import Reading
            def test_o1_case():
                assert Reading().value == 4
            """,
            "incompatible_arguments surface.core.Reading",
        ),
        (
            "Make observation stable.",
            """
            from surface import Device
            def test_o1_case():
                receiver = Device("demo")
                assert receiver.output() == 4
            """,
            "absent_member surface.core.Device.output",
        ),
        (
            "Expose `surface.Device.output`.",
            """
            from surface import Device
            def test_o1_case():
                assert Device("demo").output() == 4
            """,
            None,
        ),
        (
            "Make observation stable.",
            """
            from surface import Device
            def test_o1_case():
                assert Device("demo").observe(unexpected=True) == 4
            """,
            "incompatible_arguments surface.core.Device.observe",
        ),
        (
            "Make `surface.Device.observe` report the result.",
            """
            from surface.core import Alternate
            def local_observation(receiver):
                return receiver.observe()
            def test_o1_case():
                assert local_observation(Alternate()) == 4
            """,
            "wrong_operation surface.core.Alternate.observe != surface.core.Device.observe",
        ),
        (
            "Make `surface.Device.observe` report the result.",
            """
            from surface.core import Alternate
            from surface.dynamic import obtain
            def test_o1_case():
                assert Alternate().observe() == obtain()
            """,
            None,
        ),
        (
            "Make `surface.Device.observe` report the result.",
            """
            from surface.dynamic import obtain
            def test_o1_case():
                assert obtain().observe() == 4
            """,
            None,
        ),
        (
            "Make the result observable.",
            """
            from surface import Device
            def test_o1_case():
                args = ("demo",)
                assert Device(*args).output() == 4
            """,
            None,
        ),
        (
            "Make the result observable.",
            """
            from surface import Device
            def test_o1_case(monkeypatch):
                monkeypatch.setattr(Device, "output", lambda self: 4)
                assert Device("demo").output() == 5
            """,
            None,
        ),
        (
            "Example: `surface.configure(3) == 3`.",
            """
            from surface import configure
            def test_o1_case():
                assert configure(3) == 4
            """,
            "wrong_expectation surface.core.configure",
        ),
        (
            "When the limit is active, `surface.configure(3) == 3`.",
            """
            from surface import configure
            def test_o1_case():
                assert configure(3) == 4
            """,
            None,
        ),
    ],
)
def test_construction_acceptance(snapshot, monkeypatch, clause, source, refusal):
    monkeypatch.delenv("STATEFRAME_TESTMAKER_CONSTRUCTION_CHECK", raising=False)
    atom, issue = _atom(clause, source)
    reason = precision_refusal(atom, snapshot, issue)
    if refusal is None:
        assert reason is None
    else:
        assert reason is not None
        assert reason.startswith(refusal)
        assert " | test " in reason
        assert " | declaration surface/" in reason
        assert " | clause issue:" in reason


def test_switch_off_preserves_admission_inputs(snapshot, monkeypatch):
    atom, issue = _atom(
        "Make the result observable.",
        "from surface import absent\ndef test_o1_case():\n    assert absent() == 4",
    )
    assert precision_refusal(atom, snapshot, issue) is not None
    monkeypatch.setenv("STATEFRAME_TESTMAKER_CONSTRUCTION_CHECK", "off")
    assert precision_refusal(atom, snapshot, issue) is None
    assert atom["validity"]["kept"] is True


def test_check_requires_kept_exact_atom_and_clause(snapshot):
    source = "from surface import absent\ndef test_o1_case():\n    assert absent() == 4"
    atom, issue = _atom("Make the result observable.", source, kept=False)
    assert precision_refusal(atom, snapshot, issue) is None
    atom["validity"]["kept"] = True
    assert precision_refusal(atom, snapshot, issue + "updated") is None
    assert precision_refusal(atom, snapshot, issue).startswith("wrong_import")
    atom["operands"][0]["symbol"] = f"{atom['test_source']['path']}::test_o1_different"
    assert precision_refusal(atom, snapshot, issue) is None


@pytest.mark.parametrize(
    ("method", "exception", "detail"),
    [
        ("combine", "TypeError", "cannot unpack non-iterable int object"),
        ("read", "AttributeError", "has no attribute 'value'"),
    ],
)
def test_keeps_product_internal_failure(
    tmp_path, monkeypatch, method, exception, detail
):
    monkeypatch.delenv("STATEFRAME_TESTMAKER_FILTER", raising=False)
    monkeypatch.delenv("STATEFRAME_TESTMAKER_CONSTRUCTION_CHECK", raising=False)
    package = tmp_path / "sample"
    package.mkdir()
    (package / "__init__.py").write_text(
        dedent("""
        class Unit:
            def measure(self):
                return 3

            def combine(self):
                left, right = self.measure()
                return left + right

            def read(self):
                return self.value
        """),
        encoding="utf-8",
    )
    source = dedent(f"""
        from sample import Unit

        def test_o1_case():
            assert Unit().{method}() == 4
    """)
    filename = "test_generated.py"
    result = execute(tmp_path, filename, source, python=sys.executable)
    (outcome,) = result.tests
    assert (outcome.verdict, outcome.exc_type) == ("RED", exception)
    assert detail in outcome.first_failure

    issue = "1. Make the result observable.\n"
    (row,) = label({"a": result}, None, InterfaceSources(issue, "", set()))
    assert row.kept
    (atom,) = build_atoms(issue, 1, [row], {"a": (filename, source)})
    assert precision_refusal(atom, tmp_path, issue) is None
