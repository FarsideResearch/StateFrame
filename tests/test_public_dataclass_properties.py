"""Exercise only static public declarations and the pre-existing author prompt."""

import ast

import pytest

from stateframe.engine import kernel_blind_witness as witness

DIRECT = "from dataclasses import dataclass\n"
GETTER = "    @property\n    def total(self) -> int:\n        return unseen_body\n"


def source(imports=DIRECT, decorator="@dataclass", body=GETTER, suffix="", bases=""):
    return f"{imports}{decorator}\nclass Invoice{bases}:\n{body}{suffix}"


@pytest.mark.parametrize(
    ("imports", "decorator"),
    [
        (DIRECT, "@dataclass"),
        (DIRECT, "@dataclass()"),
        (DIRECT, "@dataclass(frozen=True)"),
        (DIRECT, "@dataclass(slots=True, kw_only=True)"),
        (DIRECT, "@dataclass(eq=False, order=False, init=False)"),
        ("from dataclasses import dataclass as record\n", "@record(frozen=True)"),
        ("import dataclasses as dc\n", "@dc.dataclass(slots=True, frozen=True)"),
        ("import dataclasses\n", "@dataclasses.dataclass"),
    ],
)
def test_property_in_public_signature_and_author_prompt(tmp_path, imports, decorator):
    body = (
        "    lines: tuple[int, ...]\n" + GETTER + "    def send(self) -> None: pass\n"
    )
    (tmp_path / "billing.py").write_text(source(imports, decorator, body))
    expected = "property billing.Invoice.total: int"
    signature = witness._public_api_signatures(tmp_path)
    assert signature.splitlines() == [
        "class billing.Invoice",
        "    lines: tuple[int, ...]",
        expected,
        "def billing.Invoice.send(self) -> None",
    ]
    prompt = witness.author_input("Use invoices.", {}, tmp_path)
    assert (
        expected in prompt
        and "Invoice.total(" not in prompt
        and "unseen_body" not in prompt
    )


@pytest.mark.parametrize(
    "code",
    [
        source(imports=""),
        source(imports="from .dataclasses import dataclass\n"),
        source(imports="from elsewhere import dataclass\n"),
        source(
            imports="import elsewhere as dataclasses\n",
            decorator="@dataclasses.dataclass",
        ),
        source(imports="from dataclasses import *\n"),
        source(imports=DIRECT + "from unknown import *\n"),
        source(imports="if allow:\n    from dataclasses import dataclass\n"),
        source(imports="", suffix=DIRECT),
        source(imports=DIRECT + "dataclass=wrapper\n"),
        source(imports=DIRECT + "del dataclass\n"),
        source(imports=DIRECT + "def dataclass(cls): return cls\n"),
        source(imports=DIRECT + "if allow:\n    dataclass=wrapper\n"),
        source(
            imports=DIRECT
            + "def replace():\n    global dataclass\n    dataclass=wrapper\nreplace()\n"
        ),
        source(
            imports="import dataclasses as dc\ndc=other\n", decorator="@dc.dataclass"
        ),
        source(
            imports="import dataclasses as dc\ndc.dataclass=other\n",
            decorator="@dc.dataclass",
        ),
        source(
            imports="import dataclasses as dc\nsetattr(dc,'dataclass',other)\n",
            decorator="@dc.dataclass",
        ),
        source(
            imports="import dataclasses as dc\nimport dataclasses as alias\ndel alias.dataclass\n",
            decorator="@dc.dataclass",
        ),
        source(decorator="@dataclass\n@other"),
        source(decorator="@other\n@dataclass"),
        source(decorator="@dataclass(Invoice)"),
        source(decorator="@dataclass(*args)"),
        source(decorator="@dataclass(**kwargs)"),
        source(decorator="@dataclass(frozen=choice())"),
        source(decorator="@dataclass(frozen=1)"),
        source(decorator="@dataclass(unknown=True)"),
        source(decorator="@dataclass(order=True,eq=False)"),
        source(decorator="@dataclass(weakref_slot=True)"),
        source(decorator="@dataclass(frozen=True,frozen=False)"),
        source(bases="(Parent)"),
        source(bases="(metaclass=Meta)"),
        source(suffix="Invoice=make()\n"),
        source(suffix="Invoice.total = alternate\n"),
        source(suffix="setattr(Invoice, 'total', alternate)\n"),
        source(
            body="    if flag:\n        total: int\n" + GETTER,
            decorator="@dataclass(slots=True)",
        ),
        source(imports=DIRECT + "def bind(x=(dataclass:=factory)): pass\n"),
        source(body="    property=other\n" + GETTER),
        source(body="    @custom\n" + GETTER),
        source(body=GETTER + "    def total(self): return 4\n"),
        source(body=GETTER + "    total = None\n"),
        source(body="    total: int\n" + GETTER, decorator="@dataclass(slots=True)"),
        source(imports=DIRECT + "property=custom\n"),
        source(
            imports=DIRECT + "import builtins as b\nb.property=other\n",
            body=GETTER.replace("@property", "@b.property"),
        ),
    ],
)
def test_unproven_decorators_or_bindings_keep_original_fallback(code):
    assert witness._property_getters(ast.parse(code)) == {}


def test_no_property_assumption_for_local_library(tmp_path):
    (tmp_path / "dataclasses.py").write_text(
        "raise RuntimeError('must never execute')\n"
    )
    (tmp_path / "billing.py").write_text(source())
    text = witness._public_api_signatures(tmp_path)
    assert "def billing.Invoice.total(self) -> int" in text
    assert "property billing.Invoice.total" not in text


def test_local_package_above_src(tmp_path):
    package = tmp_path / "dataclasses"
    package.mkdir()
    (package / "__init__.py").write_text("raise RuntimeError('must never execute')\n")
    src = tmp_path / "src"
    src.mkdir()
    (src / "billing.py").write_text(source())
    assert "def billing.Invoice.total(self) -> int" in witness._public_api_signatures(
        tmp_path
    )


def test_dataclass_getter_override_hides_setter_and_keeps_resume(tmp_path):
    body = """    @prop
    def total(self) -> int: return 1
    @total.getter
    def total(self) -> float:
        \"\"\"Current total.\"\"\"
        return 9.0
    @total.setter
    def total(self, value) -> None:
        \"\"\"Private setter description.\"\"\"
"""
    (tmp_path / "billing.py").write_text(
        source(DIRECT + "from builtins import property as prop\n", body=body)
    )
    actual = witness._public_api_signatures(tmp_path)
    assert (
        actual
        == "class billing.Invoice\nproperty billing.Invoice.total: float — Current total."
    )
    old = "def billing.Invoice.total(self) -> int"
    resumed = witness.author_input("Use invoices.", {}, tmp_path, api_signatures=old)
    assert old in resumed and "property billing.Invoice.total" not in resumed


def test_property_shadow_does_not_contaminate_other_modules(tmp_path):
    (tmp_path / "one.py").write_text(source(DIRECT + "property = custom\n"))
    (tmp_path / "two.py").write_text(
        source(
            DIRECT + "import builtins as b\n",
            body=GETTER.replace("@property", "@b.property"),
        )
    )
    text = witness._public_api_signatures(tmp_path)
    assert "def one.Invoice.total(self) -> int" in text
    assert "property two.Invoice.total: int" in text
