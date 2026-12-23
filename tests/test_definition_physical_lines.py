"""Whole-definition edits treat only physical Python newlines as structure."""
import ast

import kernel_jq_class_edit as classes
import pytest

from stateframe.engine.probes import react_repair

SEPARATORS = ("\u2028", "\u2029", "\x85", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e")
ROUTES = {"hosted": {}, "jq_finish": {"STATEFRAME_JQ_FINISH": "on"},
          "frame_integrity": {"STATEFRAME_FRAME_EDIT_INTEGRITY": "on"},
          "legacy_class": {"STATEFRAME_JQ_CLASS_EDIT": "off"}}
SETTINGS = {"STATEFRAME_JQ_CLASS_EDIT": "on", "STATEFRAME_TOKENLAB_EDIT_HARDENING": "on",
            "STATEFRAME_BOUNDARY_CHECKS": "on", "STATEFRAME_EMPIRICAL_FIXES": "on",
            "STATEFRAME_INFLIGHT_FIXES": "on", "STATEFRAME_EDIT_NORMALIZATION": "off",
            "STATEFRAME_EFFECT_BOUNDARY": "off", "STATEFRAME_JQ_FINISH": "off",
            "STATEFRAME_FRAME_EDIT_INTEGRITY": "off"}


@pytest.fixture(params=sorted(ROUTES))
def submit(request, tmp_path, monkeypatch):
    for key, value in {**SETTINGS, **ROUTES[request.param]}.items():
        monkeypatch.setenv(key, value)

    def run(original: str, name: str, payload: str):
        path = tmp_path / "sample.py"
        path.write_bytes(original.encode("utf-8"))
        note = react_repair.replace_fn(path, name, payload, root=tmp_path,
                                       multi_file=True if "." in name else None)
        return note, path.read_bytes().decode("utf-8")

    return run


def nested(body: str) -> str:
    return f"class Outer:\n    class Inner:\n        {body}\n\n    keep = 1\n"


def method(body: str) -> str:
    return f"class Outer:\n    def run(self):\n        {body}\n\n    keep = 1\n"


CASES = {
    "nested_class": (nested("value = 0"), "Outer.Inner", "class Inner:\n    value = {}"),
    "method": (method("return 0"), "Outer.run", "def run(self):\n    return {}"),
    "function": ("def run():\n    return 0\n\nkeep = 1\n", "run", "def run():\n    return {}"),
    "class": ("class Inner:\n    value = 0\n\nkeep = 1\n", "Inner", "class Inner:\n    value = {}"),
}


def literal_of(source: str, name: str) -> object:
    body = ast.parse(source).body
    for part in name.split("."):
        node = next(item for item in body if getattr(item, "name", None) == part)
        body = node.body
    return body[0].value.value if not isinstance(body[0].value, ast.JoinedStr) else \
        "".join(piece.value for piece in body[0].value.values)


@pytest.mark.parametrize("kind", sorted(CASES))
@pytest.mark.parametrize("separator", SEPARATORS)
def test_separator_inside_a_literal_is_data(submit, kind, separator):
    original, name, template = CASES[kind]
    note, result = submit(original, name, template.format(f'"a{separator}b"'))

    assert note.startswith("edit applied."), note
    assert f'"a{separator}b"' in result
    assert literal_of(result, name) == f"a{separator}b"
    assert result.endswith("keep = 1\n")


@pytest.mark.parametrize("kind", sorted(CASES))
@pytest.mark.parametrize("prefix", ["", "r", "f", "rb"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_triple_quoted_lines_survive_reindentation(submit, kind, prefix, newline):
    original, name, template = CASES[kind]
    literal = f'{prefix}"""top\nflush\n      six\n   \n\n  end"""'
    note, result = submit(original.replace("\n", newline), name, template.format(literal))

    assert note.startswith("edit applied."), note
    assert literal.replace("\n", newline) in result
    assert result.count(newline) == len(result.splitlines())
    expected = "top\nflush\n      six\n   \n\n  end"
    assert literal_of(result, name) == (expected.encode() if "b" in prefix else expected)


@pytest.mark.parametrize("kind", sorted(CASES))
def test_over_indented_payload_keeps_literal_lines_as_sent(submit, kind):
    original, name, template = CASES[kind]
    literal = '"""top\nflush\n            deep\n"""'
    payload = "\n".join("        " + line for line in template.format("X").split("\n"))
    note, result = submit(original, name, payload.replace("X", literal))

    assert note.startswith("edit applied."), note
    assert literal in result


@pytest.mark.parametrize("kind", sorted(CASES))
@pytest.mark.parametrize("newline", ["\r\n", "\r"])
@pytest.mark.parametrize("payload_newline", ["\n", "\r\n"])
def test_replacement_adopts_the_file_newline(submit, kind, newline, payload_newline):
    original, name, template = CASES[kind]
    original = original.replace("\n", newline)
    note, result = submit(original, name, template.format("2").replace("\n", payload_newline))

    assert note.startswith("edit applied."), note
    assert result == original.replace(" 0" + newline, " 2" + newline)


@pytest.mark.parametrize("kind", sorted(CASES))
def test_mixed_file_uses_dominant_newline_only_inside_the_definition(submit, kind):
    original, name, template = CASES[kind]
    head = "# head\n"
    tail = "tail = 1\n"
    source = head + original.replace("\n", "\r\n") + tail
    note, result = submit(source, name, template.format('"""a\nb"""'))

    assert note.startswith("edit applied."), note
    assert result.startswith(head)
    assert result.endswith("keep = 1\r\n" + tail)
    assert '"""a\r\nb"""' in result
    assert result.count("\n") - result.count("\r\n") == 2


@pytest.mark.parametrize("kind", sorted(CASES))
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_unchanged_definition_is_a_noop(submit, kind, newline):
    original, name, template = CASES[kind]
    original = original.replace("\n", newline)

    note, result = submit(original, name, template.format("0"))

    assert "NO-OP" in note, note
    assert result == original


@pytest.mark.parametrize("kind", sorted(CASES))
def test_malformed_payload_is_refused(submit, kind):
    original, name, template = CASES[kind]
    original = original.replace("\n", "\r\n")

    note, result = submit(original, name, template.format('"""open'))

    assert not note.startswith("edit applied."), note
    assert result == original


@pytest.mark.parametrize("kind", sorted(CASES))
def test_earlier_separators_and_non_ascii_do_not_shift_the_replaced_span(submit, kind):
    original, name, template = CASES[kind]
    head = '# é\nBEFORE = "x\u2028y\x0cz"\n\n\n'
    original = head + original.replace("= 0", "= 'é0'").replace("return 0", "return 'é0'")
    note, result = submit(original, name, template.format("2"))

    assert note.startswith("edit applied."), note
    assert result == original.replace("'é0'", "2")


def test_decorated_nested_class_keeps_decorators_and_newlines(submit, request):
    original = ("class Outer:\r\n    @staticmethod\r\n    class Inner:\r\n"
                "        value = 0\r\n")
    # The route with class editing off splices from ``class`` and takes a bare payload.
    decorator = "" if "legacy_class" in request.node.name else "@staticmethod\n"
    note, result = submit(original, "Outer.Inner", decorator + "class Inner:\n    value = 2")

    assert note.startswith("edit applied."), note
    assert result == original.replace("= 0", "= 2")


def test_multi_definition_edit_keeps_literals_and_file_newlines(submit):
    original = 'B = "x\u2028y"\r\ndef one():\r\n    return 0\r\n\r\ndef two():\r\n    return 0\r\n'
    payload = ('import os\n\ndef one():\n    return """a\n   \nb"""\n\n'
               'def two():\n    return "c\u2028d"')
    note, result = submit(original, "one", payload)

    assert note.startswith("edit applied."), note
    assert 'B = "x\u2028y"\r\n' in result
    assert '"""a\r\n   \r\nb"""' in result
    assert '"c\u2028d"' in result
    assert "\n" not in result.replace("\r\n", "")
    ast.parse(result)


def test_added_definition_and_alias_follow_the_file_newline(submit):
    original = 'def one():\r\n    return 0\r\n\r\nx = one()\r\n'
    payload = 'def one():\n    return two()\n\ndef two():\n    return """a\n   \nb"""\n\nalias = one'
    note, result = submit(original, "one", payload)

    assert note.startswith("edit applied."), note
    assert '"""a\r\n   \r\nb"""' in result
    assert result.endswith("alias = one\r\n")
    assert "\n" not in result.replace("\r\n", "")
    ast.parse(result)


def test_added_import_is_placed_by_physical_lines(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_INFLIGHT_FIXES", "on")
    current = 'import a  # x\x0cy\r\nDOC = """\u2028\u2028"""\r\nclass C:\r\n    v = 0\r\n'
    plan = classes.prepare_class_edit(current, "C", "import b\nclass C:\n    v = 1",
                                      path=tmp_path / "sample.py")

    assert plan.rejection is None
    assert plan.candidate == current.replace("v = 0", "v = 1").replace(
        "DOC =", "import b\r\n\r\nDOC =")


@pytest.mark.parametrize(("source", "style"), [
    ("", "\n"), ("a", "\n"), ("a\r\nb\r\nc\n", "\r\n"), ("a\nb\r\n", "\n"),
    ("a\r\nb\n", "\r\n"), ("a\rb\rc\n", "\r"), ("a\u2028b\u2028\r\n", "\r\n"),
])
def test_newline_style(source, style):
    assert classes.newline_style(source) == style


def test_lf_edit_is_byte_identical_to_a_plain_splice(submit):
    original = "class Outer:\n    class Inner:\n        a = 0\n        b = 0\n"
    note, result = submit(original, "Outer.Inner", "class Inner:\n    a = 1\n    b = 1")

    assert note.startswith("edit applied."), note
    assert result == original.replace("= 0", "= 1")
