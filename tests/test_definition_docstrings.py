"""Docstrings move with their code in whole-definition edits; other strings are data."""
import ast
import inspect

import pytest

from stateframe.engine.probes import react_repair

ROUTES = {"class_edit": {}, "jq_finish": {"STATEFRAME_JQ_FINISH": "on"},
          "frame_integrity": {"STATEFRAME_FRAME_EDIT_INTEGRITY": "on"},
          "function": {"STATEFRAME_JQ_CLASS_EDIT": "off"}}
SETTINGS = {"STATEFRAME_JQ_CLASS_EDIT": "on", "STATEFRAME_TOKENLAB_EDIT_HARDENING": "on",
            "STATEFRAME_BOUNDARY_CHECKS": "on", "STATEFRAME_EMPIRICAL_FIXES": "on",
            "STATEFRAME_INFLIGHT_FIXES": "on", "STATEFRAME_EDIT_NORMALIZATION": "off",
            "STATEFRAME_EFFECT_BOUNDARY": "off", "STATEFRAME_JQ_FINISH": "off",
            "STATEFRAME_FRAME_EDIT_INTEGRITY": "off"}


@pytest.fixture(params=sorted(ROUTES))
def submit(request, tmp_path, monkeypatch):
    for key, value in {**SETTINGS, **ROUTES[request.param]}.items():
        monkeypatch.setenv(key, value)

    def run(original: str, name: str, payload: str) -> str:
        path = tmp_path / "sample.py"
        path.write_bytes(original.encode("utf-8"))
        note = react_repair.replace_fn(path, name, payload, root=tmp_path,
                                       multi_file=True if "." in name else None)
        assert note.startswith("edit applied."), note
        return path.read_bytes().decode("utf-8")

    return run


def docstrings(source: str) -> dict[str, str]:
    """cleandoc of every docstring, keyed by the definition's name."""
    return {node.name: inspect.cleandoc(node.body[0].value.value)
            for node in ast.walk(ast.parse(source))
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}


def indented(text: str, prefix: str) -> str:
    return "\n".join(prefix + line if line.strip() else line for line in text.split("\n"))


DOC = '"""Summary.\n\n    More text.\n      - item\n    """'
METHODS = {
    "method": f"def run(self):\n    {DOC}\n    return 2",
    "async": f"async def run(self):\n    {DOC}\n    return 2",
    "one_line": 'def run(self):\n    """One line."""\n    return 2',
    "separator": 'def run(self):\n    """A\u2028B\n\n    C\u2028D\n    """\n    return 2',
    "flush": 'def run(self):\n    """Summary.\nflush\n    """\n    return 2',
}


@pytest.mark.parametrize("kind", sorted(METHODS))
@pytest.mark.parametrize("sent_indent", ["", "    ", "            "])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_method_docstring_moves_with_its_code(submit, kind, sent_indent, newline):
    head = "class Outer:\n"
    old = "def run(self):\n    return 0\n"
    original = (head + indented(old, "    ")).replace("\n", newline)
    payload = indented(METHODS[kind], sent_indent)

    result = submit(original, "Outer.run", payload.replace("\n", newline))

    expected = head + indented(METHODS[kind], "    ")
    assert result.replace(newline, "\n").rstrip("\n") == expected.rstrip("\n")
    assert docstrings(result) == docstrings(METHODS[kind])


@pytest.mark.parametrize("decorator", ["@staticmethod\n", "@classmethod\n"])
def test_decorated_method_docstring(submit, request, decorator):
    original = "class Outer:\n" + indented(decorator + "def run():\n    return 0\n", "    ")
    body = f"def run():\n    {DOC}\n    return 2"
    keeps = "frame_integrity" in request.node.name
    result = submit(original, "Outer.run", (decorator if keeps else "") + body)

    assert result.rstrip("\n") == "class Outer:\n" + indented(decorator + body, "    ")


@pytest.mark.parametrize("sent_indent", ["", "        "])
def test_nested_class_and_its_method_docstrings(submit, sent_indent):
    original = "class Outer:\n    class Inner:\n        value = 0\n"
    body = f"class Inner:\n    {DOC}\n\n    def run(self):\n        \"\"\"Run.\n\n        Twice.\n        \"\"\"\n"

    result = submit(original, "Outer.Inner", indented(body, sent_indent))

    assert result.rstrip("\n") == ("class Outer:\n" + indented(body, "    ")).rstrip("\n")
    assert docstrings(result) == docstrings(body)


def test_tab_indented_file_and_payload(submit):
    original = "class Outer:\n\tdef run(self):\n\t\treturn 0\n"
    body = 'def run(self):\n\t"""Summary.\n\n\tMore.\n\t\tdeeper\n\t"""\n\treturn 2'

    result = submit(original, "Outer.run", body)

    assert result.rstrip("\n") == "class Outer:\n" + indented(body, "\t")
    assert docstrings(result) == docstrings(body)


def test_whitespace_only_docstring_lines_stay_as_sent(submit):
    original = "class Outer:\n    def run(self):\n        return 0\n"
    body = 'def run(self):\n    """A.\n      \n    B.\n    """\n    return 2'

    result = submit(original, "Outer.run", indented(body, "  "))

    assert '"""A.\n      \n        B.\n        """' in result


def test_under_indented_docstring_line_loses_no_text(submit):
    original = "class Outer:\n    def run(self):\n        return 0\n"
    payload = '        def run(self):\n            """A.\n  short\n            """\n            return 2'

    result = submit(original, "Outer.run", payload)

    assert '        """A.\n      short\n        """' in result


@pytest.mark.parametrize("sent_indent", ["", "    "])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_docstring_moves_and_assigned_template_does_not(submit, sent_indent, newline):
    original = "class Outer:\n    def run(self):\n        return 0\n".replace("\n", newline)
    template = 'TEMPLATE = """\nflush\n  two\n"""'
    body = f'def run(self):\n    {DOC}\n    ' + template + "\n    return TEMPLATE"
    payload = indented(f"def run(self):\n    {DOC}\n", sent_indent) + sent_indent + "    " + template
    payload += f"\n{sent_indent}    return TEMPLATE"

    result = submit(original, "Outer.run", payload.replace("\n", newline)).replace(newline, "\n")

    assert template in result
    assert indented(DOC, "    ").strip() in result
    assert docstrings(result) == docstrings(body)


@pytest.mark.parametrize("literal", [
    'f"""a\nb\n"""', 'rb"""a\nb\n"""', 'print("""a\nb\n""")', '"""a\nb\n""" f"{1}"',
    'value = """a\nb\n"""', 'pass\n    """a\nb\n"""',
])
def test_other_strings_are_data(submit, literal):
    original = "class Outer:\n    def run(self):\n        return 0\n"

    result = submit(original, "Outer.run", f"def run(self):\n    {literal}\n")

    assert literal[literal.index('"'):] in result


def test_multi_definition_payload_keeps_docstrings_aligned(submit):
    original = "def one():\n    return 0\n\n\ndef two():\n    return 0\n"
    body = f"def one():\n    {DOC}\n    return 1\n\ndef two():\n    {DOC}\n    return 2"

    result = submit(original, "one", indented(body, "    "))

    assert docstrings(result) == docstrings(body)
    assert result.count('    """Summary.\n\n    More text.\n      - item\n    """') == 2


@pytest.mark.parametrize("integrity", ["off", "on"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_source_span_of_statements_without_names_or_decorators(monkeypatch, integrity, newline):
    monkeypatch.setenv("STATEFRAME_FRAME_EDIT_INTEGRITY", integrity)
    statements = ["import os", "from a import (b,\n    c)", 'é = "x\u2028y"', "call(é,\n     2)",
                  '"""Doc."""', "x += 1"]
    source = "\n".join(statements).replace("\n", newline)

    spans = [react_repair._source_span(source, node) for node in ast.parse(source).body]

    assert [source[a:b] for a, b in spans] == [s.replace("\n", newline) for s in statements]
