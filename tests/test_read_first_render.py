"""Byte-exact tests for the stateframe-read-first/1 renderer (D11 wire contract)."""

from types import SimpleNamespace

from kernel_read_first_render import INSTRUCTION, outline, render

SUITE_COMMAND = "python3 -m pytest -q -p no:cacheprovider tests/test_a.py"


def _entry(path, role, text, source=None):
    return SimpleNamespace(path=path, role=role, text=text, source=text if source is None else source)


def _suite(**overrides):
    fields = dict(
        command=SUITE_COMMAND,
        exit="0",
        passed="1",
        failed="0",
        errors="0",
        seconds=1.3,
        summary=(),
        tail="1 passed in 1.30s",
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _plan(entries, **overrides):
    fields = dict(scope="whole_repo", entries=entries, file_bytes=40, budget=64000, over_budget=False)
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_full_text_exact_for_tiny_plan():
    entries = [
        _entry("src/a.py", "module", "x = 1\n"),
        _entry("tests/test_a.py", "public test", "def test_a():\n    assert True"),
    ]
    out = render(_plan(entries), _suite())
    expected = (
        "[READ FIRST | stateframe-read-first/1 | scope=whole_repo files=2 outlined=0 bytes=40 budget=64000]\n"
        + INSTRUCTION
        + "\n\n"
        + "=== src/a.py (module, 1 lines) ===\n"
        + "x = 1\n"
        + "\n"
        + "=== tests/test_a.py (public test, 2 lines) ===\n"
        + "def test_a():\n"
        + "    assert True\n"
        + "\n"
        + "[READ FIRST SUITE | python3 -m pytest -q -p no:cacheprovider tests/test_a.py | "
        + "exit=0 passed=1 failed=0 errors=0 seconds=1.3]\n"
        + "--- output tail ---\n"
        + "1 passed in 1.30s\n"
        + "[/READ FIRST]"
    )
    assert out == expected


def test_instruction_text_is_exact():
    assert INSTRUCTION == (
        "Below: every product module in import order (dependencies first), then the public tests, "
        "then one run of the public tests on the unchanged code. Read them and reconcile them with "
        "the task before your first edit."
    )


OUTLINE_SOURCE = """import os

class Outer(Base, mod.Mixin):
    x = 1

    class Inner:
        def m(self, a: int = 2) -> None:
            pass

    async def run(self, *args, **kw):
        pass


def top(a, b=3):
    def helper():
        pass
    return helper


async def fetch(url):
    pass
"""

EXPECTED_OUTLINE_LINES = [
    "L3-11 class Outer(Base, mod.Mixin)",
    "L6-8   class Inner",
    "L7-8     def m(self, a: int=2)",
    "L10-11   async def run(self, *args, **kw)",
    "L14-17 def top(a, b=3)",
    "L15-16   def helper()",
    "L20-21 async def fetch(url)",
]


def test_outline_nests_classes_and_async_defs():
    assert outline(OUTLINE_SOURCE) == "\n".join(EXPECTED_OUTLINE_LINES)


def test_over_budget_header_warning_and_outline_block():
    whole = _entry("tests/test_big.py", "public test", "def test_x():\n    pass\n")
    big = SimpleNamespace(path="src/big.py", role="module", text=None, source=OUTLINE_SOURCE)
    plan = _plan([whole, big], scope="neighbourhood", file_bytes=120, over_budget=True)
    out = render(plan, _suite(tail="ok"))

    header = (
        "[READ FIRST | stateframe-read-first/1 | scope=neighbourhood files=1 outlined=1 "
        "bytes=120 budget=64000 | warning=READ_FIRST_OVER_BUDGET]\n"
    )
    assert out.startswith(header)
    outline_block = (
        "=== src/big.py (outline only, over budget: read the file for bodies) ===\n"
        + "\n".join(EXPECTED_OUTLINE_LINES)
        + "\n\n"
    )
    assert outline_block in out
    assert out.endswith("[/READ FIRST]")


def test_missing_trailing_newline_is_added_and_lines_counted():
    out = render(_plan([_entry("src/m.py", "module", "a = 1")]), None)
    assert "=== src/m.py (module, 1 lines) ===\na = 1\n\n" in out

    out = render(_plan([_entry("src/m.py", "module", "a\nb\nc")]), None)
    assert "=== src/m.py (module, 3 lines) ===\na\nb\nc\n\n" in out

    out = render(_plan([_entry("src/m.py", "module", "a\nb\n")]), None)
    assert "=== src/m.py (module, 2 lines) ===\na\nb\n\n" in out


def test_suite_none_renders_unavailable_line():
    out = render(_plan([_entry("src/a.py", "module", "x = 1\n")]), None)
    assert out.endswith("\n\n[READ FIRST SUITE | unavailable]\n[/READ FIRST]")
    assert "--- output tail ---" not in out


def test_suite_timeout_and_seconds_formatting():
    out = render(_plan([]), _suite(exit="timeout", passed="?", failed="?", errors="?", seconds=120.0, tail="killed"))
    assert "[READ FIRST SUITE | python3 -m pytest -q -p no:cacheprovider tests/test_a.py | " \
        "exit=timeout passed=? failed=? errors=? seconds=120.0]\n" in out
    assert out.endswith("--- output tail ---\nkilled\n[/READ FIRST]")


def test_summary_capped_at_sixty_lines_in_order():
    summary = tuple(f"FAILED tests/test_x.py::t{i}" for i in range(70))
    out = render(_plan([]), _suite(summary=summary, failed="70", tail=""))
    failed_lines = [line for line in out.splitlines() if line.startswith("FAILED ")]
    assert len(failed_lines) == 60
    assert failed_lines[0] == "FAILED tests/test_x.py::t0"
    assert failed_lines[-1] == "FAILED tests/test_x.py::t59"
    # Empty tail still gets a newline so the end marker sits on its own line.
    assert out.endswith("--- output tail ---\n\n[/READ FIRST]")


def test_outline_of_syntax_error_is_unparsed_marker():
    assert outline("def f(:\n  pass\n") == "L1-2 (unparsed)"
    out = render(_plan([SimpleNamespace(path="src/bad.py", role="module", text=None, source="def f(:\n  pass\n")]), None)
    assert "=== src/bad.py (outline only, over budget: read the file for bodies) ===\nL1-2 (unparsed)\n\n" in out


def test_outline_of_empty_source_is_empty():
    assert outline("") == ""
