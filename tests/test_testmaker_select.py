"""Select all numbered clauses with product ownership."""
from pathlib import Path

from kernel_testmaker_select import select_clauses


def test_selects_every_owned_clause_in_number_order(tmp_path: Path) -> None:
    (tmp_path / "component.py").touch()
    (tmp_path / "reader.py").write_text("def read_state():\n    pass\n", encoding="utf-8")
    issue = (
        "9. component reports readyFlag.\n"
        "5. Call read_state after setup.\n"
        "1. component refreshes state.\n"
        "6. Report the current value.\n"
        "4. component reports readyFlag.\n"
        "2. component updates the result.\n"
        "3. reader retains values.\n"
    )

    assert [number for number, _ in select_clauses(tmp_path, issue)] == [1, 2, 3, 4, 5, 9]
    attempted = {1, 4}
    assert [number for number, _ in select_clauses(tmp_path, issue, attempted=attempted)] == [2, 3, 5, 9]
    assert attempted == {1, 4}


def test_uses_jit_ownership_and_preserves_the_latest_clause_body(tmp_path: Path) -> None:
    (tmp_path / "value_store.py").write_text("def read_state():\n    pass\n", encoding="utf-8")
    (tmp_path / "clause.py").touch()
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_example.py").write_text("class ExampleState: pass\n", encoding="utf-8")
    (tmp_path / "linked.py").symlink_to(tmp_path / "value_store.py")
    issue = (
        "  8. Value Store from an indented list.\n"
        "1. Value Store retains values.\n"
        "2. ExampleState rejects empty values.\n"
        "3. linked uses a fallback.\n"
        "4. Report the current value.\n"
        "1. Call read_state after setup.\n\n"
        "   Report the resulting value.\n"
        "# Notes\n"
    )

    assert select_clauses(tmp_path, issue) == [
        (1, "Call read_state after setup.\n\n   Report the resulting value."),
    ]
