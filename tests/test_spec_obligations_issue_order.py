"""Obligations and witnesses follow the issue's order, not string id order (O1, O10..O19, O2)."""
from __future__ import annotations

from stateframe.engine import kernel_spec_obligations as spec
from stateframe.engine.probes import react_repair


def _row(identifier: str, clause: str) -> dict[str, object]:
    return {"id": identifier, "clause": clause, "obligation": f"{identifier} holds.",
            "check": f"Assert {identifier}.", "depends_on": [], "files": [], "kind": "behavior"}


class Ledger:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self.rows = rows

    def to_state(self) -> dict[str, object]:
        return {"events": [{"kind": "extracted", "data": {"obligations": self.rows}}]}


def test_natural_key_orders_digit_runs_numerically() -> None:
    assert spec.natural_key("O2") < spec.natural_key("O10")
    assert spec.natural_key("c2") < spec.natural_key("c10")
    assert sorted(["O10", "O2", "O1"], key=spec.natural_key) == ["O1", "O2", "O10"]


def test_ledger_obligations_come_out_in_issue_order_past_ten() -> None:
    rows = [_row(f"O{n}", str(n)) for n in range(1, 13)]

    ordered = react_repair._spec_obligations_from_ledger(Ledger(rows), ())

    assert [item["id"] for item in ordered] == [f"O{n}" for n in range(1, 13)]


def test_mixed_model_and_sentence_fallback_inventory_is_in_issue_order() -> None:
    # model rows for clauses 1, 2 and 10-11; sentence-fallback rows appended later for 3 and 12
    rows = [_row("O1", "1"), _row("O2", "1"), _row("O3", "2"), _row("O4", "10"),
            _row("O5", "11"), _row("O6", "3"), _row("O7", "12"), _row("O8", "intro")]

    ordered = react_repair._spec_obligations_from_ledger(Ledger(rows), ())

    assert [(item["id"], item["clause"]) for item in ordered] == [
        ("O8", "intro"), ("O1", "1"), ("O2", "1"), ("O3", "2"), ("O6", "3"),
        ("O4", "10"), ("O5", "11"), ("O7", "12")]


def test_inventories_under_ten_in_clause_order_are_unchanged() -> None:
    rows = [_row(f"O{n}", str((n + 1) // 2)) for n in range(1, 10)]
    before = tuple(row for _key, row in sorted({row["id"]: row for row in rows}.items()))

    after = react_repair._spec_obligations_from_ledger(Ledger(rows), ())

    assert repr(after).encode() == repr(before).encode()
