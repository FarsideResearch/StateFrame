"""Receipt parsing and slot offers for product traceback ownership."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import kernel_mg_red_owner as red
import pytest


def _write(root: Path, path: str, source: str) -> None:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")


def _receipt(error: str = "ValueError: invalid discount") -> str:
    return (
        "pytest exit 1\n"
        "=================== FAILURES ===================\n"
        "____________ TestPricing.test_discount[member rate] ____________\n"
        "tests/test_pricing.py:9: in test_discount\n"
        "src/pricing.py:3: in discount\n"
        "src/rounding.py:4: in round_total\n"
        "tests/support.py:1: in make_fixture\n"
        f"E   {error}\n"
        "=============== short test summary info ===============\n"
        f"FAILED tests/test_pricing.py::TestPricing::test_discount[member rate] - {error}\n"
        "1 failed in 0.01s\n"
    )


def _render(root: Path, receipt: str, ids: tuple[str, ...] = ()) -> tuple[str, str, str, str]:
    result = red.render(root, receipt, ids)
    assert result is not None
    return result


@pytest.mark.parametrize("value", ["on", "1", "true", " TRUE ", " On "])
def test_switch_is_opt_in(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(red.SWITCH, raising=False)
    assert not red.enabled()
    assert not red.enabled({red.SWITCH: "yes"})
    assert red.enabled({red.SWITCH: value})
    monkeypatch.setenv(red.SWITCH, value)
    assert red.enabled()


def test_prefers_deepest_product_frame_and_qualifies_its_symbol(tmp_path: Path) -> None:
    _write(tmp_path, "src/rounding.py", "if True:\n    class Rounding:\n"
           "        def round_total(self):\n            raise ValueError()\n")

    block, marker, _, _ = _render(tmp_path, _receipt())

    assert block.splitlines() == [
        marker,
        (
            "[RED OWNER] tests/test_pricing.py::TestPricing::test_discount[member rate]: "
            "ValueError: invalid discount. Owner: src/rounding.py::Rounding.round_total (line 4)."
        ),
    ]


def test_prefers_later_failure_and_ignores_ambiguous_bare_headings(tmp_path: Path) -> None:
    receipt = (
        "FAILURES\n"
        "_____ test_duplicate _____\n"
        "tests/test_a.py:2: in test_duplicate\n"
        "src/a.py:4: in first\n"
        "E   ValueError: a\n"
        "_____ test_duplicate _____\n"
        "tests/test_b.py:3: in test_duplicate\n"
        "src/b.py:5: in second\n"
        "E   ValueError: b\n"
        "===== short test summary info =====\n"
        "FAILED tests/test_a.py::test_duplicate\n"
        "FAILED tests/test_b.py::test_duplicate\n"
    )
    block, _, _, _ = _render(tmp_path, receipt)
    assert block.splitlines()[1:] == [
        "[RED OWNER] tests/test_b.py::test_duplicate: ValueError: b. Owner: src/b.py::second (line 5).",
        "[RED OWNER] tests/test_a.py::test_duplicate: ValueError: a. Owner: src/a.py::first (line 4).",
    ]
    ambiguous = receipt.replace("tests/test_a.py:2: in test_duplicate\n", "")
    assert "src/a.py" not in _render(tmp_path, ambiguous)[0]


def test_collection_error_uses_repo_relative_python_frame(tmp_path: Path) -> None:
    receipt = (
        "pytest exit 2\n"
        "===== ERRORS =====\n"
        "_____ ERROR collecting tests/test_pricing.py _____\n"
        f'  File "{tmp_path}/tests/test_pricing.py", line 1, in <module>\n'
        f'  File "{tmp_path}/src/pricing.py", line 6, in <module>\n'
        "  File \"/usr/lib/python3.12/importlib/__init__.py\", line 5, in import_module\n"
        "ImportError: pricing settings are missing\n"
        "===== short test summary info =====\n"
        "ERROR tests/test_pricing.py - ImportError: pricing settings are missing\n"
    )
    block, _, _, _ = _render(tmp_path, receipt)
    assert block.splitlines()[-1] == (
        "[RED OWNER] tests/test_pricing.py: ImportError: pricing settings are missing. "
        "Owner: src/pricing.py::<module> (line 6)."
    )


def test_location_without_symbol_can_use_checked_out_source(tmp_path: Path) -> None:
    _write(tmp_path, "src/rounding.py", "class Rounding:\n    async def round_total(self):\n"
           "        raise ValueError()\n")
    receipt = _receipt().replace("src/rounding.py:4: in round_total", "src/rounding.py:3:")
    assert "src/rounding.py::Rounding.round_total (line 3)." in _render(tmp_path, receipt)[0]


def test_missing_symbol_and_source_leave_the_owner_unresolved(tmp_path: Path) -> None:
    receipt = _receipt().replace("src/rounding.py:4: in round_total", "src/rounding.py:4:")
    assert red.render(tmp_path, receipt) is None


def test_compact_receipt_uses_ids_only_when_the_excerpt_can_be_attributed(tmp_path: Path) -> None:
    node = "tests/test_pricing.py::test_discount"
    other = "tests/test_rates.py::test_rates"
    context = "E   AssertionError: invalid discount\nsrc/pricing.py:3: in discount"
    compact = (
        "pytest exit 1\n"
        "CHECK_FAILURE_SUMMARY execution_id=42 status=FAIL "
        f"assertion_context={context!r} runner_tail='1 failed in 0.01s' stdout_bytes=485\n"
    )
    block, _, _, _ = _render(tmp_path, compact, (node,))
    assert f"[RED OWNER] {node}: AssertionError: invalid discount." in block
    assert red.render(tmp_path, compact, (node, other)) is None
    assert red.render(tmp_path, compact.replace("status=FAIL", "status=PASS"), (node,)) is None


def test_multi_selector_receipt_keeps_each_compact_trace_with_its_selector(tmp_path: Path) -> None:
    def child(name: str, id_number: int, exit_code: int) -> str:
        node = f"tests/test_{name}.py::test_{name}"
        context = f"src/{name}.py:3: in {name}\nE   ValueError: {name}"
        return (
            f"[{node}]\npytest exit {exit_code}\n"
            f"CHECK_FAILURE_SUMMARY execution_id={id_number} status=FAIL "
            f"selector={node} selector_scope={[node]!r} "
            f"assertion_context={context!r} runner_tail=''\n"
        )

    receipt = "pytest exit 1 — multi-selector oracle (3 selectors)\n"
    receipt += child("discount", 1, 1) + child("total", 2, 1) + child("green", 3, 0)
    block, _, _, _ = _render(tmp_path, receipt)
    assert block.splitlines()[1:] == [
        "[RED OWNER] tests/test_total.py::test_total: ValueError: total. Owner: src/total.py::total (line 3).",
        (
            "[RED OWNER] tests/test_discount.py::test_discount: ValueError: discount. "
            "Owner: src/discount.py::discount (line 3)."
        ),
    ]
    assert red.render(tmp_path, receipt + "pytest exit 0\n1 passed") is None


def test_verbose_order_limits_rows_and_uses_a_utf8_byte_budget(tmp_path: Path) -> None:
    error = "AssertionError: " + "é" * 300
    receipt = "\n".join(
        f"tests/test_pricing.py::test_rate[{index}] FAILED [ {index * 25}%]\n"
        for index in range(1, 5)
    ) + "\n===== FAILURES =====\n" + "\n".join(
        f"_____ test_rate[{index}] _____\nsrc/pricing.py:{index}: in rate\nE   {error}\n"
        for index in range(1, 5)
    )
    block, marker, _, _ = _render(tmp_path, receipt)
    header, *rows = block.splitlines()
    assert header == marker
    assert len(rows) == 3
    for row, index in zip(rows, (4, 3, 2), strict=True):
        assert f"test_rate[{index}]" in row
        assert row.endswith(f"…. Owner: src/pricing.py::rate (line {index}).")
        assert len(row.encode("utf-8")) <= 300


def test_only_the_latest_receipt_contributes_to_an_offer(tmp_path: Path) -> None:
    older = _receipt()
    newer = older.replace("test_discount", "test_total").replace("invalid discount", "invalid total")
    block, _, _, _ = _render(tmp_path, older + newer)
    assert "invalid total" in block
    assert "test_discount" not in block
    assert red.render(tmp_path, older + "pytest exit 0\n1 passed", ("tests/test_pricing.py::test_discount",)) is None
    session = "===== test session starts =====\n"
    assert red.render(tmp_path, session + older.partition("\n")[2] + session + "1 passed") is None


def test_large_source_keeps_traceback_owner_without_an_unverified_symbol(tmp_path: Path) -> None:
    _write(tmp_path, "src/pricing.py", "def rate():\n    rounding = 2\n    return rounding\n"
           + "#" * red._SOURCE_BYTES)
    receipt = (
        "_____ test_case _____\nsrc/pricing.py:3: \nE   ValueError: red\n"
        "===== short test summary info =====\nFAILED tests/test_a.py::test_case\n"
    )
    block, _, _, _ = _render(tmp_path, receipt)
    assert "Owner: src/pricing.py (line 3)." in block


@pytest.mark.parametrize("frame", [
    "tests/helpers.py:2: in helper",
    "../outside.py:2: in helper",
    "/usr/lib/python3.12/inspect.py:2: in helper",
    ".venv/lib/vendor.py:2: in helper",
    "vendor/site-packages/library.py:2: in helper",
    "src/linked.py:2: in helper",
])
def test_non_product_frames_do_not_produce_an_owner(tmp_path: Path, frame: str) -> None:
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    _write(tmp_path, "outside.py", "def helper():\n    pass\n")
    (root / "src/linked.py").symlink_to(tmp_path / "outside.py")
    receipt = f"_____ test_case _____\n{frame}\nE   TypeError: bad input\nFAILED tests/test_a.py::test_case"
    assert red.render(root, receipt) is None


def test_captured_output_cannot_supply_a_product_trace_to_a_failure(tmp_path: Path) -> None:
    receipt = (
        "_____ test_case _____\ntests/test_a.py:2: in test_case\nE   ValueError: red\n"
        "--- Captured stdout call ---\n"
        "src/pricing.py:3: in discount\nE   OtherError: misleading\n"
        "===== short test summary info =====\nFAILED tests/test_a.py::test_case\n"
    )
    assert red.render(tmp_path, receipt) is None


def test_test_path_symlink_does_not_become_a_product_frame(tmp_path: Path) -> None:
    _write(tmp_path, "src/pricing.py", "def discount():\n    raise ValueError()\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/helper.py").symlink_to(tmp_path / "src/pricing.py")
    receipt = (
        "_____ test_case _____\ntests/helper.py:2: in discount\nE   ValueError: red\n"
        "===== short test summary info =====\nFAILED tests/test_a.py::test_case\n"
    )
    assert red.render(tmp_path, receipt) is None


def test_receipt_identity_is_stable_and_changes_with_wire_content(tmp_path: Path) -> None:
    original = _render(tmp_path, _receipt())
    assert _render(tmp_path, _receipt().replace("0.01s", "0.25s")) == original
    changed = _render(tmp_path, _receipt("TypeError: invalid discount"))
    assert original[2] == changed[2]
    assert original[1] != changed[1]
    assert original[3] != changed[3]


def test_receipt_identity_normalizes_handles_after_resolving_traceback_paths(tmp_path: Path) -> None:
    root = tmp_path / "continuation-workspaces" / ("a" * 32) / "repo"
    _write(root, "src/rounding.py", "class Rounding:\n    def round_total(self):\n        raise ValueError()\n")
    receipt = _receipt("ValueError: invalid handle=0x123abc").replace(
        "src/rounding.py:4: in round_total", f"{root}/src/rounding.py:3:")

    first = _render(root, receipt)
    assert _render(root, receipt.replace("0x123abc", "0x987654321fed")) == first
    assert "invalid handle=0x<addr>. Owner: src/rounding.py::Rounding.round_total (line 3)." in first[0]


def test_hook_only_offers_through_slot_and_journals_wire_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[object, ...]] = []
    events: list[tuple[str, dict[str, object]]] = []
    slot = ModuleType("kernel_mg_slot")
    slot.offer = lambda *args: calls.append(args)
    monkeypatch.setitem(sys.modules, slot.__name__, slot)
    measurement = SimpleNamespace(journal=SimpleNamespace(emit=lambda name, **data: events.append((name, data))))
    monkeypatch.delenv(red.SWITCH, raising=False)
    assert red.hook_red_owner(measurement, tmp_path, _receipt(), ()) is None
    assert not calls
    monkeypatch.setenv(red.SWITCH, "on")
    red.hook_red_owner(measurement, tmp_path, "pytest exit 0\n1 passed", ())
    assert not calls
    assert not events

    receipt = _receipt("ValueError: café")
    block, marker, key, digest = _render(tmp_path, receipt)
    assert red.hook_red_owner(measurement, tmp_path, receipt, ()) is None
    assert calls == [("red_owner", block, marker, 2, key, digest, measurement)]
    assert events == [("mg_red_owner_offered", {"block_bytes": len(block.encode("utf-8"))})]


def test_hook_fails_open_even_if_the_journal_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(red.SWITCH, "on")
    slot = ModuleType("kernel_mg_slot")

    def broken(*_args: object) -> None:
        raise RuntimeError("slot failed")

    slot.offer = broken
    monkeypatch.setitem(sys.modules, slot.__name__, slot)
    events: list[tuple[str, dict[str, object]]] = []
    measurement = SimpleNamespace(journal=SimpleNamespace(emit=lambda name, **data: events.append((name, data))))
    red.hook_red_owner(measurement, tmp_path, _receipt(), ())
    assert events == [("mg_red_owner_failed", {"error_type": "RuntimeError"})]
    assert red.hook_red_owner(SimpleNamespace(), tmp_path, _receipt(), ()) is None
