"""The author request describes the module and ID shape the witness validator accepts."""

from pathlib import Path

import pytest
from stateframe.engine import kernel_blind_witness as witness


def _obligations(count: int) -> list[dict[str, object]]:
    return [
        {"id": f"O{number}", "clause": "1", "check": f"Check public total for {number}.",
         "source": {"clause": "1", "quote": "Return the doubled value."}}
        for number in range(1, count + 1)
    ]


@pytest.mark.parametrize("count", [1, 2])
def test_author_requests_a_safe_module_with_one_id_per_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    (tmp_path / "fare.py").write_text("def double(value):\n    return 2 * value\n", encoding="utf-8")
    requests: list[str] = []
    source = "from fare import double\n\nFACTOR = 2\n\n" + "\n\n".join(
        f"def test_O{number}_total():\n    assert double({number}) == {number} * FACTOR"
        for number in range(1, count + 1)
    )

    def author(prompt: str, _tokens: int) -> str:
        requests.append(prompt)
        return f"```python\n{source}\n```"

    authored = witness.author_witnesses(
        _obligations(count), spec_text="Return the doubled value.", repo_root=tmp_path,
        call=author, window=4096, cap=1024, journal={},
    )

    prompt, = requests
    assert "exactly one Python module" in prompt
    assert "top-level function" in prompt
    assert "exactly one listed obligation ID" in prompt
    assert "`test_<ID>_behavior`" in prompt
    assert "another obligation ID in that test's name or docstring" in prompt
    assert "module-level `try`, `if`, loops" in prompt
    assert "without fallback implementations" in prompt
    assert set(authored) == {f"O{number}" for number in range(1, count + 1)}
    for number in range(1, count + 1):
        stored = (tmp_path / authored[f"O{number}"]).read_text(encoding="utf-8")
        assert f"def test_O{number}_total" in stored
        assert stored.count("def test_") == 1


@pytest.mark.parametrize("source", [
    (
        "try:\n    from fare import double\nexcept ImportError:\n    double = None\n"
        "def test_O1_total():\n    assert double(1) == 2\n"
        "def test_O2_total():\n    assert double(2) == 4\n"
    ),
    (
        "from fare import double\n"
        "if double is None:\n    raise RuntimeError('missing product')\n"
        "def test_O1_total():\n    assert double(1) == 2\n"
        "def test_O2_total():\n    assert double(2) == 4\n"
    ),
    (
        "from fare import double\n"
        "class FallbackSource:\n    def double(self, value):\n        return 2 * value\n"
        "def test_O1_total():\n    assert double(1) == 2\n"
        "def test_O2_total():\n    assert double(2) == 4\n"
    ),
    (
        "from fare import double\n"
        "def test_O1_O2_total():\n    assert double(1) == 2\n"
        "def test_O2_total():\n    \"\"\"Also claims O1.\"\"\"\n    assert double(2) == 4\n"
    ),
], ids=["module-import-fallback", "module-conditional", "module-helper-class", "ambiguous-ids"])
def test_witness_guard_keeps_rejecting_unsafe_or_ambiguous_responses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    journal: dict[str, object] = {}

    authored = witness.author_witnesses(
        _obligations(2), spec_text="Return the doubled value.", repo_root=tmp_path,
        call=lambda _prompt, _tokens: f"```python\n{source}```",
        window=4096, cap=1024, journal=journal,
    )

    assert authored == {}
    assert not list((tmp_path / "tests/_witness").glob("*.py"))
    assert {event["id"] for event in journal["blind_witness_events"]
            if event.get("reason") == "response_not_one_parseable_test"} == {"O1", "O2"}
