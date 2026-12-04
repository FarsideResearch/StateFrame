"""A cut author reply can provide witnesses only for complete tests."""

import json
from pathlib import Path

import pytest

from stateframe.engine import kernel_blind_witness as witness


_IMPORTS = "from public_api import double\n\n"
_TEST = "def test_O1_behavior():\n    assert double(3) == 6\n"
_TEST_CLASS = "class TestO1:\n    def test_behavior(self):\n        assert double(3) == 6\n"
_PARTIAL = "def test_O2_behavior():\n    assert double(4) == ("


def _length_reply(**message: object) -> dict[str, object]:
    return {"choices": [{"finish_reason": "length", "message": message}],
            "usage": {"completion_tokens": 8192}}


def _cut_tool_reply(*, finish_reason: str | None, tail: str = "") -> dict[str, object]:
    arguments = json.dumps({"source": _IMPORTS + _TEST + "\n" + _PARTIAL})[:-2] + tail
    return {
        "finish_reason": finish_reason,
        "message": {"tool_calls": [{
            "id": "call-witness", "type": "function",
            "function": {"name": "decide2_answer", "arguments": arguments},
        }]},
    }


@pytest.mark.parametrize(("reply", "complete"), [
    pytest.param(_cut_tool_reply(finish_reason="length", tail="\\u00"), _TEST,
                 id="capped-tool-arguments"),
    pytest.param(_cut_tool_reply(finish_reason=None), _TEST, id="cut-tool-without-finish-reason"),
    pytest.param(_length_reply(content=_IMPORTS + _TEST + "\n" + _PARTIAL), _TEST,
                 id="capped-source"),
    pytest.param(_length_reply(content=_IMPORTS + _TEST + "\n" +
                               "def test_O2_behavior():\n    assert double(4) == 8"), _TEST,
                 id="capped-source-with-parseable-tail"),
    pytest.param("```python\n" + _IMPORTS + _TEST + "\n@fixture\n" + _PARTIAL, _TEST,
                 id="open-fence-and-decorated-tail"),
    pytest.param(_IMPORTS + _TEST_CLASS + "\nclass TestO2:\n    def test_behavior(self):",
                 _TEST_CLASS, id="complete-class-and-partial-class"),
    pytest.param(_IMPORTS + _TEST + "\ndef test_O2_behavior():\n    assert double(4) == 8\n    break\n", _TEST,
                 id="parseable-but-not-compilable"),
])
def test_author_salvages_complete_witnesses_without_another_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reply: object, complete: str,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    obligations = [{"id": obligation_id, "clause": "double"} for obligation_id in ("O1", "O2")]
    journal = {}
    calls: list[tuple[str, int]] = []

    def call(prompt: str, max_tokens: int) -> object:
        calls.append((prompt, max_tokens))
        return reply

    authored = witness.author_witnesses(
        obligations, spec_text="Return twice the input.", repo_root=tmp_path,
        call=call, window=65536, cap=8192, journal=journal, api_signatures="def double(value): ...",
    )

    assert authored == {"O1": "tests/_witness/test_W_O1.py"}
    path = tmp_path / authored["O1"]
    assert path.read_text(encoding="utf-8") == _IMPORTS + complete
    compile(path.read_bytes(), str(path), "exec")
    assert sorted(file.name for file in path.parent.iterdir()) == ["test_W_O1.py"]
    assert journal["blind_witnesses"]["O2"]["status"] == "missing"
    salvage, = [event for event in journal["blind_witness_events"]
                if event["event"] == "blind_witness_author_salvaged"]
    assert (salvage["kept_count"], salvage["dropped_count"]) == (1, 1)
    (prompt, max_tokens), = calls
    assert max_tokens == 8192
    assert "at most one short test per obligation" in prompt
    assert "completion budget" in prompt


def test_author_drops_a_cut_class_even_if_it_contains_a_complete_method(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    reply = _length_reply(content=_IMPORTS + _TEST_CLASS + "\n    def test_another(self):")
    journal = {}

    authored = witness.author_witnesses(
        [{"id": "O1"}], spec_text="Return twice the input.", repo_root=tmp_path,
        call=lambda _prompt, _max_tokens: reply, window=65536, cap=8192, journal=journal,
        api_signatures="def double(value): ...",
    )

    assert authored == {}
    assert not list((tmp_path / "tests/_witness").iterdir())
    assert any(event.get("reason") == "response_truncated_length"
               for event in journal["blind_witness_events"])
