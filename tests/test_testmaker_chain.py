"""Exercise the generated-test chain with a scripted provider and a real workspace."""

from __future__ import annotations

import json
from pathlib import Path

import kernel_testmaker_chain as chain
import pytest

_OBLIGATION = {"behavior": "Report the value", "entry": "module.read_value",
               "inputs": "", "expected": "The value is present"}
_RESPONSE = {"obligations": [_OBLIGATION]}
_CODE = "def test_o1_result():\n    assert True\n"
_MODULE = {"filename": "test_tm_example.py", "code": _CODE}


class _Provider:
    """Return one JSON reply per call and retain the exact request bodies."""

    def __init__(self, *replies: object) -> None:
        self._replies = iter(replies)
        self.calls: list[dict[str, object]] = []

    def __call__(self, body: dict[str, object]) -> str:
        self.calls.append(body)
        response = next(self._replies)
        if isinstance(response, Exception):
            raise response
        return json.dumps(response)

    def data(self, index: int) -> dict[str, object]:
        return json.loads(self.calls[index]["messages"][1]["content"])

    def steps(self) -> list[str]:
        return [body["response_format"]["json_schema"]["name"] for body in self.calls]


def _write(workspace: Path, path: str, data: str) -> None:
    target = workspace / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(data, encoding="utf-8")


def _run(workspace: Path, provider: chain.Provider, visible: str = "") -> chain.ChainResult:
    return chain.run_chain("Return the currently stored value.", "Read a value", workspace,
                           visible, provider, seed=9, max_tokens=1234)


def test_chain_builds_independent_structured_requests(tmp_path: Path) -> None:
    _write(tmp_path, "module.py", 'def read_value(key: str) -> str:\n    """Read a value."""\n')
    _write(tmp_path, "package.py", 'class Record:\n    async def save(self, *, ready=False):\n        pass\n')
    _write(tmp_path, "tests/test_example.py", "# framework example\n" * 60 + "# outside example\n")
    provider = _Provider(_RESPONSE, _MODULE, _MODULE | {"filename": "test_tm_example_b.py"})
    visible = (
        "=== tests/test_z.py ===\nassert module.read_value('b')\n"
        "=== tests/test_m.py ===\nassert read_value_extra()\n"
        "=== tests/test_a.py ===\nassert read_value('a')\n"
    )

    result = _run(tmp_path, provider, visible)

    assert result.obligations == [_OBLIGATION]
    assert result.generations == {tag: chain.Generation(f"test_tm_example_{tag}.py", _CODE) for tag in "ab"}
    assert {"read_value", "module.read_value", "package.Record.save"} <= result.repo_names
    assert result.visible_text == (
        "--- tests/test_a.py ---\nassert read_value('a')\n"
        "--- tests/test_z.py ---\nassert module.read_value('b')\n"
    )
    assert provider.steps() == ["obligations", "test", "test"]
    assert [body["seed"] for body in provider.calls] == [9, 901, 902]
    for body in provider.calls:
        assert body["max_tokens"] == 1234
        assert body["temperature"] == 0.6
        assert "tools" not in body
        assert "pytest" not in body["messages"][0]["content"].lower()
        assert body["response_format"]["type"] == "json_schema"
        assert body["response_format"]["json_schema"]["strict"] is True
    assert provider.data(0)["clause"] == "Return the currently stored value."
    assert provider.data(0)["issue_title"] == "Read a value"
    repo_map = provider.data(0)["repo_map"]
    assert "def read_value(key: str) -> str  # Read a value." in repo_map
    assert "async def save(self, *, ready=False)" in repo_map
    assert "Framework example (tests/test_example.py):" in repo_map
    assert repo_map.count("# framework example\n") == 60
    assert "outside example" not in repo_map
    assert provider.data(1)["visible_tests"] == provider.data(2)["visible_tests"] == result.visible_text
    assert provider.data(1)["obligations"] == provider.data(2)["obligations"] == result.obligations
    assert "test_o<N>_" in provider.calls[1]["response_format"]["json_schema"]["schema"]["properties"]["code"]["description"]


def test_obligations_prompt_covers_single_calls_and_state_sequences(tmp_path: Path) -> None:
    provider = _Provider(_RESPONSE, _MODULE, _MODULE)

    _run(tmp_path, provider)

    prompt = " ".join(provider.calls[0]["messages"][0]["content"].split())
    assert "a single input and output or a state sequence" in prompt
    assert (
        "arrange the initial state, perform an operation that should be rejected, retried or repeated "
        "with the same key or conflicting input, then observe the resulting state"
    ) in prompt
    for field in ("clause", "issue_title"):
        assert provider.data(0)[field] not in prompt
    assert str(_OBLIGATION["entry"]) not in prompt


def test_context_is_deterministic_and_bounded_in_utf8_bytes(tmp_path: Path) -> None:
    _write(tmp_path, "z.py", "def later():\n    pass\n")
    _write(tmp_path, "a.py", 'def earlier():\n    """' + "é" * 7000 + '"""\n')
    _write(tmp_path, "tests/test_example.py", "# " + "漢" * 6000)
    _write(tmp_path, "tests/stateframe_generated/test_tmp.py", "def unwanted(): pass\n")
    _write(tmp_path, ".venv/large.py", "def unwanted(): pass\n")
    _write(tmp_path, "tests/_witness/test_hidden.py", "def unwanted(): pass\n")
    (tmp_path / "alias.py").symlink_to(tmp_path / "a.py")
    visible = "=== tests/test_example.py ===\nread_value()\n# " + "é" * 6000
    left = _Provider(_RESPONSE, _MODULE, _MODULE)
    right = _Provider(_RESPONSE, _MODULE, _MODULE)

    _run(tmp_path, left, visible)
    _run(tmp_path, right, visible)

    assert left.calls == right.calls
    repo_map = left.data(0)["repo_map"]
    assert len(repo_map.encode("utf-8")) <= chain.MAP_LIMIT
    assert "a.py\n[module listing truncated]" in repo_map
    assert "z.py" not in repo_map
    assert "alias.py" not in repo_map
    assert "test_tmp.py" not in repo_map
    assert "test_hidden.py" not in repo_map
    assert "large.py" not in repo_map
    selected = left.data(1)["visible_tests"]
    assert selected.startswith("--- tests/test_example.py ---\nread_value()")
    assert len(selected.encode("utf-8")) <= chain.VISIBLE_LIMIT
    assert selected.endswith("[truncated]\n")


@pytest.mark.parametrize("fixed", ["test_o1_result", "test_o2_result"])
def test_invalid_obligation_prefix_gets_one_repair(tmp_path: Path, fixed: str) -> None:
    bad = _MODULE | {"code": "def test_result():\n    pass\n"}
    repair = _MODULE | {"code": f"def {fixed}():\n    pass\n"}
    provider = _Provider(_RESPONSE, bad, repair, _MODULE)

    result = _run(tmp_path, provider)

    assert provider.steps() == ["obligations", "test", "repair", "test"]
    assert [body["seed"] for body in provider.calls] == [9, 901, 901, 902]
    assert provider.data(2)["invalid_obligation_prefixes"] == ["test_result"]
    assert result.generations["a"] == chain.Generation("test_tm_example_a.py", repair["code"], repaired=True)
    assert chain.obligation_index(fixed, len(result.obligations)) == (1 if fixed == "test_o1_result" else None)
    assert not result.generations["b"].repaired


def test_out_of_range_and_in_range_functions_are_attributed_individually(tmp_path: Path) -> None:
    mixed = _MODULE | {"code": _CODE + "def test_o20_other():\n    pass\n"}
    provider = _Provider(_RESPONSE, mixed, mixed, _MODULE)

    result = _run(tmp_path, provider)

    assert provider.data(2)["invalid_obligation_prefixes"] == ["test_o20_other"]
    assert result.generations["a"].code == mixed["code"]
    assert chain.obligation_index("test_o1_result", 1) == 1
    assert chain.obligation_index("test_o20_other", 1) is None
    assert chain.obligation_index("TestGroup::test_o01_result", 1) is None
    assert chain.obligation_index("TestGroup::test_o1_result", 1) == 1


def test_syntax_error_can_be_repaired_without_running_source(tmp_path: Path) -> None:
    provider = _Provider(_RESPONSE, _MODULE | {"code": "def test_o1_result(\n"}, _MODULE, _MODULE)

    result = _run(tmp_path, provider)

    assert provider.data(2)["error_tail"] == "test module could not be parsed"
    assert result.generations["a"].repaired
    assert result.generations["a"].code == _CODE
    assert list(tmp_path.iterdir()) == []


def test_unsafe_filename_cannot_be_returned_for_execution(tmp_path: Path) -> None:
    provider = _Provider(_RESPONSE, _MODULE | {"filename": "../test_tm_example.py"}, _MODULE)

    result = _run(tmp_path, provider)

    assert result.generations["a"] == chain.Generation(error="invalid test filename")
    assert result.generations["b"].filename == "test_tm_example_b.py"


@pytest.mark.parametrize("response", [{"obligations": []}, {"obligations": [_OBLIGATION | {"entry": 1}]}])
def test_invalid_obligations_stop_generation(tmp_path: Path, response: object) -> None:
    provider = _Provider(response)
    with pytest.raises(chain.ChainError):
        _run(tmp_path, provider)
    assert provider.steps() == ["obligations"]


def test_provider_exception_aborts_the_chain_even_after_one_generation(tmp_path: Path) -> None:
    error = ValueError("provider failure")
    provider = _Provider(_RESPONSE, _MODULE, error)
    with pytest.raises(ValueError) as caught:
        _run(tmp_path, provider)
    assert caught.value is error


def test_malformed_json_is_a_chain_error(tmp_path: Path) -> None:
    with pytest.raises(chain.ChainError, match="invalid JSON"):
        _run(tmp_path, lambda body: "not JSON")


def test_extract_function_sources_with_decorators_and_class_selectors() -> None:
    code = (
        "@fixture\r\ndef test_helper():\r\n    pass\r\n"
        "class TestGroup:\r\n    @mark\r\n    def test_o1_group(self):\r\n        pass\r\n"
        "class Helper:\r\n    def test_o1_hidden(self):\r\n        pass\r\n"
    ) + _CODE

    assert chain.test_sources(code) == {
        "TestGroup::test_o1_group": "    @mark\r\n    def test_o1_group(self):\r\n        pass\r\n",
        "test_o1_result": _CODE,
    }


def test_consistency_uses_sorted_identifiers_and_the_same_visible_context() -> None:
    visible = "assert read_value() == 'expected'"
    provider = _Provider({"contradicts": [{"test": "z", "visible_test": "test_example", "reason": "Opposite result"}]})

    result = chain.check_consistency(visible, {"z": _CODE, "a": _CODE}, provider, seed=42, max_tokens=789)

    assert result == {"z"}
    assert provider.steps() == ["consistency"]
    assert provider.calls[0]["seed"] == 42
    assert provider.calls[0]["max_tokens"] == 789
    assert provider.data(0) == {
        "visible_tests": visible,
        "red_tests": [{"test": "a", "source": _CODE}, {"test": "z", "source": _CODE}],
    }


def test_consistency_skips_calls_without_visible_sources_or_reds() -> None:
    provider = _Provider()
    assert chain.check_consistency("", {"a": _CODE}, provider, seed=0, max_tokens=30) == set()
    assert chain.check_consistency("visible", {}, provider, seed=0, max_tokens=30) == set()
    assert provider.calls == []


def test_consistency_rejects_identifiers_outside_the_request() -> None:
    provider = _Provider({"contradicts": [{"test": "other", "visible_test": "test_example", "reason": "Differs"}]})
    with pytest.raises(chain.ChainError, match="invalid visible contradiction"):
        chain.check_consistency("visible", {"a": _CODE}, provider, seed=0, max_tokens=30)
