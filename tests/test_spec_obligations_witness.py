"""Blind acceptance witnesses are isolated from implementation and agent tests."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import kernel_shell_tool
import kernel_work_record
import pytest
from _stateframe_home import isolated_stateframe_home
from kernel_edit_handles import DeliveredSpan, SpanKind, mint_handles
from kernel_edit_source_tool import (
    EditProtocolRunState,
    execute_edit_source,
    execute_rewrite_source,
    task_scope_refusal,
)
from kernel_effects import Entry, classify_effect, effect_policy_for_run, scan
from kernel_exec_session import CleanupReport, ExecResult
from kernel_shell_tool import ShellTool
from kernel_tool_settings import ToolSettings
from kernel_tool_tape import configure_replay

from stateframe import runner
from stateframe.engine import kernel_blind_witness as witness
from stateframe.engine.kernel_obligation_ledger import Ledger


@pytest.fixture(autouse=True)
def _enable_witnesses_for_witness_tests(monkeypatch) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    # These tests exercise the switch-off file-level triage and JUnit contract.
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "off")


@pytest.mark.parametrize(
    ("plugin_policy", "allow_installed"),
    [(None, False), ("installed", True), ("", False), ("disabled", False)],
    ids=["unset", "installed", "empty", "disabled"],
)
def test_witness_environment_uses_host_pytest_plugin_policy(
    tmp_path: Path, monkeypatch, plugin_policy: str | None, allow_installed: bool,
) -> None:
    if plugin_policy is None:
        monkeypatch.delenv("STATEFRAME_TASK_PYTEST_PLUGINS", raising=False)
    else:
        monkeypatch.setenv("STATEFRAME_TASK_PYTEST_PLUGINS", plugin_policy)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")

    environment = witness._witness_test_environment(tmp_path)

    assert environment.get("STATEFRAME_TASK_PYTEST_PLUGINS") == (
        "installed" if allow_installed else None
    )
    assert environment.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD") == (
        None if allow_installed else "1"
    )


def _obligation(obligation_id: str = "O1") -> dict[str, object]:
    return {
        "id": obligation_id,
        "clause": "1.2",
        "obligation": "agent_obligation_summary_must_not_be_in_prompt",
        "check": "Call the public function and verify its result.",
        "source": {"clause": "1.2", "quote": "The public function doubles its input."},
    }


def test_shipped_profile_opts_out_of_spec_obligations_and_keeps_witness_authoring_enabled() -> None:
    candidate = Path(runner.__file__).parents[2]
    profile = json.loads((candidate / "src/stateframe/profiles/r2hc3.json").read_bytes())

    # 6dfd965a made spec obligations opt-in while retaining the witness author setting.
    assert profile["switches"]["STATEFRAME_SPEC_OBLIGATIONS"] == "off"
    assert profile["switches"]["STATEFRAME_SPEC_WITNESSES"] == "on"


def test_witness_switch_defaults_off_independently_of_the_obligation_ledger(
    tmp_path: Path, monkeypatch,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.delenv("STATEFRAME_SPEC_WITNESSES", raising=False)
    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "on")
    calls: list[str] = []
    state = {
        "spec_obligations": {"obligations": [_obligation()]},
        "blind_witnesses": {
            "O1": {"path": "tests/_witness/test_W_O1.py", "sha256": "a" * 64},
        },
    }
    ledger = Ledger([_obligation()])
    journal = _journal()

    def request_bytes() -> bytes:
        notice = kernel_work_record._spec_notice(ledger, ())
        return json.dumps(
            {"messages": [{"role": "user", "content": notice}]},
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")

    request_without_witness_support = request_bytes()
    assert request_without_witness_support != b'{"messages":[{"role":"user","content":""}]}'

    authored = witness.author_witnesses(
        [_obligation()], spec_text="The public function doubles its input.",
        repo_root=root, call=lambda prompt, _max_tokens: calls.append(prompt) or "",
        window=4096, cap=1024, journal=journal,
    )
    assert task_scope_refusal("tests/_witness/test_W_O1.py", ()) is None

    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "off")
    request_with_switch_off = request_bytes()

    assert authored == {}
    assert calls == []
    assert journal == {}
    assert not (root / "tests/_witness/test_W_O1.py").exists()
    assert witness.witness_gate(state, {}) == (True, (), "")
    assert request_with_switch_off == request_without_witness_support
    assert runner.OPT_IN_SWITCHES["STATEFRAME_SPEC_WITNESSES"] == ("off", "on")
    assert runner.OPT_IN_ALIASES["STATEFRAME_SPEC_WITNESSES"] == {
        "0": "off", "false": "off", "1": "on", "true": "on",
    }


@pytest.mark.host_sandbox
def test_witnesses_off_preserves_the_native_ledger_contract(tmp_path: Path) -> None:
    from enginecheck import Scenario, run

    requirements = (
        "Return the stable public count as 2.",
        "Preserve the separate count status as ready.",
    )
    files = {
        "counter.py": b"COUNT = 1\nSTATUS = 'pending'\n",
        "tests/test_counter.py": (
            b"from counter import COUNT, STATUS\n"
            b"def test_O1_count():\n    assert COUNT == 2\n"
            b"def test_O2_status():\n    assert STATUS == 'ready'\n"
        ),
    }
    obligations = [
        {"id": f"O{index}", "clause": "intro", "obligation": requirement,
         "check": f"Run test_O{index} in tests/test_counter.py.",
         "source": {"clause": "intro", "quote": requirement}, "files": ["counter.py"]}
        for index, requirement in enumerate(requirements, start=1)
    ]
    steps = [
        {"tool": "spec_obligations_answer", "arguments": {"obligations": obligations}},
        {"tool": "obligations", "arguments": {"op": "list"}},
        {"tool": "read", "arguments": {"path": "counter.py"}},
        {"tool": "str_replace", "arguments": {
            "path": "counter.py", "old_str": "COUNT = 1\nSTATUS = 'pending'",
            "new_str": "COUNT = 2\nSTATUS = 'ready'",
        }},
        {"tool": "run_tests", "arguments": {"target": "tests/test_counter.py"}},
        {"tool": "done", "arguments": {"summary": "Returned the public count and preserved its status."}},
    ]
    candidate = Path(runner.__file__).parents[2]
    profile = json.loads((candidate / "src/stateframe/profiles/r2hc3.json").read_bytes())
    for name in ("STATEFRAME_SPEC_WITNESSES", "STATEFRAME_SPEC_WITNESS_PARALLEL"):
        profile["switches"].pop(name, None)
        profile.get("sources", {}).pop(name, None)
    profile_path = tmp_path / "ledger-profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    scenario = Scenario(
        files=files, task=" ".join(requirements), steps=steps,
        cli_args=("--profile", str(profile_path), "--apply-changes"),
        switches={"STATEFRAME_SPEC_OBLIGATIONS": "on"},
        max_turns=12,
    )
    ordinary = run(scenario, tmp_path / "absent")
    explicitly_off = run(replace(scenario, switches={
        **scenario.switches, "STATEFRAME_SPEC_WITNESSES": "off",
    }), tmp_path / "explicitly-off")

    for trace in (ordinary, explicitly_off):
        assert trace.exit_code == 0, trace.output
        assert (trace.repo / "counter.py").read_bytes() == b"COUNT = 2\nSTATUS = 'ready'\n"
        assert not (trace.repo / "tests/_witness").exists()
        assert [row["outcome"] for row in trace.events
                if row.get("kind") == "spec_obligations_extract"] == ["model"]
        assert not any(str(row.get("kind", "")).startswith("blind_witness") for row in trace.events)
        discharges = {
            (row["event"]["id"], row["event"]["test"], row["event"]["green"])
            for row in trace.events
            if row.get("kind") == "spec_obligation_ledger_event" and row["event"].get("op") == "discharge"
        }
        assert discharges == {
            ("O1", "tests/test_counter.py::test_O1_count", True),
            ("O2", "tests/test_counter.py::test_O2_status", True),
        }
        report, = (row for row in trace.events if row.get("kind") == "spec_obligations_final_report")
        assert report["unmet"] == []
        assert len(trace.requests) == len(steps)
        assert any(
            "O1" in str(message.get("content", "")) and "O2" in str(message.get("content", ""))
            for body in trace.request_json for message in body["messages"]
            if message.get("role") == "tool"
        )
    assert explicitly_off.requests == ordinary.requests


def test_engine_run_path_calls_spec_witness_author_triage_and_gate() -> None:
    engine_path = Path(runner.__file__).parent / "engine" / "probes" / "react_repair.py"
    tree = ast.parse(engine_path.read_text(encoding="utf-8"))
    calls = {
        node.func.id if isinstance(node.func, ast.Name)
        else node.func.attr if isinstance(node.func, ast.Attribute) else ""
        for node in ast.walk(tree) if isinstance(node, ast.Call)
    }

    assert {"prepare_witness_authoring_schedule", "author_witness_wave", "triage_witnesses", "witness_gate"} <= calls


def _journal() -> dict[str, object]:
    return {}


def _edit_state(path: str, source: str, *, kind: SpanKind = SpanKind.SPAN) -> EditProtocolRunState:
    state = EditProtocolRunState()
    state.set_request(mint_handles(7, [DeliveredSpan.from_source(path, source, kind=kind)]))
    return state


def _recording_journal():
    class Journal:
        def __init__(self) -> None:
            self.events: list[tuple[str, dict[str, object]]] = []

        def emit(self, name: str, **fields: object) -> None:
            self.events.append((name, fields))

    return Journal()


def _write_witness(root: Path, obligation_id: str, source: str, journal: dict[str, object]) -> str:
    relative = f"tests/_witness/test_W_{obligation_id}.py"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    records = journal.setdefault("blind_witnesses", {})
    assert isinstance(records, dict)
    records[obligation_id] = {"path": relative, "sha256": digest, "status": "authored"}
    return relative


def test_author_input_has_only_spec_source_check_and_public_signatures(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    product = root / "src" / "stateframe"
    product.mkdir(parents=True)
    (product / "api.py").write_text(
        "def double(value: int) -> int:\n"
        "    \"\"\"Double one integer.\"\"\"\n"
        "    implementation_body_witness_leak_7f2e = 'secret body'\n"
        "    return value * 2\n",
        encoding="utf-8",
    )
    agent_tests = root / "tests"
    agent_tests.mkdir()
    (agent_tests / "test_agent_authored.py").write_text(
        "agent_test_witness_leak_c91a = 'misread requirement'\n",
        encoding="utf-8",
    )

    prompt = witness.author_input(
        "The public function doubles its input.", _obligation(), root)

    assert "def stateframe.api.double(value: int) -> int" in prompt
    assert "Double one integer." in prompt
    assert "The public function doubles its input." in prompt
    assert "Call the public function and verify its result." in prompt
    assert "implementation_body_witness_leak_7f2e" not in prompt
    assert "agent_test_witness_leak_c91a" not in prompt
    assert "agent_obligation_summary_must_not_be_in_prompt" not in prompt


def test_public_input_types_preserve_call_shape_and_hide_values(tmp_path: Path) -> None:
    (tmp_path / "orders.py").write_text(
        "class Order: pass\n"
        "class Registry:\n"
        "    async def register(self, item: 'Order', /, *siblings: Order, "
        "owner: list[Order] | None = hidden_default(), **options: str): pass\n"
        "def inspect_item(value: typing.Annotated[Order, secret_metadata], "
        "mode: typing.Literal['secret_mode'], raw: hidden_factory(), *args): pass\n",
        encoding="utf-8",
    )

    api = witness._public_api_signatures(tmp_path)
    assert "register(self, item: Order, /, *siblings: Order, owner: list[Order] | None=..., **options: str)" in api
    assert "inspect_item(value, mode, raw, *args)" in api
    for private_value in ("hidden_default", "secret_metadata", "secret_mode", "hidden_factory"):
        assert private_value not in api


def test_unusable_forward_annotations_preserve_parameter_kinds(tmp_path: Path) -> None:
    long_type = "X" * 513
    wide_union = " | ".join(["int"] * 96)
    (tmp_path / "service.py").write_text(
        f"def run(target: 'invalid[', /, *, keys: '{long_type}', "
        f"flags: {wide_union} = None): pass\n",
        encoding="utf-8",
    )

    api = witness._public_api_signatures(tmp_path)
    assert "def service.run(target, /, *, keys, flags=...)" in api


def test_public_api_signatures_include_dataclass_and_namedtuple_fields_without_bodies(
    tmp_path: Path,
) -> None:
    models = tmp_path / "src" / "shop" / "models.py"
    models.parent.mkdir(parents=True)
    models.write_text(
        "from dataclasses import dataclass\n"
        "from typing import NamedTuple\n\n"
        "@dataclass\n"
        "class Price:\n"
        "    amount: int\n"
        "    currency: str = 'USD'\n\n"
        "    def display(self) -> str:\n"
        "        dataclass_body_witness_secret = 'private'\n"
        "        return f'{self.amount} {self.currency}'\n\n"
        "class Point(NamedTuple):\n"
        "    x: int\n"
        "    y: int = 0\n",
        encoding="utf-8",
    )

    prompt = witness.author_input("Price values have a currency.", _obligation(), tmp_path)

    assert "Price" in prompt
    assert "amount: int" in prompt
    assert "currency: str = 'USD'" in prompt
    assert "Point" in prompt
    assert "x: int" in prompt
    assert "y: int = 0" in prompt
    assert "dataclass_body_witness_secret" not in prompt


def test_public_api_properties_use_the_effective_getter_without_call_syntax(tmp_path: Path) -> None:
    (tmp_path / "catalog.py").write_text(
        "import builtins as public_builtins\n"
        "from builtins import property as builtin_property\n"
        "class Catalog:\n"
        "    @property\n"
        "    def columns(self) -> list[str]:\n"
        "        return ['old_private_body']\n"
        "    @columns.getter\n"
        "    def columns(self) -> tuple[str, ...]:\n"
        "        \"\"\"Columns actually exposed.\"\"\"\n"
        "        return ('updated_private_body',)\n"
        "    @columns.setter\n"
        "    def columns(self, value) -> None:\n"
        "        \"\"\"Setter details stay out of the read signature.\"\"\"\n"
        "    @columns.deleter\n"
        "    def columns(self) -> None:\n"
        "        pass\n"
        "    @builtin_property\n"
        "    def version(self) -> int:\n"
        "        return 1\n"
        "    @public_builtins.property\n"
        "    def owner(self) -> str:\n"
        "        return 'owner_impl'\n"
        "    def set_version(self, value) -> None:\n"
        "        pass\n",
        encoding="utf-8",
    )

    prompt = witness.author_input("Read the schema.", _obligation(), tmp_path)

    assert prompt.count("property catalog.Catalog.columns") == 1
    assert "property catalog.Catalog.columns: tuple[str, ...] — Columns actually exposed." in prompt
    assert "property catalog.Catalog.version: int" in prompt
    assert "property catalog.Catalog.owner: str" in prompt
    assert "def catalog.Catalog.set_version(self, value) -> None" in prompt
    assert "def catalog.Catalog.columns(" not in prompt
    assert "updated_private_body" not in prompt
    assert "Setter details stay out" not in prompt

    frozen = "def catalog.Catalog.version(self) -> int"
    resumed = witness.author_input("Read the schema.", _obligation(), tmp_path, api_signatures=frozen)
    assert frozen in resumed
    assert "property catalog.Catalog.version" not in resumed


@pytest.mark.parametrize(("prefix", "class_body"), [
    ("def property(function): return function\n", "    @property\n"),
    ("from undecided import *\n", "    @property\n"),
    ("", "    property = some_other_decorator\n    @property\n"),
    ("", "    global version\n    @property\n"),
    ("", "    @custom.property\n"),
    ("import builtins as b\nb.property = custom\n", "    @b.property\n"),
    ("", "    @unknown\n    @property\n"),
])
def test_property_labels_are_withheld_for_ambiguous_decorators(tmp_path, prefix, class_body):
    (tmp_path / "catalog.py").write_text(
        prefix + "class Catalog:\n" + class_body + "    def version(self) -> int:\n        return 1\n",
        encoding="utf-8",
    )

    signatures = witness._public_api_signatures(tmp_path)

    assert "property catalog.Catalog.version" not in signatures
    assert "def catalog.Catalog.version(self) -> int" in signatures


def test_overwritten_property_keeps_ordinary_callable_rendering(tmp_path):
    (tmp_path / "catalog.py").write_text(
        "class Catalog:\n"
        "    @property\n"
        "    def version(self) -> int:\n"
        "        return 1\n"
        "    def version(self) -> str:\n"
        "        return 'ordinary method'\n",
        encoding="utf-8",
    )

    signatures = witness._public_api_signatures(tmp_path)

    assert "property catalog.Catalog.version" not in signatures
    assert "def catalog.Catalog.version(self) -> str" in signatures


def test_triage_drops_witness_setup_failures_and_keeps_assertion_failures_red(
    tmp_path: Path, monkeypatch,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pricing.py").write_text(
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class Product:\n"
        "    price: int\n"
        "def discount(price: int) -> int:\n"
        "    return price\n",
        encoding="utf-8",
    )
    state: dict[str, object] = {}
    paths = {
        "O1": _write_witness(root, "O1", "def test_O1_name_error():\n    missing_witness_setup_name()\n", state),
        "O2": _write_witness(
            root, "O2",
            "from pricing import Product\n\ndef test_O2_constructor():\n    Product(unexpected=1)\n",
            state,
        ),
        "O3": _write_witness(
            root, "O3",
            "from pricing import discount\n\ndef test_O3_discount():\n    assert discount(100) == 50\n",
            state,
        ),
        "O4": _write_witness(
            root, "O4",
            "import missing_witness_setup_module_1f5e\n\ndef test_O4_import():\n    assert True\n",
            state,
        ),
        "O5": _write_witness(
            root, "O5",
            "import pytest\nfrom pricing import discount\n\n"
            "def test_O5_expected_type():\n"
            "    with pytest.raises(TypeError):\n"
            "        discount(100)\n",
            state,
        ),
        "O6": _write_witness(
            root, "O6",
            "from attribute_product import discount\n\n"
            "def test_O6_product_attribute_error():\n"
            "    assert discount(100) == 50\n",
            state,
        ),
        "O7": _write_witness(
            root, "O7",
            "from pricing import required_public_api\n\n"
            "def test_O7_required_public_api():\n"
            "    assert required_public_api() == 42\n",
            state,
        ),
    }
    (root / "attribute_product.py").write_text(
        "def discount(price):\n    return price.missing\n", encoding="utf-8",
    )
    home = tmp_path / "isolated-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())

    result = witness.triage_witnesses(root, paths, journal=state)

    assert result["failing"] == ["O3", "O5", "O6", "O7"]
    assert result["dropped_invalid"] == ["O1", "O2", "O4"]
    assert result["final_report"]["witnesses"]["O1"]["status"] == "witness dropped (setup)"
    assert result["final_report"]["witnesses"]["O2"]["status"] == "witness dropped (setup)"
    assert result["final_report"]["witnesses"]["O4"]["status"] == "witness dropped (setup)"
    assert result["final_report"]["witnesses"]["O5"]["status"] == "red"
    assert result["final_report"]["witnesses"]["O6"]["status"] == "red"
    assert result["final_report"]["witnesses"]["O7"]["status"] == "red"
    assert "required_public_api" in result["receipts"][paths["O7"]]["tail"]
    assert state["final_report"] == result["final_report"]
    assert witness.witness_status(state, result["receipts"]) == {
        "O1": "witness dropped (setup)", "O2": "witness dropped (setup)",
        "O3": "red", "O4": "witness dropped (setup)", "O5": "red", "O6": "red",
        "O7": "red",
    }
    assert witness.witness_paths(state) == {
        "O3": paths["O3"], "O5": paths["O5"], "O6": paths["O6"],
        "O7": paths["O7"],
    }
    assert witness.witness_gate(state, result["receipts"])[1] == ("O3", "O5", "O6", "O7")
    dropped = [event for event in state["blind_witness_events"]
               if event["event"] == "blind_witness_dropped"]
    assert [event["id"] for event in dropped] == ["O1", "O2", "O4"]
    for obligation_id in ("O1", "O2", "O4"):
        assert not (root / paths[obligation_id]).exists()
        assert (root / f"tests/_witness/dropped_test_W_{obligation_id}.py").is_file()
    author_calls: list[str] = []
    reauthored = witness.author_witnesses(
        [_obligation(obligation_id) for obligation_id in paths],
        spec_text="Spec text.", repo_root=root,
        call=lambda prompt, _max_tokens: author_calls.append(prompt) or "",
        window=4096, cap=1024, journal=state,
    )
    assert reauthored == {
        "O3": paths["O3"], "O5": paths["O5"], "O6": paths["O6"], "O7": paths["O7"],
    }
    assert author_calls == []


def test_setup_classifier_keeps_product_type_error_red_through_symlinked_workspace(
    tmp_path: Path,
) -> None:
    actual_root = tmp_path / "workspace"
    actual_root.mkdir()
    product = actual_root / "pricing.py"
    product.write_text("def apply_discount(price):\n    return price\n", encoding="utf-8")
    witness_file = actual_root / "tests" / "_witness" / "test_W_O1.py"
    witness_file.parent.mkdir(parents=True)
    witness_file.write_text("def test_O1_product():\n    pass\n", encoding="utf-8")
    linked_root = tmp_path / "workspace-link"
    linked_root.symlink_to(actual_root, target_is_directory=True)

    failure = ElementTree.Element(
        "failure", {"type": "TypeError", "message": "product rejected the witness call"},
    )
    failure.text = f'File "{product}", line 1, in apply_discount\nTypeError: wrong product signature'
    case = ElementTree.Element("testcase", {"name": "test_O1_product"})
    case.append(failure)

    setup_error = witness._junit_setup_error(
        [case], root=linked_root, witness_file=witness_file.resolve())

    assert setup_error is None, (
        "product TypeError was incorrectly dropped as witness setup through a symlinked root"
    )


@pytest.mark.parametrize("oversized_dimension", ["bytes", "files"])
def test_triage_still_runs_witness_when_workspace_exceeds_copy_advisory_limit(
    tmp_path: Path, monkeypatch, oversized_dimension: str,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    state: dict[str, object] = {}
    path = _write_witness(root, "O1", "def test_O1_ok():\n    assert True\n", state)
    home = tmp_path / "isolated-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setattr(witness, "WITNESS_PROCESS_TIMEOUT_SECONDS", 10)
    if oversized_dimension == "bytes":
        size_report = (witness.WITNESS_COPY_WARN_BYTES + 1, 1)
    else:
        size_report = (0, witness.WITNESS_COPY_WARN_FILES + 1)
    monkeypatch.setattr(witness, "_witness_tree_size", lambda _root: size_report)

    result = witness.triage_witnesses(root, {"O1": path}, journal=state)

    assert result["receipts"].get(path, {}).get("status") == "passed", (
        "workspace size preflight dropped the witness before pytest started"
    )
    assert result["dropped_invalid"] == []
    assert witness.witness_gate(state, result["receipts"]) == (True, (), "")


def test_triage_drops_name_error_from_witness_fixture_setup(
    tmp_path: Path, monkeypatch,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    state: dict[str, object] = {}
    source = (
        "import pytest\n\n"
        "@pytest.fixture\n"
        "def witness_setup():\n"
        "    missing_fixture_setup_name()\n\n"
        "def test_O1_fixture_setup(witness_setup):\n"
        "    assert witness_setup is None\n"
    )
    paths = {"O1": _write_witness(root, "O1", source, state)}
    home = tmp_path / "isolated-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setattr(witness, "WITNESS_PROCESS_TIMEOUT_SECONDS", 10)

    result = witness.triage_witnesses(root, paths, journal=state)

    assert result["dropped_invalid"] == ["O1"]
    assert result["failing"] == []
    assert result["final_report"]["witnesses"]["O1"]["status"] == "witness dropped (setup)"


def test_triage_distinguishes_missing_fixtures_from_product_setup_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    (root / "fare.py").write_text(
        "def total(price):\n    return 2 * price\n\n"
        "def broken_total():\n    raise AttributeError(\"fixture 'registry' not found\")\n",
        encoding="utf-8",
    )
    (root / "tests/conftest.py").write_text(
        "import pytest\n\n@pytest.fixture\ndef configured_price():\n    return 2\n",
        encoding="utf-8",
    )
    state: dict[str, object] = {}
    paths = {
        "O1": _write_witness(
            root, "O1",
            "from fare import total\n\n"
            "def test_O1_total(registry):\n    assert total(registry.price) == 4\n",
            state,
        ),
        "O2": _write_witness(
            root, "O2",
            "import pytest\nfrom fare import broken_total\n\n"
            "@pytest.fixture\ndef product_total():\n    return broken_total()\n\n"
            "def test_O2_total(product_total):\n    assert product_total == 4\n",
            state,
        ),
        "O3": _write_witness(
            root, "O3",
            "from fare import total\n\n"
            "def test_O3_total(tmp_path, configured_price):\n"
            "    (tmp_path / 'amount').write_text(str(configured_price), encoding='utf-8')\n"
            "    assert total(int((tmp_path / 'amount').read_text(encoding='utf-8'))) == 4\n",
            state,
        ),
    }
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())

    result = witness.triage_witnesses(root, paths, journal=state)

    assert result["dropped_invalid"] == ["O1"]
    assert result["failing"] == ["O2"]
    assert result["receipts"][paths["O3"]]["status"] == "passed"
    assert paths["O1"] not in result["receipts"]
    assert "broken_total" in result["receipts"][paths["O2"]]["tail"]
    dropped, = (event for event in state["blind_witness_events"]
                if event["event"] == "blind_witness_dropped")
    assert (dropped["reason"], dropped["detail"]) == ("setup", "fixture_error")


def test_triage_times_out_each_witness_process_and_continues_with_sibling(
    tmp_path: Path, monkeypatch,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    state: dict[str, object] = {}
    paths = {
        "O1": _write_witness(
            root, "O1",
            "import time\n\ndef test_O1_hangs():\n    while True:\n        time.sleep(1)\n",
            state,
        ),
        "O2": _write_witness(root, "O2", "def test_O2_sibling():\n    assert True\n", state),
    }
    home = tmp_path / "isolated-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    assert witness.WITNESS_PROCESS_TIMEOUT_SECONDS == 120
    monkeypatch.setattr(witness, "WITNESS_PROCESS_TIMEOUT_SECONDS", 2)
    commands: list[list[str]] = []
    run = witness._run_witness_sandboxed

    def record_process(command, root, *args, **kwargs):
        commands.append(list(command))
        return run(command, root, *args, **kwargs)

    monkeypatch.setattr(witness, "_run_witness_sandboxed", record_process)

    result = witness.triage_witnesses(root, paths, journal=state)

    assert len(commands) == 2, "triage did not start one pytest process per witness file"
    assert [command[-1] for command in commands] == list(paths.values())
    assert result["dropped_invalid"] == ["O1"]
    assert result["failing"] == []
    assert result["receipts"][paths["O2"]]["status"] == "passed", (
        "sibling witness did not finish after the hanging witness timed out"
    )
    assert result["final_report"]["witnesses"]["O1"]["status"] == "witness dropped (setup)"
    assert witness.witness_gate(state, result["receipts"]) == (True, (), "")
    timeout_event = next(
        event for event in state["blind_witness_events"]
        if event["event"] == "blind_witness_dropped" and event["id"] == "O1"
    )
    assert timeout_event["detail"] == "timeout"
    assert not (root / paths["O1"]).exists()
    assert (root / "tests/_witness/dropped_test_W_O1.py").is_file()


def test_triage_uses_a_fresh_isolated_subprocess_environment(
    tmp_path: Path, monkeypatch,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    state: dict[str, object] = {}
    paths = {"O1": _write_witness(root, "O1", "def test_O1_ok():\n    assert True\n", state)}
    parent_home = tmp_path / "parent-home"
    parent_home.mkdir()
    monkeypatch.setenv("HOME", str(parent_home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setenv("STATEFRAME_WITNESS_INHERIT_CANARY", "must-not-reach-witness")
    monkeypatch.setattr(witness, "WITNESS_PROCESS_TIMEOUT_SECONDS", 2)
    captured_environment: dict[str, str] = {}
    run = witness._run_witness_sandboxed

    def record_process(command, root, *args, **kwargs):
        environment = kwargs.get("environment")
        assert isinstance(environment, dict), "witness pytest process received no isolated environment"
        captured_environment.update(environment)
        return run(command, root, *args, **kwargs)

    monkeypatch.setattr(witness, "_run_witness_sandboxed", record_process)

    result = witness.triage_witnesses(root, paths, journal=state)

    assert result["receipts"][paths["O1"]]["status"] == "passed"
    assert captured_environment.get("HOME") != str(parent_home), (
        "witness pytest process inherited the runner's home"
    )
    assert captured_environment.get("STATEFRAME_HOME") != isolated_stateframe_home(), (
        "witness pytest process inherited the runner's StateFrame home"
    )
    assert captured_environment.get("STATEFRAME_HOME") == str(Path(captured_environment["HOME"]).parent
                                                                  / "stateframe-home"), (
        "witness pytest process did not receive a child-local StateFrame home"
    )
    assert "STATEFRAME_WITNESS_INHERIT_CANARY" not in captured_environment, (
        "witness pytest process inherited unrelated StateFrame settings"
    )


def test_triage_preserves_src_project_imports_inside_the_sandbox(
    tmp_path: Path, monkeypatch,
) -> None:
    root = tmp_path / "repo"
    package = root / "src" / "witness_product"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "api.py").write_text("def value():\n    return 7\n", encoding="utf-8")
    state: dict[str, object] = {}
    path = _write_witness(
        root, "O1",
        "from witness_product.api import value\n\n"
        "def test_O1_src_import():\n"
        "    assert value() == 7\n",
        state,
    )
    home = tmp_path / "isolated-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setattr(witness, "WITNESS_PROCESS_TIMEOUT_SECONDS", 10)
    environments: list[dict[str, str]] = []
    run = witness._run_witness_sandboxed

    def record_process(command, root, *args, **kwargs):
        environment = kwargs.get("environment")
        assert isinstance(environment, dict), "witness pytest process received no isolated environment"
        environments.append(environment)
        return run(command, root, *args, **kwargs)

    monkeypatch.setattr(witness, "_run_witness_sandboxed", record_process)

    result = witness.triage_witnesses(root, {"O1": path}, journal=state)

    assert environments, "triage did not start a witness pytest process"
    assert any(
        Path(entry).name == "src"
        and Path(entry).parent.name.startswith("workspace-")
        for entry in environments[0]["PYTHONPATH"].split(os.pathsep)
    ), "witness subprocess environment omitted the copied src/ import root"
    assert result.get("receipts", {}).get(path, {}).get("status") == "passed"
    assert result["dropped_invalid"] == []


def test_author_writes_one_host_witness_and_round_trips_its_hash(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    journal = _journal()
    prompts: list[str] = []
    token_limits: list[int] = []
    source = "from stateframe.api import double\n\ndef test_double():\n    assert double(3) == 6\n"

    def call(prompt: str, max_tokens: int) -> str:
        prompts.append(prompt)
        token_limits.append(max_tokens)
        assert max_tokens > 0
        return f"```python\n{source}```"

    paths = witness.author_witnesses(
        [_obligation()], spec_text="The public function doubles its input.",
        repo_root=root, call=call, window=4096, cap=1024, journal=journal)

    assert paths == {"O1": "tests/_witness/test_W_O1.py"}
    file_path = root / paths["O1"]
    assert file_path.read_text(encoding="utf-8") == source
    record = journal["blind_witnesses"]["O1"]
    assert record["sha256"] == hashlib.sha256(source.encode()).hexdigest()
    restored = json.loads(json.dumps(journal))
    assert witness.witness_paths(restored) == paths
    assert restored["blind_witnesses"]["O1"]["sha256"] == record["sha256"]
    assert prompts == [witness.author_input(
        "The public function doubles its input.", _obligation(), root)]
    prompt_tokens = (len(prompts[0].encode("utf-8")) + 3) // 4
    assert token_limits == [min(1024, 4096 - prompt_tokens - witness.OUTPUT_RESERVE_TOKENS)]
    assert any(event["event"] == "blind_witness_authored" for event in journal["blind_witness_events"])


def test_authoring_never_sends_an_over_budget_prompt(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    journal = _journal()
    calls: list[str] = []

    paths = witness.author_witnesses(
        [_obligation()], spec_text="s" * (witness.MAX_INPUT_TOKENS * 4),
        repo_root=root, call=lambda prompt, _max_tokens: calls.append(prompt) or "",
        window=100_000, cap=100_000, journal=journal)

    assert paths == {}
    assert calls == []
    assert journal["blind_witnesses"]["O1"]["status"] == "missing"
    assert any(
        event["event"] == "blind_witness_missing" and event["reason"] == "input_over_budget"
        for event in journal["blind_witness_events"]
    )


def test_witness_status_and_gate_require_green_receipts() -> None:
    state = {
        "spec_obligations": {"obligations": [_obligation()]},
        "blind_witnesses": {
            "O1": {"path": "tests/_witness/test_W_O1.py", "sha256": "a" * 64},
        },
    }

    red_receipt = {
        "tests/_witness/test_W_O1.py": {
            "status": "failed", "tail": "assert 4 == 6", "sha256": "a" * 64,
        },
    }
    assert witness.witness_status(state, red_receipt) == {"O1": "red"}
    ok, open_ids, red_tail = witness.witness_gate(state, red_receipt)
    assert not ok and open_ids == ("O1",) and "assert 4 == 6" in red_tail

    ok, open_ids, _ = witness.witness_gate(state, {})
    assert not ok and open_ids == ("O1",)

    green_receipt = {"tests/_witness/test_W_O1.py": {
        "status": "passed", "passed": 1, "sha256": "a" * 64,
    }}
    assert witness.witness_status(state, green_receipt) == {"O1": "green"}
    assert witness.witness_gate(state, green_receipt) == (True, (), "")
    stale_receipt = {"tests/_witness/test_W_O1.py": {"status": "passed", "sha256": "b" * 64}}
    assert witness.witness_status(state, stale_receipt) == {"O1": "missing"}
    assert witness.witness_gate(state, stale_receipt)[1] == ("O1",)


def test_unmet_disputed_and_superseded_obligations_are_ledger_exemptions() -> None:
    state = {
        "spec_obligations": {"obligations": [
            {"id": "O1", "status": "UNMET"},
            {"id": "O2", "status": "DISPUTED"},
            {"id": "O3", "status": "SUPERSEDED"},
        ]},
    }

    assert witness.witness_gate(state, {}) == (True, (), "")


def test_witness_write_is_refused_when_switch_is_on_and_allowed_when_off(
    tmp_path: Path, monkeypatch,
) -> None:
    root = tmp_path / "repo"
    relpath = "tests/_witness/test_W_O1.py"
    target = root / relpath
    target.parent.mkdir(parents=True)
    original = "def test_O1_behavior():\n    assert True\n"
    target.write_text(original, encoding="utf-8")
    handle_state = _edit_state(relpath, original)
    handle = handle_state.handle_map.records[0].handle
    journal = _recording_journal()
    reads: list[Path] = []

    def read_bytes(path: Path) -> bytes:
        reads.append(path)
        return path.read_bytes()

    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "on")
    assert task_scope_refusal(relpath, ()) == witness.refusal_text(relpath)
    refused = execute_edit_source(
        root, {"edits": [{"handle": handle, "old_text": "assert True", "new_text": "assert False"}]},
        state=handle_state, read_bytes=read_bytes, journal=journal,
        not_editable=lambda _relative: "generic protected-path refusal")

    assert refused.status == "REJECTED"
    assert witness.refusal_text(relpath) in refused.detail
    assert target.read_text(encoding="utf-8") == original
    assert reads == []
    assert any(event == "blind_witness_edit_refused" for event, _ in journal.events)

    rewrite_state = _edit_state(relpath, original, kind=SpanKind.REWRITE)
    rewrite_handle = rewrite_state.handle_map.records[0].handle
    rewritten = execute_rewrite_source(
        root, {"handle": rewrite_handle, "new_text": "def test_O1_behavior():\n    assert False\n"},
        state=rewrite_state, read_bytes=read_bytes, journal=journal,
        not_editable=lambda _relative: "generic protected-path refusal")
    assert rewritten.status == "REJECTED"
    assert witness.refusal_text(relpath) in rewritten.detail
    assert target.read_text(encoding="utf-8") == original
    assert reads == []
    assert sum(event == "blind_witness_edit_refused" for event, _ in journal.events) == 2

    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "off")
    assert task_scope_refusal(relpath, ()) is None
    allowed_state = _edit_state(relpath, original)
    allowed_handle = allowed_state.handle_map.records[0].handle
    allowed = execute_edit_source(
        root, {"edits": [{"handle": allowed_handle, "old_text": "assert True", "new_text": "assert False"}]},
        state=allowed_state, read_bytes=Path.read_bytes, journal=journal)

    assert allowed.status == "APPLIED"
    assert sum(event == "blind_witness_edit_refused" for event, _ in journal.events) == 2
    assert target.read_text(encoding="utf-8") == original.replace("assert True", "assert False")


def test_witness_path_match_is_exact_and_refusal_copy_is_actionable() -> None:
    assert witness.is_witness_path("tests/_witness/test_W_O42.py")
    assert witness.is_witness_path("/work/repo/tests/_witness/test_W_O42.py")
    assert not witness.is_witness_path("tests/test_W_O42.py")
    assert not witness.is_witness_path("tests/_witness/test_W_O42_extra.py")
    assert "witness tests are read-only; fix the product so the witness passes" in witness.refusal_text(
        "tests/_witness/test_W_O42.py")


def test_author_input_includes_public_api_from_bundled_project_root(tmp_path: Path) -> None:
    project = tmp_path / "discount_bug"
    pricing = project / "shop" / "pricing.py"
    pricing.parent.mkdir(parents=True)
    pricing.write_text(
        "def apply_discount(price: int, percent: int) -> int:\n"
        "    \"\"\"Apply a percentage discount.\"\"\"\n"
        "    bundled_pricing_implementation_leak_72ce = 'private'\n"
        "    return price\n",
        encoding="utf-8",
    )

    prompt = witness.author_input("Spec text.", _obligation(), project)

    assert "shop.pricing.apply_discount(price: int, percent: int) -> int" in prompt
    assert "Apply a percentage discount." in prompt
    assert "bundled_pricing_implementation_leak_72ce" not in prompt


def test_author_input_uses_import_names_from_standard_src_layout(tmp_path: Path) -> None:
    package = tmp_path / "src" / "shop"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("def make_shop():\n    return {}\n", encoding="utf-8")
    (package / "pricing.py").write_text("def apply_discount(price):\n    return price\n", encoding="utf-8")

    prompt = witness.author_input("Spec text.", _obligation(), tmp_path)

    assert "def shop.pricing.apply_discount(price)" in prompt
    assert "def shop.make_shop()" in prompt
    assert "src.shop" not in prompt


@pytest.mark.parametrize("restrict_default_collection", [False, True])
def test_author_input_excludes_custom_pytest_module(
    tmp_path: Path, restrict_default_collection: bool,
) -> None:
    config = "[pytest]\npython_files = check_*.py\n"
    if restrict_default_collection:
        config += "testpaths = tests\n"
    (tmp_path / "pytest.ini").write_text(config, encoding="utf-8")
    package = tmp_path / "shop"
    package.mkdir()
    (package / "pricing.py").write_text("def apply_discount(price):\n    return price\n", encoding="utf-8")
    (package / "check_pricing.py").write_text(
        'def test_custom_agent_case_18fa():\n    """Custom agent specification leak 18fa."""\n    assert True\n',
        encoding="utf-8",
    )

    prompt = witness.author_input("Spec text.", _obligation(), tmp_path)

    assert "def shop.pricing.apply_discount(price)" in prompt
    assert "test_custom_agent_case_18fa" not in prompt
    assert "Custom agent specification leak 18fa." not in prompt


@pytest.mark.parametrize("config_name", ["pytest.toml", ".pytest.toml"])
def test_author_input_excludes_pytest_toml_test_modules(tmp_path: Path, config_name: str) -> None:
    (tmp_path / config_name).write_text('[pytest]\npython_files = ["check_*.py"]\n', encoding="utf-8")
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "pricing.py").write_text("def apply_discount(price):\n    return price\n", encoding="utf-8")
    (tmp_path / "check_pricing.py").write_text(
        'def test_agent_pricing():\n    """Agent-authored price expectation 423a."""\n    assert True\n',
        encoding="utf-8",
    )

    prompt = witness.author_input("Spec text.", _obligation(), tmp_path)

    assert "def pricing.apply_discount(price)" in prompt
    assert "test_agent_pricing" not in prompt
    assert "Agent-authored price expectation 423a." not in prompt


def test_author_input_excludes_colocated_agent_test_api_and_docstring(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    package = root / "src" / "stateframe"
    (package / "tests").mkdir(parents=True)
    (package / "api.py").write_text(
        "def public_api(value: int) -> int:\n"
        "    \"\"\"Public API contract.\"\"\"\n"
        "    return value\n",
        encoding="utf-8",
    )
    (package / "tests" / "test_agent_authored.py").write_text(
        "def test_agent_test_leak_51ab():\n"
        "    \"\"\"Agent test docstring leak 8d0c.\"\"\"\n"
        "    assert True\n",
        encoding="utf-8",
    )

    prompt = witness.author_input("Spec text.", _obligation(), root)

    assert "stateframe.api.public_api(value: int) -> int" in prompt
    assert "test_agent_test_leak_51ab" not in prompt
    assert "Agent test docstring leak 8d0c." not in prompt


def test_witness_admission_has_no_witness_specific_code_in_shell_infrastructure() -> None:
    engine = Path(witness.__file__).parent
    for name in ("kernel_effects.py", "kernel_shell_tool.py"):
        tree = ast.parse((engine / name).read_text(encoding="utf-8"))
        references = {
            value for node in ast.walk(tree)
            for value in (getattr(node, "id", ""), getattr(node, "name", ""),
                          getattr(node, "value", ""))
            if isinstance(value, str) and "blind_witness" in value
        }
        assert not references, f"{name} contains witness admission: {sorted(references)}"


@pytest.mark.parametrize("defer_policy", [False, True])
def test_shell_effect_policy_refuses_witness_overwrite_and_delete_when_enabled(
    tmp_path: Path, monkeypatch, defer_policy: bool,
) -> None:
    root = tmp_path / "repo"
    relative = "tests/_witness/test_W_O1.py"
    target = root / relative
    target.parent.mkdir(parents=True)
    original = "def test_O1_behavior():\n    assert True\n"
    target.write_text(original, encoding="utf-8")
    before = scan(root, exclude=lambda _path: False)
    base_policy = effect_policy_for_run(
        root,
        {"files": {}, "scoped_edits": False, "tier": "USER-REPO",
         "runner_kind": "pytest", "protect_tests": "off"},
        set(), baseline_manifest=before,
    )
    shell = ShellTool(tmp_path, ToolSettings(run_env=False), {}, SimpleNamespace())
    shell.root = root
    if defer_policy:
        def load_policy() -> None:
            shell.policy = base_policy
            shell._load_effect_policy = None

        shell._load_effect_policy = load_policy
    else:
        shell.policy = base_policy
    monkeypatch.setattr(kernel_shell_tool, "_active", shell)
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    witness.author_witnesses(
        [_obligation()], spec_text="Spec text.", repo_root=root,
        call=lambda _prompt, _max_tokens: original, window=4096, cap=1024, journal=_journal(),
    )
    if defer_policy:
        shell._load_effect_policy()
        assert shell._load_effect_policy is None
    policy = shell.policy
    prior = before[relative]
    changed = Entry("file", prior.mode, hashlib.sha256(b"changed").hexdigest(), 7)

    overwrite = classify_effect(relative, prior, changed)
    deletion = classify_effect(relative, prior, None)
    protected_reason = f"protected test tree: {witness.refusal_text(relative)}"

    assert overwrite is not None and policy.authorize(overwrite) == (False, protected_reason)
    assert deletion is not None and policy.authorize(deletion) == (False, protected_reason)
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "off")
    assert overwrite is not None and policy.authorize(overwrite)[0] is True
    assert deletion is not None and policy.authorize(deletion)[0] is True


def test_shell_witness_refusal_is_written_to_run_journal(tmp_path: Path, monkeypatch) -> None:
    journal = _recording_journal()
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "pricing.py").write_text("def apply_discount(price):\n    return price // 2\n", encoding="utf-8")
    relative = "tests/_witness/test_W_O1.py"
    reason = witness.refusal_text(relative)
    target = root / relative
    source = "from pricing import apply_discount\ndef test_O1_discount():\n    assert apply_discount(100) == 50\n"

    def run(_argv, _capability, *, cwd: Path) -> ExecResult:
        (cwd / relative).write_text("assert True\n", encoding="utf-8")
        return ExecResult(0, False, b"", False, 0, 0.01, CleanupReport(True, 0, (), "test cleanup"))

    process = SimpleNamespace(configure=lambda _capability: None, run=run)
    shell = ShellTool(tmp_path, ToolSettings(run_env=False), {}, process)
    shell.bind(root, {"files": {}, "scoped_edits": False, "protect_tests": "off"}, set())
    monkeypatch.setattr(kernel_shell_tool, "_active", shell)
    configure_replay(tmp_path, active=False)
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    paths = witness.author_witnesses(
        [_obligation()], spec_text="Spec text.", repo_root=root,
        call=lambda _prompt, _max_tokens: source, window=4096, cap=1024, journal=journal,
    )
    assert paths == {"O1": relative}

    reply = shell.execute({"command": "python change.py"}, "rewrite-witness")

    assert reply.observation.startswith("REFUSED PROTECTED_TEST:")
    assert reason in reply.observation
    assert reply.applied == ()
    assert target.read_text(encoding="utf-8") == source
    assert any(name == "blind_witness_edit_refused" and fields.get("reason") == reason
               for name, fields in journal.events)


def test_agent_receipt_cannot_greenlight_witness_by_obligation_substring() -> None:
    path = "tests/_witness/test_W_O1.py"
    digest = "a" * 64
    state = {
        "spec_obligations": {"obligations": [_obligation()]},
        "blind_witnesses": {"O1": {"path": path, "sha256": digest}},
    }
    unrelated = {"tests/test_price.py::test_O1_discount": {"status": "passed"}}

    assert witness.witness_status(state, unrelated) == {"O1": "missing"}
    assert witness.witness_gate(state, unrelated) == (False, ("O1",), "")


def test_witness_receipt_requires_its_digest_and_a_passed_case() -> None:
    path = "tests/_witness/test_W_O1.py"
    digest = "a" * 64
    state = {
        "spec_obligations": {"obligations": [_obligation()]},
        "blind_witnesses": {"O1": {"path": path, "sha256": digest}},
    }

    assert witness.witness_status(state, {path: {"status": "passed"}}) == {"O1": "missing"}
    skipped = {path: {"status": "PASS", "passed": 0, "skipped": 1, "sha256": digest}}
    assert witness.witness_status(state, skipped) != {"O1": "green"}
    assert witness.witness_gate(state, skipped)[0] is False
    skipped_case = {
        f"{path}::test_O1_behavior": {
            "status": "PASS", "passed": 0, "skipped": 1, "sha256": digest,
        },
    }
    assert witness.witness_status(state, skipped_case) == {"O1": "missing"}
    case_receipt = {f"{path}::test_O1_behavior": {"status": "passed", "sha256": digest}}
    assert witness.witness_status(state, case_receipt) == {"O1": "green"}


@pytest.mark.parametrize("receipt_shape", ["by_nodeid", "sequence"])
@pytest.mark.parametrize("second_status", ["passed", "failed", "skipped"])
def test_witness_gate_requires_all_parametrized_cases(
    receipt_shape: str, second_status: str,
) -> None:
    path = "tests/_witness/test_W_O1.py"
    digest = "a" * 64
    state = {"blind_witnesses": {"O1": {"path": path, "sha256": digest}}}
    first = {"status": "passed", "sha256": digest}
    second = {"status": second_status, "sha256": digest}
    tail = "assert 4 == 6" if second_status == "failed" else ""
    if tail:
        second["tail"] = tail
    cases = {f"{path}::test_prices[first]": first, f"{path}::test_prices[second]": second}
    expected = (True, (), "") if second_status == "passed" else (False, ("O1",), tail)
    for items in (list(cases.items()), list(reversed(cases.items()))):
        receipts = (dict(items) if receipt_shape == "by_nodeid" else
                    [{**value, "nodeid": key} for key, value in items])
        assert witness.witness_gate(state, {"tests": receipts}) == expected


def test_witness_gate_uses_latest_outcome_for_a_retested_case() -> None:
    path = "tests/_witness/test_W_O1.py"
    digest = "a" * 64
    state = {"blind_witnesses": {"O1": {"path": path, "sha256": digest}}}
    first = {"nodeid": f"{path}::test_prices[first]", "sha256": digest}
    second = {"nodeid": f"{path}::test_prices[second]", "sha256": digest}
    receipts = [
        {**first, "status": "failed"},
        {**first, "status": "passed"},
        {**second, "status": "passed"},
    ]

    assert witness.witness_gate(state, receipts) == (True, (), "")


def test_author_rejects_a_vacuous_acceptance_test(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    journal = _journal()
    paths = witness.author_witnesses(
        [_obligation()], spec_text="The public function doubles its input.",
        repo_root=root,
        call=lambda _prompt, _max_tokens: "```python\ndef test_O1_discount():\n    pass\n```",
        window=4096, cap=1024, journal=journal,
    )

    assert paths == {}
    assert not (root / "tests/_witness/test_W_O1.py").exists()
    assert journal["blind_witnesses"]["O1"]["status"] == "missing"


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("body, expected_authored", [("pass", False), ("verify_discount()", True)])
def test_author_requires_assertion_reachable_from_the_test(
    tmp_path: Path, nested: bool, body: str, expected_authored: bool,
) -> None:
    helper = "def verify_discount():\n    assert apply_discount(100, 50) == 50\n"
    test_head = "def test_O1_discount():\n"
    source = "from shop.pricing import apply_discount\n"
    if nested:
        source += test_head + "".join(f"    {line}\n" for line in helper.splitlines())
    else:
        source += helper + test_head
    source += f"    {body}\n"
    journal = _journal()

    paths = witness.author_witnesses(
        [_obligation()], spec_text="A 50% discount halves the price.", repo_root=tmp_path,
        call=lambda _prompt, _max_tokens: source, window=4096, cap=1024, journal=journal,
    )

    path = "tests/_witness/test_W_O1.py"
    assert paths == ({"O1": path} if expected_authored else {})
    assert (tmp_path / path).exists() is expected_authored
    assert journal["blind_witnesses"]["O1"]["status"] == ("authored" if expected_authored else "missing")


def test_author_keeps_witness_that_asserts_in_a_thread_pool_helper(tmp_path: Path, monkeypatch) -> None:
    source = """\
from concurrent.futures import ThreadPoolExecutor
from pricing_example import apply_discount

def verify_discount(price):
    assert apply_discount(price) == price // 2, f"Expected half price for {price}"

def test_O1_discount():
    with ThreadPoolExecutor(max_workers=2) as executor:
        try:
            list(executor.map(verify_discount, [50, 100], timeout=2))
        except TimeoutError as error:
            raise AssertionError("Discount callbacks did not finish") from error
"""
    journal = _journal()
    paths = witness.author_witnesses(
        [_obligation()], spec_text="A 50% discount halves the price.", repo_root=tmp_path,
        call=lambda _prompt, _max_tokens: source, window=4096, cap=1024, journal=journal,
    )

    path = "tests/_witness/test_W_O1.py"
    assert paths == {"O1": path}
    assert (tmp_path / path).read_text(encoding="utf-8") == source
    assert journal["blind_witnesses"]["O1"]["status"] == "authored"

    monkeypatch.setitem(sys.modules, "pricing_example", SimpleNamespace(apply_discount=lambda price: price))
    spec = importlib.util.spec_from_file_location("discount_witness", tmp_path / path)
    assert spec is not None and spec.loader is not None
    test_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(test_module)
    with pytest.raises(AssertionError, match="Expected half price"):
        test_module.test_O1_discount()
    test_module.apply_discount = lambda price: price // 2
    test_module.test_O1_discount()


def test_author_ignores_uninvoked_helper_passed_to_an_unrelated_map() -> None:
    source = """\
from pricing_example import apply_discount
from unittest.mock import Mock

def verify_discount(price):
    assert apply_discount(price) == price // 2

def test_O1_discount():
    fake_executor = Mock()
    fake_executor.map(verify_discount, [50, 100])
"""
    assert witness._parse_python_response(source) is None


@pytest.mark.parametrize(
    ("iteration", "expected_authored"),
    [
        ("for result in executor.map(verify_discount, [50, 100]):\n    break", False),
        ("for result in executor.map(verify_discount, [50, 100]):\n    return", False),
        ("for result in executor.map(verify_discount, [50, 100]):\n    for _ in (1,):\n        break", True),
    ],
)
def test_thread_pool_map_iteration_must_reach_all_results(
    iteration: str, expected_authored: bool,
) -> None:
    body = "\n".join(f"        {line}" for line in iteration.splitlines())
    source = (
        "from concurrent.futures import ThreadPoolExecutor\n"
        "from pricing_example import apply_discount\n\n"
        "def verify_discount(price):\n"
        "    actual = apply_discount(price)\n"
        "    assert actual == price // 2\n"
        "    return actual\n\n"
        "def test_O1_discount():\n"
        "    with ThreadPoolExecutor(max_workers=2) as executor:\n"
        f"{body}\n"
    )

    assert (witness._parse_python_response(source) is not None) is expected_authored


@pytest.mark.parametrize(
    ("result_handling", "expected_authored"),
    [
        ("results = executor.map(verify_discount, [50, 100])\nlist(results)", True),
        ("[result for result in executor.map(verify_discount, [50, 100]) ]", True),
        ("results = executor.map(verify_discount, [50, 100])\nresults = []\nlist(results)", False),
        ("assert True or list(executor.map(verify_discount, [50, 100]))", False),
        ("list = lambda _results: None\nlist(executor.map(verify_discount, [50, 100]))", False),
    ],
)
def test_thread_pool_map_alias_must_reach_unconditional_consumer(
    result_handling: str, expected_authored: bool,
) -> None:
    body = "\n".join(f"        {line}" for line in result_handling.splitlines())
    source = (
        "from concurrent.futures import ThreadPoolExecutor\n"
        "from pricing_example import apply_discount\n\n"
        "def verify_discount(price):\n"
        "    actual = apply_discount(price)\n"
        "    assert actual == price // 2\n"
        "    return actual\n\n"
        "def test_O1_discount():\n"
        "    with ThreadPoolExecutor(max_workers=2) as executor:\n"
        f"{body}\n"
    )

    assert (witness._parse_python_response(source) is not None) is expected_authored


def test_unconsumed_thread_pool_map_cannot_greenlight_full_price_product(tmp_path: Path) -> None:
    source = """\
from concurrent.futures import ThreadPoolExecutor
from pricing_example import apply_discount

def verify_discount(price):
    assert apply_discount(price) == price // 2

def test_O1_discount():
    with ThreadPoolExecutor(max_workers=2) as executor:
        executor.map(verify_discount, [50, 100])
"""
    (tmp_path / "pricing_example.py").write_text(
        "def apply_discount(price):\n    return price\n", encoding="utf-8",
    )
    preview = tmp_path / "discount_witness.py"
    preview.write_text(source + "\nif __name__ == '__main__':\n    test_O1_discount()\n", encoding="utf-8")
    home = tmp_path / "isolated-home"
    home.mkdir()
    environment = os.environ.copy()
    environment["HOME"] = str(home)
    environment["STATEFRAME_HOME"] = isolated_stateframe_home()

    # The worker assertions fail, but the discarded map iterator lets this test return normally.
    try:
        reproduction = subprocess.run(
            [sys.executable, str(preview)], cwd=tmp_path, env=environment,
            capture_output=True, timeout=5, check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("the unconsumed-map reproduction never returned within 5 seconds", pytrace=False)
    assert reproduction.returncode == 0, (
        "the unconsumed-map reproduction did not return normally against the full-price implementation"
    )
    assert witness._parse_python_response(source) is None, (
        "the witness parser accepted a discarded ThreadPoolExecutor.map() iterator"
    )

    root = tmp_path / "repo"
    root.mkdir()
    journal: dict[str, object] = {}
    authored = witness.author_witnesses(
        [_obligation()], spec_text="A 50% discount halves the price.", repo_root=root,
        call=lambda _prompt, _max_tokens: source, window=4096, cap=1024, journal=journal,
    )
    assert authored == {}
    assert journal["blind_witnesses"]["O1"]["status"] == "missing"
    # 12-01 liveness policy: a rejected (never-authored) witness is never trusted
    # as green; the obligation stays unwitnessed with a typed warning, and does
    # not refuse done forever.
    assert "WITNESS_AUTHOR_FAILED" in json.dumps(journal.get("blind_witness_events", journal))
    assert witness.witness_status(journal, {})["O1"] == "missing"


def test_annotated_thread_pool_assignment_is_checked_for_unconsumed_results() -> None:
    source = """\
from concurrent.futures import ThreadPoolExecutor
from pricing_example import apply_discount

def verify_discount(price):
    assert apply_discount(price) == price // 2

def test_O1_discount():
    executor: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=1)
    executor.map(verify_discount, [50])
"""

    assert witness._parse_python_response(source) is None


@pytest.mark.parametrize(
    ("future_result", "expected_authored"),
    [
        ("executor.submit(verify_discount, 50)", False),
        ("assert executor.submit(verify_discount, 50).result(timeout=2) == 25", True),
        ("future = executor.submit(verify_discount, 50)\nfuture.result(timeout=2)", True),
        ("future = executor.submit(verify_discount, 50)\nfuture = None\nfuture.result(timeout=2)", False),
    ],
)
def test_thread_pool_submit_requires_observing_future_result(
    future_result: str, expected_authored: bool,
) -> None:
    body = "\n".join(f"        {line}" for line in future_result.splitlines())
    source = (
        "from concurrent.futures import ThreadPoolExecutor\n"
        "from pricing_example import apply_discount\n\n"
        "def verify_discount(price):\n"
        "    actual = apply_discount(price)\n"
        "    assert actual == price // 2\n"
        "    return actual\n\n"
        "def test_O1_discount():\n"
        "    with ThreadPoolExecutor(max_workers=1) as executor:\n"
        f"{body}\n"
    )

    assert (witness._parse_python_response(source) is not None) is expected_authored


def test_live_ledger_open_item_is_not_exempt_until_it_is_terminal_unmet() -> None:
    row = {"id": "O1", "clause": "1", "obligation": "Implement the behavior.", "check": "tests/test_api.py"}
    ledger = Ledger([row])
    state = {
        "spec_obligations": {"obligations": [_obligation()]},
        "blind_witnesses": {"O1": {"path": "tests/_witness/test_W_O1.py", "sha256": "a" * 64}},
        "obligation_ledger": ledger,
    }

    assert ledger.final_report()["UNMET"]
    assert witness.witness_gate(state, {}) == (False, ("O1",), "")
    state["obligation_ledger"] = ledger.to_state()
    assert witness.witness_gate(state, {}) == (False, ("O1",), "")


def test_closed_split_parent_is_exempt_from_its_red_witness() -> None:
    parent = {"id": "O1", "clause": "1", "obligation": "Implement the behavior.", "check": "tests/test_api.py"}
    ledger = Ledger([parent])
    split = ledger.apply({"op": "split", "id": "O1", "children": [
        {"obligation": "Implement the first child."},
        {"obligation": "Implement the second child."},
    ]})
    assert split["ok"], split
    children = tuple(str(item) for item in split["children"])
    for child in children:
        result = ledger.apply({"op": "discharge", "id": child, "test": f"test_{child}", "green": True})
        assert result["ok"], result
    assert ledger.closed("O1")

    digests = {"O1": "a" * 64, children[0]: "b" * 64, children[1]: "c" * 64}
    state = {
        "spec_obligations": {"obligations": [
            parent,
            *({"id": child, "clause": "1", "obligation": f"{child} behavior", "check": "test"}
              for child in children),
        ]},
        "blind_witnesses": {
            obligation_id: {
                "path": f"tests/_witness/test_W_{obligation_id}.py",
                "sha256": digest,
            }
            for obligation_id, digest in digests.items()
        },
        "obligation_ledger": ledger,
    }
    receipts = {
        f"tests/_witness/test_W_{obligation_id}.py": {
            "status": "failed" if obligation_id == "O1" else "passed",
            **({"passed": 1} if obligation_id != "O1" else {}),
            "sha256": digest,
        }
        for obligation_id, digest in digests.items()
    }

    assert witness.witness_gate(state, receipts) == (True, (), "")
    state["obligation_ledger"] = ledger.to_state()
    assert witness.witness_gate(state, receipts) == (True, (), "")
