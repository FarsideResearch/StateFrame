"""Pin the budget setting and verify its precedence and provider wire."""

from __future__ import annotations

import ast
import gzip
import io
import json
import os
import re
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from _stateframe_home import isolated_stateframe_home
from tools.pinned_tree import pinned_tree

from stateframe import profiles, runner
from stateframe.config import catalog
from stateframe.config.resolver import (
    REASONING_BUDGET_SETTINGS,
    ConfigError,
    resolve,
    resolve_for_run,
)

ROOT = Path(__file__).resolve().parents[2]
KEY = "reasoning_budget_tokens"
ENV = "REACT_REASONING_BUDGET_TOKENS"
FLAG = "--reasoning-budget-tokens"


def test_reasoning_budget_key_and_only_reader():
    entry = catalog.by_key()[KEY]
    assert (entry.env, entry.cli, entry.default, entry.section) == (ENV, FLAG, 4096, 1)
    budget_carriers = {env for env, _ in REASONING_BUDGET_SETTINGS.values()}
    for key, (env, default) in REASONING_BUDGET_SETTINGS.items():
        entry = catalog.by_key()[key]
        assert (entry.env, entry.cli, entry.default, entry.section) == (env, "--" + key.replace("_", "-"), default, 1)
    # Zero is part of these explicit no-thinking wire contracts.
    explicit_no_thinking = {
        "engine/kernel_launch_identity_cost.py",
        "engine/kernel_decision_api.py",
        "engine/kernel_system_one.py",
        "engine/sys1/prompt.py",
    }
    readers = set()
    violations = []
    source = ROOT / "src/stateframe"
    for path in sorted(source.rglob("*.py")):
        relative = path.relative_to(source).as_posix()
        tree = ast.parse(path.read_bytes(), filename=relative)
        carrier_names = {"REASONING_BUDGET_ENV"} | {
            name.asname for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
            for name in node.names if name.name == "REASONING_BUDGET_ENV" and name.asname
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value in budget_carriers:
                readers.add(relative)
            carrier = None
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
                if node.func.attr in {"get", "getenv", "setdefault", "pop"}:
                    carrier = node.args[0]
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
                carrier = node.slice
            if isinstance(carrier, (ast.Name, ast.Attribute)):
                name = carrier.id if isinstance(carrier, ast.Name) else carrier.attr
                if name in carrier_names and relative != "config/resolver.py":
                    readers.add(f"{relative}:{node.lineno}")
            pairs = []
            if isinstance(node, ast.Dict):
                pairs.extend(zip(node.keys, node.values))
            elif isinstance(node, ast.Call):
                pairs.extend((ast.Constant(item.arg), item.value) for item in node.keywords)
                if isinstance(node.func, ast.Attribute) and node.func.attr == "setdefault" and len(node.args) == 2:
                    pairs.append(tuple(node.args))
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                pairs.extend((target.slice, node.value) for target in targets
                             if isinstance(target, ast.Subscript))
                names = [target.id for target in targets if isinstance(target, ast.Name)]
                optional = isinstance(node.value, ast.Constant) and node.value.value is None
                if not optional and any(re.search(r"(?:think(?:ing)?|reasoning).*budget", name, re.IGNORECASE)
                                        and not name.endswith(("_KEY", "_ENV", "_FLAG")) for name in names):
                    pairs.append((ast.Constant(KEY), node.value))
            for key, value in pairs:
                if not ((isinstance(key, ast.Constant) and key.value == KEY)
                        or (isinstance(key, ast.Name) and key.id in {"REASONING_BUDGET_KEY", "BUDGET_KEY"})):
                    continue
                try:
                    literal = ast.literal_eval(value)
                except (TypeError, ValueError):
                    continue
                if relative == "config/resolver.py" and literal == 4096:
                    continue
                if relative in explicit_no_thinking and type(literal) is int and literal == 0:
                    continue
                violations.append(f"{relative}:{value.lineno}: {literal!r}")
    assert readers == {"config/resolver.py"}
    assert not violations, violations


def _profile(path: Path, *, tree: Path | None = None, **switches: str) -> Path:
    """Shipped profile plus overrides; ``tree`` reads a pinned tree's own shipped profile."""
    if tree is None:
        shipped = profiles.load(profiles.DEFAULT)
    else:
        source = tree / profiles.profile_path(profiles.DEFAULT).relative_to(ROOT)
        shipped = json.loads(source.read_text(encoding="utf-8"))["switches"]
    path.write_text(json.dumps({
        "schema": "stateframe-product-profile/1",
        "switches": {**shipped, **switches},
    }), encoding="utf-8")
    return path


@pytest.mark.parametrize(("layer", "source", "value"), [
    (0, "profile", 512), (1, "user", 1024), (2, "config", 1536),
    (3, "env", 2048), (4, "launcher", 2560), (5, "cli", 3072),
])
def test_reasoning_budget_precedence(tmp_path, layer, source, value):
    home = tmp_path / "home"
    user = home / ".config/stateframe/config.toml"
    user.parent.mkdir(parents=True)
    user.write_text("[model]\nreasoning_budget_tokens = 1024\n" if layer else "")
    user.chmod(0o600)
    override = None
    if layer >= 2:
        override = tmp_path / "override.toml"
        override.write_text("[model]\nreasoning_budget_tokens = 1536\n")
    profile = _profile(tmp_path / "profile.json", **{ENV: "512"})
    flags = {"--profile": str(profile), **({FLAG: 3072} if layer >= 5 else {})}
    ambient = {ENV: "2048"} if layer >= 3 else {}
    launcher = {ENV: "2560"} if layer >= 4 else {}
    result = resolve_for_run(flags, ambient, tmp_path, home, override,
                             library=False, extra_env=launcher)
    assert (result.sources[KEY], result.values[KEY]) == (source, value)
    record = runner._configuration_record(result)
    expected_losers = [
        {"source": name, "value": candidate} for name, candidate in (
            ("launcher", 2560), ("env", 2048), ("config", 1536),
            ("user", 1024), ("profile", 512),
        ) if candidate < value
    ]
    assert record["reasoning_budget"] == {"source": source, "value": value, "conflicts": expected_losers}


def test_reasoning_budget_project_restriction_and_invalid_sources(tmp_path):
    project_file = tmp_path / "stateframe.toml"
    project_file.write_text("[model]\nreasoning_budget_tokens = 1024\n")
    with pytest.raises(ConfigError, match="forbidden in project configuration"):
        resolve({FLAG: 512}, {}, tmp_path, tmp_path, None)
    project_file.unlink()
    with pytest.raises(ConfigError, match="must be -1 or a nonnegative integer"):
        resolve({FLAG: -2}, {}, tmp_path, tmp_path, None, library=True)


def test_reasoning_budget_startup_reports_launcher_and_shell_conflicts(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, "1024")
    options = runner.RunOptions(tmp_path, "check", None, reasoning_budget_tokens=256,
                                extra_env={ENV: "512"})
    budget = runner._run_reasoning_budgets(options, {ENV: "1024"})[KEY]
    notes = []
    runner._print_run_banner(options, notes.append)
    assert budget == {
        "source": "cli", "value": 256, "conflicts": [
            {"source": "launcher", "value": 512}, {"source": "env", "value": 1024},
            {"source": "profile", "value": 1024},
        ],
    }
    assert any(f"{KEY} from launcher (512) was not passed to the engine (using {KEY}=256 from cli)" in line
               for line in notes)
    assert any(f"{ENV} is set in your shell (1024) but not passed to the engine (using {KEY}=256 from cli)" in line
               for line in notes)


def test_equal_numeric_budgets_do_not_conflict():
    from stateframe.config.resolver import resolve_reasoning_budget

    record = resolve_reasoning_budget(1024, {ENV: "+1_024"}, {ENV: "01024"}, {ENV: "1024"})
    assert record == {"source": "cli", "value": 1024, "conflicts": []}


def _budget_request_role(body):
    tools = [tool["function"]["name"] for tool in body.get("tools", [])]
    if tools == ["spec_obligations_answer"]:
        return "spec"
    if tools == ["decide2_answer"]:
        return "witness"
    if "read" in tools:
        return "solver"
    if not tools:
        prompt = body["messages"][0]["content"]
        if "BIND_QUANTITY" in prompt and body.get("response_format") == {"type": "json_object"}:
            return "bind_quantity"
        if "For each numbered clause of the task, write the design" in prompt:
            return "design"
    raise AssertionError(f"Unexpected budget test request: {tools}")


def _serve_budget_script(script):
    from stateframe.scripted_endpoint import make_handler

    class Handler(make_handler(script)):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path.rstrip("/") == "/v1/chat/completions":
                decoded = gzip.decompress(raw) if self.headers.get("Content-Encoding") == "gzip" else raw
                body = json.loads(decoded)
                if not body.get("tools"):
                    with script.lock:
                        script.requests.append(body)
                        script.request_bytes.append(decoded)
                        request_number = len(script.requests)
                    role = _budget_request_role(body)
                    content = ('{"status":"UNKNOWN"}' if role == "bind_quantity"
                               else "Read the starter and preserve its API.")
                    self._send(200, {
                        "id": f"chatcmpl-side-{request_number}",
                        "object": "chat.completion",
                        "model": script.model,
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": content}}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 16, "total_tokens": 116},
                    })
                    return
            connection = self.rfile
            try:
                self.rfile = io.BytesIO(raw)
                super().do_POST()
            finally:
                self.rfile = connection

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _field_bytes(requests):
    """Compare field bytes, preserving the distinction between zero and omission."""
    fields = (re.search(rb'"reasoning_budget_tokens"\s*:\s*-?\d+', request) for request in requests)
    return [field.group() if field else None for field in fields]


@pytest.mark.host_sandbox
@pytest.mark.parametrize("configured", [
    "default", "solver", "design", "spec", "witness", "bind_quantity",
    "witness_before_green", "witness_after_green",
])
def test_scripted_budget_wire_matches_base_and_keeps_solver_setting_local(
        tmp_path, tmp_path_factory, monkeypatch, configured):
    import enginecheck
    from enginecheck import Scenario

    requests = []

    def serve(script):
        requests.append((script.requests, script.request_bytes))
        script.slots = [65_536]
        return _serve_budget_script(script)

    monkeypatch.setattr(enginecheck, "serve", serve)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "stateframe-home"))
    before_green = configured == "witness_before_green"
    after_green = configured == "witness_after_green"
    decoupled = before_green or after_green
    configured_role = "witness" if decoupled else configured
    budget_key = KEY if configured_role == "solver" else f"{configured_role}_reasoning_budget_tokens"
    switches = {"STATEFRAME_DESIGN_CALL": "on", "STATEFRAME_BIND_QUANTITY": "on"}
    if not decoupled:
        # The coupled rail still supports immediate witness authoring when forced on.
        switches["STATEFRAME_SPEC_OBLIGATIONS"] = "on"
    profile = _profile(tmp_path / "profile.json", **switches)
    requirements = ("Return retry delays as whole milliseconds (1000 milliseconds per second).", "Reject negative delays with ValueError.")
    public_tests = (
        "import pytest\nfrom retry import retry_delay\n\n"
        "def test_O1_delay():\n    assert retry_delay(1.5) == 1500\n\n"
        "def test_O2_negative():\n    with pytest.raises(ValueError):\n        retry_delay(-1)\n"
    )
    obligations = [{
        "id": f"O{number}", "clause": "intro", "obligation": requirement,
        "check": f"Run test_O{number} in tests/test_retry.py.", "files": ["retry.py"],
        "depends_on": [], "source": {"quote": requirement, "clause": "intro"},
    } for number, requirement in enumerate(requirements, 1)]
    starter = "def retry_delay(seconds):\n    return seconds\n"
    steps = [{"tool": "spec_obligations_answer", "arguments": {"obligations": obligations}}]
    if after_green:
        steps.append({"tool": "str_replace", "arguments": {
            "path": "retry.py", "old_str": starter.strip(),
            "new_str": "def retry_delay(seconds):\n    if seconds < 0:\n"
                       "        raise ValueError('negative delay')\n    return round(seconds * 1000)",
        }})
    if not before_green:
        steps.append({"tool": "decide2_answer", "arguments": {
            "source": public_tests.replace("1.5", "3.25").replace("1500", "3250").replace("-1", "-0.25"),
        }})
    steps.append({"tool": "read", "arguments": {"path": "retry.py"}})
    scenario = Scenario(
        files={
            "retry.py": starter.encode(),
            "tests/test_retry.py": public_tests.encode(),
        },
        task=" ".join(requirements),
        steps=steps,
        max_turns=2 if after_green else 1,
        cli_args=("--profile", str(profile), "--check", "tests/test_retry.py", "--no-run-environment", "--slot", "0"),
    )
    default_values = {"design": 4096, "spec": None, "witness": None, "solver": 4096, "bind_quantity": 1024}
    if configured != "default":
        config = home / ".config/stateframe/config.toml"
        config.parent.mkdir(parents=True)
        budget = 768
        config.write_text(f"[model]\n{budget_key} = {budget}\n")
        config.chmod(0o600)
    trace = enginecheck.run(scenario, tmp_path / "current")

    [(current_json, current_bytes)] = requests
    assert current_json == trace.request_json
    kinds = [_budget_request_role(body) for body in current_json]
    expected_values = default_values.copy()
    if before_green:
        # Extraction still sends on the shipped rail, but a red starter and a read cannot start authorship.
        del expected_values["witness"]
        assert not any(event["kind"] == "witness_authoring_started" for event in trace.events)
    elif configured != "default":
        expected_values[configured_role] = budget
    expected_roles = list(expected_values)
    if after_green:
        expected_roles.append("solver")
        assert kinds[-3:] == ["solver", "witness", "solver"]
        authoring_start, = (index for index, event in enumerate(trace.events)
                            if event["kind"] == "witness_authoring_started")
        assert any(event["kind"] == "test_subprocess_completed" and event["exit_code"] == 0
                   and event["selectors"] == ["tests/test_retry.py"]
                   for event in trace.events[:authoring_start])
    assert sorted(kinds) == sorted(expected_roles)
    assert any(event["kind"] == "design_call" and not event["cached"] for event in trace.events)
    actual_fields = _field_bytes(current_bytes)
    for role, body, field in zip(kinds, current_json, actual_fields, strict=True):
        expected = expected_values[role]
        if expected is None:
            assert KEY not in body and field is None
        else:
            assert body[KEY] == expected
            assert field is not None and json.loads(b"{" + field + b"}") == {KEY: expected}

    if configured == "default":
        from dataclasses import replace

        baseline_root = pinned_tree("c1a2161d", tmp_path_factory)
        # The historical engine only accepts switches present in its own profile.
        base_profile = _profile(tmp_path / "base.json", tree=baseline_root, **switches)
        base_args = tuple(str(base_profile) if arg == str(profile) else arg for arg in scenario.cli_args)
        # Isolate the historical arm from the current arm's populated design cache.
        monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "baseline-stateframe-home"))
        baseline = enginecheck.run(replace(scenario, cli_args=base_args), tmp_path / "baseline",
                                   source_root=baseline_root)
        base_json, base_bytes = requests[1]
        assert base_json == baseline.request_json
        assert kinds == [_budget_request_role(body) for body in base_json]
        assert actual_fields == _field_bytes(base_bytes)

    spec = json.loads((trace.run_dir / "spec.json").read_text())
    if decoupled:
        assert spec["environment"]["STATEFRAME_SPEC_OBLIGATIONS"] == "off"
        assert spec["environment"]["STATEFRAME_WITNESS_DECOUPLED"] == "on"
    records = spec["reasoning_budgets"]
    assert set(records) == REASONING_BUDGET_SETTINGS.keys()
    assert spec["reasoning_budget"] == records[KEY]
    for key, (env, default) in REASONING_BUDGET_SETTINGS.items():
        source = "profile" if key == KEY else "default"
        expected = {"source": source, "value": default, "conflicts": []}
        if configured != "default" and key == budget_key:
            conflicts = [{"source": "profile", "value": default}] if key == KEY else []
            expected = {"source": "user", "value": budget, "conflicts": conflicts}
        assert records[key] == expected
        if expected["value"] is None:
            assert env not in spec["environment"]
        else:
            assert spec["environment"][env] == str(expected["value"])



@pytest.mark.parametrize("side", [key for key in REASONING_BUDGET_SETTINGS if key != KEY])
def test_side_budget_precedence_and_conflict_receipts(tmp_path, side):
    env, _ = REASONING_BUDGET_SETTINGS[side]
    flag = "--" + side.replace("_", "-")
    home = tmp_path / "home"
    user = home / ".config/stateframe/config.toml"
    user.parent.mkdir(parents=True)
    user.write_text(f"[model]\n{side} = 128\n")
    user.chmod(0o600)
    override = tmp_path / "override.toml"
    override.write_text(f"[model]\n{side} = 256\n")
    profile = _profile(tmp_path / "profile.json", **{env: "64"})
    flags = {"--profile": str(profile), flag: 2048}
    resolved = resolve_for_run(flags, {env: "512"}, tmp_path, home, override,
                               library=False, extra_env={env: "1024"})
    record = runner._configuration_record(resolved)
    assert record["reasoning_budgets"][side] == {"source": "cli", "value": 2048, "conflicts": [
        {"source": source, "value": value} for source, value in
        [("launcher", 1024), ("env", 512), ("config", 256), ("user", 128), ("profile", 64)]
    ]}
    assert record["environment"][env] == "2048"
    assert record["reasoning_budget"] == {"source": "profile", "value": 4096, "conflicts": []}


def test_file_free_chat_task_keeps_explicit_side_flag(tmp_path, monkeypatch):
    from dataclasses import replace

    from stateframe import cli

    monkeypatch.delenv(ENV, raising=False)
    parser = cli.build_parser(config_aliases=False, defer_run_model=True)
    args = parser.parse_args(["chat", "--repo", str(tmp_path), "--design-reasoning-budget-tokens", "512"])
    base = cli._run_options(args, None)
    options = replace(base, task="Read the source.")
    budgets = runner._run_reasoning_budgets(options, profiles.load(profiles.DEFAULT))
    assert budgets["design_reasoning_budget_tokens"]["source"] == "cli"
    assert budgets["design_reasoning_budget_tokens"]["value"] == 512
    assert budgets[KEY]["value"] == 4096


def test_plain_budget_legacy_environment_conflict(tmp_path):
    key = "plain_reasoning_budget_tokens"
    env, _ = REASONING_BUDGET_SETTINGS[key]
    old = "STATEFRAME_PLAIN_REASONING_BUDGET"
    result = resolve({}, {old: "512", env: "768"}, tmp_path, tmp_path, None)
    assert runner._configuration_record(result)["reasoning_budgets"][key] == {
        "source": "env", "value": 768, "conflicts": [{"source": f"env:{old}", "value": 512}],
    }


def _budget_wire_cases():
    """Exercise the request builders and llama.cpp budget finalization in one engine tree."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import kernel_bind_quantity
    import kernel_decide2
    import kernel_design_call
    import kernel_measurement
    import kernel_plain_host
    import kernel_plain_loop
    import kernel_public_review
    import kernel_stateframe_runtime
    import long_horizon_protocol
    from kernel_decide2_ladder import AdaptiveForceLadder
    from kernel_final_wire_allocation import _finalize_provider_request_body
    from kernel_step_contract import configure_reasoning_budget
    from probes import react_repair

    wire = {}
    capabilities = SimpleNamespace(dialect="llama.cpp")

    def save_case(kind, body, capture=None):
        capture = capture or SimpleNamespace(request_kind=kind)
        selected = _finalize_provider_request_body(capture, body, capabilities)
        wire[kind] = selected
        return {"message": {"content": "{}"}, "finish_reason": "stop"}

    solver = {"max_tokens": 20_000}
    configure_reasoning_budget(solver)
    save_case("solver", solver)
    save_case("design", kernel_design_call.build_body("design", 16_000))
    save_case("bind_quantity", kernel_bind_quantity.build_request_body({}, model="scripted"))

    request = kernel_decide2.DecisionRequest(
        decision_id="budget", question_kind="relevance", question="Which route?",
        options=("read", "ABSTAIN"), trigger_reason="budget wire capture",
    )
    frame = kernel_decide2.build_frame(request)

    def decide(body):
        kind = "decide2_micro" if body["reasoning_mode"] == "off" else "decide2_work"
        save_case(kind, body)
        return {"answer": "read", "confidence": 0.99, "evidence_ids": []}

    ladder = AdaptiveForceLadder(request, decide, seed=1, max_calls=2, max_tokens=3500)
    ladder._call_one("L1", "base", frame, extra="")
    ladder._bounded_reasoning(frame, "review the evidence")
    save_case("work_64", kernel_decide2.build_work_request(request, reason="review", max_tokens=64))
    react_repair._spec_side_call(
        lambda body, **_: save_case("spec", body), "spec", 24_000, decision_id="spec")
    react_repair._blind_witness_author_side_call(
        lambda body, **_: save_case("witness", body), "witness", 16_000, journal=None)

    limits = kernel_plain_host.limits_from_env({**os.environ, "DS_MODEL": "scripted"})
    # Plain HTTP sends its builder's budget as-is to llama.cpp.
    wire["plain"] = kernel_plain_loop.build_body([], limits)

    journal = SimpleNamespace(manifest={"model": "scripted", "temperature": 0}, emit=lambda *a, **k: None)
    runtime = SimpleNamespace(journal=journal, snapshot_id="snapshot", owner=SimpleNamespace(current_step=1))
    review = object.__new__(kernel_public_review.PublicReview)
    review.runtime, review.contract, review.max_tokens, review.deadline_policy = runtime, None, 24_000, None
    review._charge = lambda _: None

    class ReviewCapture(SimpleNamespace):
        def __init__(self, journal, step, snapshot, *, call_purpose):
            super().__init__(journal=journal, step=step, request_id="review", call_purpose=call_purpose)

        def send(self, body, endpoint, key):
            return save_case("public_review", body, self)

    with patch.object(kernel_public_review, "RequestCapture", ReviewCapture):
        review._model([], "public_review", "", "")

    for name in ("summary", "turtle", "public_identifier_slot"):
        save_case(name, {"max_tokens": 1024})

    class SelfPlanCaptured(RuntimeError):
        pass

    class SelfPlanCapture(SimpleNamespace):
        def __init__(self, journal, step, snapshot, **kwargs):
            super().__init__(journal=journal, step=step, request_id="self-plan")

        def send(self, body, endpoint, key, **kwargs):
            save_case("self_plan", body, self)
            raise SelfPlanCaptured

    prefill = SimpleNamespace(journal=journal, step=1, snapshot_id="snapshot",
                              self_plan_wants_plan=True, stateframe_think_prefill_mode="self_plan",
                              self_plan_frame={})
    token = kernel_measurement.ACTIVE_REQUEST.set(prefill)
    try:
        with (patch.object(kernel_measurement, "RequestCapture", SelfPlanCapture),
              patch("kernel_self_plan_prefill.self_plan_id_slot", return_value=-1)):
            try:
                react_repair.ask_tools([], tools=[])
            except SelfPlanCaptured:
                pass
    finally:
        kernel_measurement.ACTIVE_REQUEST.reset(token)
    assert "self_plan" in wire

    class AdviserCapture(ReviewCapture):
        def send(self, body, endpoint, key, **kwargs):
            return save_case("plan_observation", body, self)

    journal.task_id = "advisory"
    actor = SimpleNamespace(journal=journal, step=1, snapshot_id="snapshot", endpoint_profile=None)
    opportunity = kernel_stateframe_runtime._PlanObservation("Which path?", ("module.py",))
    tools = [{"function": {"name": "read"}}]
    with (patch.object(kernel_stateframe_runtime, "RequestCapture") as new_capture,
          patch.object(kernel_stateframe_runtime, "_private_host_authorship"),
          patch.object(kernel_stateframe_runtime._PlanObservation, "_source", return_value=("revision", "one line")),
          patch("kernel_provider_dialect.capabilities_for", return_value=capabilities)):
        adviser = AdviserCapture(journal, 1, "snapshot", call_purpose="plan_observation")
        new_capture.return_value = adviser
        kernel_stateframe_runtime._private_host_authorship.return_value = adviser
        opportunity.propose(runtime, actor, {"model": "scripted", "tools": tools},
                            "http://127.0.0.1:8080/v1", "", deadline=None)
    assert "plan_observation" in wire

    with patch.object(long_horizon_protocol, "load_validated_tasks", return_value=[]):
        protocol = long_horizon_protocol.build_protocol(
            task_root=".", release="1" * 64, usable_input_tokens=32_768,
            output_reserve_tokens=4096, capacity_source="test fixture")
    wire["long_horizon"] = protocol["budgets"]
    return wire


def _probe_wire(root, **settings):
    import inspect

    env = {name: value for name, value in os.environ.items()
           if not name.startswith(("REACT_", "STATEFRAME_"))}
    source = root / "src"
    env.update(PYTHONPATH=os.pathsep.join(map(str, (source, source / "stateframe/engine"))),
               PYTHONDONTWRITEBYTECODE="1", REACT_REASONING_BUDGET_TOKENS="4096",
               STATEFRAME_ANSWER_RESERVE="on", STATEFRAME_HOME=isolated_stateframe_home())
    env.update(settings)
    code = "import os, json\n" + inspect.getsource(_budget_wire_cases) + "\nprint(json.dumps(_budget_wire_cases()))"
    proc = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, check=True, timeout=60)
    return json.loads(proc.stdout.splitlines()[-1])


@pytest.fixture(scope="module")
def baseline_budget_wire(tmp_path_factory):
    return _probe_wire(pinned_tree("c1a2161d", tmp_path_factory))


def test_budget_wire_defaults_and_solver_override(baseline_budget_wire):
    def fields(wire):
        return {name: _field_bytes([json.dumps(body).encode()])[0] for name, body in wire.items()}

    assert fields(_probe_wire(ROOT)) == fields(baseline_budget_wire)
    configured = _probe_wire(ROOT, **{ENV: "1024"})
    assert fields(configured) == {**fields(baseline_budget_wire), "solver": b'"reasoning_budget_tokens": 1024'}
    assert configured["design"][KEY] == 4096
    assert configured["bind_quantity"][KEY] == 1024
    assert configured["decide2_micro"][KEY] == 0
    assert configured["decide2_micro"]["chat_template_kwargs"]["enable_thinking"] is False
    # L5 keeps a 512-token think budget and reserves answer room past it (cap 768).
    assert configured["decide2_work"][KEY] == 512
    assert configured["decide2_work"]["max_tokens"] == 768
    assert configured["work_64"][KEY] == configured["work_64"]["max_tokens"] == 64
    assert KEY not in configured["plain"]


@pytest.mark.parametrize("call", [
    "design", "decide2_micro", "decide2_work", "bind_quantity", "spec", "witness",
    "public_review", "plain", "summary", "turtle", "public_identifier_slot",
    "self_plan", "plan_observation",
    "long_horizon",
])
def test_side_overrides_only_its_wire_call(baseline_budget_wire, call):
    setting = {"decide2_micro": "decision_micro", "decide2_work": "decision_work"}.get(call, call)
    env, _ = REASONING_BUDGET_SETTINGS[f"{setting}_reasoning_budget_tokens"]
    actual = _probe_wire(ROOT, **{env: "768"})
    expected = {name: body.get(KEY) for name, body in baseline_budget_wire.items()}
    expected[call] = 768
    if call == "decide2_work":
        expected["work_64"] = 768
    assert {name: body.get(KEY) for name, body in actual.items()} == expected


def test_design_cache_partitions_only_on_its_budget(monkeypatch):
    import kernel_design_call

    default = kernel_design_call.cache_key("issue", "tests", "model")
    monkeypatch.setenv(ENV, "1024")
    assert kernel_design_call.cache_key("issue", "tests", "model") == default
    design_env, _ = REASONING_BUDGET_SETTINGS["design_reasoning_budget_tokens"]
    monkeypatch.setenv(design_env, "2048")
    assert kernel_design_call.cache_key("issue", "tests", "model") != default
    assert kernel_design_call.build_body("prompt", 16_000)[KEY] == 2048
