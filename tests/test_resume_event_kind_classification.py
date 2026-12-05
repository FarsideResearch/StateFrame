"""Keep StateFrame journal writers and continuation-resume policy in sync."""

from __future__ import annotations

import ast
import importlib.util
import re
from collections.abc import Iterable
from functools import lru_cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import kernel_continuation_restart as restart
import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "src" / "stateframe"


def _static_strings(node: ast.AST, symbols: dict[str, set[str]]) -> set[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.Name):
        return set(symbols.get(node.id, ()))
    if isinstance(node, ast.IfExp):
        return _static_strings(node.body, symbols) | _static_strings(node.orelse, symbols)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _static_strings(node.left, symbols)
        right = _static_strings(node.right, symbols)
        if len(left) * len(right) > 256:
            return set()
        return {first + second for first, second in product(left, right)}
    if isinstance(node, ast.JoinedStr):
        variants = [""]
        for part in node.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                values = {part.value}
            elif isinstance(part, ast.FormattedValue):
                values = _static_strings(part.value, symbols)
            else:
                return set()
            if not values:
                return set()
            if len(variants) * len(values) > 256:
                return set()
            variants = [prefix + value for prefix, value in product(variants, values)]
        return set(variants)
    return set()


def _unclassified(
    event_kinds: Iterable[str], safe_tail: Iterable[str], documented_reject: Iterable[str],
) -> set[str]:
    return set(event_kinds) - set(safe_tail) - set(documented_reject)


def _assert_classified(
    event_kinds: Iterable[str], safe_tail: Iterable[str], documented_reject: dict[str, str],
) -> None:
    safe_kinds = set(safe_tail)
    reject_kinds = set(documented_reject)
    missing = sorted(_unclassified(event_kinds, safe_kinds, reject_kinds))

    assert not missing, (
        "StateFrame journal event kinds must be in SAFE_TAIL or DOCUMENTED_REJECT; "
        f"unclassified ({len(missing)}): {', '.join(missing)}"
    )
    assert not (safe_kinds & reject_kinds), "resume kinds cannot be both safe and rejected"
    assert all(isinstance(reason, str) and reason.strip()
               for reason in documented_reject.values())


@lru_cache(maxsize=2)
def _journal_event_kinds(source_root: Path = SOURCE_ROOT) -> frozenset[str]:
    """Read emitted literal kinds and named event constants from engine source."""
    source_files = sorted(source_root.rglob("*.py"))
    source_text = {path: path.read_text(encoding="utf-8") for path in source_files}
    constants_by_file: dict[Path, dict[str, set[str]]] = {}
    assignment = re.compile(
        r"^\s*([A-Za-z_]\w*(?:_EVENT(?:_KIND)?|EVENT|EVENT_KIND))"
        r"\s*=\s*(['\"])([^'\"]+)\2",
        re.MULTILINE,
    )
    for path, text in source_text.items():
        constants: dict[str, set[str]] = {}
        for match in assignment.finditer(text):
            constants.setdefault(match.group(1), set()).add(match.group(3))
        constants_by_file[path] = constants

    module_files = {path.stem: path for path in source_files}

    def journal_receiver(node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id in {"journal", "_journal"}
        if isinstance(node, ast.Attribute):
            return node.attr in {"journal", "_journal"} or journal_receiver(node.value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return node.func.id == "getattr" and any(
                isinstance(arg, ast.Constant) and arg.value == "journal" for arg in node.args
            )
        return False

    event_kinds: set[str] = set()
    for path, text in source_text.items():
        if "emit" not in text:
            continue
        tree = ast.parse(text, filename=str(path))
        local_symbols = {name: set(values) for name, values in constants_by_file[path].items()}
        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent

        def ancestors(node: ast.AST) -> Iterable[ast.AST]:
            while node in parents:
                node = parents[node]
                yield node

        function_types = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)

        def scope(node: ast.AST) -> ast.AST:
            return next((parent for parent in ancestors(node)
                         if isinstance(parent, function_types)), tree)

        def owner_class(node: ast.AST) -> ast.ClassDef | None:
            return next((parent for parent in ancestors(node)
                         if isinstance(parent, ast.ClassDef)), None)

        classes = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}

        def inherits_writer(derived: ast.ClassDef | None, base: ast.ClassDef, name: str) -> bool:
            pending = [derived] if derived is not None else []
            visited: set[ast.ClassDef] = set()
            while pending:
                current = pending.pop()
                if current is base:
                    return True
                if current not in visited:
                    visited.add(current)
                    if any(isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                           and member.name == name for member in current.body):
                        continue
                    pending.extend(classes[ancestor.id] for ancestor in current.bases
                                   if isinstance(ancestor, ast.Name) and ancestor.id in classes)
            return False

        def receiver_binding(node: ast.AST, use: ast.AST) -> tuple[ast.AST, str] | None:
            if isinstance(node, ast.Name):
                return scope(use), node.id
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id in {"self", "cls"}):
                owner = owner_class(use)
                if owner is not None:
                    return owner, node.attr
            return None

        def journal_callback(value: ast.AST) -> bool:
            if isinstance(value, ast.Attribute):
                return value.attr == "emit" and journal_receiver(value.value)
            if (not isinstance(value, ast.Call) or not isinstance(value.func, ast.Name)
                    or value.func.id != "getattr" or len(value.args) < 2
                    or not journal_receiver(value.args[0])):
                return False
            name = value.args[1]
            if isinstance(name, ast.Constant):
                return name.value == "emit"
            return isinstance(name, ast.Name) and any(
                isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)
                and loop.target.id == name.id and isinstance(loop.iter, (ast.Tuple, ast.List))
                and any(isinstance(method, ast.Constant) and method.value == "emit"
                        for method in loop.iter.elts)
                for loop in ancestors(value)
            )

        journal_emit_aliases: set[tuple[ast.AST, str]] = set()
        constructors: dict[tuple[ast.AST, str], set[str | None]] = {}
        module_name = ".".join(path.relative_to(source_root.parent).with_suffix("").parts)
        if module_name.endswith(".__init__"):
            module_name = module_name[:-9]
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported_module = node.module
                if node.level:
                    package = module_name if path.name == "__init__.py" else module_name.rpartition(".")[0]
                    relative = "." * node.level + (imported_module or "")
                    try:
                        imported_module = importlib.util.resolve_name(relative, package)
                    except ImportError:
                        imported_module = None
                imported_file = None
                if imported_module:
                    imported_file = module_files.get(imported_module.rsplit(".", 1)[-1])
                if imported_file is not None:
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        imported_values = constants_by_file[imported_file].get(alias.name, set())
                        if imported_values:
                            local_symbols.setdefault(alias.asname or alias.name, set()).update(imported_values)
                continue
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                value = node.value
                for target in targets:
                    binding = receiver_binding(target, node)
                    if isinstance(target, ast.Name):
                        if value is not None and journal_callback(value):
                            journal_emit_aliases.add((scope(node), target.id))
                    if binding is not None and value is not None:
                        constructor = (value.func.id if isinstance(value, ast.Call)
                                       and isinstance(value.func, ast.Name) else None)
                        constructors.setdefault(binding, set()).add(constructor)
                if value is None:
                    continue
                event_targets = [
                    target for target in targets
                    if isinstance(target, ast.Name)
                    and (target.id.upper().endswith("_EVENT")
                         or target.id.upper().endswith("_EVENT_KIND")
                         or target.id.upper() in {"EVENT", "EVENT_KIND"})
                ]
                for target in event_targets:
                    local_symbols.setdefault(target.id, set()).update(
                        _static_strings(value, local_symbols)
                    )
                continue

        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        writer_kind_parameters: set[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str, int]] = set()
        for node in calls:
            if not isinstance(node, ast.Call) or not node.args:
                continue
            function = node.func
            is_journal_method = (
                isinstance(function, ast.Attribute) and function.attr == "emit"
                and journal_receiver(function.value)
            )
            is_journal_alias = (
                isinstance(function, ast.Name)
                and (scope(node), function.id) in journal_emit_aliases
            )
            # Engine journal adapters also expose the writer as a callback or
            # through an object whose local name is not ``journal`` (for
            # example ``emit(...)``, ``self.emit(...)``, and ``target.emit(...)``).
            # Keep the broader rule scoped to engine modules so the CLI's
            # separate run-event stream is not mistaken for continuation journal.
            is_engine_emit_site = (
                path.is_relative_to(source_root / "engine")
                and (
                    isinstance(function, ast.Name) and function.id == "emit"
                    or isinstance(function, ast.Attribute) and function.attr == "emit"
                )
            )
            if not (is_journal_method or is_journal_alias or is_engine_emit_site):
                continue
            first_arg = node.args[0]
            event_kinds.update(_static_strings(first_arg, local_symbols))
            function_scope = scope(node)
            if (isinstance(first_arg, ast.Name)
                    and isinstance(function_scope, (ast.FunctionDef, ast.AsyncFunctionDef))):
                parameters = [*function_scope.args.posonlyargs, *function_scope.args.args]
                parameter_names = [parameter.arg for parameter in parameters]
                if first_arg.id in parameter_names:
                    parameter_index = parameter_names.index(first_arg.id)
                    writer_kind_parameters.add((function_scope, first_arg.id, parameter_index))

        # Resolve common journal adapters such as ``_emit(kind)`` by following
        # their statically visible call sites in the same module.
        for writer, parameter_name, parameter_index in writer_kind_parameters:
            owner = parents[writer] if isinstance(parents[writer], ast.ClassDef) else None
            is_method = owner is not None
            call_index = parameter_index - int(is_method)
            if call_index < 0:
                continue
            for node in calls:
                function = node.func
                if owner is None:
                    if (not isinstance(function, ast.Name) or function.id != writer.name
                            or (scope(writer) is not tree and scope(writer) not in ancestors(node))):
                        continue
                else:
                    if not isinstance(function, ast.Attribute) or function.attr != writer.name:
                        continue
                    receiver = function.value
                    if isinstance(receiver, ast.Name) and receiver.id in {"self", "cls"}:
                        receiver_class = owner_class(node)
                    elif isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Name):
                        receiver_class = classes.get(receiver.func.id)
                    else:
                        binding = receiver_binding(receiver, node)
                        assigned = constructors.get(binding, set()) if binding is not None else set()
                        constructor, = assigned if len(assigned) == 1 else (None,)
                        receiver_class = classes.get(constructor) if constructor is not None else None
                    if not inherits_writer(receiver_class, owner, writer.name):
                        continue
                if call_index < len(node.args):
                    event_kinds.update(_static_strings(node.args[call_index], local_symbols))
                else:
                    for keyword in node.keywords:
                        if keyword.arg == parameter_name:
                            event_kinds.update(_static_strings(keyword.value, local_symbols))
                            break

    return frozenset(kind for kind in event_kinds if kind and kind.strip() == kind)


def test_every_static_engine_journal_kind_has_a_resume_classification() -> None:
    safe_tail = getattr(restart, "SAFE_TAIL", frozenset())
    documented_reject = getattr(restart, "DOCUMENTED_REJECT", {})
    assert isinstance(documented_reject, dict)
    _assert_classified(_journal_event_kinds(), safe_tail, documented_reject)


def test_static_census_distinguishes_bound_journal_adapters_from_name_collisions(tmp_path) -> None:
    source_root = tmp_path / "stateframe"
    engine = source_root / "engine"
    engine.mkdir(parents=True)
    (engine / "appenders.py").write_text(
        """
class Writer:
    def append(self, kind):
        self.journal.emit(kind)

    def write(self):
        self.append(kind="planted_self_writer")

class Other:
    def append(self, value):
        return value

    def write(self):
        self.append("ordinary_value_from_another_class")

class Derived(Writer):
    def write(self):
        self.append("planted_inherited_writer")

class Overridden(Writer):
    def append(self, value):
        return value

    def write(self):
        self.append("ordinary_value_from_an_override")

class Host:
    def __init__(self):
        self.writer = Writer()

    def write(self):
        self.writer.append("planted_writer_field")

def use_writer():
    writer = Writer()
    writer.append("planted_bound_writer")
    values = []
    values.append("ordinary_value_from_a_list")
    Other().append("ordinary_value_from_a_constructor")
""",
        encoding="utf-8",
    )
    (engine / "callbacks.py").write_text(
        """
def use_callback(journal):
    record = journal.emit
    record("planted_journal_callback")

def forward(journal, kind):
    for method in ("emit", "append"):
        callback = getattr(journal, method)
        if callable(callback):
            callback(kind)
            return

def call_forward(journal):
    forward(journal, kind="planted_dynamic_callback")
""",
        encoding="utf-8",
    )

    found = _journal_event_kinds(source_root)
    assert found == {
        "planted_self_writer", "planted_bound_writer", "planted_inherited_writer", "planted_writer_field",
        "planted_journal_callback", "planted_dynamic_callback",
    }
    for kind in found:
        with pytest.raises(AssertionError, match=kind):
            _assert_classified({kind}, restart.SAFE_TAIL, restart.DOCUMENTED_REJECT)


def test_submission_reopened_event_has_a_resume_classification() -> None:
    _assert_classified(
        {"completion_owner_submission_reopened"},
        restart.SAFE_TAIL,
        restart.DOCUMENTED_REJECT,
    )


def test_generated_clause_release_requires_reconciliation_but_atom_audits_are_safe() -> None:
    for kind in ("testmaker_clause_released", "testmaker_clause_deferred", "testmaker_clause_readmitted",
                 "testmaker_clause_retired", "witness_red_reshown"):
        assert restart.resume_event_rejection_reason(kind)
    assert restart.resume_event_rejection_reason("witness_red_reshow_shed") is None
    assert restart.resume_event_rejection_reason("tool_dispatch_contract_mismatch")
    assert restart.resume_event_rejection_reason("decomp_atom_routed") is None
    assert restart.resume_event_rejection_reason("decomp_atom_refused") is None


def test_working_set_preparation_audits_allow_checkpoint_resume() -> None:
    audit_kinds = {"working_set_prepared", "working_set_degrade_receipt",
                   "working_set_optional_evidence_dropped"} & _journal_event_kinds()
    assert "working_set_prepared" in audit_kinds
    tail = [{"kind": kind} for kind in sorted(audit_kinds)]
    assert restart.resume_tail_rejection_reason(tail) is None


def test_unclassified_control_is_detected() -> None:
    planted = "planted_unclassified_resume_event"
    planted_inventory = _journal_event_kinds() | {planted}
    with pytest.raises(AssertionError, match=planted):
        _assert_classified(planted_inventory, restart.SAFE_TAIL, restart.DOCUMENTED_REJECT)
    reason = restart.resume_event_rejection_reason(planted)
    assert isinstance(reason, str) and "unclassified" in reason


def test_callsite_census_tail_events_are_safe() -> None:
    census_kinds = {"callsite_census_outcome", "callsite_census_prepared"}
    assert census_kinds <= restart.SAFE_TAIL
    reject_reason = getattr(restart, "resume_event_rejection_reason", None)
    assert callable(reject_reason)
    assert all(reject_reason(kind) is None for kind in census_kinds)


def test_requested_evidence_probe_events_are_safe_resume_tail() -> None:
    probe_kinds = {
        "requested_evidence_probe_trigger",
        "requested_evidence_probe_response",
        "requested_evidence_probe_read",
        "requested_evidence_probe_used",
    }
    assert probe_kinds <= restart.SAFE_TAIL
    assert all(
        restart.resume_tail_rejection_reason([{"kind": kind}], allowed_tail=restart.SAFE_TAIL) is None
        for kind in probe_kinds
    )


def test_every_capacity_journal_kind_has_an_explicit_resume_policy() -> None:
    observed = {kind for kind in _journal_event_kinds() if kind.startswith("capacity_")}
    policies = restart.CAPACITY_EVENT_CLASSIFICATION
    assert observed == set(policies), (
        f"capacity event classification mismatch: missing={sorted(observed - set(policies))}, "
        f"stale={sorted(set(policies) - observed)}"
    )

    for kind, (classification, reason) in policies.items():
        assert classification in {"SAFE_TAIL", "REJECT"}, kind
        assert isinstance(reason, str) and reason.strip() and "\n" not in reason, kind
        assert (kind in restart.SAFE_TAIL) is (classification == "SAFE_TAIL"), kind
        if classification == "REJECT":
            assert kind in restart.DOCUMENTED_REJECT, kind
            assert reason in restart.DOCUMENTED_REJECT[kind], kind
        else:
            assert kind not in restart.DOCUMENTED_REJECT, kind


def _checkpoint_worker(journal, root, snapshot_id):
    from kernel_step_ledger import StepLedger

    binding = {
        "product_revision": "product", "test_harness_revision": "tests",
        "environment_revision": "environment", "harness_files": {},
    }
    runtime = SimpleNamespace(
        journal=journal, snapshot_id=snapshot_id, binding=lambda: binding,
        owner=SimpleNamespace(root=root, task_id=journal.task_id, current_step=1,
                              fn="inspect", f2p_ids=()),
        step_limit=10, step_ledger=StepLedger(directory=journal.path.parent),
        live_projection=None, frame_series=None, decision_state=None,
        generated=None, retained=None, latest_exchange_mode="off",
        actions=SimpleNamespace(actions=[]), _trimmed=set(),
        continuation=SimpleNamespace(engine=SimpleNamespace(state=SimpleNamespace(intentions={}))),
        workspace=SimpleNamespace(read=lambda _: {"binding": binding, "protected_tests": {}}),
        target=root / "app.py", information=SimpleNamespace(ordinary_brief="Inspect app.py."),
        parent=SimpleNamespace(snapshot=dict),
        stateframe_completion_owner_mode="off",
    )
    for field in restart.RUNTIME_FIELDS:
        if field != "snapshot_id":
            setattr(runtime, field, None)
    return runtime


@pytest.mark.parametrize("kind, reason", [
    ("provider_context_limit", None),
    ("token_calibration_updated", "scoped sample window"),
])
@pytest.mark.parametrize("after_checkpoint", [False, True], ids=["committed-prefix", "interrupted-tail"])
def test_provider_sizing_events_at_worker_checkpoint(tmp_path, monkeypatch, kind, reason, after_checkpoint):
    import kernel_context_capacity as capacity
    import kernel_reason_log as reasons
    from kernel_continuation_journal import ContinuationJournal
    from kernel_measurement import digest
    from kernel_prompt_accounting import normalize_provider_usage
    from kernel_request_diet import RequestTokenMeter, plain_wire

    from stateframe import runner

    monkeypatch.setenv("STATEFRAME_TRUE_RESUME", "on")
    monkeypatch.setenv("KERNEL_CONTINUATION_RESTART", "1")
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "off")
    monkeypatch.setenv("STATEFRAME_STABLE_WIRE", "off")
    monkeypatch.setenv("STATEFRAME_CANDIDATE_RESTART_RECONCILE", "off")
    monkeypatch.setattr(reasons, "_STATE", reasons._fresh())
    monkeypatch.setattr(capacity, "_model_context", None)

    manifest = {"native_tool_batches": False}
    messages = [{"role": "user", "content": "Inspect app.py."}]
    frame = {"step": 1}
    snapshot_id = digest(frame)
    endpoint = "http://127.0.0.1:1/v1/chat/completions"
    model = "selected"
    context = {"source": "models", "status": "reported", "value": 262_144,
               "effective": 65_536, "operator_sizing": {runner.CONTEXT_TOKENS_ENV: "65536"}}
    body = {"model": model, "messages": messages}
    wire = plain_wire(body)
    response = {
        "choices": [{"message": {"role": "assistant", "content": "I inspected app.py."}}],
        "usage": {"prompt_tokens": len(wire) // 5},
    }
    meter = RequestTokenMeter(disabled=True, generation_endpoint=endpoint)
    worker_state = dict.fromkeys(restart.WORKER_FIELDS)

    with ContinuationJournal(tmp_path, "provider-sizing", manifest) as journal:
        journal.emit("snapshot_committed", snapshot_id=snapshot_id, frame=frame)
        runtime = _checkpoint_worker(journal, tmp_path, snapshot_id)
        runtime._request_token_meter = meter
        if after_checkpoint:
            restart.checkpoint(runtime, messages, worker_state)
        journal.emit("request_prepared", request_id="req-1", step=1)
        if kind == "provider_context_limit":
            capacity.install_model_context(endpoint, model, context)
            # The RequestCapture journal producer projects the installed, route-bound record.
            installed = capacity.provider_model_context(endpoint, model)
            assert installed is not None
            journal.emit(kind, **installed)
        if kind == "token_calibration_updated" or not after_checkpoint:
            sent = journal.emit("request_submitted", request_id="req-1", step=1,
                                payload_utf8=wire.decode("utf-8"))
        if kind == "token_calibration_updated":
            # A strict provider response updates the meter before response_received is durable.
            meter.observe_provider_usage(len(wire), normalize_provider_usage(response),
                                         body=body, journal=journal)
        if not after_checkpoint:
            journal.emit("response_received", request_id="req-1", step=1,
                         transport_attempt_id=sent["event_id"], response=response)
            restart.checkpoint(runtime, messages, worker_state)

    if reason is None:
        assert kind in restart.SAFE_TAIL
        assert kind not in restart.DOCUMENTED_REJECT
    else:
        assert kind not in restart.SAFE_TAIL
        assert reason in restart.DOCUMENTED_REJECT[kind]
    if kind == "provider_context_limit":
        # Product resume can accept fresh evidence from a verified endpoint while
        # keeping the original sizing. The old journal row has no such authority.
        new_endpoint = "http://127.0.0.1:2/v1/chat/completions"
        refreshed = runner._resume_model_context(
            context, {"provider_context": {"value": 98_304}}, changed=True,
        )
        assert refreshed is not None
        with pytest.raises(runner.RunError, match="did not report a model context limit"):
            runner._resume_model_context(context, {}, changed=True)
        with pytest.raises(runner.RunError, match="provider now reports a limit"):
            runner._resume_model_context(
                context, {"provider_context": {"value": 49_152}}, changed=True,
            )
        capacity.install_model_context(new_endpoint, model, refreshed)
        assert capacity.provider_context_limit(new_endpoint, model) == 98_304
        assert capacity.provider_model_context(endpoint, model) is None

    with ContinuationJournal.resume(journal.path, task_id=journal.task_id, manifest=manifest,
                                    expected_head=journal.head) as reopened:
        rows = list(reopened.records())
        checkpoint, = (row for row in rows if row["kind"] == "continuation_worker_checkpoint")
        observed, = (row for row in rows if row["kind"] == kind)
        assert (observed["sequence"] > checkpoint["sequence"]) is after_checkpoint
        restored = _checkpoint_worker(reopened, tmp_path, snapshot_id)
        if after_checkpoint and reason is not None:
            with pytest.raises(restart.WorkerResumeError, match=f"requires reconciliation: {kind}:.*{reason}"):
                restart.restore_runtime(restored)
            assert not any(row["kind"] == "continuation_resume_authorized" for row in reopened.records())
        else:
            restart.restore_runtime(restored)
            assert restored.resume_messages == messages
            assert restored.resume_step == checkpoint["checkpoint"]["step"]
        if kind == "provider_context_limit":
            current = capacity.provider_model_context(new_endpoint, model)
            assert current is not None
            assert (current["value"], current["effective"], current["requested"]) == (98_304, 65_536, 65_536)


def test_calibration_summary_cannot_reconstruct_future_sizing():
    from kernel_prompt_accounting import normalize_provider_usage
    from kernel_request_diet import RequestTokenMeter, provider_bytes_per_token

    usage = normalize_provider_usage({"usage": {"prompt_tokens": 1000}})
    summaries = []
    ratios = []
    for second_sample in (6000, 8000):
        emitted = []
        journal = SimpleNamespace(emit=lambda kind, rows=emitted, **fields: rows.append((kind, fields)))
        meter = RequestTokenMeter(disabled=True)
        meter.observe_provider_usage(5000, usage, journal=journal)
        meter.observe_provider_usage(second_sample, usage, journal=journal)
        summaries.append(emitted)
        for _ in range(3):
            meter.observe_provider_usage(9000, usage)
        ratios.append(provider_bytes_per_token(meter))

    summary = [("token_calibration_updated", {"ratio": 4.5, "n": 1, "source": "provider_usage"})]
    assert summaries == [summary, summary]
    assert ratios == pytest.approx([5.4, 7.2])
