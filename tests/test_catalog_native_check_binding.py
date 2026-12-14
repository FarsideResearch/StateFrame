"""An executed check can recover binding authority independently of its result."""
from types import SimpleNamespace

import pytest
from kernel_catalog import empty_catalog
from kernel_model_read_revisions import ModelReadRevisionLedger, revision_of
from kernel_stateframe_runtime import StateFrameRuntime
from kernel_verdict import VIOLATED, evaluate_required_tests

SELECTORS = ("tests/test_public.py",)


def _binding(product="product-after", harness="harness", environment="env", scope="work"):
    return {
        "product_revision": product,
        "test_harness_revision": harness,
        "environment_revision": environment,
        "authorization_scope": scope,
    }


def _check(sequence, *, stable, before=None, after=None, selectors=SELECTORS, **fields):
    binding = _binding() if after is None else after
    check_id = f"check-execution:{sequence}"
    return {
        "kind": "test",
        "producer": "test_subprocess",
        "sequence": sequence,
        "receipt_id": f"check-completion:{sequence}",
        "execution_id": check_id,
        "canonical_check_execution_ids": [check_id],
        "selectors": list(selectors),
        "selector_scope": list(selectors),
        "selector": ", ".join(selectors),
        "binding": binding if before is None else before,
        "after_binding": binding,
        "binding_stable": stable,
        "exit_code": 1,
        "outcome": "BEHAVIOR_FAIL",
        **fields,
    }


@pytest.fixture
def runtime(tmp_path):
    runtime = StateFrameRuntime.__new__(StateFrameRuntime)
    runtime.owner = SimpleNamespace(root=tmp_path, task_id="test-task", task_row={}, _receipts=[])
    runtime.binding = _binding
    runtime.catalog_projection = empty_catalog()
    runtime.test_receipts = [
        _check(2, stable=False, before=_binding(product="product-before")),
    ]
    return runtime


@pytest.mark.parametrize("project_before_recovery", [False, True], ids=["cold-replay", "live"])
def test_native_stable_red_receipt_resolves_only_binding(runtime, project_before_recovery):
    runtime.owner._receipts.append({
        "kind": "check",
        "host_admitted": True,
        "required_by": ["test-task"],
        "scope": "task",
        "selectors": list(SELECTORS),
        "product_revision": "product-after",
        "unknowns": [{"predicate": "check.result", "reason": "different missing check fact"}],
    })
    if project_before_recovery:
        assert [row.predicate for row in runtime._catalog_sync().blocking_unknowns()].count(
            "check.binding"
        ) == 1

    runtime.test_receipts.append(_check(3, stable=True))
    projection = runtime._catalog_sync()
    assert [row.predicate for row in projection.blocking_unknowns()] == ["check.result"]
    recovery = projection.change_records[-1]
    assert recovery.receipt_id == "check-completion:3"
    assert len(recovery.resolved_unknown_ids) == 1
    assert any(
        row.predicate == "check.result" and "check-completion:3" in row.receipt_refs
        and row.value["exit_code"] == 1
        for row in projection.assertion_records
    )
    assert evaluate_required_tests(_binding(), SELECTORS, runtime.test_receipts).state == VIOLATED


@pytest.mark.parametrize("mismatch", [
    "older", "alternate-selector", "alternate-product", "alternate-harness",
    "alternate-environment", "alternate-authorization", "alternate-task",
    "alternate-scope", "alternate-dependency", "untrusted", "incomplete",
    "wrong-before", "replayed-result",
])
def test_matching_native_check_boundary_is_required(runtime, mismatch):
    fields = {
        "older": {"sequence": 1},
        "alternate-selector": {"selectors": ("tests/other.py",)},
        "alternate-product": {"after": _binding(product="other")},
        "alternate-harness": {"after": _binding(harness="other")},
        "alternate-environment": {"after": _binding(environment="other")},
        "alternate-authorization": {"after": _binding(scope="other")},
        "alternate-task": {"required_by": ["other-task"]},
        "alternate-scope": {"scope": "other-scope"},
        "alternate-dependency": {"dependencies": [{"path": "dependency.py", "revision": "other"}]},
        "untrusted": {"actor": "model", "catalog_native_check_binding": True},
        "incomplete": {"execution_complete": False},
        "wrong-before": {"before": _binding(product="other")},
        "replayed-result": {"replay_green_injected": True},
    }[mismatch]
    sequence = fields.pop("sequence", 3)
    runtime.test_receipts.append(_check(sequence, stable=True, **fields))
    projection = runtime._catalog_sync()
    binding_unknowns = [row for row in projection.blocking_unknowns() if row.predicate == "check.binding"]
    assert len(binding_unknowns) == 1
    assert binding_unknowns[0].receipt_refs == ("check-completion:2",)


def test_an_older_green_receipt_cannot_resolve_newer_binding_debt(runtime):
    projection = runtime._catalog_sync()
    assert len(projection.blocking_unknowns()) == 1

    runtime.test_receipts.append(_check(
        1, stable=True, exit_code=0, outcome="PASS",
    ))
    assert len(runtime._catalog_sync().blocking_unknowns()) == 1


def test_a_resolved_binding_can_become_unstable_again(runtime):
    runtime.test_receipts.append(_check(3, stable=True))
    assert runtime.catalog_completion_blocker() is None
    runtime.test_receipts.append(_check(4, stable=False, before=_binding(product="other")))
    assert runtime.catalog_completion_blocker()["detail"].endswith("check.binding: unstable_binding")
    runtime.test_receipts.append(_check(5, stable=True))
    assert runtime.catalog_completion_blocker() is None


def test_an_unadmitted_owner_receipt_cannot_resolve_native_binding(runtime):
    (unknown,) = runtime._catalog_sync().blocking_unknowns()
    runtime.owner._receipts.append({
        "kind": "check",
        "receipt_id": "unadmitted",
        "admitted_seq": 8,
        "host_admitted": False,
        "resolves_unknown_ids": [unknown.unknown_id],
        "catalog_native_check_binding": True,
    })
    assert runtime._catalog_sync().blocking_unknowns() == (unknown,)


def test_a_recovered_binding_cannot_authorize_an_edit_of_changed_source(runtime):
    from stateframe.engine.probes.react_repair import str_replace_edit

    runtime.test_receipts.append(_check(3, stable=True))
    assert runtime.catalog_completion_blocker() is None

    root = runtime.owner.root
    source = root / "product.py"
    source.write_bytes(b"number = 1\n")
    model_reads = ModelReadRevisionLedger({"product.py": revision_of(source.read_bytes())})
    concurrent_source = b"number = 1\n# A subsequent change.\n"
    source.write_bytes(concurrent_source)

    result = str_replace_edit(
        source, "number = 1", "number = 2", root=root, model_read_revisions=model_reads,
    )
    assert result.startswith("str_replace REJECTED: product.py changed since your last read")
    assert source.read_bytes() == concurrent_source


def _automatic(row):
    return {
        "kind": "test", "receipt_id": "owner:" + row["receipt_id"],
        "execution_id": row["execution_id"], "execution_ids": [row["execution_id"]],
        "outcome": row["outcome"], "status": "PASS" if row["exit_code"] == 0 else "FAIL",
    }


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("singular", [False, True])
@pytest.mark.parametrize("green", [False, True])
def test_remeasure_only_the_matching_binding_with_original_replay_order(runtime, live, singular, green):
    from copy import deepcopy

    from kernel_catalog import replay
    from kernel_verdict import UNRESOLVED

    first = runtime.test_receipts[0]
    repeat = _check(44, stable=True, exit_code=int(not green), outcome="PASS" if green else "BEHAVIOR_FAIL")
    if not singular:
        for row in (first, repeat):
            row.pop("selector")
            row["kind"] = "test_subprocess_completed"
    if live:
        assert runtime.catalog_unknowns_projection()["status"] == "OPEN"
    alias = _automatic(repeat)
    runtime.owner._receipts.append(alias)
    runtime.test_receipts.extend([repeat, {**repeat, "receipt_id": "aggregate", "sequence": 60}])
    previous = deepcopy((runtime.owner._receipts, runtime.test_receipts))
    rows = runtime._catalog_receipts()
    assert [row["sequence"] for row in rows] == [44, 2]
    assert rows[0]["source_receipt_ids"] == [alias["receipt_id"], repeat["receipt_id"], "aggregate"]
    before = replay(rows)
    (unresolved,) = before.unknown_records
    assert runtime.catalog_completion_blocker() is None
    after = runtime._catalog_sync()
    assert after.unknown_records == ()
    assert before.assertion_records == after.assertion_records
    assert before.revision_bindings == after.revision_bindings
    assert before.receipt_digests == after.receipt_digests
    assert before.change_records[1:] == after.change_records[1:]
    (resolution,) = after.changed_since(2).entries
    assert resolution.sequence == 44 and resolution.receipt_id == repeat["receipt_id"]
    assert resolution.resolved_unknown_ids == (unresolved.unknown_id,)
    assert "unknown_resolved" in resolution.reason
    assert previous == (runtime.owner._receipts, runtime.test_receipts)
    verdict = evaluate_required_tests(_binding(), (*SELECTORS, "tests/extra.py"), runtime.test_receipts)
    assert verdict.state == (UNRESOLVED if green else VIOLATED)


@pytest.mark.parametrize("extra", [{}, {"path": "second.py"}, {"required_by": ["other-task"]},
                                   {"dependencies": [{"path": "d.py", "revision": "dep"}]}])
def test_owner_alias_cannot_erase_later_independent_claim(runtime, extra):
    repeat = _check(44, stable=True, exit_code=0, outcome="PASS")
    runtime.test_receipts.append(repeat)
    runtime.owner._receipts.extend([_automatic(repeat), {
        "kind": "check", "host_admitted": True, "sequence": 51, "receipt_id": "later",
        "scope": "task", "selector": SELECTORS[0], "selectors": list(SELECTORS),
        "required_by": ["test-task"], "product_revision": "product-after",
        "unknowns": [{"predicate": "check.result", "reason": "new information required"}],
        **extra,
    }])
    for _ in range(4):
        (claim,) = runtime._catalog_sync().unknown_records
        assert claim.predicate == "check.result" and claim.receipt_refs == ("later",)
        assert claim.required_by == tuple(extra.get("required_by", ["test-task"]))


def test_aliased_unrelated_check_cannot_acquire_dependency_from_a_later_read(runtime):
    repeat = _check(44, stable=True, selectors=("tests/extra.py",), dependencies=[{"path": "dep.py"}])
    runtime.test_receipts.append(repeat)
    runtime.owner._receipts.extend([_automatic(repeat), {
        "kind": "read", "path": "dep.py", "receipt_id": "read-dep", "revision": "dep", "sequence": 51,
    }])
    from kernel_catalog import replay
    rows = runtime._catalog_receipts()
    assert [r["sequence"] for r in rows] == [44, 51, 2]
    assert runtime._catalog_sync() == replay(rows)
    assert {item.predicate for item in runtime.catalog_projection.unknown_records} == {
        "check.binding", "check.dependency",
    }


@pytest.mark.parametrize("changed", [
    {"sequence": 1}, {"sequence": 2}, {"admitted_seq": 1}, {"actor": "model"},
    {"replay_green_injected": True}, {"execution_complete": False}, {"execution_stop": {"cause": "timeout"}},
    {"canonical_check_execution_ids": []}, {"producer": "other"}, {"scope": "other"},
    {"selectors": ["other.py"]}, {"selector_scope": ["other.py"]}, {"required_by": ["other"]},
    {"dependencies": [{"path": "x", "revision": "new"}]}, {"namespace": {"workspace_id": "other"}},
    {"after_binding": _binding(product="other")}, {"binding": _binding(harness="other")},
    {"binding": _binding(environment="other")}, {"binding": _binding(scope="other")},
    {"outcome": "INCOMPLETE"}, {"outcome": "ENVIRONMENT", "canonical_outcome": "PASS"},
    {"selector": "other.py"}, {"check_identity": "other"}, {"target_path": "other.py"},
    {"binding": {}, "before_binding": _binding()}, {"binding": _binding(product="other"), "before_binding": _binding()},
    {"host_admitted": False}, {"exit_code": None}, {"host_execution_id": "other"},
])
def test_owner_alias_rejects_incompatible_measurements(runtime, changed):
    repeat = {**_check(44, stable=True), **changed}
    owner = _automatic(repeat)
    if "host_execution_id" in changed:
        # The owner must share the same key for coalescing to occur here.
        owner["host_execution_id"] = repeat["host_execution_id"]
    runtime.owner._receipts.append(owner)
    runtime.test_receipts.append(repeat)
    binding = [row for row in runtime._catalog_sync().unknown_records if row.predicate == "check.binding"]
    assert len(binding) == 1 and binding[0].receipt_refs == ("check-completion:2",)


def test_raw_native_order_and_proof_survive_coalescing_and_invalidate_cache(runtime):
    first = runtime.test_receipts[0]
    repeat = _check(44, stable=True)
    runtime.owner._receipts.append({**_automatic(repeat), "binding": _binding()})
    runtime.test_receipts.append(repeat)
    rows = runtime._catalog_receipts()
    assert runtime.catalog_completion_blocker() is None
    runtime.test_receipts = [repeat, first]
    assert runtime._catalog_receipts() == rows
    assert runtime.catalog_completion_blocker() is not None
    runtime.test_receipts.append(dict(repeat))
    assert runtime.catalog_completion_blocker() is not None
    runtime.test_receipts = [first, repeat]
    assert runtime.catalog_completion_blocker() is None
    repeat.pop("binding")
    assert runtime._catalog_receipts() == rows
    assert runtime.catalog_completion_blocker() is not None


def test_later_reopening_survives_an_earlier_aliased_repeat(runtime):
    repeat = _check(44, stable=True)
    later = _check(60, stable=False, before=_binding(product="later"))
    runtime.owner._receipts.append(_automatic(repeat))
    runtime.test_receipts.extend([repeat, later])
    (open_binding,) = runtime._catalog_sync().blocking_unknowns()
    assert open_binding.admitted_seq == 60
    assert later["receipt_id"] in open_binding.receipt_refs
    assert runtime.catalog_completion_blocker() is not None


@pytest.mark.parametrize("affected", [0, 1])
def test_automatic_aggregate_matches_the_real_child_only(runtime, affected):
    paired = [SELECTORS, ("tests/extra.py",)]
    first = _check(2, stable=False, selectors=paired[affected], before=_binding(product="before"))
    children = [_check(n, stable=True, selectors=s) for n, s in enumerate(paired, 3)]
    aggregate = {**children[-1], "receipt_id": "aggregate", "sequence": 5,
                 "selectors": [s[0] for s in paired], "selector_scope": [s[0] for s in paired],
                 "execution_ids": [c["execution_id"] for c in children]}
    for row in (first, *children, aggregate):
        row.pop("selector")
    runtime.owner._receipts.append({**_automatic(aggregate), "execution_ids": aggregate["execution_ids"]})
    runtime.test_receipts = [first, *children, aggregate]
    assert [row["sequence"] for row in runtime._catalog_receipts()] == [4, 2, 3]
    assert runtime.catalog_completion_blocker() is None
    (closing,) = [c for c in runtime.catalog_projection.change_records if c.resolved_unknown_ids]
    assert closing.receipt_id == children[affected]["receipt_id"]


@pytest.mark.parametrize("change", [
    {"locator": "other.py"}, {"generation": "next"}, {"namespace": {"workspace_id": "two"}},
])
def test_alias_needs_the_complete_subject_of_every_merged_opening(runtime, change):
    subject = {"entity_id": "entity:one", "locator": "one.py", "generation": "first"}
    def observed(seq, stable, value):
        row = _check(seq, stable=stable, entities=[value])
        row.pop("selector")
        return row
    first = observed(20, False, subject)
    second = observed(30, False, {**subject, **change})
    repeat = observed(44, True, subject)
    runtime.test_receipts = [first, second, repeat]
    runtime.owner._receipts.append(_automatic(repeat))
    (unknown,) = runtime._catalog_sync().blocking_unknowns()
    assert unknown.receipt_refs == (first["receipt_id"], second["receipt_id"])


@pytest.mark.parametrize("change", [
    {"receipt_id": " padded "}, {"selectors": list(SELECTORS * 2), "selector_scope": list(SELECTORS * 2)},
])
def test_alias_rejects_ambiguous_ids_or_scopes(runtime, change):
    repeat = {**_check(44, stable=True), **change}
    runtime.test_receipts.append(repeat)
    runtime.owner._receipts.append(_automatic(repeat))
    assert runtime.catalog_completion_blocker() is not None


def test_repeated_measurements_retain_both_resolution_events(runtime):
    first = _check(44, stable=True)
    reopen = _check(60, stable=False)
    last = _check(72, stable=True)
    runtime.owner._receipts.extend([_automatic(first), _automatic(last)])
    runtime.test_receipts.extend([first, reopen, last])
    state = runtime._catalog_sync()
    assert not state.blocking_unknowns()
    changes = state.changed_since(0, token_budget=4096).entries
    assert [c.sequence for c in changes if c.unknown_ids] == [2, 60]
    assert [c.sequence for c in changes if c.resolved_unknown_ids] == [44, 72]


@pytest.mark.parametrize("aliases", [(1,), (2,), (1, 2), (1, 3), (2, 3), (1, 2, 3)])
@pytest.mark.parametrize("last_unstable", [False, True])
def test_alias_replay_recovers_complete_binding_history(runtime, aliases, last_unstable):
    from kernel_catalog import replay

    rows = [_check(30, stable=False), _check(44, stable=True), _check(60, stable=False),
            _check(72, stable=not last_unstable)]
    runtime.test_receipts = rows
    runtime.owner._receipts.extend(_automatic(rows[i]) for i in aliases)
    actual = runtime._catalog_sync()
    receipts = runtime._catalog_receipts()
    original = replay(receipts)
    expected = replay(sorted(receipts, key=lambda row: row["sequence"]))
    assert actual.unknown_records == expected.unknown_records
    assert actual.assertion_records == original.assertion_records
    assert actual.revision_bindings == original.revision_bindings
    assert actual.receipt_digests == original.receipt_digests
    assert [r.receipt_id for r in actual.change_records] == [r.receipt_id for r in original.change_records]
    assert {r.receipt_id: r.resolved_unknown_ids for r in actual.change_records} == {
        r.receipt_id: r.resolved_unknown_ids for r in expected.change_records
    }


def _placed_result(runtime, *, seq, owner_first=False, green=True, test_task="test-task",
                   subject=None, repeat_subject=None, selectors=SELECTORS):
    repeat = _check(44, stable=True, exit_code=int(not green), outcome="PASS" if green else "BEHAVIOR_FAIL")
    for row in (runtime.test_receipts[0], repeat):
        row.pop("selector")
        row["kind"] = "test_subprocess_completed"
        if repeat_subject:
            row["path"] = repeat_subject
    fact = {
        "kind": "check", "host_admitted": True, "sequence": seq, "receipt_id": "independent",
        "scope": "task", "required_by": [test_task], "product_revision": "product-after",
        "selectors": list(selectors), "unknowns": [{"predicate": "check.result", "reason": "separate claim"}],
        "dependencies": [{"path": "extra.py", "revision": "different"}],
    }
    if subject:
        fact["path"] = subject
    owner = _automatic(repeat)
    runtime.test_receipts.append(repeat)
    runtime.owner._receipts.extend([owner, fact] if owner_first else [fact, owner])
    return repeat


@pytest.mark.parametrize("seq", [15, 51])
@pytest.mark.parametrize("task", ["test-task", "other-task"])
@pytest.mark.parametrize("subject", [None, "distinct.py"])
def test_alias_holds_remeasurement_when_an_earlier_independent_result_can_also_be_settled(
    runtime, seq, task, subject,
):
    repeat = _placed_result(runtime, seq=seq, test_task=task, subject=subject)
    for _ in range(4):
        assert runtime.catalog_completion_blocker() is not None
        projection = runtime.catalog_projection
        (binding,) = [u for u in projection.unknown_records if u.predicate == "check.binding"]
        assert binding.receipt_refs == ("check-completion:2",)
        change = next(c for c in projection.change_records if c.receipt_id == repeat["receipt_id"])
        assert binding.unknown_id not in change.resolved_unknown_ids


@pytest.mark.parametrize("control", [
    {"owner_first": True}, {"green": False}, {"selectors": ("tests/other.py",)},
    {"subject": "different.py", "repeat_subject": "current.py"},
])
def test_alias_still_recovers_when_the_ordinary_check_result_matcher_cannot_settle(runtime, control):
    _placed_result(runtime, seq=51, **control)
    for _ in range(4):
        (independent,) = runtime._catalog_sync().unknown_records
        assert independent.predicate == "check.result"
        assert independent.receipt_refs == ("independent",)


@pytest.mark.parametrize("order", ["PRS", "PSR", "SPR", "RPS", "SRP", "RSP"])
def test_later_native_alias_can_settle_the_independent_result(runtime, order):
    _placed_result(runtime, seq=15, subject="independent.py")
    claim, early = runtime.owner._receipts
    later = _check(71, stable=True, outcome="PASS", exit_code=0)
    later.pop("selector")
    later["kind"] = "test_subprocess_completed"
    runtime.test_receipts.append(later)
    views = {"P": claim, "S": early, "R": _automatic(later)}
    runtime.owner._receipts = [views[key] for key in order]
    for _ in range(4):
        assert runtime.catalog_completion_blocker() is not None
        unknowns = runtime.catalog_projection.unknown_records
        assert any(u.predicate == "check.binding" for u in unknowns) == (order[-1] != "P")


@pytest.mark.parametrize("predicate,declared", [
    ("check.revision", True), ("check.dependency", True), ("check.custom", True),
    ("check.revision", False), ("check.dependency", False),
])
def test_aliased_repeat_holds_when_prior_enrichment_can_settle_another_check_fact(runtime, predicate, declared):
    _placed_result(runtime, seq=15)
    fact = runtime.owner._receipts[0]
    if declared:
        fact["unknowns"][0]["predicate"] = predicate
    else:
        fact.pop("unknowns")
        fact.update(outcome="PASS", exit_code=0, binding_stable=True)
        if predicate == "check.revision":
            fact.pop("product_revision")
        else:
            fact.update(path=SELECTORS[0], dependencies=[{"path": "missing.py"}])
    for attempt in range(4):
        assert runtime.catalog_completion_blocker() is not None
        if attempt == 0:
            assert any(u.predicate == predicate for u in runtime.catalog_projection.unknown_records)
        assert any(u.predicate == "check.binding" for u in runtime.catalog_projection.unknown_records)


@pytest.mark.parametrize("predicate", ["check.binding", "check", "unrelated", "file.revision"])
def test_aliased_repeat_preserves_nonmatching_prior_without_inventing_a_conflict(runtime, predicate):
    _placed_result(runtime, seq=15)
    runtime.owner._receipts[0]["unknowns"][0]["predicate"] = predicate
    for _ in range(4):
        (fact,) = runtime._catalog_sync().unknown_records
        assert fact.predicate == predicate and fact.receipt_refs == ("independent",)


@pytest.mark.parametrize("source", ["tests", "host", "earlier", "alternate", "incomplete", "interrupted",
                                    "injected", "mismatched", "other-task"])
def test_prior_enrichment_can_use_a_pass_outside_the_aliased_remeasurement(runtime, source):
    selectors = ("tests/other.py",) if source == "alternate" else SELECTORS
    _placed_result(runtime, seq=15, green=False, selectors=selectors)
    extra = _check(1 if source == "earlier" else 71, stable=True, outcome="PASS", exit_code=0,
                   selectors=selectors)
    extra.pop("selector")
    extra.update({
        "incomplete": {"execution_complete": False}, "interrupted": {"execution_stop": {"stopped": True}},
        "injected": {"replay_green_injected": True}, "other-task": {"required_by": ["other"]},
        "mismatched": {"dependencies": [{"path": "other.py", "revision": "new"}]},
    }.get(source, {}))
    if source == "host":
        runtime.host_check_receipts = [extra]
    elif source == "earlier":
        runtime.test_receipts.insert(0, extra)
    else:
        runtime.test_receipts.append(extra)
        runtime.owner._receipts.append(_automatic(extra))
    for _ in range(4):
        assert runtime.catalog_completion_blocker() is not None
        assert any(u.predicate == "check.binding" for u in runtime.catalog_projection.unknown_records)


@pytest.mark.parametrize(("status", "extra", "sealed", "expected"), [
    ("RESPONSE_BUDGET_EXHAUSTED", {}, False, ("terminal:RESPONSE_BUDGET_EXHAUSTED",)),
    ("RESPONSE_BUDGET_EXHAUSTED", {"unresolved_gating_items": []}, False,
     ("terminal:RESPONSE_BUDGET_EXHAUSTED",)),
    ("RESPONSE_BUDGET_EXHAUSTED", {"unresolved_gating_items": ["open"]}, False,
     ("open", "terminal:RESPONSE_BUDGET_EXHAUSTED")),
    ("INCOMPLETE", {"accepted": False, "completion_owner_reason": "green_or_effects_not_current"},
     False, ("terminal:INCOMPLETE",)),
    ("RUN_INCOMPLETE", {}, False, ("terminal:RUN_INCOMPLETE",)),
    ("ATTEMPT_BUDGET_EXHAUSTED", {}, False, ("terminal:ATTEMPT_BUDGET_EXHAUSTED",)),
    ("RESPONSE_BUDGET_EXHAUSTED_READY", {}, False, ()),
    ("SUBMITTED", {}, True, ()),
])
def test_terminal_facts_after_binding_recovery(runtime, status, extra, sealed, expected):
    from kernel_host_done_facts import DoneFacts

    events = []
    runtime.stateframe_host_done_facts_mode = "on"
    runtime._host_done_facts_gating_items = ()
    runtime._host_done_facts_claims = {}
    runtime.journal = SimpleNamespace(emit=lambda kind, **fields: events.append((kind, fields)))
    runtime._compute_host_done_facts = lambda **fields: DoneFacts(
        current_revision="updated", changed_files=("app.py",), empty_diff=False,
        public_tests_required=(), **fields,
    )
    result = {"result": status, **extra}
    runtime._finalize_host_done_facts(result, sealed_terminal=result if sealed else None)
    [(kind, event)] = events
    assert kind == "done_facts_finalized"
    assert result["done_facts"] == event["facts"]
    assert tuple(event["facts"]["unresolved_gating_items"]) == expected
    assert event["accepted"] is (not expected)
