"""Exact baseline differential and wall limits for the recorded 98-slot layout."""
import gzip
import hashlib
import itertools
import json
import os
import random
import subprocess
import sys
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from enum import Enum
from pathlib import Path
from time import perf_counter

import pytest
from kernel_working_set_allocator import DEFERRED, FULL
from kernel_working_set_cache import _ACTIVE, independent, transaction
from kernel_working_set_prepare import Blocked, PreparedCandidate, prepare_candidate
from kernel_working_set_proof import CertificateError, verify_certificate
from kernel_working_set_render import domain, render_assignment
from test_working_set_prepare import snapshot, source
from _stateframe_home import isolated_stateframe_home
from tools.pinned_tree import pinned_tree
from working_set_benchmark import admission, admit_request, recorded_read, recorded_snapshot
from _separate_runs import separate_runs  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures"


def random_cases():
    rng = random.Random(50834)
    cases = []
    for index in range(32):
        sources = []
        for ordinal in range(1, rng.randrange(1, 7)):
            slot = source(str(ordinal), rng.choice(['x\n', 'quote " \\ λ\n', 'long ' * 150 + '\n']),
                          state=rng.choice(["DUE", "RESIDENT", "CLOSURE", "RETIRING"]),
                          ordinal=ordinal)
            if sources and rng.randrange(4) == 0:
                slot = replace(sources[0], key=slot.key, obligation_ids=slot.obligation_ids,
                               admission_ordinal=ordinal)
            slot = replace(slot, plan_only=rng.choice([True, False]),
                           previous_mode=rng.choice([None, None, "F", "O"]))
            sources.append(slot)
        snap = snapshot(*sources, layouts=("plain", "final_cache"),
                        reasoning_mode="off" if index % 7 == 0 else "on")
        body = json.loads(snap.fixed_body)
        if index % 3 == 0:
            from test_final_cache_layout import _body
            body = _body(exchange=True)
        if sources and index % 4 == 0:
            # Exact fixed sharing plus an advisory suffix must preserve indexes.
            body["messages"].append({"role": "tool", "content": sources[0].page + "\nadvisory"})
        snap = replace(snap, fixed_body=json.dumps(body).encode(),
                       layouts=(("plain", "final_cache") if index % 3 == 0 and index % 4 != 0
                                else ("plain",)),
                       current_revisions=tuple(sorted({s.identity.path: s.identity.revision
                                                      for s in sources}.items())))
        baseline = {s.key: domain(snap, s)[-1] for s in snap.sources}
        cost = len(render_assignment(snap, baseline).wire)
        snap = replace(snap, byte_cap=max(1, cost + rng.choice([-1, 0, 50, 1500])),
                       prompt_limit=100 if index % 5 == 0 else 33_344)
        assignments = tuple(dict(zip((s.key for s in sources), modes))
                            for modes in itertools.product(*(domain(snap, s) for s in sources)))
        cases.append((snap, assignments))
    return cases


def oracle_value(value):
    """Lossless JSON projection: include every field, byte and container/type tag."""
    kind = type(value).__module__ + "." + type(value).__qualname__
    if isinstance(value, Enum):
        return {"$enum": kind, "value": oracle_value(value.value)}
    if is_dataclass(value):
        return {"$type": kind, "fields": {
            field.name: oracle_value(getattr(value, field.name)) for field in fields(value)
            if not (kind == "kernel_working_set_snapshot.PreparationSnapshot"
                    and field.name == "protected_ranges" and not value.protected_ranges)}}
    if isinstance(value, bytes):
        return {"$bytes": value.hex()}
    if isinstance(value, tuple):
        return {"$tuple": [oracle_value(item) for item in value]}
    if isinstance(value, list):
        return [oracle_value(item) for item in value]
    if isinstance(value, dict):
        assert all(isinstance(key, str) for key in value), "oracle requires string keys"
        return {key: oracle_value(item) for key, item in value.items()}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"unsupported oracle value: {kind}")


def without_default_metadata(item):
    """Project old oracle shapes while retaining active paging and read-panel authority."""
    if isinstance(item, dict):
        if item.get("$type") in {
            "kernel_working_set_render.AssignmentCertificate",
            "kernel_working_set_snapshot.PreparationSnapshot",
        }:
            defaults = {"paging_active": False, "page_witnesses": {"$tuple": []},
                        "source_pages": {"$tuple": []}, "task_page": None}
            if item["$type"] == "kernel_working_set_snapshot.PreparationSnapshot":
                defaults["byte_wall_degraded_slots"] = {"$tuple": []}
            item = {**item, "fields": {key: value for key, value in item["fields"].items()
                                      if key not in defaults
                                      or type(value) is not type(defaults[key])
                                      or value != defaults[key]}}
        return {key: without_default_metadata(child) for key, child in item.items()
                if not (key == "truthful_read_panels" and child is False)}
    if isinstance(item, list):
        return [without_default_metadata(child) for child in item]
    return item

# Fields the byte wall added after the oracle was captured, with the only value an
# unlisted case may hold. Anything else fails the comparison.
EXPECTED_NEW_FIELDS = {"degraded_page": None, "degraded_payload_start": None,
                       "degrade_excerpts": {"$tuple": []}, "guaranteed_floor": False,
                       "omission_notice": False, "recent_source_keys": {"$tuple": []},
                       "source_first": False, "public_check_output": "", "source_index": "",
                       "hero_source_evidence": False,
                       "expected_output_tokens": None, "omitted_wire_facts": False,
                       "measured_tokens": None, "token_cap": None}


def expected_new_fields(item):
    """Take out the listed fields; a listed field with another value is a difference."""
    if isinstance(item, dict):
        if item.get("$type") == "kernel_working_set_render.RenderedCandidate":
            from kernel_request_source_window import deferred_source_notice_paths

            fields = item["fields"]
            certificate = fields["certificate"]
            cert_fields = certificate["fields"]
            if "declared_deferred_paths" in cert_fields:
                # The older oracle stores the full notice on the wire. Require
                # the new certificate field to name exactly its ordered paths.
                wire = bytes.fromhex(fields["wire"]["$bytes"])
                notices = deferred_source_notice_paths(json.loads(wire)["messages"])
                assert len(notices) <= 1
                paths = list(notices[0]) if notices else []
                assert cert_fields["declared_deferred_paths"] == {"$tuple": paths}
                old_fields = {key: value for key, value in cert_fields.items()
                              if key != "declared_deferred_paths"}
                item = {**item, "fields": {**fields, "certificate": {**certificate, "fields": old_fields}}}
        for key in EXPECTED_NEW_FIELDS.keys() & item.keys():
            assert item[key] == EXPECTED_NEW_FIELDS[key], (key, item[key])
        return {key: expected_new_fields(child) for key, child in item.items()
                if key not in EXPECTED_NEW_FIELDS}
    if isinstance(item, list):
        return [expected_new_fields(child) for child in item]
    return item


def without_default_panels(item):
    """Drop the read-panel flag added after the captured oracle, only while it is off."""
    if isinstance(item, dict):
        return {key: without_default_panels(child) for key, child in item.items()
                if not (key == "truthful_read_panels" and child is False)}
    if isinstance(item, list):
        return [without_default_panels(child) for child in item]
    return item


def empty_due_keys(item):
    """In the pinned digests the audit field must be empty; it is then left out."""
    if isinstance(item, dict):
        assert item.get("degrade_due_keys", {"$tuple": []}) == {"$tuple": []}
        return {key: empty_due_keys(child) for key, child in item.items()
                if key != "degrade_due_keys"}
    if isinstance(item, list):
        return [empty_due_keys(child) for child in item]
    return item


def baseline_projection(value):
    """Compare fixture fields that predate derived digests and default metadata."""
    projected = without_default_metadata(oracle_value(value))

    def normalize(item):
        if isinstance(item, dict):
            fields_value = item.get("fields")
            kind = item.get("$type")
            if isinstance(fields_value, dict):
                if kind == "kernel_working_set_render.AssignmentCertificate":
                    fields_value.pop("assignment_digest", None)
                    fields_value.pop("snapshot_digest", None)
                elif kind in {
                    "kernel_working_set_prepare.Blocked",
                    "kernel_working_set_prepare.Trial",
                }:
                    fields_value.pop("assignment_digest", None)
                elif kind == "kernel_working_set_snapshot.PreparationSnapshot":
                    if fields_value.get("grep_result_digests") == {"$tuple": []}:
                        fields_value.pop("grep_result_digests")
                    if ("provider_reasoning_effort" in fields_value
                            and fields_value["provider_reasoning_effort"] is None):
                        fields_value.pop("provider_reasoning_effort")
            # degrade_due_keys is audit data the oracle predates; nothing else is masked.
            return {key: normalize(child) for key, child in item.items()
                    if key != "degrade_due_keys"}
        if isinstance(item, list):
            return [normalize(child) for child in item]
        return item

    return normalize(projected)


@pytest.fixture(scope="module")
def admission_cases():
    """Pair the recorded read with and without its protected-path marker."""
    raw = recorded_snapshot()
    _, display, _, page = recorded_read()
    revisions = dict(raw.current_revisions)
    revisions[display] = page.metadata["revision"]
    raw = replace(raw, current_revisions=tuple(sorted(revisions.items())))
    protected = replace(raw, protected_paths=tuple(sorted(set(raw.protected_paths) | {display})))
    return raw, protected, display


# Cases where the byte wall intentionally differs from the frozen reference.
IMPROVED = {  # Blocked in the reference (an estimate ended the search), prepared under the cap now.
    1: "floor 2,360 fits cap 2,797", 6: "floor 272 fits cap 322", 11: "smaller floor fits cap 2,657",
    16: "floor fits cap 2,599", 21: "smaller floor fits cap 1,882",
    26: "floor 2,499 fits cap 3,999", 31: "floor 1,581 fits cap 1,631",
}
SMALLER_FLOOR = {15: "paging lowers the certified floor; the wire is unchanged"}
OTHER_BLOCK_REASON = {22: "still blocked; the search, not the byte policy, is exhausted"}


@pytest.mark.parametrize("baseline", ["7467debf1", "911db220e"])
def test_frozen_baseline_exact_results_and_randomized_assignments(baseline, admission_cases, monkeypatch):
    monkeypatch.setenv("STATEFRAME_BYTE_WALL_DEGRADE", "off")
    # Captured once by the old isolated reference_results path, before its removal.
    # JSON is sorted/compact; gzip mtime=0 follows the recorded 98-slot fixture.
    expected = json.loads(gzip.decompress(
        (FIXTURES / f"working_set_reference_{baseline}.json.gz").read_bytes()))
    assert expected["schema"] == "working-set-reference/1"
    assert expected["baseline"].startswith(baseline)
    # Keep the old allocator oracle, with read metadata bound to the target
    # release. Its four later text-inspection fields remain in provenance.
    assert expected["read_base"] == "1de34aa46b01deb0aecf2d43287e45df4134809f"
    assert set(expected["source_read_metadata"]) == {
        "bom", "newline_style", "newline_styles", "valid_utf8"}
    cases = [(recorded_snapshot(), ()), *random_cases()]
    for index, ((snap, assignments), reference) in enumerate(zip(cases, expected["cases"], strict=True)):
        actual = prepare_candidate(snap)
        got, want = baseline_projection(actual), baseline_projection(reference["prepared"])
        if index in IMPROVED:
            assert want["$type"] == "kernel_working_set_prepare.Blocked", (baseline, index)
            assert isinstance(actual, PreparedCandidate), (baseline, index, actual)
            assert actual.total_bytes <= snap.byte_cap
        elif index in SMALLER_FLOOR:
            got = expected_new_fields(got)
            assert got["fields"].pop("floor_bytes") < want["fields"].pop("floor_bytes")
            assert got == want, (baseline, index)
        elif index in OTHER_BLOCK_REASON:
            assert got["$type"] == want["$type"] == "kernel_working_set_prepare.Blocked"
        else:
            assert expected_new_fields(got) == want, (baseline, index)
        renders = (render_assignment(snap, assignment, layout)
                   for assignment in assignments for layout in snap.layouts)
        for ordinal, (rendered, pinned) in enumerate(zip(renders, reference["renders"], strict=True)):
            assert expected_new_fields(baseline_projection(rendered)) == baseline_projection(pinned), (
                baseline, index, ordinal)
            assert verify_certificate(rendered.wire, rendered.certificate)
        if isinstance(actual, PreparedCandidate):
            assert verify_certificate(actual.wire, actual.rendered.certificate)
        elif isinstance(actual, Blocked) and actual.proof is not None:
            actual.proof.validate()
    raw, protected, display = admission_cases
    raw_admission = admission(raw)
    protected_admission = admission(protected)
    raw_read = admit_request(raw)
    protected_read = admit_request(protected)
    # No released source tree carries this exact admission pipeline. Preserve
    # every field with lossless fingerprints and compare the same captured read
    # with its protection marker absent and present.
    def digest(value):
        projected = expected_new_fields(without_default_panels(
            without_default_metadata(oracle_value(value))))
        encoded = json.dumps(empty_due_keys(projected), sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode()
        return hashlib.sha256(encoded).hexdigest()

    assert digest(raw_admission) == (
        "1167edf159dd968512809fd6505c7c5882e6b91631d2b0750ddec11ad984de44")
    assert digest(protected_admission) == (
        "545926c45fe714d81f30b7a8a11b3197bb1d587a70d07eed3bd5977cf720bc2e")
    assert raw_admission[0].wire == protected_admission[0].wire
    assert raw_admission[1].wire == protected_admission[1].wire
    assert digest(raw_read) == digest(protected_read) == (
        "c57414d96376fd5674c857c17434c0fae95020df25f9681433d2b3425643be10")
    prepared = prepare_candidate(protected)
    assert digest(prepared) == "db6fcf9091433b4ee6c7243688e7c8c215bf39ad3415188037e43801ddd52eee"
    if isinstance(prepared, PreparedCandidate):
        assert verify_certificate(prepared.wire, prepared.rendered.certificate)
    delivery, events = protected_read
    assert delivery.result_class == "OK"
    assert events and events[-1][1]["path"] == display
    assert events[-1][1]["decision"] == "FULL"
    print(f"exact differential: {len(cases)} frozen preparations plus promoted parent, "
          f"{sum(len(a) for _, a in cases)} assignments, cold and fresh admission floors")


def test_recorded_read_matches_target_release_in_every_field(tmp_path_factory):
    base = pinned_tree("56af0dc6d6c7b632808070e137b9d95f66db882e", tmp_path_factory)
    raw, display, request, page = recorded_read()
    driver = '''
import json, sys
from dataclasses import asdict
from kernel_source_delivery import deliver_source, normalize_read_request
data = json.loads(sys.stdin.read())
page = deliver_source(bytes.fromhex(data["raw"]), data["display"], 1,
                      args=normalize_read_request(data["arguments"]))
print(json.dumps(asdict(page), sort_keys=True))
'''
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("STATEFRAME_")}
    environment["STATEFRAME_HOME"] = isolated_stateframe_home()
    environment["PYTHONPATH"] = os.pathsep.join(map(str, (
        base / "src/stateframe/engine", base / "src")))
    result = subprocess.run([sys.executable, "-c", driver], cwd=base, env=environment,
                            input=json.dumps({"raw": raw.hex(), "display": display,
                                              "arguments": dict(request.arguments)}),
                            capture_output=True, text=True, timeout=30, check=True)
    assert json.loads(result.stdout) == asdict(page)


def test_oracle_value_preserves_fields_types_and_exact_bytes():
    class Mode(str, Enum):
        FULL = "FULL"

    @dataclass(frozen=True)
    class Result:
        wire: bytes
        details: tuple

    value = Result(b'"\\\x00\xff', (Mode.FULL, ["λ", None, True, 1, -0.0]))
    encoded = oracle_value(value)
    assert encoded == {
        "$type": type(value).__module__ + "." + type(value).__qualname__,
        "fields": {"wire": {"$bytes": "225c00ff"}, "details": {"$tuple": [
            {"$enum": Mode.__module__ + "." + Mode.__qualname__, "value": "FULL"},
            ["λ", None, True, 1, -0.0]]}}}
    assert json.loads(json.dumps(encoded, sort_keys=True, allow_nan=False)) == encoded
    assert oracle_value(("a",)) != oracle_value(["a"])
    assert oracle_value(Mode.FULL) != oracle_value("FULL")
    assert oracle_value(replace(value, wire=value.wire + b" ")) != encoded
    assert oracle_value({"result": value}) == {"result": encoded}
    with pytest.raises(TypeError, match="unsupported oracle value"):
        oracle_value(object())
    with pytest.raises(AssertionError, match="string keys"):
        oracle_value({1: "not a JSON key"})


def test_historical_projection_rejects_deferred_paths_missing_from_wire():
    rendered = prepare_candidate(recorded_snapshot()).rendered
    certificate = rendered.certificate
    assert certificate.declared_deferred_paths
    expected_new_fields(oracle_value(rendered))
    for paths in ((), certificate.declared_deferred_paths + ("not-on-wire.py",)):
        wrong = replace(rendered, certificate=replace(certificate, declared_deferred_paths=paths))
        with pytest.raises(AssertionError):
            expected_new_fields(oracle_value(wrong))


def test_recorded_98_slot_wall_limits():
    snap = recorded_snapshot()
    assert len(snap.sources) == 98
    started = perf_counter()
    result = prepare_candidate(snap)
    preparation_seconds = perf_counter() - started
    assert isinstance(result, PreparedCandidate)
    assert preparation_seconds < 10
    started = perf_counter()
    delivered, events = admit_request(snap)
    admission_seconds = perf_counter() - started
    assert admission_seconds < 4
    assert delivered.result_class == "OK" and events[-1][1]["decision"] == "FULL"
    print(f"98 slots: prepare={preparation_seconds:.3f}s admission={admission_seconds:.3f}s")


def test_proof_recomputes_without_warm_proposal_cache(monkeypatch):
    import kernel_working_set_proof as proof
    from kernel_working_set_cache import trial_render
    snap = snapshot(source("a", state="DUE"))
    modes = {"a": FULL}

    @transaction
    def exercise():
        cached = trial_render(snap, modes, "plain", render_assignment)
        assert _ACTIVE.get() is not None
        original = proof.render_assignment
        calls = []

        def changed(*args):
            assert _ACTIVE.get() is None
            calls.append(True)
            rebuilt = original(*args)
            return replace(rebuilt, wire=rebuilt.wire + b" ")

        monkeypatch.setattr(proof, "render_assignment", changed)
        with pytest.raises(CertificateError, match="recomputation"):
            verify_certificate(cached.wire, cached.certificate)
        assert calls == [True]
        assert _ACTIVE.get() is not None

    exercise()
    assert _ACTIVE.get() is None


def test_transaction_cleanup_and_nested_proof_on_failure():
    @transaction
    def fail():
        current = _ACTIVE.get()
        assert current is not None
        assert transaction(lambda: _ACTIVE.get())() is current
        assert independent(lambda: _ACTIVE.get())() is None
        assert _ACTIVE.get() is current
        raise ValueError("expected")

    with pytest.raises(ValueError, match="expected"):
        fail()
    assert _ACTIVE.get() is None


def test_fragment_serializer_preserves_json_numeric_types_and_nested_rows(monkeypatch):
    import kernel_working_set_cache as cache
    monkeypatch.setattr(cache, "MAX_MESSAGE_BYTES", 200)
    snap = snapshot()

    @transaction
    def exercise():
        for value in (True, 1, -0.0, 0.0, 1.0, None, '" λ \\ \n', "x" * 1000):
            body = {"model": "local", "messages": [{"role": "user", "content": "text", "value": value},
                    {"role": "assistant", "tool_calls": [{"id": "nested"}]}]}
            assert cache.wire_bytes(body, snap, "plain") == json.dumps(body).encode()
            assert cache._ACTIVE.get().message_bytes <= 200

    exercise()


def test_render_cache_byte_eviction_changes_only_work(monkeypatch):
    import kernel_working_set_cache as cache
    monkeypatch.setattr(cache, "MAX_RENDER_BYTES", 1)
    snap = snapshot(source("a", state="DUE"))

    @transaction
    def exercise():
        first = cache.trial_render(snap, {"a": FULL}, "plain", render_assignment)
        second = cache.trial_render(snap, {"a": FULL}, "plain", render_assignment)
        assert first == second and first is not second
        assert not cache._ACTIVE.get().renders
        assert cache._ACTIVE.get().render_bytes == 0
        assert verify_certificate(second.wire, second.certificate)

    exercise()


def test_wire_trials_defer_witnesses_and_bind_immutable_assignment(monkeypatch):
    import kernel_working_set_render as renderer
    from kernel_working_set_allocator import DEFERRED
    snap = snapshot(source("a", 'quote " λ\n'))
    calls = []
    original = renderer.render_assignment

    def counted(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(renderer, "render_assignment", counted)

    @transaction
    def exercise():
        modes = {"a": FULL}
        preview = renderer.preview_assignment(snap, modes)
        expected = original(snap, modes)
        assert preview.wire == expected.wire and calls == []
        modes["a"] = DEFERRED
        assert renderer.materialize(preview) == expected
        assert calls == [True]
        assert renderer.materialize(preview) == expected and calls == [True]
        bad = replace(preview, wire=preview.wire + b" ", candidate=None)
        with pytest.raises(ValueError, match="trial bytes"):
            renderer.materialize(bad)

    exercise()


@pytest.mark.parametrize("changes,expected", [
    ({"protected_paths": ("a.py",)}, (FULL,)),
    ({"current_revisions": (("a.py", "sha256:" + "2" * 64),)}, (DEFERRED,)),
    ({"recovery_allowed": False}, (FULL, DEFERRED)),
    ({"recovery_owner_allowed": False}, (FULL, DEFERRED)),
    ({"recovery_schema": b'{"type":"object","additionalProperties":false}'}, (FULL,)),
])
def test_source_fragment_cache_binds_recovery_and_protection(changes, expected):
    original = source("a")
    snap = snapshot(original)

    @transaction
    def exercise():
        assert domain(snap, original) == (FULL, DEFERRED)
        changed = replace(snap, **changes)
        assert domain(changed, original) == expected
        # A different immutable capture with the same key cannot reuse a route.
        due = replace(original, state="DUE")
        assert domain(snap, due) == (FULL,)

    exercise()
