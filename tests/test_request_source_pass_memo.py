"""Source passes of one request share import lookups and stay byte-identical.

The reference for every comparison is the same prepare with the pass memo
removed (``pass_memo=None`` is the original code path), or, for the final
delivery proof, the original header scan pinned below as source text.
"""

from __future__ import annotations

import __future__
import copy
import inspect
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

import capability_request_preflight as preflight
import kernel_request_budget as budget
import kernel_request_evidence_closure as closure
import kernel_request_source_window as window
from kernel_stateframe_framefit5 import PRODUCT_MODE, _serialize_state_message
from kernel_stateframe_runtime import StateFrameRuntime

PROFILES = Path(__file__).resolve().parents[1] / "src" / "stateframe" / "profiles"


def _profile(monkeypatch, name):
    switches = json.loads((PROFILES / f"{name}.json").read_text())["switches"]
    for key, value in switches.items():
        monkeypatch.setenv(key, str(value))


def _fixture(root, count=12):
    """A target importing every other declared module, each with a helper."""
    (root / "pkg").mkdir(parents=True, exist_ok=True)
    paths = tuple(f"pkg/module_{index:03}.py" for index in range(count))
    sources = {}
    for index, path in enumerate(paths):
        imports = ("".join(f"from pkg import module_{other:03}\n" for other in range(1, count))
                   + "import optional_provider\n") if index == 0 else ""
        sources[path] = (imports + "# padding for a realistic module body\n" * 120
                         + f"def repair_case():\n    return {index}\n"
                         + (f"def helper_{index}():\n    return repair_case()\n" if index else ""))
        (root / path).write_text(sources[path])
    ticket = "Fix repair_case() so it returns the expected value in " + paths[0] + "."
    events = []
    runtime = StateFrameRuntime.__new__(StateFrameRuntime)
    runtime.owner = SimpleNamespace(root=root, fn="repair_case", task_row={
        "editable_paths": paths, "problem_statement": ticket,
    })
    runtime.target = root / paths[0]
    runtime.stateframe_framefit_mode = "on"
    runtime.stateframe_f4_mode = "off"
    runtime.frame_ceiling = 33_344
    runtime.workspace_scope = "pass-memo-fixture"
    runtime.journal = SimpleNamespace(emit=lambda kind, **row: events.append((kind, copy.deepcopy(row))))
    messages = [
        {"role": "system", "content": "Use exact source evidence."},
        {"role": "user", "content": ticket},
        {"role": "user", "content": _serialize_state_message(
            {"state": {"framefit5": {"mode": PRODUCT_MODE, "action_ledger": {}}}})},
        {"role": "user", "content": f"[Current source: {paths[0]}]\n{sources[paths[0]]}"},
    ]
    tools = [{"type": "function", "function": {
        "name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    }}]
    return runtime, messages, tools, events, paths


def _one_token(_text):
    # One shared callable: the meter's tokenizer identity names the object.
    return [1]


def _prepare(runtime, messages, tools):
    capture = SimpleNamespace(journal=runtime.journal, request_id="pass-memo", step=2)
    wire_messages, wire_tools = budget.apply_runtime_budget(
        runtime, capture, copy.deepcopy(messages), copy.deepcopy(tools),
        tokenizer=_one_token,
    )
    assert not getattr(capture, "request_budget_unavailable", None)
    return {"messages": wire_messages, "tools": wire_tools}, capture


def _wire(body):
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


_TIMING = re.compile(r"latency|elapsed|_ms$|_seconds$")


def _untimed(value):
    """Drop wall-clock measurements; every other journal byte must match."""
    if isinstance(value, dict):
        return {key: _untimed(item) for key, item in value.items()
                if not (isinstance(key, str) and _TIMING.search(key))}
    if isinstance(value, (list, tuple)):
        return type(value)(_untimed(item) for item in value)
    return value


def _outcome(wire, capture, events):
    return (
        _wire(wire), copy.deepcopy(capture.request_source_final_delivery),
        copy.deepcopy(capture.request_budget_final_wire),
        [(kind, _untimed(row)) for kind, row in events],
    )


class _Run:
    """One mode (memo or reference) of a scripted sequence of prepares."""

    def __init__(self, patch, *, memo):
        self.memo = memo
        self.passes = 0
        self.memos = []
        real_bind = preflight.bound_runtime_sources
        self.before_pass = lambda _number, _options: None

        def bind(content, current, **options):
            self.passes += 1
            if not self.memo:
                options.pop("pass_memo", None)
            elif options.get("pass_memo") is not None and (
                    not self.memos or self.memos[-1] is not options["pass_memo"]):
                self.memos.append(options["pass_memo"])
            self.before_pass(self.passes, options)
            return real_bind(content, current, **options)

        patch.setattr(preflight, "bound_runtime_sources", bind)


def _sequence(tmp_path, monkeypatch, *, memo, profile="hosted", count=12, fallback=False,
              between=None, during=None, prepares=2):
    from kernel_request_diet import RequestDietDeferred
    import kernel_request_diet as diet

    runtime, messages, tools, events, paths = _fixture(tmp_path / ("memo" if memo else "ref"), count)
    outcomes = []
    with monkeypatch.context() as patch:
        _profile(patch, profile)
        run = _Run(patch, memo=memo)
        if during is not None:
            run.before_pass = lambda number, options: during(number, options, runtime, patch)
        if fallback:
            real_apply = diet.apply_diet
            raised = set()

            def apply(*args, **kwargs):
                key = len(outcomes)
                if key not in raised:
                    raised.add(key)
                    raise RequestDietDeferred({"reason": "fixture requests hard-budget recovery"})
                return real_apply(*args, **kwargs)

            patch.setattr(diet, "apply_diet", apply)
        for turn in range(prepares):
            if turn and between is not None:
                between(runtime)
            events.clear()
            wire, capture = _prepare(runtime, messages, tools)
            outcomes.append(_outcome(wire, capture, list(events)))
    return outcomes, run


def _assert_same(reference, actual):
    assert len(reference) == len(actual)
    for expected, got in zip(reference, actual):
        assert got[0] == expected[0]
        assert got[1] == expected[1]
        assert got[2] == expected[2]
        assert [kind for kind, _ in got[3]] == [kind for kind, _ in expected[3]]
        closures = [row for kind, row in got[3] if kind == "request_source_closure"]
        assert closures == [row for kind, row in expected[3] if kind == "request_source_closure"]
        drift = [(kind, sorted(key for key in set(row) | set(other) if row.get(key) != other.get(key)))
                 for (kind, row), (_, other) in zip(got[3], expected[3]) if row != other]
        assert not drift


@pytest.mark.parametrize("profile", ["hosted", "r2hc3"])
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("count", [5, 30])
def test_multi_pass_prepares_match_reference(tmp_path, monkeypatch, profile, fallback, count):
    reference, _ = _sequence(tmp_path, monkeypatch, memo=False, profile=profile,
                             count=count, fallback=fallback, prepares=3)
    actual, run = _sequence(tmp_path, monkeypatch, memo=True, profile=profile,
                            count=count, fallback=fallback, prepares=3)
    _assert_same(reference, actual)
    passes = [row for kind, row in actual[-1][3] if kind == "request_source_closure"]
    assert len(passes) == (4 if fallback else 3)
    # Each prepare gets its own memo, and later passes answer from it.
    assert len(run.memos) == 3 and len({id(memo) for memo in run.memos}) == 3
    assert all(memo.hits > 0 for memo in run.memos[1:]), [m.hits for m in run.memos]


def _rewrite(path, text, *, keep_stat):
    old = path.stat()
    path.write_text(text)
    if keep_stat:
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
        assert path.stat().st_size == old.st_size and path.stat().st_mtime_ns == old.st_mtime_ns


def _between_turns(kind):
    def mutate(runtime):
        root = runtime.owner.root
        dependency = root / "pkg" / "module_003.py"
        if kind == "dependency content":
            dependency.write_text(dependency.read_text() + "def added():\n    return 1\n")
        if kind == "same size and mtime":
            text = dependency.read_text()
            _rewrite(dependency, text.replace("return 3", "return 8"), keep_stat=True)
        if kind == "same size and mtime import":
            # The import line changes the resolved dependency set, not its size.
            text = dependency.read_text()
            _rewrite(dependency, "import optional_provider\n" + text[len("import optional_provider\n"):],
                     keep_stat=True)
        if kind == "candidate created":
            (root / "optional_provider.py").write_text("VALUE = 1\n")
        if kind == "candidate deleted":
            (root / "pkg" / "module_004.py").unlink()
        if kind == "target same size and mtime":
            text = runtime.target.read_text()
            _rewrite(runtime.target, text.replace("return 0", "return 7"), keep_stat=True)
    return mutate


@pytest.mark.parametrize("kind", [
    "dependency content", "same size and mtime", "same size and mtime import",
    "candidate created", "candidate deleted", "target same size and mtime",
])
def test_changes_between_turns_are_reread(tmp_path, monkeypatch, kind):
    reads = Counter()
    real_read = closure.read_product_source_text

    def counted(path):
        reads[Path(path).name] += 1
        return real_read(path)

    monkeypatch.setattr(closure, "read_product_source_text", counted)
    reference, _ = _sequence(tmp_path, monkeypatch, memo=False, between=_between_turns(kind))
    reference_reads = dict(reads)
    reads.clear()
    actual, _ = _sequence(tmp_path, monkeypatch, memo=True, between=_between_turns(kind))
    _assert_same(reference, actual)
    assert dict(reads) == reference_reads  # Every file is still read and digested.
    first, second = (
        [row for kind_, row in outcome[3] if kind_ == "request_source_closure"][0]["closure"]
        for outcome in actual
    )
    if kind in {"dependency content", "same size and mtime"}:
        assert first["revisions"]["pkg/module_003.py"] != second["revisions"]["pkg/module_003.py"]
    if kind == "target same size and mtime":
        assert first["revisions"]["pkg/module_000.py"] != second["revisions"]["pkg/module_000.py"]


def _between_passes(kind):
    def mutate(number, options, runtime, patch):
        if number != 5:  # second pass of the second prepare
            return
        root = runtime.owner.root
        dependency = root / "pkg" / "module_002.py"
        if kind == "dependency same size and mtime":
            _rewrite(dependency, dependency.read_text().replace("return 2", "return 9"), keep_stat=True)
        if kind == "target same size and mtime":
            _rewrite(runtime.target, runtime.target.read_text().replace("return 0", "return 9"),
                     keep_stat=True)
        if kind == "negative dependency":
            (root / "optional_provider.py").write_text("VALUE = 1\n")
        if kind == "candidate becomes directory":
            (root / "pkg" / "module_005.py").unlink()
            (root / "pkg" / "module_005.py").mkdir()
        if kind == "symlinked candidate":
            (root / "optional_provider.py").symlink_to(root / "pkg" / "module_001.py")
        if kind == "resolver":
            (root / "optional_provider.local").write_text("VALUE = 1\n")
            patch.setattr(closure, "_SOURCE_EXTENSIONS", (*closure._SOURCE_EXTENSIONS, ".local"))
        if kind == "cap":
            options["max_request_bytes"] = 9_000
        if kind == "schema":
            options["tools"][0]["function"]["description"] = "schema details " * 4500
    return mutate


@pytest.mark.parametrize("kind", [
    "dependency same size and mtime", "target same size and mtime", "negative dependency",
    "candidate becomes directory", "symlinked candidate", "resolver", "cap", "schema",
])
def test_changes_between_passes_match_reference(tmp_path, monkeypatch, kind):
    reference, _ = _sequence(tmp_path, monkeypatch, memo=False, during=_between_passes(kind))
    actual, _ = _sequence(tmp_path, monkeypatch, memo=True, during=_between_passes(kind))
    _assert_same(reference, actual)


def test_later_passes_skip_dependency_resolution(tmp_path, monkeypatch):
    calls = []
    reads = []
    real_candidates = closure._dependency_candidates
    real_read = closure.read_product_source_text

    def candidates(*args, **kwargs):
        calls.append(args[1])
        return real_candidates(*args, **kwargs)

    def read(path):
        reads.append(Path(path).name)
        return real_read(path)

    monkeypatch.setattr(closure, "_dependency_candidates", candidates)
    monkeypatch.setattr(closure, "read_product_source_text", read)
    per_pass = {}

    def mark(number, _options, _runtime, _patch):
        per_pass[number] = (len(calls), len(reads))

    runtime_state = {}

    def first_turn_done(runtime):
        runtime_state["revisions"] = dict(runtime._request_source_closure["revisions"])

    _sequence(tmp_path, monkeypatch, memo=True, count=12, during=mark, between=first_turn_done)
    revisions = runtime_state["revisions"]
    # Passes 4-6 are the second prepare: pass 4 validates the cached closure
    # (one resolution per revision path), passes 5 and 6 resolve nothing.
    resolutions = [per_pass[n + 1][0] - per_pass[n][0] for n in (4, 5)]
    assert per_pass[5][0] - per_pass[4][0] == len(revisions), (per_pass, revisions)
    assert resolutions[1] == 0, per_pass
    final_calls = len(calls)
    assert final_calls - per_pass[6][0] == 0, per_pass

    # The reference resolves every revision path in every pass.
    calls.clear()
    reads.clear()
    per_pass.clear()
    _sequence(tmp_path, monkeypatch, memo=False, count=12, during=mark)
    assert per_pass[6][0] - per_pass[5][0] == len(revisions)
    assert len(calls) - per_pass[6][0] == len(revisions)


def test_benchmark_counts_lookups_by_source_count(tmp_path, monkeypatch):
    """Not a timing gate: prints the shared lookup counts for 5, 30 and 100 sources."""
    rows = []
    for count in (5, 30, 100):
        started = time.perf_counter()
        outcomes, run = _sequence(tmp_path / str(count), monkeypatch, memo=True, count=count)
        rows.append((count, round(time.perf_counter() - started, 3),
                     [(memo.hits, memo.misses) for memo in run.memos]))
        assert run.memos[-1].hits >= run.memos[-1].misses > 0
    print(rows)


# --- SourcePassMemo and its witness ------------------------------------------------------


def _tree(tmp_path):
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "dep.py").write_text("VALUE = 1\n")
    source = "import pkg.dep\nimport missing_mod\n"
    (root / "main.py").write_text(source)
    return root, source


def _lookup(memo, root, source):
    return memo.dependency_candidates(root, "main.py", source, closure.language_adapter_for("main.py"))


def test_memo_reuses_only_unchanged_lookups(tmp_path):
    root, source = _tree(tmp_path)
    memo = window.SourcePassMemo()
    first = _lookup(memo, root, source)
    assert first == closure._dependency_candidates(
        root, "main.py", source, closure.language_adapter_for("main.py")) == ("pkg/dep.py",)
    assert isinstance(first, tuple)
    assert _lookup(memo, root, source) is first and memo.hits == 1

    (root / "missing_mod.py").write_text("X = 1\n")  # a negative lookup becomes positive
    created = _lookup(memo, root, source)
    assert created != first and "missing_mod.py" in created and memo.misses == 2

    (root / "missing_mod.py").unlink()
    assert _lookup(memo, root, source) == first and memo.misses == 3

    changed = source + "import pkg.other\n"
    (root / "pkg" / "other.py").write_text("Y = 1\n")
    assert "pkg/other.py" in _lookup(memo, root, changed)  # source text is part of the key


def test_memo_replaced_entries_and_symlinks(tmp_path):
    root, source = _tree(tmp_path)
    memo = window.SourcePassMemo()
    first = _lookup(memo, root, source)
    dependency = root / "pkg" / "dep.py"
    dependency.unlink()
    dependency.mkdir()
    assert _lookup(memo, root, source) == closure._dependency_candidates(
        root, "main.py", source, closure.language_adapter_for("main.py")) != first
    dependency.rmdir()
    (root / "elsewhere.py").write_text("VALUE = 2\n")
    dependency.symlink_to(root / "elsewhere.py")
    linked = _lookup(memo, root, source)
    misses = memo.misses
    assert _lookup(memo, root, source) == linked and memo.misses == misses + 1  # never reused


def test_memo_resolver_key_and_passthrough(tmp_path, monkeypatch):
    root, source = _tree(tmp_path)
    memo = window.SourcePassMemo()
    _lookup(memo, root, source)
    (root / "missing_mod.local").write_text("X = 1\n")
    monkeypatch.setattr(closure, "_SOURCE_EXTENSIONS", (*closure._SOURCE_EXTENSIONS, ".local"))
    assert "missing_mod.local" in _lookup(memo, root, source)
    observed = []
    before = len(memo._candidates)
    memo.dependency_candidates(root, "main.py", source, closure.language_adapter_for("main.py"),
                               observe_path=observed.append)
    assert observed and len(memo._candidates) == before  # outer witnesses are never cached


def test_memo_errors_are_not_cached_and_size_is_bounded(tmp_path, monkeypatch):
    root, source = _tree(tmp_path)
    memo = window.SourcePassMemo()
    real = closure._dependency_candidates
    failures = iter([ValueError("boom")])

    def flaky(*args, **kwargs):
        error = next(failures, None)
        if error is not None:
            raise error
        return real(*args, **kwargs)

    monkeypatch.setattr(closure, "_dependency_candidates", flaky)
    with pytest.raises(ValueError, match="boom"):
        _lookup(memo, root, source)
    assert not memo._candidates
    assert _lookup(memo, root, source) == real(
        root, "main.py", source, closure.language_adapter_for("main.py"))
    monkeypatch.setattr(window.SourcePassMemo, "MAX_ENTRIES", 2)
    bounded = window.SourcePassMemo()
    for index in range(5):
        _lookup(bounded, root, source + f"# {index}\n")
    assert len(bounded._candidates) == 2


def test_witness_matches_closure_watch(tmp_path):
    root, _source = _tree(tmp_path)
    relatives = ["pkg/dep.py", "pkg/nope.py", "nope/deeper/x.py", "main.py/child", "../x",
                 "/abs.py", "~home.py", ".git/config", "pkg//dep.py", "pkg/./dep.py", ""]
    fast = window._LookupWitness(str(root.resolve()))
    slow = closure.SourceClosureWatch(root.resolve())
    for relative in relatives:
        fast.observe(relative)
        slow.observe(relative)
    slow_entries = {str(path): stamp for path, stamp in slow._entries.items()}
    assert fast._entries == slow_entries
    assert fast.current() and slow.current()
    (root / "nope").mkdir()
    assert not fast.current() and not slow.current()


# --- final delivery proof: original header scan as the frozen reference ----------------

_BUILD_START = "        if header_candidates is None:\n"
_BUILD_END = "        for path, source, header_text, header in header_candidates:\n"
_DECLARE = "    header_candidates: list[tuple[str, str, str, re.Pattern[str]]] | None = None\n"
_NEW_SCAN = """        for path, source, header_text, header in header_candidates:
            if header_text not in source_content:
                continue  # Every header match contains this literal text.
            matches = tuple(header.finditer(source_content))
"""
_OLD_SCAN = """        for raw_path, expected_revision in declared_revisions.items():
            path = str(raw_path).replace("\\\\", "/")
            source = source_map.get(path)
            if (not isinstance(source, str)
                    or source_revision(source) != str(expected_revision)):
                continue
            header = re.compile(
                rf"(?m)^\\[(?:Current|Working) source: {re.escape(path)}\\]$",
            )
            matches = tuple(header.finditer(source_content))
"""


def _reference_verify():
    """The original function: per-message revision check and header regex."""
    text = inspect.getsource(window.verify_final_source_delivery)
    assert text.count(_NEW_SCAN) == 1
    assert text.count(_DECLARE) == 1
    head, rest = text.split(_BUILD_START)
    _built, tail = rest.split(_BUILD_END)
    text = (head + _BUILD_END + tail).replace(_DECLARE, "")
    namespace = dict(vars(window))
    code = compile(text.replace(_NEW_SCAN, _OLD_SCAN), window.__file__, "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, namespace)
    return namespace["verify_final_source_delivery"]


def _delivery_cases():
    from kernel_paged_source import source_revision

    odd = "pkg/a+b[1].py"
    plain = "pkg/plain.py"
    crlf = "pkg/crlf.py"
    sources = {odd: "def f():\n    return 1\n", plain: "X = 1\nY = 2\n", crlf: "A = 1\r\nB = 2\r\n"}
    revisions = {path: source_revision(text) for path, text in sources.items()}
    plan = {
        "revisions": {**revisions, "pkg\\plain.py": revisions[plain], "pkg/stale.py": "sha256:0"},
        "source_contents": dict(sources, **{"pkg/stale.py": "stale\n"}),
        "workspace_authorization": {"scope": "s", "generation": "g"},
        "deferred_paths": [], "units": [], "paths": list(sources),
    }
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": f"[Current source: {plain}]\n{sources[plain]}"},
        {"role": "tool", "tool_call_id": "c1",
         "content": f"result\n[Working source: {odd}]\n{sources[odd]}"},
        {"role": "tool", "tool_call_id": "c2",
         "content": f"note [Current source: {plain}]\n{sources[plain]}"},
        {"role": "tool", "tool_call_id": "c3",
         "content": f"tail\n[Current source: {crlf}]\r\n{sources[crlf]}"},
        {"role": "tool", "tool_call_id": "c4",
         "content": f"tail\n[Current source: pkg/stale.py]\nstale\n"},
        {"role": "user", "content": f"x\n[Current source: {plain}]\nX = 1\nY = 2\n"
                                    f"[Current source: {odd}]\n{sources[odd]}"},
    ]
    return plan, messages, sources


@pytest.mark.parametrize("payload", ["bytes", "mapping", "none"])
def test_final_delivery_header_scan_matches_original(payload):
    reference = _reference_verify()
    plan, messages, sources = _delivery_cases()
    for variant in range(4):
        trial_messages = copy.deepcopy(messages[:len(messages) - variant])
        body = {"messages": trial_messages, "tools": []}
        value = {"bytes": json.dumps(body).encode(), "mapping": body, "none": None}[payload]
        options = {} if value is None else {"payload": value}
        expected_plan, actual_plan = copy.deepcopy(plan), copy.deepcopy(plan)
        expected = reference(expected_plan, copy.deepcopy(trial_messages),
                             sources=copy.deepcopy(sources), **options)
        actual = window.verify_final_source_delivery(
            actual_plan, copy.deepcopy(trial_messages), sources=copy.deepcopy(sources), **options)
        assert actual == expected
        assert actual_plan == expected_plan
        if variant == 0:  # the header scan really proves spans in this fixture
            assert sum(len(row.get("ranges", ())) for row in actual["paths"].values()) >= 3


def _outcome_of(function, plan, messages, **options):
    plan = copy.deepcopy(plan)
    try:
        result = function(plan, copy.deepcopy(messages), **options)
    except Exception as error:  # the type and message are part of the contract
        return ("raised", type(error), str(error)), plan
    return ("returned", result), plan


def _surrogate_plan(*, in_plan):
    from kernel_paged_source import source_revision

    clean = "X = 1\n"
    bad = "x = '\ud800'\n"
    plan = {
        "revisions": {"a.py": "sha256:0", "b.py": source_revision(clean)},
        "source_contents": {"b.py": clean},
        "workspace_authorization": {"scope": "s", "generation": "g"},
        "deferred_paths": [], "units": [], "paths": ["a.py", "b.py"],
    }
    options = {}
    if in_plan:
        plan["source_contents"]["a.py"] = bad
    else:
        options["sources"] = {"a.py": bad}
    return plan, options


_SURROGATE_MESSAGES = {
    "no-messages": [],
    "non-string-only": [{"role": "user", "content": None}, {"role": "tool", "content": ["x"]}],
    "string-message": [{"role": "user", "content": "hello"}],
    "late-string-message": [{"role": "user", "content": None},
                            {"role": "user", "content": "hello"}],
    "string-with-header": [{"role": "user", "content": "[Current source: b.py]\nX = 1\n"}],
}


@pytest.mark.parametrize("in_plan", [True, False])
@pytest.mark.parametrize("case", sorted(_SURROGATE_MESSAGES))
@pytest.mark.parametrize("payload", [False, True])
def test_unencodable_source_fails_exactly_when_the_original_does(case, in_plan, payload):
    """A lone surrogate raises at the first message with text content, not before."""
    reference = _reference_verify()
    plan, options = _surrogate_plan(in_plan=in_plan)
    messages = _SURROGATE_MESSAGES[case]
    if payload:
        options = dict(options, payload=json.dumps({"messages": messages}).encode())
    expected = _outcome_of(reference, plan, messages, **options)
    actual = _outcome_of(window.verify_final_source_delivery, plan, messages, **options)
    assert actual == expected
    if case in ("no-messages", "non-string-only"):
        assert actual[0][0] == "returned"
    else:
        assert actual[0][:2] == ("raised", UnicodeEncodeError)


def test_unencodable_source_error_follows_message_text_processing(monkeypatch):
    """The first text message is stripped before any revision is hashed."""
    import kernel_source_presentation as presentation

    reference = _reference_verify()
    plan, options = _surrogate_plan(in_plan=True)
    messages = [{"role": "user", "content": "hello"}]
    seen = []
    real = presentation.strip_callsite_census
    monkeypatch.setattr(presentation, "strip_callsite_census",
                        lambda text: seen.append(text) or real(text))
    expected = _outcome_of(reference, plan, messages, **options)
    expected_seen, seen[:] = list(seen), []
    actual = _outcome_of(window.verify_final_source_delivery, plan, messages, **options)
    assert actual == expected
    assert seen == expected_seen == ["hello"]


def test_memo_is_not_cached_when_the_filesystem_moved_during_the_lookup(tmp_path):
    """A candidate created while the resolver runs must not be remembered as absent."""
    root = tmp_path
    (root / "pkg").mkdir()
    source = "import helper\n"
    (root / "pkg" / "a.py").write_text(source)
    adapter = closure.language_adapter_for("pkg/a.py")
    memo = window.SourcePassMemo()
    real_safe, armed = closure._safe_path, [True]

    def racing_safe(base, raw, **kw):
        if armed[0] and raw == "helper.py":
            armed[0] = False
            (root / "helper.py").write_text("X = 1\n")
        return real_safe(base, raw, **kw)

    closure._safe_path = racing_safe
    try:
        first = memo.dependency_candidates(root, "pkg/a.py", source, adapter)
    finally:
        closure._safe_path = real_safe
    (root / "helper.py").unlink()
    second = memo.dependency_candidates(root, "pkg/a.py", source, adapter)
    fresh = closure._dependency_candidates(root, "pkg/a.py", source, adapter)
    assert second == fresh == ()
    assert first == ("helper.py",)
    assert memo.hits == 0
