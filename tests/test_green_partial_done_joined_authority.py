"""Joined submission coverage cannot infer a protected or qualified file edit."""

from types import SimpleNamespace

import pytest
from kernel_done_is_submit_authority import request_submission, submit_partial_at_limit
from kernel_green_partial_done import compile_contract
from kernel_hook_wiring import HookWiring
from stateframe.engine.probes.react_repair import _bind_partial_done_coverage

FIRST = "config.py"
OWNER = "src/config.py"
CHANGED = "src/report.py"
DEFINITION = "hooks.json"
SCRIPT = "tooling/pinned.py"
ALIAS = "tooling/alias.py"
SOURCES = {
    FIRST: "CONFIG = {}\n",
    OWNER: "def parse_config(rows):\n    return sorted(rows)\n",
    CHANGED: "STATUS = 'waiting'\n",
    DEFINITION: "{}\n",
    SCRIPT: "MODE = 'synthetic'\n",
}


@pytest.fixture
def bind_joined(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_GREEN_PARTIAL_DONE", "on")

    def bind(first, purpose, *, protected=(), alias="", extra_sources=None):
        parent = tmp_path / "parent"
        worker = tmp_path / "worker"
        sources = (
            SOURCES
            | (extra_sources or {})
            | ({ALIAS: SOURCES[SCRIPT]} if alias else {})
        )
        for root in (parent, worker):
            for name, source in sources.items():
                field = root / name
                field.parent.mkdir(parents=True, exist_ok=True)
                if name == ALIAS and alias == "hardlink":
                    field.hardlink_to(root / SCRIPT)
                elif name == ALIAS and alias == "symlink" and root == worker:
                    field.symlink_to(root / SCRIPT)
                else:
                    field.write_text(
                        "STATUS = 'ready'\n"
                        if root == worker and name == CHANGED
                        else source,
                        encoding="utf-8",
                    )
        authority = {"editable_paths": sorted(sources)}
        runtime = SimpleNamespace(edit_contract={"edit_authority": authority})
        if protected:
            # Only the read-only path predicate is used. No hook runner is constructed.
            wiring = HookWiring.__new__(HookWiring)
            wiring.runner = SimpleNamespace(workspace=worker)
            wiring.protected_paths = frozenset(protected)
            runtime._hook_wiring = wiring
            assert wiring.protected(worker / first) is (
                first in protected or bool(alias)
            )
            assert wiring.protected(worker / OWNER) is (OWNER in protected)

        fileset = SimpleNamespace(parent=sources, public_tests={})
        task = {
            "_bridge_ordinary_brief": f"Update `{first}` and fix parse_config to {purpose}.",
            "files": sources,
            "tier": "USER-REPO",
            "scoped_edits": False,
        }
        _bind_partial_done_coverage(runtime, worker, parent, fileset, task)
        assert authority == {"editable_paths": sorted(sources)}
        return runtime

    return bind


def _assert_submission(runtime, wanted):
    first = request_submission(runtime, source="model", settled_mutations=())
    assert first.coverage is not None
    assert [change.path for change in first.coverage.outstanding] == wanted
    assert first.notice is bool(wanted)
    assert first.accepted is not bool(wanted)
    if wanted:
        retry = request_submission(runtime, source="model", settled_mutations=())
        assert retry.accepted and not retry.notice and retry.coverage == first.coverage
    else:
        assert not submit_partial_at_limit(runtime, reason="sandbox_deadline")


@pytest.mark.parametrize(
    ("path", "protected", "alias", "wanted"),
    [
        pytest.param(DEFINITION, (DEFINITION,), "", [], id="hook-definition"),
        pytest.param(DEFINITION, (), "", [DEFINITION], id="same-unhooked-definition"),
        pytest.param(SCRIPT, (SCRIPT,), "", [], id="pinned-script"),
        pytest.param(ALIAS, (SCRIPT,), "hardlink", [], id="pinned-inode-alias"),
        pytest.param(FIRST, (OWNER,), "", [], id="protected-symbol-owner"),
        pytest.param(FIRST, (SCRIPT,), "", [FIRST], id="unrelated-hook-still-eligible"),
    ],
)
def test_joined_targets_use_existing_hook_protection(
    bind_joined, path, protected, alias, wanted
):
    runtime = bind_joined(path, "preserve order", protected=protected, alias=alias)
    _assert_submission(runtime, wanted)


def test_worker_symlink_cannot_bind_a_protected_requirement(bind_joined):
    runtime = bind_joined(ALIAS, "preserve order", protected=(SCRIPT,), alias="symlink")
    assert not runtime._partial_done_coverage.contract.changes


@pytest.mark.parametrize(
    ("first", "extras"),
    [
        ("tmp/settings.py", {"tmp/settings.py": "SETTINGS = {}\n"}),
        (FIRST, {OWNER: "SETTING = 0\n", "tmp/parse.py": SOURCES[OWNER]}),
    ],
)
def test_joined_inference_requires_both_paths_in_product_capture(
    bind_joined, first, extras
):
    _assert_submission(bind_joined(first, "preserve order", extra_sources=extras), [])


@pytest.mark.parametrize(
    ("competing_source", "wanted"),
    [
        ("if READY:\n    def parse_config(rows):\n        return rows\n", []),
        ("def factory():\n    def parse_config(rows):\n        return rows\n", [FIRST]),
    ],
)
def test_conditional_module_definition_competes_but_nested_local_does_not(
    bind_joined, competing_source, wanted
):
    runtime = bind_joined(
        FIRST, "preserve order", extra_sources={FIRST: competing_source}
    )
    _assert_submission(runtime, wanted)


@pytest.mark.parametrize(
    "purpose",
    [
        "preserve order perhaps",
        "preserve order ideally",
        "preserve order possibly",
        "preserve order preferably",
        "preserve order tentatively",
        "preserve order provisionally",
        "preserve order alternatively",
        "preserve order hopefully",
        "preserve order maybe",
        "preserve perhaps order",
        "preserve ideally order",
        "preserve order with both changes requiring consent",
        "preserve order at checkout",
    ],
)
def test_purpose_that_can_qualify_joined_command_does_not_add_operation(
    bind_joined, purpose
):
    _assert_submission(bind_joined(FIRST, purpose), [])


def test_unprovable_lexical_scope_abstains(bind_joined, monkeypatch):
    def unsupported(_body):
        raise RecursionError("synthetic lexical scope limit")

    monkeypatch.setattr("kernel_stub_gate._definitions_in_scope", unsupported)
    _assert_submission(bind_joined(FIRST, "preserve order"), [])


@pytest.mark.parametrize(
    "purpose",
    [
        "preserve input order",
        "strip trailing spaces",
        "accept empty labels",
        "accept daily reports",
        "validate family names",
        "return a reply",
        "return reply",
        "return 2",
        "format server reply",
        "accept inventory supply",
        "validate word family",
        "accept supply",
        "validate family",
    ],
)
def test_positive_purpose_shapes_remain_eligible(bind_joined, purpose):
    _assert_submission(bind_joined(FIRST, purpose), [FIRST])


def test_two_explicit_file_operations_use_original_binding():
    def unexpected(*_args):
        pytest.fail("Two literal edits must not enter joined behavior inference")

    result = compile_contract(
        f"Update `{FIRST}` and update `{SCRIPT}`.",
        known_paths=tuple(SOURCES),
        independent_edit=unexpected,
    )
    assert [change.path for change in result.changes] == [FIRST, SCRIPT]
