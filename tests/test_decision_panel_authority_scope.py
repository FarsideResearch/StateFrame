"""The decision-panel authority tuple must stay canonical JSON when a context scope is bound."""

from __future__ import annotations

from types import SimpleNamespace

from kernel_context_scope import ContextScope
from kernel_stateframe_runtime import StateFrameRuntime
from kernel_turn_panel_store import canonical


def _runtime(scope: object) -> SimpleNamespace:
    return SimpleNamespace(
        owner=SimpleNamespace(sha="abc", root="/repo", workspace_revision=3, current_step=2),
        journal=SimpleNamespace(config_hash="cfg", manifest={"environment_revision": "env"}),
        context_scope=scope,
    )


def test_bound_scope_projects_to_stable_text_in_panel_authority():
    # STATEFRAME_TURN_PANELS with a bound scope stopped the engine before its first request:
    # "Object of type ContextScope is not JSON serializable" (test_minimal_launch_cold prefix-2..7).
    scope = ContextScope(None, SimpleNamespace(grant_id="grant-1"))
    authority = StateFrameRuntime._decision_panel_authority(_runtime(scope))
    assert canonical(authority)
    assert authority[2] == str(scope)
    again = StateFrameRuntime._decision_panel_authority(
        _runtime(ContextScope(None, SimpleNamespace(grant_id="grant-1"))))
    assert again == authority


def test_unbound_scope_keeps_none_in_panel_authority():
    authority = StateFrameRuntime._decision_panel_authority(_runtime(None))
    assert authority[2] is None
    assert canonical(authority)
