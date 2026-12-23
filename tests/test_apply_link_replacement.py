"""A tracked file the agent swaps for a link must not cost the user that file.

The apply step reads "no regular file here" as a deletion, so the protection is that a link effect
is refused before it can reach the copy that gets applied.
"""
from __future__ import annotations

import pytest

from stateframe.engine import kernel_effects


@pytest.mark.parametrize("kind", ["symlink", "other"])
def test_an_effect_that_turns_a_tracked_file_into_a_link_is_refused(kind):
    policy = kernel_effects.WorkspaceEffectPolicy(
        protected=lambda _path: False, edit_scope=None, new_file_allowed=lambda _path: True)
    before = kernel_effects.Entry("file", 0o644, "0" * 64, 1)
    after = kernel_effects.Entry(kind, 0o777, "1" * 64, 1)
    effect = kernel_effects.classify_effect("app.py", before, after)
    assert policy.authorize(effect) == (False, "symlinks, hardlinks, and special files are not allowed")
