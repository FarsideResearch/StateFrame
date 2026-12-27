"""Compact purposes and adjuncts keep the same meaning after a module rename."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from joined_row_fixture import production_joined_row
from kernel_done_is_submit_authority import request_submission, submit_partial_at_limit
from kernel_spec_obligations import applicable
from stateframe.engine.probes.react_repair import _bind_partial_done_coverage

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "parallel_fixes"
FIRST = "pricing/tax.py"
ORIGINAL_OWNER = "pricing/checkout.py"


@pytest.mark.parametrize("owner", [ORIGINAL_OWNER, "pricing/receipt.py"])
@pytest.mark.parametrize(("purpose", "notice"), [
    ("include tax", True),
    ("preserve input order", True),
    ("reject the empty total", True),
    ("return 2", True),
    ("include tax at checkout", False),
    ("include tax at receipt", False),
    ("return the total with confirmation", False),
    ("return with consent", False),
    ("return 2 by agreement", False),
    ("return 2 under review", False),
    ("return 2 at discretion", False),
])
def test_purpose_has_the_same_finish_behavior_after_a_module_rename(tmp_path, monkeypatch, owner, purpose, notice):
    monkeypatch.setenv("STATEFRAME_GREEN_PARTIAL_DONE", "on")
    parent, worker = tmp_path / "parent", tmp_path / "worker"
    sources = {path.relative_to(EXAMPLE).as_posix(): path.read_text(encoding="utf-8")
               for path in (EXAMPLE / "pricing").glob("*.py")}
    original = sources.pop(ORIGINAL_OWNER)
    sources[owner] = original
    for root in (parent, worker):
        for path, source in sources.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            changed = root == worker and path == owner
            target.write_text(source + ("\n# edited\n" if changed else ""), encoding="utf-8")
    authority = {"editable_paths": sorted(sources)}
    runtime = SimpleNamespace(edit_contract={"edit_authority": authority})
    fileset = SimpleNamespace(parent=sources, public_tests={})
    brief = f"Update {FIRST} and update total_with_tax to {purpose}."
    row = production_joined_row(parent, brief)
    _bind_partial_done_coverage(runtime, worker, parent, fileset, row)

    assert authority == {"editable_paths": sorted(sources)}
    assert not applicable(
        brief, product_paths=tuple(sources), check_paths=("tests/test_checkout.py",), runner_kind="pytest",
    )
    first = request_submission(runtime, source="model", settled_mutations=())
    assert first.notice is notice and first.accepted is not notice
    assert [change.path for change in first.coverage.outstanding] == ([FIRST] if notice else [])
    if notice:
        retry = request_submission(runtime, source="model", settled_mutations=())
        assert retry.accepted and not retry.notice and retry.coverage == first.coverage
    else:
        assert not submit_partial_at_limit(runtime, reason="sandbox_deadline")
