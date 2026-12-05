"""A new output and its existing companion use distinct source authority."""

from types import SimpleNamespace

import pytest
from kernel_public_localization import public_path
from kernel_request_candidate import candidate_source_plan
from kernel_request_source_window import (
    bound_runtime_sources,
    editable_product_paths,
    source_delivery_satisfied,
    source_revision,
    verify_final_source_delivery,
)


@pytest.mark.parametrize("output, materialized", [
    ("bin/report.py", False),
    ("reports/summary.md", False),
    ("reports/summary.md", True),
])
def test_new_output_binds_existing_companion_source(tmp_path, monkeypatch, output, materialized):
    monkeypatch.setenv("STATEFRAME_MUTATIONS", "off")
    companion = "pkg/worker.py"
    source = "def calculate_total():\n    return 3\n"
    (tmp_path / "pkg").mkdir()
    (tmp_path / companion).write_text(source)
    destination = tmp_path / output
    destination.parent.mkdir()
    if materialized:
        assert public_path(output) is None
        destination.write_text("A result document already exists.\n")
    ticket = f"Create {output} using calculate_total from pkg/worker.py."
    row = {
        "task_id": "create-report",
        "tier": "USER-REPO",
        "scope_source": "whole_repo",
        "scoped_edits": False,
        "files": {companion: {"parent_src": source}},
        "new_file_roots": [destination.parent.name],
        "msg": ticket,
    }
    runtime = SimpleNamespace(
        target=destination,
        owner=SimpleNamespace(root=tmp_path, task_row=row),
        _request_deferred_source_paths=(output,),
    )
    messages = [{"role": "user", "content": f"Task: {ticket}"}]
    if materialized:
        assert output in editable_product_paths(runtime)

    result = bound_runtime_sources(messages, runtime, max_request_bytes=32_000)
    plan = candidate_source_plan(SimpleNamespace(), runtime)

    assert result["closure"] is plan
    assert plan["new_output_target"] == output
    assert plan["target_path"] == ""
    assert plan["source_contents"] == {companion: source}
    assert plan["revisions"] == {companion: source_revision(source)}
    assert {unit["path"] for unit in plan["units"]} == {companion}
    assert output not in plan["deferred_paths"]
    assert destination.exists() is materialized
    receipt = verify_final_source_delivery(plan, messages, payload={"messages": messages, "tools": []})
    assert source_delivery_satisfied(receipt), receipt
