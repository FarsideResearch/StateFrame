"""Traceback locations should rank verified calls ahead of unrelated namesakes."""
import pytest


def test_ranked_view_keeps_original_query_bounds_and_other_symbols(tmp_path):
    from stateframe.engine.detreason.knowledge import build_usage_index

    (tmp_path / "client.py").write_text("unique(target)\nobj.apply(actual)\n")
    for i in range(8):
        (tmp_path / f"peer{i}.py").write_text("obj.apply(default)\n")
    index = build_usage_index(tmp_path, confined=True)
    before = index.query("apply")
    assert all(row.path != "client.py" for row in before)
    view = index.prefer_call_site("apply", "client.py", 2, "    obj.apply(actual)", "")
    assert view.query("apply")[0].path == "client.py"
    assert view.query("apply")[1:] == before[:-1]
    assert view.count("apply") == index.count("apply") == 9
    assert view.query("unique") == index.query("unique")
    assert index.query("apply") == before


@pytest.mark.parametrize("change", ["ambiguous", "oversize", "stale", "symlink", "outside", "import"])
def test_trace_cannot_promote_unverified_or_partial_calls(tmp_path, change):
    from stateframe.engine.detreason.knowledge import build_usage_index

    target = tmp_path / "client.py"
    source = {
        "ambiguous": "apply(a) or apply(b)",
        "oversize": f"apply({'x' * 720})",
        "import": "from pkg import apply",
    }.get(change, "apply(actual)")
    target.write_text(source)
    for i in range(6):
        (tmp_path / f"other{i}.py").write_text("obj.apply(default)\n")
    index = build_usage_index(tmp_path, confined=True)
    if change == "stale":
        target.write_text("apply(changed)")
    if change == "symlink":
        target.rename(tmp_path / "moved.py")
        target.symlink_to("moved.py")
    path = "../client.py" if change == "outside" else "client.py"
    assert index.prefer_call_site("apply", path, 1, source, "") is index


@pytest.mark.parametrize(("statement", "marker"), [
    ("actual(x) if x else other.schedule(x)", ""),
    ("other.schedule(limit.sample)", " " * 26 + "^" * 12),
    ("other.schedule(limit.sample)", ""),
    ("other.schedule(*values)", ""),
    ("other.schedule(x)", " " * 11 + "^" * 5),
    ("other.schedule(x) or fallback()", ""),
])
def test_line_match_alone_does_not_promote_an_unexecuted_call(tmp_path, statement, marker):
    from stateframe.engine.detreason.knowledge import build_usage_index

    rendered = f"    return {statement}"
    (tmp_path / "client.py").write_text(f"def invoke(x):\n{rendered}\n")
    for i in range(6):
        (tmp_path / f"peer{i}.py").write_text("obj.schedule(default)\n")
    index = build_usage_index(tmp_path, confined=True)
    assert index.prefer_call_site("schedule", "client.py", 2, rendered, marker) is index


@pytest.mark.host_sandbox
@pytest.mark.parametrize("method", [False, True], ids=["function", "method"])
def test_native_failure_keeps_the_call_that_reached_the_target(tmp_path, method):
    from enginecheck import Scenario, run

    if method:
        target = "class Pool:\n    def schedule(self, delay, *, zone):\n        raise ValueError('missing zone')\n"
        imports = "from jobs.core import Pool\npool = Pool()"
        call = "pool.schedule(\n        amount,\n        zone=charge,\n    )"
        name, old, new = "schedule", "raise ValueError('missing zone')", "return delay + zone"
    else:
        target = "def round_total(amount, *, tax):\n    raise ValueError('missing rate')\n"
        imports = "from jobs.core import round_total"
        call = "round_total(\n        amount,\n        tax=charge,\n    )"
        name, old, new = "round_total", "raise ValueError('missing rate')", "return amount + tax"
    files = {
        "jobs/__init__.py": b"",
        "jobs/core.py": target.encode(),
        "jobs/client.py": f"{imports}\n\ndef invoke(amount, charge):\n    return {call}\n".encode(),
        "tests/test_client.py": b"from jobs.client import invoke\ndef test_result():\n    assert invoke(8, 2) == 10\n",
        **{f"jobs/unrelated_{i}.py": f"def f(obj):\n    return obj.{name}(0)\n".encode() for i in range(8)},
    }
    check = {"tool": "run_tests", "arguments": {"target": "tests/test_client.py"}}
    trace = run(Scenario(
        files=files,
        task=f"Fix {name} in jobs/core.py to add the two values.",
        steps=[check, {"tool": "str_replace", "arguments": {
            "path": "jobs/core.py", "old_str": old, "new_str": new,
        }}, check, {"tool": "done", "arguments": {"summary": "Added the values."}}],
        switches={"KERNEL_INTERVENTIONS": "1"},
        cli_args=("--no-run-env", "--target", "jobs/core.py"),
    ), tmp_path)
    assert trace.exit_code == 0, trace.output
    evidence = [message["content"] for message in trace.request_json[1]["messages"]
                if isinstance(message.get("content"), str) and "pytest exit 1" in message["content"]]
    assert any(call in text and "jobs/client.py:" in text for text in evidence)
