"""How StateFrame runs a generated check that is a coroutine, one pytest child per case."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import kernel_blind_witness as blind
import kernel_witness_execution as execution
import pytest
from _timeouts import scaled

CHECK = "tests/_witness/test_W_O1.py"
PRODUCT = """import asyncio


async def add(a, b):
    await asyncio.sleep(0)
    return a - b


async def right(a, b):
    await asyncio.sleep(0)
    return a + b


async def broken():
    raise LookupError("no such row")
"""


def project(root: Path, check: str, **files: str) -> Path:
    for name, text in {"core.py": PRODUCT, CHECK: check, **files}.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def child(root: Path, node: str, *, timeout: float = 60) -> tuple[list[str], str, str, bool]:
    """Run the host's pytest child without the sandbox; the sandboxed run is covered by the whole-run tests."""
    done = subprocess.run(
        [sys.executable, "-I", "-B", "-c", execution._child_script([str(root)]), f"{CHECK}::{node}", str(root),
         execution._RESULT_PREFIX, execution.CONSTRUCTION_PREFIX],
        cwd=root, env={"PATH": os.defpath, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True, text=True, timeout=scaled(timeout), check=False)
    line = done.stdout.rstrip().rpartition("\n")[2]
    assert line.startswith(execution._RESULT_PREFIX), done.stdout + done.stderr
    selected, outcome, observation, *facts = json.loads(line[len(execution._RESULT_PREFIX):])
    assert facts in ([], [{"coroutine": True}])
    return selected, outcome, observation, bool(facts)


@pytest.mark.parametrize(("body", "outcome", "shown"), [
    ("assert await core.right(2, 3) == 5", "pass", "passed"),
    ("assert await core.add(2, 3) == 5", "product_red", "assert -1 == 5"),
    ("await core.broken()", "product_red", "LookupError: no such row [core.py:15 in broken]"),
    ("undefined_name", "setup_error", "construction: NameError"),
    ("import pytest; pytest.skip('later')", "setup_error", "did not complete"),
], ids=["right", "wrong", "product-raises", "check-is-broken", "skipped"])
def test_a_coroutine_check_gives_the_result_of_the_same_sync_check(tmp_path, body, outcome, shown):
    project(tmp_path, f"import asyncio, core\nasync def test_a():\n    {body}\n"
                      f"def test_s():\n    async def main():\n        {body}\n    asyncio.run(main())\n")
    _, seen, text, coroutine = child(tmp_path, "test_a")
    assert (seen, coroutine) == (outcome, True) and shown in text
    _, sync, sync_text, sync_coroutine = child(tmp_path, "test_s")
    assert (sync, sync_text, sync_coroutine) == (outcome, text, False)


def test_methods_and_parameters(tmp_path):
    project(tmp_path, "import core, pytest\n@pytest.mark.parametrize('n', [1, 2])\nasync def test_p(n):\n"
                      "    assert await core.right(n, 1) == 2\n"
                      "class TestIt:\n    async def test_m(self):\n        assert await core.right(1, 1) == 2\n")
    selected, _, _, coroutine = child(tmp_path, "test_p")
    assert selected == [f"{CHECK}::test_p[1]", f"{CHECK}::test_p[2]"] and not coroutine
    assert child(tmp_path, "test_p[1]")[1] == "pass" and child(tmp_path, "test_p[2]")[1] == "product_red"
    assert child(tmp_path, "TestIt::test_m")[1::2] == ("pass", True)


def test_a_coroutine_method_of_a_plain_testcase_runs(tmp_path):
    """unittest never awaits it, so the check passed without running."""
    project(tmp_path, "import core, unittest\nclass TestPlain(unittest.TestCase):\n    async def test_x(self):\n"
                      "        self.assertEqual(await core.add(1, 1), 2)\n"
                      "class TestOwn(unittest.IsolatedAsyncioTestCase):\n    async def test_x(self):\n"
                      "        self.assertEqual(await core.add(1, 1), 2)\n")
    assert child(tmp_path, "TestPlain::test_x")[1::2] == ("product_red", True)
    assert child(tmp_path, "TestOwn::test_x")[1::2] == ("product_red", False)


def test_a_returned_value_is_treated_as_for_a_sync_check(tmp_path):
    project(tmp_path, "async def test_a():\n    return 3\ndef test_s():\n    return 3\n")
    assert child(tmp_path, "test_a")[1:3] == child(tmp_path, "test_s")[1:3]


def test_tasks_left_running_are_cancelled_and_do_not_change_the_result(tmp_path):
    project(tmp_path, "import asyncio, pathlib\nasync def forever():\n    try:\n        await asyncio.sleep(9999)\n"
                      "    finally:\n        pathlib.Path('cancelled').touch()\n"
                      "async def test_a():\n    asyncio.create_task(forever())\n    await asyncio.sleep(0)\n")
    assert child(tmp_path, "test_a")[1] == "pass" and (tmp_path / "cancelled").exists()


CONFTEST = """import contextvars, pathlib, pytest
import core
tenant = contextvars.ContextVar('tenant')

class Table:
    async def fetch(self):
        return await core.right(1, 1)

@pytest.fixture
async def base():
    return Table()

@pytest.fixture
async def table(base, tmp_path):
    tenant.set('blue')
    yield base
    await core.right(1, 1)
    pathlib.Path('closed').touch()

@pytest.fixture(scope='session')
async def shared():
    return 7
"""


def test_async_fixtures_share_the_loop_and_the_context_of_the_check(tmp_path):
    project(tmp_path, "import pytest\nfrom conftest import tenant\nasync def test_a(table, shared):\n"
                      "    assert (await table.fetch(), shared, tenant.get()) == (2, 7, 'blue')\n"
                      "class TestIt:\n    size = 4\n    @pytest.fixture\n    async def own(self):\n"
                      "        self.seen = self.size\n        return self.size\n"
                      "    async def test_m(self, own):\n        assert own == self.seen == 4\n",
            **{"conftest.py": CONFTEST})
    assert child(tmp_path, "test_a")[1::2] == ("pass", True), child(tmp_path, "test_a")
    assert (tmp_path / "closed").exists()
    assert child(tmp_path, "TestIt::test_m")[1] == "pass"


def test_strict_markers_accept_the_usual_async_markers(tmp_path):
    project(tmp_path, "import pytest\n@pytest.mark.asyncio\nasync def test_a():\n    pass\n",
            **{"pytest.ini": "[pytest]\naddopts = --strict-markers\nfilterwarnings = error\n"})
    assert child(tmp_path, "test_a")[1::2] == ("pass", True)


CLAIMING = """import asyncio, functools, inspect, pathlib, pytest

def owns(item):
    return MODE == 'auto' or item.get_closest_marker('asyncio')

@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    if inspect.iscoroutinefunction(pyfuncitem.obj) and owns(pyfuncitem):
        pathlib.Path('claimed').touch()
        asyncio.run(pyfuncitem.obj())
        return True
"""


@pytest.mark.parametrize(("mode", "marked", "claimed"), [
    ("auto", False, True), ("auto", True, True), ("strict", True, True), ("strict", False, False)])
def test_a_plugin_that_runs_the_check_keeps_it(tmp_path, mode, marked, claimed):
    """The stand-in works like the known plugins: it runs all coroutine tests, or only marked ones."""
    mark = "@pytest.mark.asyncio\n" if marked else ""
    project(tmp_path, f"import core, pytest\n{mark}async def test_a():\n    assert await core.add(1, 1) == 2\n",
            **{"conftest.py": f"MODE = {mode!r}\n{CLAIMING}"})
    assert child(tmp_path, "test_a")[1::2] == ("product_red", not claimed)
    assert (tmp_path / "claimed").exists() is claimed


def test_a_fixture_another_plugin_may_own_is_left_alone(tmp_path):
    project(tmp_path, "import pytest\n@pytest.fixture\nasync def value():\n    return 1\n"
                      "async def test_a(value):\n    assert value == 1\n",
            **{"conftest.py": f"MODE = 'strict'\n{CLAIMING}"})
    assert child(tmp_path, "test_a")[1::2] == ("setup_error", False)


@pytest.mark.parametrize("where", ["at-import", "during-the-check"])
def test_a_trio_project_is_not_touched(tmp_path, where):
    load = "import trio\n" if where == "at-import" else ""
    project(tmp_path, f"{load}async def test_a():\n    import trio\n    assert False\n", **{"trio.py": ""})
    _, outcome, text, coroutine = child(tmp_path, "test_a")
    assert (outcome, coroutine) == ("setup_error", False) and "plugin" in text


def test_only_the_generated_check_file_is_touched(tmp_path):
    """The legacy command, with a project test next to the check in one pytest process."""
    project(tmp_path, "async def test_a():\n    pass\n",
            **{"tests/test_own.py": "async def test_own():\n    pass\n"})
    command = blind._witness_pytest_command(sys.executable, {"PYTHONPATH": str(tmp_path)}, "out.xml", CHECK)
    command[-1:] = ["tests/test_own.py", CHECK]
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=scaled(60), check=False,
                          env={"PATH": os.defpath, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"})
    assert "1 failed, 1 passed" in done.stdout and "tests/test_own.py::test_own" in done.stdout, done.stdout
    cases, error = blind._witness_junit_cases(tmp_path, "out.xml")
    assert error is None
    assert {case.get("name"): blind.ran_as_coroutine(case) for case in cases} == {"test_a": True, "test_own": False}


@pytest.mark.parametrize("named", [True, False])
def test_the_test_tool_runs_a_named_generated_check(tmp_path, named):
    from kernel_test_run_spans import profiled_pytest_command

    project(tmp_path, "import core\nasync def test_a():\n    assert await core.right(1, 1) == 2\n")
    command = profiled_pytest_command([sys.executable, "-m", "pytest", "-q", CHECK], "run-1",
                                      generated_checks=[CHECK] if named else [])
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=scaled(60), check=False,
                          env={"PATH": os.defpath, "PYTHONPATH": str(tmp_path), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"})
    assert ("1 passed" if named else "1 failed") in done.stdout, done.stdout + done.stderr


@pytest.mark.host_sandbox
def test_a_hanging_coroutine_has_the_time_limit_result_of_a_sync_check(tmp_path):
    project(tmp_path, "import asyncio, time\nasync def test_a():\n    await asyncio.sleep(9999)\n"
                      "def test_s():\n    time.sleep(9999)\n")
    revision = execution._tree_revision(tmp_path)
    results = [execution._execute_selector(tmp_path, f"{CHECK}::{node}", "O1", revision, None, scaled(6))
               for node in ("test_a", "test_s")]
    assert results[0] == results[1] == ((), "setup_error", "TimeoutError: pytest node exceeded its time limit")


# --- what a failing coroutine check may and may not do ---------------------------------------------

def red(ident: str, *, coroutine: bool) -> execution.WitnessVerdict:
    return execution._verdict(ident, f"tests/_witness/test_W_{ident}.py::test_{ident}", "sha256:r", "product_red",
                              "AssertionError: assert 1 == 2", coroutine=coroutine)


@pytest.fixture
def rail(monkeypatch):
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "on")
    for name in ("STATEFRAME_DECOMP_ATOMS", "STATEFRAME_TESTMAKER"):
        monkeypatch.setenv(name, "off")

    def build(*verdicts):
        records = {row.obligation_id: {"path": row.node_id.partition("::")[0], "sha256": "a" * 64,
                                       "status": "authored"} for row in verdicts}
        return {"blind_witnesses": records, "witness_execution": {
            "revision": "sha256:r", "delivered": {}, "receipts": [execution._receipt_fields(row) for row in verdicts]}}
    return build


def test_a_failing_coroutine_check_is_scheduled_for_the_model_and_does_not_hold_done(rail):
    own, sync = red("O1", coroutine=True), red("O2", coroutine=False)
    state = rail(own, sync)
    assert execution.current_verdicts(state) == (own, sync)
    assert execution.scheduled_product_reds(state) == (own, sync)
    assert execution.open_product_reds(state) == execution.pending_product_reds(state) == (sync,)
    assert blind.witness_gate(state, execution.current_verdicts(state))[1] == ("O2",)
    assert blind.witness_status(state, execution.current_verdicts(state)) == {"O1": "reported", "O2": "red"}
    execution.mark_delivered(state, [own], "request-1")
    assert execution.pending_product_reds(state, scheduled=True) == (sync,)


def test_one_sync_failure_of_a_mixed_check_still_holds_done(rail):
    state = rail(red("O1", coroutine=True), execution._verdict(
        "O1", "tests/_witness/test_W_O1.py::test_O1_sync", "sha256:r", "product_red", "AssertionError"))
    assert blind.witness_gate(state, execution.current_verdicts(state))[1] == ("O1",)


def test_a_coroutine_check_that_waits_for_its_turn_does_not_hold_done(rail):
    state = rail(red("O1", coroutine=True), red("O2", coroutine=False))
    state["witness_execution"]["revision"] = "sha256:newer"
    assert blind.witness_gate(state, execution.current_verdicts(state))[1] == ("O2",)


def test_the_message_says_that_the_check_may_be_wrong():
    from kernel_first_green_disclosure import _clause_red_block, _render_witness_red

    runtime = SimpleNamespace(_blind_witness_state=None)
    pairs = [(row, _render_witness_red(execution, runtime, row))
             for row in (red("O1", coroutine=True), red("O2", coroutine=False))]
    note = "the check itself may be wrong"
    assert note in pairs[0][1] and note not in pairs[1][1]
    assert note in _clause_red_block(pairs, compact=True) and note not in _clause_red_block(pairs[1:], compact=True)


def test_sync_receipts_keep_their_fields():
    assert "coroutine" not in execution._receipt_fields(red("O1", coroutine=False))
    row = red("O1", coroutine=True)
    assert execution.WitnessVerdict(**execution._receipt_fields(row)) == row
