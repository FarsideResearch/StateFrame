"""Exercise the generated test runner and its evidence filters."""

import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import kernel_testmaker_exec as runner
import pytest
from kernel_testmaker_exec import ExecResult, execute
from kernel_testmaker_exec import TestOutcome as Outcome
from kernel_testmaker_filters import InterfaceSources, label


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_path / "scratch"))
    return root


@pytest.fixture(
    params=[None, "lenient", "strict"], ids=["default", "lenient", "strict"]
)
def strict_filter(request, monkeypatch):
    if request.param is None:
        monkeypatch.delenv("STATEFRAME_TESTMAKER_FILTER", raising=False)
    else:
        monkeypatch.setenv("STATEFRAME_TESTMAKER_FILTER", request.param)
    return request.param == "strict"


def _execute(workspace, code, **kwargs):
    return execute(
        workspace, "test_generated.py", dedent(code), python=sys.executable, **kwargs
    )


def test_red_trace_keeps_deepest_product_function_across_a_callback(workspace):
    (workspace / "subject.py").write_text(dedent("""
        class Handler:
            def run(self, callback):
                callback()

        def outer(callback):
            Handler().run(callback)
    """), encoding="utf-8")
    outcome, = _execute(workspace, """
        from subject import outer

        def fail():
            assert False, "callback failure"

        def test_o1_result():
            outer(fail)
    """).tests
    assert outcome.verdict == "RED"
    assert outcome.red_group == "frame:subject.py::Handler.run"
    assert outcome.red_line.startswith("E ")
    assert "callback failure" in outcome.red_line


def test_abandoned_test_daemon_does_not_run_scratch_cleanup_at_exit(workspace):
    script = dedent("""
        import sys
        from pathlib import Path
        from threading import Event, Thread

        import kernel_execution_policy
        from kernel_testmaker_exec import execute

        entered = Event()

        def blocked(_command, root, **_kwargs):
            print(root, flush=True)
            entered.set()
            Event().wait()

        kernel_execution_policy.run_sandboxed = blocked
        thread = Thread(
            target=execute,
            args=(Path(sys.argv[1]), "test_generated.py", "def test_o1_check(): pass"),
            kwargs={"python": sys.executable},
            daemon=True,
        )
        thread.start()
        assert entered.wait(5)
        """)
    source = Path(runner.__file__).resolve()
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (source.parent, source.parents[2])))}
    result = subprocess.run(
        [sys.executable, "-c", script, str(workspace)],
        env=env, capture_output=True, text=True, timeout=10, check=True,
    )
    abandoned = Path(result.stdout.strip())
    assert abandoned.is_relative_to(workspace.parent / "scratch")
    assert (abandoned / "tests/stateframe_generated/test_generated.py").is_file()


def test_fresh_copies_use_current_files_and_honor_tmpdir(workspace):
    (workspace / "subject.py").write_text(
        "def current_value():\n    return 7\n", encoding="utf-8"
    )
    tests = workspace / "tests"
    tests.mkdir()
    (tests / "__init__.py").touch()
    (tests / "conftest.py").write_text(
        "import pytest\n\n@pytest.fixture\ndef expected():\n    return 7\n",
        encoding="utf-8",
    )
    scratch = workspace.parent / "scratch"
    result = _execute(
        workspace,
        f"""
        from pathlib import Path
        import pytest
        from subject import current_value

        def test_o1_current(expected, tmp_path):
            assert Path.cwd().is_relative_to(Path({str(scratch)!r}))
            assert tmp_path.is_relative_to(Path.cwd())
            with Path("created-by-test").open("x"):
                pass
            with pytest.raises(OSError):
                Path({str(workspace / "created-by-test")!r}).touch()
            assert current_value() == expected
    """,
    )
    assert result == ExecResult("GREEN", [Outcome("test_o1_current", 1, "GREEN")])
    assert not (workspace / "created-by-test").exists()
    assert not (tests / "stateframe_generated").exists()
    assert not list(scratch.iterdir())


def test_red_failure_and_unknown_fixture_and_skip_are_attributed(
    workspace, monkeypatch
):
    monkeypatch.delenv("STATEFRAME_TESTMAKER_FILTER", raising=False)
    result = _execute(
        workspace,
        """
        import pytest

        @pytest.fixture
        def unavailable():
            raise ValueError("fixture setup failed")

        class TestGroup:
            @pytest.mark.parametrize("value", [0, 1])
            def test_o1_parameterized(self, value):
                assert value == 0, "unexpected value"

        def test_o2_fixture(unavailable):
            pass

        @pytest.mark.skip(reason="unavailable case")
        def test_o3_skipped():
            pass
    """,
    )
    assert result.verdict == "RED"
    red, fixture, skipped = result.tests
    assert (red.name, red.obligation, red.verdict, red.exc_type) == (
        "TestGroup::test_o1_parameterized",
        1,
        "RED",
        "AssertionError",
    )
    assert "unexpected value" in red.first_failure
    assert not red.single_node
    peer = ExecResult("RED", [Outcome("test_o1_peer", 1, "RED", "AssertionError")])
    labeled = label({"a": result, "b": peer}, None, InterfaceSources("", "", set()))
    assert {test.name for test in labeled if test.kept} == {red.name, "test_o1_peer"}
    assert (fixture.verdict, fixture.exc_type) == ("UNKNOWN", "ValueError")
    assert "fixture setup failed" in fixture.first_failure
    assert skipped == Outcome("test_o3_skipped", 3, "UNKNOWN")


def test_collect_error_and_skips_do_not_create_red_evidence(workspace):
    collection = _execute(
        workspace,
        """
        import absent_package

        def test_o1_uncollected():
            pass
    """,
    )
    assert collection.verdict == "UNKNOWN"
    assert not collection.complete
    assert len(collection.tests) == 1
    assert collection.tests[0].verdict == "UNKNOWN"
    assert "absent_package" in collection.tests[0].first_failure

    skipped = _execute(
        workspace,
        """
        import pytest

        def test_unattributed():
            pytest.skip("case unavailable")
    """,
    )
    assert skipped == ExecResult(
        "UNKNOWN", [Outcome("test_unattributed", None, "UNKNOWN")]
    )
    assert skipped.complete


def test_strict_xpass_cannot_create_red_evidence(workspace):
    result = _execute(
        workspace,
        """
        import pytest

        @pytest.mark.xfail(strict=True)
        def test_o1_expectation():
            assert True
        """,
    )
    assert result.verdict == "UNKNOWN"
    assert result.tests[0].verdict == "UNKNOWN"


def test_scratch_parent_rejects_a_location_within_the_workspace(workspace, monkeypatch):
    inside = workspace / "inside"
    home = workspace.parent / "private-home"
    monkeypatch.setenv("TMPDIR", str(inside))
    monkeypatch.setenv("STATEFRAME_HOME", str(home))
    assert runner._scratch_parent(workspace) == home
    assert not inside.exists()


def test_flaky_parameter_results_do_not_hide_an_independently_stable_red(
    workspace, monkeypatch
):
    original_attempt = runner._attempt
    repetitions = 0

    def alternate_parameter_cases(
        root, run_dir, filename, code, names, python, timeout
    ):
        nonlocal repetitions
        repetitions += 1
        code = code.replace("FAILING_PARAMETER", str(repetitions))
        return original_attempt(root, run_dir, filename, code, names, python, timeout)

    monkeypatch.setattr(runner, "_attempt", alternate_parameter_cases)
    result = _execute(
        workspace,
        """
        import pytest

        @pytest.mark.parametrize("value", [1, 2])
        def test_o1_flaky(value):
            assert value != FAILING_PARAMETER

        def test_o2_stable():
            assert False
    """,
    )
    assert repetitions == 2
    assert result.verdict == "UNKNOWN"
    assert result.complete
    assert [item.verdict for item in result.tests] == ["UNKNOWN", "RED"]


def test_timeout_and_unsafe_targets_leave_the_workspace_untouched(workspace):
    code = "def test_o1_slow():\n    import time\n    time.sleep(10)\n"
    timed_out = _execute(workspace, code, timeout=1)
    assert timed_out.verdict == "UNKNOWN"
    assert "timed out" in timed_out.tests[0].first_failure

    rejected = execute(workspace, "../test_generated.py", code, python=sys.executable)
    assert rejected.verdict == "UNKNOWN"
    assert not (workspace.parent / "test_generated.py").exists()

    external = workspace.parent / "existing"
    external.mkdir()
    (workspace / "tests").symlink_to(external, target_is_directory=True)
    assert _execute(workspace, code).verdict == "UNKNOWN"
    assert not list(external.iterdir())


def test_pytest_reports_missing_interface_types_and_names(workspace):
    result = _execute(
        workspace,
        """
        def test_o1_attribute():
            return object().RenderOption

        def test_o1_import():
            from pathlib import UnknownOption

        def test_o1_keyword():
            def observe():
                pass
            observe(option_flag=True)

        def test_o1_module():
            import absent_package

        def test_o1_name():
            return unknown_name
    """,
    )
    assert result.verdict == "RED"
    assert [(row.exc_type, row.iface_name) for row in result.tests] == [
        ("AttributeError", "RenderOption"),
        ("ImportError", "UnknownOption"),
        ("TypeError", "option_flag"),
        ("ModuleNotFoundError", "absent_package"),
        ("NameError", "unknown_name"),
    ]


@pytest.mark.parametrize(
    ("name", "expected", "provenance", "strict_kept"),
    [
        ("RenderOption", "named", "issue;visible;repo", True),
        ("issue_only", "named", "issue", True),
        ("visible_only", "named", "visible", True),
        ("RepoOnly", "named", "repo", True),
        ("ghost", "invented", "", False),
        ("", "UNKNOWN", "", False),
    ],
)
def test_a1_interface_grounding_and_provenance(
    name, expected, provenance, strict_kept, strict_filter
):
    sources = InterfaceSources(
        "Support RENDER OPTION and issue-only. Similar: ghost_extra.",
        "assert render-option and VisibleOnly",
        {"render_option", "repo_only", "optional"},
    )
    a = ExecResult("RED", [Outcome("test_o1_a", 1, "RED", "AttributeError", name)])
    b = ExecResult("RED", [Outcome("test_o1_b", 1, "RED", "AssertionError")])
    candidate, peer = label({"b": b, "a": a}, set(), sources)
    assert (candidate.f_iface, candidate.iface_src, candidate.kept) == (
        expected,
        provenance,
        strict_kept or not strict_filter,
    )
    assert (candidate.f_agree, candidate.f_visible) == ("Y", "N")
    assert (peer.f_iface, peer.f_agree, peer.kept) == ("N", "N", not strict_filter)


@pytest.mark.parametrize(
    ("peer", "expected"),
    [
        (None, "UNKNOWN"),
        (ExecResult("UNKNOWN", []), "UNKNOWN"),
        (
            ExecResult("RED", [Outcome("test_peer", None, "RED", "AssertionError")]),
            "UNKNOWN",
        ),
        (ExecResult("RED", [Outcome("test_o2_peer", 2, "RED", "AssertionError")]), "N"),
        (ExecResult("GREEN", [Outcome("test_o1_peer", 1, "GREEN")]), "N"),
        (ExecResult("RED", [Outcome("test_o1_peer", 1, "RED", "AssertionError")]), "Y"),
    ],
)
def test_agreement_requires_an_independent_non_interface_red(
    peer, expected, strict_filter
):
    a = ExecResult(
        "RED",
        [
            Outcome("test_o1_assertion", 1, "RED", "AssertionError"),
            Outcome("test_o1_invented", 1, "RED", "AttributeError", "unmentioned"),
            Outcome("test_o1_named", 1, "RED", "AttributeError", "configure"),
            Outcome("test_o1_unknown", 1, "RED", "AttributeError"),
            Outcome("test_o2_green", 2, "GREEN"),
            Outcome("test_o3_unknown_verdict", 3, "UNKNOWN"),
        ],
    )
    results = {"a": a} if peer is None else {"a": a, "b": peer}
    candidates = [
        test
        for test in label(results, set(), InterfaceSources("configure", "", set()))
        if test.gen == "a"
    ]
    reds = candidates[:4]
    assert [(test.f_iface, test.f_agree, test.f_visible) for test in reds] == [
        (interface, expected, "UNKNOWN")
        for interface in ("N", "invented", "named", "UNKNOWN")
    ]
    if strict_filter:
        kept = [expected == "Y", False, expected == "Y", False]
    else:
        kept = [True, True, expected != "N", True]
    assert [test.kept for test in candidates] == [*kept, False, False]


def test_visible_labels_distinguish_checked_tests_from_unchecked_tests(strict_filter):
    candidate = Outcome("test_o1_same", 1, "RED", "AssertionError")
    results = {gen: ExecResult("RED", [candidate]) for gen in ("a", "b")}
    a, b = label(
        results, {"test_o1_same"}, InterfaceSources("", "public source", set())
    )
    assert all(row.f_visible == "Y" and not row.kept for row in (a, b))

    a, b = label(results, set(), InterfaceSources("", "public source", set()))
    assert all(row.f_visible == "N" and row.kept for row in (a, b))

    a, b = label(results, None, InterfaceSources("", "public source", set()))
    assert all(row.f_visible == "UNKNOWN" and row.kept for row in (a, b))


def test_unknown_filter_mode_is_refused(monkeypatch):
    monkeypatch.setenv("STATEFRAME_TESTMAKER_FILTER", "invalid")
    with pytest.raises(
        ValueError, match="STATEFRAME_TESTMAKER_FILTER must be lenient or strict"
    ):
        label({}, None, InterfaceSources("", "", set()))
