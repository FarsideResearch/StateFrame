"""Exercise smoke collection, binding and failure attribution in synthetic repositories."""

from __future__ import annotations

import hashlib
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import kernel_execution_policy as policy
import kernel_xc_smoke as smoke
import pytest
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled

_ON = {smoke.SWITCH: "on"}
_VISIBLE = "tests/test_visible.py"
_SERVICE = "src/app/service.py"


def _write(root: Path, path: str, text: str) -> str:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    return path


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    _write(root, "src/app/__init__.py", "")
    return root


@pytest.fixture
def sandbox(repo: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    monkeypatch.setattr(smoke, "_BUDGET", max(smoke._BUDGET, int(scaled(smoke._BUDGET))))
    if not policy.capability_report().path_contained:
        pytest.skip("StateFrame's read-only sandbox is unavailable")
    result = policy.run_sandboxed([sys.executable, "-c", ""], repo, timeout=scaled(3),
                                  readonly_workspace=True)
    if result.timed_out or result.completed.returncode != 0:
        pytest.skip("StateFrame's read-only sandbox could not start")


def test_uses_only_visible_passing_tests_in_collection_order(repo: Path, sandbox) -> None:
    _write(repo, "src/app/store.py", """
        class Store:
            def __init__(self, mode):
                self.mode = mode

            def __deepcopy__(self, memo):
                return Store(self.mode)
    """)
    _write(repo, _SERVICE, """
        from __future__ import annotations
        from app.store import Store

        class PermissionDenied(PermissionError):
            pass

        class Service:
            def __init__(self, store):
                self.store = store

            def attribute(self):
                return self.store.nonexistent()

            def undefined(self):
                return missing_name

            def denied(self):
                raise PermissionDenied("not allowed")

            def unbindable(self, amount: int):
                return must_not_run

            def correct_arity(self, store):
                return self._takes_one(store)

            def _takes_one(self, store):
                return store.mode

            def first_store(self, candidate: Store, /, *, store):
                if self.store.mode == candidate.mode == store.mode == "first":
                    return deterministic_failure

            def mutate(self):
                self.store.mode = "mutated"

            def shows_copy(self):
                if self.store.mode != "first":
                    return must_not_leak_mutation

        def use_store(store: Store):
            return store.nonexistent()
    """)
    _write(repo, _VISIBLE, """
        import pytest
        from app.service import Service
        from app.store import Store

        @pytest.fixture
        def store(request):
            return Store(request.param)

        @pytest.fixture
        def service(store):
            return Service(store)

        @pytest.mark.parametrize("store", ["failed", "first", "later"], indirect=True)
        def test_visible(service, store):
            assert store.mode != "failed"
    """)
    witness = _write(repo, "tests/_witness/test_hidden.py", """
        raise RuntimeError("this module must never be collected")
    """)
    files = [_VISIBLE, witness]
    failures = smoke.check(repo, [_SERVICE], files, environ=_ON)
    assert [(row["kind"], row["selector"]) for row in failures] == [
        ("AttributeError", "Service.attribute()"),
        ("NameError", "Service.first_store(Store, <fixture store>)"),
        ("NameError", "Service.undefined()"),
        ("AttributeError", "use_store(Store)"),
    ]
    assert failures == smoke.check(repo, [str(repo / _SERVICE), _SERVICE], files, environ=_ON)
    owner = failures[0]
    assert set(owner) == {"check", "kind", "module", "symbol", "line", "selector", "observed", "span", "signature"}
    assert owner["check"] == "smoke"
    assert owner["module"] == _SERVICE and owner["symbol"] == "Service.attribute"
    line = (repo / _SERVICE).read_text().splitlines()[owner["line"] - 1]
    assert line == "        return self.store.nonexistent()"
    assert line in owner["span"].splitlines()
    assert len(owner["span"].splitlines()) <= 6 and len(owner["observed"]) <= 240
    digest = hashlib.sha256(
        f"smoke|AttributeError|{_SERVICE}|Service.attribute|'Store' object has no attribute 'nonexistent'".encode(),
    ).hexdigest()
    assert owner["signature"] == digest


def test_locals_and_reachable_fixtures_bind_subclasses_and_allow_construction(repo: Path, sandbox) -> None:
    _write(repo, "src/app/store.py", """
        class Store:
            pass

        class Derived(Store):
            pass
    """)
    _write(repo, _SERVICE, """
        from app.store import Store

        class Service:
            def __init__(self, /, store: Store):
                self.store = store

            @classmethod
            def class_operation(cls, value: Store):
                return value.class_missing

            @staticmethod
            def static_operation(value: Store):
                return value.static_missing

            async def operation(self, *, value: Store):
                return self.store.async_missing

            def owned_elsewhere(self):
                from app.dep import helper
                return helper()

        class Broken:
            def __init__(self, store: Store):
                return undefined_in_constructor

        class CustomAllocator:
            def __new__(cls, store=None):
                return super().__new__(cls)

            def __init__(self, store: Store):
                self.store = store

            def operation(self):
                return self.store.custom_allocator_missing

        def use_wrapper(nested):
            return wrong_arity(nested)

        def use_store(value: Store, /):
            return value.local_missing

        def genuinely_broken_type(value: Store, /):
            return value + 5
    """)
    _write(repo, "src/app/dep.py", """
        def helper():
            import nonexistent_xc_dependency
    """)
    _write(repo, _VISIBLE, """
        from app.store import Derived

        def test_visible():
            nested = {"objects": [Derived()]}
            assert len(nested["objects"]) == 1
    """)
    failures = smoke.check(repo, [_SERVICE], [_VISIBLE], environ=_ON)
    assert [(row["selector"], row["symbol"], row["kind"]) for row in failures] == [
        ("Broken(Derived)", "Broken.__init__", "NameError"),
        ("CustomAllocator.operation()", "CustomAllocator.operation", "AttributeError"),
        ("Service.class_operation(Derived)", "Service.class_operation", "AttributeError"),
        ("Service.operation(Derived)", "Service.operation", "AttributeError"),
        ("Service.owned_elsewhere()", "helper", "ModuleNotFoundError"),
        ("Service.static_operation(Derived)", "Service.static_operation", "AttributeError"),
        ("genuinely_broken_type(Derived)", "genuinely_broken_type", "TypeError"),
        ("use_store(Derived)", "use_store", "AttributeError"),
    ]


def test_innermost_frame_owns_the_red_and_test_helpers_are_never_product(repo: Path, sandbox) -> None:
    _write(repo, "src/app/dep.py", """
        def helper():
            raise ImportError("unavailable package 12, pointer 0x12ab")
    """)
    _write(repo, _SERVICE, """
        from app.dep import helper

        def operation():
            return helper()

        def external(store):
            return store.callback()
    """)
    _write(repo, "src/app/store.py", """
        class Store:
            pass
    """)
    _write(repo, _VISIBLE, """
        import pytest
        from app.store import Store

        def helper():
            return not_product

        @pytest.fixture
        def store():
            value = Store()
            value.callback = helper
            return value

        def test_visible(store):
            assert callable(store.callback)
    """)
    failures = smoke.check(repo, [_SERVICE, _VISIBLE], [_VISIBLE], environ=_ON)
    assert [(row["module"], row["symbol"], row["selector"]) for row in failures] == [
        ("src/app/dep.py", "helper", "operation()"),
    ]
    assert failures[0]["signature"] == hashlib.sha256(
        b"smoke|ImportError|src/app/dep.py|helper|unavailable package , pointer ",
    ).hexdigest()


def test_dynamic_collaborators_and_sites_cannot_create_reds(repo: Path, sandbox) -> None:
    _write(repo, "src/app/store.py", """
        class Store:
            pass

        class DynamicStore:
            def __getattr__(self, name):
                return missing_in_getattr

        def runtime_base():
            return Store

        class RuntimeBase(runtime_base()):
            def operation(self):
                return missing_in_runtime_base

        class ConfiguredStore:
            def __init__(self):
                setattr(self, "enabled", True)

        class DescriptorStore:
            @property
            def option(self):
                return missing_in_descriptor

        class AsNone:
            def __get__(self, instance, owner):
                return None

        class NonCallableDescriptor:
            option = AsNone()
    """)
    _write(repo, _SERVICE, """
        from app.store import ConfiguredStore, DescriptorStore, DynamicStore, NonCallableDescriptor, RuntimeBase, Store
        from unittest.mock import Mock

        try:
            from nonexistent_xc_dependency import optional
        except ImportError:
            pass

        class Service:
            def __init__(self, store, dynamic, configured, descriptor):
                self.store = store
                self.dynamic = dynamic
                self.configured = configured
                self.descriptor = descriptor

            def via_getattr(self):
                return getattr(self.store, "missing")

            def via_dynamic_store(self):
                return self.dynamic.missing

            def via_setattr(self):
                return self.configured.missing

            def via_property(self):
                return self.descriptor.option

            def via_try_import(self):
                return optional.result

        def via_descriptor(value: NonCallableDescriptor):
            return value.option()

        def via_factory_descriptor():
            return NonCallableDescriptor().option()

        def via_import_guard():
            try:
                import nonexistent_xc_dependency
            except ImportError:
                return missing_in_fallback

        def via_mock():
            mock = Mock()
            return mock + 42

        def via_mock_fixture(store: Store):
            return store.missing()

        def via_unknown_base(value: RuntimeBase):
            return value.operation()

        def genuine():
            return known_failure
    """)
    star = _write(repo, "src/app/star.py", """
        from app.store import *

        def function():
            return might_be_imported
    """)
    _write(repo, _VISIBLE, """
        import pytest
        from unittest.mock import Mock
        from app.service import Service
        from app.store import ConfiguredStore, DescriptorStore, DynamicStore, NonCallableDescriptor, RuntimeBase, Store

        @pytest.fixture
        def store():
            value = Store()
            value.mocked = Mock()
            return value

        @pytest.fixture
        def service():
            return Service(Store(), DynamicStore(), ConfiguredStore(), DescriptorStore())

        def test_visible(service, store):
            objects = [RuntimeBase(), NonCallableDescriptor()]
            assert len(objects) == 2
    """)
    failures = smoke.check(repo, [_SERVICE, star, "src/app/store.py"], [_VISIBLE], environ=_ON)
    assert [row["selector"] for row in failures] == ["genuine()"]


def test_alarm_and_copy_failures_leave_other_completed_calls_available(repo: Path, sandbox) -> None:
    _write(repo, _SERVICE, """
        from time import sleep

        class Uncopyable:
            def __deepcopy__(self, memo):
                raise TypeError("copy prohibited")

            def operation(self):
                return never_called

        class SharesOriginal:
            def __deepcopy__(self, memo):
                return self

            def operation(self):
                return must_have_been_copied

        def a_before():
            return failed_first

        def b_exceeds_alarm():
            sleep(3)
            return too_late

        def c_after():
            return failed_after_alarm
    """)
    _write(repo, _VISIBLE, "def test_visible(): pass\n")
    failures = smoke.check(repo, [_SERVICE], [_VISIBLE], environ=_ON)
    assert [row["selector"] for row in failures] == ["a_before()", "c_after()"]


def test_monkeypatched_fixture_does_not_supply_a_collaborator(repo: Path, sandbox) -> None:
    _write(repo, _SERVICE, """
        class Store:
            pass

        def operate(store: Store):
            return store.patched_attr()

        def independent():
            return missing_global
    """)
    _write(repo, _VISIBLE, """
        from app.service import Store

        def test_visible(monkeypatch):
            store = Store()
            monkeypatch.setattr(store, "patched_attr", lambda: None, raising=False)
            assert store.patched_attr() is None
    """)
    failures = smoke.check(repo, [_SERVICE], [_VISIBLE], environ=_ON)
    assert [row["selector"] for row in failures] == ["independent()"]


def test_reports_when_sandbox_refuses_or_times_out(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(repo, _SERVICE, "def operation(): return missing\n")
    _write(repo, _VISIBLE, "def test_visible(): pass\n")
    run = Mock(side_effect=policy.ExecutionPolicyError("refused"))
    report = Mock(return_value=SimpleNamespace(path_contained=False))
    monkeypatch.setattr(policy, "capability_report", report)
    monkeypatch.setattr(policy, "run_sandboxed", run)

    assert not smoke.enabled({})
    assert all(smoke.enabled({smoke.SWITCH: value}) for value in ("on", "1", "True"))
    assert smoke.check(repo, [_SERVICE], [_VISIBLE], environ={}) == []
    report.assert_not_called()
    assert smoke.check(repo, [_SERVICE], [_VISIBLE], environ=_ON) == [
        {"check": "smoke", "kind": "XC_ERROR", "reason": "sandbox unavailable"},
    ]
    run.assert_not_called()
    report.return_value.path_contained = True
    assert smoke.check(repo, [_SERVICE], [_VISIBLE], environ=_ON) == [
        {"check": "smoke", "kind": "XC_ERROR", "reason": "smoke execution failed"},
    ]
    run.assert_called_once()
    assert run.call_args.kwargs["readonly_workspace"]
    assert 0 < run.call_args.kwargs["timeout"] <= 20
    assert "install_syscall_filter" in run.call_args.args[0][-2]
    run.side_effect = None
    run.return_value = SimpleNamespace(timed_out=True)
    assert smoke.check(repo, [_SERVICE], [_VISIBLE], environ=_ON) == [
        {"check": "smoke", "kind": "XC_ERROR", "reason": "smoke timed out"},
    ]


@pytest.mark.parametrize(("returncode", "payload", "reason"), [
    (0, None, "missing smoke receipt"),
    (0, "not-json", "invalid smoke receipt"),
    (0, '{"failures": [{}], "error": null}', "invalid smoke receipt"),
    (0, '{"failures": [], "error": "deadline"}', "smoke deadline reached"),
    (0, '{"failures": [], "error": "module_import"}', "smoke module import failed"),
    (3, None, "smoke harness failed"),
    (0, '{"failures": [], "error": null}', None),
])
def test_smoke_child_receipt(repo: Path, monkeypatch: pytest.MonkeyPatch, returncode, payload, reason) -> None:
    _write(repo, _SERVICE, "def operation(): return missing\n")
    _write(repo, _VISIBLE, "def test_visible(): pass\n")
    monkeypatch.setattr(policy, "capability_report", lambda: SimpleNamespace(path_contained=True))

    def run(*args, input_data, **kwargs):
        receipt = smoke.json.loads(input_data)["receipt"]
        stdout = "test output\n" if payload is None else f"test output\n{receipt}{payload}\n"
        return SimpleNamespace(timed_out=False, completed=SimpleNamespace(returncode=returncode, stdout=stdout))

    monkeypatch.setattr(policy, "run_sandboxed", run)
    expected = [] if reason is None else [{"check": "smoke", "kind": "XC_ERROR", "reason": reason}]
    assert smoke.check(repo, [_SERVICE], [_VISIBLE], environ=_ON) == expected
