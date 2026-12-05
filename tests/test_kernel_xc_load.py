"""Executed imports and conservative static findings for changed Python modules."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from textwrap import dedent
from unittest.mock import Mock

import kernel_xc_load as load
import pytest
from _stateframe_home import isolated_stateframe_home
from kernel_ship_tree_smoke import ShipTreeSmokeResult, run_smoke

ON = {load.SWITCH: "on"}


def _write(root: Path, path: str, source: str) -> str:
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(dedent(source).lstrip("\n"), encoding="utf-8")
    return path


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _write(tmp_path, "src/pkg/__init__.py", "")
    return tmp_path


def _static_check(repo: Path, paths: list[str]) -> list[dict]:
    return load.check(repo, paths, environ=ON,
                      ship_tree_smoke=lambda: ShipTreeSmokeResult("PASS", tuple(paths), (), probe_complete=True))


@pytest.mark.parametrize("value", ["on", "1", "true", " TRUE "])
def test_switch_is_opt_in(value: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(load.SWITCH, raising=False)
    execute = Mock()
    product = _write(tmp_path, "module.py", "raise NameError('broken')\n")
    assert load.enabled({load.SWITCH: value})
    assert not load.enabled({load.SWITCH: "yes"})
    assert not load.enabled()
    assert load.check(tmp_path, [product], ship_tree_smoke=execute) == []
    execute.assert_not_called()


def test_import_and_static_findings_are_deterministic(repo: Path) -> None:
    _write(repo, "src/pkg/models.py", "class DocumentAPI:\n    pass\n")
    missing_import = _write(repo, "src/pkg/broken_import.py", "# comment\nfrom .models import PolicyRule\n")
    methods = _write(repo, "src/pkg/operations.py", """
        from .models import DocumentAPI

        class AuthorizedDocumentAPI:
            def read(self, api: DocumentAPI):
                return api.get_document()

            def absent(self):
                return self.missing

            def reject(self):
                raise UnimportedError('denied')
    """)
    result = ShipTreeSmokeResult("FAIL", (methods, missing_import), (
        (missing_import, "ImportError: cannot import name 'PolicyRule' from 'pkg.models'"),
    ), probe_complete=True)
    execute = Mock(return_value=result)
    reds = load.check(repo, [methods, missing_import, methods], environ=ON, ship_tree_smoke=execute)
    execute.assert_called_once_with()
    assert reds == load.check(repo, [missing_import, methods], environ=ON, ship_tree_smoke=execute)
    assert [(row["module"], row["line"], row["kind"], row["symbol"], row["selector"]) for row in reds] == [
        (missing_import, 2, "ImportError", "", "import pkg.broken_import"),
        (methods, 5, "UnknownAttribute", "AuthorizedDocumentAPI.read", "static"),
        (methods, 8, "UnknownAttribute", "AuthorizedDocumentAPI.absent", "static"),
        (methods, 11, "UndefinedName", "AuthorizedDocumentAPI.reject", "static"),
    ]
    assert "cannot import name 'PolicyRule'" in reds[0]["observed"]
    assert reds[1]["observed"] == "AuthorizedDocumentAPI.read: DocumentAPI has no attribute 'get_document'"
    assert "return api.get_document()\n" in reds[1]["span"]
    assert "return self.missing\n" in reds[2]["span"]
    assert "raise UnimportedError('denied')\n" in reds[3]["span"]
    for row in reds:
        assert set(row) == {"check", "kind", "module", "symbol", "line", "selector", "observed", "span", "signature"}
        assert row["check"] == "load"
        assert len(row["span"].splitlines()) <= 6
        assert len(row["observed"]) <= 240
        normalized = re.sub(r"0x[0-9a-f]+|\d+", "", row["observed"], flags=re.IGNORECASE)
        identity = "|".join([row["check"], row["kind"], row["module"], row["symbol"], normalized])
        assert row["signature"] == hashlib.sha256(identity.encode()).hexdigest()


@pytest.mark.parametrize("exception", ["NameError", "TypeError", "AttributeError"])
def test_execution_uses_innermost_product_owner(repo: Path, exception: str) -> None:
    owner = _write(repo, "src/pkg/helpers.py", f"""
        class Outer:
            class Inner:
                @staticmethod
                def reject():
                    raise {exception}('record 123 at 0x1ace')
    """)
    entry = _write(repo, "src/pkg/entry.py", """
        from .helpers import Outer
        Outer.Inner.reject()
    """)
    def execute(detail):
        return ShipTreeSmokeResult("FAIL", (entry,), ((
            entry, (f'Traceback (most recent call last):\n  File "{repo / owner}", line 5, in reject\n'
                    f"{exception}: {detail}"),
        ),), probe_complete=True)

    reds = load.check(repo, [entry], environ=ON,
                      ship_tree_smoke=lambda: execute("record 123 at 0x1ace"))
    assert len(reds) == 1
    assert reds[0]["kind"] == exception
    assert reds[0]["module"] == owner
    assert reds[0]["symbol"] == "Outer.Inner.reject"
    assert reds[0]["line"] == 5
    assert reds[0]["selector"] == "import pkg.entry"
    assert reds[0]["observed"] == "record 123 at 0x1ace"
    _write(repo, owner, (repo / owner).read_text().replace("123", "456").replace("0x1ace", "0xbeef"))
    second = load.check(repo, [entry], environ=ON,
                        ship_tree_smoke=lambda: execute("record 456 at 0xbeef"))
    assert second[0]["signature"] == reds[0]["signature"]


def test_baseline_environment_failure_cannot_emit_or_trigger_static(repo: Path) -> None:
    product = _write(repo, "src/pkg/external.py", """
        import _xc_dependency
        def unvisited():
            return NoStaticCheckAfterImportFailure()
    """)
    result = ShipTreeSmokeResult("ENVIRONMENT", (product,), (), environment=(
        (product, "ModuleNotFoundError: No module named '_xc_dependency'"),
    ), probe_complete=True)
    assert load.check(repo, [product], environ=ON, ship_tree_smoke=lambda: result) == []


def test_blocking_entrypoint_can_be_outside_the_changed_paths(repo: Path) -> None:
    changed = _write(repo, "src/pkg/provider.py", "value = 42\n")
    entry = _write(repo, "src/pkg/entry.py", "from .provider import removed\n")
    result = ShipTreeSmokeResult("FAIL", (changed, entry), (
        (entry, "ImportError: cannot import name 'removed' from 'pkg.provider'"),
    ), probe_complete=True)
    reds = load.check(repo, [changed], environ=ON, ship_tree_smoke=lambda: result)
    assert [(row["module"], row["kind"]) for row in reds] == [(entry, "ImportError")]


def test_executed_records_dedupe_by_owner_line_and_normalized_error(repo: Path) -> None:
    owner = _write(repo, "src/pkg/owner.py", "# first\n# second\n")
    entries = [_write(repo, f"src/pkg/{name}.py", "") for name in ("first", "second", "third")]
    errors = [
        (entry, (f'Traceback (most recent call last):\n  File "{repo / owner}", line {line}\n'
                 f"TypeError: invalid item {item} ({repo / owner})"))
        for entry, line, item in zip(entries, [1, 1, 2], [42, 53, 64], strict=True)
    ]
    result = ShipTreeSmokeResult("FAIL", tuple(entries), tuple(errors))
    reds = load.check(repo, entries, environ=ON, ship_tree_smoke=lambda: result)
    assert [(row["module"], row["line"], row["observed"]) for row in reds] == [
        (owner, 1, f"invalid item 42 ({owner})"),
        (owner, 2, f"invalid item 64 ({owner})"),
    ]


def test_transitive_receipts_dedupe_volatile_exception_text(repo: Path) -> None:
    owner = _write(repo, "src/pkg/backend.py", 'raise ValueError(f"bad handle {id(object()):#x}")\n')
    entry = _write(repo, "src/pkg/worker.py", "from . import backend\n")
    paths = (entry, owner)
    result = ShipTreeSmokeResult("FAIL", paths, (
        (entry, "ValueError: bad handle 0x123"),
        (owner, "ValueError: bad handle 0x456"),
    ))

    reds = load.check(repo, paths, environ=ON, ship_tree_smoke=lambda: result)
    assert [(row["module"], row["observed"]) for row in reds] == [(owner, "bad handle 0x456")]


@pytest.mark.host_sandbox
def test_shared_import_receipts_dedupe_transitive_failures_without_merging_independent_owners(
    repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    _write(repo, "src/pkg/provider.py", "value = 1\n")
    owner = _write(repo, "src/pkg/owner.py", "# broken import\nfrom .provider import missing\n")
    first = _write(repo, "src/pkg/first.py", "from . import owner\n")
    second = _write(repo, "src/pkg/second.py", "from . import first\n")
    independent = _write(repo, "src/pkg/independent.py", "from .provider import missing\n")
    paths = (first, second, owner, independent)
    result = run_smoke(repo, paths)
    assert result.status == "FAIL", result
    assert set(dict(result.failures)) == set(paths)

    reds = load.check(repo, paths, environ=ON, ship_tree_smoke=lambda: result)
    assert [(row["module"], row["line"], row["kind"]) for row in reds] == [
        (independent, 1, "ImportError"), (owner, 2, "ImportError"),
    ]


@pytest.mark.host_sandbox
def test_identical_import_errors_keep_independent_failure_before_import(
    repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    backend = _write(repo, "src/pkg/backend.py", 'raise ValueError("missing service port")\n')
    worker = _write(repo, "src/pkg/worker.py", """
        raise ValueError("missing service port")
        from . import backend
    """)
    paths = (backend, worker)
    result = run_smoke(repo, paths)
    assert dict(result.failures) == dict.fromkeys(paths, "ValueError: missing service port")

    reds = load.check(repo, paths, environ=ON, ship_tree_smoke=lambda: result)
    assert [(row["module"], row["kind"]) for row in reds] == [
        (backend, "ValueError"), (worker, "ValueError"),
    ]


@pytest.mark.host_sandbox
def test_reexport_reports_import_failure_once(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    initializer = _write(repo, "src/pkg/__init__.py", "from .service import Service\n")
    service = _write(repo, "src/pkg/service.py", """
        raise ValueError("missing service port")

        class Service:
            pass
    """)
    sibling = _write(repo, "src/pkg/sibling.py", "ready = True\n")
    paths = (initializer, service, sibling)
    result = run_smoke(repo, paths)
    assert dict(result.failures) == dict.fromkeys(paths, "ValueError: missing service port")

    reds = load.check(repo, paths, environ=ON, ship_tree_smoke=lambda: result)
    assert [(row["module"], row["kind"]) for row in reds] == [(service, "ValueError")]


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("setup", "annotation"), [
    ("", ""),
    ("", ": str"),
    ("from typing import Final", ": Final[str]"),
    ("import typing", ": typing.Final[str]"),
    ("from typing import Optional", ": Optional[str] | None"),
    ("from __future__ import annotations", ": NotImportedAnywhere"),
], ids=["plain", "annotated", "final", "qualified-final", "optional-union", "postponed"])
def test_reexport_after_version_assignment_keeps_service_owner(
    repo: Path, monkeypatch: pytest.MonkeyPatch, setup: str, annotation: str,
) -> None:
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    initializer = _write(repo, "src/pkg/__init__.py", f"""
        {setup}
        __version__{annotation} = "1.0"
        from .service import Service
    """)
    service = _write(repo, "src/pkg/service.py", """
        class Service:
            pass

        raise ValueError("missing service port")
    """)
    paths = (initializer, service)
    result = run_smoke(repo, paths)
    assert dict(result.failures) == dict.fromkeys(paths, "ValueError: missing service port")

    reds = load.check(repo, paths, environ=ON, ship_tree_smoke=lambda: result)
    assert [(row["module"], row["kind"]) for row in reds] == [(service, "ValueError")]


@pytest.mark.host_sandbox
@pytest.mark.parametrize("annotation", ["", ": object"], ids=["plain", "annotated"])
def test_initializer_literal_binding_shadows_submodule_in_from_import(
    repo: Path, monkeypatch: pytest.MonkeyPatch, annotation: str,
) -> None:
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    initializer = _write(repo, "src/pkg/__init__.py", f"""
        backend{annotation} = None
        from . import backend
        raise ValueError("missing service port")
    """)
    backend = _write(repo, "src/pkg/backend.py", 'raise ValueError("missing service port")\n')
    paths = (initializer, backend)
    result = run_smoke(repo, paths)
    assert dict(result.failures) == dict.fromkeys(paths, "ValueError: missing service port")

    reds = load.check(repo, paths, environ=ON, ship_tree_smoke=lambda: result)
    assert [(row["module"], row["kind"]) for row in reds] == [(initializer, "ValueError")]


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("setup", "annotation"), [
    ("", ""),
    ("", ": int"),
    ("from typing import Final", ": Final[int]"),
    ("import typing", ": typing.Final[int]"),
    ("from typing import Optional", ": Optional[int]"),
    ("from __future__ import annotations", ": NotImportedAnywhere"),
], ids=["plain", "annotated", "final", "qualified-final", "optional", "postponed"])
def test_import_after_timeout_assignment_reports_backend_once(
    repo: Path, monkeypatch: pytest.MonkeyPatch, setup: str, annotation: str,
) -> None:
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    backend = _write(repo, "src/pkg/backend.py", 'raise ValueError("missing service port")\n')
    worker = _write(repo, "src/pkg/worker.py", f"""
        {setup}
        DEFAULT_TIMEOUT{annotation} = 30
        from . import backend
    """)
    paths = (backend, worker)
    result = run_smoke(repo, paths)
    assert dict(result.failures) == dict.fromkeys(paths, "ValueError: missing service port")

    reds = load.check(repo, paths, environ=ON, ship_tree_smoke=lambda: result)
    assert [(row["module"], row["kind"]) for row in reds] == [(backend, "ValueError")]


@pytest.mark.parametrize(("setup", "kind", "message"), [
    ("DEFAULT_TIMEOUT: Missing = 30", "NameError", "name 'Missing' is not defined"),
    ("DEFAULT_TIMEOUT: int = read_config()", "NameError", "name 'read_config' is not defined"),
    ("DEFAULT_TIMEOUT: Final[int] = 30", "NameError", "name 'Final' is not defined"),
    ("DEFAULT_TIMEOUT: make_type() = 30", "NameError", "name 'make_type' is not defined"),
    ("__annotations__ = None\nDEFAULT_TIMEOUT: int = 30",
     "TypeError", "'NoneType' object does not support item assignment"),
    ("from sys import maxsize as __annotations__\nDEFAULT_TIMEOUT: int = 30",
     "TypeError", "'int' object does not support item assignment"),
], ids=["unknown-type", "computed-value", "unimported-final", "called-annotation",
        "reassigned-annotations", "imported-annotations"])
def test_uncertain_annotated_setup_does_not_link_import_receipts(
    repo: Path, setup: str, kind: str, message: str,
) -> None:
    # Model receipts from a product interpreter that evaluates annotations eagerly.
    error = f"{kind}: {message}"
    backend = _write(repo, "src/pkg/backend.py", f"raise {kind}({message!r})\n")
    worker = _write(repo, "src/pkg/worker.py", f"{setup}\nfrom . import backend\n")
    paths = (backend, worker)
    result = ShipTreeSmokeResult("FAIL", paths, ((backend, error), (worker, error)))

    reds = load.check(repo, paths, environ=ON, ship_tree_smoke=lambda: result)
    assert [(row["module"], row["kind"]) for row in reds] == [
        (backend, kind), (worker, kind),
    ]


@pytest.mark.host_sandbox
def test_resolver_findings_require_failing_execution(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    _write(repo, "src/pkg/models.py", """
        value = 1
        __all__ = []
    """)
    good = _write(repo, "src/pkg/good.py", "# comment\nfrom .models import value\n")
    bad = _write(repo, "src/pkg/bad.py", "# comment\nfrom .models import missing\n")
    paths = (good, bad)
    resolver = load._LocalImportResolver(repo)
    assert resolver.resolve_path("pkg/good.py").importable is False
    assert resolver.resolve_path("pkg/bad.py").importable is False
    result = run_smoke(repo, paths)
    assert result.status == "FAIL", result
    assert [path for path, _ in result.failures] == [bad]
    reds = load.check(repo, paths, environ=ON, ship_tree_smoke=lambda: result)
    assert [(row["module"], row["line"], row["kind"]) for row in reds] == [(bad, 2, "ImportError")], result.failures


def test_engine_external_misses_are_ignored(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(repo, "src/pkg/worker.py", "import missing_from_engine.submodule\n")
    finder = Mock(side_effect=AssertionError("engine find_spec cannot resolve product dependencies"))
    monkeypatch.setattr("kernel_planned_artifacts.importlib.util.find_spec", finder)
    result = load._LocalImportResolver(repo).resolve_path("pkg/worker.py")
    assert result.importable is True
    finder.assert_not_called()


def test_skips_ambiguous_attributes_and_optional_imports(repo: Path) -> None:
    _write(repo, "src/pkg/models.py", """
        class DocumentAPI:
            pass

        class Base:
            inherited = 3
    """)
    dynamic = _write(repo, "src/pkg/dynamic.py", """
        from builtins import setattr as install
        from datetime import date
        from unittest.mock import MagicMock
        from .models import DocumentAPI, Base

        try:
            from _xc_load_uninstalled_dependency_xyz import adapter
        except ImportError:
            adapter = MagicMock()
        try:
            from .models import NotThere as Selected
        except ImportError:
            Selected = MagicMock

        class Dynamic:
            def __getattr__(self, name):
                return adapter
            def read(self):
                return self.virtual

        class Built:
            def __init__(self):
                setattr(self, 'created', 3)
            def read(self):
                return self.created

        class Dictionary:
            def __init__(self):
                self.__dict__['created'] = 3
            def read(self):
                return self.created

        class ExternalBase(date):
            def read(self):
                return self.year

        class DynamicBase(Dynamic):
            def read(self):
                return self.virtual

        class Inherited(Base):
            def prepare(self):
                self.ready = True
            def read(self):
                return self.inherited, self.ready

        def use_mock(mock: MagicMock, api: DocumentAPI = MagicMock()):
            return mock.any_method(), api.any_method()

        def use_optional(candidate: Selected):
            return candidate.any_method()

        def guarded(api: DocumentAPI):
            if hasattr(api, 'plugin'):
                return api.plugin()
            return None

        def mocked(api: MagicMock):
            return api.synthetic()

        def default_mock(api: DocumentAPI = MagicMock()):
            return api.synthetic()

        def alias_with_dynamic_attribute(api: DocumentAPI):
            alias = api
            install(alias, 'synthetic', 1)
            return api.synthetic

        def fallback():
            try:
                return missing_optional_global
            except NameError:
                return adapter.any_method()
    """)
    assert _static_check(repo, [dynamic]) == []


def test_recognizes_inherited_generated_members_and_reportable_attribute_sites(repo: Path) -> None:
    _write(repo, "src/pkg/models.py", """
        from dataclasses import dataclass, field
        from enum import Enum
        from typing import NamedTuple

        @dataclass
        class Record:
            value: int = field(default=0)

        class Position(NamedTuple):
            row: int

        class Choice(Enum):
            option = 1

        class Slotted:
            __slots__ = ('label',)
    """)
    consumer = _write(repo, "src/pkg/consumer.py", """
        import pkg.models
        from .models import Record as Data

        class Child(Data):
            def read(self, position: 'pkg.models.Position', option: pkg.models.Choice):
                return self.value, position.row, position._asdict(), option.name, option.option

            @classmethod
            def exists(cls):
                return cls.value, cls.mro(), cls.__dataclass_fields__

            @classmethod
            def absent(cls):
                return cls.invalid

        def report(row: pkg.models.Slotted):
            return row.label, row.missing, Data.wrong
    """)
    reds = _static_check(repo, [consumer])
    assert [(row["symbol"], row["observed"].rsplit(" ", 1)[1]) for row in reds] == [
        ("Child.absent", "'invalid'"), ("report", "'missing'"), ("report", "'wrong'"),
    ]


def test_reports_collaborator_calls_and_dataclass_parameter_reads_once_per_line(repo: Path) -> None:
    _write(repo, "src/pkg/models.py", """
        from dataclasses import dataclass

        class DocumentAPI:
            pass

        class DocumentRepository:
            def get_document(self, key):
                return key

        @dataclass
        class UserContext:
            name: str
    """)
    service = _write(repo, "src/pkg/permissions.py", """
        from .models import DocumentAPI as API, UserContext

        class PermissionService:
            def __init__(self, documents: 'API'):
                self.documents = documents

            def read(self, key, subject: UserContext):
                return self.documents.get_document(key), self.documents.get_document(key)

            def allow(self, subject: UserContext):
                return subject.trusted
    """)
    reds = _static_check(repo, [service])
    assert [(row["kind"], row["module"], row["line"], row["observed"]) for row in reds] == [
        ("UnknownAttribute", service, 8, "PermissionService.read: DocumentAPI has no attribute 'get_document'"),
        ("UnknownAttribute", service, 11, "PermissionService.allow: UserContext has no attribute 'trusted'"),
    ]
    assert "return self.documents.get_document(key)" in reds[0]["span"]
    assert "return subject.trusted\n" in reds[1]["span"]


def test_declared_field_write_preserves_other_parameter_diagnostics(repo: Path) -> None:
    source = _write(repo, "src/pkg/permissions.py", """
        from dataclasses import dataclass

        @dataclass
        class UserContext:
            active: bool = False

        def activate(subject: UserContext):
            subject.active = True

        def allow(subject: UserContext):
            return subject.trusted
    """)
    assert [row["observed"] for row in _static_check(repo, [source])] == [
        "allow: UserContext has no attribute 'trusted'",
    ]


@pytest.mark.host_sandbox
def test_startup_replacement_invalidates_only_the_replaced_collaborator(
    repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    service = _write(repo, "src/pkg/service.py", """
        class Backend:
            pass

        class Service:
            def __init__(self, backend: Backend):
                self.backend = backend
                self.archive = backend

            def read(self):
                return self.backend.get_document()

            def read_archive(self):
                return self.archive.get_document()
    """)
    startup = _write(repo, "src/pkg/startup.py", """
        from .service import Backend, Service

        class DocumentBackend(Backend):
            def get_document(self):
                return "document"

        def configure(service: Service):
            service.backend = DocumentBackend()

        service = Service(Backend())
        configure(service)
        assert service.read() == "document"
    """)
    paths = (service, startup)
    result = run_smoke(repo, paths)
    assert result.status == "PASS", result

    reds = load.check(repo, paths, environ=ON, ship_tree_smoke=lambda: result)
    assert [(row["module"], row["observed"]) for row in reds] == [
        (service, "Service.read_archive: Backend has no attribute 'get_document'"),
    ]


def test_quoted_constructor_annotation_resolves_in_the_module(repo: Path) -> None:
    _write(repo, "src/pkg/backend.py", """
        class Backend:
            def get_document(self):
                return 'document'
    """)
    source = _write(repo, "src/pkg/service.py", """
        from .backend import Backend

        class Service:
            class Backend:
                pass

            def __init__(self, backend: 'Backend'):
                self.backend = backend

            def read(self):
                return self.backend.get_document(), self.backend.absent
    """)
    assert [row["observed"] for row in _static_check(repo, [source])] == [
        "Service.read: Backend has no attribute 'absent'",
    ]


def test_typed_collaborator_with_class_logger(repo: Path) -> None:
    source = _write(repo, "src/pkg/service.py", """
        import logging

        class Backend:
            pass

        class Service:
            logger = logging.getLogger(__name__)

            def __init__(self, backend: Backend):
                self.backend = backend

            def read(self):
                return self.backend.get_document()
    """)
    assert [row["observed"] for row in _static_check(repo, [source])] == [
        "Service.read: Backend has no attribute 'get_document'",
    ]


def test_infers_instance_fields_from_constructors_and_annotations(repo: Path) -> None:
    source = _write(repo, "src/pkg/service.py", """
        from dataclasses import dataclass

        class Backend:
            pass

        @dataclass
        class Service:
            declared: 'Backend'

            def __init__(self, declared: Backend):
                self.declared = declared
                self.annotated: Backend
                self.constructed = Backend()

            async def replace(self, backend: 'Backend'):
                self.constructed = backend

            def read(self):
                return self.declared.first, self.annotated.second, self.constructed.third
    """)
    assert [row["observed"] for row in _static_check(repo, [source])] == [
        "Service.read: Backend has no attribute 'first'",
        "Service.read: Backend has no attribute 'second'",
        "Service.read: Backend has no attribute 'third'",
    ]


def test_abstains_on_uncertain_instance_writes_and_respects_product_surfaces(repo: Path) -> None:
    source = _write(repo, "src/pkg/service.py", """
        from typing import Optional

        class Base:
            inherited = True

        class Backend(Base):
            def prepare(self):
                self.ready = True

        class Dynamic:
            def __getattr__(self, name):
                return name

        class Installed:
            def prepare(self):
                setattr(self, 'provided', True)

        class Other:
            pass

        def factory():
            return Other()

        class Service:
            def __init__(self, backend: Backend, default: Backend = None):
                self.factory = factory()
                self.optional: Optional[Backend] = None
                self.union: Backend | Other = backend
                self.default = default
                self.conditional = backend if default else Other()
                self.conflict = backend
                self.deleted = backend
                self.unpacked = backend
                self.augmented = backend
                self.rebound = backend
                self.backend = backend
                self.dynamic = Dynamic()
                self.installed = Installed()

            def replace(self, backend: Backend):
                def reset():
                    self.conflict = Other()
                reset()
                self.optional = backend
                del self.deleted
                self.unpacked, _ = factory(), None
                self.augmented += Other()
                backend = factory()
                self.rebound = backend

            def read(self, backend: Backend):
                backend = factory()
                return (self.factory.unknown, self.optional.unknown, self.union.unknown, self.default.unknown,
                        self.conditional.unknown, self.conflict.unknown, self.deleted.unknown,
                        self.unpacked.unknown, self.augmented.unknown, self.rebound.unknown, backend.unknown,
                        self.backend.inherited, self.backend.ready, self.dynamic.provided, self.installed.provided)
    """)
    assert _static_check(repo, [source]) == []


def test_skips_members_installed_through_a_typed_collaborator(repo: Path) -> None:
    source = _write(repo, "src/pkg/service.py", """
        from builtins import setattr as install

        class Backend:
            pass

        class Service:
            def __init__(self):
                self.backend = Backend()

            def prepare(self):
                self.backend.ready = True

            def read(self):
                return self.backend.ready

        class Plugin:
            pass

        def prepare(plugin: Plugin):
            install(plugin, 'ready', True)

        def read(plugin: Plugin):
            return plugin.ready
    """)
    assert _static_check(repo, [source]) == []


def test_static_analysis_respects_bindings_and_dynamic_namespaces(repo: Path) -> None:
    _write(repo, "src/pkg/exports.py", "PluginError = RuntimeError\n")
    star = _write(repo, "src/pkg/star.py", """
        from .exports import *
        def later():
            return installed_by_plugin
    """)
    injected = _write(repo, "src/pkg/injected.py", """
        def setup():
            globals().update({'plugin': object()})
        def later():
            return plugin
    """)
    lexical = _write(repo, "src/pkg/lexical.py", """
        def outer(value):
            def install():
                global runtime
                runtime = 3
            def inner():
                nonlocal value
                match value:
                    case {'key': key, **rest}:
                        return [(saved := v) for v in key], rest, saved, runtime
                try:
                    return len(value)
                except TypeError as error:
                    return error
                except UnimportedError:
                    return None
            return inner
    """)
    reds = _static_check(repo, [star, injected, lexical])
    assert [(row["symbol"], row["observed"]) for row in reds] == [
        ("outer.inner", "name 'UnimportedError' is not defined"),
    ]


@pytest.mark.parametrize(("handler", "observed"), [
    ("except Exception as error:\n    if isinstance(error, DomainError):\n        return None\n    raise",
     "name 'BatchResult' is not defined"),
    ("except Exception as error:\n    raise error", "name 'BatchResult' is not defined"),
    ("except (TypeError, BaseException):\n    return None",
     "name 'BatchResult' is undefined; the surrounding except swallows the NameError"),
    ("except:\n    return None",
     "name 'BatchResult' is undefined; the surrounding except swallows the NameError"),
    ("except NameError:\n    return None", None),
    ("except (ValueError, NameError):\n    return None\nexcept Exception:\n    raise", None),
    ("except TypeError:\n    return None", "name 'BatchResult' is not defined"),
])
def test_undefined_name_in_try_body(repo: Path, handler: str, observed: str | None) -> None:
    source = "class DomainError(Exception): pass\n\nclass Store:\n    def commit(self):\n"
    body = "try:\n    return BatchResult()\n" + handler
    path = _write(repo, "src/pkg/store.py", source + "\n".join(f"        {line}" for line in body.splitlines()))
    reds = _static_check(repo, [path])
    expected = [] if observed is None else [("Store.commit", 6, "UndefinedName", observed)]
    assert [(row["symbol"], row["line"], row["kind"], row["observed"]) for row in reds] == expected


@pytest.mark.parametrize("binding", [
    "try:\n    from optional import BatchResult\nexcept ImportError:\n    BatchResult = None\n",
    "if False:\n    from optional import BatchResult\n",
    "globals()['BatchResult'] = None\n",
    "import sys\nmodule = sys.modules[__name__]\nsetattr(module, 'BatchResult', None)\n",
    "BatchResult = None\n",
])
def test_try_body_respects_possible_module_bindings(repo: Path, binding: str) -> None:
    path = _write(repo, "src/pkg/store.py", "def commit():\n    try:\n        return BatchResult()\n"
                  "    except Exception:\n        return None\n\n" + binding)
    assert _static_check(repo, [path]) == []


def test_skips_dynamic_slots_metaclasses_descriptors_and_monkeypatches(repo: Path) -> None:
    _write(repo, "src/pkg/models.py", """
        class Inject(type):
            def __new__(cls, name, bases, namespace):
                namespace['provided'] = 42
                return super().__new__(cls, name, bases, namespace)

        class Meta(metaclass=Inject):
            pass

        class Descriptor:
            def __set_name__(self, owner, name):
                owner.provided = name

        class Host:
            descriptor = Descriptor()

        def make_slots():
            return ('provided',)

        class Slotted:
            __slots__ = make_slots()

        class Plugin:
            pass

        class Child(Plugin):
            pass
    """)
    mutations = _write(repo, "src/pkg/patches.py", """
        from .models import Plugin

        Alias = Plugin
        Alias.provided = 42
    """)
    caller = _write(repo, "src/pkg/caller.py", """
        from .models import Child, Host, Meta, Plugin, Slotted
        from . import patches

        def read(host: Host, meta: Meta, plugin: Plugin, slots: Slotted, child: Child):
            return host.provided, meta.provided, plugin.provided, slots.provided, child.provided
    """)
    assert _static_check(repo, [caller, mutations]) == []
    assert _static_check(repo, [caller]) == []


def test_syntax_error_owner_uses_verbatim_source_from_the_package_initializer(repo: Path) -> None:
    initializer = "src/pkg/__init__.py"
    broken = b"# comment\r\ndef invalid(:\r\n    pass\r\n"
    (repo / initializer).write_bytes(broken)
    product = _write(repo, "src/pkg/entry.py", "")
    result = ShipTreeSmokeResult("FAIL", (product,), (
        (product, f"SyntaxError: invalid syntax ({repo / initializer}, line 2)"),
    ), probe_complete=True)
    reds = load.check(repo, [product], environ=ON, ship_tree_smoke=lambda: result)
    assert [(row["kind"], row["module"], row["line"], row["span"]) for row in reds] == [
        ("SyntaxError", initializer, 2, broken.decode()),
    ]


@pytest.mark.parametrize("status", ["ENGINE_ERROR", "PENDING", "ENVIRONMENT", "FAIL", "no_receipt"])
def test_unavailable_execution_does_not_enable_static_check(repo: Path, status: str) -> None:
    path = _write(repo, "src/pkg/worker.py", "def read():\n    return Undefined\n")
    execute = Mock(return_value=ShipTreeSmokeResult(status, (path,), ()))
    assert load.check(repo, [path], environ=ON, ship_tree_smoke=execute) == [
        {"check": "load", "kind": "XC_ERROR", "reason": "import runner did not complete"},
    ]
    execute.assert_called_once_with()


def test_load_deadline_is_an_error(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write(repo, "src/pkg/worker.py", "value = 1\n")
    execute = Mock()
    monkeypatch.setattr(load, "_WALL_SECONDS", 0)
    assert load.check(repo, [path], environ=ON, ship_tree_smoke=execute) == [
        {"check": "load", "kind": "XC_ERROR", "reason": "load deadline reached"},
    ]
    execute.assert_not_called()


def test_oversized_clean_module_keeps_static_findings_from_other_modules(repo: Path) -> None:
    large = _write(repo, "src/pkg/generated.py", "ready = True\n" + "# generated data\n" * 70_000)
    worker = _write(repo, "src/pkg/worker.py", "def read():\n    return Undefined\n")
    findings = _static_check(repo, [worker])
    assert [(row["module"], row["kind"]) for row in findings] == [(worker, "UndefinedName")]

    assert _static_check(repo, [large, worker]) == [
        *findings,
        {"check": "load", "kind": "XC_ERROR", "reason": "load source unavailable"},
    ]


def test_ship_tree_static_finding_does_not_become_executed_red(repo: Path) -> None:
    path = _write(repo, "src/pkg/worker.py", """
        import pathlib

        def read():
            root = pathlib.Path.cwd()
            import pathlib
            return root
    """)
    observed = load.local_import_shadows((repo / path).read_text())
    assert observed
    result = ShipTreeSmokeResult("FAIL", (path,), ((path, observed[0]),), probe_complete=True)
    assert load.check(repo, [path], environ=ON, ship_tree_smoke=lambda: result) == []
