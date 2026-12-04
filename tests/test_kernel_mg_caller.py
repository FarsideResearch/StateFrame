from __future__ import annotations

import os
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import kernel_mg_caller as caller
import pytest

PRODUCER = '''\
class Store:
    def save(self, key):
        self.old[key] = 1
'''
NEW_PRODUCER = '''\
class Store:
    def save(self, key):
        self.entries[key] = 1
        self.total += 1
        def unrelated():
            self.hidden = None
'''
CONSUMER = '''\
from .store import Store as Backend

class Service:
    def __init__(owner, store: "Backend"):
        owner.backend = store

    def save(self, key):
        return self.backend.save(key)
'''


def _write(root: Path, path: str, source: str) -> Path:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
    return target


def test_constructor_annotated_field_joins_to_new_definition(tmp_path: Path) -> None:
    path = "pkg/store.py"
    _write(tmp_path, path, PRODUCER)
    _write(tmp_path, "pkg/service.py", CONSUMER)
    rendered = caller.render(tmp_path, path, NEW_PRODUCER)
    assert rendered is not None
    block, marker, key, digest = rendered
    assert block == (
        "[CALLER FOR pkg/store.py]\n"
        "At pkg/service.py::Service.save, the source returns self.backend.save(key). "
        "In pkg/store.py::Store.save, the source writes self.entries[key], self.total. "
        "Binding basis: self.backend <- store: Backend; from .store import Store as Backend."
    )
    assert marker == block.splitlines()[0]
    assert key == "caller:pkg/store.py"
    assert digest == sha256(block.encode("utf-8")).hexdigest()
    assert caller.render(tmp_path, path, NEW_PRODUCER + "\n# comment\n") == rendered
    previous = caller.render(tmp_path, path, PRODUCER)
    assert previous is not None and previous[2] == key and previous[3] != digest


@pytest.mark.parametrize("previous", ["broken !", None])
def test_new_consumer_overlays_missing_or_unparseable_disk_source(tmp_path: Path, previous: str | None) -> None:
    path = "pkg/service.py"
    if previous is not None:
        _write(tmp_path, path, previous)
    _write(tmp_path, "pkg/store.py", PRODUCER)
    rendered = caller.render(tmp_path, path, CONSUMER)
    assert rendered is not None
    assert rendered[1] == "[CALLER FOR pkg/service.py]"
    assert "the source writes self.old[key]" in rendered[0]


@pytest.mark.parametrize("unresolved", [
    CONSUMER.replace(': "Backend"', ""),
    CONSUMER.replace('store: "Backend"', '*store: "Backend"'),
    CONSUMER.replace("owner.backend = store", "store = get_store()\n        owner.backend = store"),
    CONSUMER.replace("return self.backend.save(key)", "self.backend = other\n        return self.backend.save(key)"),
    CONSUMER.replace("return self.backend.save(key)", "self = other\n        return self.backend.save(key)"),
    CONSUMER.replace("return self.backend.save(key)", "return wrap(self.backend.save(key))"),
    CONSUMER.replace("from .store", "from .outside"),
    CONSUMER + "\nBackend = other\n",
])
def test_unresolved_fields_emit_nothing(tmp_path: Path, unresolved: str) -> None:
    _write(tmp_path, "pkg/service.py", unresolved)
    assert caller.render(tmp_path, "pkg/store.py", NEW_PRODUCER) is None


def test_awaited_local_import_through_package_reexport_in_src_layout(tmp_path: Path) -> None:
    _write(tmp_path, "src/pkg/__init__.py", "from .store import save as write\n")
    _write(tmp_path, "src/pkg/service.py",
           "async def run(state):\n    from pkg import write as commit\n    return await commit(state)\n")
    rendered = caller.render(tmp_path, "src/pkg/store.py", "async def save(state):\n    state.total = 1\n")
    assert rendered is not None
    assert rendered[0].splitlines()[1] == (
        "At src/pkg/service.py::run, the source returns await commit(state). "
        "In src/pkg/store.py::save, the source writes state.total. Binding basis: from pkg import write as commit."
    )


@pytest.mark.parametrize("body", [
    "def run(save):\n    return save(state)\n",
    "def run():\n    return save(state)\n    from pkg.store import save\n",
    "def run():\n    save = fallback\n    return save(state)\n",
    "def run():\n    def nested():\n        return save(state)\n    return nested()\n",
])
def test_shadowed_and_nested_returns_are_not_attributed(tmp_path: Path, body: str) -> None:
    _write(tmp_path, "pkg/service.py", "from pkg.store import save\n" + body)
    assert caller.render(tmp_path, "pkg/store.py", "def save(state):\n    state.total = 1\n") is None


@pytest.mark.parametrize("other", [
    "from . import save\n",
    "from pkg.save import save\n",
])
def test_cyclic_and_expanding_import_aliases_emit_nothing(tmp_path: Path, other: str) -> None:
    _write(tmp_path, "pkg/__init__.py", other)
    new_source = "from pkg import save\n\ndef run(state):\n    return save(state)\n"
    assert caller.render(tmp_path, "consumer.py", new_source) is None


def test_ambiguous_module_names_emit_nothing(tmp_path: Path) -> None:
    new_source = "def save(state):\n    state.total = 1\n"
    _write(tmp_path, "pkg/store/__init__.py", new_source)
    _write(tmp_path, "pkg/service.py", "import pkg.store\n\ndef run(state):\n    return pkg.store.save(state)\n")
    assert caller.render(tmp_path, "pkg/store.py", new_source) is None


def test_one_record_prefers_a_written_definition_in_the_edited_file(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/downstream.py", "def persist(state):\n    state.total = 1\n")
    for path in ("pkg/z.py", "pkg/b.py"):
        _write(tmp_path, path, "from pkg.service import run\n\ndef start(state):\n    return run(state)\n")
    _write(tmp_path, "pkg/a.py", "from pkg.service import read\n\ndef start(state):\n    return read(state)\n")
    source = (
        "from pkg.downstream import persist\n\n"
        "def run(state):\n    state.active = True\n    return persist(state)\n\n"
        "def read(state):\n    return state.active\n"
    )
    rendered = caller.render(tmp_path, "pkg/service.py", source)
    assert rendered is not None
    assert rendered[0].count("the source returns") == 1
    assert "At pkg/b.py::start" in rendered[0]
    assert "In pkg/service.py::run, the source writes state.active" in rendered[0]


def test_no_writes_are_only_evidence_for_the_edited_definition(tmp_path: Path) -> None:
    producer = "def save(state):\n    return state\n"
    consumer = "from pkg.store import save\n\ndef run(state):\n    return save(state)\n"
    _write(tmp_path, "pkg/store.py", producer)
    _write(tmp_path, "pkg/service.py", consumer)
    assert caller.render(tmp_path, "pkg/service.py", consumer) is None
    rendered = caller.render(tmp_path, "pkg/store.py", producer)
    assert rendered is not None and "the source writes no attribute or subscript targets" in rendered[0]


def test_scan_excludes_tests_links_and_special_files(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    for path in ("tests/service.py", "pkg/tests/service.py", "pkg/test_service.py", "pkg/service_test.py"):
        _write(root, path, CONSUMER)
        assert caller.render(root, path, CONSUMER) is None
    outside = _write(tmp_path, "outside/service.py", CONSUMER)
    (root / "pkg/service.py").symlink_to(outside)
    (root / "linked").symlink_to(outside.parent, target_is_directory=True)
    os.mkfifo(root / "pkg/special.py")
    assert caller.render(root, "pkg/store.py", NEW_PRODUCER) is None
    assert caller.render(root, "pkg/service.py", CONSUMER) is None
    assert caller.render(root, "linked/service.py", CONSUMER) is None
    assert caller.render(root, "pkg/special.py", CONSUMER) is None
    assert caller.render(root, "../outside/service.py", CONSUMER) is None


def test_new_syntax_error_never_uses_old_source(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/service.py", CONSUMER)
    _write(tmp_path, "pkg/store.py", PRODUCER)
    assert caller.render(tmp_path, "pkg/store.py", "broken !") is None


def test_utf8_budget_includes_the_full_header(tmp_path: Path) -> None:
    path = "pkg/cafés.py"
    target = "é" * 240
    arg = "ø" * 240
    _write(tmp_path, "pkg/service.py", f"from .cafés import save\n\ndef run():\n    return save('{arg}')\n")
    rendered = caller.render(tmp_path, path, f"def save(state):\n    state.{target} = True\n")
    assert rendered is not None
    block, marker, _, _ = rendered
    assert len(block.encode("utf-8")) <= 400
    assert marker == block.splitlines()[0] == "[CALLER FOR pkg/cafés.py]"
    assert "…" in block and "�" not in block
    assert block.endswith("Binding basis: from .cafés import save.")


def test_long_owner_path_keeps_caller_evidence(tmp_path: Path) -> None:
    folder = "/".join(["nested_" * 24] * 3)
    path = f"{folder}/store.py"
    _write(tmp_path, f"{folder}/service.py", CONSUMER)
    rendered = caller.render(tmp_path, path, NEW_PRODUCER)
    assert rendered is not None
    block, marker, key, _ = rendered
    assert marker == block.splitlines()[0]
    assert marker.startswith("[CALLER FOR ") and "…" in marker
    assert key == f"caller:{path}"
    assert "the source writes self.entries[key], self.total." in block
    assert "::Service.save" in block and "::Store.save" in block
    assert len(block.encode("utf-8")) <= 400


def test_header_that_cannot_fit_is_not_truncated(tmp_path: Path) -> None:
    folder = "é" * 200
    source = "def save(state):\n    state.total = 1\n"
    assert caller.render(tmp_path, f"{folder}/store.py", source) is None


@pytest.fixture
def slot(monkeypatch: pytest.MonkeyPatch) -> Mock:
    offer = Mock()
    monkeypatch.setitem(sys.modules, "kernel_mg_slot", SimpleNamespace(offer=offer))
    return offer


def test_switch_is_default_off_and_uses_the_standard_truth_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(caller.SWITCH, raising=False)
    assert not caller.enabled()
    for value in ("on", "1", " True "):
        assert caller.enabled({caller.SWITCH: value})
    for value in ("yes", "off", "0", ""):
        assert not caller.enabled({caller.SWITCH: value})


def test_hook_off_and_ineligible_tools_do_not_consume_first_edit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                             slot: Mock) -> None:
    path = "pkg/store.py"
    _write(tmp_path, "pkg/service.py", CONSUMER)
    owner = SimpleNamespace(journal=Mock())
    monkeypatch.delenv(caller.SWITCH, raising=False)
    assert caller.hook_caller(owner, {}, "", tmp_path, "edit", path, NEW_PRODUCER) is None
    monkeypatch.setenv(caller.SWITCH, "on")
    assert caller.hook_caller(owner, {}, "", tmp_path, "read", path, NEW_PRODUCER) is None
    slot.assert_not_called()
    owner.journal.emit.assert_not_called()

    rendered = caller.render(tmp_path, path, NEW_PRODUCER)
    assert rendered is not None
    block, marker, key, digest = rendered
    assert caller.hook_caller(owner, {}, "", tmp_path, "edit", tmp_path / path, NEW_PRODUCER) is None
    slot.assert_called_once_with("mg_caller", block, marker, 3, key, digest, owner)
    owner.journal.emit.assert_called_once_with("mg_caller_offered", path=path, tool="edit",
                                              block_bytes=len(block.encode("utf-8")))

    caller.hook_caller(owner, {}, "", tmp_path, "str_replace", path, PRODUCER)
    assert slot.call_count == 1
    caller.hook_caller(SimpleNamespace(journal=Mock()), {}, "", tmp_path, "file_create", path, PRODUCER)
    assert slot.call_count == 2


def test_first_unresolved_edit_counts_and_other_paths_remain_eligible(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                     slot: Mock) -> None:
    _write(tmp_path, "pkg/store.py", PRODUCER)
    _write(tmp_path, "pkg/service.py", CONSUMER)
    monkeypatch.setenv(caller.SWITCH, "on")
    owner = SimpleNamespace(journal=Mock())
    caller.hook_caller(owner, {}, "", tmp_path, "edit", "pkg/store.py", "class Store: pass\n")
    caller.hook_caller(owner, {}, "", tmp_path, "edit", "pkg/store.py", NEW_PRODUCER)
    slot.assert_not_called()
    owner.journal.emit.assert_not_called()
    caller.hook_caller(owner, {}, "", tmp_path, "edit", "pkg/service.py", CONSUMER)
    assert slot.call_count == 1


def test_hook_fails_open_without_exposing_exception_detail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           slot: Mock) -> None:
    _write(tmp_path, "pkg/service.py", CONSUMER)
    monkeypatch.setenv(caller.SWITCH, "on")
    slot.side_effect = RuntimeError("internal detail")
    journal = Mock()
    assert caller.hook_caller(SimpleNamespace(journal=journal), {}, "", tmp_path, "edit",
                              "pkg/store.py", NEW_PRODUCER) is None
    journal.emit.assert_called_once_with("mg_caller_failed", error_type="RuntimeError")
    journal.emit.side_effect = OSError
    assert caller.hook_caller(SimpleNamespace(journal=journal), {}, "", tmp_path, "edit",
                              "pkg/store.py", NEW_PRODUCER) is None
