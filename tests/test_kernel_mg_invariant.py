from __future__ import annotations

import sys
from hashlib import sha256
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import kernel_mg_invariant as invariant

PATH = "pkg/cache.py"
SOURCE = "class Cache:\n    def flush(self):\n        self.pending.clear()\n"
CLAUSE = "The pending queue must not retain expired entries."
ISSUE = f"1. {CLAUSE}"
MARKER = f"[INVARIANT FOR {PATH}]"
BLOCK = f"{MARKER}\nIssue clause 1: {CLAUSE} Writes here: Cache.flush: self.pending."


@pytest.fixture
def offer(monkeypatch: pytest.MonkeyPatch) -> Mock:
    offer = Mock()
    monkeypatch.setitem(sys.modules, "kernel_mg_slot", SimpleNamespace(offer=offer))
    monkeypatch.setenv(invariant.SWITCH, "on")
    return offer


def test_renders_verbatim_issue_and_stable_node(tmp_path: Path) -> None:
    first = invariant.render(tmp_path, PATH, SOURCE, ISSUE)
    assert first == (BLOCK, MARKER, f"invariant:{PATH}", sha256(BLOCK.encode()).hexdigest())
    assert invariant.render(tmp_path, PATH, SOURCE + "\n# comment\n", ISSUE) == first

    changed = invariant.render(tmp_path, PATH, SOURCE, ISSUE.replace("expired", "stale"))
    assert changed is not None
    assert changed[1:3] == first[1:3]
    assert changed[3] != first[3]
    other = invariant.render(tmp_path, "pkg/other.py", SOURCE, ISSUE)
    assert other is not None
    assert other[1] != first[1] and other[2] != first[2]


def test_matches_class_method_and_attribute_names(tmp_path: Path) -> None:
    source = dedent("""\
        class HTTPQueue:
            async def flush_cache(self):
                self.buffer.pending_items.append(1)
                self.buffer.pending_items.pop()
                self.counter += 1

            def reset(self, /):
                del self.pending_items[0]
                self.pending_items[1] = 'updated'
                self.ready: bool = True

        class Other:
            def reset(self):
                self.backlog = []
        """)
    for name, writes in (
        ("HTTP queue", "HTTPQueue.flush_cache: self.buffer.pending_items self.counter; "
         "HTTPQueue.reset: self.pending_items self.ready"),
        ("flush cache", "HTTPQueue.flush_cache: self.buffer.pending_items self.counter"),
        ("pending items", "HTTPQueue.flush_cache: self.buffer.pending_items; HTTPQueue.reset: self.pending_items"),
    ):
        clause = f"The {name} must not lose entries!"
        result = invariant.render(tmp_path, PATH, source, f"  3) {clause}")
        assert result is not None
        assert result[0] == f"{MARKER}\nIssue clause 3: {clause} Writes here: {writes}."


@pytest.mark.parametrize("issue", [
    "The pending queue must not retain entries.",
    "1. The pending queue should log removals.",
    "1. The pendingness flag must not change.",
    "1. The other queue must not change.\n# pending",
    "1. The other queue must not change.\n\nThe pending queue is immutable.",
])
def test_requires_matching_numbered_invariant(tmp_path: Path, issue: str) -> None:
    assert invariant.render(tmp_path, PATH, SOURCE, issue) is None


def test_preserves_multiline_clause(tmp_path: Path) -> None:
    issue = "7. In flush,\n   the pending queue is always empty\n\n8. Unrelated."
    result = invariant.render(tmp_path, PATH, SOURCE, issue)
    assert result is not None
    assert result[0] == (
        f"{MARKER}\nIssue clause 7: In flush,\n   the pending queue is always empty."
        " Writes here: Cache.flush: self.pending."
    )


def test_reads_only_applied_source_and_ignores_other_scopes(tmp_path: Path) -> None:
    existing = tmp_path / PATH
    existing.parent.mkdir()
    existing.write_text(SOURCE, encoding="utf-8")
    source = dedent("""\
        class Cache:
            def flush(self):
                self.pending: list
                self.pending.copy()
                record.pending = []
                def nested(self):
                    self.pending.clear()
                delayed = lambda: self.pending.clear()
                return self.pending

        def free_function(self):
            self.pending = []
        """)
    assert invariant.render(tmp_path, PATH, source, ISSUE) is None
    assert invariant.render(tmp_path, PATH, "class Cache:\n    def broken(", ISSUE) is None


@pytest.mark.parametrize("path", [
    "tests/cache.py", "pkg/tests/cache.py", "pkg/test_cache.py", "pkg/cache_test.py", "pkg/conftest.py",
    "pkg/_witness/cache.py", "pkg/__init__.py", "pkg/cache.txt", "../cache.py", "/cache.py",
    "@virtual/cache.py", "pkg\\cache.py", "pkg/in\nvalid.py", "",
])
def test_rejects_ineligible_paths(tmp_path: Path, path: str) -> None:
    assert invariant.render(tmp_path, path, SOURCE, ISSUE) is None


def test_byte_budget_keeps_whole_sites_and_verbatim_clauses(tmp_path: Path) -> None:
    base_issue = "1. Cache is always stable."
    base_block = f"{MARKER}\nIssue clause 1: Cache is always stable. Writes here: Cache.flush: self.a."
    room = 400 - len(base_block.encode()) - 1
    padding = "é" * (room // 2) + "x" * (room % 2)
    issue = base_issue.replace("stable", f"stable {padding}")
    source = SOURCE.replace("self.pending.clear()", "self.a = self.z = 1")

    result = invariant.render(tmp_path, PATH, source, issue)
    assert result is not None
    assert result[0] == base_block.replace("stable", f"stable {padding}")
    assert len(result[0].encode("utf-8")) == 400
    overflow = issue.replace("stable", "stable é")
    clipped = invariant.render(tmp_path, PATH, source, overflow + "\n2. Cache is immutable.")
    assert clipped is not None
    assert "… (issue clause 1; re-read it in the task) Writes here: Cache.flush: self.a." in clipped[0]
    assert len(clipped[0].encode("utf-8")) <= invariant.MAX_BLOCK_BYTES


def test_first_sentence_fits_and_matching_uses_full_clause(tmp_path: Path) -> None:
    first = "The cache keeps a café checkpoint."
    clause = f"{first} {'Checkpoint details ' * 70} Cache.flush must always preserve pending."
    rendered = invariant.render(tmp_path, PATH, SOURCE, f"7. {clause}")
    assert rendered is not None
    assert rendered[0] == f"{MARKER}\nIssue clause 7: {first} Writes here: Cache.flush: self.pending."


def test_long_path_and_write_site_fit(tmp_path: Path) -> None:
    path = "/".join(["nested_" * 24] * 3 + ["cache.py"])
    attribute = "pending_" + "é" * 220
    source = f"class Cache:\n    def flush(self):\n        self.{attribute} = 1"
    rendered = invariant.render(tmp_path, path, source, "1. Cache.flush must always preserve data.")
    assert rendered is not None
    block, marker, key, _ = rendered
    assert block.startswith(f"{marker}\nIssue clause 1: ")
    assert marker.startswith("[INVARIANT FOR ") and "…" in marker
    assert "Writes here: Cache.flush: self.pending_" in block
    assert key == f"invariant:{path}"
    assert len(block.encode("utf-8")) <= invariant.MAX_BLOCK_BYTES


def test_switch_defaults_off_and_accepts_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(invariant.SWITCH, raising=False)
    assert not invariant.enabled()
    assert not invariant.enabled({})
    assert all(invariant.enabled({invariant.SWITCH: value}) for value in (" on ", "1", "TRUE"))
    assert not invariant.enabled({invariant.SWITCH: "yes"})


def test_hook_offers_once_per_path_per_run(tmp_path: Path, offer: Mock) -> None:
    measurement = SimpleNamespace(journal=Mock())
    issue = {"_bridge_ordinary_brief": ISSUE, "msg": "unrelated"}
    result = invariant.hook_invariant(measurement, issue, "unrelated", tmp_path, "str_replace",
                                      str(tmp_path / PATH), SOURCE)
    assert result is None
    offer.assert_called_once_with("mg_invariant", BLOCK, MARKER, 3, f"invariant:{PATH}",
                                  sha256(BLOCK.encode()).hexdigest(), measurement)
    measurement.journal.emit.assert_called_once_with("mg_invariant_offered", path=PATH, tool="str_replace",
                                                     block_bytes=len(BLOCK.encode()))

    invariant.hook_invariant(measurement, {}, ISSUE, tmp_path, "edit", f"./{PATH}", SOURCE + "# later edit\n")
    offer.assert_called_once()
    invariant.hook_invariant(measurement, {}, ISSUE, tmp_path, "file_create", "pkg/other.py", SOURCE)
    invariant.hook_invariant(SimpleNamespace(journal=Mock()), {}, ISSUE, tmp_path, "edit", PATH, SOURCE)
    assert offer.call_count == 3


def test_only_eligible_enabled_calls_consume_first_edit(
    tmp_path: Path, offer: Mock, monkeypatch: pytest.MonkeyPatch,
) -> None:
    measurement = SimpleNamespace(journal=Mock())
    monkeypatch.setenv(invariant.SWITCH, "off")
    invariant.hook_invariant(measurement, {}, ISSUE, tmp_path, "edit", PATH, SOURCE)
    monkeypatch.setenv(invariant.SWITCH, "on")
    invariant.hook_invariant(measurement, {}, ISSUE, tmp_path, "read", PATH, SOURCE)
    invariant.hook_invariant(measurement, {}, ISSUE, tmp_path, "edit", "tests/cache.py", SOURCE)
    assert not hasattr(measurement, "mg_invariant_fired")
    offer.assert_not_called()

    invariant.hook_invariant(measurement, {"msg": ISSUE}, "unrelated", tmp_path, "edit", PATH, "pass\n")
    invariant.hook_invariant(measurement, {}, ISSUE, tmp_path, "edit", PATH, SOURCE)
    offer.assert_not_called()


def test_hook_fails_open_if_slot_or_journal_raises(tmp_path: Path, offer: Mock) -> None:
    offer.side_effect = RuntimeError("internal detail")
    measurement = SimpleNamespace(journal=Mock())
    assert invariant.hook_invariant(measurement, {}, ISSUE, tmp_path, "edit", PATH, SOURCE) is None
    measurement.journal.emit.assert_called_once_with("mg_invariant_failed", error_type="RuntimeError")

    measurement.journal.emit.side_effect = RuntimeError("journal unavailable")
    assert invariant.hook_invariant(measurement, {}, ISSUE, tmp_path, "edit", "pkg/other.py", SOURCE) is None
