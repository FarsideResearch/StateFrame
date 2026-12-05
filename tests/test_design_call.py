"""Tests for the pre-solve design call (stateframe.engine.kernel_design_call).

Covers public test collection and budget, the exact prompt and body shapes, on-disk cache replay, provider failure
degradation, the env switch, and the solver-facing message wrapper.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pytest

import kernel_design_call as dc


class _Journal:
    """Collects journal.emit(kind, **fields) calls for assertions."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def emit(self, kind: str, **fields: Any) -> None:
        self.events.append((kind, fields))

    def kinds(self) -> list[str]:
        return [kind for kind, _ in self.events]


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _two_file_root(root: Path) -> None:
    _write(root / "tests" / "test_a.py", "a body\n")
    _write(root / "tests" / "test_b.py", "b body\n")


def test_collect_tests_orders_files_and_skips_excluded(tmp_path: Path) -> None:
    _two_file_root(tmp_path)
    _write(tmp_path / "tests" / "__init__.py", "init\n")
    _write(tmp_path / "tests" / "__pycache__" / "x.py", "cache\n")
    _write(tmp_path / "tests" / "_witness" / "w.py", "witness\n")
    _write(tmp_path / "tests" / "notes.txt", "not python\n")

    assert dc.collect_tests(tmp_path) == (
        "=== tests/test_a.py ===\na body\n\n=== tests/test_b.py ===\nb body\n\n"
    )


def test_collect_tests_walks_subdirs_after_top_level_files(tmp_path: Path) -> None:
    _write(tmp_path / "tests" / "sub" / "test_z.py", "z\n")
    _write(tmp_path / "tests" / "test_m.py", "m\n")

    assert dc.collect_tests(tmp_path) == "=== tests/test_m.py ===\nm\n\n=== tests/sub/test_z.py ===\nz\n\n"


def test_collect_tests_missing_dir_returns_empty(tmp_path: Path) -> None:
    assert dc.collect_tests(tmp_path) == ""


def test_build_prompt_exact(tmp_path: Path) -> None:
    expected = "Task:\nDo X\n\nPublic tests:\nT\n\n" + dc.PROMPT_TAIL
    assert dc.build_prompt("Do X", "T") == expected


def test_build_body_has_no_tools_and_is_deterministic() -> None:
    body = dc.build_body("PROMPT", 123)

    assert "tools" not in body
    assert body == {
        "messages": [{"role": "user", "content": "PROMPT"}],
        "max_tokens": 123,
        "temperature": 0,
        "reasoning_budget_tokens": 4096,  # bounded thinking budget of the design call
    }


def test_run_calls_provider_once_then_replays_from_cache(tmp_path: Path) -> None:
    _two_file_root(tmp_path)
    cache_dir = tmp_path / "cache"
    calls: list[dict[str, Any]] = []

    def provider(body: dict[str, Any]) -> str:
        calls.append(body)
        return "  design text with spacing \n"

    journal = _Journal()
    note = dc.run("issue", tmp_path, provider, cache_dir=cache_dir, model="m1", journal=journal)

    assert note == "  design text with spacing \n"
    assert len(calls) == 1
    assert calls[0]["model"] == "m1"
    assert "tools" not in calls[0]
    kind, fields = journal.events[-1]
    assert kind == "design_call"
    assert fields["cached"] is False
    assert fields["chars"] == len(note)
    assert fields["prompt_chars"] == len(calls[0]["messages"][0]["content"])

    key = dc.cache_key("issue", dc.collect_tests(tmp_path), "m1")
    assert (cache_dir / f"{key}.txt").read_text(encoding="utf-8") == note
    assert not [p for p in cache_dir.iterdir() if p.suffix == ".tmp"]

    def exploding(body: dict[str, Any]) -> str:
        raise AssertionError("provider must not run on a cache hit")

    replay_journal = _Journal()
    replayed = dc.run("issue", tmp_path, exploding, cache_dir=cache_dir, model="m1", journal=replay_journal)

    assert replayed == note
    assert replay_journal.events == [("design_call", {"cached": True, "chars": len(note)})]


def test_cache_key_changes_with_issue_tests_and_model() -> None:
    base = dc.cache_key("issue", "tests", "model")

    assert dc.cache_key("issue", "tests", "model") == base
    assert dc.cache_key("other", "tests", "model") != base
    assert dc.cache_key("issue", "other", "model") != base
    assert dc.cache_key("issue", "tests", "other") != base
    assert len(base) == 64


def test_provider_exception_returns_none_and_journals(tmp_path: Path) -> None:
    _two_file_root(tmp_path)
    cache_dir = tmp_path / "cache"

    def boom(body: dict[str, Any]) -> str:
        raise RuntimeError("upstream down")

    journal = _Journal()
    assert dc.run("issue", tmp_path, boom, cache_dir=cache_dir, journal=journal) is None
    assert journal.events == [("design_call_failed", {"error_type": "RuntimeError"})]
    assert not cache_dir.exists() or not any(cache_dir.iterdir())


@pytest.mark.parametrize("reply", ["", "   \n", {"x": 1}, None, 42])
def test_non_string_or_blank_reply_returns_none(tmp_path: Path, reply: object) -> None:
    journal = _Journal()

    assert dc.run("issue", tmp_path, lambda body: reply, journal=journal) is None
    assert journal.events == [("design_call_failed", {"reason": "EMPTY"})]


def test_empty_issue_returns_none_without_calling_provider(tmp_path: Path) -> None:
    def provider(body: dict[str, Any]) -> str:
        raise AssertionError("provider must not be called for an empty issue")

    assert dc.run("   \n", tmp_path, provider) is None


def test_enabled_reads_mapping_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert dc.enabled({}) is False
    assert dc.enabled({dc.SWITCH: "off"}) is False
    assert dc.enabled({dc.SWITCH: "on"}) is True
    assert dc.enabled({dc.SWITCH: " TRUE "}) is True
    assert dc.enabled({dc.SWITCH: "1"}) is True

    monkeypatch.delenv(dc.SWITCH, raising=False)
    assert dc.enabled() is False
    monkeypatch.setenv(dc.SWITCH, "on")
    assert dc.enabled() is True


def test_switch_read_is_literal_in_source() -> None:
    source = Path(dc.__file__).read_text(encoding="utf-8")
    assert 'os.environ.get("STATEFRAME_DESIGN_CALL"' in source


def test_message_wraps_note_as_user_turn() -> None:
    assert dc.message("NOTE") == {"role": "user", "content": dc.NOTE_PREFIX + "NOTE"}


def test_collect_tests_scales_and_respects_budget(tmp_path: Path) -> None:
    for pkg in range(50):
        for idx in range(100):
            _write(tmp_path / "tests" / f"pkg{pkg:02d}" / f"test_{idx:03d}.py", "x = 1\n" * 16)

    started = time.process_time()
    result = dc.collect_tests(tmp_path)
    elapsed = time.process_time() - started

    assert elapsed < 10, elapsed  # CPU seconds: load-robust under -n 16
    assert len(result.encode("utf-8")) <= dc.TESTS_BUDGET_BYTES
    assert result.startswith("=== tests/pkg00/test_000.py ===\n")


@pytest.mark.skipif(os.name == "nt", reason="symlink creation needs privileges on Windows")
def test_symlinked_test_file_is_skipped(tmp_path: Path) -> None:
    real = tmp_path / "outside.py"
    real.write_text("secret = 1\n", encoding="utf-8")
    _write(tmp_path / "tests" / "test_real.py", "real\n")
    os.symlink(real, tmp_path / "tests" / "test_link.py")

    result = dc.collect_tests(tmp_path)

    assert "test_link.py" not in result
    assert "secret" not in result
    assert result == "=== tests/test_real.py ===\nreal\n\n"


def test_prompt_spec_default_and_tail_file(tmp_path):
    assert dc.prompt_spec({}) == dc.PROMPT_TAIL
    tail = tmp_path / "tail.txt"
    tail.write_text("Name the concrete mechanism for each clause.", encoding="utf-8")
    spec = dc.prompt_spec({dc.PROMPT_FILE_ENV: str(tail)})
    assert dc.build_prompt("I", "T", spec) == "Task:\nI\n\nPublic tests:\nT\n\nName the concrete mechanism for each clause."


def test_prompt_full_template_is_literal_not_format(tmp_path):
    tpl = tmp_path / "tpl.txt"
    tpl.write_text("Issue: {task}\nTests: {tests}\nDesign it.", encoding="utf-8")
    spec = dc.prompt_spec({dc.PROMPT_FILE_ENV: str(tpl)})
    tests = "def f(): return {'a': 1} {task}"
    assert dc.build_prompt("X {tests}", tests, spec) == "Issue: X {tests}\nTests: " + tests + "\nDesign it."


@pytest.mark.parametrize("content", [None, b"", b"   \n", b"\xff\xfe", b"x" * 64_001])
def test_unusable_prompt_file_is_refused_not_defaulted(tmp_path, content):
    path = tmp_path / "p.txt"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(dc.PromptUnavailable):
        dc.prompt_spec({dc.PROMPT_FILE_ENV: str(path)})


def test_run_refuses_on_bad_prompt_file_and_key_tracks_prompt(tmp_path, monkeypatch):
    monkeypatch.setenv(dc.PROMPT_FILE_ENV, str(tmp_path / "missing.txt"))
    events = []
    journal = type("J", (), {"emit": lambda self, kind, **f: events.append((kind, f))})()
    called = []
    assert dc.run("1. x", tmp_path, lambda body: called.append(body) or "n", journal=journal) is None
    assert not called and events[0][1]["reason"] == "PROMPT_UNAVAILABLE"
    assert dc.cache_key("i", "t", "m", "a") != dc.cache_key("i", "t", "m", "b")


def test_prompt_env_literal_for_switch_registry():
    import inspect
    assert 'os.environ.get("STATEFRAME_DESIGN_CALL_PROMPT")' in inspect.getsource(dc)
