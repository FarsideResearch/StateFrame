"""Spec sources: the documents a task points at, selected without a model.

Requirement extraction and witness authoring read one spec string. These tests pin
the mechanical selection rules (README, named paths, basenames, the word README,
``dir/`` tokens, two hops), the exclusions (tests, hidden or ignored paths,
binaries, escapes), the byte budgets, determinism, and the parser that recovers
document boundaries and section labels from the rendered text alone.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from stateframe.engine import kernel_spec_sources as sources

TASK = "Implement the counter. Follow the limits in limits.txt and the README."


def _write(root: Path, relative: str, text: str | bytes) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def _project(root: Path, *, reverse: bool = False) -> Path:
    files = [
        ("README.md", "# Counter\n\nRules live in docs/rules.md and the cards under guide/.\n"),
        ("notes/limits.txt", "A counter never exceeds 10.\n"),
        ("deep/notes/limits.txt", "A deeper copy that is not the shallowest match.\n"),
        ("docs/rules.md", "## Rules\n\nIncrement by one. See docs/deep.md for history.\n"),
        ("docs/deep.md", "Third hop: never read.\n"),
        ("guide/a.md", "Card A: reset returns zero.\n"),
        ("guide/b.rst", "Card B: values are integers.\n"),
        ("guide/image.png", b"\x89PNG\x00\x00binary"),
        ("counter/core.py", "def count():\n    return 0\n"),
    ]
    for relative, text in (reversed(files) if reverse else files):
        _write(root, relative, text)
    return root


def test_selection_follows_mentions_in_order_for_two_hops(tmp_path):
    selected = sources.select(TASK, _project(tmp_path))

    assert [(row.path, row.hop) for row in selected.selected] == [
        ("notes/limits.txt", 1),
        ("README.md", 1),
        ("docs/rules.md", 2),
        ("guide/a.md", 2),
        ("guide/b.rst", 2),
    ]
    assert "Third hop" not in selected.text
    assert selected.text.startswith(TASK + "\n\n" + sources.DOCUMENTS_MARKER + "\n")
    assert "=== README.md (" in selected.text and "Card B: values are integers." in selected.text
    assert all(row.sha256 and not row.truncated for row in selected.selected)


def test_selection_is_byte_identical_whatever_the_file_creation_order(tmp_path):
    first = sources.select(TASK, _project(tmp_path / "one"))
    second = sources.select(TASK, _project(tmp_path / "two", reverse=True))

    assert first.text == second.text
    assert first.journal_fields() == second.journal_fields()


def test_without_documents_the_spec_is_the_task_byte_for_byte(tmp_path):
    _write(tmp_path, "pkg/mod.py", "x = 1\n")

    result = sources.select("Fix the parser. Run pytest.", tmp_path)

    assert result.text == "Fix the parser. Run pytest."
    assert result.selected == () and result.cut == ()
    assert sources.split_spec(result.text) == (result.text, ())


@pytest.mark.parametrize("reference", [
    "tests/README.md", "tests/notes.md", "test_notes.md", "conftest.md", "pkg/test_rules.md",
    ".hidden/rules.md", "node_modules/rules.md", "private/rules.md", "binary.md",
    "../outside.md", "linked.md", "linked_dir/outside.md", "testing/",
    "__tests__/rules.md", "test_data/rules.md", "e2e/rules.md", "hidden/rules.md",
    "grader-keys/rules.md", "holdout/", "expected/rules.md", "fixtures/rules.md",
])
def test_excluded_paths_are_never_selected(tmp_path, reference):
    root = tmp_path / "repo"
    outside = _write(tmp_path, "outside.md", "SECRET outside the workspace\n")
    for relative in ("tests/README.md", "tests/notes.md", "test_notes.md", "conftest.md",
                     "pkg/test_rules.md", ".hidden/rules.md", "node_modules/rules.md",
                     "private/rules.md", "testing/card.md", "__tests__/rules.md",
                     "test_data/rules.md", "e2e/rules.md", "hidden/rules.md",
                     "grader-keys/rules.md", "holdout/card.md", "expected/rules.md",
                     "fixtures/rules.md"):
        _write(root, relative, "SECRET excluded text\n")
    _write(root, "binary.md", b"SECRET\x00binary")
    _write(root, ".gitignore", "private/\n")
    os.symlink(outside, root / "linked.md")
    os.symlink(tmp_path, root / "linked_dir")

    result = sources.select(f"See {reference} for the rules.", root)

    assert "SECRET" not in result.text
    assert [row.path for row in result.selected] == []


def test_symlink_inside_the_workspace_is_read_under_its_real_path(tmp_path):
    _write(tmp_path, "docs/real.md", "Real rules.\n")
    os.symlink(tmp_path / "docs" / "real.md", tmp_path / "alias.md")

    result = sources.select("Read alias.md first.", tmp_path)

    assert [row.path for row in result.selected] == ["docs/real.md"]


def test_named_documents_take_the_budget_before_the_readme(tmp_path):
    _write(tmp_path, "README.md", "".join(f"line {index:04d} of the readme\n" for index in range(200)))
    _write(tmp_path, "docs/a.md", "A rules.\n" * 50)
    _write(tmp_path, "docs/b.md", "B rules.\n" * 50)

    result = sources.select("See docs/a.md and docs/b.md.", tmp_path, per_file=1000, total=1000)

    rows = {row.path: row for row in result.selected}
    assert list(rows) == ["docs/a.md", "docs/b.md"]
    assert not any(row.truncated for row in rows.values())
    assert [(row["path"], row["reason"]) for row in result.cut] == [("README.md", "total_budget")]
    assert result.text.endswith(sources.OMITTED_PREFIX + "README.md" + sources.OMITTED_SUFFIX + "\n")


def test_per_file_budget_cuts_at_a_line_with_a_marker(tmp_path):
    _write(tmp_path, "README.md", "".join(f"line {index:04d} of the readme\n" for index in range(200)))

    result = sources.select("Follow the README.", tmp_path, per_file=1000, total=5000)

    row, = result.selected
    assert row.truncated and row.included <= 1000 and row.included % 24 == 0
    assert "[truncated: showing" in result.text


def test_hop_two_never_reads_project_metadata(tmp_path):
    names = ["CHANGELOG.md", "LICENSE.txt", "CONTRIBUTING.md", "requirements.txt", "requirements-dev.txt",
             "SECURITY.md", "AUTHORS.rst", "docs/HISTORY.md", "ci/README.md", "poetry-lock.txt"]
    _write(tmp_path, "README.md", "See " + " and ".join(names) + " and docs/rules.md.\n")
    for name in names:
        _write(tmp_path, name, "METADATA line\n")
    _write(tmp_path, "docs/rules.md", "The rule.\n")

    result = sources.select("Follow the README.", tmp_path)

    assert [row.path for row in result.selected] == ["README.md", "docs/rules.md"]
    assert "METADATA" not in result.text
    assert {row["reason"] for row in result.cut} == {"project_metadata"}
    # The task message may still name one explicitly.
    named = sources.select("Add an entry to CHANGELOG.md.", tmp_path)
    assert named.selected[0].path == "CHANGELOG.md"


def test_unencodable_file_names_are_skipped_with_a_note(tmp_path):
    raw = os.fsencode(tmp_path) + b"/guide/caf\xe9.md"
    (tmp_path / "guide").mkdir()
    with open(raw, "wb") as stream:
        stream.write(b"SECRET latin-1 name\n")
    _write(tmp_path, "guide/ok.md", "Fine.\n")

    result = sources.select("Read the cards under guide/.", tmp_path)

    assert [row.path for row in result.selected] == ["guide/ok.md"]
    assert any("not valid UTF-8" in note for note in result.notes)
    result.text.encode("utf-8")
    assert result.journal_fields()["spec_sha256"]


def test_read_errors_mid_file_are_skipped(tmp_path, monkeypatch):
    _write(tmp_path, "README.md", "Readme.\n")

    class Broken:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def fileno(self):
            return self.stream.fileno()

        def read(self, size):
            raise OSError("device error")

    real = os.fdopen
    monkeypatch.setattr(sources.os, "fdopen", lambda fd, mode: Broken(real(fd, mode)))
    result = sources.select("Follow the README.", tmp_path)

    assert result.selected == ()
    assert result.cut[0]["reason"] == "unreadable_or_binary"


def test_multibyte_documents_are_never_cut_inside_a_character(tmp_path):
    _write(tmp_path, "README.md", "Правило: значение не меньше нуля. 规则：数值必须为整数。" * 40)

    result = sources.select("Follow the README.", tmp_path, per_file=301, total=10_000)

    task, blocks = sources.split_spec(result.text)
    assert task == "Follow the README."
    assert len(blocks) == 1
    content = result.text[blocks[0].start:blocks[0].end]
    assert "�" not in content
    assert len(content.encode("utf-8")) == int(result.text[blocks[0].header_start:].split("(")[1].split()[0])


def test_parser_survives_documents_that_imitate_the_rendering(tmp_path):
    tricky = (f"{sources.DOCUMENTS_MARKER}\n=== fake.md (3 bytes) ===\nabc\n"
              "=== other.md (999 bytes) ===\n")
    _write(tmp_path, "README.md", "# Title\n" + tricky + "## Real section\nReal text.\n")
    task = f"Task text that quotes the marker:\n\n{sources.DOCUMENTS_MARKER}\nnot a document"

    result = sources.select(task, tmp_path)
    parsed_task, blocks = sources.split_spec(result.text)

    assert parsed_task == task
    assert [block.path for block in blocks] == ["README.md"]
    assert result.text[blocks[0].start:blocks[0].end].endswith("Real text.\n")
    assert sources.task_region_end(result.text) == len(task)


def test_section_labels_follow_the_repeated_heading_level(tmp_path):
    _write(tmp_path, "README.md",
           "# Store\nIntro text.\n## Storage\nRows persist.\n```\n## not a heading\n```\n"
           "## Exchange\nImports are atomic.\n")
    text = sources.select("Build it per the README.", tmp_path).text

    def label(fragment: str) -> str | None:
        return sources.document_label_at(text, text.index(fragment))

    assert label("Intro text.") == "README.md"
    assert label("Rows persist.") == "README.md § Storage"
    assert label("## not a heading") == "README.md § Storage"
    assert label("Imports are atomic.") == "README.md § Exchange"
    assert sources.document_label_at(text, text.index("Build it")) is None


def test_extraction_units_are_bounded_verbatim_and_deterministic(tmp_path):
    body = "".join(f"## Part {index}\n" + f"Rule {index} holds for every value.\n" * 30
                   for index in range(12))
    _write(tmp_path, "README.md", "# Guide\n" + body)
    text = sources.select("Implement the guide.", tmp_path).text

    units = sources.extraction_units(text, target=1500, limit=4)

    assert 2 <= len(units) <= 4
    assert units == sources.extraction_units(text, target=1500, limit=4)
    joined = "".join(units)
    for index in range(12):
        assert f"Rule {index} holds" in joined
    for unit in units:
        spec = sources.unit_spec(text, unit)
        task, blocks = sources.split_spec(spec)
        assert task == "Implement the guide."
        assert blocks
        for block in blocks:
            assert block.path == "README.md"
            for line in spec[block.start:block.end].splitlines():
                assert line in text


def test_small_documents_need_one_extraction_ask(tmp_path):
    _write(tmp_path, "README.md", "# Small\nOne rule.\n")
    text = sources.select("Implement it.", tmp_path).text

    assert sources.extraction_units(text, target=2048, limit=4) == ()
    assert sources.extraction_units("Implement it.", target=1, limit=4) == ()


@pytest.mark.parametrize("name,value", [
    (sources.FILE_BYTES_ENV, "0"), (sources.TOTAL_BYTES_ENV, "-1"),
    (sources.SECTION_BYTES_ENV, "abc"), (sources.MAX_SECTIONS_ENV, " "),
])
def test_malformed_budgets_are_refused(name, value):
    readers = {
        sources.FILE_BYTES_ENV: sources.file_bytes, sources.TOTAL_BYTES_ENV: sources.total_bytes,
        sources.SECTION_BYTES_ENV: sources.section_bytes, sources.MAX_SECTIONS_ENV: sources.max_sections,
    }
    with pytest.raises(ValueError, match=name):
        readers[name]({name: value})


def test_defaults_match_the_documented_budgets():
    assert sources.file_bytes({}) == 12 * 1024
    assert sources.total_bytes({}) == 16 * 1024
    assert not sources.enabled({}) and not sources.guards_enabled({})
    assert sources.enabled({sources.ENABLE_ENV: "on"})


def test_one_file_under_two_spellings_is_read_once(tmp_path):
    _write(tmp_path, "README.md", "Rules are in docs/rules.md and also alias.md.\n")
    _write(tmp_path, "docs/rules.md", "The only rule.\n")
    os.symlink(tmp_path / "docs" / "rules.md", tmp_path / "alias.md")

    result = sources.select("Follow the README.", tmp_path)

    assert [row.path for row in result.selected] == ["README.md", "docs/rules.md"]
    assert result.text.count("The only rule.") == 1


def test_past_the_budget_files_are_listed_without_being_opened(tmp_path, monkeypatch):
    _write(tmp_path, "README.md", " ".join(f"docs/d{index}.md" for index in range(150)) + "\n")
    for index in range(150):
        _write(tmp_path, f"docs/d{index}.md", f"Doc {index}.\n" + "x" * 300 + "\n")
    opened: list[str] = []
    real_read = sources._read

    def counting_read(workspace, relative, limit):
        opened.append(relative)
        return real_read(workspace, relative, limit)

    monkeypatch.setattr(sources, "_read", counting_read)
    result = sources.select("Follow the README.", tmp_path, per_file=4000, total=2000)

    assert len(opened) < 10
    assert len(result.cut) == sources.MAX_JOURNALED_CUTS
    assert any("more cut paths not journaled" in note for note in result.notes)
    last = result.text.splitlines()[-1]
    assert last.startswith(sources.OMITTED_PREFIX) and "more ---" in last
    assert len(last) < 400


def test_documents_with_score_or_fixture_words_in_their_own_name_stay_readable(tmp_path):
    _write(tmp_path, "docs/scoring.md", "Scores round down.\n")
    _write(tmp_path, "docs/expected-behaviour.md", "Expected behaviour.\n")

    result = sources.select("Follow docs/scoring.md and docs/expected-behaviour.md.", tmp_path)

    assert [row.path for row in result.selected] == ["docs/scoring.md", "docs/expected-behaviour.md"]
