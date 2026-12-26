"""Source ownership must come from the exact document material in the extraction ask."""
from __future__ import annotations

import json
from types import SimpleNamespace

import kernel_requirement_accounting as accounting
import kernel_spec_obligations as spec
import kernel_spec_sources as sources
import pytest
from kernel_obligation_ledger import Ledger
from test_spec_sources_extraction import Journal, ScriptedProvider, _choice, _row

from stateframe.engine.probes import react_repair

TASK = "Preserve column names. Reject duplicate columns. Follow rules.md."
SHARED = "Keep the original order."
FRAGMENT = "empty rows."
RULES = ("Accept empty rows.", "Reject empty rows.")
LABELS = ("rules.md § Café", "rules.md § Archive")


@pytest.fixture(autouse=True)
def _document_settings(monkeypatch):
    monkeypatch.setenv(sources.ENABLE_ENV, "on")
    monkeypatch.setenv(sources.GUARDS_ENV, "on")
    monkeypatch.setenv(accounting.SWITCH, "on")
    monkeypatch.delenv(sources.SECTION_BYTES_ENV, raising=False)
    monkeypatch.delenv(sources.MAX_SECTIONS_ENV, raising=False)


def _document(*, split=True):
    padding = "A field may contain spaces.\r\n" * 40 if split else ""
    return "".join(f"# {label.split(' § ')[1]}\r\n\r\n{SHARED}\r\n\r\n{rule}\r\n{padding}"
                   for label, rule in zip(LABELS, RULES, strict=True))


def _extract(root, document, answers, *, task=TASK):
    (root / "rules.md").write_bytes(document.encode())
    runtime = SimpleNamespace(journal=Journal())
    text = react_repair._spec_source_text({"msg": task}, root, runtime)
    scripted = ScriptedProvider(*(_choice(rows) for rows in answers))
    rows = react_repair._extract_spec_obligation_rows(text, root, runtime, scripted)
    assert len(scripted.bodies) == len(answers)
    if len(answers) == 2:
        for i, prompt in enumerate(scripted.prompts):
            assert RULES[i] in prompt and RULES[1 - i] not in prompt
    return text, rows, runtime


def test_split_contexts_keep_independent_rows_dependencies_and_opposite_rules(tmp_path):
    assert spec.applicable(TASK, product_paths=("table.py",), check_paths=("test_table.py",),
                           runner_kind="pytest")
    answers = [
        [_row("O7", SHARED, SHARED), _row("O8", SHARED, SHARED),
         dict(_row("O9", rule, FRAGMENT), depends_on=["O8"])]
        for rule in RULES
    ]
    text, rows, runtime = _extract(tmp_path, _document(), answers)
    assert [(row.id, row.depends_on) for row in rows] == [
        ("O1", ()), ("O2", ("O1",)), ("O3", ()), ("O4", ("O3",))]
    assert [row.clause for row in rows] == [LABELS[0], LABELS[0], LABELS[1], LABELS[1]]
    assert [row.source["start"] for row in rows] == [
        text.index(SHARED), text.index(FRAGMENT), text.rindex(SHARED), text.rindex(FRAGMENT)]
    for row in rows:
        source = row.source
        assert text[source["start"]:source["end"]] == source["quote"]
    saved = runtime._spec_obligation_extraction_state[spec.STATE_KEY]
    restored = spec.SpecObligationState.from_state(json.loads(json.dumps(saved.to_state())))
    assert restored == saved and restored.model_extraction_succeeded
    ledger = Ledger(rows, spec_text=text)
    assert Ledger.from_state(ledger.to_state(), spec_text=text).open_items() == ledger.open_items()
    assert len(ledger.open_items()) == 4
    found = accounting.extraction(text, restored.obligations)
    assert found.gaps == () and not found.ambiguous
    block = accounting.render(found)
    assert block.count(SHARED) == 1 and "T1 occurs in" in block
    assert all(label in block for label in LABELS)
    assert all(rule in block for rule in RULES)


@pytest.mark.parametrize("author", [0, 1])
def test_one_answer_does_not_credit_the_other_section(tmp_path, author):
    document = _document()
    text = sources.render(TASK, [("rules.md", document)])
    wrong = text.rindex(SHARED) if author == 0 else text.index(SHARED)
    row = _row("O1", SHARED, SHARED, clause=LABELS[1 - author])
    row["source"].update(start=wrong, end=wrong + len(SHARED))
    answers = [[row] if i == author else [] for i in range(2)]
    actual, (item,), _ = _extract(tmp_path, document, answers)
    assert actual == text
    assert item.source["start"] == (text.index(SHARED) if author == 0 else text.rindex(SHARED))
    assert item.clause == LABELS[author]
    found = accounting.extraction(text, [item])
    assert found.gaps == (LABELS[1 - author],)
    assert "occurs in" not in accounting.render(found)


def test_one_prompt_cannot_locate_a_repeated_quote_even_with_claimed_offsets(tmp_path):
    document = _document(split=False)
    text = sources.render(TASK, [("rules.md", document)])
    row = _row("O1", SHARED, SHARED, clause=LABELS[1])
    start = text.rindex(SHARED)
    row["source"].update(start=start, end=start + len(SHARED))
    text, (item,), runtime = _extract(tmp_path, document, [[row]])
    assert item.source is None and item.clause not in LABELS
    assert accounting.extraction(text, [item]).gaps == LABELS
    assert runtime.journal.of("spec_obligations_extract")[0]["source_notes"]
    assert len(Ledger([item], spec_text=text).open_items()) == 1


@pytest.mark.parametrize("case", ["twice", "overlap", "task", "unseen", "header", "spelling", "absent"])
def test_no_source_credit_without_one_literal_in_the_visible_body(tmp_path, case):
    document = _document()
    task = TASK
    quote = SHARED
    if case == "twice":
        document = document.replace(SHARED, SHARED + " " + SHARED, 1)
    elif case == "overlap":
        document = document.replace(SHARED, "ababa", 1)
        quote = "aba"
    elif case == "task":
        task += " " + SHARED
    elif case == "unseen":
        quote = RULES[1]
    elif case == "header":
        quote = "rules.md ("
    elif case == "spelling":
        quote = SHARED.lower()
    elif case == "absent":
        quote = ""
    row = _row("O1", SHARED, quote, clause=LABELS[1])
    text, (item,), _ = _extract(tmp_path, document, [[row], []], task=task)
    assert item.source is None
    found = accounting.extraction(text, [item])
    assert found.gaps == LABELS and not found.items
    assert len(Ledger([item], spec_text=text).open_items()) == 1


def test_ambiguous_group_cannot_borrow_a_later_confirmed_location(tmp_path):
    row = _row("O1", SHARED, SHARED)
    document = _document().replace(SHARED, SHARED + " " + SHARED, 1)
    text, (uncertain, confirmed), _ = _extract(tmp_path, document, [[row], [row]])
    assert uncertain.source is None
    assert confirmed.source["start"] == text.rindex(SHARED)
    found = accounting.extraction(text, [uncertain, confirmed])
    assert found.gaps == LABELS[:1] and found.unquoted == 1
    assert "occurs in" not in accounting.render(found)


def test_prior_unseen_restatement_does_not_mask_one_visible_source(tmp_path):
    row = _row("O1", RULES[1], RULES[1])
    text, (item,), runtime = _extract(tmp_path, _document(), [[row], [row]])
    assert item.source["start"] == text.index(RULES[1])
    assert item.clause == LABELS[1]
    assert runtime.journal.of("spec_obligations_extract")[0]["merge"]["duplicate"] == 1


def test_one_ask_with_two_distinct_longer_quotes_retains_both_sections(tmp_path):
    answers = [[_row("O1", RULES[0], RULES[0]), _row("O2", RULES[1], RULES[1])]]
    text, rows, runtime = _extract(tmp_path, _document(split=False), answers)
    assert [row.clause for row in rows] == list(LABELS)
    assert accounting.extraction(text, rows).gaps == ()
    assert "sections" not in runtime.journal.of("spec_obligations_extract")[0]


def test_distinct_identical_segments_with_the_same_label_do_not_alias(tmp_path):
    part = "# Parcel\n\n" + SHARED + "\n\n" + ("See the accompanying notes.\n" * 43)
    text = sources.render(TASK, [("rules.md", part * 2)])
    row = _row("O9", SHARED, SHARED)
    replies = iter([[row], [row]])
    rows = spec.extract_spec_obligations(
        text, call=lambda *_: json.dumps(next(replies)), window=65_536, cap=6000, journal=Journal())
    expected = [text.index(SHARED), text.rindex(SHARED)]
    assert [item.source["start"] for item in rows] == expected
    block = accounting.render(accounting.extraction(text, rows))
    assert block.count("rules.md § Parcel") == 2
    assert all(f"character {start}" in block for start in expected)


def test_two_documents_in_one_ask_compete_for_the_same_quote():
    text = sources.render(TASK, [("a.md", SHARED), ("b.md", SHARED), ("c.md", "z" * 2010)])
    answers = iter([[_row("O3", SHARED, SHARED, clause="b.md")], []])
    rows = spec.extract_spec_obligations(
        text, call=lambda *_: json.dumps(next(answers)), window=65_536, cap=6000, journal=Journal())
    assert len(rows) == 1 and rows[0].source is None
    assert accounting.extraction(text, rows).gaps == ("a.md", "b.md", "c.md")


def test_cut_group_retains_only_its_literal_with_incomplete_status():
    text = sources.render(TASK, [("rules.md", _document())])
    row = _row("O5", SHARED, SHARED)
    cut = spec.ExtractionReply(json.dumps([row])[:-1] + ", {", "length")
    replies = iter(["[]", cut])
    state = {}
    journal = Journal()
    (item,) = spec.extract_spec_obligations(
        text, call=lambda *_: next(replies), window=65_536, cap=6000, journal=journal, state=state)
    assert item.source["start"] == text.rindex(SHARED)
    assert not state[spec.STATE_KEY].model_extraction_succeeded
    assert journal.of("spec_obligations_extract")[0]["outcome"].endswith("truncated")
    assert accounting.extraction(text, [item]).gaps == LABELS[:1]


def test_truncation_notice_and_document_envelope_are_never_sources():
    note = "[truncated: showing 512 of 1200 bytes]"
    text = sources.render(TASK, [("rules.md", SHARED + "\n" + note)])
    rows = [_row("O1", "Visible rule.", note), _row("O2", "Envelope.", sources.DOCUMENTS_MARKER)]
    items = spec.extract_spec_obligations(
        text, call=lambda *_: json.dumps(rows), window=65_536, cap=6000, journal=Journal())
    assert [item.source for item in items] == [None, None]
    assert accounting.extraction(text, items).gaps == ("rules.md",)


def test_trim_only_after_unique_raw_match_and_preserve_ledger_binding(tmp_path):
    quoted = "\r\n" + SHARED + "\r\n"
    row = _row("O7", SHARED, quoted)
    text, rows, _ = _extract(tmp_path, _document(), [[row], [row]])
    assert [item.source["quote"] for item in rows] == [SHARED, SHARED]
    assert [item.source["start"] for item in rows] == [text.index(SHARED), text.rindex(SHARED)]
    assert len(Ledger(rows, spec_text=text).open_items()) == 2


def test_saved_rows_survive_resume_without_new_source_reads_or_credit(tmp_path, monkeypatch):
    import kernel_blind_witness as witness

    row = _row("O1", SHARED, SHARED)
    text, rows, runtime = _extract(tmp_path, _document(), [[row], [row]])
    saved = runtime._spec_obligation_extraction_state[spec.STATE_KEY]
    restored = spec.SpecObligationState.from_state(json.loads(json.dumps(saved.to_state())))
    resumed = SimpleNamespace(journal=Journal(), _spec_obligation_extraction_state={spec.STATE_KEY: restored})
    fresh = tmp_path / "elsewhere"
    fresh.mkdir()
    assert react_repair._spec_source_text({"msg": TASK}, fresh, resumed) == text
    assert react_repair._extract_spec_obligation_rows(text, fresh, resumed, pytest.fail) == rows
    assert not resumed.journal.events
    schedule = witness.prepare_witness_authoring_schedule(
        [item.to_dict() for item in rows], spec_text=text, repo_root=fresh, journal=resumed.journal)
    assert len(schedule["groups"]) == 2
    assert witness.pending_witness_ids(schedule, spec_text=text) == ["O1", "O2"]
    ledger = Ledger(rows, spec_text=text)
    assert ledger.apply({"op": "discharge", "id": "O1", "test": "test_first", "green": True})["ok"]
    assert not ledger.closed("O2")
    monkeypatch.setenv(accounting.SWITCH, "off")
    assert accounting.plan(resumed).rungs == (accounting.NONE_RUNG,)


def test_unseen_duplicate_cannot_move_its_dependency_to_the_visible_row(tmp_path):
    prior = _row("O1", RULES[0], RULES[0])
    later = _row("O2", RULES[1], RULES[1])
    answers = [[prior, dict(later, depends_on=["O1"])], [later]]
    text, (_, unseen, visible), _ = _extract(tmp_path, _document(), answers)
    assert unseen.depends_on == ("O1",) and unseen.source is None
    assert visible.depends_on == () and visible.source["start"] == text.index(RULES[1])


def test_forged_positions_cannot_split_one_owner_or_fold_spaced_repeats(tmp_path):
    first = _row("O4", "Keep order.", SHARED)
    duplicate = dict(first, id="O7", source=dict(first["source"], start=0, end=len(SHARED)))
    restated = dict(first, obligation="Keep  order.")
    text, rows, runtime = _extract(tmp_path, _document(), [[first, duplicate], [restated]])
    assert [row.source["start"] for row in rows] == [text.index(SHARED), text.rindex(SHARED)]
    counts = runtime.journal.of("spec_obligations_extract")[0]["merge"]
    assert counts["duplicate"] == 1 and counts["near_duplicate"] == 0
