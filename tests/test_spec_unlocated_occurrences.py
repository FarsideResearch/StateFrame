"""A missing document position cannot identify one of several equal literals."""

import json
from types import SimpleNamespace

import kernel_requirement_accounting as accounting
import kernel_spec_obligations as spec
import kernel_spec_sources as sources
import pytest
from kernel_obligation_ledger import Ledger
from test_spec_sources_extraction import Journal, ScriptedProvider, _choice, _row

from stateframe.engine.probes import react_repair

TASK = "Import and export timetable files. Follow rules.md."
RULE = "Retain the original timezone."
IMPORT = "Render the imported timetable."
EXPORT = "Publish the exported timetable."
AUDIT = "Log the conversion."


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setenv(sources.ENABLE_ENV, "on")
    monkeypatch.setenv(sources.GUARDS_ENV, "on")
    monkeypatch.setenv(sources.SECTION_BYTES_ENV, "2048")
    monkeypatch.setenv(sources.MAX_SECTIONS_ENV, "4")
    monkeypatch.setenv(accounting.SWITCH, "on")


def _extract(root, document, answers, counts):
    with (root / "rules.md").open("x", encoding="utf-8") as stream:
        stream.write(document)
    runtime = SimpleNamespace(journal=Journal())
    text = react_repair._spec_source_text({"msg": TASK}, root, runtime)
    provider = ScriptedProvider(*(_choice(rows) for rows in answers))
    rows = react_repair._extract_spec_obligation_rows(text, root, runtime, provider)
    assert [prompt.count(RULE) for prompt in provider.prompts] == counts
    state = runtime._spec_obligation_extraction_state[spec.STATE_KEY]
    restored = spec.SpecObligationState.from_state(json.loads(json.dumps(state.to_state())))
    assert restored.model_extraction_succeeded and restored.obligations == rows
    return text, rows


@pytest.mark.parametrize("labels", [("Import", "Export"), ("intro", "intro")])
@pytest.mark.parametrize("repeated", [True, False])
def test_two_incoming_edges_require_a_confirmed_common_position(tmp_path, labels, repeated):
    second = RULE if repeated else "Check the file extension."
    document = (
        f"# Import\n{RULE}\n{IMPORT}\n# Export\n{second}\n{EXPORT}\n"
        f"# Audit\n{AUDIT}\n" + "An audit reference.\n" * 100
    )
    # Put the consumers first to exercise forward references across ID repair.
    consumers = [dict(_row("O3", IMPORT, IMPORT), depends_on=["O7"]),
                 dict(_row("O4", EXPORT, EXPORT), depends_on=["O8"])]
    owners = [_row(identity, RULE, RULE, clause=label)
              for identity, label in zip(("O7", "O8"), labels, strict=True)]
    text, rows = _extract(
        tmp_path, document, [consumers + owners, [_row("O1", AUDIT, AUDIT)]],
        [2 if repeated else 1, 0],
    )
    first, second = [r.depends_on[0] for r in rows[:2]]
    found = accounting.extraction(text, rows)
    ledger = Ledger.from_state(Ledger(rows, spec_text=text).to_state(), spec_text=text)
    assert ledger.apply({"op": "discharge", "id": first, "test": "test_import", "green": True})["ok"]
    assert ledger.apply({"op": "discharge", "id": second, "test": "test_export", "green": False})["ok"]
    status = {item["id"]: item["status"] for item in ledger.open_items()}
    if repeated:
        assert first != second
        assert found.unquoted == 2 and rows[2].source is rows[3].source is None
        assert status["O1"] == "READY" and status["O2"] == "BLOCKED"
    else:
        assert first == second
        assert found.unquoted == 0 and rows[2].source["start"] == text.index(RULE)
        assert status["O1"] == status["O2"] == "BLOCKED"


@pytest.mark.parametrize("spaced", [False, True])
def test_ambiguous_repeats_in_separate_asks_cannot_be_one_owner(tmp_path, spaced):
    padding = "Review the relevant fixture.\n" * 40
    document = "".join(f"# {name}\n{RULE}\n{RULE}\n{padding}" for name in ("Import", "Export"))
    first = _row("O1", RULE, RULE, clause="Import")
    second = _row("O1", RULE, RULE, clause="Export")
    if spaced:
        second["obligation"] = RULE.replace("the ", "the  ")
    text, rows = _extract(tmp_path, document, [[first], [second]], [2, 2])
    assert len(rows) == 2 and all(row.source is None for row in rows)
    assert accounting.extraction(text, rows).gaps == ("rules.md § Import", "rules.md § Export")
