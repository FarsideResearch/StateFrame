"""Bounded document context at the ordinary pre-edit requirement carrier."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import kernel_requirement_accounting as accounting
import kernel_requirement_budget as budget
import kernel_spec_obligations as spec
import kernel_spec_sources as sources
import kernel_wire_truth_facts as wire

from stateframe import profiles
from stateframe.engine.probes import react_repair

PATH = "docs/replay.md"
BRIEF = f"Update service.py to persist outgoing receipts. Reject malformed identifiers. Use {PATH}."
ROOT = "# Public replay contract"
PARENT = "## Only after explicit review"
CHILD = "### Réessayer 🙂"
SIBLING = "## During normal export"
QUOTE = "Return the previously recorded receipt."
OTHER = "Keep the original export type."
SWITCHES = {
    name: value for name, value in profiles.load(profiles.DEFAULT).items()
    if name.startswith(("STATEFRAME_SPEC_", "STATEFRAME_REQUIREMENT_ACCOUNTING", "STATEFRAME_CONTEXT_TOKENS"))
}


class CarriedPressure(Exception):
    pass


def runtime_for(text, quotes):
    return SimpleNamespace(_spec_obligation_extraction_state={
        spec.STATE_KEY: {"spec": {"text": text}, "obligations": [
            {"source": {"quote": quote, "start": offset, "end": offset + len(quote)}}
            for quote, offset in quotes
        ]},
    })


def build(runtime, brief=BRIEF, *, limit=None):
    request_id = "pre-edit"
    message = {"role": "user", "content": brief}

    def render(_shed):
        block = wire._requirement_accounting(runtime, request_id)
        if block is not None and limit is not None and len(block.encode("utf-8")) > limit:
            raise budget.AccountingPressure("fixture capacity")
        return wire.add_fact_messages(
            {"messages": [message]},
            {"decision_request": True, "required_facts": {"open_requirement_ids": ["O1"]},
             wire.REQUIREMENT_ACCOUNTING_KEY: block},
        )["messages"]

    return budget.build_with_block(
        runtime, request_id, render, carried_pressure=CarriedPressure, capacity_errors=(),
    )


def output(runtime):
    return build(runtime)[-1]["content"]


class RequirementHeadingContextTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, SWITCHES, clear=True))
        (self.root / "docs").mkdir()
        (self.root / "tests").mkdir()
        (self.root / "service.py").write_text("def operate(value):\n    return value\n", encoding="utf-8")
        (self.root / "tests/test_public.py").write_text("def test_example():\n    assert True\n", encoding="utf-8")

    def extracted(self, doc, quotes=(QUOTE,)):
        (self.root / PATH).write_text(doc, encoding="utf-8")
        assert spec.applicable(
            BRIEF, product_paths=("service.py",), check_paths=("tests/test_public.py",), runner_kind="pytest",
        )
        runtime = SimpleNamespace(journal=SimpleNamespace(emit=lambda *args, **kwargs: None))
        selected = react_repair._spec_source_text({"msg": BRIEF}, self.root, runtime)
        calls = []

        def provider(body, *, side_call_contract):
            calls.append((body["max_tokens"], side_call_contract.tool_name))
            answer = []
            payload = body["messages"][0]["content"].partition(spec._FEATURE_REQUEST)[2]
            for i, quote in enumerate(quotes, 1):
                if quote in payload:
                    answer.append({"id": f"O{i}", "obligation": quote, "check": quote, "clause": "intro",
                                   "source": {"quote": quote, "clause": "intro"}})
            return {"finish_reason": "tool_calls", "message": {"tool_calls": [{
                "type": "function", "function": {"name": "spec_obligations_answer",
                                                 "arguments": json.dumps({"obligations": answer})},
            }]}}

        rows = react_repair._extract_spec_obligation_rows(selected, self.root, runtime, provider)
        self.assertTrue(calls)
        self.assertTrue(all(row == (16_000, "spec_obligations_answer") for row in calls))
        return selected, runtime, rows, calls

    def test_verified_quote_gains_its_exact_nested_headings_on_the_user_carrier(self):
        doc = f"{ROOT}\n\n{PARENT}\n\n{CHILD}\n\n{QUOTE}\n\n{SIBLING}\n\n{OTHER}\n"
        selected, runtime, (row,), calls = self.extracted(doc)
        self.assertEqual(len(calls), 1)
        origin = row.source
        self.assertEqual(selected[origin["start"]:origin["end"]], QUOTE)
        messages = build(runtime)
        self.assertEqual(messages[0], {"role": "user", "content": BRIEF})
        self.assertEqual(messages[-1]["role"], "user")
        content = messages[-1]["content"]
        self.assertEqual(content.splitlines()[0],
                         f'[WIRE_TRUTH_FACT {wire.FACT_SCHEMA}] open_requirement_ids: ["O1"]')
        annotation, = [line for line in content.splitlines() if line.startswith("  T1 source headings: ")]
        self.assertIn(ROOT, annotation)
        self.assertIn(PARENT, annotation)
        self.assertIn(CHILD, annotation)
        self.assertNotIn(SIBLING, annotation)
        self.assertIn(f'- T1: "{QUOTE}"', content)
        self.assertIn(accounting.ACCOUNTING_LINE, content)
        self.assertIn("Headings give context only.", content)
        self.assertEqual(len(calls), 1)

    def test_sibling_scope_replaces_the_previous_branch(self):
        doc = f"{ROOT}\n\n{PARENT}\n\n{CHILD}\n\n{QUOTE}\n\n{SIBLING}\n\n{OTHER}\n"
        _, runtime, _, _ = self.extracted(doc, quotes=(OTHER,))
        annotation, = [line for line in output(runtime).splitlines() if line.startswith("  T1 source headings: ")]
        self.assertIn(ROOT, annotation)
        self.assertIn(SIBLING, annotation)
        self.assertNotIn(PARENT, annotation)
        self.assertNotIn(CHILD, annotation)

    def test_counted_source_cannot_claim_an_ambiguous_repeated_quote(self):
        doc = f"{PARENT}\n\n{QUOTE}\n\n{SIBLING}\n\n{QUOTE}\n"
        text = sources.render(BRIEF, [(PATH, doc)])
        first = text.index(QUOTE)
        runtime = runtime_for(text, [(QUOTE, first)])
        content = output(runtime)
        self.assertIn(f'- T1: "{QUOTE}"', content)
        self.assertNotIn("source headings:", content)

    def test_repeated_verified_occurrences_keep_the_original_location_list(self):
        doc = f"{PARENT}\n\n{QUOTE}\n\n{SIBLING}\n\n{QUOTE}\n"
        text = sources.render(BRIEF, [(PATH, doc)])
        runtime = runtime_for(text, [(QUOTE, text.index(QUOTE)), (QUOTE, text.rindex(QUOTE))])
        content = output(runtime)
        self.assertIn("T1 occurs in", content)
        self.assertIn("Only after explicit review", content)
        self.assertIn("During normal export", content)
        self.assertNotIn("source headings:", content)

    def test_unsupported_and_example_passages_remain_unannotated(self):
        for doc in (
            f"{PARENT}\n\n~~~markdown\n{CHILD}\n{QUOTE}\n~~~\n",
            f"{PARENT}\n\n> {CHILD}\n\n{QUOTE}\n",
            f"{PARENT}\n\nDifferent mode\n--------------\n{QUOTE}\n",
            f"{PARENT}\n\n<!--\n{CHILD}\n-->\n{QUOTE}\n",
            f"{PARENT}\n\n    {CHILD}\n\n{QUOTE}\n",
        ):
            with self.subTest(document=doc):
                text = sources.render(BRIEF, [(PATH, doc)])
                runtime = runtime_for(text, [(QUOTE, text.index(QUOTE))])
                self.assertNotIn("source headings:", output(runtime))

    def test_missing_validated_offset_and_task_quote_do_not_gain_document_context(self):
        text = sources.render(BRIEF, [(PATH, f"{PARENT}\n\n{QUOTE}\n")])
        for quote, offset in ((QUOTE, -1), ("Reject malformed identifiers.", BRIEF.index("Reject"))):
            with self.subTest(quote=quote):
                self.assertNotIn("source headings:", output(runtime_for(text, [(quote, offset)])))

    def test_clipped_document_or_heading_and_shed_rungs_keep_the_native_behavior(self):
        for doc in (
            f"{PARENT}\n\n{QUOTE}\n[truncated: showing 40 of 200 bytes]\n",
            f"{PARENT} {'é' * 164}\n\n{QUOTE}\n",
        ):
            with self.subTest(document=doc):
                text = sources.render(BRIEF, [(PATH, doc)])
                runtime = runtime_for(text, [(QUOTE, text.index(QUOTE))])
                self.assertNotIn("source headings:", output(runtime))

        text = sources.render(BRIEF, [(PATH, f"{PARENT}\n\n{QUOTE}\n")])
        runtime = runtime_for(text, [(QUOTE, text.index(QUOTE))])
        pressured = build(runtime, limit=0)
        self.assertEqual(pressured[0], {"role": "user", "content": BRIEF})
        self.assertNotIn(accounting.BLOCK_OPEN, pressured[-1]["content"])
        self.assertIn("open_requirement_ids", pressured[-1]["content"])

    def test_after_edit_or_when_switched_off_existing_suppression_remains(self):
        text = sources.render(BRIEF, [(PATH, f"{PARENT}\n\n{QUOTE}\n")])
        runtime = runtime_for(text, [(QUOTE, text.index(QUOTE))])
        runtime.green_lock = SimpleNamespace(_product_edit_applied=True)
        self.assertNotIn(accounting.BLOCK_OPEN, output(runtime))
        runtime.green_lock._product_edit_applied = False
        with patch.dict(os.environ, {accounting.SWITCH: "off"}):
            self.assertNotIn(accounting.BLOCK_OPEN, output(runtime))

    def test_a_closed_fence_cannot_replace_legitimate_ownership(self):
        doc = (
            f"{ROOT}\n\n{PARENT}\n\n~~~markdown\n## Unrelated example\n"
            "```\nA fence of the wrong type.\n```\n~~~\n\n" + QUOTE + "\n"
        )
        text = sources.render(BRIEF, [(PATH, doc)])
        runtime = runtime_for(text, [(QUOTE, text.index(QUOTE))])
        content = output(runtime)
        self.assertIn(f'  T1 source headings: "{ROOT}", "{PARENT}"', content)
        self.assertNotIn("Unrelated example", content)

    def test_false_closers_keep_example_headings_inside_the_fence(self):
        for suffix in ("\u00a0", "\u2003", " example label"):
            with self.subTest(suffix=repr(suffix)):
                mistaken = f"```{suffix}"
                doc = f"{ROOT}\n\n```text\n{mistaken}\n{SIBLING}\n{QUOTE}\n{mistaken}\n```\n"
                text = sources.render(BRIEF, [(PATH, doc)])
                content = output(runtime_for(text, [(QUOTE, text.index(QUOTE))]))
                self.assertIn(f'- T1: "{QUOTE}"', content)
                self.assertNotIn("source headings:", content)

    def test_real_closers_accept_ascii_spaces_and_tabs(self):
        for opener, closer in (("```text", "``` \t "), ("~~~~markdown", "   ~~~~~\t")):
            with self.subTest(closer=repr(closer)):
                doc = f"{ROOT}\n\n{PARENT}\n\n{opener}\n{CHILD}\n{closer}\n\n{QUOTE}\n"
                text = sources.render(BRIEF, [(PATH, doc)])
                content = output(runtime_for(text, [(QUOTE, text.index(QUOTE))]))
                self.assertIn(f'  T1 source headings: "{ROOT}", "{PARENT}"', content)
                self.assertNotIn(CHILD, content)

    def test_close_requires_matching_marker_length_and_indentation(self):
        doc = (
            f"{ROOT}\n\n{PARENT}\n\n````text\n~~~\n```\n    ````\n\t````\n"
            f"{CHILD}\n{OTHER}\n````` \t\n\n{QUOTE}\n"
        )
        text = sources.render(BRIEF, [(PATH, doc)])
        runtime = runtime_for(text, [(OTHER, text.index(OTHER)), (QUOTE, text.index(QUOTE))])
        content = output(runtime)
        self.assertIn(f'- T1: "{OTHER}"', content)
        self.assertNotIn("  T1 source headings:", content)
        self.assertIn(f'  T2 source headings: "{ROOT}", "{PARENT}"', content)
        self.assertNotIn(CHILD, content)

    def test_crossing_a_heading_boundary_has_no_single_context(self):
        crossing = f"Return the prior value.\n\n{SIBLING}\n\n{OTHER}"
        text = sources.render(BRIEF, [(PATH, f"{ROOT}\n\n{PARENT}\n\n{crossing}\n")])
        runtime = runtime_for(text, [(crossing, text.index(crossing))])
        self.assertNotIn("source headings:", output(runtime))

    def test_a_new_document_cannot_inherit_the_previous_document_heading(self):
        first = f"{ROOT}\n\n{PARENT}\n\n{QUOTE}\n"
        second = f"{SIBLING}\n\n{OTHER}\n"
        text = sources.render(BRIEF, [(PATH, first), ("docs/export.md", second)])
        runtime = runtime_for(text, [(OTHER, text.index(OTHER))])
        content = output(runtime)
        self.assertIn(f'  T1 source headings: "{SIBLING}"', content)
        self.assertNotIn(f'  T1 source headings: "{ROOT}"', content)

    def test_each_rung_retains_all_old_rows_and_fits_both_serializations(self):
        doc = f"{ROOT}\n\n{PARENT}\n\n{CHILD}\n\n{QUOTE}\n\n{SIBLING}\n\n{OTHER}\n"
        _, runtime, _, _ = self.extracted(doc, quotes=(QUOTE, OTHER))
        accounting.store_carry(runtime, accounting.carry_record(
            cause="no_action", reasoning="Previously planned to inspect the receipt.",
            note_tail_bytes=0, reply="Read the public contract first.",
        ))
        after = accounting.plan(runtime)
        without = replace(after.found, items=tuple(replace(item, headings=()) for item in after.found.items))
        before = replace(after, found=without)
        self.assertEqual(after.rungs, before.rungs)
        for rung in after.rungs:
            new, old = after.render(rung), before.render(rung)
            with self.subTest(rung=rung):
                if new == old:
                    continue
                self.assertLessEqual(len(new.encode("utf-8")), len(old.encode("utf-8")))
                self.assertLessEqual(len(json.dumps(new)), len(json.dumps(old)))
                new_lines = [line for line in new.splitlines() if " source headings: " not in line]
                old_lines = old.splitlines()
                self.assertEqual(new_lines[2:], old_lines[2:])
                self.assertIn(accounting.ACCOUNTING_LINE, new)

    def test_a_display_cut_quotes_no_heading_and_plain_task_stays_plain(self):
        long_quote = "Keep " + "é" * accounting.MAX_QUOTE_CHARS + "."
        text = sources.render(BRIEF, [(PATH, f"{PARENT}\n\n{long_quote}\n")])
        content = output(runtime_for(text, [(long_quote, text.index(long_quote))]))
        self.assertIn("[quote cut:", content)
        self.assertNotIn("source headings:", content)
        task_quote = "Reject malformed identifiers."
        content = output(runtime_for(BRIEF, [(task_quote, BRIEF.index(task_quote))]))
        self.assertIn(accounting.TASK_HEADER, content)
        self.assertNotIn("source headings:", content)
