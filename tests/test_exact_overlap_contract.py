"""Exact replacement needs one permitted start, including overlapping starts."""

from __future__ import annotations

import ast
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernel_edit_anchor_rebase import _anchor, _context_around, rejection_payload
from kernel_edit_source_batch import CoveredSpan, validate_edit_source_batch
from kernel_legacy_safe_edit import single_edit
from kernel_model_read_revisions import ModelReadRevisionLedger, revision_of
from kernel_revision_bound_edit import (
    EditAuthority,
    EditOperation,
    EditPlan,
    HandleRecord,
    HandleRefusal,
    bind_site,
    compose_candidate,
)
from probes import react_repair as owner


class ExactOverlapContract(unittest.TestCase):
    def setUp(self):
        area = tempfile.TemporaryDirectory()
        self.addCleanup(area.cleanup)
        self.root = Path(area.name)
        self.env = patch.dict("os.environ", {
            "STATEFRAME_BOUND_EDIT": "off",
            "STATEFRAME_EMPIRICAL_FIXES": "off",
            "STATEFRAME_TOKENLAB_NONPY_EDITS": "on",
            "STATEFRAME_EFFECT_BOUNDARY": "off",
            "STATEFRAME_GREEN_LOCK": "off",
        })
        self.env.start()
        self.addCleanup(self.env.stop)

    def file(self, name, source):
        path = self.root / name
        path.write_bytes(source)
        return path

    def test_real_owner_python_and_nonpython_reject_then_apply_unique_context(self):
        cases = (
            (
                "palette.py", b'colors = ["navy", "navy", "navy"]\n',
                '"navy", "navy"', '"navy", "teal"', '"navy", "navy"]', '"navy", "teal"]',
                lambda raw: ast.literal_eval(ast.parse(raw).body[0].value),
                ["navy", "navy", "teal"],
            ),
            (
                "stations.json", b'{"stations": ["east", "east", "east"]}\r\n',
                '"east", "east"', '"east", "west"', '"east", "east"]', '"east", "west"]',
                lambda raw: json.loads(raw)["stations"], ["east", "east", "west"],
            ),
            (
                "dispatch.txt", b"North\nNorth\nNorth\nNorth\nNorth\nEND\n",
                "North\nNorth\nNorth", "North\nNorth\nSouth",
                "North\nNorth\nNorth\nEND", "North\nNorth\nSouth\nEND",
                lambda raw: raw.decode().splitlines(), ["North", "North", "North", "North", "South", "END"],
            ),
            (
                "labels.txt", "éééé\r\n".encode(), "éé", "Ω", "éé\r\n", "Ω\r\n",
                lambda raw: raw.decode(), "ééΩ\r\n",
            ),
        )
        for name, source, short, new, context, contextual_new, parse, expected in cases:
            with self.subTest(name=name):
                path = self.file(name, source)
                expected_count = sum(source.startswith(short.encode(), i) for i in range(len(source)))
                observation = owner.str_replace_edit(path, short, new)
                self.assertIn(f"old_str matches {expected_count} places", observation)
                self.assertTrue(observation.startswith("str_replace REJECTED:"))
                self.assertEqual(path.read_bytes(), source)
                actual = owner.str_replace_edit(path, context, contextual_new)
                self.assertTrue(actual.startswith("str_replace applied."), actual)
                self.assertEqual(parse(path.read_bytes()), expected)

    def test_direct_owner_preserves_empty_absent_disjoint_and_stale_precedence(self):
        path = self.file("notes.txt", b"alpha-beta-alpha\n")
        for old, expected in (("alpha", "old_str matches 2 places"),
                              ("missing", "old_str not found"), ("", "old_str is required and must be non-empty")):
            self.assertIn(expected, owner.str_replace_edit(path, old, "x"))
            self.assertEqual(path.read_bytes(), b"alpha-beta-alpha\n")
        repeated = self.file("preferences.txt", b"ababa\n")
        ledger = ModelReadRevisionLedger({"preferences.txt": revision_of(b"older\n")})
        observation = owner.str_replace_edit(repeated, "aba", "x", root=self.root, model_read_revisions=ledger)
        self.assertIn("changed since your last read", observation)
        self.assertEqual(repeated.read_bytes(), b"ababa\n")
        self.assertTrue(owner.str_replace_edit(path, "beta", "done").startswith("str_replace applied."))
        self.assertEqual(path.read_bytes(), b"alpha-done-alpha\n")

    def test_hosted_empirical_route_does_not_normalize_an_exact_ambiguous_key(self):
        path = self.file("preferences.py", b'choice = "ababa"\n')
        with (
            patch.dict("os.environ", {"STATEFRAME_EMPIRICAL_FIXES": "on"}),
            patch("kernel_empirical_fixes.normalized_str_replace_candidate") as normalization,
        ):
            observation = owner.str_replace_edit(path, "aba", "X")
        self.assertIn("old_str matches 2 places", observation)
        self.assertEqual(path.read_bytes(), b'choice = "ababa"\n')
        normalization.assert_not_called()

    def test_jq_validator_never_retains_an_ambiguous_first_location(self):
        import kernel_jq_finish as jq

        path = self.file("preferences.py", b'choice = "ababa"\n')
        with patch.dict(jq._CANDIDATES, {}, clear=True):
            refusal = jq.validated_str_replace(path, "aba", "X", root=self.root)
            self.assertIn("old_str matches 2 places", refusal)
            self.assertNotIn("candidate_id=", refusal)
            self.assertEqual(jq.retained_candidates(), {})
            self.assertEqual(path.read_bytes(), b'choice = "ababa"\n')
            accepted = jq.validated_str_replace(path, 'aba"', 'X"', root=self.root)
            self.assertTrue(accepted.startswith("str_replace applied."), accepted)
            self.assertEqual(ast.literal_eval(ast.parse(path.read_text()).body[0].value), "abX")
            empty = self.file("empty.py", b"")
            refuse_empty = jq.validated_str_replace(empty, "", "x = 1\n", root=self.root)
            self.assertIn("old_str is required and must be non-empty", refuse_empty)
            self.assertEqual(empty.read_bytes(), b"")
            self.assertEqual(jq.retained_candidates(), {})

    def owner_for(self, data):
        revision = revision_of(data)
        authority = EditAuthority(root=self.root, sources={"preferences.py": data}, base_revision=revision,
                                  authority_ref="owner:fixture", allowed_paths=["preferences.py"])
        return authority, revision

    def test_interval_contains_full_matches_only_and_explicit_site_remains_authoritative(self):
        source = 'title = "ééé"\r\n'.encode()
        key = "éé"
        first = source.find(key.encode())
        second = source.find(key.encode(), first + 1)
        width = len(key.encode())
        authority, revision = self.owner_for(source)
        for start, end, wanted in ((first, first + width, first), (second, second + width, second)):
            with self.subTest(start=start):
                span = CoveredSpan("q1h1", "preferences.py", revision, start, end)
                result = validate_edit_source_batch(
                    [("q1h1", key, "Ω")], [span], source, current_revision=revision,
                    authority_ref="owner:fixture", inventory_ref="inventory:fixture", source_receipt="fixture:read")
                self.assertIsNotNone(result.plan)
                ref = authority.bind_handle(HandleRecord("q1h1", "preferences.py", revision, start, end),
                                            old_text=key)
                self.assertEqual(ref.start, wanted)
                expected = source[:wanted] + "Ω".encode() + source[wanted + width:]
                self.assertEqual(compose_candidate(authority, result.plan)["preferences.py"], expected)
                explicitly_bound = bind_site(path="preferences.py", file_revision=revision, source=source,
                                             start=wanted, end=wanted + width, node_kind="fixture",
                                             source_receipt="fixture", permitted_operations=("replace",),
                                             authority_ref="owner:fixture")
                plan = EditPlan(revision, "owner:fixture", "inventory:fixture",
                                (EditOperation("replace", explicitly_bound, "Ω"),))
                self.assertEqual(compose_candidate(authority, plan)["preferences.py"], expected)
        full_span = CoveredSpan("q2h1", "preferences.py", revision, 0, len(source))
        denied = validate_edit_source_batch(
            [("q2h1", key, "Ω")], [full_span], source, current_revision=revision,
            authority_ref="owner:fixture", inventory_ref="inventory:fixture", source_receipt="fixture:read")
        self.assertEqual([code.value for code in denied.codes], ["AMBIGUOUS_MATCH"])
        with self.assertRaises(HandleRefusal) as error:
            authority.bind_handle(HandleRecord("q2h1", "preferences.py", revision, 0, len(source)), old_text=key)
        self.assertEqual(error.exception.code, "AMBIGUOUS_MATCH")
        self.assertIn("occurs 2 times", str(error.exception))

    def test_legacy_plan_refuses_empty_file_empty_key_and_preserves_prose(self):
        source = b'title = "ababa"\n'
        authority, revision = self.owner_for(source)
        proposal = EditOperation("replace", new_text="X", legacy_old="aba", legacy_path="preferences.py")
        plan = EditPlan(revision, "owner:fixture", "inventory:fixture", (proposal,))
        self.assertFalse(authority.admit(plan).accepted)
        outcome = single_edit(relative_path="preferences.py", source=source, old_text="aba", new_text="X",
                              root=self.root)
        self.assertEqual(outcome.observation,
                         "str_replace REJECTED: old_str matches 2 places. Include more surrounding lines so it is unique.")
        self.assertIsNone(outcome.candidate)
        empty_authority, empty_revision = self.owner_for(b"")
        empty = EditPlan(empty_revision, "owner:fixture", "inventory:fixture",
                         (EditOperation("replace", new_text="x = 1\n", legacy_old="", legacy_path="preferences.py"),))
        self.assertFalse(empty_authority.admit(empty).accepted)

    def test_rebase_suggestion_clipped_context_never_claims_false_uniqueness(self):
        source = b"aaaaa\n"
        anchor = _anchor("notes.txt", source, 1, 4, kind="fixture", max_bytes=3, target_range=(1, 4))
        self.assertEqual(anchor["old_str"], "aaa")
        self.assertFalse(anchor["unique_exact_match"])
        self.assertEqual(anchor["target_byte_range"], [1, 4])
        self.assertLessEqual(len(anchor["old_str"].encode()), 3)
        rows = b"North\nNorth\nNorth\nEND\n"
        left, right = _context_around(rows, 6, 18, max_bytes=len(rows))
        self.assertEqual(rows.find(rows[left:right]), rows.rfind(rows[left:right]))
        suggestion = rejection_payload(path="notes.txt", source=b"abcabcabc", old_text="abcabc",
                                       code="AMBIGUOUS_MATCH")
        self.assertEqual(suggestion["anchor_suggestion"]["match_count"], 2)
        for row in suggestion["anchor_suggestion"]["anchors"]:
            exact = row["old_str"].encode()
            self.assertEqual(row["unique_exact_match"],
                             sum(b"abcabcabc".startswith(exact, i) for i in range(9)) == 1)

    def test_advisory_overlay_uses_exact_anchor_uniqueness(self):
        from kernel_ripple_preview import build_overlay

        text = "title = 'ababa'\n"
        ambiguous = build_overlay(text, {"path": "prefs.py", "kind": "str_replace",
                                         "old_str": "aba", "new_str": "X"})
        self.assertFalse(ambiguous.valid)
        self.assertEqual(ambiguous.after_source, text)
        exact = build_overlay(text, {"path": "prefs.py", "kind": "str_replace",
                                     "old_str": "aba'", "new_str": "X'"})
        self.assertTrue(exact.valid)
        self.assertEqual(exact.after_source, "title = 'abX'\n")

    def test_match_helpers_against_small_independent_interval_oracle(self):
        from kernel_exact_match import (
            count_exact_matches,
            first_two_starts,
            unique_exact_match,
        )

        for values in itertools.product("aé", repeat=5):
            text = "".join(values)
            for needle in ("", "a", "é", "aa", "aé", "éé", "aaa"):
                for source, key in ((text, needle), (text.encode(), needle.encode())):
                    for start, end in ((0, len(source)), (1, len(source) - 1), (2, 3)):
                        expected = [i for i in range(start, end)
                                    if key and i + len(key) <= end and source.startswith(key, i)]
                        first, second = first_two_starts(source, key, start, end)
                        self.assertEqual((first, second), tuple((expected + [-1, -1])[:2]))
                        self.assertEqual(unique_exact_match(source, key, start, end), len(expected) == 1)
                        self.assertEqual(count_exact_matches(source, key, start, end), len(expected))

    def test_dense_diagnostics_and_anchor_payload_are_bounded(self):
        from kernel_exact_match import count_exact_matches, first_two_starts

        data = b"a" * 120_000
        needle = b"a" * 4_096
        self.assertEqual(first_two_starts(data, needle), (0, 1))
        self.assertEqual(count_exact_matches(data, needle), len(data) - len(needle) + 1)
        suggestion = rejection_payload(path="notes.txt", source=data, old_text="aaa",
                                       code="AMBIGUOUS_MATCH")
        anchor = suggestion["anchor_suggestion"]
        self.assertEqual(anchor["match_count"], len(data) - 2)
        self.assertLessEqual(len(anchor["anchors"]), 8)
        for item in anchor["anchors"]:
            self.assertFalse(item["unique_exact_match"])
            self.assertLessEqual(len(item["old_str"].encode()), 4_096)


if __name__ == "__main__":
    unittest.main()
