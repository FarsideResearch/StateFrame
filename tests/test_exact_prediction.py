"""An exact edit must refer to a single start before it can be predicted."""
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from kernel_candidate_restart_reconcile import _intent
from kernel_continuation_state import ContinuationError
from kernel_native_effect_chain import OrderedSources
from kernel_stateframe_get_sure import predict_candidate
from probes.react_repair import str_replace_edit


class ExactPrediction(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "project"
        self.root.mkdir()
        self.path = self.root / "chart.py"

    def test_refused_prediction_runs_neither_check(self):
        for text, key in (('name = "aaaa"\n', "aaa"), ('name = "éΩéΩé"\n', "éΩé"),
                          ("", ""), ("a = 1\n", "absent"), ("a = 1\na = 1\n", "a = 1")):
            with self.subTest(key=key):
                self.path.write_bytes(text.encode())

                def unexpected(*args):
                    self.fail("refused candidate reached a check")

                result = predict_candidate(
                    self.root, {"path": self.path.name, "old_str": key, "new_str": "B"},
                    {}, public_runner=unexpected, clause_runner=unexpected)
                self.assertFalse(result["applied_to_scratch"])
                self.assertEqual(self.path.read_bytes(), text.encode())

    def test_scratch_and_real_edit_agree_on_unique_context(self):
        text = 'name = "αβαβα"\r\ncount = 1\r\n'
        self.path.write_bytes(text.encode())
        old, new = 'αβα"', '新"'
        captured = []

        def observe(scratch, _candidate, _ticket):
            captured.append((scratch / self.path.name).read_bytes())
            return []

        result = predict_candidate(
            self.root, {"path": self.path.name, "old_str": old, "new_str": new}, {},
            clause_runner=observe)
        self.assertTrue(result["applied_to_scratch"])
        self.assertEqual(self.path.read_bytes(), text.encode())
        str_replace_edit(self.path, old, new, root=self.root)
        self.assertEqual(self.path.read_bytes(), 'name = "αβ新"\r\ncount = 1\r\n'.encode())
        self.assertEqual(captured, [self.path.read_bytes()])

    def test_pending_continuation_uses_current_source(self):
        text = 'name = "123123123"\n'
        sources = OrderedSources([], {}, {}, {}, final_delivery=True)
        sources.apply("file_create", {"path": self.path.name, "content": text}, 0, pending=False)
        args = {"path": self.path.name, "old_str": "123123", "new_str": "9"}
        with self.assertRaisesRegex(ContinuationError, "no longer unique"):
            sources.apply("str_replace", args, 1, pending=True)
        self.assertEqual(sources.texts[self.path.name], text)
        args.update(old_str='123123"', new_str='9"')
        sources.apply("str_replace", args, 2, pending=True)
        self.assertEqual(sources.texts[self.path.name], 'name = "1239"\n')

    def test_reconstructs_originally_applied_prefix_without_a_new_write(self):
        sources = OrderedSources([], {}, {}, {}, final_delivery=False)
        args = {"path": self.path.name, "content": 'name = "ababab"\n'}
        sources.apply("file_create", args, 0, pending=False)
        prior = {"path": self.path.name, "old_str": "abab", "new_str": "x"}
        sources.apply("str_replace", prior, 1, pending=False)
        self.assertEqual(sources.texts[self.path.name], 'name = "xab"\n')
        self.assertFalse(self.path.exists())

    def test_no_ambiguous_restart_intent(self):
        text = 'name = "ababab"\n'
        self.path.write_bytes(text.encode())
        effect = SimpleNamespace(dispatch_ref="local", request_id="req", step=1)
        item = SimpleNamespace(intention_id="current")
        state = SimpleNamespace(active_id="i", intentions={"i": item}, effects={"e": effect})
        runtime = SimpleNamespace(owner=SimpleNamespace(root=self.root),
                                  continuation=SimpleNamespace(engine=SimpleNamespace(state=state)))
        args = {"path": self.path.name, "old_str": "abab", "new_str": "x"}
        self.assertIsNone(_intent(runtime, effect_id="e", arguments=args, current={}))
        args.update(old_str='abab"', new_str='x"')
        intent = _intent(runtime, effect_id="e", arguments=args, current={})
        self.assertEqual(intent["expected_hash"], "sha256:" + sha256(b'name = "abx"\n').hexdigest())
        self.assertEqual(self.path.read_bytes(), text.encode())
