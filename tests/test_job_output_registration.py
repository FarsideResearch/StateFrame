"""A wait registered during a multi-byte character must see one continuous stream."""
import tempfile
import unittest
from pathlib import Path

from kernel_job_output import JobOutputCollector


class TestRegistration(unittest.TestCase):
    def collector(self, capacity=48):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        spool = JobOutputCollector(Path(temp.name) / "output", capacity)
        self.addCleanup(spool.close)
        return spool

    def test_split_character_and_signal_survive_overwrite(self):
        for char in ("ø", "灯", "🦊"):
            encoded = char.encode()
            for split in range(1, len(encoded)):
                with self.subTest(char=char, split=split):
                    spool = self.collector()
                    target = "ready " + char + " now"
                    early = spool.watch(target)
                    prefix = b" " * 69 + b"ready " + encoded[:split]
                    spool.feed(prefix)
                    late = spool.watch(target)
                    wrong = spool.watch("ready " + char + " soon")
                    self.assertFalse(late.matched)
                    suffix = encoded[split:] + b" now" + b"." * spool.capacity
                    spool.feed(suffix)
                    self.assertTrue(early.matched)
                    self.assertTrue(late.matched)
                    self.assertFalse(wrong.matched)
                    self.assertFalse(spool.watch(target).matched)
                    retained = b"." * spool.capacity
                    self.assertEqual(spool.snapshot(), retained)
                    spool.seal()
                    size = len(prefix) + len(suffix)
                    self.assertEqual(spool.read_since(0), (retained, size, size - spool.capacity))

    def test_partial_sequence_does_not_synthesize_replacement(self):
        spool = self.collector()
        spool.feed(b"draft \xf0\x9f")
        wrong = spool.watch("draft \ufffd")
        complete = spool.watch("draft 🦊")
        self.assertFalse(wrong.matched)
        spool.feed(b"\xa6\x8a")
        spool.finish()
        self.assertFalse(wrong.matched)
        self.assertTrue(complete.matched)

    def test_invalid_and_incomplete_bytes_are_replaced_when_final(self):
        for suffix in (b"", b"!"):
            with self.subTest(suffix=suffix):
                spool = self.collector()
                spool.feed(b"draft \xe2")
                replacement = spool.watch("draft \ufffd")
                self.assertFalse(replacement.matched)
                spool.feed(suffix)
                self.assertEqual(replacement.matched, bool(suffix))
                spool.finish()
                self.assertTrue(replacement.matched)
                spool.seal()
                self.assertTrue(spool.watch("draft \ufffd").matched)

    def test_short_ring_preserves_completed_prefix_and_decoder_state(self):
        spool = self.collector(1)
        spool.feed(b"past\xf0\x9f\xa6")
        wrong = spool.watch("\ufffd")
        ready = spool.watch("🦊")
        self.assertFalse(wrong.matched)
        self.assertFalse(ready.matched)
        spool.feed(b"\x8a")
        self.assertTrue(ready.matched)
        self.assertFalse(wrong.matched)
        self.assertEqual(spool.snapshot(), b"\x8a")

    def test_multiple_observers_do_not_consume_pending_bytes(self):
        spool = self.collector()
        spool.feed(b"ok \xef\xbf")
        self.assertTrue(spool.watch("ok ").matched)
        watchers = [spool.watch("ok \ufffd") for _ in range(15)]
        with self.assertRaises(ValueError):
            spool.watch("ok")
        self.assertFalse(any(item.matched for item in watchers))
        spool.unwatch(watchers.pop())
        next_one = spool.watch("ok \ufffd!")
        spool.feed(b"\xbd!")
        self.assertTrue(next_one.matched)
        self.assertTrue(all(item.matched for item in watchers))
