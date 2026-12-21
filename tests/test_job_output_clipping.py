"""A clipped UTF-8 prefix is lost history, never a newly observed character."""
import tempfile
import unittest
from pathlib import Path

from kernel_job_output import JobOutputCollector


class TestClipping(unittest.TestCase):
    def spool(self, capacity):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        obj = JobOutputCollector(Path(temp.name) / "ring", capacity)
        self.addCleanup(obj.close)
        return obj

    def test_left_and_right_partial_characters_never_invent_a_signal(self):
        obj = self.spool(3)
        early = obj.watch("\ufffdBé")
        obj.feed("éB".encode() + b"\xc3")
        late = obj.watch("\ufffdBé")
        actual = obj.watch("Bé")
        obj.feed(b"\xa9")
        obj.finish()
        self.assertTrue(actual.matched)
        self.assertFalse(early.matched)
        self.assertFalse(late.matched)
        self.assertEqual(obj.read_since(0), ("Bé".encode(), 5, 2))

    def test_every_clipped_width_is_excluded_even_after_sealing(self):
        for char in ("ø", "水", "🦊", "\ufffd"):
            raw = char.encode()
            for keep in range(1, len(raw)):
                with self.subTest(char=char, keep=keep):
                    obj = self.spool(keep + 1)
                    data = raw + b"X"
                    for byte in data:
                        obj.feed(bytes([byte]))
                    self.assertTrue(obj.watch("X").matched)
                    self.assertFalse(obj.watch(char).matched)
                    self.assertFalse(obj.watch("\ufffd").matched)
                    obj.seal()
                    self.assertFalse(obj.watch("\ufffd").matched)
                    self.assertEqual(obj.snapshot(), data[-obj.capacity:])

    def test_lone_continuations_and_published_replacements_still_count(self):
        for raw, capacity, expected in (
            (b"A\x80B", 2, "\ufffdB"),
            (b"\xed\xa0\x80B", 3, "\ufffd\ufffdB"),
            (b"\xf0\x90\x90\x80\x80B", 3, "\ufffdB"),
            ("é\ufffdB".encode(), 4, "\ufffdB"),
            (b"A\xe2\x98", 2, "\ufffd"),
        ):
            with self.subTest(raw=raw):
                obj = self.spool(capacity)
                obj.feed(raw)
                obj.seal()
                self.assertTrue(obj.watch(expected).matched)
                self.assertFalse(obj.watch("\ufffd" + expected).matched)
                self.assertEqual(obj.snapshot(), raw[-capacity:])

    def test_incomplete_glyph_crosses_smaller_ring(self):
        obj = self.spool(1)
        obj.feed(b"x\xf0\x9f\xa6")
        valid = obj.watch("🦊")
        wrong = obj.watch("\ufffd")
        obj.feed(b"\x8a")
        self.assertTrue(valid.matched)
        self.assertFalse(wrong.matched)
        self.assertFalse(obj.watch("\ufffd").matched)
        obj.feed(b"-" * 65536 + b"A\x80")
        self.assertTrue(obj.watch("\ufffd").matched)
        self.assertEqual(obj.snapshot(), b"\x80")
        self.assertEqual(obj.path.stat().st_size, 1)
