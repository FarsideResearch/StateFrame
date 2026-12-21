"""Strict literal replacement refuses undecodable current source without a draft."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import kernel_jq_finish as jq
import kernel_scope_widen_guard as scope
from kernel_tokenlab_nonpy_edits import applies
from probes import react_repair as owner


def file_identity(path: Path):
    info = path.stat()
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def invalid_offset(data: bytes) -> int:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as error:
        return error.start
    raise AssertionError("fixture must be undecodable")


class LiteralDecodeRefusal(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        environment = patch.dict(os.environ, {
            "STATEFRAME_JQ_FINISH": "on",
            "STATEFRAME_TOKENLAB_NONPY_EDITS": "on",
            "STATEFRAME_EDIT_SHRINK_GUARD": "on",
            "STATEFRAME_EMPIRICAL_FIXES": "on",
            "STATEFRAME_GET_SURE": "on",
            "STATEFRAME_GREEN_LOCK": "terminal",
            "STATEFRAME_EXISTENCE_ORACLE": "off",
        })
        environment.start()
        self.addCleanup(environment.stop)

    def fixture(self, name, data, *, admitted=False):
        path = self.root / name
        with path.open("xb") as stream:
            stream.write(data)
        if admitted:
            read, _ = scope.admit(self.root, path.name)
            self.assertEqual(read, data)
            self.addCleanup(scope.forget, path)
        return path

    def directory_names(self):
        return sorted(path.name for path in self.root.iterdir())

    def assert_invalid_refusal(self, response, data):
        self.assertTrue(response.startswith("str_replace REJECTED: "), response)
        self.assertIn("not valid UTF-8", response)
        self.assertIn(f"byte {invalid_offset(data)}", response)
        response.encode("ascii")
        for prohibited in ("candidate_id", "resubmittable", "SYNTHETIC_MARKER",
                           "codec", "UnicodeDecodeError", "0xff", "0xe2", "\\xff",
                           "\ufffd", "\udcff"):
            self.assertNotIn(prohibited, response)

    def assert_caller_refusal(self, path, response):
        self.assertFalse(owner._str_replace_was_applied(response))
        self.assertTrue(owner._edit_observation_is_rejection(response))
        normalized = owner._normalize_edit_rejection(response, path, root=self.root)
        payload = json.loads(normalized)
        self.assertEqual(payload["status"], "REJECTED")
        self.assertEqual(payload["code"], "EDIT_REJECTED")
        self.assertEqual(payload["path"], path.name)
        self.assertTrue(owner._is_typed_edit_rejection(normalized))
        self.assertTrue(owner._edit_observation_is_rejection(normalized))
        self.assertFalse(owner._str_replace_was_applied(normalized))
        self.assertEqual(payload["alternatives"][0]["hint"], response)
        normalized.encode("ascii")
        for prohibited in ("candidate_id", "SYNTHETIC_MARKER", "0xff", "UnicodeDecodeError"):
            self.assertNotIn(prohibited, normalized)

    def reject_without_mutation(self, path, old, replacement):
        before = path.read_bytes()
        identity = file_identity(path)
        names = self.directory_names()
        drafts = jq.retained_candidates()
        with patch.object(jq, "_atomic_write", wraps=jq._atomic_write) as publish, \
                patch.object(jq, "retain_candidate", wraps=jq.retain_candidate) as retain:
            try:
                return jq.validated_str_replace(path, old, replacement, root=self.root)
            finally:
                publish.assert_not_called()
                retain.assert_not_called()
                self.assertEqual(jq.retained_candidates(), drafts)
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(file_identity(path), identity)
                self.assertEqual(self.directory_names(), names)

    def test_malformed_utf8_is_a_current_source_refusal_in_both_scope_modes(self):
        cases = (
            (b"amount = 6\r\n# SYNTHETIC_MARKER \xff\r\n", "6"),
            (b"amount = 7\n# SYNTHETIC_MARKER \xe2\x82", "7"),
            (b"amount = 8\n# SYNTHETIC_MARKER \xc0\xaf\n", "8"),
            (b"amount = 9\n# SYNTHETIC_MARKER \xff\n", "absent_anchor"),
        )
        for i, (data, old) in enumerate(cases):
            for admitted in (False, True):
                with self.subTest(case=i, admitted=admitted):
                    path = self.fixture(f"stock-{i}-{int(admitted)}.py", data, admitted=admitted)
                    result = self.reject_without_mutation(path, old, "4")
                    self.assert_invalid_refusal(result, data)
                    self.assert_caller_refusal(path, result)

    def test_malformed_second_exact_read_refuses_without_publishing_or_a_draft(self):
        initial = b"amount = 3\r\n"
        changed = b"amount = 3\r\n# SYNTHETIC_MARKER \xff\r\n"
        for admitted in (False, True):
            with self.subTest(admitted=admitted):
                path = self.fixture(f"reread-{int(admitted)}.py", initial, admitted=admitted)
                self.fixture(f"reread-original-{int(admitted)}.bytes", initial)
                names = self.directory_names()
                drafts = jq.retained_candidates()
                real_read = jq._read_source
                calls = []
                changed_identity = []

                def interleaved_read(target, *, calls=calls, changed_identity=changed_identity,
                                     real_read=real_read, **kwargs):
                    calls.append(target)
                    if len(calls) == 2:
                        # A synthetic external writer changes the same file
                        # before the existing no-op comparison's second read.
                        target.write_bytes(changed)
                        changed_identity.append(file_identity(target))
                    return real_read(target, **kwargs)

                with patch.object(jq, "_read_source", side_effect=interleaved_read), \
                        patch.object(jq, "_atomic_write", wraps=jq._atomic_write) as publish, \
                        patch.object(jq, "retain_candidate", wraps=jq.retain_candidate) as retain:
                    try:
                        result = jq.validated_str_replace(path, "3", "4", root=self.root)
                    finally:
                        self.assertEqual(calls, [path, path])
                        publish.assert_not_called()
                        retain.assert_not_called()
                        self.assertEqual(path.read_bytes(), changed)
                        self.assertEqual(file_identity(path), changed_identity[0])
                        self.assertEqual(self.directory_names(), names)
                        self.assertEqual(jq.retained_candidates(), drafts)
                self.assert_invalid_refusal(result, changed)
                self.assert_caller_refusal(path, result)

    def test_empty_anchor_priority_and_missing_path_do_not_read_source(self):
        path = self.fixture("bad.py", b"amount = 5\n# \xff\n")
        with patch.object(jq, "_read_source", side_effect=AssertionError("unexpected read")):
            result = self.reject_without_mutation(path, "", "4")
            self.assertIn("old_str is required", result)
            missing = jq.validated_str_replace(self.root / "absent.py", "5", "6", root=self.root)
            self.assertIn("does not exist", missing)

    def test_valid_multilingual_literal_and_noop_preserve_exact_bytes(self):
        for admitted in (False, True):
            with self.subTest(admitted=admitted):
                source = 'label = "café 東京"\r\namount = 3\n'
                path = self.fixture(f"unicode-{int(admitted)}.py", source.encode(), admitted=admitted)
                old, new = '東京"\r\namount = 3', '京都"\r\namount = 7'
                expected = source.replace(old, new, 1).encode()
                reply = jq.validated_str_replace(path, old, new, root=self.root)
                self.assertTrue(owner._str_replace_was_applied(reply), reply)
                self.assertEqual(path.read_bytes(), expected)
                identity = file_identity(path)
                reply = jq.validated_str_replace(path, new, new, root=self.root)
                self.assertIn("NO-OP", reply)
                self.assertEqual(file_identity(path), identity)
                self.assertEqual(path.read_bytes(), expected)

    def test_enabled_opaque_literal_preserves_undecodable_nonpython_bytes(self):
        for admitted in (False, True):
            with self.subTest(admitted=admitted):
                source = b"units=3\r\nopaque=\xff\xe2\x82\n"
                path = self.fixture(f"data-{int(admitted)}.txt", source, admitted=admitted)
                self.assertTrue(applies(path))
                reply = jq.validated_str_replace(path, "units=3", "units=4", root=self.root)
                self.assertTrue(owner._str_replace_was_applied(reply), reply)
                expected = source.replace(b"units=3", b"units=4", 1)
                self.assertEqual(path.read_bytes(), expected)
                identity = file_identity(path)
                reply = jq.validated_str_replace(path, "units=4", "units=4", root=self.root)
                self.assertIn("NO-OP", reply)
                self.assertEqual(path.read_bytes(), expected)
                self.assertEqual(file_identity(path), identity)

    def test_enabled_json_validation_and_unicode_remain_unchanged(self):
        source = '{"city":"東京","qty":3}\r\n'.encode()
        path = self.fixture("data.json", source)
        self.assertTrue(applies(path))
        reply = jq.validated_str_replace(path, '"qty":3', '"qty":7', root=self.root)
        self.assertTrue(owner._str_replace_was_applied(reply), reply)
        expected = source.replace(b'"qty":3', b'"qty":7', 1)
        self.assertEqual(path.read_bytes(), expected)
        reply = jq.validated_str_replace(path, '"qty":7', '"qty":', root=self.root)
        self.assertIn("invalid JSON", reply)
        self.assertIn("REJECTED", reply)
        self.assertEqual(path.read_bytes(), expected)

    def test_disabled_nonpython_policy_remains_strict_python_route(self):
        with patch.dict(os.environ, {"STATEFRAME_TOKENLAB_NONPY_EDITS": "off"}):
            path = self.fixture("opaque.txt", b"amount = 3\n# \xff\n")
            self.assertFalse(applies(path))
            result = self.reject_without_mutation(path, "3", "4")
            self.assert_invalid_refusal(result, path.read_bytes())
            valid = self.fixture("python-like.txt", b"amount = 3\n")
            reply = jq.validated_str_replace(valid, "3", "4", root=self.root)
            self.assertTrue(owner._str_replace_was_applied(reply), reply)
            self.assertEqual(valid.read_bytes(), b"amount = 4\n")

    def test_whole_module_legacy_revision_and_noop(self):
        original = "amount = 3\r\n"
        for admitted in (False, True):
            with self.subTest(admitted=admitted):
                path = self.fixture(f"module-{int(admitted)}.py", original.encode(), admitted=admitted)
                rendered = original if admitted else original.replace("\r\n", "\n")
                expected = jq.revision(rendered)
                self.assertEqual(jq.current_revision(path), expected)
                reply = jq.replace_module(path, "sha256:stale", source="amount = 4\n", root=self.root)
                self.assertIn("stale revision", reply)
                self.assertEqual(path.read_bytes(), original.encode())
                identity = file_identity(path)
                reply = jq.replace_module(path, expected, source=rendered, root=self.root)
                self.assertIn("NO-OP", reply)
                self.assertEqual(path.read_bytes(), original.encode())
                self.assertEqual(file_identity(path), identity)

    def test_whole_module_unreadable_revision_keeps_existing_candidate_contract(self):
        for admitted in (False, True):
            with self.subTest(admitted=admitted):
                data = b"amount = 3\n# \xff\n"
                path = self.fixture(f"bad-module-{int(admitted)}.py", data, admitted=admitted)
                drafts = jq.retained_candidates()
                reply = jq.replace_module(path, jq.revision("amount = 3\n"),
                                          source="amount = 4\n", root=self.root)
                self.assertTrue(reply.startswith("replace_module REJECTED:"), reply)
                self.assertIn("cannot read current revision", reply)
                self.assertIn("candidate_id=", reply)
                new = set(jq.retained_candidates()) - set(drafts)
                candidate, = new
                self.assertEqual(jq.candidate_source(candidate, path=path), "amount = 4\n")
                self.assertEqual(path.read_bytes(), data)

    def test_unrelated_oserror_is_not_caught_by_literal_decode_fix(self):
        path = self.fixture("denied.py", b"amount = 3\n")
        with patch.object(jq, "_read_source", side_effect=OSError("synthetic read failure")), \
                self.assertRaisesRegex(OSError, "synthetic read failure"):
            self.reject_without_mutation(path, "3", "4")

    def test_valid_utf8_syntax_and_protection_guard_still_refuse(self):
        path = self.fixture("guarded.py", b"amount = 3\n")
        before = path.read_bytes()
        protected = jq.validated_str_replace(path, "3", "4", root=self.root,
                                            protected_paths=(path,))
        self.assertIn("protected file", protected)
        self.assertEqual(path.read_bytes(), before)
        syntax = jq.validated_str_replace(path, "3", "(", root=self.root)
        self.assertIn("REJECTED", syntax)
        self.assertNotIn("not valid UTF-8", syntax)
        self.assertEqual(path.read_bytes(), before)

    def test_default_switch_and_ordinary_writer_unchanged(self):
        with patch.dict(os.environ):
            os.environ.pop("STATEFRAME_JQ_FINISH", None)
            self.assertFalse(jq.enabled())
            path = self.fixture("ordinary.py", b"amount = 3\n# SYNTHETIC_MARKER \xff\n")
            response = owner.str_replace_edit(path, "3", "4", root=self.root)
            self.assertTrue(response.startswith("str_replace REJECTED: "))
            self.assertIn("not valid UTF-8", response)
            self.assertFalse(owner._str_replace_was_applied(response))
            self.assertEqual(path.read_bytes(), b"amount = 3\n# SYNTHETIC_MARKER \xff\n")


if __name__ == "__main__":
    unittest.main()
