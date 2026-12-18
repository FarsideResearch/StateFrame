"""Remembered checkpoint secret verdicts: path text, audit-journal prefixes and meta sequence numbers.

Every remembered answer must equal a fresh computation: these tests run the cold path (memo
emptied before each call, which is the original code path) beside the warm path on adversarial
inputs and compare outcomes, stored bytes and exceptions, and they count the work the warm path skips.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import random
import shutil
import sys
from pathlib import Path

import pytest

from stateframe.engine import kernel_checkpoint as checkpoint
from stateframe.engine.kernel_secret_scan import SecretScanner

_RAW_KEY = bytes(range(1, 33))
_TEXT_KEY = "A" * 15 + "\n" + "B" * 16
_ROCKET_KEY = "A" * 14 + "\U0001f680" + "B" * 14
_JOURNAL = "worker/measurement-runs/fixture/events.jsonl"


@pytest.fixture(autouse=True)
def _isolated_guard(monkeypatch):
    monkeypatch.setattr(checkpoint, "_SECRETS", [])
    monkeypatch.setattr(checkpoint, "_SECRET_GENERATION", 0)
    monkeypatch.setattr(checkpoint, "_VERIFIED_POOL_IDENTITIES", set())
    monkeypatch.setattr(checkpoint, "_STABLE_POOL_IDENTITIES", set())
    monkeypatch.setattr(checkpoint, "_PATH_SCAN_CLEAN", ((), checkpoint._CleanPathMemo()))
    monkeypatch.setattr(checkpoint, "_JOURNAL_SCAN_STATE", {})
    monkeypatch.setattr(checkpoint, "_META_SEQ_MEMO", {})
    monkeypatch.setattr(checkpoint, "_SAVE", {})


def _reference_path_check(path) -> BaseException | None:
    try:
        checkpoint._check_registered_secrets(
            os.fsencode(path), failure_type=checkpoint._StateFileSecretError)
    except BaseException as error:  # noqa: BLE001 - compared below
        return error
    return None


def _memo_path_check(path) -> BaseException | None:
    try:
        checkpoint._check_path_secrets(path)
    except BaseException as error:  # noqa: BLE001 - compared below
        return error
    return None


def _same_outcome(left: BaseException | None, right: BaseException | None) -> bool:
    if left is None or right is None:
        return left is right
    return type(left) is type(right) and left.args == right.args


def _count_scans(monkeypatch) -> list[bytes]:
    seen: list[bytes] = []
    real = checkpoint._check_registered_secrets

    def counting(data, *args, **kwargs):
        seen.append(bytes(data))
        return real(data, *args, **kwargs)

    monkeypatch.setattr(checkpoint, "_check_registered_secrets", counting)
    return seen


# --------------------------------------------------------------------------- path text


def _adversarial_paths(base: str) -> list[str]:
    text = _TEXT_KEY
    return [
        f"{base}/plain/file.py",
        f"{base}/{_RAW_KEY.hex()}/file.py",
        f"{base}/{_RAW_KEY.hex().upper()}.txt",
        f"{base}/x{json.dumps(text)[1:-1]}y",
        f"{base}/" + "".join(f"\\u{ord(char):04x}" for char in text),
        f"{base}/{text.replace(chr(10), '')}",
        f"{base}/" + os.fsdecode(_RAW_KEY[:20]),
        f"{base}/" + os.fsdecode(_RAW_KEY),
        f"{base}/trailing\\u",
        f"{base}/\\ud83d",
    ]


def test_path_memo_matches_fresh_scan_for_adversarial_paths(monkeypatch):
    checkpoint.register_secret(_RAW_KEY)
    checkpoint.register_secret(_TEXT_KEY)
    paths = _adversarial_paths("/run/env")
    for _ in range(3):  # cold, then warm, then warm again
        for path in paths:
            for form in (path, Path(path), os.fsencode(path)):
                assert _same_outcome(_memo_path_check(form), _reference_path_check(form)), path
    refused = [path for path in paths if _reference_path_check(path) is not None]
    assert len(refused) >= 4  # the fixture really exercises refusals, not just clean paths
    assert all(isinstance(_memo_path_check(path), checkpoint._StateFileSecretError) for path in refused)


def test_path_memo_skips_repeat_scans_but_never_caches_refusals(monkeypatch):
    checkpoint.register_secret(_TEXT_KEY)
    scans = _count_scans(monkeypatch)
    clean, bad = "/run/env/a.py", "/run/env/" + json.dumps(_TEXT_KEY)[1:-1]
    for _ in range(5):
        checkpoint._check_path_secrets(clean)
    assert scans == [os.fsencode(clean)]
    for _ in range(3):
        with pytest.raises(checkpoint._StateFileSecretError, match="registered secret"):
            checkpoint._check_path_secrets(bad)
    assert scans.count(os.fsencode(bad)) == 3


@pytest.mark.parametrize("change", ["register", "replace-list", "edit-in-place", "depth", "scanner"])
def test_path_memo_forgets_clean_verdicts_when_any_scan_input_changes(monkeypatch, change):
    path = "/run/env/pkg/" + _TEXT_KEY.replace("\n", "\\n") + ".py"
    checkpoint.register_secret(b"unrelated-secret-0001")
    checkpoint._check_path_secrets(path)  # clean under the first secret set
    if change == "register":
        checkpoint.register_secret(_TEXT_KEY)
    elif change == "replace-list":  # no generation bump: content identity must still change
        monkeypatch.setattr(checkpoint, "_SECRETS", [b"unrelated-secret-0001", _TEXT_KEY.encode()])
    elif change == "edit-in-place":
        checkpoint._SECRETS[:] = [_TEXT_KEY.encode()]
    elif change == "depth":
        # One decoding stage still finds the single-escaped key; zero stages did not.
        monkeypatch.setattr(checkpoint, "_SECRETS", [_TEXT_KEY.encode()])
        monkeypatch.setattr(checkpoint, "_SECRET_JSON_MAX_DEPTH", 0)
        monkeypatch.setattr(checkpoint, "_PATH_SCAN_CLEAN", ((), checkpoint._CleanPathMemo()))
        checkpoint._check_path_secrets(path)  # raw bytes do not contain the key
        monkeypatch.setattr(checkpoint, "_SECRET_JSON_MAX_DEPTH", 1)
    else:
        class Stricter(SecretScanner):
            def feed(self, data):
                return True

        monkeypatch.setattr(checkpoint, "SecretScanner", Stricter)
    with pytest.raises(checkpoint._StateFileSecretError, match="registered secret"):
        checkpoint._check_path_secrets(path)


def test_path_memo_does_not_file_a_verdict_when_secrets_change_during_the_scan(monkeypatch):
    path = "/run/env/" + _TEXT_KEY.replace("\n", "") + ".py"
    real = checkpoint._check_registered_secrets

    def registering(data, *args, **kwargs):
        result = real(data, *args, **kwargs)
        checkpoint._SECRETS.append(_TEXT_KEY.replace("\n", "").encode())
        return result

    monkeypatch.setattr(checkpoint, "_check_registered_secrets", registering)
    checkpoint._check_path_secrets(path)
    monkeypatch.setattr(checkpoint, "_check_registered_secrets", real)
    identity, clean = checkpoint._PATH_SCAN_CLEAN
    assert os.fsencode(path) not in clean
    with pytest.raises(checkpoint._StateFileSecretError):
        checkpoint._check_path_secrets(path)


def test_path_memo_is_bounded(monkeypatch):
    monkeypatch.setattr(checkpoint, "_PATH_SCAN_LIMIT", 8)
    checkpoint.register_secret(_RAW_KEY)
    for number in range(100):
        checkpoint._check_path_secrets(f"/run/env/file-{number}.py")
        assert len(checkpoint._PATH_SCAN_CLEAN[1]) <= 8


def test_copy_tree_refuses_a_path_that_becomes_secret_bearing(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "_DIGEST_MEMO", {})
    monkeypatch.setattr(checkpoint, "_RACY_WINDOW_NS", 0)
    env = tmp_path / "env"
    marker = "tokenvalue-0123456789"
    (env / "pkg").mkdir(parents=True)
    for number in range(40):
        (env / "pkg" / f"mod{number}.py").write_bytes(b"x = %d\n" % number)
    (env / "pkg" / f"{marker}.py").write_bytes(b"clean bytes\n")
    os.symlink(f"pkg/{marker}.py", env / "link.py")
    checkpoint.register_secret(b"unrelated-secret-0001")
    scans = _count_scans(monkeypatch)
    checkpoint._copy_tree(env, tmp_path / "s1", None, set())
    first = len(scans)
    scans.clear()
    checkpoint._copy_tree(env, tmp_path / "s2", tmp_path / "s1", set())
    path_scans = [data for data in scans if data.startswith(os.fsencode(env)) or data.startswith(b"pkg/")]
    assert path_scans == [], "unchanged path text was scanned again under the same secret set"
    assert first > 40
    checkpoint.register_secret(marker)
    with pytest.raises(checkpoint._StateFileSecretError, match="registered secret"):
        checkpoint._copy_tree(env, tmp_path / "s3", tmp_path / "s2", set())


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork boundary")
def test_path_memo_across_fork_is_exact_in_child_and_parent(monkeypatch):
    marker = "childsecret-0123456789"
    path = f"/run/env/{marker}.py"
    checkpoint.register_secret(b"unrelated-secret-0001")
    scans = _count_scans(monkeypatch)
    checkpoint._check_path_secrets(path)
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - runs in the child
        code = 1
        try:
            os.close(read_end)
            scans.clear()
            checkpoint._check_path_secrets(path)  # the inherited clean verdict still applies
            if scans == []:
                checkpoint.register_secret(marker)
                try:
                    checkpoint._check_path_secrets(path)
                except checkpoint._StateFileSecretError:
                    code = 0
        finally:
            os.write(write_end, bytes([code]))
            os._exit(code)
    os.close(write_end)
    status = os.read(read_end, 1)
    os.close(read_end)
    os.waitpid(pid, 0)
    assert status == b"\x00"
    # The child's registration and its fresh memo stayed in the child.
    assert marker.encode() not in checkpoint._SECRETS
    scans.clear()
    checkpoint._check_path_secrets(path)
    assert scans == []


# --------------------------------------------------------------------------- audit journal


class _Journal:
    """One live journal plus its checkpoint chain, saved through ``_snapshot_appended_file``."""

    def __init__(self, base: Path, *, cold: bool):
        self.base = base
        self.cold = cold
        self.source = base / "events.jsonl"
        self.root = base / "checkpoints"
        self.root.mkdir(parents=True)
        self.source.write_bytes(b"")
        self.rows: list = []
        self.seq = 0

    def checkpoint(self) -> tuple[str, object]:
        self.seq += 1
        if self.cold:  # forget only this journal: the warm twin keeps its carried state
            checkpoint._JOURNAL_SCAN_STATE.pop(os.path.abspath(self.source), None)
        chunks: dict = {}
        target = self.base / f"target-{self.seq}"
        try:
            checkpoint._snapshot_appended_file(
                self.source, target, _JOURNAL, self.root, self.rows, chunks, self.seq)
        except BaseException as error:  # noqa: BLE001 - compared below
            return "error", (type(error), error.args, target.exists())
        self.rows = chunks[_JOURNAL]
        stored = []
        for name, start, end, raw, digest in self.rows:
            stored.append((start, end, raw, digest,
                           (self.root / checkpoint.CACHE_DIR / name).read_bytes()))
        return "ok", stored


def _pair(tmp_path: Path) -> tuple[_Journal, _Journal]:
    return _Journal(tmp_path / "cold", cold=True), _Journal(tmp_path / "warm", cold=False)


def _append(journals, data: bytes) -> None:
    for journal in journals:
        with journal.source.open("ab") as stream:
            stream.write(data)


def _oracle_refuses(journal: _Journal) -> bool:
    scanner = SecretScanner(checkpoint._SECRETS, stages=checkpoint._SECRET_JSON_MAX_DEPTH)
    data = journal.source.read_bytes()
    for start in range(0, len(data), 7919):  # an unrelated read size: verdicts are split-invariant
        if scanner.feed(data[start:start + 7919]):
            return True
    return scanner.finish()


def _step(journals) -> tuple:
    """Checkpoint both journals; outcomes must match each other and an independent full-stream oracle."""
    cold, warm = journals
    covered = warm.rows[-1][2] if warm.rows else 0
    changed = warm.source.stat().st_size != covered
    refuses = bool(checkpoint._SECRETS) and _oracle_refuses(warm)
    first = cold.checkpoint()
    second = warm.checkpoint()
    assert first == second
    if changed and checkpoint._SECRETS:
        refused = first[0] == "error" and "registered secret" in str(first[1][1])
        assert refused == refuses
    return first


def _u_escape(secret: str) -> str:
    out = []
    for char in secret:
        code = ord(char)
        if code < 0x10000:
            out.append(f"\\u{code:04x}")
        else:
            code -= 0x10000
            out.append(f"\\u{0xD800 + (code >> 10):04x}\\u{0xDC00 + (code & 0x3FF):04x}")
    return "".join(out)


def _encodings(secret: str | bytes) -> list[bytes]:
    if isinstance(secret, bytes):  # registered raw bytes also guard their lowercase hex
        return [secret, secret.hex().encode(), secret.hex().upper().encode()]
    return [
        secret.encode("utf-8", errors="surrogatepass"),
        json.dumps({"k": secret}).encode(),
        ('{"k":"' + _u_escape(secret) + '"}').encode(),
        json.dumps(json.dumps(secret)).encode(),
    ]


@pytest.mark.parametrize("secret", [_TEXT_KEY, _ROCKET_KEY, _RAW_KEY])
def test_journal_secret_straddling_the_checkpoint_boundary_is_refused(tmp_path, secret):
    checkpoint.register_secret(secret)
    for index, payload in enumerate(_encodings(secret)):
        cuts = sorted({1, 2, len(payload) // 2, len(payload) - 6, len(payload) - 2, len(payload) - 1})
        for cut in cuts:
            journals = _pair(tmp_path / f"{index}-{cut}")
            _append(journals, b'{"event": "start"}\n' * 50)
            assert _step(journals)[0] == "ok"
            _append(journals, payload[:cut])
            outcomes = [_step(journals)]
            _append(journals, payload[cut:] + b"\n")
            outcomes.append(_step(journals))
            assert any(kind == "error" and "registered secret" in str(detail[1])
                       for kind, detail in outcomes), (index, cut)
            if len(payload) - cut > 8:
                assert outcomes[0][0] == "ok", (index, cut)  # the key straddles: refused only after


def test_journal_steady_state_scans_only_the_appended_suffix(tmp_path, monkeypatch):
    checkpoint.register_secret(_TEXT_KEY)
    scans = _count_scans(monkeypatch)
    journal = _Journal(tmp_path / "warm", cold=False)
    appended = []
    for number in range(12):
        block = (json.dumps({"n": number, "text": "line with \\n escapes " * 20}) + "\n").encode() * 40
        _append([journal], block)
        scans.clear()
        assert journal.checkpoint()[0] == "ok"
        scanned = sum(len(data) for data in scans)
        appended.append((scanned, len(block)))
    # Every checkpoint scans exactly its new bytes (the empty EOF flush adds nothing).
    assert all(scanned == size for scanned, size in appended), appended


@pytest.mark.parametrize("event", ["register", "truncate", "regrow", "rewrite-secret",
                                   "rewrite-escape", "replace-inode", "replace-list"])
def test_journal_falls_back_to_a_full_scan_when_the_prefix_is_not_proven(tmp_path, monkeypatch, event):
    marker = "laterkey-0123456789"
    checkpoint.register_secret(_TEXT_KEY)
    scans = _count_scans(monkeypatch)  # installed first: it is part of the scan identity
    journals = _pair(tmp_path)
    head = b'{"event": "start", "note": "' + marker.encode() + b'"}\n'
    _append(journals, head + b'{"event": "body", "v": "\\\\"}\n' * 200)
    assert _step(journals)[0] == "ok"
    _append(journals, b'{"event": "more"}\n' * 100)
    assert _step(journals)[0] == "ok"
    if event == "register":
        checkpoint.register_secret(marker)  # the committed prefix now holds a registered secret
    elif event == "replace-list":
        checkpoint._SECRETS[:] = [_TEXT_KEY.encode(), marker.encode()]  # no generation bump
    for journal in journals:
        data = journal.source.read_bytes()
        if event == "truncate":
            journal.source.write_bytes(data[:len(data) // 3])
        elif event == "regrow":
            journal.source.write_bytes(data[:100] + b'{"x": 1}\n' * 600)
        elif event == "rewrite-secret":
            # Same inode and length, last committed chunk untouched: only the prefix digest differs.
            secret_line = json.dumps({"k": _TEXT_KEY}).encode()
            changed = secret_line + data[len(secret_line):]
            with journal.source.open("r+b") as stream:
                stream.write(changed[:len(secret_line)])
        elif event == "rewrite-escape":
            # Clean bytes changed in place inside an older chunk: the prefix digest differs.
            with journal.source.open("r+b") as stream:
                stream.seek(len(head))
                stream.write(b'{"event": "body", "v": "\\u00"}\n')
        elif event == "replace-inode":
            copy = journal.base / "copy.jsonl"
            shutil.copy2(journal.source, copy)
            os.replace(copy, journal.source)
    _append(journals, b'{"event": "after"}\n' * 10)
    scans.clear()
    outcome = _step(journals)
    if event in ("register", "replace-list", "rewrite-secret"):
        assert outcome[0] == "error" and "registered secret" in str(outcome[1][1])
    else:
        assert outcome[0] == "ok"
    # The warm journal rescanned its whole prefix exactly like the cold one.
    if outcome[0] == "ok":
        size = journals[1].source.stat().st_size
        assert sum(len(data) for data in scans) == 2 * size


def test_journal_pending_escape_across_boundary_continues_exactly(tmp_path):
    checkpoint.register_secret(_ROCKET_KEY)
    journals = _pair(tmp_path)
    encoded = json.dumps(_ROCKET_KEY).encode()  # ASCII: the rocket is a surrogate-pair escape
    high = encoded.index(b"\\ud83d")
    _append(journals, b"{}\n" * 10 + encoded[:high + 6])  # ends right after the high surrogate
    assert _step(journals)[0] == "ok"
    _append(journals, encoded[high + 6:] + b"\n")
    outcome = _step(journals)
    assert outcome[0] == "error" and "registered secret" in str(outcome[1][1])


def test_journal_eof_refusal_leaves_no_resume_state(tmp_path):
    lone = "prefixvalue\ud800"
    checkpoint.register_secret(lone.encode("utf-8", errors="surrogatepass"))
    journals = _pair(tmp_path)
    _append(journals, b'{"a": 1}\n' * 5)
    assert _step(journals)[0] == "ok"
    warm_key = os.path.abspath(journals[1].source)
    before = checkpoint._JOURNAL_SCAN_STATE[warm_key]
    _append(journals, b'"prefixvalue\\ud800')
    outcome = _step(journals)
    assert outcome[0] == "error"
    assert checkpoint._JOURNAL_SCAN_STATE[warm_key] is before  # only a clean, finished scan is carried
    _append(journals, b'\\u0041"\n')  # the pending escape resolves to a pair-less high + "A"
    assert _step(journals)[0] == "error"


def test_journal_without_secrets_matches_and_keeps_no_state(tmp_path):
    journals = _pair(tmp_path)
    for number in range(4):
        _append(journals, b'{"n": %d}\n' % number * 30)
        assert _step(journals)[0] == "ok"
    assert checkpoint._JOURNAL_SCAN_STATE == {}


def test_journal_random_appends_match_the_full_rescan(tmp_path):
    rng = random.Random(20261217)
    secrets = [_TEXT_KEY, _ROCKET_KEY]
    for secret in secrets:
        checkpoint.register_secret(secret)
    pieces = [b'{"e": "plain"}\n', b'"\\\\"', b"\\u00", b"41", b"\\", b"n", b"\\ud83d", b"\\ude80",
              b'"\\n"', b"A" * 15, b"B" * 16, b"\n"]
    for trial in range(30):
        journals = _pair(tmp_path / str(trial))
        steps = rng.randint(3, 9)
        for step in range(steps):
            data = b"".join(rng.choice(pieces) for _ in range(rng.randint(1, 60)))
            if rng.random() < 0.15:
                secret = rng.choice(secrets)
                payload = rng.choice(_encodings(secret))
                cut = rng.randint(0, len(payload))
                data += payload[:cut]
                _append(journals, data)
                _step(journals)
                data = payload[cut:]
            _append(journals, data)
            outcome = _step(journals)
            if outcome[0] == "error":
                break


def test_journal_state_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "_JOURNAL_SCAN_LIMIT", 3)
    checkpoint.register_secret(_TEXT_KEY)
    for number in range(8):
        journal = _Journal(tmp_path / str(number), cold=False)
        _append([journal], b'{"a": 1}\n')
        assert journal.checkpoint()[0] == "ok"
        assert len(checkpoint._JOURNAL_SCAN_STATE) <= 3


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork boundary")
def test_journal_state_across_fork_child_refuses_and_parent_stays_incremental(tmp_path, monkeypatch):
    marker = "childonly-0123456789"
    checkpoint.register_secret(_TEXT_KEY)
    scans = _count_scans(monkeypatch)
    journal = _Journal(tmp_path / "warm", cold=False)
    _append([journal], b'{"note": "' + marker.encode() + b'"}\n' + b'{"a": 1}\n' * 100)
    assert journal.checkpoint()[0] == "ok"
    pid = os.fork()
    if pid == 0:  # pragma: no cover - runs in the child
        code = 1
        try:
            checkpoint.register_secret(marker)  # child-only secret, already inside the prefix
            _append([journal], b'{"b": 2}\n')
            result = journal.checkpoint()
            code = 0 if result[0] == "error" and "registered secret" in str(result[1][1]) else 3
        finally:
            os._exit(code)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    # The parent never saw the child's secret, so it resumes and scans only the new bytes. The
    # child appended one line to the shared file before refusing; the parent scans it too.
    _append([journal], b'{"c": 3}\n')
    scans.clear()
    assert journal.checkpoint()[0] == "ok"
    assert sum(len(data) for data in scans) == len(b'{"b": 2}\n{"c": 3}\n')


def test_scanner_copy_continues_like_the_original():
    import copy
    secrets = [_TEXT_KEY.encode(), _ROCKET_KEY.encode(), _RAW_KEY, _RAW_KEY.hex().encode()]
    stream = b"".join(_encodings(_TEXT_KEY)[2:4]) + b"\\ud83d"
    rng = random.Random(7)
    for _ in range(200):
        cut = rng.randint(0, len(stream))
        original = SecretScanner(secrets, stages=checkpoint._SECRET_JSON_MAX_DEPTH)
        original.feed(b"x" * rng.randint(0, 70) + stream[:cut])
        clone = copy.deepcopy(original)
        rest = stream[cut:] + rng.choice([b"\\ude80", b"", b"zz"])
        assert (clone.feed(rest) or clone.finish()) == (original.feed(rest) or original.finish())


# --------------------------------------------------------------------------- meta sequence numbers


def test_next_seq_matches_a_fresh_parse_and_skips_unchanged_metas(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "_STATE", {})
    root = tmp_path / "checkpoints"
    for number, seq in ((1, 4), (2, 9), (3, "bad")):
        folder = root / f"000{number}-1"
        folder.mkdir(parents=True)
        (folder / checkpoint.META_FILE).write_text(json.dumps({"seq": seq, "pad": "x" * 5000}))
    (root / "0004-1").mkdir()
    (root / "0004-1" / checkpoint.META_FILE).write_text("{not json")
    (root / ".tmp").mkdir()
    loads = []
    real = json.loads
    monkeypatch.setattr(checkpoint.json, "loads", lambda text, *a, **k: loads.append(1) or real(text, *a, **k))
    assert checkpoint._next_seq(root) == 10
    first = len(loads)
    assert checkpoint._next_seq(root) == 10
    # Unchanged metas with integer seq are not parsed again; bad ones are, exactly as before.
    assert len(loads) - first == 2
    # Same length, same mtime, different seq: the text comparison still sees it.
    meta = root / "0002-1" / checkpoint.META_FILE
    info = meta.stat()
    meta.write_text(json.dumps({"seq": 7, "pad": "x" * 5000}))
    os.utime(meta, ns=(info.st_atime_ns, info.st_mtime_ns))
    assert checkpoint._next_seq(root) == 8
    (root / "0005-1").mkdir()
    (root / "0005-1" / checkpoint.META_FILE).write_text("[1, 2]")
    with pytest.raises(AttributeError):  # a non-object meta fails exactly as before
        checkpoint._next_seq(root)


def test_next_seq_memo_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "_STATE", {})
    monkeypatch.setattr(checkpoint, "_META_SEQ_LIMIT", 3)
    root = tmp_path / "checkpoints"
    for number in range(10):
        folder = root / f"{number:04d}-1"
        folder.mkdir(parents=True)
        (folder / checkpoint.META_FILE).write_text(json.dumps({"seq": number}))
        assert checkpoint._next_seq(root) == number + 1
        assert len(checkpoint._META_SEQ_MEMO) <= 3


# --------------------------------------------------------------------------- whole saves


@pytest.fixture
def _synthetic_save(monkeypatch):
    monkeypatch.setenv(checkpoint.LEGACY_DIRECT_ENGINE_ENV, "1")
    monkeypatch.setenv(checkpoint._PUBLICATION_SWITCH, "off")
    monkeypatch.setenv(checkpoint.KEEP_ENV, "2")
    monkeypatch.setattr(checkpoint, "_SIGNING_KEY", [b"scan-memo-test-signing-key-0123456"])
    monkeypatch.setattr(checkpoint, "_PRODUCT_HOST", True)
    monkeypatch.setattr(checkpoint, "_HOST_IDENTITY_BOUND", False)
    monkeypatch.setattr(checkpoint, "_FINGERPRINT", None)
    monkeypatch.setattr(checkpoint, "_POOL_KNOWN", {})
    monkeypatch.setattr(checkpoint, "_DIGEST_MEMO", {})
    monkeypatch.setattr(checkpoint, "_STATE", {})
    context = {name: {} for name in ("hostfns", "participants", "framecells", "framefuncs", "cvars")}
    state = {"frame": {}, "modules": {}, "classes": {}, "patched": {}, "participants": {},
             "context": [], "random": random.getstate()}
    monkeypatch.setattr(checkpoint, "collect", lambda _frame: (dict(state), context))
    monkeypatch.setattr(checkpoint, "dump_to",
                        lambda stream, payload, _ctx, protocol=5: pickle.dump(payload, stream))


def _save(run: Path, step: int, *, background: bool) -> Path:
    checkpoint._STATE["setup"] = {"code": sys._getframe().f_code, "line": 0, "funcs": frozenset()}
    saved = checkpoint.save(sys._getframe(), step, run, background=background)
    if background:
        checkpoint.finish_background_writer()
    return saved


def _make_run(run: Path) -> Path:
    for group in range(6):
        folder = run / "env" / "lib" / f"pkg{group}"
        folder.mkdir(parents=True)
        for number in range(30):
            (folder / f"mod{number}.py").write_bytes(b"value = %d\n" % number)
    journal = run / _JOURNAL
    journal.parent.mkdir(parents=True)
    journal.write_bytes(b'{"event": "start"}\n')
    return journal


def _durable_view(saved: Path) -> dict:
    meta = json.loads((saved / checkpoint.META_FILE).read_text())
    files = {}
    for path in sorted((saved / "run").rglob("*")):
        if path.is_file() and not path.is_symlink():
            files[str(path.relative_to(saved))] = hashlib.sha256(path.read_bytes()).hexdigest()
    chunks = {}
    for relative, rows in meta["file_chunks"].items():
        chunks[relative] = [(row[1], row[2], row[3], row[4]) for row in rows]
    return {"files": files, "chunks": chunks, "sha": meta["file_sha256"], "modes": meta["file_modes"],
            "seq": meta["seq"], "step": meta["step"]}


@pytest.mark.parametrize("background", [False, True])
def test_whole_saves_are_identical_with_and_without_remembered_verdicts(
        tmp_path, monkeypatch, _synthetic_save, background):
    checkpoint.register_secret(_TEXT_KEY)
    views = {}
    for mode in ("cold", "warm"):
        monkeypatch.setattr(checkpoint, "_STATE", {})
        monkeypatch.setattr(checkpoint, "_POOL_KNOWN", {})
        monkeypatch.setattr(checkpoint, "_DIGEST_MEMO", {})
        run = tmp_path / mode / "run"
        journal = _make_run(run)
        views[mode] = []
        for step in range(1, 6):
            with journal.open("ab") as stream:
                stream.write(b'{"step": %d, "text": "a \\n b"}\n' % step * 50)
            (run / "env" / "lib" / "pkg0" / f"new{step}.py").write_bytes(b"step %d\n" % step)
            if mode == "cold":
                checkpoint._PATH_SCAN_CLEAN = ((), checkpoint._CleanPathMemo())
                checkpoint._JOURNAL_SCAN_STATE.clear()
                checkpoint._META_SEQ_MEMO.clear()
            views[mode].append(_durable_view(_save(run, step, background=background)))
    assert views["cold"] == views["warm"]


@pytest.mark.parametrize("background", [False, True])
def test_whole_save_refuses_secrets_registered_mid_run(tmp_path, monkeypatch, _synthetic_save, background):
    marker = "midrunkey-0123456789"
    checkpoint.register_secret(_TEXT_KEY)
    run = tmp_path / "run"
    journal = _make_run(run)
    (run / "env" / "lib" / "pkg1" / f"{marker}.py").write_bytes(b"clean\n")
    _save(run, 1, background=background)
    _save(run, 2, background=background)
    checkpoint.register_secret(marker)
    with pytest.raises(checkpoint.CheckpointError, match="registered secret"):
        _save(run, 3, background=background)
    (run / "env" / "lib" / "pkg1" / f"{marker}.py").unlink()
    # The journal never held the marker, so the save resumes; then a straddling key refuses.
    encoded = json.dumps({"k": _TEXT_KEY}).encode()
    with journal.open("ab") as stream:
        stream.write(encoded[:20])
    _save(run, 4, background=background)
    with journal.open("ab") as stream:
        stream.write(encoded[20:] + b"\n")
    with pytest.raises(checkpoint.CheckpointError, match="registered secret"):
        _save(run, 5, background=background)


# ----------------------------------------------------------------- memo byte budget / eviction


def test_path_memo_byte_budget_holds_for_maximal_length_paths(monkeypatch):
    monkeypatch.setattr(checkpoint, "_PATH_SCAN_BYTES", 1 << 20)
    checkpoint.register_secret(_RAW_KEY)
    for number in range(2000):
        path = "/" + ("d%06d" % number) * 585  # ~4 KiB, the longest realistic path
        assert _same_outcome(_memo_path_check(path), _reference_path_check(path))
        memo = checkpoint._PATH_SCAN_CLEAN[1]
        assert memo.nbytes == sum(len(key) for key in memo)
        assert memo.nbytes <= 1 << 20
    assert len(checkpoint._PATH_SCAN_CLEAN[1]) > 0


def test_path_memo_skips_a_single_path_larger_than_the_budget(monkeypatch):
    monkeypatch.setattr(checkpoint, "_PATH_SCAN_BYTES", 64)
    checkpoint.register_secret(_RAW_KEY)
    checkpoint._check_path_secrets("/" + "x" * 200)
    assert len(checkpoint._PATH_SCAN_CLEAN[1]) == 0


def test_path_memo_verdicts_stay_identical_under_eviction(monkeypatch):
    monkeypatch.setattr(checkpoint, "_PATH_SCAN_LIMIT", 16)
    monkeypatch.setattr(checkpoint, "_PATH_SCAN_BYTES", 600)
    checkpoint.register_secret(_TEXT_KEY)
    rng = random.Random(7)
    paths = [f"/run/env/p{n}/" + "q" * rng.randrange(1, 60) for n in range(80)]
    paths += ["/run/env/" + _TEXT_KEY.replace("\n", "") + ".py", "/x/" + _TEXT_KEY]
    for _ in range(4):
        rng.shuffle(paths)
        for path in paths:
            assert _same_outcome(_memo_path_check(path), _reference_path_check(path))
            memo = checkpoint._PATH_SCAN_CLEAN[1]
            assert len(memo) <= 16 and memo.nbytes <= 600


def test_path_memo_keeps_hit_rate_for_a_tree_above_the_old_cap(monkeypatch):
    import tracemalloc

    checkpoint.register_secret(_RAW_KEY)
    paths = [f"/run/env/lib/python3.12/site-packages/pkg{n // 100}/mod{n}.py" for n in range(200_000)]
    scans = _count_scans(monkeypatch)
    tracemalloc.start()
    for _ in range(3):  # repeated checkpoints over the same tree
        for path in paths:
            checkpoint._check_path_secrets(path)
    current, _peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(scans) == len(paths)  # only the first checkpoint scans: hit rate 2/3 overall, 1.0 after
    memo = checkpoint._PATH_SCAN_CLEAN[1]
    assert len(memo) == len(paths)
    assert memo.nbytes <= checkpoint._PATH_SCAN_BYTES
    assert current < 120 << 20
