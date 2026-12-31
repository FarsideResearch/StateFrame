from __future__ import annotations

import hashlib
import json
import os
import re
import runpy
import shutil
import stat
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from stateframe import __version__
from tests._journal import journal_bytes
from tests.otel.test_phases import write_phase_run
from tests.otel.test_sources import KEY
from tests.otlp_receiver import OTLPReceiver, assert_capture_clean

ROOT = Path(__file__).resolve().parents[2]
_NUMBER = r"(?:0|[1-9][0-9]*)"
_PRERELEASE_ID = rf"(?:{_NUMBER}|[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_SEMVER = re.compile(
    rf"(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?:{_BUILD_ID}(?:\.{_BUILD_ID})*))?\Z"
)
_RELEASE_HEADING = re.compile(
    rf"^## (?P<version>{_NUMBER}\.{_NUMBER}\.{_NUMBER}) \(\d{{4}}-\d{{2}}-\d{{2}}\)$",
    re.MULTILINE,
)


def test_phase_timing_feature_has_unreleased_changelog_entry():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    # The entry sits under "## Unreleased" before the cut and under its version heading after it, so search
    # every section newer than 0.10.5 rather than only Unreleased (which a released tree no longer has).
    release_start = changelog.find("## 0.10.5")
    first_section = changelog.find("\n## ")
    assert 0 <= first_section < release_start
    newer = changelog[first_section:release_start]
    assert any(line.startswith("- ") and "phase timing spans" in line.lower()
               for line in newer.splitlines())


def _run_python(code: str, *, home: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    process_env = {key: value for key, value in os.environ.items()
                   if not key.startswith("STATEFRAME_")}
    process_env["PYTHONPATH"] = str(ROOT / "src")
    if env:
        process_env.update(env)
    process_env = isolated_stateframe_home(process_env, home)
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=process_env,
                          text=True, capture_output=True, check=False, timeout=10)


def test_off_imports_are_baseline(tmp_path):
    product_import = _run_python(r'''
import importlib, json, sys
importlib.import_module("stateframe.cli")
loaded = sorted(name for name in sys.modules
                if name == "stateframe.otel" or name.startswith("stateframe.otel."))
print(json.dumps(loaded))
''', home=tmp_path / "home")
    assert product_import.returncode == 0, product_import.stderr
    assert product_import.stdout.strip() == "[]"

NATIVE_TREE = ("src/stateframe", ":(exclude)src/stateframe/otel")


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True).stdout


def _semver_key(version: str) -> tuple[int, int, int, int, tuple[tuple[int, int | str], ...]] | None:
    match = _SEMVER.fullmatch(version)
    if match is None:
        return None
    prerelease = match.group("prerelease")
    prerelease_key = tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in prerelease.split(".")
    ) if prerelease else ()
    return (
        int(match.group("major")), int(match.group("minor")), int(match.group("patch")),
        0 if prerelease else 1, prerelease_key,
    )


def _is_ancestor(revision: str) -> bool:
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", revision, "HEAD"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    if result.returncode not in (0, 1):
        pytest.fail(
            f"Could not check whether {revision!r} is an ancestor of HEAD: "
            f"git merge-base exited {result.returncode}: {result.stderr.strip()}"
        )
    return result.returncode == 0


def _released_base_commit() -> str:
    """Resolve the newest released baseline without depending on feature history."""
    tried: list[str] = []
    candidates: list[tuple[tuple[int, int, int, int, tuple[tuple[int, int | str], ...]], int, str]] = []

    try:
        tags = _git("tag", "--list").decode("utf-8").splitlines()
    except subprocess.CalledProcessError as exc:
        pytest.fail(f"Could not list release tags while resolving the OFF-parity baseline: {exc}")

    semver_tags = []
    for tag in tags:
        if not tag.startswith("v"):
            continue
        key = _semver_key(tag[1:])
        if key is not None:
            semver_tags.append((key, tag))
    if not semver_tags:
        tried.append("tag lookup: no v<semver> tags found")

    for key, tag in semver_tags:
        if _is_ancestor(tag):
            try:
                commit = _git("rev-parse", "--verify", f"{tag}^{{commit}}").decode("ascii").strip()
            except subprocess.CalledProcessError as exc:
                tried.append(f"{tag}: ancestor, but could not resolve its commit ({exc})")
                continue
            tried.append(f"{tag}: ancestor {commit}")
            candidates.append((key, 0, commit))
        else:
            tried.append(f"{tag}: not an ancestor of HEAD")

    changelog = ROOT / "CHANGELOG.md"
    try:
        changelog_text = changelog.read_text(encoding="utf-8")
    except OSError as exc:
        pytest.fail(f"Could not read CHANGELOG.md while resolving the OFF-parity baseline: {exc}")
    heading = _RELEASE_HEADING.search(changelog_text)
    changelog_key = None
    changelog_commit_found = False
    if heading is None:
        tried.append("CHANGELOG.md: no released heading matching '## X.Y.Z (date)'")
    else:
        version = heading.group("version")
        changelog_key = _semver_key(version)
        subject = f"Release {version}"
        tried.append(f"CHANGELOG.md: top released heading is {version}")
        try:
            history = _git("log", "HEAD", "--format=%H%x09%s").decode("utf-8").splitlines()
        except subprocess.CalledProcessError as exc:
            pytest.fail(f"Could not inspect HEAD history for {subject!r}: {exc}")
        for line in history:
            commit, separator, commit_subject = line.partition("\t")
            if not separator or commit_subject != subject:
                continue
            if _is_ancestor(commit):
                tried.append(f"{subject}: ancestor {commit}")
                candidates.append((changelog_key, 1, commit))
                changelog_commit_found = True
                break
            tried.append(f"{subject}: matching commit {commit} is not an ancestor of HEAD")
        if not changelog_commit_found:
            tried.append(f"{subject}: no matching ancestor commit found")

    latest_ancestor_tag_key = max((key for key, _priority, _commit in candidates if _priority == 0),
                                  default=None)
    if changelog_key is not None and latest_ancestor_tag_key is None and not changelog_commit_found:
        pytest.fail(
            "No released tag ancestor resolved and the top CHANGELOG.md release has no exact "
            "Release commit ancestor. Tried: " + "; ".join(tried)
        )
    if not candidates:
        tried.append("no released ancestor candidate resolved")
        pytest.fail("Could not resolve a released ancestor for the OFF-parity baseline. Tried: " + "; ".join(tried))

    # Tags win ties; an untagged CHANGELOG release wins only when its exact Release commit resolves.
    return max(candidates, key=lambda candidate: (candidate[0], -candidate[1]))[2]


def _mock_release_history(monkeypatch, root, *, tags, tag_commits, history, ancestors, changelog):
    root.mkdir(parents=True, exist_ok=True)
    (root / "CHANGELOG.md").write_text(changelog, encoding="utf-8")

    def fake_git(*args):
        if args == ("tag", "--list"):
            return "\n".join(tags).encode("utf-8")
        if len(args) == 3 and args[:2] == ("rev-parse", "--verify"):
            tag = args[2].removesuffix("^{commit}")
            return tag_commits[tag].encode("ascii")
        if args == ("log", "HEAD", "--format=%H%x09%s"):
            return "\n".join(f"{commit}\t{subject}" for commit, subject in history).encode("utf-8")
        raise AssertionError(f"unexpected git command: {args!r}")

    monkeypatch.setattr(sys.modules[__name__], "ROOT", root)
    monkeypatch.setattr(sys.modules[__name__], "_git", fake_git)
    monkeypatch.setattr(sys.modules[__name__], "_is_ancestor", lambda revision: revision in ancestors)


def test_released_base_prefers_tag_when_changelog_version_ties(monkeypatch, tmp_path):
    tagged_release = "b6888caf4e4a7dd2f5d61328b0cf4d35ac8e05e0"
    changelog_release = "d73527ae3925889630cb5468d8f15feb6502d382"
    _mock_release_history(
        monkeypatch,
        tmp_path,
        tags=["v0.10.7"],
        tag_commits={"v0.10.7": tagged_release},
        history=[(changelog_release, "Release 0.10.7")],
        ancestors={"v0.10.7", tagged_release, changelog_release},
        changelog="# Changelog\n\n## 0.10.7 (2026-11-26)\n",
    )

    assert _released_base_commit() == tagged_release


def test_released_base_uses_tag_when_newer_changelog_release_is_unresolved(monkeypatch, tmp_path):
    tagged_release = "b6888caf4e4a7dd2f5d61328b0cf4d35ac8e05e0"
    _mock_release_history(
        monkeypatch,
        tmp_path,
        tags=["v0.10.7"],
        tag_commits={"v0.10.7": tagged_release},
        history=[(tagged_release, "Release 0.10.7")],
        ancestors={"v0.10.7", tagged_release},
        changelog="# Changelog\n\n## 0.10.8 (2026-11-27)\n",
    )

    assert _released_base_commit() == tagged_release


def isolated_stateframe_home(env: dict[str, str], home: Path) -> dict[str, str]:
    """Give a subprocess private HOME and STATEFRAME_HOME directories."""
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    stateframe_home = home / ".stateframe"
    stateframe_home.mkdir(mode=0o700, exist_ok=True)
    isolated = dict(env)
    isolated["HOME"] = str(home)
    isolated["STATEFRAME_HOME"] = str(stateframe_home)
    return isolated


@pytest.fixture(scope="module")
def feature_parent():
    # Historical source-scope audits only; runtime OFF-byte baselines use the released source below.
    added = _git("log", "-1", "--diff-filter=A", "--format=%H", "--",
                 "src/stateframe/otel/__init__.py").strip().decode("ascii")
    try:
        if added:
            parent = _git("rev-parse", "--verify", f"{added}^{{commit}}^1").strip().decode("ascii")
            _git("cat-file", "-e", f"{parent}^{{tree}}")
            return added, parent
    except subprocess.CalledProcessError:
        if _git("rev-parse", "--is-shallow-repository").strip() != b"true":
            raise
    if _git("rev-parse", "--is-shallow-repository").strip() == b"true":
        pytest.skip("OFF source parity requires the feature-adding commit and its parent. Fetch that history.")
    pytest.fail("Cannot locate the OpenTelemetry feature-adding commit.")


def _assert_native_tree_equal(before, after):
    assert before == after, "native source or file inventory differs"


def test_native_product_tree_matches_feature_parent(feature_parent):
    added, parent = feature_parent
    native_changes = _git("diff", "--name-status", parent, added, "--", *NATIVE_TREE)
    assert not native_changes, native_changes.decode(errors="replace")

    # Later releases can change the native sources. Check worktree independence
    # against that release's own committed product, with the feature parent
    # providing the original before/after comparison above.
    head = _git("ls-tree", "-r", "--name-only", "-z", "HEAD", "--", NATIVE_TREE[0])
    candidate = _git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *NATIVE_TREE)
    expected_paths = {name for name in head.split(b"\0")
                      if name and not name.startswith(b"src/stateframe/otel/")}
    actual_paths = set(candidate.split(b"\0")) - {b""}
    _assert_native_tree_equal(expected_paths, actual_paths)
    assert _git("diff", "--name-status", "HEAD", "--", *NATIVE_TREE) == b""

    planted = b"src/stateframe/new_native_switch.py"
    with pytest.raises(AssertionError, match="file inventory"):
        _assert_native_tree_equal(expected_paths, actual_paths | {planted})


_RECORD_FIXTURE = r'''
import json
from pathlib import Path
import sys
import time
import uuid

from stateframe import _child, cli, profiles
from stateframe.request_records import seal_request_records
import kernel_bounded_http
from kernel_journal_store import seal_measurement_run
from kernel_measurement import AuditJournal

run = Path(sys.argv[1])
run.mkdir()
time.time_ns = lambda: 1_730_000_000_000_000_000
time.monotonic = lambda: 1.0
time.monotonic_ns = lambda: 1_000_000_000
uuid.uuid4 = lambda: uuid.UUID("11111111-1111-4111-8111-111111111111")
journal = AuditJournal(run / "worker", "opaque", {})
kernel_bounded_http.request_bytes = lambda *a, **k: b'{"choices":[{}]}'
_child.emit = lambda *a, **k: None
endpoint = "http://127.0.0.1/chat"
_child.install_wire_recorder(run, endpoint)
body = b'{"model":"fixture","messages":[{"role":"user","content":"opaque"}]}'
kernel_bounded_http.request_bytes(body, endpoint, "")
journal.emit("check_receipt", check_kind="final", status="PASS", execution_id="opaque-check")
seal_measurement_run(journal.path.parent)
(run / "requests").mkdir(exist_ok=True)
(run / "requests/0001.json").write_bytes(body)
seal_request_records(run)
for name in profiles.available():
    (run / f"{name}.profile.json").write_bytes((profiles.HERE / f"{name}.json").read_bytes())
    (run / f"{name}.resolved-profile.json").write_text(
        json.dumps(profiles.load(name), sort_keys=True, separators=(",", ":")), encoding="utf-8")
imports = sorted(name for name in sys.modules if name.startswith(("stateframe", "kernel_")))
print(json.dumps({"imports": imports, "journal_dir": str(journal.path.parent)}))
'''


def _without_process_identity(rows: bytes) -> bytes:
    """Send records without what every process has of its own: its number, its start and the time of the send."""
    kept = []
    for line in rows.splitlines():
        row = json.loads(line)
        process, _, send = row["id"].rpartition(":")
        assert re.fullmatch(r"\d+-\d+", process), row
        row["id"] = f"<process>:{send}"
        if row["event"] == "start":
            assert process.startswith(f"{row['pid']}-") and row["started_unix"] > 0
            row.update(pid="<process>", started_unix="<time>")
        kept.append(json.dumps(row, sort_keys=True))
    return "\n".join(kept).encode()


def _run_record_fixture(source, run, *, ambient):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("OTEL_", "STATEFRAME_", "REACT_", "PYTHON", "KERNEL_", "DS_"))}
    env.update(ambient, PYTHONPATH=os.pathsep.join((str(source), str(source / "stateframe/engine"))))
    env = isolated_stateframe_home(env, run.parent / f"{run.name}-home")
    result = subprocess.run([sys.executable, "-c", _RECORD_FIXTURE, str(run)], cwd=run.parent,
                            env=env, capture_output=True, timeout=30, check=True)
    payload = json.loads(result.stdout)
    records = {}
    for path in run.rglob("*"):
        if path.is_file():
            data = journal_bytes(path) if path.name in {"events.jsonl", "events.jsonl.xz"} else path.read_bytes()
            if path.name == "send-starts.jsonl":
                data = _without_process_identity(data)
            records[path.relative_to(run).as_posix()] = data
    records["raw-journal.jsonl"] = journal_bytes(payload["journal_dir"], decompress=True)
    return payload["imports"], records


def _assert_no_added_native_imports(candidate, baseline):
    assert not set(candidate) - set(baseline)
    # Route discovery is deferred to the settings/route consumers.
    assert set(baseline) - set(candidate) <= {"stateframe.routes"}


@pytest.mark.parametrize("otel_disabled", ["true", "false"])
def test_native_raw_requests_journals_receipts(tmp_path, otel_absent_source, otel_disabled):
    imports, expected = _run_record_fixture(otel_absent_source, tmp_path / "before", ambient={})
    candidate_imports, actual = _run_record_fixture(
        ROOT / "src", tmp_path / "after",
        ambient={"OTEL_EXPORTER_OTLP_HEADERS": "x-canary=synthetic", "OTEL_SDK_DISABLED": otel_disabled,
                 "OTEL_TRACES_EXPORTER": "otlp"},
    )
    _assert_no_added_native_imports(candidate_imports, imports)
    assert not any(name.startswith("stateframe.otel") for name in imports)
    request = "wire/0001.request.json"
    journal = "raw-journal.jsonl"
    assert b'"kind":"check_receipt"' in expected[journal]
    assert request in expected and "sends.jsonl" in expected
    assert actual == expected, "native requests, journals and receipts differ"
    for name in (request, "sends.jsonl", "send-starts.jsonl", journal):
        planted = {**actual, name: actual[name] + b" "}
        with pytest.raises(AssertionError, match="file inventory"):
            _assert_native_tree_equal(expected, planted)


def test_on_uuid_stream_and_checkpoint_fingerprint_unchanged(feature_parent):
    added, parent = feature_parent
    paths = (
        "src/stateframe/_child.py",
        "src/stateframe/runner.py",
        "src/stateframe/engine/kernel_checkpoint.py",
        "src/stateframe/engine/kernel_stateframe_runtime.py",
    )
    # Release-specific file bytes come from Git, never a pinned digest.
    for name in paths:
        original = _git("show", f"{parent}:{name}")
        feature = _git("show", f"{added}:{name}")
        assert hashlib.sha256(feature).digest() == hashlib.sha256(original).digest(), name


@pytest.fixture(scope="module")
def otel_absent_source(tmp_path_factory):
    # Same-tree A/B for native bytes: this tree with the OTEL package removed is the OFF reference. A released
    # tree is not one: it also differs by every unrelated native change since the release (a new import such
    # as stateframe.orphan_reaper, or new journal rows), which turns this OTEL check into stale-pin drift.
    # The OTEL package must stay removable: a native import of it fails the reference run itself.
    root = tmp_path_factory.mktemp("otel-absent") / "src"
    shutil.copytree(ROOT / "src", root, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.rmtree(root / "stateframe/otel")
    return root


@pytest.fixture(scope="module")
def release_base_source(tmp_path_factory):
    # Compare OFF behavior with the newest release ancestor, including changes
    # outside the optional phase module that affect request and status bytes.
    release = _released_base_commit()
    root = tmp_path_factory.mktemp("otel-release-base")
    archive_path = root / "release.tar"
    subprocess.run(["git", "archive", "-o", str(archive_path), release, "src/stateframe"],
                   cwd=ROOT, check=True)
    with tarfile.open(archive_path) as archive:
        archive.extractall(root, filter="data")
    return root / "src"


def test_phases_with_export_disabled_preserve_native_bytes_from_base(tmp_path, otel_absent_source):
    imports, baseline = _run_record_fixture(otel_absent_source, tmp_path / "before", ambient={})
    actual_imports, actual = _run_record_fixture(ROOT / "src", tmp_path / "after", ambient={
        "OTEL_STATEFRAME_PHASE_SPANS": "true",
        "OTEL_SDK_DISABLED": "true",
    })
    _assert_no_added_native_imports(actual_imports, imports)
    assert {"wire/0001.request.json", "wire/0001.response.json", "sends.jsonl", "raw-journal.jsonl",
            "requests.pack.xz", "r2hc3.profile.json", "r2hc3.resolved-profile.json"} <= baseline.keys()
    assert any(name.endswith("/events.jsonl.xz") for name in baseline)
    assert actual == baseline


_EXPORT_FIXTURE = r'''
from pathlib import Path
import sys
from stateframe.otel import companion
from stateframe.otel.cli import main

source, home, operation = sys.argv[1:]
companion.safe_home = lambda: Path(home)
args = [operation, source]
args += ["--trust-source"] if operation == "export" else ["--json"]
raise SystemExit(main(args))
'''


def _export_fixture(source, run, home, endpoint, protocol, *, phase_value=None):
    home.mkdir(mode=0o700, exist_ok=True)
    state = home / ".stateframe-otel"
    state.mkdir(mode=0o700, exist_ok=True)
    key = state / "identity.key"
    if not key.exists():
        key.write_bytes(KEY)
        key.chmod(0o600)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("OTEL_", "STATEFRAME_", "PYTHON"))}
    env.update(PYTHONPATH=str(source), OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=endpoint,
               OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=protocol)
    if phase_value is not None:
        env["OTEL_STATEFRAME_PHASE_SPANS"] = phase_value
    env = isolated_stateframe_home(env, home)
    return tuple(subprocess.run([sys.executable, "-c", _EXPORT_FIXTURE, str(run), str(home), operation],
                                cwd=run.parent, env=env, capture_output=True, timeout=30, check=False)
                 for operation in ("export", "status"))


class _ParityReceiver(OTLPReceiver):
    def _handler(self):
        class Handler(super()._handler()):
            def send_header(self, keyword, value):
                if keyword == "Content-Type" and self.headers.get("Content-Type") == "application/x-protobuf":
                    value = "application/x-protobuf"
                super().send_header(keyword, value)

        return Handler


def _assert_service_version(request, protocol, version):
    if protocol == "http/json":
        version_attrs = [attr["value"]["stringValue"]
                         for resource in request.decoded_json["resourceSpans"]
                         for attr in resource["resource"]["attributes"] if attr["key"] == "service.version"]
        assert version_attrs == [version]
    else:
        from stateframe.otel.codec import _pb_key_value, _proto_fields

        fields_read = [0]
        (resource_spans,) = (value for tag, wire, value in _proto_fields(request.raw_body, fields_read)
                             if tag == 1 and wire == 2)
        (resource,) = (value for tag, wire, value in _proto_fields(resource_spans, fields_read)
                       if tag == 1 and wire == 2)
        attributes = [value for tag, wire, value in _proto_fields(resource, fields_read)
                      if tag == 1 and wire == 2]
        assert attributes.count(_pb_key_value("service.version", version)) == 1


def _with_product_version(source, target, old_version):
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
    metadata = target / "stateframe/__init__.py"
    old = f'__version__ = "{old_version}"'.encode()
    body = metadata.read_bytes()
    assert body.count(old) == 1
    metadata.write_bytes(body.replace(old, f'__version__ = "{__version__}"'.encode(), 1))
    return target


@pytest.fixture
def released_trust_root():
    # The released exporter is the reference here, so its run and homes must live where that exporter trusts the
    # source. Releases before the sticky-TMPDIR trust fix trusted only the literal /tmp or /var/tmp as a sticky
    # shared ancestor and refused any other TMPDIR (such as /fast/tmp) with "source parent permission refused".
    # private_root follows TMPDIR, so it is not usable for the released side.
    shared = Path("/tmp")
    info = shared.stat()
    assert info.st_uid == 0 and info.st_mode & stat.S_ISVTX, "/tmp must be a root-owned sticky directory"
    with TemporaryDirectory(prefix="stateframe-otel-", dir=shared) as directory:
        yield Path(directory)


@pytest.mark.parametrize("protocol", ["http/json", "http/protobuf"])
def test_phases_off_preserve_base_export_and_status_bytes(released_trust_root, release_base_source, phase_journal,
                                                         protocol):
    private_root = released_trust_root
    run = write_phase_run(private_root / "run", phase_journal, archived=True)
    old_version = runpy.run_path(str(release_base_source / "stateframe/__init__.py"))["__version__"]
    with _ParityReceiver(responses=["empty_body"] * 4) as receiver:
        baseline = _export_fixture(release_base_source, run, private_root / "before",
                                   receiver.url, protocol)
        assert [result.returncode for result in baseline] == [0, 0], [result.stderr for result in baseline]
        expected_results = [(result.returncode, result.stdout, result.stderr) for result in baseline]
        assert receiver.requests
        for request in receiver.requests:
            _assert_service_version(request, protocol, old_version)
        expected = tuple((request.headers, request.raw_body) for request in receiver.requests)
        if old_version != __version__:
            # Use the released exporter with only the version metadata changed.
            # Both the command and its subprocesses must see this metadata.
            versioned_source = _with_product_version(release_base_source, private_root / "versioned-source", old_version)
            prior = len(receiver.requests)
            versioned = _export_fixture(versioned_source, run, private_root / "versioned", receiver.url, protocol)
            assert [(result.returncode, result.stdout, result.stderr) for result in versioned] == expected_results
            versioned_requests = receiver.requests[prior:]
            assert versioned_requests
            for request in versioned_requests:
                _assert_service_version(request, protocol, __version__)
            expected = tuple((request.headers, request.raw_body) for request in versioned_requests)
        for name, phase_value in (("default", None), ("explicit", "false")):
            prior = len(receiver.requests)
            actual = _export_fixture(ROOT / "src", run, private_root / name,
                                     receiver.url, protocol, phase_value=phase_value)
            assert [(p.returncode, p.stdout, p.stderr) for p in actual] == expected_results
            assert tuple((request.headers, request.raw_body) for request in receiver.requests[prior:]) == expected


def test_phases_opt_in_delivers_extra_spans_through_exporter(private_root, phase_journal):
    run = write_phase_run(private_root / "run", phase_journal, archived=True)
    with OTLPReceiver() as receiver:
        exported = _export_fixture(ROOT / "src", run, private_root / "home",
                                   receiver.url, "http/json", phase_value="true")
        assert exported[0].returncode == 0, exported[0].stderr
        assert_capture_clean(receiver.requests, ("read-request", "read-effect", "fixture-journal"))
        spans = _captured_spans(receiver.requests)
    by_name = {span["name"]: span for span in spans}
    assert {name for name in by_name if name.startswith("stateframe.phase.")} == {
        "stateframe.phase.frame_build", "stateframe.phase.request_wait",
        "stateframe.phase.tool_execution", "stateframe.phase.review_check",
    }
    assert all(span["parentSpanId"] == by_name["stateframe.attempt.context"]["spanId"]
               for name, span in by_name.items() if name.startswith("stateframe.phase."))


def _captured_spans(requests):
    return [span for request in requests for group in request.decoded_json["resourceSpans"]
            for scope in group["scopeSpans"] for span in scope["spans"]]


def test_phase_opt_out_withholds_queued_phases_until_reenabled(private_root, phase_journal):
    rows = [row for row in phase_journal if row["sequence"] != 120]
    run = write_phase_run(private_root / "run", rows)
    home = private_root / "home"
    with OTLPReceiver(responses=["http_400"]) as receiver:
        first, _ = _export_fixture(ROOT / "src", run, home, receiver.url, "http/json", phase_value="true")
        assert first.returncode == 1, first.stderr
        prior = len(receiver.requests)
        assert prior > 0
        off, _ = _export_fixture(ROOT / "src", run, home, receiver.url, "http/json", phase_value="false")
        assert off.returncode == 0, off.stderr
        ordinary = _captured_spans(receiver.requests[prior:])
        assert ordinary and all(not span["name"].startswith("stateframe.phase.") for span in ordinary)
        prior = len(receiver.requests)
        on, _ = _export_fixture(ROOT / "src", run, home, receiver.url, "http/json", phase_value="true")
        assert on.returncode == 0, on.stderr
        phases = _captured_spans(receiver.requests[prior:])
        assert {span["name"] for span in phases} == {
            "stateframe.phase.request_wait", "stateframe.phase.tool_execution",
            "stateframe.phase.review_check", "stateframe.phase.coverage",
        }
        coverage = next(span for span in phases if span["name"] == "stateframe.phase.coverage")
        assert {"key": "stateframe.phase.missing_count", "value": {"intValue": "1"}} in coverage["attributes"]
