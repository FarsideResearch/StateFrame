"""Class killer: every page the model just read is on the next request's final wire bytes.

A page that does not fit whole may be cut only if the request says so, shows the exact start of
the page and gives a cursor that continues right after it. If nothing of the page is shown, the
cursor has to start at its first character. The saved request below is such a cut from this
replay. Its altered copies show that every other loss still fails.

Recorded from a hosted run (provider without /tokenize, 82,026-byte request cap). The model
read a file, and the very next request it was sent no longer carried those bytes. The menus,
system prompt, StateFrame panels and task filled the protected budget, the diet could not
fit, and later fitting compacted the read pages away while the visibility check still passed.
That run dropped 45 of 141 pages it had just shown the model.

The replay drives the real CLI with the recorded model responses and audits the journal's
hash-checked submitted payloads, not any intermediate view. A page read after the last
request is not checked: no wire carried it, so nothing false reached the model.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path

import pytest

from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from engine_run import run_monitored
from fixtures.final_wire_reads import missing_reads
from tests.tape_server import TapeServer

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"),
                                reason="recorded on Linux sandboxing")

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "tests" / "retention_replay" / "hosted-read-squeeze"
# Each recorded turn takes about a minute on a loaded host; leave generous headroom.
SECONDS_PER_TURN = 240


def _run_tape(tmp_path: Path, turns: int, allocator: str, *, historical_source: bool) -> tuple[Path, int]:
    case = json.loads((CASE / "case.json").read_text(encoding="utf-8"))
    with gzip.open(CASE / "script.json.gz", "rt", encoding="utf-8") as source:
        script = json.load(source)
    script["turns"] = script["turns"][:turns]
    repo = tmp_path / "repo"
    with tarfile.open(CASE / "repo.tar.gz") as archive:
        archive.extractall(repo, filter="data")
    run_dir = tmp_path / "run"
    environment = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    environment.update(
        STATEFRAME_HOME=isolated_stateframe_home(),
        PYTHONPATH=os.pathsep.join((str(ROOT / "src"), str(ROOT / "src" / "stateframe" / "engine"))),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="0",
    )
    budget = scaled(SECONDS_PER_TURN * turns)
    if historical_source:
        # The recorded 82,026-byte provider predates mandatory whole-source delivery.
        environment["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
    with TapeServer(script) as endpoint:
        command = [
            sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", case["task"],
            "--profile", "r2hc3", "--endpoint", endpoint.url, "--model", script["model"], "--run-dir", str(run_dir),
            "--test-python", "/usr/bin/python3", "--test-cmd", case["test_cmd"],
            "--runner-kind", "generic", "--protect-tests", "off",
            "--max-turns", str(turns), "--timeout", str(budget), "--quiet",
        ]
        if allocator == "off":
            environment["STATEFRAME_WORKING_SET_ALLOCATOR"] = "off"
        else:
            # The allocator itself must be enabled by the shipped profile.
            assert "STATEFRAME_WORKING_SET_ALLOCATOR" not in environment
            profile = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_text())
            assert profile["switches"]["STATEFRAME_WORKING_SET_ALLOCATOR"] == "on"
        run_monitored(command, expected_seconds=budget + 120, run_dir=run_dir,
                      step="retention replay", env=environment,
                      progress_probe=lambda: endpoint.request_count)
        sent = endpoint.request_count
    spec = json.loads((run_dir / "spec.json").read_text())
    assert spec["environment"]["STATEFRAME_WORKING_SET_ALLOCATOR"] == allocator
    from kernel_read_receipts import hero_source_evidence_enabled
    assert hero_source_evidence_enabled(spec["environment"]) is not historical_source
    return run_dir, sent


def _replay(tmp_path: Path, turns: int, allocator: str = "off") -> Path:
    run_dir, sent = _run_tape(tmp_path, turns, allocator, historical_source=True)
    # An aborted or stalled run would audit only a prefix and could pass vacuously.
    assert sent >= turns, f"replay served {sent} of {turns} recorded turns"
    result = _engine_result(run_dir)
    assert result is not None and not result.startswith("ERR"), (
        f"replay ended with engine result {result!r}, not a completed run")
    if allocator == "on":
        assert result != "BLOCKED", "ordinary read pressure must paginate, never suspend"
    return run_dir


def test_hosted_archive_shipped_source_requires_its_complete_envelope(tmp_path: Path) -> None:
    from _journal import measurement_blob, measurement_events
    from kernel_working_set_stop import Suspension

    run, sent = _run_tape(tmp_path, 1, "on", historical_source=False)
    assert sent == 0
    assert _engine_result(run) == "BLOCKED"
    event, = (row for row in measurement_events(run) if row["kind"] == "working_set_blocked")
    stop = Suspension.from_document(event["suspension"])
    assert stop.reason_code.value == "HERO_REQUIRED_SOURCE_OVER_CAP" and stop.proof is not None
    stop.proof.validate()
    wire = json.loads(measurement_blob(run, event["mandatory_envelope_blob_ref"])).encode()
    assert hashlib.sha256(wire).hexdigest() == stop.proof.body_sha256
    assert len(wire) == stop.proof.mandatory_bytes > stop.proof.byte_cap


def _engine_result(run_dir: Path) -> str | None:
    """The engine_end result the CLI logged for this run."""
    log = run_dir / "engine.log"
    if not log.is_file():
        return None
    result = None
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("[sf] ") and '"kind":"engine_end"' in line:
            try:
                result = json.loads(line[len("[sf] "):]).get("result")
            except ValueError:
                continue
    return result if isinstance(result, str) else None


# The legacy allocator-OFF path drops just-read pages once protected reads exceed
# the cap; the working-set allocator (default ON) is the fix. The OFF case stays as a
# strict xfail so the known gap is visible and an unexpected pass fails loudly (approved).
_LEGACY_OFF_GAP = pytest.mark.xfail(
    strict=True, reason="legacy allocator-OFF path drops just-read pages over the protected cap")


@pytest.mark.parametrize("turns,allocator", [
    pytest.param(8, "off", id="first-reads-off"),
    pytest.param(38, "off", id="protected-over-cap-off", marks=_LEGACY_OFF_GAP),
    pytest.param(8, "on", id="first-reads-on"),
    pytest.param(38, "on", id="protected-over-cap-on"),
])
def test_just_read_pages_reach_the_next_final_wire(tmp_path: Path, turns: int, allocator: str) -> None:
    run_dir = _replay(tmp_path, turns, allocator)
    violations, checked = missing_reads(run_dir)
    assert checked, "the replay committed no read pages to check"
    assert not violations, (
        f"{len(violations)} of {checked} just-read pages were absent from the next request's "
        "final wire bytes:\n"
        + "\n".join(v.describe() for v in violations[:10]))


def _saved_cut() -> tuple[str, dict]:
    """The read page and the next request, as recorded at request 36 of the replay above."""
    with gzip.open(CASE / "cut-page-request.json.gz", "rt", encoding="utf-8") as source:
        saved = json.load(source)
    return saved["observation"], saved["request"]


def _audit(tmp_path: Path, observation: str, request: dict) -> tuple[list, int]:
    """Run the replay's own audit on a journal with one read and the request after it."""
    journal = tmp_path / "run" / "worker" / "measurement-runs" / "saved" / "events.jsonl"
    journal.parent.mkdir(parents=True)
    payload = json.dumps(request)
    events = [
        {"kind": "observation_committed", "sequence": 1, "observation": {"observation": observation}},
        {"kind": "request_submitted", "sequence": 2, "request_id": "next", "payload_utf8": payload,
         "payload_hash": "sha256:" + hashlib.sha256(payload.encode()).hexdigest()},
    ]
    journal.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    return missing_reads(tmp_path / "run")


def test_a_cut_page_with_its_notice_and_cursor_is_not_lost(tmp_path: Path) -> None:
    observation, request = _saved_cut()
    assert _audit(tmp_path, observation, request) == ([], 1)


_REVISION = "3468c69695a6fe20b74297dbf160dc98052d35597fd44e6c13153b6552ae6258"
_NOTICE_LINE = "[Source read degraded for request size]\n"
_PREFIX_LINE = "Captured source prefix:\n"


@pytest.mark.parametrize("change", [
    pytest.param(lambda reply: "", id="page-gone"),
    pytest.param(lambda reply: reply[:reply.index(_PREFIX_LINE)], id="notice-without-text"),
    pytest.param(lambda reply: reply.removeprefix(_NOTICE_LINE), id="notice-removed"),
    pytest.param(lambda reply: reply[reply.index(_PREFIX_LINE) + len(_PREFIX_LINE):], id="only-the-text"),
    pytest.param(lambda reply: reply.replace("import zlib\n", ""), id="line-missing-in-the-middle"),
    pytest.param(lambda reply: reply.replace("import zlib\n", "import bz2\n"), id="line-changed"),
    pytest.param(lambda reply: reply.replace("import json\nimport zlib\n", "import zlib\nimport json\n"),
                 id="lines-swapped"),
    pytest.param(lambda reply: reply.replace(_PREFIX_LINE + '"""', _PREFIX_LINE), id="start-missing"),
    pytest.param(lambda reply: reply[:-1], id="character-lost-before-the-cursor"),
    pytest.param(lambda reply: reply.replace(":23:12", ":24:0"), id="cursor-skips-a-line-end"),
    pytest.param(lambda reply: reply.replace(":23:12", ":23:13"), id="cursor-skips-a-character"),
    pytest.param(lambda reply: reply.replace(":23:12", ":22:12"), id="cursor-goes-back"),
    pytest.param(lambda reply: reply.replace(":23:12", ":23:12:119"), id="cursor-ends-before-the-page"),
    pytest.param(lambda reply: reply.replace(_REVISION, "0" * 64), id="cursor-of-another-revision"),
    pytest.param(lambda reply: reply.replace('path="src/savedlab/journal.py"', 'path="src/savedlab/cli.py"'),
                 id="cursor-of-another-file"),
    pytest.param(lambda reply: reply.replace(f'cursor="read1:{_REVISION}:23:12", ', ""), id="no-cursor"),
])
def test_any_other_loss_of_a_page_still_fails(tmp_path: Path, change) -> None:
    observation, request = _saved_cut()
    reply = request["messages"][-2]
    changed = change(reply["content"])
    assert changed != reply["content"], "the change did not apply"
    reply["content"] = changed
    violations, checked = _audit(tmp_path, observation, request)
    assert checked == 1
    assert [(lost.path, lost.lines) for lost in violations] == [("src/savedlab/journal.py", (1, 120))]


# The tool reply at request 36 of the same replay since 0.12.67: no room for any of the page.
_LEFT_OUT = (f'{_NOTICE_LINE}Continue with: read(cursor="read1:{_REVISION}:1:0", '
             'max_chars=2560, max_lines=120, path="src/savedlab/journal.py").')


def test_a_page_left_out_with_its_notice_and_first_character_is_not_lost(tmp_path: Path) -> None:
    observation, request = _saved_cut()
    request["messages"][-2]["content"] = _LEFT_OUT
    assert _audit(tmp_path, observation, request) == ([], 1)


@pytest.mark.parametrize(("old", "new"), [
    pytest.param(_NOTICE_LINE, "", id="notice-missing"),
    pytest.param("src/savedlab/journal.py", "src/savedlab/cli.py", id="another-file"),
    pytest.param(_REVISION, "0" * 64, id="another-revision"),
    pytest.param(":1:0", ":1:1", id="another-start"),
])
def test_a_page_left_out_without_the_right_notice_still_fails(tmp_path: Path, old: str, new: str) -> None:
    observation, request = _saved_cut()
    assert _LEFT_OUT.count(old) == 1
    request["messages"][-2]["content"] = _LEFT_OUT.replace(old, new)
    violations, checked = _audit(tmp_path, observation, request)
    assert checked == 1
    assert [(lost.path, lost.lines) for lost in violations] == [("src/savedlab/journal.py", (1, 120))]


def test_a_cut_notice_the_model_wrote_itself_does_not_count(tmp_path: Path) -> None:
    observation, request = _saved_cut()
    request["messages"][-2]["role"] = "assistant"
    assert len(_audit(tmp_path, observation, request)[0]) == 1


def test_auditor_counts_source_lines_and_ignores_read_notices() -> None:
    from fixtures import final_wire_reads as audit
    page = "def load(path):\n    return open(path).read()\n"
    assert audit._missing_chars(page, "x\n" + page) == 0
    assert audit._missing_chars(page, "def load(path):\n") == len("    return open(path).read()")
    assert audit._NOTICE.match("136 more lines; page with cursor=read1:abc:121:0")
    assert audit._NOTICE.match("[read] requested bytes are unchanged since request 1")
    assert audit._NOTICE.match("0 more; complete=true")
    assert not audit._NOTICE.match("    return open(path).read()")
    assert not audit._NOTICE.match("more = 3; complete = True")
