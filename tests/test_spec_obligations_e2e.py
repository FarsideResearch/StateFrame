"""Scripted CLI parity coverage: with no obligation ledger the run matches the public release."""
from __future__ import annotations

import json
import re
import sysconfig
import venv
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import enginecheck as enginecheck_module
import pytest
from enginecheck import Scenario, Trace, isolated_stateframe_home, run

pytestmark = pytest.mark.host_sandbox

SPEC_BASE_RELEASE = "df93d35211487a7591b00b5e10b4fb3f2e204254"  # v0.11.1
SIGNED_RELEASE = "3bdb42fd25c0a87b67d444f9e17f9a3f2ed4469f"  # v0.12.8
PROFILE = Path("src/stateframe/profiles/r2hc3.json")
REGISTRY = Path("src/stateframe/engine/switch-registry.json")


def _validated_clock_profile(tmp_path: Path, historical: Path, signed: Path, current: Path) -> Path:
    profile = json.loads((historical / PROFILE).read_bytes())
    switches = profile["switches"]
    retired = {
        "STATEFRAME_GAPS_FAILURE_CARDS": "on",
        "STATEFRAME_GAPS_GUIDANCE_MODELS": "",
        "STATEFRAME_GAPS_HYPOTHESIS_GUIDANCE": "on",
        "STATEFRAME_GAPS_NAVIGATION": "on",
        "STATEFRAME_GAPS_SURFACE_COVERAGE": "on",
    }
    historical_keys = set(json.loads((historical / REGISTRY).read_bytes())["switches"])
    for tree in (signed, current):
        keys = set(json.loads((tree / REGISTRY).read_bytes())["switches"])
        assert {key: switches[key] for key in switches.keys() & (historical_keys - keys)} == retired
    for key in retired:
        del switches[key]
    shared = tmp_path / "shared-profile.json"
    shared.write_text(json.dumps(profile, sort_keys=True) + "\n", encoding="utf-8")
    return shared


def _clock_saved_result(trace: Trace) -> str:
    summary = json.loads((trace.run_dir / "summary.json").read_bytes())
    assert trace.exit_code == summary["exit_code"] == 0
    assert summary["engine_result"] == "SUBMITTED" and summary["artifact"] == "saved"
    assert summary["provider_sends"] == len(trace.requests) == 2
    assert summary["edits"] == 0 and summary["product_files_changed"] == []
    assert (trace.run_dir / "final.diff").read_bytes() == b""
    assert (trace.repo / "target.py").read_bytes() == b"VALUE = 2\n"
    digest = summary["candidate_artifact_digest"]
    assert re.fullmatch(r"sha256:[a-f0-9]{64}", digest)
    return digest


def _clock_delivery(trace: Trace) -> dict[str, object]:
    from _journal import delivery_events

    digest = _clock_saved_result(trace)
    receipt, = delivery_events(trace.run_dir)
    receipt_id = receipt.pop("receipt_id")
    assert re.fullmatch(r"[a-f0-9]{32}", receipt_id)
    assert receipt["kind"] == "delivery_receipt"
    assert receipt["revision"] == digest
    assert receipt["exit_reason"] == receipt["selection_reason"] == "accepted"
    assert receipt["diff_bytes"] == 0
    return receipt


def _step(tool: str, **arguments: object) -> dict[str, object]:
    return {"tool": tool, "required": True, "arguments": arguments}


def _canonical_off_journal(run_dir: Path) -> bytes:
    """Compare journal payloads while removing per-run IDs, clocks, host state, and build provenance."""
    from _journal import journal_bytes, measurement_blob

    volatile_fields = {
        "after_hash", "config_hash", "now", "now_us", "previous_hash",
        "record_hash", "run_id", "state_hash", "timestamp_ns", "capture_index_root",
        "identity_sha256",
    }
    run_root = str(run_dir.parent.parent)
    identifiers: dict[str, str] = {}
    identifier_pattern = re.compile(
        r"(?<![0-9a-f])[0-9a-f]{32}(?::(?:[A-Za-z0-9_-]+|\d+))?(?![0-9a-f])"
    )

    def normalize(value: object, *, kind: str, field: str = "") -> object:
        if isinstance(value, dict):
            if "$blob" in value:
                blob_hash = value.get("$blob")
                if not isinstance(blob_hash, str):
                    raise AssertionError("journal blob reference has no hash")
                payload = measurement_blob(run_dir, blob_hash)
                decoded = json.loads(payload)
                if kind == "snapshot_committed" and field == "frame" and isinstance(decoded, dict):
                    # Host capacity and observation timestamps vary between these two fresh runs.
                    decoded.pop("environment", None)
                return normalize(decoded, kind=kind, field=field)

            normalized = {}
            for key, item in value.items():
                if kind == "run_started" and key == "manifest":
                    # The source manifest necessarily differs between releases.
                    continue
                if field == "closure_reserve" and key == "provider_slots":
                    # Measured host time divided by the measured provider time, so it changes from run to run.
                    continue
                if (key in volatile_fields or key.endswith(
                        ("_hash", "_digest", "_ns", "_us", "_ms", "_seconds"))
                        or key in {"assembled_at", "created_at", "observed_at", "ts", "updated_at", "valid_until"}
                        or "deadline" in key or "monotonic" in key):
                    continue
                normalized[key] = normalize(item, kind=kind, field=key)
            return normalized

        if isinstance(value, list):
            normalized_items = [normalize(item, kind=kind, field=field) for item in value]
            if field == "seen_action_ids":
                normalized_items.sort()
            return normalized_items

        if isinstance(value, str):
            if "[ENVIRONMENT STATE]" in value:
                return "<environment state>"
            if (field == "key" or field.endswith("_key")) and re.fullmatch(r"[0-9a-f]{64}", value):
                identifiers.setdefault(value, f"<id-{len(identifiers) + 1}>")
                return identifiers[value]
            if (field in {"reference", "references"} or field.endswith(
                    ("_id", "_ids", "_identity", "_key", "_ref", "_refs"))) and re.fullmatch(
                    r"sha256:[0-9a-f]{64}", value):
                identifiers.setdefault(value, f"<id-{len(identifiers) + 1}>")
                return identifiers[value]
            normalized = value.replace(run_root, "<scenario-root>")
            normalized = re.sub(r"http://127\.0\.0\.1:\d+", "http://127.0.0.1:<port>", normalized)
            normalized = re.sub(r"\b1[6-9]\d{8}\.\d+\b", "<epoch-time>", normalized)
            normalized = re.sub(
                r"(?<=continuation-workspaces/)[0-9a-f]{32}", "<workspace>", normalized
            )

            def replace_identifier(match: re.Match[str]) -> str:
                identifier = match.group(0)
                identifiers.setdefault(identifier, f"<id-{len(identifiers) + 1}>")
                return identifiers[identifier]

            return identifier_pattern.sub(replace_identifier, normalized)

        return value

    rows = []
    for line in journal_bytes(run_dir, decompress=True).splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if not isinstance(event, dict):
            raise TypeError("measurement journal row is not an object")
        if event.get("kind") == "host_span_profile":
            # This sampled trace records nondeterministic host scheduling and persistence timings.
            continue
        rows.append(normalize(event, kind=str(event.get("kind", ""))))
    return b"\n".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        for row in rows
    ) + b"\n"


def _contains_spec_ledger_state(value: object) -> bool:
    if isinstance(value, Mapping):
        return any(
            key in {"spec_obligations", "spec_obligation_ledger"}
            or _contains_spec_ledger_state(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_spec_ledger_state(item) for item in value)
    return False


def test_spec_obligations_off_matches_public_release_requests_and_journal(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.adjacent_release import ADJACENT_RELEASE
    from tools.pinned_tree import pinned_tree

    baseline_root = pinned_tree(ADJACENT_RELEASE, tmp_path_factory)
    scenario = Scenario(
        files={"target.py": b"VALUE = 2\n"},
        task="Read target.py and summarize its value.",
        steps=[_step("read", path="target.py"), _step("done", summary="VALUE is two.")],
        switches={"LIVE_GRADER_FEEDBACK": "FINAL_ONLY"},
        max_turns=4,
        cli_args=("--profile", str(baseline_root / "src/stateframe/profiles/r2hc3.json")),
    )
    monkeypatch.setattr(enginecheck_module, "ROOT", baseline_root)
    baseline = run(scenario, tmp_path / "baseline")

    monkeypatch.setattr(enginecheck_module, "ROOT", Path(__file__).resolve().parents[1])
    current = run(scenario, tmp_path / "current")

    assert baseline.exit_code == current.exit_code == 0
    assert current.requests == baseline.requests
    baseline_events = enginecheck_module.measurement_events(baseline.run_dir)
    current_events = enginecheck_module.measurement_events(current.run_dir)
    assert [row.get("kind") for row in current_events] == [row.get("kind") for row in baseline_events]
    assert not any(str(row.get("kind", "")).startswith("spec_obligation") for row in current_events)
    assert not _contains_spec_ledger_state(current_events)
    assert _canonical_off_journal(current.run_dir) == _canonical_off_journal(baseline.run_dir)


def test_switch_off_journal_parity_with_fixed_host_timings(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pin journal clocks from the selected venv so timing counters cannot flake parity."""
    from tools.pinned_tree import pinned_tree

    clock_home = Path(isolated_stateframe_home()) / "fixed-clock"
    shim_source = '''\
"""Freeze only StateFrame measurement module clocks for the switch-off parity case."""
import importlib.abc as _abc
from importlib.machinery import PathFinder as _PathFinder
import time as _time
import sys as _sys
from pathlib import Path as _Path

_MARKER_HOME = _Path(__MARKER_HOME__)

_FIXED_NS = 1_800_000_000_000_000_000

class _MeasurementClock:
    def __getattr__(self, name):
        return getattr(_time, name)

    def monotonic_ns(self):
        return _FIXED_NS

    def perf_counter_ns(self):
        return _FIXED_NS

class _PatchedLoader:
    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        create = getattr(self._loader, "create_module", None)
        return create(spec) if callable(create) else None

    def exec_module(self, module):
        self._loader.exec_module(module)
        module.time = _MeasurementClock()
        with (_MARKER_HOME / "measurement-clock-loaded.log").open("a") as marker_file:
            marker_file.write(module.__name__ + "\\n")

class _MeasurementClockFinder(_abc.MetaPathFinder):
    _TARGETS = {"kernel_measurement", "kernel_test_run_spans"}

    def find_spec(self, fullname, path=None, target=None):
        if fullname.rsplit(".", 1)[-1] not in self._TARGETS:
            return None
        spec = _PathFinder.find_spec(fullname, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = _PatchedLoader(spec.loader)
        return spec

_is_engine_child = (
    _sys.argv[:2] == ["-c", "stateframe._child"]
    or _sys.argv[:1] == ["stateframe._child"]
    or bool(_sys.argv and _Path(_sys.argv[0]).name == "_child.py")
)
if _is_engine_child:
    _sys.meta_path.insert(0, _MeasurementClockFinder())
'''
    shim_source = shim_source.replace("__MARKER_HOME__", repr(str(clock_home)))
    clock_markers: list[Path] = []
    original_environment = enginecheck_module._engine_environment
    clock_venv = tmp_path / "fixed-clock-venv"
    venv.EnvBuilder(with_pip=False).create(clock_venv)
    engine_python = clock_venv / "bin" / "python"
    venv_site = Path(sysconfig.get_path(
        "purelib", scheme="venv",
        vars={"base": str(clock_venv), "platbase": str(clock_venv)},
    ))
    monkeypatch.setattr(enginecheck_module.sys, "executable", str(engine_python))

    def fixed_timing_environment(
        switches: dict[str, str], *, source_root: Path | None = None,
    ) -> dict[str, str]:
        environment = original_environment(switches, source_root=source_root)
        home = clock_home
        home.mkdir(parents=True, exist_ok=True)
        environment["HOME"] = str(home)
        environment["STATEFRAME_HOME"] = environment["HOME"]
        venv_site.mkdir(parents=True, exist_ok=True)
        (venv_site / "stateframe_fixed_clock.py").write_text(shim_source, encoding="utf-8")
        (venv_site / "stateframe_fixed_clock.pth").write_text(
            "import stateframe_fixed_clock\n", encoding="utf-8",
        )
        marker = home / "measurement-clock-loaded.log"
        marker.unlink(missing_ok=True)
        clock_markers.append(marker)
        return environment

    monkeypatch.setattr(enginecheck_module, "_engine_environment", fixed_timing_environment)
    baseline_root = pinned_tree(SPEC_BASE_RELEASE, tmp_path_factory)
    signed_root = pinned_tree(SIGNED_RELEASE, tmp_path_factory)
    current_root = Path(__file__).resolve().parents[1]
    archived_profile = baseline_root / PROFILE
    archived_bytes = archived_profile.read_bytes()
    shared_profile = _validated_clock_profile(tmp_path, baseline_root, signed_root, current_root)
    scenario = Scenario(
        files={"target.py": b"VALUE = 2\n"},
        task="Read target.py and summarize its value.",
        steps=[_step("read", path="target.py"), _step("done", summary="VALUE is two.")],
        switches={"LIVE_GRADER_FEEDBACK": "FINAL_ONLY"},
        max_turns=4,
    )

    def clocked_trace(name: str, source: Path, profile: Path, checks: str | None = None) -> Trace:
        work = tmp_path / name
        args = ("--profile", str(profile))
        if checks is not None:
            work.mkdir()
            config = work / "operator.toml"
            config.write_text(checks, encoding="utf-8")
            args += ("--config", str(config))
        trace = run(replace(scenario, cli_args=args), work, source_root=source)
        marker = clock_markers[-1]
        assert marker.is_file(), f"fixed-clock shim did not patch the {name} engine child"
        assert "kernel_measurement" in marker.read_text().splitlines()
        return trace

    historical = clocked_trace("historical", baseline_root, archived_profile)
    projected = clocked_trace("historical-projected", baseline_root, shared_profile)
    assert archived_profile.read_bytes() == archived_bytes
    assert historical.requests == projected.requests
    assert _clock_saved_result(historical) == _clock_saved_result(projected)

    signed = clocked_trace("signed", signed_root, shared_profile)
    baseline = clocked_trace("baseline", current_root, shared_profile, "[checks]\nspec_obligations = false\n")
    current = clocked_trace("current", current_root, shared_profile, "[checks]\n")

    retired_notice = "stateframe: checks.spec_obligations is retired and ignored"
    assert retired_notice in baseline.output and retired_notice not in current.output
    assert _clock_delivery(signed) == _clock_delivery(current) == _clock_delivery(baseline)
    signed_first, signed_second = signed.requests
    current_first, current_second = current.requests
    signed_notice = b"[contract] ASK_ONE: goal=Read target.py and summarize its value.; done=target exists: target.py;"
    current_notice = b"[contract] ASK_ONE: goal=the task above; done=target exists: target.py;"
    assert signed_first.count(signed_notice) == current_first.count(current_notice) == 1
    assert signed_first.replace(signed_notice, current_notice) == current_first
    assert signed_second == current_second

    signed_events = enginecheck_module.measurement_events(signed.run_dir)
    baseline_events = enginecheck_module.measurement_events(baseline.run_dir)
    current_events = enginecheck_module.measurement_events(current.run_dir)
    signed_kinds = [row["kind"] for row in signed_events]
    current_kinds = [row["kind"] for row in current_events]
    at = signed_kinds.index("done_submit_requested")
    assert signed_kinds[at - 1] == "early_done_gate_skipped"
    assert current_kinds == (signed_kinds[:at] + ["skeptic_fired", "done_open_obligations_skipped"]
                             + signed_kinds[at:])
    skeptic, skipped = current_events[at:at + 2]
    assert skeptic["dispatch"] is False and skeptic["payload"]["breakdown"]["kind"] == "completion"
    assert skipped["dispatch"] is False and skipped["reason"] == "no_open_ids"

    assert current.requests == baseline.requests
    assert [row["kind"] for row in baseline_events] == current_kinds
    for events in (baseline_events, current_events):
        assert not any(str(row["kind"]).startswith("spec_obligation") for row in events)
        assert not _contains_spec_ledger_state(events)
    current_journal = _canonical_off_journal(current.run_dir)
    baseline_journal = _canonical_off_journal(baseline.run_dir)
    if current_journal != baseline_journal:
        current_rows = current_journal.splitlines()
        baseline_rows = baseline_journal.splitlines()
        differing_row = next(
            (index for index, pair in enumerate(zip(current_rows, baseline_rows))
             if pair[0] != pair[1]),
            min(len(current_rows), len(baseline_rows)),
        )
        current_record = (json.loads(current_rows[differing_row])
                          if differing_row < len(current_rows) else None)
        baseline_record = (json.loads(baseline_rows[differing_row])
                           if differing_row < len(baseline_rows) else None)
        differing_fields = {
            key: (current_record.get(key), baseline_record.get(key))
            for key in set(current_record or {}) | set(baseline_record or {})
            if (current_record or {}).get(key) != (baseline_record or {}).get(key)
        }
        current_config = (current_record or {}).get("effective_config")
        baseline_config = (baseline_record or {}).get("effective_config")
        config_differences = {
            key: (current_config.get(key), baseline_config.get(key))
            for key in set(current_config or {}) | set(baseline_config or {})
            if (current_config or {}).get(key) != (baseline_config or {}).get(key)
        }
        assert current_journal == baseline_journal, (
            f"first differing journal row={differing_row}; "
            f"fields={differing_fields.keys()!r}; "
            f"effective_config_differences={config_differences!r}; "
            f"rows={len(current_rows)}/{len(baseline_rows)}"
        )
