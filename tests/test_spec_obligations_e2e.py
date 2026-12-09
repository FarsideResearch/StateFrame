"""Scripted CLI parity coverage: with no obligation ledger the run matches the public release."""
from __future__ import annotations

import json
import re
import sysconfig
import venv
from collections.abc import Mapping
from pathlib import Path

import enginecheck as enginecheck_module
import pytest
from enginecheck import Scenario, isolated_stateframe_home, run

pytestmark = pytest.mark.host_sandbox

SPEC_BASE_RELEASE = "df93d35211487a7591b00b5e10b4fb3f2e204254"  # v0.11.1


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
    from tools.pinned_tree import pinned_tree

    baseline_root = pinned_tree(SPEC_BASE_RELEASE, tmp_path_factory)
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

    def fixed_timing_environment(switches: dict[str, str]) -> dict[str, str]:
        environment = original_environment(switches)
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
    marker = clock_markers[-1]
    assert marker.is_file(), "fixed-clock shim did not patch the baseline engine child"
    assert "kernel_measurement" in marker.read_text().splitlines()

    monkeypatch.setattr(enginecheck_module, "ROOT", Path(__file__).resolve().parents[1])
    current = run(scenario, tmp_path / "current")
    marker = clock_markers[-1]
    assert marker.is_file(), "fixed-clock shim did not patch the current engine child"
    assert "kernel_measurement" in marker.read_text().splitlines()

    assert baseline.exit_code == current.exit_code == 0
    assert current.requests == baseline.requests
    baseline_events = enginecheck_module.measurement_events(baseline.run_dir)
    current_events = enginecheck_module.measurement_events(current.run_dir)
    assert [row.get("kind") for row in current_events] == [row.get("kind") for row in baseline_events]
    assert not any(str(row.get("kind", "")).startswith("spec_obligation") for row in current_events)
    assert not _contains_spec_ledger_state(current_events)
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
