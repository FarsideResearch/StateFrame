"""Micrograph edges settle against the bytes received by the scripted provider."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from engine_run import run_monitored
from probes import react_repair
from stateframe.scripted_endpoint import Script, make_handler
from test_jit_wire_delivery_e2e import _scripted_design, scripted_http_server
from tools.compare_no_mcp_requests import write_launcher
from tools.greenfact_reference import rewrite_reference_wires
from tools.pinned_tree import pinned_tree

ROOT = Path(__file__).resolve().parents[1]
PRE_STITCH = "734575810153b6a8f307b0e41ad7ed6d2aadea9c"
TASK = """Fix pkg/store.py so that committing a batch records and returns 1.
1. The entries mapping must always retain the saved value.
2. On restart, commit batch must resume at the same checkpoint.
"""
STORE = """\
class Store:
    def __init__(self):
        self.entries = {}

    def __repr__(self):
        return "Store()"

    def commit_batch(self, key):
        self.entries[key] = 0
        raise ValueError("batch interrupted")
"""
SERVICE = """\
from .store import Store


class Service:
    def __init__(self, store: Store):
        self.store = store

    def __repr__(self):
        return "Service()"

    def commit_batch(self, key):
        return self.store.commit_batch(key)
"""
FAILURE = 'raise ValueError("batch interrupted")'
VOLATILE_FAILURE = 'raise ValueError(f"batch interrupted, handle={id(object()):#x}")'
CHECK = """\
from pkg.service import Service
from pkg.store import Store


def test_commit():
    assert Service(Store()).commit_batch("key") == 1
"""
EDGES = {
    "STATEFRAME_MG_INVARIANT": (b"[INVARIANT FOR pkg/store.py]", b"Store.commit_batch: self.entries"),
    "STATEFRAME_MG_CALLER": (b"[CALLER FOR pkg/store.py]", b"pkg/service.py::Service.commit_batch"),
    "STATEFRAME_MG_RED_OWNER": (b"[RED OWNERS ", b"Owner: pkg/store.py::Store.commit_batch"),
    "STATEFRAME_MG_RUNNABLE_PROBE": (b"[RUNNABLE pkg/store.py]", b"write a small test that interrupts"),
}

pytestmark = pytest.mark.host_sandbox


def _step(tool: str, **arguments: object) -> dict:
    return {"tool": tool, "required": True, "arguments": arguments}


def _project(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg/__init__.py").write_text("")
    (repo / "pkg/store.py").write_text(STORE)
    (repo / "pkg/service.py").write_text(SERVICE)
    (repo / "tests/test_store.py").write_text(CHECK)
    return repo


def _drive(tmp_path: Path, repo: Path, switches: dict[str, str], monkeypatch: pytest.MonkeyPatch,
           *, package_root: Path = ROOT / "src", replay: bool = False, design_note: str = "",
           prompt_budget: int | None = None, task: str = TASK, actions: list[dict] | None = None,
           cli_scope: tuple[str, ...] = ()):
    document = json.loads((package_root / "stateframe/profiles/r2hc3.json").read_text())
    document["switches"].update({
        "STATEFRAME_AUTO_VERIFY": "on",
        "STATEFRAME_DESIGN_CALL": "off",
        "STATEFRAME_SPEC_OBLIGATIONS": "off",
        "STATEFRAME_SPEC_WITNESSES": "off",
        "STATEFRAME_AUTHORED_WITNESS": "off",
        "STATEFRAME_BEHAVIOR_WITNESS": "off",
        "STATEFRAME_GAPS_WITNESSES": "off",
        "STATEFRAME_WITNESS_GATE_ALL_DONE": "off",
        "STATEFRAME_REQUIREMENT_RECHECK": "off",
        **switches,
    })
    if replay:
        # Isolate the native receipt and red-owner block. The full-output
        # panel projects its own traceback.
        document["switches"]["STATEFRAME_HERO_SOURCE_EVIDENCE"] = "off"
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(document))
    launcher = tmp_path / "fixed-seed-run.py"
    write_launcher(launcher)

    steps = actions if actions is not None else [
        _step("str_replace", path="pkg/store.py", old_str="self.entries[key] = 0",
              new_str="self.entries[key] = 1"),
        _step("str_replace", path="pkg/store.py", old_str=VOLATILE_FAILURE if replay else FAILURE,
              new_str="return self.entries[key]"),
        _step("done", summary="Fixed the batch result."),
    ]
    if design_note:
        script, handler, _ = _scripted_design(design_note, steps=steps)
    else:
        script = Script({"model": "scripted", "tokenize": {"mode": "ok"}, "steps": steps})
        handler = make_handler(script)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("STATEFRAME_HOME", str(home / ".stateframe"))
    environment = {name: value for name, value in os.environ.items()
                   if not name.startswith(("STATEFRAME_", "REACT_"))}
    environment.update(HOME=str(home), STATEFRAME_HOME=isolated_stateframe_home(),
                       PYTHONPATH=str(package_root), PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
    if prompt_budget is not None:
        environment["STATEFRAME_PROMPT_BUDGET"] = str(prompt_budget)
    if replay:
        environment["STATEFRAME_CHECKPOINT"] = "off"
    run = tmp_path / "run"
    with scripted_http_server(handler) as server:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1"
        result = run_monitored(
            [sys.executable, str(launcher), "run", "--repo", str(repo), "--task", task,
             "--endpoint", endpoint, "--model", "scripted",
             "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", "1" if replay else "10",
             "--profile", str(profile), "--quiet", *cli_scope],
            env=environment, expected_seconds=60, run_dir=run, step="micrograph final-wire run",
        )
        if replay:
            assert result.returncode == 1, result.stdout + result.stderr
            wire = run / "wire" / "0001.request.json"
            recorded = wire.read_bytes()
            assert script.request_bytes == [recorded]
            assert b"CHECK_FAILURE_SUMMARY" in recorded
            assert EDGES["STATEFRAME_MG_RED_OWNER"][0] in recorded
            # Resume the budget-limited attempt from its recorded exchanges.
            result_path = run / "engine-result.json"
            outcome = json.loads(result_path.read_text())
            outcome["result"] = {"result": "CANCELLED"}
            result_path.write_text(json.dumps(outcome))
            resumed = run_monitored(
                [sys.executable, str(launcher), "resume", str(run), "--quiet"],
                env=environment, expected_seconds=60, run_dir=run, step="micrograph full replay",
            )
            assert not (run / "resume-divergence.json").exists(), resumed.stdout + resumed.stderr
            assert resumed.returncode == 1, resumed.stdout + resumed.stderr
            assert wire.read_bytes() == recorded
            resume = json.loads((run / "summary.json").read_text())["resume"]
            assert resume["faithful"] is True
            assert resume["replayed"] == resume["recorded_exchanges"] == 1
            return script.request_bytes, measurement_events(run)
    assert result.returncode == 0, result.stdout + result.stderr
    script.assert_consumed()
    return script.request_bytes, measurement_events(run)


@pytest.mark.parametrize("switch", EDGES)
def test_micrograph_edge_reaches_provider(tmp_path, monkeypatch, switch):
    marker, evidence = EDGES[switch]
    bodies, events = _drive(tmp_path, _project(tmp_path), {switch: "on"}, monkeypatch)
    matching = [raw for raw in bodies if marker in raw]
    assert len(matching) == 1, f"expected one provider request with {marker!r}"
    body = json.loads(matching[0])
    assert body["tools"], "micrograph block went to a side request"
    carrier, = [message for message in body["messages"] if marker.decode() in (message.get("content") or "")]
    assert carrier["role"] == "user"
    block, = [part for part in carrier["content"].split("\n\n") if part.startswith(marker.decode())]
    assert evidence.decode() in block
    assert {candidate for candidate, _ in EDGES.values() if candidate in matching[0]} == {marker}

    fitted, = [event for event in events if event.get("kind") == "mg_slot_fitted"]
    delivered, = [event for event in events if event.get("kind") == "mg_slot_delivered"]
    assert delivered["request_id"] == fitted["request_id"]
    assert delivered["content_bytes"] == fitted["block_bytes"] == len(block.encode())


def test_red_owner_with_process_local_handle_replays_byte_for_byte(tmp_path, monkeypatch):
    repo = _project(tmp_path)
    (repo / "pkg/store.py").write_text(STORE.replace(FAILURE, VOLATILE_FAILURE))
    _drive(tmp_path, repo, {"STATEFRAME_MG_RED_OWNER": "on"}, monkeypatch, replay=True)


def test_long_pytest_reply_leaves_room_for_micrograph_invariant(tmp_path, monkeypatch):
    repo = _project(tmp_path)
    (repo / "tests/conftest.py").write_text("""\
def pytest_runtest_logreport(report):
    if report.failed:
        report.longrepr = f"{report.longrepr}\\n" + "pytest failure detail " * 2000
""")
    marker, evidence = EDGES["STATEFRAME_MG_INVARIANT"]
    bodies, events = _drive(tmp_path, repo, {
        "STATEFRAME_MG_INVARIANT": "on",
        "STATEFRAME_HERO_SOURCE_EVIDENCE": "off",
    }, monkeypatch, prompt_budget=12_000)

    sent = bodies[1]  # The request immediately after the first edit and its failing check.
    (submitted,) = [row for row in events if row.get("kind") == "request_submitted" and row["step"] == 1]
    (rebudgeted,) = [row for row in events if row.get("kind") == "final_wire_rebudgeted"
                     and row["request_id"] == submitted["request_id"]]
    (offered,) = [row for row in events if row.get("kind") == "mg_invariant_offered"]
    assert rebudgeted["after"] < rebudgeted["before"]
    assert rebudgeted["before"] + offered["block_bytes"] > 29_520
    assert len(sent) <= 29_520
    assert b"pytest exit 1" in sent
    assert marker in sent and evidence in sent, "the compacted pytest request lost the invariant"


def test_micrograph_and_jit_survive_guaranteed_floor_recovery(tmp_path, monkeypatch):
    package_root = tmp_path / "patched-src"
    shutil.copytree(ROOT / "src/stateframe", package_root / "stateframe",
                    ignore=shutil.ignore_patterns("__pycache__"))
    target = package_root / "stateframe/engine/kernel_working_set_live.py"
    # Inject one failure after both blocks have entered the candidate. The real
    # floor allocator and provider then handle the second pass.
    with target.open("a") as stream:
        stream.write("""

_original_prepare_live = _prepare_live
def _prepare_live(capture, runtime, body, **kwargs):
    from kernel_guaranteed_floor import FloorRequired
    carried = next((row["content"] for row in body["messages"]
                    if "[INVARIANT FOR pkg/store.py]" in str(row.get("content"))), "")
    if carried and not kwargs.get("_context_fit_passes"):
        capture.journal.emit("test_carried_pass", request_id=capture.request_id,
                             carried=carried, recovery=kwargs.get("recovery"),
                             attached=len(runtime._mg_slot_state.attached), dispatch=False)
    if carried and "[CLAUSES FOR pkg/store.py]" in carried and kwargs.get("recovery") == "normal":
        raise FloorRequired("test recovery after carrying host content")
    return _original_prepare_live(capture, runtime, body, **kwargs)
""")
    bodies, events = _drive(tmp_path, _project(tmp_path), {
        "STATEFRAME_MG_INVARIANT": "on",
        "STATEFRAME_DESIGN_CALL": "on",
        "STATEFRAME_JIT_CLAUSES": "on",
        "STATEFRAME_JIT_CLAUSES_TIMING": "after",
    }, monkeypatch, package_root=package_root,
        design_note="Clause 1: `pkg/store.py` must preserve the entries mapping on commit.")

    assert not any("SOURCE_SNAPSHOT_UNSTABLE" in json.dumps(event) for event in events)
    recovery, = [row for row in events if row.get("kind") == "guaranteed_floor_recovery"
                 and row.get("cause") == "FloorRequired"]
    request_id = recovery["request_id"]
    first, second = [row for row in events if row.get("kind") == "test_carried_pass"
                     and row["request_id"] == request_id]
    assert (first["recovery"], second["recovery"]) == ("normal", "floor")
    assert first["carried"] == second["carried"]
    assert first["attached"] == second["attached"] == 0
    sent, = [raw for raw in bodies if b"[INVARIANT FOR pkg/store.py]" in raw]
    assert b"[CLAUSES FOR pkg/store.py]" in sent
    submitted, = [row for row in events if row.get("kind") == "request_submitted"
                  and row["request_id"] == request_id]
    for name in ("mg_slot", "jit_clauses"):
        delivered, = [row for row in events if row.get("kind") == f"{name}_delivered"
                      and row["request_id"] == request_id]
        assert events.index(delivered) > events.index(recovery)
        if name == "mg_slot":
            assert events.index(delivered) > events.index(submitted)


@pytest.fixture(scope="module")
def pre_stitch_source(tmp_path_factory):
    with pytest.MonkeyPatch.context() as env:
        env.setenv("PINNED_TREE_REQUIRED", "1")
        return pinned_tree(PRE_STITCH, tmp_path_factory) / "src"


def _archive_capture(tmp_path, label):
    # Keep run, profile and home paths identical across all three executions.
    for name in ("run", "home", "profile.json"):
        (tmp_path / name).rename(tmp_path / f"{label}-{name}")


def _assert_same_wire(reference, candidate, reference_label, candidate_label):
    assert len(reference) == len(candidate) >= 3, (
        f"{reference_label} sent {len(reference)} requests, {candidate_label} sent {len(candidate)}")
    for send, (left, right) in enumerate(zip(reference, candidate, strict=True), 1):
        if left != right:
            offset = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))
            nearby = slice(max(0, offset - 65), offset + 65)
            pytest.fail(f"{candidate_label} differs from {reference_label} on request {send} at byte {offset}: "
                        f"{reference_label} {left[nearby]!r}, {candidate_label} {right[nearby]!r}")


def _assert_micrograph_off_parity(tmp_path, monkeypatch, pre_stitch_source, package_root):
    repo = _project(tmp_path)
    defaults, default_events = _drive(tmp_path, repo, {}, monkeypatch, package_root=package_root)
    _archive_capture(tmp_path, "defaults")
    explicit_off, off_events = _drive(tmp_path, repo, dict.fromkeys(EDGES, "off"), monkeypatch,
                                     package_root=package_root)
    _assert_same_wire(defaults, explicit_off, "current defaults", "current explicit off")
    assert all(marker not in raw for marker, _ in EDGES.values() for raw in defaults)
    assert not any(str(event.get("kind")).startswith("mg_") for event in default_events + off_events)

    _archive_capture(tmp_path, "explicit-off")
    # Compare with the historical prose, menu and audit settings (c10dfb44).
    common = {
        "STATEFRAME_MENU_AVAILABILITY_TAIL": "off",
        "STATEFRAME_OBLIGATIONS_GUIDANCE_GATE": "off",
        "STATEFRAME_REFUSAL_COMPACT": "off",
        "STATEFRAME_DETREASON_FRONT_DOOR": "off",
        "STATEFRAME_DETREASON_SUFFICIENCY": "off",
        "STATEFRAME_DETREASON_PREMORTEM": "off",
        "STATEFRAME_DETREASON_WORLD_MODEL": "off",
        "STATEFRAME_TRUTHFUL_READ_PANELS": "off",
        "STATEFRAME_IMPACTED_SUITE": "off",
        "STATEFRAME_CONTEXT_SCOPE_ISOLATION": "0",
    }
    candidate, _ = _drive(tmp_path, repo, common, monkeypatch, package_root=package_root)
    _archive_capture(tmp_path, "historical-switches")
    baseline, _ = _drive(tmp_path, repo, {
        name: value for name, value in common.items()
        if name not in {"STATEFRAME_MENU_AVAILABILITY_TAIL", "STATEFRAME_OBLIGATIONS_GUIDANCE_GATE"}
    }, monkeypatch, package_root=pre_stitch_source)
    # The pre-stitch tree predates the truthful green-candidate wording: only that sentence may differ.
    try:
        baseline = rewrite_reference_wires(baseline, candidate)
    except AssertionError:
        # A difference beyond the claim sentence (an injected wire regression): leave the reference
        # raw so the parity assertion below reports the first differing byte.
        pass
    _assert_same_wire(baseline, candidate, f"pre-stitch {PRE_STITCH[:8]}", "current with historical switches")


def test_micrograph_off_is_byte_identical_to_defaults(tmp_path, monkeypatch, pre_stitch_source):
    _assert_micrograph_off_parity(tmp_path, monkeypatch, pre_stitch_source, ROOT / "src")


def test_micrograph_off_parity_detects_a_shared_wire_regression(tmp_path, monkeypatch, pre_stitch_source):
    package_root = tmp_path / "planted-src"
    shutil.copytree(ROOT / "src/stateframe", package_root / "stateframe",
                    ignore=shutil.ignore_patterns("__pycache__"))
    probe = package_root / "stateframe/engine/probes/react_repair.py"
    original = probe.read_text()
    line = "_system = pad_system_prompt(_base_system, _preamble_requested)"
    assert original.count(line) == 1
    probe.write_text(original.replace(line, '_base_system += "\\nPlanted wire regression."\n        ' + line))

    with pytest.raises(pytest.fail.Exception, match=r"pre-stitch.*byte.*Planted wire regression") as regression:
        _assert_micrograph_off_parity(tmp_path, monkeypatch, pre_stitch_source, package_root)
    assert "Planted wire regression." in str(regression.value)


@pytest.mark.parametrize("tool", ["edit", "file_create"])
def test_applied_write_hooks_receive_full_source_and_fail_independently(tmp_path, monkeypatch, tool):
    import kernel_mg_caller
    import kernel_mg_invariant
    import kernel_mg_runnable_probe

    source = tmp_path / "store.py"
    source.write_text(STORE)
    measurement, task = object(), {"msg": TASK}
    invariant = Mock(side_effect=RuntimeError("advisory failure"))
    caller = Mock()
    runnable = Mock()
    monkeypatch.setattr(kernel_mg_invariant, "hook_invariant", invariant)
    monkeypatch.setattr(kernel_mg_caller, "hook_caller", caller)
    monkeypatch.setattr(kernel_mg_runnable_probe, "hook_runnable", runnable)
    write_switches = EDGES.keys() - {"STATEFRAME_MG_RED_OWNER"}
    for switch in write_switches:
        monkeypatch.setenv(switch, "off")
    react_repair._offer_micrograph_after_write(measurement, task, "", tmp_path, tool, source)
    invariant.assert_not_called()
    caller.assert_not_called()
    runnable.assert_not_called()

    for switch in write_switches:
        monkeypatch.setenv(switch, "on")
    react_repair._offer_micrograph_after_write(measurement, task, "", tmp_path, tool, source)
    invariant.assert_called_once_with(measurement, task, "", tmp_path, tool, str(source), STORE)
    caller.assert_called_once_with(measurement, task, "", tmp_path, tool, str(source), STORE)
    runnable.assert_called_once_with(measurement, task, "", tmp_path, str(source))


@pytest.mark.parametrize("check", ["load", "smoke"])
def test_executed_check_rides_the_first_post_green_request_once(tmp_path, monkeypatch, check):
    repo = _project(tmp_path)
    path = "pkg/optional.py"
    visible = "tests/test_store.py"
    (repo / "pkg/sibling.py").write_text("PRESENT = 1\n")
    if check == "load":
        original = "from .sibling import PRESENT"
        broken = "from .sibling import MISSING"
        (repo / path).write_text(f"# optional product entry\n{original}\n")
        (repo / visible).write_text("def test_public():\n    assert 1 + 1 == 2\n")
        observed = "cannot import name 'MISSING'"
    else:
        original = 'return self.store["present"]'
        broken = 'return self.store.missing_entry()'
        (repo / path).write_text(
            f"class Service:\n    def __init__(self, store):\n        self.store = store\n\n"
            f"    def optional(self):\n        {original}\n")
        (repo / visible).write_text(
            "import pytest\nfrom pkg.optional import Service\n\n"
            "@pytest.fixture\ndef service():\n    return Service({'present': 1})\n\n"
            "def test_public(service):\n    assert service.store['present'] == 1\n")
        observed = "Service.optional()"
    witness = repo / "tests/_witness"
    witness.mkdir()
    (witness / "test_private.py").write_text("raise RuntimeError('private witness was collected')\n")

    def edit(old: str, new: str) -> dict:
        return _step("str_replace", path=path, old_str=old, new_str=new)

    green = _step("run_tests", target=visible)
    actions = [edit(original, broken), green, edit(broken, original + "  # verified"),
               _step("done", summary="Verified the optional product entry.")]
    options = {
        "actions": actions, "task": f"Verify the optional product entry in {path}.",
        "cli_scope": ("--edit", path, "--check", visible),
    }
    marker = f"[EXECUTED RED {check} {path}:"
    switches = {f"STATEFRAME_XC_{check.upper()}": "on"}
    bodies, events = _drive(tmp_path, repo, switches, monkeypatch, **options)
    sent, = [raw for raw in bodies if marker.encode() in raw]
    body = json.loads(sent)
    carrier, = [message for message in body["messages"] if marker in (message.get("content") or "")]
    assert carrier["role"] == "user"
    assert observed in carrier["content"]
    assert sent == bodies[1], "XC must reach the first solver request after automatic green"
    assert len(bodies) == len(actions)
    runs = [event for event in events if event.get("kind") == "xc_check_ran"]
    assert runs[0]["trigger"] == "first_green"
    assert runs[0]["check"] == check and runs[0]["failures"] == 1 and runs[0]["seconds"] >= 0
    delivery, = [event for event in events if event.get("kind") == "mg_slot_delivered"]
    fitted, = [event for event in events if event.get("kind") == "mg_slot_fitted"]
    assert delivery["request_id"] == fitted["request_id"]
    assert fitted["name"] == f"xc_{check}"
    submitted = [event for event in events if event.get("kind") == "request_submitted"]
    assert delivery["request_id"] == submitted[1]["request_id"]
    for index in (0, 1):
        request_id = submitted[index]["request_id"]
        assert any(event.get("kind") == "test_subprocess_completed" and event["exit_code"] == 0
                   and event["request_id"] == request_id for event in events), (
            f"visible pytest did not pass after solver request {index + 1}"
        )
    offer, = [event for event in events if event.get("kind") == "xc_red_offered"]
    assert offer["signature"] == fitted["node_hash"]


def test_executed_checks_explicit_off_keeps_default_request_bytes(tmp_path, monkeypatch):
    repo = _project(tmp_path)
    default, default_events = _drive(tmp_path, repo, {}, monkeypatch)
    _archive_capture(tmp_path, "xc-default")
    off, off_events = _drive(tmp_path, repo, {
        "STATEFRAME_XC_LOAD": "off", "STATEFRAME_XC_SMOKE": "off",
    }, monkeypatch)
    _assert_same_wire(default, off, "XC defaults", "XC explicit off")
    assert not any(str(event.get("kind")).startswith("xc_") for event in default_events + off_events)
