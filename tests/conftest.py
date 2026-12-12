"""Repository tests import the checkout's product package and engine modules."""
import sys
import importlib.metadata
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_RETIRED_PARITY_BASELINES = {
    "test_hook_wiring_parity.py": "immediate base release",
    "test_final_cache_layout_host.py": "immediate base release",
    "test_edit_scope_widen.py": "0b057d3",
}
# Keep fixture-repository files below tests/e2e out of collection without hiding its top-level tests.
collect_ignore_glob = ["e2e/*/*", "fixtures/*"]  # top-level e2e test modules remain collectible
for path in (ROOT / "tests", ROOT / "src", ROOT / "src" / "stateframe" / "engine"):
    sys.path.insert(0, str(path))

from _timeouts import scaled  # noqa: E402
import src_tree_guard  # noqa: E402
import extras_plugin  # noqa: E402
import serial_lane_plugin  # noqa: E402 -- pytest adds tests/ to sys.path when importing the root conftest

pytest_plugins = ("must_run_plugin", "_orphan_guard")


@pytest.fixture(autouse=True, scope="session")
def _src_tree_stays_clean():
    """No test may leave new untracked or ignored files under src/ (run output belongs in tmp_path)."""
    repo = Path(__file__).resolve().parents[1]
    before = src_tree_guard.src_tree_paths(repo)
    yield
    leaked = src_tree_guard.new_src_paths(repo, before)
    assert not leaked, f"tests wrote under src/: {leaked[:20]}"


@pytest.fixture(autouse=True, scope="session")
def _isolated_tokenizer_override():
    """Let each test select its own tokenizer, including for inherited CLI environments."""
    with pytest.MonkeyPatch.context() as env:
        env.delenv("LLAMA_CPP_TOKENIZE_URL", raising=False)
        yield


@pytest.fixture(autouse=True, scope="session")
def _isolated_stateframe_home(tmp_path_factory):
    """Runs under test build env seeds and user state; keep them out of the real ~/.stateframe."""
    import os

    if os.environ.get("STATEFRAME_HOME"):
        yield
        return
    os.environ["STATEFRAME_HOME"] = str(tmp_path_factory.mktemp("stateframe-home"))
    try:
        yield
    finally:
        os.environ.pop("STATEFRAME_HOME", None)


@pytest.fixture
def isolated_pilot_context():
    """Scope tests that construct a runtime without running its terminal path."""
    from kernel_pilot import ACTIVE_PARENT, ACTIVE_RUNTIME

    parent_token = ACTIVE_PARENT.set(None)
    runtime_token = ACTIVE_RUNTIME.set(None)
    try:
        yield
    finally:
        ACTIVE_RUNTIME.reset(runtime_token)
        ACTIVE_PARENT.reset(parent_token)


@pytest.fixture(autouse=True)
def reject_retired_shared_parity_baseline(request):
    """Keep old Linux mounts from silently routing tests to the wrong source tree."""
    reference = _RETIRED_PARITY_BASELINES.get(request.node.path.name)
    if reference is not None and "SF_TEST_PARITY_BASELINE" in os.environ:
        pytest.fail(
            f"SF_TEST_PARITY_BASELINE is retired: {request.node.nodeid} "
            f"pins its own reference ({reference}); unset it",
            pytrace=False,
        )


# The session home is shared by every test in a worker. Powerups and skills in it change what the current tree
# sends, so a test that leaves one behind changes later tests' request bytes (11-04: the 0.2.8 parity test failed
# only in full runs). A test that needs such state sets its own STATEFRAME_HOME with monkeypatch.
_SESSION_HOME_STATE = ("powerups", "powerups.json", "skills")


def _session_home_state_snapshot(home):
    import hashlib
    from pathlib import Path

    state = {}
    for name in _SESSION_HOME_STATE:
        root = Path(home) / name
        paths = [root] if root.is_file() or root.is_symlink() else sorted(root.rglob("*")) if root.is_dir() else []
        for path in paths:
            relative = str(path.relative_to(home))
            if path.is_symlink():
                state[relative] = "link:" + str(path.readlink())
            elif path.is_file():
                state[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
            else:
                state[relative] = "dir"
    return state


@pytest.fixture(autouse=True)
def guard_session_home_state(request):
    import os

    home = os.environ.get("STATEFRAME_HOME")
    before = _session_home_state_snapshot(home) if home else None
    yield
    # Compare against the same home: a test that monkeypatched its own home has restored the session one by now.
    if before is not None and os.environ.get("STATEFRAME_HOME") == home:
        after = _session_home_state_snapshot(home)
        if after != before:
            changed = sorted(set(before) ^ set(after) | {k for k in before.keys() & after.keys() if before[k] != after[k]})
            pytest.fail(f"{request.node.nodeid} left session STATEFRAME_HOME state changed: {', '.join(changed[:8])}; "
                        "set its own STATEFRAME_HOME with monkeypatch", pytrace=False)


# _child installers patch these process globals directly. A test must register the
# pristine value with monkeypatch before invoking an installer (or restore it in finally).
_MISSING = object()
_INSTALLER_ATTRIBUTES = (
    ("kernel_bounded_http", (), "request_bytes"),
    ("kernel_request_diet", ("RequestTokenMeter",), "measure"),
    ("kernel_bridge_evidence", (), "capture_candidate"),
    ("kernel_execution_policy", (), "run_sandboxed"),
    ("kernel_measurement", (), "_v30_accounting_patch"),
    ("probes.react_repair", (), "ask_tools"),
    ("probes.react_repair", (), "_materialize_public_tests"),
    ("probes.react_repair", (), "run_tests"),
    ("uuid", (), "uuid4"),
)


def _imported_installer_attributes():
    """Snapshot loaded modules without importing the engine as a fixture side effect."""
    found = {}
    for module_name, owner_path, attribute in _INSTALLER_ATTRIBUTES:
        module = sys.modules.get(module_name)
        if module is None:
            continue
        owner = module
        for part in owner_path:
            owner = getattr(owner, part, None)
            if owner is None:
                break
        if owner is not None:
            found[(module_name, owner_path, attribute)] = (
                module, owner, getattr(owner, attribute, _MISSING))
    return found


def _original_from_child_wrapper(value):
    """Recover a pre-install callable when its module was first imported in this test."""
    while getattr(value, "__module__", None) == "stateframe._child":
        closure = dict(zip(value.__code__.co_freevars, value.__closure__ or ()))
        original = closure.get("original", closure.get("original_ask"))
        if original is None:
            break
        value = original.cell_contents
    return value


# Import-time installers set watched globals the moment their module is first imported. That state is the
# process baseline, not a test leak, so those modules are imported before the pristine snapshot. Collection no
# longer reliably imports them first (11-03, v0.3.29: a test that first imported kernel_stateframe_runtime was
# reported as leaking kernel_measurement._v30_accounting_patch). See tests/_import_time_installers.py.
@pytest.fixture(scope="session")
def import_time_installer_state():
    """Run every import-time installer once, so the pristine snapshot includes its process-global state."""
    import importlib

    from _import_time_installers import IMPORT_TIME_INSTALLER_MODULES

    for module_name in IMPORT_TIME_INSTALLER_MODULES:
        importlib.import_module(module_name)


@pytest.fixture(scope="session")
def pristine_installer_attributes(import_time_installer_state):
    # Session fixture setup follows collection, when test-module imports are complete, and runs after the
    # import-time installers so their state is the baseline.
    return _imported_installer_attributes()


@pytest.fixture(autouse=True)
def guard_child_installer_globals(request, pristine_installer_attributes):
    """Name the leaking test, then repair globals before another test can inherit them."""
    baseline = dict(pristine_installer_attributes)
    for name, value in _imported_installer_attributes().items():
        baseline.setdefault(name, value)
    child = sys.modules.get("stateframe._child")
    host_state = child.HOST_STATE if child is not None else None
    host_entries = dict(host_state) if host_state is not None else None

    yield

    leaked = []
    for (module_name, owner_path, attribute), (module, owner, original) in baseline.items():
        if sys.modules.get(module_name) is not module:
            continue
        if getattr(owner, attribute, _MISSING) is not original:
            leaked.append(f"{module_name}.{'.'.join((*owner_path, attribute))}")
            if original is _MISSING:
                delattr(owner, attribute)
            else:
                setattr(owner, attribute, original)
    # A test can import an engine module inside its body, after the setup snapshot.
    # Child wrappers retain their prior callable in a closure, so detect and unwind them.
    for name, (_, owner, value) in _imported_installer_attributes().items():
        if name in baseline:
            continue
        original = _original_from_child_wrapper(value)
        if original is not value:
            module_name, owner_path, attribute = name
            leaked.append(f"{module_name}.{'.'.join((*owner_path, attribute))}")
            setattr(owner, attribute, original)
    if child is not None and sys.modules.get("stateframe._child") is child:
        current = child.HOST_STATE
        if current is not host_state or (host_entries is not None and
                                         (current.keys() != host_entries.keys() or
                                          any(current[key] is not value for key, value in host_entries.items()))):
            leaked.append("stateframe._child.HOST_STATE")
            host_state.clear()
            host_state.update(host_entries)
            child.HOST_STATE = host_state
    elif child is None:
        newly_imported_child = sys.modules.get("stateframe._child")
        if newly_imported_child is not None and newly_imported_child.HOST_STATE:
            leaked.append("stateframe._child.HOST_STATE")
            newly_imported_child.HOST_STATE.clear()
    # A test that leaks on purpose (to prove this guard restores state) declares it; it must still leak.
    if request.node.get_closest_marker("expected_installer_leak") is not None:
        if not leaked:
            pytest.fail(f"{request.node.nodeid} is marked expected_installer_leak but leaked nothing", pytrace=False)
    elif leaked:
        pytest.fail(f"{request.node.nodeid} leaked child installer state: {', '.join(leaked)}", pytrace=False)


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: performs a clean offline installation in a temporary environment")
    config.addinivalue_line(
        "markers", "host_sandbox: starts an OS sandbox (sandbox-exec/bwrap) or a local socket service")
    config.addinivalue_line(
        "markers", "expected_installer_leak: the test leaks _child installer state on purpose; the guard restores it")
    extras_plugin.configure(config)
    serial_lane_plugin.configure_serial_lane(config)


def pytest_collection_modifyitems(items, config):
    extras_plugin.collect(items, config)
    serial_lane_plugin.collect_serial_lane_items(items, config)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    serial_lane_plugin.record_call(item, outcome.get_result())


def pytest_runtest_logreport(report):
    serial_lane_plugin.record_logreport(report)


def pytest_sessionfinish(session, exitstatus):
    serial_lane_plugin.finish_session(session)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    extras_plugin.terminal_summary(terminalreporter, config)
    serial_lane_plugin.terminal_summary(terminalreporter, exitstatus, config)


@pytest.fixture(autouse=True)
def _restore_transport_sender():
    """_child.install_wire_recorder replaces kernel_bounded_http.request_bytes for the whole
    process. Put the real sender back after each test so a recorder installed by one test
    (for example a routed one) never intercepts a later test's sends."""
    import kernel_bounded_http

    original = kernel_bounded_http.request_bytes
    yield
    kernel_bounded_http.request_bytes = original


_AUTH_IDENTITY_MODULES = (
    "kernel_request_auth_identity",
    "engine.kernel_request_auth_identity",
    "stateframe.engine.kernel_request_auth_identity",
)


@pytest.fixture(autouse=True)
def _fresh_auth_identity_cache():
    """Each test starts with the identity-key cache a fresh process would have.

    The cache is keyed by key path. pytest reuses a deleted tmp_path name (for example with
    tmp_path_retention_policy=failed in the release gate), so a stale entry would skip key
    creation for a home that no longer exists. Clear every import alias before each test.
    """
    for name in _AUTH_IDENTITY_MODULES:
        module = sys.modules.get(name)
        if module is not None:
            with module._AUTH_BINDING_SECRET_LOCK:
                module._AUTH_BINDING_SECRET_CACHE.clear()
                module._AUTH_BINDING_FALLBACK_SECRET = None
    yield


@pytest.fixture
def shipped_runtime_profile(monkeypatch):
    """Install shipped engine switches, excluding the launcher-only test policy."""
    profile = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_text())
    switches = profile["switches"]
    assert switches["STATEFRAME_F4"] == "on"
    assert switches["STATEFRAME_FRAMEFIT"] == "on"
    assert "STATEFRAME_PROTECT_TESTS" in switches
    for key, value in switches.items():
        if key != "STATEFRAME_PROTECT_TESTS":
            monkeypatch.setenv(key, value)
    return switches


@pytest.fixture
def clean_test_environment(tmp_path):
    """Real pytest and pip, with no ambient editable installs or startup hooks."""
    def create(destination):
        subprocess.run([sys.executable, "-I", "-m", "venv", str(destination)],
                       check=True, capture_output=True, timeout=scaled(60))
        site = next(destination.glob("lib/python*/site-packages"))
        # Copy only installed distribution files. In particular, do not inherit
        # the host's editable StateFrame .pth or grant its source tree authority.
        for name in ("pytest", "pluggy", "iniconfig", "packaging", "pygments"):
            distribution = importlib.metadata.distribution(name)
            if distribution.files is None:
                # Debian packages can omit RECORD. Copy only this distribution's
                # import roots and metadata, never the whole system site path.
                roots = (distribution.read_text("top_level.txt") or name).splitlines()
                for top in roots:
                    if not top.isidentifier():
                        continue
                    source = Path(distribution.locate_file(top))
                    target = site / top
                    if source.is_dir():
                        shutil.copytree(source, target, dirs_exist_ok=True,
                                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                    elif source.with_suffix(".py").is_file():
                        shutil.copy2(source.with_suffix(".py"), target.with_suffix(".py"))
                metadata = Path(distribution._path)
                shutil.copytree(metadata, site / metadata.name, dirs_exist_ok=True)
                continue
            for relative in distribution.files:
                if ".." in relative.parts or relative.suffix == ".pyc":
                    continue
                source = Path(distribution.locate_file(relative))
                if source.is_file():
                    target = site / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
        return destination / "bin/python"
    return create
