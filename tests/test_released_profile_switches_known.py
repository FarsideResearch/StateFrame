"""Every switch a released profile names must still be known to this engine.

Parity tests start this engine with a released profile (historical_profile_args). A switch
the release shipped that this engine neither reads nor lists in RETIRED_SWITCHES makes the
switch preflight refuse the run before its first request (HARNESS_CONTRACT). Retiring a
switch must therefore add it to RETIRED_SWITCHES, not be patched around in each test.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from kernel_git_env import scrubbed_git_env
from kernel_release_switch_registry import unconsumed_stateframe_switches
from tools.immediate_baseline import _release_commit

ROOT = Path(__file__).resolve().parents[1]
PROFILES = "src/stateframe/profiles/"
RELEASES = tuple(f"0.12.{minor}" for minor in range(1, 9))
# Profile switches the host consumes before the engine starts, so the engine registry never
# sees them. Each entry names the exact host line that removes it; the test below checks it.
HOST_CONSUMED = {
    "STATEFRAME_PROTECT_TESTS": ("src/stateframe/runner.py",
                                 'environment.pop("STATEFRAME_PROTECT_TESTS", None)'),
}


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(ROOT), *args], env=scrubbed_git_env(),
                          capture_output=True, text=True, check=False)


def _switch_names(value: object) -> set[str]:
    """STATEFRAME_* keys anywhere in a profile document."""
    if isinstance(value, dict):
        found = {key for key in value if isinstance(key, str) and key.startswith("STATEFRAME_")}
        return found.union(*(_switch_names(child) for child in value.values()))
    if isinstance(value, list):
        return set().union(*(_switch_names(child) for child in value))
    return set()


def _released_profiles() -> dict[str, set[str]]:
    if _git("rev-parse", "--is-inside-work-tree").stdout.strip() != "true":
        pytest.skip("not a git checkout: released profiles are unreadable")
    head = _git("rev-parse", "--verify", "HEAD^{commit}").stdout.strip()
    profiles: dict[str, set[str]] = {}
    for version in RELEASES:
        # Tag v<version> when it is in HEAD's history, else the release merge by subject
        # (gate bundles carry no tags), the same resolution the parity baselines use.
        tag = _release_commit(version, head, ROOT)
        if tag is None:
            if os.environ.get("PINNED_TREE_REQUIRED") == "1":
                pytest.fail(f"release {version} is not in HEAD's history", pytrace=False)
            pytest.skip(f"release {version} is not in this clone's history (shallow copy)")
        listing = _git("ls-tree", "--name-only", tag, PROFILES)
        assert listing.returncode == 0, listing.stderr
        for path in listing.stdout.split():
            if not re.fullmatch(re.escape(PROFILES) + r"[^/]+\.json", path):
                continue
            shown = _git("show", f"{tag}:{path}")
            assert shown.returncode == 0, shown.stderr
            switches = json.loads(shown.stdout).get("switches")
            assert isinstance(switches, dict), f"{tag}:{path} has no switches mapping"
            profiles[f"v{version}:{path}"] = _switch_names(switches) - set(HOST_CONSUMED)
    return profiles


def test_released_profile_switches_are_registered_or_retired():
    profiles = _released_profiles()
    assert profiles, "no released profiles found"
    offenders: dict[str, list[str]] = {}
    for source, names in sorted(profiles.items()):
        # The same check the engine's switch preflight runs on a configured environment.
        report = unconsumed_stateframe_switches({name: "on" for name in names})
        if report["unknown_switches"]:
            offenders[source] = list(report["unknown_switches"])
    assert not offenders, "released profile switches neither registered nor in RETIRED_SWITCHES:\n" + \
        "\n".join(f"  {source}: {', '.join(names)}" for source, names in offenders.items())


@pytest.mark.parametrize("name", sorted(HOST_CONSUMED))
def test_host_consumed_profile_switches_are_still_removed_before_the_engine(name):
    path, line = HOST_CONSUMED[name]
    assert line in (ROOT / path).read_text(encoding="utf-8"), (
        f"{name} is exempted as host-consumed but {path} no longer removes it")
