"""The allocator default and opt-out keep the previous release's requests."""
import os
from pathlib import Path

from test_working_set_off_parity_base import _cached_provider_hashes, _provider_hashes
from tools.adjacent_release import ADJACENT_RELEASE
from tools.pinned_tree import pinned_tree

from stateframe import profiles, runner

SWITCH = "STATEFRAME_WORKING_SET_ALLOCATOR"


def test_shipped_profile_defaults_on_and_shell_can_opt_out(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    environment = profiles.load(profiles.LOCAL)
    environment.update(runner.resolve_opt_in_switches())
    assert environment[SWITCH] == "on"
    monkeypatch.setenv(SWITCH, "off")
    environment.update(runner.resolve_opt_in_switches())
    assert environment[SWITCH] == "off"


def test_default_wire_equals_explicit_on_and_opt_out_restores_release_bytes(tmp_path_factory):
    root = Path(__file__).resolve().parents[1]
    base = pinned_tree(ADJACENT_RELEASE, tmp_path_factory)
    profile = base / "src/stateframe/profiles/r2hc3.json"
    default = tuple(_provider_hashes(root, tmp_path_factory.mktemp("default-wire"), "default",
                                     hero_source_evidence="off", profile=profile))
    explicit_on = tuple(_provider_hashes(root, tmp_path_factory.mktemp("on-wire"), "on",
                                         hero_source_evidence="off", profile=profile))
    explicit_off = _cached_provider_hashes(root, tmp_path_factory, profile)
    release_off = _cached_provider_hashes(base, tmp_path_factory, profile)
    assert default == explicit_on
    assert explicit_off == release_off
    assert default != explicit_off, "fixture must distinguish allocator ON from OFF bytes"
    assert explicit_on != release_off, (
        "allocator-on requests must differ from the previous release with the allocator off")


def test_profile_free_source_first_and_each_off_switch(monkeypatch):
    from kernel_read_receipts import source_first_enabled

    with monkeypatch.context() as patch:
        for name in tuple(os.environ):
            patch.delenv(name)
        assert source_first_enabled()
        for name in (SWITCH, "STATEFRAME_DELIVER_REQUESTED_BYTES", "STATEFRAME_SOURCE_WORKING_SET"):
            with patch.context() as off:
                off.setenv(name, "off")
                assert not source_first_enabled(), name
        with patch.context() as hero_off:
            hero_off.setenv("STATEFRAME_HERO_SOURCE_EVIDENCE", "off")
            assert not source_first_enabled(), "HERO source evidence disabled"
