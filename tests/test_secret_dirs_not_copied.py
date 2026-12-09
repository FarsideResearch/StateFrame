"""Credential directories (.ssh, .aws, .config/gcloud, ...) never reach the run workspace or its listings."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from stateframe.engine.kernel_git_view import _files, excluded_path
from stateframe.workcopy import create, frame_source_path_allowed

SECRETS = (
    ".ssh/id_ed25519", ".aws/credentials", ".gnupg/x", ".kube/config", ".docker/config.json",
    ".config/gcloud/creds.json", ".config/gh/hosts.yml", "sub/.ssh/key", ".netrc", "a.pem",
    "sub/.AWS/config", "deep/.config/gcloud/token", ".azure/profile", ".password-store/p.gpg",
)
KEPT = ("app.py", ".config/other/ok.toml", ".env.example", "gcloud/client.py", "src/gh/util.py")


@pytest.fixture()
def copied(tmp_path: Path):
    source = tmp_path / "src"
    for rel in SECRETS + KEPT:
        file = source / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("x = 1\n", encoding="utf-8")
    work = create(source, tmp_path / "run" / "workspace")
    return work


def _on_disk(root: Path) -> set[str]:
    return {Path(d, f).relative_to(root).as_posix() for d, _, files in os.walk(root) for f in files}


def test_secret_paths_absent_from_copy(copied):
    on_disk = _on_disk(copied.copy)
    for rel in SECRETS:
        assert rel not in on_disk, rel
    assert not any(rel in copied.baseline for rel in SECRETS)


def test_secret_paths_absent_from_listings(copied):
    listing = set(_files(copied.copy)) | set(copied.baseline) | set(copied.text_files())
    for rel in SECRETS:
        assert rel not in listing, rel
        assert excluded_path(rel), rel
        assert not frame_source_path_allowed(rel), rel


def test_normal_files_still_copied(copied):
    on_disk = _on_disk(copied.copy)
    for rel in KEPT:
        assert rel in on_disk, rel
    assert set(KEPT) <= set(_files(copied.copy))
    assert all(frame_source_path_allowed(rel) for rel in KEPT)
