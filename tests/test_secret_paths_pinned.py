"""Pins the credential list shipped in the work copy filter (must match the 0.12.7 security fix)."""
import pytest

from stateframe.engine.kernel_secret_paths import (
    SECRET_DIRS,
    SECRET_NESTED_DIRS,
    is_secret_dir,
    is_secret_file,
)


def test_secret_dirs_pinned():
    assert SECRET_DIRS == {".env", ".secrets", ".ssh", ".aws", ".gnupg", ".kube", ".azure",
                           ".docker", ".password-store"}
    assert SECRET_NESTED_DIRS == {(".config", "gcloud"), (".config", "gh")}


@pytest.mark.parametrize("name", [".SSH", ".aws", ".gnupg", ".kube", ".azure", ".docker", ".password-store"])
def test_store_dirs_secret(name):
    assert is_secret_dir(name)


def test_nested_only_under_parent():
    assert is_secret_dir("gcloud", ".config") and is_secret_dir("gh", ".config")
    assert not is_secret_dir("gcloud") and not is_secret_dir("gh", "src")


@pytest.mark.parametrize("name", [
    ".netrc", ".npmrc", ".pypirc", ".git-credentials", "id_rsa", "id_ed25519", "id_ecdsa",
    "id_rsa.pub", "server.pem", "tls.key", "cert.p12", "cert.pfx", ".env", ".env.local",
    ".env.production", "credentials.json"])
def test_secret_files(name):
    assert is_secret_file(name)


@pytest.mark.parametrize("name", [".env.example", ".env.sample", ".env.template", "env.py", "keys.py", "README.md"])
def test_not_secret(name):
    assert not is_secret_file(name)


def test_rel_paths():
    from stateframe.engine.kernel_secret_paths import is_secret_rel
    assert is_secret_rel(".config/gcloud/credentials.db")
    assert is_secret_rel("home/.aws/config")
    assert not is_secret_rel("src/gcloud/client.py")
    assert not is_secret_rel(".config/app.toml")


def test_admission_skips_nested_store(tmp_path):
    from stateframe.workcopy_ignore import Admission
    (tmp_path / ".config" / "gcloud").mkdir(parents=True)
    (tmp_path / ".config" / "gcloud" / "token").write_text("t")
    (tmp_path / ".config" / "app.toml").write_text("x=1")
    (tmp_path / ".aws").mkdir()
    (tmp_path / ".aws" / "credentials").write_text("k")
    paths = set(Admission.for_root(tmp_path, use_git=False).paths())
    assert ".config/app.toml" in paths
    assert not any("gcloud" in p or ".aws" in p for p in paths)
