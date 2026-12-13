"""Build a private local Apple silicon guest from this StateFrame checkout."""
import hashlib
import json
import os
from pathlib import Path
import platform
import pwd
import re
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[1] / "src/stateframe/engine"
RECIPE = ("Dockerfile", "early-init", "guest.py", "guest.sh", "init", "main.swift", "virtualization.plist")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(home):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("Requires Apple silicon and macOS 13 or newer")
    os.umask(0o077)
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    if home.is_symlink() or home.stat().st_uid != os.getuid() or home.stat().st_mode & 0o022:
        raise SystemExit("Unsafe StateFrame home")
    manifest = ENGINE / "release-manifest.json"
    pin = re.search(r'^RECIPE_SHA256 = "([0-9a-f]{64})"$',
                    (ENGINE / "kernel_mutate_vz.py").read_text(), re.MULTILINE)
    if not pin or hashlib.sha256(b"".join((HERE / name).read_bytes() for name in RECIPE)).hexdigest() != pin[1]:
        raise SystemExit("Guest recipe differs from the StateFrame engine")
    target = home / ("macos-vz-" + digest(manifest))
    if target.exists() or target.is_symlink():
        raise SystemExit(f"Already installed at {target}. Existing guest preserved.")
    with tempfile.TemporaryDirectory(dir=home) as temp:
        context = Path(temp) / "build"
        context.mkdir()
        for name in ("Dockerfile", "guest.sh", "guest.py", "init", "early-init"):
            shutil.copyfile(HERE / name, context / name)
        for name, expected in json.loads(manifest.read_text())["files"].items():
            if not name.endswith(".py"):
                continue
            dest = context / "engine" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ENGINE / name, dest)
            if digest(dest) != expected:
                raise SystemExit(f"Engine manifest mismatch: {name}")
        out = Path(temp) / "artifacts"
        subprocess.run(["docker", "build", "--platform", "linux/arm64", "--output",
                        f"type=local,dest={out}", str(context)], check=True)
        helper = out / "owner"
        subprocess.run(["swiftc", "-O", "-target", "arm64-apple-macos13.0",
                        str(HERE / "main.swift"), "-o", str(helper)], check=True)
        subprocess.run(["codesign", "--sign", "-", "--entitlements",
                        str(HERE / "virtualization.plist"), str(helper)], check=True)
        subprocess.run(["codesign", "--verify", "--strict", str(helper)], check=True)
        binding = {name: digest(out / name) for name in ("Image", "initrd", "owner")}
        binding["engine"] = digest(manifest)
        (out / "binding.json").write_text(json.dumps(binding, sort_keys=True))
        out.chmod(0o700)
        out.rename(target)
    print("Installed", target)


if __name__ == "__main__":
    build(Path(pwd.getpwuid(os.getuid()).pw_dir) / ".stateframe")
