"""Clean-install sweep of runnable documentation commands and bundled examples."""

from __future__ import annotations

import argparse
import json
import os
import re
import select
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

TESTS_ROOT = Path(__file__).resolve().parents[1]
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

from engine_run import run_monitored  # noqa: E402
from _timeouts import scaled  # noqa: E402


@dataclass(frozen=True)
class ExampleCommand:
    label: str
    arguments: tuple[str, ...]
    example: str
    own_copy: bool = False  # runs on a copy of the example, because the command changes its repository


# A command for the reader's own project runs on a copy of this example, with every option as documented.
READER_PROJECTS = {("QUICKSTART.md", "path/to/your-repo"): ("discount_bug", "Make the failing price check pass.")}


def commands(source: Path) -> tuple[ExampleCommand, ...]:
    """Parse real run commands; reject every unmapped bundled example command."""
    found: list[ExampleCommand] = []
    documents = [source / "QUICKSTART.md", source / "README.md"]
    examples = source / "examples"
    if examples.is_dir():
        documents.extend(sorted(examples.glob("*/README.md")))
    for document in documents:
        document_name = document.relative_to(source).as_posix()
        blocks = re.findall(r"(?ms)^```(?:bash|sh)\n(.*?)^```", document.read_text())
        for block in blocks:
            for line in block.replace("\\\n", " ").splitlines():
                line = line.strip()
                if not line.startswith("stateframe run "):
                    continue
                argv = shlex.split(line)
                if "--repo" not in argv:
                    raise AssertionError(f"{document_name}: run command has no --repo: {line}")
                repo = argv[argv.index("--repo") + 1]
                stand_in = READER_PROJECTS.get((document_name, repo))
                if stand_in is not None:
                    if argv.count("...") != 1 or argv[argv.index("...") - 1] != "--task":
                        raise AssertionError(f"{document_name}: expected --task \"...\" in {line}")
                    name, task = stand_in
                    argv[argv.index("...")] = task
                    found.append(ExampleCommand(f"{document_name}: {line}", tuple(argv[1:]), name, own_copy=True))
                    continue
                if not repo.startswith("examples/"):
                    if document == source / "README.md" and repo == "~/code/shop":
                        continue  # the documented sketch for a reader's own repository
                    raise AssertionError(f"{document_name}: unmapped run command: {line}")
                name = repo.removeprefix("examples/")
                if not (source / "examples" / name).is_dir() or not (
                    source / "examples" / f"{name}.script.json"
                ).is_file():
                    raise AssertionError(f"{document_name}: no bundled script for {line}")
                found.append(ExampleCommand(f"{document_name}: {line}", tuple(argv[1:]), name))
    scripted = {path.name.removesuffix(".script.json")
                for path in (source / "examples").glob("*.script.json")}
    for name in sorted(scripted - {item.example for item in found if not item.own_copy}):
        repo = source / "examples" / name
        readme = repo / "README.md"
        if not repo.is_dir() or not readme.is_file():
            raise AssertionError(f"example {name} has no runnable command or README")
        task = "Follow the example specification and make its checks pass:\n" + readme.read_text()
        found.append(ExampleCommand(
            f"{readme.relative_to(source)}: stateframe run --repo examples/{name} --task <README>",
            # Synthetic commands run on the local scripted provider's 65,536-token slot.
            ("run", "--profile", "r2hc3", "--repo", f"examples/{name}", "--task", task), name,
        ))
    if not found:
        raise AssertionError("no runnable example commands were discovered")
    return tuple(found)


def delivered(before: Path, repo: Path, run_dir: Path) -> bool:
    """Check the applied text changes against StateFrame's exact recorded diff."""
    from stateframe.workcopy import WorkCopy, unified_diff

    diff = run_dir / "final.diff"
    if not diff.is_file():
        return False
    baseline = {
        path.relative_to(before).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in before.rglob("*") if path.is_file() and not path.is_symlink()
    }
    actual = unified_diff(WorkCopy(before, repo, baseline)).encode("utf-8")
    return bool(actual) and b"binary/line-ending change:" not in actual and diff.read_bytes() == actual


# Run readback with the clean install too. The sweep itself can run from a source-only environment.
_DELIVERY_CHECK = """
from pathlib import Path
from runpy import run_path
import sys
sys.exit(not run_path(sys.argv[1])["delivered"](*map(Path, sys.argv[2:])))
"""


def outcome(requests: int, result: str) -> bool:
    return requests >= 1 and result == "SUBMITTED"


def repository(case: ExampleCommand, source: Path, run_dir: Path) -> Path:
    example = source / "examples" / case.example
    return run_dir.with_name(f"{run_dir.name}-repository") if case.own_copy else example


def installed_run_arguments(case: ExampleCommand, source: Path, run_dir: Path,
                            endpoint: str, test_python: Path) -> list[str]:
    argv = list(case.arguments)
    argv[argv.index("--repo") + 1] = str(repository(case, source, run_dir))
    test_interpreter = ["--test-python", str(test_python)] if case.example == "parallel_fixes" else []
    return [*argv, *test_interpreter, "--endpoint", endpoint, "--model", "scripted",
            "--run-dir", str(run_dir)]


def sweep(source: Path, work: Path, *, cases: tuple[ExampleCommand, ...] | None = None,
          offline: bool = False) -> list[tuple[str, int, str]]:
    cases = cases if cases is not None else commands(source)
    index_args = ["--no-index", "--disable-pip-version-check"] if offline else []
    if offline:
        from fixtures.offline_wheelhouse import core_install_args

        dependencies = ["--disable-pip-version-check", *core_install_args(source)]
    else:
        dependencies = ["-r", str(source / "requirements.txt")]
    wheel_dir = work / "wheels"
    wheel_dir.mkdir(parents=True)
    build = run_monitored(
        [sys.executable, "-m", "pip", "wheel", *index_args, "--no-deps", "--no-build-isolation",
         "--wheel-dir", str(wheel_dir), str(source)],
        capture_output=True, text=True, expected_seconds=scaled(180),
        step="build StateFrame wheel", watch_paths=(wheel_dir,),
    )
    if build.returncode:
        raise AssertionError(build.stdout + build.stderr)
    wheels = list(wheel_dir.glob("stateframe-*.whl"))
    if len(wheels) != 1:
        raise AssertionError(f"expected one wheel, found {wheels}")
    environment_dir = work / "venv"
    virtualenv = run_monitored(
        [sys.executable, "-m", "venv", str(environment_dir)],
        capture_output=True, text=True, expected_seconds=scaled(180),
        step="create StateFrame example virtual environment",
        watch_paths=(environment_dir,),
    )
    if virtualenv.returncode:
        raise AssertionError(virtualenv.stdout + virtualenv.stderr)
    python = environment_dir / "bin/python"
    executable = environment_dir / "bin/stateframe"
    for arguments in ([*index_args, "--no-deps", str(wheels[0])], dependencies):
        install = run_monitored(
            [str(python), "-m", "pip", "install", *arguments],
            capture_output=True, text=True, expected_seconds=scaled(180),
            step="install StateFrame example environment", watch_paths=(executable,),
        )
        if install.returncode:
            raise AssertionError(install.stdout + install.stderr)
    home = work / "home"
    home.mkdir()
    environment = {**os.environ, "HOME": str(home), "PYTHONDONTWRITEBYTECODE": "1"}
    environment.pop("PYTHONPATH", None)
    environment["PATH"] = os.environ.get("PATH", "")
    results = []
    for index, case in enumerate(cases):
        script = source / "examples" / f"{case.example}.script.json"
        run_dir = work / f"run-{index}"
        example, repo = source / "examples" / case.example, repository(case, source, run_dir)
        if case.own_copy:
            shutil.copytree(example, repo)

        def run_case(endpoint: str) -> subprocess.CompletedProcess[str]:
            return run_monitored(
                [str(executable), *installed_run_arguments(case, source, run_dir, endpoint, python)],
                cwd=source, env=environment, capture_output=True, text=True,
                expected_seconds=scaled(300), run_dir=run_dir, step=case.label,
            )

        if case.example == "parallel_fixes":
            fixture_root = str(Path(__file__).resolve().parents[1])
            if fixture_root not in sys.path:
                sys.path.insert(0, fixture_root)
            from fixtures.barrier_endpoint import BarrierEndpoint

            scenario = json.loads(script.read_text())
            # The local mock must also fit the real default hosted profile used by the example README.
            with BarrierEndpoint(scenario["parent"], scenario["subframes"], slot_context=262_144) as server:
                process = run_case(server.url)
                try:
                    server.assert_consumed()
                except AssertionError as error:
                    detail = (process.stderr or process.stdout or "").strip()[-1200:]
                    raise AssertionError(
                        f"{error}; installed run exit={process.returncode}; output={detail}") from error
        else:
            server = subprocess.Popen(
                [str(python), "-m", "stateframe.scripted_endpoint", "--script", str(script),
                 "--port", "0"], cwd=source, env=environment, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True,
            )
            try:
                ready, _, _ = select.select([server.stdout], [], [], scaled(20))
                if not ready:
                    raise AssertionError(f"endpoint did not start for {case.label}")
                endpoint = server.stdout.readline().strip()
                if not endpoint.startswith("http://127.0.0.1:"):
                    raise AssertionError(f"invalid endpoint for {case.label}: {endpoint}")
                process = run_case(endpoint)
            finally:
                server.terminate()
                try:
                    server.wait(timeout=scaled(5))
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()

        summary_path = run_dir / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
        requests = int(summary.get("provider_sends", 0))
        result = str(summary.get("engine_result", "MISSING"))
        results.append((case.label, requests, result))
        if process.returncode and outcome(requests, result):
            tail = (process.stderr or process.stdout or "").strip()[-600:]
            results[-1] = (case.label, requests, f"EXIT_{process.returncode}: {tail}")
        elif outcome(requests, result) and "--in-place" in case.arguments:
            readback = subprocess.run(
                [str(python), "-I", "-c", _DELIVERY_CHECK, str(Path(__file__).resolve()),
                 str(example), str(repo), str(run_dir)],
                env=environment, capture_output=True, text=True, timeout=scaled(20), check=False,
            )
            if readback.returncode:
                results[-1] = (case.label, requests, "DELIVERY_DIFF_MISMATCH")
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    options = parser.parse_args()
    try:
        results = sweep(options.source, options.work)
    except Exception as error:
        print(f"FAIL: {error}", flush=True)
        return 1
    for label, requests, result in results:
        print(f"{label} | requests={requests} | result={result}", flush=True)
    passed = all(outcome(requests, result) for _, requests, result in results)
    print(f"{'PASS' if passed else 'FAIL'}: {len(results)} commands", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
