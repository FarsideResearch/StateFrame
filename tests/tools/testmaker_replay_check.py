#!/usr/bin/env python3
"""Replay TESTMAKER's default precision filters on saved offline generator artifacts.

Use --jobs with the generator's input manifest to pin the public issue and
product tree. Without it, use the archived clause and scratch workspace, or
look up tree_name under --trees. The script never imports a product or runs its
tests. Older reports without exception provenance leave the domain label unknown.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from xml.etree.ElementTree import Element

_SOURCE = Path(__file__).resolve().parents[2] / "src"
sys.path[:0] = [str(_SOURCE), str(_SOURCE / "stateframe" / "engine")]

from stateframe.engine.kernel_testmaker_atoms import (
    _single_test_modules,
    clause_span,
)
from stateframe.engine.kernel_testmaker_construction import (
    construction_refusal,
    isolated_candidate,
)
from stateframe.engine.kernel_testmaker_domain import (
    DomainErrors,
    FailureSite,
    domain_label,
)
from stateframe.engine.kernel_testmaker_exec import (
    _reports,
    _Run,
    _summarize,
    _test_names,
)
from stateframe.engine.kernel_testmaker_symbols import Symbols

_QUALIFIED_ERROR = re.compile(r"^E\s+((?:[A-Za-z_]\w*\.)+[A-Za-z_]\w*)(?::|$)")


def _object(path: Path) -> dict:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def _rows(path: Path) -> Iterator[dict[str, str]]:
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream, delimiter="\t")


def _key(row: dict[str, str]) -> tuple[str, str, str]:
    return row["job_id"], Path(row["test_file"]).name, row["test"]


def _baseline(row: dict[str, str]) -> bool:
    # Archived lenient labels take precedence when available. For a bare
    # JUnit archive we can only establish stable red and construction facts.
    return row.get("f_visible") != "Y" and not (
        row.get("f_iface") == "named" and row.get("f_agree") == "N"
    )


def _clause(
    job: Path, saved: dict, config: dict[str, str], row: dict[str, str]
) -> tuple[int, str, str]:
    identifier = config.get("clause") or row.get("clause") or "1"
    number = int(identifier.removeprefix("c"))
    archived = saved.get("clause", "")
    if not archived:
        for request in sorted((job / "calls").glob("*.req.json")):
            for message in _object(request).get("messages", []):
                if not isinstance(message, dict) or message.get("role") != "user":
                    continue
                try:
                    content = json.loads(message.get("content", ""))
                except (TypeError, ValueError):
                    continue
                if isinstance(content, dict) and isinstance(content.get("clause"), str):
                    archived = content["clause"]
                    break
            if archived:
                break
    if "issue" in config:
        issue = Path(config["issue"]).read_bytes().decode("utf-8-sig")
    elif (job / "issue.md").is_file():
        issue = (job / "issue.md").read_bytes().decode("utf-8-sig")
    else:
        issue = f"{number}. {archived}"
    span = clause_span(issue, number)
    text = re.sub(r"^\s*\d+\.\s+", "", span.quote) if span else ""
    if archived and text.strip().splitlines() != archived.strip().splitlines():
        raise ValueError(f"{job.name} saved clause differs from its public issue")
    return number, issue, text


def _runs(job: Path, module: Path, generation: str, saved: dict) -> list[Path]:
    gap = generation.startswith("gap:")
    directory = (job / "gap" / module.stem if gap else job / generation) / "runs"
    manifest = saved.get("runs", {})
    key = f"{job.name}/{module.name}" if gap else generation
    if isinstance(manifest, dict) and key in manifest:
        attempts = manifest[key]
        if not isinstance(attempts, list) or any(
            type(n) is not int or n < 1 for n in attempts
        ):
            raise ValueError(
                f"{job.name} has invalid attempt numbers for {module.name}"
            )
        return [directory / f"{n:02}" / "junit.xml" for n in attempts]
    if directory.is_dir():
        attempts = sorted(
            (
                path
                for path in directory.glob("*/junit.xml")
                if path.parent.name.isdecimal()
            ),
            key=lambda path: int(path.parent.name),
        )
        return attempts[-2:]
    return sorted(job.rglob("junit*.xml"))


def _junit_site(
    issue: Element,
    exc_type: str,
    module: Path,
    symbols: Symbols,
) -> FailureSite | None:
    trace = issue.text or ""
    qualified = [
        match[1]
        for line in trace.splitlines()
        if (match := _QUALIFIED_ERROR.match(line.lstrip()))
        and match[1].endswith(f".{exc_type}")
    ]
    locations = {
        int(line)
        for line in re.findall(
            rf"^(?:.*[/\\])?{re.escape(module.name)}:(\d+):", trace, re.MULTILINE
        )
    }
    if len(set(qualified)) != 1 or len(locations) != 1:
        return None
    parts = qualified[0].split(".")
    for end in range(len(parts) - 1, 0, -1):
        if (origin := symbols.module(".".join(parts[:end]))) is not None:
            return FailureSite(
                (origin.source.path, ".".join(parts[end:])), locations.pop(), None
            )
    return None


def _report(
    job: Path,
    report: Path,
    module: Path,
    names: set[str],
    symbols: Symbols | None,
) -> _Run:
    outcomes = _object(report.with_name("outcomes.json"))
    exit_code = outcomes.get("exit_code")
    run = _reports(
        job,
        report.relative_to(job).as_posix(),
        module.stem,
        names,
        exit_code if type(exit_code) is int else None,
        fallback_site=(
            (lambda issue, exc_type: _junit_site(issue, exc_type, module, symbols))
            if symbols is not None
            else None
        ),
    )
    if outcomes.get("complete") is False:
        return replace(run, reason="incomplete saved pytest run")
    phases = _object(report.with_name("pytest.json")).get("phases", [])
    sites = {}
    for phase in phases:
        if phase.get("phase") != "call" or phase.get("outcome") != "failed":
            continue
        path, _, node = phase.get("nodeid", "").partition("::")
        if Path(path).name == module.name:
            sites[node] = FailureSite.from_report(phase)
    cases = {}
    for name, group in run.cases.items():
        owner, delimiter, _ = name.rpartition("::")
        cases[name] = []
        for case in group:
            site = sites.get(f"{owner}{delimiter}{case.parameterized_name}")
            if case.status == "failure" and site is not None:
                if site.origin is None and case.site is not None:
                    site = replace(
                        case.site, line=site.line or case.site.line, column=site.column
                    )
                case = replace(case, site=site)
            cases[name].append(case)
    return replace(run, cases=cases)


def _snapshot(
    job: Path, config: dict[str, str], row: dict[str, str], trees: Path | None
) -> Path | None:
    if "tree" in config:
        path = Path(config["tree"])
        return path if path.is_dir() else None
    if trees is not None and row.get("tree_name"):
        path = trees / Path(row["tree_name"]).name
        return path if path.is_dir() else None
    candidates = [job / name for name in ("workspace", "tree", "ws", "a/ws", "b/ws")]
    return next((path for path in candidates if path.is_dir()), None)


def _replay_job(
    job: Path,
    rows: list[dict[str, str]],
    baseline: dict[tuple[str, str, str], bool],
    config: dict[str, str],
    trees: Path | None,
) -> tuple[int, ...]:
    saved = _object(job / "grounding.json")
    reference = next(iter(rows), {})
    number, issue, clause = _clause(job, saved, config, reference)
    workspace = _snapshot(job, config, reference, trees)
    symbols = Symbols(workspace) if workspace is not None else None
    modules: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        if row.get("test_file"):
            modules.setdefault(Path(row["test_file"]).name, []).append(row)
    if not rows:
        modules = {path.name: [] for path in sorted(job.glob("test_*.py"))}

    baseline_kept = domain_refused = construction_refused = kept = unknown = missing = 0
    for filename, archived in modules.items():
        module = job / filename
        code = module.read_bytes().decode("utf-8")
        names = _test_names(code)
        artifact_paths = _runs(
            job, module, archived[0]["gen"] if archived else "", saved
        )
        reports = [
            _report(job, path, module, names, symbols) for path in artifact_paths
        ]
        if not archived:
            reports = [report for report in reports if report.cases][-2:]
        if len(reports) != 2 or any(report.reason for report in reports):
            missing += 1
            continue
        result = _summarize(
            names, *reports, DomainErrors(workspace, code) if workspace else None
        )
        by_name = {row["test"]: row for row in archived}
        isolated = _single_test_modules(code)
        for test in result.tests:
            if test.verdict != "RED":
                continue
            if archived:
                row = by_name.get(test.name)
                if (
                    row is None
                    or row["verdict"] != "RED"
                    or not baseline.get(_key(row), _baseline(row))
                ):
                    continue
            test_source = isolated.get(test.name)
            if test_source is None:
                continue
            baseline_kept += 1
            domain = domain_label(test.domain_inputs, clause)
            if domain == "Y":
                domain_refused += 1
                continue
            atom = isolated_candidate(filename, test.name, test_source, number, issue)
            if (
                workspace is not None
                and atom is not None
                and construction_refusal(atom, workspace, issue)
            ):
                construction_refused += 1
                continue
            unknown += domain == "UNKNOWN" or workspace is None or atom is None
            kept += 1
    return baseline_kept, domain_refused, construction_refused, kept, unknown, missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="offline generator output directory")
    parser.add_argument("--jobs", type=Path, help="original generator jobs TSV")
    parser.add_argument(
        "--trees", type=Path, help="directory containing snapshots by tree_name"
    )
    args = parser.parse_args(argv)
    try:
        out = args.out.resolve(strict=True)
        if not out.is_dir():
            raise ValueError("out must be a directory")
        jobs = {}
        if args.jobs:
            for row in _rows(args.jobs.resolve(strict=True)):
                jobs[row["job_id"]] = {
                    **row,
                    **{
                        key: str((args.jobs.parent / row[key]).resolve())
                        for key in ("tree", "issue")
                    },
                }
        baseline = {
            _key(row): row["kept"] == "Y"
            for row in _rows(out / "tests_lenient.tsv")
            if row.get("test_file")
        }
        rows: dict[str, list[dict[str, str]]] = {}
        table = out / "tests.tsv"
        for row in _rows(table if table.is_file() else out / "tests_lenient.tsv"):
            rows.setdefault(row["job_id"], []).append(row)
        for row in _rows(out / "results.tsv"):
            rows.setdefault(row["job_id"], [])
        directories = [
            job
            for job in sorted(out.iterdir())
            if job.is_dir()
            and not job.is_symlink()
            and (
                job.name in rows
                or job.name in jobs
                or next(job.glob("test_*.py"), None)
            )
        ]
        if not directories:
            raise ValueError("no saved job directories found")
        print(
            "job\tbaseline_kept\tdomain_refused\tconstruction_refused\tkept\t"
            "kept_with_missing_evidence\tmodules_missing_stable_reports"
        )
        for job in directories:
            counts = _replay_job(
                job,
                rows.get(job.name, []),
                baseline,
                jobs.get(job.name, {}),
                args.trees,
            )
            print(job.name, *counts, sep="\t")
    except (KeyError, OSError, SyntaxError, TypeError, ValueError) as error:
        print(f"testmaker_replay_check: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
