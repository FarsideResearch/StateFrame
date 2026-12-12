"""Generate test atoms in isolation and publish completed clauses to the solver."""
from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Mapping
from contextvars import Context
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from pathlib import Path
from queue import SimpleQueue
from tempfile import mkdtemp
from threading import Event, Thread
from typing import TYPE_CHECKING, TypedDict, cast

if TYPE_CHECKING:
    from kernel_red_group import RedEvidence
    from kernel_testmaker_chain import ChainResult

Provider = Callable[[dict[str, object]], str]


class GroundingRefusal(TypedDict):
    atom: str


Refusal = str | GroundingRefusal


@dataclass(frozen=True, slots=True)
class Selected:
    numbers: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Attempt:
    number: int


@dataclass(frozen=True, slots=True)
class Retry:
    number: int


@dataclass(frozen=True, slots=True)
class Completed:
    number: int
    records: list[dict[str, object]]
    refusals: list[Refusal]
    reds: dict[str, RedEvidence] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Failed:
    reason: str
    number: int | None = None


@dataclass(frozen=True, slots=True)
class Skipped:
    reason: str


class _Stopped(Exception):
    pass


class _ProviderFailed(Exception):
    pass


def snapshot(workspace: Path, target: Path, *, check_stop: Callable[[], None]) -> None:
    """Copy private inodes and reject a tree that changed during capture."""
    from kernel_host_done_facts import _open_regular_nofollow
    from kernel_testmaker_exec import _COPY_IGNORE

    from stateframe.workcopy import _Copies, _stamp

    copies = _Copies()
    stamps = {}

    def copy_file(source: str, destination: str) -> None:
        check_stop()
        path = Path(source).relative_to(workspace).as_posix()
        with os.fdopen(_open_regular_nofollow(workspace, path), "rb") as stream:
            before = os.fstat(stream.fileno())
            if _stamp(before) != stamps[Path(source)]:
                raise OSError("testmaker snapshot changed before copy")
            copies.file(stream.fileno(), Path(destination), before)
            if _stamp(os.fstat(stream.fileno())) != _stamp(before):
                raise OSError("testmaker snapshot changed during copy")

    def ignore(directory: str, names: list[str]) -> set[str]:
        check_stop()
        stamps.setdefault(Path(directory), _stamp(Path(directory).lstat()))
        excluded = _COPY_IGNORE(directory, names)
        for name in set(names) - excluded:
            path = Path(directory, name)
            stamps[path] = _stamp(path.lstat())
            if path.is_symlink():
                link = Path(os.readlink(path))
                relative_target = Path(os.path.abspath(path.parent / link))
                try:
                    stays_inside = path.resolve().is_relative_to(workspace)
                except (OSError, RuntimeError):
                    stays_inside = False
                if link.is_absolute() or not relative_target.is_relative_to(workspace) or not stays_inside:
                    excluded.add(name)
        return excluded

    shutil.copytree(workspace, target, symlinks=True, ignore=ignore, copy_function=copy_file)
    for path, stamp in stamps.items():
        check_stop()
        if _stamp(path.lstat()) != stamp:
            raise OSError("testmaker snapshot changed before publication")


def _visible_tests(workspace: Path, row: Mapping[str, object]) -> str:
    """Reuse the starter inventory to keep solver-authored tests out of public evidence."""
    from kernel_public_tests import TESTS_BUDGET_BYTES, collect_tests
    from kernel_host_done_facts import _open_regular_nofollow

    originals = row.get("original_test_hashes")
    if not isinstance(originals, Mapping):
        return "" if (workspace / "tests").is_symlink() else collect_tests(workspace)
    remaining = TESTS_BUDGET_BYTES
    parts = []
    for path, digest in sorted(originals.items()):
        if not path.endswith(".py") or not path.isprintable():
            continue
        header = f"=== {path} ===\n".encode()
        limit = remaining - len(header) - 1
        if limit <= 0:
            break
        try:
            with os.fdopen(_open_regular_nofollow(workspace, path), "rb") as stream:
                content = stream.read(limit + 1)
        except OSError:
            continue
        if len(content) <= limit and sha256(content).hexdigest() == digest:
            parts.append((header + content + b"\n").decode("utf-8", errors="replace"))
            remaining -= len(header) + len(content) + 1
    return "".join(parts)


def _generate_atoms(workspace: Path, issue: str, clause: tuple[int, str], visible_text: str,
                    provider: Provider, *, seed: int, max_tokens: int, python: str,
                    check_stop: Callable[[], None], refusals: list[Refusal],
                    retry: Callable[[], None], reds: dict[str, RedEvidence] | None = None
                    ) -> list[dict[str, object]]:
    from kernel_testmaker_chain import generate_round, run_chain

    title = next((line.strip() for line in issue.splitlines() if line.strip()), "")
    chain = run_chain(clause[1], title, workspace, visible_text, provider, seed=seed, max_tokens=max_tokens)
    records, all_green = _round_atoms(workspace, issue, clause, visible_text, provider, chain,
                                     seed=seed, max_tokens=max_tokens, python=python,
                                     check_stop=check_stop, refusals=refusals, offset=0, reds=reds)
    if all_green:
        check_stop()
        retry()
        extra = replace(chain, generations=generate_round(chain, provider, seed=seed, max_tokens=max_tokens, offset=2))
        additional, _ = _round_atoms(workspace, issue, clause, visible_text, provider, extra,
                                     seed=seed, max_tokens=max_tokens, python=python,
                                     check_stop=check_stop, refusals=refusals, offset=2, reds=reds)
        records.extend(additional)
    return records


def _round_atoms(workspace: Path, issue: str, clause: tuple[int, str], visible_text: str,
                 provider: Provider, chain: ChainResult, *, seed: int, max_tokens: int, python: str,
                 check_stop: Callable[[], None], refusals: list[Refusal],
                 offset: int, reds: dict[str, RedEvidence] | None) -> tuple[list[dict[str, object]], bool]:
    import kernel_testmaker_filters as filters
    from kernel_testmaker_atoms import (
        _generated_path,
        _single_test_modules,
        build_atoms,
        clause_span,
    )
    from kernel_testmaker_chain import (
        check_consistency,
        obligation_index,
        test_sources,
    )
    from kernel_testmaker_exec import execute

    number, body = clause
    obligation_count = len(chain.obligations)
    results = {}
    codes = {}
    contradicts: dict[str, set[str]] = {}
    for index, gen in enumerate(("a", "b"), start=offset):
        generation = chain.generations.get(gen)
        if generation is None or not generation.filename or not generation.code:
            continue
        code = generation.code
        identity = gen if offset == 0 else f"{gen}:{offset}"
        digest = sha256(f"{number}:{identity}:{code}".encode()).hexdigest()[:20]
        filename = f"test_{digest}.py"
        codes[gen] = (filename, code)
        check_stop()
        result = execute(workspace, filename, code, python=python, scratch_parent=workspace.parent)
        check_stop()
        results[gen] = replace(result, tests=[
            replace(test, obligation=obligation_index(test.name, obligation_count)) for test in result.tests
        ])
        if chain.visible_text and (red_names := {test.name for test in result.tests if test.verdict == "RED"}):
            red = {name: source for name, source in test_sources(code).items() if name in red_names}
            if red:
                contradicts[gen] = check_consistency(chain.visible_text, red, provider,
                                                    seed=seed * 100 + index + 11, max_tokens=max_tokens)

    # Keep contradiction names local to their module even if both samples chose the same name.
    sources = filters.InterfaceSources(issue, visible_text, chain.repo_names)
    if hasattr(sources, "clause_text"):
        sources = replace(sources, clause_text=body)
    labeled = [test for gen in results for test in filters.label(results, contradicts.get(gen), sources) if test.gen == gen]
    check_stop()
    precision_refusal = getattr(filters, "precision_refusal", None)
    if precision_refusal is not None and (span := clause_span(issue, number)) is not None:
        grounding = None
        if (os.environ.get("STATEFRAME_TESTMAKER_GROUNDING", "on").strip().lower() or "on") == "on":
            from kernel_testmaker_grounding import Grounding

            grounding = Grounding(workspace, span.quote, issue, visible_text)
        outcomes = {(gen, test.name): test for gen, result in results.items() for test in result.tests} if grounding else {}
        source = asdict(span)
        modules = {gen: _single_test_modules(code) for gen, (_, code) in codes.items()}
        accepted = []
        for test in labeled:
            reason = None
            if test.kept and (code := modules[test.gen].get(test.name)) is not None:
                path = _generated_path(codes[test.gen][0])
                candidate = {
                    "clause": str(number),
                    "source": source,
                    "test_source": {"path": path, "code": code, "framework": "pytest"},
                    "operands": [{"label": "pytest_node", "symbol": f"{path}::{test.name}"}],
                    "validity": {"kept": True},
                }
                reason = precision_refusal(candidate, workspace, issue)
                if reason is None and grounding is not None and not grounding.accepts(
                    code, test.name, outcomes[test.gen, test.name].assertion_failures
                ):
                    atom, = build_atoms(issue, number, [test], codes)
                    refusals.append({"atom": cast(str, atom["atom_id"])})
                    continue
            if reason is None:
                accepted.append(test)
            else:
                refusals.append(reason)
        labeled = accepted
    all_green = len(results) == 2 and all(result.verdict == "GREEN" and result.tests
                                         and all(test.verdict == "GREEN" for test in result.tests)
                                         for result in results.values())
    if reds is None:
        return build_atoms(issue, number, labeled, codes), all_green

    from kernel_red_group import failure_line, owner_group
    from kernel_testmaker_symbols import Symbols

    symbols = Symbols(workspace)
    records = []
    for gen, result in results.items():
        outcomes = {test.name: test for test in result.tests if test.verdict == "RED"}
        atoms = build_atoms(issue, number, [test for test in labeled if test.gen == gen], codes)
        for atom in atoms:
            if not cast(dict[str, object], atom["validity"])["kept"]:
                continue
            node = cast(list[dict[str, str]], atom["operands"])[0]["symbol"]
            path, _, selector = node.partition("::")
            if outcome := outcomes.get(selector):
                code = cast(dict[str, str], atom["test_source"])["code"]
                owner = owner_group(symbols, path, code, selector)
                reds[cast(str, atom["atom_id"])] = {
                    "node": node, "failure": (outcome.red_line or failure_line(outcome.first_failure))[:120],
                    "group": outcome.red_group or owner, "owner": owner,
                }
        records.extend(atoms)
    return records, all_green

class Worker:
    """One attempt's daemon and its single-producer queue."""

    def __init__(self) -> None:
        self.ready: SimpleQueue[Selected | Attempt | Retry | Completed | Failed | Skipped] = SimpleQueue()
        self.stop = Event()
        self.thread: Thread | None = None

    def start(self, source: Path, issue: str,
              originals: Mapping[str, str] | None, attempted: frozenset[int],
              provider: Provider, *, trigger: str, python: str, max_tokens: int) -> None:
        self.thread = Thread(
            target=Context().run,
            args=(self._run, source, issue, originals, attempted,
                  provider, trigger, python, max_tokens),
            name="stateframe-testmaker",
            daemon=True,
        )
        self.thread.start()

    def _check_stop(self) -> None:
        if self.stop.is_set():
            raise _Stopped

    def _run(self, source: Path, issue: str,
             originals: Mapping[str, str] | None, attempted: frozenset[int],
             provider: Provider, trigger: str, python: str, max_tokens: int) -> None:
        def checked_provider(body: dict[str, object]) -> str:
            self._check_stop()
            # Generation uses model slots. On one server these calls compete with the solver.
            try:
                response = provider(body)
            except BaseException as error:
                raise _ProviderFailed from error
            self._check_stop()
            return response

        number = None
        scratch = None
        try:
            try:
                from kernel_decomp_atoms import admit_atoms  # noqa: F401 - verify admission is available
            except ImportError:
                self.ready.put(Skipped("ADMIT_UNAVAILABLE"))
                return

            from kernel_testmaker_exec import _scratch_parent
            from kernel_testmaker_select import select_clauses

            self._check_stop()
            # A TemporaryDirectory finalizer would make process exit wait for
            # cleanup if the daemon were still in a provider call.
            scratch = Path(mkdtemp(dir=_scratch_parent(source), prefix="stateframe-testmaker-snapshot-"))
            workspace = scratch / "workspace"
            snapshot(source, workspace, check_stop=self._check_stop)
            interpreter = Path(python)
            if interpreter.is_relative_to(source):
                python = str(workspace / interpreter.relative_to(source))
            clauses = select_clauses(workspace, issue, attempted=attempted)
            self.ready.put(Selected(tuple(number for number, _ in clauses)))
            if not clauses:
                return
            visible = _visible_tests(workspace, {"original_test_hashes": originals})
            for clause in clauses:
                self._check_stop()
                number = clause[0]
                self.ready.put(Attempt(number))
                # Keep secondary seeds within the signed 32-bit provider range.
                seed = int.from_bytes(sha256(f"{trigger}:{number}:{issue}".encode()).digest()[:3], "big")
                refusals: list[Refusal] = []
                reds: dict[str, RedEvidence] = {}
                records = _generate_atoms(workspace, issue, clause, visible, checked_provider,
                                          seed=seed, max_tokens=max_tokens, python=python,
                                          check_stop=self._check_stop, refusals=refusals,
                                          retry=lambda number=number: self.ready.put(Retry(number)), reds=reds)
                self._check_stop()
                self.ready.put(Completed(number, records, refusals, reds))
                number = None
        except _Stopped:
            pass
        except BaseException as error:  # noqa: BLE001 - contain worker termination
            reason = "PROVIDER_ERROR" if isinstance(error, _ProviderFailed) else "TESTMAKER_ERROR"
            self.ready.put(Failed(reason, number))
        finally:
            if scratch is not None:
                try:
                    shutil.rmtree(scratch)
                except BaseException:  # noqa: BLE001 - cleanup cannot escape the worker
                    self.ready.put(Failed("SCRATCH_CLEANUP_ERROR"))
