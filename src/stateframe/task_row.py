"""Turn a working copy plus a task into the engine's multi-file task row.

The row has the same shape the engine receives on its live release path (a "multi_file"
build row): every text file of the repository as declared product source, the public check
files separately, a ticket (``msg``), and a starting-file hint (``entry``). Pytest rows
carry public file selectors; generic rows carry one whole-command check.
"""
from __future__ import annotations

import ast
import hashlib
import logging
import math
import posixpath
import re
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .engine.kernel_secret_paths import is_secret_file
from .task_file_scope import TaskFileScopeError, parse_task_file_scope
from .workcopy import WorkCopy, WorkCopyError
from .check_scripts import CheckScripts, check_scripts
from .test_runners import (discover_pytest_paths, is_test_file, judging_test_paths,
                           original_test_paths, protected_paths, validate_patterns)

TASK_PATH = re.compile(r"(?<![\w./-])(?:(?:[\w.-]+/)+[\w.-]*|[\w.-]+\.[\w-]+)")
TASK_ACTION = re.compile(r"\b(build|creat(?:e|ing)|write|produce|save|generate|add|read|load|use)\b",
                         re.IGNORECASE)
NONPUBLIC_PARTS = frozenset({
    "test", "tests", "testdata", "fixtures", "fixture", "private", "hidden",
    "hidden_tests", "oracle", "gold", "grader", "reference",
})


class TaskRowError(ValueError):
    pass


_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ParsedTaskScope:
    paths: tuple[str, ...] | None
    degraded: bool = False


def _parse_task_scope(task: str) -> _ParsedTaskScope:
    try:
        return _ParsedTaskScope(parse_task_file_scope(task, strict=True))
    except TaskFileScopeError as exc:
        _LOGGER.warning(
            "task_file_scope_degraded: %s; running without a task file scope limit",
            exc,
            extra={"event_type": "task_file_scope_degraded"},
        )
        return _ParsedTaskScope(None, degraded=True)


def discover_checks(files: dict[str, str], *, repo: Path | None = None) -> list[str]:
    """Runnable Python test paths in the repository, sorted."""
    return list(discover_pytest_paths(files, repo=repo))


PYTEST, GENERIC, ENTRY, TARGET = "p", "g", "e", "t"
# p=pytest row, g=generic row, e=generic entry hint, t=explicit target or edit.
_SOURCE_MODES = {
    ".py": "pget", ".pyi": "pgt", ".txt": "pgt", ".md": "pgt", ".rst": "pgt",
    ".toml": "pgt", ".cfg": "pgt", ".ini": "pgt", ".json": "pgt", ".yaml": "pgt",
    ".yml": "pgt", ".csv": "pgt", ".sql": "pgt", ".html": "pgt", ".css": "pgt",
    ".js": "pget", ".ts": "pget", ".sh": "pget", ".in": "pgt",
    ".jsx": "get", ".tsx": "get", ".mjs": "gt", ".cjs": "gt", ".mts": "gt",
    ".cts": "gt", ".go": "get", ".rs": "get", ".c": "get", ".h": "gt",
    ".cc": "get", ".cpp": "get", ".hpp": "gt",
    ".vue": "t", ".tf": "t", ".tfvars": "t", ".hcl": "t", ".java": "t", ".kt": "t",
    ".cs": "t", ".rb": "t", ".php": "t", ".swift": "t", ".scala": "t", ".scss": "t",
    ".less": "t", ".svelte": "t", ".proto": "t", ".graphql": "t", ".gradle": "t",
    ".xml": "t", ".ps1": "t", ".bat": "t", ".lua": "t", ".dart": "t", ".r": "t",
    ".jl": "t", ".pl": "t", ".ex": "t", ".exs": "t",
    "Makefile": "pgt", "makefile": "gt", "GNUmakefile": "gt", "Dockerfile": "t",
}


def is_product_source(path: str, mode: str) -> bool:
    """Whether a path fits a task-row mode; non-text files are absent before this check."""
    if mode not in {PYTEST, GENERIC, ENTRY, TARGET}:
        return False
    name = PurePosixPath(path).name
    suffix = PurePosixPath(path).suffix
    return bool(name and not is_secret_file(name)
                and mode in (_SOURCE_MODES.get(suffix, "") + _SOURCE_MODES.get(name, "")))


def _product_texts(work: WorkCopy, mode: str, requested: set[str],
                   large: set[str], *, preserve_utf8_bytes: bool = False,
                   check_files: Collection[str] = ()) -> dict[str, str]:
    def wanted(path: str) -> bool:
        return is_product_source(path, mode) or (
            path in requested and is_product_source(path, TARGET))

    try:
        if preserve_utf8_bytes:
            texts = work.text_files(wanted, large.__contains__, preserve_utf8_bytes=True,
                                    check_files=frozenset(check_files))
        else:
            texts = work.text_files(wanted, large.__contains__)
        return {path: text for path, text in texts.items() if wanted(path)}
    except WorkCopyError as error:
        raise TaskRowError(f"cannot prepare repository text: {error}") from error


def _imported_modules(source: str) -> list[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.append(node.module)
        elif isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
    return names


def _module_index(product: dict[str, str]) -> dict[str, str]:
    """Dotted module name -> product path, also with a src/ or package prefix stripped."""
    by_module: dict[str, str] = {}
    for path in product:  # first path wins, in the caller's order (guess_entry depends on it)
        if not path.endswith(".py"):
            continue
        parts = list(PurePosixPath(path).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        for start in range(len(parts)):
            by_module.setdefault(".".join(parts[start:]), path)
    return by_module


def guess_entry(product: dict[str, str], checks: dict[str, str]) -> str | None:
    """First product module the checks import; a starting-file hint, never a constraint."""
    by_module = _module_index(product)
    for check in sorted(checks):
        for module in _imported_modules(checks[check]):
            if module in by_module:
                return by_module[module]
            head = module.split(".")[0]
            if head in by_module and not by_module[head].endswith("__init__.py"):
                return by_module[head]
    python = sorted(p for p in product if p.endswith(".py") and not p.endswith("__init__.py"))
    if python:
        return python[0]
    # Non-Python repos (a static site, a create-from-scratch folder): start at the first file.
    return sorted(product)[0] if product else None


def _public_hint(path: str) -> bool:
    parsed = PurePosixPath(path.replace("\\", "/"))
    parts = parsed.parts
    if parsed.is_absolute() or ".." in parts or not parts or any(
            part.startswith((".", "_")) or part.casefold() in NONPUBLIC_PARTS
                        for part in parts[:-1]):
        return False
    name = parts[-1].casefold()
    return not (name.startswith((".", "_")) and name != "__init__.py"
                or name.startswith("test_") or name.endswith("_test.py")
                or name in {"test.py", "conftest.py"})


def _output_hint(task: str, product: dict[str, str]) -> str | None:
    """Prefer an existing file beside a named output; permit a new named output."""
    named = []
    for match in TASK_PATH.finditer(task):
        actions = list(TASK_ACTION.finditer(task, 0, match.start()))
        action = actions[-1].group().casefold() if actions else ""
        if action not in {"read", "load", "use"}:
            named.append(match.group().rstrip(".,;:"))
    for raw in named:
        path = raw.rstrip("/")
        if not _public_hint(path):
            continue
        parent = path if raw.endswith("/") else posixpath.dirname(path)
        readme = f"{parent}/README.md" if parent else "README.md"
        if readme in product and _public_hint(readme):
            return readme
    for raw in named:
        path = raw.rstrip("/")
        if _public_hint(path) and "." in PurePosixPath(path).name:
            return path
    return None


def _implicit_entry(entry: str | None, product: dict[str, str], *, task: str,
                    scope_context: str, scoped: bool) -> str | None:
    """Keep a public start without widening a bounded run's output roots."""
    if entry is not None and _public_hint(entry):
        return entry
    # A scoped hint can grant a new root. Preserve the original selection input
    # there, including read qualifiers on paths from earlier work. For an open
    # workspace, prefer a current output over a README beside an earlier path.
    if scope_context and not scoped:
        current = _output_hint(task, product)
        if current is not None:
            return current
    hint = _output_hint(task + scope_context, product)
    if hint is not None or entry is None:
        return hint
    return guess_entry({path: text for path, text in product.items() if _public_hint(path)}, {})


def _task_scope_entry(entry: str | None, named: tuple[str, ...],
                      product: dict[str, str], baseline: dict[str, str],
                      protected: set[str]) -> str | None:
    """Choose a public scoped source or a named output that is genuinely new."""
    if entry in product and _public_hint(entry):
        return entry
    existing = guess_entry({path: text for path, text in product.items()
                            if _public_hint(path)}, {})
    if existing is not None:
        return existing
    # An excluded existing file must never be reintroduced as a new output.
    return next((path for path in named if path not in baseline
                 and path not in protected and _public_hint(path)), None)


AUTO_SCOPE_LIMIT = 12
AUTO_SCOPE_CHECK_LIMIT = 8

# Relevance ranking inputs (all derived from the task text, the public checks and the product).
RANK_READ_BYTES = 16384          # per file: only this prefix is scanned, never a whole huge file
RANK_COMMON_FRACTION = 0.25      # a token found in more than this share of files carries no signal
RANK_MIN_TOKEN = 4
_RANK_PROSE_DISCOUNT = 0.3       # non-code files when the task points at code
_RANK_WEIGHT_CHECK = 5.0         # product module a public check imports
_RANK_WEIGHT_HOP = 2.0           # one more import hop from those modules
_RANK_WEIGHT_PATH = 3.0          # task identifier appears in the path (per idf)
_RANK_WEIGHT_DEF = 3.0           # task identifier defined in the file (per idf)
_RANK_WEIGHT_GREP = 1.0          # task identifier merely appears in the file prefix (per idf)
_RANK_STOPWORDS = frozenset((
    "this", "that", "with", "from", "when", "then", "than", "they", "them", "their", "there",
    "these", "those", "have", "has", "had", "will", "would", "should", "could", "must", "into",
    "onto", "over", "under", "also", "only", "each", "every", "some", "such", "what", "which",
    "while", "where", "does", "done", "make", "made", "need", "needs", "used", "uses", "using",
    "file", "files", "code", "test", "tests", "case", "cases", "fail", "fails", "failing", "pass",
    "passes", "passing", "task", "brief", "required", "behaviour", "behavior", "default", "change",
    "changes", "other", "without", "never", "always", "before", "after", "about", "because",
    "same", "true", "false", "none", "null", "return", "returns", "value", "values", "name",
    "names", "type", "types", "data", "list", "line", "lines", "note", "notes", "example",
    "evidence", "today", "exactly",
))
_RANK_IDENT = re.compile(rf"[A-Za-z_][A-Za-z0-9_]{{{RANK_MIN_TOKEN - 1},}}")
_RANK_TICKED = re.compile(r"`([^`\n]{2,80})`")
_RANK_DOTTED = re.compile(r"(?<![\w.])[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
_RANK_WORD = re.compile(rf"[a-z_][a-z0-9_]{{{RANK_MIN_TOKEN - 1},}}")
_RANK_DEFINED = re.compile(
    r"^[ \t]{0,4}(?:(?:export|async|pub|public|static|default|abstract)\s+)*"
    r"(?:def|class|function|func|fn|struct|interface|enum|type|trait|const|let|var)"
    r"\s+(?:\([^)\n]*\)\s*)?([a-z_]\w*)|^([a-z_]\w*)[ \t]*(?::[^=\n]*)?(?:=|\(\)[ \t]*\{)",
    re.MULTILINE)


def _task_tokens(task: str) -> dict[str, float]:
    """Lowercased identifier -> weight. Snake/Camel/backticked names outweigh plain words."""
    tokens: dict[str, float] = {}
    for ticked in _RANK_TICKED.findall(task):
        for name in _RANK_IDENT.findall(ticked):
            tokens[name.lower()] = 1.0
    for name in _RANK_IDENT.findall(task):
        lowered = name.lower()
        if lowered in _RANK_STOPWORDS or lowered in tokens:
            continue
        structured = "_" in name or (name != name.lower() and name != name.capitalize())
        tokens[lowered] = 1.0 if structured else 0.4
    return tokens


def _readable(text: object) -> str:
    """Bounded text prefix, or "" for anything that is not text (binary sniff, non-str)."""
    if not isinstance(text, str):
        return ""
    head = text[:RANK_READ_BYTES]
    return "" if "\x00" in head else head


def _import_paths(source: str, by_module: dict[str, str]) -> list[str]:
    paths = []
    for module in _imported_modules(source[:262144]):
        path = by_module.get(module)
        if path is None:  # as guess_entry: fall back to the top package's module, never its __init__
            head = by_module.get(module.split(".")[0])
            path = head if head is not None and not head.endswith("__init__.py") else None
        if path is not None:
            paths.append(path)
    return paths


_RANK_NEGATION = re.compile(
    r"\b(?:do not|don't|dont|does not|doesn't|must not|should not|shall not|never|without touching"
    r"|without editing|without changing|avoid|leave (?:alone|untouched))\b", re.IGNORECASE)
_RANK_CLAUSE_END = re.compile(r"[.;!?](?=\s)|\n")
_RANK_CODE_SUFFIXES = frozenset({
    ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".mts", ".cts", ".go", ".rs", ".c", ".h",
    ".cc", ".cpp", ".hpp", ".sh", ".java", ".kt", ".cs", ".rb", ".php", ".swift", ".scala", ".lua",
    ".dart", ".ex", ".exs", ".jl", ".pl", ".r", ".vue", ".svelte", ".ps1", ".bat"})
_RANK_WORD_SPAN = re.compile(r"\w(?:[\w.\-]*\w)?")


def _blank_negated_blocks(task: str) -> str:
    """Blank the list under a bare negation heading ("## Do not", "Never:") up to the next blank line/heading."""
    lines = task.split("\n")
    blanking = False
    for index, line in enumerate(lines):
        bare = line.strip().lstrip("#-*> ").rstrip(":. ")
        if blanking and (not line.strip() or line.lstrip().startswith("#")):
            blanking = False
        if blanking:
            lines[index] = " " * len(line)
        elif _RANK_NEGATION.fullmatch(bare) or (
                line.rstrip().endswith(":") and len(bare.split()) <= 4 and _RANK_NEGATION.search(bare)):
            blanking = True
    return "\n".join(lines)


def _strip_negated(task: str) -> str:
    """Task text with every "do not touch ..." clause blanked, so files named only there are not boosted."""
    out = _blank_negated_blocks(task)
    task = out
    for match in reversed(list(_RANK_NEGATION.finditer(task))):
        end = _RANK_CLAUSE_END.search(task, match.end())
        stop = end.start() + 1 if end else len(task)
        out = out[:match.start()] + " " * (stop - match.start()) + out[stop:]
    return out


def _is_code(path: str) -> bool:
    return PurePosixPath(path).suffix.lower() in _RANK_CODE_SUFFIXES


def _name_signal(task: str, product: dict[str, str], by_module: dict[str, str]) -> dict[str, int]:
    """S1: files the task names by path tail, file name, bare module stem or dotted module.

    Returns path -> offset of its first mention (exact paths are handled by the caller). A file
    named this way is what the task is about, so the caller ranks these ahead of scored files.
    """
    lowered = task.lower()
    found: dict[str, int] = {}

    def note(path: str | None, offset: int) -> None:
        if path in product:
            found[path] = min(found.get(path, offset), offset)

    for match in _RANK_DOTTED.finditer(task):
        note(by_module.get(match.group()), match.start())
    names: dict[str, list[str]] = {}
    stems: dict[str, list[str]] = {}
    for path in product:
        name = PurePosixPath(path).name.lower()
        names.setdefault(name, []).append(path)
        if _is_code(path):
            stems.setdefault(PurePosixPath(name).stem, []).append(path)
    for match in _RANK_WORD_SPAN.finditer(lowered):
        word = match.group()
        for table, minimum in ((names, 4), (stems, 8)):
            paths = table.get(word, ())
            if len(word) >= minimum and len(paths) <= 3:
                for path in paths:
                    note(path, match.start())
    return found


def _content_signals(product: dict[str, str], tokens: dict[str, float]) -> tuple[
        dict[str, dict[str, int]], dict[str, set[str]]]:
    """Per path: which task tokens the path contains / the file defines / the file mentions."""
    kinds: dict[str, dict[str, int]] = {}
    seen: dict[str, set[str]] = {}
    if not tokens:
        return kinds, seen
    for path, text in product.items():
        found: dict[str, int] = {}
        head = _readable(text)
        lowered_path = path.lower()
        for token in tokens:
            if token in lowered_path:
                found[token] = found.get(token, 0) | 1
        lowered = head.lower()
        for match in _RANK_DEFINED.finditer(lowered):
            name = match.group(1) or match.group(2)
            if name in tokens:
                found[name] = found.get(name, 0) | 2
        for name in set(_RANK_WORD.findall(lowered)):
            if name in tokens:
                found[name] = found.get(name, 0) | 4
        if found:
            kinds[path] = found
            seen[path] = set(found)
    return kinds, seen


def _rank_scope(task: str, product: dict[str, str], checks: dict[str, str],
                excluded: set[str]) -> list[str]:
    """Product files ranked by relevance to the task; zero-signal files are never returned.

    Files the task names by tail/basename/module lead (in task order). The rest are scored; when the
    task or checks point at code, mention-only hits in non-code files (docs, changelogs, which echo
    every identifier) are ignored and other non-code signals are discounted, so prose cannot swamp
    code. A prose workspace has no code anchors and ranks prose normally.
    """
    task = _strip_negated(task)
    by_module = _module_index(product)
    named = {path: at for path, at in _name_signal(task, product, by_module).items() if path not in excluded}
    scores: dict[str, float] = {}

    def bump(path: str, amount: float) -> None:
        if path in product and path not in excluded and path not in named:
            scores[path] = scores.get(path, 0.0) + amount

    imported = False
    if len(checks) <= AUTO_SCOPE_CHECK_LIMIT:
        first = list(dict.fromkeys(p for check in sorted(checks)
                                   for p in _import_paths(checks[check], by_module)))
        imported = bool(first)
        for path in first:
            bump(path, _RANK_WEIGHT_CHECK)
        for path in dict.fromkeys(n for p in first for n in _import_paths(product[p], by_module)
                                  if n not in first):
            bump(path, _RANK_WEIGHT_HOP)
    tokens = _task_tokens(task)
    kinds, _ = _content_signals(product, tokens)
    code_shaped = imported or any(_is_code(p) for p in named) or any(
        mask & 2 and _is_code(path) for path, found in kinds.items() for mask in found.values())
    total = max(len(product), 1)
    df: dict[str, int] = {}
    for found in kinds.values():
        for name in found:
            df[name] = df.get(name, 0) + 1
    for path, found in kinds.items():
        prose = code_shaped and not _is_code(path)
        for name, mask in found.items():
            if df[name] > RANK_COMMON_FRACTION * total:
                continue
            idf = math.log(1.0 + total / df[name]) * tokens.get(name, 0.4)
            amount = ((_RANK_WEIGHT_PATH if mask & 1 else 0.0) + (_RANK_WEIGHT_DEF if mask & 2 else 0.0)
                      + (_RANK_WEIGHT_GREP if mask & 4 and not prose else 0.0))
            bump(path, amount * idf * (_RANK_PROSE_DISCOUNT if prose else 1.0))
    # Smooth size penalty: a giant file ranks below a small, equally relevant one.
    ranked = [(score / (1.0 + 0.35 * math.log2(1.0 + len(product[path]) / 4096.0)), path)
              for path, score in scores.items() if score > 0]
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return sorted(named, key=lambda path: (named[path], path)) + [path for _, path in ranked]


def auto_scope(task: str, product: dict[str, str], checks: dict[str, str]) -> list[str]:
    """Editable files chosen for an over-limit repository when no --target/--edit was given.

    Product files the task names by exact path come first, in task order. The remaining slots
    (at most AUTO_SCOPE_LIMIT in all) go to the files ranked by relevance (see _rank_scope):
    named file tails/modules, modules the given checks import (plus one import hop), task
    identifiers the file defines or mentions weighted by rarity, all divided by a smooth size
    penalty; ties break by path. Works on any workspace shape (no imports, no tests, binary,
    non-Python): a ranking failure degrades to the named paths only. An empty result means
    the caller must ask for an explicit scope rather than grant the whole product set.
    Deterministic: the same repository and task give the same scope.
    """
    chosen: list[str] = []
    for match in TASK_PATH.finditer(_strip_negated(task)):
        path = match.group().rstrip(".,;:/")
        if path in product and path not in chosen and len(chosen) < AUTO_SCOPE_LIMIT:
            chosen.append(path)
    if len(chosen) >= AUTO_SCOPE_LIMIT or not product:
        return chosen
    try:
        ranked = _rank_scope(task, product, checks, set(chosen))
    except Exception:  # never let a workspace shape we did not anticipate block the run
        _LOGGER.warning("auto_scope ranking failed; using task-named files only", exc_info=True)
        return chosen
    return chosen + ranked[:AUTO_SCOPE_LIMIT - len(chosen)]


# Above this many product files the engine is not handed every file as editable source: the
# frame lists editable paths, and a whole large repo there drowns the state. The rest of the repo
# is still present in the engine's sandbox as read-only context (see _child.py).
DECLARE_ALL_LIMIT = 200

# Where a row's editable scope came from, recorded as row["scope_source"] so a run shows it.
SCOPE_EXPLICIT = "explicit"          # --target and/or --edit given
SCOPE_INFERRED = "inferred"          # over the limit: auto_scope found files from the task/checks
SCOPE_WHOLE_REPO = "whole_repo"      # no file-level limit, including an unparseable task rule
SCOPE_TASK_TEXT = "task_text"        # the task states a file-scope rule ("Change no other file")


def resolve_edit_scope(task: str, product: dict[str, str], *, target: str | None,
                      edits: list[str], steering: dict[str, str]) -> tuple[dict[str, str], bool, str]:
    """Return (editable product files, scoped_edits, scope_source) for a row.

    ``target``/``edits`` are already validated against ``product``. ``--edit`` always scopes; a
    ``--target`` alone scopes only over the limit (small repos keep it as a hint, as before). A
    task's explicit file-scope rule ("Change no other file", "Only edit X") scopes to its named
    files at any size and wins over the size-based fallbacks below. A repo at or below
    DECLARE_ALL_LIMIT with no flags and no task rule stays unscoped. An unparseable restriction
    warns and leaves the task unscoped. Otherwise, over the limit with no flags, auto_scope
    chooses files; if it finds none, the row starts with an empty, scoped discovery authority
    so every product file cannot accidentally become editable.
    """
    return _resolve_edit_scope(task, product, target=target, edits=edits, steering=steering,
                               parsed_scope=_parse_task_scope(task))


def _resolve_edit_scope(task: str, product: dict[str, str], *, target: str | None,
                        edits: list[str], steering: dict[str, str],
                        parsed_scope: _ParsedTaskScope) -> tuple[dict[str, str], bool, str]:
    named = parsed_scope.paths
    large = len(product) > DECLARE_ALL_LIMIT
    if edits or (large and target):
        paths = list(dict.fromkeys(([target] if target else []) + edits))
        if named and any(path not in named for path in paths):
            raise TaskRowError(
                f"explicit --edit/--target paths {paths!r} conflict with task file scope "
                f"{list(named)!r}; remove paths outside the task scope or update --task")
        return {path: product[path] for path in paths}, True, SCOPE_EXPLICIT
    if parsed_scope.degraded:
        return product, False, SCOPE_WHOLE_REPO
    if named:
        return {path: product[path] for path in named if path in product}, True, SCOPE_TASK_TEXT
    if not large:
        return product, False, SCOPE_WHOLE_REPO
    inferred = auto_scope(task, product, steering)
    if inferred:
        return {path: product[path] for path in inferred}, True, SCOPE_INFERRED
    return {}, True, "discovery"


# Opt-in edit scope widening (STATEFRAME_EDIT_SCOPE_WIDEN / --edit-scope widen) admits at most
# this many existing product files beyond a scoped run's declared files. The engine enforces the
# same cap; the host re-checks every widened path before writing the candidate.
EDIT_SCOPE_WIDEN_CAP = 24
_NON_PRODUCT_PARTS = frozenset({"__pycache__", ".pytest_cache", ".git", ".test-tmp", "tests", "test",
                                "probes", "scratch", "tmp", "private", "hidden_tests"})


def widened_scope_paths(row: dict, candidate_paths, baseline, *, hook_paths=()) -> list[str]:
    """Existing product files outside a scoped row's files that edit scope widening may write.

    Host-side check, independent of the engine: the path existed in the repository, is not a
    test or protected file. ``candidate_paths`` is in admission order. A task's file-scope rule
    is a hard limit, so widening is refused entirely for such a row.
    """
    if row.get("scoped_edits") is not True or row.get("task_file_scope"):
        return []
    declared = set(row.get("files") or ())
    excluded = (set(row.get("protected_test_paths") or ())
                | set(row.get("test_file_paths") or ())
                | set(row.get("public_check_paths") or ())
                | set(row.get("public_tests") or ()) | set(hook_paths))
    chosen = []
    for path in dict.fromkeys(candidate_paths):
        if (path in declared or path not in baseline or path in excluded
                or is_test_file(path) or PurePosixPath(path).is_absolute()
                or ".." in PurePosixPath(path).parts):
            continue
        parts = PurePosixPath(path).parts
        name = parts[-1] if parts else ""
        if (not parts or any(part in _NON_PRODUCT_PARTS for part in parts)
                or name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"):
            continue
        chosen.append(path)
    return chosen[:EDIT_SCOPE_WIDEN_CAP]


def repo_relative(path: str) -> str:
    """A repository path as the file map spells it: `./tests/x.py` and `tests//x.py` mean `tests/x.py`."""
    text = path.replace("\\", "/")
    normal = posixpath.normpath(text) if text else text
    if not normal or normal.startswith("/") or normal == ".." or normal.startswith("../"):
        raise TaskRowError(f"path must be inside the repository and relative to its root: {path}")
    return normal


def editable_large_files(work: WorkCopy, row: dict[str, object]) -> set[str]:
    """Large text files a row without an edit scope lets the run change, though it does not inline them."""
    if row.get("scoped_edits") or row.get("scope_source") == "discovery" or row.get("task_file_scope"):
        return set()
    generic = row.get("runner_kind") == "generic"
    mode = GENERIC if generic else PYTEST
    test_roots = ("tests/", "test/", "__tests__/") if generic else ("tests/",)
    closed = {*(row.get("public_tests") or ()), *(row.get("protected_test_paths") or ())}
    return {path for path in work.large_files
            if mode in _SOURCE_MODES.get(Path(path).suffix, "") and path not in closed
            and not is_test_file(path) and not path.startswith(test_roots)}


def build_row(work: WorkCopy, *, task: str, checks: list[str] | None = None,
              target: str | None = None, task_id: str | None = None,
              edit_paths: list[str] | None = None, runner_kind: str = "pytest",
              test_command: tuple[str, ...] = (),
              protected_test_globs: tuple[str, ...] = (),
              protect_tests: str = "all", preserve_utf8_bytes: bool = False,
              scope_context: str = "") -> dict[str, object]:
    if runner_kind == "generic":
        return _build_generic_row(
            work, task=task, checks=checks, target=target, task_id=task_id,
            edit_paths=edit_paths, test_command=test_command,
            protected_test_globs=protected_test_globs, protect_tests=protect_tests,
            preserve_utf8_bytes=preserve_utf8_bytes, scope_context=scope_context)
    if not task.strip():
        raise TaskRowError("--task is empty")
    checks = [repo_relative(path) for path in checks or []]
    target = repo_relative(target) if target else target
    edit_paths = [repo_relative(path) for path in edit_paths or []] or edit_paths
    declared_checks = checks if checks else discover_checks(work.baseline, repo=work.copy)
    missing = [path for path in declared_checks if path not in work.baseline]
    if missing:
        raise TaskRowError("check file(s) not found in the repository: " + ", ".join(missing))
    parsed_scope = _parse_task_scope(task)
    requested = {*(path.strip() for path in edit_paths or ()), *((target.strip(),) if target else ())}
    chosen = {*declared_checks, *requested, *(parsed_scope.paths or ()),
              *(path for path in work.large_files if is_test_file(path))}
    texts = _product_texts(work, PYTEST, requested, chosen, preserve_utf8_bytes=preserve_utf8_bytes,
                           check_files=declared_checks)
    if not declared_checks:
        raise TaskRowError("no test files found; pass --check <path> for at least one pytest file")
    unreadable = [path for path in declared_checks if path not in texts]
    if unreadable:
        raise TaskRowError("check file(s) could not be decoded or read from the working copy: "
                           + ", ".join(unreadable))
    public_tests = {path: texts[path] for path in declared_checks}
    test_files = {path for path in texts if is_test_file(path)}
    if protect_tests == "all":
        locked_tests = original_test_paths(work.copy, work.baseline, checks=declared_checks,
                                           command=test_command)
    elif protect_tests == "task":
        command_tests = set(judging_test_paths(tuple(test_files), test_command, ()))
        # A command without an explicit file can select any test via discovery or -k.
        if test_command and not command_tests:
            command_tests = test_files
        locked_tests = set(declared_checks) | command_tests
    else:
        locked_tests = set()
    all_product = {path: text for path, text in texts.items()
                   if path not in locked_tests
                   and ((path not in public_tests and not path.startswith("tests/"))
                        or (protect_tests != "all" and path in test_files))}
    if target is not None:
        target = target.strip()
        if target not in all_product:
            raise TaskRowError(f"--target {target} is not a product source file in the repository")
    edits = [p.strip() for p in (edit_paths or [])]
    bad = [p for p in edits if p not in all_product]
    if bad:
        raise TaskRowError("--edit file(s) are not product source files in the repository: "
                           + ", ".join(bad))
    steering: dict[str, str] = {}
    if not edits and not target and len(all_product) > DECLARE_ALL_LIMIT:
        # Only explicitly chosen checks steer the scope: discovery lists every test in the repo.
        steered = set(checks or ()) | set(judging_test_paths(tuple(test_files), test_command, ()))
        steering = {path: texts[path] for path in sorted(steered) if path in texts}
    # Scoped rows declare only the scope's files editable; the whole repository is still in the
    # sandbox as context. Other tests stay in the repository copy, not the row.
    product, scoped, scope_source = _resolve_edit_scope(
        task + scope_context, all_product, target=target, edits=edits, steering=steering,
        parsed_scope=parsed_scope)
    named = parsed_scope.paths
    if not scoped:
        # Other tests under tests/ (fixtures, conftest, helpers) stay visible as public test files.
        extra = [path for path in texts if path.startswith("tests/") and path not in public_tests]
        for path in extra:
            public_tests[path] = texts[path]
    entry = target or guess_entry(product, {p: public_tests[p] for p in declared_checks})
    if named:
        entry = _task_scope_entry(entry, named, product, work.baseline,
                                  set(declared_checks) | locked_tests)
    else:
        entry = _implicit_entry(entry, product, task=task, scope_context=scope_context,
                                scoped=scoped)
    if entry is None and scope_source == "discovery":
        entry = ""
    if entry is None:
        raise TaskRowError("could not pick a public starting file; name an output path in --task "
                           "or pass --target for an existing product file")
    new_roots = [entry.split("/", 1)[0]] if entry and entry not in product else []
    # Product roots: each top-level directory, plus each top-level file by name (the engine
    # matches a root either exactly or as a directory prefix; "." would match nothing).
    roots = sorted({*(path.split("/", 1)[0] for path in product), *new_roots})
    digest = hashlib.sha256(task.encode("utf-8")).hexdigest()[:12]
    identifier = task_id or f"task-{digest}"
    first_check = declared_checks[0]
    row = {
        "task_id": identifier,
        "sha": identifier,
        "repo": "build",
        "shape": "multi_file",
        "task_kind": "bug",
        "tier": "USER-REPO",
        "msg": task.strip(),
        "files": {path: {"parent_src": text} for path, text in sorted(product.items())},
        "scoped_edits": scoped,
        "scope_source": scope_source,
        "public_tests": dict(sorted(public_tests.items())),
        "public_check_paths": list(declared_checks),
        "allowed_product_paths": roots,
        "new_file_roots": new_roots,
        "entry": {"fn": "", "path": entry},
        "path": entry,
        "rel": entry,
        "fn": "",
        "test_path": first_check,
        "test_src": public_tests[first_check],
        "test_src_public": True,
        "_skip_db": True,
    }
    if target:
        # Only for choosing what a request shows. "target_path" would declare an output the run may edit.
        row["named_target_path"] = target
    if named:
        row["task_file_scope"] = list(named)
    if protect_tests != "all":
        row.update(protect_tests=protect_tests,
                   test_file_paths=sorted(test_files),
                   protected_test_paths=sorted(locked_tests))
    return row


def _build_generic_row(work: WorkCopy, *, task: str, checks: list[str] | None,
                       target: str | None, task_id: str | None,
                       edit_paths: list[str] | None, test_command: tuple[str, ...],
                       protected_test_globs: tuple[str, ...],
                       protect_tests: str, preserve_utf8_bytes: bool = False,
                       scope_context: str = "") -> dict[str, object]:
    if not task.strip():
        raise TaskRowError("--task is empty")
    patterns = validate_patterns(list(protected_test_globs))
    parsed_scope = _parse_task_scope(task)
    selected_target = repo_relative(target) if target else None
    edits = [repo_relative(path) for path in edit_paths or []]
    requested = {*edits, *((selected_target,) if selected_target else ())}
    chosen = {*(repo_relative(path) for path in checks or ()), *requested, *(parsed_scope.paths or ())}
    declared = [repo_relative(path) for path in checks or []]
    texts = _product_texts(work, GENERIC, requested, chosen, preserve_utf8_bytes=preserve_utf8_bytes,
                           check_files=declared)
    missing = [path for path in declared if path not in work.baseline]
    if missing:
        raise TaskRowError("check file(s) not found in the repository: " + ", ".join(missing))
    all_protected = set(protected_paths(
        tuple(work.baseline), kind="generic", extra_patterns=patterns,
        command=test_command)) | set(declared)
    test_files = {path for path in work.baseline if is_test_file(path)}
    lock_note = None
    judges = check_scripts(test_command, work.baseline) if protect_tests != "off" else CheckScripts()
    if protect_tests == "all":
        protected = all_protected | set(judges.files)
    else:
        protected = all_protected - test_files
        if protect_tests == "task":
            selected = judging_test_paths(tuple(test_files), test_command, ())
            if test_command and not selected:
                protected.update(test_files)
                lock_note = "selector-free task check: all existing test files locked"
            else:
                protected.update(selected)
            protected.update(declared)
            protected.update(judges.files)
    asked = sorted(set(judges.files) & {*requested, *(parsed_scope.paths or ())})
    if asked and (requested & set(asked) or set(parsed_scope.paths or ()) <= protected):
        raise TaskRowError(f"{', '.join(asked)} decides the result of --test-cmd and is locked by "
                           f"--protect-tests {protect_tests}; use --protect-tests off to let the run change it")
    product = {path: text for path, text in texts.items()
               if path not in protected and (protect_tests != "all" or
                   not path.startswith(("tests/", "test/", "__tests__/")))}
    if selected_target is not None and selected_target not in product:
        raise TaskRowError(f"--target {selected_target} is not a product source file in the repository")
    bad = [path for path in edits if path not in product]
    if bad:
        raise TaskRowError("--edit file(s) are not product source files in the repository: "
                           + ", ".join(bad))
    steering: dict[str, str] = {}
    if not edits and not selected_target and len(product) > DECLARE_ALL_LIMIT:
        steered = set(declared) | set(judging_test_paths(tuple(test_files), test_command, ()))
        steering = {path: texts[path] for path in sorted(steered) if path in texts}
    product, scoped, scope_source = _resolve_edit_scope(
        task + scope_context, product, target=selected_target, edits=edits, steering=steering,
        parsed_scope=parsed_scope)
    named = parsed_scope.paths
    source_files = {path: text for path, text in product.items() if path not in test_files}
    candidates = source_files or product
    entry = selected_target or next(
        (path for path in sorted(candidates)
         if is_product_source(path, ENTRY)
         and not path.endswith("/__init__.py")), None)
    entry = entry or guess_entry(candidates, {})
    if named:
        protected_outputs = set(protected_paths(
            named, kind="generic", extra_patterns=patterns, command=test_command))
        entry = _task_scope_entry(entry, named, product, work.baseline,
                                  protected | protected_outputs)
    else:
        entry = _implicit_entry(entry, product, task=task, scope_context=scope_context,
                                scoped=scoped)
    if entry is None and scope_source == "discovery":
        entry = ""
    if entry is None and not product and not named:
        # New work in an empty tree: no starting file exists and none is named, so the entry
        # stays an empty hint and the whole-workspace scope lets the model choose new paths.
        entry = ""
    if entry is None:
        raise TaskRowError("could not pick a starting file; name an output path in --task")
    new_roots = [entry.split("/", 1)[0]] if entry and entry not in product else []
    digest = hashlib.sha256(task.encode("utf-8")).hexdigest()[:12]
    identifier = task_id or f"task-{digest}"
    row = {
        "task_id": identifier, "sha": identifier, "repo": "build",
        "shape": "multi_file", "task_kind": "bug", "tier": "USER-REPO",
        "msg": task.strip(),
        "files": {path: {"parent_src": text} for path, text in sorted(product.items())},
        "scoped_edits": scoped,
        "scope_source": scope_source,
        "public_tests": {},
        **({"declared_check_files": declared} if declared else {}),
        "protected_test_paths": sorted(protected),
        "runner_kind": "generic", "test_command": list(test_command),
        "allowed_product_paths": sorted({*(path.split("/", 1)[0] for path in product),
                                         *new_roots}),
        "new_file_roots": new_roots, "entry": {"fn": "", "path": entry},
        "path": entry, "rel": entry, "fn": "", "_skip_db": True,
    }
    if selected_target:
        row["named_target_path"] = selected_target
    if named:
        row["task_file_scope"] = list(named)
    if protect_tests != "all":
        row["protect_tests"] = protect_tests
        row["test_file_paths"] = sorted(test_files)
    if lock_note:
        row["test_lock_note"] = lock_note
    if judges.unknown and not patterns:
        row["check_lock_note"] = "check file not identified, so not locked: " + "; ".join(judges.unknown)
    return row
