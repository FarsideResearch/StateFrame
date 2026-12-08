"""Read Python import targets from the structure of a public issue."""
from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable
from keyword import iskeyword
from textwrap import dedent

_IDENT = r"[^\W\d]\w*"
_DOTTED = rf"{_IDENT}(?:\.{_IDENT})*"
_SPAN = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")
_QUALIFIED = re.compile(rf"(?<![\w./:@-]){_IDENT}(?:\.{_IDENT})+(?![\w/:(@-]|\.\w)")
_FENCE = re.compile(r"^\s*(?P<marker>`{3,}|~{3,})\s*(?P<language>[\w+-]*)[^\n]*$")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
_ITEM = re.compile(r"^\s*(?:[-+*]|\d+[.)])\s+")
_INTERFACE = (
    r"(?:(?:required\s+)?(?:public\s+)?(?:apis?|interfaces?|exports?|symbols?|names?|"
    r"classes|functions|entry points?)"
    r"|required\s+(?:types?|callables?))"
)
_SECTION = re.compile(
    rf"^{_INTERFACE}(?:\s+(?:from|in|of|for)\s+`?(?P<module>{_DOTTED})`?)?\s*:?\s*$", re.IGNORECASE,
)
_INLINE_LIST = re.compile(
    rf"\b{_INTERFACE}(?:[^.`:;!?\n]{{0,90}}?\b(?:is|are|include|includes)\b|\s*:)", re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")
_SYMBOL = re.compile(rf"(?P<name>{_DOTTED})(?:\([^\n]*\))?$")
_SIGNATURE_HEAD = re.compile(rf"^\s*(?:(?:async\s+)?def|class)\s+({_IDENT})\s*(?:\(|:)")
_LIST_NAME = rf"(?:{_DOTTED}|`{_DOTTED}`)"
_NAME_LIST = re.compile(rf"{_LIST_NAME}(?:\s*(?:,\s*(?:and\s+)?|\band\s+){_LIST_NAME})*")
_LIST_SEPARATOR = re.compile(r"\s*,\s*(?:and\s+)?|\s+and\s+")
_IMPORT_ALIAS = rf"{_IDENT}(?:\s+as\s+{_IDENT})?"
_FROM = re.compile(
    rf"(?<![\w.])from\s+{_DOTTED}\s+import\s+(?:\([^)]*\)|{_IMPORT_ALIAS}"
    rf"(?:\s*,\s*{_IMPORT_ALIAS})*)(?!\w|\.\w)",
)
_EXPORT_NAME = rf"(?:`{_IDENT}`|{_IDENT})"
_EXPORT = re.compile(
    rf"(?:(?:define|implement)\s+`?(?P<defined>{_IDENT})`?\s+in\s+`?"
    rf"(?P<origin>{_DOTTED})`?\s+and\s+)?\b(?:re-?export|export|expose)\s+"
    rf"(?P<names>{_EXPORT_NAME}(?:\s*(?:,\s*(?:and\s+)?|\band\s+){_EXPORT_NAME})*)"
    rf"\s+from\s+`?(?P<module>{_DOTTED})`?(?![\w`]|\.\w)", re.IGNORECASE,
)
_TABLE_NAMES = {"name", "symbol", "export", "function", "class", "interface", "entry point"}
_TABLE_MODULES = {"module", "package", "import path"}
_NEGATED = re.compile(r"\b(?:not|never)\s+(?:(?:use|add|list)\s+)?$", re.IGNORECASE)
_MODULE_PREFIX = re.compile(r"\b(?:submodule|module|package)\s+(?:(?:named|called)\s+)?$", re.I)
_MODULE_SUFFIX = re.compile(r"^\s+(?:submodule|module|package)\b", re.I)


# A dotted token ending in one of these names a file, never a module export.
_FILE_EXTENSIONS = frozenset({
    "py", "pyi", "pyx", "pyc", "md", "markdown", "txt", "rst", "json", "jsonl", "yaml", "yml", "toml", "cfg", "ini",
    "csv", "tsv", "html", "htm", "css", "js", "jsx", "ts", "tsx", "go", "rs", "rb", "java", "c", "h", "cpp", "hpp",
    "sh", "xml", "lock", "log", "sql", "png", "jpg", "jpeg", "gif", "svg", "pdf", "env", "conf",
})


def _file_like(name: str) -> bool:
    return "/" in name or "\\" in name or name.rpartition(".")[2].lower() in _FILE_EXTENSIONS and "." in name


def _identifier(name: str) -> bool:
    return all(part.isidentifier() and not iskeyword(part) for part in name.split("."))


def _masked(text: str) -> str:
    return _SPAN.sub(lambda match: " " * len(match[0]), text)


def _symbol(text: str) -> str | None:
    match = _SYMBOL.fullmatch(text.strip().strip("`"))
    return match["name"] if match and _identifier(match["name"]) else None


def _listed_names(text: str, *, allow_bare: bool = True, allow_signatures: bool = True) -> Iterable[str]:
    """Read a names-only list or the code spans of a labeled inline list."""
    if allow_bare and _NAME_LIST.fullmatch(text.strip()):
        yield from (name.strip("`") for name in _LIST_SEPARATOR.split(text.strip()))
        return
    for match in _SPAN.finditer(text):
        if (allow_signatures or "(" not in match[1]) and (name := _symbol(match[1])):
            yield name


def _python(source: str) -> tuple[ast.stmt, ...]:
    try:
        return tuple(ast.parse(source).body)
    except (SyntaxError, ValueError, RecursionError):
        return ()


def _expression_name(expr: ast.expr) -> str:
    if isinstance(expr, ast.Call):
        expr = expr.func
    parts = []
    while isinstance(expr, ast.Attribute):
        parts.append(expr.attr)
        expr = expr.value
    return ".".join((expr.id, *reversed(parts))) if isinstance(expr, ast.Name) else ""


def _python_names(statements: Iterable[ast.stmt], *, interface: bool = False) -> Iterable[tuple[str, str]]:
    """Yield explicitly qualified imports and the names of stub signatures."""
    for statement in statements:
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                yield alias.name, ""
        elif isinstance(statement, ast.ImportFrom) and statement.module and not statement.level:
            for alias in statement.names:
                yield statement.module, alias.name
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = statement.body
            if interface or (len(body) == 1 and (isinstance(body[0], ast.Pass) or (
                isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and body[0].value.value is Ellipsis
            ))):
                yield "", statement.name
        elif isinstance(statement, ast.Expr):
            name = _expression_name(statement.value)
            if name and (interface or "." in name):
                yield "", name


def _fenced_names(source: str, *, interface: bool) -> Iterable[tuple[str, str]]:
    statements = _python(dedent(source))
    if statements:
        yield from _python_names(statements, interface=interface)
    else:
        # Signature sketches may use declaration syntax without a body, or
        # keyword-only markers in a call-shaped signature.
        for line in dedent(source).splitlines():
            if line != line.lstrip():
                continue
            if match := _SIGNATURE_HEAD.match(line):
                yield "", match[1]
            elif (name := _symbol(line)) and "(" in line:
                yield "", name


def extract_public_exports(
    issue: str,
    module_exists: Callable[[str], bool],
    default_package: Callable[[], str],
    module_has_name: Callable[[str, str], bool],
    planned_modules: Iterable[str] = (),
) -> tuple[tuple[str, str], ...]:
    """Return issue-named imports as (module, binding), with an empty binding for modules."""
    artifacts: dict[tuple[str, str], None] = {}
    planned = frozenset(planned_modules)

    def local(module: str) -> bool:
        return module in planned or module_exists(module)

    def known_package(module: str) -> bool:
        top = module.partition(".")[0]
        return module_exists(top) or any(name == top or name.startswith(top + ".") for name in planned)

    def add(module: str, symbol: str) -> None:
        if (module and _identifier(module) and (not symbol or (_identifier(symbol) and "." not in symbol))
                and known_package(module)):
            artifacts[module, symbol] = None

    def listed(name: str, module: str | None, *, allow_export: bool = True) -> None:
        parent, _, symbol = name.rpartition(".")
        if _file_like(name):
            return
        if parent:
            if local(name):
                add(name, "")
                return
            if not allow_export:
                return
            # A class member is not a module export.
            owner_module, _, owner = parent.rpartition(".")
            if not (owner_module and not local(parent) and module_has_name(owner_module, owner)):
                add(parent, symbol)
        elif module is not None:
            add(module or default_package(), symbol)

    def prose(text: str, module: str | None) -> None:
        masked = _masked(text)

        def negated(start: int) -> bool:
            return bool(_NEGATED.search(masked[max(0, start - 40):start]))

        def reference(name: str, start: int, end: int, *, quoted: bool) -> None:
            if _file_like(name):
                return
            prefix = _MODULE_PREFIX.search(masked, 0, start)
            if negated(prefix.start() if prefix else start):
                return
            if "." in name and (prefix or _MODULE_SUFFIX.match(masked, end)):
                add(name, "")
            else:
                listed(name, None, allow_export=quoted)

        for match in _SPAN.finditer(text):
            if name := _symbol(match[1]):
                reference(name, match.start(), match.end(), quoted=True)
            elif not negated(match.start()) and match[1].startswith("import "):
                for origin, name in _python_names(_python(match[1])):
                    if origin and not name:
                        add(origin, "")
        for match in _QUALIFIED.finditer(masked):
            reference(match[0], match.start(), match.end(), quoted=False)
        for match in _FROM.finditer(text.replace("`", " ")):
            if not negated(match.start()):
                for origin, name in _python_names(_python(match[0])):
                    add(origin, name)
        for match in _EXPORT.finditer(text):
            if negated(match.start()):
                continue
            for name in _LIST_SEPARATOR.split(match["names"]):
                name = name.strip("`")
                if name == "it" and match["defined"]:
                    name = match["defined"]
                    add(match["origin"], name)
                elif name == "it":
                    continue
                add(match["module"], name)
        for match in _INLINE_LIST.finditer(masked):
            if negated(match.start()):
                continue
            tail = text[match.end():]
            # The list ends with its sentence, including when wrapped in Markdown.
            end = _SENTENCE_END.search(_masked(tail))
            for group in tail[:end.start() if end else len(tail)].split(";"):
                # An unqualified inline signature can describe a callable in
                # any module. A package export needs a listing or module scope.
                names = tuple(_listed_names(
                    group, allow_bare=match[0].endswith(":"), allow_signatures=module is not None,
                ))
                # A member list introduced by Owner.member describes that owner.
                if names and "." in names[0] and not known_package(names[0]):
                    continue
                for name in names:
                    listed(name, module or "")

    lines = iter(issue.splitlines())
    section: str | None = None
    paragraph: list[str] = []
    columns: tuple[int, int | None] | None = None
    for raw in lines:
        line = raw.strip()
        heading = _HEADING.match(raw)
        label = _SECTION.fullmatch(line.strip("*")) if line.endswith((":", "**")) else None
        fence = _FENCE.match(raw)
        item = _ITEM.match(raw) if section is not None else None
        table = "|" in _masked(line)
        section_name = _symbol(line) if section is not None else None
        if paragraph and (not line or heading or label or fence or item or table or section_name):
            prose(" ".join(paragraph), section)
            paragraph.clear()
        if not table:
            columns = None
        if heading or label:
            match = _SECTION.fullmatch(heading[1].strip("*")) if heading else label
            section = (match["module"] or "") if match else None
        elif fence:
            marker = fence["marker"]
            code = []
            for code_line in lines:
                closing = code_line.strip()
                if closing.startswith(marker) and not closing.strip(marker[0]):
                    break
                code.append(code_line)
            else:
                break
            if fence["language"].lower() in {"", "py", "python", "python3"}:
                for module, name in _fenced_names("\n".join(code), interface=section is not None):
                    if module:
                        add(module, name)
                    else:
                        listed(name, section if section is not None else "")
        elif item:
            entry = raw[item.end():]
            cell = re.split(r"\s*:\s+|\s+[-–—]\s+", entry, maxsplit=1)[0]
            if name := _symbol(cell):
                listed(name, section)
            elif _NAME_LIST.fullmatch(cell):
                for name in _listed_names(cell):
                    listed(name, section)
            prose(entry, section)
        elif table:
            cells = line.strip("|").split("|")
            headings = [cell.strip(" *`").lower() for cell in cells]
            if columns is None:
                name_column = next((i for i, cell in enumerate(headings) if cell in _TABLE_NAMES), None)
                if name_column is not None:
                    module_column = next((i for i, cell in enumerate(headings) if cell in _TABLE_MODULES), None)
                    columns = name_column, module_column
            else:
                name_column, module_column = columns
                if name_column < len(cells) and (name := _symbol(cells[name_column])):
                    module = section or ""
                    if module_column is not None and module_column < len(cells):
                        module = cells[module_column].strip(" `")
                    listed(name, module)
        elif section_name:
            listed(section_name, section)
        elif line:
            paragraph.append(line)
    if paragraph:
        prose(" ".join(paragraph), section)
    return tuple(artifacts)
