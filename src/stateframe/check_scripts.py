"""Find the repository files that decide the result of a declared check command.

The command is read the way it is executed: wrappers hand over to the command they start, an
interpreter runs its first operand after its options, and a shell string is a list of commands.
Whatever cannot be followed is reported, so that nobody assumes it is protected.
"""
from __future__ import annotations

import fnmatch
import posixpath
import re
import shlex
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*", re.DOTALL)
_JOINERS = frozenset({"&&", "||", ";", "|", "&"})
_PUNCTUATION = ";&|()<>\n"
_NOTE_CHARS = 120
_NAMES_SHOWN = 5


@dataclass(frozen=True, slots=True)
class CheckScripts:
    files: tuple[str, ...] = ()    # existing repository files that judge the work
    unknown: tuple[str, ...] = ()  # parts of the command whose judging file was not found


@dataclass(frozen=True, slots=True)
class _Program:
    """Options that take a separate value, and what the first operand means."""
    values: frozenset[str] = frozenset()
    inline: frozenset[str] = frozenset()   # the program text is an argument
    module: frozenset[str] = frozenset()   # the value is a module name
    loads: frozenset[str] = frozenset()    # the value is a file or module that runs first
    chdir: frozenset[str] = frozenset()
    suffixes: tuple[str, ...] = ("",)      # how an operand without its suffix is completed
    skip: int = 0                          # operands before a wrapper's inner command


def _names(text: str) -> frozenset[str]:
    return frozenset(text.split())


_JS_SUFFIXES = ("", ".js", ".cjs", ".mjs", ".ts", "/index.js", "/index.mjs", "/index.ts")
_NODE = _Program(
    values=_names("-r --require --import --loader --experimental-loader -C --conditions --env-file "
                  "--env-file-if-exists --input-type --max-old-space-size --stack-trace-limit "
                  "--unhandled-rejections --title --redirect-warnings --disable-warning "
                  "--diagnostic-dir --icu-data-dir --openssl-config --test-concurrency "
                  "--test-global-setup --test-name-pattern --test-skip-pattern --test-reporter "
                  "--test-reporter-destination --test-shard --test-timeout --tsconfig -P --project"),
    inline=_names("-e --eval -p --print"),
    loads=_names("-r --require --import --loader --experimental-loader --test-global-setup"),
    suffixes=_JS_SUFFIXES)
_SHELL = _Program(values=_names("-o -O --rcfile --init-file"))
_INTERPRETERS = {
    "python": _Program(values=_names("-W -X --check-hash-based-pycs"), inline=_names("-c"),
                       module=_names("-m"), suffixes=("", "/__main__.py")),
    "coverage": _Program(values=_names("--source --source-pkgs --include --omit --rcfile --context "
                                       "--concurrency --data-file"),
                         module=_names("-m --module"), suffixes=("", "/__main__.py")),
    "node": _NODE, "tsx": _NODE, "ts-node": _NODE, "bun": _NODE,
    "deno": _Program(values=_names("-c --config --import-map --lock --location --seed"),
                     suffixes=_JS_SUFFIXES),
    "ruby": _Program(values=_names("-I -r -C -E"), inline=_names("-e"), loads=_names("-r")),
    "perl": _Program(values=_names("-I -M -m"), inline=_names("-e -E")),
    "php": _Program(values=_names("-c -d -z"), inline=_names("-r")),
    **{name: _Program(inline=_names("-e --eval -E"))
       for name in ("rscript", "lua", "luajit", "julia", "elixir", "groovy", "fish")},
}
_SHELLS = _names("sh bash dash zsh ksh ash")
_WRAPPERS = {
    "env": _Program(values=_names("-u --unset -C --chdir -S --split-string"), chdir=_names("-C --chdir")),
    "timeout": _Program(values=_names("-k --kill-after -s --signal"), skip=1),
    "nice": _Program(values=_names("-n --adjustment")),
    "ionice": _Program(values=_names("-c --class -n --classdata")),
    "stdbuf": _Program(values=_names("-i --input -o --output -e --error")),
    "xvfb-run": _Program(values=_names("-e --error-file -f --auth-file -n --server-num "
                                       "-s --server-args -p --xauth-protocol -w --wait")),
    "sudo": _Program(values=_names("-u --user -g --group -D --chdir"), chdir=_names("-D --chdir")),
    "npx": _Program(values=_names("-p --package -c --call -w --workspace")),
    **{name: _Program() for name in ("nohup", "setsid", "time", "command", "exec", "bunx")},
}
_UV_VALUES = _names(
    "--with --with-editable --with-requirements --extra --no-extra --group --no-group --only-group "
    "-p --python --project --directory --env-file --index --default-index -i --index-url "
    "--extra-index-url -f --find-links --package --cache-dir --color --config-file --link-mode "
    "--resolution --prerelease --exclude-newer -P --upgrade-package --reinstall-package "
    "--refresh-package --python-preference")
# Tools that start another command only through one of their subcommands.
_RUN_TOOLS = {
    "uv": (_names("run"), _Program(values=_UV_VALUES, module=_names("-m --module"),
                                   chdir=_names("--directory"))),
    "poetry": (_names("run"), _Program(values=_names("-C --directory -P --project"),
                                       chdir=_names("-C --directory"))),
    "pdm": (_names("run"), _Program(values=_names("-p --project"))),
    "conda": (_names("run"), _Program(values=_names("-n --name -p --prefix --cwd"), chdir=_names("--cwd"))),
    "pnpm": (_names("exec dlx"), _Program(values=_names("-C --dir -F --filter --package"),
                                          chdir=_names("-C --dir"))),
    "npm": (_names("exec x"), _Program(values=_names("-p --package -c --call -w --workspace --prefix"))),
    "yarn": (_names("exec dlx"), _Program(values=_names("--cwd -p --package"), chdir=_names("--cwd"))),
    **{name: (_names("run"), _Program()) for name in ("pipenv", "hatch", "rye", "pixi")},
    "bundle": (_names("exec"), _Program()),
}
_TEST_RUNNERS = _names("pytest py.test jest vitest mocha ava bats rspec phpunit playwright")
# Runner options whose value names product files, not tests.
_PRODUCT_OPTIONS = _names("--cov --ignore --findRelatedTests --collectCoverageFrom --rootdir --root")
# Compilers and build checks: the tool judges, and its operands are the product.
_BUILD_MODULES = _names("compileall py_compile")
_BUILD_COMMANDS = {"go": _names("build vet"), "cargo": _names("build check clippy"),
                   "deno": _names("check lint")}
_QUIET_BUILTINS = _names(": true false echo printf set export unset test [ [[ exit return ulimit umask "
                         "shopt trap wait mkdir rm touch sleep pwd fi done esac } ]] for case select function")
_KEYWORDS = _names("if then elif else while until do ! {")


def _program(token: str) -> str:
    name = posixpath.basename(token).lower()
    name = re.sub(r"\.(?:exe|cmd)$", "", name)
    return re.sub(r"^(?:python|pypy)\d*(?:\.\d+)*$", "python", name)


def _scan(args: Sequence[str], values: frozenset[str], terminal: frozenset[str] = frozenset(),
          signs: tuple[str, ...] = ("-",)) -> tuple[list[tuple[str, str]], list[str]]:
    """Split leading options from operands; a terminal option takes a value and ends the options."""
    found: list[tuple[str, str]] = []
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            return found, list(args[index + 1:])
        if len(arg) < 2 or not arg.startswith(signs):
            break
        index += 1
        if arg.startswith("--"):
            keys = [arg.partition("=")]
        else:
            keys = [("-" + arg[at], "", arg[at + 1:]) for at in range(1, len(arg))]
        for key, equals, attached in keys:
            takes = key in values or key in terminal
            value = attached if takes or equals else ""
            if takes and not equals and not value:
                value = args[index] if index < len(args) else ""
                index += 1
            found.append((key, value))
            if key in terminal:
                return found, list(args[index:])
            if takes:
                break
    return found, list(args[index:])


class _Reader:
    def __init__(self, paths: Iterable[str]) -> None:
        self.paths = frozenset(paths)
        self.files: set[str] = set()
        self.unknown: list[str] = []

    def not_found(self, argv: Sequence[str], reason: str) -> None:
        text = " ".join(shlex.join(argv).split()).encode("utf-8", "backslashreplace").decode("utf-8")
        text = text if len(text) <= _NOTE_CHARS else text[:_NOTE_CHARS - 3] + "..."
        note = f"`{text}`: {reason}"
        if note not in self.unknown:
            self.unknown.append(note)

    def locate(self, token: str, cwd: str | None, suffixes: tuple[str, ...] = ("",)) -> str | None:
        """The repository path a token names from ``cwd``; None outside the run's copy."""
        if cwd is None or not token or token.startswith(("/", "~")):
            return None
        path = posixpath.normpath(posixpath.join(cwd, token))
        return next((path + suffix for suffix in suffixes if path + suffix in self.paths), None)

    def add(self, token: str, cwd: str | None, suffixes: tuple[str, ...] = ("",)) -> bool:
        path = self.locate(token, cwd, suffixes)
        if path is not None:
            self.files.add(path)
        return path is not None

    def under(self, directory: str, cwd: str | None) -> list[str]:
        if cwd is None or directory.startswith(("/", "~")):
            return []
        base = posixpath.normpath(posixpath.join(cwd, directory))
        return sorted(self.paths if base == "." else
                      (path for path in self.paths if path.startswith(base + "/")))

    def simple(self, argv: Sequence[str], cwd: str | None, roots: tuple[str, ...] = ()) -> None:
        """Follow one command; ``roots`` are its PYTHONPATH entries."""
        argv = list(argv)
        while argv and _ASSIGNMENT.fullmatch(argv[0]):
            name, _, value = argv.pop(0).partition("=")
            if name == "PYTHONPATH":
                roots = tuple(part or "." for part in value.split(":"))
        if not argv:
            return
        name, args = _program(argv[0]), argv[1:]
        known = (name in _SHELLS or name in _INTERPRETERS or name in _WRAPPERS or name in _RUN_TOOLS
                 or name in _TEST_RUNNERS or name in _QUIET_BUILTINS)
        if ("/" in argv[0] or not known) and self.add(argv[0], cwd):
            return
        if name in _SHELLS:
            self.shell(argv, args, cwd)
        elif name in _BUILD_COMMANDS and args[:1] and args[0] in _BUILD_COMMANDS[name]:
            return
        elif name in _TEST_RUNNERS or (name in {"go", "cargo", "deno", "bun"} and args[:1] == ["test"]):
            self.runner(argv, args, cwd)
        elif name == "go" and args[:1] == ["run"]:
            target = next((arg for arg in args[1:] if not arg.startswith("-")), "")
            sources = [path for path in self.under(target, cwd) if path.endswith(".go")] if target else []
            self.files.update(sources)
            if not self.add(target, cwd) and not sources:
                self.not_found(argv, "no file in this repository matches it")
        elif name in _WRAPPERS or name in _RUN_TOOLS:
            self.wrapper(name, argv, args, cwd, roots)
        elif name in _INTERPRETERS:
            self.interpreter(name, argv, args, cwd, roots)
        elif name in {"source", "."}:
            if not self.add(args[0] if args else "", cwd):
                self.not_found(argv, "no file in this repository matches it")
        elif name not in _QUIET_BUILTINS:
            self.not_found(argv, "make starts other commands, which are not followed" if name in {"make", "gmake"}
                           else "this program is not a file in the repository, and what it reads is not known")

    def wrapper(self, name: str, argv: list[str], args: list[str], cwd: str | None,
                roots: tuple[str, ...]) -> None:
        if name in _RUN_TOOLS:
            starts, program = _RUN_TOOLS[name]
            before, args = _scan(args, program.values)
            if not args or args[0] not in starts:
                reason = ("it runs a package script, and the files that script starts are not followed"
                          if name in {"npm", "pnpm", "yarn"} else "this subcommand is not followed")
                self.not_found(argv, reason)
                return
            args = args[1:]
        else:
            before, program = [], _WRAPPERS[name]
        options, inner = _scan(args, program.values, program.module)
        for key, value in (*before, *options):
            if key in program.chdir:
                cwd = None if cwd is None or value.startswith(("/", "~")) else posixpath.join(cwd, value)
            elif key in {"-S", "--split-string"}:
                inner = [*shlex.split(value), *inner]
            elif key in {"-c", "--call"} and name in {"npx", "npm"}:
                self.commands(value, cwd)
                return
            elif key in program.module:
                self.module(value, argv, inner, cwd, roots)
                return
        inner = inner[program.skip:]
        if inner:
            self.simple(inner, cwd, roots)
        else:
            self.not_found(argv, "it starts no command")

    def interpreter(self, name: str, argv: list[str], args: list[str], cwd: str | None,
                    roots: tuple[str, ...]) -> None:
        program = _INTERPRETERS[name]
        if name in {"coverage", "deno", "bun"}:
            if args[:1] == ["run"]:
                args = args[1:]
            elif name != "bun":
                self.not_found(argv, "this subcommand is not followed")
                return
        options, operands = _scan(args, program.values, program.inline | program.module)
        keys = {key for key, _ in options}
        for key, value in options:
            if key in program.loads:
                self.add(value, cwd, program.suffixes)
        module = next((value for key, value in options if key in program.module), None)
        if module is not None:
            self.module(module, argv, operands, cwd, roots)
        elif name == "node" and keys & {"--check", "-c"}:
            return  # a syntax check: Node judges and the operand is the product
        elif name == "node" and "--test" in keys:
            self.runner(argv, operands, cwd)
        elif keys & program.inline:
            self.not_found(argv, "it runs code from the command line, and files that code loads are not followed")
        elif not operands or operands[0] == "-":
            self.not_found(argv, "it reads its program from standard input")
        elif not self.add(operands[0], cwd, program.suffixes):
            self.not_found(argv, f"{operands[0]} is not a file in the starting repository copy")

    def module(self, name: str, argv: list[str], args: list[str], cwd: str | None,
               roots: tuple[str, ...]) -> None:
        if self.add_module(name, cwd, roots):
            return
        if name == "unittest":
            self.unittest(argv, args, cwd, roots)
        elif name in _TEST_RUNNERS:
            self.runner(argv, args, cwd)
        elif name == "coverage":
            self.interpreter(name, argv, args, cwd, roots)
        elif name not in _BUILD_MODULES:
            self.not_found(argv, f"module {name} is not in this repository")

    def add_module(self, name: str, cwd: str | None, roots: tuple[str, ...]) -> bool:
        relative = name.replace(".", "/")
        return any(self.add(posixpath.join(root, relative), cwd, (".py", "/__main__.py"))
                   for root in (".", *roots, "src"))

    def unittest(self, argv: list[str], args: list[str], cwd: str | None, roots: tuple[str, ...]) -> None:
        discover = args[:1] == ["discover"]
        options, operands = _scan(args[1:] if discover else args,
                                  _names("-s --start-directory -p --pattern -t --top-level-directory -k"))
        found = False
        if discover or not operands:
            named = dict(options)
            start = named.get("-s") or named.get("--start-directory") or (operands or ["."])[0]
            pattern = named.get("-p") or named.get("--pattern") or (operands[1:2] or ["test*.py"])[0]
            matches = [path for path in self.under(start, cwd)
                       if fnmatch.fnmatchcase(posixpath.basename(path), pattern)]
            self.files.update(matches)
            found = bool(matches)
        for operand in () if discover else operands:
            parts = operand.split(".")
            found = self.add(operand, cwd) or any(
                self.add_module(".".join(parts[:end]), cwd, roots)
                for end in range(len(parts), 0, -1)) or found
        if not found:
            self.not_found(argv, "no test file in this repository matches it")

    def runner(self, argv: list[str], args: list[str], cwd: str | None) -> None:
        """A test runner's named files; without names its test files are covered by their patterns."""
        from .test_runners import is_test_file

        named = [arg for index, arg in enumerate(args) if not arg.startswith("-")
                 and not (index and args[index - 1] in _PRODUCT_OPTIONS)]
        files = [arg for arg in named if self.add(arg.split("::", 1)[0], cwd)]
        inside = [paths for arg in named if (paths := self.under(arg, cwd))]
        searched = [path for paths in inside for path in paths] if inside else self.paths
        if not files and not any(map(is_test_file, searched)):
            self.not_found(argv, "no test file in this repository matches it")

    def shell(self, argv: list[str], args: list[str], cwd: str | None) -> None:
        options, operands = _scan(args, _SHELL.values, signs=("-", "+"))
        keys = {key for key, _ in options}
        for key, value in options:
            if key in {"--rcfile", "--init-file"}:
                self.add(value, cwd)
        if "-c" in keys and operands:
            self.commands(operands[0], cwd)
        elif "-s" in keys or not operands:
            self.not_found(argv, "it reads its program from standard input")
        elif not self.add(operands[0], cwd):
            self.not_found(argv, f"{operands[0]} is not a file in the starting repository copy")

    def commands(self, text: str, cwd: str | None) -> None:
        """Follow every command in a shell string, including ``cd`` between them."""
        lexer = shlex.shlex(text.replace("\\\n", " "), posix=True, punctuation_chars=_PUNCTUATION)
        lexer.whitespace, lexer.whitespace_split, lexer.commenters = " \t\r", True, ""
        try:
            tokens = list(lexer)
        except ValueError:
            self.not_found([text], "its quoting could not be read")
            return
        outer: list[str | None] = []
        current: list[str] = []
        redirect = False
        for token in (*tokens, ";"):
            if not token or token.strip(_PUNCTUATION):
                if not redirect:
                    current.append(token)
                redirect = False
                continue
            redirect = bool(set(token) & set("<>"))
            if redirect:
                continue
            while current and current[0] in _KEYWORDS:
                current.pop(0)
            if current[:1] == ["cd"]:
                target = current[1] if len(current) == 2 else "~"
                cwd = (None if cwd is None or target.startswith(("/", "~", "-")) or "$" in target
                       else posixpath.join(cwd, target))
            elif current[:1] == ["eval"]:
                self.commands(" ".join(current[1:]), cwd)
            elif current:
                self.simple(current, cwd)
            current = []
            for mark in token:
                if mark == "(":
                    outer.append(cwd)
                elif mark == ")" and outer:
                    cwd = outer.pop()


def check_scripts(command: Sequence[str], paths: Iterable[str]) -> CheckScripts:
    """Resolve a parsed check command against the files present when the run starts."""
    if not command:
        return CheckScripts()
    reader = _Reader(paths)
    ends = [index for index, token in enumerate(command) if index + 1 < len(command) and (
        token in _JOINERS or (token.endswith(";") and not re.search(r"\s", token)))]
    start = 0
    for end in (*ends, len(command)):
        part = [token.removesuffix(";") for token in command[start:end + 1] if token not in _JOINERS]
        part = part if end in ends else list(command[start:])
        try:
            reader.simple(part, ".")
        except Exception as error:  # noqa: BLE001 - reading the command must never stop a run
            # For example unbalanced quotes in `env -S`, or wrappers nested past the recursion limit.
            reader.not_found(part, f"the command could not be read ({type(error).__name__})")
        start = end + 1
    if ends:
        reader.not_found(command, "no shell runs this command, so the parts after && or ; are only arguments "
                                  "of the first program; use sh -c '...' to run them all")
    return CheckScripts(tuple(sorted(reader.files)), tuple(reader.unknown))


def check_script_lines(found: CheckScripts, task: str, *, globs: Sequence[str] = ()) -> list[str]:
    """What the user is told at the start about the locked and the unidentified check files."""
    lines = []
    if found.files:
        more = f" and {len(found.files) - _NAMES_SHOWN} more" if len(found.files) > _NAMES_SHOWN else ""
        lines.append(f"check file locked: {', '.join(found.files[:_NAMES_SHOWN])}{more} "
                     "(files it loads are not locked by this)")
    named = [path for path in found.files if _mentions(task, path)]
    if named:
        lines.append(f"warning: the task names {', '.join(named)}, which stays locked because it decides the "
                     "check result; use --protect-tests off to let the run change it")
    if found.unknown:
        covered = (f"only the usual test files and those matching {', '.join(globs)} are locked" if globs else
                   "it is NOT locked and the run can change it; lock it with --protected-test-glob PATH")
        lines.append(f"warning: the file that decides the check result was not identified, so {covered}")
        lines.extend(f"  {note}" for note in found.unknown)
    return lines


def _mentions(task: str, path: str) -> bool:
    names = "|".join(re.escape(name) for name in (path, posixpath.basename(path)))
    return re.search(rf"(?<![\w-])(?:{names})(?![\w-])", task) is not None
