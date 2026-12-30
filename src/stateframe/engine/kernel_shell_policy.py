"""Small shell admission grammar; the execution capability is the boundary."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re
import shlex
from typing import Mapping

from kernel_tool_settings import ToolSettings


INSPECTION_PROGRAMS = frozenset("""ls cat head tail wc du df stat file tree pwd uname
whoami id date env printenv which ps uptime grep rg find sort uniq cut tr awk sed
diff cmp jq column comm paste basename dirname realpath sha256sum shasum md5sum
base64 xxd hexdump""".split())
DENIED_PROGRAMS = frozenset({"sudo", "doas", "su", "ssh", "scp", "git"})
_SEPARATORS = frozenset({";", "&&", "||", "|", "&", "\n"})
_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")


class ShellPolicyRefused(ValueError):
    def __init__(self, code: str, reason: str):
        self.code = code
        super().__init__(reason)

    def reply(self) -> str:
        return f"REFUSED {self.code}: {self}"


@dataclass(frozen=True)
class ShellAdmission:
    programs: tuple[str, ...]
    requires_confirmation: bool
    workspace_writable: bool
    network: str


def _segments(command: str) -> list[list[str]]:
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>()\n")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    segments: list[list[str]] = [[]]
    try:
        for token in lexer:
            if token in _SEPARATORS or token == "\n":
                if segments[-1]:
                    segments.append([])
            else:
                segments[-1].append(token)
    except ValueError as error:
        raise ShellPolicyRefused("DENIED_PROGRAM", f"invalid shell quoting: {error}") from error
    return [segment for segment in segments if segment]


# A command that only runs tests is one of these runners or test targets. `cd` into the project may
# stand before it, and one of the readers below may shorten its output.
_TEST_RUNNERS = frozenset({
    "pytest", "py.test", "nose2", "jest", "vitest", "mocha", "ava", "rspec", "phpunit", "ctest", "behave",
})
_TEST_MODULES = frozenset({"pytest", "unittest", "nose2", "behave"})
_TEST_SUBCOMMANDS = {
    "go": "test", "cargo": "test", "dotnet": "test", "mvn": "test", "gradle": "test", "gradlew": "test",
    "deno": "test", "bun": "test", "swift": "test", "mix": "test",
}
_SCRIPT_TARGETS = (("npm", "test"), ("npm", "run", "test"), ("yarn", "test"), ("pnpm", "test"), ("make", "test"))
_OUTPUT_READERS = frozenset({"tail", "head", "grep", "cat", "wc"})
_LAUNCHERS = (("uv", "run"), ("poetry", "run"), ("pipenv", "run"), ("pdm", "run"), ("hatch", "run"),
              ("bundle", "exec"), ("npx",))
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*", re.DOTALL)


def _program(word: str) -> str:
    """The name of a program found on PATH or in a bin folder; another path may be a project script."""
    folder, _, name = word.rpartition("/")
    return name if not folder or folder.endswith(("/bin", "/.bin")) or folder in {"bin", ".bin"} else word


def _inside(folder: str, root: Path | None) -> bool:
    """Whether ``cd folder`` stays in the project. A name the shell would expand is not judged."""
    if not folder or folder.startswith("-") or re.search(r"[$~*?\[{]", folder):
        return False
    if root is None:
        return not folder.startswith("/") and ".." not in folder.split("/")
    try:
        return (root / folder).resolve().is_relative_to(root.resolve())
    except (OSError, RuntimeError, ValueError):
        return False


def only_runs_tests(command: str, root: Path | None = None) -> bool:
    """Whether a command line runs tests with a known runner or test target and does nothing else.

    It decides how the side effects of the run are handled, never what a command may do. In doubt it
    says no: a second command, another pipe, an output file, a script by path.
    """
    command = re.sub(r"\s2>&1(?=\s|$)", " ", command.strip())
    if re.search(r"[`\n]|\$\(", command):
        return False
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>()")
    lexer.whitespace_split, lexer.commenters = True, ""
    try:
        words = list(lexer)
    except ValueError:
        return False
    if words[:1] == ["cd"] and words[2:3] == ["&&"]:
        if not _inside(words[1], root):
            return False
        words = words[3:]
    if "|" in words:
        cut = words.index("|")
        words, reader = words[:cut], words[cut + 1:]
        if not reader or reader[0] not in _OUTPUT_READERS or _has_operator(reader):
            return False
    return not _has_operator(words) and _is_test_run(words)


def _has_operator(words: list[str]) -> bool:
    return any(word and not word.strip(";&|<>()") for word in words)


def _is_test_run(words: list[str]) -> bool:
    while words and _ASSIGNMENT.fullmatch(words[0]):
        words.pop(0)
    if words[:1] == ["timeout"] and len(words) > 1 and re.fullmatch(r"[0-9.]+[smh]?", words[1]):
        words = words[2:]
    for launcher in _LAUNCHERS:
        if tuple(words[:len(launcher)]) == launcher:
            words = words[len(launcher):]
            break
    if not words:
        return False
    for target in _SCRIPT_TARGETS:
        if tuple(words[:len(target)]) == target:
            # Another word after `make test` is one more target.
            return target[0] != "make" or all(
                word.startswith("-") or _ASSIGNMENT.fullmatch(word) for word in words[2:])
    program, arguments = _program(words[0]), words[1:]
    if re.fullmatch(r"python[0-9.]*", program):
        while arguments and arguments[0] in {"-B", "-u", "-I", "-s", "-E"}:
            arguments.pop(0)
        return (len(arguments) > 1 and (arguments[0] == "-m" and arguments[1] in _TEST_MODULES
                                        or arguments[:2] == ["manage.py", "test"]))
    if program in _TEST_RUNNERS:
        return True
    if words[0] == "./gradlew":
        program = "gradlew"
    return bool(arguments) and _TEST_SUBCOMMANDS.get(program) == arguments[0]


def _readonly(command: str, segments: list[list[str]]) -> None:
    def refuse(reason: str) -> None:
        raise ShellPolicyRefused("READ_ONLY_POLICY", reason)

    # Reject expansion/control syntax instead of pretending to parse POSIX shell.
    # Quoted occurrences are conservatively refused too.
    if any(char in command for char in "$`(){}") or "\\\n" in command:
        refuse("expansion, grouping and continuation are not inspection syntax")
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>()\n")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    tokens = list(lexer)
    for index, token in enumerate(tokens):
        if token in {"|", "&&", ";", "\n"}:
            continue
        if token and all(char in ";&|<>()\n" for char in token):
            if token == ">" and index + 1 < len(tokens) and tokens[index + 1] == "/dev/null":
                continue
            refuse("only inspection pipelines, &&, ; and redirection to /dev/null are allowed")
    for segment in segments:
        program = segment[0]
        name = PurePosixPath(program).name
        if name not in INSPECTION_PROGRAMS or ("/" in program and
                program not in {f"/bin/{name}", f"/usr/bin/{name}"}):
            refuse(f"{program!r} is not an inspection program")
        args = segment[1:]
        if name == "find" and any(arg in {"-exec", "-execdir", "-ok", "-okdir", "-delete",
                                          "-fprint", "-fprint0", "-fprintf", "-fls"} for arg in args):
            refuse("find execution and file-writing actions are not allowed")
        if name == "env" and any(arg not in {"-0", "--null", "-", "--"} for arg in args):
            refuse("env may print the environment, not execute or assign a command")
        if name == "sort" and any(arg.startswith(("--output", "-o", "--compress-program")) for arg in args):
            refuse("sort output files and subprocess options are not allowed")
        if name == "awk" and any(re.search(r"\bsystem\b|\bgetline\b|[|>@]", arg)
                                 or arg.startswith(("-f", "--file", "-E", "--exec")) for arg in args):
            refuse("awk execution and file I/O are not allowed")
        if name == "sed":
            # Inspection address ranges and plain substitutions only. Script files
            # and sed's e/r/w commands can invoke programs or bypass the grammar.
            scripts = [arg for arg in args if arg not in {"-n", "-E", "-e", "--"}]
            if not scripts or not re.fullmatch(r"(?:\d+(?:,\d+)?[pdq]|s/[^/\n]*/[^/\n]*/[gp]*)",
                                               scripts[0]):
                refuse("sed requires an inspection address or substitution without execution flags")
            if any(arg.startswith(("-i", "--in-place", "-f", "--file")) for arg in args):
                refuse("sed in-place and script-file options are not allowed")
            script_index = args.index(scripts[0])
            if any(arg.startswith("-") and arg != "-" for arg in args[script_index + 1:]):
                refuse("sed additional scripts and options after the script are not allowed")
        if name == "rg" and any(arg.startswith(("--pre", "--hostname-bin")) for arg in args):
            refuse("rg subprocess options are not allowed")
        if name == "xxd" and ("-r" in args or "-revert" in args):
            refuse("xxd reverse mode is not an inspection")


def admit_shell(command: object, settings: ToolSettings) -> ShellAdmission:
    """Validate policy and return authority requirements, without executing text."""
    if settings.shell == "off":
        raise ShellPolicyRefused("SHELL_OFF", "shell is disabled by --shell off")
    if not isinstance(command, str) or not command.strip() or "\0" in command or len(command) > 16384:
        code = "READ_ONLY_POLICY" if settings.shell == "read-only" else "DENIED_PROGRAM"
        raise ShellPolicyRefused(code, "command must be nonempty text, at most 16384 characters, without NUL")
    try:
        segments = _segments(command)
    except ShellPolicyRefused as error:
        if settings.shell == "read-only":
            raise ShellPolicyRefused("READ_ONLY_POLICY", str(error)) from error
        raise
    if not segments:
        raise ShellPolicyRefused("DENIED_PROGRAM", "command contains no program")
    programs = tuple(PurePosixPath(segment[0]).name for segment in segments)
    network = "none" if settings.shell == "read-only" else settings.shell_network
    for segment in segments:
        names = {PurePosixPath(word).name for word in segment}
        install = ((bool(names & {"pip", "pip3", "npm", "yarn", "pnpm"}) and
                    bool(names & {"install", "add", "ci"})) or
                   ("uv" in names and bool(names & {"sync", "add", "pip"})))
        if network == "none" and install:
            raise ShellPolicyRefused("NETWORK_OFF", "package installation requires --shell-network full")
    if settings.shell == "read-only":
        _readonly(command, segments)
    elif settings.shell == "standard":
        denied = DENIED_PROGRAMS | set(settings.shell_deny)
        if network == "none":
            denied |= {"curl", "wget", "nc", "netcat"}
        for program in programs:
            if program in denied:
                raise ShellPolicyRefused("DENIED_PROGRAM", f"program {program!r} is denied")
    allowed = INSPECTION_PROGRAMS | set(settings.shell_allow)
    return ShellAdmission(programs, settings.shell_ask and any(p not in allowed for p in programs),
                          settings.shell != "read-only", network)


def _start_folder_pattern(root: Path) -> re.Pattern[str]:
    """Match ``root`` as a whole path, alone or as the start of a longer one.

    A longer path that only contains it (``/mnt<root>``, ``file://<root>``) and a sibling whose name
    starts with it are other paths. The group is set when a full stop follows: ``..`` would name the
    parent folder. A short option can hold a path directly, as in ``-I<root>``.
    """
    try:
        names = [entry.name for entry in root.parent.iterdir()]
    except OSError:
        names = []
    siblings = "".join(rf"(?!{re.escape(name[len(root.name):])}(?!\w))" for name in sorted(names)
                       if name != root.name and name.startswith(root.name))
    return re.compile(
        r"(?:(?<![\w/.~@+%#-])(?<!file:)|(?<=[\s\"'=(\[,]-[A-Za-z])|(?<=^-[A-Za-z]))"
        + re.escape(str(root)) + siblings + r"(?![\w~@+%#-]|\.[\w.-])(?=(\.)?)", re.MULTILINE)


def normalize_output(raw: bytes, *, replacements: Mapping[str, str] | None = None,
                     total_bytes: int | None = None, root: object = None) -> str:
    """Bound opaque observations without inventing source-read or test evidence."""
    return normalize_output_delivery(raw, replacements=replacements, total_bytes=total_bytes, root=root)[0]


def normalize_output_delivery(raw: bytes, *, replacements: Mapping[str, str] | None = None,
                              total_bytes: int | None = None, root: object = None) -> tuple[str, int]:
    """Return presentation text and the engine's omitted-byte count separately.

    ``root`` is the folder commands start in. It is shown as ``.``, so a path copied from the
    output works in the next command. A run-folder label in its place does not.
    """
    total = len(raw) if total_bytes is None else total_bytes
    if b"\0" in raw:
        return f"[binary output, {total} bytes]", total
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return f"[binary output, {total} bytes]", total
    text = _ANSI.sub("", decoded)
    text = "\n".join(line.split("\r")[-1] for line in text.replace("\r\n", "\n").split("\n"))
    if root:
        text = _start_folder_pattern(Path(root)).sub(lambda match: "./" if match[1] else ".", text)
    for source, replacement in sorted((replacements or {}).items(), key=lambda pair: -len(pair[0])):
        if source:
            text = text.replace(source, replacement)
    encoded = text.encode("utf-8")
    omitted = max(0, total - len(raw)) + max(0, len(encoded) - 12288)
    if not omitted:
        return text, 0
    split = min(6144, (len(encoded) + 1) // 2)
    left = encoded[:split].decode("utf-8", errors="ignore")
    right = encoded[max(split, len(encoded) - 6144):].decode("utf-8", errors="ignore")
    omitted = max(0, total - len(raw)) + len(encoded) - len(left.encode()) - len(right.encode())
    return left + f"\n[... {omitted} bytes omitted ...]\n" + right, omitted
