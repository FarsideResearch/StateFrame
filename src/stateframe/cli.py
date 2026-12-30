"""Command line: ``stateframe run`` and ``stateframe inspect``."""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from contextlib import ExitStack, contextmanager, redirect_stdout
from gettext import gettext
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

from . import __version__, _startup_optimization_enabled, profiles
from .endpoint import CHAT_SUFFIX, Endpoint, EndpointError, EndpointKeyEnvironmentError

_defer_subcommand_imports = _startup_optimization_enabled()
if not _defer_subcommand_imports:
    from . import inspect_run  # noqa: F401 - eager startup mode

from .task_row import TaskRowError
from .workcopy import WorkCopyError
from .engine.kernel_tool_settings import ToolSettings, ToolSettingsError
from .engine.kernel_parallel_records import PARALLEL_LIMIT_OPTIONS, display_limit_name
from . import instructions as project_instructions

if not _defer_subcommand_imports:
    from . import skills  # noqa: F401 - eager startup mode

from datetime import datetime, timezone

from .engine.kernel_safe_paths import safe_expanduser, safe_home

if TYPE_CHECKING:
    from .engine.kernel_execution_boundary import Boundary
    from .runner import RunOptions


def run(*args, **kwargs):
    from .runner import run as run_task
    return run_task(*args, **kwargs)


def resume_run(*args, **kwargs):
    from .runner import resume_run as resume_task
    return resume_task(*args, **kwargs)


def _task_text(value: str) -> str:
    """``--task`` is literal text, or ``@path`` to read it from a file."""
    if value.startswith("@"):
        path = safe_expanduser(Path(value[1:]))
        if not path.is_file():
            raise argparse.ArgumentTypeError(f"task file not found: {path}")
        return path.read_text(encoding="utf-8")
    return value


def _key_value(value: str) -> tuple[str, str]:
    key, sep, rest = value.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError("expected KEY=VALUE")
    return key, rest


def _turns(value: str) -> int:
    number = int(value)
    if number < 0 or number > 500:  # same range run's prepare() enforces; resume used to accept any
        raise argparse.ArgumentTypeError("must be 0 (no limit) or between 1 and 500")
    return number


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _parallel_mode(value: str) -> str:
    if value in {"off", "auto"}:
        return value
    if value.isascii() and value.isdecimal() and int(value) > 0:
        return value
    raise argparse.ArgumentTypeError("must be off, auto, or a positive integer")


class _ExplicitValue(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, self.dest + "_explicit", True)


def _nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or a positive integer")
    return number


def _days(value: str) -> float:
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a nonnegative number of days") from error
    if not 0 <= number < float("inf"):
        raise argparse.ArgumentTypeError("must be a nonnegative number of days")
    return number


def _add_task_arguments(command: argparse.ArgumentParser, *, for_run: bool = False,
                        defer_model: bool = False) -> None:
    """Keep the run contract and chat task options defined in one place."""
    command.add_argument("--repo", required=True, type=Path, help="repository to work on")
    if for_run:
        command.add_argument("--task", required=True, type=_task_text,
                             help='what to fix: text, or @file to read it from a file')
    command.add_argument("--config", type=Path, help="read settings from this configuration file")
    from .config.resolver import REASONING_BUDGET_KEY, REASONING_BUDGET_SETTINGS

    for key in REASONING_BUDGET_SETTINGS:
        purpose = "main solver turns" if key == REASONING_BUDGET_KEY else key.removesuffix(
            "_reasoning_budget_tokens").replace("_", " ")
        command.add_argument("--" + key.replace("_", "-"), type=int,
                             help=f"reasoning token budget for {purpose}")
    # Endpoint and model may come from STATEFRAME_ENDPOINT / STATEFRAME_MODEL so a container
    # (or a shell profile) can set them once; an explicit flag always wins.
    endpoint = command.add_argument("--endpoint", default=os.environ.get("STATEFRAME_ENDPOINT"),
                                    required=not defer_model and "STATEFRAME_ENDPOINT" not in os.environ,
                                    help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8080/v1 "
                                         "(default: $STATEFRAME_ENDPOINT, else the profile's hosted endpoint)")
    endpoint.contract_default_kind = "runtime"
    endpoint.contract_required_unless_env = "STATEFRAME_ENDPOINT"
    model = command.add_argument("--model", default=os.environ.get("STATEFRAME_MODEL"),
                                 required=not defer_model and "STATEFRAME_MODEL" not in os.environ,
                                 help="model name the server serves (default: $STATEFRAME_MODEL)")
    model.contract_default_kind = "runtime"
    model.contract_required_unless_env = "STATEFRAME_MODEL"
    command.add_argument("--api-key-env", metavar="VAR",
                         help="environment variable holding the API key (never the key itself)")
    command.add_argument("--max-turns", type=_turns, default=None,
                         help="model turn limit; 0 = no limit (default: the profile's step limit)")
    command.add_argument("--parallel", type=_parallel_mode, default="off",
                         help="concurrent subframes: off (default), auto, or a positive integer")
    command.add_argument("--parallel-slots", metavar="LIST", default=None,
                         help="restrict subframe leases to comma-separated slot ids, e.g. 2,5")
    for setting, option in PARALLEL_LIMIT_OPTIONS.items():
        flag = option["flag"]
        label = display_limit_name(setting)
        aliases = (("--parallel-max-concurrency", "--parallel-max-concurrent-subframes")
                   if setting == "max_concurrency" else ())
        command.add_argument(flag, *aliases, type=_positive, default=None, dest=setting, metavar="N",
                             help=f"{label.replace('_', ' ')} limit")
    command.add_argument("--test-cmd",
                         help="command that decides pass/fail before, during and after "
                               "(default: python -m pytest -q <checks>)")
    command.add_argument("--check-cmd", help="explicit non-test check command for a repository without tests")
    command.add_argument("--runner-kind", choices=("auto", "pytest", "generic"), default="auto",
                         help="check runner kind (default: detect pytest from --test-cmd)")
    command.add_argument("--protected-test-glob", action="append", default=[], metavar="GLOB",
                          help="also protect existing generic-runner test files matching this relative glob")
    command.add_argument("--protect-tests", choices=("task", "all", "off"),
                         help="which existing tests to lock (default: the profile's STATEFRAME_PROTECT_TESTS, off in the shipped profile)")
    command.add_argument("--check", action="append", default=[], metavar="PATH",
                         help="pytest file the engine runs as its public check, or an additional "
                              "protected file for a generic command (repeatable)")
    command.add_argument("--test-env", action="append", default=[], type=_key_value,
                         metavar="KEY=VALUE",
                         help="environment for your tests (engine checks and --test-cmd), e.g. "
                              "test-only settings; repeatable; never put real secrets here")
    command.add_argument("--pytest-plugins", choices=["installed"],
                         help="let pytest load installed plugins (off by default in the sandbox)")
    command.add_argument("--edit", action="append", default=[], metavar="PATH",
                          help="--edit adds a path to the initial edit scope (repeatable). When both flags "
                               "are set, --target also joins the scope; explicit paths must fit any parsed "
                               "task file-scope rule. In repositories over 200 product files, --target "
                               "alone scopes edits, subject to parsed task file-scope rules. If a large "
                               "repository has neither flag, scope is inferred from the task and chosen "
                               "checks; choose a path if none can be inferred. An unparseable task "
                               "file-scope rule remains unscoped. In smaller repositories, --target alone "
                               "is only a starting-file hint; parsed task file-scope rules govern edits.")
    command.add_argument("--edit-scope", choices=("scoped", "widen"), default=None,
                         help="in a scoped run, 'widen' lets the model edit another existing product "
                              "file instead of being refused (same as STATEFRAME_EDIT_SCOPE_WIDEN=on; "
                              "default: scoped)")
    command.add_argument("--hooks", action="append", default=[], metavar="FILE",
                         help="trusted hook configuration file (repeatable)")
    command.add_argument("--no-project-hooks", action="store_true",
                         help="skip the repository's trusted .stateframe/hooks.json file")
    command.add_argument("--target", metavar="PATH",
                         help="starting-file hint (default: first module the checks import)")
    if for_run:
        command.add_argument("--run-dir", type=Path,
                             help="where to keep the run (default: ~/.stateframe/runs/<repo>-<time>)")
        command.add_argument("--allow-source-tree", action="store_true",
                             help="authorize a StateFrame editable source tree used by --test-python")
    if for_run:
        command.add_argument("--in-place", action="store_true",
                             help="apply verified work, including checked partial results on eligible stops (exit 1)")
        command.add_argument("--on-incomplete", choices=("auto", "review", "apply-checked"), default="auto",
                             help="auto (default) applies checked partial work only with --apply-changes. "
                                  "Use review for submissions only. Explicit apply-checked requires write permission.")
    command.add_argument("--profile", default=profiles.DEFAULT,
                         help=f"switch profile (default {profiles.DEFAULT}; or a profile file)")
    command.add_argument("--test-python", metavar="PATH",
                         help="interpreter for Python checks: the one with your project's "
                              "dependencies and pytest when using pytest (default: the repo's .venv/, venv/ or env/, "
                              "else python3 on PATH)")
    command.add_argument("--python", default=None,
                         help="interpreter for the engine AND your tests (older option; prefer "
                              "--test-python; default: StateFrame's own for the engine)")
    command.add_argument("--keep-checkpoints", action="store_true",
                         help="keep the run's checkpoints after it finishes (default: removed once finished)")
    if for_run:
        command.add_argument("--keep-run-env", action="store_true",
                             help="keep the run's Python environment after it finishes (default: removed)")
    command.add_argument("--slot", type=int, help="llama.cpp server slot to pin (optional)")
    command.add_argument("--route", action="append", default=[], metavar="ROLE.FIELD=VALUE",
                         help="override one model route field (repeatable)")
    command.add_argument("--routes", type=Path, help="TOML or JSON route configuration file")
    command.add_argument("--timeout", type=float, default=None,
                         help="optional wall-clock limit in seconds (default: no limit; stop with Ctrl-C)")
    command.add_argument("--yolo", action="store_true",
                         help="authorize unrestricted host shell execution for this command")
    if for_run:
        command.add_argument("--container-is-sandbox", action="store_true",
                             help="use the current container as the boundary for a trusted repository")
    command.add_argument("--shell", choices=("off", "read-only", "standard", "unrestricted"),
                         default="standard", action=_ExplicitValue)
    command.add_argument("--shell-ask", action=argparse.BooleanOptionalAction,
                         default=not for_run)
    command.add_argument("--shell-network", choices=("none", "loopback", "full"), default="loopback",
                         action=_ExplicitValue)
    for flag in ("shell-allow", "shell-deny", "shell-read", "web-allow", "tools", "mcp"):
        command.add_argument("--" + flag, action="append", default=[])
    command.add_argument("--skill", action="append", default=[], metavar="NAME_OR_PATH",
                         help="load a selected instruction bundle (repeatable)")
    command.add_argument("--powerup", action="append", default=[], metavar="NAME[=MODE]|PATH",
                         help="select a powerup for this run (repeatable)")
    command.add_argument("--powerup-set", action="append", default=[], metavar="NAME.KEY=VALUE",
                         help="override one powerup setting (repeatable)")
    command.add_argument("--no-powerups", action="store_true", help="disable all powerups for this run")
    command.add_argument("--trust-skill-tools", action="store_true",
                         help="offer selected skills' command definitions")
    project = command.add_mutually_exclusive_group()
    project.add_argument("--instructions", nargs="?", const="auto", default=None, metavar="FILE",
                         help="read project instructions: FILE, or with no value the repo's AGENTS.md, "
                              "else CLAUDE.md (default: off)")
    project.add_argument("--no-instructions", action="store_true",
                         help="do not read project instructions (the default)")
    command.add_argument("--shell-sandbox", choices=("on", "off"), default="on", action=_ExplicitValue)
    for flag in ("run-env", "git-tool", "web"):
        command.add_argument("--" + flag, action=argparse.BooleanOptionalAction, default=None)
    _add_mutation_arguments(command)
    if for_run:
        command.add_argument("--quiet", action="store_true", help="no live turn log")
        command.add_argument("--log-level", choices=("error", "warn", "info", "debug"), default=None,
                             help="how much of the kill/refusal/timeout reason log to print "
                                  "(default: STATEFRAME_LOG_LEVEL, else warn)")
    if for_run:
        command.add_argument("--json", action="store_true", help="print the summary as JSON")


def _add_mutation_arguments(command: argparse.ArgumentParser) -> None:
    """Keep run and chat mutation grants explicit and off unless selected."""
    command.add_argument("--mutations", choices=("off", "prebuilt", "authored"), default=None,
                         help="mutation units (default: STATEFRAME_MUTATIONS or off)")
    command.add_argument("--mutation-network", choices=("none", "public-web"), default="none",
                         help="host fetch grant for mutation units (default: none)")
    command.add_argument("--mutation-domain", action="append", default=[], metavar="DOMAIN",
                         help="public-web domain allowed to mutation units (repeatable)")
    command.add_argument("--mutation-write", action="append", default=[], metavar="GLOB",
                         help="repository path glob mutation units may propose edits for (repeatable)")
    command.add_argument("--mutation-read", action="append", default=[], metavar="GLOB",
                         help="repository path glob mutation units may read (repeatable)")
    command.add_argument("--mutation-retain", choices=("run", "project", "user"), default="run",
                         help="default retention scope for mutation units (default: run)")
    command.add_argument("--mutation-audit", choices=("source", "digest"), default="source",
                         help="retain source or digest-only audit records (default: source)")
    command.add_argument("--mutation-hook", action="append", default=[], metavar="UNIT:EVENT",
                         help="attach a retained observing mutation to post_tool or session_end")


class _SafeArgumentParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        arguments = list(sys.argv[1:] if args is None else args)
        parsed, extras = self.parse_known_args(arguments, namespace)
        if extras:
            from .redaction import redact_output_text

            if getattr(parsed, "command", None) == "config" and getattr(parsed, "json", False):
                # Preserve the established argument display in config error diagnostics.
                option_arguments = arguments[:arguments.index("--")] if "--" in arguments else arguments
                json_option = next((token for token in reversed(option_arguments)
                                    if token.startswith("--")
                                    and "--json".startswith(token.partition("=")[0])), None)
                if json_option is not None and json_option not in extras:
                    extras.append(json_option)
            message = gettext("unrecognized arguments: %s") % redact_output_text(extras)
            if not self.exit_on_error:
                raise argparse.ArgumentError(None, message)
            self._emit_error(message)
        return parsed

    def error(self, message: str) -> NoReturn:
        from .redaction import redact_output_text

        self._emit_error(redact_output_text(message))

    def _emit_error(self, message: str) -> NoReturn:
        super().error(message)


class _JSONArgumentError(ValueError):
    """A sanitized parse failure for the CLI's JSON error report."""


class _JSONArgumentParser(_SafeArgumentParser):
    def _emit_error(self, message: str) -> NoReturn:
        """Route parse failures through main's JSON error boundary, including subcommands."""
        self.print_usage(sys.stderr)
        raise _JSONArgumentError(message)


class _CaptureOption:
    """Keep the parsed value of each spelling before argparse combines them."""

    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, values, option_string)
        if option_string is None:
            return
        flags = vars(namespace).setdefault("_config_flags", {})
        spelling = self._config_spellings.get(option_string, option_string)
        if alternate := self._config_alias_pair.get(spelling):
            flags.pop(alternate, None)  # Repeated uses of the same alias keep argparse's last value.
        value = getattr(namespace, self.dest)
        if self._config_inverted:
            value = option_string == self._config_positive
            setattr(namespace, self.dest, not value)
        if isinstance(self, argparse._AppendAction):
            value = [*flags.get(spelling, []), values]
            setattr(namespace, self.dest, value)
        flags[spelling] = value


def _register_config_aliases(*commands: argparse.ArgumentParser) -> None:
    from .config.catalog import load

    aliases = {old: entry.cli for entry in load() if entry.cli for old in getattr(entry, "old_cli", ())}
    classes = {}
    for command in commands:
        for action in command._actions:
            if not action.option_strings:
                continue
            original = action.option_strings[0]
            public = aliases.get(original)
            spelling = {name: name for name in action.option_strings}
            alias_pair = {}
            if isinstance(action, argparse.BooleanOptionalAction):
                spelling = dict.fromkeys(spelling, original)
            if public:
                new = [public]
                if isinstance(action, argparse.BooleanOptionalAction):
                    new.append("--no-" + public.removeprefix("--"))
                    negative_original = "--no-" + original.removeprefix("--")
                    spelling[negative_original] = negative_original
                    alias_pair = {original: negative_original, negative_original: original,
                                  public: new[1], new[1]: public}
                for name in new:
                    if name not in action.option_strings:
                        action.option_strings.append(name)
                    command._option_string_actions[name] = action
                    spelling[name] = name
            kind = type(action)
            if kind not in classes:
                classes[kind] = type(kind.__name__, (_CaptureOption, kind), {})
            action.__class__ = classes[kind]
            action._config_spellings = spelling
            action._config_alias_pair = alias_pair
            action._config_inverted = bool(public and original.startswith("--no-"))
            action._config_positive = public


def build_parser(*, json_errors: bool = False, doctor_only: bool = False,
                 defer_run_model: bool = False, config_aliases: bool = True,
                 config_only: bool = False) -> argparse.ArgumentParser:
    parser_class = _JSONArgumentParser if json_errors else _SafeArgumentParser
    parser = parser_class(
        prog="stateframe",
        description="Run the StateFrame coding agent on a local repository.")
    parser.add_argument("--version", action="version", version=f"stateframe {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    if config_only:
        from .config.cli import register as register_config

        register_config(commands)
        return parser

    if not doctor_only:
        run_cmd = commands.add_parser("run", help="fix a task in a repository (works on a safe copy)")
        _add_task_arguments(run_cmd, for_run=True, defer_model=defer_run_model)

    doctor_cmd = commands.add_parser(
        "doctor", help="check host and local model server readiness",
        description="Check Python and sandbox startup. With a configured local provider, "
                    "also check model discovery and reported slot sizes using GET requests.")
    endpoint = doctor_cmd.add_argument("--endpoint", metavar="URL", default=os.environ.get("STATEFRAME_ENDPOINT"),
                                       help="loopback provider URL (default: $STATEFRAME_ENDPOINT)")
    model = doctor_cmd.add_argument("--model", metavar="NAME", default=os.environ.get("STATEFRAME_MODEL"),
                                    help="model name (default: $STATEFRAME_MODEL)")
    endpoint.contract_default_kind = model.contract_default_kind = "runtime"
    doctor_cmd.add_argument("--api-key-env", metavar="VAR", help="environment variable holding the API key")
    doctor_cmd.add_argument("--json", action="store_true", help="print one JSON diagnostic report")
    if doctor_only:
        # Other command registrations load POSIX-only modules, including fcntl.
        return parser

    resume_cmd = commands.add_parser(
        "resume", help="continue an interrupted run where it stopped")
    resume_cmd.add_argument("run_dir", type=Path)
    resume_cmd.add_argument("--endpoint", help="model server base URL, if it moved (default: the run's)")
    resume_cmd.add_argument("--model", default=None,
                            help="continue under this model name, when the endpoint serves the SAME model under "
                                 "another name (default: the run's model name)")
    resume_cmd.add_argument("--shell", default=None, choices=("unrestricted",),
                            help="repeat the run's --shell unrestricted host grant")
    resume_cmd.add_argument("--shell-sandbox", default=None, choices=("off",),
                            help="repeat the run's --shell-sandbox off host grant")
    resume_cmd.add_argument("--api-key-env", metavar="VAR",
                            help="environment variable holding the API key (default: the run's)")
    resume_cmd.add_argument("--max-turns", type=_turns, default=None,
                            help="raise the step limit (0 = no limit; default: the run's)")
    resume_cmd.add_argument("--timeout", type=float, default=None,
                            help="optional wall-clock limit in seconds for this resume")
    resume_cmd.add_argument("--replay-external", action="store_true",
                            help="explicitly repeat external tool operations and verify their results")
    resume_cmd.add_argument("--yolo", action="store_true",
                            help="authorize resuming a run created with --yolo")
    resume_cmd.add_argument("--container-is-sandbox", action="store_true",
                            help="resume a run using the current container as its trusted-repository boundary")
    resume_cmd.add_argument("--keep-checkpoints", action="store_true",
                            help="keep the run's checkpoints after it finishes (default: removed once finished)")
    resume_cmd.add_argument("--keep-run-env", action="store_true",
                            help="keep the run's Python environment after it finishes (default: removed)")
    resume_cmd.add_argument("--quiet", action="store_true", help="no live turn log")
    resume_cmd.add_argument("--json", action="store_true", help="print the summary as JSON")
    resume_cmd.add_argument("--route", action="append", default=[], metavar="ROLE.FIELD=VALUE",
                            help="relocate a role endpoint or rename its model")
    resume_cmd.add_argument("--routes", type=Path, help="TOML or JSON route configuration file")

    from .config.cli import register as register_config
    register_config(commands)

    inspect_cmd = commands.add_parser("inspect", help="show the frames and request bytes of a run")
    inspect_cmd.add_argument("run_dir", type=Path)
    inspect_cmd.add_argument("--send", type=_positive, help="one provider send (1-based)")
    view = inspect_cmd.add_mutually_exclusive_group()
    view.add_argument("--frame", action="store_true", help="the typed StateFrame, pretty JSON")
    view.add_argument("--bytes", action="store_true", help="the exact request bytes sent")
    view.add_argument("--messages", action="store_true", help="every message of the request")

    contract_cmd = commands.add_parser("contract", help="show the command and artifact contract")
    contract_output = contract_cmd.add_mutually_exclusive_group()
    contract_output.add_argument("--json", action="store_true", help="print the contract as canonical JSON")
    contract_output.add_argument("--schema-version", action="store_true",
                                 help="print only the contract schema version")

    gc_cmd = commands.add_parser("gc", help="inspect or reclaim run-directory storage")
    gc_cmd.add_argument("roots", nargs="*", type=Path,
                        help="runs home or individual run trees (default: ~/.stateframe/runs)")
    gc_cmd.add_argument("--apply", action="store_true", help="apply the listed lossless retention actions")
    gc_cmd.add_argument("--older-than", type=_days, default=14,
                        help="only include runs older than this many days (default: 14)")
    gc_cmd.add_argument("--keep-last", type=_nonnegative, default=0,
                        help="keep this many newest runs per root (default: 0)")
    gc_cmd.add_argument("--include-unfinished", action="store_true",
                        help="also reclaim unfinished runs and print that resume will be lost")
    gc_cmd.add_argument("--prune-seeds", action="store_true", default=None,
                        help="with explicit roots, also prune environment seeds unused for --older-than days")
    gc_cmd.add_argument("--scratch", action="store_true",
                        help="only sweep rebuildable scratch (env, seed copies, repo-intel cache) of dead runs "
                             "idle for 48 h or more; dry run unless --apply")
    gc_cmd.add_argument("--scratch-min-hours", type=float, default=48.0,
                        help="idle hours before a dead run's scratch qualifies (never below 48)")
    gc_cmd.add_argument("--json", action="store_true", help="print the inventory as JSON")

    rehydrate_cmd = commands.add_parser("rehydrate", help="rebuild a run's Python environment")
    rehydrate_cmd.add_argument("run_dir", type=Path)
    rehydrate_cmd.add_argument("--offline", action="store_true",
                               help="install only from local wheel caches and wheelhouse directories")
    rehydrate_cmd.add_argument("--dry-run", action="store_true",
                               help="show the restore plan without writing env/")

    chat_cmd = commands.add_parser("chat", help="interactive session (preview): tasks and follow-ups")
    _add_task_arguments(chat_cmd, defer_model=defer_run_model)
    chat_cmd.add_argument("--session-dir", type=Path,
                          help="where to keep the session (default: ~/.stateframe/sessions/<repo>-<time>)")
    skill_cmd = commands.add_parser("skill", help="manage installed instruction bundles")
    skill_actions = skill_cmd.add_subparsers(dest="skill_action", required=True)
    skill_install = skill_actions.add_parser("install", help="validate and install a bundle")
    skill_install.add_argument("path", type=Path)
    skill_install.add_argument("--force", action="store_true")
    skill_actions.add_parser("list", help="list installed bundles")
    skill_remove = skill_actions.add_parser("remove", help="remove an installed bundle")
    skill_remove.add_argument("name")

    hooks_cmd = commands.add_parser("hooks", help="manage explicitly trusted project hooks")
    hooks_subcommands = hooks_cmd.add_subparsers(dest="hooks_command", required=True)
    trust_cmd = hooks_subcommands.add_parser("trust", help="trust or withdraw a repository hook file")
    trust_cmd.add_argument("--repo", required=True, type=Path, help="repository containing .stateframe/hooks.json")
    trust_cmd.add_argument("--remove", action="store_true", help="withdraw trust for this repository hook file")
    from .powerups_cli import register as register_powerups
    register_powerups(commands)
    from . import mutations_cli
    mutations_cli.register(commands)
    if config_aliases:
        _register_config_aliases(run_cmd, chat_cmd, resume_cmd)
    return parser


def _run_options(args: argparse.Namespace, endpoint: Endpoint | None, *, warn: bool = True,
                 execution_boundary: Boundary | None = None) -> RunOptions:
    from .config.resolver import REASONING_BUDGET_KEY, REASONING_BUDGET_SETTINGS
    from .runner import RunOptions

    if args.shell_sandbox == "off" and args.shell != "unrestricted":
        raise ToolSettingsError("--shell-sandbox off requires --shell unrestricted")
    host_authorization = None
    if args.shell_sandbox == "off":
        if warn:
            print("WARNING: SHELL SANDBOX OFF; COMMANDS CAN ACCESS THE HOST", file=sys.stderr)
        host_authorization = {"granted_at": datetime.now(timezone.utc).isoformat(),
                              "flags": ["--shell unrestricted", "--shell-sandbox off"]}
    settings = ToolSettings(shell=args.shell, shell_ask=args.shell_ask,
                            shell_network=args.shell_network, shell_allow=tuple(args.shell_allow),
                            shell_deny=tuple(args.shell_deny), shell_read=tuple(args.shell_read),
                            host_authorization=host_authorization,
                            run_env=args.run_env if args.run_env is not None else args.shell != "off",
                            git_tool=args.git_tool if args.git_tool is not None else True,
                            web=args.web if args.web is not None else False,
                            web_allow=tuple(args.web_allow),
                            tools_files=tuple({"path": str(safe_expanduser(Path(path)).resolve()), "digest": "pending"}
                                              for path in args.tools),
                            mcp_files=tuple({"path": str(safe_expanduser(Path(path)).resolve()), "digest": "pending"}
                                            for path in args.mcp))
    side_budget_flags = {
        "--" + key.replace("_", "-"): value
        for key in REASONING_BUDGET_SETTINGS if key != REASONING_BUDGET_KEY
        if (value := getattr(args, key)) is not None
    }
    options = RunOptions(repo=args.repo, task=getattr(args, "task", ""), endpoint=endpoint,
                       max_turns=args.max_turns, test_cmd=args.test_cmd, check_cmd=args.check_cmd,
                       checks=args.check,
                      runner_kind=args.runner_kind,
                       protected_test_globs=args.protected_test_glob,
                       protect_tests=args.protect_tests,
                      target=args.target, edit_paths=args.edit,
                      extra_env=({"STATEFRAME_EDIT_SCOPE_WIDEN": "on"}
                                 if getattr(args, "edit_scope", None) == "widen" else
                                 {"STATEFRAME_EDIT_SCOPE_WIDEN": "off"}
                                 if getattr(args, "edit_scope", None) == "scoped" else {}),
                      test_env=dict(args.test_env), pytest_plugins=args.pytest_plugins,
                      run_dir=getattr(args, "run_dir", None),
                      in_place=getattr(args, "in_place", False),
                      on_incomplete=getattr(args, "on_incomplete", "auto"),
                      profile=args.profile, python=args.python or sys.executable,
                      reasoning_budget_tokens=args.reasoning_budget_tokens,
                      _reasoning_budget_flags=side_budget_flags,
                      parallel_mode=args.parallel,
                      parallel_slots=args.parallel_slots,
                      parallel_cli={setting: getattr(args, setting)
                                    for setting in PARALLEL_LIMIT_OPTIONS
                                    if getattr(args, setting) is not None},
                      python_explicit=args.python is not None, test_python=args.test_python,
                      slot=args.slot, keep_checkpoints=args.keep_checkpoints,
                      keep_run_env=getattr(args, "keep_run_env", False),
                      allow_source_tree=getattr(args, "allow_source_tree", False),
                      timeout_s=args.timeout,
                      quiet=getattr(args, "quiet", False) or getattr(args, "json", False),
                      log_level=getattr(args, "log_level", None),
                      tool_settings=settings, skills=tuple(args.skill),
                      trust_skill_tools=args.trust_skill_tools,
                      instructions=("off" if args.no_instructions else
                                    "auto" if args.instructions == "auto" else
                                    str(safe_expanduser(Path(args.instructions)).resolve()) if args.instructions
                                    else project_instructions.DEFAULT_MODE),
                      hooks_files=tuple(safe_expanduser(Path(path)).resolve() for path in args.hooks),
                      powerup_requests=tuple(args.powerup), powerup_sets=tuple(args.powerup_set),
                      no_powerups=args.no_powerups,
                      no_project_hooks=args.no_project_hooks,
                      hooks_repo=args.repo.resolve(),
                      route_cli=args.route, routes_file=args.routes,
                      mutations=args.mutations,
                       mutation_network=args.mutation_network,
                       mutation_domains=args.mutation_domain,
                       mutation_write=args.mutation_write,
                       mutation_read=args.mutation_read,
                       mutation_retain=args.mutation_retain,
                      mutation_audit=args.mutation_audit,
                      mutation_hooks=args.mutation_hook)
    options._cli_yolo = bool(getattr(args, "yolo", False)) and args.shell_sandbox == "off"
    options._execution_boundary = execution_boundary
    return options


def _task_parser(parser: argparse.ArgumentParser, command: str) -> argparse.ArgumentParser:
    return next(action.choices[command] for action in parser._actions
                if isinstance(action, argparse._SubParsersAction))


def _default_tool_settings(command: str) -> ToolSettings:
    parser = build_parser(config_aliases=False, defer_run_model=True)
    arguments = [command, "--repo", "."]
    if command == "run":
        arguments += ["--task", "measure defaults"]
    return _run_options(parser.parse_args(arguments), None).tool_settings


ALLOW_REMOTE_ENV = "STATEFRAME_ALLOW_REMOTE_ENDPOINT"


def _same_endpoint(left: str | None, right: str | None) -> bool:
    from .endpoint import normalize_base_url

    try:
        return bool(left and right) and normalize_base_url(left) == normalize_base_url(right)
    except EndpointError:
        return False


def _apply_host_defaults(args: argparse.Namespace, scope: ExitStack) -> set[str]:
    """Fill endpoint, model and key variable from the selected profile's ``host`` table.

    Flags, ``STATEFRAME_ENDPOINT``/``STATEFRAME_MODEL`` and a configuration file all win, because
    they have already set the value by now. The provider key variable and the remote-endpoint
    allowance belong to the profile's own endpoint only: another endpoint never inherits them.
    The key is read from the environment alone, and is checked here, before any network call.
    """
    host = profiles.host_defaults(args.profile)
    if host is None:
        return set()
    filled = set()
    if args.endpoint is None:
        args.endpoint = host["endpoint"]
        filled.add("--endpoint")
    if not _same_endpoint(args.endpoint, str(host["endpoint"])):
        return filled  # another server: its model and credentials must be named explicitly
    if args.model is None:
        args.model = host["model"]
        filled.add("--model")
    if args.api_key_env is None:
        name = str(host["api_key_env"])
        if not os.environ.get(name, "").strip():
            raise EndpointKeyEnvironmentError(
                f"{name} is not set: export your provider key, or pass --profile {profiles.LOCAL} "
                "--endpoint <local url> for a local model.")
        args.api_key_env = name
    if host.get("allow_remote_endpoint") and os.environ.get(ALLOW_REMOTE_ENV) != "1":
        from .config.resolver import carrier_scope

        scope.enter_context(carrier_scope({ALLOW_REMOTE_ENV: "1"}))
    return filled


def _allow_profile_remote_for_resume(args: argparse.Namespace, scope: ExitStack) -> None:
    """A resumed hosted run keeps its profile's remote-endpoint allowance."""
    from .config.resolver import carrier_scope
    from .run_capsule import newest_continuation

    try:
        spec = json.loads((newest_continuation(args.run_dir.resolve()) / "spec.json").read_text(encoding="utf-8"))
        host = profiles.host_defaults(str(spec.get("profile") or profiles.DEFAULT))
        recorded = str(spec["chat_url"]).removesuffix(CHAT_SUFFIX)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return  # resume reports an unreadable run itself
    if (host and host.get("allow_remote_endpoint") and os.environ.get(ALLOW_REMOTE_ENV) != "1"
            and _same_endpoint(args.endpoint or recorded, str(host["endpoint"]))):
        scope.enter_context(carrier_scope({ALLOW_REMOTE_ENV: "1"}))


def _configure_run(args: argparse.Namespace, parser: argparse.ArgumentParser, scope: ExitStack,
                   *, chat_task: bool = False) -> dict | None:
    from .config.resolver import ConfigError, alias_carriers, carrier_scope, check_host_grant, resolve_for_run

    run_parser = _task_parser(parser, args.command)
    actions = run_parser._option_string_actions
    flags = getattr(args, "_config_flags", {})
    flags = {flag: [f"{key}={value}" for key, value in items]
             if actions[flag].dest == "test_env" else items for flag, items in flags.items()}
    path = safe_expanduser(args.config).absolute() if args.config is not None else None
    resolved = resolve_for_run(flags, os.environ, args.repo, safe_home(), path, library=False)
    if resolved is None:
        scope.enter_context(carrier_scope(alias_carriers(os.environ, flags)))
        filled = _apply_host_defaults(args, scope)
        missing = [flag for flag, name in (("--endpoint", "STATEFRAME_ENDPOINT"),
                                            ("--model", "STATEFRAME_MODEL"))
                   if flag not in flags and name not in os.environ and flag not in filled]
        if missing:
            message = "the following arguments are required: " + ", ".join(missing)
            if chat_task:
                raise ConfigError(message)
            run_parser.error(message)
        return None

    from .config import catalog
    from .runner import _configuration_record

    for key, entry in catalog.by_key().items():
        flag = entry.cli
        source = resolved.sources[key]
        value = resolved.values[key]
        missing_model_setting = flag in {"--endpoint", "--model"} and value is not None
        if flag in actions and (source in {"env", "config", "project", "user"}
                                or missing_model_setting and getattr(args, actions[flag].dest) is None):
            where = str(resolved._locations.get(key, entry.env or flag))
            check_host_grant(flag, value, where)
            action = actions[flag]
            if action.type is not None and value is not None:
                try:
                    value = ([action.type(item) if isinstance(item, str) else item for item in value]
                             if isinstance(value, list) else
                             action.type(value) if isinstance(value, str) else value)
                except (argparse.ArgumentTypeError, ValueError) as error:
                    raise ConfigError(f"{where}: {error}") from error
            dest = action.dest
            if getattr(action, "_config_inverted", False):
                value = not value
            setattr(args, dest, value)
            if dest in {"shell", "shell_sandbox", "shell_network"}:
                setattr(args, dest + "_configured", True)
    if args.shell_sandbox == "off" and "--shell" not in flags and not args.yolo:
        raise ConfigError("--shell unrestricted must be supplied on the command line with --shell-sandbox off")
    if resolved.sources.get("shell_ask") == "default":
        resolved.values["shell_ask"] = args.shell_ask
    if resolved.sources.get("run_environment") == "default" and args.shell == "off":
        resolved.values["run_environment"] = False
        resolved.sources["run_environment"] = "derived from shell"
    record = _configuration_record(resolved)
    scope.enter_context(carrier_scope({**alias_carriers(os.environ), **record["environment"]}))
    if args.endpoint is None:
        args.endpoint = os.environ.get("STATEFRAME_ENDPOINT")
    if args.model is None:
        args.model = os.environ.get("STATEFRAME_MODEL")
    _apply_host_defaults(args, scope)
    return record


@contextmanager
def _chat_task_options(startup_args: argparse.Namespace, parser: argparse.ArgumentParser):
    from .config import configuration_lock
    from .runner import RunError

    with configuration_lock, ExitStack() as scope:
        args = argparse.Namespace(**vars(startup_args))
        for name in ("endpoint", "model"):
            if "--" + name not in getattr(args, "_config_flags", {}):
                setattr(args, name, os.environ.get("STATEFRAME_" + name.upper()))
        try:
            record = _configure_run(args, parser, scope, chat_task=True)
            _yolo_notice(args)
            if refusal := _mutation_platform_refusal(args, record):
                raise RunError(refusal)
            endpoint = Endpoint.from_args(args.endpoint, args.model, args.api_key_env)
            options = _run_options(args, endpoint, warn=False)
        except (ValueError, EndpointKeyEnvironmentError) as error:
            raise RunError(str(error)) from error
        options._configuration_checked = True
        options._configuration = record
        yield options


def _container_boundary_for_command(args: argparse.Namespace, configuration: dict | None = None) -> Boundary | None:
    """Authorize the opt-in boundary before project hooks, probes, or task code can run."""
    if not getattr(args, "container_is_sandbox", False):
        return None
    from .engine import kernel_execution_boundary as execution_boundary

    BoundaryRefused = execution_boundary.BoundaryRefused
    if args.command == "run" and args.shell == "read-only":
        raise BoundaryRefused("CONTAINER_CONFLICT")

    conflicts = []
    if args.command == "run":
        if args.mcp:
            raise BoundaryRefused("CONTAINER_UNSUPPORTED:mcp")
        if args.parallel != "off":
            raise BoundaryRefused("CONTAINER_UNSUPPORTED:parallel-child")
        if args.shell_sandbox == "off":
            conflicts.append("shell-sandbox off")
        level = args.mutations
        if level is None:
            level = os.environ.get("STATEFRAME_MUTATIONS")
        if level is None:
            level = profiles.recorded_switches(args.profile, configuration).get("STATEFRAME_MUTATIONS", "off")
        if str(level).strip().lower() != "off" or bool(args.mutation_hook):
            conflicts.append("mutations")
    if getattr(args, "yolo", False):
        conflicts.append("--yolo")

    detection = execution_boundary.detect()
    with redirect_stdout(io.StringIO()):
        current = execution_boundary.authorize(
            True, conflicts=conflicts, detection=detection, uid=getattr(os, "geteuid", lambda: -1)())

    if args.command == "run":
        if args.shell_network != "full" or not getattr(args, "shell_network_explicit", False):
            raise BoundaryRefused("CONTAINER_NETWORK")
        if args.shell not in ("off", "standard", "unrestricted"):
            raise BoundaryRefused("CONTAINER_CONFLICT")

    print(execution_boundary.BOUNDARY_STATEMENT, file=sys.stderr)
    return current


def _yolo_notice(args: argparse.Namespace) -> None:
    if args.command == "resume":
        if not args.yolo:
            return
        try:
            spec = json.loads((args.run_dir / "spec.json").read_text(encoding="utf-8"))
            settings = spec.get("tool_settings", {}) if isinstance(spec, dict) else {}
        except (OSError, ValueError):
            return
        if (isinstance(spec, dict) and spec.get("yolo") is True
                and isinstance(settings, dict) and settings.get("shell") == "unrestricted"
                and settings.get("host_authorization")):
            print("WARNING: --yolo resumes unrestricted host shell access; commands can modify host files "
                  "and access the network", file=sys.stderr)
        return
    if args.command not in {"run", "chat"}:
        return
    if not args.yolo:
        if args.shell_sandbox == "off" and args.shell == "unrestricted":
            print("WARNING: SHELL SANDBOX OFF; COMMANDS CAN ACCESS THE HOST", file=sys.stderr)
        return
    # An explicit narrower value stops here, so no combination forces the host on.
    targets = {"shell": "unrestricted", "shell_sandbox": "off", "shell_network": "full"}
    supplied = {name for name in targets
                if getattr(args, name + "_explicit", False) or getattr(args, name + "_configured", False)}
    for name, target in targets.items():
        if name not in supplied:
            setattr(args, name, target)
        elif name != "shell_network" and getattr(args, name) != target:
            break
    conflicts = [f"--{name.replace('_', '-')}={getattr(args, name)}"
                 for name, target in targets.items()
                 if name in supplied and getattr(args, name) != target]
    host = args.shell == "unrestricted" and args.shell_sandbox == "off"
    if host:
        suffix = "; explicit values retained: " + ", ".join(conflicts) if conflicts else ""
        print("WARNING: --yolo enables unrestricted host shell execution; commands can modify host files "
              "and access the network" + suffix, file=sys.stderr)
    elif conflicts:
        print("NOTICE: --yolo host access is limited by explicit shell settings: "
              + ", ".join(conflicts), file=sys.stderr)


def _mutation_platform_refusal(args: argparse.Namespace, configuration: dict | None = None) -> str | None:
    """Refuse requested mutation work before run or chat state can be created."""
    if sys.platform == "linux":
        return None

    if args.command in {"run", "chat"}:
        if args.mutations is not None:
            level = args.mutations
        elif "STATEFRAME_MUTATIONS" in os.environ:
            level = os.environ["STATEFRAME_MUTATIONS"]
        else:
            level = profiles.recorded_switches(args.profile, configuration).get("STATEFRAME_MUTATIONS", "off")
        requested = str(level).strip().lower() != "off" or bool(args.mutation_hook)
    elif args.command == "resume":
        try:
            spec = json.loads((args.run_dir / "spec.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            spec = {}
        from .mutate_host import spec_requests_mutations

        requested = isinstance(spec, dict) and spec_requests_mutations(spec)
    else:
        return None

    if not requested:
        return None
    from .mutate_host import mutation_platform_error

    return mutation_platform_error(sys.platform, requested=True)


def _request_fit_rows(terminal: object) -> list[tuple[str, str]]:
    if not isinstance(terminal, dict) or not isinstance(suspension := terminal.get("suspension"), dict):
        return []
    limits = suspension.get("violated_limits")
    if not isinstance(limits, (list, tuple)):
        return []
    rows = []
    size, cap = suspension.get("floor_bytes"), suspension.get("cap")
    if ("serialized_bytes" in limits and type(size) is int and type(cap) is int
            and 0 <= cap < size <= (1 << 53) - 1):
        rows.append(("request fit", f"{size:,} serialized bytes exceed the {cap:,}-byte limit"))
    if "prompt_tokens" in limits and isinstance(value := suspension.get("prompt_limit_diagnostic"), dict):
        from .engine.kernel_working_set_stop import PromptLimitDiagnostic

        try:
            measure = PromptLimitDiagnostic(**value)
        except (TypeError, ValueError):
            return rows
        qualifier = "estimated" if measure.method == "calibrated_bytes" else "tokenizer-counted"
        rows.append(("request fit", f"{measure.measured_tokens:,} {qualifier} prompt tokens "
                                    f"exceed the {measure.token_limit:,}-token limit"))
    elif "prompt_tokens" in limits and isinstance(proof := suspension.get("proof"), dict):
        # A counted minimum without the separate diagnostic still says which limit it exceeds.
        tokens, limit = proof.get("measured_tokens"), proof.get("token_cap")
        if type(tokens) is int and type(limit) is int and 0 < limit < tokens <= (1 << 53) - 1:
            rows.append(("request fit", f"{tokens:,} tokenizer-counted prompt tokens "
                                        f"exceed the {limit:,}-token limit"))
    return rows


def _print_summary(summary: dict) -> None:
    for note in summary.get("applied_with_contested_originals", ()):
        print(note)
    diff_error = summary.get("final_diff_error")
    diff = None if diff_error else Path(summary["run_dir"], "final.diff").read_text()
    print()
    if summary.get("runtime_outcome") == "hook_containment" and summary.get("applied_in_place"):
        title = "=== final diff (applied before HOOK_CONTAINMENT) ==="
    elif summary.get("apply_error"):
        title = "=== partial diff (application unconfirmed) ==="
    elif summary.get("applied_incomplete"):
        title = "=== partial diff (applied to repository, run incomplete) ==="
    elif summary.get("already_applied_in_place") and not summary.get("succeeded"):
        title = "=== partial diff (checked bytes already applied) ==="
    elif summary.get("runtime_outcome") == "delivery_refused":
        title = "=== edit kept, not applied ==="
    else:
        title = "=== final diff ===" if summary.get("succeeded") else "=== partial diff (not promoted) ==="
    print(title)
    if diff_error:
        print(f"final.diff export refused: {diff_error}")
    else:
        print(diff or ("(no diff from the run's starting snapshot)" if summary.get("applied_in_place")
                       else "(no changes)"))
    before, after = summary["tests_before"], summary["tests_after"]
    print("=== tests ===" if summary.get("check_source") == "tests" else "=== checks ===")
    from .outcomes import check_label
    print(f"before: {check_label(before)}  after: "
          f"{summary.get('check_outcome', 'not_run').upper()}  ({after['command']})")
    print("=== run summary ===")
    cached = summary.get("cached_tokens")
    share = summary.get("cached_share")
    result_line = summary.get("verification")
    if result_line and summary.get("verification_detail"):
        result_line += f" ({summary['verification_detail']})"
    if result_line and summary.get("test_files_changed"):
        changed = summary["test_files_changed"]
        test_paths = ", ".join(item["path"] for item in changed)
        result_line += f"; {len(changed)} test file{'s' if len(changed) != 1 else ''} changed: {test_paths}"
    for note in ("test_lock_note", "check_lock_note"):
        if result_line and summary.get(note):
            result_line += f"; {summary[note]}"
    provider_records = summary.get("provider_capabilities")
    provider_summary = "not recorded"
    if isinstance(provider_records, dict) and provider_records:
        provider_summary = " | ".join(
            f"{origin}: {record.get('dialect')} ({record.get('reason')}); "
            f"{record.get('reasoning_controls', 'reasoning controls not recorded')}"
            for origin, record in sorted(provider_records.items())
            if isinstance(origin, str) and isinstance(record, dict)
        ) or "not recorded"
    slot_info = summary.get("prompt_cache_slot")
    if isinstance(slot_info, dict):
        slot_reason = str(slot_info.get("reason") or "reason not recorded")
        if slot_info.get("degraded") is True:
            slot_summary = f"degraded: {slot_reason}"
        elif type(slot_info.get("slot")) is int:
            slot_summary = f"pinned to slot {slot_info['slot']} ({slot_reason})"
        else:
            slot_summary = f"not pinned ({slot_reason})"
    else:
        slot_summary = "not recorded"
    limitations = summary.get("limitations")
    limitation_rows = [
        ("limitation", " ".join(item.split())[:160])
        for item in limitations if isinstance(item, str) and item.strip()
    ] if isinstance(limitations, list) else []
    transport_failure = summary.get("provider_transport_failure")
    rows = [
        ("outcome", f"runtime={summary['runtime_outcome']} checks={summary['check_outcome']} "
         f"artifact={summary['artifact']}"),
        *([("result", result_line)] if result_line else []),
        *(("note", note) for note in summary.get("contested_originals", ())),
        *([("test evidence", json.dumps(summary["wrong_test_evidence"], sort_keys=True))]
          if summary.get("wrong_test_evidence") else []),
        *limitation_rows,
        ("engine result", summary.get("engine_result")),
        *_request_fit_rows(summary.get("engine_terminal")),
        ("provider dialects", provider_summary),
        ("prompt-cache slot", slot_summary),
        *([("engine error", summary["engine_error_reason"])] if summary.get("engine_error_reason") else []),
        *([("hook containment", summary["hook_containment"])] if summary.get("hook_containment") else []),
        ("model requests", summary.get("requests")),
        ("provider sends", summary.get("provider_sends")),
        ("request bytes sent", summary.get("request_bytes_sent")),
        ("largest request", f"{summary.get('max_request_bytes')} bytes"),
        ("prompt tokens sent", summary.get("prompt_tokens_sent")),
        ("cached prompt tokens", "not reported by server" if cached is None
         else f"{cached} ({share:.1%})" if share is not None else cached),
        ("completion tokens", summary.get("completion_tokens")),
        ("wall time", f"{summary.get('wall_seconds')} s"),
        ("files changed", ", ".join(summary.get("files_changed") or []) or "none"),
        *([("product files changed", ", ".join(summary.get("product_files_changed") or []) or "none"),
           ("test files changed", f"{len(summary['test_files_changed'])}: " +
            (", ".join(item["path"] for item in summary["test_files_changed"]) or "none"))]
          if "test_files_changed" in summary else []),
        ("run directory", summary["run_dir"]),
    ]
    if isinstance(transport_failure, dict):
        status = transport_failure.get("status")
        status_label = f"HTTP {status}" if type(status) is int else "status unknown"
        last_error = transport_failure.get("last_error")
        error_label = last_error if isinstance(last_error, str) and last_error else "unknown"
        sent = transport_failure.get("request_sent")
        sent_label = "yes" if sent is True else "no" if sent is False else "unknown"
        rows.append(("provider transport", f"{status_label}; last error={error_label}; request sent={sent_label}"))
    resumed = summary.get("resume")
    if isinstance(resumed, dict):
        how = ("faithful replay" if resumed.get("faithful") else
               f"replay went live early at recorded exchange {resumed.get('went_live_at_recorded_exchange')}"
               if resumed.get("went_live_at_recorded_exchange") else "replay incomplete")
        restored = resumed.get("restored_exchanges")
        total = resumed.get("recorded_exchanges")
        if type(restored) is int and type(total) is int and 0 < restored <= total:
            counts = f"restored {restored} from checkpoint, replayed {resumed.get('replayed')}/{total - restored} remaining"
        else:
            counts = f"replayed {resumed.get('replayed')}/{total} recorded"
        rows.append(("resume", f"attempt {resumed.get('attempt')}: {counts} exchanges ({how})"))
    continued = summary.get("continued_from")
    if isinstance(continued, dict):
        rows.append(("continued from", f"{continued.get('run')} ({continued.get('files')} changed files restored, "
                                       f"{continued.get('turns_used')} model turns already used)"))
    if "applied_in_place" in summary:
        label = "applied to repo (incomplete)" if summary.get("applied_incomplete") else "applied to repo"
        rows.append((label, ", ".join(summary["applied_in_place"]) or
                     summary.get("in_place_skipped", "nothing")))
    for merged_file in summary.get("merged_in_place") or []:
        rows.append(("merged with your edits", merged_file))
    parallel = summary.get("parallel")
    if isinstance(parallel, dict):
        measured = parallel.get("measured") or {}
        rows.append(("subframes", len(parallel.get("subframes") or [])))
        rows.append(("subframe speedup", measured.get("speedup")))
        totals = parallel.get("totals") if isinstance(parallel.get("totals"), dict) else {}
        if totals.get("tokens_lower_bound"):
            killed = totals.get("unknown_token_requests")
            rows.append(("subframe tokens", f"lower bound ({killed} killed request(s) with unknown tokens)"))
        for degraded in parallel.get("degraded") or []:
            rows.append(("subframe degrade", f"{degraded['reason']}: {degraded['detail']}"))
    for label, value in rows:
        print(f"{label:>22}: {value}")
    costs = summary.get("route_costs")
    if isinstance(costs, dict):
        print("=== model routes ===")
        print("role          sends discarded   prompt   cached completion estimated cost")
        for role, row in [*costs["roles"].items(), ("total", costs["total"])]:
            cost = row["estimated_cost"]
            display = f"${cost:.6f}" if cost is not None else "unknown"
            counts = {key: "unknown" if row[key] is None else row[key]
                      for key in ("escalated", "prompt_tokens", "cached_tokens", "completion_tokens")}
            print(f"{role:<13} {row['requests']:>5} {counts['escalated']:>9} "
                  f"{counts['prompt_tokens']:>8} {counts['cached_tokens']:>8} "
                  f"{counts['completion_tokens']:>10} {display:>14}")
        if costs.get("unattributed_sends"):
            print(f"{costs['unattributed_sends']} send(s) missing route records; totals unknown")
        if costs.get("all_at_edit_rates") is not None:
            print(f"all at edit rates: ${costs['all_at_edit_rates']:.6f}; "
                  f"estimated savings: ${costs['estimated_savings']:.6f}")
    if summary.get("succeeded"):
        print(result_line or
              "checks passed on the saved candidate; correctness not independently established")
    terminal = summary.get("engine_terminal") or {}
    if terminal.get("reason_code") == "DISCOVERY_SCOPE_NEEDS_TARGET": print(terminal.get("message", ""))
    labels = terminal.get("labels") if isinstance(terminal.get("labels"), dict) else {}
    facts = terminal.get("done_facts") if isinstance(terminal.get("done_facts"), dict) else {}
    print(f"engine evidence: certification={labels.get('certification', 'unknown')}; "
          f"coverage={labels.get('coverage', 'unknown')}; readiness={labels.get('readiness', 'unknown')}; "
          f"unresolved requirements={facts.get('unresolved_gating_items', 'unknown')}")
    from .generated_checks import terminal_lines
    for line in terminal_lines(summary.get("generated_checks")):
        print(line)
    from .skill_usage import terminal_lines as skill_lines
    for line in skill_lines(summary.get("skills")):
        print(line)
    if summary.get("apply_error"):
        print(f"apply error: {summary['apply_error']}")


def _report_error(args: argparse.Namespace, message: str, exit_code: int = 2,
                  *, already_redacted: bool = False) -> int:
    """Keep diagnostics on stderr and supply a JSON result before a summary exists."""
    if not already_redacted:
        from .redaction import redact_output_text

        message = redact_output_text(message)
    print(message, file=sys.stderr)
    if getattr(args, "json", False):
        print(json.dumps({"error": message, "exit_code": exit_code, "succeeded": False}, indent=1))
    return exit_code


def main(argv: list[str] | None = None) -> int:
    # Live progress must reach a pipe or log file as it happens, not only when the run ends.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):  # a replaced stdout (tests, embedding) keeps its own buffering
        pass
    argv = sys.argv[1:] if argv is None else argv
    option_argv = argv[:argv.index("--")] if "--" in argv else argv
    # Detect JSON intent before parsing can fail, even before the flag is reached.
    # Match argparse's abbreviations, but never treat positional text after -- as a flag.
    args = argparse.Namespace(json=any(
        token.startswith("--") and "--json".startswith(token.partition("=")[0])
        for token in option_argv
    ))
    if argv and argv[0] == "doctor":
        parser = build_parser(json_errors=True, doctor_only=True)
        try:
            args = parser.parse_args(argv)
        except ValueError:
            # Argparse includes stray tokens in errors, which can expose a pasted URL or key.
            return _report_error(args, "stateframe doctor: invalid arguments. See stateframe doctor --help.")
        from .doctor import diagnose

        try:
            report = diagnose(args.endpoint, args.model, args.api_key_env)
        except KeyboardInterrupt:
            return _report_error(args, "stateframe: interrupted", 130)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            for name, check in report["checks"].items():
                print(f"{name} [{check['status']}] {check['detail']}")
        return report["exit_code"]

    from .resume import ResumeRefused
    from .runner import RunError

    config_scope = ExitStack()
    try:
        if argv and argv[0] in {"run", "chat", "resume"}:
            from .config import configuration_lock

            # The parser itself reads ambient endpoint and model defaults.
            config_scope.enter_context(configuration_lock)
        parser = build_parser(json_errors=args.json, defer_run_model=True,
                              config_only=bool(argv and argv[0] == "config"))
        args = parser.parse_args(argv)
        chat_args = argparse.Namespace(**vars(args)) if args.command == "chat" else None
        configuration = None
        if args.command in {"run", "chat", "resume"}:
            from .config.resolver import alias_carriers, carrier_scope

            if args.command == "resume":
                config_scope.enter_context(carrier_scope(alias_carriers(os.environ, getattr(args, "_config_flags", {}))))
            else:
                configuration = _configure_run(args, parser, config_scope)
        container_boundary = _container_boundary_for_command(args, configuration)
        _yolo_notice(args)
        refusal = _mutation_platform_refusal(args, configuration)
        if refusal is not None:
            return _report_error(args, f"stateframe: refused: {refusal}")
        if args.command == "contract":
            from . import contract

            if args.schema_version:
                print(contract.schema_version())
                return 0
            document = contract.document(parser)
            if args.json:
                sys.stdout.buffer.write(contract.render(document))
                sys.stdout.flush()
            else:
                print(contract.readable_summary(document))
            return 0
        if args.command == "mutations":
            from . import mutations_cli
            return mutations_cli.dispatch(args)
        if args.command == "inspect":
            from .inspect_run import InspectError, overview, show_send

            try:
                run_dir = args.run_dir.resolve()
                if args.send is None:
                    out = overview(run_dir)
                else:
                    what = ("frame" if args.frame else "bytes" if args.bytes else
                            "messages" if args.messages else "summary")
                    out = show_send(run_dir, args.send, what=what)
            except InspectError as error:
                return _report_error(args, f"stateframe: error: {error}")
            if isinstance(out, bytes):
                sys.stdout.buffer.write(out)
                sys.stdout.flush()
            else:
                print(out)
            return 0
        if args.command == "gc" and args.scratch:
            from .scratch_sweep import sweep_scratch
            messages = []
            result = sweep_scratch(args.roots or None, apply=args.apply, min_idle_hours=args.scratch_min_hours,
                                   printer=messages.append if args.json else print)
            if args.json:
                result["messages"] = messages
                print(json.dumps(result, indent=1, sort_keys=True))
            return 0
        if args.command == "gc":
            from .storage_gc import run_gc
            messages = []
            result = run_gc(args.roots or None, apply=args.apply, older_than_days=args.older_than,
                            keep_last=args.keep_last, include_unfinished=args.include_unfinished,
                            prune_seeds=args.prune_seeds,
                            printer=messages.append if args.json else print)
            if args.json:
                result["messages"] = messages
                print(json.dumps(result, indent=1, sort_keys=True))
            return 0
        if args.command == "rehydrate":
            from .rehydrate import RehydrateError, rehydrate_run
            try:
                result = rehydrate_run(args.run_dir, offline=args.offline, dry_run=args.dry_run)
            except RehydrateError as error:
                print(f"stateframe: rehydrate failed: {error}", file=sys.stderr)
                return 2
            return result.exit_code
        if args.command == "config":
            from .config.cli import dispatch
            from .config import configuration_lock

            with configuration_lock:
                return dispatch(args, home=safe_home())
        if args.command == "hooks":
            from .hook_host import trust_project_hooks
            trust_project_hooks(args.repo, remove=args.remove)
            return 0
        if args.command == "powerups":
            from .powerups_cli import handle as handle_powerups
            return handle_powerups(args)
        if args.command == "resume":
            if ((args.shell is not None or args.shell_sandbox is not None)
                    and (args.shell, args.shell_sandbox) != ("unrestricted", "off")):
                return _report_error(
                    args, "stateframe: refused: repeat both host flags exactly with: "
                    "stateframe resume RUN --shell unrestricted --shell-sandbox off")
            host_authorization = args.yolo or (args.shell, args.shell_sandbox) == ("unrestricted", "off")
            _allow_profile_remote_for_resume(args, config_scope)
            summary = resume_run(args.run_dir, endpoint_url=args.endpoint, api_key_env=args.api_key_env,
                                 max_turns=args.max_turns, model=args.model,
                                 timeout_s=args.timeout, quiet=args.quiet or args.json,
                                 route_cli=args.route, routes_file=args.routes,
                                 keep_checkpoints=args.keep_checkpoints, keep_run_env=args.keep_run_env,
                                 replay_external=args.replay_external,
                                 _yolo_cli=args.yolo,
                                 host_authorization=host_authorization,
                                 _execution_boundary=container_boundary,
                                 printer=(lambda *_: None) if args.json else print)
            if args.json:
                print(json.dumps(summary, indent=1))
            else:
                _print_summary(summary)
            return summary["exit_code"]
        if args.command == "skill":
            from . import skills

            if args.skill_action == "install":
                skill = skills.install(args.path, force=args.force)
                print(f"installed {skill.name} ({skill.skill_md_sha256[:12]})")
            elif args.skill_action == "list":
                for skill in skills.list_installed():
                    print(f"{skill.name}\t{skill.description}\ttools={'yes' if skill.tools_json_sha256 else 'no'}\t{skill.skill_md_sha256}")
            else:
                skills.remove(args.name)
                print(f"removed {args.name}")
            return 0
        endpoint = Endpoint.from_args(args.endpoint, args.model, args.api_key_env)
        if args.command == "chat":
            from . import chat
            base = _run_options(args, endpoint, warn=False)
            base._configuration_checked = True
            base._configuration = configuration
            config_scope.close()
            session = chat.Session(repo=args.repo.resolve(), base=base,
                                   home=(args.session_dir or chat.default_home(args.repo)).resolve(),
                                   task_options=lambda: _chat_task_options(chat_args, parser))
            return chat.repl(session, print_summary=lambda p: _print_summary(json.loads(p.read_text())))
        options = _run_options(args, endpoint, warn=False, execution_boundary=container_boundary)
        options._configuration_checked = True
        options._configuration = configuration
        summary = run(options, printer=(lambda *_: None) if args.json else print)
        if args.json:
            print(json.dumps(summary, indent=1))
        else:
            _print_summary(summary)
        return summary["exit_code"]
    except ResumeRefused as error:
        return _report_error(args, f"stateframe: cannot resume: {error}")
    except (_JSONArgumentError, EndpointKeyEnvironmentError) as error:
        return _report_error(args, f"stateframe: error: {error}", already_redacted=True)
    except Exception as error:
        if any(base.__name__ == "BoundaryRefused" and base.__module__ in {
                "stateframe.engine.kernel_execution_boundary", "kernel_execution_boundary"}
               for base in type(error).__mro__):
            return _report_error(args, f"stateframe: refused: {error.code}")
        if isinstance(error, (EndpointError, RunError, TaskRowError, WorkCopyError, ValueError, OSError)):
            return _report_error(args, f"stateframe: error: {error}")
        raise
    except KeyboardInterrupt:
        return _report_error(args, "stateframe: interrupted", 130)
    finally:
        config_scope.close()


if __name__ == "__main__":
    raise SystemExit(main())
