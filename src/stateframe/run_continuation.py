"""Start the continuation run for a capsule: the stopped run's own settings on the installed engine."""
from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

from . import kept_settings, profiles, run_capsule, runner
from .endpoint import Endpoint
from .engine.kernel_tool_settings import ToolSettings


def _configuration(spec: Mapping[str, object]) -> dict | None:
    """The user's recorded settings. A shipped profile comes from the installed release; the user's own is kept."""
    record = spec.get("configuration")
    if not isinstance(record, dict):
        return None
    if str(spec.get("profile") or profiles.DEFAULT) not in profiles.available():
        return record
    return {key: value for key, value in record.items() if key != "profile"}


def _repository_has_changes(capsule: run_capsule.Capsule) -> list[str]:
    """Restored files that no longer have their starting bytes in the user's repository."""
    repo, parent = Path(str(capsule.spec["repo"])), capsule.source / "parent"
    return [name for name in sorted(capsule.files)
            if run_capsule._original(repo, name) != run_capsule._original(parent, name)]


def _endpoint(spec: Mapping[str, object], model: str | None) -> Endpoint:
    key = spec.get("api_key_env")
    if key and key not in os.environ:
        raise runner.RunError(f"this run was started with --api-key-env {key}, and {key} is not "
                              "set now; set it again, or pass --api-key-env NAME to use another variable")
    return Endpoint.from_args(str(spec["chat_url"]).removesuffix(runner.CHAT_SUFFIX), model or str(spec["model"]), key)


def _options(capsule: run_capsule.Capsule, endpoint: Endpoint, timeout_s: float | None,
             **passed: object) -> runner.RunOptions:
    spec, row = capsule.spec, capsule.spec["public_row"]
    environment = spec["environment"]
    names = [name for name in str(environment.get("STATEFRAME_TASK_ENV_KEYS", "")).split(",") if name]
    protect = spec.get("protect_tests", "all")
    check_cmd = spec.get("check_cmd")
    # The recorded test interpreter can be the stopped run's own environment, which cleanup removes.
    # Its source interpreter is recorded beside it; the new run builds its own environment from that.
    python = str(spec.get("run_env_source_python") or (spec.get("capabilities") or {}).get("test_python") or "")
    if python and Path(python).is_relative_to(capsule.source):
        python = ""
    instructions = spec.get("project_instructions")
    options = runner.RunOptions(
        repo=Path(str(spec["repo"])), task=str(row.get("msg", "")), endpoint=endpoint,
        # The new run counts its own turns, so it gets what the earlier attempts left.
        max_turns=capsule.max_turns - capsule.turns_used if capsule.max_turns else 0,
        test_cmd=None if check_cmd else spec.get("test_cmd"), check_cmd=check_cmd,
        check_source=spec.get("check_source"), runner_kind=str(spec.get("runner_kind") or "auto"),
        protected_test_globs=list(spec.get("protected_test_globs") or ()),
        # "off" is also the default; passing it would claim that the user chose it.
        protect_tests=None if protect == "off" and not row.get("test_wrong_wire") else protect,
        target=row.get("named_target_path"), allow_source_tree=spec.get("allow_source_tree") is True,
        checks=list(row.get("declared_check_files" if spec.get("runner_kind") == "generic" else "public_check_paths")
                    or ()),
        edit_paths=sorted(row.get("files") or ()) if row.get("scoped_edits") is True else [],
        run_dir=run_capsule.continuation_dir(capsule.source),
        in_place=bool(spec.get("in_place")),
        on_incomplete="apply-checked" if spec.get("incomplete_write_policy") == "apply-checked" else "review",
        profile=str(spec.get("profile") or profiles.DEFAULT),
        test_python=python if python and Path(python).exists() else None,
        timeout_s=timeout_s, test_env={name: environment[name] for name in names if name in environment},
        pytest_plugins=environment.get("STATEFRAME_TASK_PYTEST_PLUGINS"),
        tool_settings=ToolSettings.from_dict(spec["tool_settings"]) if "tool_settings" in spec else ToolSettings(),
        instructions=str(instructions["path"]) if isinstance(instructions, dict) and instructions.get("path") else "off",
        no_powerups=True, no_project_hooks=True, python=sys.executable, **passed)
    options._checks_discovered = "visible_acceptance_cases" not in row
    options._configuration = _configuration(spec)
    options._configuration_checked = True
    options._reasoning_budget_flags, _ = kept_settings.kept_budgets(spec)
    options.reasoning_budget_tokens = options._reasoning_budget_flags.pop("--reasoning-budget-tokens", None)
    slot = spec.get("prompt_cache_slot") or {}
    if slot.get("selection") == "explicit" and not kept_settings.moved(spec, endpoint):
        options.slot = slot.get("slot")
    if (spec.get("environment_sources") or {}).get("STATEFRAME_LOG_LEVEL") == "cli:--log-level":
        options.log_level = environment.get("STATEFRAME_LOG_LEVEL")
    options._session_context = capsule.session_context
    options._capsule = capsule
    return options


def start(capsule: run_capsule.Capsule, *, endpoint: Endpoint | None, model: str | None,
          timeout_s: float | None, printer, sizes_today: Mapping[str, str] | None = None, **passed: object) -> dict[str, object]:
    """Run the continuation and return its summary; the stopped run stays exactly as it was."""
    if timeout_s is None:
        given = capsule.timing.get("time_allowance_seconds", runner.resume_module.configured_run_timeout(capsule.spec))
        timeout_s = capsule.timing.get("seconds_left", given)
        if timeout_s is not None and timeout_s <= 0:
            raise runner.resume_module.ResumeRefused(
                "the run used all of its time limit; pass --timeout SECONDS to continue [TIME_LIMIT]. Nothing was changed.")
    if "project_instructions" in capsule.spec:
        try:
            runner.project_instructions.verify_unchanged(capsule.spec["project_instructions"])
        except runner.project_instructions.InstructionsError as error:
            raise runner.resume_module.ResumeRefused(str(error)) from error
    options = _options(capsule, endpoint or _endpoint(capsule.spec, model), timeout_s, **passed)
    if options.in_place and (applied := _repository_has_changes(capsule)):
        # The result is a change against the starting files. Writing it over files that already moved on
        # could leave a tree that no check has seen, so this run stops at the diff.
        options.in_place, options.on_incomplete = False, "review"
        printer(f"your repository already changed {', '.join(applied[:5])}{' and more' if len(applied) > 5 else ''}; "
                "this run will not write to it. Review final.diff when it ends")
    count = len(capsule.files)
    printer(f"continuing {capsule.source} from its last saved step: {count} changed file{'' if count == 1 else 's'} "
            f"restored, {capsule.turns_used} model turns already used, nothing replayed")
    printer(f"the stopped run is not changed; the continuation is in {options.run_dir}")
    if capsule.unreadable:
        steps = "step" if capsule.unreadable == 1 else "steps"
        printer(f"{capsule.unreadable} newer saved {steps} could not be read; continuing from the newest readable one"
                + (f". The files as they were at the stop are in {capsule.live_tree}" if capsule.live_tree else ""))
    if capsule.kept_deletions:
        printer(f"kept {', '.join(capsule.kept_deletions[:5])}{' and more' if len(capsule.kept_deletions) > 5 else ''}: "
                "the stopped run deleted or moved them, but not in a step that was saved")
    if capsule.unfinished and not capsule.unreadable:
        printer("the run stopped in the middle of a step; that step is not included. "
                f"Its files are kept in {capsule.live_tree}" if capsule.live_tree else
                "the run may have made changes after its last saved step; they are not included")
    from .config.resolver import carrier_scope

    settings = kept_settings.kept_settings(capsule.spec, options.endpoint, options._configuration, sizes_today)
    settings.refused += kept_settings.kept_budgets(capsule.spec)[1]
    if settings.sizes_of_today and options._configuration is not None:
        # The recorded settings file names the old size too, and it would win over the shell.
        recorded = options._configuration.get("environment") or {}
        options._configuration = {**options._configuration, "environment": {
            name: value for name, value in recorded.items() if name not in kept_settings.SIZE_NAMES}}
    for line in settings.lines():
        printer(line)
    with carrier_scope(settings.values):
        return runner.run(options, printer=printer)
