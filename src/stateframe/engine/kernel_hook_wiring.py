"""Child-side hook state at action, request, and submission boundaries."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import stat

from kernel_edit_tool_names import PROTOCOL_EDIT_TOOL_NAMES
from kernel_effects import effect_policy_for_run
from kernel_hook_exec import HookRunner
from kernel_hooks import PanelEntry, event_id, matches, render_panel, sanitize

_ACTIVE = None
_CHART_HOOK = "chart-caption-audit"
_CHART_PATHS = ("chart.pgm", "render.py")
_CHART_FILES = ("chart_audit.py", "caption.txt", "rows.json")
# Helper shipped at 25a309ff. Keep executing the exact file the user pinned.
_BASE_CHART_HELPER = "4224a98f75b9cc39dc5a7e708dba2b9273f52631606ac87d6012ccd766b6ea2a"
# Helper shipped at the review base b589bbd0. Existing bundles stay usable across
# the stitch while unrecognized or locally edited helpers remain rejected.
_REVIEW_BASE_CHART_HELPER = "71d07f97947b4e919ef3c0cf5a7afad90c111e24e6e34785623833d591af238a"


def _chart_renderer_invocation(name, args) -> bool:
    """Accept only a direct Python invocation of the constrained chart exporter."""
    if name != "shell" or not isinstance(args, Mapping):
        return False
    command = args.get("command")
    if not isinstance(command, str):
        return False
    try:
        words = shlex.split(command)
    except ValueError:
        return False
    if not words or not re.fullmatch(r"python(?:3(?:\.\d+)?)?", Path(words[0]).name):
        return False
    script_index = 2 if len(words) > 1 and words[1] == "-B" else 1
    if len(words) <= script_index or words[script_index] not in {"render.py", "./render.py"}:
        return False
    remaining = words[script_index + 1:]
    return not remaining or (len(remaining) == 1 and re.fullmatch(r"[AB]{2}", remaining[0]) is not None)


def _workspace_renderer_sha256(root: Path) -> str | None:
    """Hash only a bounded regular render.py without following workspace symlinks."""
    try:
        fd = os.open(root / "render.py", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return None
            with os.fdopen(fd, "rb", closefd=False) as stream:
                source = stream.read(65537)
        finally:
            os.close(fd)
    except OSError:
        return None
    if len(source) > 65536:
        return None
    return hashlib.sha256(source).hexdigest()


def _chart_observer():
    """Standalone source for the pinned hook. Runs with the workspace read-only."""
    import hashlib
    import json
    import os
    import re
    import stat
    import sys

    width, height = 64, 32
    font = {
        "A": ("010", "101", "111", "101", "101"),
        "B": ("110", "101", "110", "101", "110"),
        "0": ("111", "101", "101", "101", "111"),
        "1": ("010", "110", "010", "010", "111"),
    }
    glyphs = {
        label: tuple(bytes(0 if pixel == "1" else 255 for pixel in row) for row in rows)
        for label, rows in font.items()
    }

    def read_file(path, maximum):
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("expected a regular file")
            data = stream.read(maximum + 1)
        if len(data) > maximum:
            raise ValueError("file exceeds the supported size")
        return data

    def neutral_question(caption):
        claim = re.fullmatch(
            rb"Category ([AB]) has a value of (1 unit|(?:[2-9]|10) units)\.\n?", caption
        )
        if claim is None:
            raise ValueError("unsupported central caption claim")
        answer = int(claim[2].split(b" ", 1)[0])
        question = f"What value does category {claim[1].decode('ascii')} show, in units?"
        return question, answer

    def category(question):
        return re.fullmatch(r"What value does category ([AB]) show, in units\?", question)[1]

    def read_visible(pixels, viewport, question):
        if viewport not in ((64, 32), (390, 195), (1440, 720)):
            raise ValueError("unsupported raster viewport")
        # Recognize only exact nearest-neighbor exports of the fixed font and scale.
        # Sampling alone could miss extra marks between the sampled pixels.
        w, h = viewport
        xs = [(x * w + width - 1) // width for x in range(width + 1)]
        ys = [(y * h + height - 1) // height for y in range(height + 1)]
        if viewport != (width, height):
            native = bytearray()
            for y in range(height):
                row = bytes(pixels[ys[y] * w + x] for x in xs[:-1])
                expanded = b"".join(bytes([pixel]) * (xs[x + 1] - xs[x]) for x, pixel in enumerate(row))
                if pixels[ys[y] * w:ys[y + 1] * w] != expanded * (ys[y + 1] - ys[y]):
                    raise ValueError("unsupported marks, scale, or layout")
                native.extend(row)
            pixels = bytes(native)
        expected = bytearray(b"\xff" * len(pixels))

        def mark(x, y, size):
            start = y * width + x
            expected[start:start + size] = bytes(size)

        def glyph(label, x, y):
            for dy, row in enumerate(glyphs[label]):
                start = (y + dy) * width + x
                expected[start:start + len(row)] = row

        mark(12, 21, 41)
        for y in (22, 23):
            mark(12, y, 1)
            mark(52, y, 1)
        glyph("0", 11, 25)
        glyph("1", 48, 25)
        glyph("0", 52, 25)

        rows = {}
        for y in (2, 10):
            observed = tuple(pixels[row * width + 2:row * width + 5] for row in range(y, y + 5))
            label = next((name for name in "AB" if observed == glyphs[name]), None)
            if label is None or label in rows:
                raise ValueError("unrecognized or ambiguous category glyphs")
            bar_start = (y + 1) * width + 12
            bar_width = len(pixels[bar_start:bar_start + 41].split(b"\xff", 1)[0])
            if not 4 <= bar_width <= 40 or bar_width % 4:
                raise ValueError("unsupported bar endpoint")
            glyph(label, 2, y)
            for bar_y in range(y + 1, y + 4):
                mark(12, bar_y, bar_width)
            rows[label] = (bar_width // 4, y, 12 + bar_width)
        if pixels != expected:
            raise ValueError("unsupported marks, scale, or layout")
        value, y, end = rows[category(question)]
        return value, xs[2], ys[y], xs[12], xs[end], xs[52]

    def source_answer(raw_rows, question):
        rows = json.loads(raw_rows)
        values = {}
        if type(rows) is not list or len(rows) != 2:
            raise ValueError("unsupported source rows")
        for row in rows:
            if (type(row) is not list or len(row) != 2 or row[0] not in ("A", "B")
                    or row[0] in values or type(row[1]) is not int or not 1 <= row[1] <= 10):
                raise ValueError("unsupported source rows")
            values[row[0]] = row[1]
        return values[category(question)]

    def compare(revision, question, caption, visible, source):
        chart, label_x, y, start, end, last_tick = visible
        if caption == chart == source:
            finding = "Caption, rendered chart, and source agree."
        elif caption != source and chart == source:
            finding = "Caption answer conflicts with the rendered chart and source."
        elif chart != source and caption == source:
            finding = "Rendered-chart answer conflicts with the caption and source."
        elif caption == chart:
            finding = "Caption and rendered chart agree, but conflict with the source."
        else:
            finding = "Caption, rendered chart, and source answers all differ."
        return (
            f"{revision}. {question}\n"
            f"Independent answers: caption={units(caption)}; rendered chart={units(chart)}; "
            f"source rows={units(source)}. {finding}\n"
            f"Visible category {category(question)} at x={label_x}, y={y} labels the bar from "
            f"x={start} to x={end} (exclusive). The axis spans 0 to 10 units from x={start} to x={last_tick}."
        )

    def units(value):
        return f"{value} unit" if value == 1 else f"{value} units"

    event = json.load(sys.stdin)
    data = event["data"]
    if (event["event"] != "post_tool" or event["hook"] != "chart-caption-audit"
            or data.get("chart_caption_audit") is not True):
        return
    try:
        raster = read_file("chart.pgm", 1440 * 720 + 64)
    except (OSError, ValueError):
        print("chart.pgm: audit abstained because the raster is unavailable or unsupported.")
        return
    raster_sha = hashlib.sha256(raster).hexdigest()
    revision = f"chart.pgm sha256={raster_sha}"
    header = re.match(rb"P5\n([1-9][0-9]{0,4}) ([1-9][0-9]{0,4})\n255\n", raster)
    viewport = None
    if header:
        viewport = (int(header[1]), int(header[2]))
        revision += f" at {viewport[0]}x{viewport[1]}px"

    renderer_sha = None
    if "chart.pgm" in data.get("changed_paths", ()):
        binding = data.get("chart_binding", {})
        candidate = binding.get("renderer") if isinstance(binding, dict) else None
        if isinstance(candidate, str) and re.fullmatch(r"[0-9a-f]{64}", candidate):
            renderer_sha = candidate
    else:
        # An edit to render.py does not establish the provenance of an older raster.
        binding = data.get("chart_binding", {})
        if binding.get("raster") == raster_sha:
            renderer_sha = binding.get("renderer")
    revision += (f"; renderer render.py sha256={renderer_sha}" if renderer_sha
                 else "; renderer revision unverified")
    try:
        rows = read_file(sys.argv[2], 256)
    except (OSError, ValueError):
        print(f"{revision}: audit abstained because the pinned source rows are unavailable or unsupported.")
        return
    revision += f"; rows.json sha256={hashlib.sha256(rows).hexdigest()}"
    try:
        question, caption_answer = neutral_question(read_file(sys.argv[1], 128))
        if viewport is None or len(raster) - header.end() != viewport[0] * viewport[1]:
            raise ValueError("unsupported raster viewport")
        visible = read_visible(raster[header.end():], viewport, question)
    except ValueError as error:
        print(f"{revision}: audit abstained because of {error}.")
        return
    except OSError:
        print(f"{revision}: audit abstained because the pinned caption is unavailable.")
        return
    try:
        source = source_answer(rows, question)
    except (ValueError, RecursionError):
        print(f"{revision}: audit abstained because the pinned source rows are unavailable or unsupported.")
        return
    print(compare(revision, question, caption_answer, visible, source))


def _chart_observer_source():
    import inspect

    return (inspect.getsource(_chart_observer) + "\n\n_chart_observer()\n").encode("utf-8")


def write_chart_audit_bundle(directory: Path) -> Path:
    """Create a --hooks bundle beside the author's caption.txt and immutable rows.json.

    The fixture exports chart.pgm from render.py. The baseline P5 viewport is 64x32,
    with A and B in either order, black 3x5 glyphs, and a linear 0-10 unit axis.
    Exact nearest-neighbor exports at 390x195 and 1440x720 are supported.
    Caption: Category A has a value of 4 units. Rows: [["A", 4], ["B", 7]].
    """
    helper, caption, rows = _CHART_FILES
    for path in (caption, rows):
        if not (directory / path).is_file():
            raise ValueError(f"chart audit bundle needs {path} in {directory}")
    config = directory / "chart-caption-audit.json"
    if config.exists():
        raise FileExistsError(config)
    with (directory / helper).open("xb") as stream:
        stream.write(_chart_observer_source())
    with config.open("x", encoding="utf-8") as stream:
        json.dump({"schema": "stateframe-hooks/1", "hooks": [{
            "name": _CHART_HOOK, "event": "post_tool", "changed": True,
            "paths": _CHART_PATHS, "argv": ("{python}", *_CHART_FILES),
            "files": _CHART_FILES, "network": "none", "writes": "none",
        }]}, stream, indent=2)
        stream.write("\n")
    return config


def _rich_chart_request_fits(capture, runtime, body, *, dialect, reasoning_mode):
    from kernel_cache_layout_candidate import final_layout_mode
    from kernel_capacity_retry import compact_tool_prose
    from kernel_frame_allocation_capture import normalize_framefit5_candidate_body
    from kernel_request_budget import _request_token_meter
    from kernel_request_candidate import candidate_source_plan
    from kernel_working_set_live import (
        STABLE_FIRST_ENV, _source_plan_with_deferred_omissions, live_measure,
        source_request_context,
    )
    from kernel_working_set_prepare import _violations
    from kernel_working_set_render import _slot_modes, preview_assignment
    from kernel_working_set_shadow import PreparationSnapshot, freeze_shadow

    preview = copy(runtime)
    preview._request_source_closure = _source_plan_with_deferred_omissions(
        deepcopy(candidate_source_plan(capture, runtime))
    )
    priced = normalize_framefit5_candidate_body(deepcopy(body), capture=capture, runtime=preview)
    source_first, _ = source_request_context(priced, preview, None)
    limits = getattr(capture, "_capacity_retry_limits", None)
    # The allocator can compact tool prose for a capacity retry. Price that
    # representation with every source slot intact before dropping the chart.
    if limits is not None:
        compact_tool_prose(priced)
    snapshot = freeze_shadow(priced, preview, request_id=capture.request_id,
                             dialect=dialect, reasoning_mode=reasoning_mode, source_first=source_first)
    if not isinstance(snapshot, PreparationSnapshot):
        return False
    ceiling = getattr(runtime, "frame_ceiling", None)
    layouts = ("plain",)
    if final_layout_mode() == "on":
        layouts += ("final_cache",)
        if os.environ.get(STABLE_FIRST_ENV, "off").strip().lower() == "on":
            layouts += ("stable_first",)
    snapshot = replace(snapshot, frame_limit=ceiling if type(ceiling) is int and ceiling > 0 else None,
                       layouts=layouts)
    if limits is not None:
        snapshot = replace(snapshot, byte_cap=min(snapshot.byte_cap, limits.max_request_bytes),
                           prompt_limit=min(snapshot.prompt_limit, limits.max_prompt_tokens))
    assignment = {slot.key: _slot_modes(snapshot, slot)[0] for slot in snapshot.slots}
    measure = live_measure(_request_token_meter(runtime, capture))
    # The ordinary allocator owns the actual certificate and any later fallback.
    for layout in snapshot.layouts:
        rendered = preview_assignment(snapshot, assignment, layout)
        measured = measure(rendered.wire)
        if not measured.contract_valid or _violations(snapshot, rendered, measured):
            return False
    return True


@contextmanager
def _chart_hook_payload(chart_hook, binding):
    if chart_hook is None:
        yield
        return
    import kernel_hook_exec

    build_payload = kernel_hook_exec.build_payload

    def build(event, hook, *, data, **fields):
        # Add activation before the runner hashes and tapes the observer input.
        if hook is chart_hook:
            data = {**data, "chart_caption_audit": True}
            if binding:
                data["chart_binding"] = binding
        return build_payload(event, hook, data=data, **fields)

    kernel_hook_exec.build_payload = build
    try:
        yield
    finally:
        kernel_hook_exec.build_payload = build_payload


def active_wiring():
    if _ACTIVE is None:
        raise RuntimeError("hook checkpoint restored without an active runner")
    return _ACTIVE


class HookBlockedError(RuntimeError):
    """A submission was vetoed where no model action can recover it."""


@dataclass(frozen=True)
class DispatchOutcome:
    status: str
    executed: bool
    exit_code: int | None
    applied_paths: tuple[str, ...] | None
    deleted_paths: tuple[str, ...] = ()


def _product_version() -> str:
    """Read the adjacent product version without importing its package in the child."""
    source = Path(__file__).resolve().parent.parent / "__init__.py"
    for statement in ast.parse(source.read_text(encoding="utf-8")).body:
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and statement.targets[0].id == "__version__"
            and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        ):
            return statement.value.value
    raise RuntimeError("product version is unavailable for hook payloads")


def _stop_check_facts(runtime):
    """Describe the newest check run. With several test files, its worst file decides the result."""
    from kernel_check_receipts import latest_run

    result, files = latest_run(runtime)
    if result is None:
        return {}
    keys = ("receipt_id", "status", "outcome", "revision", "exit_code",
            "execution_complete", "termination_reason", "counts")
    facts = {key: result[key] for key in keys if key in result}
    if len(files) < 2:
        return facts
    counts = [row.get("counts") for row in files]
    if all(isinstance(value, Mapping) and value for value in counts):
        shared = set.intersection(*(set(value) for value in counts))
        facts["counts"] = {key: sum(value[key] for value in counts) for key in counts[0] if key in shared}
    facts["files"] = [
        {key: row[key] for key in ("selector", "receipt_id", "status", "outcome", "exit_code") if key in row}
        for row in files
    ]
    return facts


class HookWiring:
    def __init__(self, run_dir, hooks, spec, *, replay):
        global _ACTIVE
        self.run_dir = Path(run_dir)
        self.hooks = hooks
        self.spec = spec
        self.replay = replay
        self.runner = None
        self.runtime = None
        self.protected_paths = hooks.protected_repo_paths(Path(spec["repo"]))
        self.state = {
            "stop_count": 0,
            "block_counts": {},
            "pending_notes": {},
            "pending_ids": {},
            "consumed_ids": [],
            "gate": None,
        }
        raw_context = spec["hooks"].get("start_context", ())
        if (
            not isinstance(raw_context, (list, tuple))
            or len(raw_context) > 16
            or any(
                type(entry) is not dict
                or set(entry) != set(PanelEntry.__dataclass_fields__)
                or any(type(value) is not str for value in entry.values())
                or len(entry["text"].encode("utf-8")) > 2048
                for entry in raw_context
            )
        ):
            raise ValueError("invalid pinned hook start context")
        self.start_context = tuple(PanelEntry(**entry) for entry in raw_context)
        start_ids = []
        for entry in self.start_context:
            match = next(
                (
                    index
                    for index, hook in enumerate(hooks.definitions)
                    if hook.name == entry.hook and hook.event == entry.event
                ),
                None,
            )
            if (
                match is None
                or entry.kind != "start"
                or entry.event not in {"session_start", "prompt_submit"}
            ):
                raise ValueError("hook start context has no matching start hook")
            start_ids.append(event_id(spec["run_identity_seed"], entry.event, match))
        self.start_ids = tuple(start_ids)
        self._actions = {}
        self.state["actions"] = self._actions
        self._last_panel = None
        self._panel_admission = None
        self._chart_panel_included = False
        self._chart_panel_suppressed = False
        self._chart_fallback_panel = None
        self._chart_panel_request_id = None
        self._working_set_prepare = None
        self._legacy_fit_replies = None
        self._legacy_fit_sources = None
        self._chart_hook = None
        if spec.get("environment", {}).get("STATEFRAME_R200_F070_TURN_CAPTIONS_CENTRAL") == "on":
            chart_helpers = {
                _BASE_CHART_HELPER,
                _REVIEW_BASE_CHART_HELPER,
                hashlib.sha256(_chart_observer_source()).hexdigest(),
            }
            for hook in hooks.for_event("post_tool"):
                if (
                    hook.name == _CHART_HOOK and hook.changed and hook.paths == _CHART_PATHS
                    and hook.network == hook.writes == "none" and hook.argv[1:] == _CHART_FILES
                    and tuple(item.relative for item in hook.files) == _CHART_FILES
                    and hook.files[0].sha256 in chart_helpers
                ):
                    self._chart_hook = hook
        _ACTIVE = self

    def __reduce__(self):
        # Checkpoints restore the live child runner and refill only its serializable state.
        return active_wiring, ()

    def bind(self, root, row, baseline_tests, shell, runtime):
        if self.runner is not None:
            raise RuntimeError("hook workspace is already bound")
        policy = (
            shell.policy
            if shell is not None and getattr(shell, "root", None) is not None
            else effect_policy_for_run(
                root, row, baseline_tests, hook_paths=self.protected_paths
            )
        )
        self._open_runner(root, runtime, policy)
        if self._chart_hook is not None:
            from kernel_read_receipts import enabled as working_set_enabled
            if working_set_enabled():
                import kernel_working_set_live
                self._working_set_prepare = kernel_working_set_live.prepare_live
                kernel_working_set_live.prepare_live = self._prepare_working_set_with_chart
            else:
                import kernel_execution_reply_budget
                import kernel_frame_source_snapshot
                self._legacy_fit_replies = kernel_execution_reply_budget.fit_execution_replies
                self._legacy_fit_sources = kernel_frame_source_snapshot.fit_recent_read_windows
                kernel_execution_reply_budget.fit_execution_replies = self._fit_legacy_replies_with_chart
                kernel_frame_source_snapshot.fit_recent_read_windows = self._fit_legacy_sources_with_chart
        runtime.journal.emit(
            "user_hook_config",
            digest=self.hooks.digest,
            count=len(self.hooks.definitions),
            dispatch=False,
        )

    def _open_runner(self, root, runtime, policy):
        self.runner = HookRunner(
            self.run_dir,
            self.hooks,
            bundle_dir=self.run_dir / "hook-bundle",
            workspace=root,
            shell_network=self.spec["tool_settings"]["shell_network"],
            run_seed=self.spec["run_identity_seed"],
            run_id=runtime.journal.run_id,
            version=_product_version(),
            replay=self.replay,
            effect_policy=policy,
            protected_paths=self.protected_paths,
        )
        self.runtime = runtime
        runtime._hook_wiring = self

    def rebind_after_checkpoint(self, root, row, baseline_tests, runtime):
        """Replace setup's workspace binding after checkpoint files and frame are restored."""
        if self.runner is None:
            raise RuntimeError("hook workspace is not bound")
        self.runner.close()
        self.runner = None
        self._actions = self.state["actions"]
        policy = effect_policy_for_run(root, row, baseline_tests,
                                       hook_paths=self.protected_paths)
        self._open_runner(root, runtime, policy)

    def _record_runs(self, result):
        for run in result.runs:
            self.runtime.journal.emit(
                "user_hook_run",
                hook_event_id=run.event_id,
                hook=run.hook,
                hook_event=run.event,
                decision=run.outcome.decision,
                error_code=run.outcome.error_code,
                replayed=run.replayed,
                skipped=run.skipped,
                dispatch=False,
            )

    def protected(self, path):
        if self.runner is None:
            raise RuntimeError("hook workspace is not bound")
        try:
            candidate = Path(path)
            if not candidate.is_absolute():
                candidate = self.runner.workspace / candidate
            relative = (
                candidate.absolute().relative_to(self.runner.workspace).as_posix()
            )
        except ValueError:
            return False
        if relative in self.protected_paths:
            return True
        try:
            resolved = candidate.resolve().relative_to(self.runner.workspace).as_posix()
        except (OSError, ValueError):
            return False
        if resolved in self.protected_paths:
            return True
        try:
            info = os.lstat(candidate)
        except (FileNotFoundError, OSError):
            return False
        if not stat.S_ISREG(info.st_mode):
            return False
        for name in self.protected_paths:
            try:
                protected = os.lstat(self.runner.workspace / name)
            except FileNotFoundError:
                continue
            if stat.S_ISREG(protected.st_mode) and (info.st_dev, info.st_ino) == (
                protected.st_dev,
                protected.st_ino,
            ):
                return True
        return False

    def admitted(self, name, args, shell, agent_tools):
        if name == "shell" and shell is not None:
            from kernel_shell_policy import ShellPolicyRefused, admit_shell

            try:
                admit_shell(args.get("command"), shell.settings)
            except ShellPolicyRefused:
                return False
            timeout = args.get("timeout_seconds", 120)
            return type(timeout) is int and 1 <= timeout <= 600
        custom = (
            agent_tools.custom.get(name)
            if agent_tools is not None and name in agent_tools.custom
            else None
        )
        if custom is not None:
            from kernel_custom_tools import CustomToolError

            # Admit with the arguments dispatch will use: MCP owns its declared arguments (including any
            # `why`), command tools get the engine-added rationale removed. A mismatch would send an
            # MCP call down the not-admitted route, which executes without the pre_tool hook.
            tool_args = (args if getattr(custom, "server", None) is not None
                         else {key: value for key, value in args.items() if key != "why"})
            try:
                custom.build_argv(tool_args)
                custom.verify_executable()
            except CustomToolError:
                return False
        return True

    def pre_action(self, name, args, call_id):
        if call_id in self._actions:
            return self._actions[call_id]["refusal"]
        if self.runner is None:
            raise RuntimeError("hook workspace is not bound")
        paths = tuple(
            str(args[key])
            for key in ("path", "source", "destination")
            if isinstance(args.get(key), str)
        )
        result = self.runner.run_event(
            "pre_tool",
            boundary=f"pre_tool:{call_id}",
            data={"tool": name, "call_id": call_id, "args": args, "paths": paths},
            match={"tool": name, "arg_paths": paths},
        )
        self._record_runs(result)
        refusal = (
            f"REFUSED {result.deny_code}: {result.deny_hook}: {result.reason}"
            if result.decision == "deny"
            else None
        )
        action = {
            "name": name,
            "args": args,
            "refusal": refusal,
        }
        if self._chart_hook is not None and _chart_renderer_invocation(name, args):
            action["chart_renderer_before"] = _workspace_renderer_sha256(self.runner.workspace)
        self._actions[call_id] = action
        return refusal

    def dispatch_outcome(self, name, call_id, runtime) -> DispatchOutcome:
        action = self._actions.get(call_id)
        if action is None:
            return DispatchOutcome("refused", False, None, ())
        if action["refusal"]:
            return DispatchOutcome("denied", False, None, ())

        pending = getattr(getattr(runtime, "step_ledger", None), "pending", None)
        receipts = ()
        if (
            isinstance(pending, Mapping)
            and pending.get("tool_call_id") == call_id
            and isinstance(pending.get("receipts"), list)
        ):
            receipts = tuple(
                receipt for receipt in pending["receipts"]
                if isinstance(receipt, Mapping)
            )

        result_classes = tuple(
            str(receipt.get("result_class", receipt.get("status", ""))).upper()
            for receipt in receipts
        )
        status = "failed" if any(
            value in {
                "FAILED", "FAIL", "RED", "ERROR", "HARNESS_ERROR",
                "HARNESS_CONTRACT", "HARNESS_TRANSPORT", "TIMEOUT",
                "UNRUNNABLE", "ENVIRONMENT_BLOCKED", "EXECUTION_FAILED",
            }
            or value.endswith(("_FAILED", "_ERROR"))
            for value in result_classes
        ) else "refused" if any(
            value.startswith(("REFUSED", "REJECTED", "UNKNOWN_TOOL", "NOT_EDITABLE"))
            for value in result_classes
        ) else "ok"

        exit_code = None
        if (
            name == "shell"
            or name.startswith("mcp_")
            or name in getattr(getattr(self, "agent_tools", None), "names", ())
        ):
            from kernel_tool_tape import tape_for_run

            recorded = tape_for_run().lookup(call_id)
            if recorded is not None and recorded.completed:
                exit_code = recorded.exit_code
                if exit_code not in (None, 0) and status == "ok":
                    status = "failed"

        recorded_paths = action.get("applied_paths")
        recorded_deleted = action.get("deleted_paths", frozenset())
        if recorded_paths is not None:
            applied_paths = tuple(sorted(recorded_paths))
            deleted_paths = tuple(sorted(recorded_deleted))
        else:
            applied: set[str] = set()
            deleted: set[str] = set()
            for receipt in receipts:
                result_class = str(
                    receipt.get("result_class", receipt.get("status", ""))
                ).upper()
                if result_class != "APPLIED":
                    continue
                target_path = receipt.get("target_path")
                if isinstance(target_path, str) and target_path:
                    applied.add(self._relative_effect_path(target_path))
                for field in ("changed_paths", "changed_files"):
                    values = receipt.get(field, ())
                    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
                        continue
                    for value in values:
                        path = value.get("path") if isinstance(value, Mapping) else value
                        if isinstance(path, str) and path:
                            applied.add(self._relative_effect_path(path))
                effects = receipt.get("effects", ())
                if isinstance(effects, (list, tuple)):
                    for effect in effects:
                        if not isinstance(effect, Mapping):
                            continue
                        path = effect.get("path")
                        if isinstance(path, str) and path:
                            relative = self._relative_effect_path(path)
                            applied.add(relative)
                            if effect.get("after") is None:
                                deleted.add(relative)
            if applied:
                applied_paths = tuple(sorted(applied))
                deleted_paths = tuple(sorted(deleted))
            elif status in {"refused", "failed"} or not self._may_write_workspace(name):
                applied_paths, deleted_paths = (), ()
            else:
                applied_paths, deleted_paths = None, ()

        return DispatchOutcome(status, status != "refused", exit_code,
                               applied_paths, deleted_paths)

    def _relative_effect_path(self, raw_path: str) -> str:
        candidate = Path(raw_path)
        if candidate.is_absolute():
            try:
                candidate = candidate.resolve(strict=False).relative_to(
                    self.runner.workspace.resolve()
                )
            except (OSError, ValueError) as error:
                raise ValueError("applied hook effect path is outside the workspace") from error
        relative = candidate.as_posix()
        if relative in {"", "."} or relative.startswith("../"):
            raise ValueError("applied hook effect path is outside the workspace")
        return relative

    def _may_write_workspace(self, name: str) -> bool:
        return (
            name in {
                "edit", "str_replace", "insert_before", "replace_module",
                "file_create", "file_delete", "file_move", "shell",
                *PROTOCOL_EDIT_TOOL_NAMES,
            }
            or name in getattr(getattr(self, "agent_tools", None), "names", ())
        )

    def finalize_action(
        self, name, args, call_id, reply, runtime, bolt, created,
        *, outcome: DispatchOutcome,
    ):
        if self.runner is None:
            raise RuntimeError("hook workspace is not bound")
        self._last_panel = None
        self._chart_panel_included = False
        self._chart_panel_suppressed = False
        self._chart_fallback_panel = None
        action = self._actions.pop(call_id, {})
        changed_paths = outcome.applied_paths or ()
        chart_match = self._chart_hook is not None and matches(
            self._chart_hook, tool=name, changed_paths=changed_paths,
            deleted_paths=outcome.deleted_paths,
        )
        raster_changed = self._chart_hook is not None and (
            "chart.pgm" in changed_paths or "chart.pgm" in outcome.deleted_paths
        )
        if raster_changed:
            self.state.pop("chart_binding", None)
        if chart_match or raster_changed:
            self.state["pending_notes"].pop(_CHART_HOOK, None)
            self.state["pending_ids"].pop(_CHART_HOOK, None)
        binding = self.state.get("chart_binding")
        if raster_changed:
            before = action.get("chart_renderer_before")
            if (chart_match and isinstance(before, str)
                    and _workspace_renderer_sha256(self.runner.workspace) == before):
                # The exact exporter ran while render.py stayed byte-identical.
                # Resizers and arbitrary shell edits remain unverified.
                binding = {"renderer": before}
            else:
                binding = None
        with _chart_hook_payload(self._chart_hook if chart_match else None, binding):
            result = self.runner.run_event(
                "post_tool",
                boundary=f"post_tool:{call_id}",
                data={
                    "tool": name,
                    "call_id": call_id,
                    "args": args,
                    "status": outcome.status,
                    "executed": outcome.executed,
                    "exit_code": outcome.exit_code,
                    "output": reply,
                    "changed_paths": changed_paths,
                    "deleted_paths": outcome.deleted_paths,
                },
                match={
                    "tool": name,
                    "changed_paths": changed_paths,
                    "deleted_paths": outcome.deleted_paths,
                    "applied_paths_available": outcome.applied_paths is not None,
                },
                label=f"after {name}, call {call_id}",
                before_writers=self._chart_hook,
            )
        self._record_runs(result)
        for entry in result.entries:
            if raster_changed and chart_match and entry.hook == _CHART_HOOK:
                identity = re.match(r"chart\.pgm sha256=([0-9a-f]{64})(?: at \d+x\d+px)?; "
                                    r"renderer render\.py sha256=([0-9a-f]{64})", entry.text)
                if identity:
                    self.state["chart_binding"] = {"raster": identity[1], "renderer": identity[2]}
            if chart_match and entry.hook == _CHART_HOOK and (
                hashlib.sha256(entry.text.encode()).hexdigest()
                == self.state.get("chart_audit_delivered_sha256")
            ):
                continue
            self.state["pending_notes"][entry.hook] = vars(entry)
            matching = next(
                (
                    run.event_id
                    for run in reversed(result.runs)
                    if run.hook == entry.hook
                ),
                None,
            )
            if matching is not None:
                self.state["pending_ids"][entry.hook] = matching
        for writer in result.writes:
            from kernel_shell_tool import ShellReply, publish_effects

            receipt = ShellReply(
                f"{writer.hook} changed {', '.join(effect.path for effect in writer.authorized)}",
                tuple(writer.reconciliation.applied),
            )
            # A formatter that changed nothing has no effect to publish. Its empty receipt would be
            # taken as the result of the edit it followed, and the run would stop.
            if receipt.applied:
                publish_effects(receipt, runtime, bolt, created, name=f"hook:{writer.hook}")
            parts = []
            if writer.authorized:
                parts.append(
                    f"{writer.hook} changed "
                    + ", ".join(effect.path for effect in writer.authorized)
                )
            if writer.restored:
                parts.append(
                    f"restored {len(writer.restored)} unauthorized hook effects"
                )
            if parts:
                previous = self.state["pending_notes"].get(writer.hook)
                text = sanitize(
                    (previous["text"] + "\n" if previous else "") + "\n".join(parts),
                    limit=2048,
                ).text
                self.state["pending_notes"][writer.hook] = vars(
                    PanelEntry(
                        "note",
                        writer.hook,
                        "post_tool",
                        f"after {name}, call {call_id}",
                        text,
                    )
                )
                matching = next(
                    (
                        run.event_id
                        for run in reversed(result.runs)
                        if run.hook == writer.hook
                    ),
                    None,
                )
                if matching is not None:
                    self.state["pending_ids"][writer.hook] = matching
        return result

    def note_applied(self, call_id, paths, *, deleted_paths=()):
        action = self._actions.get(call_id)
        if action is not None:
            action["applied_paths"] = frozenset(
                set(action.get("applied_paths", ()))
                | {self._relative_effect_path(path) for path in paths}
            )
            action["deleted_paths"] = frozenset(
                set(action.get("deleted_paths", ()))
                | {self._relative_effect_path(path) for path in deleted_paths}
            )

    def panel(self, runtime=None):
        active_capture = getattr(runtime, "_active_capture", None)
        capacity_refit = getattr(active_capture, "_capacity_retry_limits", None) is not None
        request_id = getattr(active_capture, "request_id", None)
        # The primary send consumed its pending notes. Keep its chart admission
        # decision for a refit of the same logical request, including ordinary
        # notes in the fallback. A later request must build from its own pending notes.
        if (capacity_refit and self._chart_panel_included
                and self._last_panel is not None
                and type(request_id) is str and request_id
                and request_id == self._chart_panel_request_id):
            panel = self._chart_fallback_panel if self._chart_panel_suppressed else self._last_panel
            return panel.message
        self._last_panel = None
        self._chart_panel_included = False
        self._chart_panel_suppressed = False
        self._chart_fallback_panel = None
        self._chart_panel_request_id = None
        chart = self.state["pending_notes"].get(_CHART_HOOK) if self._chart_hook else None
        entries = (
            *self.start_context,
            *(PanelEntry(**entry) for entry in self.state["pending_notes"].values()
              if entry is not chart),
        )
        if not entries and chart is None:
            return None
        meter = getattr(runtime, "_request_token_meter", None)
        bind_tokenizer_auth = getattr(meter, "bind_tokenizer_auth", None)
        if callable(bind_tokenizer_auth):
            from kernel_request_diet import request_tokenizer_credentials
            bind_tokenizer_auth(*request_tokenizer_credentials())

        def count(content):
            if meter is not None:
                try:
                    measured = meter.count_text_exact(content)
                except (OSError, RuntimeError, TimeoutError, TypeError, ValueError):
                    measured = None
                if isinstance(measured, int) and measured >= 0:
                    return measured
            return len(content.encode("utf-8"))

        if chart is not None:
            panel = render_panel((*entries, PanelEntry(**chart)), room_tokens=None, count_tokens=count)
            if panel.message is not None and panel.omitted_bytes == 0:
                panel = replace(panel, message={
                    **panel.message,
                    "_request_budget_reservation": "required_truth",
                })
                self._chart_panel_included = True
                self._chart_fallback_panel = render_panel(entries, room_tokens=None, count_tokens=count)
                self._last_panel = panel
                self._chart_panel_request_id = (
                    request_id if type(request_id) is str and request_id else None
                )
                return panel.message
        self._last_panel = render_panel(entries, room_tokens=None, count_tokens=count)
        return self._last_panel.message

    def _prepare_working_set_with_chart(self, capture, runtime, body, **settings):
        if self._chart_panel_included and self._last_panel.message in body["messages"]:
            try:
                fit_settings = {
                    name: settings[name]
                    for name in ("dialect", "reasoning_mode")
                    if name in settings
                }
                fits = _rich_chart_request_fits(capture, runtime, body, **fit_settings)
            except (OSError, RuntimeError, TimeoutError, TypeError, ValueError):
                fits = False
            self._chart_panel_suppressed = not fits
            if not fits:
                body = {**body, "messages": list(body["messages"])}
                self._remove_chart_panel(body["messages"])
        return self._working_set_prepare(capture, runtime, body, **settings)

    def _chart_panel_index(self, messages):
        if self._chart_panel_included and isinstance(messages, list):
            panel = self._last_panel.message
            return next((index for index, message in enumerate(messages)
                         if isinstance(message, Mapping) and message.get("role") == panel["role"]
                         and message.get("content") == panel["content"]), None)
        return None

    def _remove_chart_panel(self, messages):
        index = self._chart_panel_index(messages)
        if index is None:
            return False
        fallback = self._chart_fallback_panel.message
        if fallback is None:
            del messages[index]
        else:
            messages[index] = {**messages[index], "content": fallback["content"]}
        return True

    def _fit_legacy_replies_with_chart(self, body, *, max_request_bytes, measure_bytes,
                                       max_request_tokens=None, measure_tokens=None):
        messages = body.get("messages")
        if self._chart_panel_index(messages) is not None and (
            self._chart_panel_suppressed or measure_bytes() > max_request_bytes
            or (max_request_tokens is not None and measure_tokens is not None
                and measure_tokens() > max_request_tokens)
        ):
            self._remove_chart_panel(messages)
            self._chart_panel_suppressed = True
        return self._legacy_fit_replies(
            body, max_request_bytes=max_request_bytes, measure_bytes=measure_bytes,
            max_request_tokens=max_request_tokens, measure_tokens=measure_tokens,
        )

    def _fit_legacy_sources_with_chart(self, body, windows, *, fits, candidate_nonfit=None, **settings):
        if self._chart_panel_index(body.get("messages")) is None:
            return self._legacy_fit_sources(body, windows, fits=fits,
                                            candidate_nonfit=candidate_nonfit, **settings)

        def fits_with_fallback(trial):
            if fits(trial):
                return True
            return self._remove_chart_panel(trial["messages"]) and fits(trial)

        def nonfit_with_fallback(trial):
            if self._chart_panel_suppressed:
                self._remove_chart_panel(trial["messages"])
            if candidate_nonfit is None or not candidate_nonfit(trial):
                return False
            return not self._remove_chart_panel(trial["messages"]) or candidate_nonfit(trial)

        fitted = self._legacy_fit_sources(body, windows, fits=fits_with_fallback,
                                          candidate_nonfit=nonfit_with_fallback, **settings)
        if self._chart_panel_index(fitted.get("messages")) is None:
            self._chart_panel_suppressed = True
        return fitted

    def sent(self, wire=None, request_id=None):
        admission = self._panel_admission
        if wire is not None and (self.start_ids or self.state["pending_ids"]):
            try:
                body = json.loads(wire)
                messages = body.get("messages", ())
            except (TypeError, ValueError, RecursionError):
                body, messages = None, ()
            identity = admission.get("identity") if isinstance(admission, Mapping) else None
            admitted = 0
            if (
                isinstance(identity, Mapping)
                and admission.get("request_id") == request_id
                and isinstance(messages, list)
                and type(identity.get("index")) is int
                and 0 <= identity["index"] < len(messages)
            ):
                message = messages[identity["index"]]
                content = message.get("content") if isinstance(message, dict) else None
                if (
                    isinstance(content, str)
                    and message.get("role") == identity.get("role")
                    and hashlib.sha256(content.encode("utf-8")).hexdigest()
                    == identity.get("content_sha256")
                ):
                    admitted = len(content.encode("utf-8"))
            requested = int(admission.get("requested_bytes", 0)) if isinstance(
                admission, Mapping
            ) else 0
            ids = (*self.start_ids, *self.state["pending_ids"].values())
            if self._chart_hook is not None and _CHART_HOOK in self.state["pending_ids"]:
                chart_id = self.state["pending_ids"][_CHART_HOOK]
                chart_text = self.state["pending_notes"][_CHART_HOOK]["text"].encode()
                if not self._chart_panel_included or self._chart_panel_suppressed:
                    ids = tuple(ident for ident in ids if ident != chart_id)
                    self.runner.record_delivery(
                        (chart_id,), request_id=request_id, admitted_bytes=0,
                        omitted_bytes=len(chart_text), dropped=True,
                    )
                elif admitted:
                    self.state["chart_audit_delivered_sha256"] = hashlib.sha256(chart_text).hexdigest()
            if ids:
                self.runner.record_delivery(
                    ids,
                    request_id=request_id,
                    admitted_bytes=admitted,
                    omitted_bytes=max(0, requested - admitted),
                    dropped=admitted == 0,
                )
            self.state["consumed_ids"].extend(self.state["pending_ids"].values())
        self._panel_admission = None
        self.state["pending_notes"].clear()
        self.state["pending_ids"].clear()
        if not self._chart_panel_included:
            self._last_panel = None
            self._chart_panel_suppressed = False
            self._chart_fallback_panel = None

    def admit_panel(self, body, wire, request_id):
        """Carry the typed panel's exact identity to the physical send boundary."""
        if type(request_id) is not str or not request_id:
            raise ValueError("hook panel admission requires a request id")
        messages = body.get("messages") if isinstance(body, Mapping) else None
        typed = [
            (index, message)
            for index, message in enumerate(messages if isinstance(messages, list) else ())
            if isinstance(message, Mapping)
            and message.get("_request_budget_section") == "user_hooks"
        ]
        identity = None
        if len(typed) > 1:
            raise ValueError("request contains multiple typed user hook panels")
        if typed:
            index, message = typed[0]
            content = message.get("content")
            role = message.get("role")
            if not isinstance(content, str) or not isinstance(role, str):
                raise ValueError("typed user hook panel has invalid content")
            identity = {
                "index": index,
                "role": role,
                "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            }
        elif self._chart_panel_included:
            # The working-set allocator can strip the private section marker
            # before this boundary. Match the full panel rendered by this wiring.
            panel = self._chart_fallback_panel if self._chart_panel_suppressed else self._last_panel
            expected = panel.message
            located = [
                index for index, message in enumerate(messages if isinstance(messages, list) else ())
                if expected is not None and isinstance(message, Mapping)
                and message.get("role") == expected["role"]
                and message.get("content") == expected["content"]
            ]
            if len(located) == 1:
                identity = {
                    "index": located[0],
                    "role": expected["role"],
                    "content_sha256": hashlib.sha256(expected["content"].encode("utf-8")).hexdigest(),
                }
        elif (
            isinstance(self._panel_admission, Mapping)
            and self._panel_admission.get("request_id") == request_id
            and isinstance(self._panel_admission.get("identity"), Mapping)
        ):
            carried = self._panel_admission["identity"]
            wire_messages = json.loads(wire).get("messages", ())
            index = carried.get("index")
            if isinstance(wire_messages, list) and type(index) is int and 0 <= index < len(wire_messages):
                message = wire_messages[index]
                content = message.get("content") if isinstance(message, Mapping) else None
                if (
                    isinstance(content, str)
                    and isinstance(message, Mapping)
                    and message.get("role") == carried.get("role")
                    and hashlib.sha256(content.encode("utf-8")).hexdigest()
                    == carried.get("content_sha256")
                ):
                    identity = dict(carried)
        panel = self._chart_fallback_panel if self._chart_panel_suppressed else self._last_panel
        requested = panel.delivered_bytes + panel.omitted_bytes if panel is not None else 0
        self._panel_admission = {
            "request_id": request_id,
            "identity": identity,
            "requested_bytes": requested,
        }
        return identity

    def stop(
        self, runtime, *, source, call_id=None, candidate_digest=None, changed_paths=()
    ):
        if self.runner is None:
            raise RuntimeError("hook workspace is not bound")
        self.state["stop_count"] += 1
        number = self.state["stop_count"]
        blocks = self.state["block_counts"]
        max_blocks = min(
            (hook.max_blocks for hook in self.hooks.for_event("stop")), default=3
        )
        checks = _stop_check_facts(runtime)
        result = self.runner.run_event(
            "stop",
            boundary=f"stop:{number}",
            data={
                "call_id": call_id,
                "source": source,
                "candidate_digest": candidate_digest,
                "changed_paths": changed_paths,
                "checks": checks,
                "blocks_so_far": sum(blocks.values()),
                "max_blocks": max_blocks,
            },
        )
        self._record_runs(result)
        self.state["gate"] = {
            "source": source,
            "digest": candidate_digest,
            "decision": result.decision,
            "number": number,
        }
        if result.decision == "deny":
            blocks[result.deny_hook] = blocks.get(result.deny_hook, 0) + 1
        limit = next(
            (
                hook.max_blocks
                for hook in self.hooks.for_event("stop")
                if hook.name == result.deny_hook
            ),
            max_blocks,
        )
        return result, blocks.get(result.deny_hook, 0) > limit

    def close(self):
        global _ACTIVE
        if self._working_set_prepare is not None:
            import kernel_working_set_live
            if kernel_working_set_live.prepare_live == self._prepare_working_set_with_chart:
                kernel_working_set_live.prepare_live = self._working_set_prepare
        if self._legacy_fit_replies is not None:
            import kernel_execution_reply_budget
            import kernel_frame_source_snapshot
            if kernel_execution_reply_budget.fit_execution_replies == self._fit_legacy_replies_with_chart:
                kernel_execution_reply_budget.fit_execution_replies = self._legacy_fit_replies
            if kernel_frame_source_snapshot.fit_recent_read_windows == self._fit_legacy_sources_with_chart:
                kernel_frame_source_snapshot.fit_recent_read_windows = self._legacy_fit_sources
        if self.runner is not None:
            self.runner.close()
        if _ACTIVE is self:
            _ACTIVE = None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=write_chart_audit_bundle.__doc__)
    parser.add_argument("--write-chart-audit-bundle", type=Path, required=True, metavar="DIRECTORY")
    args = parser.parse_args()
    try:
        print(write_chart_audit_bundle(args.write_chart_audit_bundle))
    except (OSError, ValueError) as error:
        parser.error(str(error))
