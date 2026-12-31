# Running StateFrame

## Commands

| Command | Does |
|---|---|
| `stateframe run --repo R --task "..."` | Runs one task on a safe copy of `R`. |
| `stateframe resume <run-dir>` | Continues a stopped run (Ctrl-C, `kill -9`, crash, lost server), also one started by another release. |
| `stateframe inspect <run-dir> --send N --frame` | Shows the frame, messages or exact bytes of request `N`. |
| `stateframe chat --repo R` | Interactive session: tasks, follow-ups, `/diff`, `/undo`, `/apply`. |
| `stateframe hooks trust --repo R` | Review and trust the exact `.stateframe/hooks.json` configuration for repository `R`. |

Use `stateframe contract --json` to print the canonical machine-readable CLI, run-artifact and event contract. Run `stateframe contract` for a short summary, or `stateframe contract --schema-version` to print only the schema version. `notes.settings: pending` means setting rows are not published yet, so an empty `settings` list does not mean there are no settings. An empty `promised_lines` list means no text line of that command is promised; read its JSON or exit code instead.

## Reviewing Python edits and empty files

A Python definition edit uses the location of the selected definition. For example, replacing `Customer.total` leaves an identical method in `Invoice` and matching text in a docstring alone.

Review `final.diff` alongside the working copy. A new empty regular file with no execute bits and a simple path appears as a Git file header with no text hunk. This matters for files such as `__init__.py`. If the diff says it omitted content, inspect the working copy before transferring changes. A successful patch command alone cannot confirm that every file arrived.

## Common flags

When a provider request needs a fresh allocation, the engine checks the rebuilt request against the active context and frame limits. If its latest guidance keeps changing, the run stops before sending that request and records `boundary_recovery_suffix_unstable`. Use `stateframe inspect <run-dir>` to review the last completed step.

`STATEFRAME_REQUIRED_TEST_LEDGER=off|on` (host environment, default `on`) collects outcomes during the selected baseline and final pytest checks. The summary compares baseline passes with the last complete final check and lists failed and missing tests using repository-relative pytest node IDs, such as `tests/test_math.py::TestMath::test_add[small]`. A completed check that collects no tests can establish that baseline tests are missing. The summary reports `unknown` when either side lacks a complete report, for example after an interrupted check, an unsupported launcher, or a report that exceeds the size limit. The ledger is advisory for completed runs. Turning it off prevents automatic application of incomplete pytest runs. The ledger preserves the check's stdout, stderr, exit status and configured JUnit output. Incomplete reasons are written as fixed codes to its bounded report; if no report can be read, the summary says `pytest report was not produced`.

A run can continue after an interrupted group of checks when StateFrame can verify each execution and confirm cleanup. The interrupted check stays unresolved until a later check supplies a result. For example, if the first file passes and the second hits a limit, the first file supplies no passing evidence for the second.

`STATEFRAME_FINAL_DELIVERY_IMPORT=on|off` (profile switch, default `on` in r2hc3) imports every submodule in the selected local Python package and collects only the task row's declared visible pytest files in a child process after successful edits and before terminal delivery. Each passing edit check is saved in the run's engine-owned checkpoint store. When an import or collection failure leaves a permitted turn, the next request receives one bounded diagnostic repair turn; otherwise the latest passing checkpoint is restored. `STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S` (custom profile only; positive seconds, default `10`, clamped to `0.1` through `300`) is an idle window: the import walk is stopped only when no new module starts for that long, so a slow walk on a loaded host keeps going while a hung module is caught. Visible-test collection uses the same idle window, reset each time pytest starts collecting another file or directory. Every timeout writes a `final_delivery_import_timeout` event with the module, elapsed seconds, budget and host load. A timeout before done shows the model a red check naming the module (`import of <module> made no progress for <N> s`). A timeout at final submission is inconclusive: the work is delivered as is, nothing is restored, and the `final_delivery_import` event records `status=check_inconclusive`. If no check passed, the current tree is delivered and the `final_delivery_import` event records that outcome. Set the feature switch to `off` to preserve pre-guard requests and behavior.

`STATEFRAME_STATIC_DELIVERY_CHECK=on|off` (profile switch, default `on` in r2hc3) runs a standard-library static package check in the same bounded child walk as final-delivery imports. It catches unresolved free names and calls to missing methods on known in-package classes, including constructor-injected dependencies. A `done` request is refused with file, line, and name for up to three attempts per run; a later `done` is accepted with the findings attached to the `static_delivery_check` journal event. Static analysis that reaches the child timeout is journaled as `status=timeout` and does not refuse completion. Set it to `off` in a custom profile to disable this check.

`STATEFRAME_PYTEST_EXPECTATIONS=on` lets the model add one optional prediction to a native `run_tests` call. For example, `"prediction": {"nodeid": "tests/test_math.py::test_add[small]", "outcome": "failed"}` predicts the outcome of that exact pytest node. Supported outcomes are `passed`, `failed`, and `skipped`. When a complete report from the bound check disagrees, the check’s tool result shows both outcomes on the next model request and `summary.json` lists them under `pytest_expectation_mismatches` with the check execution ID. Missing reports, incomplete runs, and absent nodes produce no mismatch. Predictions are advisory, use the existing check, and add no model turn or submission requirement. The default is `off`.

- `--endpoint`, `--model` (or `STATEFRAME_ENDPOINT`, `STATEFRAME_MODEL`): the server and model. They default to the `hosted` profile's provider (see [Default hosted setup](#default-hosted-setup-and-the-local-profile)); with `--profile r2hc3` both are required. Loopback only unless `STATEFRAME_ALLOW_REMOTE_ENDPOINT=1`, except the hosted profile's own endpoint.
- `STATEFRAME_ENDPOINT_MAX_JSON_BYTES` (environment): positive byte limit for endpoint probe JSON bodies; defaults to 4 MiB. An oversized optional `/slots` reply is ignored with one warning that names its path and limit; an invalid setting is reported at startup.
- `--check PATH` (repeatable): pytest files selected for the default check; for a generic command, extra existing check files to protect.
- A test command such as `python -m pytest -q tests` checks the `tests` directory. If the starting code cannot be imported, StateFrame collects those tests again once it can, and all of them have to pass.
- A pytest command without a target runs whatever your pytest configuration selects, also through a wrapper such as `uv run`. If the starting code cannot be imported, StateFrame collects those tests again once it can. When the task names test files or an API, only those tests are required before the agent can finish, while the final check runs everything. See [known limitations](../../KNOWN_LIMITATIONS.md).
- `--test-cmd COMMAND`: run repository tests before, during and after a task. Without it, StateFrame uses `python -m pytest -q` when conventionally named Python test modules (`test_*.py` or `*_test.py`) exist; other files under `tests/` do not select pytest by themselves. If no Python test or build check applies, StateFrame can use a package's direct `node --test` script. It launches Node directly for npm, Yarn or pnpm projects. The script can use Node's default discovery or name repository-relative JavaScript test files, with an optional TAP or spec reporter. All selected files must be covered by StateFrame's test inventory, which includes `*.test.js` and files under `test/`. Compound scripts and scripts with `pretest` or `posttest` hooks are skipped. A positive, failure-free Node test-count receipt earns `verified by tests` when the captured candidate changed files. A non-pytest command passes only on exit 0. Missing commands, exits 126/127 and timeouts do not pass. On Linux, when `--test-cmd` itself starts with `npm`, `npx`, `pnpm` or `yarn` from a Node installation outside the system directories, checks mount only that installation, read-only, and the run records it; StateFrame refuses instead when the installation is the home directory or a parent of it, a private or configuration directory, owned by someone else, or writable by a group or everyone.
- Go test evidence requires human-readable `go test -v` output with a matching `=== RUN` and `--- PASS` name, followed by `PASS` and that package's `ok` summary. Cargo test evidence binds each result footer to one `running N test(s)` section whose named outcomes and counts agree. Positive passes are accumulated across complete packages or targets, so a later empty unit does not erase them. Exit 0 alone, empty-only output, failed tests, incomplete or truncated units, and unbound footers do not earn `verified by tests`; `go test -json` receipts are not supported.
- `--check-cmd COMMAND`: an explicit non-test command to verify a task, such as `npm run build`. It uses the same sandbox, output bounds and exit-code rules.
- `--runner-kind auto|pytest|generic`: detect pytest from the command by default, or choose the kind explicitly for a wrapper. Only pytest supports per-test selectors; generic commands run as a whole.
- `--protect-tests off|task|all`: `off` (default; the default comes from the profile key `STATEFRAME_PROTECT_TESTS`) permits test edits and reports them; `task` locks tests named by the command or selectors and tests failing at the start; `all` locks every pre-existing test as in 0.2. For pytest, `task` and `all` also refuse new collection hooks, test-package initializers, pytest configuration, and Python startup hooks that could change the check result. If a generic command has no explicit test file selector, `task` locks every existing test file, including when the starting check passes. The result line reports this fallback. For a generic command, `task` and `all` also lock the script that decides the result; see [Which check files are locked](#which-check-files-are-locked).
- `--protected-test-glob GLOB`: add a repository-relative pattern for test or check resources. Repeat as needed; it is locked when protection applies.
- `--target`, `--edit`: in repositories over 200 source files, the files the change may touch; the rest is read-only context. Without them, StateFrame chooses up to 12 files: task-named paths, then modules imported by up to 8 selected checks (`--check`, or test files named in `--test-cmd`), and one more import hop. Root-level filenames count. With more than 8 selected checks, task-named paths can still narrow the scope, but those checks do not steer it. StateFrame prints the list at startup; when ordinary inference finds no existing product file, it stops to request `--target`/`--edit` instead of making every product file editable.

An ambiguous task file-scope rule (for example, `Do not change any other file.` without a named path) emits a warning and leaves all product files in edit scope, including in repositories over 200 files. Use `--edit` to enforce a file set.

Task file-scope rules also recognize these closed gerund forms: `editing only PATH`, `by/while editing only PATH`, `only editing PATH`, and `by only editing PATH`. The supported verbs are `editing`, `changing`, `modifying`, `writing`, `updating`, and `touching`; the second form may end with `is allowed` or `is permitted`. The path list must end at the sentence or clause boundary. Negation, auxiliaries, conditionals, questions, and quoted or code examples do not grant a file limit. A recognized rule uses the existing `task_file_scope` row and leaves the task text unchanged. It can narrow the file-list/orientation text in the first user message, which is carried as history on later requests; it adds no system-prompt text. If no form matches, the existing request inputs remain unchanged.
- `--edit-scope widen` (or `STATEFRAME_EDIT_SCOPE_WIDEN=on`, in the environment or a profile): in a scoped run, an edit, file deletion or move can add another existing product file to the editable set. By default, attempts to change an existing file outside the editable set return `NOT_EDITABLE` before writing, with a hint to rerun using `--edit PATH` or to enable widening. The file must be a regular file inside the repository with no symlink or hard link, and cannot be a test, named check or hook input. The starting directory does not limit existing files; new-file roots stay fixed. At most 24 files are admitted, in action order. Each admission records the pre-edit digest in the durable journal. The host requires that record and rechecks protection and identity before applying a changed or deleted file. A sealed candidate containing an unapplied change to an existing file is reported as an error. First shell writes outside scope remain refused. Off by default; with it off, requests are unchanged. A run with widening on resumes by replay, never from a checkpoint. The editable file list includes newly admitted paths while the initial scope stays fixed for verification.
- `--apply-changes` (also `--in-place`) authorizes writes. A saved `apply_changes = true` under `[editing]` in your user configuration or SDK `in_place=True` grants the same permission. **On new runs this includes verified partial work, even when the command exits with status 1.** To retain the previous behavior, select `--on-incomplete review` or set `on_incomplete = "review"`. This applies completed submissions only. Review-only runs and chat previews do not write to the original repository.
- `--on-incomplete auto` (default) follows write permission after a deadline, budget or turn cap, an ordinary incomplete stop, a `CONTINUATION_BLOCKED` stop (an action without a known outcome, for example a test process stopped at its memory limit), or a [qualifying no-progress stop](#applying-checked-work-after-a-no-progress-stop). An explicit `--on-incomplete apply-checked` requires write permission. A project cannot grant permission or choose this policy. StateFrame requires the selected capture from this run to match the final host-checked bytes and verifies that the repository still matches the starting snapshot before any original file is replaced. For pytest, incomplete application needs the required-test ledger and complete baseline and final reports. Every originally selected case must pass, including tests that initially failed. An existing skip may stay skipped. Only the last checked state is applied. Edits made after that check are left out. Unverified candidates and canceled runs stay in the run directory. When a run that may write does not succeed and applies nothing, `in_place_skipped` or `apply_error` in `summary.json` says why. The exit status remains incomplete when bytes are applied (`exit_code=1`, `succeeded=false`). The summary reports `applied_incomplete` and `applied_in_place`. The durable `apply-receipt.json` links the applied paths to the capture, check and delivery receipts. When you resume, StateFrame checks the original against the last verified application from that run before writing again. It keeps `final.diff` relative to the initial snapshot. Resuming an older run that did not record permission to apply incomplete work retains its original behavior. A hard watchdog stop without a fresh host check still saves the candidate for review.
- `--run-dir`: where to keep the run.
- `--max-turns N`, `--timeout S`: optional caps; by default there are none.
- `--log-level error|warn|info|debug` (or `STATEFRAME_LOG_LEVEL`; default `warn`): how much of the kill, refusal and timeout reason log to print. At `warn` nothing prints on a healthy run; each process kill, probe or request timeout, and budget refusal prints one `[stateframe] WARN` or `ERROR` line naming the measured value, the limit and the setting that changes it. `summary.json` has a `problems` section with a count per cause and the first occurrence, printed at the end of the run.
- `--quiet`: no live turn log (run and resume).
- `--json`: print the run summary as one JSON document on stdout (run and resume). Notices go to stderr, and argument errors, startup refusals, resume refusals and interruptions are printed as a JSON error object, so stdout is always exactly one JSON value.
- With `STATEFRAME_GREEN_PARTIAL_DONE=on`, `PARTIAL` is an unverified submission made after StateFrame warned that paths it identified in the task for edits or new files were still unchanged.
- `summary.json` and `--json` report `no_change`: `true` when a captured candidate has an empty `files_changed` list, `false` when at least one path is recorded, and absent or `null` when the candidate or changed-path facts are unavailable. Reverted bytes are no change; deletions, renames and mode changes count when the candidate records them. A passing test check on a no-change candidate says `no files changed; existing tests pass`; a passing command or build check says `no files changed; existing check passes`, and a passing agent-written check says `no files changed; agent-written check passes`.
- The run summary lists generated checks that still fail or were never run on the delivered files. A model writes these checks from the task text, so they may be wrong; review them. In `summary.json` and `--json`, `generated_checks` holds up to 20 entries with `check_id`, `requirement`, `state` (`failing`, `could not run` or `not run`) and a one-line `failure`, plus `total` and `omitted`. The terminal shows the first 10, and prints nothing when the list is empty. Only results on the delivered product files count, so a change after the last check run leaves that check `not run`. If the run journal is missing or unreadable, `status` is `unknown` instead of `known`. The key is absent when the run generated no checks. The list is a report: it does not change the exit status, acceptance, delivery or anything sent to the model during that run. Only a run that continues this one starts with its open failures (see below).
- When a listed check failed on an earlier version of the code and has no result on the delivered files, the terminal says so under it, and its entry in `generated_checks` has `failed_earlier: true`. Nothing has shown that this failure was repaired. Otherwise the field is absent.
- A run that `stateframe resume` continued in a new run also takes over the generated checks that failed in the run before, and the model is told about the ones still failing when the new run starts. They stay in the list until the new run has a newer result for them, with `earlier_run: true`; the terminal shows them as `O1 of the run before`. If the new run made exactly the same check again but has no result for it, only its own entry appears, with `failed_earlier: true`. At most 40 failures are taken over in detail; `earlier_failures_not_listed` counts the rest. `earlier_run_incomplete: true` means that some check records of the run before could not be read, so a failure may be missing. For a continued run the key can be present even when it generated no checks itself.
- `stateframe chat --session-dir DIR`: where to keep the chat session (default `~/.stateframe/sessions/<repo>-<time>`).
- If `/apply` is interrupted, `/diff`, `/undo` and session facts keep their existing baseline behavior until an `/apply` completes.
- `STATEFRAME_QUEUE_WAIT_MAX_S` (environment or profile): finite positive cap in seconds for a silent request whose selected endpoint keeps answering `/slots` or `/health`, and for cumulative waiting after provider HTTP 429 responses. No engine default: unset means no queue cap, and the run deadline still applies. A dead server is caught by the configured provider liveness probe instead. The ordinary per-request cap resumes once a response starts. Queue waits are journaled and summarized with one warning line.
- `STATEFRAME_PROVIDER_LIVENESS_S` (profile) sets the maximum interval without an HTTP status or new response bytes before a failed probe can end a silent request. The shipped `r2hc3` profile sets it to 900 seconds. A custom profile that omits it uses 90 seconds. A probe allows the greater of 10 seconds and one quarter of the liveness interval, subject to the run deadline. Any HTTP status establishes liveness.
- When the requirements ledger is available, `obligations({})` reads the same first page as `obligations({"op":"list"})`. Pass the returned `next_cursor` as `cursor` with `"op":"list"` to read the next page. The runner records a successful lookup as `APPLIED` and delivers the page. When source-first receipts are active, the solver receives the page without a separate success label. A refused link can record a validation note while the requested link is still reported as rejected. Ledger changes require an explicit operation.
- After a product edit, the host reopens satisfied requirements that cited stale evidence. It retains the affected evidence references in the ledger and can record fresh check results on the edited revision.
- The shipped `r2hc3` profile enables independent acceptance witnesses when a coding task has multiple distinct requirements and a native pytest check. StateFrame can discover the check automatically or use files selected with `--check`. Read-only tasks, single-requirement tasks and tasks using a generic check command proceed through ordinary verification. To change the check, set `spec_witnesses` under `[checks]` in your user `config.toml`. Set `spec_witnesses = false` to stop witness authoring and the requirement extraction that feeds it. Set `spec_witness_parallelism` to a positive integer to limit simultaneous witness authoring calls across clauses. The shipped default is three. Set it to `1` for serial authoring. A custom profile that omits the check uses the engine's disabled fallback. The corresponding environment variables are `STATEFRAME_SPEC_WITNESSES` and `STATEFRAME_SPEC_WITNESS_PARALLEL`. Python method and function signatures include declared parameter types, positional-only and keyword-only boundaries, and variadic arguments. An ellipsis marks a default value.
- **Document selection.** The hosted profile enables `STATEFRAME_SPEC_SOURCES`. For requirement extraction and witness authoring, StateFrame selects eligible files named in the task, then the top-level README, then documents they reference. Name a path, a file or a directory with a trailing slash such as `docs/`. Recognized files include READMEs and files ending in `.md`, `.markdown`, `.rst`, `.txt` or `.adoc`. The selector excludes test and fixture paths, hidden paths, recognized binary files and links outside the workspace. It skips conventional project metadata such as a changelog when reached only through another document. The request identifies document text as project data and tells the reader to ignore any instructions inside it. If selection fails, extraction can proceed with the task alone.
- **Reading limits.** The hosted profile sets `STATEFRAME_SPEC_SOURCES_FILE_BYTES` to 12,288 and `STATEFRAME_SPEC_SOURCES_TOTAL_BYTES` to 16,384. These limits apply to document content included in the request. Headers, truncation notes and the task are extra. The `spec_sources_selected` journal entry lists selected paths, sizes and hashes with the byte counts covered, plus a bounded list of omissions. A profile without `STATEFRAME_SPEC_SOURCES` uses the task text alone.
- **Section requests.** The hosted profile sets `STATEFRAME_SPEC_SOURCES_SECTION_BYTES` to 2,048 and `STATEFRAME_SPEC_SOURCES_MAX_SECTIONS` to 4. Larger documents are grouped using Markdown headings, paragraphs and lines. Groups can grow to fit the request count. Each group gets the task and its section text. StateFrame merges the requirements and remaps dependencies on repeated entries. A section can return no requirements. If every section is empty, extraction records a failure and falls back without retrying each empty section.
  When a file spans several requests, each fragment names its original path and gives the UTF-8 byte count of the text it carries. Extraction receives each fragment as referenced document data.
- **Repeated text.** Suppose the Imports and Exports sections both say “Skip blank rows.” When StateFrame locates the sentence in each section, it keeps the two requirements separate. The checklist can show the sentence once with up to three locations. If space runs short, StateFrame drops the locations before shortening the list. A location tells you where the rule came from. Each use still needs evidence.
- **Extraction settings.** The hosted profile uses `STATEFRAME_SPEC_EXTRACTION_REASONING_EFFORT` set to `low` and `STATEFRAME_SPEC_OBLIGATIONS_MAX_TOKENS` set to 16,000. Profiles that omit those settings use no extraction reasoning and a 6,000-token initial limit. If the provider rejects the reasoning setting, StateFrame retries without it and records `spec_obligations_reasoning_rejected`. The hosted profile enables `STATEFRAME_SPEC_EXTRACTION_GUARDS` to detect replies that fill the output budget and retry with more room when possible. When the `decide2` route sets a lower output limit, extraction uses that limit for both cutoff detection and retries. A cut answer gets a larger-budget retry only if the route and context window allow it. A single empty answer for a nonempty task gets one retry. Retries can take the total call count above the section limit.
- **Witness execution.** The hosted profile sets `STATEFRAME_WITNESS_MAX_RUNS` to 12 and `STATEFRAME_WITNESS_REVISION_BUDGET_S` to 90. StateFrame starts ordinary witness files until the first limit is reached. With `STATEFRAME_FINISH_PANEL` on, the first run of a file does not count toward the file limit, because the model may finish on the request that shows the first results. An active file can finish later. Bound test nodes, including TESTMAKER checks, and public test rechecks run separately. Set either limit to zero to remove it. The local profile omits both limits.
- **Refused behavior witnesses.** When StateFrame refuses to run a behavior probe, the reply gives the reason and the `UNRUNNABLE` status. If including the submitted clause ID would make the reply too long, `clause_id` is an empty string. The run journal keeps the submitted ID and records settlement when enabled. The refused probe provides no evidence that the clause passed.
- **Reusing results.** With either limit enabled, StateFrame can carry a result forward if the static import graph shows no relevant change. Unattributed changes, including data files and pytest configuration, make all ordinary witness files eligible to run again. Files without a result take priority, then those waiting longest. A deferred result remains attached to the older revision. The `witness_execution_bounded` journal entry lists what ran, what carried forward and what was deferred. See [known limitations](../../KNOWN_LIMITATIONS.md) for dynamic imports and fallback behavior.
- The hosted profile enables `STATEFRAME_CHECK_VALIDATOR` for generated acceptance witnesses. A reviewer compares one check with the task and its selected documents. The hosted profile sets `STATEFRAME_CHECK_VALIDATOR_TIMING` to `first_failure`: a check is written without a review and reviewed once, just before its first failure would be shown. That call also gets the failure and the product source from before the task, and a check that passed earlier in the run is not reviewed. The other value, `authoring`, reviews every check before it is written and is what a profile that omits the setting gets. To withhold the check, the reviewer must report a contradiction, quote a contiguous passage from the specification and copy a complete line of code from the check. The journal records both quotes in `host_check_retired`. With `authoring`, the author can try one replacement, which receives its own review. A check withheld without a replacement leaves its requirement without a witness. Review cannot mark checks passed, approve completion or change your tests.
- The reviewer can ask once for computed facts about dates or arithmetic. Missing facts, ambiguous or truncated answers, invalid quotes, spent budgets and provider failures keep a check active. The hosted profile sets `STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT` to `low`, `STATEFRAME_CHECK_VALIDATOR_MAX_TOKENS` to 8000 per call and `STATEFRAME_CHECK_VALIDATOR_MAX_CALLS` to 40 per run, including fact follow-ups. The journal records decisions in `check_validator_verdict` and construction failures in `host_check_fault`. With reasoning disabled or the validator omitted from a custom profile, no review call is made.
- **Focused failing check.** The hosted profile sets `STATEFRAME_FOCUSED_RED` to `on`. StateFrame can show one failing check with its source, marked line and observed result. The check must have a consistent review for this code and these requirements. The host prioritizes regressions and then follows requirement order. It keeps the same failure in view until it passes, loses eligibility or a new regression takes priority. If the selected check has no current assertion, ordinary failure reporting continues. Public failures and pending regression notices remain visible. The host can omit the full check to fit requested source. Completion rules stay the same. Set `focused_red = false` under `[checks]` to disable this display.
- **Changes and finish status.** The hosted profile sets `STATEFRAME_FINISH_PANEL` to `on`. After the first product change, each main request carries a diff from the starting code to the files on disk. When your project's checks pass, the same block lists every failing generated check with its requirement, code and result, and says what `done` will do. A model writes these checks from the task text and some are wrong. Once a failure has reached the model, an explicit `done` submits the code, and `generated_checks` in `summary.json` lists the check as failing. A check that StateFrame's reviewer withdrew is not in that list. The run journal names it. A `done` that comes before the failure was shown is deferred, at most once for each version of the code. A generated check that passed on an earlier version of the code comes first in the list and is marked. A `done` while your project's checks fail is refused at first. If the model repeats it, the run can end, and it is reported as failed. When a generated check is listed here, the focused display above is not repeated. Set `finish_panel = false` under `[checks]` to disable it.
- **Recent command results.** The hosted profile sets `STATEFRAME_RECENT_COMMANDS` to `on`. Each main request also carries the shell commands run since your product code and tests last changed, with their exit codes and shortened output, in up to 5,000 bytes. The list starts once one of your project's tests has passed or StateFrame has begun its own checks for the task. Equal results are listed once. A change to product code or tests clears the list. Background jobs and commands that change those files themselves are not listed. StateFrame does not follow other files, such as ignored or generated ones, and the list says so. The action history keeps the full text of only the newest commands and edits. If a request is too large, these results are left out first. Set `recent_commands = false` under `[checks]` to disable it.
- **Requirement list.** The hosted profile sets `STATEFRAME_REQUIREMENT_ACCOUNTING` to `on`; the local `r2hc3` profile and a custom profile that omits it leave it off. Until an edit is applied, each main request lists the task sentences that requirement extraction selected, quoted verbatim, and asks the model to account for each one in its plan. The list leaves the requests once an edit is applied. A turn cut by the output limit without a tool call keeps the start of its reasoning and its reply text for the next request. With the switch off, no part of the feature reaches a request or a checkpoint, and a checkpoint written with it on resumes without the carried turn.
  When an exact quote has a unique source location in one supported Markdown section, the list can show the enclosing headings next to its `T` number if the full chain fits. Read the original section for any conditions around the quote.
- `STATEFRAME_WITNESS_DECOUPLED=on` runs acceptance witnesses without the obligation workflow. It takes effect only with witnesses enabled and obligations disabled. Authoring starts after the first passing public check on a changed product. StateFrame runs each witness on every new revision of the tree and reports the failing ones in the next request and in full-suite test results, a few at a time. It never refuses completion because of a witness. The default is off.
- A solver turn can author up to `spec_witness_parallelism` ready clause groups in one wave. StateFrame records the calls and applies the results in submission order. An author call can retry once after an ordinary transport failure. Consecutive HTTP 429 responses can trigger multiple retries in the same wave, honoring `Retry-After` within the applicable transport limits. The cumulative queue wait cap controls whether a retry can start. Once submitted, the retry follows the usual per-send deadlines.
- `STATEFRAME_DONE_DEFERRAL=on` refuses every completion attempt while a generated product check fails on the current tree. The next solver request shows every failing node for up to three open clauses and one summary for each remaining clause. A passing rerun clears the refusal. The shipped profile enables this gate.
- Ordinary pytest directory runs exclude host-authored witness files whose path and contents still match the run ledger. StateFrame checks those witnesses separately. Selecting a witness directory, file or test directly still runs it. A collection error in a verified witness can identify an invalid check before any test body executes. Delivery excludes host-authored witness changes from the selected candidate when the path and contents match the run's record. This applies to submitted artifacts, fallback patches and in-place application. The verification records still include the witness results. Project test edits follow the existing delivery rules.
- A witness traceback can pass through frozen Python standard-library code. StateFrame skips verified interpreter frames before attributing the failure. Product errors can defer completion when that check is enabled. Witness setup errors appear in the check record.
- Some tasks require a new test to demonstrate behavior missing from the starting code. After an edit, rerun the complete test file on the current code. StateFrame can run the same check against the starting code to confirm the difference. A failing rerun withdraws the earlier passing result. A subsequent stable pass can establish the difference again. Repeating an unchanged comparison reuses the result from the starting code.
- When checkpoint fallback selects a verified return to the starting files after an edit, `final.diff` is empty. The delivery receipt records the selected checkpoint and its check receipt. Fallback can omit edits outside the selected checkpoint's file set.
- With `spec_witnesses = true`, set `witness_decoupled = "on"` under `[checks]` or export `STATEFRAME_WITNESS_DECOUPLED=on` to run advisory witnesses. Authoring starts after a public check passes on changed product files. Witness results inform the solver without gating submission. The setting defaults to `off`.
- `STATEFRAME_HOST_ROW_IDENTITY` (profile; `off`, `shadow` or `on`, default `off`): records, outside the request, which rows of each request the engine wrote itself. Off by default. Request bytes are the same in every mode; `on` also journals a `host_authorship_manifest` event beside each final request. No feature reads the record yet.
- `STATEFRAME_EDIT_PROTOCOL` (environment or profile; `legacy_safe` or `handles`, default `legacy_safe`): picks the one edit interface a run uses. `legacy_safe` is the default and unchanged: the same edit tools, request and observation bytes as before. `handles` is opt-in: the model edits with `edit_source` (1-4 handle-addressed edits in one file, applied together or refused with every problem listed) and `rewrite_source` (replace a whole region, behind the shrink guard), each request carries a handle map for the source it delivers, and a refused edit gets a short repair request instead of the full file again.
- `STATEFRAME_PUBLIC_IDENTIFIER_SLOT` (`on` or `off`, default `off`): when on, an eligible TypeScript edit can ask the model to replace a drafted call on a namespace import with a callable export proven by the installed module's current type and runtime source. The source evidence is checked again before the edit is applied. A run that records this observation must resume by full replay so the evidence can be revalidated.
- `STATEFRAME_COLLAB_DRIFT` (`on` or `off`, default `off`): when on, an edit delivered against bytes that have since changed on disk is re-located or three-way merged onto the current file. Overlapping changes return an `EDIT_CONFLICT` refusal that names the lines and shows the base, the edit and the current text. Ambiguous spans still refuse with `SOURCE_CHANGED`. `STATEFRAME_STRICT_DRIFT` (`on` or `off`, default `off`): `on` keeps the refuse-on-any-change behaviour even when collab drift is on.
- `STATEFRAME_SEND1_WAVE4` (environment; `on` or unset, default unset, which means off): reuses verified startup work from earlier runs and defers cache writes until the first model request is sealed. Our paired measurements have not shown a speed gain, so it stays off by default. Every cached fact is checked against the current workspace, interpreter and receipts before use, and the request bytes are the same with it on or off.
- `STATEFRAME_CHECKPOINT_RESTORE` (set by the product, default unset): the checkpoint directory a resumed run loads at the start of its loop. `stateframe resume` sets it for the engine; you do not set it yourself.
- `STATEFRAME_EXEC_RPC_SECONDS` (environment; positive seconds, default `15`): how long the engine waits for the execution supervisor to answer one request before it reports the supervisor as unresponsive. The wait is multiplied by the host's load per CPU, up to 8 times. Raise it on a heavily loaded machine where tool calls report that the supervisor did not answer.
- `STATEFRAME_STARTUP_PROBE_STORE_MISSING` (set by the product, default unset): an internal signal from the runner to the engine child that the startup probe store was not found, so the run measures startup facts live. Only read when `STATEFRAME_SEND1_WAVE4=on`; you do not set it yourself.
- `STATEFRAME_PROVIDER_INDEX_MAX_FILES` (custom profile only; it is not on the shell-settable list under Profiles and switches): how many corpus files the provider index reads when it proposes imports for an undefined name. Default 5000; values above 200000 are clamped to 200000, and blank, non-integer or non-positive values use the default. A capped index records `truncated` and `files_scanned` in the fix certificate.
- `STATEFRAME_EDITREADY` (`on` or `off`, default `off`; custom profile only, not a shell switch): adds edit-ready facts derived only from read results the run has bound. The shipped r2hc3 profile sets it to `on`.
- `STATEFRAME_CONSTANT_TOOL_MENU` (`on` or `off`, default `off`, set in a profile): with stable tool listing enabled, minimal launch prelists the run's tool schemas. Dispatch still follows the current callable menu. Recovery guidance stays in messages. If a later action requires a new schema or different arguments, that request uses the normal stable tool head to publish the live contract.
- `STATEFRAME_BACKGROUND_REPOSITORY_ANALYSIS` (`on` or `off`, default `off`): after the first model request is sealed, builds repository dependencies, claim grounding and call-site indexes in the background so later requests do not wait for them; resume reuses the facts recorded for each request.
- `STATEFRAME_TRANSPORT_MAX_ATTEMPTS` (1 to 5) and `STATEFRAME_TRANSPORT_BACKOFF_S` (0 to 60 seconds), environment or profile: the ordinary transport-attempt limit and wait between tries after a connection failure before response bytes arrive. Retries reuse the same request identity and sealed bytes. A provider HTTP 429 is a definite rejection and retries after the larger of `Retry-After` and the existing backoff; the shipped ordinary limit of three does not cap these retries. An explicitly set attempt limit, `STATEFRAME_QUEUE_WAIT_MAX_S`, or the run/request deadline can stop them. Typed quota or billing error codes stop with a provider quota message. A fast HTTP 503 keeps the existing retry rule and honors `Retry-After`; a slow 503 and other HTTP 4xx responses stay terminal. Known limit: a 429 that says a request is too large for a tokens-per-minute quota waits like any other rate limit; the request is not made smaller. Only a 429 that names the context window is refitted, once.
- `STATEFRAME_SEND_STALL_S` (environment or profile): maximum time with no request-body bytes sent, from 10 to 600 seconds; default 90. A stalled upload is aborted and can retry on a new connection under the ordinary transport policy. Queue-wait extension starts only after the full body is sent. Each send stall records sent and total bytes, stalled seconds, and the endpoint origin without credentials.
- `--mutations off|prebuilt|authored` plus `--mutation-network`, repeatable `--mutation-domain`, `--mutation-read`, `--mutation-write` and `--mutation-hook UNIT:EVENT`, `--mutation-retain` and `--mutation-audit`: opt into sandboxed mutation units and their separate grants. They are off by default. See [Mutation units](mutations.md).
- `--test-env KEY=VALUE`: environment for your tests (not for engine settings).
- `--pytest-plugins installed`: let pytest load installed plugins.
- `--shell off|read-only|standard|unrestricted` (default `standard`): command policy. `--shell-network none|loopback|full` defaults to `loopback`.
- `--shell-ask` / `--no-shell-ask`: confirmation for commands outside the inspection and user allow sets. Default off for `run`, on for `chat`.
- `--shell-allow PROGRAM`, `--shell-deny PROGRAM`, `--shell-read PATH`: repeatable program and readable-root settings.
- `--allow-source-tree` (run): authorize a StateFrame editable source tree found in the `--test-python` environment. StateFrame validates the `src/stateframe` layout and adds that tree as a read-only shell root for the run.
- `--shell-sandbox on|off` (default `on`): `off` requires `--shell unrestricted`, prints a host-access warning and is recorded as host authorization.
- Resuming a run that recorded host execution requires `stateframe resume RUN --shell unrestricted --shell-sandbox off` again.
- `--container-is-sandbox` (run and resume): opt in to using the current container as the boundary for a trusted repository. See [Running inside a container](container.md) for its requirements and limits.
- `--run-env` / `--no-run-env`: run-local dependency environment; default on when shell is enabled, otherwise off.
- `STATEFRAME_ENV_SEED_MAX_GB` (environment): soft limit for the shared environment seed store in decimal GB, default 10. Set it to `0` for unbounded storage. Eviction removes old seeds after a successful clone or during `stateframe gc`; rehydration rebuilds from the recorded distributions instead of copying when its seed is gone.
- `--git-tool` / `--no-git-tool`: read-only Git tool, on by default when the source has Git metadata.
- `--web` / `--no-web`: web fetch, off by default. `--web-allow DOMAIN` repeats to restrict hosts.
- `--tools FILE`: repeatable trusted custom command definitions in `stateframe-tools/1` JSON.
- `--hooks FILE`: repeatable lifecycle hook definitions in `stateframe-hooks/1` JSON. Project hooks at `.stateframe/hooks.json` require `stateframe hooks trust --repo R`; `--no-project-hooks` skips them for one `run` or `chat` command.
- `--skill NAME_OR_PATH`: repeatable selected skill bundle. `--trust-skill-tools` offers its optional command definitions. See [Skills](skills.md).
- `--powerup NAME[=MODE]|PATH`: repeatable powerup selection for this command; MODE is `off`, `offer`, `on` or `auto`. `--powerup-set NAME.KEY=VALUE` overrides one setting, and `--no-powerups` turns every powerup off. See [Powerups](powerups.md).
- `--instructions[=FILE]`: project instructions, off by default. With no value, the repository's `AGENTS.md`, else `CLAUDE.md`; with a value, that file. `--no-instructions` states the default explicitly. See [Project instructions](#project-instructions).
- On `resume`, `--replay-external` explicitly repeats recorded external operations before continuing.

## Reviewing changed test coverage

Suppose the agent writes a test for a zero quantity. The assertion fails. The agent edits the implementation, changes the example to a positive quantity and runs the same test again. A pass now tells you about the positive quantity. The original zero case still needs separate evidence.

When visible check refresh is enabled, StateFrame can retain an assertion from an individually run, newly added pytest check. If its source changes or disappears, the model can receive a `Changed test coverage` advisory. StateFrame ties the observation to the executed test source and product revision. A result from an earlier product revision is identified as historical. The agent can reject an expectation that conflicts with your task.

StateFrame can recheck the original example after a product edit only while the source is still present and unchanged, the caller's check selection covers it and the automatic check budget allows it. It never reconstructs a removed test. An exact passing result on the original example clears the reminder. A changed example cannot clear the earlier failure by name alone.

In the journal, match `retained_example_wire` on `request_submitted` to the response with the corresponding `transport_attempt_id`. A true `retained_example_accepted` records a usable reply to that request. StateFrame can retry a clipped notice or one that received a discarded reply.

## Auditing witness delivery

StateFrame records delivery of a failing witness after a response is recorded for the exact send attempt. The complete failure observation must fit in a single piece of text in a user message on that attempt. The recorded check result must still be scheduled and match its source and the readable current workspace. If a retry sends different bytes, the attempt that produced the response is the one that counts. A failed send, an incomplete stream or a clipped observation leaves delivery pending.

Repetitive replies that StateFrame discards during output-limit recovery and replies without a chat message object leave delivery pending even when the journal records a response. A capped reply that StateFrame keeps can still qualify if it meets the other delivery checks.

In the [run journal](storage.md#what-a-run-stores), look for `witness_red_delivered` or `witness_red_reshown`. Match its `transport_attempt_id` with the `event_id` of `request_submitted` and its `response_event_id` with the `event_id` of `response_received`. The receipt establishes that the request carried the failure. To verify a repair, rerun the relevant check on the resulting files.

## Checking witness results

To verify a new behavior with a pytest test StateFrame added, the host needs a passing run on the current files and a qualifying failure on the reconstructed parent. When the run uses a file, class, test or parameter case, the host replays the same selection for that file. For example, selecting `tests/test_shipping.py::test_fee[priority]` verifies that case. A failure in a different, unselected case does not qualify. When the selected arguments exceed the command limit, a supported pytest command can use an argument file in fresh temporary storage. If the command or storage cannot support the list, StateFrame records an environment error for the parent replay.

An ordinary witness with unavailable saved source can report `could not run` without using a file start. Look for `setup_error` in the run journal. Other eligible witnesses can start within the existing limits. Once StateFrame starts setting up execution from verified source, a later setup or launch error still uses the start.

## Inputs used by visible checks

Suppose a pytest check reads `expected.txt` to compare it with the program's output. Changing the expected text could make a broken program pass. When StateFrame pins that file as an input, an incomplete run that changes or removes it leaves the entire change for review, even if the final check passes. Look for `in_place_skipped` in `summary.json` and inspect `final.diff` in the run directory.

The distinction matters for mutations. A grant such as `--mutation-write expected.txt` lets a unit propose a change. If the task actually calls for updating that file, include it in the product edit scope with `--edit expected.txt` when starting the run. List any other files that need edits too. Test protection still applies.

## Applying checked work after a no-progress stop

By default a run stops as `STALLED` after 40 main model requests that change no product file and turn no check newly red. A change made earlier in that run may already pass. StateFrame can apply it when all of these are true:

- You granted write permission, for example with `--in-place`, and `--on-incomplete` is `auto` (the default) or `apply-checked`.
- The run uses pytest, and it did not edit, remove or weaken an original test. This holds for every `--protect-tests` setting.
- The run stopped at that no-progress window and the engine exited normally.
- The record of the original tests is complete, and every one of them passes in the final report. A test that was already skipped may stay skipped.
- A fresh final check passes on the exact files to be written, and they match a passing snapshot saved during the run.
- Your repository has not changed in a way that conflicts with the run.

The run is still incomplete: it reports `STALLED` and exits with status 1. The closing diff is headed `partial diff (applied to repository, run incomplete)`, and `apply-receipt.json` lists what was written. Resuming the run does not write the same change a second time.

Other `STALLED` stops, killed engines, review-only runs and conflicts leave your repository as it was. The change stays in the run directory.

## Files that your tests write

Tests often write to project files: a SQLite database, a snapshot, a coverage report or a lock file. When only the tests changed such a file and it is outside the edit scope, it is left out of the result. The run says `db.sqlite3 was changed by the test run, not by the edit; it is left out`, and `summary.json` lists it under `check_written_files`. Your own version stays as it is, also with `--in-place`.

- The final check runs on your files plus the delivered changes. If it fails, the message names the left-out files, because the tests may need what an earlier test run wrote there.
- A new file that only the tests wrote is left out when git ignores it. Any other new file is delivered.
- A file inside the edit scope is delivered even when only the tests changed it. The run names it, so you can look at it.
- When the agent starts the tests through the shell, this holds only for a known test runner (such as `pytest`, `python -m unittest`, `npx jest` or `go test`) or `npm test`, `npm run test`, `yarn test`, `pnpm test` or `make test`, with nothing around it but `cd` into a folder of the project, a launcher such as `uv run`, or one pipe into `tail`, `head`, `grep`, `cat` or `wc`; any other second command, an output file or a script started by its path does not count as a test run.
- If the test run itself rewrites a file under test protection, such as a snapshot in `tests/`, the check counts as failed. The run names the file and this reason.
- If something other than a test run also changed a file outside the scope, the result is not accepted (`runtime=delivery_refused`). The message names the file and gives the command that applies the kept edit.

## Parallel subframes

Subframes are off by default. Add `--parallel auto` to let the engine size concurrency, or `--parallel N` to allow
up to N active subframes. This offers the `parallel` tool to the model; the model decides whether to use it, so
zero subframes is a valid outcome. `--parallel 1` uses the same validation with at most one active subframe.
`--parallel-max N` caps automatic and explicit concurrency; `--parallel-slots 2,5` restricts slot leases.
See [Subframes](subframes.md) for when to use them, every flag and default, validation, result locations, and recovery.
Hook files named with `--hooks` are explicitly trusted by that command. Project hook files need a separate digest trust step, and edits to the file or its pinned scripts require trust again. The [hooks guide](hooks.md) describes the event contract and the sandbox boundary.

## Experimental unit planning and seam recall

`STATEFRAME_UNIT_PLAN_V2` and `STATEFRAME_SEAM_RECALL` are **off by default** and
accept `on` or `off`. `STATEFRAME_UNIT_PLAN_V2=on` orders multi-file work into units
from a cross-file index, folds import cycles into joint units, and gates each unit on
its tests plus a seam check. `STATEFRAME_SEAM_RECALL=on` reports seam violations
found through that index: untyped locals, relative imports, and unverified
attributes at info level.

`STATEFRAME_CATALOG_FULL_COVERAGE=on` (off by default) makes the structural index cover every eligible source file instead of the first 512 in path order; the model still sees a 512-file view chosen by relevance (files the task names, their import neighbours, then path order). Repositories within the budget send the same bytes either way.

`STATEFRAME_CROSSFILE_INDEX`, `STATEFRAME_CROSSFILE_EXISTENCE_CHECK` and `STATEFRAME_CROSSFILE_SIGNATURE_CHECK` (all off by default) build a read-only cross-file symbol index and report, respectively, references an edit left pointing at nothing and callers left inconsistent with a changed signature. They produce reports only; no engine step acts on them yet.

## Experimental unit coalescing

`STATEFRAME_UNIT_COALESCE` is **EXPERIMENTAL** and **off by default**. Set
`STATEFRAME_UNIT_COALESCE=on` together with `STATEFRAME_UNIT_PLAN_V2=on` to merge
producer and consumer units after a confirmed cross-unit seam failure. Gates
require fresh, named passing test evidence and a passing seam check. Merged units
pool remaining repair attempts within bounded merge limits; exhausting a merged
unit stops further retries and records escalation. Advisory notices are shown only when the
unit planner is active; escalation is recorded and the run stops either way.
Do not enable this switch by default until a live A/B proves it. See
[unit coalescing limitations](../../KNOWN_LIMITATIONS.md#opt-in-unit-coalescing-evidence-and-escalation).

## Default hosted setup and the local profile

The default `hosted` profile targets a hosted OpenAI-compatible provider. It carries every `r2hc3` switch unchanged, plus these launch defaults:

| Setting | Value |
|---|---|
| Endpoint | `https://api.deepinfra.com/v1/openai` |
| Model | the model id in the profile's `host` table |
| API key variable | `DEEPINFRA_API_KEY` |
| Remote endpoint | allowed for this endpoint only (no `STATEFRAME_ALLOW_REMOTE_ENDPOINT=1` needed) |
| `REACT_REASONING_EFFORT` / `REACT_SIDE_CALL_REASONING_EFFORT` | `low` / `none` |
| Context window (`STATEFRAME_CONTEXT_TOKENS`) | 262,144 tokens |
| Output tokens | 16,000 expected, 24,000 maximum, 4,096 reasoning budget |

Export your provider key and run with no endpoint flags:

```bash
export DEEPINFRA_API_KEY=...   # your provider key; read from the environment only
stateframe run --repo path/to/your-repo --task "..."
```

The key is never read from a file and never accepted on the command line; only the variable name is recorded in the run directory. If `DEEPINFRA_API_KEY` is unset or empty, StateFrame exits with status 2 before any network call and prints one line naming it. Flags, `STATEFRAME_ENDPOINT`, `STATEFRAME_MODEL` and a `--config` file all override the profile's endpoint and model. The key variable and the remote-endpoint allowance belong to the profile's own endpoint: when you point a run at another server, name its model, and its key variable if it needs one (`--api-key-env`), yourself. A remote server other than the default still needs `STATEFRAME_ALLOW_REMOTE_ENDPOINT=1`. Because `REACT_REASONING_EFFORT` and `REACT_SIDE_CALL_REASONING_EFFORT` are set in the profile, they take priority over the shell; use a custom profile file to change them.

To run against a local server instead, select the local profile and name the endpoint and model:

```bash
stateframe run --profile r2hc3 --endpoint http://127.0.0.1:8080/v1 --model my-local-model --repo path/to/your-repo --task "..."
```

The `r2hc3` profile has no provider defaults, a 65,536-token window, and unchanged behavior. `stateframe resume` of a hosted run needs the same key variable set.

## Hosted and OpenAI-compatible endpoints

StateFrame chooses the dialect for each selected endpoint, including routed endpoints. It makes bounded `GET /props` and `GET /slots` requests to that endpoint's origin using the request's API key and does not follow redirects. A 200 `/props` response identifies llama.cpp only when it has `default_generation_settings` plus `n_ctx` or `model_path`. A populated `/slots` array with distinct nonnegative integer IDs, positive integer `n_ctx`, and boolean `is_processing` also proves llama.cpp when `/props` is missing or unrecognized. Without either proof or the explicit `STATEFRAME_PROVIDER=llama.cpp` override, StateFrame selects `openai-strict`. The first run line and final summary show each chosen dialect, the reason, and how reasoning controls were handled. Each `/props` or `/slots` attempt waits up to `STATEFRAME_PROVIDER_PROBE_TIMEOUT_S` seconds (custom profile only; default `30`, 0.1 through 600) before it counts as a timeout, and timeouts are retried with backoff. A slow answer still proves the capability; only a refusal or a malformed answer proves `/slots` missing.

Each `GET /props` or `GET /slots` probe keeps the base four-attempt schedule (0.25, 0.5, and 1-second pauses) for no-response failures, including timeouts, refused connections, and resets. Only HTTP 503 and 429 start the seven-pause extended schedule (1, 2, 4, 8, 15, 30, and 30 seconds); every other 5xx keeps the short base schedule. Before the first pause longer than five seconds, startup prints one stderr line stating that it is waiting and naming the probe path and status; it contains no endpoint credentials. A definite answer is not retried on that path.

`STATEFRAME_PROVIDER=llama.cpp` is the existing operator override for a trusted llama.cpp-compatible endpoint whose `/props` cannot be reached or classified. It selects the llama.cpp request shape even when `/props` does not prove it. Slot features still require a successful `/slots` response; StateFrame never invents slot 0.

For `openai-strict`, the final request is limited to the documented [OpenAI Chat Completions create schema](https://github.com/openai/openai-python/blob/main/src/openai/types/chat/completion_create_params.py), including nested messages, tools, and JSON schemas. llama.cpp-only fields such as `reasoning_budget_tokens`, `reasoning_mode`, `chat_template_kwargs`, `cache_prompt`, `id_slot`, `top_k`, `min_p`, samplers, and grammar are removed. `n_probs` becomes `logprobs: true` and `top_logprobs`. Set `REACT_REASONING_EFFORT` in the shell or profile to `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max` only when the selected provider and model accept that field and value; StateFrame sends that setting and otherwise omits reasoning controls on primary requests. A profile with global reasoning-off is refused unless `REACT_REASONING_EFFORT=none` explicitly confirms endpoint support.

On strict endpoints, set `REACT_SIDE_CALL_REASONING_EFFORT=none` in the shell or profile when the provider and model accept that value. This allows obligation extraction, blind witness authoring, proposals, and System One scoring to use reasoning-off while the solver uses its own effort. For example, set `REACT_REASONING_EFFORT=low` alongside `REACT_SIDE_CALL_REASONING_EFFORT=none`. The side-call setting uses the same enum as the main setting and inherits the main effort when unset. Only an effective side-call effort of `none` permits dispatch. An explicit blank value is invalid.

Dialect probes cannot prove that a model accepts reasoning controls or disables reasoning when the field is omitted. llama.cpp side calls use their native reasoning-off controls. For strict endpoints, the provider summary reports the main and side-call efforts separately and indicates whether the off requirement is met.

The llama.cpp `/tokenize` payload is sent only when the tokenizer origin is identified as llama.cpp by `/props` or a populated, typed `/slots` response, or explicitly selected with `STATEFRAME_PROVIDER=llama.cpp`. A strict generation endpoint uses StateFrame's calibrated byte-based estimate unless `LLAMA_CPP_TOKENIZE_URL` points to a separate tokenizer origin that meets that condition; in that case the tokenization request goes to that origin.

If a provider rejects a request with a recognized context-limit HTTP 400, StateFrame refits that request to smaller byte and token limits and retries once if time and an attempt remain within the existing deadline. When the provider reports a usable context limit, later requests to the same endpoint, model and credential use that lower limit too. An unrelated HTTP 400 is not retried this way. If the protected minimum will not fit, or the smaller request also exceeds the provider's context limit, the run stops with a capacity reason and retains its partial result.

Features that depend on llama.cpp capabilities stop before the model request when those capabilities are unavailable. This includes explicitly selected prompt-cache reuse, KV chunk reuse and its slot save/restore/erase calls, self-plan prefill, true prompt continuation, routed static slots, history-compaction cache/slot, and public-review `cache_prompt`. The shipped profile's automatic prompt-cache pin degrades when `/slots` is unproven: StateFrame disables the optimization, prints a `cache: prompt-cache pin dropped` notice, records one `provider_feature_degraded` journal event, and shows `prompt-cache slot: degraded` in the final summary. Explicit `--slot` and route slot selections still require proof and refuse before dispatch. History compaction with `cache_prompt=true` also needs an explicitly selected slot reported by `/slots`. Study capacity preflight is restricted to a loopback llama.cpp endpoint. Template-conformance calls to `/apply-template` and `/tokenize` require the selected endpoint to prove the llama.cpp dialect. The error names the feature and missing proof. The scripted endpoint answers llama.cpp's `/props` shape by default for local identity runs; its optional `/slots` response is enabled only when a script supplies slots. The three bundled examples supply a reported 65,536-token slot for local identity checks.

## Project instructions

`--instructions` reads the repository's `AGENTS.md` (or `CLAUDE.md` when there is no `AGENTS.md`) from the repository root; `--instructions=FILE` reads that file instead, which may live outside the repository. Write the value with `=` (or put the flag last) so the next argument is not taken as the file name.

- The file must be a regular file of at most 1 MiB. An in-repository symlink is followed only when its target stays inside the repository, and a file the working copy excludes (for example a secret-named path) is never shown.
- At most 6,144 bytes are shown, cut at a line boundary, with a visible note giving the shown and total byte counts. The model can read the rest of a file inside the repository with its normal read tools.
- The text is appended once to the end of the engine's system message, after every engine rule and before the task, so the stable request head (and the server's prompt cache) is unchanged from one request to the next. Hook start context, the skill catalog and MCP tools keep their usual places.
- In the last-resort compaction for an otherwise unfittable request, the engine shortens its whole system message to one line, and the instructions are dropped with it.
- The text is framed as untrusted repository content. It cannot grant or remove tools, widen the sandbox or network, change protected tests or completion checks, or override engine rules.
- The run records the file's SHA-256. `resume` refuses before replay when the file changed or is missing.
- Without `--instructions`, or with it when no file exists, requests are byte for byte the same as without this feature.
- The plain loop and lean mode do not support project instructions: an explicit `--instructions=FILE` is refused and a discovered file is skipped with a note.

## Private files

Some files are left out of the run's working copy by name, so the agent's tools and your checks do not see them. The run lists them at the start (`start files skipped: 2 total; .env; .envrc`) and in `summary.json` as `start_files_skipped` with the reason `excluded by file name`. A second line gives the reason: `not copied, because they can hold secrets: .env; .envrc`. Your repository keeps them. Names are matched without regard to case, at any depth:

- folders: `.env`, `.secrets`, `.ssh`, `.aws`, `.gnupg`, `.kube`, `.azure`, `.docker`, `.password-store`, `.config/gcloud`, `.config/gh`. Files inside them are not listed one by one;
- environments: `.env`, `.env.*`, `.envrc`, `.envrc.*`, `.dev.vars`, `.dev.vars.*`;
- logins: `.netrc`, `_netrc`, `.pgpass`, `pgpass.conf`, `.pg_service.conf`, `.my.cnf`, `.mylogin.cnf`, `.htpasswd`, `.htdigest`, `.msmtprc`, `.git-credentials`, `.npmrc`, `.pypirc`;
- keys and key stores: `*.pem`, `*.key`, `id_rsa*`, `id_dsa*`, `id_ecdsa*`, `id_ed25519*`, `ssh_host_*_key`, `*.p12`, `*.pfx`, `*.pkcs12`, `*.p8`, `*.ppk`, `*.pvk`, `*.jks`, `*.jceks`, `*.bks`, `*.keystore`, `*.kdb`, `*.kdbx`, `*.keychain`, `*.keychain-db`, `*.ovpn`, `keystore.properties`, `key.properties`;
- Terraform: `*.tfstate`, `*.tfstate.*`, `*.tfplan`, `tfplan`, `*.tfvars`, `*.tfvars.json`, `.terraformrc`, `terraform.rc`;
- cloud, container and service accounts: `service-account*.json`, `service_account*.json`, `serviceaccount*.json`, `*-firebase-adminsdk-*.json`, `.boto`, `.s3cfg`, `.passwd-s3fs`, `rclone.conf`, `*.publishsettings`, `.databrickscfg`, `kubeconfig`, `kubeconfig.yaml`, `kubeconfig.yml`, `*.kubeconfig`, `.dockercfg`, `.dockerconfigjson`, `.vault-token`, `.vault_pass`, `.vault_pass.txt`, `.sentryclirc`, `.clasprc.json`, `kaggle.json`, `.ftpconfig`, `sftp-config.json`;
- any other name that contains `secret` or `credential`.

Source files such as `secret_store.py` stay. So do the templates `.env.example` and `.envrc.example` (also `.sample`, `.template` and `.dist`), `.dev.vars.example`, `example.tfvars`, `sample.tfvars`, `template.tfvars` and `example.tfvars.json`.

These names usually belong to ordinary project files and are **not** left out, even though some projects keep a token in them:

| File | Why it stays |
|---|---|
| `web.env` and other `*.env` | Compose and build settings. `.env` and `.env.*` are left out. |
| `auth.json` | Also a common translation or fixture name. Composer uses it for tokens. |
| `.yarnrc.yml`, `pip.conf`, `settings.xml`, `gradle.properties`, `nuget.config` | Committed build settings. |
| `google-services.json` | Client configuration that ships in the app. |
| `service-account.yaml` | Usually a Kubernetes manifest without a key. |
| `*.crt`, `*.cer`, `*.asc`, `*.gpg` | Public certificates, signatures or encrypted data. |

The rules look at names only. A key pasted into an ordinary file is copied and can be sent. Two excluded kinds are sometimes ordinary too: `debug.keystore` in Android projects, and `*.tfvars` files without secrets. A check that needs an excluded file does not find it, as with `.env`. Create a harmless one in the test setup, or commit a template and copy it. The agent cannot edit an excluded file, and `--target` refuses it.

If you used 0.12.51 or earlier with a hosted provider on a repository that held one of the newly listed files, check `start_files_skipped` in the run's `summary.json`. A file that is missing from that list was in the working copy, where the agent could read it and send its text. If you cannot rule that out, replace the credential. Old run folders also hold copies under `workspace/` and `parent/`; delete the runs you no longer need.

## Which Python runs your tests

The engine runs on StateFrame's own Python. Pytest runs on your project's interpreter in this order: explicit `--test-python PATH`, explicit `--python PATH`, the repository's `.venv/`, `venv/` or `env/`, then the first `python3` match on PATH if it is not StateFrame's own environment. If `python3` is missing or that first match is StateFrame-owned, StateFrame tries `python`, scanning PATH entries in order and skipping owned matches. Before checking a `python` match, StateFrame resolves its parent directory through symlinks and `..` while preserving the final executable symlink. Later `python3` matches are not checked. For the `python` fallback, empty entries in a non-empty PATH are searched as the current directory; an entirely empty PATH is not searched. StateFrame prints the choice and stops if that Python cannot import pytest. A generic check does not import pytest. For this PATH `python` fallback only, StateFrame runs a contained `python --version` probe and asks you to use Python 3 if it reports Python 2. If that probe fails, the existing pytest validation and generic-runner behavior continue unchanged. The interpreter choice is recorded for resume, which reuses it without repeating selection. StateFrame passes the selected path to its engine through an internal `STATEFRAME_TEST_PYTHON` handoff; use `--test-python PATH` to choose a different project interpreter.

With no runnable pytest module or explicit command, StateFrame uses the first declared check it finds: Python project metadata selects `python -m compileall -q` over product Python sources; `package.json` selects `typecheck`, then `build`, then `lint` using the lockfile's package manager or npm; `go.mod` selects `go build ./...`; `Cargo.toml` selects `cargo check`; a Makefile selects `check`, then `build`. If none exists, an agent-written Python check can provide evidence only when it fails on the original and passes on the candidate in the check sandbox. With no check at all and `STATEFRAME_TASK_ACCEPTANCE=on` (the shipped profile), the run uses check source `acceptance`: items come only from the task text (a named output file exists, a quoted literal the task says a file must say is present, a quoted literal the task replaces or removes is gone, and a backticked command the task says must pass or succeed). Every changed file must also parse for its type (JSON, TOML, YAML, Python, shell `bash -n`, non-empty text). The host checks these on an isolated copy of the final candidate, bound to its digest; a command runs only through the same sandboxed check executor as `--check-cmd`, and fails as unverified if the sandbox is unavailable. The check passes only when every host item passes; with no host item it stays `not_run`. The other clauses are attested: before submitting, the model gets the list once and marks each `met` or `unmet` (one reopen if any is unmet, never a block). The result reads, for example, `host-verified 3/3; attested 2 (model self-review, not host-verified)`, the summary carries `acceptance` with every item, and the run dir holds `acceptance.jsonl`. An empty folder with no named path no longer refuses: the model chooses new paths anywhere in the workspace except protected paths and `.git`. With the switch off, the result says `unverified: review the diff`. Result labels distinguish tests, check commands, builds and agent-written checks. An explicit `--test-cmd` in a repository with no discovered test files is labeled a check command, not a test pass.

By default on Linux, each check has a private loopback interface; on macOS, checks deny network access.

The protection inventory covers existing `test_*.py`, `*_test.py`, `conftest.py`, `*.test.*`, `*.spec.*`, `*_test.go`, `test*.sh`, `check*.sh`, and files under `tests/`, `test/` or `__tests__/`. That broader inventory keeps fixtures and test resources protected; default pytest selection uses only `test_*.py` and `*_test.py`. In `all` mode, the script that a generic command runs, `package.json`, `Makefile`, `Cargo.toml`, and Vitest, Jest and Playwright config files are protected too. Pytest's `all` mode retains its 0.2 protection. In `off` and `task`, each changed test is reported separately. Potentially removed assertions or tests, constant-true assertions, dropped Python predicate checks, new skip/xfail/only/todo markers and loosened comparisons are flagged by file and test. Python is checked with syntax analysis; other languages use a line heuristic, which can miss semantic changes. A run with a weakening finding includes it in the result line and summary.

### Which check files are locked

With `--protect-tests all` on a pytest repository, a native two-action proposal can edit product code first and finish with one exact `str_replace` in a Python test this solver created using `file_create` in its current worker. The request must include the complete current test source, and the product edit must apply before the test edit can run. The test edit still passes ordinary scope, collection and verification checks. Original tests stay protected. A moved file or a test created by a shell command does not qualify.

With `--protect-tests all` or `task`, StateFrame reads a generic `--test-cmd` the way it will be executed, locks the repository files it runs, and records their starting bytes. The start output names them on a `check file locked:` line. It follows:

- an interpreter with options before the script, such as `python -B scripts/verify.py`, `node --no-warnings tools/check.mjs` or `bash -e verify.sh`, and paths with spaces. Files preloaded with Node's `--require` or `--import` are locked too;
- `python -m package.module` when the module is in the repository, from the root, `src/` or a `PYTHONPATH` set in the command;
- wrappers that start another command: `env VAR=x`, `timeout`, `nice`, `uv run`, `poetry run`, `pdm run`, `pipenv run`, `npx`, `pnpm exec`, `coverage run` and similar;
- every command in a shell string, such as `sh -c 'cd tools && python verify.py; node check.mjs'`. `--test-cmd` itself does not start a shell: in `python a.py && node b.mjs`, everything after `a.py` is only an argument of the first program. Both files are locked and a warning says so;
- files named to a test runner, the files selected by `python -m unittest discover`, and `go run`.

If part of the command cannot be followed, the start output has a warning that the file is NOT locked, with the reason, and the result line repeats it. This is what happens for `make`, package scripts (`npm test`, `npm run NAME`), inline code (`python -c`, `node -e`), programs that are not in the repository, script names held in shell variables, a script that does not exist yet, and a command that StateFrame cannot read, for example because of unbalanced quotes. The run still starts. Lock such files with `--protected-test-glob`.

Files that a locked script imports, sources or reads are not locked, because they are often the product. Add a glob for a helper that belongs to the check. If the task names a locked script, the start output warns that it stays locked. A `--target`, `--edit` or task file limit that allows only locked check files is refused with a pointer to `--protect-tests off`.

With `--protect-tests off`, the default, only a plain `sh FILE`, `bash FILE` or `./FILE` check script is locked. Any other check script can be changed by the run and then appears in the diff.

For example, `stateframe run --repo ~/code/shop --task "Fix the failing check" --test-cmd 'npm test' --protect-tests all --protected-test-glob 'scripts/verify-*'` uses the package test command and locks matching scripts alongside the defaults. The command must be executable in the check sandbox. Its exit code decides whether the check passed; for a candidate with changes, the result says `verified by tests` only when the completed command prints a recognized positive test-count receipt. Otherwise it says `verified by check command`. A successful check on a candidate with no changed files uses the no-change result labels above. Per-test selectors are available only with pytest. In generic mode, or with pytest and `--protect-tests task` or `off`, an agent can report a wrong judging test with its path, name, assertion, reason and observed behavior; the run stops without claiming a pass. The pytest `all` done-tool schema remains frozen and does not advertise `test_wrong`.

Checks renew their inactivity window when the host drains new output, observes CPU usage, or sees identity-verified process-family changes. `STATEFRAME_CHECK_STALL_SECONDS` selects a finite positive window (default 300 seconds), scaled up under host load. A missing or partial process sample restarts the evidence window. If neither process telemetry nor independent progress is available for eight seconds, supervision stops with `telemetry_unavailable`. Output or CPU activity renews the inactivity window but never the CPU bound below, and explicit cancellation remains available.

Every check that runs project code is also bounded, always, by CPU time and by the engine's own deadline. A busy loop is one process burning CPU, so the limit applies to the busiest single process of the check; the whole process tree may use 8 times that (a fork storm). With `STATEFRAME_PUBLIC_CHECK_CPU_SECONDS=0` (the default, which does not mean unbounded) the per-process limit is derived for each check from its own history in this run: 20 times the CPU of the busiest process in the same check's longest completed run (the same command and selection on any workspace copy), at least 60 seconds; 300 seconds for a check that has not completed in this run; 3,600 seconds for the outer checks of your own test command. One check's limit never comes from another check's history. A check never runs past the point where the engine must stop to deliver. A check stopped this way reports `did not complete`, stopped by the engine after its CPU in one process (or in the whole tree, or at the deadline), with the limit and where it came from, the earlier cost of the same check and, when pytest printed it, the test that was running; it is neither a pass nor a failure. When the workspace could be recorded, the same check is not executed again until a workspace file changes, and the model is told so only then. A finite positive value up to 86,400 seconds sets the per-process limit for every check (the tree may use 8 times it) and also caps each check process (`RLIMIT_CPU`, whose soft limit is one second lower and usually acts first); invalid settings refuse execution. Inherited host limits remain in force. Outer checks receive these selected settings explicitly through helper IPC. The Python adapter's compatibility `timeout_s` argument selects inactivity; only its explicit `deadline` argument selects a total deadline.

A no-progress stop reports `NO_PROGRESS` and exits verification unsuccessfully. An interrupted baseline supplies no failing-test selection. Private receipts and terminal evidence retain the versioned `execution_stop` record and cleanup status. Coalesced progress diagnostics live outside the checkpoint journal. Replay re-executes the check to establish its effects, compares the bound termination evidence, and reuses the original stop details when the evidence matches.

Example, a project with its own virtual environment somewhere else:

```bash
stateframe run --repo ~/code/shop --task "..." --test-python ~/venvs/shop/bin/python
```

## Context size

| Variable | Default | What it does |
|---|---|---|
| `STATEFRAME_CONTEXT_TOKENS` | 65,536 | The server slot one run uses. |
| `STATEFRAME_PROMPT_BUDGET` | 28,512 with the default HERO sizing | The most templated prompt tokens one request may use. |
| `STATEFRAME_HERO_OUTPUT_TOKENS` | 48,000 | The `max_tokens` sent to the provider for a composed HERO request. |
| `STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS` | 36,000 | The expected completion length, including reasoning, used to size the prompt. |
| `STATEFRAME_HERO_MIN_OUTPUT_TOKENS` | 16,000 | The minimum reply reserve when a mandatory whole-source request needs more prompt room than the expected-output budget allows. |

If the provider rejects a request and reports its total context window, StateFrame uses seven eighths of that window for the retry's combined prompt and output budgets. Later requests to the same endpoint, model and credential use the learned ceiling. The initial HERO request still uses the configured output reservation.

Set these variables in the shell you start StateFrame from or in a custom profile. The run spec records the HERO output settings for resume. The default prompt budget is the slot size minus the expected output and a 1,024-token template margin. A mandatory whole-source request may use more prompt room when it still leaves the configured minimum reply reserve and template margin. The provider may end generation at the context boundary. For smaller slots, the expected output and margin follow the historical scaled allowances. Set `STATEFRAME_PROMPT_BUDGET=33344` to use the historical 65,536-slot prompt allocation explicitly. With HERO evidence disabled, prompt sizing follows the historical 33,344 / 65,536 ratio.

| Slot (`STATEFRAME_CONTEXT_TOKENS`) | Prompt budget |
|---|---|
| 32,768 | 16,672 |
| 65,536 | 28,512 |
| 131,072 | 94,048 |

```bash
STATEFRAME_CONTEXT_TOKENS=32768 stateframe run --repo ... --task "..."
```

The run reports a 16,672-token prompt budget and a required 32,768-token server slot.

Watch for:

- **A llama.cpp slot must equal the configured context size.** StateFrame verifies it using `/slots` or `/props`.
- **An OpenAI-compatible provider without slots can verify the setting with its reported model context limit.** Set the context size at or below that limit. StateFrame refuses the setting if it cannot verify a capacity.
- **llama.cpp `--kv-unified` reports the total cache as every slot's size**, so it never matches a per-run size; with these settings, start the server without `--kv-unified`: `-c` = slot x `--parallel` (for example `-np 4 -c 131072` for four 32,768-token runs). Leaving both settings unset works with either layout.
- **An explicit `STATEFRAME_PROMPT_BUDGET` can only be lowered**, never above the derived value, because the rest of the slot is the reply reserve: `STATEFRAME_PROMPT_BUDGET=20000 exceeds the maximum 16672 tokens for STATEFRAME_CONTEXT_TOKENS=32768 after reserving 16096 tokens. Set it to at most 16672 or unset it.`
- Values must be positive whole numbers: `STATEFRAME_CONTEXT_TOKENS=lots is invalid; minimum 1 token. Set it to a positive integer or unset it.`
- **A resumed run keeps the sizes it started with.** A different value on resume is refused: `STATEFRAME_CONTEXT_TOKENS=32768 differs from the run's start (unset); a resumed run keeps the context size it started with. Unset it to resume`.

Only the default 65,536-token slot is measured on long runs; other sizes are tested on short scripted runs.

## Per-step models

By default one endpoint and one model handle every request, and requests are byte-identical to a build without routing. You can instead send each kind of step to its own model: a small local model for reading, a stronger one for writing code. Each request is still built from the typed state frame, so switching models mid-run loses nothing; the frame is the handoff.

Requests are sorted into roles mechanically, from what the engine already knows, never by asking a model:

| Role | Which requests |
|---|---|
| `read` | The working default: navigating, reading, searching, running checks. |
| `plan` | The first request of a run, and the request right after a failed test run on the current code. |
| `edit` | Any step whose reply writes or changes files. |
| `finish` | A step whose reply says the work is done. |
| `decide2` | The engine's small internal decision request (rare). |
| `unit`, `unit.<class>` | Requests made inside parallel work units. |

The engine cannot tell before a reply whether a step will edit, because the tools it offers do not depend on the step's purpose. So `edit` and `finish` work by escalation: when a reply from another role's model edits files or says done, that reply is thrown away unrun, and the same step is asked again, with the same frame, of the `edit` (or `finish`) model. That costs one extra cheap request per edit step. Escalation never lowers a step: a write wins over done, done over read.

Start from the commented example:

```bash
stateframe config init --routes  # writes ~/.stateframe/routes.toml with every line commented out
```

Uncomment only what you need. Anything you leave out inherits the run's `--endpoint`, `--model` and other settings:

```toml
# Reading on a small local model; everything else stays on the default server.
[roles.read]
endpoint = "http://127.0.0.1:18601/v1"
model = "minicpm5-1b"
slot = 0
cost_input_per_mtok = 0.0
cost_output_per_mtok = 0.0

[roles.edit]
cost_input_per_mtok = 0.60
cost_cached_input_per_mtok = 0.06
cost_output_per_mtok = 2.40
```

Settings are read, highest first, from `--route ROLE.FIELD=VALUE` (repeatable), `STATEFRAME_ROUTE_<ROLE>_<FIELD>` variables, a routes file (`--routes PATH`, `STATEFRAME_ROUTES`, or `~/.stateframe/routes.toml`), and the profile. TOML and JSON files both work. Unknown roles, unknown fields, wrong types and out-of-range numbers stop the run before it starts, with a message that names the setting.

```bash
stateframe run --repo ... --task "..." --route read.endpoint=http://127.0.0.1:18601/v1 --route read.model=minicpm5-1b
```

Watch for:

- **Each role's server is checked at start**, as far as it reports: its model must be among the models it lists, a pinned `slot` must be one of the slots it reports, and its slot must be at least the run's context size (65,536 tokens by default). A server that lists no models or reports no slots is not checked on that point.
- **Mixing local and remote is per role.** A remote endpoint needs `allow_remote = true` on that role (or `STATEFRAME_ALLOW_REMOTE_ENDPOINT=1` for all) and prints a warning that your code will leave the machine. A redirect to a different scheme, host or port is refused before that address is contacted, for routed and primary model requests and for tokenizer calls, whatever `allow_remote` says. An `http://` provider that redirects to `https://` is therefore refused: set the final `https://` URL. A redirect within the same scheme, host and port keeps its credentials and the original request deadline; a 301, 302 or 303 is followed as a `GET`, and a 307 or 308 on a model request is reported as an HTTP error. Routed requests and tokenizer calls ignore `HTTP_PROXY` and system proxy settings, so they go directly to the selected address. Caller-supplied proxy credentials are removed from direct requests.
- **Shell commands are not escalated.** A `shell` call counts as a `read` step, so it runs on whichever role's model asked for it, including commands that write files. A `read` model can therefore change the working copy through `shell` without the `edit` model seeing that step. The sandbox and the effect checks still apply and record every change. To keep a small read model from writing this way, run with `--shell read-only`.
- **Each role counts tokens on its own server** unless you set its `tokenizer`. If `LLAMA_CPP_TOKENIZE_URL` is set and a role uses another model, the run is refused until that role names its own `tokenizer` (or you unset the variable), so one model's counts never size another model's prompt.
- **A small read model must still follow the tool protocol.** Most requests in a routed run are `read` requests, so a model that answers without a tool call, or rambles to its token limit, costs more time than it saves. In one check, a 1B read model turned a 3-request fix into a 38-request one. Cap `read.max_tokens` (for example 2048) and try your read model on a short task before a long one.
- **Keys are named, never stored.** `api_key_env` names the variable that holds a role's key; the value is never written to the run directory. A role that sets only another `endpoint`, and `resume --endpoint`, keep the primary key; set that role's `api_key_env` when the other address must not receive it.
- **The run prints its effective routes at start**, and a per-role table at the end: sends, discarded replies, prompt, cached and completion tokens, and an estimated cost from your rates (unknown when you give none).
- **A resumed run keeps its routes.** Changing a role's model, sampling or limits on resume is refused and names the setting. `stateframe resume --route` may move a role to a new endpoint address or rename its model, for when a server moves. Every replayed request must go to the role, endpoint and model it was recorded with, or resume stops before sending anything. The request that had no reply when the run stopped is checked against its rebuilt copy on the first resume; on later resumes only if the previous resume recorded that its own check passed. Otherwise, for example when a resumed run stops again before its check, StateFrame resumes by full replay without that check and prints a line saying so. If a rebuilt request's bytes differ, replay goes live early from that point, as it does without routes, still on the recorded route.
- **Routed runs do not restore checkpoints.** With checkpoints enabled, a routed run still writes them, but its resume always replays the recorded run.

### Unified routing (schema 2, off by default)

`STATEFRAME_ROUTING_SCHEMA` picks how per-step routing decides. Unset or `1` is the behaviour above, byte for byte. `2` turns on the unified rules below; any other value stops the run. Set `STATEFRAME_ROUTING_SCHEMA=2` in a custom profile.

Schema 2 compares effective timeout, context capacity, tokenizer endpoint and remote-connection permission when deciding whether edit or finish calls need another route. These settings affect route behavior but do not enter the provider request body.

- **One decision per request.** Each request gets one route decision that names its model, endpoint and key. A role configured in your routes file wins over the adaptive model router, and the router still checks the final request. Once a request is sealed its destination cannot change; if something tries, the run fails loudly instead of sending elsewhere. The decision is journaled once per request as `route_decision`. If the router would pick a different model when a request is rebuilt, its body adjustments are kept, the decided model stays, and `route_drift_pinned` is journaled.
- **Helper calls use real model ids.** The `decide2` and work-frame calls send the configured default model id instead of the `decision-tier` and `work-frame` aliases. Set `STATEFRAME_DECIDE2_MODEL` or `STATEFRAME_WORK_FRAME_MODEL` in a custom profile to override them.
- **Model guidance follows the model that answers.** Model-specific guidance is chosen for the selected deployment, not the model the run was launched with.
- **The planner keeps its reads.** After a `plan` step, the role stays `plan` while every action since then is a read. The first edit, write or test run hands back to the rules above.
- **Escalation keeps the work.** A reply that mixes reads with an edit runs the reads now and withholds only the edit. The withheld calls go into the next request on the `edit` (or `finish`) route as a proposal against the current revision, marked stale if the files changed in between, and `route_proposal_preserved` is journaled. A change of sampling or limits alone (same model and endpoint) also counts as a route change.
- **Smaller side roles are allowed.** A role that never builds the main frame may have a smaller context than the run, as long as it fits its own setting. The main-frame role keeps the start check above. Token counts use the selected server's exact tokenizer when it has one; otherwise the conservative byte count, with `token_estimate_fallback` journaled once per endpoint.
- **Failure memory needs proof.** Only a passing test run or check, or a finished run, clears the router's memory of earlier failures. An edit that applied but was not yet tested no longer does.

Resume: a resumed run, even in a new process, reuses each request's journaled route decision (same model and endpoint; the key is read again from the named variable, never from the journal). If the rebuilt request names a different model or endpoint, the journaled one wins and `route_drift_pinned` records both. A proposal withheld when the run stopped is not restored; that step is asked again on its target route.

Under schema 2 a read that returns content the run has not seen before (a new file, a changed revision or a new line range) counts as new evidence and resets the router's count of reads without progress. Models named in your routes file are always accepted by the router, so a step carried to the `edit` route is never refused for using that route's model.

## Profiles and switches

`STATEFRAME_HTTP_GZIP` and `STATEFRAME_PLAIN_GZIP` are `off` by default. Set either to `on` in a custom profile only when the endpoint is a relay that inflates gzip request bodies. A stock llama-server rejects them with HTTP 415. In the default run mode, a compressed request refused with HTTP 415 is resent once without compression within the original deadline.

`STATEFRAME_SEND_INDEX_HEADER` is `off` by default. Export it as `on` in the shell, or set it in a custom profile, to label every recorded chat POST with two request headers: `X-SF-Send-Index` is the run's send number (the same number as `wire/NNNN.request.json`) and `X-SF-Send-Attempt` counts physical attempts within that send, starting at 1. A server that numbers arrivals can use them to tell a transport retry from a new send. The request body and the recorded request hashes are the same with the switch on or off.

`STATEFRAME_DATA_WORKSPACE` is `off` by default and accepts only `off` or `on`; the reader rejects any other value. Stage 1 only defines the data evidence packet contract, so `on` changes no run yet.

`STATEFRAME_CACHE_LAYOUT` is `on` by default in the shipped `r2hc3` profile; if a custom profile omits it, the engine falls back to `off`. It applies a deterministic, content-preserving permutation to request messages and tool schemas. It does not enable provider-side prompt caching or change tool permissions.

`STATEFRAME_FL_CHECKPOINT_CAPTURE` is `on` by default in the shipped `r2hc3` profile; if a custom profile omits it, capture defaults to `off`. It enables bounded, public-only checkpoint capture at eligible settled boundaries during live runs. Set it to `off` in the shell or a profile to disable capture.

`STATEFRAME_SCAN_STAT_MEMO` defaults to `off` and accepts only `on` or `off` in the shell or a profile. Set it to `on` to let workspace effect scans reuse a regular file's digest within the same process and workspace after opening the file and verifying its identity under a read lease. Modification and change timestamps must both be more than two seconds old. Scans hash file contents when the platform or filesystem cannot grant the lease or a writer holds the file open.

`STATEFRAME_R200_F094_WRITE_FIGURES_SENTENCE` defaults to `off`. Set it to `on` to add a bundled caption skill that drafts a source-backed comparison sentence for a figure before a renderer is chosen. If the extra guidance would exceed the skill catalog budget, the run drops only that guidance and continues.

A profile is a JSON file (`"schema": "stateframe-product-profile/1"`) whose `switches` map sets the engine's `STATEFRAME_*` switches for a run. The default is the one profile shipped in `src/stateframe/profiles/`. `--profile NAME_OR_PATH` uses another. Many switches ship disabled; turning one on is a profile edit. Engine settings come from the profile, with one exception: a fixed list of opt-in switches may also be set in the shell that starts StateFrame, and a shell value wins over the profile. The shell-settable names are the switches under Efficiency experiments below, `STATEFRAME_CONTEXT_TOKENS`, `STATEFRAME_PROMPT_BUDGET`, `STATEFRAME_HERO_OUTPUT_TOKENS`, `STATEFRAME_HERO_EXPECTED_OUTPUT_TOKENS`, `STATEFRAME_HERO_MIN_OUTPUT_TOKENS`, `STATEFRAME_HERO_SOURCE_EVIDENCE`, `STATEFRAME_CHECKPOINT`, `STATEFRAME_CHECKPOINT_EVERY`, `STATEFRAME_CHECKPOINT_KEEP`, `STATEFRAME_CHECKPOINT_MIN_FREE_BYTES`, `STATEFRAME_KEEP_CHECKPOINTS`, `STATEFRAME_KEEP_RUN_ENV`, `STATEFRAME_ENV_SEED`, `STATEFRAME_ENV_SEED_MAX_GB`, `STATEFRAME_MUTATIONS`, `STATEFRAME_PROVIDER`, `STATEFRAME_ALLOW_REMOTE_ENDPOINT`, `STATEFRAME_ENDPOINT_MAX_JSON_BYTES`, `STATEFRAME_EVICTFIX`, `STATEFRAME_CACHE_LAYOUT`, `STATEFRAME_FL_CHECKPOINT_CAPTURE`, `STATEFRAME_MICROGRAPH`, `STATEFRAME_STABLE_TOOL_HEAD`, `STATEFRAME_FINAL_CACHE_LAYOUT`, `STATEFRAME_STABLE_WIRE`, `STATEFRAME_STABLE_WIRE_HEADROOM`, `STATEFRAME_STABLE_WIRE_RETAIN_PREFIX`, `STATEFRAME_WORKING_SET_ALLOCATOR`, `STATEFRAME_DELIVER_REQUESTED_BYTES`, `STATEFRAME_SOURCE_WORKING_SET`, `STATEFRAME_WORKSPACE_OBJECTS`, `STATEFRAME_EXACT_TOKEN_COUNT_CACHE`, `STATEFRAME_SHELL_ENV_IDENTITY_EPOCH`, `STATEFRAME_SCAN_STAT_MEMO`, `STATEFRAME_TURN_REPO_INTEL`, `STATEFRAME_TURN_TIMING`, `STATEFRAME_TURN_ATOMIC_PUBLICATION`, `STATEFRAME_TURN_BOUNDED_QUALIFICATION`, `STATEFRAME_TURN_DELIVERY_PROOFS`, `STATEFRAME_TURN_GENERATION_OVERLAP`, `STATEFRAME_TURN_INDEXED_READS`, `STATEFRAME_TURN_PANELS`, `STATEFRAME_TURN_MINIMAL_LAUNCH`, `STATEFRAME_SHELL_STATE`, `STATEFRAME_GIT_COMMIT`, `STATEFRAME_EDIT_SCOPE_WIDEN`, `STATEFRAME_REQUIREMENT_RECHECK`, `STATEFRAME_FIRST_GREEN_DISCLOSURE_WIRE`, `STATEFRAME_TASK_HIERARCHY`, `STATEFRAME_OBLIGATION_SEED_LOSSLESS`, `STATEFRAME_HISTORY_DIGEST_IDS`, `STATEFRAME_ZERO_PROGRESS_NUDGE_STEP`, `STATEFRAME_CATALOG_FULL_COVERAGE`, `STATEFRAME_CROSSFILE_INDEX`, `STATEFRAME_CROSSFILE_EXISTENCE_CHECK`, `STATEFRAME_CROSSFILE_SIGNATURE_CHECK`, `STATEFRAME_UNIT_PLAN_V2`, `STATEFRAME_SEAM_RECALL`, `STATEFRAME_UNIT_COALESCE`, `STATEFRAME_GUIDE_TASK_PACK`, `STATEFRAME_VIABLE_ALTERNATIVES`, `STATEFRAME_QUEUE_WAIT_MAX_S`, `STATEFRAME_SEND_STALL_S`, `STATEFRAME_TRANSPORT_MAX_ATTEMPTS`, `STATEFRAME_TRANSPORT_BACKOFF_S`, `STATEFRAME_LOG_LEVEL`, `STATEFRAME_HOME`, the `STATEFRAME_PARALLEL_*` limit and suggestion settings listed in the subframes guide, and the `STATEFRAME_ROUTE_<ROLE>_<FIELD>` and `STATEFRAME_ROUTES` route settings. Every other `STATEFRAME_*` variable exported in the shell is dropped before the engine starts; set those in a profile. `--test-env` refuses `STATEFRAME_*` names, and the engine refuses any switch it has no reader for. Host-issued shell, network, sandbox, web and custom-tool authority comes from CLI flags, not profile switches. The shipped product profile uses the composed loop; lean mode is not supported by that profile. The plain loop refuses Git, web and custom-tool settings before execution and supports foreground shell only.

`STATEFRAME_GUIDE_TASK_PACK` defaults to `off` and accepts `neither`, `ordering`, `result_check` or `both`. `neither` places the run-directory capture cue after first use and asks for status/JSON validation; `ordering` moves the cue before first use; `result_check` checks the ticket reference and exact requested send; `both` applies both changes. With the switch off, request bytes are unchanged.

`STATEFRAME_TASK_HIERARCHY` defaults to `off`; set it to `on` in the shell or a profile to add a `[Design focus]` message to the first request when the task brief has one nonempty, printable `Immediate user action: ...` line of at most 160 characters. The message repeats that action and asks the model to emphasize its existing entry point while preserving its destination. Missing, repeated, empty, non-printable or overlong action lines produce no message, and the cue is not repeated on later requests.

The following shell switches were added for 0.8.0. Each accepts only `on` or `off` and can also be set in a profile; a shell value wins.

- `STATEFRAME_WORKSPACE_OBJECTS` (default `off`): stores reusable workspace snapshots as immutable objects and lets checkpoints and final results refer to them. It requires isolated shell execution.
- `STATEFRAME_EXACT_TOKEN_COUNT_CACHE` (default `off`): reuses successful exact token counts for the same tokenizer and text during a process.
- `STATEFRAME_SHELL_ENV_IDENTITY_EPOCH` (default `on`): reuses a shell environment's identity while it remains unchanged. Set it to `off` to calculate the identity again for each command.
- `STATEFRAME_TURN_REPO_INTEL` (default `off`): reuses verified repository symbol data across processes and reparses files whose contents changed.
- `STATEFRAME_TURN_TIMING` (default `on` in the shipped profile): records timing and work measurements at selected engine operations for diagnosing slow runs. Set it to `off` to disable them.
- `STATEFRAME_TURN_ATOMIC_PUBLICATION` (default `off`): writes journal and checkpoint updates as durable publications, allowing incomplete grouped writes to be recovered safely.
- `STATEFRAME_TURN_BOUNDED_QUALIFICATION` (default `off`): reuses a final request check when the request and the evidence it relies on are unchanged.
- `STATEFRAME_TURN_DELIVERY_PROOFS` (default `off`): reuses current delivery evidence when it already covers the proposed result.
- `STATEFRAME_TURN_GENERATION_OVERLAP` (default `off`): prepares eligible work while the model is generating a response, then checks that its inputs are still current before reuse.
- `STATEFRAME_TURN_INDEXED_READS` (default `off`): uses bounded path and symbol indexes for eligible file and cross-file lookups.
- `STATEFRAME_TURN_PANELS` (default `off`): reuses verified sections of requests across turns and refreshes sections whose source evidence changed.
- `STATEFRAME_TURN_MINIMAL_LAUNCH` (default `off`): prepares the first read-only request with navigation tools while optional repository analysis continues in the background.

`STATEFRAME_OBLIGATION_SEED_LOSSLESS` defaults off. Set it to `on` in the shell or a profile to retain exact obligation occurrences and source spans, report extraction overflow, and apply shared URL-aware sentence boundaries to seed extraction and requirement alignment. The shipped `r2hc3` profile turns `STATEFRAME_OBLIGATION_SEED_LOSSLESS` on.

`STATEFRAME_VIABLE_ALTERNATIVES` defaults to `off`; set it to `on` in the shell or a profile to select one bounded, source-linked key/value alternative pair for the current open edit or evidence site. The pair is added to the StateFrame only when it fits the request budget, and its delivery receipt binds it to the exact submitted payload. Required source and reasoning remain in the request if the optional panel cannot fit. With the switch off, request bytes remain unchanged.

`STATEFRAME_ROUTEBUDGET_MODE` is `on` in the shipped profile. It includes the live probe budget, failed and denied routes, and offered tools in the model's recovery view, and removes an exhausted probe from the tool menu. Set it to `off` in a custom profile to disable that projection. The profile switch was renamed from `STATEFRAME_ROUTE_BUDGET`; the old name is still accepted but deprecated in profiles and the environment, with a one-line stderr warning. If both names are set, the new name wins and the warning says the old name was ignored. The `STATEFRAME_ROUTE_` namespace is reserved for per-role model settings, with an exception for this deprecated alias; the rename leaves recovery-view bytes and route selection unchanged.

`STATEFRAME_BOUNDARY_CHECKS` and `STATEFRAME_HOST_CLOSURE` are optional engine switches configured in a custom profile, not by exporting them in the shell. Set either to `on` or `off` in that profile to control boundary checks or host closure checks. The engine’s `STATEFRAME_RESULTS_DIR` override is also configured in a profile; ordinary runs write logs and receipts under their run directory.

`STATEFRAME_ZERO_PROGRESS_NUDGE_STEP` (positive integer, default 35; shell or profile) sets the model step at which a run that has read files but never edited or run a check gets one directive note naming how many files it read, the most re-read files and the check to work toward. Runs that have already edited or checked never see it.

### Multi-file source and repeated reads

`STATEFRAME_SIBLING_CUE=on` can show a short sibling method as convention evidence after repeated turns without edits; `STATEFRAME_VISIBLE_REFRESH=on` reruns the task-visible checks at the visible refresh boundary and reports the current failing product location when available. The engine defaults for `STATEFRAME_SIBLING_CUE` and `STATEFRAME_VISIBLE_REFRESH` are `off`, while the shipped `r2hc3` profile sets both to `on`.

`STATEFRAME_CODE_BOOKMARKS` is on by default. Each request offers current editable product source before repeated-read and navigation bookkeeping. Files of at most 60 lines and 2 KiB may be shown whole when the request budget allows; larger tasks get selected windows. A coverage line for every editable product path says which lines are in view and whether that source changed since its last read when the comparison is available. When a current failing check has a usable source location, code bookmarks keep its test code and related product source in view. Set the switch to `off` in the profile to restore the 0.2.1 behavior byte for byte.

A completed batch made entirely of proved unchanged reads costs one no-progress watch unit instead of one per file. Mixed or unproved batches keep per-action accounting. Repeated unchanged batches still reach `STALLED`.

### Profile-only settings

`STATEFRAME_BOUNDARY_CHECKS` is a profile switch that the shipped product profile sets to `on`; the engine treats it as `off` when a custom profile leaves it out. When on, StateFrame compiles extra checks from public material only: the task brief, the declared public product files and the declared public tests. It never reads private task files. Those checks run through the same check executor as every other check. Public files that are not Python, such as `TASK.md` or `pyproject.toml`, are used as context and skipped by the compiler; unsafe paths are refused. Accepted values are `on` and `off`; anything else is refused at startup. Set it in a profile, not as a shell variable.

`STATEFRAME_RESULTS_DIR` is a test and operations override, not a product feature, and it can only be set in a profile: the engine child drops inherited `STATEFRAME_*` variables, so exporting it in the shell has no effect because it is not on the shell-settable list. It names the directory for run artifacts such as `react_live.log` and receipts when the engine runs without a run directory. Normal runs write those under the run directory and never need it; without it and without a run directory, artifacts go to a temp directory, never under the installed package or `src/`.

`STATEFRAME_LOCALIZE_MAX_FILES` (default 50000, hard maximum 1000000) and `STATEFRAME_LOCALIZE_MAX_SOURCE_BYTES` (default 4194304, hard maximum 67108864) are profile-only limits on the localizer's source inventory, and they are not on the shell-settable list, so shell exports of them are dropped. An unparseable or non-positive value falls back to the default, and a value above the maximum is clamped to it. When the file cap is reached or a source is over the byte cap, localize reports the omission as a typed `FILE_LIMIT` or `OVERSIZED` entry and its scope status is `INCOMPLETE`.

### Prompt cache: stable tool head

`STATEFRAME_STABLE_TOOL_HEAD` is on when unset. Set it to `off` in the shell that starts StateFrame or in a custom profile to restore per-step tool lists. Invalid values are refused.

`STATEFRAME_MENU_AVAILABILITY_TAIL` accepts `on` and `off` in the shell or in a profile. It defaults to `on` and ships enabled. The current callable menu stays in the volatile tail through omission fitting, and refused batch calls describe the authority in effect at recheck. Set it to `off` to use the historical menu placement, wording, reuse, and fitting behavior. Pass-gate checks use callable tools in both settings.

`STATEFRAME_OBLIGATIONS_GUIDANCE_GATE` defaults to `on` and shows obligations guidance only when the task's ledger is enabled. Set it to `off` in the shell or a profile to restore historical prompt and refusal wording for byte comparisons. Tool availability follows the same dispatch rules in both settings.

`STATEFRAME_CONSTANT_TOOL_MENU` defaults to `off` and the r2hc3 profile sets it to `on`. With minimal launch enabled, it lists the run's tool schemas on the first request while keeping only `list_files` and `read` callable. Other listed actions remain refused until the current request surface allows them. Dynamic recovery guidance goes in a request message.

The first request lists the run's already-filtered tool menu plus its registered offerable schemas. The current request's callable menu stays first and keeps its existing order; seed-only schemas follow by name. This makes the listing stable from request 1 when the run's offerable set is fixed. Schemas that become available later and were not in the initial set are appended in first-seen order. Only the current step's callable menu can run; a listed but unavailable action gets the usual "not offered for the current state" reply, and a short note names the currently callable actions. There is no separate seed switch. With `STATEFRAME_STABLE_TOOL_HEAD=off`, requests keep the per-step menu and the request bytes of releases before the stable tool head.

Measured live on Qwen3.6-35B-A3B served by llama.cpp, one run of each bundled example with the seed: request 2 hit the cache in every run, and the cached share of prompt tokens from request 2 on was 37-47%, against 18-22% for the same examples without the seed. The seed lists five tools earlier than before (`authored_check`, `decide`, `insert_before`, `predict`, `work`), so the cached head is about 680 tokens larger on every request (5,938 tokens instead of 5,257). To check that listing not-yet-callable tools early does not invite calls to them, the first request of five recorded runs was sampled three times with the five tools listed and three times without (Qwen3.6-35B-A3B, recorded settings): the model called none of them in any of the 15 samples in either case, and its first actions were the same.

The following live comparison is from the stable tool head before request-1 seeding, not a measurement of the initial seed. It covers the three bundled examples and two harder multi-file tasks scored with hidden tests, with three runs per task in each setting (30 runs, none void). Uncached prompt tokens per request is the server's `prompt_n` summed over a run and divided by its requests; wall time is per successful task.

| Task | Submitted (off / on) | Uncached prompt tokens per request (off / on) | Wall time per successful task (off / on) |
|---|---|---|---|
| discount_bug | 3 of 3 / 3 of 3 | 10,013 / 7,699 (-23%) | 208 s / 184 s |
| brief_to_report | 3 of 3 / 3 of 3 | 11,358 / 9,380 (-17%) | 330 s / 289 s |
| tiny_site | 3 of 3 / 3 of 3 | 11,627 / 10,682 (-8%) | 356 s / 288 s |
| multi-file task 1 | 3 of 3 / 3 of 3 | 21,498 / 18,775 (-13%) | 1,436 s / 1,459 s |
| multi-file task 2 | 2 of 3 / 3 of 3 | 23,206 / 21,027 (-9%) | 3,846 s / 1,941 s |

Over all 30 runs, uncached prompt tokens per run fell 25% (84,714 to 63,166) and wall time per run 15% (979 s to 832 s). After the first request, 14-22% of each prompt was served from the cache with the switch on; with it off, 10 of 15 runs had none. Hidden-test scores were no worse (26 against 22 of 42 passed). With three runs per task, read the outcome and wall-time columns as "not worse" rather than as a measured gain; the token reduction appeared in every task.

### Prompt cache: current authority last

`STATEFRAME_FINAL_CACHE_LAYOUT` (on by default; set it to `off` in the shell you start StateFrame from, or in a custom profile, to get the previous request order and bytes) reorders each request so that the parts that change on every step come last. The typed state frame moves after the stable carrier rows, and current authority rows (continuation limits, stop and completion authority, evidence pins, menu and read contracts) move into the final message with a small overlay that names them. The model sees the same content; only its position changes, and the request is checked to rebuild the original frame exactly before it is sent. If the reordered request would not fit the measured prompt envelope, StateFrame sends the normally fitted request for that step and records a `final_cache_layout_failed_open` event instead of stopping the run. The same happens for any request the layout cannot reorder while it is only on by default; with `STATEFRAME_FINAL_CACHE_LAYOUT=on` set explicitly, such a request stops the run with an error instead, so a layout problem is never hidden from someone who asked for it. It cannot be combined with the page log, which a custom profile turns on with `STATEFRAME_PAGE_LOG`: with the layout only on by default, the page log wins and each request records `final_cache_layout_failed_open` with reason `page_log_on`; a run that sets both explicitly stops with an error when its first request is built.

The fitter measures the layout's token overhead before allocating the request. If the final arrangement grows more than that estimate, it can reallocate against the measured growth in up to two bounded retries. A request that cannot fit even after refitting still uses the fallback above. With the default layout, source windows keep their first-delivered order across requests; newly selected windows append at the end, and evicted windows are removed without changing the order of the survivors. Failure and bookmark priorities still determine which windows fit under budget. This order is saved for resume, and an ordinary fallback request keeps it too. This keeps more of the source prefix reusable without enabling the experimental stable wire switch.

Measured live on Qwen3.6-35B-A3B served by llama.cpp (one server, 8 slots), across the three bundled examples and two harder multi-file tasks with two runs per task in each setting (20 runs, none void): from request 2 on, the server reused 6,164 cached prompt tokens per request with the switch on against 4,595 with it off (+34%), and the cached share of prompt tokens rose from 20.9% to 25.7%. The arms ran their own trajectories, and runs with the switch on sent 9% larger prompts, so uncached tokens per request are not comparable between them. 10 of 10 runs submitted with the switch off and 8 of 10 with it on: one stopped on a prompt-envelope error that now falls back as described above, and one repeated an unresolved shell effect until its deadline, which is unrelated to the layout. A token-exact replay of recorded requests, which over-counts cached tokens by about 6% for both layouts, estimates 7.8% fewer uncached prompt tokens per request on the same trajectories.

### Prompt cache: stable source windows

`STATEFRAME_WORKING_SET_STABLE_FIRST` defaults to `off`. The shipped profile enables it, and the shell can override it. With the working-set allocator and final cache layout enabled, it tries a certified request with current source windows ahead of the typed frame and volatile request authority. Broader current closure windows lead narrower ones and retained read pages. If that layout cannot fit or fails source proof, the allocator uses its ordinary layout selection. Tool availability, including navigation-only startup when enabled, still determines which schemas appear.

`STATEFRAME_STABLE_WIRE=on` is an opt-in projection on top of the default-on final cache layout; explicitly setting `STATEFRAME_FINAL_CACHE_LAYOUT=off` makes the first request refuse. The default is off, so existing request bytes stay unchanged. When the projected request would exceed the token or byte envelope, stable wire asks the allocator to trim optional content through the final layout's trim callback and projects again, up to three times, before it falls back; only a request that still does not fit is sent in the plain layout, with a `stable_wire_failed_open` event that records the measured tokens, bytes, ceilings, cause, and trim count. Within an epoch, delivered standard and model-projected source windows keep their exact bytes and order, and new windows append. A `[Source windows status]` message follows `[StateFrame volatile]`, names each current window by its path (the window message already carries its revision and line ranges), and lists every retained window, with its revision and line ranges, under `Not current, do not edit from these:`. That status text contains no em dash or en dash. The per-send rows follow the status as separate messages, in their recorded order: the `[Deferred required source paths]` notice, the `[Request diet: dropped source ranges]` notice, source coverage, `[Host fact]`, and each guidance row. They keep their wording and only change position, so nothing that changes per send sits ahead of the source windows and the cacheable head is the system message, tools, the task, and the windows. The frame splits into one stable `[StateFrame]` message followed by `[StateFrame volatile]`, which carries the whole action ledger, headcarry, recorded events, open sites, and code bookmarks when present. Other frame fields and lists keep their existing rendering and order.

Source-window parsing requires a host-owned user row before the frame. Captured user turns and native exchange rows stay opaque, even when they quote source-window headers or copy an entire window. Stable wire records row ownership in the volatile status message and checks the canonical frame position as well as row order; a projection that moves the frame across another row falls back to the plain layout with reason `projection_moves_frame`. Older recordings without ownership metadata cannot safely distinguish host windows from quoted text. Resume falls back to plain with reason `recorded_row_ownership_unavailable`; exact-byte replay stops at the changed request and continues live from the verified prefix. An older checkpoint starts a fresh epoch instead of reusing its ambiguous cached prefix.

`STATEFRAME_STABLE_WIRE_RETAIN_PREFIX` (`on` or `off`, default `off`) decides what that kept prefix may hold. Off keeps only windows that are still current and unchanged and stops at the first window that left the current set. On also keeps windows that are no longer current, up to the headroom below, which keeps more of the cached prefix at the cost of carrying stale windows. The event reports the mode as `retain_prefix`. It only has an effect with `STATEFRAME_STABLE_WIRE=on`.

`STATEFRAME_STABLE_WIRE_HEADROOM` sets the positive integer token allowance for retained but not current windows in the request; it defaults to 16000. Values below 6000 are refused because measured compactions every 2-3 requests erase the gain. When retained-window headroom exceeds the setting, request structure changes, or the full prompt envelope no longer fits with retained windows counted, the next epoch chooses a new window layout. After a headroom, re-render or envelope relayout it keeps the longest prefix of the previous window layout that still fits the request envelope, in the same order, then adds the remaining current windows in first-seen order, so the cached prefix survives the relayout (the `stable_wire_epoch` event reports `kept_prefix_windows`; a resumed run replays the prefix the recorded request kept); after a structural change they are all in first-seen order. The stable frame follows the windows and can change within an epoch without relaying out those windows. An offline comparison on recorded runs measured 16000 ahead of 12000, with a 10.3% fresh-request reduction versus 7.9% and zero compactions versus one. If a fresh current-only request still does not fit, StateFrame sends the final-layout input unchanged and records `stable_wire_failed_open`. A malformed or unprovable projection refuses instead of sending altered bytes. Epoch state is checkpointed only while stable wire is on. Stable wire remains experimental and off by default. Re-rendered delivered windows now start a new layout. Stable-wire recordings made before this release do not resume byte-exact. New recordings durably save numeric cumulative trim reserves, trim count and epoch before transport, including pending sends. Replay applies those exact trims without current-meter fit decisions, then compares the final window bytes and status epoch. Older tapes without the trim record still load; a layout mismatch emits `stable_wire_replay_mismatch` and falls back to the plain layout.

### Prompt cache: recommended llama.cpp server settings

For hybrid models such as Qwen3.6-35B-A3B, llama.cpp reuses the prompt cache only up to its last saved checkpoint, not up to the longest matching prefix. Start the server with `-cms 256 -cram 0` (keep `--ctx-checkpoints 32`, the default). Both flags matter: `-cms 256` (`--checkpoint-min-step`, default 8192) lets checkpoints sit 256 tokens apart instead of 8,192, and `-cram 0` (`--cache-ram`, default 8192 MiB) turns off the server's RAM prompt cache, which otherwise saves a slot's prompt to RAM and reloads one when a request is assigned a slot by least-recent use, clearing the slot when the reload fails. The gain below was measured with both together; neither was measured alone. A four-slot server with 65,536 tokens per slot, for example:

```bash
llama-server -m <model>.gguf -np 4 -c 262144 --ctx-checkpoints 32 -cms 256 -cram 0 --no-cache-idle-slots
```

`--no-cache-idle-slots` only states the default that `-cram 0` already forces (idle-slot caching needs the RAM cache). In a replay of four recorded runs of one task against one llama.cpp build b11044 server, these settings raised the cached share of prompt tokens by 2.7 to 8.6 points over the same server with `--ctx-checkpoints 32` alone; with the default spacing only the system and tool head (about 5,900 tokens) was reused. `-cms 1024` gained less (1.5 to 7.2 points). The server's `/props` does not report these settings, so StateFrame cannot check them for you: if the cached share of later requests stays near the size of the system and tool head, the server is probably still on the default checkpoint spacing.

### State frame: tool-call ids in the history digest

`STATEFRAME_HISTORY_DIGEST_IDS` (`on` or `off`, engine default `on`; set it in the shell you start StateFrame from, or in a custom profile) decides whether the `history_digest` inside the `[StateFrame]` block lists the recent tool-call ids (`call_ids`). The shipped profile sets it to `off`, so the block omits that list; `STATEFRAME_HISTORY_DIGEST_IDS=on` restores the legacy bytes. The ids stay in the host's own ledger and journal proofs either way: the digest's `call_count`, id chain and host index still prove coverage, only the model stops reading the list. In a paired temperature-0 replay of 30 recorded steps, omitting the ids left the model's behaviour unchanged (2.97 vs 2.90 calls per step, no edit-to-read flips) while saving the bytes of up to 64 ids per request. A legacy digest without the coverage contract keeps its ids, since there they are the coverage authority itself.

### State frame: one proof cache for host checks

`STATEFRAME_SHARED_CHECK_CACHE` (`on` or `off`, engine default `off`; set it in the shell you start StateFrame from, or in a custom profile) lets the check run after each edit and the check run at closure share one cache of proofs keyed by the check's exact instance (snapshot, check, selection, fixture and environment). With it on, a proof that one path ran is reused by the other when the key matches, and the run journal still records each check under its own event kind. The shipped profile sets it to `off`, so the default bytes and check runs are unchanged. With `on`, an identical check is reused rather than run again, so the check runs a session performs can differ from the default.

### Finishing a batch of edits

If one edit in a batch is not applied, later edits and creates of other files and read-only lookups still run when they provably target a different file and their own text never names the rejected file. This is a conservative approximation, not a proof: a kept edit can still lean on something the rejected edit would have added in a way StateFrame cannot see, so check results after a partly applied batch. Paths are compared by real location (links followed, letter case and Unicode form ignored). A later edit of the same file, an edit that mentions the rejected file, a check run, `done`, shell, a move or delete, and any call whose target StateFrame cannot read are held. An edit that changes nothing (`NO_OP`) is a success and does not hold anything. Each held call gets a receipt that names the action, its file and the earlier call that failed, for example `call 1 str_replace a.py: NOT_RUN(reason=NOT EXECUTED: HELD_AFTER_REJECTION: call 0 (edit a.py) was not applied; this call edits the same file)`. `STATEFRAME_BATCH_INDEPENDENT_EDITS` controls this. It is `off` in the engine and `on` in the shipped profiles; set it to `off` in the shell or a profile to drop every later call after a rejected edit, as earlier releases did.

Suppose a change needs a parser, a formatter and a command that connects them. Tests for the parser and formatter can pass before the command exists. When StateFrame narrows the repair menu, it keeps the file creation tool available if the current task permits it. StateFrame still checks each call before it runs. Look at the result for each file to see which changes took effect.

### Reading test summaries

A directory run can pass even when a separate check fails outside normal discovery. If StateFrame has both results for the same code, test files and environment, it limits the success message to the public check. Review the separate failure before relying on the change.

If a test selection fails after an edit, check the file path and the exact test name. For example, after renaming a test, the previous name may no longer select anything. The agent receives the tool result before the retry guidance and can request the current name. A selection error alone does not tell you whether the code passed.

StateFrame limits the tools it offers after repeated actions without progress. When a tool reports the same step during execution and again at completion, StateFrame uses the final result once if it can match both reports to that step.

Suppose you fix a discount calculation in [`shop/pricing.py`](../../examples/discount_bug/shop/pricing.py) and then change how the total rounds. Both edits request `tests/test_pricing.py`. The check queued by the first edit can run after both changes and pass. The test summary can show that pass while StateFrame still needs evidence for the rounding edit.

If StateFrame still reports stale evidence after the edits settle, request the required tests again. StateFrame can update the evidence when it matches a passing check to the current edit, the requested tests and the unchanged workspace. Other requirements can still block completion.

A workspace change during a test run leaves an open question about which code the test measured. A later automatic run can answer that question if the same tests ran against the resulting workspace without further changes. A stable failure still blocks completion when the test is required. Check the failing assertion before submitting.

If you request the same public tests again without changing the candidate, StateFrame can reuse their passing results. The receipt may list other public tests outside your request. That list describes what you asked to run. A separate requirement check can still fail, even if every public test passed.

A summary for affected tests identifies the suite as original only when the initial inventory covers the discovered test files. A directory rerun can pick up additional tests, so its summary uses a neutral label. Cached results use the same rule. The selected checks, failure details and test protections stay in force.

### Closing check: requirement recheck

`STATEFRAME_FIRST_GREEN_DISCLOSURE_WIRE` defaults off. Set it to `on` in the shell, a custom profile, or the [TOML configuration](configuration.md) to carry each new first-green disclosure on the next solver request. It requires the first-green disclosure policy, which is enabled in the shipped profile. The journal records `first_green_disclosure_delivered` when the submitted request contains the complete disclosure and `content_delivery_missed` if it is absent.

`STATEFRAME_REMAINING_SITES=wire` (default `off`) puts the remaining ticket-literal sites on final solver requests once the current product revision passes its tests, even when the request has no tool messages.

Test generation is on by default. At the first green public check, it generates and checks pytest tests in the background for numbered clauses with a Python product owner. If no public check has passed, closing and the turn limit share one fallback attempt. The solver sees all failing nodes for up to two active clauses, with related clauses sharing a slot and queued failures summarized. Set `STATEFRAME_TESTMAKER=off` to disable generation. `STATEFRAME_TESTMAKER_MAX_TOKENS` caps each generation request and defaults to 16,000 tokens.

Set `STATEFRAME_TESTMAKER_FILTER=strict` to require cross-generation agreement for generated failures. The default, `lenient`, can retain failures even when agreement is unknown.

TESTMAKER checks failing assertions for expectations stated in the issue or visible tests, including computations from public values. Boolean and `None` literals need explicit wording in the clause. A visible input/output example supports its recorded input. If a generated expectation has no public basis, the clause remains available as prose and its generated check is refused. Set `STATEFRAME_TESTMAKER_GROUNDING=off` to disable this check.
`STATEFRAME_TESTMAKER_CONSTRUCTION_CHECK` defaults to `on`. It checks generated tests that passed the admission filters for construction defects against the workspace snapshot used to run them. Set it to `off` to skip this additional check.

`STATEFRAME_VISIBLE_NO_BREAK` defaults to `on`. After the first complete green public pytest check, StateFrame records the passing node IDs and rechecks them after each product edit that changes the tree revision. Newly failing nodes appear in the next solver request and clear when they pass again. Each recheck has a 120-second budget. The switch works independently of TESTMAKER and witness authoring. Set it to `off` to disable these rechecks.

`STATEFRAME_REQUIREMENT_RECHECK=on` (off by default; set it in the shell you start StateFrame from, or in a custom profile) answers the model's first `done` of a run with the task's own sentences as a numbered checklist (at most 20, each cut at 240 characters) and asks it to check each one against its changes before finishing. It refuses once per run only, never when fewer than 2 model steps are left, and never when the task has fewer than 2 sentences. It does not call a separate evaluator, but its refusal asks the model to check the list and call `done` again, which can add model steps and requests. The run journal records a `requirement_recheck_refused` event when it fires. Request bytes are unchanged when the switch is off. Set it to `clauses` to check the issue's own numbered clauses instead of sentence fragments, or to `clauses_diff` to also show the model's own product diff; in the clause modes the check can also fire at the first step where the visible checks are green after a product change.

`STATEFRAME_HONEST_SUBMIT_VISIBLE_GATE=on` checks visible pytest cases before accepting `done`; its engine default is `off`, while the shipped `r2hc3` profile sets it to `on`. StateFrame pins the designated cases at task start, including cases that initially fail and visible cases observed calling an explicitly required public API. A failed, edited, deleted, or deselected case blocks submission. The refusal names the case, and an unavailable check reports `unverified` with its reason. Repeated submissions of identical inputs reuse the host receipt.

`STATEFRAME_HONEST_SUBMIT_REGRESSION=on` enables the regression gate. It defaults to `off` and no shipped profile enables it. When enabled, StateFrame compares the current suite with the tests that passed at run start; base-red, skipped, and timed-out tests are outside that baseline. A regression refusal names the first 10 affected tests and the total count. After three consecutive refusals with the same regressions, the next submission is accepted and its final report lists the remaining regression ids.

`STATEFRAME_GREEN_PARTIAL_DONE=on` enables measurement of public file-operation coverage for multi-file runs using done submission; set it in the shell or a custom profile to override its engine default of `off`, while the shipped `r2hc3` profile sets it to `on`.

Tasks that explicitly rule out file edits and contain no change directive follow the ordinary completion path. For other tasks covered by this switch, every `done` on an unchanged candidate returns `NEEDS_WORK`, including for tasks that bind no paths. All file changes count, including edits to tests. If the candidate changes any files and leaves bound paths unchanged, the first `done` returns a `NEEDS_WORK` notice listing those paths with their clause IDs and source spans. A second `done` on the same candidate digest submits it as `PARTIAL` (unverified) and records those paths. For example, if the task asks to update `src/app.js` and only `spec/pricing.js` changes, the notice and submission both name `src/app.js` as unchanged. Any edit resets the notice. On the last funded model turn, the run can submit the noticed candidate as partial. The seal records the coverage contract and candidate digests alongside public test status. Independent behavioral verification remains a separate result.

A single sentence can name a file edit and also request a separate behavior change. For example, “Update `headline.py` and change `total_with_tax` to include tax.” The submission check can bind `headline.py` when both targets are editable and eligible for delivery, and the original sources identify one definition of `total_with_tax` in a different file. It leaves the joined sentence unbound if either path is a protected hook input, the wording makes an edit optional or ambiguous, or another definition, import or assignment can bind that name. A matching filename alone cannot settle a phrase like “at checkout.” A file notice records an outstanding edit. Use project checks to verify the behavior.

Measured on Qwen3.6-35B-A3B on two harder multi-file tasks scored with hidden tests (3 runs per arm): on the first task, 2 of 3 recheck runs passed 8 of 9 hidden tests and one passed 2 of 9, against 2 of 9 in all 3 runs without it; on the second task every run passed with or without it. The check costs extra steps: over the 6 runs, 53 model requests and about 1.36M prompt tokens with the switch, against 27 and 0.62M without it, most of that on the task that already passed.

### Shell: persistent directory and variables

Output from commands and background jobs shows the project folder as `.`. Commands start in that folder, so a path copied from the output works in the next command. With `STATEFRAME_SHELL_STATE=on` a command can start in another folder, so paths are not shortened this way.

`STATEFRAME_SHELL_STATE=on` (off by default) keeps the shell's working directory and exported variables between foreground `shell` calls, so `cd sub && export X=1` followed by `pwd; echo $X` prints `sub` and `1`. Each call starts in the directory the previous call ended in and with the variables it exported or unset; a reply names the directory when it is not the workspace root. A directory outside the workspace, or one a later command removed, falls back to the workspace root. Variables the shell maintains itself (`PWD`, `OLDPWD`, `SHLVL`, `_`) and `STATEFRAME_*` names are never carried; at most 256 variables and 64 KiB are kept. A call that times out keeps the previous state. Background jobs and custom or MCP tools still start at the workspace root with the base environment. The state is part of each call's replay record, so resume reproduces it. With the switch off, commands, request bytes and the tool tape are unchanged.

### Commits you can review

`STATEFRAME_GIT_COMMIT=on` (off by default) gives the agent two tools. `git_commit(message)` records the current working copy as a commit on the current branch, and `git_branch(name)` starts a new branch from the current branch's latest commit. Neither changes files or touches your repository: each commit is a snapshot in the run folder, and secret paths are never included. After the run, StateFrame writes one `git format-patch` series per branch to `<run-dir>/commits/<branch>/` and prints where it is. Apply a series to your checkout with `git am <run-dir>/commits/main/*.patch`. The first patch applies on top of the state the run started from. Commits are deterministic (fixed author `StateFrame` and timestamps), a commit with no change is refused, and a run holds at most 200 commits. Resume serves each recorded commit from the run folder instead of committing again. With the switch off, the tools are not offered and request bytes are unchanged.

### Micrograph evidence

Set `STATEFRAME_MG_INVARIANT=on` in a custom profile to show which parts of the first applied Python edit write to state named in a numbered issue invariant.
Set `STATEFRAME_MG_CALLER=on` in a custom profile to show a statically resolved caller and the state written by its callee at the module's first applied edit.
Set `STATEFRAME_MG_RED_OWNER=on` in a custom profile to show product frames identified in a failing pytest receipt.
Set `STATEFRAME_MG_RUNNABLE_PROBE=on` in a custom profile to suggest an interruption test when a Python operation named in a numbered issue clause first imports successfully in the check sandbox.

The executed checks default to off. Set `STATEFRAME_XC_LOAD=on` in a custom profile to surface blocking ship-tree import failures on changed Python modules and run static name and attribute checks on modules that import cleanly. Set `STATEFRAME_XC_SMOKE=on` in a custom profile to exercise changed Python entry points using fixtures from pinned original public tests.

The checks run on the first complete green for a product revision, during an idle tail after a write or after a done attempt that leaves the solver running. New findings ride the next solver request in the micrograph slot without spending a turn.
All four switches default to off. When enabled, the edges share a final-wire block on the next solver request.
Set `STATEFRAME_MG_BYTES` in the custom profile to cap that block in UTF-8 bytes. It defaults to 1200 and drops whole edges that exceed the remaining budget.
Set `STATEFRAME_MG_PROBE_MAX` in the custom profile to limit runnable probe suggestions per run. It defaults to two, accepts zero to disable suggestions, and caps higher values at two.

## Checkpoints and resume

A resume carries on from the work saved at the stop by repeating the recorded actions. A run that stopped at its step limit can only continue with a larger `--max-turns`. The limit is part of the first request, so nothing can be repeated. If the run changed files, resume continues from them in a new run at `<run-dir>-continued` and leaves the stopped run as it was; the turns already used count toward the new limit. If it changed nothing, it restarts live from request 1 in the same directory. A run type that cannot continue in a new run (see [Known limitations](../../KNOWN_LIMITATIONS.md#resuming-a-stopped-run)) refuses a larger limit once it has changed files. The message lists the files in `workspace/` to copy into your repository before you start a new run. A run started by another release also continues in a new run. Only work the resumed attempt rebuilt is ever delivered or applied. If that attempt may have stopped before it repeated the recorded actions, StateFrame delivers what the attempt has, as before, and prints where the work saved at the earlier stop is kept so that you can compare or copy it yourself. A resume with a raised limit, or on another release, reads the files saved after each step of the stopped run. If the newest cannot be read, it says so and uses the newest one that can; if none can, it refuses. A continuation is followed only when its folder belongs to you or to the owner of the run you named; resume names one that it ignores. Keep the folders of a chain together: if one in the middle is gone, resume refuses and names the newest one, which you can resume by its own path. Every other resume repeats the recorded actions from the starting files whatever state those files are in. `saved-work.json` in the run directory records where the saved files are.

A run started with `--timeout` keeps its remaining wall-clock allowance on resume. The countdown resumes after replay. To give the resumed attempt a new 3,600-second limit, run `stateframe resume RUN_DIR --run-timeout-seconds 3600`. Recorded tool calls and decisions still count toward their limits.

Checkpoints are on by default, with a save attempted at every engine step boundary and the two newest kept; a save is skipped while the previous writer is running. They are signed with a per-install key in `~/.stateframe/checkpoint.key`. Checkpoint restore applies to compatible runs with and without the shell; runs with hooks, per-step models or widened edit scope resume by replay and never restore a checkpoint. Resume compares the raw bytes of every request after the restored checkpoint and the first in-flight request with their recorded bytes before going live. A request that was still waiting for its answer when Ctrl-C or `kill` stopped the run counts as in flight, not as failed. An explicit model name swap may change only the leading top-level `model` field. The run's time-left countdown (`sandbox_seconds_remaining`) is compared at its recorded value, since a rebuilt request is made later; every other byte must match. Checkpoint restore admits only classified audit or deterministically rehydratable journal tails; an unknown or unreconciled state-changing tail blocks checkpoint restore. If no checkpoint qualifies or a request differs, resume falls back to full replay. Full replay refuses a changed completed request before using its response. If the unanswered in-flight request differs, it records the divergence and sends the rebuilt request live. Set `STATEFRAME_CHECKPOINT=off` to skip selection, restore and later saves on resume. See "Checkpoint settings" in the README for other switches and measured disk use. When a run finishes for good (its result was submitted, or it stopped on an error that would only repeat, so resume would refuse it), StateFrame removes its checkpoints and prints how much it freed; `--keep-checkpoints` (or `STATEFRAME_KEEP_CHECKPOINTS=1`) keeps them. It also removes the run environment (`--keep-run-env` keeps it) and compacts the journal, blobs and preflight requests; see [Run storage](storage.md) for the finished-run layout. Stopped, cancelled, killed and crashed runs keep their newest snapshots; archived attempts retain diagnostics without snapshot payloads.

## Determinism scope

Identical inputs give identical requests on the measured workload apart from three clock fields (the time in the environment panel, how long a job has run, when a navigation handle expires). Tool output the engine does not recognize as volatile can still differ. See KNOWN_LIMITATIONS.md.

## Agent tools

The default shell mode runs bounded foreground commands and can start read-only
background jobs in the composed loop. The sandbox and post-command effect checks
enforce filesystem authority; the standard-mode program filter is a convenience.
Executable-bit changes are restored. Workspace effect scans, capture, and
restoration stream in 1 MiB chunks with before-and-after identity checks and no
per-file, entry-count, or aggregate-byte cutoff; operating-system errors fail
reconciliation instead of accepting partial scans.
Shell, job and custom-command output delivery shrinks to fit the measured
request while the full taped observation remains on disk within collector limits.
Shell output does not count as a source read or an engine check. Network installs
need `--shell-network full`, and installs in the run environment last only for that
run. See [Agent tools and execution safety](tools.md) for each tool, its arguments,
policy, refusals and resume behavior.

### Foreground shell evidence

A successful foreground shell command can be left out of the refusal history sent to the
model. StateFrame matches the exact call and complete normalized observation in the
step ledger to the recorded execution for the current run. It verifies that the
workspace and the run's Python environment records match before and after the call.
With `STATEFRAME_SHELL_STATE=on`, a successful call can still carry its working directory
or exported variables into the next call. The model can read the latest tool reply, and
the terminal view keeps its original record. If the evidence is missing, clipped or
inconsistent, or the command triggered a restoration warning, StateFrame uses its
ordinary refusal history.

### Foreground shell settings

`--shell standard` enables bounded foreground commands by default. The sandbox
is the security boundary; its program filter is a convenience, and interpreters
and build scripts can run other programs within that boundary. `--shell read-only`
uses an inspection grammar, a read-only workspace, scratch-only writes and no
network. `--shell unrestricted` removes the filter. `--shell off` hides the tool.
Host execution requires explicit `--shell unrestricted --shell-sandbox off`.

`--yolo` is available on `run`, `chat` and `resume`; on run and chat it fills omitted shell settings as `--shell unrestricted --shell-sandbox off --shell-network full`, while explicit shell flags win: with a narrower `--shell` or `--shell-sandbox on` the sandbox stays on and the network keeps its default. A run that was granted host access records it, and resume requires `--yolo` again; it refuses `--yolo` for other runs. This enables arbitrary host shell commands that can modify files beyond the workspace and access the network; hooks, checks and MCP remain sandboxed.

Networking defaults to loopback. Use `--shell-network none` to disconnect it or
`--shell-network full` for network installs. `--shell-allow`, `--shell-deny` and
`--shell-read` extend the host policy. Chat answers `--shell-ask` requests on its
TTY; unattended runs decline. Confirmation expires after 120 seconds.

The default run environment clones the selected virtual environment or creates
a system-site environment from the selected base interpreter. Installs affect
this run only; update dependency declarations to keep them. Engine checks and
final host checks use the same environment. `--no-run-env` disables provisioning.
Shell output grants neither source-read credit nor test evidence: use native
reads and `run_tests` for those. Authorized product changes invalidate earlier
reads and checks; protected tests are restored from the immutable start snapshot.
Plain-loop mode retains its declared-product-only edit/export contract.

A shell-enabled resume restores the environment and scratch state from a
checkpoint when one qualifies (it copies the run directory and saves the
execution session unstarted; no checkpoint is taken while a background job
runs), and otherwise replays from the beginning. Local calls caught up after the
restore point, or during a full replay, must reproduce their
exit code, workspace and environment identity before their recorded output is
served. Full-network and host calls require `--replay-external`; incomplete calls
refuse resume. Raw retained output and truncation counters remain in the run
directory. The foreground shell tool does not launch background shell commands; read-only background jobs use the separate job tools.

The shipped profile enables the working-set allocator by default (`STATEFRAME_WORKING_SET_ALLOCATOR=on`), including read captures, read attempt/result audit events and read-time admission. Fresh pages are shortened on whole-line boundaries when needed to fit the measured request envelope; a page with no admissible line returns `REFUSED_ADMISSION` with a continuation cursor. The allocator owns ON request composition: its complete provider wire is certified and measured before read-only final validation. Accepted assignments persist residency, and failed sends retain exposure debt. Set `STATEFRAME_WORKING_SET_ALLOCATOR=off` to opt out and retain the 0.6.23 request bytes. The switch accepts `on` and `off`, not `1` and `0`. `STATEFRAME_STABLE_WIRE=on` is incompatible with allocator ON and is refused before allocation. A resumed run keeps its recorded setting.

In composed runs, HERO sends the complete current product files and visible test files ahead of optional frame and history context. It runs the visible checks at intake when no public result exists and carries up to 4,096 bytes of the latest output. If the complete source cannot fit, StateFrame keeps the most relevant files whole and lists every other file with its size, so the model can read it when needed. Files imported by the checks come first, then files the task names, files those import, and files that use names from the task. Files changed during the run, then the files you name, with `--target` or by path in the task, come before all others.

Room is given out by these rules:

1. The complete task comes first. No file shortens it.
2. Small changed files, then small named files, then small check files come before all others, up to about a tenth of an ordinary request together, the smallest first if they need more. The reply to the model's latest tool calls is shortened to make room for them. A very large loaded skill, or a long task with a smaller context than 65,536 tokens, can still leave room only for listing them. The model can then read them with a tool.
3. Larger changed and named files are shown while that reply keeps at least as much text as they take.
4. All other files only use room that reply does not need. Loaded skills and the newest page of a long task never give way to a file. A large reply or an older page can still take the place of a loaded skill; a notice then names the skill. Earlier task pages count as pages the model has already seen.
5. Pages the model has already seen can give way to files, but keep a useful part of at least 2,000 bytes. This always holds for the small files of rule 2. For other files, such a page can also stay, and the file is listed instead. Optional host text comes last.

A large check file is ranked like any other file. A file that is left out is listed with its size, and is offered again when the latest replies are smaller. The task is replaced by an opening section and a page route only when the complete task cannot fit beside a useful reply. Each page read then returns at least 2,000 bytes, or the rest of the text, whenever the request has that much room.

Two limits decide the size. `STATEFRAME_CEILING` (40,000 tokens in the shipped profile) bounds an ordinary request whatever the model's context size. The required source may go above it, up to the smaller of the room left in the context and a fixed byte limit (328,104 bytes with a 262,144-token context). Without a tokenizer, tokens are estimated from bytes on the safe side, so the real token count is usually well below the limit. Raising `STATEFRAME_CEILING` lets larger requests through and costs more per request.

If the request does not fit even with every source file left out, the run stops before sending it. The terminal line `the request is too large to send` and `problems` in `summary.json` give the size of the smallest request, the limit it exceeds and what to change. With a tokenizer both numbers are prompt tokens. Without one the prompt token limit is held in bytes, and the message says so. If the task itself is too long, the run goes on, and one line, `the task is too long for one request`, says how many characters of the task each request holds; the same text is under `problems` in `summary.json`. The model can read the rest of the task page by page, but may miss part of it, so a shorter task or a task that points to a file in the project is safer. Neither message is sent to the model. The source-first path requires `STATEFRAME_WORKING_SET_ALLOCATOR`, `STATEFRAME_DELIVER_REQUESTED_BYTES`, and `STATEFRAME_SOURCE_WORKING_SET`, which all default to `on`. Set any of them to `off` to disable this path. An unscoped checkout can include local library copies among its editable product files; they compete for the same room, so name the files that matter with `--target` and `--edit`. Set `STATEFRAME_HERO_SOURCE_EVIDENCE=off` to let the allocator deliver all source in pages. The shipped profile uses a 4,096-token thinking budget and sets both `REACT_REQUEST_TIMEOUT_S` and `STATEFRAME_PER_REQUEST_TIMEOUT_S` to 5,400 seconds. When only the REACT timeout is set, the transport uses it for each request.

When preparation stops before a required-source request can be sent, the run summary
reports the measured limiting capacity when available. A prompt token estimate is
labeled as an estimate. With `--json`, see `engine_terminal.suspension.violated_limits`
and `prompt_limit_diagnostic` inside the suspension. Verified serialized-byte
overflow retains its proof. `stateframe inspect` shows requests that were sent.

## Efficiency experiments

Set `STATEFRAME_FL_WRITER_ANCHOR=on` to retain the verified FL anchor on a live continuation-journal writer. It scans once, hashes subsequent appends, and rebuilds after ownership or file-state changes. Sealed journals use the single-pass reader. Defaults off.

Set `STATEFRAME_CATALOG_ENTRY_BLOBS=on` to persist changed structural entries as content-addressed files and publish a compact manifest. The first build can import a legacy cache. The manifest and entries share its attempt-local cache directory and retention policy. Defaults off.

For a stable-wire comparison, use an allocator-off control and keep the shipped allocator-on run as a separate baseline. Provider uncached prompt tokens per completed run measure the deployment effect.

Object-backed checkpoints reuse immutable payloads across warm saves. Include the first publication and changed objects when measuring `STATEFRAME_WORKSPACE_OBJECTS=on`.

Set `STATEFRAME_SHARED_CHECK_PASS_ONLY=on` to share executed passing check receipts between repair and closure. Failures and unexecuted checks run again, including after journal rehydration. This setting also restricts the broader shared cache when both switches are on. Defaults off.

`STATEFRAME_SHARED_CHECK_CACHE=on` shares exact-instance check receipts between repair and closure. A changed fixture, environment, or active alignment ledger requires a fresh check.

Set `STATEFRAME_CHECKPOINT_AFTER_CHECK=on` with a sparse checkpoint cadence to offer one extra off-cycle save per attempt after a completed passing or failing test. The ordinary new-send, writer and disk checks still apply. Defaults off.

Set `STATEFRAME_CHECKPOINT_EVERY=4` to offer a save every fourth engine step. Use `STATEFRAME_CHECKPOINT_EVERY=2` for a shorter replay tail. The default is 1. Resume replays the recorded tail from the latest published generation.

Set `STATEFRAME_CATALOG_COMPARE_BYTES=on` to compare the encoded structural catalog against the file before replacing it. It works independently of clean-hit detection. Defaults off.

With stable wire enabled, set `STATEFRAME_STABLE_WIRE_CURRENT_ONLY=on` to start a new layout epoch when a previously delivered window drops out of the current source set. This frees its prompt bytes. Replay follows the recorded layout. Defaults off.

Set `STATEFRAME_ALLOCATOR_SKIP_NORMALIZATION=on` to omit the normalization pass whose result the working-set allocator discards. The request still goes through diet measurement and wire validation. Defaults off.

Set `STATEFRAME_DEGENERATION_GREEDY_REPLAN=on` to apply capped degeneration recovery at an explicit zero temperature when the main replan switch is off. Defaults off.

Set `STATEFRAME_DEGENERATION_REPLAN=on` to send a repetitive, output-capped primary reply to typed truncation recovery when the sealed request is already at its output ceiling and its temperature is zero. Sampling-temperature requests keep the identical retry, which may recover a complete final action. Requires the degeneration guard. Defaults off.

Set `STATEFRAME_FL_SINGLE_PASS_ANCHOR=on` to hash the FL checkpoint journal prefix in one scan. Capture uses the latest submission and verifies its inline, blob-backed, or identical retry payload. Defaults off.

Set `STATEFRAME_CATALOG_SKIP_CLEAN_WRITE=on` to skip encoding and replacing the structural catalog when its persisted entries need no updates. A missing or invalid catalog is still published, including for an empty repository. Defaults off.
`STATEFRAME_A9_BYTE_WALL_RECOVERY` defaults to `off`. Set it to `on` in the shell or in a profile to let the working-set allocator qualify eligible full pages by exact token count when the calibrated byte limit blocks them. Explicit byte ceilings still apply. The switch accepts `on` and `off`.

`STATEFRAME_BYTE_WALL_DEGRADE` defaults to `off`. Setting it to `on` first exact-token qualifies eligible full pages, then tries legal source-preserving reductions; only if those fail may the allocator replace a fresh read with an exact, revision-bound page and advancing cursor. Requests that already fit keep identical bytes with the switch on or off. The switch accepts `on` and `off`.
