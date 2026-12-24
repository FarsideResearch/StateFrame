# Agent tools and execution safety

StateFrame offers a tool only when its run settings and the current request allow it. A disabled tool is absent from the menu. Tool output is an observation, not a claim that a file was read or a check passed. Use `read` for source-read evidence and `run_tests` for engine check evidence.

If no repository tests exist, a declared build or type check can verify the result; an `authored_check` can supply evidence when there is no declared check. The result says which kind of evidence was used, or `unverified: review the diff` if there was none. For a candidate with changes, a successful test command needs a positive test-count receipt to earn `verified by tests`; a command name alone is not enough. When the captured candidate has no changed files, successful tests say `no files changed; existing tests pass`, a successful command or build check says `no files changed; existing check passes`, and a successful agent-written check says `no files changed; agent-written check passes`. In generic mode, or with pytest and `--protect-tests task` or `off`, a `done` call may instead report a wrong judging test with its path, test name, assertion, reason and observed behavior. That stops the run without a verification claim. Pytest `all` keeps its frozen `done` tool schema without `test_wrong`.

The existing file and check tools are `grep`, `list_files`, `read`, `edit`, `str_replace`, `insert_before`, `authored_check`, `file_create`, `run_tests`, `read_check_receipt`, `recall` and `done`. Some runs also offer probe and whole-module operations. The following tools add command execution, file housekeeping and outside observations. Each accepts an optional `why` string.

An exact text edit (`str_replace`) is applied when its old text occurs exactly once in the file as it is now, even when a shell command, a formatter hook or you changed the file after the model read it. The reply then says that the file had changed and shows the edited lines with a few lines around them. Otherwise the edit is refused, and for a changed file the refusal shows the current text at the most likely place. Replacing a whole file or definition with `edit` needs the version the model read last.

A repository search page can report `total=0` and `scan_complete=true` alongside `non_text_files=2`. The search found no matches in the text it could scan and skipped two files. A page with hits can also report skipped files. The count covers the search, so do not add it across pages. When the count is zero the field is omitted.

A second identical empty search at the same revision keeps the exclusion count in the repeated search notice. Use another permitted lookup to check a relevant file. Repeating the same query cannot recover the skipped text.

A `grep` miss can include a hint about a Python definition in the requested scope. If an edit moved the definition or changed its signature, the next lookup uses the current file. A hint is a place to read. It does not count as a matching line.

If a `run_tests` selector is refused before dispatch, the tool reply names the refusal and the run can continue with another action. The refusal does not count as a passing or failing test.
Text replacement takes a path, the exact text to find, and replacement text. The old text must occur exactly once, and each call replaces that one occurrence. It has no batch form. For a pytest check, a target may be a test file, a file and test name separated by `::`, a bare test name, or an existing test directory. Directory paths such as `tests/` and `./tests/` are accepted. A path-like target must resolve inside the repository before the check starts.

## Starting checks on macOS

During setup, StateFrame records the executable locations it can inspect. A protected link in a system directory no longer prevents it from finding other tools. You can leave macOS permissions unchanged.

While draining check output, the parent observes child exit without consuming the exit status. On Python builds without `os.waitid`, it uses the same operation through macOS's system library. The parent can still wait for the original process and collect its result.

## Recovering a passing repair

A run can fix an import, make a second edit that breaks a calculation, then run out of turns. Even if the starting project could not be scored because of a syntax or import error, the checkpoint selector can now deliver the earlier fix. It needs a complete pass on the same original pytest cases that exposed the later regression.

This comparison applies to the default pytest command when all original tests are protected and the ordered check paths match the pinned files. A custom command, changed selection, incomplete run, skipped case or fixture error leaves the existing fallback in place. Scoring can run extra local checks within the remaining time budget. It does not request another model response.

## Automatic Python build checks

When StateFrame finds Python packaging metadata and source files but no runnable pytest tests, it can select `python -m compileall`. Suppose a run starts with `app.py` and moves a function into a new `labels.py`. The final build checks both modules. If the run renames `app.py`, the build checks the new path.

For a long list, StateFrame can combine files into directory arguments and exclude unrelated files. It must verify the exact selection before using a grouped command. If there is no safe selection within the command limits, the build cannot confirm the change. A command you supply keeps its original scope.

## Generated checks with async helpers

A parameter such as `encoding="utf-8"` in a function signature is ordinary code. The reader also allows that text in a docstring or after code on the same line. It still skips a source encoding declaration at the top of either file.

A generated test can run a small coroutine to check a public function. For example, if the task requires `normalize` to return uppercase text, the test might contain this assertion.

```python
import asyncio
from labels import normalize

def test_normalize():
    async def check():
        assert await normalize("blue") == "BLUE"
    asyncio.run(check())
```

StateFrame checks that the test calls the helper and that the comparison uses the function's result. Calling `check()` alone would create a coroutine without running the assertion.

When the ordinary check reader misses this pattern, StateFrame asks the existing reviewer to compare the test with the task. A follow-up question can use one more review call. Both calls leave room for the remaining checks and their possible replacements. Approval keeps the original test intact. Read its execution result to see whether the product met the requirement.

## Generated checks that are async

A generated check can also be a coroutine:

```python
from labels import normalize

async def test_normalize():
    assert await normalize("blue") == "BLUE"
```

If one of your pytest plugins runs such tests, it runs this one too. Otherwise StateFrame runs it with asyncio. Async fixtures from the check or your `conftest.py` share the event loop of the check. Tasks the check leaves running are cancelled, and the usual time limit applies.

A failure is shown to the model with a note that the check may be wrong, and the run summary lists it. It does not stop the model from finishing. A failing check that is not async still can.

StateFrame does this only for the checks it generated. If the model starts pytest itself in a shell, and for your own tests, only your plugins decide what runs.

## Reading pytest results

Suppose pytest reports `FAILED test_cart.py::test_total[gift card-usd] - assert 3 == 2`. The failure detail now keeps the full example ID. Use the entire ID as one test target. If you rerun it in a shell, quote it so the space and brackets reach pytest unchanged.

A successful command can still skip every selected test. When the pytest runner reports a complete set of outcomes for that execution, the check result can include `pytest_calls=0 passed=0 skipped=1`. No test body ran in this example. A skip inside a test body counts as a call. Expected failures and unexpected passes appear separately. These counts describe pytest execution and cannot tell you which product lines ran.

## Following a failed call

If a failing pytest check reaches a function in the declared target, the host can use the preceding traceback location to rank indexed examples. For example, several classes might define a method named `apply`. Seeing the arguments at the failing call site can help narrow the cause before editing.

The host checks the file against the indexed source and looks for a single matching call at the reported line. The lookup keeps its usual size limits and can skip stale, ambiguous or oversized examples. This ranking does not change test results or grant any tool permissions.

## Checking a missing import

Suppose a task asks callers to use `from catalog import Item`. A failed witness import can defer completion if the host finds no such binding in the package. Defining `Item` inside a factory or on a class leaves that import unresolved. Exposing it at module scope can resolve the gap.

The host reads the source without importing it. A wildcard import or a module-level `__getattr__` can make the answer uncertain. The host ignores stale observations and discloses an unchanged export gap after three deferrals.

## Interpreting a prediction

When the tool menu includes `predict`, it can try a candidate in a scratch workspace. Read `public_tests` for the result of the selected checks. A passing selection can leave other requirements untested. The `clauses` list reports `UNPROBED` for each requirement without its own applicable evidence. A setup failure cannot tell you which requirement failed. Inspect the public result before changing the implementation.

## Reading source

A long task can advertise a reference beginning with `@stateframe-task-`. Pass the complete reference to `read`, and use the returned cursor to continue. If the leading `@` is missing, the error identifies the current reference when the caller can use it. A workspace file with the requested name takes precedence.

The `read` tool supplies source-read evidence. Files containing a NUL byte are reported as binary and their contents are withheld; UTF-16 files are reported as binary. Invalid UTF-8 text without NUL bytes is shown with replacement characters and a note identifying the undecodable bytes.

By default, `STATEFRAME_STABLE_TOOL_HEAD` keeps provider-visible tool definitions in first-seen order after they are first offered. A listed tool is not necessarily callable on the current step: dispatch still follows that step's callable menu. Calls outside the menu are refused with `not offered for the current state`, and the request names the callable tools. Set the switch to `off` to restore per-step lists; see [Running](running.md#prompt-cache-stable-tool-head).

When a run selects a [skill](skills.md), `skill_load(name)` is also offered. It loads a bounded user-role instruction body and creates a settled observation. It grants no source-read or check evidence. Skills, web access and custom or MCP commands that you select stay callable when the tests already pass and a task requirement is still open. Their permission checks are the same on every turn. Skill command definitions are offered only with `--trust-skill-tools` and follow the custom command rules below.

The parent can also receive `parallel` when subframes are enabled. It admits independent, explicitly owned file work,
then validates and publishes each proposal before dependents or the parent observe it. Subframes receive a narrower
tool surface; deletes, moves, shell, Git, web, custom tools, MCP tools, `skill_load` and nested `parallel` calls stay
parent-only. See
[Subframes](subframes.md) for the contract, admission checks, wire-visible request behavior, and recovery rules.

## Replacing a whole function or class

Some runs let the agent replace a complete top-level function or class. Text inside string literals is treated as data. Lines that hold only spaces, and characters such as the Unicode line separator, are kept as the agent sent them. For example, a template that needs an indented blank line keeps it.

Only real Python newlines separate lines. When a nested definition is indented to fit its parent, docstrings move with the code. Their lines that hold only spaces are kept as sent. Lines inside every other string literal, such as an assigned template or an argument, are data and are not indented.

New code uses the newline style that appears most often in the file (LF, CRLF or CR). That includes newlines inside multi-line strings, which Python reads as `\n` in every style, so their values do not change. A file with mixed endings keeps every byte outside the replaced definition. A whole-file replacement writes the content as sent.

## Choosing a unique replacement

A literal replacement needs a single starting position. For example, `ana` occurs twice in `banana`, starting at the second and fourth characters. To change the last occurrence, supply enough surrounding text to identify it uniquely. The edit preview and the replacement use the same rule.

## Shell and jobs

`shell(command, timeout_seconds?, background?)` runs `/bin/sh -c` in the run's execution session. `command` is required, nonempty text of at most 16,384 characters. A foreground call defaults to 120 seconds; `timeout_seconds` accepts 1 through 600. `background: true` starts a job, with a 600-second default and the same 1 through 600 range. At most four jobs may run at once. The shell tool is offered unless `--shell off` is set. Each foreground call starts at the workspace root with a fresh environment, unless `STATEFRAME_SHELL_STATE=on` keeps the directory and exported variables between calls (see [Running](running.md)).

A foreground reply shows the command (first 200 characters), exit code or timeout, elapsed time, shell policy, network mode and bounded merged stdout and stderr. It also lists authorized file effects, restored unauthorized effects and a changed environment identity when applicable. ANSI escapes are removed, carriage-return progress lines are collapsed and run, home and scratch paths are normalized. Binary output gets a byte-count notice. Text output initially keeps up to 6 KiB from each end with an omitted-byte count. Near the prompt limit, delivery shrinks further against a measurement of the whole request. The status and effect summary remain intact, and the tool tape retains the full observation; process output itself is retained only up to the supervisor's output cap. The shorter delivery states both its omitted observation bytes and bytes already omitted from process output. A zero exit code, including from a shell-run test command, does not satisfy the engine's completion checks.

A command can exit with 0 although StateFrame removes what it created, for example `node_modules`, `build` or an `*.egg-info` folder. The reply then starts with `NOT KEPT:` and names the folders, because an install or build into them did not take effect.

When a long command result is shortened, the next request may lose the beginning of the file change list. StateFrame checks whether the complete recorded list fits while keeping the command output already shown and all neighboring messages. If it fits, the next request includes the list. The check uses the recorded result and does not run the command again.

When `job_wait` waits for text, a UTF-8 character can arrive in separate reads. The wait checks complete text while output is still arriving. Only retained output is available to a new wait, so an earlier match can already have left the buffer.

Background jobs receive a read-only working copy and a writable job scratch directory. They cannot generate product files. A successful launch replies `started job j1: <command>`. Job controls remain available while a job exists, including after checks turn green:

| Tool | Arguments | Result |
|---|---|---|
| `job_wait` | `job`, `until: exit\|output\|endpoint`; optional literal `text` for output, TCP `port` (1 through 65535) for endpoint, `timeout_seconds` (1 through 600, default 120) | `met`, `timeout` or `exited`, the exit code, elapsed time and a bounded output tail. Endpoint means a connection succeeded, not that this job owns the port. |
| `job_output` | `job`, optional `tail_lines` (1 through 200, default 200) | Current state, exit code and retained tail. |
| `job_stop` | `job` | Stops the supervised job and reports the number of processes stopped. |

The frame carries a `jobs` section with IDs, shortened commands, state, exit codes, recent events and bounded new output. One sequenced snapshot is used throughout each logical request, including retries. The retained output ring is 1 MiB; older bytes can be lost and are counted. `done` stops remaining jobs before completion.

Shell refusals use `REFUSED <CODE>: <reason>`: `SHELL_OFF`, `READ_ONLY_POLICY`, `DENIED_PROGRAM`, `ASK_DECLINED`, `NETWORK_OFF`, `JOB_LIMIT`, `SANDBOX_UNAVAILABLE`, `TIMEOUT` and `CLEANUP_FAILED`. `NETWORK_OFF` names `--shell-network full` for detected dependency-install commands. `TIMEOUT` includes partial output. `CLEANUP_FAILED` stops the run because effects cannot safely be inspected. Job controls use `UNKNOWN_JOB` and `BAD_CONDITION`; invalid background timeouts use `DENIED_PROGRAM`.

### Several calls in one reply

When the agent sends several calls in one reply, they run in the order given, and each gets its own result. A shell command sees the edits made before it. Its permissions, sandbox, limits and effect inspection are the same as for a single command.

Whether later calls still run depends on the files the shell command left behind:

| The shell command | Later shell commands and edits in the same reply |
|---|---|
| Exit code 0 | Run. |
| Another exit code, no file changed (for example `grep` without a match, or a failing test command) | Run. The result shows the exit code. |
| Another exit code after it changed files or installed packages | Held. |
| Hit its time limit, was killed or was refused | Held. |

A held call does not run. The agent is told which call failed, its exit code if it has one, and why the call was held. Lookups still run. Checks and `done` also run, except after a refusal or a time limit that changed no file: then they are held too. A failed lookup or test run changes no files, so it does not hold a later shell command.

An edit of a file that an earlier shell command in the same reply changed follows the same rule as in a later reply: an exact text edit is applied when its old text occurs exactly once in the file as it is now, and replacing the whole file or a definition needs a new read first. After a refused edit, a later shell command in the same reply is held; see [Finishing a batch of edits](running.md#finishing-a-batch-of-edits).

## Command policy

| `--shell` mode | Workspace | Commands |
|---|---|---|
| `off` | No shell tool | Default run environment is also off. |
| `read-only` | Read-only; scratch writes only; network none | Inspection programs and restricted pipelines, `&&`, `;` and `/dev/null` redirection. Expansion, command substitution, file-writing options and other syntax are refused. |
| `standard` (default) | Writable under reconciliation | Sandbox boundary plus a convenience program filter. `sudo`, `doas`, `su`, `ssh`, `scp` and `git` are denied; `curl`, `wget` and `nc` are also denied with network none. Interpreters and build scripts may run other programs inside the sandbox. |
| `unrestricted` | Writable under reconciliation | No program filter. The same sandbox and effect policy still apply. |

`--shell-network none|loopback|full` defaults to `loopback`. Use `full` for network dependency installs. `--shell-allow PROGRAM` suppresses an ask prompt for that program; it does not override the standard-mode deny set or `--shell-deny PROGRAM`. Both flags repeat. `--shell-read PATH` adds an explicit read-only root. The policy is applied to the command text before `/bin/sh` runs it; it cannot constrain what an admitted interpreter or build script launches. `git` has a separate read-only tool. The shipped product profile uses the composed loop. The plain loop allows foreground shell but refuses background jobs before execution and requires Git, web and custom tools to be disabled. Lean mode is not supported by the product profile.

`--shell-ask` asks before a program outside the inspection and `--shell-allow` sets. It defaults off for `run` and on for `chat`; `--no-shell-ask` changes that. Chat reads the answer from its terminal. An unattended run declines, and a request expires after 120 seconds. Decisions are recorded for resume.

`--shell-sandbox off` requires `--shell unrestricted` and prints `WARNING: SHELL SANDBOX OFF; COMMANDS CAN ACCESS THE HOST`. This is host execution, with access beyond the declared roots. It is authorized only by a CLI flag and recorded in the run. Tool authority cannot be supplied by a profile switch.
Resuming that run requires repeating both flags on `stateframe resume`.

`--yolo` fills omitted shell settings with `--shell unrestricted --shell-sandbox off --shell-network full`, and explicit shell flags win. It allows arbitrary host shell commands that can modify files beyond the workspace and access the network; hooks, checks and MCP remain sandboxed.

## Sandbox and workspace effects

The host issues a separate capability for shell, jobs, Git, custom tools and probes. It contains the allowed read and write roots, network mode, complete child environment and wall, CPU, memory, file, descriptor, process and output limits. Ordinary shell commands can write the working copy, run environment and scratch home. Background jobs and Git see a read-only working copy. Read access also includes required system libraries and installed runtime roots. Executables discovered on the host PATH grant read authority for those executable files and their symlink and absolute shebang chains, not for their parent directories. macOS developer tool shims such as `make`, `git` and `cc` work within this boundary. A missing sandbox refuses execution; it never silently falls back to host mode.

On macOS, `sandbox-exec` enforces the declared filesystem and network profile. A supervisor tracks descendants by parent, process group and session and stops them before effects are reconciled. A process deliberately double-forked and orphaned between supervisor sweeps can outlive the run, while remaining in its sandbox profile. On both platforms, the execution session follows the engine lifetime, even when its launch wrapper exits or a forked helper retains the control socket. Aggregate resident memory is polled, so the memory limit can be exceeded between samples and is not a hard cap.

On Linux, bubblewrap supplies a persistent session with PID and network namespaces and a supervisor at PID 1. Per-command mounts enforce the declared roots. When the installed bubblewrap supports `--disable-userns` and `--assert-userns-disabled`, each command also blocks creation of further user namespaces. Older versions continue to run without that protection; use a newer bubblewrap where untrusted commands can create namespaces. Network `none` also blocks socket syscalls; loopback is private to the session. A full-network session cannot switch to shared loopback placement later in the same session; narrower per-command loopback uses a separate namespace and cannot reach services in the full-network namespace. The sandbox needs working unprivileged user namespaces. Linux command containment is exercised on x86_64 (Ubuntu 22.04) and was also exercised in an aarch64 container.

After an arbitrary command becomes quiescent, StateFrame scans and checks the working copy. A scan opens each regular file and checks its identity. After a sandboxed foreground shell command, a file is not read again for the capture or the final check when its metadata still matches the scan and it last changed more than 2 seconds before the scan began; see KNOWN_LIMITATIONS.md for writes this cannot see. With `STATEFRAME_SCAN_STAT_MEMO=on`, it can reuse a digest for a stable file when a read lease rules out writable mappings; the switch defaults to off. Workspace files are hashed, captured, and restored in 1 MiB chunks with before-and-after identity checks; there is no per-file size cutoff, entry-count limit, or aggregate-byte limit. An operating-system read or write error fails reconciliation, and an incomplete scan is never accepted. Large-file inspection and diff output is summarized with its size and SHA-256 instead of file contents; request and byte-returning content limits still apply. Allowed creations, edits and deletions produce effect receipts and invalidate stale reads and checks. Executable-bit changes, including creating an executable, are refused and restored because the sealed candidate does not carry that metadata. Shell removal of an executable is refused; use `file_delete` for an intentional removal. With `--protect-tests all`, pre-existing test files are locked; `task` locks tests judging this task; `off` (the default) permits test edits. With `task` or `all`, new files that can change pytest collection or startup, including collection hooks, test-package initializers, pytest configuration, and Python startup hooks, are refused. A protected test, its inode alias, a file outside `--edit` scope in a scoped repository, or a forbidden link or special file is restored to its pre-call state. Protected tests use the immutable run-start baseline. Changed test files are listed separately in the diff summary and result line. Possible weakening is named by file and test, with a heuristic label for non-Python languages. A failed restoration stops the run. New directories are allowed only as part of authorized product effects. This policy applies to shell and workspace-writing custom tools, not only native edit tools.

## File housekeeping

`file_delete(path)` removes one regular file, including an executable. `file_move(source, destination)` moves one non-executable regular file and creates missing destination directories. Both paths are repository-relative. Neither tool follows a symlink or permits edits to protected tests. The source must be editable; a destination must satisfy the new-file policy and must not already exist. A case-only rename is handled on case-insensitive filesystems. Deletions and moves enter the sealed candidate, so they can be checked and applied like writes.

On success the model sees `file_delete applied. <path>` or `file_move applied. <source>, <destination>` and an edit receipt. A refusal uses `REFUSED <CODE>: <reason>`, for example `REFUSED DESTINATION_EXISTS: ...`; an operating-system failure is reported as `file_move FAILED: <exception type>: ...`. Refusal codes are `PROTECTED_TEST`, `PATH_NOT_FOUND`, `OUTSIDE_WORKSPACE`, `DESTINATION_EXISTS`, `NOT_EDITABLE`, `NEW_FILE_FORBIDDEN`, `SYMLINK`, `IS_DIRECTORY` and `UNSUPPORTED_MODE`. A non-directory ancestor produces `PATH_NOT_FOUND`, a special source produces `NOT_EDITABLE`, an identical source and destination produce `DESTINATION_EXISTS`, and an executable move produces `UNSUPPORTED_MODE`.

## Git and web observations

The read-only `git` tool is offered for a Git source repository unless `--no-git-tool` is set. It accepts `action: status|diff|log|show|blame`; optional `against: baseline|HEAD` for status or diff, `path`, `rev`, `max_count` (1 through 50) and an inclusive `start_line`/`end_line` pair for blame. A status or diff is scoped to copied product paths. Files over 1 MiB are compared without loading them: an unchanged one is not mentioned, a changed one appears in status like any other file, and in a diff it gets one line with its name and size instead of its content. One request compares at most 256 MiB of large files whose size did not change; any beyond that are listed as not compared. Each kind of large-file line stops after 50 files and then gives a count. A working copy with more than 5,000 files, or more than 64 MiB in files of up to 1 MiB, is still refused. History uses a private sanitized Git view with pinned HEAD and no repository configuration, remote helper, external diff, pager or lazy fetch. `show` peels revisions to commits before reading their trees; raw blob and tree object IDs are refused. Excluded paths are refused or filtered. Internal repo-indexing Git queries also use an offline sanitized view, so remote-derived cache keys are unavailable. Git output gives no source-read credit. Refusals are `NOT_A_GIT_REPO`, `EXCLUDED_PATH`, `BAD_REVISION`, `MISSING_OBJECT` and `BAD_ARGUMENT`. The tool is absent when the source is not a Git repository.

`git_commit(message)` and `git_branch(name)` are offered only with `STATEFRAME_GIT_COMMIT=on`, whether or not the source is a Git repository. They record snapshots in the run folder and never change files; the run exports one patch series per branch to `<run-dir>/commits/` (see [Running](running.md)). Refusals are `BAD_ARGUMENT`, `NOTHING_TO_COMMIT`, `BRANCH_EXISTS` and `COMMIT_LIMIT`.

`web_fetch(url, max_chars?)` is off by default; enable it with `--web`. `max_chars` accepts 1 through 12,000 and defaults to 12,000. `--web-allow DOMAIN` is a repeatable optional host allow list. Each URL and redirect is checked; private, loopback, link-local, metadata and other non-public addresses are refused. Requests use a vetted IP without ambient proxies, with the original hostname for TLS verification. Only HTTP and HTTPS on ports 80 and 443 are allowed. There are at most five redirects, a 20-second total deadline, a 2 MiB transferred-body limit and an 8 MiB decoded limit. Readable text, HTML, JSON and XML are accepted. The model sees extracted text in an `UNTRUSTED EXTERNAL CONTENT` block, capped with byte counts. That label is a warning to the model, not a prompt-injection boundary. Refusals are `WEB_REFUSED_ADDRESS`, `WEB_REFUSED_SCHEME`, `WEB_REFUSED_PORT`, `WEB_DOMAIN_NOT_ALLOWED`, `WEB_TOO_LARGE`, `WEB_CONTENT_TYPE`, `WEB_TIMEOUT` and `WEB_HTTP_ERROR`.

## Custom command tools

`--tools FILE` explicitly trusts a JSON file and can be repeated. The file must use `stateframe-tools/1`. For example, this definition offers a bounded, read-only command that prints a selected label:

```json
{
  "schema": "stateframe-tools/1",
  "tools": [
    {
      "name": "show_label",
      "description": "Print a label for this run.",
      "parameters": {
        "type": "object",
        "properties": {
          "label": {"type": "string", "maxLength": 40, "pattern": "[A-Za-z0-9_]{1,40}"}
        },
        "required": ["label"]
      },
      "argv": ["/usr/bin/printf", "%s\\n", "{label}"],
      "network": "none",
      "writes": "none",
      "replay": "local",
      "timeout_seconds": 30
    }
  ]
}
```

Run with `stateframe run ... --tools path/to/tools.json`. Names must match `^[a-z][a-z0-9_]{1,40}$` and cannot collide with a built-in or another file. Each tool has at most eight typed properties (`string`, `integer`, `number`, `boolean`, with optional enum); strings need `maxLength` at most 1,000. The description is at most 300 characters. An `argv` placeholder occupies a whole item and refers to a required property; values are passed as separate arguments, without shell interpolation. An executable such as `sh -c` can interpret those arguments itself, so the definition's author owns that risk. The executable and definition are hashed for the run. The combined custom schemas must fit 1,500 measured tokens, or load fails with a named error.

`network` defaults to `none` and cannot exceed `--shell-network`. `writes` defaults to `none`, which mounts the working copy read-only; `workspace` allows reconciled effects. `replay` defaults to `external`; use `local` only for a reproducible command. A full-network tool must use external replay. `timeout_seconds` is required and must be finite, greater than zero and at most 600; invalid values fail at load before execution. Custom replies have bounded shell-style output and shrink further when the whole request approaches its budget. Invalid arguments use `BAD_ARGUMENTS`; a changed executable uses `TOOL_CHANGED`. Invalid definitions fail at load before a model request. With no tokenizer, schema admission uses a recorded byte estimate rather than a measured token count.

## Lifecycle hooks

Hooks run configured commands at six run boundaries. They have a separate minimal execution capability, a bounded JSON input contract and their own durable replay tape. Hooks do not appear in the model's tool menu. A hook may deny an admitted action, add labeled context, add a note after a tool result, veto a submission, or report a final run outcome. The formatter option can modify only the existing regular files changed by its triggering action and selected by its path filters; all other effects are restored or stop the run if restoration fails.

Use `--hooks FILE` for an explicitly named definition file or `stateframe hooks trust --repo R` for a repository's `.stateframe/hooks.json`. Trust is tied to the file and pinned inputs. Hooks never fall back to host execution, and their network permission cannot exceed `--shell-network`. See [Lifecycle hooks](hooks.md) for the event table, JSON contract, formatter limits, trust flow and replay rules.

## MCP servers

`--mcp FILE` is a repeatable opt-in for trusted local MCP stdio servers. The file is strict JSON. For example:

```json
{
  "schema": "stateframe-mcp/1",
  "servers": [{
    "name": "local_docs",
    "trust": "I reviewed this local server and its executable.",
    "argv": ["/absolute/path/to/server", "--fixed-option"],
    "network": "none",
    "writes": "none",
    "replay": "external",
    "processes": "single",
    "timeout_seconds": 30,
    "tools": ["search"]
  }]
}
```

Each server needs a unique name, a nonempty trust statement, fixed argv and a finite timeout of at most 600 seconds. The optional `tools` list limits discovery; without it, all listed tools are considered. The executable and definition are hashed before the run and checked again on resume. StateFrame initializes the server and lists its tools inside an execution sandbox before offering any to the model. Invalid tool names, collisions, unsupported schemas and tools beyond the shared 1,500-token custom plus MCP schema allowance are omitted. The run records engine-owned omission codes and safe names. The model sees at most 16 entries in a 1,000-byte note; remaining entries are counted. Function descriptions are written by the engine and label server descriptions as quoted, bounded, untrusted metadata. Property descriptions receive the same label; neither can authorize actions. Server results are also untrusted content. Put the interpreter in argv explicitly (for example `["/usr/bin/python3", "/path/server.py"]`): a `#!/usr/bin/env` script looks up its interpreter through PATH inside the sandbox and may not find it.

Each discovery and tool call starts a fresh server inside the capability sandbox; the protocol client stays in the engine process. This boundary remains in force even when shell host execution is explicitly authorized. The call is supervised throughout protocol reads and writes. Aggregate resident memory, process count and wall time are checked for the server's containment unit; a limit breach ends the call with a refusal. These limits are polled, so a brief excess between samples remains possible. `processes` defaults to `single`. On macOS, the server sandbox denies process creation. Set `processes` to `spawn` for wrappers that need children on Linux; its private PID namespace is torn down after the call. macOS refuses `spawn`, so point argv at the final program, for example `node /path/dist/index.js` instead of `npx`. `network` defaults to `none` and cannot exceed `--shell-network`; `writes` defaults to `none`, making the working copy read-only. Workspace writes use the same effect reconciliation as custom commands. `replay` defaults to `external`. Resume refuses to initialize or list any external-class server until `--replay-external` is given, even if no tool call was taped. `local` re-executes and compares workspace state; `observation` serves the tape and is allowed only with no network and no workspace writes. A full-network server must use external replay. MCP arguments, including a declared `why` field, are sent as advertised; the engine does not add its own `why` field to MCP schemas. Stateful servers that need a persistent session are unsupported. Only stdio tools/list and tools/call are supported; server requests cannot direct the client to execute other work.

## Run environment, resume and prompt budget

`--run-env` is on by default when shell is enabled; `--no-run-env` disables it. StateFrame clones a selected project virtual environment or creates a run-local system-site environment from the selected base interpreter. Python and package caches for this run live under the run directory. Editable installs pointing into the source repository are remapped to the working copy. If safe remapping or cloning fails, StateFrame reports the problem and continues with run environment off. Installs affect this run only: add dependencies to the project declaration to keep them. Engine and final host checks use the run environment when it is available. A changed environment identity makes earlier check evidence stale. Network installs need `--shell-network full`.

Shell, job, Git, web and custom calls have durable intent and completion records in `tool-tape.jsonl`, bound to arguments, capability, definition, environment and workspace state. Native file operations follow the existing edit replay path. Resume treats taped calls by replay class:

| Class | Calls | Resume |
|---|---|---|
| Observation | Git, web, read-only shell, job starts and controls, job frame snapshots | Serve the recorded observation without re-execution. Jobs are never relaunched; a running job becomes `lost on restart` when live work resumes. |
| Local | Sandboxed shell with none or loopback network, custom tools marked `local` | Re-execute on the fresh working copy. Exit code, resulting workspace manifest and environment identity must match before recorded output is served. |
| External | Full-network shell, host-mode shell, custom tools marked `external` | Refuse automatic replay. `stateframe resume <run-dir> --replay-external` explicitly repeats them, then applies the local comparison. Repetition can repeat an outside effect. |

An intent without completion means the operation may have happened; resume refuses and asks for reconciliation and a new run. The intent is written to disk before the operation starts. If a run stopped between the calls of its last reply, a call without an intent never started, so resume runs it. Tool divergence refuses resume, including checkpoint fallback. A shell-enabled resume restores the run environment from a checkpoint when one qualifies and otherwise replays from the start. Live jobs make checkpoints ineligible. The menu, tool schemas, job section, effects and newest exchange all count against the same request budget. Execution reply delivery shrinks against the measured whole request, while the original taped observation remains on disk. If the required minimum will not fit, StateFrame refuses the request rather than silently dropping authoritative state.

## Mutation units

`mutate` runs bounded helper units through a dedicated single-process sandbox. Payloads have no network or writable filesystem. Public web fetches and repository writes are separate host grants; a unit can request a fetch or propose an edit, but the host validates and applies authorized effects. Mutation output is an untrusted observation and never counts as source-read or check evidence. See [Mutation units](mutations.md) for the catalog, grants, budgets and replay behavior.
