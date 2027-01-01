# Changelog

## 0.12.68 (2027-01-01)

- **Runs use far less disk while they work.** A run's history files, which `du` cannot see because they are already deleted while the run uses them, no longer keep an old copy of their index for every record, and large evidence records are compressed. Checkpoints store journal records in compressed groups instead of one private file each, and on Linux they link unchanged environment files to the shared environment seed instead of storing the virtualenv a second time. How much this saves depends on the project: in a test with 8.5 MB of source files, the run folder at the fifth model call was only about 5% smaller than with 0.12.67 (417 MB instead of 438 MB), and the same size once the run had finished. Requests to the model do not change.
- **Stopped runs are compacted too.** A run that stops but can still resume now seals its measurement journal and preflight requests, as finished runs already did. It keeps its checkpoints, environment and working files. This work stops before a `--timeout` limit and on Ctrl-C, so it never replaces the run's result. For a stopped run with 133 model calls, whose records were written by an earlier release, it took about 6 seconds on a quiet machine and about twice as long on a busy one; before, such a run ended without this work. StateFrame prints a line when it starts. Packing the same records at the end of a finished run took about 6 seconds instead of about 20, and the preflight requests alone about 45% less CPU time. Scripts that read `events.jsonl` or `requests/NNNN.json` in a stopped run directly should use `stateframe inspect`, or read `events.jsonl.xz` and `requests.pack.xz`.
- **A time limit no longer turns a finished run into an error.** If the limit arrived while a finished run was still packing its records, the run ended with `run deadline exhausted` and exit status 2. It now reports its result.
- **Fixed: Ctrl-C while a resume gives up on its checkpoint now stops the run.** If a resume could not use its checkpoint and you pressed Ctrl-C or used `kill` at that moment, StateFrame could ignore it, replay the run and go on with model calls. Now it stops with exit status 130, and you can resume the run later.
- **Fixed: a resume never goes on from a checkpoint that was refused.** If a resume was stopped or killed right after it had refused its checkpoint, the next one could take that checkpoint again and continue from it, without the edits made after it and without a warning. Now it replays the recorded run instead.
- **Not yet tested on macOS.** The disk changes in this release were tested on Linux only. Links to the shared environment seed are not used on macOS.

## 0.12.67 (2027-01-01)

- **Every command in a reply gets an answer.** When the model sent several calls in one reply, the next request carried the tool result of only one of them, usually the last. File reads and the newest failed check were still shown elsewhere, but the output of an earlier command, search, folder listing or failed check could be missing. The next request now lists each of those results once, unless it already shows them. Long output keeps its start and end and says how many characters are missing. Output from before a later call of the same reply changed files is marked, because the source beside it is newer. The lines use only free room in the evidence block, and results that do not fit are counted. With the hosted profile, the list of earlier command results leaves out what these lines already show. When a request is too large, these results now stay in, even if that makes it slightly larger than the usual limit. Before, whole source files could take all the room, and a failed check disappeared without a word. If the model has no more room, a whole file is left out and listed first, then the list of earlier commands. Results that still do not fit are replaced by a line that says how many are missing and how many of them are failed checks. Since 0.12.63 more of these results were missing, because a successful command no longer appears in the refusal summary.
- **A search names folders inside the project.** A search without hits, or in a folder that does not exist, showed the model the full folder path of the run. It now shows the path inside the project.
- **A resumed run keeps the settings it started with.** After an upgrade or with a larger step limit, `stateframe resume` could go on with other settings when no settings file was used: a context size, a switch or a reasoning budget from the first shell was lost, and one set in the current shell was used instead. Per-step models set in the current shell or in `~/.stateframe/routes.toml` could join as well and receive requests with your code. All of this is fixed. `--target`, `--slot`, `--log-level`, `--allow-source-tree` and the reasoning budget flags are now kept too. Resume names the settings in your shell that it does not use, and those of the stopped run that this release no longer accepts. If the server is another one or has smaller context slots now, the context size in your shell counts. Settings about this machine, such as `STATEFRAME_KEEP_RUN_ENV` and `STATEFRAME_CHECKPOINT`, always come from your shell. If the shell was on, the model is told that packages, variables and background jobs of the stopped run are gone.
- **Resume after a kill in the middle of a command.** After an upgrade, `stateframe resume` refused a run that was killed while a tool call was still running, such as a long test command. It now continues from the last saved step; files that the cut-off command had written are left out. If the call could act outside the run, as with a full-network or host shell, resume names it and needs `--replay-external`. The call is not repeated, and the model is told that it may have happened.

## 0.12.66 (2026-12-31)

- **Runs can finish when a generated check is wrong.** With the hosted profile, a failing check that StateFrame wrote itself refused `done` for as long as it failed. If the check contradicted the task, the run kept going until its step limit or its no-progress stop. Now each request shows every failing generated check with its code and result until the run ends. Once the model has received it, `done` submits the code and the summary lists the check as failing. A check that StateFrame's reviewer withdrew is not in that list. The run journal names it. A generated check that passed earlier in the run comes first in that list and says so. A `done` while your project's checks fail is refused at first. If the model repeats it, the run can end, and it is reported as failed.
- **Fewer repeated reads after an edit.** Each request now shows the model a diff of its own changes and says that the source beside it already contains them.
- **Earlier command results stay in view.** A request held only the newest shell result, so the model ran the same probes again. It now also carries the results of commands already run on the current code and tests, in up to 5,000 bytes. This starts once one of your project's tests has passed or StateFrame has begun its own checks for the task; earlier commands are not kept. The action history repeated every past command and edit in full, which pushed long runs into a reduced request without the change summary. It now shortens older ones, along with the planning notes of a reply that was cut off. When a request is still too large, the earlier command results go first and the change summary is shortened instead of dropped.
- **Finish a task whose starting code cannot be imported when the test command names no target.** With a command such as `python -m pytest -q`, `done` could be refused every time with `file or directory not found: declared pytest selection`, even when all tests passed. StateFrame now collects the tests your pytest configuration selects again once the code imports, also through a wrapper such as `uv run`. Tests that were deleted or renamed in the meantime still count, including files that match a custom `python_files` pattern.
- **Fewer model calls for generated checks.** With the hosted profile, StateFrame compared every check it wrote with the task documents before saving it. Most of those checks never fail. It now makes that comparison only when a check first fails, and the reviewer also gets the failure and the source from before the task. Set `check_validator_timing = "authoring"` under `[checks]` for the earlier behavior.
- **A neutral name for the run's work folder in more places.** Requests already replaced the random id in the path of the run's own folder. A path that ended at the project folder itself, such as the output of `pwd`, kept it. It is now replaced there too, so equal steps give equal requests.

## 0.12.65 (2026-12-30)

- **Resume a run after an upgrade.** `stateframe resume` now continues a run that another StateFrame release started, including releases before this one. It restores the files from the last saved step into a new run beside the old one and goes on from there. Nothing is replayed and the stopped run is not changed. Resuming the original directory again follows its newest continuation. Runs with hooks, mutations, subframes, per-step models, custom tools, MCP servers, skills, powerups, a container boundary, host authorization or a widened edit scope still need the release that started them; the message names the reason.
- **Changed: a larger step limit now continues the run.** When a run stopped at its step limit after changing files, `stateframe resume` with a larger `--max-turns` continues from those files in a new run at `<run-dir>-continued`, also on the same release. The stopped run is not changed, and the turns it already used count toward the new limit. Before, resume refused and asked you to copy the files yourself.
- **Failing generated checks stay visible after a resume.** When a run is continued in a new run and a check that StateFrame wrote itself was failing, the model is told what failed, and the new summary lists the check until there is a newer result. This also holds over several continuations.
- Fixed: a request with applied edits and a failing check, but no model turn yet, stopped with `SOURCE_SNAPSHOT_UNSTABLE`.

## 0.12.64 (2026-12-30)

- **Paths in command output work in the next command.** Shell output showed the project folder as `<run>/worker/...`, a path that does not exist inside the sandbox. Models copied it into `cd` and the command failed. The project folder is now shown as `.`, in foreground commands and background jobs. Paths stay as they are when `STATEFRAME_SHELL_STATE` is on, because a command can then start in another folder.
- **`pytest -q tests` checks the `tests` directory.** StateFrame read `tests` as the value of `-q`. If the starting code also failed to import, `done` could be refused every time with `file or directory not found: declared pytest selection`, even when all tests passed. The directory is now read as the target, also after joined short options such as `-qrA` and options that carry their value such as `-n4`. One case is stricter. If the starting code cannot be imported and the task names only an API, a failing test elsewhere in `tests` now refuses `done`, because your command includes it.

## 0.12.63 (2026-12-30)

- **Keep the actual refusal after shell inspection.** A successful command that leaves the workspace and the run's Python environment unchanged stays in the tool's reply and is omitted from the refusal summary when StateFrame can verify its full recorded observation. Earlier refusals stay visible.

## 0.12.62 (2026-12-28)

- **Keep interrupted checks open.** If one selected test passes and another stops, the earlier pass no longer makes the whole group look successful. StateFrame can continue once it verifies that every check finished or stopped cleanly. The interrupted check still needs a result.

## 0.12.61 (2026-12-28)

- **Keep the source path when extraction splits a document.** Each fragment carries the original file path and its own UTF-8 byte count. The extraction request treats each fragment as project data.
- **Show Markdown context for verified requirement quotes.** Before the first edit, a uniquely placed quote from one supported section can show its enclosing headings when the full chain fits. Fenced text, ambiguous matches and clipped excerpts keep the ordinary quote display when shown.
- **Keep a run going when a shortened note reads like a completion claim.** StateFrame skips that note before saving it. The same validation still applies when loading a checkpoint.

## 0.12.60 (2026-12-28)

- **Verify the same pytest cases on the parent revision.** When StateFrame uses a test it added as evidence, it replays the same selected file, class, test or parameter case from that file. Large supported selections use temporary storage for their argument list.
- **Keep check starts available when saved source is unavailable.** For an ordinary witness check, StateFrame records a setup error when its saved source cannot be loaded at preflight and leaves the start available for another eligible check.
- **Keep the deciding assertion visible when grouped check output is clipped.** If the public receipt includes the assertion, StateFrame can show an excerpt within the existing display budget while keeping the other files' visible result summaries.

## 0.12.59 (2026-12-28)

- **Keep the original example in view.** When the agent changes a new pytest check after it fails, StateFrame can show the earlier assertion and identify which product revision it tested. A pass under the same name can cover a different case.
- **Finish a paired code and test edit.** A native proposal can apply a product change followed by an exact replacement in a test the worker created. Original test protections still apply.
- **Failing witness receipts follow the answering request.** StateFrame records delivery only after recording a response to the attempt that carried the complete failure in a user message. The check must still match the current workspace. A failed send, a shortened failure or an unverifiable workspace leaves the check pending.
- **Discarded replies no longer count as witness delivery.** A repetitive reply discarded during output-limit recovery or a reply without a chat message object leaves delivery pending. An ordinary reply at the output limit can still qualify.

## 0.12.58 (2026-12-27)

- **Keep explicit file edits visible at submission.** When a single sentence names an existing file and asks for a separate Python behavior change, StateFrame can still flag the file as unchanged. The check requires a unique editable definition in a different file and leaves ambiguous joined requests unbound.

## 0.12.57 (2026-12-27)

- **Behavior witness refusals report the decision.** A refused probe reply gives the reason and unrun status. If including the submitted clause ID would make the reply too long, its field is empty. The run journal keeps the submitted ID and records settlement when enabled.

## 0.12.56 (2026-12-26)

- **Repeated requirements keep their separate sources.** When two parts of a specification used the same sentence, StateFrame could merge the requirements and treat one result as satisfying both. The hosted profile now keeps separately located copies distinct. If a quote could come from several places, it leaves the match open.

## 0.12.55 (2026-12-26)

- **Partial results respect pinned check inputs.** A run could refuse a submission because it changed a file used by a visible pytest check, then apply the same change when the run hit its limit. StateFrame now keeps that change for review and explains why in `summary.json`. A mutation write grant alone does not make a pinned input editable.
- **Parallel checks keep their results under a restrictive file mask.** When the worker wrote its private copies with different read permissions, the parent could discard a passing check receipt. The worker now uses the starting file permissions when preparing the check.

## 0.12.54 (2026-12-24)

- **Blocked runs keep your finished work.** A run that ends `CONTINUATION_BLOCKED` now applies checked work under the same conditions as other early stops. Before, finished and checked changes stayed in the run directory, for example after a test process was stopped at its memory limit.
- When a run that may write does not succeed and applies nothing, the summary now says why.
- **Tests that write to project files no longer cost you the result.** When the project's tests changed an existing file outside the edit scope, such as a SQLite database, a snapshot or a lock file, the finished work was refused with `CANDIDATE_OUT_OF_SCOPE` and never checked. Such a file is now left out of the result, and your own version stays as it is. The terminal names it once, and `summary.json` lists it as `check_written_files`. The final check runs on your files plus the delivered changes. If it fails, the message names the left-out files as a possible reason. A new file that only the tests wrote is left out when git ignores it. A change outside the scope that did not come from a test run is still refused.
- That refusal now says which file changed, that your own files are as they were, where the edit is kept and which command applies it. The outcome is `delivery_refused` instead of `engine_error`. The exit status stays 2.
- When the agent starts the tests in the shell and the tests write to a file that cannot be delivered, the reply now starts with the test result. One line says that the file was changed by the command and put back. Before, the reply started with `REFUSED OUTSIDE_EDIT_SCOPE`, although the tests had run.
- A file in the edit scope that only the tests changed is still delivered, and the run now says so.
- When a check fails because the test run itself rewrote a protected test file, such as a snapshot under `tests/`, the run now names the file and that reason. The check still counts as failed.
- The start of a run now says why files such as `.env` are missing from the working copy: they can hold secrets. It lists names only. A test that needs such a file does not find it.
- **Checks that write build output:** a project whose test command creates `build`, `dist`, `node_modules`, `*.egg-info` or `.eggs` in the run no longer gets stuck. Before, a run with a plain check command stopped before its first request, and one with pytest repeated its last step until the request limit. These folders are still not delivered. If your tests need a file that the run put into `build` or `dist`, the model is told once, and the result names the file and lists it as `undelivered_test_inputs` in `summary.json`. The final check runs without that file.
- **A generated check that expects an error now counts.** When such a check expects your code to raise an exception and nothing is raised, StateFrame used to treat it as a check that could not be run. It is now shown to the model as a failing check, with the expected exception and the line, and listed under `generated_checks` in `summary.json`. It does not hold up the end of the run, because such a check can be wrong itself.
- **Resume after a file changed.** A run that stopped because something else changed a file while a request was prepared can now be resumed. Its checkpoints are kept, and the message names the file and the `stateframe resume` command. The resumed run repeats its own steps only: it says which outside changes it does not contain and where the copy from the stop is kept. Before, resume refused with "would stop at the same point", and the checkpoints were deleted. A file you changed in your own project in the meantime is not overwritten: `--in-place` then applies nothing and names the file, as before. Stops that would repeat are still refused.
- **Finished checks on a busy machine:** when the processes of a check that had already ended took more than two seconds to go away, the run stopped with exit 2 and `helper did not acknowledge cleanup`, and the result was lost. StateFrame now waits up to 60 seconds and goes on as soon as they are gone. If a process still runs after that, the run is refused as before, but the message now names the process, how the check ended, where the change is saved, the command to apply it, and any file your tests read that is not part of the change.
- **Subtasks:** `parallel` no longer ends the run when a file or folder name continues the name of a folder beside it, such as `app.py` or `app-tests/` beside `app/`. Before, the run stopped with "subframe start snapshot file inventory differs" and no subtask started. This was so since 0.7.0.
- **Several calls in one reply:** a shell command now runs when it follows another call in the same reply, and so does an edit after a shell command. Before, StateFrame refused both, with an error about a missing path. The command sees the edits made before it. If an earlier command failed and left changed files, or hit its time limit, was killed or was refused, later commands and edits in that reply wait, and the agent is told which call failed and why. [Details](docs/guide/tools.md#several-calls-in-one-reply).
- **Resume:** a run that stops between the calls of one reply can be resumed while a shell command is still waiting. The waiting calls run once. A command that had started but not finished still stops the resume, because it may have taken effect.
- A formatter hook (`"writes": "changed"`) that has nothing to change no longer ends the run after a successful edit. Before, the run stopped with `CONTINUATION_BLOCKED`, for example when the edited file was already formatted. The same happened when every change of the hook was taken back. This has been so at least since 0.12.51.
- **Edits of a file that changed during the run.** When a shell command, a formatter hook or you changed a file after the model read it, an exact text edit of that file was refused until the model read it again. It is now applied when its old text occurs exactly once in the file as it is now. The reply says that the file had changed and shows the edited lines with a few lines around them. When the old text is missing or occurs several times, the edit is still refused, and the refusal shows the current text at the most likely place. Replacing a whole file or definition that changed is still refused, so a change that the model has not seen is not deleted. Protected files, edit scope and permissions are unchanged.
- **Installs in the shell:** when StateFrame removes a folder that a shell command created, such as `node_modules` or `build`, the reply now starts with `NOT KEPT:` and says that the install or build did not take effect. Before, the agent saw exit 0 and only a note at the end.
- When the model has finished but its result cannot be stored, for example because the disk is full, the run now reports that reason and offers resume. Before, it ended as `missing_result` without a reason.
- **Error messages show their advice again.** The filter that hides secrets in error output also hid parts of our own text. These messages are complete now:
  - When processes of an earlier subframe run are still there, the message shows the `kill` command with their process ids.
  - When the server's context slot is too small, the message shows the size to use for llama.cpp's `--ctx-size`.
  - `skill install` for a skill that is already installed says that `--force` replaces it, and `gc` says which values `--older-than` and `--keep-last` accept.
- The run summary says when a generated check failed on an earlier version of the code and has no result on the delivered files, for example because it reached its time limit. Before, it showed only `could not run` or `not run`. In `summary.json` the check's entry has `failed_earlier: true`.
- A parallel subframe is no longer told that `subframe_blocked` is unavailable. The engine always accepted the call, so a subframe that could not meet its contract may have kept working until its budget ended instead of reporting why.
- **Generated checks on async projects now run.** For async code the model writes checks as `async def test_...`. Without a pytest plugin such as pytest-asyncio, pytest refuses those, so the checks never gave a result. StateFrame now runs them itself. A failure is shown to the model and listed under `generated_checks` in `summary.json`. It does not hold up the end of the run, because such a check can be wrong itself. Your own tests run exactly as before. [The guide](docs/guide/tools.md#generated-checks-that-are-async) has the details.
- A generated `async def` test method in a plain `unittest.TestCase` counted as passed without running. It now runs.
- **Tests that rewrite build output or reports:** a run no longer gets stuck when your tests rewrite files in `.eggs/` or `*.egg-info/`, or a coverage report such as `.coverage` or `htmlcov/`, and the agent edits again after they were green. Before, the engine repeated the tests with the project read-only, took the refused write for a failure of your code, and accepted no finish. This was so at least since 0.12.52.

## 0.12.53 (2026-12-23)

- **Large projects start, and the model sees your whole task.** With projects from about 50 KB of source, a run could be refused before its first request, or the model saw only the beginning of a longer task. Now the complete task comes first, then the most relevant source files. Files that do not fit are listed by name and size, so the model can read them. This can take more CPU time before each request: up to 2.3 seconds more in one measurement with projects of 90 to 300 KB, and 12 to 31 seconds in total with 500 KB. A prompt budget set far below the model's context can slow small projects down as well: about 30 seconds more per request in one measurement. [Known limitations](KNOWN_LIMITATIONS.md) has the figures. Name the files that matter with `--target` and `--edit`.
- **Stop hook behavior changed.** When a check covers several test files, one failing file now makes `data.checks` report `FAIL`, and a new `files` list gives each file's result. Before, the hook received the last file only, so it could be told `PASS` while another file failed.
- When a check covered several test files and the last one passed, the model was told `check_status=PASS` even if an earlier file had failed. It is now told `FAIL`, with the failing file named. The verification certificate and the last-check line follow the same rule.
- The completion notice no longer calls a test result stale when that result is for the current code.
- **Request size messages:** a refusal for a request that is too large is much rarer now, and when it happens it names the limit that is really exceeded. Before, the message could report bytes against a 16 MB limit while the prompt token limit was the one exceeded. The message and the `request fit` line of the summary give the size, the limit and what to change. When a task is too long for one request, the terminal and `problems` in `summary.json` now say so once per run, with how much of the task each request holds.
- Tools you select for a run now work when the project's tests already pass. With a task requirement still open, earlier versions listed `skill_load`, `web_fetch` and custom or MCP commands that write files, but refused every call to them, so a skill chosen with `--skill` never reached the model. Permission checks on these tools are unchanged.
- A loaded skill that does not fit in a request is now always named in that request, with how to get it back. Before, its text could disappear without a word, and loading it again answered `already loaded`. When only one of two skills fits, the request says so and loading the other swaps them.
- The run summary says when a selected skill was never loaded, in one terminal line and as `skills` in `summary.json`. It does not change the result or the exit status.
- **Large files in `git`:** one file over 1 MiB no longer makes the agent's `git` status and diff refuse. Unchanged large files are left out. A changed one appears in status like any other file and in a diff as one line with its name and size. [The agent tools guide](docs/guide/tools.md#git-and-web-observations) lists the limits.
- **Stopping a run:** Ctrl-C or `kill` while the model is answering no longer marks that request as failed. `stateframe resume` now starts from the newest checkpoint and checks the rebuilt request against the one that was waiting, as the guide describes. Before, such a stop made the resume fall back to an older checkpoint or repeat the whole run, and skipped that check. No finished work was lost either way.

## 0.12.52 (2026-12-23)

- **Secret files:** `.envrc`, `.pgpass`, `.htpasswd`, key stores such as `*.jks` and `*.keystore`, Terraform state and variables, and similar files are no longer copied into runs. Earlier versions could send them to your provider. If such a file is missing from `start_files_skipped` in an old run's `summary.json`, it was copied: replace its credentials and delete old run folders. [The full list](docs/guide/running.md#private-files) also names similar files that are still copied.
- Tests that need such a file as a fixture, for example a `.jks` under `src/test/resources`, no longer find it in the run. Create a harmless one in the test setup, or commit a template and copy it.
- **Check scripts:** `--protect-tests all` and `task` now lock the script that your `--test-cmd` runs, for example `scripts/verify.py` in `python scripts/verify.py`. Before, a run could edit the script that judged it. If StateFrame cannot tell which file decides the result, the start output and the result say that it is not locked.

## 0.12.51 (2026-12-23)

- **Resume behavior changed.** A run that stopped at its step limit after changing files no longer restarts from the original files when you resume it with a larger `--max-turns`. That restart dropped the saved work. Resume now refuses, moves nothing, and lists the files to copy into your repository before you start a new run.
- The run summary lists generated checks that still fail or were not run on the delivered files, both in the terminal and as `generated_checks` in `summary.json`. The list does not change the result or the exit status.
- Replacing a nested class or method keeps the text inside its string literals, moves docstrings with the code, and uses the newline style of the file.
- A test result from before an edit is no longer shown as current. Work split into parallel parts no longer makes one extra model call for each part.
- An unreadable file that your tests leave in their temp folder (`.test-tmp`) no longer ends a run with an engine error. An unreadable file elsewhere in the project still ends the run, and the error names its path.

## 0.12.50 (2026-12-22)

- **Write behavior changed.** A run that reaches its no-progress window can now apply a change that passed the final check. This needs write permission (`--in-place` or its equivalents) and pytest. Every original test must pass unchanged. It covers both `--on-incomplete apply-checked` and the default `auto`. Before, the change was only saved for review. The run still reports `STALLED` and exits with status 1. Use `--on-incomplete review` to keep the earlier behavior. For this stop, a `session_end` hook now receives `PLATEAU_STOP` as its stop reason.
- Replacing a complete top-level function or class now keeps whitespace-only lines and Unicode separators inside string literals.

## 0.12.49 (2026-12-22)

- When StateFrame chooses Python compilation as the build check, the final check now includes new and renamed Python source files. Previously an invalid new module could go unchecked because the command listed only files from the start of the run.
- StateFrame can keep a generated async check when a function parameter, docstring or comment after code contains text such as `encoding="utf-8"`. It still skips files with an encoding declaration or byte order mark on this path.

## 0.12.48 (2026-12-22)

- StateFrame can keep a generated Python check when a test runs an async helper with `asyncio.run` and the helper compares a public function's result with a literal. Previously, StateFrame could miss the assertion and drop the check before review.
- The reviewer must confirm that the check agrees with the task. StateFrame reserves review capacity for the remaining checks and their possible repairs. The original check still has to run to establish a result.

## 0.12.47 (2026-12-21)

- Repository search now shows how many files it skipped because they contain a NUL byte or invalid UTF-8. The count also appears on pages with matches.
- When two identical searches skip files and find no matches, the repeated search notice explains that those files may still contain matches. Search permissions and retry limits stay the same.

## 0.12.46 (2026-12-21)

- Literal edits now count overlapping matches. When the text could refer to more than one position, StateFrame asks for a more specific passage before replacing it.
- After a long foreground shell command, StateFrame can keep the complete file change summary in the next request when it fits alongside the output already shown. It checks the command and exit status against the saved record first.

## 0.12.45 (2026-12-21)

- A Python definition hint after a search miss now follows edits to the file. A successful search skips the extra definition lookup.
- Saved Git patches preserve carriage returns and Unicode line separators inside lines, including a final carriage return without a line feed.
- When the automatic acceptance checklist reaches 64 items and omits a required check, the run reports incomplete verification. A failed check still reports failure.
- `stateframe inspect` shows the recorded check outcome, including incomplete and unverified runs. It reports unknown when a saved decision cannot be established.
- Waiting for job output handles UTF-8 characters split at a buffer boundary without reporting an incomplete character as newly available text.

## 0.12.44 (2026-12-21)

- Fixed incorrect binary reports for UTF-16 and UTF-32 text with a byte order mark in `file_facts`. TOML previews now include native dates and times, even in nested values.
- Fixed search line numbers and snapshot line comparisons for files that use carriage returns alone. Snapshot hashes still reflect the original bytes read.

## 0.12.43 (2026-12-21)

- A test written during a run can now confirm new behavior again after a later edit or a failed check. StateFrame requires a fresh passing result on the current code and a matching failure on the starting code. Changing the test command or its permitted environment triggers a new comparison.

## 0.12.42 (2026-12-20)

- Fixed a run stopping before its next model request after opening a mutation authoring episode. The `mutate` tool stays available to submit or leave the episode when the current run permissions and checks allow it.

## 0.12.41 (2026-12-20)

- Repeated checkpoints can skip a temporary copy when the engine verifies that the checkpoint pool already holds the file. Changed files still go through the usual capture checks.

## 0.12.40 (2026-12-19)

- A check that keeps using CPU without finishing, for example one caught in an endless loop in the code under test, is now stopped. The limit comes from the same check's earlier runs in this run (20 times the CPU of its busiest process, at least 60 seconds) or is 300 CPU seconds on a check's first run, and the model is told that the check did not complete, so the run continues instead of going silent. `STATEFRAME_PUBLIC_CHECK_CPU_SECONDS=0`, the default, no longer means unbounded; a positive value still sets a fixed limit per process.
- Runs with a time limit now end with a delivered result when the engine stalls near the end. Every provider request gets a start and an end record (`send-starts.jsonl`), and an engine that has shown no work for 10 minutes at its own wall is stopped there, so its last checked revision is delivered and applied as it would be at the deadline. A run that is still working, or is waiting on a side request, still ends at the run deadline.
- With the hosted profile, before its first edit the model now sees the task sentences that requirement extraction selected and is asked to account for each one in its plan. The list leaves the requests once an edit is applied. When a turn is cut by the output limit without a tool call, the next request keeps the start of that turn's reasoning and its reply text. This is the one new switch in this release: the hosted profile sets `STATEFRAME_REQUIREMENT_ACCOUNTING` to `on`, while the engine default, the local `r2hc3` profile and a custom profile that omits it keep it off, and with it off requests and checkpoints are as in 0.12.39.

## 0.12.39 (2026-12-18)

- Runs start about 2 seconds sooner when StateFrame was installed without compiled Python files, which is what uv does by default. Before the engine starts, StateFrame writes the missing compiled files for its own package once, if you own the package directory, bytecode writing is on and at least two CPUs are available. In a review measurement the first model request of a later launch went out at 8.46 s instead of 10.56 s. If the install belongs to another user or is not writable, the run prints a one-line notice with the command to compile it yourself.
- The engine uses less CPU and memory on long runs. Hot bookkeeping paths copy records with a faster exact copy that produces the same result as before, and the delivery summary at the end of a run no longer holds the whole resolved journal in memory. In a 100-turn scripted review run, engine CPU time was about 6.5% lower on average on a loaded host and peak memory fell from about 2575 MB to about 1925 MB. Model requests and results are unchanged.

## 0.12.38 (2026-12-18)

- Shell calls on large workspaces take less engine time. A call reads each workspace file once per pass instead of up to four times, and skips the final re-read of a file whose metadata is unchanged and that last changed more than 2 seconds earlier. In a review measurement with 20,000 files, a shell call that changed nothing took 0.90 s instead of 1.52 s.
- The first run with a large test environment starts sooner. The environment seed is synced to disk from a small pool of threads instead of one file at a time, and goes back to one at a time when threads or file descriptors run short. With a 7,490-file test environment, building and cloning the seed took 2.1 s instead of 6.8 s, and the first model request went out at 12.0 s instead of 18.6 s.
- Request building, checkpoints, tool admission and post-edit analysis repeat less work within a turn. Request bytes, journals, checkpoints and switches are unchanged. In a 40-turn scripted comparison every request body matched 0.12.36 byte for byte.

## 0.12.37 (2026-12-17)

- **Write behavior changed.** On new runs, `--apply-changes`, `--in-place`, saved `apply_changes = true` and SDK `in_place=True` now include a retained result at an eligible early stop. StateFrame rechecks the exact files and verifies the original tree before writing. The run remains incomplete and exits with status 1. Use `--on-incomplete review` or `on_incomplete = "review"` for the previous behavior. Runs without write permission remain review-only. Resume keeps the original permission.

## 0.12.36 (2026-12-17)

- If a batch edit fails, independent edits to other files and read-only lookups can still run. Calls that depend on the failed edit stay on hold.
- Held calls keep their original positions and reasons in the journal. Ambiguous paths and unknown edit outcomes keep later edits on hold.
- Each held call gets a receipt identifying the action, target and failed prerequisite. Both shipped profiles enable `STATEFRAME_BATCH_INDEPENDENT_EDITS`. Set it to `off` to stop the batch at the first rejected edit.

## 0.12.35 (2026-12-17)

- The hosted profile can show one failing generated check with its source, failing line and observed result. Only checks the reviewer found consistent qualify. Other generated failures are counted.
- Requests keep the selected check when trimming earlier context, as long as it fits within the remaining space.

## 0.12.34 (2026-12-16)

- The hosted profile reviews each new acceptance witness before saving it. A reviewer must identify a contradiction with exact quotes from the specification and the check before the host can withhold it. The author gets one replacement attempt. Uncertain checks stay active.
- Generated checks that cannot parse or fail before reaching their own assertion are recorded in the journal as host faults when the validator is on. As before, they never fail the product or delay completion.

## 0.12.33 (2026-12-16)

- The hosted profile now includes selected repository documentation when extracting requirements and writing acceptance tests. Documents named in the task take priority over the top-level README. The journal records the selection.
- Requirement extraction starts with low reasoning effort and up to 16,000 output tokens in the hosted profile. It detects replies that fill their budget, including a lower limit on a routed request, retries when there is room and reports empty extractions.
- Ordinary witness files can reuse results after unrelated edits. The hosted profile stops starting these files after 12 starts or 90 seconds in a revision. Deferred results retain their earlier revision.
- Configuration inspection now reports the active profile's extraction and witness settings, including the 6,000-token starting budget for profiles that omit it.

## 0.12.32 (2026-12-16)

- Fixed Python edits that changed an earlier example or unrelated method instead of the selected definition.
- Included new empty package markers with simple paths in `final.diff` so a patch can carry them alongside text changes.

## 0.12.31 (2026-12-15)

- Kept file creation available during a repair when the current permissions and task scope still allow it. An earlier edit passing its checks could leave a later file missing from the same batch.
- Narrowed the success message when another check failed or stopped on the same files, tests and environment.

## 0.12.30 (2026-12-15)

- Fixed premature tool restrictions when StateFrame counted feedback from a single action more than once.
- Kept a test selection error next to its tool call so the agent can correct the test name and continue.
- Reduced the time spent scanning large checkpoint buffers for a small set of sensitive values. The same checks apply to raw and decoded content.

## 0.12.29 (2026-12-14)

- Fixed a case where StateFrame still treated evidence as stale after automatic tests passed. It now matches the test receipt to the recorded run even when they use different IDs, and checks which edit requested the tests.

## 0.12.28 (2026-12-14)

- Fixed a stale workspace change warning after an automatic test rerun. StateFrame now uses the original execution order to match the rerun with the earlier check. Test outcomes are unchanged.
- Fixed completion records that could mark an unfinished run as accepted after it reached the response limit.

## 0.12.27 (2026-12-14)

- Removed an incorrect completion signal from reused public test results. The receipt now distinguishes the requested tests from other declared tests.

## 0.12.26 (2026-12-14)

- Fixed test summaries that could describe newly added tests as part of the original suite. The same rule applies to cached results and directory reruns.

## 0.12.25 (2026-12-14)

- Fixed a run stopping with `ContextScopeError` after StateFrame admitted an existing file for editing. This affected file discovery and runs using `--edit-scope widen`. The permission rules are unchanged.

## 0.12.24 (2026-12-14)

- Fixed repeated reviews in chat when StateFrame treated its own session record as new work. File names and check results stay available to the model without becoming requirements.

## 0.12.23 (2026-12-14)

- Fixed a chat error that could tell the next task that project tests passed after StateFrame checked only the requested files. A passing test result must now match the change kept in the session.

## 0.12.22 (2026-12-13)

- Apple silicon guests start faster by preparing Python library information at build time. Independent runs can use two guest slots when memory permits. Rebuild the matching Mac guest before using these changes.
- The Mac guest owner now records shutdown even when the engine is killed. Resume checks that record and the web worker lock before settling interrupted calls.
- Resume reports verified checkpoint exchanges separately from replayed requests. Engine time measures the current attempt even when the restored engine clock shifts.

## 0.12.21 (2026-12-13)

- Fixed a batch editing error that could stop a second edit when the first replacement ended in a newline. Structured whole-file edits now use the same source for retry checks, writing the file and verifying the result.

## 0.12.20 (2026-12-13)

- Corrected the public API description sent to the independent test writer for properties on Python dataclasses. A generated check could try to call a number or a string and fail before it compared the requested result.
- Fixed a planning error that could let an explanation replace the structured list of requirements in the same reply. StateFrame also recognizes a reply cut short during planning even if it contains text, so it can retry within the existing limits.

## 0.12.19 (2026-12-13)

- Apple silicon Macs can use `html_extract` and authored public web mutations. A separate sandboxed broker fetches the page while mutation guests stay offline. Rebuild the Mac guest for this release. Public web access remains off by default.
- Fixed response matching for international domain names and HTTP Host headers for IPv6 literals. Both platforms verify the connected peer and recorded response bytes, bound response metadata and check fetch budgets before recording an external request.

## 0.12.17 (2026-12-13)

- Apple silicon Macs can run seven offline prebuilt helpers and validate and use authored units in disposable Linux guests. The host checks edit proposals after the guest stops. Mutations remain off by default.
- Fixed a tool menu mismatch that could refuse an enabled mutation and a missing receipt that could mark a successful observation as unknown. Oversized results now fail before any proposed edits can land.

## 0.12.16 (2026-12-13)

- Fixed two startup failures on macOS. A protected symlink could stop PATH discovery, and Python builds without `os.waitid` could crash before the first check finished.

## 0.12.15 (2026-12-13)

- Checkpoint delivery can recover a passing repair even when the starting code failed to parse or import. Previously that failure could stop comparison and leave a later regression in the delivered files. Recovery requires matching, complete results from the original pytest cases.

## 0.12.14 (2026-12-13)

- Preserved complete pytest example IDs in failure details and visible retry cues. Spaces or hyphens in a parameter could previously make a retry select no tests.
- Successful pytest commands that include skips or expected failures can now report how many test calls ran. An expected failure skipped during setup no longer counts as an observed test when the runner supplies that evidence.

## 0.12.13 (2026-12-13)

- When a Python check fails in a known target, the caller examples can now show the call from the traceback first. Repeated uses of an unrelated function or method with the same name could previously fill every example slot.

## 0.12.12 (2026-12-13)

- Fixed completion overlooking a failed import when a name promised by the task existed only inside a class, function or comprehension. A package can still provide names dynamically.
- Fixed checkpoint selection dropping a newer change when a new pytest file used the project's custom naming rules and imported an unavailable symbol. Product imports and protection of the original tests still apply.

## 0.12.11 (2026-12-12)

- Fixed a check shared by multiple requirements crediting all or none of them depending on their order. Each requirement now uses its own consumer coverage.
- Fixed a prediction that could mark every requirement satisfied after a single selected test passed. The public check still reports its result. Requirements without matching evidence remain unprobed.

## 0.12.10 (2026-12-12)

- On tasks without a check, self-review asks for another reply only when the run can afford one. A final `done` can submit the edit, and any marks supplied with that reply count toward the review. The summary lists the remaining gaps.
- Fixed: when a project's virtual environment gets pytest through a `.pth` file that points outside the environment, the sandboxed impacted-suite and original-suite runs could not import pytest and their receipt reported 0 passed, 0 failed and 0 errors. The receipt now reports `ENVIRONMENT_ERROR` naming the import failure, and that receipt is never cached.
- Fixed: a failing test suite run with quiet pytest options (`-q` in `PYTEST_ADDOPTS` or addopts, so pytest prints only `FAILED` lines and no count line) was reported in the impacted and original suite receipts as `ENVIRONMENT_ERROR`, "the test runner could not start". A pytest run is now classified by its exit code: exit 1 means tests failed, and exit 2/3/4 is an environment error only when no test result was reported (a missing pytest or a conftest that cannot import). Other runners keep the output-based check.
- Fixed: since 0.12.9 the completion skeptic on the done path refused `done` once when the last check could not run (for example exit 126, "test interpreter not found inside the check sandbox": no test ran), treating the environment error as a red check and costing a wasted turn. A check that could not run is now inconclusive: it never counts as red or green, and the skeptic says so. The receipt's own result class decides; exit 126/127 counts as an environment error only when a receipt carries no class, so a project script that exits 127 with a failing class stays red.
- Fixed: OTEL config files below a sticky shared temp directory other than `/tmp` or `/var/tmp` (for example `TMPDIR=/fast/tmp`) were rejected as untrusted (`invalid_config`), so OTEL export was silently off. A sticky world-writable ancestor is now trusted by its mode bits and owner wherever it lives: it must be owned by root or the calling user. This is stricter for `/tmp` and `/var/tmp` themselves: if another user owns one of them, it is no longer trusted.
- Tasks with no check now get host-verified acceptance (check source `acceptance`). With no tests, no `--check`/`--check-cmd` and no discovered build check, items come only from the task text: named output files exist, quoted literals are present or gone, changed files parse, and backticked commands the task says must pass run through the `--check-cmd` sandbox (never unsandboxed). The check passes only when every host item passes (none: `not_run`). Clauses the host cannot check are attested after one bounded self-review before submit and are labelled `attested (model self-review, not host-verified)`; the summary gains `acceptance` and the run dir `acceptance.jsonl`. An empty folder with no named path no longer refuses to start. `STATEFRAME_TASK_ACCEPTANCE` (off in the engine, on in the shipped profile, scoped by the host to no-check runs).
- Fixed: a profile or environment from before 0.12.8 stopped before its first request with `unconsumed STATEFRAME settings` because it still listed the five removed never-acting gap switches (`STATEFRAME_GAPS_FAILURE_CARDS`, `STATEFRAME_GAPS_GUIDANCE_MODELS`, `STATEFRAME_GAPS_HYPOTHESIS_GUIDANCE`, `STATEFRAME_GAPS_NAVIGATION`, `STATEFRAME_GAPS_SURFACE_COVERAGE`). They are now ignored with a `retired_switch_ignored` journal row, like the other removed switches.
- Removed the pre-solve design call, its local note cache and the clause, coverage and untouched-module hints. The clause splice never fired in 142 hosted runs. The design call and clause-splice replay showed no lift. Existing operator TOML files may retain `design_call`, `design_call_prompt`, `jit_clauses`, `jit_clauses_bytes`, `jit_clauses_timing`, `jit_coverage` and `jit_untouched` under `[speed]`. The runner reports each retired setting at startup. Older profiles and environments that export these switches continue to start and record their retirement in the journal. `--design-reasoning-budget-tokens` remains accepted and reports that its call was retired.

## 0.12.9 (2026-12-11)

- Workspace coverage now notices files added, removed or replaced by links even when a quick edit leaves the directory timestamps unchanged. Once the directory settles, later checks can use its timestamps again.
- Repository copies keep their two-second verification window without loading the file digest cache at startup.

- When an edit lands during the initial repository copy, StateFrame now checks the copied bytes if the timestamps could hide the change. A single edit gets one retry, so a stable second copy can still start the run.

- StateFrame now rechecks workspace and checkpoint files when a same-size edit can leave the timestamps unchanged. This prevents a stale comparison from hiding an edit or reusing changed checkpoint data.

- Workspace coverage now recognizes a file that moves from a name containing a literal backslash to the corresponding directory path, even when both edits share a filesystem timestamp.
- Python checks can find a project interpreter later on PATH when StateFrame's own virtual environment provides the first `python3`. This also works on systems that only install the `python3` command.
- Source excerpts keep every displayed line when a file contains text that looks like an internal evidence marker. Previously the request could stop before reaching the model.
- A Python syntax error in the starting checkout can be repaired even when the project has no configured test command. The harness offers the affected file for inspection and repeats the smoke check after an edit. Submission still requires the check to pass.
- Supervised commands can receive their pending replies after a sandbox launcher exits. The socket still reports a disconnected peer and the existing idle timeout still applies.

- Direct submission now uses the witness results from the same submission attempt. Previously, completing two checks could still leave both listed as open and prevent the model from submitting its verified change.

- Existing operator TOML files can keep the retired `checks.spec_obligations`, `experimental.estimate_planning_evidence_value` and `model.plan_observation_reasoning_budget_tokens` settings. StateFrame validates their values, identifies each retired setting at startup and ignores it. Misspelled keys and invalid values still stop startup.

- Fixed: with the final-delivery import check on and a response turn limit, a failing or hung import on the last turn journaled a `final_delivery_import_repair_turn` for a turn that could never run (for example `repair_step=2` under `--max-turns 2`). The repair-turn guard compared response steps with the tool-call cap; it now uses the response limit under a response budget. The red notice itself and request bytes are unchanged.
- Fixed: on a heavily loaded host a run could end with `ShellCleanupFailed` ("supervisor did not answer within ...") although the sandbox supervisor was still working. Supervisor replies, control-channel close and engine teardown now wait while the supervisor or engine shows progress and fail only after a window with none; a user-requested stop keeps its fixed limit.
- Fixed: the final-delivery import check (`STATEFRAME_FINAL_DELIVERY_IMPORT`) stopped the whole package walk at a fixed wall (`STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S`, default 10 s, max 30 s), so on a loaded host a healthy package timed out partway through (a full `stateframe` walk takes 9-15 s at load ~130). Worse, a timeout at done or submission restored the last passing checkpoint and quietly threw away the delivered work. `STATEFRAME_FINAL_DELIVERY_IMPORT_TIMEOUT_S` is now an idle window (default 10 s, max 300 s): the walk is stopped only when no new module starts for that long, so a slow walk that keeps progressing always finishes. Visible-test collection uses the same idle window, reset each time pytest starts another collector, so this check has no fixed wall left. Every timeout writes a `final_delivery_import_timeout` event with the module, reason, elapsed seconds, budget and host load. A hung module before done reaches the model as a red check (`import of <module> made no progress for <N> s`) with the usual repair turn. A hang at done or submission is inconclusive: the work ships as is, nothing is restored, `final_delivery_import_inconclusive` is journaled, and the `final_delivery_import` receipt says `status=check_inconclusive` with the same details. A real import or collection exception still restores the last passing checkpoint.
- Fixed: when one response broke an import and a later edit in the same response fixed it, the stale `final-delivery import ... check failed` notice still reached the next request. A passing re-check now drops the pending notice.
- Fixed: in container mode (no bwrap or sandbox-exec) checks asked to run with a read-only workspace ran directly in the live workspace, so import-time code in a delivered module could rewrite delivered files while the capability report still read as available. These checks now run in a disposable copy of the workspace, placed beside the workspace on the same filesystem when it is writable (a reflink clone where the filesystem supports it) and in the temp directory otherwise, with cwd and workspace path arguments pointed at the copy, and the copy is removed afterwards, also on timeout, signal, or error; copies left by a killed run are removed later only once their owner process is gone. If the copy cannot be made the check fails closed. The capability report gains `workspace_isolation` (`readonly`, `copy` or `none`) and `workspace_copy` (where copies go, and whether the last one was a reflink) and its container reason now says there is no network cut and no path containment. Container-mode children also get the shared credential scrub, and the same tool-cache variables the sandbox mounts read-only (without a sandbox binary they point at the real, writable directories). Checks that need their writes in the live workspace are unchanged.
- Fixed: a run could end in `FrameAllocationReplanNeeded: allocation semantic site inventory changed` (about 2 in 150 runs) when the latest read or edit pointed at a file that yields no open site, such as a protected test. The planned frame had no site, but attaching it dropped the context's site anchor, so the validation pass (and the guaranteed-floor replan) fell back to an older editable ledger read and found a site the plan never had. The anchor is now kept when there is no next site, so the site inventory is the same at plan, validation and replan.
- Fixed: the finish-ritual suite runs (the impacted-suite receipt and the original-suite fallback) ran the workspace's pytest unsandboxed in the real workspace with the engine's full environment, so conftest or test code could rewrite delivered files, reach the network and read provider keys (for example `DEEPINFRA_API_KEY`). Both now run in the read-only workspace sandbox with an allowlisted environment (no `*_API_KEY`, `*_TOKEN`, `AWS_*` or other credentials; `HOME` is a scratch dir and tool caches such as tree-sitter, pip, uv and Hugging Face are mounted read-only), and are skipped when no sandbox can start. The first-`done` import check uses the same environment.
- Fixed: the impacted-suite git reads (`ls-files`, `rev-parse`, `status`) honored a workspace `.git/config`, so a `core.fsmonitor` command written into the workspace ran on the engine host. They now run inside the read-only offline sandbox with the allowlisted environment, with command-naming settings that cannot fire on these reads (`core.fsmonitor`, `core.hooksPath` as set by husky or lefthook, pagers, credential helpers, `core.sshCommand`, protocol allow-lists) overridden. A repository whose config defines filter drivers, `textconv`/`diff.external`, merge drivers or `include`/`includeIf` is refused: the receipt says the git reads were skipped and names the keys, the journal records `impacted_suite_git_refused`, and every original test is treated as impacted.
- Fixed: with `STATEFRAME_TURN_PANELS=on` and a bound context scope, the engine stopped before its first request with "Object of type ContextScope is not JSON serializable". The decision-panel authority now records the scope's grant text, the same value the scope binding uses.
- Fixed: the first-`done` import check (`Import check: ... failed to import`) imported every touched module unsandboxed in the real workspace, so a script-like module (for example `scripts/format.py`) could rewrite delivered files or create new ones, even in a `--shell read-only` run. It now runs in the same read-only workspace sandbox as the other import checks, and is skipped when no sandbox can start.
- A worker started without a run directory no longer creates its continuation workspaces (`continuation-workspaces/<id>/{repo,allocation.json}`) inside the installed engine package; like the results directory, it falls back to a per-user temp directory. Runs with a run directory are unchanged (`worker/continuation-workspaces`).
- Deleted three switches that never acted in the shipped profile: `STATEFRAME_PLAN_OBSERVATION_VALUE` (the evidence-value planning side call and its `plan_observation_reasoning_budget_tokens` setting), `STATEFRAME_SPEC_OBLIGATIONS` (the spec-obligation ledger, its `obligations` tool, in-world done gate and test-shrink guard) and `STATEFRAME_CONVERGENCE_OBSERVER` with `STATEFRAME_CONVERGENCE_OBSERVER_N` (the repeated-evidence observer and its menu and notice). The extraction and salvage that `STATEFRAME_SPEC_WITNESSES` uses, and `STATEFRAME_SPEC_OBLIGATIONS_MAX_TOKENS`, are unchanged, and request bytes under the shipped profile are unchanged. A profile or environment that still sets one of the three `STATEFRAME_` switches is told it is ignored, not refused.
- A run no longer stops with an engine error when a command such as a test runner moves, deletes or replaces a symlink that existed before the command. The link is put back exactly as it was (same target text, never followed), and anything the command created in its place is removed.
- Fixed: the completion skeptic on the submit-on-done path never fired live (0 events in 153 runs) for the same reason: a model done there ends in the host submission request and never reached the completion decision that held the audit. The loop now runs the skeptic before submitting, and every early exit is journaled as `skeptic_skipped` with a `reason` (`not_admissible`, `already_running`, `same_binding`, `error`; an off switch stays silent so off runs journal as before).
- Fixed: the once-per-run open-obligations done refusal added in 0.12.8 never fired live, because it yielded to a task-named export deferral that the done-is-submit path never takes. It now yields only when the done deferral gate actually held that done, and every other skip is journaled as `done_open_obligations_skipped` with a `reason` (`not_admissible`, `deferral`, `no_open_ids`, `low_headroom`, `error`; the error branch records the exception type only). In a three-run live check the refusal fired once and its skeptic review ran, and no run journaled a skip.
- Long runs no longer pile up dead sandbox processes. A command whose own parent exited first was handed to the engine and left as a zombie until the run stopped (hundreds per run), which could exhaust the user's process limit. The engine now reaps those adopted processes while the run is live and never touches the exit status of a process it started itself. If workers still survive stop, the error now lists each one's pid, state, kernel wait point and a shortened command line instead of a bare `engine workers survived teardown`.
- A model `done` on the done-is-submit path is now refused once per run when specification obligations are still open, no product red is pending, the done deferral is not holding it, and at least two requests of headroom remain. The refusal (`DONE_OPEN_OBLIGATIONS`) lists the open obligations with their public clause text (at most 12 items, 1500 characters, then a `+N more` count) and says to address them or call done again; the second done is always accepted. Each refusal records `done_refused_open_obligations` with the open count, ids and headroom.
- `plateau_stop` no longer ends a run while side work it would cut off is still pending: a live TestMaker worker or undelivered generated-test queue, or witness authoring that is scheduled or claimed. The stop waits and journals `plateau_stop_deferred` whenever the pending set changes; if reading that state itself fails, the stop proceeds as before.
- Visible failure cues are placed after the frame tail again instead of before the newest user turn.
- Hosted openai-strict requests are now streamed (SSE with usage reporting). The reply is reassembled into the same non-streamed response before anything downstream sees it, and the sealed wire and `request_sha256` are the bytes actually sent. A stream that goes quiet for `STATEFRAME_REMOTE_IDLE_GAP_S` (120 s by default, configurable in a run profile) is ended: silence before the first frame retries as a pre-response failure, silence mid-stream keeps the partial usage and resends once flagged `possible_double_bill`, and a missing usage chunk journals `provider_usage_unknown` instead of counting as zero. Non-streamed hosted dialects keep the 900 s silence cap.
- Each request now gets at most one possibly double-billed resend across every retry class; a second flagged failure ends the run. A silent streamed request on a strict provider counts as possibly billed.
- A subframe child's `engine.log` keeps its first and last 4 MiB, with one marker line giving the dropped byte count (`parallel_unit_log_truncated`), so a looping child can no longer fill the disk.
- A subframe killed mid-request now records its in-flight send in `sends-killed.jsonl`, and unit and run token totals are marked `tokens_lower_bound` when any send's usage is unknown, instead of being silently low.
- The front-door contract notice in the first request now says `goal=the task above` instead of repeating the whole task; the full goal is still recorded in the `front_door_fired` journal row.

## 0.12.8 (2026-12-09)

- HTTP 529 (provider overloaded) is now retried like a 429: the request was refused before any work, so it waits with the same bounded backoff (Retry-After honoured), is journaled as `provider_rate_limited` with `http_status` 529 and never counts as billed. A 529 used to end the run on its first occurrence.
- On a strict (billed) provider, a resend after reply bytes arrived (a TLS error, reset or incomplete read mid-reply) is now journaled with `possible_double_bill` and the request's `request_sha256`, like the pre-reply resends. The discarded attempt's usage still counts in spend.
- The engine identity record (`.engine.identity.json`) is now published with the shared durable atomic writer (temporary file, fsync, rename, directory fsync) instead of a hand-rolled truncating open, so a scratch sweeper can never read a partially written identity.
- A tilde `STATEFRAME_ENV_SEED_ROOT` no longer crashes the run or the scratch sweep when no home directory can be resolved: the seed store rejects the root (`env_seed_root_rejected`) and falls back to the run home, and the sweep reports the missing home directory with a clear error.
- The required-floor exception for a frame ceiling now also works on endpoints with no tokenizer. A floor that fits the verified context but exceeds the ceiling's byte cap was being downgraded from a calibrated measurement to a byte bound and blocked; it now stays calibrated up to the floor's own byte room, passes the final frame and request-size checks at that same room, and optional content stays capped at the ceiling.
- A scope too large to send whole no longer stops the first request. When the editable files plus the public checks exceed the budget, the files the checks import and the task names stay in the request in full (checks first, then task-named files, then their direct imports, then scope order) and the others stay editable and are listed with their size to read on demand. Huge or non-text scoped files are skipped the same way. A `scoped_required_selected` event records the admitted and navigable files on every run; a scope whose public checks alone do not fit still stops with `scoped_required_unfit`. `STATEFRAME_SCOPED_REQUIRED` (off by default in the engine, on in the shipped profile); a scope that fits is unchanged. A narrowed set is priced inside the ordinary frame ceiling first and uses the required-floor exception only when its top-ranked file misses that room; the request stops when that file does not fit even then.
- A package directory named `reports` or `coverage` below the top level (for example `pkg/reports/x.py`) is ordinary source again: those names, plus `build` and `dist`, are private only as the first path component, while secret-like names (grader, gold, hidden, private, oracle, sentinel, backups, .git and the rest) stay private at any depth. A selected unit whose path fails the safe/public/copy/visibility checks is now withheld from the source proof with a `source_unit_withheld` event (`path`, `rule`) instead of forcing a replan that cannot change a path name and ended the run as `source_revision_replan_exhausted`. Names the copy never carries (nested `build`, `dist`) are withheld the same way.
- Run environments are cloned with reflinks where the filesystem has them and as full byte copies elsewhere. No file in a run environment ever shares an inode with the seed, so nothing a run does in env/ (chmod then write included) can reach the seed or another run. The mode chosen (`reflink` or `copy`) and the per-method counts are journaled in `env-seed.json`. Seed verification and cloning no longer go through per-file path objects, `rehydrate` clones seeds with the same helper, seed directories are read-only, and a seed that is damaged anyway is quarantined and rebuilt before the next clone.
- `STATEFRAME_ENV_SEED_ROOT` names one host-level seed store shared by every run (content keyed, verified, quarantined on mismatch, built once under a per-key lock). It must be an absolute directory owned by you and not writable by others, otherwise it is rejected with an `env_seed_root_rejected` event and the per-home store is used. Unset keeps seeds under each run's home.
- Run start now fails closed when the disk has less than 1.2 times the seed size plus 64 MiB free (or fills mid-clone): the error states needed and free bytes and the path, and `vital-events.jsonl` in the run directory records `run_env_start_aborted`. Any other refusal that turns the run environment off is recorded there as `run_env_off`.
- `stateframe gc --scratch` sweeps rebuildable scratch (`env`, `home/env-seeds`, `worker/repo-intel-cache`) of dead runs only: idle at least 48 hours, no held run or engine lock, and the engine recorded in `.engine.identity.json` (pid plus `/proc` start time) verifiably gone. Dry run unless `--apply`; every removal is appended to `scratch-sweep.jsonl` in the StateFrame home with path, bytes, run id and reason. The engine now writes `.engine.identity.json` when it takes its lock.
- Cut the engine-side cost of each provider send, about 0.5 s per main request and flat as a run grows. The sealed request was validated at six or seven boundaries per send and the wire parsed repeatedly for string hygiene. A validation that passed is now reused while the request, capture, runtime receipts and authority objects are unchanged; the deadline and the body-equals-wire proof still run every time, and a failed validation is never remembered. Each reuse writes a compact `boundary_contract_reused` record (contract id, request sha, and the sequence of the original `provider_boundary_contract_asserted` record), so every boundary of every send is still accounted for. Request bytes are unchanged. The wire string hygiene verdict is computed once per wire.
- Attaching a filtered journal observer (the per-request token meter) no longer re-resolves every blob in the journal. The durable prefix is re-proven by hashing its bytes, only rows appended since are decoded, and only the rows the observer receives are read back from disk and verified. Observers see the same rows in the same order, including after resume or restore; late-run attach cost drops from seconds to well under a second. A changed prefix still refuses the replay.
- Per-request token meters now subscribe to the journal weakly and are dropped when collected, so journal subscribers (and the per-row fanout copy each one costs) no longer accumulate over a run. The journal also gains `unsubscribe` and `subscriber_count`.
- A later observer attach reuses journal rows an earlier attach already verified instead of reading and checking their blobs again, so late-run attach cost stays near-flat instead of growing with the number of requests. A cached row is served only while the proven prefix still covers its line and every blob file it depends on keeps the same stat identity (inode, size, mtime and ctime); any change forces a full re-read that refuses a damaged blob as before. Cached rows are bounded to 64 MB per journal and are never checkpointed.
- On a repository with more than 200 product files and no `--target`/`--edit`, the automatic edit scope is now ranked by relevance instead of taken in task and import order. Files the task names (exact path, then basename, bare module stem or dotted module, never ones only named in a "do not touch" clause or list) come first; the remaining slots (still at most 12) go to files scored on imports of the public checks (plus one hop), task identifiers a file defines or mentions weighted by rarity, and a smooth size penalty (docs and changelogs are discounted, and their mention-only hits ignored, when the task points at code), so a giant generated file no longer displaces a small relevant one. Only a bounded prefix of each text file is read, binary files are skipped, and any ranking failure falls back to the task-named files. No switch: repositories at or under 200 files are untouched, a task with no signal still starts read-only discovery, and an unscoped file was never editable, so a better scope can only add the right files.
- Once the public checks have passed at least once, a run now stops cleanly when the previous `STATEFRAME_PLATEAU_STOP_WINDOW` main requests (40 by default) changed no product file and turned no check newly red. Product change means the workspace file hashes the candidate capture records change. A new red is a public check, auto-verify result, witness or generated-test clause that is red now and was not red at the previous boundary. The run ends as `STALLED`, delivers the live workspace without choosing a best state, and journals `plateau_stop` with `request_index`, `last_product_change_req`, `last_new_red_req` and `n_window`. Before the first green the window never stops a run, so slow early progress is not cut short. A workspace with no checks has no green or red signal, so with no product change at all the run stops after the window. Host best-checkpoint selection is skipped for a run whose journal records `plateau_stop`, so the live workspace is what ships. On by default; `STATEFRAME_PLATEAU_STOP=off` restores the previous behavior exactly.
- Removed capability-gap switches that never acted (failure cards, surface coverage, navigation, hypothesis guidance and its model list) and the unread large hypothesis filter name, along with their modules and profile keys. Witness projections and request bytes are unchanged.
- When an edit to a protected original test is refused, the first refusal for that file now adds one line telling the model to leave the test as is, since it is expected to fail if the task changes the behavior it encodes, and to keep implementing the remaining product requirements. Later refusals for the same file, and refusals when test protection is off, are unchanged.
- The green-candidate note no longer says all tests pass when only the public check was run. It now reads "The public check passes on the current candidate; other tests in the suite may still fail." and keeps the original "All tests pass on the current candidate." wording only when a whole-suite run (the tests directory or the project root) passed on the current candidate. The rest of the note is unchanged.

## 0.12.7 (2026-12-09)

- Credential folders are no longer copied into the run workspace: `.ssh`, `.aws`, `.gnupg`, `.kube`, `.azure`, `.docker`, `.password-store`, `.config/gcloud` and `.config/gh` are skipped at any depth, so a remote model cannot read private keys or cloud credentials from the copy. Template files such as `.env.example` are still copied.
- A frame ceiling no longer blocks a request whose required floor the verified context can hold. The ceiling still caps optional content; when the required floor alone exceeds it but fits the context-derived (or explicit) prompt budget, the request is sent with the floor only and a `frame_ceiling_exceeded_for_required_floor` event records the floor, ceiling and context budget. A floor above the context budget still stops as before, and the run's budget line now says when a frame ceiling lowered the budget.
- After a green public check, optional work (generated-test retries, decision side calls, reopening the post-green work window) no longer takes the last affordable request. The next request stays free to verify or submit, and the run records `optional_work_deferred_for_submission` with the headroom figures. A typed budget refusal of an optional call stops further optional work instead of being retried as a transport failure.
- When a main solver reply ends at the output limit with no tool call, the next main request now gets a larger output window (the configured maximum output budget times `STATEFRAME_LENGTH_STOP_BUDGET_FACTOR`, 2 by default, never more than the room left after the prompt) and a short note quoting the last `STATEFRAME_LENGTH_STOP_TAIL_CHARS` characters of the cut reasoning. A tool call returns the budget to normal. On by default in the shipped profile (`STATEFRAME_LENGTH_STOP_BUDGET=off` restores the previous requests). `maximum_output_tokens` is the knob: keep it times the factor within the provider's own output limit.
- The completion skeptic now runs on the submit-on-done path, which previously returned before it was reached. It audits once per candidate revision, can refuse a done claim that conflicts with a recorded red check once per run, and journals `skeptic_fired` or `skeptic_cleared_by_reused_verification`.
- Accept a read-page carrier on the final wire when any of its capture witnesses validates it. A ranged or symbol read nested in a whole-file page no longer hides the whole-page proof, which ended runs with a missing final wire proof. A carrier no witness validates still fails.
- The default switch profile is now `hosted`: the `r2hc3` switches plus a hosted OpenAI-compatible provider's endpoint, model and `DEEPINFRA_API_KEY` key variable, low reasoning effort with side calls off, a 262,144-token context window and the 16,000/24,000 output limits. `stateframe run` with no endpoint flags uses it, allows that remote endpoint without `STATEFRAME_ALLOW_REMOTE_ENDPOINT`, and exits with status 2 before any network call when the key variable is unset or empty. The key is read from the environment only. Pass `--profile r2hc3` for the unchanged local-model profile; `--endpoint`, `--model`, `--api-key-env`, `--config` and `STATEFRAME_ENDPOINT`/`STATEFRAME_MODEL` still override the profile.
- After a provider reports a smaller context and the request is refit, a required floor that no longer fits now ends in a resumable blocked refusal instead of a transport failure.
- Visible failure cues (the latest failing check and what it named) now sit just before the newest user turn instead of after the frame tail, so the model reads them with the request it is answering.
- When a witness test cannot even import because a module is missing a name the task asks for, done is refused and the reply lists every missing task-named export from that module. After three refusals on an unchanged set the run may submit, with the gap disclosed in the result.

## 0.12.6 (2026-12-05)

- Report the measured limit when preparing a request with required source stops before sending. The run summary identifies prompt token estimates separately from exact tokenizer counts and verified byte overflow. The reason and measurements are available in JSON.
- Split bundled request-determinism examples across test modules so the stock release guard can schedule them in parallel while keeping their raw-wire comparisons.

## 0.12.5 (2026-12-05)

- Preserve pytest witness failure attribution when a traceback passes through a frozen Python standard-library module. Product exceptions retain their project source, and witness setup errors retain their check attribution.

## 0.12.4 (2026-12-05)

- Exclude StateFrame-generated witness test files from the selected delivery candidate when their recorded origin and contents match. This applies to submitted results, fallback patches, and in-place application. StateFrame still runs witness checks during verification and keeps their results with the run.
- Preserve an empty `final.diff` when checkpoint fallback selects a verified return to the starting files after an edit.

## 0.12.3 (2026-12-05)

- Strict OpenAI-compatible providers can use `REACT_SIDE_CALL_REASONING_EFFORT=none` for side calls while the main solver uses its own reasoning effort. When unset, side calls inherit `REACT_REASONING_EFFORT`.
- OpenAI-compatible usage now supplies cache and provider spend coverage in run summaries and inspect output. Send records and engine journals retain reasoning tokens and identify auxiliary calls.
- Tokenizer-less OpenAI-compatible providers use recent prompt usage to size requests and honor the selected model's advertised context up to the operator's limit.
- `context_tokens` can use a slotless provider's reported model context limit for verification. StateFrame keeps the configured window and journals the evidence as `context_verified`.
- Removed bounded Python edits (`STATEFRAME_BOUNDED_EDITS`) and the separate first-completion review (`STATEFRAME_FRESH_EYES`). The completion gate for generated checks that fail on the current tree remains active in the shipped profile.
- Specification extraction has its own initial output budget (`STATEFRAME_SPEC_OBLIGATIONS_MAX_TOKENS`, 6,000 tokens by default), separate from the main answer budget. A reply cut short retries with a larger budget when room allows. If the reply still cannot fit, complete entries are retained but the extraction is marked incomplete.
- Requirements and waiting generated checks follow issue clause order rather than text ordering of IDs or the order in which checks finish. Failure summaries sort numbered test names numerically.
- For long task briefs, the engine bounds how many named requirements it seeds and records unresolved overflow so later checks can discover it.
- When the task declares a new output, StateFrame can bind an existing public input file and its revision as evidence. Permission to write the output does not grant permission to read it as evidence.
- Benchmark task planning uses public test evidence. Source reserved for benchmark evaluation is kept out of the evidence available while solving the task, including nested evidence records.

### Generated check behavior carried forward from 0.12.2

- With grounding enabled, a generated check reports a product failure only when its expected result is grounded in the task, clause or visible tests. Unsupported expectations remain prose. Delivered failures omit the witness revision. Verification receipts retain it.
- Each generated test keeps one decomposition entry and source file across repeated samples and replay. Current failing checks stay open and waiting clauses can use available slots. Parallel authoring applies results in submission order and marks interrupted work missing so a later wave can retry it.

## 0.12.2 (2026-12-04)

- Generated checks only fail on expectations they can ground (`STATEFRAME_TESTMAKER_GROUNDING`, on by default). Every expected value in a failing assertion must appear in the clause, the issue or the visible tests, or be computed from them; otherwise the check is refused as ungrounded (`testmaker_precision_refused`), sends no red, and the clause stays as prose.
- A generated check that is failing on the current tree reaches the solver without a `revision=` field, with or without decomposition atoms. The witness tree digest never matched the revision shown in the frame, and the visible mismatch gave the model a reason to dismiss a true red. Receipts still record the revision.
- Check execution references no longer include a per-process object address when context scope isolation is on, so resume replays stay faithful.
- When a request must omit context, carried owner facts such as the micrograph invariant are admitted before optional source panels grow, so bulk panels can no longer crowd them out.
- Witness regression tests opt into the coupled obligations rail explicitly and keep the author budget test independent of the shipped solver output limit.
- Switch-off wire tests compare full requests against pinned trees that match the witness and atom contracts. The comparisons hold independent wire settings constant.
- The required test ledger is now on by default (`STATEFRAME_REQUIRED_TEST_LEDGER`); set it to `off` to disable it.
- Composed requests publish only tools with a dispatch handler for the run. Witness-only runs keep their evidence without offering or directing the agent to the disabled obligations tool. Unexpected schema mismatches are journaled and disclosed in the tool availability tail.
- Pytest receipts now record fixture setup and collection errors before compacting the model observation. Setup errors get test-plumbing guidance, and a run with both setup errors and failing test bodies keeps the behavioral failure verdict.
- Live diagnosis now classifies pytest fixture, setup, and collection errors as test setup failures and asks the model to inspect the test setup before rerunning the check.
- Auto-verify retries that encounter collection errors keep one original-suite receipt for the next solver request.
- CONVERGE and v46 mechanism notices now get separate delivery receipts when they share a solver request. When CONVERGE replaces a STALLWIRE notice, the journal records the supersession.
- First-green requirement rechecks and fresh-eyes refusals now stay outside the newest user turn during guaranteed-floor recovery. A notice counts toward its request allowance when the complete text reaches the submitted solver request.
- Solver requests retain the current callable tool menu when rebuilding the cached schema list. The request identifies temporarily unavailable tools, and skipped batch calls report the authority that applied when they were rechecked.
- `STATEFRAME_DECOMP_ATOMS=on` lets TESTMAKER admit grounded pytest checks and rendered state sequences. The shared witness executor freezes the source and binds verdicts to the exact node, source digest, and current tree revision.
- Generated-check construction defects go to TESTMAKER for repair. Transient execution errors get one retry, and the solver receives validated product failures after the shared executor has checked the current tree.
- Generated witness checks now run and report their failures with spec obligations off (`STATEFRAME_WITNESS_DECOUPLED=on` in the shipped profile).
- Every done attempt while generated product checks are failing on the current tree is refused. The next request re-shows all failing nodes for up to three clauses and summarizes each remaining clause (`STATEFRAME_DONE_DEFERRAL=on` in the shipped profile).
- Added `STATEFRAME_MENU_AVAILABILITY_TAIL`, on by default. Set it to `off` to restore historical menu request bytes and refusal wording. Request seals still validate pass gates against callable tools.
- Solver requests recheck the callable menu against live dispatch authority before sealing. Cached schemas whose admission expired appear as temporarily unavailable. Automatic post-edit checks observe the committed edit revision when they update the dependency graph.
- Generated-check admission (`STATEFRAME_TESTMAKER`) is now on in the shipped profile.
- Decomposition atoms (`STATEFRAME_DECOMP_ATOMS`) are back on in the shipped profile; generated-check admission routes their reds.

## 0.12.1 (2026-12-03)

- With spec obligations off and spec witnesses on (the shipped profile), the solver is no longer offered an `obligations` tool that answered with an unknown-tool error. Witness extraction had switched the ledger mode on, so the menu advertised the tool without its handler.
- When a run exits without a green checkpoint, delivery no longer picks a capture whose code fails to import. The exit selector now passes each capture's import and parse errors to the selection rule, which had treated every capture as clean.
- Intake no longer crashes with `UnboundLocalError` when the world-cache fallback runs before the first request; a late local import had shadowed the module-level `emit_reason`.
- A run no longer stops with a harness contract error when the request-fitting floor rebuilds a paged task message after an omission recovery.
- Checkpoints are scored on the original test files only, so a generated check that fails to import can no longer mark good trees unscorable and send delivery back to an older capture.
- Spec obligations are now off in the shipped profile (`STATEFRAME_SPEC_OBLIGATIONS=off`). With them on, as shipped in 0.11.12 and 0.12.0, a run whose done was refused by the obligations gate and that then ran out of budget could deliver the starting tree instead of the model's edits, while reporting it as modified. Turning them off restores delivery of the edits.
- Witness execution ships off in this release (`STATEFRAME_WITNESS_EXECUTION=off`); it only acts with spec obligations on. Set both to `on` to opt in.
- Provider capability probes no longer mistake a slow or busy llama.cpp server for a missing capability. Each `/props` or `/slots` attempt now waits up to 30 seconds (`STATEFRAME_PROVIDER_PROBE_TIMEOUT_S`) before it counts as a timeout, timeouts are retried with backoff, and a large `/slots` list (up to 4 MiB) is read in full. Only a refusal or a malformed answer proves `/slots` missing.
- Host-authored witnesses now need a passing receipt for their own pytest node on the current tree before they can satisfy an obligation. The engine records product failures and setup errors separately. Set `STATEFRAME_WITNESS_EXECUTION=off` to restore legacy crediting.
- Failing behavioral witnesses reach the next solver request with their check, revision, and observed failure. The final wire is checked per witness so evidence removed by fitting is logged and retried.
- A failing generated check reaches the solver only when it is calibrated: it failed in the test body (assertion or a product-code exception, never setup, fixtures or import errors) and its source names the symbol its clause names. The wire label is `generated check, failing`; a check that passed earlier and now fails is labelled `previously passing` and journaled as `witness_regressed`. Uncalibrated reds stay advisory (`witness_red_advisory`).
- New `STATEFRAME_JIT_UNTOUCHED=on` (opt-in, default off): at the first green, at closing or at the turn limit, design-note paragraphs for up to three owner modules the model has not changed yet are shown once, ranked by ownership.
- New `STATEFRAME_JIT_COVERAGE=on` (opt-in, default off): every design clause not yet delivered reaches the model at the first green; the first done is refused once while any remain, and remaining clauses are delivered once before a step-limit exit.
- New opt-in micrograph edges, each default off: `STATEFRAME_MG_INVARIANT=on` offers issue invariants and `STATEFRAME_MG_CALLER=on` offers caller evidence after the first applied Python edit, `STATEFRAME_MG_RED_OWNER=on` offers the owners named in a failing pytest traceback, and `STATEFRAME_MG_RUNNABLE_PROBE=on` runs a first-runnable interruption probe (at most `STATEFRAME_MG_PROBE_MAX` per run, 0 to 2, default 2). All share one final-wire slot capped by `STATEFRAME_MG_BYTES` (default 1200) that shortens blocks instead of dropping them.
- Checkpoint selection goes through one rule: a tree whose tests fail to collect scores as unscorable instead of 0, and a run whose edits all fail collection delivers the newest edited tree (with an ERROR journaled) instead of the starter.
- Runs that stop without an accepted candidate deliver the last tree that passed the full public check.
- First-green requirement rechecks are skipped when less than 25% of the run's provider send budget remains. The skip records the remaining and total sends. Set `STATEFRAME_REQUIREMENT_RECHECK_MIN_REMAINING_SHARE` to change the cutoff.
- Runs publish the selected candidate's `final.diff` and a host receipt in `delivery-events.jsonl` on completion, limits, blocks, and crashes.

## 0.12.0 (2026-12-02)

- The fresh impacted-suite receipt now reaches the next model request; it was folded away after the host check. The acceptance-test author asks for one short test per obligation and keeps the complete tests of a reply cut at its token limit instead of losing them all.
- A malformed task-page read (cursor plus start line) now returns an invalid-argument result instead of crashing the run, and a failed cleanup of an in-run advisory probe is recorded instead of ending the run. Startup and doctor checks stay fatal.
- A spec obligation extraction reply cut off at its token limit now keeps its complete rows instead of being regenerated.
- Fixed just-in-time clauses and their clearing lines never reaching the model: blocks attached to an edit's tool reply were folded away once a host check became the newest exchange. They now ride the next solver request, and every content-attaching switch journals whether its bytes reached the wire.
- Fixed a trimmed read page keeping its "complete" header over a partial body; the page is now replaced by an elision notice naming the path and line range.
- Spec obligation extraction is bounded to 6000 output tokens (3000 on retry) instead of the full output budget, so it can no longer spend many minutes before the first turn. Host side calls are no longer doubled by the decide length retry.
- Model requests now share the resolved `[model].reasoning_budget_tokens` setting (default 4096), including design and DECIDE2 calls. Use `--reasoning-budget-tokens` to override the setting for a run. Startup records conflicting sources and reports which one won.
- `[model].reasoning_budget_tokens` controls the main solver turns. Auxiliary calls have independent budgets that preserve their previous defaults. Startup records each winning source and any conflicts in `spec.json`.
- Checkpoint recovery requires a passing result for every required check. A failure at the same revision disqualifies a checkpoint even when the check also passed.
- Checkpoint exports report public checks as passed only when current receipts establish a passing verdict for every required check.
- Completion coverage stays unresolved or blocked when required surfaces lack passing evidence or have a current counterexample. A passing receipt without an evidence ID cannot verify a surface.
- Clause coverage stays open when a linked check or an authenticated witness records a current counterexample, even if other evidence passed.
- Required public checks cannot turn green when the same selector has both a pass and a failure on the current revision and binding.
- New `STATEFRAME_BOUNDED_EDITS=on` (opt-in, default off): refuses a Python `str_replace` that rewrites a large span or several existing definitions at once, naming each definition's line range so the model can make small per-function edits. It refuses at most a few times per run, so a model that insists is never blocked.
- New `STATEFRAME_FRESH_EYES=on` (opt-in, default off): at the first done, one extra model call with no history and no tools compares the work with the original request; if it names unmet requirements, that done is refused once with them. Any error in the review accepts the done.
- `--protect-tests all` locks the original test inventory, including pytest suffix and configured test files outside the declared checks. Shell writes to locked tests are restored and recorded.
- With default test protection, checks grade the exact parent bytes of original tests, including undeclared `test_*.py` and `*_test.py` files. `--in-place` and `--apply-changes` can apply a submitted candidate whose only pinned failures are model-edited originals when the edited suite passes, original test IDs match the parent, all baseline and other checks pass, and every contested file contains an assertion edit. Applied runs lead with `APPLIED WITH CONTESTED ORIGINALS`. A failed guard preserves `final.diff` and names the reason in the summary.
- Best-checkpoint grades captures with pinned original tests and any new tests in the capture. A winning capture keeps its authored test edits when those edits are permitted.
- New `STATEFRAME_SPEC_FIRST_RED=on` (opt-in, default off): after a failing test the model first writes the governing spec line, the test's assertion, what the code does, and which side disagrees, then makes its edit.
- New `STATEFRAME_DESIGN_CALL=on` (opt-in, default off, profile only): asks the model once, with no tools, for a prose design of each numbered task clause before the first request. The answer is cached on disk, so a re-run replays it without a model call.
- New `STATEFRAME_DESIGN_CALL_PROMPT` (opt-in, unset by default, set in a profile): names a UTF-8 file of up to 64,000 bytes that replaces the built-in design instruction. Containing both `{task}` and `{tests}` makes it a full template.
- New `STATEFRAME_READ_FIRST_PHASE=on` (opt-in, default off, profile only): before the first request, attaches the product modules, the public tests, and one test run on the unchanged starter.
- New `STATEFRAME_READ_FIRST_FORM` (opt-in, default `attach`, profile only): chooses how the read-first phase is delivered, as `attach`, `tools` or `instruction`.
- Turn-1 requests no longer block on host context: when protected sections overflow the request ceiling, the read-first block steps down to smaller sizes and the design note is dropped whole before the request is refused. A decide2 call cut off at its token limit retries once with a doubled budget.
- New `STATEFRAME_READ_FIRST_BYTES` (opt-in, unset means 64000, profile only): caps the source bytes the read-first phase attaches.
- Read-first is now budget-aware: it fills the request room by relevance, attaching the largest full-text set that fits under `STATEFRAME_READ_FIRST_REQUEST_SHARE` of the request byte ceiling. In-scope files that do not fit are outlined, and outlines drop largest-first only when the block still overflows.
- New `STATEFRAME_READ_FIRST_REQUEST_SHARE` (opt-in, default 0.15, profile only): the fraction of the request byte ceiling the read-first attach may use, in (0, 1]. The frame, tool schemas and later turns need the rest.
- New `STATEFRAME_JIT_CLAUSES=on` (opt-in, default off, profile only): when the model first edits a product module, the design-note paragraphs about that module are appended to that tool result, once per path and once per paragraph per run.
- New `STATEFRAME_JIT_CLAUSES_BYTES` (opt-in, default 12000, profile only): the byte budget for one JIT clause block.
- New `STATEFRAME_JIT_CLAUSES_TIMING` (opt-in, default after, profile only): `after` attaches the clauses to the first applied write's result; `before` holds that write, shows the clauses, and asks for the module to be written again.
- `STATEFRAME_REQUIREMENT_RECHECK` gains `clauses` and `clauses_diff` (opt-in, default still `off`): the one-time check uses the issue's numbered clauses, and `clauses_diff` also shows the model's own product diff.
- Added `STATEFRAME_IMPACTED_SUITE` (default off): when a broad test run stops at collection (for example a host witness test under `-x`), the engine reruns the repository's own tests without `-x`, witnesses set aside, and appends a bounded pass/fail receipt.
- Added `STATEFRAME_HONEST_SUBMIT_REGRESSION` (default off, not in any shipped profile): `done` is refused while tests that passed at run start now fail; after three identical refusals the submission is accepted and its final report lists the remaining regression ids.

## 0.11.12 (2026-12-01)

- New `STATEFRAME_ANSWER_RESERVE` (on by default) keeps answer room under the thinking budget on llama.cpp requests: an unbounded or oversized thinking budget becomes max_tokens minus a reserve (12000 when write tools are offered, 4096 otherwise), so a turn can no longer think through its whole output window and return an empty answer.
- Final delivery now checks that every changed Python package still imports and repairs the tree before submit (STATEFRAME_FINAL_DELIVERY_IMPORT, on by default).
- Done is refused while changed files reference undefined names, missing call targets or missing exports (STATEFRAME_STATIC_DELIVERY_CHECK, on by default).
- Tool calls from a reply cut off by the output limit are no longer applied; the model is asked to resend smaller edits (STATEFRAME_LENGTH_CUT_TOOL_REFUSAL, on by default).
- A run that ends without a submission (turn or time limit) now delivers its best capture, where every changed file parses and imports, instead of the last one (STATEFRAME_BEST_CHECKPOINT, on by default; the choice is logged in best-checkpoint.json). That state goes to final.diff and the work copy; a run that never calls done still leaves your repository untouched. Blind witnesses whose author call fails no longer block done; each is journaled as WITNESS_AUTHOR_FAILED.
- Shipped r2hc3 profile now uses the best clean HERO configuration: thinking budget 4096 (was unlimited), HERO output ceiling 24000 (was 48000) and expected output 16000 (was 36000). These values are tuned for Qwen3.6-35B-A3B; set `reasoning_budget_tokens`, `maximum_output_tokens` and `expected_output_tokens` in config.toml to tune them for another model (stronger models may want a higher thinking budget). Recommended HERO launch: `--protect-tests all --shell-network none --max-turns 80 --timeout 3600 --keep-checkpoints`, no `--parallel`, and a clean environment.
- Fixed the final-delivery import check suspending a run after an edit broke an import: its repair notice and a visible-check cue in the same request no longer trip the source snapshot check, so the model gets the repair turn. A repeated done no longer closes a non-edit step early, and import checkpoints copy only Python sources plus edited files instead of every bound file.

## 0.11.11 (2026-11-30)

- Fixed Linux public review probes exiting before pytest started when the runner supplied a lower open-file limit.

## 0.11.10 (2026-11-30)

- Fixed a subframe refusing the second file edit in one model response when the model had received the complete current source for both files.

## 0.11.9 (2026-11-30)

- Kept a confirmed failure from a configured check visible in the model's compact working context after it ran an unrelated check.

## 0.11.8 (2026-11-30)

- Fixed an early witness result getting dropped when StateFrame rebuilt a compact request. A current result can reach the next model request after fitting, with its source requirement and observed failure.

## 0.11.7 (2026-11-30)

- Fixed a requirements ledger update failure after a source edit. The runner can save subsequent check results, including when none of the requirements relied on the changed evidence. Requirements reopened by a change retain their evidence history.

## 0.11.6 (2026-11-30)

- Native tool receipts distinguish successful requirements lookups and edits from errors and refused links. Previously the solver could receive a valid ledger page labeled rejected.

## 0.11.5 (2026-11-30)

- Calling `obligations` with an empty object reads the first page of open requirements. Explicit list operations and their cursors continue to work.

## 0.11.4 (2026-11-30)

- Independent acceptance-test authors receive declared Python input types and the argument order of public functions and methods. This helps generated tests construct valid inputs before exercising project behavior. An ellipsis marks function and method parameter defaults.

## 0.11.3 (2026-11-30)

- A run that exhausts its wall-clock budget records `DEADLINE_EXCEEDED`. Its CLI message shows how to continue with more time. Tool and decision limits retain their own stop reasons.
- Resuming with a new wall allowance preserves the original budget display when verifying recorded requests. Live work uses the requested allowance and carries forward the tool calls and decisions already spent.

## 0.11.2 (2026-11-30)

- The default profile keeps a resumable ledger of task requirements and asks for independent acceptance tests based on the brief and public API signatures. The user configuration can disable each check or limit concurrent test authoring.
- Ordinary pytest runs keep project tests separate from unchanged host-authored witnesses. Explicit witness collection failures retain a failed outcome and identify the source of the error.
- The requirement ledger declines a file link when the sandbox cannot check Git's ignore rules. Exported source trees without Git metadata still support links.
- The bundled report example supports the default profile's independent acceptance checks. The obligation-list tool accepts the continuation cursor returned on longer lists.
- When a long task is paged or a request gains an omission notice, StateFrame keeps the exact token count with the final request. This lets a request that fits a small prompt limit reach the provider.
- Long runs keep the original user task when older messages are trimmed. If a coverage update changes the final request, StateFrame verifies the new input and fitted output together before sending.
- With an unlimited reasoning budget on a compatible llama.cpp endpoint, a solver response that uses its entire output allowance on reasoning can retry with a bounded reasoning budget.
- The solver sees the latest test result for the current code and selector when the frame is rebuilt. An older failure remains available as history. Test results for a subset of cases identify which cases actually ran.
- After a public Python test failure, GetSure can show complete source expressions for callers found in the repository. An unresolved caller stays unresolved.
- When a read omits the leading `@` from the current task-page reference, the missing-file reply shows the issued reference so the caller can retry. An existing workspace file with that name still opens normally.

## 0.11.1 (2026-11-29)

- The checkpoint disk-reuse tests now use a private temporary StateFrame home. This prevents another test's temporary identity key from changing the active save test's secret generation; the same-home key-rotation refusal remains covered.

## 0.11.0 (2026-11-29)

- Added TOML configuration for run and chat settings. Run `stateframe config init` for a commented reference, then use `config show`, `explain`, `diff`, or `update` to inspect effective settings or refresh the reference. Existing environment variables and command-line flags remain supported.
- `stateframe config check FILE --json` reports validation errors by rule and line. Project files can set only project-safe options. Host grants still require explicit command-line flags, and credential settings reference environment variable names.
- Configured runs record their effective settings for resume. Embedded runs load files when their caller opts in. The switch catalog includes the request sizing, completion checks, source delivery and trace settings available in the 0.10.11 engine.

## 0.10.11 (2026-11-29)

- A whole-source request can use its verified token count at final frame validation. If reducing the reply reserve makes the entire request fit, the model receives the complete source without an omission warning.
- When a provider-bound request needs a fresh allocation, recovery now sends the newly qualified request through its own capture. The reduced output reserve respects the active frame ceiling during fitting, validation and dispatch.
- Recovery can reprice the latest user guidance if it changes during the final fit. If the guidance keeps changing, the run records a bounded recovery stop before another provider call.
- With frame routing enabled, route escalation occurs before native read execution. Each routed step keeps its own guidance through resume.

## 0.10.10 (2026-11-29)

- Fresh pages from the same read batch take priority over optional copies of older source when the engine fits the next provider request.
- A read that resumes at a revision-bound cursor keeps the measured prefix that fits the next request, even when the tool menu has been shortened.
- Workers wait for the unit policy to finish loading before reading their file and tool permissions. A concurrent import could previously stop a run before its first request.
- Unbounded runs now count completed native tool calls toward the existing no-progress limit. Repeated completion refusals on an unchanged workspace can end the run as `STALLED`.
- A symbol lookup can finish without an edit. When an architecture observation uses a read whose lines already appear in a source window, the journal can verify delivery against the submitted request.
- Reducing the reserved reply size now reprices outstanding reads before the request is sealed. A recent test failure and its native tool reply stay available if the final request can carry both.

- A final request refit preserves the read handle for a paged task. Automatic checks that exceed their attempt budget leave the last observed test verdict intact.
- When a mutation writer resumes after a crash, its committed edits reach the active workcopy at the recorded dispatch. The writer runs once, including when a checkpoint resumes from before the edit.
- On providers that report context size through slot records, a warm start reuses the smallest verified slot size. Conflicting capacity evidence triggers a fresh probe.
- Optional CSV report denominators now use the same provider window and expected output reserve as the source request. A failed preview leaves the ordinary read available.
- After a check passes, a repair request can still wait for a background job or call an authorized inspection tool. An evidence pin preserves check failure details when an additional requirement row exceeds its byte budget. The pin lists omitted requirement IDs and how to retrieve them.
- A file written by a declared check no longer counts as the requested repair. The check output stays in the workspace, and an actual source edit can still satisfy submission.
- Task preparation reports an undecodable Python check by path for both named checks and automatic discovery. Python source with a valid coding declaration keeps its declared encoding.
- When a request is tight on space, the allocator tries shorter tool descriptions before trimming the latest tool reply. Once a normal request uses the shorter menu, later requests keep it. A provider capacity retry can still shorten its menu for that request alone.
- In small contexts, the legacy allocator now measures a shorter tool menu before refusing the minimum request. The tool arguments, latest failure evidence and continuation limits survive this retry.
- A child worker can submit an edit after earlier reads move into compact history. The parent rechecks the recorded history against its own read receipts before accepting the edit.
- The last capacity check now prices a revision-bound read route for optional source windows that span multiple pages. It could previously stop a run even when the requested page and that route both fit.
- With HERO source evidence disabled, an admitted request keeps its existing per-page retrieval routes. Deferring optional context no longer changes expansion handles when the requested read was delivered in full.
- A narrow file read can now fit even when the broader source window overlaps it and would take the request over budget. Pending edits and source bytes owed to the model keep their protections.
- When the allocator adds an enclosing Python branch header, it checks the final request again. If the annotation fails that check, the previously verified request can still proceed.

- An inspection task can finish with an unchanged workspace after reading named inputs. A repair explicitly requested only if needed can finish unchanged when the task calls for verification and every declared public check passed on the current revision. Required file changes still need an edit.
- Fixed a second-turn failure that could stop a run before replay. Each new request now prepares its continuation limits using its own budget.
- A provider capacity refusal after a retry and a degenerate response now stops with the recorded transport error. It previously consumed another turn and could report a misleading response-budget failure.
- When a provider reports its context window in a capacity rejection, retries and later requests to the same route cap the serialized output budget to fit that window with the prompt.

- The default profile checks visible acceptance criteria and required file operations before submission. It refreshes visible failures and can quote a related public file after two rounds without an edit. Source reads use the working set and deliver the requested bytes.
- The default profile reserves 36,000 tokens for expected output when sizing the initial prompt. It requests up to 48,000 output tokens when the route can accommodate them. See [Known limitations](KNOWN_LIMITATIONS.md) for long-run recovery limits.
- A delegated worker checks submission coverage against its assigned files. A pytest command that executes zero tests can no longer satisfy a required test run. Explicit collection still reports the test inventory.
- Final layout fitting can drop an optional annotation to keep a request inside its token budget while preserving source carriers. Recovery validates the final prompt and output together, and its dispatch receipt records the byte ceiling that actually admitted the request.
- Added opt-in `STATEFRAME_CONFIG_PROVENANCE`, which shows the effective numeric route settings and the layer each one comes from, for a task-declared sandbox probe.
- Added opt-in `STATEFRAME_PROPOSITION_FOOTNOTES`, which carries clause-local Markdown footnotes and their source ranges across report revisions.
- Added opt-in `STATEFRAME_PHASE_SPANS`, OpenTelemetry phase timing spans for frame assembly, provider wait, tool execution, review checks and subprocesses.
- Added opt-in `STATEFRAME_BYTE_WALL_DEGRADE` and `STATEFRAME_A9_BYTE_WALL_RECOVERY` for requests over the byte cap. Byte-limit stops now name the exact block reason.
- Added opt-in `STATEFRAME_PLAN_OBSERVATION_VALUE`, an evidence-value estimate for explicitly marked architecture-planning tasks. Its journal events resume safely after a crash.
- The chart caption audit (`STATEFRAME_R200_F070_TURN_CAPTIONS_CENTRAL`) runs only with an explicit chart-audit `--hooks` bundle.

## 0.10.9 (2026-11-27)

- Added opt-in `STATEFRAME_EFFECT_CONSUMER_MEMORY` for Python refactors: it recalls a verified callback registration and its consumer, rejecting ambiguous package exports and keeping current consumer facts across producer signature changes.
- Added opt-in `STATEFRAME_R200_R082_MINIMIZE_REMAINING_SITES`, which adds a compact pointer to the remaining sites after a green check on a partial multi-file change.
- Added opt-in `STATEFRAME_VIABLE_ALTERNATIVES`, which carries one bounded, source-linked pair of still-viable interpretations for the current open edit or evidence site when it fits the request budget. Request bytes are unchanged when it is off.
- Added the default-off `STATEFRAME_GUIDE_TASK_PACK` research setting (`neither`, `ordering`, `result_check`, or `both`).
- Added opt-in `STATEFRAME_PUBLIC_IDENTIFIER_SLOT`, which lets an eligible TypeScript edit replace a drafted namespace-import call with a callable export proven by the installed module.
- Added opt-in `STATEFRAME_TASK_HIERARCHY`, which adds a design-focus message to the first request when the brief names one immediate user action.
- Added default-off speed switches for checkpoints, the structural catalog, stable wire, the working-set allocator, shared check reuse, continuation-journal capture, and degeneration recovery (`STATEFRAME_CHECKPOINT_AFTER_CHECK`, `STATEFRAME_CATALOG_ENTRY_BLOBS`, `STATEFRAME_CATALOG_COMPARE_BYTES`, `STATEFRAME_CATALOG_SKIP_CLEAN_WRITE`, `STATEFRAME_STABLE_WIRE_CURRENT_ONLY`, `STATEFRAME_ALLOCATOR_SKIP_NORMALIZATION`, `STATEFRAME_SHARED_CHECK_PASS_ONLY`, `STATEFRAME_FL_WRITER_ANCHOR`, `STATEFRAME_FL_SINGLE_PASS_ANCHOR`, `STATEFRAME_DEGENERATION_REPLAN`, `STATEFRAME_DEGENERATION_GREEDY_REPLAN`). Each leaves request bytes unchanged when off.

## 0.10.8 (2026-11-26)

- Added `stateframe doctor` to check Python and sandbox startup and, optionally, local model discovery and provider slot capacity.
- Set `STATEFRAME_PYTEST_EXPECTATIONS=on` to compare an optional prediction with the reported outcome of one exact pytest node. Mismatches appear on the next request and in the run summary.
- Opt in with `STATEFRAME_OUTCOME_MILESTONES=on` to plan multi-outcome briefs as milestones in a writable work record. Public outcomes such as a health-check endpoint count as outcomes, not check-only requests; off by default.
- Opt-in `STATEFRAME_REQUESTED_EVIDENCE_PROBE=on` lets a stalled run ask for one targeted read before its normal progress stop, within the provider's learned byte and prompt limits.
- Added opt-in `STATEFRAME_MIGRATION_SITE_PARTITION` guidance that reuses a grounded Python constructor or factory call edit across the remaining callers and flags callers that need review. Leave it off in this release: a run with it on can hang. The fix ships in a later release.

## 0.10.7 (2026-11-26)

- Added opt-in `STATEFRAME_ARITHMETIC_UNITS` repair advice for numeric failures with revision-bound source and unit evidence; ordinary count multipliers retain their declared storage scale, and resumed requests reuse already-delivered advice.
- Set `STATEFRAME_API_ATTRIBUTE_ROWS=on` to compare two discovered Python callables using current signatures and quoted contract clauses. Unfinished unrelated edits no longer suppress rows; off by default.
- Opt in with `STATEFRAME_ENCLOSING_GUARD=on` to show off-screen Python branch headers for delivered source spans when the current request has room.
- Enabled enclosing-guard notes carry exact headers as untrusted JSON source data, preserving marker-like and multiline text together with arm and line-range metadata.

## 0.10.6 (2026-11-26)

- Optional repository signals are skipped when Git metadata or object storage becomes unavailable. The run can continue.
- Measure per-run disk allocation with `stateframe.storage_gc.run_allocation`, including the separate cost of shared environment seeds.
- Added chat acceptance coverage for session history, interrupted input, and first-request byte parity without a session flag.
- Edits are refused when a file has changed since the model last read it. Reading the file again allows the model to edit the current revision.

## 0.10.5 (2026-11-26)

- Workspace effect scans can opt into reusing verified digests for stable files; the switch is off by default.
- Completion and delivery reuse verified start-workspace bytes to avoid duplicate reads while retaining live-file checks.
- Optional figure comparison guidance adds a bundled caption skill that writes a source-backed comparison sentence before renderer choice; it remains off by default.
- Suppressing a repeated file listing now lets the run continue and reports the refusal to post-tool hooks exactly once.
- With `STATEFRAME_SCHEDULE_WITNESS=on`, `--in-place` preserves pre-existing files under `.test-tmp/` when the verified candidate omits them.
- `STATEFRAME_EXAMPLE_SLOTS=on` can show one annotated copy of a task example when the brief explicitly identifies a runtime input occurrence and the request has room.
- Tests: the parallel-off parity check now compares result structure instead of wall-clock seconds, and load-sensitive worker and replay fixtures wait for observed readiness instead of fixed delays.
- Fix: when a repeated search is suppressed after history was trimmed or summarized, the engine now cuts only at whole tool exchanges. The next request keeps every executed sibling result and an explicit refusal for the suppressed call, instead of declaring calls with no results.
- With `STATEFRAME_COMPACT_BATCH_CHECK_RECEIPTS=on`, native batch receipts shorten repeated test failure output to leave room for the tool menu in the next request.

## 0.10.4 (2026-11-26)

- Set `STATEFRAME_EXCEPTION_CAUSE_EXCERPT=on` to recover hidden Python direct causes and their repository locations in failed whole-command replies within the existing output budget.
- Opt in with `STATEFRAME_REPORT_CHRONOLOGY=on` to show an out-of-order bug report alongside a chronology of exact quotes, with unsupported transitions marked unknown. Temporal cues inside quoted logs, including guillemets, cannot establish report order. Source reads take precedence over the panel under tight request budgets.
- Opt-in `STATEFRAME_REPORT_DENOMINATORS=on` gives report writers source-bound CSV counts with the numerator, observed denominator, eligible population, and exclusion reasons together. Declare one line in the task, for example `Report denominators: {"path":"input/tickets.csv","unit_key":"id","cohort_field":"team","eligibility":{"field":"scope","equals":"eligible"},"outcome":{"field":"status","equals":"open"},"missing_values":["","unreviewed"]}`. Comparisons use exact CSV strings. Missing definitions leave dependent counts unknown.
- Add opt-in `STATEFRAME_R200_F060_READ_ONLY_VIEW=on` for a read-only Markdown opener view with source lines and a file digest; handle month abbreviations and tables conservatively, and report capped omissions.

## 0.10.3 (2026-11-25)

- Fixed automatic probe cleanup under host load. The supervisor waits for SIGKILL and reaping to make progress, rechecks ownership after reparenting, and still fails when a descendant survives or cannot be attributed.

## 0.10.2 (2026-11-25)

- Fix: resuming after a recovery no longer loses action-result progress or the record of trimmed history, so a recovered run keeps counting work it already did.
- Tests: the parallel-off parity check now normalizes run-specific event and manifest ids, so it passes, while integrity digests are still compared exactly.

## 0.10.1 (2026-11-25)

- Fix: a subframe workspace run directory created under a 0002 umask is no longer left group- or world-writable. StateFrame now refuses to prepare a worker in a run directory it does not own or cannot open without following symlinks.
- Tests: the readiness fixtures read the full ready line even when it arrives in fragments, and keep socket paths short enough for the AF_UNIX limit.

## 0.10.0 (2026-11-25)

- Tests: the parallel-off parity check now compares result structure instead of wall-clock seconds, and load-sensitive worker and replay fixtures wait for observed readiness instead of fixed delays.
- Fix: when a repeated search is suppressed after history was trimmed or summarized, the engine now cuts only at whole tool exchanges. The next request keeps every executed sibling result and an explicit refusal for the suppressed call, instead of declaring calls with no results.

## 0.9.9 (2026-11-24)

- Tests: provider rate-limit tests no longer inherit a leaked parent meter from earlier tests in the same worker.

## 0.9.8 (2026-11-24)

- Note for 0.9.7: the new tool-call reply parser no longer accepts an uppercase `NAME` attribute.
- Fixed: provider HTTP 429 responses retry the same sealed request after `Retry-After` and the existing backoff, while typed quota errors remain terminal.

## 0.9.7 (2026-11-24)

- Fixed: a run no longer ends when a planned source file changes more than once while a request is being prepared; it stops only when the same source revisions are reported twice in a row.
- Replaced the DSML tool-call reply parser with a new linear-time implementation.

## 0.9.6 (2026-11-24)

- Docs: container mode is opt-in and for trusted repositories only; the container guide lists what was run.
- Fixed: passing checks on captured candidates with no changed files now use an explicit no-change result label, and `summary.json` records `no_change`.

## 0.9.5 (2026-11-24)

- Fixed: a run continues after the host stopped a check, when the stop and its cleanup are proven. The check stays unresolved and still blocks done. A check that may still be running never settles.
- Final provider transport outcomes use only matching request evidence, retain the terminal error when journal evidence is unavailable, and preserve existing engine-error, cancellation and timeout precedence.

## 0.9.4 (2026-11-24)

- Linux: a `--test-cmd` that starts with `npm`, `npx`, `pnpm` or `yarn` works from a Node installation in the home directory; only that installation is mounted, read-only, and the run records it.
- A test command whose program the check sandbox cannot see is refused before the repository is copied, and the message suggests a system-wide install or the absolute path.
- Memory: the engine keeps digests of the start files and reads a body from the run's start copy only when a changed file needs it; tree revisions hash files in blocks.
- Fixed: the engine waits for and reaps its last checkpoint writer before it exits, and a save whose cleanup fails keeps its original error; leftover temporary trees of an earlier save are removed by the next one.
- Fixed: the checkpoint writer's inactivity timer restarts after each finished unit of work, so a long save that is making progress is no longer ended; a launcher that blocks the timer signal, a group stop during the fork and a broken stderr no longer change its result.

## 0.9.3 (2026-11-24)

- Fixed: a check the host stopped is shown as unresolved with a `CHECK_STOPPED:<cause>` reason instead of as a failure; it continues to block done. A real failure of another check stays visible.
- Fixed: checks that run Node no longer stop at startup on hosts without a writable memory cgroup. The resident-memory budget is unchanged and still enforced.
- `stateframe contract --json` prints commands, flags, exit codes and output files as one versioned document.

## 0.9.2 (2026-11-24)

- Added missing licence notices for adapted code in repo_intel_core.

## 0.9.1 (2026-11-24)

- Completion recovery retries after source, result, evidence, or obligation progress and records a digest proof before refusing an unchanged retry; progress baselines survive resume.
- Completion progress proofs now persist as per-reason deltas in existing journal state rows.
- Recovery-result bookkeeping persists without advancing the public decision version, preserving request projections before the next recovery dispatch.
- Failed-check diagnostics advance recovery only when the observed failure set strictly shrinks; prior journal proofs remain recognized during migration.
- Fixed: non-test receipt intent and done-row oracle claims no longer change oracle obligation state.
- Explicit task targets and edit paths can select common language and configuration-as-code files without changing default row contents.
- Fixed: stopped-check measurements no longer change model-facing check references; stop cause and resource remain part of check identity.
- Add opt-in `--container-is-sandbox` for trusted repositories, off by default. The container guide covers required shell levels, Docker limits, persistence, and remaining limits.
- The first checkpoint of a large repository writes new files in parallel; each file is still flushed before it is renamed into place.

## 0.9.0 (2026-11-24)

- Optional OTLP trace export for finished runs (off by default).

## 0.8.36 (2026-11-24)

- Workspace scans, undo of refused changes and test evidence read files over 16 MiB in blocks; such a file no longer ends a run.
- Startup now probes reflink support, falls back to streamed copies, keeps and hashes files over 1 MiB outside task text, and records any remaining skipped paths with reasons.
- Repository start copies, including empty repositories, no longer refuse eligible trees by file count or aggregate bytes; a start whose copies do not fit, or would leave a large repository less than the free-space reserve (1 to 20 GiB), stops before copying with needed and free bytes, and partial copies are removed on ENOSPC or EDQUOT.
- Workspace effect, checkout, and unit-gate source scans no longer stop at entry-count or aggregate-byte thresholds.
- Large shell-effect batches reuse one stable post-change binding, and a saturated retained-source archive records its existing capacity diagnostic once while the run continues.
- Fixed: with the green-check site nudge on, a capped site scan is not treated as complete, and an empty one counts only for the current revision.
- Fixed: oversized work-record summaries retain open goals and steps within the render cap and count omitted work.
- Fixed: resume keeps the original turn limit after a run stopped early and asks for a larger limit only when the recorded attempt exhausted it. A run that stopped early now refuses a changed `--max-turns`, including a larger one; start a fresh run to use a different limit.
- Fixed: the check-state line shown to a subframe uses the subframe term.
- Fixed: fan-out continuation prose and parser diagnostics call units subframes; recorded fields and readback decisions stay unchanged.
- Fixed: large-workspace call-site census reuses byte-bounded revision facts and avoids reparsing cataloged source within a request.

## 0.8.35 (2026-11-24)

- Changed: the normalized public test verdict row is written to the journal when the verdict or its binding changes, and again after a checkpoint or resume, instead of on every check.
- Fixed: a provider reply of HTTP 400, 401, 403 or 404 that ends a run is reported as a provider error with its status instead of a request-seal failure.
- Tokenizer checks send provider credentials only to the provider's own address.
- Docs: which key a role or a resume uses when only its endpoint is changed.
- Test interpreter fallback checks `python` after `python3` is unavailable or StateFrame-owned, searches PATH entries in order including empty entries, resolves each candidate's parent while preserving the executable symlink, and reuses the recorded choice on resume. If that fallback reports Python 2, StateFrame asks the user to choose Python 3; a failed version query leaves existing validation in control.
- Catalog: avoid repeated receipt copies during adaptation and coalescing, and skip the intermediate public tree for JSON-native canonical values with an iterative depth check.
- Runtime: catalog receipt projection snapshots rows during stream iteration, preserving reused-sequence payloads and separating diagnostic unknown notes while avoiding a separate collection copy pass.
- Secret scanning compiles registered byte literals once per scanner, avoiding repeated Python-level secret iteration while preserving streaming tails and hex checks.
- Fixed: resume checks recorded checkpoint file digests and falls back when a file is damaged; saves verify a stored object before reusing it.
- With truthful read panels enabled, live requests identify deferred source ranges and label stale evidence with the reason it was excluded.
- Fixed: finished commands with identical launch settings no longer keep one full copy each in the command supervisor.
- Fixed: automatic idle prompt-cache pins now use separate per-run locks, so concurrent runs spread across reported idle slots without blocking subframe warm handoffs.
- Read tool: refuse non-regular files without blocking, withhold NUL-containing files, and show invalid UTF-8 bytes as explicit escapes.
- Read tool: precheck file types, withhold NUL content, and preserve replacement-decoded paging with a bounded invalid UTF-8 note.
- Read tools: withhold binary and non-regular reads as typed refusals, preserve replacement-decoded paging, and keep the invalid UTF-8 note outside page and admission budgets.
- Fixed: lone surrogates in provider replies are replaced before response recording on live and replayed sends; other response bytes are unchanged.
- Requirement parsing no longer stalls on a long task line when the text never says "is valid" or "are valid". Text that contains the phrase is parsed as before.
- Checkpoint saving no longer turns off after three failed saves. It tries again only after a new model send, because a retry at the same send could evict the checkpoint resume needs. It keeps repeated-failure warnings visible to the host, and propagates marked stops through object-backed capture after cleanup.
- Function indexing collects file facts and nested function words in one syntax-tree walk instead of one walk per function; results and order are unchanged.
- Fixed: a report of past edits in a task no longer narrows which files the task may change.
- Fixed: parallel run preparation accepts supported timing and fanout continuation profile settings.
- Add profile-only `STATEFRAME_PIN_DEDUP=on` (default off): leaves out evidence-pin text that the same request already carries in the task or the authority block.
- Tests: journal tests no longer fail when an earlier test left a warning in the worker.
- Fixed final source delivery checks for requests whose required source is carried by certified read pages.
- In-place promotion stages all new files before rechecking destinations and parents before the first replacement; a staging-time conflict writes no destination, while a later conflict reports the paths already applied. Verified deletions follow the same file exclusions as the checks.
- Chat and `inspect` say when problem diagnostics are incomplete.
- Fix: unquoted symbol-name matches remain candidates; exact quoted or backticked names, matching file paths and traceback frames ground symbol claims. Intake still proceeds when there is one candidate.

## 0.8.34 (2026-11-24)

- Fixed: provider liveness now renews when a child reports new cumulative response bytes; repeated or replaced output does not extend the wait.
- Schema 2 withholds a well-formed tool batch from its first cross-route call onward; malformed batches keep the base unsplit behavior, and schema 1 stays unchanged.
- Fixed: routed-model tokenizer conflicts are refused early when the tokenizer URL comes from the profile or per-run environment; token selection is unchanged.
- Cargo and Go test receipts are read across all targets and packages, including quiet and uncaptured output.
- Continuation journal appends recover only from proven zero-byte write errors; uncertain writes and fsync failures remain poisoned.
- Fixed: problems summaries preserve read failures as unknown and report persisted reason-log self-errors without changing cause counts or run outcome.
- Missing or late tool results are settled as typed unknown outcomes beside their calls, so incomplete action groups do not block the next frame request.
- The idle governor now treats new read ranges, source revisions, and paged search results as fresh evidence. Cursor offsets and display headers alone do not make a repeated search page novel; unchanged evidence still follows the existing warning and refusal policy.
- Directory reads now use the returned entry page as evidence, so new listings are admitted and repeated unchanged listings still reach the warning and refusal policy.
- Reads explicitly absent from the current request are admitted as recovery before novelty accounting, so they remain uncounted while visible repeats still follow the budget.
- --yolo on run, chat and resume authorizes unrestricted host shell access from the command line only; explicit shell flags win.
- Security: resuming a run that recorded host execution requires the resume command to repeat `--shell unrestricted --shell-sandbox off`.
- Fixed: Linux check and mutation sandboxes can read the same public CA trust roots as shell commands, bound read-only; no broader `/etc` mounts or network changes.
- Fixed: class-scoped edits now map LF, CRLF, and CR positions to Python AST lines, with unexpected span errors returned as typed refusals.
- Improved: large-file literal searches check query bytes before UTF-8 decoding, while preserving non-text evidence and complete matching lines.
- Fixed: search rows label names with undecodable filesystem bytes using a display-only path; valid names retain their existing bytes and page digests remain stable.
- Fixed: paths beginning with `//undecodable-name/` are display-only across read, text edit, delete, search and listing resolution.
- Fixed: directory and repository layout pages use search's display-only labels for names with undecodable filesystem bytes.
- Fixed: repository and unit-policy regex searches report timed-out lines as undecided and continue searching later lines and files, until slow lines have used 30 s of CPU in one call, after which the remaining lines and files are reported as not searched; the guard arms only when SIGVTALRM is SIG_DFL and the virtual CPU timer is free, then drains pending ticks before restoring SIG_DFL. Literal and path searches remain unguarded.
- Fixed: a search that could not cover every file no longer leaves an unresolved effect that ends the run.

## 0.8.33 (2026-11-24)

- Provider credentials are not sent to a redirected address: cross-origin provider redirects are refused. This includes an `http://` provider that redirects to `https://`: set the final `https://` URL.

## 0.8.32 (2026-11-24)

- Security: a refused checkpoint save no longer leaves copies of run files, such as a new home key found in the run directory, in the checkpoint store. A checkpoint object folder that is a symlink is refused.

## 0.8.31 (2026-11-24)

- Fixed: final source-delivery revalidation retains certified capture witnesses bound to the request, source plan, source bytes, and certificate.
- Fixed: schema-2 route comparison includes effective timeout, context capacity, tokenizer endpoint and remote-connection policy. The behavior stays off by default; schema 1 keeps its existing provider requests and journal records.
- Tests: pin schema-2 route identity to the active route's tokenizer even when `LLAMA_CPP_TOKENIZE_URL` is set.
- Fixed: large source trees use much less memory. The parse-tree cache is bounded by measured memory instead of source size, claim locations are stored compactly, and finding a Python definition line no longer compiles a pattern per definition.
- Tests: the scoped parallel resume test uses the suite's scaled waits.
- Fixed: resume now recognizes an archive interrupted after its spec copy and completes moving the attempt evidence into that archive.
- Fixed: class-scoped edit normalization preserves whitespace-only lines inside multiline string literals while dedenting source code.
- Function indexing builds file and function facts from one parse per file, uses module-name import lookup, and stores slotted function records.
- Fixed: repository search opens directories and files through descriptors from the workspace root without following links, on every search path; where that is not possible it reports an incomplete search.
- Invalid optional engine settings now resolve visibly to compatible defaults and are saved for replay.
- Fixed: functions and classes in a probe can use names and imports defined in the same probe. Earlier they failed with a name error.
- New opt-in `STATEFRAME_REQUIRED_TEST_LEDGER=on` (off by default): when the task's own pytest check passed tests before the change and a later complete run of that check no longer passes them, the summary lists the missing or failed test ids. Incomplete runs are reported as unknown, with a reason. Nothing is refused or stopped. The ledger is advisory: pytest runs repository code in the same process.
- Fixed: twelve handlers that dropped errors now log a warning; results and requests are unchanged.
- Docs: the architecture notes and `--edit` help match the resume, replay and scope rules.
- Tests: refresh stale journal inventory, receipt parity and release-pin expectations.

## 0.8.30 (2026-11-23)

- macOS: startup probes and subframe workers no longer stop because another user's process cannot be inspected (0.7.0 to 0.8.29).

## 0.8.29 (2026-11-23)

- Tests: the time-namespace provider test is Linux only in the platform list, and journal parity ignores earlier warnings.
- Docs: scope fallback, checkpoint disk use, resume conditions, slot sizing and sample counts agree across the guides.
- Fixed: hook trust additions commit only after a flushed review and final digest recheck; concurrent additions are serialized.
- Fixed: witness replay reports span-facts provider failures as typed unavailable evidence, keeps candidates alive, and logs one degrade reason.

## 0.8.28 (2026-11-23)

- In-place promotion freezes the verified path set and digests after checks, then applies that set and those bytes or records an apply error. Verified deletions follow the same file exclusions as the checks.
- Fixed scoped parallel delivery with test protection off. Workers retain the task file scope, unchanged sealed context is accepted, and the host refuses outside changes in the seal, retry workcopy, or final promotion set.

## 0.8.27 (2026-11-23)

- Fixed: retrying an interrupted chat `/apply` resumes from paths already published in an earlier attempt; damaged retry metadata is ignored with a notice.
- Endpoint probe JSON is limited to 4 MiB by default; `STATEFRAME_ENDPOINT_MAX_JSON_BYTES` sets another positive byte limit. An oversized optional `/slots` reply is ignored with one warning, while an invalid setting is reported at startup.
- Fixed: the capability report names grammar parsers that fail to load instead of dropping them.
- Tests: the license files, inventories and asset provenance of built artifacts are checked.
- Tests: strict provider mock subframes use their own home.
- Docs: two public switches are documented, and a test checks that every public switch is.

## 0.8.26 (2026-11-23)

- Removed resource-release statements from the suggested edit menus: they could add a close or release call where one is not wanted.
- Fixed: malformed terminal metadata now behaves like a missing terminal when deciding whether to offer resume.
- Fixed: no resume hint is printed for a run whose engine result was submitted, including one refused for a missing sealed artifact; resume refuses such runs.
- Fixed: runs with a reasoning effort set on the strict OpenAI dialect no longer stop before the first request. The working-set body is now priced and certified with the effort that is actually sent.
- An applied `file_create` receipt now counts as a product change at `done` if it still names a regular product file that the current edit policy admits.
- Tests: checkpoint publication is checked at each crash point in a fresh process, including rename, fsync and index order.
- Tests/docs: cover Linux per-check loopback isolation, including host and cross-check boundaries, and document that macOS checks deny network access.
- Tests: watchdog signal authority covers direct kills, permission errors and a missing process.
- Tests: source subprocess helpers set an explicit import environment.
- Tests: interrupt escalation and the shared parent comparison are checked against real processes and cached versus uncached bytes.
- Tests: the sparse proposal check counts workspace file opens, reads and copies instead of elapsed time.

## 0.8.25 (2026-11-23)

- Tests: the retired-name, parity-baseline and release-matrix guards check the current sources again.
- Fixed: startup provider probes wait out HTTP 503 and 429 answers on a longer schedule, with one waiting line; every other failure keeps the short schedule.
- Tests: three parity cases joined the release matrix, and the list of parity tests outside it is current.

## 0.8.24 (2026-11-23)

- Within one request build, an unchanged layout row is no longer split and restored again. Request bytes are unchanged.
- Fixed: resume no longer stops when old checkpoint data of an archived attempt cannot be removed; the data stays and a later resume tries again.
- Path-resolution failures while adding optional current-file context now preserve the original edit rejection and report typed unavailable context.
- Faster edits: edit spans are computed within a fixed work limit. Larger replacements report one span marked coarse; pure insertions and deletions stay exact at any size. Every edit still rebuilds the file byte for byte, but the reported hunks and proof values can differ from earlier releases.
- Request measurement now reports when a persistent identity key cannot be loaded or published and a process-local identity is used; diagnostics omit paths and error messages, skip the immediate journal row, and may count the fallback in the run-end summary.
- A failed opt-in terminal vitals write now emits a sanitized host-local diagnostic without retrying or changing the run outcome.
- Fixed: a run no longer stops when the file behind the open edit site was deleted or can no longer be read. The site is marked unverifiable and the next request is built.

## 0.8.23 (2026-11-23)

- Fixed: checkpoint failure warnings match the background write that failed and name reviewed exception classes without exposing exception messages. Background checkpoint outcome rows carry a step, a journal position and the writer's process id. Limits are listed in KNOWN_LIMITATIONS.
- Fixed: with model routes configured, a `LLAMA_CPP_TOKENIZE_URL` that conflicts with a routed model is refused before any server is contacted. Earlier, probe requests were sent first. The refusal itself is unchanged.
- Call-site census structures are reused while the source revision is unchanged, so repeated turns reread less source.
- Fixed: pruning old checkpoints stopped early when the run also stored environment objects, so pool files that no kept checkpoint needed stayed on disk.

## 0.8.22 (2026-11-23)

- Fixed: a failed install can be run again. Each attempt uses its own private environment, an unfinished one from an earlier release is moved aside instead of deleted, and any other existing environment is left alone and refused.
- Security: the pinned pytest is 9.0.3 for online and offline installs, which fixes CVE-2025-71176.
- Added: JavaScript-only projects whose package test script runs `node --test` directly now get that command as their check, and its counts are read before anything is called verified.
- Fixed: ticket sentences no longer split inside dotted names such as file names, and closing quotes stay with their sentence.
- Searching a repository with very many matches keeps only the requested page in memory. Results, totals and paging are unchanged.
- Fixed: submitted delivery refusals no longer suggest continuation when resumption rejects the submitted result.
- Fixed: "by editing only FILE" and "only editing FILE" now limit edits to that file, as "only edit FILE" already did.

## 0.8.21 (2026-11-23)

- Schema metering falls back to recorded estimates when the tokenizer is unavailable. Aggregate schema counts are advisory for tools already admitted.
- Cancellation of startup schema metering propagates to the caller.
- Fixed: unserved forced calls to the scripted endpoint no longer consume pending script steps.
- A clipped read that contains only blank lines can be reopened when its revision, line range and bytes still match, instead of ending the run with a frame error.
- Docs: `STATEFRAME_SEND1_WAVE4` is described without a speed claim. In our paired measurements the first model request and the whole run were not shown to be faster with it on; it remains off by default.
- Fixed: when a user message ended with text identical to a host status line, that text was removed from the request. Only host-written rows are now changed.
- Fixed false retries: a repeated answer is retried only when generation hits its token limit and ends with no new content.

## 0.8.20 (2026-11-23)

- Tests: the process-signal guard lists the check watchdog's existence probe, and the release parity test's fixed clock covers the current engine entry point.

## 0.8.19 (2026-11-23)

- Fixed: with the opt-in `STATEFRAME_SEND1_WAVE4=on` (off by default), a repository directory that could not be read, or that disappeared during the startup copy, was left out of the workspace without an error. The run is now refused with the same message as with the switch off.

## 0.8.18 (2026-11-22)

- Tests: the grep audit runs again with the real indexed-search setting and checks both rendering routes.

## 0.8.17 (2026-11-22)

- Tests: the startup journal parity check is no longer affected by problems logged by earlier tests.

## 0.8.16 (2026-11-22)

- A submitted run whose stored result is missing is now refused with exit code 2 and leaves the repository unchanged. It was previously reported as submitted.

## 0.8.15 (2026-11-20)

- Set `STATEFRAME_SEND1_WAVE4=on` to speed up the first model request by reusing verified startup work and deferring cache writes until the request is sealed. The switch defaults to off.

## 0.8.14 (2026-11-20)

- Tests: required pinned-tree parity gates now fail clearly when a gate copy lacks the pinned commit or Git.

## 0.8.13 (2026-11-20)

- Tests: the retention replay case uses a neutral test command.

## 0.8.12 (2026-11-20)

- Fixed: with indexed grep symbols off, a full launch again records the deferred symbol status at startup, so parallel-off requests and their trace-derived event ids match earlier releases. Tests: `tests/test_parallel_worker_prep.py`, `tests/test_parallel_worker_prep_digest_guard.py`.

## 0.8.11 (2026-11-20)

- Changed: premortem.discover_rule_ids takes rules_path (renamed parameter); internal path names removed from shipped code and docs; behaviour is unchanged.

## 0.8.10 (2026-11-20)

- Changed: the default namespace base name in static analysis is now sample_test_f2.

## 0.8.9 (2026-11-20)

- Changed: the repository intelligence package is now named repo_intel_core; behaviour is unchanged.

## 0.8.8 (2026-11-20)

### Fixed
- Pin `stable_tool_head` and `final_cache_layout` in checkpoint and mutation parity comparisons and distinguish synthetic read-receipt helpers from comparison runners.
- The long-task continuation test no longer depends on an unknown environment setting. A regression test verifies that an unknown setting is refused at startup with a recorded refusal, before any continuation transition or model request.

## 0.8.7 (2026-11-20)

- Set `STATEFRAME_BACKGROUND_REPOSITORY_ANALYSIS` to `"on"` in a run profile to build repository dependencies, claim grounding, and call-site indexes in the background after the first model request is sealed. Later requests can proceed while the builds run, and resume reuses the facts recorded for each request. The switch defaults to off.

## 0.8.6 (2026-11-20)

- Journal observer failures beyond the detail limit now leave a durable summary with the exact omitted count and affected sequence range, including during batched writes.
- Startup tool schema metering now uses the tokenizer transport cap as a single deadline. If it expires, StateFrame records and reuses the same token estimates on replay.

## 0.8.5 (2026-11-20)

- Parallel validation normalizes the documented legacy `outcome` field before schema checks; the advertised schema and shipped example use canonical `goal` fields.

## 0.8.4 (2026-11-20)

- Opt-in workspace objects (`STATEFRAME_WORKSPACE_OBJECTS=on`, default off): reliability fixes for subframe workers, unsandboxed shells, registry permissions and finished-run cleanup.

## 0.8.3 (2026-11-20)

- Tests: fail-loud triage tests use neutral fixture names.
### Fixed
- The installed-wheel isolation test now keeps its virtual environment outside the source checkout when pytest uses an in-tree temporary directory.

## 0.8.2 (2026-11-19)

- Add `STATEFRAME_PROMPT_CACHE_UNPINNED=on` to let llama.cpp select each request's slot while retaining `cache_prompt:true`; the default preserves pinned request bytes.
- Allow profiles to prelist the run's tool schemas from minimal launch while keeping first-turn dispatch limited to navigation and dynamic guidance in request messages.
- With `STATEFRAME_WORKING_SET_STABLE_FIRST=on`, the working-set allocator prefers a certified layout that places current source windows before changing typed state and authority.

## 0.8.1 (2026-11-19)

- Fixed: offline installs now include the syntax-aware repo map by default; `--no-repomap` skips it.

## 0.8.0 (2026-11-19)

- Startup reaches the first model request sooner, especially in large repositories. StateFrame postpones optional repository-wide analysis until it is needed and reuses validated startup results.
- Later turns avoid repeating unchanged file checks and shell-environment scans. Repeated exact token counts can also be reused when caching is enabled.
- New shell controls make optional storage and turn optimizations configurable. `STATEFRAME_WORKSPACE_OBJECTS=on` enables object-backed workspace snapshots; it is off by default.
- `STATEFRAME_EXACT_TOKEN_COUNT_CACHE=on` reuses successful token counts for identical text and tokenizer settings. `STATEFRAME_SHELL_ENV_IDENTITY_EPOCH=off` forces a fresh shell-environment check on every command.
- `STATEFRAME_TURN_REPO_INTEL=on` reuses verified repository symbol data. `STATEFRAME_TURN_INDEXED_READS=on` enables indexed file and symbol lookups, and `STATEFRAME_TURN_MINIMAL_LAUNCH=on` defers optional analysis while the first read-only request is prepared.
- `STATEFRAME_TURN_GENERATION_OVERLAP=on` performs eligible preparation while the model is responding. `STATEFRAME_TURN_PANELS=on` reuses verified request sections across turns.
- `STATEFRAME_TURN_ATOMIC_PUBLICATION=on`, `STATEFRAME_TURN_BOUNDED_QUALIFICATION=on`, and `STATEFRAME_TURN_DELIVERY_PROOFS=on` enable safer journal and checkpoint publication, reuse of unchanged request checks, and reuse of current delivery evidence.
- `STATEFRAME_TURN_TIMING=on` records engine work and timing measurements to help explain slow runs.
- Object-backed checkpoints and workspace captures now preserve changed files across save, restore, and final result collection. Unclear file restrictions also produce a warning instead of silently narrowing the editable files.

## 0.7.86 (2026-11-19)

- Fixed: offline installs now include every required dependency, so schema validation is active.

## 0.7.85 (2026-11-19)

- Tests: the protocol parity (K1, K5) and fail-loud (t8) guards now locate engine sites by enclosing function and construct instead of line number, so unrelated edits that shift lines no longer turn them red; a removed or new unreviewed site still fails.

## 0.7.84 (2026-11-19)

- Test guard: the kill-barrier allowlist now covers the resolver shutdown test's teardown `child.kill()`, which only runs if the synthetic interpreter failed to exit. The release gates no longer need an override for it.

## 0.7.83 (2026-11-19)

- Parent-wide requirements now reach every child task and remain available in typed scope.
- Subframes can receive bounded, quoted interface behavior notes while preserving the default request bytes.
- Closed subframe diagnostics can show source-backed visible assertions while withholding hidden content and runtime values.
- Ticket sentence splitting preserves dotted names, URLs, abbreviations, and closing punctuation across seed and alignment.
- Verification reuse checks open blockers and advisories against the selected requirement.
- Unit dependency admission treats dynamic imports conservatively so coupled work is not admitted as independent.
- Static planning creates a unit for an explicitly requested function with an empty body and leaves missing targets unplanned.
- Seed occurrence identity, structural labels, overflow reporting, and shared sentence boundaries require a new default-off switch. With it off, shipped seed, alignment, and request bytes remain unchanged.

## 0.7.82 (2026-11-19)

- Task brief requirements remain actionable when labels appear in mixed instruction text, and coverage retains exact ownership and occurrence origins.
- Metadata parsing now tracks quote and boundary state in one pass, so large briefs avoid repeated prefix scans.
- Requirement extraction and work-step generation cap retained occurrences and add an open overflow record when additional occurrences remain.
- Seed occurrence identity, structural labels, and overflow reporting require a new default-off switch, preserving shipped-profile request bytes.

## 0.7.81 (2026-11-19)

- Fixed: the runner now forwards the documented `STATEFRAME_QGATES=on` shell setting so the engine can enable its typed question gates.
- Fixed: the protocol edit tools (edit_source, rewrite_source) now count as edits in every edit-detection list and engine guard that named edit tools; offered menus and request bytes are unchanged.

## 0.7.80 (2026-11-19)

- Fixed (subframes, kept edits): the parent now keeps a stopped subframe's capture when any file differs from the bytes it started from or a file was deleted. Before, only a change to the capture's single target file counted, so an edit to another owned file (a test file, say) was not kept. A capture cut short by a killed worker falls back to the previous one, captures past 9999 order numerically, a subframe whose submission was not accepted is kept too, and a failure while keeping or journaling a capture can no longer end the call. The `parallel_unit_salvaged` entry now lists changed files only (at most 64, with `files_total`) and names an error by type, without host paths.
- Added (subframes, opt-in): a salvage-adopt switch (off by default) lets the parent offer the kept edits of a subframe that stopped without submitting (for example `HARNESS_CONTRACT` after an edit) to the ordinary commit path. The parent builds a proposal from the preserved capture and the subframe's start snapshot and runs the same gates as a submitted proposal (`STALE_BASE`, ownership, contracts, the composition check rerun by the parent, then the final check); nothing is bypassed. The parent's tool reply gains one `Subframe <id> salvage:` line with why the subframe stopped, the files, the verdict, and the capture's path and SHA-256, and the verdict is written to `parallel/<call>/salvage/<subframe>.adoption.json`. The default is `off`, which leaves request bytes, outcomes, and records unchanged. See `docs/guide/subframes.md`.
- Fixed (subframes, ledger pins): the allocation validator applies the fit's pin rules to the host-projected action ledger before comparing it with the fitted frame: an exact range pin for a superseded revision is dropped, and a pin whose bytes the request already delivers becomes `range_delivery=same_request`. No other ledger field is relaxed. These pin rules apply only with the working-set allocator on; with the allocator off the fitted frame keeps the host's pins, and the validator compares the ledger unchanged as it did before (applying the rules there replanned an unpressured subframe whose pinned range was also delivered by a source carrier). Tests: `tests/test_ledger_pin_delivery.py`, `tests/test_subframe_postedit_ledger_projection.py`.
- Fixed: subframe allocation compares open-site identity on authority fields only, so an inline site and the same bytes carried as a byte-verified `source_ref` are one site (no more `unit-scoped allocation inventory differs from host authority` replan loop); whole-file prune keys in `read_facts` (`content_sha256`, `lines`) are left out of the comparison only for a path whose current-revision whole-file source window is on the wire and only where one side no longer carries the key, and are compared everywhere else; the covered-page retirement only applies under an active unit policy.
- Fixed: a subframe child running the working-set allocator no longer loops on `scoped allocation frame differs from its unit authority (fields=['read_facts'])` after its first read; per-request read delivery metadata (`body_delivery`, receipts and their revision scope) is wire-owned and excluded from that comparison. `content_sha256` and `lines` are excluded only where a current-revision whole-file source window for the path replaced them on one side; a read fact that differs in either without such a window still replans, and every other read_facts field stays strict. Tests: `tests/test_frame_allocation_read_fact_authority.py`.
- Fixed (subframes, allocator on): an edit refused by the sent-wire edit gate no longer raises when the request capture is missing; the refusal is journaled with an empty request id. The working-set renderer and windows planner no longer call a unit policy that has no callable `active()`, and the FILE floor prices the same pages the allocator emits. The edit gate covers a subframe's owned files; files it creates (`creates` paths) stay outside the gate, since the subframe wrote their bytes and its edit tools need exact current text. Tests: `tests/test_fu070_edit_gate_sent_wire.py`, `tests/test_fu070_floor_bytes.py`.
- Check execution numbers now come from the journal execution count, including dedup-suppressed re-records. Resumed runs continue numbering instead of reusing an earlier check id. Receipt enrichment dedup remains off by default.

## 0.7.79 (2026-11-19)

- Fixed shell rollback snapshots to save file contents in one pack and publish the snapshot only after its contents and index are durable. Existing snapshots remain readable.
- Fixed: completion-token totals now require a valid count for every send and preserve measured zero.
- Fixed default pytest discovery to use the path manifest and declared Python encodings; selected checks that cannot be read or decoded now stop with a visible error.
- Fixed runner selection so explicit pytest selectors and configured file patterns keep the pytest runner.
- Fix: work copy creation, change manifests, candidate digests, and test discovery now raise typed path-specific errors when a directory cannot be scanned. Incomplete trees can no longer appear as deletions, empty digests, or missing checks.
- Changed: Python analyzer trees now share a 24 MiB source-byte LRU with a 16,384-entry backstop; the boot symbol registry and coordinated-change validation reuse read-only cached trees. Oversized sources parse without evicting warm entries.
- Python files now share one indexing pass for the call graph, coordinated-change ledger and symbol registry. Fresh runs reuse unchanged file facts from the StateFrame home cache.
- Typed evidence pin on the wire: the pin body neutralizes marker text when built (`kernel_evidence_pin.py`), and the wire check requires the exact typed pin to be the only well-formed `[EVIDENCEPIN]` block, so a stray start marker in task or tool text no longer swallows the real pin (`kernel_completion_owner._wire_pin_is_typed`). Tests: `tests/test_evidence_pin_wire_markers.py`, `tests/test_t4_host_marker_injection.py`.
- Fixed: the resume-event classifier now explicitly rejects `completion_owner_submission_reopened` tail events until replay reconciliation is defined.
- Read admission prices completed sibling results and resident source together. A retried read can deliver a measured prefix of a long line. The allocator can shorten a pageable search at a whole hit and page recoverable source. If paging cannot reduce the floor, the run pauses before the next send with the measured constraint.
- Fixed: offline sandboxed commands can read the system's public CA certificates (never `/etc/ssl/private`). Debian's bundled pip loads them on import, so building a run env failed inside the sandbox on Debian and Ubuntu and checks then ran a bare `python` that does not exist.
- Fixed: share stat-identity file digests between green-lock and workspace binding to avoid re-reading unchanged product files each turn; reject raced hashes and workspace snapshots, recheck timestamp safety, evict failed lookups, independently verify seeded digests, and discard digest observations on clock rollback and checkpoint restore.
- Fixed: probe the optional tree-sitter language pack once per engine interpreter; reuse missing-pack results and send subsequent Python outlines directly to the AST fallback without changing outline output or caching individual grammar failures.
- Fixed: the project test interpreter handoff is no longer described as a shell override. The guide now records CLI selection precedence and explains that `--test-python` selects an alternate project interpreter.
- Fixed: a positive generic runner receipt is labeled as test verification only when test discovery finds files; a command with a positive receipt and no discovered tests remains a check command.
- Fixed: a repeated read-only call suppressed by the host now settles as not applied without granting source credit, so continuation no longer blocks on an unknown effect.
- Fixed: `source_roots` deduplicates roots as they are added and indexes import providers per directory, avoiding repeated provider scans on large workspaces.
- Fixed repository-signal inventories to prune excluded directories before descent and read only the retained 200,000-character source prefix.

## 0.7.78 (2026-11-19)

- Fixed: a task that says "Change no other file" or "Only edit X" now limits the run to the files it names. A task that names a new output file (for example answer.json) starts with that file; an explicit --edit outside the task's files is refused with a clear message; negated, quoted, conditional or URL paths are not treated as allowed files; and every direct write, move and delete is checked against the list. Writes to other files are refused with a REFUSED OUTSIDE_TASK_SCOPE reason the model sees, new files are allowed only when the task names them, and a final result that changes any other file is dropped instead of submitted.

## 0.7.77 (2026-11-19)

- New opt-in switch `STATEFRAME_SHARED_CHECK_CACHE=on` (off by default, so the shipped profile and default runs are unchanged). When on, the check run after each edit and the check run at closure share one proof cache, so a check that already ran on the same snapshot, with the same inputs, is reused (pass or fail) instead of run again.
- Subframe checks: a passing check from a worker is now reused when the host accepts its edit, instead of being re-run. The host and worker now compute the same environment fingerprint, which previously never matched.
- Unit plans (opt-in v2 planner): a gate test that a red test run never reported now counts as failing instead of passing, so the unit no longer advances on an unverified result.
- Fixed: pricing-only route settings now persist separately from inactive wire routes, apply to attributed sends, and report missing attribution as unknown; damaged run specs retain typed diagnostics and mark dependent summary fields unavailable.

## 0.7.76 (2026-11-19)

- Added: exact decimal helpers for the data workspace (`kernel_data_exact.py`): strict plain-decimal parsing, int-only sums and rational means, and a native int64 sum safety bound. Nothing calls them yet.
- Added: the data workspace SQLite catalog (`kernel_data_catalog.py`) with an 18-table STRICT schema, WAL safety gate, process-wide writer lock, and read-only reader. Engine operations do not use the catalog yet.

## 0.7.75 (2026-11-19)

- Timed-out Jedi lookups no longer hold the interpreter open. Engine teardown after completion or cancellation bounds output draining and worker cleanup while preserving the published result.

## 0.7.74 (2026-11-19)

- Fixed: work copies and mutation inputs keep source modules such as `secret_binding.py` while excluding recognized secret files and `.secrets` directories.

## 0.7.73 (2026-11-19)

- Fixed working-set failures by paging oversized complete grep results at whole-hit boundaries, recovering bounded omission ranges for deferred required paths with no selected units, and crediting certified resident read pages in the final source closure proof.

## 0.7.72 (2026-11-18)

- Fixed the bundled example determinism guard to compare request hashes after a completed engine run even if the host refuses candidate delivery.
- Tests: acceptance fixtures that wait for a checkpoint now fail fast with the engine's reason and the child's exit code instead of waiting out the timeout.
- Fixed: a submitted run's result was rejected when untouched binary files (for example .dbf test fixtures) were re-encoded during capture and so looked changed outside the edit scope, which also dropped the run's real edits. Candidates now capture files byte for byte.
- Read admission now explains refused ranges with a resume cursor, admits at least one line whenever feasible, reserves room for a refused continuation across requests, and journals infeasible floors with their violated limits. Default path; no switch.
- Checks now renew a host-observed inactivity watchdog from output, CPU, and process-family progress, including outer helpers and parallel checks; implicit wall and CPU budgets are removed, and no-progress stops retain typed incomplete receipts and cleanup evidence.

## 0.7.71 (2026-11-18)

- Completion routing, tool menus, and provider validation share one parent product comparison per workspace generation, avoiding repeated reads of editable files.
- Tests: the F-B parent identity fixture keeps its exact 43-consumer, one-comparison, 5,000-read budget; elapsed time is diagnostic because filesystem latency and suite load vary.

## 0.7.70 (2026-11-18)

- Fixed: `edit_source` and `rewrite_source` now pass the before-first-product-edit question gate (`STATEFRAME_QGATES=on`). The gate's edit set listed only legacy edit names, so protocol edits skipped it until the gate was answered.
- Fixed: `edit_source` and `rewrite_source` now count as edits for the per-step model route. A reply from the read model that only edits through handles is re-asked of the edit model, as legacy `edit` replies already were. Before, the route gate (`kernel_frame_routes.WRITE`) did not list the protocol tools.
- Fixed: `edit_source` and `rewrite_source` clear the cached binding before dispatch, as legacy edits already did. The pre-dispatch invalidation list named only legacy edit kinds, so a protocol edit could read a binding cached before its write. Tests: `tests/test_protocol_gate_bindcache.py`.
- Fixed: applied `edit_source` and `rewrite_source` edits now count as product edits for completion. They resolve `product_fixed` and `candidate_revision` like `edit`, and a menu offering only protocol edits reports repair available.
- Fixed: protocol edits (`edit_source`, `rewrite_source`) now pass the pytest collection guard that legacy edits already passed. Before, a protocol write could change `pytest.ini`, `sitecustomize.py`, a root plugin module or a test `__init__.py` and skip the refusal.

## 0.7.69 (2026-11-18)

- Fixed: system Python remains available for repository tests when StateFrame itself runs on system Python. Only StateFrame's own virtual environment is excluded from the PATH fallback.

## 0.7.68 (2026-11-18)

- Fixed: completion-token totals now require a valid count for every send and preserve measured zero.
- Fixed default pytest discovery to use the path manifest and declared Python encodings; selected checks that cannot be read or decoded now stop with a visible error.
- Fixed runner selection so explicit pytest selectors and configured file patterns keep the pytest runner.
- Fix: work copy creation, change manifests, candidate digests, and test discovery now raise typed path-specific errors when a directory cannot be scanned. Incomplete trees can no longer appear as deletions, empty digests, or missing checks.

## 0.7.67 (2026-11-18)

- Changed: Python analyzer trees now share a 24 MiB source-byte LRU with a 16,384-entry backstop; the boot symbol registry and coordinated-change validation reuse read-only cached trees. Oversized sources parse without evicting warm entries.
- Python files now share one indexing pass for the call graph, coordinated-change ledger and symbol registry. Fresh runs reuse unchanged file facts from the StateFrame home cache.

## 0.7.66 (2026-11-18)

- Typed evidence pin on the wire: the pin body neutralizes marker text when built (`kernel_evidence_pin.py`), and the wire check requires the exact typed pin to be the only well-formed `[EVIDENCEPIN]` block, so a stray start marker in task or tool text no longer swallows the real pin (`kernel_completion_owner._wire_pin_is_typed`). Tests: `tests/test_evidence_pin_wire_markers.py`, `tests/test_t4_host_marker_injection.py`.
- Fixed: the resume-event classifier now explicitly rejects `completion_owner_submission_reopened` tail events until replay reconciliation is defined.
- Known limitations: corrected the release that first ships the CA trust store fix (0.7.66).

## 0.7.65 (2026-11-18)

- Fixed: offline sandboxed commands can read the system's public CA certificates (never `/etc/ssl/private`). Debian's bundled pip loads them on import, so building a run env failed inside the sandbox on Debian and Ubuntu and checks then ran a bare `python` that does not exist.

## 0.7.64 (2026-11-18)

- Fixed: share stat-identity file digests between green-lock and workspace binding to avoid re-reading unchanged product files each turn; reject raced hashes and workspace snapshots, recheck timestamp safety, evict failed lookups, independently verify seeded digests, and discard digest observations on clock rollback and checkpoint restore.
- Fixed: probe the optional tree-sitter language pack once per engine interpreter; reuse missing-pack results and send subsequent Python outlines directly to the AST fallback without changing outline output or caching individual grammar failures.

## 0.7.63 (2026-11-18)

- Fixed: the project test interpreter handoff is no longer described as a shell override. The guide now records CLI selection precedence and explains that `--test-python` selects an alternate project interpreter.
- Fixed: a positive generic runner receipt is labeled as test verification only when test discovery finds files; a command with a positive receipt and no discovered tests remains a check command.
- Fixed: a repeated read-only call suppressed by the host now settles as not applied without granting source credit, so continuation no longer blocks on an unknown effect.
- Fixed: `source_roots` deduplicates roots as they are added and indexes import providers per directory, avoiding repeated provider scans on large workspaces.
- Fixed repository-signal inventories to prune excluded directories before descent and read only the retained 200,000-character source prefix.

## 0.7.62 (2026-11-18)

- Fixed: `inspect --frame` now shows the full typed state carried by cache-layout requests, including public checks, completion permission and submission state.
- Fixed: replay, pending-send, countdown and inspection readers now retain wire records beyond send 9999 while continuing to read existing run directories.

## 0.7.61 (2026-11-18)

- Fixed: default check discovery now selects pytest only for conventionally named Python test modules, so unrelated files under `tests/` do not hide declared build checks.
- Fixed: large-repository default scope now recognizes root-level task paths and stops for `--target`/`--edit` when no safe editable file can be inferred, instead of granting the full product set.

## 0.7.60 (2026-11-18)

- Parallel subframes: after a verified fan-out the `parallel` tool stays available for the rest of the run. Only the completed plan is retired, so re-dispatching that identical plan is refused while new plans run.

## 0.7.59 (2026-11-18)

- Added a merge core for edits made against a file that changed on disk: an edit now re-locates its span by exact bytes, or merges non-overlapping line changes, and only reports a conflict when both sides changed the same lines. Nothing calls it yet, so current behaviour is unchanged.
- Edit handles now keep the exact bytes the model was shown, so a handle can still report what it was given after its file changes on disk. Edits still refuse on a changed file exactly as before; large whole-file rewrite bases keep only a digest.
- Opt-in `STATEFRAME_COLLAB_DRIFT=on` (default `off`): an edit whose file changed after the model read it is merged onto the current file instead of refused. Unique base bytes re-locate the edit, non-overlapping line changes combine, and only changes to the same lines return `EDIT_CONFLICT` with the base, your version and the current text. `STATEFRAME_STRICT_DRIFT=on` keeps today's refusals even when collab drift is on. Receipts gain `drift=`, `base=`, `current=` and `hunks=` fields.
- With `STATEFRAME_COLLAB_DRIFT=on`, a file page the model is working in (cited or being edited) that changes on disk is now shown at its current bytes with a one-line notice, instead of being dropped. Other changed pages are still dropped, and their notice now says the file changed on disk. A refreshed page that would grow past its original size is still dropped.
- With `STATEFRAME_COLLAB_DRIFT=on` (and `STATEFRAME_STRICT_DRIFT` not `on`), `--in-place` no longer refuses a file you edited while a run was working on it. The run's change is three-way merged onto your current version, using the run's starting copy as the base, and the apply summary says `merged with your edits` for each such file. Overlapping edits to the same lines stop the whole apply with a conflict report listing the lines on both sides, and nothing is written. Deleted, newly created or non-text files still refuse as before.

## 0.7.58 (2026-11-18)

- Fixed: the read budget no longer refuses a read whose requested source never arrived (the source budget or a size limit withheld it), so the model can still obtain that code. Such reads do not count as progress, so a run that only keeps re-reading withheld code still stops as stalled. A different line range of a file already read now counts as new rather than as a repeat.

## 0.7.57 (2026-11-18)

- Fixed: the edit handle map (`STATEFRAME_EDIT_PROTOCOL=handles`) no longer gives handles at the current file revision for text the model read before the file changed on disk. A read receipt that names an older revision now masks that window, so a stale read is not presented as current and an edit against it is refused. Only receipts the engine writes count, so file or model text that quotes a receipt cannot vouch for stale lines.

## 0.7.56 (2026-11-18)

- Turn timing: time that no host phase covered between a response and the next request is now also reported on its own as `unattributed_host_ns`, so it is no longer read as tool execution alone. The existing per-phase fields are unchanged; the new value is part of `tool_execution`.
- Workspace effect capture no longer copies, fsyncs and links a file whose content the run's store already holds; it still checks the live file against the scanned state and verifies the stored copy, so the same changes are caught and the run's stored data is unchanged.
- Timeline: when no selector is set and recall can select, relevant items now come from recall alone, so the timeline no longer loads every candidate event before discarding them. Output order and contents are unchanged.
- Sealing request records lists the run's loose request files once per pass instead of once per record; the sealed pack bytes and the loose-over-sealed precedence are unchanged.
- Faster runs with long receipt histories: reassigning a receipt row to the same content no longer appends a new copy to the history file, so the file stops growing on repeated identical updates. Decoded rows, requests and replies are unchanged.

## 0.7.55 (2026-11-18)

- Fixed: a sealed candidate that changed existing out-of-scope files no longer loses its in-scope edits while still reporting `SUBMITTED`. Retained edits reach the working copy and `final.diff` when possible, and detected dropped paths survive apply failures. The summary reports `DELIVERY_REFUSED` with `CANDIDATE_OUT_OF_SCOPE`, `CHECKS_STALE`, or `CANDIDATE_NOT_DELIVERED`; stale checks stay unaccepted, exit remains 2, `--in-place` is blocked, and the engine terminal is unchanged.

## 0.7.54 (2026-11-18)

- Scope lock: literal deltas pair lines by difflib alignment, never by index. A replace block pairs only when both sides have equal length, and a window over `_DIFF_PAIR_BUDGET` (1 << 20 equal-line pairs) reports no literal deltas, so one inserted line in a large repetitive file no longer yields spurious deltas. Shared helper: `aligned_line_pairs` in `kernel_aha10_honest_loop.py`, used by `typed_literal_changes` and the scope-lock mixed-value fallback. Tests: `tests/test_scope_lock_literal_pairing.py`.

## 0.7.53 (2026-11-18)

- Fixed: grammar capability probes surface installation failures, and unreadable or failed problems logs remain marked unknown in summaries.

## 0.7.52 (2026-11-18)

- Fixed: the no-progress watch no longer treats output that differs only in timestamps, process ids, temp paths, ports or durations as new evidence, so a command stuck repeating the same result is recognised as making no progress.

## 0.7.51 (2026-11-18)

- Fixed: the test-generation oracle keeps candidates whose comparison direction cannot be read, abstains when the original function cannot load, and logs and records base-binding fallbacks in result notes.
- Fixed: corpus fix checks use their package-qualified registry; unreadable index files and oracle, witness, and mirror-check failures now report warnings. Witness evidence records oracle errors without removing survivors. Candidate interrupts stop the run while `SystemExit` remains a typed outcome.

## 0.7.50 (2026-11-18)

- Fixed: when a sealed candidate also changed existing files outside the edit scope, the run dropped every edit and still reported `SUBMITTED` while exiting 2. The in-scope edits are now applied to the working copy and `final.diff` (the out-of-scope changes are still refused, checks stay not run and `--in-place` does not apply), and the summary reports `engine_result: DELIVERY_REFUSED` with a typed `delivery_refusal` (`CANDIDATE_OUT_OF_SCOPE` or `CANDIDATE_NOT_DELIVERED`); the engine's own terminal record is unchanged.

## 0.7.49 (2026-11-18)

- Changed: when a hook's execution capability cannot be built, the refusal now names the probe step that failed and the exception class and symbolic errno, for example `hook execution capability unavailable (PermissionError errno=EACCES at platform_roots)`. The same detail is stored on the hook record as `capability_probe`. Before this, the refusal gave no cause, so an intermittent failure could not be traced. Refusal behavior is unchanged: the hook still refuses and nothing runs. The detail never includes message text or paths.

## 0.7.48 (2026-11-18)

- Fixed: releases 0.7.43 to 0.7.47 changed default-off request bytes. Any run with a check sent an extra empty `sanitized_addopts` key inside the test artifact policy, even with every switch off. This release restores the earlier bytes: the key is written only when it has entries, and a resumed run still restores it. Tests: `tests/test_artifact_policy_addopts_roundtrip.py`; the pinned off-byte tests in `tests/test_working_set_cutover.py`, `tests/test_working_set_stable_wire.py` and `tests/test_working_set_false_claims.py` pass again.

## 0.7.47 (2026-11-18)

- Routing schema 2 (still off by default; set `STATEFRAME_ROUTING_SCHEMA=2` in a custom profile): a resumed run reuses each request's journaled route decision instead of re-deciding it, and a model or endpoint drift on replay is pinned and recorded as `route_drift_pinned`. The `route_decision` record now also names the endpoint (omitted when it carries credentials) and the key's variable name. A read that returns new content resets the router's reads-without-progress count. Fixed: a step carried to another route was refused when that route's model was not one of the router's own endpoints. Tests: `tests/test_routing_v2_replay_decision.py`, `tests/test_routing_v2_read_evidence_producer.py`, `tests/test_route_proposal_engine_e2e.py`, `tests/test_routing_v2_launch_policy_models.py`.

## 0.7.46 (2026-11-18)

- Fixed: a mutation that replaced an existing file no longer gets reverted when the run finishes. The finish applied the model's sealed candidate, which still held the old bytes, over the committed mutation edit (in the workspace, and in the repo with `--in-place`). A committed edit is now kept; if the model also changed that file, the run journals a `mutation_candidate_conflict` row and keeps the mutation's version.
- Fixed: a mutation run that crashes resumes from its newest checkpoint instead of replaying from the first request. The mutation journal is no longer rolled back with the checkpoint, the executor's sandbox is started fresh after a restore, edits committed after the checkpoint are rolled forward, and an interrupted launch is still journaled as interrupted and never rerun.

## 0.7.45 (2026-11-17)

- Fixed: a location-encoded open-site inventory no longer fails its own receipt check on the next request (`FrameFit5Error: location inventory receipt or retrieval route changed`). The delivery-truth pass now leaves encoded inventory rows untouched and checks only the resident frontier. Tests: `tests/test_location_inventory_reencode.py`.

## 0.7.44 (2026-11-17)

- Added: `STATEFRAME_DATA_WORKSPACE` switch (default `off`) and the evidence packet contract in `kernel_data_packet.py`: typed counts, invariants, canonical receipts and byte-budget fitting. Nothing calls it yet, so the switch changes no run.

## 0.7.43 (2026-11-17)

- Fixed: the test artifact policy now saves its replayed pytest addopts (`sanitized_addopts`) and reads them back on reload, so a resumed run rebuilds the same pytest command. Payloads written before this change load with no addopts; a malformed value is ignored.

## 0.7.42 (2026-11-17)

- Fixed: after a parallel fan-out, the continuation now reads the recorded unit results and the owned paths and check selectors that pins need, so repair continuations and pins are no longer dropped. A fan-out whose children all finished but whose parent final check failed now shows FAILED instead of PASS or VERIFIED, and the next step tells the model to resolve the final check rather than finish.
- Fixed: the parallel result now keeps the parent final check's receipt, so the written result and the disposition show what check ran. A subframe whose composition check failed reports that check's status instead of NOT_RUN, and committed work with no check that ran is labeled UNVERIFIED instead of NOT_RUN.

## 0.7.41 (2026-11-17)

- Fixed: after a parallel fan-out, the continuation now reads the recorded unit results and the owned paths and check selectors that pins need, so repair continuations and pins are no longer dropped. A fan-out whose children all finished but whose parent final check failed now shows FAILED instead of PASS or VERIFIED, and the next step tells the model to resolve the final check rather than finish.

## 0.7.40 (2026-11-17)

- Continuation: a source-read detour now keeps its own read range as its completion check. Before, the child inherited the suspended parent's acceptance, so the returned source could be judged against the wrong check.

## 0.7.39 (2026-11-17)

- Checkpoints: a file rewritten with the same size and modification time is now captured instead of reusing the previous snapshot's copy.
- Checkpoints: unchanged files are shared with earlier checkpoints instead of copied, so each checkpoint adds only the bytes that changed. Restored files keep the exact modification time they had when the checkpoint was taken.
- Checkpoints: saves during a run failed in the background writer and never published; per-thread runtime state (the /props probe outcome, fixer trace and usage sinks, prompt-ledger context, and the parallel process-table tick view) is no longer written into checkpoints, and the tick view is rebuilt empty on restore.

## 0.7.38 (2026-11-17)

- Fixed: edit_source and rewrite_source now refuse hook definition and bundled input files, like the other edit tools.

## 0.7.37 (2026-11-17)

- Tests: a subframe's entry point must come from a source it owns

## 0.7.36 (2026-11-17)

- Tests: fail-loud triage batches 3 and 4 for guarded effects, execution policy, test artifact policy, edit, evidence and tool kernel modules, re-pointed to current lines.

## 0.7.35 (2026-11-17)

- Routing schema 2 also applies a route change that only touches settings (temperature, sampling, max tokens, slot, API key): it counts as a route change like a new model or endpoint, and the request that carries a withheld proposal runs on the proposal's target route. Tests: `tests/test_routing_v2_settings_escalation.py`, `tests/test_route_proposal_preservation.py`.

## 0.7.34 (2026-11-17)

- Routing schema 2 also: the plan role keeps the turn while it is only reading; a role change no longer throws away a finished edit or finish proposal (reads in the same batch still run, and the withheld proposal is carried into the next request, marked stale if the code changed); a smaller-context specialist route no longer has to fit the main frame, only its own; token estimates use the exact counter when the endpoint offers one; and an applied edit that tests later reject no longer clears the router's failure memory (only a passing check or a finished task does). Tests: `tests/test_frame_routes_plan_lease.py`, `tests/test_route_proposal_preservation.py`, `tests/test_mr6_route_context_fit.py`, `tests/test_mr6_token_estimate.py`, `tests/test_routing_v2_failure_memory.py`.

## 0.7.33 (2026-11-17)

- Added (off by default, set in a custom profile): `STATEFRAME_ROUTING_SCHEMA` (`1` legacy, the default; `2` unified). With `2`, one route decision per request picks the model, endpoint and credential: a configured static frame route wins over the adaptive router, the router still validates the final request, and the destination cannot change after the request is sealed (it fails loud instead). The decision is journaled once per request as `route_decision`. The decide2 and work-frame helper calls send the configured default model id instead of the `decision-tier`/`work-frame` aliases (set `STATEFRAME_DECIDE2_MODEL` and `STATEFRAME_WORK_FRAME_MODEL` in a profile to override them), and model guidance follows the model actually selected, not the launch model. With `1` or unset, requests are unchanged. Tests: `tests/test_routing_schema.py`, `tests/test_routing_v2_route_decision.py`, `tests/test_routing_v2_model_ids.py`, `tests/test_routing_v2_policy.py`.

## 0.7.32 (2026-11-17)

- Requirements ledger: plain requested work such as "Sort results by timestamp." or "Focus: Reject stale lease tokens" is kept as unresolved host work instead of being dropped as context, and coverage_complete now checks that every span has one coverage row and that requirement refs and source spans exist. Unresolved work still never blocks completion. Tests: `tests/test_requirements_ledger_imperative_spans.py`.
- Obligation seeds keep every requirement clause whole and no longer stop at 256 items. Only displayed text is bounded now, and the work-record render says how many open obligation steps are hidden.
- Subframes: a requirement with no refs that the child did not list by id now reaches every child with source `global` instead of being silently dropped, so unbound requirements stay owned; ref-bound clauses still reach only the children whose paths or symbols they name. Tests: `tests/test_parallel_projection.py`.

## 0.7.31 (2026-11-17)

- Fixed: only real lack of progress can stop an unbounded run. Reading a new line range of a file already read, new shell output (including no-op commands), web results and host-observed check output now count as progress. The exact-repeat tool-call breaker now follows its off switch on unbounded runs, treats a repeated call with a new result as progress, and only warns: it never ends the run.

## 0.7.30 (2026-11-17)

- Tests: the parity baseline is pinned to the last release named in the tree, including when HEAD is a release merge

## 0.7.29 (2026-11-17)

- Fixed: a model request is no longer stopped by elapsed time unless you set a limit. The wrapper no longer injects default `REACT_REQUEST_TIMEOUT_S`/`STATEFRAME_PER_REQUEST_TIMEOUT_S` values, the engine no longer builds a 1,920 s request deadline or a per-attempt fallback wall, and a streaming response body is ended only when no bytes arrive for the socket timeout (each chunk renews the wait; your run or queue limit still applies).

## 0.7.28 (2026-11-17)

- Fixed: mutation runs can checkpoint and resume; the launch ledger reopens on restore. Before, the ledger handle could not be pickled, so a mutation run never wrote a checkpoint.
- Fixed: full-network mutation brokers start again. The broker boot directory now carries `kernel_reason_log.py`, which `kernel_web_fetch.py` imports, and refuses to start when any broker file is missing.
- Tests: the pinned 0.3.30 checkpoint producer gets a test interpreter its check sandbox can execute, so the old-checkpoint refusal test no longer fails on uv-managed Pythons.

## 0.7.27 (2026-11-17)

- Added: `STATEFRAME_SEND_INDEX_HEADER=on` (default `off`) labels every recorded chat POST with `X-SF-Send-Index` and `X-SF-Send-Attempt` request headers, so a recording server can tell a transport retry from a new send. The request body and recorded hashes do not change.

## 0.7.26 (2026-11-17)

- Security: verification selectors containing a line break are now refused before matching

## 0.7.25 (2026-11-17)

- Fixed: a mutation sensitivity receipt reloaded from its own saved form keeps its `variant_id` (the loader reads the flat field it writes, and still accepts the nested shape).

## 0.7.24 (2026-11-17)

- Fixed: with memory isolation on, identical runs now send identical request bytes when a typed carry is admitted. The rendered capsule label no longer includes the per-run journal id; the run id still scopes the namespace, so cross-run reads and carries are still refused. Tests: `tests/test_capsule_label_run_identity.py`.

## 0.7.23 (2026-11-17)

- Security: test-selector arguments could be parsed as options; now separated with --

## 0.7.22 (2026-11-16)

- Edit protocol: with STATEFRAME_EDIT_PROTOCOL=handles, each request now carries a current-source handle map in its final user message, minted from the source the request delivers, so the first edit_source resolves; nothing changes under legacy_safe. The run binds its edit state and workspace for the transport, so the map is minted on the real send path (sends from a worker thread with no active runtime included). Open sites are read only from the host frame row, located by its position in the request, so text from the model, a tool or a file that starts with the state header is never read as frame state.
- Edit protocol repair loop: under the handles edit protocol a refused `edit_source`/`rewrite_source` batch now leaves only refusal codes and fingerprints in the tool reply, and the next user message carries a repair request (the file's current bytes, the rejected proposal verbatim, fresh handles that resolve on the retry). Three identical refusals block the proposal and trip the tool-call loop breaker; the refusal ledger survives checkpoint and resume. With the bound-edit control arm on and the empirical fixes off (custom profile settings; the shipped profile keeps the inline path), the legacy `str_replace` runs through the same validator and edit authority with unchanged wording; the default path is byte-pinned. Tests: `tests/test_edit_repair_hook.py`, `tests/test_edit_repair_wire.py`, `tests/test_edit_repair_ledger_resume.py`, `tests/test_tool_call_loop_breaker_external_trip.py`, `tests/test_legacy_safe_edit.py`, `tests/test_legacy_safe_routing.py`, `tests/test_legacy_safe_offbytes.py`, `tests/test_legacy_safe_dispatch_parity.py`, `tests/test_edit_repair_prerun_classes.py`.
- Edit protocol: `edit_source` (1-4 handle-addressed edits in one file, applied atomically or refused with every problem at once) and `rewrite_source` (replace a whole REWRITE region, behind the shrink guard) with their executors and run-loop dispatch, selected with `STATEFRAME_EDIT_PROTOCOL=handles`; the default, `legacy_safe`, keeps the legacy editors. Default runs are unchanged: the same menu, request and observation bytes. Tests: `tests/test_edit_protocol_menu.py`, `tests/test_edit_source_tool.py`, `tests/test_rewrite_source_tool.py`, `tests/test_edit_source_dispatch.py`, `tests/test_edit_tool_classification.py`.

## 0.7.21 (2026-11-16)

- Tests: the release gate now checks its own integrity (the collected tests must match the expected set, with exact ids and failing pipelines caught) and runs 52 more request-identity parity tests as mandatory.

## 0.7.20 (2026-11-16)

- Removed the read lockout. The engine never hides read, grep or shell from the model on its own. STATEFRAME_READ_LOCKOUT is retired: a host that still sets it gets a journal note instead of a refused run.
- Unknown STATEFRAME settings still refuse the run; retired ones are listed in the switch registry module and ignored.

## 0.7.19 (2026-11-16)

- Added (off by default): `STATEFRAME_HOST_ROW_IDENTITY` (`off`, `shadow`, `on`). The engine can now record, outside the request, which rows and spans of a request it wrote itself, so later checks can tell host text from file, tool and user text that merely contains the same markers. This release adds the foundation only: the per-step record, its hand-off to every request of the step, and (with `on`) a `host_authorship_manifest` journal event beside each final request. No reader uses the record yet, so request bytes are the same in every mode. With the switch off nothing is created. Tests: `tests/test_host_authorship*.py`, and `tests/test_host_marker_sniff_guard.py`, which fails on any new engine function that decides authorship by searching for marker text.
- Fixed: a JavaScript/TypeScript dispatch scan that fails now returns the file-level "scan failed" marker (dynamic dispatch unknown) with a warning instead of an empty list, and localization keeps that marker even when the task names search terms, so an unknown is no longer read as "no dynamic bindings".
- Fixed: the reason log no longer hides its own failures. When the journal module could not be imported, journal events were renamed with a stale hardcoded key list, so `run_id`, `event_id`, `timestamp_ns`, `journal_format`, `previous_hash` and `record_hash` reached the journal unrenamed. The rename set now always comes from the journal's own `RESERVED` (read from its source when the import fails); if it cannot be determined the event is withheld and counted as a self-error. A failed `run_summary` now counts itself and returns `self_errors` and `summary_error` instead of an empty summary, so `record_fault` no longer reports an unverified record as written. `bind_journal` lets KeyboardInterrupt/SystemExit through and counts other failures, and the problems.jsonl summary row records `self_errors`. Tests: `tests/test_t8_failloud_telemetry_paths.py`.

## 0.7.18 (2026-11-16)

- A request waiting in a healthy server's queue is no longer failed after 30 minutes. Queue wait is only capped if you set STATEFRAME_QUEUE_WAIT_MAX_S; a server that stops answering is still detected by the 90 second liveness probe.
- Fixed: request budgeting no longer reserves an assistant reply or tool result as required source just because its text quotes a source header such as `[Current source: ...]`. Only host-authored source rows are reserved; file and model text is inert.

## 0.7.17 (2026-11-16)

- Fixed: SWE-bench workspace lookup rejects a task-row cache_key that is not a hex digest or that resolves outside the cache's instances directory, and skips cached instances whose directories are symlinks out of the cache (ENV_WORKSPACE_CACHE_KEY_*).
- Security: recovering a missing tool path by its basename now applies the same workspace containment as an exact path. A candidate that is, or sits under, a symlink resolving outside the repository is skipped, so a repository-provided link can no longer turn a read, edit or pytest selector into access outside the root. The basename is matched literally (no glob metacharacters), and `.`/`..` never trigger recovery. Legitimate recovery, including in-repository symlinks, is unchanged.
- Fixed: a slow or briefly unreachable llama.cpp server is no longer silently treated as a plain OpenAI endpoint. A transient `/props` (or `/slots`) failure (timeout, connection reset or refused, broken pipe, 5xx) is retried with 0.25/0.5/1.0 s pauses inside the existing probe deadline. If it stays unreachable the run still falls back to openai-strict, but journals one `provider_probe_degraded` event per origin (code `props_probe_unreachable`, attempts, error class name, elapsed ms) and prints a stderr warning. The same fallback is also recorded as a typed fault row (`kernel_provider_dialect.props_probe`, cause `ProbePropsUnreachable:props_probe_unreachable`, disposition `degraded`) in `problems.jsonl`. Definite answers (404/405/400, non-llama JSON) are not retried and are unchanged. Tests: `tests/test_props_probe_fallback.py`.
- Checks: when execution binding or vacuity truth is switched on, a failed binding registration, vacuity projection or pinned scope is now recorded and no longer reports a stale certificate or applied scope; with binding on, a registration failure raises CheckExecutionBindingError.
- Line stage: when the dataflow analysis cannot be imported or raises, the candidate universe now names the cause in `degrade_reason` (`dataflow layer unavailable: import failed (<type>)` or `dataflow analysis failed (<type>)`) and a WARNING is logged; before, both read as the same generic "dataflow layer unavailable" with nothing logged. A programming error raised by the line ask (TypeError, AttributeError, KeyError and similar) is now the line-stage state `engine_error` with the exception class in `engine_error`, instead of `model_unavailable`; transport failures keep `model_unavailable`. Tests: `tests/test_t8_failloud_planner_paths.py`.
- Fixed: repo intelligence no longer hides three failures as clean results. When the call graph cannot list one function's callees, the structural index logs a WARNING naming the affected sources instead of silently dropping their CALLS edges. A dispatch-boundary scan that fails (TS/JS/Vue scan error, missing scan module, or a Python tree too deep to walk) now returns a file-level `scan_failed` boundary that marks the file's dynamic dispatch as unknown, instead of an empty list that reads as "no dynamic dispatch". A tree-sitter `has_error` probe that raises now marks the file parse_partial instead of INDEXED. Tests: `tests/test_t8_failloud_repointel_paths.py`.

## 0.7.16 (2026-11-16)

- Changed: the engine no longer limits edit continuation turns by its own clock. The 1800 s edit budget and its `STATEFRAME_EDIT_NTURN_RUN_BUDGET_SECONDS` override (0.7.15) are removed; only a run deadline you set still applies.
- Changed: the engine no longer stops work on its own clock in three more places. The plain loop has no time limit unless you set `STATEFRAME_PLAIN_WALL_S` (a supervisor deadline still applies); the job watch no longer refuses new jobs after 900 s of total job time; the edit churn budget no longer stops at a 3600 s deadline or a time reserve.
- Fixed: when the decision budget is spent, a response paid for by a terminal reserve can now make its one tool call (for example writing the final answer) even if the tool-attempt limit is reached; before, the reserve was charged and the write was refused.

## 0.7.15 (2026-11-16)

- Fixed: the edit continuation budget (`EDIT_NTURN_RUN_BUDGET_SECONDS`, 1800 s) now counts host time only; time spent waiting on the model is excluded, so slow model hosts no longer lose planned edit turns after 30 minutes of wall clock. The sandbox deadline still applies as before. New override `STATEFRAME_EDIT_NTURN_RUN_BUDGET_SECONDS=<seconds>|off`.

## 0.7.14 (2026-11-16)

- Fixed (parallel subframes): subframes now commit their edits in live runs. A subframe that edited one of its files no longer fails allocation validation on every replan and ends the run; the validated frame and the live request now agree on the owner contract and on which read pins the request already delivers. When a replan is needed, the subframe replans instead of stopping.
- Fixed (parallel subframes): edits are no longer lost when a subframe ends without submitting. The parent copies the unit's newest candidate edits to `parallel/<call>/salvage/<unit>.json` and records it in the run journal; the unit's outcome is unchanged.
- Subframes: workers now inherit the parent's working-set allocator setting. With the allocator on, a subframe's first request is admitted when its owned source is carried as byte-verified pages (listed in a new `[Current source map]` block) or deferred under a current-revision obligation, and large owned files page in instead of failing; a file too large for the subframe's request budget is refused before any model call (`SUBFRAME_CONTEXT_TOO_LARGE`). Edits are admitted only against the request that was actually sent. Subframe workers still use the legacy allocation by default, and requests outside subframes are unchanged.
- Fixed (parallel subframes): several allocator-on checks were tightened so they fail closed instead of guessing. An edit with no prior read of its file gets no site, a clipped read page counts only for the lines it carries, a deferral notice no longer lists a file the request already carries, and a retained owned file that renders no verified source now raises an error instead of being sent empty.
- Fixed: a subframe whose owned test file sorts before its source no longer stops with "row.entry.path is not declared in files"; the entry is the first owned non-test source.

## 0.7.13 (2026-11-16)

- Security: a `problems.jsonl` fault row, and its reason line on stderr, could contain a secret registered with the checkpoint guard when the caught error's message included it. Such messages (raw or JSON-escaped) are now replaced with a fixed "withheld" text, and an error whose `str()` raises is recorded without breaking the fault path.

## 0.7.12 (2026-11-16)

- Fixed: a run no longer stops with a frame-fit error when the next site to edit is covered only jointly by adjacent read captures; the site is now treated as not yet shown and re-read. Affected default runs could crash within the first few requests.

## 0.7.11 (2026-11-16)

- Fixed (Linux check sandbox, uv installs): a check no longer dies before it starts with `bwrap: execvp <venv>/bin/python: No such file or directory` when StateFrame itself runs from a uv-style virtual environment and the check program is not that same interpreter (`--test-python /usr/bin/python3`, a shell or `npm` `--check-cmd`, and every subframe check under those settings). The sandbox wraps each check in a process-limit launcher run by the engine's interpreter; only the check program's symlinked install directory was mounted, so the launcher's venv link dangled, each check returned exit 1 with empty output, and subframes spent their request budget on checks that never ran. The launcher's and the selected test interpreter's link hops are now mounted read-only as well. Runs whose check program is the engine's own interpreter build the same sandbox command as before. Tests: `tests/test_uv_venv_sandbox.py`.
- Fixed (check sandbox): a `--check-cmd` check whose interpreter cannot start inside the sandbox (`bwrap: execvp <path>: No such file or directory`, or an exec permission refusal) is now reported as an environment error (`check command could not run`, exit 126) instead of a failing check. bwrap exits 1 in that case, so the check used to read as RED and a subframe could spend its whole request budget on checks that never ran. A real failure whose output merely mentions a missing file is still a failing check. Tests: `tests/test_sandbox_exec_missing_interpreter.py`.

## 0.7.10 (2026-11-16)

- Fixed: a repository file whose text contains host markers (source-window framing lines, `[EVIDENCEPIN]` blocks, `[CONTINUATION LIMITS |` lines) no longer stops the run before its first request. Source-window bodies are now framed by each range header's declared line count instead of a marker search, and file, tool and source-window text is never read as a host evidence pin or continuation limit.
- Public tree: internal benchmark tooling removed and private project names dropped from code, comments and tests; two replay schema id families renamed (old ids still accepted on read); probe repo keys are now `primary`/`secondary`, and one private tool directory is no longer excluded by default.
- Docs: corrected stale and contradictory statements and documented previously undocumented flags and switches (`--log-level`/`STATEFRAME_LOG_LEVEL`, `--quiet`, `--json`, `--session-dir`, transport retry, zero-progress nudge, catalog/crossfile switches, partial-pass reporting).
- The repair probe's source-repo environment variables are renamed to `STATEFRAME_SOURCE_REPO_PRIMARY` and `STATEFRAME_SOURCE_REPO_SECONDARY`.
- Test fixtures and comments no longer carry local paths or internal names; the internal-name test now also scans fixtures.
- Fixed: a directory named `workspace` is no longer treated as a known root when the engine normalizes semantic paths. Absolute paths inside a run's working copy were being turned into repository paths, and repository paths containing such a directory were cut short; a recorded allocation replay stopped with a working-set closure proof refusal because of it.

## 0.7.9 (2026-11-15)

- Fixed: editing a file during a run no longer stops it with "allocation semantic site inventory changed" (source_revision_replan_exhausted); the site inventory now ignores per-request delivery annotations.

## 0.7.8 (2026-11-15)

- Tests: adds the `tests/enginecheck` harness library (scripted-session adapter, proof integrity, boundary inputs, wire prefix stability, feature composition, race-seed registry and CLI, resume equivalence). Known engine defects it finds are pinned as strict xfails.
- Tests: journal reads in the working-set and final-wire fixtures go through the shared measurement reader; silent-swallow allowlist re-fingerprinted; route-only next-site negative controls (wrong revision, range past end, line outside range).
- Engine errors name their cause: a crash (`ERR:*`, or a child `ENGINE_ERROR`/`MUTATION_CONTAINMENT`) now carries its exception class and message into the terminal receipt, the summary's `engine_error_reason` and `problems.jsonl`. Before, the cause reached only `engine.log`. Crashes keep the `stateframe resume` hint; replay and seal refusals still do not get it.

## 0.7.7 (2026-11-15)

- Fixed: final request validation accepts the delivery-truth "not shown" next-site notice, so a run no longer stops with FrameFit5Error "typed next-site receipt is incomplete: current_bytes".
- Parallel: a schema-rejected `parallel` call (e.g. a unit missing `goal`) now writes a typed INVALID_ARGUMENTS refusal receipt and the model gets an actionable `add "goal"` reply; the frame fold journals `parallel_receipt_missing` for a missing receipt instead of crashing with ENGINE_ERROR.

## 0.7.6 (2026-11-15)

- Fixed: the EDITREADY fact no longer overwrites a host-authority panel. With `STATEFRAME_EDITREADY=on`, it could replace the standalone `[CONTINUATION LIMITS | ...]` message, which tripped the request seal (`RequestSealError: owner presentation limits differ from admitted contract`) and ended the run as ENGINE_ERROR, on both the default and the parallel path. Panels carrying a host-authority line, and the `[StateFrame]` panel, are now never replaced; the fact is appended instead. Tests: `tests/test_editready_authority_panels.py`.
- Fixed: a run with the working-set allocator on but no working-set certificate no longer stops with "frame-only request projection failed" when a file it had read is shown in full; the stale "re-read it" claim is reconciled on every uncertified request.

## 0.7.5 (2026-11-15)

- Tests: the documented-switch check treats STATEFRAME_RECORDED_WIRE as a test-fixture variable and pins that the product never reads it.

## 0.7.4 (2026-11-15)

- Parallel subframes: the `parallel` tool schema now requires `goal` (the short form the description advertises), and a subframe without one is refused with a matching `goal` hint. Before, models that followed the schema were refused with a contradictory `outcome` hint and never split. The KNOWN_LIMITATIONS entry about the mismatch is removed.

## 0.7.3 (2026-11-15)

- Removed an unused host check runner that could start processes outside the sandbox; a guard test now blocks new unsandboxed process calls in the engine.

## 0.7.2 (2026-11-15)

- Tests: neutral wording in test docstrings and module names; recorded-wire tests read STATEFRAME_RECORDED_WIRE and skip when it is unset.

## 0.7.1 (2026-11-15)

- Docs: the README opens the subframes section with subframes as a fork-join replacement for sub-agents, and the mutations section with what mutations did in our tests; the subframes guide describes the fork-join model. KNOWN_LIMITATIONS.md is audited against 0.7.0: stale "fix in progress" and "fix planned" notes for line endings and stable wire are removed, the coalesce escalation outcome name, the resume-after-upgrade rule and the mutation platform note are corrected, a retired error name is dropped, the 0.6.44 large-repo fallback scope, the `--timeout` finalize reserve and the `CONTEXT_TOO_SMALL` result are added, and a new entry notes the `parallel` tool schema mismatch in 0.7.0 and 0.7.1.
- Context-size probes now read `/slots` and `/props` bodies up to 16 MiB, and a larger body is reported as a typed refusal instead of silently ignored.
- The corpus provider index now reads up to 5000 files by default, up from 600, so larger corpora are no longer cut short for import evidence. `STATEFRAME_PROVIDER_INDEX_MAX_FILES` sets the cap in a custom profile, clamped to 200000; a capped index still reports `truncated` and `files_scanned`.
### localize: full query text and configurable inventory limits
- Fixed: localize scanned only the first 2,400 characters of the brief and query, so a file or symbol name later in the text could never match. The whole text is scanned now. Only the scored input is capped: the term list at 64 terms (code-shaped and literal terms kept first), reported as `query_truncated` with `query_terms_total` and `query_terms_used`; literal, error and path anchor lists at 32 values each, reported as `anchors_truncated` with `anchor_totals` and `anchor_used`; and the echoed query at 400 characters, reported as `query_echo_truncated`, so a very large query stays small on the wire.
- `STATEFRAME_LOCALIZE_MAX_FILES` (default 50000, max 1000000) and `STATEFRAME_LOCALIZE_MAX_SOURCE_BYTES` (default 4 MiB, max 64 MiB) are profile-only settings that replace the fixed 4,000-file and 512 KB caps, read at call time.

## 0.7.0 (2026-11-15)

- Subframes: with the working-set allocator on, subframe workers run on the legacy frame allocation (the recorded worker environment pins `STATEFRAME_WORKING_SET_ALLOCATOR=off`), because the allocator has no unit tool surface or visibility yet. The allocator's read-loop protections therefore do not apply inside subframe workers yet; a fix is planned for a 0.7.x patch release. See KNOWN_LIMITATIONS.md. `STATEFRAME_PARALLEL_SUGGEST` also rides the legacy allocation and has no effect on a parent that runs the allocator.
- Fixed: unverified slot handoff stops after eight durability attempts, retains the flock and visible claim on exhaustion, and reports `SlotHandoffDurabilityError` from child cleanup.
- Fixed: subframe workers durably claim model slots before engine work, retain unresolved claims across child death until birth-bound family-exit proof, and retry directory fsync for an exact visible claim.
- Fixed: unverified child cleanup retries slot handoff with backoff and keeps the flock held until the durable host claim is published.
- Fixed: authorized subframe-blocked terminals outrank only generic incomplete outcomes; stronger failure authorities remain authoritative through lattice joins and taxonomy classification.
- Fixed: authorized subframe-blocked terminals now survive the release terminal lattice and classify as `BLOCKED`; untrusted aliases remain nonterminal.
- Fixed: numbered subframe answers and seal results stay pending until the supervisor publishes digest-, attempt-, and runtime-bound ACK evidence after consuming the durability ACK.
- Fixed: ACK evidence reservations now bound queued, pending, and in-flight answer and seal acknowledgments together; a full lane applies channel backpressure and validates published sidecars from disk.
- Fixed: automatic probes retain every supervisor loss as INVALID evidence and keep import smoke completion-blocking with ENGINE_ERROR when observed code outcomes or unproven cleanup prevent retry.
- Forward-port subframes onto 0.6.23 while retaining stable-wire replay authority and current check receipt classification. Subframe empty-source proofs obey unit visibility, and binary candidate seals and recovery records bind the same bytes.
- Fixed: unverified subframe shell cleanup hands slot ownership to `parallel_resources` until the worker host's verified family-exit proof; failed-send rows retain endpoint identity, and replay skips historical failed sends that predate that field.
- Fixed: subframe journal watchdogs poll immediately available pipe progress before acting on an expired wait, preserving complete replies and typed seal errors after reactor descheduling without extending the watchdog window.
- Fixed: partially configured supervisors honor their journal for failed-seal publication without routing foreground channel writes through worker commits; channel passes stop before a new directory scan when discovery exhausts their budget.
- Fixed: recovered Linux worker exits reuse shared observations and an atomic group-absence query to avoid redundant full host scans. Saved birth checks and signal/seal proof authority retain their existing checks.
- Fixed: complete provider-dialect and health probe responses survive delayed reads or child teardown at the existing deadline. Recovery consumes only immediately ready, bounded bytes; incomplete responses still fail closed.
- Fixed: recovered subframes keep liveness UNKNOWN after an incomplete identity read or loss of the former handle's family authority. Launch records retain known descendant births; only a durable, birth-matched `family-exited.json` from completed handle cleanup permits recovered completion when no saved members remain live. Older records without that proof require explicit containment recovery.
- Fixed: completed subframe channel sequences retain ACK-confirmed completion across writer-cache eviction. Recovery rotates through a bounded set of sequences within the channel deadline and leaves publication capacity for unanswered requests, so historical answers cannot starve new publications.
- Fixed: automatic post-edit probes and import smoke retry a lost supervisor once after verified launch-unit cleanup, retain the invalid attempt in evidence, and report repeated losses as ENGINE_ERROR. Cleanup errors no longer mask the original execution failure; timeouts, limits, and code exits are never retried by this recovery path.
- Fixed: subframe channel reads bind consumed bytes to durability acknowledgments, including recovered seal jobs, results and identity records. Failed answer writes release their journal credits and retry the original bytes within a bounded budget even when files are already visible; immutable conflicts and protocol rejections retain their error types, and conflicting seal results require durable verification before completing.
- Fixed: recovered subframe cancellation tracks saved descendant births across process-group changes and polls durability acknowledgements before signalling or completing; live cancellation is delivered by lifecycle supervision.
- Fixed: durable subframe launch preparation and process-record writes no longer hold the supervisor lock. A cancellation-aware spawn fence installs the handle before releasing admission, and watchdogs continue while launch durability is pending. Stale slot-marker reads cannot reopen RUNNING or replace a terminal owner's commit; late slot metadata is included directly in the terminal record.
- Fixed: the journal progress watchdog covers nonblocking partial request writes, so a helper that stops reading cannot leave the reactor blocked on a full request pipe.
- Fixed: seal operations retain a bounded helper-loss budget and exponential retry deadline across fresh tickets and proof invalidations. Repeated helper crashes produce an ERROR result and release the reservation after its durability acknowledgment.
- Fixed: subframe answer latency is recorded once when its durable publication ACK is consumed, including answers published between channel passes and time waiting for fsync. Timers stay with bounded channel write intents through retries; visible answer replays do not add samples.
- Fixed: rejected subframe answer publications retain their latency timers for matching durable read revalidation, so recovery records the original request-to-ACK latency once, including failed publication time.
- Fixed: unresolved answer ACK callbacks live outside the evictable rejection diagnostics in a bounded reservation map; when full, new callback-bearing publications return `JournalBusy` until an ACK releases capacity.
- Fixed: a subframe seal helper that cannot start (fork failure under load) is retried with the shared exponential backoff and restart cap instead of being resubmitted on every lifecycle visit; when the budget is exhausted the seal answers a durable ERROR, releasing its reservation and the launch gate for the next incarnation. An ERROR seal result is no longer re-gated on worker generation after its durable write, so cancel churn cannot keep a dead reservation alive.
- Fixed: the journal reactor now runs an ACK-progress watchdog (a helper that produces no response bytes for the whole no-progress window is killed and the request reported lost; one that keeps producing bytes is never cut off), lost commit acknowledgments back off instead of being resubmitted at once, and after consecutive losses or an exhausted restart budget the host records a journal fault, fails the retained exit commits so status reports them, and shutdown no longer waits forever on a dead or wedged helper. Helper-side failures carry their error class, so an immutable seal result conflict completes the seal operation as authoritative instead of deferring it forever, while journal unavailability still defers. Pending seal operations are no longer invalidated by main journal helper restarts, and a durably rejected exit commit ends its incarnation (EXITED without a sequence) so the unit can be cancelled and relaunched instead of staying EXITING for the rest of the run.
- Fixed: bridge metrics now include separate commit, worker, seal, discovery and channel timings; request latency stops at answer publication, including partial passes and arrivals during service. Metrics refresh on each independent maximum and while ticks are idle; disk failures back off even when maxima rise. The scale gate requires populated channel, lifecycle and answer series with the existing 1.0 s limit.
- Fixed: `parallel/host-metrics.json` now records what clients actually wait on (request-to-answer latency, channel-pass and lifecycle-pass durations, each with max / p99 / p99.9 and per-phase timings) instead of the memory-only tick latency; the metrics file is written directly rather than through the durable journal, so a faulted journal can neither delay nor mask a channel pass; seal admission and relaunch no longer read records, seal files or `/proc` while holding the host lock.
- Fixed: cancelling a resumed subframe queues cleanup without inspecting or signalling processes on the channel thread. The lifecycle lane sends SIGTERM, escalates to SIGKILL and publishes EXITED only after a fresh, complete scan proves containment and the exit commit is acknowledged; failed or empty scans stay pending. Resume re-queues an unstarted STARTING subframe only when its process directory is absent, adopts complete process records, preserves pending cancels, and detects groups that exit after resume. Incomplete launch artifacts retain a diagnostic and cannot authorize relaunch or cancellation completion.
- Fixed: a lifecycle probe that began before a subframe's terminal commit could start a second finalizer after that commit entered EXITING. The second intent changed the frozen terminal payload and was rejected forever. Finalizer admission now rechecks state and ownership atomically without waiting on the host lock, and failed thread startup releases its reservation.
- Fixed: subframe channel publication uses its own bounded journal, separate from worker commits. The channel thread polls durability ACKs instead of waiting for fsync, and visible identity records and seal jobs cannot authorize an answer or materialization before their ACK. Failed writes retain their original bytes for retry; recovered records are synchronized before reuse. Cursors and metrics remain non-durable. A deferred request is skipped and re-served while other sequences continue, including malformed and conflicting requests; seal admission or process-inspection deferrals never become immutable ERROR answers. Launch answers poll their durable intent ACK without sleeping, and a durably rejected launch answers ERROR.
- Fixed: cancelling a subframe whose exit is already being committed no longer rewrites its terminal record (which made the durable commit conflict forever); a commit the journal helper durably rejects is retried a bounded number of times with backoff and then reported through status instead of hot-looping invisibly; shutdown pumps outstanding exit commits until the journal drains, and a resumed host finalizes handle-less workers whose recorded process group is verifiably gone while tolerating a missing slot-lease marker.
- Fixed: journal helper restarts back off exponentially and are capped per request (a lost helper surfaces as an ERROR answer and a journal fault instead of a fork storm); a launch answer waits a bounded time for its durable ACK so one stalled launch cannot starve other channels; seal result publication and recorded-group cancel fencing no longer hold the host lock across journal I/O or cleanup waits.
- Fixed: subframe seals of resumed (handle-less) workers probe the shared strict process table, so their quiescence proof can fence on a fresh scan instead of deferring forever; seal reservations whose worker is no longer the latest exited incarnation publish an ERROR result and leave the admission cap, a cancel on an already-exited worker no longer wedges its seal, and superseded or published seal stage files are removed.
- Fixed: a corrupt or superseded subframe seal job no longer stops the channel lane; it is answered with a durable ERROR result and other channels keep being served. Supervisor fault logs are bounded (repeats are counted, the last 256 distinct faults are kept), and host-metrics.json refreshes only on a new latency maximum or every 5 seconds while ticks advance.
- Changed: the parallel supervisor no longer lowers the interpreter switch interval for the whole host process. Channel cursors and host metrics stay non-durable; a cursor a crash left stale, torn or missing only changes service order, since every answer is replayed from its durable identity record.
- Fixed: lifecycle seal dispatch skips a busy publication fence, worker commit bookkeeping is serialized, and shutdown cannot overtake accepted journal submissions. Launch publication/preparation wait for durable intent ACKs; legacy/private process scans share the strict UNKNOWN contract. An engine-free process integration gate covers real IPC under host pressure.
- Fixed: seal retries bind to a persisted operation digest across delivery sequences and resumed attempts. Changed operation scope conflicts rather than replacing the accepted job; asynchronous polling retains its original response deadline.
- Fixed: seal build and validation run in bounded JSON-only helper processes under an incarnation reservation, with fresh lifecycle scans before staging and publication. Lost helpers invalidate proofs; authoritative process observations reject empty, denied, or truncated host views, and exit/seal liveness includes detached owned descendants.
- Changed: subframe heartbeats use independent channel and lifecycle lanes, with separate bounded JSON-lines writer processes for channel publication and worker commits. Terminal state stays EXITING until its counter and worker record commit are acknowledged; queued I/O cannot stop watchdog advancement.
- Changed: subframe channel service shares a 50 ms global tick work budget and carries its fairness cursor across ticks; expired budgets never dispatch an extra request per channel.
- Fixed: a subframe's slot-lease marker is now published atomically, and a torn or foreign marker no longer aborts the supervisor tick (the worker stays STARTING with the error recorded, and deadline enforcement for every worker in the tick still runs).
- Changed: a subframe's check output keeps its full assertion and exception detail when the workspace holds no withheld files and only owned frames appear; otherwise it fails closed. A command-kind check with withheld files present now reports only its exit status, counts and `[command output withheld]` instead of a best-effort tail.
- Fixed: a subframe's pytest check output could carry the contents of a hidden or withheld file through the subframe's own test (an `E` message body, a captured stdout/stderr/log section, a parametrize id, an inline print, or a `FAILED`/`ERROR` short-summary message), and collection errors, unrecognised frame shapes and `_ _ _` separators could flush held `E` lines past the withheld frame they belonged to. The projection now fails closed: it keeps the exit code, counts, node ids (parametrize ids become `[...]`), exception type names and visible frame locations, and replaces every message body and captured section with a `[... withheld]` marker.
- Fixed: subframe containment fails closed when the shared process-table scan fails for any reason (a garbled or empty `/proc/<pid>/stat` read included): every caller sharing that scan now sees the failure instead of an empty table, so a unit can no longer be sealed as "no live group" while descendants are alive. The per-tick view is now per thread and generation-stamped, so a tick held open on a prepare or channel thread cannot leave the supervisor observing a stale view, a signal that fails part-way still drops the view, and signalling never waits behind a running scan.
- Fixed: the subframe supervisor tick no longer grows with the number of workers. Observing a worker no longer re-reads the PID namespace of every process on the host, a liveness check takes one scan instead of two, sibling and shutdown polls share one scan per pass, an exit's process-group check and a seal's no longer run a private full scan (the exit check ran under the host lock, queueing status, cancel and tick behind it), and a relaunch's whole-repository copy runs before the launch fence instead of inside it.
- Fixed: a subframe whose process-group number was recycled by an unrelated process after it exited is no longer read as still live (which left its exit unnumbered and finalization retrying every second); only processes born before the leader was reaped count as its group.
- Fixed: a subframe worker with no run wall in its spec was never timed out; it now has a four-hour cap. The wall is read once per worker rather than every tick, and its clock starts when the worker holds its model slot instead of at launch.
- Fixed: parallel admission no longer refuses subframes with UNDECLARED_COUPLING because a function parameter, local variable, loop or comprehension target, except-as name, nested definition, or the file's own module-level definition happens to share a name with another subframe's definition. Only genuine free uses and imports of the other subframe's code count. When coupling is refused, every undeclared edge is now listed, not just the first.
- Fixed: the subframe supervisor scans the process table once per tick for all workers instead of several times per worker, so supervision time no longer grows with workers times host process count. Signalling and cleanup still take a fresh scan, and PID-namespace and birth-stamp checks are unchanged.
- Fixed: a subframe's check could be recorded against the pre-edit revision when the repair rail ran it inside the edit action, so a passing check on the fixed candidate was filed under the failing candidate's revision. The check now rebinds to the files on disk first.
- Fixed: a subframe stopped after an INVALID or NOT_RUN frozen check, because the next request failed the final-surface proof on an unsettled check it could not re-run. The host now records that verdict as settled on the test receipt.
- Changed: a subframe's `run_tests` with a target other than its frozen check (the selector, its file, or its node name) is refused with SCOPE_VIOLATION instead of silently running the frozen check.
- Fixed: pytest `E` exception lines printed before a withheld frame leaked into a subframe's projected check output; they are now held until the frame they belong to is known and dropped with withheld source.
- Fixed: an OWNERSHIP_OVERLAP refusal now names both subframes in its `members` (the model-facing refusal previously said "all").
- Fixed: a subframe's pytest check output leaked exception text raised in withheld source through the `FAILED`/`ERROR` short-summary lines. When a withheld frame appears in the output, those lines now keep the test id and drop the message.
- Changed: a `parallel` call that changed no files now says "No files changed by any subframe." in the model observation and the parent receipt, and a unit check that came back INVALID is named as "not a pass" in both instead of only appearing as a per-unit status.
- Fixed: a `parallel` call whose subframes changed no files (all refused, blocked, or made no edit) left the parent stopped as CONTINUATION_BLOCKED on an unsettled effect instead of letting it continue. The call now settles as having applied nothing.
- Fixed: a subframe whose frozen check was invalidated (the check wrote files, cleanup failed, or resources were unavailable) stopped as CONTINUATION_BLOCKED on its first check. The invalid receipt is now a settled verdict, and the subframe's binding carries its frozen recipe digest from the start so a refused check no longer changes the binding mid-step.
- Subframes: a check that failed on unchanged files is repeated, not re-run, when the host asks for it again in the same step, and the journal records one `unit_check` event per executed check (a reused receipt no longer adds an event). A retry in a later step still runs the check.
- Subframes: the refusal for a call that would spend the parent's reserved turns now also names `subframe_max_requests`, beside `parent_reserve_requests`, `required` and `free`.
- Fixed: a subframe's typed owner protocol no longer swaps its pinned continuation-limits line for the live counter when scoping the frame, which made the next request fail with "serialized continuation limits were removed or changed".
- Fixed: the run-wide parent allowance now counts the parent turn that issued each `parallel` call, so a later call is refused when its sends would exceed the remaining turns (it previously saw zero parent turns spent).
- Subframes: a refused subframe's contract verdicts are kept in `refused-contracts/<id>.json` beside `final-contracts.json`, which lists surviving subframes only. The `parallel` tool schema text now says "subframe" instead of "unit".
- Parallel subframes: `check` accepts one selector, a selector list, or `{ "tests": [...] }`; the tool's Valid example now includes its required goal and admits exactly as written.
- Subframes: `STATEFRAME_PARALLEL_SUGGEST=on` selects unambiguous Python file/test pairs using input or estimated output pressure and backend slot capacity. Qualifying parent requests show pair outlines and a concrete early `parallel` recommendation; the default remains off with unchanged request bytes. Decisions and reasons are logged.
- Fixed: resume now authenticates the live subframe intent and its read-only snapshots against the frozen tool tape before recovering a publication interrupted by a process crash.
- Docs: subframes are now documented end to end. Turn them on with `--parallel auto` or `--parallel N` (no extra profile flag is needed); the README, quickstart, known limitations and the subframes guide now cover flags, limits, refusal codes, and how to tell whether subframes ran.
- Fixed: no-host-check FrameFit5 requests defer the strict terminal-line assertion until final provider assembly, including re-prepared requests; child scoping preserves the exact child-owned line while changed or missing authority remains rejected.
- Fixed: subframe sealing accepts group-writable umasks while retaining the snapshot-recorded mode; executable-bit changes still fail.
- Tests: same-seed request determinism pins the scripted endpoint's llama.cpp dialect so a loaded-host `/props` probe timeout cannot drop reasoning controls from one run.
- Fixed: checkpoint restore preserves live subframe decisions and supervisor channels, avoiding restore timing errors and lost setup files on fallback replay.
- Subframes: retry transient process-inspection failures without refusing seals or cancelling healthy workers; use Linux `/proc`, load-aware configurable cleanup and watchdog grace, fair pending-request service, and a bounded parent host-response wait. Direct child launches use their adjacent package; portable process parsing retains empty-command rows and refuses malformed identities, and timeout overrides stay within platform polling limits. Process-group quiescence remains required before sealing.
- Tests: isolated subframe engine and release-parity installs bypass the shared pip cache to prevent concurrent wheel corruption.
- Fixed: resumed runs accept rebuilt requests whose countdown changed, including permitted model renames, while still rejecting subframe endpoint/model and other request differences.
- Fanout continuation rendering now requires an installed parent subframe service, preserving request bytes when subframes are off even if a frame contains a disposition.
- Tests: subframe OFF parity pins main `936b355`, reports the first differing request byte and component before artifact summaries, and checks three exact request fixtures with omitted/explicit OFF plus an ON schema and dispatch companion.
- Subframes: auto mode durably refuses launches after a zero-capacity slot probe instead of leaving them queued indefinitely.
- Fixed: routed subframes inherit the credentials selected by each role and unit-class override, and refuse launch when a required credential is missing; credential values stay out of run specs.
- Fixed: the parallel supervisor reserves a channel-service window after worker advancement so queued subframe launches are not starved by process-table work.
- Subframe workers now bind continuation targets from frozen unit contracts, reapply UnitPolicy after stable tool merging, and receive a channel-service budget after worker supervision.
- Subframe cleanup now tracks birth-verified descendants across process groups and sessions, and refuses completion while a recorded descendant remains alive after forced worker death.
- Hook-enabled subframes now inherit and verify the parent's authenticated hook bundle before launch, retaining configured hooks across worker replay resume.
- Subframe preparation now reserves disk space across concurrent copies on the same filesystem, preserving the 1 GiB safety margin and releasing reservations after success or failure.
- Subframe provider requests now omit elapsed wall/queue times, speedup, and measured concurrency; structured result records retain these measurements.
- Ordinary runs again reject invalid public-test declarations instead of skipping them; skip-and-journal handling is limited to active subframes.
- Ordinary runs retain historical token-meter feedback even when `STATEFRAME_PARALLEL_USAGE_FEEDBACK=off` is inherited; only enabled subframe parents and workers honor that switch.
- Subframes: parallel environment settings, including malformed values, are ignored when parallel work is off, including during provider preflight.
- Home paths now resolve from the current environment when used, and missing home directories produce clear results.
- Tests: scripted parity harness subprocess and endpoint waits now scale with `SF_TEST_ENGINE_TIMEOUT`; defaults remain 300 seconds.
- Tests: the baseline check selects the newest stable release tag reachable from the current commit and reports when none is available. Affected: contributors.
- The shipped subframe first-request cap is now `prompt_budget * 80 // 100` (0.80 x `prompt_budget`), or 26,675 tokens at 33,344. This fits realistic 15,000-25,000-token multi-file first frames, including measurements of 17,900-25,100 tokens after child-frame scoping and site references, while remaining below the 33,344-token engine max.
- Scoped subframe edit sites now point to matching, fully delivered source ranges by content digest; uncovered sites keep their exact bytes. Child owner protocols carry the serialized continuation limit so request sealing and replay retain the original budget contract.
- Frame allocation freshness checks now compare worker ledgers and edit-site inventories within the active unit, while retaining host source and serialized-frame validation.
- Scoped allocation capture and send-time validation now bind the same host-projected child ledger; a serialized child ledger that diverges from that projection still fails closed.
- Final wire fitting now inlines verified child site ranges when compaction removes their delivered source window, while stale workspace bytes still fail closed.
- Subframe workers now launch with a named environment allowlist: run-recorded test and tokenizer settings, the selected provider key, and worker identity pass through while unrelated parent variables are stripped.
- Subframe check receipts now record the checked manifest's modes at scan time. Host verification only normalizes write bits after confirming the full file set, bytes, file kinds, and remaining permission bits; journal recovery carries matching check receipts and final source-map metadata. N-wide overlap tests synchronize their first wave instead of relying on worker duration.
- FrameFit5 now carries the latest parallel fan-out disposition in a protected, byte-capped action-ledger item. Unit ids and statuses survive capacity fitting; per-unit details truncate deterministically with counts, and requests without a fan-out keep their prior bytes.
- Subframes: the model can split independent work into subframes that run in parallel engine processes on one authoritative state. The engine fixes a contract first (who owns which files, the exported interfaces), checks it after each subframe and after all of them, and commits each subframe's change as a recoverable transaction. Parallel work is off by default; opt in with `--parallel auto|N`. Each physical subframe send, including a gzip retry, consumes a durable allowance. See docs/guide/subframes.md.
- Subframe meter handoff keeps the 10,600-token estimate out of the cap contract: Arm A's 80 parent requests measured a maximum of 0.290301 prompt tokens/byte, giving a 0.3193 profile with 10% headroom. The recorded 40–45 KB frames estimate 12,792–14,388 tokens by that profile and up to 16,168 through the conservative handoff, within the former 16,672-token cap.
- Subframe slot pools remain usable as local concurrency leases on strict hosted endpoints, while outbound native slot fields require live `/slots` proof. Run interruption tests now use checkpoint-save barriers, with exact reviews for standalone test-process signals.
- Subframe caps now prefer exact tokenization, then a versioned provider/model byte profile or a generic conservative ratio; the default cap scales with `prompt_budget`, and usage feedback stays observe-only for cap decisions. A create target that already exists now returns `CREATE_EXISTS` and must be declared under `owns` to be edited.
- Parent parallel guidance now directs independent work to dispatch before reading owned sources; verified complete fan-outs can drop the parallel schema from later requests, while refused or incomplete fan-outs keep it available for retry.
- Subframes: worker task rows omit empty legacy test paths, and child materialization skips and journals malformed public-test paths. The child wire recorder now assigns concurrent sends unique artifact indices and preserves send or budget errors when ledger settlement also fails.
- Subframes: carry the latest protected fan-out disposition in a bounded `[FANOUT CONTINUATION]` StateFrame section, with remaining-unit source/test windows and check-aware retirement. `STATEFRAME_PARALLEL_FANOUT_CONTINUATION=off` disables the projection; `--parallel off` strips it before engine launch.
- Subframes: repeat checks reuse a PASS receipt only when the frozen selector/recipe, revision, environment, harness, product inputs, and policy digests still match; the parent integration check still runs. Workers now share one read-only content-addressed context snapshot per fan-out while keeping each unit's writable files private. Parallel done seals bind per-owned-file digests so the host can validate materialized bytes once and reuse those digests during proposal construction.

## 0.6.46 (2026-11-15)

- Small model contexts now exhaust safe frame compaction and source deferral before returning a clean `CONTEXT_TOO_SMALL` result with the measured minimum context, configured size, and an actionable message; zero-line source reservations retain their revision-bound read obligation and put its deferral notice on the measured wire. With the allocator enabled, a proven mandatory floor that exceeds a reduced context slot maps to the same pre-dispatch terminal instead of a resumable suspension; non-context floor failures remain resumable.
- The working-set allocator is now on by default in the shipped profile. Set `STATEFRAME_WORKING_SET_ALLOCATOR=off` to opt out.

## 0.6.45 (2026-11-15)

- The live-token admission regression now admits and refuses actual source pages with a callable meter that contradicts the offline estimate; a mutation guard proves disconnecting that meter fails the regression.
- Allocator coverage repair uses explicit host-owned coordinates; user suffixes and tool, assistant and system content retain their exact bytes even when they start with a source-coverage marker.
- Exact shell-read captures pass read admission before creating exposure debt. Oversized replies keep their opaque output and a skipped-capture audit instead of stranding the next request.
  Shell capture metadata counts newline-delimited source lines without splitting the snapshot into a list; regression cases cover trailing newlines, CRLF and embedded carriage returns.
- Allocator suspension during an HTTP capacity refit reaches the worker as resumable BLOCKED instead of being replaced by a transport failure.
- Capacity retries journal each certified physical wire and adopt its matching assignment without advancing the logical working-set clock twice.
- Read admission preserves the complete qualified envelope and reserves source ranges that a read can promote to the next edit site. Multi-call reservations use the complete plain layout; if the floor cannot be measured, reads return refusals with recovery cursors. This prevents fresh pages from creating delivery debt beyond the next request's byte cap, including mandatory menus, host facts and deferral notices.
- Continuation settles `REFUSED_ADMISSION` as a read refusal with no source credit, preserving the recovery cursor instead of replacing the reply with an unknown-effect repair.
- Tests: working-set reference results are frozen as deterministic JSON fixtures so single-branch clones can run parity checks without retired branch objects; a guard requires Git oracle revisions to be ancestors of HEAD. Read metadata stays bound to 0.6.23, with later-source metadata preserved as provenance. The guard also checks working-set pinned-tree calls, parity delegates and reference parameters.
- Read-loop fixer wave: retire obsolete exposed source without reintroducing stale pages, preserve overflow exposure debt, and certify explicit unavailable-read notices. Reserve retirement retains protected pages and pages lacking a valid omission representation.
- Read admission reserves bounded pending results, refuses unbounded producers, shares preparation's token authority, and resets at each sealed request. Snapshot failures use typed suspension and conservative read admission; cache proof failures retry plain layout once. Allocator requests price bounded execution/transcript variants and explicitly refuse incompatible stable-wire mode.
- Accepted historical source exposure remains valid for native edit anchors. Traceback protection follows workspace/edit authority; coverage heals before certification; every plan deferral has a wire notice; read facts describe the ranges actually attached, including after receipt compaction. Preparation audit events have explicit safe resume policies. Added regression coverage and a test-only view-ladder ownership contract; no production ladder hook exists on this base.
- Working-set item 3b switches ON requests to the allocator's certified provider wire, with read-only final validation and no legacy fitter/cache repair. Accepted assignments persist residency modes through journal/checkpoint replay; failed sends retain fresh exposure debt. Repeated full captures preserve native-batch idle accounting without unchanged stubs, and annotated read carriers share their exact payload instead of duplicating it. OFF request bytes remain unchanged from item 3a.
- Working-set item 3a adds a frozen complete-candidate renderer, floor-first core adapter and exact carrier certificate verifier in default-off shadow mode. Coupled host facts, notices, read truth, summaries and optional cache overlays are costed as full provider wires; SAFE_TAIL shadow plans report due-read coverage and typed infeasibility without changing legacy submissions.
- Read admission (A1b) measures the mandatory envelope instead of guessing it: note_provider_request records the sealed request (messages + tools, minus tool-role replies) and the fixed estimate is the larger of that measurement and the visible-messages estimate; callers with no messages and no sealed request get a two-frame-page allowance rather than the cap; a replayed cached page is charged against the batch allowance (read_admission decision CACHED). Recorded wire 0020 (r38g) has a 72 KB envelope under the 82 KB cap, which the 8 KB reserve understated by ~6x.
- Added opt-in read-time admission at the read boundary (kernel_read_admission, A1b): before capture, a fresh page is measured against the per-request fresh-exposure allowance (request byte ceiling minus a conservative mandatory-envelope estimate minus pages already admitted in the batch); an overflowing page is re-rendered shorter on a whole-line boundary with the existing continuation cursor, and a page with no admissible line returns REFUSED_ADMISSION with a resume cursor in the pager's own cursor wording. The read_admission journal event records allowance, admitted bytes and refused counts per request; BLOCKED is never raised from the read path. OFF is unchanged.
- Added the pure working-set allocator core (kernel_working_set_allocator): floor-first FLOOR_INFEASIBLE, greedy lexicographic domain restriction, and the A1b read-admission arithmetic. Not wired into any request path. Fresh slots are FIFO (G1, A1 batch order); carried slots never promote above their previous mode, before or after the prefix break; admit_read_lines gives whole-line admission so a shorter page ends on a valid cursor.
- Added opt-in read captures and read attempt/result audit events for source pages, shell reads, grep and check output, with typed outcomes and non-fatal capture failures, without changing read selection or request content.
- Working-set allocator item 2 (opt-in, shadow): journaled read obligation lifecycle rebuilt on continuation restart (post-checkpoint captures, INTERRUPTED trailing reads), plus typed resumable BLOCKED suspension plumbing (runtime_outcome suspended, exit 1); OFF behaviour unchanged.

## 0.6.44 (2026-11-14)

- Fixed: in a repository with more than 200 source files, a task that names no file and whose checks point at no file no longer stops before turn 1 asking for `--target` or `--edit`. The whole product set becomes the editable scope, unscoped like a small repository, and the row records how its scope was chosen in `scope_source` (`explicit`, `inferred`, `fallback_full` or `whole_repo`). In that case the edit contract carries a whole-product-set marker and a file count instead of the path list, so the frame stays small however large the repository is, any product file stays editable, source snapshots only re-read files that changed, and `public_tests` keeps at most 25 extra test files plus a `public_tests_omitted` count.

## 0.6.43 (2026-11-14)

- Fixed: the opt-in catalog full-coverage and cross-file index switches can now be set from the shell; they were documented but not forwarded to the engine.

## 0.6.42 (2026-11-14)

- Structural index: with `STATEFRAME_CATALOG_FULL_COVERAGE=on`, the catalog indexes every eligible source file instead of stopping at the first 512 in path order. What the model sees keeps the same 512-file budget, chosen by relevance (files the task names or prioritises, then their import neighbours, then path order), so files deep in large repos can now reach the model. The switch is off by default, and repos within the budget render the same bytes as before.

## 0.6.41 (2026-11-14)

- Engine scratch now follows TMPDIR or the run's temp root instead of the system /tmp, so killed runs no longer leave directories behind in /tmp.

## 0.6.40 (2026-11-14)

- Fixed: resuming a timed run preserves its declared allowance, keeping replayed requests byte-identical while remaining time stays private to the run record.
- Tests: the checkpoint write-safety fault fake accepts the objects argument that tree copies now pass.
- Tests: the silent-swallow allowlist row for the repair probe handler is re-keyed to its current body, with a specific reason.

## 0.6.39 (2026-11-14)

- Fixed: continuation objectives now keep long task specifications in bounded state, preserve the complete task in the request, and use bounded digests for oversized dependency keys.

## 0.6.38 (2026-11-14)

- Fixed: a long-running process now reloads the installation identity key when the key file is rotated, rewritten, or recreated with its home, so checkpoint redaction always covers the key on disk.
- Checkpoint recovery resolves current credentials from their configured source, records model-router probe provenance, redacts writer diagnostics, and stores append-only indexes in shared signed chunks.
- Refuse STATEFRAME_HOME inside a run directory or repository, and keep the installation identity key out of checkpoints, exports, and bundles.
- Tests: the stable-wire checkpoint fixture opts into the legacy direct-engine checkpoint path explicitly.

## 0.6.37 (2026-11-14)

- The shipped `r2hc3` profile now omits the tool-call ids (`history_digest.call_ids`) from the state-frame history digest sent to the model; `STATEFRAME_HISTORY_DIGEST_IDS=on` restores them. The ids stay in the host ledger and journal proofs, and a paired temperature-0 replay of 30 recorded steps showed model behaviour unchanged without them.

## 0.6.36 (2026-11-14)

- Fixed: clipped source previews now provide read-only recovery guidance, and edits copied from omission markers explain how to re-read the original source while preserving literal marker text in files.
- Tests: the host-provision tests read the run-environment-off notice from stderr, where it now goes.

## 0.6.35 (2026-11-14)

- Fixed: with `STATEFRAME_FINAL_CACHE_LAYOUT=on`, a tool result or assistant message that happened to contain the text `[CONTINUATION LIMITS |` or `[StateFrame authority]`, or a user message before the tool exchange that started with `[StateFrame]`, could end the run with "final cache authority is not unique or physically final" or "requires the canonical frame input". Both final-layout entry points now find the frame and the authority row by where the host placed them (the row before the tool exchange and the final row), and never read text inside assistant, tool or earlier user messages as a host marker. A host-owned frame or authority row that is genuinely malformed still fails as before.

## 0.6.34 (2026-11-14)

- Fixed: when a model response batches several whole-file `edit` calls to different files, the second and later calls are no longer refused with `prefix result differs from exact declared replacement`. The batch proof now replays an `edit` under whole-file authority as the complete-file replacement the executor actually wrote, including files with several top-level definitions; definition-level authority keeps the single-definition replay. Host journal metadata preserves the mode through capacity retries, and empty or whitespace-only replacements follow the executor's acceptance rules.

## 0.6.33 (2026-11-14)

- Fixed: grep no longer claims a symbol is absent after a search with no hits, while retaining positive definition locations. Empty results identify the pattern, scope and search mode, including when `|` was matched literally; regex searches keep matching alternatives by default.

## 0.6.32 (2026-11-14)

- Tests: the shipped-main allowlist covers the mutation boot and fetch entry points.
- Removed private provenance from source comments and regression test names and values.
- The running guide now documents `STATEFRAME_BOUNDARY_CHECKS` and `STATEFRAME_RESULTS_DIR` as profile-only settings and says what each one does.

## 0.6.31 (2026-11-14)

- Updated the isolated HTTP child import check to recognize its shared redirect and capacity helpers, verify both helpers in an installed wheel, and keep rejecting unavailable dependencies.
- Fixed the llama.cpp wire-seal regression test to compare requests before and after provider normalization in the same run, so intentional prompt and tool-schema updates no longer look like seal regressions.

## 0.6.30 (2026-11-14)

- Refusals, fallbacks and degrades now say why: budget and cap refusals with the measured value against the limit, evictions and omissions naming what was dropped, failed-open frame paths, tokenizer fallbacks, and seal or containment failures. Nothing on a healthy run prints at the default level.
- Timeouts of probes, model requests, git queries and test runs log one line naming the limit, its value and the setting that overrides it, if there is one.
- A memory stop of a check now says which kind it was: a measured overrun (WARN, memory used against the limit in bytes), a supervisor error (ERROR, with the error), or routine cleanup of leftover processes after the check exited (INFO). Cleanup is no longer reported as a memory kill, and the SIGKILL wait is no longer shown as a limit.
- Process kills now report who was stopped, by which part of the engine, why (the measured value against its limit, or the deadline) and how long it ran. Each cause prints one `[stateframe] WARN` or `[stateframe] ERROR` line per run and lands in the run journal.
- Failed process containment and hook or HTTP timeouts now log their reason once per run instead of failing silently.
- New `--log-level` flag and `STATEFRAME_LOG_LEVEL` setting (error, warn, info, debug; default warn). `summary.json` gains a `problems` section with a count per cause and the first occurrence, printed at the end of the run. Request bytes are unchanged.

## 0.6.29 (2026-11-14)

- Fixed: when the engine cannot tell whether a test run covered every declared selector, it now withholds the completion hint and logs the error type instead of assuming full coverage.

## 0.6.28 (2026-11-14)

- Tests: the private-fields wire-identity test covers the kill-attribution fields and its process double matches the current status reads.

## 0.6.27 (2026-11-14)

- Fixed: the [CONTINUATION LIMITS] line no longer renders the live wall-clock countdown (`sandbox_seconds_remaining=02372.2 (about 0040 minutes left, ~---- turns at your pace)`); it states the run's declared allowance (`limited (wall allowance 2400s)`, or `unbounded`) and its admission text no longer depends on the clock, so two same-seed runs, or a run and its resume, send byte-identical requests and the cached prompt prefix survives. The deadline still stops the run. The engine child records the live seconds left in a private `NNNN.time-left.json` next to each request; resume reads that first and the legacy countdown text for older tapes. New spec environment key `STATEFRAME_RUN_TIME_ALLOWANCE_S` (the run's --timeout). A whole-request class test runs the scripted example twice under different clocks and requires identical bytes.

## 0.6.26 (2026-11-14)

- Changed the shipped r2hc3 profile default: terminal lattice is now ON; lost/wrong terminal fields fell from 17 to 0 over n=10 writer sequences, with 9/9 CLI solves unchanged and identical request bytes.

## 0.6.25 (2026-11-14)

- Experimental opt-in `STATEFRAME_UNIT_COALESCE=on` (requires `STATEFRAME_UNIT_PLAN_V2=on`): merge failed producer/consumer seams with bounded pooled repair attempts, retain fresh named gate evidence and passed-unit progress, and stop retries after merged-unit escalation. Off by default pending live A/B validation.
- Tests: request-path helpers may not shadow random API names; the planner v2 preview helper is renamed accordingly (request bytes unchanged).

## 0.6.24 (2026-11-14)

- Planner v2 and seam recall can now be turned on: STATEFRAME_UNIT_PLAN_V2 and STATEFRAME_SEAM_RECALL accept on/off.

## 0.6.23 (2026-11-13)

- Added an opt-in, read-only cross-file index of a repo (definitions with signatures, imports, references, scope-aware name resolution and dangling-reference detection), off by default behind `STATEFRAME_CROSSFILE_INDEX` and not yet used by any engine step.
- Added an opt-in existence check that reports imports and uses of repo symbols an edit left pointing at nothing, including importers of a renamed or deleted definition, off by default behind `STATEFRAME_CROSSFILE_EXISTENCE_CHECK` and not yet called by the engine.
- Opt-in with `STATEFRAME_SEAM_RECALL=on`: cross-file seam checks can follow a local variable to its class through a shared cross-file index, so a renamed field is caught even when the consumer never names the class. Off by default; nothing calls it yet.
- Opt-in with `STATEFRAME_UNIT_PLAN_V2=on`: multi-unit build tasks get a unit plan ordered by real provider-to-consumer references (not test co-occurrence), covering every project file the tests import and merging mutually dependent symbols into one joint unit. The current-unit pointer moves on only after the unit's tests and the cross-file seam check pass. Falls back to the old planner when no cross-file index is available. Off by default.
- Added an opt-in signature check that reports callers an edit left inconsistent with a changed function signature (added required parameter, removed or renamed parameter, positional made keyword-only) and stays quiet for callers that still fit, off by default behind `STATEFRAME_CROSSFILE_SIGNATURE_CHECK` and not yet called by the engine.

## 0.6.22 (2026-11-13)

- Fixed: a run no longer stops with `final source delivery lost after owner admission` when request fitting defers a required source file after the request's source receipt was already recorded. The post-admission check now judges each page on its own evidence (a page complete on the wire counts as delivered even when the receipt as a whole failed, and a page the wire's deferral notice declares deferred is not lost even when a second, later deferral keeps the receipt from verifying it) and journals a late or unqualifiable deferral as a typed `harden8_advisory_failure` naming the deferred paths and the reason. It still stops when a previously delivered page is neither on the wire nor named by a deferral notice that is actually on the wire, when admission dropped the `read` tool while pages are deferred, or when the final receipt failed for any reason other than the deferral itself (those failures are not reconciled and keep the fail-closed stop).

## 0.6.21 (2026-11-13)

- Fixed: with `--json`, stdout is always exactly one JSON document. The "run environment off" notice now goes to stderr, and argument errors, startup refusals, resume refusals and interruptions print a JSON error object.

## 0.6.20 (2026-11-13)

- Fixed: the profile switch `STATEFRAME_ROUTE_BUDGET` is renamed to `STATEFRAME_ROUTEBUDGET_MODE`; the old name is still accepted but deprecated in profiles and the environment, with a one-line stderr warning. The new name wins when both are set, with a warning that the old name was ignored. This avoids treating the engine switch as a per-role model setting in the `STATEFRAME_ROUTE_` namespace, which previously crashed the CLI when profile switches were exported.

## 0.6.19 (2026-11-13)

- Test results now say how many of the task's declared checks a run covered (the denominator is the task declaration, coverage is counted from the selectors that actually executed and refused selectors never count). A run that covers only part of the declaration is reported as a partial pass everywhere: the delivered result, the test action receipt, the frame and automatic verification agree, `done` is not suggested, no green fact is recorded, and the flag survives a continuation restart.

## 0.6.18 (2026-11-13)

- A run that reads without editing or checking now gets one directive nudge after 35 turns (was step 100, which arrived after the time budget was spent) that names how many files it read, the most re-read files, and the required check to work toward; set `STATEFRAME_ZERO_PROGRESS_NUDGE_STEP` to change the step. Runs that already edited or checked never see it.

## 0.6.17 (2026-11-13)

- Fixed: successful nonempty reads of source absent from the submitted request are budget-exempt recovery reads, counted separately; visible pages and clipped windows retain revision-bound line/column coverage across annotations and queued-call resume, and recovered bytes cannot claim novelty again.

## 0.6.16 (2026-11-13)

- Fixed: the stable StateFrame system-message prefix was sent twice in every request under the shipped profile (once as the prefix and once embedded in the operating instructions). It now appears exactly once, at the start of the system message, saving about 1 KB per request; a test rejects any repeated block inside the system message.

## 0.6.15 (2026-11-13)

- The host records `final_product_no_candidate` (and its `terminal_outcome_recorded` companion) through the open journal from a terminal-fact hook inside `finish()`, ahead of `attempt_terminated`, instead of after the writer closed; the `post_finish_facts.jsonl` sidecar and its stderr note remain only for a writer that is genuinely unusable, so vitals, audits and replay now see the fact.

## 0.6.14 (2026-11-13)

- View ladder renderer (`engine/kernel_view_ladder/`): pure, deterministic `[read view]` carriers for the range/relevant, symbols/outline and stub rungs of a delivered read, with exact line slices of the delivered text, explicit `omitted:` records, `L<a>-<b>` anchors on every structure row, a one-line difflib change notice and the `READ_RESULT_DEGRADED sha= lines=` stub statement. Not wired into the request path yet; nothing on the wire changes.
- View ladder: `kernel_view_ladder/relevance.py` selects the lines a FOCUS (`relevant`) view keeps from an older read: seeds in priority order (model-chosen ranges, closure units and requested ranges, failing frames and tests, edited definitions, ticket symbols and literals, then one-hop call sites), filled against a byte budget, merged within two lines, labelled `observed`/`resolved`/`unresolved`, and frozen per artifact revision so a rendered view never changes across requests. Pure module, not yet wired into the request diet.

## 0.6.13 (2026-11-13)

- The ideal-path final verification answer now asks for its evidence before the `outcome` choice (outcome is the last property and last required key).

## 0.6.12 (2026-11-13)

- Fixed: during a tokenizer outage, a cache-friendly request that was exactly counted before its final layout is no longer dropped to the plain request because the whole body is re-estimated from bytes. Only the added or replaced parts are estimated, at the most conservative byte ratio plus a fixed margin per splice; any other change still falls back to the plain request.

## 0.6.11 (2026-11-13)

- Tool receipts are now labelled by what actually happened: a test run that executed and reported failures is RED, a successful list_files or grep is APPLIED, and only calls refused before dispatch are REJECTED (errored runs are ERROR).

## 0.6.10 (2026-11-13)

- Fixed: with `--timeout`, the engine now stops its model loop a finalize reserve (10% of the limit, at most 120 s) before the run deadline, so it can seal and export its result instead of being killed at the same instant.

## 0.6.9 (2026-11-13)

- Resuming a run that did not use stable wire no longer reports an unfaithful resume after a file was moved or deleted. Replay treated every recorded request as a stable-wire fallback, which skipped source-window ordering, so the first request built live after replay listed its source windows in a different order from the one that was in flight.

## 0.6.8 (2026-11-13)

- Fix: a broken engine install that cannot import the hypothesis projection now fails loudly instead of silently dropping the hypothesis block from the lean state frame.
- Fix: `decision_continuity_revision_unavailable` journal events now carry a reason (lookup failure, multi-part revision, or no revision recorded).
- Fix: the decision handoff now marks a decision as stale when a later edit invalidated it, and shows the revision it was based on instead of the current one.
- The decision handoff now reads "STALE since edit to <files>; recheck" for invalidated decisions, and decision snapshots record a `bound_revision` (shown as a 12-character prefix) for the revision each decision was written against; older snapshots without it show "revision unknown".
- Fixed Linux sandbox parity, tokenizer replay, and security tests with a shared-memory pytest basetemp by keeping sandbox-visible fixtures on disk and pinning the scripted provider dialect; probe test budgets now honor `SF_TEST_TIMEOUT_SCALE`.
- Final tool-surface rebinding now carries owner presentation only when its saved continuation limits and evidence pin still match the rebound contract. Tokenizer replay tests use compact tapes to avoid an unrelated capacity stop; healthy parity still compares exact request bytes after proving the current intake orientation and its task digest are the only additions to the immediate base.
- Parity tests in branch-only clones now choose the nearest remote ancestor before falling back to a release commit; this avoids comparing pre-orientation release requests with the current base when `origin/main` is absent.
- Branch-only local clones now use the first parent for immediate-base parity when their single remote ref points at HEAD; this keeps the byte assertion anchored to the same tree selected in the source clone. The tokenizer byte check compares that base directly when it already has the intake block, while retaining proof of the addition for older bases. Local baseline commands have scaled time limits and fail on timeout.
- Token metering now memoizes the countdown-canonical tokenization text of an unchanged request body behind the existing structural-stamp guard and reuses the digest of the last measured text, so re-measuring an unchanged candidate no longer rebuilds and re-hashes it (about 3.5 ms to 0.9 ms per repeat on a 120-message body). Token counts, fit decisions and request bytes are unchanged.
- Checkpoint saves walk the environment tree with one stat per unchanged file instead of three (about 2.7x faster on a 9,000-file tree), and files that changed since the previous checkpoint go into a per-run content-addressed store under `checkpoints/env-objects` that snapshots hard-link and that is pruned when no checkpoint references an object. Saves were already limited to one per new model send; resume output is unchanged and is now covered by a SIGKILL replay test.
- Replay and checkpoint refusals now explain that this version cannot replay the recording and tell you to start a fresh run, including in the final CLI summary and JSON output.
- Fixed: check receipts now size their stdout, stderr and assertion context from the same normalised text the model sees (durations and object addresses masked), so a rerun's wall-clock time no longer changes the receipt line or the evidence pin on the wire; same-seed requests are byte-identical again and the cached prompt prefix survives a check.
- Fixed: strict-provider proposal side-calls require operator-confirmed `REACT_REASONING_EFFORT=none` before dispatch instead of sending an unrequested reasoning parameter. Dialect probes do not prove model reasoning support. Explicit reasoning-off survives conversion, refitting and transport retries without weakening the side-call validator; the provider summary reports when strict side-calls are refused.
- Keep recorded stable-wire trims intact after checkpoint restore so repeated resumes rebuild the same request even when token estimates change.
- Rebuild stable-wire initial allocations from recorded candidate selections so replay preserves request bytes when tokenizer counts change.
- Preserve faithfully rebuilt stable-wire requests during replay qualification even when the replay tokenizer reports a larger request.
- Keep source-marker lookalikes as ordinary request content and cover frame order and replay safety with regression tests.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, a request whose newest user message sat just before the tool result could end the run with "newest user suffix changed during allocation". The stable-wire projection moved that message into the cached prefix, ahead of the source windows. Only the stable preface (system, task and anything before the first window) stays in the cached prefix now; every later per-request message keeps its recorded order after the cache boundary, and the canonical view restores it before the frame. A projection whose canonical view would still reorder messages falls back to the plain wire with the reason `projection_reorders_messages` on the `stable_wire_failed_open` event, and a changed newest user turn re-prepares the request once instead of ending the run.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, a send whose new cache layout landed a little over the request envelope was sent in the plain layout, which is a full cache miss after the system message and tools (5 of 16 sends in one live run). The `[Source windows status]` message repeated every current window's 64 character revision and line ranges, which each window already states, so it now names a current window by its path and keeps the revision and ranges only for retained windows. A trim that landed short is now repeated with the running reserve, up to three times, instead of failing open after the first one. The `stable_wire_failed_open` event also reports the measured prompt tokens, bytes, ceilings, measurement method, the cause, and how many trims were attempted (numbers and flags only).
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, a new cache layout for retained-window headroom, a re-rendered window, or the request envelope now keeps the longest prefix of the previous window layout that still fits, in the same order, and appends the remaining current windows in first-seen order. It used to re-sort every current window by first-seen order, so windows that left and came back pushed the first changed byte to window 1 or 2 and the cached prefix fell to about half. The longest prefix is found with a binary search, so it costs a few extra token measurements. Resume replays the same kept prefix the recorded request carried. A change to the task, edit authority, tools, profile or switches still starts a first-seen layout. The `stable_wire_epoch` event reports `kept_prefix_windows` and `retain_prefix`.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, a change to the stable `[StateFrame]` content no longer starts a new cache layout. The frame follows the source windows, so it can only change bytes from itself onward; relaying the windows on every frame change re-sorted them and moved the first changed byte to the first window. A new layout now starts only when the task, edit authority, tool list, profile, or switches change, or a delivered window re-renders.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, the deferred required source paths notice, the dropped source ranges notice, and `[Host fact]` rows no longer sit ahead of the source windows, where their per-send changes stopped a prefix-caching server from reusing anything past the task message. They now follow the windows with the other per-send rows, with the same wording, so the cached head grows with each new window.
- Add `STATEFRAME_STABLE_WIRE_RETAIN_PREFIX` (on or off, default off). Off keeps only windows that are still current and unchanged in the kept prefix and stops at the first one that left. On also keeps windows that are no longer current, as long as the retained tokens stay within `STATEFRAME_STABLE_WIRE_HEADROOM`, which keeps the cached prefix longer but carries stale windows. It only matters with `STATEFRAME_STABLE_WIRE=on`.
- Fixed: with stable wire off nothing changes. With it on, the final-layout trim can now be requested up to 3 times instead of once before the request fails loudly.
- Fixed: Stable wire: a resumed send now checks that its source window rows equal the recorded ones on every layout path. When they differ it emits a `stable_wire_replay_mismatch` event (counts and reason only) and falls back to the plain body with reason `replay_layout_mismatch`, instead of silently sending a different stable layout. Sends with no recording behave as before.
- Fixed: Stable wire no longer ends the run when a delivered source window comes back with different source lines under the same path, revision and ranges. The window gets a new layout in a fresh epoch, the same as metadata drift, and the check is skipped when a structural rebase discards the previous layout. The final source-delivery proof is unchanged.
- Note: stable-wire recordings made before this release do not resume byte-exact, because the `[Source windows status]` row format changed.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, a resumed send that needed trims to fit now repeats the same trims, with the same reserves in the same order, and checks the recorded source windows after each one. Before, it skipped the trims, missed the fit and quietly fell back to the plain layout.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, only the host's own notice rows move behind the source windows. A tool reply or other exchange message whose text happens to start with a notice header now stays where it is, so it no longer breaks the request order and fails verification.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, rows are treated as host notices or source windows only when the host built them, not because of their text or name. A model reply or tool output that starts with a window or notice header is now left alone instead of ending the run, a named host row no longer stays in the cached prefix when its text changes, and a newest user message that looks like a notice keeps its place. A layout that would move the frame past an earlier message falls back to the plain layout. Stable-wire recordings and checkpoints from earlier builds start a fresh layout or fall back instead of resuming.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, each send now records the trim reserves it used (numbers only), and a resumed send replays exactly those trims instead of measuring again. It then checks the final windows and layout epoch against the recording. Before, a different or missing tokenizer on resume could produce a different request or a quiet fallback. Recordings without this data keep the old check and fall back on any difference.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, a model or tool reply that starts with `[StateFrame]` no longer counts as a second frame and ends the run. The host frame is found by where the host put it, and any text from the model or a tool is left alone. A change to the system or task message now starts a new layout epoch, so the cached prefix is never reused across it.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, the trim record now also lists which optional rows each trim removed (indices and ids, no content), and a resumed send removes exactly those rows instead of measuring again. A different tokenizer on resume used to keep a row the live send had dropped. A trim the record cannot describe falls back to the plain layout, and an unknown id is reported and falls back too.
- Whole-request wire bytes, sorted character counts and canonical identity digests are memoized behind a structural guard, so an unchanged candidate body is serialized once per encoding instead of eight times per final allocation; request bytes are unchanged and any in-place edit forces a fresh serialization.
- The environment seed digest is cached on disk under the StateFrame cache directory, keyed by the source root, entry count, total size and newest mtime/ctime, so unchanged environments skip the full content hash on every run; any file change recomputes it and the post-copy integrity check still hashes in full.
- Fixed: the empty-file fix announced in 0.5.13 was missing from that release's code; it is included now. Runs on repositories with empty source files no longer stop when they outgrow the request cap.
- The continuation journal now encodes each record once for its hash and its written line, and defers the fsync of `turn_timing` and `action_envelope_metrics` rows to the next durable row, `sync()` or close, only until the first resume checkpoint exists. Every receipt, mutation, seal, checkpoint, request and dispatch row is still fsynced before `emit` returns; `SF_JOURNAL_GROUP_COMMIT=0` restores per-row fsync.
- Continuation consumers receive durable journal records through bounded in-memory cursor fanout; restart and cursor gaps retain verified disk replay, with journal bytes and checkpoint content unchanged.
- Fixed: engine runs no longer write react_live.log or receipts under the installed package or src/; they go to the run directory (or STATEFRAME_RESULTS_DIR, else a temp dir).
- A native tool-call batch now prepares once per model response: queued sibling actions settle their step, receipts, live state and lineage through a lean boundary instead of rendering a full request whose body was discarded. The request actually sent is byte-identical; the discarded `request_prepared`, `history_decision`, `selection_decision`, `exposure_composition` and `tokens_row6_delivery_audit` records for queued siblings are no longer journaled.
- Fixed: a run could stop with FrameFit5ImpossibleMinimum even though its exactly measured request fit the model context.
- Cache-friendly requests now reserve space for layout overhead and refit when needed. Source windows keep their first-delivered order across requests, with newly selected windows appended at the end. Priority still determines which windows are selected.
- A check killed by a signal now names the exact limit that stopped it, such as `RLIMIT_CPU=3600s`. A kill that none of the check's limits explains is reported as external, with the CPU time the check had used, instead of being guessed as a CPU or memory limit, and the model is told to re-run the check.
- The CPU-time limit on checks is now a runaway backstop of 3,600 CPU seconds per process (was 300 for public checks and 30 for supervised commands), configurable with `STATEFRAME_PUBLIC_CHECK_CPU_SECONDS` in a custom profile.
- Session shutdown no longer kills a slow execution supervisor on elapsed time. It is killed only when its processes show no CPU progress and no member changes for a load-scaled window, and the kill is logged with the reason.
- Fixed: with `STATEFRAME_BOUNDARY_CHECKS=on`, a task whose public files include non-Python files such as `TASK.md` or `pyproject.toml` no longer loses its boundary checks to an "unsafe public boundary path" error. Those files are skipped as context; unsafe paths are still refused.
- Fixed: `STATEFRAME_STABLE_WIRE=on` no longer ends a run when a source window's metadata re-renders. When a file the model already read is shown again with the same lines but updated window details (such as who requested it), StateFrame starts a fresh cache layout. A window whose source lines changed without a new revision is still refused.
- Fixed: runs on repositories containing empty source files (for example an empty __init__.py) no longer stop before the first request.
- Mutation helpers now start with an empty session keyring and cannot read or create kernel keys through keyring system calls.
- Mutation file grants now treat bracketed names literally and keep single-star patterns within one directory, preventing unintended reads and edits.
- Supervisor shutdown continues cleanup after a stop timeout; mutation files are removed only after process exit is verified, and a later close retries unfinished cleanup.
- Input snapshots now refuse files changed while being read, even when the file size stays the same.
- Refused mutation calls no longer keep copies of smoke inputs or other temporary input snapshots after their launch budget is exhausted.
- Mutation edits now refuse a write if its parent directory moves or is replaced before the file is changed.
- Failed mutation input snapshots now remove partial files and report the original disk error, even if cleanup also fails.
- Mutation helpers now get their full running time after sandbox startup; a stalled startup is stopped separately with a clear refusal.
- Expanded the mutation guide with the complete CLI surface, refusal codes and enforced limits, and added a Linux quickstart that exercises a shipped helper.
- Mutations 0.5.0 hardening: host-owned mem/wall/cpu ceilings, truncated output counts as overflow, fresh survivor snapshot with Z/X/x terminal, broker CA symlink targets bound read-only, broker connects to the vetted address directly, and fail-closed resume after mutation interruption.
- Mutations 0.5.0 Linux fixes: authorize test-environment StateFrame editable imports, preserve committed edits through replay, keep disabled hooks disabled after reattachment, retry validated addresses in the mutation broker only while ordinary fetch retains its first-vetted-address behavior and refusal text, bind the loader cache read-only, expose Python's compiled CA roots to the HTTPS broker, skip generic PATH executable scans for exact probes, keep managed probe descendants in a trackable launch session, and expose the direct engine identity early in argv while preserving selected interpreter and venv behavior.
- 0.5.0 Mutations: add the opt-in prebuilt and authored mutation platform, including Linux sandboxing, host-brokered public web access, packaging checks, and regression coverage.
- Fixed wheel and sdist packaging so installed prebuilt mutation units include their fixture files; the installed release gate now checks mutation selftest success on Linux and clean platform refusal elsewhere.
- Mutation frames can propose one format-matched prebuilt reader for an admitted task input, with a schema-valid call and a deduplicated proposal event.
- Linux launch identity is recorded after the final sandbox exec; proposed reader calls now include and validate the `in0` trigger binding through the engine use contract.
- Add mutation units (`--mutations off|prebuilt|authored`, `STATEFRAME_MUTATIONS`, off by default): small one-shot Python helpers the engine runs in their own single-process sandbox on bounded, read-only input snapshots, with no direct network, nothing writable and no fork or exec. With mutations off, model request bytes and tool behavior are unchanged.
- `prebuilt` offers eight shipped, digest-pinned helpers (file facts, structured peek, archive list, SQLite peek, snapshot diff, structured grep, log watch, HTML extract). `authored` also lets the model write a helper inside a short authoring frame; the host validates it, smoke-runs it on admitted inputs and repairs it as new revisions. `submit` accepts just the handler code, and a malformed call returns the exact usage.
- Web access (`--mutation-network public-web`, through a host broker, also requiring `--shell-network full`) and repository edits (`--mutation-write GLOB`, applied after the helper exits and its cleanup is verified) are separate grants. The host validates the full proposal set and attempts to roll back its replacements if a write-time conflict occurs; an unprovable rollback refuses recovery. Units can never write test or interpreter startup files. Results are untrusted observations and never satisfy a check or completion.
- Every launch is registered before the helper may run. A run start or resume sweeps that run's existing runtime root, while `stateframe mutations prune` attempts cleanup across stale roots. Cleanup after a crash or power loss is attempted with recorded identity checks; roots whose process identity cannot be proved remain and are reported as unresolved. Interrupted-run recovery has not been demonstrated. Hard per-run budgets cover helper launches, CPU, wall time, bytes, fetches and edits.
- New `stateframe mutations` commands: `list`, `show`, `enable-level`, `selftest`, `doctor`, `retain`, `remove`, `promote` and `prune`. Mutation execution is Linux-only in this release; macOS is planned. Non-Linux mutation requests and attachments are refused at startup, while `list`, `show` and `doctor` report the platform limit.
- On Linux, a standard-library extension whose shared libraries are missing (for example `_tkinter` on `python:slim` images) is left out of the mutation sandbox and reported by `stateframe mutations selftest`, instead of making mutations unavailable on that host. A unit that imports it gets an error naming the extension and its missing libraries.
- Fixed: a sandbox monitor could kill another engine's new sandbox (its supervisor launcher then exited 137). Monitors recognised a sandbox's private PID namespace by its number, which the kernel reuses once that namespace ends. They now hold the namespace open while they compare by that number, and refuse, with an error log, any process older than the sandbox.
- Fixed: checks and startup probes no longer die with exit 137 on a loaded host because StateFrame killed its own slow sandbox. Session cleanup now waits for the supervisor to finish, and kills it only if it is still running and has stopped answering after a load-scaled wait. A child that outlives its parent process is matched to its job before the session is stopped as an escape. A startup probe killed by cleanup is retried and reported as host load, not as a broken interpreter.
- Fixed: on Linux, checks and exec-session commands that run Go or Node programs no longer die at startup. StateFrame no longer caps their virtual address space (`RLIMIT_AS`), which those runtimes reserve far beyond what they use. The memory budget itself is unchanged and still enforced. This removes the matching entry from `KNOWN_LIMITATIONS.md`.
- Linux memory limits for checks and exec-session commands use cgroup v2 `memory.max` (with swap verified off) when StateFrame runs as the only process family in a delegated, writable cgroup: it moves itself into a `supervisor` child it creates, enables the `memory` and `pids` controllers on the parent and gives each command its own sibling group. In every other case, including a cgroup shared with a calling shell or a pipeline sibling, it falls back to `RLIMIT_DATA` plus the existing aggregate RSS supervisor, which also kills shared and memfd memory above the budget. The mechanism used is recorded in the run journal and private receipts only; request bytes are unchanged.
- Security: StateFrame now reuses a `supervisor` cgroup only when the current process proves it created that leaf. A pre-existing operator `supervisor` keeps its `memory.max` and `pids.max` limits inherited by commands, with StateFrame's `RLIMIT_DATA` plus RSS fallback still applied.
- Changed default: the file-size limit for `run_sandboxed` and `sandboxed_popen` callers that omit `file_bytes` (checks and other sandboxed commands) rises from 8 MiB to 64 MiB, so a cold Go build can write its archives. Callers can still set `file_bytes`; explicit file-size budgets elsewhere are unchanged.
- Linux fallback memory checks now count page-table allocations as well as resident process memory, keeping large read-only mappings within the configured budget.
- Fixed: an interrupted check now cleans up its supervised child processes and reports the original interruption instead of stopping during cleanup.
- Fixed: StateFrame now enforces Linux memory limits when launched in a delegated systemd scope, while safely falling back if unrelated processes share that scope.
- Checkpoint resume stays fail-closed for journal tails that contain a memory-enforcement kill, since restore does not replay that supervisor result.
- The memory supervisor no longer kills or fails a healthy check because of timing. A process exiting mid-sample, a torn status read, or slow process accounting under memory pressure now skips that sample and measures again. Post-exit verification waits for the supervisor's verdict instead of failing after 15 seconds. A check is killed for memory only on a measured over-budget reading, and the execution record now names why a check was stopped (`memory_limit` or `supervisor_error`) along with any skipped samples.
- Resumed runs now measure rebuilt requests the same way the original attempt did while the tokenizer endpoint is down. The tokenizer retry schedule counts requests only, so time spent waiting on the model no longer changes which history gets compacted.
- Tests: keep strict-provider interpreter wrappers and determinism planted engines in managed `/tmp` directories so `/dev/shm` test roots remain usable when isolated probes replace `/dev`.
- Fixed: runs on repositories with empty source files (any language, with or without a parser installed, in LEAN mode too) no longer stop partway through with `final cache layout source proof failed` once a request outgrows its byte cap; an empty file is proven by its revision alone, is never put on the deferred-read list, and a file emptied by an edit mid-run is handled the same way.
- Fixed: a run that finished on its first green host check could crash at the finish line with `TypeError: Object of type CheckReceipt is not JSON serializable`. Host check receipts now enter the pass-gate and request evidence digests in their journaled form; digests of runs without host receipts are unchanged.
- Turn timing now attributes overlapping spans with a sweep-line, preserving the existing timing event and host span output while avoiding quadratic work as span counts grow.
- Resumed runs now retry a changed, unanswered request live and record why it was discarded, while refusing to replay a completed response for a changed request.
- Model requests now retry transient connection failures before any response bytes arrive, with a bounded backoff and the same request identity; `STATEFRAME_TRANSPORT_MAX_ATTEMPTS` and `STATEFRAME_TRANSPORT_BACKOFF_S` can tune the limits. Partial responses and HTTP 4xx remain terminal.
- Fixed: green lock captures the starting workspace binding during run startup; genuine binding failures now include a short diagnostic category without exposing paths or contents.

## 0.6.7 (2026-11-13)

- Fixed Linux sandbox parity, tokenizer replay, and security tests with a shared-memory pytest basetemp by keeping sandbox-visible fixtures on disk and pinning the scripted provider dialect; probe test budgets now honor `SF_TEST_TIMEOUT_SCALE`.
- Final tool-surface rebinding now carries owner presentation only when its saved continuation limits and evidence pin still match the rebound contract. Tokenizer replay tests use compact tapes to avoid an unrelated capacity stop; healthy parity still compares exact request bytes after proving the current intake orientation and its task digest are the only additions to the immediate base.
- Parity tests in branch-only clones now choose the nearest remote ancestor before falling back to a release commit; this avoids comparing pre-orientation release requests with the current base when `origin/main` is absent.
- Branch-only local clones now use the first parent for immediate-base parity when their single remote ref points at HEAD; this keeps the byte assertion anchored to the same tree selected in the source clone. The tokenizer byte check compares that base directly when it already has the intake block, while retaining proof of the addition for older bases. Local baseline commands have scaled time limits and fail on timeout.

## 0.6.6 (2026-11-13)

- Token metering now memoizes the countdown-canonical tokenization text of an unchanged request body behind the existing structural-stamp guard and reuses the digest of the last measured text, so re-measuring an unchanged candidate no longer rebuilds and re-hashes it (about 3.5 ms to 0.9 ms per repeat on a 120-message body). Token counts, fit decisions and request bytes are unchanged.

## 0.6.5 (2026-11-13)

- Checkpoint saves walk the environment tree with one stat per unchanged file instead of three (about 2.7x faster on a 9,000-file tree), and files that changed since the previous checkpoint go into a per-run content-addressed store under `checkpoints/env-objects` that snapshots hard-link and that is pruned when no checkpoint references an object. Saves were already limited to one per new model send; resume output is unchanged and is now covered by a SIGKILL replay test.

## 0.6.4 (2026-11-13)

- Replay and checkpoint refusals now explain that this version cannot replay the recording and tell you to start a fresh run, including in the final CLI summary and JSON output.

## 0.6.3 (2026-11-13)

- Fixed: check receipts now size their stdout, stderr and assertion context from the same normalised text the model sees (durations and object addresses masked), so a rerun's wall-clock time no longer changes the receipt line or the evidence pin on the wire; same-seed requests are byte-identical again and the cached prompt prefix survives a check.

## 0.6.2 (2026-11-13)

- Fixed: strict-provider proposal side-calls require operator-confirmed `REACT_REASONING_EFFORT=none` before dispatch instead of sending an unrequested reasoning parameter. Dialect probes do not prove model reasoning support. Explicit reasoning-off survives conversion, refitting and transport retries without weakening the side-call validator; the provider summary reports when strict side-calls are refused.

## 0.6.1 (2026-11-13)

- Keep recorded stable-wire trims intact after checkpoint restore so repeated resumes rebuild the same request even when token estimates change.
- Rebuild stable-wire initial allocations from recorded candidate selections so replay preserves request bytes when tokenizer counts change.
- Preserve faithfully rebuilt stable-wire requests during replay qualification even when the replay tokenizer reports a larger request.
- Keep source-marker lookalikes as ordinary request content and cover frame order and replay safety with regression tests.

## 0.6.0 (2026-11-13)

- Fixed: with `STATEFRAME_STABLE_WIRE=on`, a request whose newest user message sat just before the tool result could end the run with "newest user suffix changed during allocation". The stable-wire projection moved that message into the cached prefix, ahead of the source windows. Only the stable preface (system, task and anything before the first window) stays in the cached prefix now; every later per-request message keeps its recorded order after the cache boundary, and the canonical view restores it before the frame. A projection whose canonical view would still reorder messages falls back to the plain wire with the reason `projection_reorders_messages` on the `stable_wire_failed_open` event, and a changed newest user turn re-prepares the request once instead of ending the run.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, a send whose new cache layout landed a little over the request envelope was sent in the plain layout, which is a full cache miss after the system message and tools (5 of 16 sends in one live run). The `[Source windows status]` message repeated every current window's 64 character revision and line ranges, which each window already states, so it now names a current window by its path and keeps the revision and ranges only for retained windows. A trim that landed short is now repeated with the running reserve, up to three times, instead of failing open after the first one. The `stable_wire_failed_open` event also reports the measured prompt tokens, bytes, ceilings, measurement method, the cause, and how many trims were attempted (numbers and flags only).
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, a new cache layout for retained-window headroom, a re-rendered window, or the request envelope now keeps the longest prefix of the previous window layout that still fits, in the same order, and appends the remaining current windows in first-seen order. It used to re-sort every current window by first-seen order, so windows that left and came back pushed the first changed byte to window 1 or 2 and the cached prefix fell to about half. The longest prefix is found with a binary search, so it costs a few extra token measurements. Resume replays the same kept prefix the recorded request carried. A change to the task, edit authority, tools, profile or switches still starts a first-seen layout. The `stable_wire_epoch` event reports `kept_prefix_windows` and `retain_prefix`.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, a change to the stable `[StateFrame]` content no longer starts a new cache layout. The frame follows the source windows, so it can only change bytes from itself onward; relaying the windows on every frame change re-sorted them and moved the first changed byte to the first window. A new layout now starts only when the task, edit authority, tool list, profile, or switches change, or a delivered window re-renders.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, the deferred required source paths notice, the dropped source ranges notice, and `[Host fact]` rows no longer sit ahead of the source windows, where their per-send changes stopped a prefix-caching server from reusing anything past the task message. They now follow the windows with the other per-send rows, with the same wording, so the cached head grows with each new window.
- Add `STATEFRAME_STABLE_WIRE_RETAIN_PREFIX` (on or off, default off). Off keeps only windows that are still current and unchanged in the kept prefix and stops at the first one that left. On also keeps windows that are no longer current, as long as the retained tokens stay within `STATEFRAME_STABLE_WIRE_HEADROOM`, which keeps the cached prefix longer but carries stale windows. It only matters with `STATEFRAME_STABLE_WIRE=on`.
- Fixed: with stable wire off nothing changes. With it on, the final-layout trim can now be requested up to 3 times instead of once before the request fails loudly.
- Fixed: Stable wire: a resumed send now checks that its source window rows equal the recorded ones on every layout path. When they differ it emits a `stable_wire_replay_mismatch` event (counts and reason only) and falls back to the plain body with reason `replay_layout_mismatch`, instead of silently sending a different stable layout. Sends with no recording behave as before.
- Fixed: Stable wire no longer ends the run when a delivered source window comes back with different source lines under the same path, revision and ranges. The window gets a new layout in a fresh epoch, the same as metadata drift, and the check is skipped when a structural rebase discards the previous layout. The final source-delivery proof is unchanged.
- Note: stable-wire recordings made before this release do not resume byte-exact, because the `[Source windows status]` row format changed.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, a resumed send that needed trims to fit now repeats the same trims, with the same reserves in the same order, and checks the recorded source windows after each one. Before, it skipped the trims, missed the fit and quietly fell back to the plain layout.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, only the host's own notice rows move behind the source windows. A tool reply or other exchange message whose text happens to start with a notice header now stays where it is, so it no longer breaks the request order and fails verification.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, rows are treated as host notices or source windows only when the host built them, not because of their text or name. A model reply or tool output that starts with a window or notice header is now left alone instead of ending the run, a named host row no longer stays in the cached prefix when its text changes, and a newest user message that looks like a notice keeps its place. A layout that would move the frame past an earlier message falls back to the plain layout. Stable-wire recordings and checkpoints from earlier builds start a fresh layout or fall back instead of resuming.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, each send now records the trim reserves it used (numbers only), and a resumed send replays exactly those trims instead of measuring again. It then checks the final windows and layout epoch against the recording. Before, a different or missing tokenizer on resume could produce a different request or a quiet fallback. Recordings without this data keep the old check and fall back on any difference.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, a model or tool reply that starts with `[StateFrame]` no longer counts as a second frame and ends the run. The host frame is found by where the host put it, and any text from the model or a tool is left alone. A change to the system or task message now starts a new layout epoch, so the cached prefix is never reused across it.
- Fixed: with `STATEFRAME_STABLE_WIRE=on`, the trim record now also lists which optional rows each trim removed (indices and ids, no content), and a resumed send removes exactly those rows instead of measuring again. A different tokenizer on resume used to keep a row the live send had dropped. A trim the record cannot describe falls back to the plain layout, and an unknown id is reported and falls back too.

## 0.5.19 (2026-11-12)

- Whole-request wire bytes, sorted character counts and canonical identity digests are memoized behind a structural guard, so an unchanged candidate body is serialized once per encoding instead of eight times per final allocation; request bytes are unchanged and any in-place edit forces a fresh serialization.

## 0.5.18 (2026-11-12)

- The environment seed digest is cached on disk under the StateFrame cache directory, keyed by the source root, entry count, total size and newest mtime/ctime, so unchanged environments skip the full content hash on every run; any file change recomputes it and the post-copy integrity check still hashes in full.

## 0.5.17 (2026-11-12)

- Fixed: the empty-file fix announced in 0.5.13 was missing from that release's code; it is included now. Runs on repositories with empty source files no longer stop when they outgrow the request cap.

## 0.5.16 (2026-11-12)

- The continuation journal now encodes each record once for its hash and its written line, and defers the fsync of `turn_timing` and `action_envelope_metrics` rows to the next durable row, `sync()` or close, only until the first resume checkpoint exists. Every receipt, mutation, seal, checkpoint, request and dispatch row is still fsynced before `emit` returns; `SF_JOURNAL_GROUP_COMMIT=0` restores per-row fsync.

## 0.5.15 (2026-11-12)

- Continuation consumers receive durable journal records through bounded in-memory cursor fanout; restart and cursor gaps retain verified disk replay, with journal bytes and checkpoint content unchanged.

## 0.5.14 (2026-11-12)

- Fixed: engine runs no longer write react_live.log or receipts under the installed package or src/; they go to the run directory (or STATEFRAME_RESULTS_DIR, else a temp dir).
- A native tool-call batch now prepares once per model response: queued sibling actions settle their step, receipts, live state and lineage through a lean boundary instead of rendering a full request whose body was discarded. The request actually sent is byte-identical; the discarded `request_prepared`, `history_decision`, `selection_decision`, `exposure_composition` and `tokens_row6_delivery_audit` records for queued siblings are no longer journaled.
- Fixed: a run could stop with FrameFit5ImpossibleMinimum even though its exactly measured request fit the model context.
- Cache-friendly requests now reserve space for layout overhead and refit when needed. Source windows keep their first-delivered order across requests, with newly selected windows appended at the end. Priority still determines which windows are selected.
- A check killed by a signal now names the exact limit that stopped it, such as `RLIMIT_CPU=3600s`. A kill that none of the check's limits explains is reported as external, with the CPU time the check had used, instead of being guessed as a CPU or memory limit, and the model is told to re-run the check.
- The CPU-time limit on checks is now a runaway backstop of 3,600 CPU seconds per process (was 300 for public checks and 30 for supervised commands), configurable with `STATEFRAME_PUBLIC_CHECK_CPU_SECONDS` in a custom profile.
- Session shutdown no longer kills a slow execution supervisor on elapsed time. It is killed only when its processes show no CPU progress and no member changes for a load-scaled window, and the kill is logged with the reason.
- Fixed: with `STATEFRAME_BOUNDARY_CHECKS=on`, a task whose public files include non-Python files such as `TASK.md` or `pyproject.toml` no longer loses its boundary checks to an "unsafe public boundary path" error. Those files are skipped as context; unsafe paths are still refused.
- Fixed: `STATEFRAME_STABLE_WIRE=on` no longer ends a run when a source window's metadata re-renders. When a file the model already read is shown again with the same lines but updated window details (such as who requested it), StateFrame starts a fresh cache layout. A window whose source lines changed without a new revision is still refused.
- Fixed: runs on repositories containing empty source files (for example an empty __init__.py) no longer stop before the first request.
- Mutation helpers now start with an empty session keyring and cannot read or create kernel keys through keyring system calls.
- Mutation file grants now treat bracketed names literally and keep single-star patterns within one directory, preventing unintended reads and edits.
- Supervisor shutdown continues cleanup after a stop timeout; mutation files are removed only after process exit is verified, and a later close retries unfinished cleanup.
- Input snapshots now refuse files changed while being read, even when the file size stays the same.
- Refused mutation calls no longer keep copies of smoke inputs or other temporary input snapshots after their launch budget is exhausted.
- Mutation edits now refuse a write if its parent directory moves or is replaced before the file is changed.
- Failed mutation input snapshots now remove partial files and report the original disk error, even if cleanup also fails.
- Mutation helpers now get their full running time after sandbox startup; a stalled startup is stopped separately with a clear refusal.
- Expanded the mutation guide with the complete CLI surface, refusal codes and enforced limits, and added a Linux quickstart that exercises a shipped helper.
- Mutations 0.5.0 hardening: host-owned mem/wall/cpu ceilings, truncated output counts as overflow, fresh survivor snapshot with Z/X/x terminal, broker CA symlink targets bound read-only, broker connects to the vetted address directly, and fail-closed resume after mutation interruption.
- Mutations 0.5.0 Linux fixes: authorize test-environment StateFrame editable imports, preserve committed edits through replay, keep disabled hooks disabled after reattachment, retry validated addresses in the mutation broker only while ordinary fetch retains its first-vetted-address behavior and refusal text, bind the loader cache read-only, expose Python's compiled CA roots to the HTTPS broker, skip generic PATH executable scans for exact probes, keep managed probe descendants in a trackable launch session, and expose the direct engine identity early in argv while preserving selected interpreter and venv behavior.
- 0.5.0 Mutations: add the opt-in prebuilt and authored mutation platform, including Linux sandboxing, host-brokered public web access, packaging checks, and regression coverage.
- Fixed wheel and sdist packaging so installed prebuilt mutation units include their fixture files; the installed release gate now checks mutation selftest success on Linux and clean platform refusal elsewhere.
- Mutation frames can propose one format-matched prebuilt reader for an admitted task input, with a schema-valid call and a deduplicated proposal event.
- Linux launch identity is recorded after the final sandbox exec; proposed reader calls now include and validate the `in0` trigger binding through the engine use contract.
- Add mutation units (`--mutations off|prebuilt|authored`, `STATEFRAME_MUTATIONS`, off by default): small one-shot Python helpers the engine runs in their own single-process sandbox on bounded, read-only input snapshots, with no direct network, nothing writable and no fork or exec. With mutations off, model request bytes and tool behavior are unchanged.
- `prebuilt` offers eight shipped, digest-pinned helpers (file facts, structured peek, archive list, SQLite peek, snapshot diff, structured grep, log watch, HTML extract). `authored` also lets the model write a helper inside a short authoring frame; the host validates it, smoke-runs it on admitted inputs and repairs it as new revisions. `submit` accepts just the handler code, and a malformed call returns the exact usage.
- Web access (`--mutation-network public-web`, through a host broker, also requiring `--shell-network full`) and repository edits (`--mutation-write GLOB`, applied after the helper exits and its cleanup is verified) are separate grants. The host validates the full proposal set and attempts to roll back its replacements if a write-time conflict occurs; an unprovable rollback refuses recovery. Units can never write test or interpreter startup files. Results are untrusted observations and never satisfy a check or completion.
- Every launch is registered before the helper may run. A run start or resume sweeps that run's existing runtime root, while `stateframe mutations prune` attempts cleanup across stale roots. Cleanup after a crash or power loss is attempted with recorded identity checks; roots whose process identity cannot be proved remain and are reported as unresolved. Interrupted-run recovery has not been demonstrated. Hard per-run budgets cover helper launches, CPU, wall time, bytes, fetches and edits.
- New `stateframe mutations` commands: `list`, `show`, `enable-level`, `selftest`, `doctor`, `retain`, `remove`, `promote` and `prune`. Mutation execution is Linux-only in this release; macOS is planned. Non-Linux mutation requests and attachments are refused at startup, while `list`, `show` and `doctor` report the platform limit.
- On Linux, a standard-library extension whose shared libraries are missing (for example `_tkinter` on `python:slim` images) is left out of the mutation sandbox and reported by `stateframe mutations selftest`, instead of making mutations unavailable on that host. A unit that imports it gets an error naming the extension and its missing libraries.
- Fixed: a sandbox monitor could kill another engine's new sandbox (its supervisor launcher then exited 137). Monitors recognised a sandbox's private PID namespace by its number, which the kernel reuses once that namespace ends. They now hold the namespace open while they compare by that number, and refuse, with an error log, any process older than the sandbox.
- Fixed: checks and startup probes no longer die with exit 137 on a loaded host because StateFrame killed its own slow sandbox. Session cleanup now waits for the supervisor to finish, and kills it only if it is still running and has stopped answering after a load-scaled wait. A child that outlives its parent process is matched to its job before the session is stopped as an escape. A startup probe killed by cleanup is retried and reported as host load, not as a broken interpreter.
- Fixed: on Linux, checks and exec-session commands that run Go or Node programs no longer die at startup. StateFrame no longer caps their virtual address space (`RLIMIT_AS`), which those runtimes reserve far beyond what they use. The memory budget itself is unchanged and still enforced. This removes the matching entry from `KNOWN_LIMITATIONS.md`.
- Linux memory limits for checks and exec-session commands use cgroup v2 `memory.max` (with swap verified off) when StateFrame runs as the only process family in a delegated, writable cgroup: it moves itself into a `supervisor` child it creates, enables the `memory` and `pids` controllers on the parent and gives each command its own sibling group. In every other case, including a cgroup shared with a calling shell or a pipeline sibling, it falls back to `RLIMIT_DATA` plus the existing aggregate RSS supervisor, which also kills shared and memfd memory above the budget. The mechanism used is recorded in the run journal and private receipts only; request bytes are unchanged.
- Security: StateFrame now reuses a `supervisor` cgroup only when the current process proves it created that leaf. A pre-existing operator `supervisor` keeps its `memory.max` and `pids.max` limits inherited by commands, with StateFrame's `RLIMIT_DATA` plus RSS fallback still applied.
- Changed default: the file-size limit for `run_sandboxed` and `sandboxed_popen` callers that omit `file_bytes` (checks and other sandboxed commands) rises from 8 MiB to 64 MiB, so a cold Go build can write its archives. Callers can still set `file_bytes`; explicit file-size budgets elsewhere are unchanged.
- Linux fallback memory checks now count page-table allocations as well as resident process memory, keeping large read-only mappings within the configured budget.
- Fixed: an interrupted check now cleans up its supervised child processes and reports the original interruption instead of stopping during cleanup.
- Fixed: StateFrame now enforces Linux memory limits when launched in a delegated systemd scope, while safely falling back if unrelated processes share that scope.
- Checkpoint resume stays fail-closed for journal tails that contain a memory-enforcement kill, since restore does not replay that supervisor result.
- The memory supervisor no longer kills or fails a healthy check because of timing. A process exiting mid-sample, a torn status read, or slow process accounting under memory pressure now skips that sample and measures again. Post-exit verification waits for the supervisor's verdict instead of failing after 15 seconds. A check is killed for memory only on a measured over-budget reading, and the execution record now names why a check was stopped (`memory_limit` or `supervisor_error`) along with any skipped samples.
- Resumed runs now measure rebuilt requests the same way the original attempt did while the tokenizer endpoint is down. The tokenizer retry schedule counts requests only, so time spent waiting on the model no longer changes which history gets compacted.
- Tests: keep strict-provider interpreter wrappers and determinism planted engines in managed `/tmp` directories so `/dev/shm` test roots remain usable when isolated probes replace `/dev`.

## 0.5.13 (2026-11-12)

- Fixed: runs on repositories with empty source files (any language, with or without a parser installed, in LEAN mode too) no longer stop partway through with `final cache layout source proof failed` once a request outgrows its byte cap; an empty file is proven by its revision alone, is never put on the deferred-read list, and a file emptied by an edit mid-run is handled the same way.

## 0.5.12 (2026-11-12)

- Fixed: a run that finished on its first green host check could crash at the finish line with `TypeError: Object of type CheckReceipt is not JSON serializable`. Host check receipts now enter the pass-gate and request evidence digests in their journaled form; digests of runs without host receipts are unchanged.

## 0.5.11 (2026-11-12)

- Turn timing now attributes overlapping spans with a sweep-line, preserving the existing timing event and host span output while avoiding quadratic work as span counts grow.

## 0.5.10 (2026-11-12)

- Resumed runs now retry a changed, unanswered request live and record why it was discarded, while refusing to replay a completed response for a changed request.
- Model requests now retry transient connection failures before any response bytes arrive, with a bounded backoff and the same request identity; `STATEFRAME_TRANSPORT_MAX_ATTEMPTS` and `STATEFRAME_TRANSPORT_BACKOFF_S` can tune the limits. Partial responses and HTTP 4xx remain terminal.
- Fixed: green lock captures the starting workspace binding during run startup; genuine binding failures now include a short diagnostic category without exposing paths or contents.

## 0.5.9 (2026-11-12)

- Docs: the quickstart now recommends `--ctx-checkpoints 32 -cms 256 -cram 0` for llama.cpp, matching the prompt cache guide, and the guide explains how to tell when a server is still on the default checkpoint spacing.

## 0.5.8 (2026-11-12)

- Tests: release guards use a sandbox-visible interpreter link for the gate's temporary virtualenv.

## 0.5.7 (2026-11-12)

- Fixed: a run could stop with FrameFit5ImpossibleMinimum even though its exactly measured request fit the model context.

## 0.5.6 (2026-11-12)

- Cache-friendly requests now reserve space for layout overhead and refit when needed. Source windows keep their first-delivered order across requests, with newly selected windows appended at the end. Priority still determines which windows are selected.

## 0.5.5 (2026-11-12)

- A check killed by a signal now names the exact limit that stopped it, such as `RLIMIT_CPU=3600s`. A kill that none of the check's limits explains is reported as external, with the CPU time the check had used, instead of being guessed as a CPU or memory limit, and the model is told to re-run the check.
- The CPU-time limit on checks is now a runaway backstop of 3,600 CPU seconds per process (was 300 for public checks and 30 for supervised commands), configurable with `STATEFRAME_PUBLIC_CHECK_CPU_SECONDS` in a custom profile.

## 0.5.4 (2026-11-12)

- Session shutdown no longer kills a slow execution supervisor on elapsed time. It is killed only when its processes show no CPU progress and no member changes for a load-scaled window, and the kill is logged with the reason.

## 0.5.3 (2026-11-12)

- Fixed: with `STATEFRAME_BOUNDARY_CHECKS=on`, a task whose public files include non-Python files such as `TASK.md` or `pyproject.toml` no longer loses its boundary checks to an "unsafe public boundary path" error. Those files are skipped as context; unsafe paths are still refused.

## 0.5.2 (2026-11-12)

- Fixed: `STATEFRAME_STABLE_WIRE=on` no longer ends a run when a source window's metadata re-renders. When a file the model already read is shown again with the same lines but updated window details (such as who requested it), StateFrame starts a fresh cache layout. A window whose source lines changed without a new revision is still refused.

## 0.5.1 (2026-11-12)

- Fixed: runs on repositories containing empty source files (for example an empty __init__.py) no longer stop before the first request.

## 0.5.0 (2026-11-12)

- Mutation helpers now start with an empty session keyring and cannot read or create kernel keys through keyring system calls.
- Mutation file grants now treat bracketed names literally and keep single-star patterns within one directory, preventing unintended reads and edits.
- Supervisor shutdown continues cleanup after a stop timeout; mutation files are removed only after process exit is verified, and a later close retries unfinished cleanup.
- Input snapshots now refuse files changed while being read, even when the file size stays the same.
- Refused mutation calls no longer keep copies of smoke inputs or other temporary input snapshots after their launch budget is exhausted.
- Mutation edits now refuse a write if its parent directory moves or is replaced before the file is changed.
- Failed mutation input snapshots now remove partial files and report the original disk error, even if cleanup also fails.
- Mutation helpers now get their full running time after sandbox startup; a stalled startup is stopped separately with a clear refusal.
- Expanded the mutation guide with the complete CLI surface, refusal codes and enforced limits, and added a Linux quickstart that exercises a shipped helper.
- Mutations 0.5.0 hardening: host-owned mem/wall/cpu ceilings, truncated output counts as overflow, fresh survivor snapshot with Z/X/x terminal, broker CA symlink targets bound read-only, broker connects to the vetted address directly, and fail-closed resume after mutation interruption.
- Mutations 0.5.0 Linux fixes: authorize test-environment StateFrame editable imports, preserve committed edits through replay, keep disabled hooks disabled after reattachment, retry validated addresses in the mutation broker only while ordinary fetch retains its first-vetted-address behavior and refusal text, bind the loader cache read-only, expose Python's compiled CA roots to the HTTPS broker, skip generic PATH executable scans for exact probes, keep managed probe descendants in a trackable launch session, and expose the direct engine identity early in argv while preserving selected interpreter and venv behavior.
- 0.5.0 Mutations: add the opt-in prebuilt and authored mutation platform, including Linux sandboxing, host-brokered public web access, packaging checks, and regression coverage.
- Fixed wheel and sdist packaging so installed prebuilt mutation units include their fixture files; the installed release gate now checks mutation selftest success on Linux and clean platform refusal elsewhere.
- Mutation frames can propose one format-matched prebuilt reader for an admitted task input, with a schema-valid call and a deduplicated proposal event.
- Linux launch identity is recorded after the final sandbox exec; proposed reader calls now include and validate the `in0` trigger binding through the engine use contract.
- Add mutation units (`--mutations off|prebuilt|authored`, `STATEFRAME_MUTATIONS`, off by default): small one-shot Python helpers the engine runs in their own single-process sandbox on bounded, read-only input snapshots, with no direct network, nothing writable and no fork or exec. With mutations off, model request bytes and tool behavior are unchanged.
- `prebuilt` offers eight shipped, digest-pinned helpers (file facts, structured peek, archive list, SQLite peek, snapshot diff, structured grep, log watch, HTML extract). `authored` also lets the model write a helper inside a short authoring frame; the host validates it, smoke-runs it on admitted inputs and repairs it as new revisions. `submit` accepts just the handler code, and a malformed call returns the exact usage.
- Web access (`--mutation-network public-web`, through a host broker, also requiring `--shell-network full`) and repository edits (`--mutation-write GLOB`, applied after the helper exits and its cleanup is verified) are separate grants. The host validates the full proposal set and attempts to roll back its replacements if a write-time conflict occurs; an unprovable rollback refuses recovery. Units can never write test or interpreter startup files. Results are untrusted observations and never satisfy a check or completion.
- Every launch is registered before the helper may run. A run start or resume sweeps that run's existing runtime root, while `stateframe mutations prune` attempts cleanup across stale roots. Cleanup after a crash or power loss is attempted with recorded identity checks; roots whose process identity cannot be proved remain and are reported as unresolved. Interrupted-run recovery has not been demonstrated. Hard per-run budgets cover helper launches, CPU, wall time, bytes, fetches and edits.
- New `stateframe mutations` commands: `list`, `show`, `enable-level`, `selftest`, `doctor`, `retain`, `remove`, `promote` and `prune`. Mutation execution is Linux-only in this release; macOS is planned. Non-Linux mutation requests and attachments are refused at startup, while `list`, `show` and `doctor` report the platform limit.
- On Linux, a standard-library extension whose shared libraries are missing (for example `_tkinter` on `python:slim` images) is left out of the mutation sandbox and reported by `stateframe mutations selftest`, instead of making mutations unavailable on that host. A unit that imports it gets an error naming the extension and its missing libraries.

## 0.4.44 (2026-11-12)

- Fixed: a sandbox monitor could kill another engine's new sandbox (its supervisor launcher then exited 137). Monitors recognised a sandbox's private PID namespace by its number, which the kernel reuses once that namespace ends. They now hold the namespace open while they compare by that number, and refuse, with an error log, any process older than the sandbox.

## 0.4.43 (2026-11-11)

- Fixed: checks and startup probes no longer die with exit 137 on a loaded host because StateFrame killed its own slow sandbox. Session cleanup now waits for the supervisor to finish, and kills it only if it is still running and has stopped answering after a load-scaled wait. A child that outlives its parent process is matched to its job before the session is stopped as an escape. A startup probe killed by cleanup is retried and reported as host load, not as a broken interpreter.

## 0.4.42 (2026-11-11)

- Fixed: on Linux, checks and exec-session commands that run Go or Node programs no longer die at startup. StateFrame no longer caps their virtual address space (`RLIMIT_AS`), which those runtimes reserve far beyond what they use. The memory budget itself is unchanged and still enforced. This removes the matching entry from `KNOWN_LIMITATIONS.md`.
- Linux memory limits for checks and exec-session commands use cgroup v2 `memory.max` (with swap verified off) when StateFrame runs as the only process family in a delegated, writable cgroup: it moves itself into a `supervisor` child it creates, enables the `memory` and `pids` controllers on the parent and gives each command its own sibling group. In every other case, including a cgroup shared with a calling shell or a pipeline sibling, it falls back to `RLIMIT_DATA` plus the existing aggregate RSS supervisor, which also kills shared and memfd memory above the budget. The mechanism used is recorded in the run journal and private receipts only; request bytes are unchanged.
- Security: StateFrame now reuses a `supervisor` cgroup only when the current process proves it created that leaf. A pre-existing operator `supervisor` keeps its `memory.max` and `pids.max` limits inherited by commands, with StateFrame's `RLIMIT_DATA` plus RSS fallback still applied.
- Changed default: the file-size limit for `run_sandboxed` and `sandboxed_popen` callers that omit `file_bytes` (checks and other sandboxed commands) rises from 8 MiB to 64 MiB, so a cold Go build can write its archives. Callers can still set `file_bytes`; explicit file-size budgets elsewhere are unchanged.
- Linux fallback memory checks now count page-table allocations as well as resident process memory, keeping large read-only mappings within the configured budget.
- Fixed: an interrupted check now cleans up its supervised child processes and reports the original interruption instead of stopping during cleanup.
- Fixed: StateFrame now enforces Linux memory limits when launched in a delegated systemd scope, while safely falling back if unrelated processes share that scope.
- Checkpoint resume stays fail-closed for journal tails that contain a memory-enforcement kill, since restore does not replay that supervisor result.
- The memory supervisor no longer kills or fails a healthy check because of timing. A process exiting mid-sample, a torn status read, or slow process accounting under memory pressure now skips that sample and measures again. Post-exit verification waits for the supervisor's verdict instead of failing after 15 seconds. A check is killed for memory only on a measured over-budget reading, and the execution record now names why a check was stopped (`memory_limit` or `supervisor_error`) along with any skipped samples.

## 0.4.41 (2026-11-11)

- Resumed runs now measure rebuilt requests the same way the original attempt did while the tokenizer endpoint is down. The tokenizer retry schedule counts requests only, so time spent waiting on the model no longer changes which history gets compacted.
- Tests: keep strict-provider interpreter wrappers and determinism planted engines in managed `/tmp` directories so `/dev/shm` test roots remain usable when isolated probes replace `/dev`.
- Checkpoint resume now admits deterministic census audit events and journal-replayed provider context limits; capacity preflights, pending retries, failed refits, reroutes and completion-owner, obligation, unified-stop and wire-truth evidence failures remain fail-closed pending reconciliation, as do `intake_orientation_failed` and `repo_map_commit_sha_unavailable`.
- Checkpoint resume now admits deterministic census audit events and journal-replayed provider context limits; capacity preflights, pending retries, failed refits, reroutes and completion-owner, obligation, unified-stop and wire-truth evidence failures remain fail-closed pending reconciliation.
- Fixed: run spec, result, summary, settings, and child records now publish atomically with file fsync, replace, and directory fsync. Successful `--in-place` runs durably record applied files in `apply-receipt.json` before publishing the summary.
- Intake orientation no longer fails silently: when building the intake orientation raises, the engine logs a warning and journals one `intake_orientation_failed` event (exception type, failing step, errno) instead of quietly dropping the block, so intermittent first-request differences can be traced to a cause.
- The repo map's HEAD lookup now keeps its documented contract: on an I/O, value or git-object failure it returns an empty commit (uncached map) and journals `repo_map_commit_sha_unavailable` with the exception type and errno, instead of escaping into the intake orientation.
- Release guard suite runs faster: the source-scanning guards share one cached parse of the tree (keyed by path, mtime and size) instead of re-reading every file per test; all assertions, scan roots and planted controls are unchanged (test-only).
- Engine diagnostics now use the `[stateframe]` prefix; liveness receipt failures identify the census.
- StateFrame no longer probes a local database port for namespace evidence.
- Removed internal benchmarking scripts from the package.
- Run identity now hashes only shipped engine modules; moved lab workloads retain a fail-closed concurrent-run guard.
- Internal names removed from shipped code: optional decoy tool schemas use neutral names, and DB-backed test runs name their databases `stateframe_test_react_*`. Default requests are unchanged.
- Removed private project, contributor, host, and measurement labels from shipped prose; added a source/test leak guard.
- Docs: Clarified hosted endpoint retries, redirect credential safety, test directory targets, text replacement, repository map caching, and tokenizer limits.

## 0.4.40 (2026-11-10)

- Hosted request metering: the byte-fallback cold estimate now has a raise-only density floor computed from the decoded content (digits, base64/hex runs, dense code, punctuation, non-ASCII), so long numbers, base64, hex and dense JSON or code are no longer underestimated on endpoints without exact tokenization; ordinary prose estimates are unchanged.
- Tests: a guard now checks every terminal authority error against stale, missing and fresh freshness facts, so a completion receipt can never be accepted while its freshness is unknown.
- Plain-loop request composition escapes marker-leading assistant, tool, and repository text without mutating stored history or changing marker-free requests.
- A run no longer stops when a model reply or a file begins with StateFrame's state marker; such text is kept as data.
- Fixed: A test selector refused before dispatch now returns its refusal to the model and lets the run continue, instead of stopping with CONTINUATION_BLOCKED.

## 0.4.39 (2026-11-10)

- Completion-owner route alignment, final-surface binding, and terminal-menu authority now preserve request-contract errors and journal typed unavailability once while retaining their established fallbacks.
- Repo-map cache identity now returns reason-coded unavailable evidence when a snapshot walker yields a path outside the workspace. The builder bypasses cache lookup and writes, then preserves the reason for the existing journal receipt.
- Engine: ten RC9 filesystem and binding guards now return reason-coded unavailable evidence with journal events; request-contract errors still escape, and a missing live green binding cannot be rendered as confirmed completion.
- Head-carry source reads and starter-conflict snapshots and refreshes now preserve reason-coded unavailable evidence. Live paths journal failed evidence before fallback or dispatch, and runner signature adaptation never retries an internal TypeError.
- Request budgeting and source-window planning now preserve six reason-coded unavailable results when owner, runtime, target, source file, or outline evidence cannot be read. Live request paths journal the gap and stop before dispatch; unexpected errors still propagate.
- Done-readiness authority now returns a reason-coded unavailable result and records one journal event when scope identity, open IDs, or the readiness decision cannot be read, instead of silently treating missing evidence as ready.
- Obligation source, public-test and workspace-snapshot I/O failures now return typed unavailable evidence and emit one journal reason on live host-closure paths. Wire-truth binding, public-check and revision I/O failures use the same typed, journaled no-evidence contract.
- Wire truth facts now stop request construction with `DONE_READINESS_UNAVAILABLE` if the shared done-readiness decision cannot be read; the failure is journaled when a journal is available.
- Host obligation assessment now raises typed evidence failures when oracle grounding or green-lock check classification fails, instead of silently continuing with weaker or stronger evidence.
- Unified stop now records a reason and refuses to build a completion snapshot when public verdict, declared path, owner root, or binding evidence cannot be read; invalid paths outside the owner root remain filtered. The three tracked HIGH completion-policy swallow entries were retired; the MED ledger entry remains tracked.
- Check receipts now surface failures in live or pinned revision resolution, execution context and mode reads, execution ID allocation, and malformed outcome fields instead of presenting fallback evidence as current. The six matching silent-swallow baseline entries were retired; the remaining medium-risk entries stay tracked.
- Fixed: unavailable frame evidence now creates a terminal request capture before stopping preparation, preserving the distinct source-replan request identity and avoiding an unbound capture error.

## 0.4.38 (2026-11-05)

- Fixed: `run_tests` now accepts directory selectors written with a trailing slash or a leading `./` (for example `tests/` or `./tests/`). They were refused before running, and a run could stop at that point.

## 0.4.37 (2026-11-05)

- Security: HTTP requests can now select direct or environment proxy routing explicitly, while proxy credentials stay with the proxy and do not return after a cross-origin redirect.
- Security: Direct requests now remove caller-supplied proxy credentials before sending. Endpoint users are protected from forwarding a proxy-only `Proxy-Authorization` header to an origin.

## 0.4.36 (2026-11-05)

- Tests: the request-path randomness guard reviews the measurement identity key's random calls (they never reach request bytes) and gains a planted control that a new unreviewed call still fails.

## 0.4.35 (2026-11-05)

- `str_replace` no longer advertises an `edits` field its step contract always refused (one known case of a model trying it); requests are 28 bytes smaller and the opt-in batch form is removed. A new guard checks that every tool schema offered to the model is accepted by its step contract.

## 0.4.34 (2026-11-05)

- When a provider rejects a request for exceeding its context limit (a recognized HTTP 400), StateFrame now refits the request to the reported limit and retries once. If it still cannot fit, the run stops and the summary says why.

## 0.4.33 (2026-11-05)

- Fixed: a request could resolve a call-coverage index that another thread had not finished binding to its journal; binding now completes before the index is published, and rebinding an already bound index takes no locks. A coverage snapshot gives one immutable, consistent view of every field. The older fields expose live containers that concurrent writers can change while callers hold or iterate them; use a snapshot for a stable or multi-field view.

## 0.4.32 (2026-11-05)

- Fixed: a run with a turn limit (the default is 32) could stop with "serialized continuation limits were removed or changed" when a request had to be rebuilt after a turn was already counted but before it was sent. The rebuilt request now gets its own identity, so the check compares it against the right limits; the check itself is as strict as before.

## 0.4.31 (2026-11-05)

- Fixed: supervisor communication failures now include bounded diagnostics in startup probe and import smoke errors before temporary cleanup. Probe cleanup keeps its original try/finally contract without adding a separate primary-error line; Linux reports the retained bwrap launcher status.

## 0.4.30 (2026-11-05)

- Security: when a server redirects a request to a different scheme, host, or port, StateFrame removes authentication, API key, and cookie headers before following it. This protects users of servers that require credentials.
- Fixed: routed requests can now follow allowed redirects in the isolated transport. Users whose API endpoint redirects before replying can complete the request, while credentials are removed when its origin changes.
- Fixed: routed requests keep the original request deadline on every redirect hop. Users will not start a follow-up request when a server redirects after that deadline.
- Tests: redirect checks now compare each handler with Python's built-in redirect behavior, including `HEAD` handling on supported versions. The source scan now detects unsafe returns in opposite conditional branches. Affected: contributors maintaining redirect behavior.

## 0.4.29 (2026-11-05)

- Privacy fix: repo maps can no longer leak between projects. In environments with a writable `/workspace` directory (some containers and devcontainers), two projects at the same git commit could reuse each other's cached repo map (file names and signatures, not contents). The standalone cache is now written only under `STATEFRAME_HOME` and is keyed by the project root and its contents. Default macOS and Linux setups were not affected.

## 0.4.28 (2026-11-05)

- Warm event gap profiling now pairs dispatch pauses with matching closures and clears interrupted pause state at request submission or restore. This is profiling only and does not change runtime behavior.

## 0.4.27 (2026-11-05)

- Tests: an orphan guard fails a test that leaves a registered process alive after its scope ends, or that leaves cleanup unverifiable. Signal enums are accepted by retained pidfd and macOS audit-token handles, macOS identity probes clear stale errno, and guard failures are written to the pytest teardown report.
- Tests: adopted-process checks now report a missing scope end without consuming the candidate. Missing macOS audit-token signaling is one unverified result with live-after-scope evidence; failed signaling through an available API keeps both leak and unverified outcomes.

## 0.4.26 (2026-11-05)

- Fixed: if another process changed a run's journal while it was being replayed, StateFrame could act on rows read after the change: a subscriber could receive them, a partly rebuilt call-coverage index could become visible, and a meter or external-effect replay could report a row error instead of the lost journal. Replay now validates the journal before delivering rows, checks that it still owns the journal before each delivery, and publishes a rebuilt coverage index only after the whole scan passes; a lost journal is reported as such. Observer errors are still recorded and replay continues, as before.

## 0.4.25 (2026-11-05)

- Tests: the no-MCP release comparison states its changed-default switches explicitly again, so the cross-version pin check can see them (a 0.4.21 wrapper had hidden them behind **kwargs).

## 0.4.24 (2026-11-05)

- Tests: three tests that failed on clean main now pass. The tokenize proxy test expects the 0.4.4 /slots skip. The edit-scope widen switch-off parity check compares against the previous release instead of 0.3.8, whose bytes changed intentionally in 0.4.5. The concurrent identity-key test stops its workers through the checkpoint kill barrier's signal helper.

## 0.4.23 (2026-11-05)

- Fixed: runs on hosted endpoints that are not llama.cpp (for example DeepInfra and other OpenAI-compatible providers) could stop after two to four requests with "measurement body/projection/provider identity changed". StateFrame removed its internal fields from the request after measuring it, so the pre-send check saw a different request. The request is now cleaned before it is measured, so the measured bytes are the sent bytes; the check is as strict as before. Affected: 0.3.37 through 0.4.22. llama.cpp endpoints were not affected and their requests are unchanged.
- Tests: a mock hosted OpenAI-compatible endpoint now runs a multi-request check on every release.

## 0.4.22 (2026-11-05)

- Tests: the auth-identity tests are now hermetic (env via monkeypatch, per-test cache reset, module-identity check, realpath comparisons) so they pass under isolated gate runners.

## 0.4.21 (2026-11-05)

- Tests: the no-MCP and no-skills parity checks compare against the previous release instead of 0.2.3, whose bytes changed intentionally in 0.4.5.

## 0.4.20 (2026-11-05)

- Carried request token measurements are now invalidated when the auth binding or the generation endpoint changes, so a count measured for one provider or credential is never reused for another; unchanged bindings still reuse counts.
  The binding is an HMAC-SHA256 with a per-install secret (~/.stateframe/identity.key, 0600), never the raw key or its hash.

## 0.4.19 (2026-11-05)

- Docs: KNOWN_LIMITATIONS now warns that in-place runs and exported patches can change the line endings (CRLF, CR-only, mixed) or byte-order mark of text files in the edit scope that the model did not edit, and says how to check for and undo it. A fix is in progress.

## 0.4.18 (2026-11-05)

- Tests: must-run mode now requires the group-alive Linux supervisor, owner-pipe and liveness tests to execute, so a bwrap probe skip fails the gate.

## 0.4.17 (2026-11-05)

- Tests: permanent acceptance guards for any hosted byte-fallback estimator (review counterexamples F1-F10, N1-N3), with the two known fail-today cases marked as strict expected failures; KNOWN_LIMITATIONS documents the byte fallback's overestimate and the dense-content underestimate.

## 0.4.16 (2026-11-05)

- Tests: the owner-pipe forked-holder test binds the supervisor identity before the owner closes its lifetime pipe, removing a Linux race.

## 0.4.15 (2026-11-05)

- Fixed: execution supervisors use an owner-lifetime pipe, so engine death stops jobs even through launch wrappers and while a forked checkpoint writer still holds the control socket; a wrapper exiting on its own leaves its live session running. Forked checkpoint writers and helper children close their inherited owner-write end.
- Fixed: on Linux, checkpoint and environment-seed temp sweeps treated a zombie (unreaped) owner pid as alive and kept its temp file; they now read the process state and sweep it. macOS is unchanged.
- Fixed: Linux process-group liveness now treats zombie-only groups as gone; macOS keeps the signal-zero answer and permission-denied probes remain alive.
- Fixed: macOS verified signalling answers a signal-0 liveness probe by identity recheck instead of calling `proc_signal_with_audittoken`, which rejects signal 0 with `EINVAL`; `EINVAL` on a real signal remains an error and never falls back to numeric PID signalling.
- Tests: process signal fixtures treat Linux zombies and processes with an empty `/proc/<pid>/cmdline` as gone before identity mismatches; nonempty live mismatches remain errors.

## 0.4.14 (2026-11-05)

- Runs with stale, missing, or unknown check evidence now stay unverified, even when an earlier completion receipt was accepted. This affects users whose final check cannot be confirmed as current and accepted.

## 0.4.13 (2026-11-05)

- Frame finalization makes fewer deep copies and request-body serializations per request (on the guard fixture, 10 to 4 copies and 14 to 8 serializations). Request bytes are unchanged. Together with 0.4.12, median wall time per request is about 10% lower on one 22-file example (n=3, on a loaded host).

## 0.4.12 (2026-11-05)

- Engine: request preparation is restructured (fitting trials run in isolation, and the meter keeps its state on byte-pruned trials). Requests are byte-identical to 0.4.11. This is the first half of a speed change; its measured effect is reported with the second half.

## 0.4.11 (2026-11-05)

- Tests: the release gate's macOS sandbox probe runs `/bin/sh` instead of a non-portable executable path, so the portable-executables check passes again.

## 0.4.10 (2026-11-05)

- Tests: the clean-meter reprobe check no longer pins countdown copy counts for requests 3-6, which vary with census timing; requests 1-2 are compared against the base release instead.

## 0.4.9 (2026-11-05)

- Engine: the countdown inside the StateFrame frame and in hook panels is now normalized for sizing and token counting like the standalone limits line, so a clock-only change no longer re-tokenizes a request or shifts its measured size.

## 0.4.8 (2026-11-05)

- Tests: release checks now fail when a required test is missing, skipped, or passes without proving the behavior it exists to check. Optional extras are tracked present and absent, and parity tests must run against an explicitly provided immediate base release.
- Tests: the release gate's own controls plant each failure mode and confirm the gate rejects it, so a broken gate cannot pass silently.

## 0.4.7 (2026-11-05)

- Tests: the clean-meter reprobe check compares its first two requests against the immediate base release in the same environment instead of fixed hashes from one machine, so it no longer fails on hosts without tree-sitter.

## 0.4.6 (2026-11-05)

- Tests: the late-tokenize budget test uses wide timing margins, so a loaded host cannot flip it. Test-only; no runtime change.

## 0.4.5 (2026-11-05)

- Engine: model-facing ids (unified stop snapshot, check_execution_ref, continuation intention ids) no longer change when only the installed package set changes; certificates, receipts and journal bindings still record it, so a package change still invalidates them. Two internal reference ids (the unified stop snapshot and check_execution_ref) change once on upgrade; requests are otherwise byte-identical, and they no longer vary across installs.

## 0.4.4 (2026-11-04)

- Tokenizer capability probes now share the request deadline, and a probe cut short by that deadline can be retried on a later request. Tokenization skips the optional `/slots` lookup after `/props` proves llama.cpp.

## 0.4.3 (2026-11-04)

- Tests: the final-cache layout switch-off parity test compares against the immediate base release (the same discovery as the hook-wiring and start-hint parity tests) instead of a fixed old commit. Test-only; no product change.

## 0.4.2 (2026-11-04)

- Tests: the strict-endpoint end-to-end test and the plain-loop dialect test read measurement journals through the shared reader, so they also see sealed `events.jsonl.xz` journals; the journal-reader guard passes on main again. Test-only; no product change.

## 0.4.1 (2026-11-04)

- Tests: retire four checks that were red on released main. The start-hint request comparison against fixed v0.2.8 becomes a comparison against the immediate base release (shared with the hook-wiring parity test) plus a check that an inherited powerup cannot change the request; seal-core and stable-wire CLI tests run through the shared process monitor; the final-cache layout test stops reading the retired `SF_TEST_PARITY_BASELINE`.

## 0.4.0 (2026-11-04)

- Post-fit recovery keeps the final cache layout trim callback out of the saved allocation inputs, so a recovered request can be captured again without passing an unsupported callback.
- The final cache layout is on by default and also applies with estimated token counts, including hosted APIs and vLLM. Resume rebuilds each send in the order recorded in its wire bytes, even when the current meter differs. The projection moves `[Source coverage]` out of the stable prefix and fits projected token and byte sizes to the measured ceilings, trimming optional source content once when needed. If the projected request still cannot fit, it is sent in plain order with a `final_cache_layout_failed_open` event. Measured live (Qwen3.6-35B-A3B on llama.cpp, one server slot, layout on vs off in the same build): the cached share of the prompt after the first request rose from 22.8% to 28.0% on a 22-file task (3 runs per arm) and from 23.2% to 32.1% on a smaller task (2 runs per arm); prompt tokens the server had to process again fell 7% and 11% per request, and prompt processing time per request fell 7-9%. Outcomes did not change: the smaller task submitted with its tests passing in every run of both arms, and the 22-file task reached the same 40-minute limit in both. `STATEFRAME_FINAL_CACHE_LAYOUT=off` restores the previous request order and bytes. A custom profile that turns on the page log keeps the page log. See [Running](docs/guide/running.md#prompt-cache-current-authority-last).
- Add opt-in `STATEFRAME_STABLE_WIRE` on top of the default-on final cache layout. Delivered source windows remain byte-identical within an epoch; new identities append in first-seen order, and status after the frame split names current and retained windows. Experimental; in live testing it can end a run with StableWireError when a delivered source window is re-rendered. A fix is planned; leave it off.
- Add `STATEFRAME_STABLE_WIRE_HEADROOM` at 16000 tokens. An offline comparison on recorded runs measured 16000 ahead of 12000: fresh-request changes were -10.3% versus -7.9%, with zero versus one compaction. Values under 6000 are refused because measured compactions every 2-3 requests erase the gain.
- Move the action ledger, headcarry, recorded events, open sites, and code bookmarks wholesale into `[StateFrame volatile]`; other frame values and list order stay as rendered. Changes to the stable frame bytes also start a structural epoch to preserve whole-message cache boundaries; structural changes and measured-envelope pressure re-lay current windows only. Epoch state remains transactional and checkpointed only while enabled; the switch stays off pending broader cache and completion A/B evidence.
- See [Running](docs/guide/running.md#prompt-cache-stable-source-windows) and [Known limitations](KNOWN_LIMITATIONS.md#prompt-cache-reuse).

## 0.3.40 (2026-11-04)

- Tests: the clean-meter reprobe capture stops after the six requests it compares (it used to hit the engine deadline on Linux), and the masker tests use realistic `[StateFrame]` payloads plus a control that a non-JSON payload still raises.

## 0.3.39 (2026-11-04)

- Checkpoint `state.pkl` files now use zlib level 1, about 4x smaller on a long run. Stored bytes are verified before bounded decompression and the raw state digest is checked afterward. As before, a checkpoint written by a different StateFrame release is refused by name rather than restored; finish or restart a run across an upgrade.

## 0.3.38 (2026-11-04)

- Tests: the hook-wiring parity checks compare the provider_dialect journal event and the provider_capabilities spec key against whatever baseline release they pick, so they pass on a released tip as well as on a branch. Test-only; no runtime change.

## 0.3.37 (2026-11-04)

### Hosted OpenAI-compatible endpoints
- Each run records the endpoint's proven capabilities (dialect, slots, how they were proven) in spec.json; runs from earlier versions without that record still inspect and resume.
- StateFrame now classifies the selected endpoint from a bounded, authenticated `/props` probe. The first run line and summary show the dialect, reason, and reasoning-control disposition. Unproven endpoints use the strict OpenAI Chat Completions schema; `STATEFRAME_PROVIDER=llama.cpp` remains the operator override, while slot features still require `/slots` proof.
- Strict requests omit llama.cpp-only controls, drop unsupported `top_k` and `min_p`, map `n_probs` to `logprobs` and `top_logprobs`, and emit `reasoning_effort` only when explicitly configured. Native tokenization falls back to calibrated bytes; explicitly selected cache, continuation, template, capacity-preflight, and slot features stop with a named capability error when the selected endpoint cannot prove support.
- The shipped profile's automatic prompt-cache pin degrades to an unpinned run when `/slots` is unproven; StateFrame disables the optimization and records why. A populated llama.cpp-shaped `/slots` response can prove the dialect when a gateway omits `/props`; endpoints with neither proof keep strict OpenAI request filtering.
- Budget-recovery refits keep the selected endpoint dialect, and empty or whitespace-only `REACT_REASONING_EFFORT` is treated as unset while OpenAI Chat Completions values (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) are normalized consistently for body construction and status output.
- History compaction without cache reuse remains available on strict endpoints. Cache-enabled summary requests require an explicit slot ID reported by the selected `/slots` response; no implicit default slot is used.
- Strict auxiliary fixer and detreason chat calls now require `LLM_MODEL` when the selected endpoint needs an explicit model, and refuse before dispatch if it is missing.
- Local llama.cpp servers that answer `/props` keep their request bytes: on the bundled examples, requests are byte-identical to a build without endpoint classification.

## 0.3.36 (2026-11-04)

- Tests: the deferred pre-fit parity test compares against the immediate base tree (as the hook parity test does) instead of a fixed commit, derives its planted control in-process, and the tokenizer-flip live control starts the engine through the shared monitored helper. Test-only; no product change.
- Tests: a guard plants one extra internal journal event in the engine before request 2 and requires every request file to stay byte-identical, so wire-visible IDs cannot drift with the journal sequence again; a control that ties request IDs to the sequence must change the bytes. Test-only; no product change.
- FrameFit5 defers both provisional tool bindings until the request is fitted, preserving their journal sequence slots without recording a rejected final proof; the fitted request still receives token and byte validation.
- Final tool binding now waits for the completed request fit before emitting a final budget proof. Expanded provisional bodies can be trimmed without leaving rejected final proof records; the fitted send still receives the full proof.

## 0.3.35 (2026-11-04)

- Tests: the checkpoint-bytes bound counts a file as new when its inode was not live in the previous step, so Linux filesystems that reuse freed inode numbers no longer hide new bytes from the regression control. Test-only.

## 0.3.34 (2026-11-04)

- Test-only: the allocation replay corpus gives the engine at least its old 1800 s timeout again, so slow recorded cases are not cut short.

## 0.3.33 (2026-11-04)

- Repo maps now list Go, Rust, Java, Ruby, PHP, C, C++ and C# files, and report the parser mode actually used in the header and a `repo_map_modes` journal event.

## 0.3.32 (2026-11-04)

- Added AST and live-server guards for bearer authentication across model-server routes and for reasons on unavailable journal events. A configured API key is now also sent to loopback endpoints and to /slots observation.

## 0.3.31 (2026-11-04)

- Known issue: on Linux, checks that run Go or Node programs fail under the check memory limit; listed in `KNOWN_LIMITATIONS.md` until the next release fixes it.
- Fixed: resume of a `--timeout` run reads the fixed-width countdown, including before a pace is known and when minutes or turns exceed the display cap.
- Tests: each parity test now pins its own baseline commit (a `git archive` tree built in-tree) instead of sharing `SF_TEST_PARITY_BASELINE`, which could only name one commit while three tests needed three. Setting the old variable now fails with a clear error, and a guard test with a planted control keeps it that way. Every byte assertion is kept. Test-only; no product change.
- Tests: the 0.2.8 no-MCP parity comparison gives each capture its own `STATEFRAME_HOME`, so a powerup or skill another test enabled in the shared session home no longer changes its requests. A conftest guard now fails and names any test that leaves `powerups/`, `powerups.json` or `skills/` changed in the session home.
- Tests: interrupted-run signals now wait for a complete `checkpoint_saved` journal event, with explicit exceptions for pre-checkpoint crashes and the mid-save fault injection; subprocess controls and a static guard cover the barrier.
- Environment seeds now have a default 10 GB soft cap. Successful clones and `stateframe gc` evict old unused seeds and abandoned seed directories; gc previews cap eviction in dry-run, including for explicit roots. Seed sizes are cached in small sidecars so a run start does not parse every stored seed manifest while holding the eviction lock. Rehydration still rebuilds from the recorded environment when a seed has been removed. The cap's orphaned temp-dir check uses a signal-zero liveness probe, now listed in the reviewed-signal registry that `tests/test_process_signal_authority.py` enforces.
- Checkpoints store new audit-journal bytes as verified chunks in the existing journal cache, instead of rewriting the growing `events.jsonl` at every step. Unchanged seeded environment files use copy-on-write clones on APFS when a whole-tree clone is unavailable; run files remain writable.
- The checkpoint on/off wire test now checks that every request shows `sandbox_seconds_remaining=unbounded`, the reason raw bytes can match across runs, and includes planted controls showing it still catches one changed byte outside the receipt IDs and a change in how many distinct receipts a request declares.
- Acceptance coverage now kills the second checkpoint save during an audit-journal suffix chunk write and, on Darwin, during seeded run-environment cloning; resume must restore the previous complete journal bytes and preserve request parity.
- Fixed: the live continuation countdown now occupies one fixed-width slot, and request sizing counts a canonical version of that slot so clock speed cannot change source selection or call-site census admission.
- Fixed: macOS developer tools under the sandbox no longer fail with "couldn't create cache file" or leave xcrun_db-* temp files.
- Security (macOS): protected-tree deny rules on paths containing non-ASCII characters were not enforced, so a sandboxed process could write inside such a protected tree. The sandbox profile quoted paths as JSON, which turned characters like `é` into `\u00e9` escapes that macOS does not decode, so the rule named a different path. This affected every release since 0.1.0. Paths are now quoted for the macOS sandbox directly, and allow rules on paths containing punctuation (`.`, `-`, `+`) now match too.
- No run is left with only `done` when a host refusal or an unresolved effect blocks completion. Ordinary refusals stay recoverable when a live action exists; an effect that cannot be settled or re-observed ends the run instead of fencing it. `KNOWN_DEAD_END_FENCES` is now empty.
- `CONTINUATION_BLOCKED` is a named terminal with its reason in the summary, a distinct CLI exit and a resume refusal. A failed source read in a sub-task with no turns left names its path and result kind.
- Crash recovery replays the normal closure path, so a run that crashed after an action closed resumes to the same state as one that did not. A shell command whose receipt shows it finished, such as a local `pip install` into the run environment, settles from that receipt; only an interrupted command with no receipt ends the run blocked. Continuation evidence uses a sequence cursor after its first validated scan, so later steps resolve only newly appended journal records.
- A run started with `--timeout` can now be resumed. Its requests show the time left, so a rebuilt request never matched the recorded one: the checkpoint was refused, replay stopped at the first exchange and the run went live. Replay now compares each request with the countdown it recorded (only that value; any other difference still stops replay), and the resumed run keeps its time limit: it gets the time that was left when it stopped, counted from the end of replay. `--timeout` on `stateframe resume` still sets a new limit instead.
- Wire-visible IDs no longer depend on run order or randomness, so repeated runs of the same task send identical bytes and keep the prompt cache. The request_id format changes, and so do the edit-receipt, check-receipt, check-execution and native call IDs derived the same way: same shape, now from the task, the step and the content. Requests are otherwise byte-identical to 0.3.29. The request_id appears to the model only in the `wire-truth:<request_id>:` handles of the last message, as before, so caching within a run is unchanged. The release comparison tests mask only these named ID fields and the tool-result hashes that contain them, and fail on any other byte. Upgrading changes these IDs once: the first run of a task after the upgrade misses the prompt cache from the first ID onward, and later runs reuse it. Some old IDs ended in a `:<sequence>` suffix that is gone, so request and token counts recorded for those requests shrink by exactly those bytes. A run started on an older version cannot be resumed on this one; resume already refuses a different engine.
- Request IDs are now derived from the task, the step and the request's purpose, plus an ordinal that moves past any ID the journal already shows as submitted. A second send in one step (a route escalation, or a discarded reply asked again) gets its own ID and its own request contract. Journals written by earlier versions carry request IDs in the old form, so their IDs will not match a new run of the same task.
- Duplicate action and dispatch IDs now take ordinals from replayable journal state; sealed-submit done facts are cached before journal close, and checkpoint-observer settings reach the engine child.
- Tests: every test that starts a real `stateframe` process now runs it through one shared helper. Its deadline follows the measured budget and the host's load: it waits as long as the run keeps making progress, up to a fixed ceiling, and a stalled run fails with the stage it stopped in and the last progress seen, instead of a bare timeout on a busy machine.
- Test-only: recorded allocation corpus cases run serially outside xdist workers, require the terminal tape turn, and derive backstop deadlines from tape length; corpus runs use the shared progress-aware helper, with tape requests counted as progress.
- Test-only: xdist deferrals report their corpus count and append per-session execution records; the opt-in gate serial step checks that at least one corpus case ran.
- Fixed: the slot-affinity and tool-order shell switches were accepted from the shell but no engine reads them, so setting either did nothing. They are no longer accepted. A test now fails when a shell-settable switch has no engine or host reader.
- macOS runs now admit shell-script Python wrappers during the startup check probe, so routed runs using `--python` reach their checks while unrelated sandbox read refusals still stop the run.
- macOS checks now report an ungranted shebang interpreter opening refusal as a sandbox environment error even when the child exits zero.
- Checks no longer fail when HOME is unset or the user has no home directory (containers, random uids). Powerups and run-storage commands (gc, rehydrate) now report a clear error instead of crashing when no home can be found. Every `stateframe` command now starts without a home directory; `config init` asks for `--path` when there is none. A run with no home at all treats user-installed powerups as absent instead of refusing to start; installing, enabling and gc still ask for HOME or STATEFRAME_HOME. It also skips user-installed skills and prints one stderr notice at run start.
- Fix macOS checks for projects whose `.venv` was made by `uv`: the venv's `python` links into uv's interpreter store (a symlinked directory under `~/.local/share/uv/python`), and the check sandbox refused to start it, so every check came back as a failure and the run stalled. The check sandbox now admits each link on the way to the interpreter and that interpreter's install, read-only. Linux runs mount the same install.
- A check whose interpreter is missing inside the sandbox now reports a distinct not-found environment error; real permission refusals retain the blocked message. Neither is treated as a failed test. Startup advice covers both causes, and project or temporary-directory venv interpreters are admitted by the check probe.
- The engine's release manifest now lists the new `kernel_safe_paths.py` module, and a test fails if any engine Python file is missing from the manifest, listed but absent, or listed at an old hash.
- When token counting falls back to byte estimates after `/tokenize` fails or times out, StateFrame now tries `/tokenize` again later instead of staying on estimates for the rest of the run: once every 5 requests or 30 seconds, never more than once per request. A `/tokenize` call may take up to 25 seconds to allow for queueing on a slow tunnel, capped at the request's remaining time. With a tokenizer that stays down, a request can wait up to that long once per window. The fallback event keeps its existing reasons (`timeout`, `connection`, and so on).
- When counting never fails, request bytes are unchanged.
- Tests: measurement-journal checks share `tests/_journal.py` for live and sealed runs, a guard catches direct reads from the old `events.jsonl` location, and the masked request oracle pins baseline bytes while normalizing the countdown field.
- Tests: the clean-meter replay pins masked request hashes for requests 1-2 against 0.3.30's base, plus countdown-copy counts for requests 1-6; a callsite census that fires depending on run timing changes later requests (finding filed). The tokenizer outage test derives schema-meter calls from the tape server's request log.
- Fixed final request proof under tokenizer outages. Allocation now carries its token count, measurement method, and calibrated ratio through cache layout admission and final proof. Post fit growth falls back to the fitted request or is trimmed again before proof. A recovered exact count still rejects an undercount.
- Shipped Python lifecycle hook examples now select the StateFrame CLI interpreter through the load-time `"{python}"` argv token, so they run on hosts without `/usr/bin/python3` or `python3` on PATH, while project trust and resume stay pinned to that absolute interpreter. The hook shebang known issue is gone from `KNOWN_LIMITATIONS.md`.
- Upgrade note: the bundled `examples/hooks/*.py` scripts are no longer executable files with a shebang line; StateFrame launches them through the `"{python}"` argv token. If your own `hooks.json` points directly at one of those example scripts as an executable, change that entry to `["{python}", "<path to script>"]`. Hooks you wrote yourself are not affected.
- Tests: full runs now collect the top-level end-to-end tests in `tests/e2e/`; an ignore pattern meant for the fixture repositories there had hidden them from every full run. Fixture repositories stay uncollected, and a guard with a planted control checks both. The guard also rejects and names fixture-repository `conftest.py` files before collection can import them. Test-only; no product change.

## 0.3.30 (2026-11-04)

- Docs: `KNOWN_LIMITATIONS.md` now lists two known issues. Every command needs `HOME` or `STATEFRAME_HOME` set. The bundled hook examples use `#!/usr/bin/python3`, which some Linux hosts lack.

- Fixed: hosted HTTPS endpoints failed on Python 3.12+ since v0.1.0. The HTTPS handler read a private `urllib` attribute that Python 3.12 removed, so every `https://` send raised `AttributeError` before connecting. The handler now uses its own default TLS context; certificate and hostname checks stay on. Transport errors now carry a short redacted reason in `engine.log` (`send_error`) and `wire/*.error.txt`. A static test guard flags private stdlib attributes read from our urllib/http.client/ssl/socket subclasses.
- Under `--protect-tests task/all`, creating files that change test collection (`conftest.py`, test-package `__init__.py`, pytest config, `sitecustomize.py`/`.pth`) is now refused; before, a new `tests/__init__.py` could import product code at collection time and change the test result.
- Fixed: the queue-wait warning now reads sealed run journals (`events.jsonl.xz`), so finished runs report provider queue waits again; the reader also satisfies the journal shim guard.
- Tests: the engine-child lookup in the resume acceptance tests asks `ps` for untruncated arguments (`ps -ww`). On macOS, `ps` cut the command line to the terminal width under captured pytest output, so the `_child.py` suffix disappeared and `test_acceptance_widened_run_resumes_by_replay` failed on an untouched checkout. Test-only; no product change.
- Tests: `test_routes_cli`'s resume test installed the wire recorder without monkeypatching, so later tests in the same process inherited it. It now restores it, `HOST_STATE` is isolated in five more test files, an autouse fixture names any test that leaves an installer attribute behind, and a forced-order subprocess test reproduces the original leak. Test-only; no product change.
- Tests: a guard requires every Linux bwrap launch-argv builder to give the command its own PID namespace (`--unshare-pid` or `--unshare-all`), so an orphaned descendant always dies with its namespace instead of escaping tracking. Builders are found mechanically; a reviewed exemption covers the release runner's write guard. Test-only; no product change.
- Tests: helpers that start subprocesses without inherited `STATEFRAME_*` switches now give them a temporary `STATEFRAME_HOME`, so test runs no longer pile env seeds into the real `~/.stateframe`; a guard keeps every such helper honest.
- Tests: the tokenizer end-to-end test reads sealed measurement journals (`events.jsonl.xz`), so it checks real tokenizer measurements again instead of finding none.
- Tests: a test that leaks installer state on purpose declares it with the `expected_installer_leak` marker; the leak guard then requires the leak and still restores it, and an unmarked leak still fails.

## 0.3.29 (2026-11-03)

- Finished runs take far less disk. A fixed scripted run with a run environment went from 35.8 MB to 0.9 MB, and the bundled examples shrink about 3x before any environment is counted. Measurement journals are sealed as `events.jsonl.xz`, their blobs go into one append-only pack, preflight `requests/` records go into `requests.pack.xz`, and checkpoints and the run environment are removed once the result cannot be resumed. Interrupted, killed and stopped runs keep everything resume needs. `wire/` and `spec.json` are never touched, and request bytes are unchanged.
- Changed: the layout of a finished run directory. Scripts that read its files directly need updating. Once a run cannot be resumed, `env/` is removed and `env-manifest.json` records what it held; `worker/measurement-runs/<id>/events.jsonl` becomes `events.jsonl.xz`; loose `blobs/*.zlib` become `blobs/pack-0001.sfpk` with an index; `requests/*.json` become `requests.pack.xz`. Pass `--keep-run-env` (or set `STATEFRAME_KEEP_RUN_ENV=on`) to keep `env/`, and `--keep-checkpoints` to keep checkpoints. `stateframe inspect` reads both layouts, and so does `stateframe rehydrate`, which rebuilds `env/`. Interrupted, killed and stopped runs keep the old loose files until they finish.
- Run environments are cloned from a shared read-only seed under `~/.stateframe/env-seeds/` (copy-on-write where the filesystem allows it, hard links for package files on ext4). `STATEFRAME_ENV_SEED=copy` restores plain copies.
- New `stateframe rehydrate <run>` rebuilds a removed environment from its seed or from `env-manifest.json`, says loudly when the result is not exact, and lists every difference. `--keep-run-env` or `STATEFRAME_KEEP_RUN_ENV=on` keeps the environment instead.
- New `stateframe gc` previews and, with `--apply`, reclaims storage in older runs. It reads both layouts and never changes unfinished runs unless asked. It prunes shared seeds only when it scans the default runs home, or with `--prune-seeds`.
- Fixed: a run environment refused while it was being prepared stayed on disk (about 33 MB per run) although the run went on without it.
- Fixed: finished-run checkpoints could stay on disk. The engine leaves candidate workspaces inside checkpoints read-only, so removing them failed with EACCES (permission denied), and the error was only printed as a warning. Checkpoint and environment removal (at finish and in `stateframe gc`) now makes directories writable first. File modes are never changed, so files hard-linked into a shared seed keep theirs.
- Fixed: the `LATEST` checkpoint pointer could name a checkpoint directory that was not complete yet. Checkpoint pooling now also works on Linux.
- Run directories started on an older release cannot be resumed after upgrading, because resume needs the engine release that started the run. `stateframe resume` refuses them with: "cannot resume: this run was made by engine release <old>, the installed engine is <new>; resume replays the run on the same engine, so it needs the release that started it". Resume such a run with the release that started it. Reading still works on them: `stateframe inspect`, request records and measurement journals read them unchanged, and `stateframe gc` reclaims their space without changing what reads back. `stateframe rehydrate` refuses them, with "<run> has no env-manifest.json; it still has its environment in env/, so there is nothing to rehydrate" while the old environment is still there, or "<run> has no env-manifest.json, so its environment cannot be rebuilt; runs made before StateFrame recorded one have no manifest" once it is gone.
- See [Run storage](docs/guide/storage.md) for formats, switches and recovery.

## 0.3.28 (2026-11-03)

- Runs no longer stop mid-task with `FrameRequestAllocationError` (`closure_units_undelivered`, with or without `final_wire_proof_missing` or `closure_omissions_unreconciled`) when the last fit before sending drops a selected source page. StateFrame now defers that page behind its read route, the same way it already did earlier in allocation, and proves the rebuilt request again. Deferral is bounded to one per selected file; other proof failures still refuse.
- On a 22-file repository, v0.3.10 refused mid-run in 3 of 3 live runs; with this change, 0 of 3 refused.
- New test guard: every recorded allocation refusal we have (34 runs) is replayed without a model and must finish. A deliberately broken deferral makes it fail.
- When nothing is dropped, request bytes are unchanged.

## 0.3.27 (2026-11-03)

- A model request waiting for a busy server slot now stays alive past its per-request timeout when `/slots` or `/health` returns any HTTP status, including 401, 404, 501, and 503. The extra wait ends at the run deadline or `STATEFRAME_QUEUE_WAIT_MAX_S` (1800 seconds by default). A response that has started still has its per-request deadline. Each extended send records `provider_queue_wait`, and the run prints one queue warning.
- Request-body uploads now have a progress watchdog (`STATEFRAME_SEND_STALL_S`, 90 seconds by default). A stalled upload closes its connection and enters the ordinary frozen-byte transport retry policy, with one `send_stall` journal event per failed attempt. Healthy probes extend queue waits only after the entire body was sent. The sending process decides whether the body finished before the per-request deadline, at its last socket write, and the caller waits for that verdict within the unchanged hard deadline, so a busy machine no longer fails a request whose upload finished in time.
- In-flight probes use the request's selected endpoint and API key, never follow redirects, and are bounded by the request's hard deadline. Post-failure health recovery uses that same destination, including for routed requests. Model requests without a configured key send the same headers as before.
- Measured in one contended live run against a shared server: requests rode out 28 queue waits, the longest 193 seconds, with no transport errors, where the previous release failed all 4 requests in about 80 seconds without a response. A request whose upload stalled was cut off after 15 seconds of no progress, and its retry on a new connection succeeded 18 seconds after the stall began. The previous release stayed blocked on that write for the full 40-second test window.
- A profile that sets `STATEFRAME_SEND_STALL_S` or `STATEFRAME_QUEUE_WAIT_MAX_S` is refused by earlier versions ("unconsumed STATEFRAME settings").
- Health probes remain separate from model sends and do not change the request body, wire tape, or replay records.

## 0.3.26 (2026-11-03)

- Add powerups: an installable package of a skill, command tools, lifecycle hooks and an optional MCP definition, selected once and kept. `stateframe powerups install|enable|disable|list|show|remove|trust|promote` manage them; `--powerup NAME[=MODE]|PATH`, `--powerup-set NAME.KEY=VALUE` and `--no-powerups` adjust one `run` or `chat`. Each powerup is off, offered (only its skill catalog line is shown), on, or auto (on when its file and task rules match), per user, profile, trusted project or command. Selected parts enter the existing skill, tool, hook and MCP loaders with the same limits as hand-written ones, so with `--shell-sandbox off` powerup command tools run on the host like any shell tool; user `--tools` and `--mcp` take the tool schema allowance first.
- A broken, changed or over-budget powerup is skipped with a one-line notice and recorded in `spec.json`; the run continues. The spec pins each powerup's digest, and resume refuses a changed one with `POWERUP_CHANGED`. An unreadable powerup state file turns every powerup off for that run. Powerup digests now use a new format, so after upgrading every enabled or trusted powerup is skipped until it is reviewed and trusted again. An enabled powerup prints `powerup NAME disabled: re-trust required: pinned with an older digest format; run 'stateframe powerups enable NAME' after review`; a trusted project powerup prints `powerup NAME disabled: re-trust required: project powerup changed or pinned with an older digest format; run 'stateframe powerups trust --repo REPO' after review`. Resuming a run recorded before the upgrade stops with `POWERUP_CHANGED: NAME: pinned with an older digest format; re-trust required`. Installed powerups start off until enabled.
- Three working examples ship off by default in `examples/powerups/`: `py-format` (ruff format after edits), `test-gate` (a configured check before submission) and `repo-grep` (a bounded read-only search command). When ruff is missing, `py-format` does nothing and prints one notice; when its check program is missing, `test-gate` refuses submission. With no powerup selected, request bytes and the run spec are unchanged.

## 0.3.25 (2026-11-03)

- Shell-enabled runs now resume from a checkpoint instead of replaying from the start. Two things kept this from working. Every save after a shell step failed with `cannot pickle 'socket' object`, and three failures in a row turned saving off. Resume also never offered a checkpoint to a run with the shell on. The open execution session is now saved without its supervisor process, control socket and log, and a restored run starts a fresh session the next time it runs a command. A checkpoint already copies the run environment and shell scratch state, and none is taken while a background job is running. On a scripted run killed at request 3, resume took 13-14 s from the checkpoint against 18 s by full replay; the gap grows with the run's length. Run vitals now report `checkpoint_failures` and `checkpoint_saving_disabled`.

## 0.3.24 (2026-11-03)

- Token counting now works against a llama.cpp server started with `--api-key`. StateFrame called `/tokenize` without the key, the server refused it, and every request was sized by an 82 KB byte estimate instead of real token counts. That estimate is tighter than the token budget, so source the model had just read could be left out of the next request. The key is now sent to `/tokenize` when it is on the same origin as the model endpoint, and never to a different host or across a redirect.
- When token counting does fall back, the `token_counting_unavailable` event now says why: `unauthorized`, `http_error`, `connection`, `timeout`, `bad_response`, `no_url` or `disabled`.
- Against a server without a key, request bytes are unchanged.

## 0.3.23 (2026-11-03)

- A shell command that only creates directories (for example `mkdir -p pkg/batch`) no longer leaves its effect unresolved. Directories are not recorded as file changes, so the effect stayed `unknown` and every later tool call except `done` was refused with "no typed repair action on the live menu", a dead end present since 0.3.0. The effect now settles as applied from its journaled shell receipt when it belongs to the same run and effect and every recorded path is a valid workspace-relative path. As before, the exit code does not decide this.
- A new test (`tests/test_refusal_names_live_action.py`) checks that every recorded refusal names an action offered on the next request's tool menu. Fences that can still leave no such action are listed by name in `KNOWN_DEAD_END_FENCES`.

## 0.3.22 (2026-11-03)

- Fix (macOS, regression in 0.3.15-0.3.21): background jobs and execution sessions whose process started a child in a new session (setsid) ended the run with ENGINE_ERROR "descendants survived SIGKILL; signal permission denied", because cleanup never signalled that detached child. Cleanup now stops it with a signal the kernel delivers only if the process's PID generation still matches, so a reused PID is never signalled, and the cleanup error names the real cause instead of always saying "signal permission denied". If that kernel signal is unavailable, cleanup re-checks the process identity immediately before a PID signal and labels that path. Tests in `test_launch_unit_kill.py` that asserted the setsid child survives on macOS encoded this bug and now assert no survivor on every platform. Cleanup also keeps adopting members of the launch process group after the leader exits (members born before the leader was reaped), so a fork burst whose parents die between scans no longer leaves an untracked process holding the output pipe ("output pipe held by untracked descendant").

## 0.3.21 (2026-11-03)

- Stage 2 fixes `chains.tree_hash` (NUL and lone-surrogate collisions), `behavior_bridge._files_hash`, `kernel_state_owner_inventory._source_revision_vector`, `swebench_env._dependency_manifest_digest`, the expert-gap closure freshness check, `kernel_remaining_sites.current_workspace_revision`, `long_horizon_protocol._staged_digest`, and both workspace-truth fact revisions. The digest guard now has an empty allowlist and detects NUL-tagged ticket payloads.
- All normal-input request bytes remain unchanged, including multi-file owner inventory, remaining-sites, chain, workspace-truth and staged-task values. NUL or surrogate inputs use typed digests. Cache keys and closure freshness now also compare ordered dependency paths, so the compatible no-terminator revision residual cannot reuse a fact or plan for a different path list.
- Persisted closure plans carry `dependency_digest_format=stateframe.dependency_revision/2` and host-only `dependency_paths`; old plans rebuild. SWE-bench manifest digests carry `stateframe.swebench_dependencies/2` and old ready/failed markers or repair contracts are refused. Staged task records carry `task_digest_format=stateframe.staged_task/2` and old records fail validation.
- The replay acceptance helper requests untruncated `ps` command lines. On this Linux host the default width hid `_child.py`, so its child discovery failed even though the engine had reached the paused request.

## 0.3.20 (2026-11-03)

- Add `STATEFRAME_FINAL_CACHE_LAYOUT` (opt-in, off by default): each request places the typed state frame after the stable carrier rows and moves current authority into the final message, so a local server can reuse more of the previous prompt. Measured live on Qwen3.6-35B-A3B with llama.cpp over 20 runs, the server reused 34% more cached prompt tokens per request from request 2 on (6,164 against 4,595), and the cached share rose from 20.9% to 25.7%. A request that would not fit the prompt envelope in this layout is sent in the normal layout instead of stopping the run. It cannot be combined with the page log (`STATEFRAME_PAGE_LOG` in a custom profile). See [Running](docs/guide/running.md#prompt-cache-current-authority-last).

## 0.3.19 (2026-11-03)

- Three tree digests that could give two different trees the same value in normal use are fixed, and three more no longer confuse a missing or unreadable file with real content. One shared helper, `kernel_tree_digest.py`, records each path with an explicit type (regular file, missing, unreadable, symlink with its target, directory) instead of concatenating paths and bytes or hashing a sentinel string such as `<missing>`. Each site hashes under its own versioned domain. Fully fixed: the get-sure workspace fingerprint (`a.py`="x" matched `a.pyx`=""), the ship-tree smoke digest (same pair, and a missing file matched a file containing `<missing>`), and the realtask snapshot digest (a symlink `x -> y` matched a file `x` containing `L:y`). Missing-file case fixed: `_revision12` (missing matched `<missing>`), `dependency_revision` and the source-closure revision (missing matched `<unavailable>`), and the coordinated-change tree revision (missing matched an empty file).
- Request bytes are unchanged. `_revision12`, `dependency_revision`, the source-closure revision and the coordinated-change revision reach model-visible text (fact block headers, `dependency_revision=` rows, batch tool observations), so they keep the 0.3.18 value whenever every listed path is a readable regular file, and only a missing or unreadable file now hashes under its own typed encoding. That 0.3.18 encoding has no terminator after each file's content, so two different path lists can still give the same value (for example `a`="bc", `d`="e" and `a`="b", `cd`="e"); see KNOWN_LIMITATIONS.md.
- Persisted formats: realtask task rows, snapshot metadata and controller records now carry `digest_format=stateframe.realtask_tree/2`, and a row or snapshot made by 0.3.18 is refused with a rebuild message instead of being compared. Ship-tree smoke results and baselines carry a format marker, so a result from an older run is recomputed, not reused. The get-sure fingerprint is only compared within one call.
- A new test guard scans the engine for hashes fed unframed path and content bytes and fails on any new one; the remaining sites are pinned by name until stage 2 (see KNOWN_LIMITATIONS.md). The guard cannot see the compatible encoding's remaining case above; a dedicated test pins it instead.

## 0.3.18 (2026-11-03)

- The dependency-license guard's planted-import check writes its probe into a temporary package instead of the shipped `src/stateframe` tree, so a parallel worker (`pytest -n`) scanning the shipped package no longer sees the probe and fails. A new test runs the planted and shipped scans concurrently.

## 0.3.17 (2026-11-03)

- Release-comparison tests run each compared tree under its own interpreter and check which `stateframe` package it imports before comparing bytes. The engine's child process drops `PYTHONPATH`, so a shared interpreter could import an installed copy instead of the tree under test.
- `test_hook_wiring_parity` and the edit-scope parity test pin the stable tool head off on both sides; since 0.3.13 the base release defaults it on, and only the candidate side had been pinned.
- Tests that compare request bytes with an older release must now state every switch whose default has changed since then. `tests/tools/changed_defaults.py` lists those switches (so far the stable tool head, from 0.3.13), and `tests/test_cross_version_pins.py` fails if a comparison helper is called without one. A planted omission is checked to fail.
- The request comparison tool (`tests/tools/compare_no_mcp_requests.py`) now compares with the same 0.2.3 tree and settings as its test, so its byte-identical result holds from the command line; `--current-defaults` shows how today's defaults differ instead.

## 0.3.16 (2026-11-03)

- Two slow acceptance tests (`test_e19_volatile_shell_observation_is_byte_identical_on_resume` and `test_no_skills_wire_matches_023`) no longer time out on loaded test hosts. Their subprocess timeouts are now 1.5 times the slowest wall time measured on the slowest gate host under heavy load, recorded next to the measurement in `tests/acceptance/_support.py`, instead of a fixed 240 seconds. A guard test fails if either test goes back to a bare timeout or a measurement goes unused.
- `test_existing_discount_requests_match_untouched_0_2_8` compares the 0.2.8 request bytes with the stable tool head switched off again; since 0.3.13 turned it on by default, the test had compared against the new default and failed. The shared byte-capture helper now requires every caller to state the stable tool head setting, so a default change cannot slip into a byte comparison unnoticed.
- The launcher test for the process-count limit (`test_launcher_session_umask_limits_and_fds`) no longer fails when other processes start or stop during the test, or when the inherited soft limit is lower than the ceiling the launcher asks for.
- This release changes tests only; the installed engine is identical to 0.3.15.

## 0.3.15 (2026-11-03)

- Process-group cleanup now uses the leader identity captured when the process starts. A reused PID cannot authorize a later group signal, including when cleanup runs without a descendant monitor. Request bytes are unchanged.
- Outer checks now clean their own check group and acknowledge cleanup. Run, hook and check cleanup stop surviving group members before reaping an exited leader; Linux retains the launch identity when pidfds are unavailable.
- Check, job, environment and release cleanup keep the launcher unreaped until group escalation finishes. Job readers cannot reap the leader during requested cleanup. A missing launch record or descendant family reports unverified containment, and a forced kill is recorded as a timeout. Outer checks acknowledge process cleanup before removing temporary files. On macOS, detached descendants are reported as survivors when they cannot be signalled safely.

## 0.3.14 (2026-11-03)

- The stable tool head now lists the run's full set of offerable tools from the first request, so the tool list no longer grows on request 2 and the server can reuse the cached tools, system prompt and task from request 2 on. The current step's callable menu still controls what can run, and a tool first seen later is still appended. Measured live on Qwen3.6-35B-A3B with llama.cpp, one run of each bundled example: request 2 hit the cache in every run, and the cached share of prompt tokens from request 2 on rose to 37-47%, from 18-22% without the seed. The seed lists five tools earlier than before (`authored_check`, `decide`, `insert_before`, `predict`, `work`), which makes the cached head about 680 tokens larger on every request. In 15 sampled first requests with those five listed, the model called none of them, the same as without them.

## 0.3.13 (2026-11-03)

- The stable tool head is now on by default: each request lists the tools offered so far in the run, in first-seen order, so the server can reuse the cached tools, system prompt and task. The current step's callable menu still controls what can run. Set `STATEFRAME_STABLE_TOOL_HEAD=off` in the shell or a custom profile to restore per-step tool lists and the previous request bytes.
- Measured on Qwen3.6-35B-A3B with llama.cpp over 30 runs (three bundled examples and two harder multi-file tasks, three runs each way): uncached prompt tokens per run fell 25% and wall time per run 15%, every run with the stable tool head submitted, and hidden-test scores were no worse. See [Running](docs/guide/running.md#prompt-cache-stable-tool-head) for the per-task table.

## 0.3.12 (2026-11-03)

- Add `STATEFRAME_REQUIREMENT_RECHECK` (opt-in, off by default): the first time the model says it is done, StateFrame answers once with the task's own sentences as a numbered checklist and asks the model to check each one before finishing. It never asks with fewer than 2 steps left or when the task has fewer than 2 sentences, and it makes no extra model call. On one harder multi-file task it raised the hidden-test score from 2 of 9 to 8 of 9 in 2 of 3 runs; on a task every arm already passed it roughly doubled the requests. With the switch off, request bytes are unchanged.
- Correct the project-instructions note in KNOWN_LIMITATIONS: with more runs, the process-guidance `AGENTS.md` showed no reliable gain.

## 0.3.11 (2026-11-02)

- Scoped runs now refuse edits to existing product files outside their editable set before changing the workspace. The refusal names the file and how to widen the scope; new product files remain allowed under the existing rules.
- The host warns and marks a run unsuccessful if a sealed candidate contains changed existing files it cannot apply. Shell writes restored for being outside scope now say REFUSED in the model reply.
- Checkpoints now remain available when StateFrame starts under a permissive umask. Its own state directories and checkpoint key are created with private permissions; existing owned directories and keys with loose permissions are tightened safely.
- A run whose checkpoints are disabled now prints one warning on stderr with the reason. Normal runs keep the same request bytes and output.

## 0.3.10 (2026-11-02)

- New opt-in `--edit-scope widen` (or `STATEFRAME_EDIT_SCOPE_WIDEN=on`): edit and file-operation tools can admit up to 24 existing product files beyond a scoped run's starting set, in action order and across repository directories. Tests, named checks, hook inputs, links and special files remain refused. Each admission records its pre-edit digest in the durable journal; the host requires and rechecks it before carrying writes, deletions and moves into the result. New-file roots stay fixed; shell cannot initiate widening.
- Before this, a `str_replace` on such a file could appear to apply and then be left out of the result; with widening on it is kept.
- Runs with widening on resume by replay rather than from a checkpoint. With the option off, request bytes are unchanged.

## 0.3.9 (2026-11-02)

- Add `STATEFRAME_GIT_COMMIT` (opt-in, off by default): the agent can call `git_commit(message)` and `git_branch(name)` to split its work into reviewable commits. Commits are snapshots in the run folder; your repository and the working copy are never touched, and secret paths are never included. After the run, each branch is written as a `git format-patch` series under `<run-dir>/commits/<branch>/`, ready for `git am`. Commits are deterministic, an unchanged commit is refused, and resume serves recorded commits instead of committing again.
- With the switch off, the tools are not offered and request bytes are unchanged.

## 0.3.8 (2026-11-02)

- Add `STATEFRAME_SHELL_STATE` (opt-in, off by default): the shell keeps its working directory and exported variables between foreground calls, so `cd sub && export X=1` followed by `pwd; echo $X` prints `sub` and `1`. A directory outside the workspace or one that no longer exists falls back to the workspace root, shell-maintained and `STATEFRAME_*` variables are never carried, and a timed-out call keeps the previous state. The state is part of each call's replay record, so resume reproduces it and refuses a call started from a different state. Background jobs and custom or MCP tools are unchanged.
- With the switch off, shell commands, request bytes and the tool tape are unchanged.

## 0.3.7 (2026-11-02)

- A repository with more than 200 source files no longer needs `--target`/`--edit` when the task or its chosen checks point at the files. StateFrame chooses up to 12 editable files: those the task names, then the modules imported by the checks you chose (`--check`, or test files named in `--test-cmd`), then one more import hop. It prints the list at startup. With nothing to go on, or with more than 8 selected test files, it stops and asks for the flags as before. `--target` and `--edit` still decide when given.
- The scope is fixed for the run; a file outside it stays read-only context. If the choice misses the file the fix needs, rerun with `--edit`.
- Runs that started before this release build the same task and send the same request bytes.

## 0.3.6 (2026-11-02)

- MCP servers on a busy Linux host no longer fail discovery with "cannot identify private MCP PID namespace for supervision". After `initialize`, StateFrame waited at most 0.2 s for its resource monitor to find the server's private PID namespace, and one monitor sample walks the whole host process table. The wait is now 2 s, scaled up to 16 s when the host's load exceeds its CPU count, and never past the call's deadline. It still ends at once if the monitor fails or the server exits.
- Request bytes are unchanged.

## 0.3.5 (2026-11-02)

- Fix runs stopping mid-run with `FrameRequestAllocationError ... failures=source_delivery_partial` after the agent re-read a file that an earlier, fuller request had deferred. The old deferral notice stays in the request's stable prefix, so the source proof still saw a declared deferral, skipped the file because it was now complete, found nothing left to defer and returned before marking the delivery complete. The request was refused with no actual source missing. A delivery whose deferred files are all complete and verified on the final wire is now marked complete, the same way a delivery without a deferral notice already was.
- Measured on a recorded failing run replayed through a scripted endpoint at the default budget: 0.3.4 refused the 7th request; this release sent all 37 and finished. Runs that never hit the case send the same requests byte for byte.

## 0.3.4 (2026-11-02)

- A Linux sandbox no longer drops a read-only mount that crosses a host mount boundary. Since 0.2.12 a read-only path beneath a read-only-mounted parent is not mounted again; a recursive bind can omit unbindable submounts, so the child now keeps its own mount when the host has a mount point between the two. Paths under the sandbox's own `/dev` and `/proc` keep theirs too, and if the host mount table cannot be read, nothing is pruned.
- The test interpreter is no longer probed a second time when it is the exact path the engine interpreter probe already proved imports pytest. Any other path, including a symlink to the same binary, is still probed.
- Scanning PATH directories for executables takes one `lstat` per entry plus a `stat` only for links, and admits exactly what it did before: a regular file after following links that the user can execute. Unreadable, vanished or dangling entries are skipped.
- Stopping a sandboxed command no longer risks signalling an unrelated process group. The group kill now runs only when the launcher is still the same live process (same start time, not a zombie) and still leads its group; if its PID was reused, the group is left alone.
- Request bytes are unchanged.

## 0.3.1 (2026-11-02)

- Fix runs on mid-size repositories failing before their first request with `FrameRequestAllocationError ... failures=closure_omissions_unreconciled`. Above about 12 candidate source files, the bounded source closure stops scanning and records the next file as "closure file limit reached". The final source proof counted that unopened file as undelivered source and refused the whole run. A file the walk never reached is now a scan-scope fact: the run proceeds, and the file stays listed in the frame's file inventory and repository map, where the agent can read it. The journal keeps the omission with its continuation handle. An omission on a path whose units were selected for delivery still refuses the request, as do unavailable and out-of-scope sources.
- Requests on repositories under the closure limit are unchanged byte for byte.
- Known limitation: on such repositories a longer run can still stop mid-run with `closure_units_undelivered` or `source_delivery_partial` once earlier read pages no longer fit. Measured live on a 22-file repository: 0.2.8 and 0.3.0 sent 0 requests; this release sent between 6 and 25 in four runs before stopping. See KNOWN_LIMITATIONS.md.

## 0.3.0 (2026-11-02)

- Checkpoint saves now check free space before capture and skip low-disk saves without pausing the engine. The automatic floor is at least 1 GiB and three times the latest state size; `STATEFRAME_CHECKPOINT_MIN_FREE_BYTES` overrides it, including `0` to disable the check. Saving resumes after space recovers, and skip events stay out of model requests.
- Mid-request resume now verifies the in-flight request byte for byte on both full replay and checkpoint restore. Tokenizer fallback telemetry no longer advances the journal sequence, which could shift check IDs and edit receipts when tokenizer availability changed between attempts. An in-flight mismatch now stops before a live send.
- Checkpoint restore now preserves the resumed attempt's replay control, complete recorded tail, and check timing. The token meter had tracked journal subscriptions by `id()`, which changes on restore; duplicate subscriptions shifted edit receipt IDs. Tracking journal objects preserves the IDs, and kill-and-resume checks verified byte-identical next requests.
- On Python 3.11 and 3.12, checkpoint restore did not reach the running engine. Before Python 3.13 a frame's locals are a snapshot, so the saved values went into a copy and the engine continued with the new attempt's setup objects; on Linux this stopped the run with "workspace ownership changed". Restore now writes the saved values into the suspended frame, and the workspace lease is re-derived from the original run folder and locked again.
- Checkpoints are saved at every step by default (was every 15 steps), so resume usually replays nothing. Each save pauses the engine about 0.2 s and is written in the background. At request 110 of a 120-request run, resume reached the next request in 47 s, versus 72 s with the old cadence.
- Checkpoints are on by default. Set `STATEFRAME_CHECKPOINT=off` to opt out; an unfaithful restore still falls back to full replay.
- Runs with hooks resume by replay and never restore a checkpoint. Restoring could re-run hooks that had already fired between the checkpoint and the interruption. A resume with hooks configured records `resume.checkpoint` as skipped with reason `hooks_configured`, writes a `checkpoint_skipped` event and prints one line saying it is replaying instead. Checkpoint restore applies only to `--shell off` runs.
- Runs with per-step models also resume by replay and never restore a checkpoint. The resume records `routes_configured` as the skip reason, unless hooks are configured too, and keeps the request and route checks during replay.
- Measured from a clean install on Qwen3.6-35B-A3B, killed at the second model request: without hooks, the checkpoint restored and verified, the resumed request was byte-identical, and resume reached it in 23.2 s versus 27.8 s by full replay. With hooks on all six events, resume replayed and the resumed request was byte-identical.

## 0.2.13 (2026-11-02)

- Add `STATEFRAME_STABLE_TOOL_HEAD` (opt-in, off by default): one append-only tool list per run, so the server can reuse the cached tools, system prompt and task between requests. Only the current step's tools can run; a listed but unavailable tool gets the usual not-offered reply, and a short note names the callable tools. With the switch off, request bytes are unchanged.
- Measured so far on Qwen3.6-35B-A3B (llama.cpp): about 6k cached prompt tokens per request after the step where a new tool first appears (about 20% of the prompt on multi-file tasks, up to about 40% on small ones), against 0-3% reuse without the switch. Task outcomes matched in 3 paired runs on two tasks; the effect on total run time is not established. This is a small sample.

## 0.2.12 (2026-11-02)

- Start faster: the engine ships its switch registry instead of parsing the engine source at every start, cutting process start to the first model request from about 90 s to about 45 s on a loaded Linux host. A fingerprint of the declared files guards the shipped registry; on any drift the engine falls back to the scan.
- Keep editable test files out of the starting-file hint for file-creation tasks. When a task names a new output, use a public file beside it or a declared new-file target without inventing a source file. Source-window budgeting skips non-public targets while the public-path validator stays strict.
- Sweep runnable Quickstart and README commands and every bundled example from a clean install, with a broken-release positive control and a release-routine script.
- The startup check of the model server (`/v1/models`, and `/slots` on llama.cpp) tries once more when the server takes longer than 10 seconds to answer, so a run no longer fails to start because a busy or shared server stalled one request. An HTTP error or a refused connection still stops the run at once.
- The startup check of the engine and test interpreters tries once more, with twice the time limit (60 s, then 120 s), when it times out, so a run on a heavily loaded machine no longer fails with a healthy interpreter. If both attempts time out, the message says it timed out under load; an interpreter that exits with an error is reported at once as broken or incomplete.
- Each execution supervisor request carries an id, and late replies to earlier requests are discarded. A reply that arrived after the timeout can no longer corrupt the next call ("startup probe could not run safely: Extra data"). The supervisor timeout is `STATEFRAME_EXEC_RPC_SECONDS` (default 15) scaled by host load per CPU (1 to 8).
- System executable directories are scanned once per process instead of once per capability build. This removes 10 to 30 s of startup CPU on Linux, and the resulting capability is unchanged. `STATEFRAME_STARTUP_PROBE_SECONDS` (default 60, at most 300) sets the interpreter startup probe limit.
- Sandboxed Linux commands now start in about 0.5 s instead of about 3 s. The inner sandbox no longer re-binds every executable on PATH under the already read-only /usr (7 mounts instead of about 425). The mount view and access set are unchanged, and a containment check confirms nothing escapes.
- Linux: checks no longer fail with exit 127 when the test Python is a shared-library build under `/usr/local` (the official python container images, pyenv `--enable-shared`). The check sandbox now exposes the loader cache, as the shell sandbox already did, so `libpython` is found; the rest of `/etc` stays out.
- Tests that kill engine processes now verify each process's start identity and command before signalling, and refuse invalid, own and own-group targets.

### Security

- On Linux, an MCP server whose launch ran past the MCP timeout while its sandbox was still being set up could outlive the timeout and keep running with no supervisor (no wall-clock or memory limit), though still confined by its sandbox namespaces and dropped capabilities. Affected: 0.2.4 through 0.2.10, MCP servers on Linux only. The shell tool was not affected, and neither was macOS, where the MCP server runs as the launched process itself and cannot fork.
- Fix: a timed-out or stopped sandbox launch is now killed as a whole unit (the launcher, its process group and every tracked descendant), and cleanup fails instead of reporting success when any member survives. The same cleanup now covers the check and probe runners and the execution supervisor's shutdown.

## 0.2.9 (2026-11-01)

- Add optional per-step models. Each request is assigned a role (`read`, `plan`, `edit`, `finish`, `decide2`, `unit`) from what the engine already knows, and each role can have its own endpoint, model, sampling, limits, slot, tokenizer and cost rates. Set them with `--route ROLE.FIELD=VALUE`, `STATEFRAME_ROUTE_<ROLE>_<FIELD>`, a TOML or JSON routes file, or the profile. `stateframe config init` writes a commented example.
- With no route settings, requests are byte-identical to 0.2.8.
- A reply that edits files or says done from another role's model is discarded unrun and the same step is asked again of the `edit` or `finish` model, from the same frame.
- Each role's server is checked at start. Remote endpoints need a per-role opt-in (or the global one), including on redirects. Routed requests never go through an HTTP proxy.
- Runs print their effective routes at start and per-role sends, discarded replies, tokens and estimated cost at the end.
- Resume records each request's route before it is sent and verifies it on replay. Changing a route on resume is refused; `stateframe resume --route` may move an endpoint or rename a model.
- The request in flight when a routed run stopped is checked against its rebuilt copy on the first resume, and on a later resume only when the previous resume recorded that its own check passed. Otherwise the run resumes by full replay without that check and says so. Routed runs never restore from a checkpoint; they replay.
- `shell` calls are not escalated: they run on whichever role's model asked for them, including commands that write files. `--shell read-only` prevents that.
- Workspace-writing custom, skill and MCP tools escalate to the `edit` model like built-in edits.
- After a failed test run on the current code, the next request goes to the `plan` model.

## 0.2.8 (2026-11-01)

- Add opt-in project instructions: `--instructions` gives the agent the repository's `AGENTS.md` (else `CLAUDE.md`), and `--instructions=FILE` a chosen file. The text is bounded to 6,144 bytes with a visible truncation note, appended once to the end of the system prompt so the request head stays cache-stable, framed as untrusted repository content that cannot change tools, the sandbox or engine rules, and pinned by SHA-256 so resume refuses a changed or missing file. Without the flag, requests are unchanged byte for byte.
- Measured: on Qwen3.6-35B-A3B the three bundled examples passed 9 of 9 runs with and without a realistic `AGENTS.md` (27 and 28 model requests), so the feature ships off by default.

## 0.2.7 (2026-11-01)

- Use non-pytest `--test-cmd` commands as the engine's whole-command check, with exit-code results and bounded failure output in the frame.
- Discover common Python, JavaScript, TypeScript, Go, Rust and shell test files, plus configured check resources, for edit protection and change reporting.
- Keep pytest selector checks and their existing behavior for pytest commands.
- On macOS, allow the host-declared check executable through the existing sandbox read policy when it is outside Python's installed roots.
- Keep generic checks available through worker projection, edits and completion; label a successful generic run "verified by check command".
- Allow repositories without tests: use an explicit `--check-cmd`, a declared build or type check, or an agent-written check; label runs with no evidence `unverified: review the diff`.
- Change test protection from 0.2's lock on all pre-existing tests to `--protect-tests off` by default. Use `--protect-tests all` for the old behavior or `task` to lock judging tests. Report every changed test separately and qualify results when tests appear weakened.
- Let a run stop with structured evidence when a judging test is reported wrong, without claiming verification.
- Classify test verification from the command actually run; lock command-selected and initially failing task tests; detect Python suite-wide skips and assertion comparison changes; accept wrong-test evidence for strict pytest runs.
- Selected skills never bypass `task` or `all` test protection. With protection `off`, skill-driven test edits are reported and possible weakening qualifies the result, just like other test edits.
- Start generic runs at a source file when an empty package initializer would otherwise prevent the first request from being allocated.
- Keep no-flag request bytes identical to 0.2.6; advertise structured wrong-test evidence on explicit protection selection in editable modes and generic runs.

## 0.2.6 (2026-11-01)

- Add opt-in lifecycle hooks for start context, tool guards and notes, submission gates, and terminal notifications. Hooks run in the sandbox, use explicit configuration or digest-trusted project files, and replay completed results from the run tape. See [Hooks](docs/guide/hooks.md).
- `pre_tool` and `post_tool` hooks also see `skill_load` and MCP tool calls. An MCP call is checked against the arguments it will actually send, including a `why` field the server declares.
- With no hooks configured, the request bytes, tool tape and journal event kinds match 0.2.5; the child does not import the hook modules.
- On Linux, hook network mode `loopback` is a private network namespace, as it is for shell commands. A hook that must reach a service on the host's loopback needs `full`.
- Measured so far: two live runs on Qwen3.6-35B-A3B from a clean install, with hooks on all six events, were each submitted in 4 requests with their checks passing. In both, every event fired and the stop hook's one veto reached the model. This is a small sample on one small task.

## 0.2.5 (2026-11-01)

- Model requests never go through an HTTP proxy. A proxy set in a profile, or a macOS system proxy, could receive a local run's requests, including the task and API key.

## 0.2.4 (2026-11-01)

- Add explicitly selected reusable skills, a bounded catalog and on-demand instruction loading. Optional command definitions require separate trust and use the existing sandbox and replay path.
- Pin selected skill bytes for resume and refuse changed or missing bundles before replay.
- Add opt-in MCP stdio tool servers with sandboxed discovery and calls, bounded schemas and protocol messages, and tape-aware replay.
- Keep the protocol client in the engine, contain each server through a private Linux PID namespace or macOS process-creation denial, and bound model-facing omission notes to fixed reason codes.
- Harden Linux namespace isolation when supported by bubblewrap and account for nested PID namespace descendants in server resource limits.
- On Linux, a busy desktop (hundreds of threads owned by the same user, for example a browser) could make every sandboxed check fail with "Creating new namespace failed: Resource temporarily unavailable". The process limit is now set after the sandbox starts, relative to the real user's current thread count, so other programs' threads no longer block it. Sandboxed commands keep a hard task limit.

## 0.2.3 (2026-11-01)

- Requests to a stock llama-server failed with HTTP 415 once they reached 32 KiB; compression is now off by default. If compression is enabled for a compatible relay and a server refuses it, the request is sent once more without compression.
- Resume now tells releases apart: the engine fingerprint it compares is refreshed for this release (0.2.1 and 0.2.2 carried the 0.2.0 value, so a run started on an older release was admitted and then fell back to replaying its recorded requests).

## 0.2.2 (2026-11-01)

- Multi-file requests now offer current product code before repeated-read and navigation bookkeeping. Coverage lines show which source ranges are in view and whether a file changed since its last read when that comparison is available. Small files of at most 60 lines and 2 KiB can be shown whole when the request budget allows. Code bookmarks keep the failing test and related product source in view when the current check has a usable source location.
- A completed batch of proved unchanged reads costs one no-progress watch unit instead of one per file; repeated unchanged batches still end `STALLED`. `STATEFRAME_CODE_BOOKMARKS` is on by default; setting it off restores 0.2.1 behavior byte for byte. `STATEFRAME_READ_LOCKOUT` remains an independent, default-off switch with a two-request maximum. See the running guide and known limitations.
- Measured so far: all five live runs of the previously stalled multi-file task completed and were submitted, with all 14 tests passing (three on an earlier build of this release in 2, 4 and 26 requests; two on the release code in 7 and 23 requests). This is a small sample on one task.
- Safety and determinism for the new source view: whole files only add to what 0.2.1 would show (a large file never displaces smaller recent windows), every source shown in a request passes the same secret-path filter as the initial working copy (a secret-named file created mid-run is never shown), resume restores the request counter that numbers repeated reads, and the opt-in read lockout classifies tools by capability so a dynamically added reading tool cannot bypass it. An offline rebuild showed all 11 product files whole, up from 1 of 11, while the request fell from 85,664 to 77,017 bytes under the 82,026-byte ceiling.

## 0.2.1 (2026-10-31)

Correctness fixes in what the model is shown. This release does not fix the re-reading stall on large multi-file tasks described in KNOWN_LIMITATIONS.md; that work continues.

- Public-check status is tied to the current state of the whole product. Earlier, a run whose checks failed after edits to files other than the starting file could be shown "not run" instead of "failed".
- Edit suggestions never name a protected test, which the agent cannot edit. Files created or moved during the run stay eligible.
- A red-test confrontation without a target symbol is skipped instead of raising an error.

## 0.2.0 (2026-10-31)

- Add bounded foreground shell commands and read-only background jobs with explicit command and network policy. Host execution needs a CLI flag and prints a warning.
- Add guarded file deletion and moves, read-only sanitized Git history, opt-in public web fetch and explicitly trusted JSON command tools.
- Record tool intents and results for resume. Reproducible local effects are compared on replay; external effects require explicit replay authorization. Run-local dependency environments keep installs out of the source environment.
- Fit shell, job and custom-command reply delivery to the measured request budget while retaining the full taped observation within collector limits. Bound workspace reconciliation to 16 MiB per file, 256 MiB of regular-file data and 20,000 entries.
- Refuse and restore executable-bit changes, which the sealed candidate does not carry. Restrict the plain loop to foreground shell from the new tool set.
- On Linux, each shell command gets its own process namespace and `/proc`, so `df`, `ps`, `free` and `mount` work while the supervising process stays hidden.
- Document the sandbox limits and tool contracts in [Agent tools](docs/guide/tools.md). Live checks for this release are in the README.

### Security

Earlier releases ran some repository code outside the execution sandbox: imports before the first request, post-edit import checks, obligation checks, the startup check of the selected test interpreter, and host Git calls that consulted repository configuration. In 0.2.0 these operations run inside the execution sandbox. Repository indexing Git queries use a sanitized, offline Git view.

### Fixes

- Linux: runs no longer stop at their first check when the user already owns more than 64 processes (most desktop sessions). The check sandbox capped the user's total process count instead of the processes it creates.
- Linux: the check sandbox no longer fails to start when the test interpreter lives inside a mounted environment directory.
- The sandbox binary is found in its standard location when PATH does not list it (for example when started from an IDE or a scheduler).
- A transient fork failure while starting the check sandbox on a loaded machine is retried briefly instead of stopping the run.
- macOS: shell commands that use developer tools (make, git, cc) run inside the sandbox instead of opening the Command Line Tools installer.
- A check command whose program is not installed (for example `make`) now stops the run with "check command not found" instead of "sandbox unavailable".

## 0.1.0 preview

First preview release.

- Run history is kept in spool files on disk instead of in memory, and the ids the engine puts in its requests (request, receipt and check ids, run aliases, set ordering) no longer come from random values. Both are always on. Volatile test and tool output (durations, memory addresses, run-directory paths) is normalized before the model sees it, with the raw output kept in the run journal. Two runs on the same input sent identical requests on the measured 40-request workload apart from three clock fields and an edit-receipt ID; see KNOWN_LIMITATIONS.md for what can still differ. Disk use and memory on long runs for this build are not measured yet (KNOWN_LIMITATIONS.md).
- Resume replays the recorded run and checks the next request byte for byte before continuing live. Checkpoints for a faster restore are built in but off by default in this release (a checkpoint restore was not faithful in our tests; resume then replays). Measured on the previous engine: +0.6% wall time, and a run killed at request 150 resumed in 31 s with the next request byte-identical to the original. Checkpoints take a fixed disk base per run that grows with repository size (about 1.1 GB with two kept checkpoints on a large repository; see KNOWN_LIMITATIONS.md). `STATEFRAME_CHECKPOINT=save` turns checkpoints on.
- Frame-only engine: each request is system instructions, tools, the task, a typed state frame and the newest exchange. No chat history is sent.
- `stateframe run`, `stateframe chat` and `stateframe inspect`.
- Works on a copy of your repository; `--in-place` applies a passing result. Protected tests cannot be edited by the agent.
- No time limit and no step limit by default (stop with Ctrl-C, or set `--timeout` / `--max-turns`).
- One-command install with pinned, hash-checked dependencies from PyPI; `--offline` uses the bundled wheelhouse.
- Syntax-aware repo map and outlines for 12 languages from individual MIT grammar packages, on by default; structure outlines (ids and headings, selectors, keys, tables) for HTML, CSS, JSON, TOML and YAML from five more grammar packages (17 in total).
- Local-only endpoints by default.
- `examples/brief_to_report` and `stateframe.checks`: a recipe for file-based tasks whose acceptance is a pytest file over output files (reports, JSON, CSV). On the build just before this release, 11 of 11 short live runs of report, data-file and plan-document tasks passed their acceptance tests; `stateframe.checks` itself is not yet measured as task acceptance.
- Measured on the preview engine (re-measure on this release pending): the small-fix, multi-file create and chat demos pass; 13 of 14 recorded real tasks complete with no crashes (the 14th is a long task that stops with a clear refusal once its task state no longer fits the prompt budget); a real multi-file bug fix in a production Python codebase was solved live and passed hidden tests; the large-file refusal from the previous build is fixed; a 7-file feature passed all of its protected tests and 17 of 18 independent edge-case tests.
