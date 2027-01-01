# Known limitations

The automatic Python build checks syntax. It cannot establish that imports resolve or that the program behaves correctly. Only the final build accounts for the complete set of new Python files. Earlier feedback can still reflect the initial selection. If StateFrame cannot fit the exact file selection within its command limits, it reports a check problem. An explicit command keeps the file selection you gave it.

A successful foreground shell command can still appear in the refusal summary when its
matching execution record is unavailable or the step ledger clipped the observation.
A complete ledger observation can itself summarize or omit raw command output, such as
binary bytes. A successful shell observation does not establish that project checks passed.

When one reply holds several calls, the next request keeps the full tool result of only one. The output of the other commands, searches, folder listings and failed checks is shortened to about 1,200 bytes each and 2,400 bytes in all, and less when the evidence block is nearly full. The request says how much is missing. Send a command alone to see its longer output. A command that prints a file and then changes it itself is not marked as older than the current source. A failed check is left out once a later call of the same reply changed something, because it may no longer hold. That includes a command that changed only the Python environment, such as an install. Run the check again to see its result. A page that the reply just read comes first. If it leaves no room, the next request only says how many results are missing and how many of them are failed checks. If not even that line fits, the request is sent without it, and only the run's journal records the omission (`working_set_omission`).

When a request is at its size limit, older pages of a file can stay while the page just read is shortened or left out. The request says so and gives the call to read it again. Results of several calls in one reply can make this happen in other places than before.

When a request is close to or over its size limit and a text in it says that public tests or checks passed, StateFrame can wrongly treat it as the final step. Usually that text is StateFrame's own notice after passing checks, but a file or a command's output can contain it too. The request then leaves out the stop notice and other notices. That can include the message that an edit was refused, and why. The request does not say which, although all tools are still offered. Earlier releases do this too, and they can also leave out results from the last reply.

An import error message can still show the full folder path of the run.

The next request can still contain a partial shell reply. StateFrame can keep a complete foreground file summary only when it matches the saved command and numeric exit status and fits the request limits. A timeout or a missing record can leave the summary incomplete. Check the workspace changes before repeating the command.

On a task without a configured check, the automatic acceptance checklist holds 64 entries. One instruction may need several entries. If a required check is left out, review the saved files and the first omitted check before applying changes. A successful syntax check alone cannot establish full coverage.

A Python definition hint is optional. A miss in a large search scope may take longer to resolve. A malformed file or a definition outside the requested scope can leave a search without a hint.

`file_facts` needs a byte order mark to identify UTF-16 or UTF-32. Its result describes a bounded sample. An incomplete character at the read limit can make the sample undecodable. Search and snapshot comparison still read text as UTF-8 and replace invalid sequences. Snapshot hashes cover only the bytes read, so check `truncated` before relying on a comparison.

When a task requires a test to demonstrate new behavior, changing the product, test command or permitted test environment can require another local comparison with the starting code. A filtered or unstable result cannot establish that the new behavior works. An unchanged test that passes on both versions cannot establish it either.

Checkpoint reuse helps most when many files stay unchanged between saves. New or changed files still require capture and verification. A verified file becomes eligible for reuse only if its scan starts more than two seconds after its latest content or metadata change. A scan at or inside that window still needs later verification. Runs spent mostly waiting for a model or an external command may see little change in total time.

The review diff can represent a new empty regular file with ordinary non-executable permissions when the path uses ASCII letters, digits, slashes, dots, underscores or hyphens. Other empty additions, empty deletions and binary changes can still appear as omission notices. Inspect the work copy for these paths before applying a diff. In-place delivery uses the selected files directly.

On macOS, a PATH entry that cannot be inspected grants no access to its target. A check that actually needs that command can still fail. Exit tracking uses the system wait interface on 64-bit macOS when Python omits it.

Recovery from a broken starting project requires the default pytest command, all original tests protected, matching file selection and complete results for the same cases. It can take additional local test time. It cannot rank two partial repairs by their raw pass counts. Custom commands and incomplete or incomparable results retain the previous fallback.

A test command can hold a plugin option that StateFrame does not know, followed by a bare word such as `tests`. StateFrame cannot tell whether that word is the option's value or a test directory, and treats it as the value. Write the option as `--option=value`, or name the target as `tests/`.

Command output shows the project folder as `.`. A program that prints an absolute path inside the project therefore appears to print a relative one. Compare such paths inside the program instead of reading them from the output. With `STATEFRAME_SHELL_STATE` on, paths are not shortened this way.
When the starting code cannot be imported and the test command names no target, StateFrame cannot list the selected tests at the start. If the task names test files or an API, only those tests are required before the agent can finish. The final check still runs everything the command selects, so it can fail after the agent has finished. Name the target in the command, such as `pytest tests/`, to require all of them earlier. Without a named test or API, every file the command selects has to be collected and pass.

Pytest retry details need a recognizable failure summary. Truncated output, ambiguous delimiters and custom reporters can still hide part of an example ID. Extra outcome counts require a matching, complete pytest report. One call means pytest entered a test body. It does not establish that a specific assertion or product operation ran. Mixed totals alone cannot identify which example skipped.

Caller ranking uses a bounded Python source index and recognizable pytest traceback locations. A matching method name does not identify its receiver at runtime. Missing stack frames, aliases, dynamic dispatch and multiple calls on one line can leave the relevant caller unresolved.

The missing-import check needs a current failure and a name specified by the task. It cannot prove that every conditional export is available. It leaves uncertain cases open to runtime checks, including wildcard imports and dynamic module lookup.

Checkpoint selection recognizes new custom-named pytest files from the original repository configuration and test definitions in each capture. Collection hooks and plugins can discover other files. Keeping a test in the delivered change does not establish that the test passes.

When several Python environments are on PATH, StateFrame can discover an interpreter but cannot tell which one has your project dependencies. Use `--test-python PATH` to choose it explicitly.

The host can reopen a requirement after an edit invalidates evidence it used. An open requirement can stay untested until a relevant check actually runs. A green visible suite can therefore coexist with open requirements.

Submission coverage can recover a named file from a joined request when both paths are editable, both are eligible for delivery, and the host can identify one Python definition in another file. Protected hook inputs, optional or conditional wording, location phrases, and competing definitions or bindings can leave the sentence unbound. Wildcard imports and dynamically created names fall outside the ownership check. Put each required file edit in its own sentence if you want the submission check to track it.

Coverage depends on the consumers declared for a requirement and the evidence recorded by the check. An undeclared consumer can still be missed. A scratch prediction can report passing public tests and leave every requirement `UNPROBED` when the runner provides no evidence tied to individual requirements.

An empty `obligations` call opens the first page of the current requirements ledger. Repeating it returns the same page while the ledger is unchanged. Later pages require the cursor returned by the preceding page. Stored runs from 0.11.5 or earlier can show a rejected receipt alongside a valid ledger page. The corrected status applies to newly executed calls.

Independent test authors can see declared Python parameter types. Untyped arguments offer no type hint. For input parameters, the signature view omits executable annotation expressions, literal metadata and complex annotations that exceed its rendering limits. A generated test can still fail during setup.

Property recognition uses source declarations without importing the project. It covers simple Python dataclasses with an unambiguous standard decorator. Inheritance, stacked decorators, shadowed imports or field conflicts can leave a property listed as a method. Runtime changes to a class can also invalidate the description. Saved signature snapshots keep their original text.

When public checks already pass on an unchanged workspace, the host can suggest calling `done` even though the task still requires a change. The completion refusal identifies the outstanding requirement.

## Hosted default model

Since 0.12.7 the default profile sends requests to a hosted OpenAI-compatible provider. The task text and the source files the engine selects for each request leave your machine and reach that provider, and usage is billed to your provider account. Credential folders such as `.ssh`, `.aws` and `.gnupg`, and [well-known credential files](docs/guide/running.md#private-files) such as `.env`, `.envrc`, `*.jks` and `terraform.tfstate`, are never copied into the run workspace. The match is by name only: other files in the workspace can be sent, including an ordinary file with a secret inside. To keep everything on your machine, run with `--profile r2hc3` and a local endpoint.

On large repositories a run can still stop before its first request when the files the task needs do not fit the request budget, and a very large test suite can exceed the bound on a check command. Both stop with a message naming the limit.

## Retired completion and edit experiments

On older builds that still offer `STATEFRAME_BOUNDED_EDITS`, leave it off. Pairing it with `STATEFRAME_REQUIREMENT_RECHECK=clauses_diff` could hit `SOURCE_SNAPSHOT_UNSTABLE` during low-budget request recovery and lower the pass rate on some tasks, sometimes sharply. Bounded edits alone performed worse than the pair and applied only to Python `str_replace` edits, not whole-file writes or shell edits.

The older `STATEFRAME_FRESH_EYES` option added one model call at the first completion attempt and could defer that attempt once based on the request and visible work. Neither experiment showed an overall improvement, and both have been removed from the current code. The separate `STATEFRAME_DONE_DEFERRAL` gate still blocks completion while a generated product check fails on the current tree.

## Specification extraction and witness execution

The changed-coverage reminder tracks one recent assertion from a new Python test. It can miss a failure when the check runs as part of a larger suite, when its context changes or when the notice cannot fit in the request. An observation from an earlier product revision leaves the current outcome unknown. A reminder cannot certify a repair or block submission.

An edit to a test at the end of a two-action proposal requires evidence that the current worker created the file. A fresh worker after a restart may lack that evidence. Inspect the individual edit results before retrying. A refused test edit can follow a successful product edit.

When StateFrame cannot verify that the workspace still matches a failing witness, it leaves delivery pending. An interruption between recording the response and recording witness delivery can also leave the witness pending. Resume suppresses a repeat send for a response it has already recorded. A delivery receipt establishes that the request carried the failure. Confirm any repair by rerunning the check on the resulting files. [Auditing witness delivery](docs/guide/running.md#auditing-witness-delivery)

A response can be recorded when recovery discards a repetitive reply at the output limit or when the reply has no chat message object. Those replies do not earn a witness delivery receipt. Other replies at the output limit can still qualify.

A refused behavior witness does not verify the clause. The reply carries the reason code. If including the submitted clause ID would make the reply too long, its field is empty. The run journal keeps the submitted ID and records settlement when enabled.

The generated async check reader skips an explicit source encoding declaration, a byte order mark or an ambiguous encoding comment at the start of a file. Ordinary uses of `encoding` in code and docstrings are allowed.

StateFrame recognizes a limited form of [generated async check](docs/guide/tools.md#generated-checks-with-async-helpers). It requires one test, a direct `asyncio.run` call and an unambiguous public function in a simple Python module. Custom test collection, competing imports, conditional calls and scheduled tasks can prevent recognition. If the reviewer is unavailable, lacks capacity or cannot confirm the assertion, StateFrame omits this additional check. A reviewer can still approve a mistaken expectation.

A failing [async check that StateFrame runs itself](docs/guide/tools.md#generated-checks-that-are-async) never holds up the end of a run, so a run can finish while one still fails. Read `generated_checks` in the summary. StateFrame does not run async checks once trio is loaded. It also leaves a check alone if the check uses an async fixture and the project has a plugin or `conftest.py` that runs coroutine tests, but not this one. Those checks are listed as `could not run`.

The hosted profile sets `STATEFRAME_SPEC_OBLIGATIONS_MAX_TOKENS` to 16,000 for the first extraction request. A profile that omits this setting starts at 6,000. With `STATEFRAME_SPEC_EXTRACTION_GUARDS` enabled in the profile, a reply that reports using the entire output budget counts as cut even if the tool call appears complete. When there is room, extraction retries with a larger budget. If a cut still prevents a full answer, StateFrame can keep complete entries and mark extraction incomplete.

A document that the task, top-level README and directly named documents never reference may be missed. The selector skips parent-directory references and uses a limited reading of the top-level `.gitignore`. It ignores negated patterns and nested ignore files. A path can therefore be omitted or included differently from Git. Selection limits can also leave out part or all of a file. The journal records selected files and a bounded list of omissions. A resumed run that has already extracted requirements reuses the saved text for the same task. Later document edits do not refresh those requirements.

A repeated sentence can refer to separate requirements. If a quote matches several sections and the host cannot tell which one it came from, those sections can still appear as gaps. If the distinction matters, include the section names and the behavior you expect in the task.

Extraction runs serially before the first solver turn. Large documents can require four initial section requests under the hosted defaults, plus any retries. Extra requirements can also increase witness authoring and execution time. A document's inclusion does not guarantee that every rule will be extracted or checked.

The hosted limits of 12 files and 90 seconds apply to starting ordinary witness files. If StateFrame admits a witness and finds its saved source unavailable at preflight, it records a setup error without spending a start. A failure after StateFrame starts setting up execution from verified source still uses that start. A running check may finish later. Individually bound test nodes and public test rechecks have separate execution paths. The static import graph can miss dynamic dependencies, so a result may be reused after a relevant change. A fallback after a failed tree scan can also run without the limits. An incorrect generated check can keep deferring completion as long as it fails. Those deferrals have no fixed limit.

Verification of a new pytest witness compares explicit selections from each test file. A result filtered with `-k` does not establish this evidence. Use a file or node ID. Parent replay requires a supported test command and verifiable parent files. Large selections need a test command that supports an argument file and writable temporary storage. If that storage is unavailable, the replay cannot establish the required behavior.

When the evidence panel clips a multi-file check run, it can show an excerpt of the deciding assertion within the available space. Complete result summaries and the visible status of a partially shown file stay in the panel. If the public receipt lacks an assertion, or there is too little room, use the output receipt to inspect the check. [Checking witness results](docs/guide/running.md#checking-witness-results)

The hosted profile reviews new acceptance witnesses against the task and selected documents. It does not review existing tests or checks registered independently of witness authoring. Exact quotes help audit a decision but cannot prove that the interpretation was right. A mistaken contradiction can remove a useful check. An unsupported or incomplete verdict leaves the original check active, and a faulty check can continue to block completion without a refusal limit. Reviews run serially and can increase latency. Each run allows up to 40 review calls by default, including follow-ups for computed facts. A replacement costs an additional authoring call. Disabling reasoning skips review.

A reviewer can miss an error in a generated check. The hosted profile can then keep showing the same incorrect failure, which can still prevent completion. A consistent verdict means the reviewer found no contradiction with the documents. An unreviewed check remains eligible for ordinary failure reporting. If the current check cannot run or stops before its assertion, the host saves its place and reports other current failures normally. A requested source page can take priority over the full check when both cannot fit.

For long task briefs, the engine bounds how many named requirements it seeds and records unresolved overflow so later checks can discover it. Overflow still requires follow-up.

If a generated check expects a result without support in the task or visible tests, the requirement stays as prose rather than producing a failing check. A grounded product failure can still defer completion. A passing rerun clears that failure; each deferral uses another request within the run budget.

With `STATEFRAME_REQUIREMENT_ACCOUNTING` on, as in the hosted profile, until the first edit is applied each main request lists the task sentences that requirement extraction selected and asks the model to account for each one in its plan. The list is only as complete as the extraction: an item without a verbatim task sentence is counted but not shown, and a long list is cut to fit with a count of the hidden items. The list ends with the first applied edit, including an edit to a test file; a write made only through the shell does not end it. Until then it can add up to about 26 KB to each main request. When a turn is cut by the output limit with no tool call, the next request keeps the start of that turn's reasoning and its reply text. A cut turn that contains a tool call keeps the previous behaviour, so an accounting written in it is lost.

Heading context in this list uses unindented `#`-style headings in Markdown files. The quote must
have a single exact match in the task and selected text, with its recorded position inside one
supported section. The full heading chain must fit. Fenced text, underlined headings, unsupported
containers, ambiguous source matches, and clipped documents or quotes use the ordinary quote display
when shown.

## Following up in chat

Chat passes the current file changes and the last retained result to the model. It can use file names to locate previous work. It does not carry forward a transcript of your requests. Repeat any earlier instructions that still apply. Text you paste into a new request counts as part of that request, even if it looks like a session record.

## Test discovery and separate checks

A passing suite can miss tests outside its discovery paths. StateFrame can flag conflicting results only for checks it has seen on the current files and environment. A successful rerun on the same files can still leave a narrower summary if an earlier check failed. Inspect both results when a test is intermittent.

## Retrying a test by name

A successful retry can leave another check unresolved if the two requests selected different tests. A passing file alone cannot confirm that a particular test ran. Check the test names and the latest result before relying on the retry.

## Checks queued by an earlier edit

A passing result can leave the current edit waiting for verification if StateFrame cannot match the receipt to a single test run for that edit. This can happen when edits overlap and the test setup changes. A fresh check may be necessary and uses the remaining test budget.

## Changes during a test run

A rerun can clear a workspace change warning only when StateFrame can match the test selection and the state left by the earlier run. If the order is ambiguous or another check also needs that result, the warning can remain. Run the affected tests again after edits settle.

## Reused test results

A reused result supplies no new evidence. A test outside the current request may already have passed. Check the completion review for unresolved requirements.

## Test origin in summaries

When a run includes new tests or StateFrame cannot verify the original file list, the summary uses a neutral label. It does not identify who wrote an individual test. The label does not change which files are protected or how failures are handled.

## Tasks without a configured check

Chat reports project tests as `UNVERIFIED` when the last retained task has no proof of a passing test run. It reports `UNKNOWN` if the evidence is missing or inconsistent. Neither status means that a test failed. A pass describes that earlier change only. It does not verify later edits.

Acceptance receipts cover concrete requirements the host can verify, such as named files and quoted literals. Subjective items use a separately labelled model self-review. If the host cannot verify any item, the check remains `not_run`.

Repeated instructions can occupy multiple entries in the 64-item checklist. If the run ends before the model reviews all entries, the summary identifies the outstanding items.

With `STATEFRAME_DONE_IS_SUBMIT=off`, a task that creates a file without a host check can end with `DONE REFUSED: EMPTY_DIFF` after the action menu refuses the creation. The shipped profiles enable `STATEFRAME_DONE_IS_SUBMIT`.

## Configuration and resume

A started run keeps the configuration and profile it recorded. To apply an edit
to either file, start another run. When the engine release has changed, resume
continues the saved work in a new run on the installed release.

Starting the resumed attempt and verifying its recorded requests can consume
part of an explicitly requested wall-clock allowance. A run that has also used
all its decisions needs a larger `--max-turns` value to continue.

The engine continues to require explicit command-line grants for unrestricted shell,
full shell network access, or enabling web tools. A shared config file can restrict
these capabilities. See the [configuration guide](docs/guide/configuration.md).

## Long runs and request recovery (0.10.11)

Long runs can stop during request preparation, recovery or submission in the following situations.

- When the product files and visible checks do not all fit in a request, the model starts with the most relevant files and a list of the rest, and has to read anything else it needs. Relevance is judged from imports, file names and names used in the task, so a task that names nothing can start with the wrong files. The list names up to 40 files of each kind and counts the others. Name the files that matter with `--target` and `--edit`. A file the model has read or edited comes first once it has changed, the latest change first. If the changed files do not fit together, the older ones are listed as changed and have to be read again.
- Without a tokenizer, request size is estimated on the safe side. In one hosted run the engine estimated 130,463 tokens for a request the provider counted as 72,205, so some source is left out that would have fitted. A single product file above about 290 KB is never shown whole on a 262,144-token model.
- A run can still stop after the model has read two files whose text is one very long line each (70,000 and 40,000 characters in our test, without a tokenizer). The message is that the request is too large to send. 0.12.52 stops there too.
- With `STATEFRAME_SCOPED_REQUIRED=off`, a run whose complete source does not fit still stops before its first request.
- Choosing files for a repository larger than the request takes extra CPU time before every request. Measured with the files tried one by one: 12 to 31 CPU seconds at 500 KB in 25 files, 5 to 18 at 1 MB in 150 files. On a busy machine the wait is longer. Projects that fit whole do not pay this.
- A prompt budget set far below the model's context makes small projects pay it too. With a 54 KB project and `STATEFRAME_PROMPT_BUDGET=26000`, a run that prepares two requests took 108 seconds, against 48 in 0.12.52, in one run of each version. With the default budget both versions took 31 seconds. Raise the budget or name the files that matter with `--target` and `--edit`.
- Keeping the whole task in every request can cost extra CPU time before a request. For projects of 90 to 300 KB that fit whole, a request took between 2.2 CPU seconds less and 2.3 more than in 0.12.52. These figures come from one run of each version on a busy machine.
- If the latest user guidance keeps changing while the engine rebuilds a request, the run stops with `boundary_recovery_suffix_unstable`. The affected request stays local. Inspect the saved run to see the last completed step.
- If an interruption leaves a request replan after the last checkpoint, resume can stop because that checkpoint lacks the replacement guidance and retry count. Inspect the saved run and start a fresh run from the verified workspace.
- Setting the expected output to 16,000 tokens can still leave a required frame too large for the endpoint.
- When the working-set allocator cannot fit a request, the follow-up request can reach final validation without the notice that tells the model which content was left out. This has been present since 0.12.0. If a run stops after an allocator refusal, inspect the saved run for omitted files before resuming.
- A one-question or pre-mortem notice can be removed when a request is fitted to the endpoint, without a record that it was dropped. The model then continues without that notice.
- After an authority menu change, the next request may still list a temporarily unavailable tool; calling it returns a not-executed notice. Fixed in 0.12.2.
- When a witness test is broken at setup, the failure can be reported as a model failure instead of a setup failure; fixed in 0.12.2.
- Implicit task-page reads can be clipped to 512 characters per page, so long tickets can need additional reads.
- Host-side checks (impacted/original suite, read-first, touched-module imports) run workspace code on the host without a sandbox; run StateFrame only on code you trust. Sandboxed in 0.12.2.
- A hosted endpoint without llama.cpp `/slots` must report the selected model's context capacity to verify `STATEFRAME_CONTEXT_TOKENS`. Choose a window at or below that capacity. StateFrame refuses an explicit window when it cannot verify a capacity.
- Without a verified token count for the exact whole-source request, final frame validation still uses a conservative byte estimate. A measured request must fit both the frame ceiling and the prompt limit.
- A reported prompt token estimate can explain a preparation stop. Only verified exact evidence establishes that a request cannot fit. A provider count is unavailable for a request that stopped before transmission.
- Reads can span several requests. A delegated edit requires the complete current file to fit one request. The worker can refuse an edit even after it has read every page.
- A large read can be retained in the journal while only a prefix fits on the next provider request. This occurred both with a working tokenizer and when token measurement was unavailable. Request the missing line range before editing code that depends on it. A run that exhausts its response budget can stop before submission.
- With a run time limit, an engine that shows no work for 10 minutes at its own wall is stopped there so its last checked revision is delivered. Stalls that begin less than 10 minutes before that wall, streams that send only keepalive comments, waits on a side-call request, and runs shorter than about 11 minutes are not stopped early and end at the run deadline as in the previous release.
- Tasks that ask for a report on named files can finish with an unchanged workspace. For broader reviews, include "do not modify any files" when an unchanged workspace is expected. A conditional repair that calls for verification needs passing receipts for every declared public check on the submitted revision to finish unchanged.

## In-place delivery while the repository is being edited

StateFrame can identify some [inputs used by visible pytest checks](docs/guide/running.md#inputs-used-by-visible-checks) from the check source and others only when a test reads them. This protection depends on the selected tests and the paths they exercise. Before applying incomplete work, StateFrame may need to collect tests again or run selected checks against the original and proposed files. If it cannot verify the inputs in time, the work stays in the run directory.

The Python file audit can miss reads made by a separate program. If test collection both reads and writes a file, a read observed only on the proposed version does not by itself mark that file as a protected input. An input pinned at the start stays protected.

New runs with `--apply-changes`, `--in-place` or a saved `apply_changes = true` can write files and exit with status 1. If your automation assumes an incomplete exit leaves the repository untouched, add `--on-incomplete review` or save `on_incomplete = "review"` in the `[editing]` section of your user configuration. Inspect `summary.json` for `applied_incomplete` and the paths in `applied_in_place`. A passing check can miss a requirement. Review the changes before relying on them.

A no-progress stop has extra conditions. It can write only for pytest runs, after the engine exits normally, with a complete record of the original tests and a fresh passing check on the exact files to be written. Other `STALLED` stops, such as repeated unchanged reads, leave your repository alone. So do stops where the engine was killed. If the run edited, removed or weakened an original test, the work is saved for review, whatever `--protect-tests` is set to.

For an incomplete run, StateFrame requires a retained passing snapshot from this run and a final passing check on the same files. It checks the original tree against the starting snapshot or the last verified application on resume. It skips the write if the tree has drifted. StateFrame rechecks the staged bytes and original tree before replacement and verifies the resulting tree before publishing the receipt. A race during replacement can leave some files written. Check `apply_error` for their paths. This path does not merge concurrent changes. It refuses to replace or delete read-only files or files owned by another user. Read-only files outside the change set can still provide context. A hard interruption can leave too little time for the final check or the write. Check the run directory for available artifacts before resuming.

`--in-place` stages the new contents of every file it will create or replace beside
its destination, then checks every destination and parent again before the first
replacement. A conflict during staging leaves the destination files unchanged and
triggers cleanup of the staged files. Staging requires disk space for the entire
set of new contents. A crash during staging can leave temporary files for the
whole set.

Once replacements begin, another program can still edit a later destination before
its per-path check. The run stops with an apply error and exit status 2, keeps that
edit, and leaves earlier replacements in place. The error names the conflict and
paths already applied. Compare the repository with `final.diff` in the run directory.

StateFrame uses the run's record of a witness file's origin and contents to
exclude verification-only changes from delivery. A test's path or filename
alone does not establish its origin. Review project test edits in the patch
before applying it.

Witness failure attribution uses the source reached in the traceback.
StateFrame skips Python's frozen standard-library frames when their
interpreter provenance can be verified. Setup and collection errors are
recorded with the generated check when that is where the exception originates.

When delivery falls back to a checkpoint, the patch can omit edits outside the
selected file set. This can include tests added during the run that are outside
the checkpoint's declared visible checks. A verified return to the starting
files can produce an empty patch. Check the run outcome and delivery receipt
when reviewing `final.diff`.

The saved `final.diff` uses line feeds to separate patch lines. A carriage return inside a quoted CSV field, for example, stays in that field. Terminal and chat previews can display line endings differently. If the patch reports an omitted text diff, check the corresponding file in the working copy before transferring it.

## OpenTelemetry export

OpenTelemetry export reads traces from finished runs. Live following and metrics are outside
this release. Run and attempt outcomes, model requests, worker activity, and recorded action and
check outcomes depend on the surviving native records. Incomplete coverage is reported when
records are oversize, corrupt, or ambiguous, or when a summary send count differs from the
observed sends. Exported values are limited to numbers, booleans, fixed enums, strict versions,
and keyed identities. Model names become installation-keyed hashes; path, tool, check-command,
endpoint, task, and source-content text is not exported. Cost is the only optional detail and
contains numeric values. Endpoints cannot contain queries, fragments, or user information;
plain HTTP is limited to loopback IP literals.

Native process lifetime and individual frame construction and token-count timings are
unavailable. Duration-only observations use point spans with a duration attribute.
Receiver acknowledgement can be lost, causing redelivery with the same span IDs. Acknowledgement
does not establish downstream queryability or retention. See the
[observability guide](docs/guide/observability.md) for coverage and delivery details.

OpenTelemetry phase spans need `TMPDIR` under `/tmp` or `/var/tmp`. Other shared sticky temp
directories are treated as untrusted, so coverage is reported incomplete and those spans are not
exported.

## Opt-in unit coalescing: evidence and escalation

`STATEFRAME_UNIT_COALESCE` is **EXPERIMENTAL** and **off by default**. It requires
`STATEFRAME_UNIT_PLAN_V2=on` and must not be enabled by default until a live A/B
proves it.

With `STATEFRAME_UNIT_COALESCE=on`, gates read raw pytest stdout through a
host-only return channel captured before receipt compaction. The model still
receives the compact receipt. The opt-in host command requests named verbose
outcomes and retains fail-fast (`-x`), so a failing suite keeps its existing time
budget and first-failure scope. Multi-selector runs retain evidence from each
child; timeout, refusal and truncated captures cannot borrow another child's pass.
A separate sandboxed, effect-taped collection pass expands selectors to whole
files and removes selection filters. Full node IDs distinguish parameter cases,
classes and duplicate names across gate test files. Collection is bounded to 400
test files, 20,000 node IDs and 256 MiB of source identity (16 MiB per file).
Missing or failed collection cannot certify successful verification.
Pass freshness also covers unowned Python modules and non-Python workspace inputs,
within a 20,000-entry source bound. Only version-control/test caches, the running
host virtualenv and host-identified journal artifacts are excluded. Directory
names such as `env`, `node_modules` and `.stateframe` alone do not exclude inputs.

Only `PASSED` satisfies a gate. Named `SKIPPED`, `XFAIL`, `XPASS` (including
non-strict unexpected passes), `DESELECTED`, `FAILED` and `ERROR` are observed
failures. A gate cannot claim successful verification from an expected failure or
an unexecuted test. Pytest normally reports deselections only as a count, without
names: missing gate names produce `unit_gate_unobserved` with a deselection or
partial-run reason. Incomplete runs never advance the pointer. A confirmed gate
failure can consume an edited repair even when fail-fast leaves other cases
unrun; a partial green cannot. Selector results accumulate only for the same
source and collection identities. Run the missing selectors to complete a gate.
Failures count only after the indexed source tree changes, with plan installation
seeding the baseline. Merged units pool remaining attempts with a minimum allowance
of two edited repairs; testing an unchanged tree after merging consumes none.

Merge and escalation notices use planner-approved messages; they never rewrite
the initial task or cached PLAN prefix. Quiet or shadow unit planners record
`unit_plan_refresh_skipped` when delivery is suppressed. Restored coalesced plans
retain their lineage and notices; setup does not reinstall a stale ancestor or
re-weld a plan already present in the resumed transcript. Replay reconstructs the
same gates from taped raw subprocess results, including their compact receipts.
During native tool batches, notices travel inside the corresponding test result.
The current plan, digest, lineage, gate progress and escalation are regenerated
from restored host state in every typed frame, including a single merged unit.
Provider changes and fresh failures revoke dependent cached passes.
Incomplete negative evidence also invalidates accumulated positive node results.
Pre-fix checkpoint caches must requalify under the revised input identity.
Large plans project bounded current-unit/progress facts and their digest; the full
plan remains in host state and checkpoints.

Escalation holds the unit pointer and delivers a code-owned notice when
the unit planner permits it. The main loop closes the current native exchange, then
stops with system outcome `unit_coalesce_escalated` before another model request or tool retry.
The former **escalated but kept retrying** gap is closed even for quiet unit planners.
A separate, off-by-default profile switch controls whether the escalation is
delivered to the model; the `unit_coalesce_escalate` journal event is recorded either way. Advisory helpers fail open on `Exception`, journal/log the
reason, and preserve completed gate advances; process-control exceptions propagate.

## Whole-file edits in a batch

The structured `edit` tool preserves surrounding whitespace when it replaces an entire file with nonblank source. Function replacements and fenced code blocks use separate parsing rules. A later edit can still be refused if the first edit produces different content from the requested replacement or changes another file.

Both shipped profiles enable `STATEFRAME_BATCH_INDEPENDENT_EDITS`. After an edit is rejected, read-only lookups can continue. Later edits and file creations need a distinct target and must not mention the rejected file. StateFrame checks links, case and Unicode spelling. If it cannot establish the target or outcome of an earlier edit, it holds later edits. A kept whole-file edit can still rely on something the rejected edit would have added through a name this check cannot see, so check results after a partly applied batch before trusting them. An edit that changes nothing (`NO_OP`) counts as a success and holds nothing. A later edit of the same file, an edit that mentions the rejected file, a check run, `done`, shell, moves and deletes are held and receive a receipt that names the call and the reason. The agent has to send them again. A run that is checkpointed or resumed while a rejected edit still has queued calls is not restored; it asks for a fresh decision.

## Line endings in files the model did not edit

When a run edits files in place, text files in the edit scope that the model did not change can still be rewritten: Windows (CRLF) line endings, old Mac (CR-only) line endings, mixed line endings and a leading byte-order mark can come back changed. The same changes appear in exported patches, so applying a patch with `git am` carries them too. Files with plain LF line endings and no byte-order mark are not affected.

After a run, review `git diff` (or the exported patch) before committing, and restore any file you did not expect to change with `git checkout -- <file>`. Runs that do not edit in place leave your repository untouched, but their patches have the same issue.

## Unreadable files and the test temp folder

While your tests run, their home and temp folder is `.test-tmp` at the top of the working copy. The copy StateFrame grades at the end leaves that folder out, so a file there that cannot be read no longer stops a run. Do not keep files your tests need in a top-level folder with this name. Checkpoint saves still include the folder; an unreadable leftover makes later saves fail with a warning, and a resume then repeats more of the recorded run.

Anywhere else in the project, a file or folder that loses read permission during a run stops it with an engine error that names the path. Nothing in your repository is deleted or changed for that file.

## Linux memory limits

The memory one engine process uses grows with the size of the source files it loads and can be several times the size of that text.

When the current cgroup is delegated and writable, and contains only StateFrame's process family, StateFrame moves that family into a `supervisor` child, enables available `memory` and `pids` controllers on the now-empty parent, and creates per-command sibling groups. When the memory controller is available, commands join those groups and StateFrame sets `memory.max` and verifies swap is off, writing `memory.swap.max` when present.

Any other process in the cgroup prevents the leaf pattern. This includes an ancestor such as the calling shell and a sibling such as `tee` in a pipeline. StateFrame leaves that cgroup layout alone and uses `RLIMIT_DATA` for heap and private mappings plus sampled RSS supervision for shared mappings and `memfd` memory. The hard cgroup memory limit is available only when StateFrame is the only process family in a delegated cgroup and setup succeeds, for example when started directly with `systemd-run --user --scope -p Delegate=yes stateframe ...`. Under the fallback, memory can exceed the budget briefly between samples.

For checks under the fallback with supervision, the `RLIMIT_DATA` ceiling is 2 GiB per process (or the check's budget when that is larger), and the supervisor enforces the memory budget between samples, so a check can briefly exceed its budget; `memfd` pages that are written but never mapped are not counted.

Under the fallback, post-exit memory verification has no wall-clock cap. If a procfs read never returns (a kernel-level hang), finishing that check waits for it instead of failing the check.

## Environment seed storage

The `STATEFRAME_ENV_SEED_MAX_GB` cap is soft: the newest seed and seeds in use can keep the store above it.

Run environments are cloned from the seed with reflinks where the filesystem has them and as full copies elsewhere, so a run's environment never shares a file with the seed. On a filesystem without reflinks each run therefore pays the full size of its environment in disk. `STATEFRAME_ENV_SEED_ROOT` (an absolute directory you own that others cannot write to) shares one seed store across runs on the host; a path that fails those checks is rejected and the per-run store is used. A run refuses to start when free disk is under 1.2 times the seed size plus 64 MiB, and says how much it needed. `stateframe gc --scratch` removes the environment, seed copies and repo-intel cache of runs that are verifiably dead and idle for at least 48 hours; it is a dry run unless you add `--apply`.

## Start-up time and compiled Python files

Syncing the environment seed from a pool of threads speeds up runs that build a seed. Compiled Python files are a separate cost. The engine process never writes them, so every engine module a run imports without one is compiled again at every start, roughly 2 to 3 seconds per launch for the whole package.

Before starting the engine, StateFrame writes the missing compiled files for its own package, once, when all of these hold: the package sits directly in a site-packages directory, you own it and can write to it, the engine runs on the same Python as the `stateframe` command, bytecode writing is on (neither `PYTHONDONTWRITEBYTECODE` nor `PYTHONPYCACHEPREFIX` is set), at least two CPUs are available, and the install volume has room in both bytes and free inodes. Subdirectories that other users can write to are left alone. In every other case nothing is written and the run starts as before; this includes a source checkout, an editable install and a different `--python`. If the install belongs to another user or is not writable, and at least a tenth of its modules have no compiled file, the run prints one notice on stderr with the command to run.

A module that does not compile gets a small marker in its compiled-file slot until its source changes; uninstalling removes it. A module the compiler fails on for another reason, for example a memory or recursion limit, is skipped and tried again at the next launch. A disk quota that the filesystem does not report can still be used up by the first compile; later launches stop after one failed write. A compile stopped by `kill -9` can leave a temporary file in `__pycache__`, which the next launch removes.

StateFrame does not compile its dependencies. An install without their compiled files adds about half a second per start. `./install.sh` and `pip install` compile everything by default; with pip, do not pass `--no-compile`. With uv, install with `uv pip install --compile-bytecode <path or package>` or `uv tool install --compile-bytecode <path or package>`, or set `UV_COMPILE_BYTECODE=1` before installing. To compile an existing install yourself, run `python -m compileall -q <path to the installed stateframe package>` as its owner. To check an install, compare `find <path to the installed stateframe package> -name '*.py' | wc -l` with the same command for `'*.pyc'`; after a compile the counts are about equal.

## Hosted OpenAI-compatible endpoints

Without either a llama.cpp-shaped `GET /props` response, a populated, typed `GET /slots` response, or the explicit `STATEFRAME_PROVIDER=llama.cpp` override, endpoints use the strict OpenAI Chat Completions request schema. StateFrame removes llama.cpp-only fields and drops configured `top_k` and `min_p`; `n_probs` is mapped to `logprobs` and `top_logprobs`. `reasoning_effort` is sent only when `REACT_REASONING_EFFORT` is explicitly set to a documented OpenAI value (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max`) and is the operator's confirmation that the selected endpoint accepts that field. A profile that globally disables reasoning needs `REACT_REASONING_EFFORT=none`; otherwise the request is refused.

The llama.cpp `/tokenize` endpoint is used only when the tokenizer origin is identified as llama.cpp by `/props` or a populated, typed `/slots` response, or explicitly selected with `STATEFRAME_PROVIDER=llama.cpp`. Strict hosted generation endpoints use the request meter's calibrated byte estimate unless `LLAMA_CPP_TOKENIZE_URL` points to a separate tokenizer origin that meets that condition; the estimate can be less exact than tokenization by the model server.

Hosted endpoints cannot use prompt-cache reuse, KV chunk reuse, self-plan prefill, true prompt continuation, routed static slots, history-compaction cache/slot, or public-review `cache_prompt` unless `/props` or a typed `/slots` response proves the selected origin is llama.cpp, or the operator explicitly sets `STATEFRAME_PROVIDER=llama.cpp`. The shipped profile's automatic prompt-cache pin degrades when `/slots` is unproven and does not block an otherwise valid request; StateFrame reports the reason in the CLI summary and journal. Selecting an actual cache request or slot still requires proof. Study capacity preflight is restricted to a loopback llama.cpp endpoint; template-conformance `/apply-template` calls require llama.cpp dialect proof. Any slot ID or save/restore/erase operation still needs a successful `/slots` proof and a reported slot ID. History compaction with `cache_prompt=true` also needs an explicitly selected slot reported by `/slots`. Unsupported selections fail with a typed capability error rather than silently changing behavior. The override trusts the operator's dialect choice; it does not prove slot support. No slot ID is invented.

## Journal attach and transport retries (0.12.8)

- The first time a per-request observer (such as the token meter) attaches to a run journal, StateFrame still makes one full verifying pass over the journal. Later attaches reuse rows already verified, so the cost stays near flat, but that first pass grows with the length of the run, and a changed journal prefix forces the full pass again.
- Against a strict OpenAI-compatible provider, a TLS failure that arrives before any reply bytes can mean the provider already accepted the request. StateFrame resends it once rather than void the run, and records `possible_double_bill` on that attempt in the journal. In that case the provider may bill the request twice. A second such failure ends the attempt.
- The plateau stop (40 main requests with no product change and no newly red check) ends the run as `STALLED` and saves the live workspace without picking a best state. It writes to your repository only under the [conditions for incomplete runs](#in-place-delivery-while-the-repository-is-being-edited). A run that is only slow, but still changing files or turning checks red, is not stopped by it.

## Request-compatible digest residual

The file-list revision digests (dependency, source-closure and coordinated-change tree revisions, among others) keep the 0.3.18 encoding for readable NUL-free regular files so that request bytes stay identical. That encoding puts no terminator after a file's content, so two different lists of files can produce the same revision when one file's content ends with the start of the next path in the other list (`a`="bc", `d`="e" equals `a`="b", `cd`="e"). Their comparing cache keys and closure freshness checks now include the ordered path list. A fully typed encoding for these sites is planned for a release that is allowed to change request bytes; no version is set. The digest class guard's allowlist is empty.

## Lower-impact identity keys

An internal review found 62 identity keys that join several fields without unambiguous framing, where a collision could merge two distinct records, receipts or cache entries, and 6 more that affect only a local label or log line. Each has a recorded disposition and its own fix is scheduled. Until then, request bytes are unchanged; the risk is a rare mislabelled receipt or cache entry, never a changed file.

## Identity key leak guard

StateFrame refuses to write a checkpoint, `final.diff` or request bundle that contains the installation identity key, whether the bytes appear raw, as hex, or inside JSON strings (including JSON nested in JSON strings, up to eight layers). Two cases are not covered. Other encodings such as base64 are not detected. Another local process that rewrites a file between the scan and its publication is also outside the guard: StateFrame assumes the local user owns the run and checkpoint directories.

## Supported environment

This preview is supported on macOS on Apple silicon and on Linux x86_64 (tested on Ubuntu 22.04.5, kernel 6.8, Python 3.11: install, the three demos, the bubblewrap sandbox with no network and no writes outside the run, and `kill -9` then resume all pass). Long runs (200-300 requests) and the speed and memory numbers were measured on macOS only; Linux is tested end to end on short runs. Checkpoints were measured on macOS; on Linux, resume is verified through full replay. Linux arm64 preview runs are untested. Ubuntu 24.04 and later restrict unprivileged user namespaces, which bubblewrap needs; The test suite also runs on Ubuntu 26.04 (kernel 7.0), where the sandbox starts once that restriction is lifted; if the sandbox cannot start, the usual setting is `sudo sysctl kernel.apparmor_restrict_unprivileged_userns=0` (or an AppArmor profile that allows `bwrap`). Container mode is opt-in and for trusted repositories only (see docs/guide/container.md). Use Python 3.11 or newer with venv and ensurepip (Python 3.14.1 is not supported: the pinned networkx 3.6.1 excludes that one release; other 3.14.x releases work). The installer downloads pinned, hash-checked dependencies from PyPI; `./install.sh --offline` uses the bundled universal and platform wheels instead, including schema validation and the syntax-aware repo map (tree-sitter and all 16 grammar packages) for CPython 3.11-3.14 on manylinux x86_64 and aarch64 and macOS arm64 and x86_64. On any other platform or Python build the offline install stops with an error instead of skipping the repo map; `./install.sh --offline --no-repomap` then installs without the repo map, and the engine uses the text-scan repo map.

Command containment (the per-command bubblewrap boundary for shell, jobs and custom tools) was first exercised in a Linux aarch64 container and is covered by the Linux x86_64 end-to-end checks above. Linux arm64 as a whole is otherwise untested.

## Request and model capacity

Request body compression is off by default because stock llama-server does not accept gzip request bodies. Enable `STATEFRAME_HTTP_GZIP=on` or `STATEFRAME_PLAIN_GZIP=on` only in a custom profile for a relay that inflates them. In the default run mode, a compressed request refused with HTTP 415 is resent once without compression within the same deadline. If the run deadline stops a request while that uncompressed resend is in flight, the error is recorded but the two attempts are not listed separately.

A request body that stops making send progress is aborted after `STATEFRAME_SEND_STALL_S` (90 seconds by default; 10 to 600 seconds). It can retry on a new connection within the existing transport attempt and run deadlines. A provider that received part of the body may still have work to discard; StateFrame cannot prove what an intermediary did with those partial bytes. Healthy probes extend queue time only after the full body is sent.

A profile that sets `STATEFRAME_SEND_STALL_S` or `STATEFRAME_QUEUE_WAIT_MAX_S` is refused by earlier StateFrame versions with "unconsumed STATEFRAME settings". Keep a separate profile for older installs.

The engine has a **33,344-token prompt budget** and requires a model server context slot that supports **65,536 tokens**. The slot is server capacity, not a recommendation for cache RAM. Set cache RAM sized to your machine. These are the sizes we built and measured with: a single 48 GB GPU (RTX A6000 class) running Qwen3.6-35B-A3B, a mixture-of-experts model (35B total, about 3B active per token), 4-bit UD-Q4_K_XL, under llama.cpp, with one server sharing a 262,144-token cache across 4 slots (`-np 4 -c 262144 --kv-unified`), so 65,536 tokens per run. A stock 24 GB card was not tested. They are the defaults; both can be changed (see Context size in docs/guide/running.md). Only the default 65,536-token slot is measured on long runs; other sizes (32,768 and 131,072 included) are tested on short scripted runs only.

A resume can rebuild an in-flight request differently when the tokenizer endpoint was unreachable in the stopped attempt and answers again during the resume. Tokenizer answers are not part of the run record, so the resumed request may be fitted with exact counts where the original used byte estimates. The changed request is then sent live, and the run continues.

Large tasks or repositories can require more state and source context than fits. In that case, the engine may stop before completing the task.

- Very long tasks (roughly 25 or more model turns) and larger multi-file changes (around 10 files or more) can stop with a refusal when the task state no longer fits the prompt budget. Nothing is lost: the partial result is saved.
- A model server context smaller than the run needs ends the run with `CONTEXT_TOO_SMALL` after safe frame compaction and source deferral run out; the result names the measured minimum context and the configured size.
- On repositories with more than about 12 source files, runs now start, but a longer run can still stop mid-run with `FrameRequestAllocationError` (`closure_units_undelivered`) after the agent has read many files and the request budget has to drop earlier read pages. In the live measurement on a 22-file, 1,277-line repository, runs that 0.2.8 refused before the first request sent between 6 and 25 requests in four runs before stopping. The partial result is saved. 0.3.5 fixes one cause, a stop on `source_delivery_partial` after the agent re-read a file an earlier request had deferred; a recorded run that stopped that way now finishes. Other causes of a mid-run stop on larger repositories may remain.
- Shell, job and custom-command reply delivery shrinks against the measured whole request when a populated frame nears the prompt limit. The full taped observation remains on disk, subject to the command collector's output cap. If the authoritative minimum still cannot fit, the request is refused.
- Project instructions (`--instructions`) are off by default. In a live comparison on Qwen3.6-35B-A3B, the three bundled examples passed 9 of 9 runs both with and without a realistic `AGENTS.md`, using 27 and 28 model requests in total, so no gain was measured; these examples are short enough that both arms are at the ceiling. On two harder multi-file tasks scored with hidden tests, a generic `AGENTS.md` (layout, commands, style) scored the same as no instructions. An `AGENTS.md` that also asked the agent to re-read the request and check every requirement it names showed no reliable gain: on the first task, 2 of its 5 runs passed 8 of 9 hidden tests and 3 passed 2 of 9, while all 5 runs without instructions passed 2 of 9; the second task passed in nearly every run of every arm. The engine-side `STATEFRAME_REQUIREMENT_RECHECK` switch does that check without project instructions (see [Running](docs/guide/running.md#closing-check-requirement-recheck)). At most 6,144 bytes of the file are shown, and the text is untrusted repository content, not a security boundary.
- Selected skill descriptions are visible in the typed frame. Skill bodies are delivered only after `skill_load`, with at most two resident bodies. Other files in a skill directory are not shown to the model. Bodies may be omitted to fit the prompt budget, then loaded again. The request names every loaded body it leaves out. When two bodies do not fit together, only one is in view at a time. Skill text is user content, not a security boundary.

## Agent tools

- `git` status and diff show a changed file over 1 MiB by name and size only, not its content. One request compares at most 256 MiB of large files whose size did not change; the rest are listed as not compared. Both actions still refuse a working copy with more than 5,000 files, or more than 64 MiB in files of up to 1 MiB.
- When the tests pass but a task requirement is still open, the request offers editing, reading, search, checks and the tools you selected with `--skill`, `--web`, `--tools`, `--mcp` or `--mutations`. The read-only `git` tool can be unavailable on those turns, even with `--git-tool`. The run record does not yet show whether you asked for it or it is there by default.
- Regex searches use the per-line CPU guard only on the main thread when the virtual CPU timer APIs and `time.thread_time` are available and their signal handler and timer are free. If the timer APIs are absent, a search runs off the main thread, or another handler or timer owns those resources, regex matching keeps its pre-guard behavior without a per-line cutoff.
- Supervisor diagnostics for startup probes and import smoke are best-effort: the exit code is included only when the retained process reports one, and the log tail is capped at 8 KiB. A missing or unreadable supervisor log is reported as absent.
- Shell, delete, move, read-only Git, opt-in web fetch, background jobs, explicitly configured command tools and opt-in MCP stdio tool servers are available. MCP HTTP transport, resources, prompts, sampling and persistent sessions are not. On macOS, stdio servers must be single-process programs; wrappers that spawn children need a direct final-program argv. See [Agent tools](docs/guide/tools.md).
- MCP tools and configured command tools are callable while the agent explores, but late phases (after the first edit, while verifying, and when closing out) narrow the current-step tool menu. With the stable tool list on by default, definitions seen earlier can remain visible even when they are no longer callable; a call outside the current menu is refused with `not offered for the current state`. A needed lookup may be unavailable after editing starts, so ask for it early in the task.
- For shell commands and background jobs on macOS, a process deliberately double-forked and orphaned between supervisor sweeps can outlive a run. Its sandbox profile continues to restrict filesystem and network access. A detached descendant that is still seen is stopped by a signal the kernel delivers only if the process's PID generation still matches; if macOS cannot report that generation, cleanup reports the process as a survivor instead of signalling it. If the kernel's generation-checked signal is unavailable, StateFrame falls back to re-checking the process identity immediately before a numeric-PID signal; a PID reused in that instant could be signalled. Linux uses pidfds for descendant and orphan-guard signals when available; when `pidfd_open` fails, the test-only orphan guard rechecks process start identity immediately before a numeric-PID signal, which retains a narrow PID-reuse race. Aggregate resident memory is polled rather than enforced as a hard cap, so usage can overshoot between samples.
- After a command's leader exits and is reaped, cleanup still tracks processes in its process group or session if they started no later than the reap; a reused leader PID's new group starts later and is not adopted. Start times have clock-tick resolution on Linux (/proc, usually 10 ms) and microsecond resolution on macOS, so a reused leader whose new group starts within the same tick as the reap would be adopted and could be signalled during cleanup.
- If an outer-check helper dies before acknowledging process cleanup, the parent cannot prove it stopped a check descendant that escaped the helper's process group. It reports `outer check containment unverified` rather than a clean check result; an escaped descendant may remain until it exits or is stopped separately. The helper acknowledges process cleanup before removing its temporary repository copy, so slow file removal does not turn a completed process cleanup into this uncertainty.
- Linux checks and commands set a finite task limit from real-UID threads visible inside their PID namespace plus headroom. With a delegated writable v2 cgroup, StateFrame uses the empty parent and sibling groups to set per-command `pids.max` when that controller is available. If it cannot prepare that layout, the existing `RLIMIT_NPROC` and in-namespace limits remain active. Hidden tasks and tasks created during the `/proc` scan can still make the UID-wide limit refuse safe work or allow an overshoot when no cgroup is available; inherited lower hard limits can also prevent startup.
- Linux has one network placement per execution session. A full-network session cannot later use the same shared loopback namespace; a narrower command gets its own loopback namespace and cannot reach a service in the full-network namespace.
- Background jobs are stopped at completion and are not relaunched on resume. A running job from the stopped attempt appears as `lost on restart` when the run continues.
- External operations, including full-network shell calls and custom tools marked `external`, are never repeated automatically on resume. `--replay-external` repeats them knowingly; the command may repeat an outside effect. A command that was cut off inside the sandbox does not stop a resume that continues from saved files; only the files of steps that ended are taken over. If the call can act outside the run, resume refuses and names it. After you checked whether it happened, `--replay-external` continues without repeating it. Within the same release, any incomplete tool operation still refuses.
- Network package installs need `--shell-network full`. The default loopback mode cannot reach package indexes. A run-local install does not update the project's dependency declaration. If a selected virtual environment cannot be safely cloned or remapped, the run environment is disabled with a message.
- Web fetch is off by default, accepts public HTTP(S) text only and blocks private addresses, including redirects to them. Its untrusted-content label is not a prompt-injection security boundary.
- Shell output is neither revision-bound source-read evidence nor engine check evidence. Use `read` and `run_tests` respectively. A command that exits zero or runs pytest itself does not complete a task.
- A source-read sub-task with no turns left whose read fails ends the run `CONTINUATION_BLOCKED` and names the read instead of retrying.
- Custom command definitions require a finite positive timeout no greater than 600 seconds; larger values fail at load.
- Executable-bit changes are refused and restored, including creation of executable files. Shell deletion of an executable is refused; `file_delete` supports intentional removal, while `file_move` refuses executable sources. The sealed candidate does not carry executable-mode changes.
- A change to a pytest configuration file over 16 MiB is refused. Otherwise workspace reconciliation has no limit on file size, entry count or total bytes.
- A sandboxed foreground shell call does not read a workspace file again after the command when its size, times, inode and link count match the scan and it last changed more than 2 seconds before the scan began. Files changed more recently are read again. On tmpfs, a write through a writable shared memory map changes none of that metadata; on other local filesystems the same happens only for a write into a page that is still dirty. If a process outside the command's process family, which StateFrame stops when the command ends, is still alive and writes through such a mapping, the change is reported, or restored when it is outside the edit scope, at the current or the next call instead of failing the capture. On tmpfs, renaming a just-written file in place can also change the order of the kept file list until the next call; replies, diffs and digests do not change. On NFS and FUSE workspaces, a write from another client during the call can likewise show up one call later.
- Tool admission reconciles the green-check lock once per admission pass. If a background job rewrites the workspace during that pass, which takes a fraction of a second, the change is seen at the next pass. Earlier releases could judge different tools of the same pass against different workspace states.
- The shipped product profile uses the composed loop. The plain loop accepts foreground shell but refuses background jobs and Git, web or custom tool settings before execution. Lean mode is not supported by the product profile.
- When the existing checks already pass and a task requirement is still open, the repair menu can refuse a workspace-writing custom tool even though its schema is visible. In a file-generation task, a project check that failed until the requested file had the right contents let the same generator run and its output be verified.

## Parallel subframes

Subframes are opt-in through `--parallel`, which defaults to `off`. They do not promise a general speedup. Concurrent
requests share the model server's capacity, and each subframe adds setup and verification work. See the
[subframes guide](docs/guide/subframes.md) for the contract, limits, and result records.

A queued subframe edit needs complete source evidence for its target from the request that produced the edit. If a preceding action changes that file, the subframe needs fresh source evidence before editing it again.

- Slot leases are cooperative advisory leases. They do not reserve a model server against clients that do not use
  StateFrame's lease files.
- A subframe's check runs on a full copy of the snapshot, so withheld files are present in its workspace. When the
  subframe's view withholds any file, or a withheld frame appears, its pytest output is projected fail-closed: only
  the exit code, counts, node ids, exception type names and visible frame locations survive, and message bodies,
  captured streams and parametrize ids become `[... withheld]` markers; a command-kind check then reports only its
  exit status, counts and `[command output withheld]`. Full detail is kept only when the workspace holds no
  withheld files and every frame is owned. Best-effort filtering applies only to that no-withheld command case.
- Deletes and moves are parent-only. Subframes may edit owned files and create declared files; their tool menu
  does not include shell commands or nested subframes.
- Static export signature verification supports only certain Python definitions. Unsupported Python forms and
  other languages can return `UNKNOWN`; an unknown export requires a passing check on the composed changes before
  the parent can commit it.
- Enabling `--parallel` offers the tool rather than forcing its use. A run can legitimately use zero subframes.
  Check subframe request counts in the run summary instead of treating the flag as evidence that work ran in parallel.
- When coupling between subframes is unknown, an otherwise valid composition with no final check recipe reports
  `NOT_RUN` for the final check and `UNVERIFIED` for integration. Supply a task-level `--test-cmd` to check the combined
  changes. Passing subframe checks alone does not prove the whole task passes.
- Subframe workers inherit the parent's working-set allocator setting. With it on, a subframe edits an owned file only
  after its request carries the complete current source, byte-verified. `STATEFRAME_PARALLEL_SUGGEST` also rides the
  legacy allocation and has no effect on a parent that runs the allocator. A fix is planned for a 0.7.x patch release.

## Lifecycle hooks

Hooks always use the execution sandbox. There is no host-execution option or unsandboxed fallback; a sandbox startup failure is a hook error. Windows is unsupported. Linux desktop notifications cannot reach the user's D-Bus session from the sandbox; use an explicitly configured webhook instead. On Linux, network mode `loopback` gives a hook its own private loopback, so a service listening on the host's loopback needs `full`. The macOS notification and webhook samples are examples and are not exercised by the automated end-to-end tests.

If a process is killed while a hook has a durable intent but no completion record, StateFrame cannot know whether an outside effect occurred and refuses to resume that run. Completed hook decisions are served from the run tape. A hook script is pinned, but a hook that deliberately runs project code from the mutable working copy can be influenced by the agent's edits to that code. The `[USER HOOKS]` label describes the text's source; it does not make that text a prompt-injection boundary. See [Lifecycle hooks](docs/guide/hooks.md) for the write, network and size limits.

In a `stop` hook, `data.checks` covers the latest check run only. Its `files` list appears only when that run covered several test files.

## Powerups

Offer and auto rules are evaluated once at run start; a file the agent creates later does not switch a powerup on. When a command or MCP powerup is active, user MCP servers are started once more in a temporary repository snapshot to measure the tool schema allowance, because the engine's own discovery depends on the run's workspace. Powerup tools are capped at six per run. A malformed `powerups.json` state file turns every powerup off for that run, with a notice naming the file, rather than falling back to manifest defaults. Promoted powerups that declare a `mutation` executor are skipped until an executor is registered. See [Powerups](docs/guide/powerups.md).

- Under `--shell unrestricted --shell-sandbox off`, powerup command tools run unsandboxed with full host access as the user running StateFrame, like every other shell tool; MCP servers and hooks stay sandboxed.
- `--powerup NAME=on` runs an installed powerup that was never enabled, because naming it on the command line is treated as the operator's choice; a changed tree is still refused.
- Promotion provenance is read from the run directory, so a user who can write that directory can forge it. Promoted units still install off and need `enable`.
- A local process running as the same user can swap a powerup between its final digest check and use, or edit the run spec that resume compares against. Private directories limit this to the user's own processes.
- A string setting is passed as one whole argument but is not otherwise restricted, so a value can be read as an option by the program, and `test-gate`'s `check_command` chooses the program it runs. Settings come only from the user, the command line or a trusted project.

## Checks

A Linux public review probe can open up to 256 file descriptors or fewer if the runner supplies a lower limit. Inspect the pytest output when a probe reports `PROBE_RED`. A startup exception can produce the same exit code as a failing assertion.

Specification extraction and witness authoring use additional calls to the configured provider. The same model can write the tests and implement the feature. A witness can misread the brief, assume the wrong API or fail during setup. Its ledger entry links to the source requirement for review. Ordinary pytest runs collect project tests separately from intact host-authored witnesses. Explicit witness selectors still run them. If a verified host witness fails to import before any test runs, the check stays unsuccessful and the result identifies the collection error. A passing declared check covers its own scope, and a run can reach its time limit with open requirements and no submitted result.

When extracting requirements, StateFrame expects a single structured answer. It ignores accompanying prose even when the list is empty. Multiple calls or a malformed answer can trigger a retry or a fallback to the task text. If the reply ends early, StateFrame can recover complete entries from the partial list. Some requirements may still be missing.

Large briefs and endpoints with few available slots can delay the first coding turn. In your user configuration, `checks.spec_witness_parallelism` limits concurrent authoring calls. Set `checks.spec_witnesses` to `false` to skip extraction and authoring.

Early witness observations reflect the product revision and test execution named in the result. The main request must have room for the observation, and a later edit can make it stale. Witness results remain subject to the separate completion checks.

A configured failure stays eligible for the model's compact working context while its product revision is current and its test scope has no newer overlapping result. With editable tests, the stored execution must also match the current test harness. StateFrame gives priority to a confirmed failure scoped entirely to configured selectors.

Ordinary non-verbose `go test` output reports package success without a positive test count, so it receives the weaker `verified by check command` label. Use `go test -v` to include named passing tests for test verification.

Go and Rust command paths are implemented but their toolchains are not exercised on this project's automated gates. A repository with no tests can still finish from a passing declared build or type check, an agent-written check with a failing parent and passing candidate, or an unverified result when no check exists. Structured wrong-test evidence is advertised on an explicit `--protect-tests task|off` selection, or `all` for a generic runner; omitting the new flags preserves the 0.2.6 request schema.

The `--protect-tests task|all` guard refuses files that would run at test collection, closing the reported route. StateFrame does not yet check whether a shipped artifact was produced only as a side effect of running an unshipped test-tree file during the run; product code executed under the test harness can still create files the result depends on.

For a generic `--test-cmd`, `task` and `all` lock the script the command runs, but not the files that script imports, sources or reads. Commands started by `make`, package scripts, inline code and programs outside the repository are not followed; the run warns at the start and in the result line that the judging file is not locked. Use `--protected-test-glob` for those files.

The original test inventory includes both `test_*.py` and `*_test.py` files in the parent snapshot, even outside the declared checks. Default protection allows edits while verification runs with the pinned parent bytes. `--in-place` and `--apply-changes` can promote a candidate with only contested pinned failures when complete pytest reports show matching parent and candidate original IDs, passing edited versions, and passing baseline, new and other required checks. Each contested file must also change an assertion according to the test-body AST. Setup and call-site edits alone fail this guard. The pinned result remains visible after apply. Missing pytest evidence, including an opaque whole-command runner, leaves the diff unapplied. `--protect-tests all` still locks original bytes.

When tests exist, the default check uses pytest test files (`--check` names them), and its engine checks support per-test selectors. A non-pytest `--test-cmd` uses one whole-command result by exit code, with no per-test selector or collection evidence. A command that cannot start, exits 126 or 127, or times out cannot pass. Without tests or an explicit command, StateFrame tries a declared build or type check, then an agent-written check. With no check, the result is `unverified: review the diff`; it is not a test pass. Checks run under the existing sandbox. By default on Linux, each check has a private loopback interface; on macOS, checks deny network access. A generic check needs a usable Python interpreter for StateFrame itself, but that interpreter does not need pytest. The check can inspect output files, not only code (see "Tasks whose output is files" in the README). Test weakening detection for JavaScript, TypeScript, Go, Rust and shell is heuristic and can miss changes in meaning.

A test result also says how many of the task's declared checks the run covered. The denominator is the task declaration; coverage counts only selectors that actually executed, and a refused selector never counts. A run that covers only part of the declaration is reported as a partial pass in the result, the receipt and the frame; it records no green fact and `done` is not suggested.

Cargo and Go receipts are read from the text of the test run. A test program, for example a Cargo target with its own harness or a Go test that prints result lines and then skips, can print text that looks like a passing test and be counted. The exit status of the command must still be zero.

In a repository with more than 200 source files, only a chosen set of files is editable: the ones named with `--target` and `--edit`, or else up to 12 files chosen from the task text and the chosen checks' imports. A degraded or unparseable task restriction can leave the whole product set editable; if ordinary inference finds no product file, the run stops and asks for `--target` or `--edit`. Repositories with 200 or fewer source files remain unscoped by default. The rest of the repository stays available as read-only context. By default, edit and file-operation tools refuse an existing product file outside that set before changing it. The reply names the path and suggests `--edit PATH` or `--edit-scope widen`. If the automatic choice misses the file the fix needs, rerun with `--edit`, or opt in with `--edit-scope widen` to let edit and file-operation tools admit up to 24 existing product files, including files outside the starting directories. Tests, named checks, hook inputs, links and special files are refused. New-file roots do not grow. A shell command cannot initiate widening: its first write to an existing file outside scope is restored and reported as refused. If a sealed candidate still contains such a change, the host warns and does not report a successful result. Widening turns off checkpoint restore for that run (resume replays instead).

After file discovery, the introductory instructions can still describe the initial selection as empty. Check the current editable file list for paths admitted during the run. If you know which files the task needs, include them at launch with `--edit PATH`.

Every check runs under a CPU bound that exists to stop a runaway such as an endless loop, and it is on by default. The limit applies to the busiest single process of the check (the tree may use 8 times it): with `STATEFRAME_PUBLIC_CHECK_CPU_SECONDS=0`, the default, it is 20 times the CPU of the busiest process in the same check's longest completed run in this run, at least 60 seconds, 300 seconds for a check that has not completed in this run, and 3,600 seconds for the outer checks of your own test command; 0 no longer means unbounded. An honest check can still be cut: a single process that needs more than 300 seconds of CPU on its check's first run, or more than 20 times its own earlier run (for example after many tests were added), is stopped and reported as `did not complete`, never as a pass or a failure. The remedy is a positive `STATEFRAME_PUBLIC_CHECK_CPU_SECONDS` in a custom profile, which sets the per-process limit for every check and also installs a per-process `RLIMIT_CPU` at that value (soft limit one second lower); a process that reaches the `RLIMIT_CPU` is stopped by `SIGXCPU`, and the check receipt names the limit, for example `RLIMIT_CPU=3600s`. If a check is killed by a signal that none of its own limits explains, the receipt says so (`external_sigkill_unattributed`) together with the CPU time the check had used. The model is then told to re-run the check rather than to treat the kill as a limit or a test result. On a run whose own code keeps making its checks loop, every stopped check costs its full CPU bound, so such a run can reach its deadline and deliver its last passing revision instead of submitting a finished result.

To continue after a group of checks stops early, StateFrame needs a matching record for each requested check, an unchanged workspace and confirmation that the stopped processes were cleaned up. Missing or conflicting evidence can still block the run. A stopped check cannot satisfy a required test.

## Optional analysis

Namespace evidence for database-backed cases is limited to source observations. StateFrame does not probe a local database port; when runtime acceptance cannot be observed, the evidence and run summary report `runtime_namespace_acceptance_not_observed` instead of claiming the check passed.

- **Syntax-aware repo map: on by default.** It has 17 parser entries backed by 16 grammar packages: 12 code-language entries (Python, JavaScript, TypeScript, TSX, Go, Rust, Java, Ruby, PHP, C, C++, C#) and five structured-file entries (HTML, CSS, JSON, TOML, YAML). TypeScript and TSX share a package. Other languages, including Vue, use the built-in text-scan repo map. `./install.sh --no-repomap` skips it.
- **Named working sets are not available to the model in this release.** The engine keeps its own set of files it is working on, but the tool that lets the model name and manage working sets is not offered in its requests yet.
- **Offline install** (`--offline`): schema validation and the syntax-aware repo map are ON, from the bundled wheels for CPython 3.11-3.14 on manylinux x86_64 and aarch64 and macOS arm64 and x86_64. Other platforms and Python builds need an online install, or `--offline --no-repomap`, which uses the text-scan repo map.

## Files dropping out of long runs

To stay inside the prompt budget, the engine evicts file contents the model read earlier. Usually the task state says which file was evicted. On long runs that read many files, some evictions carry no notice. Measured on one long task: 0 of 15 checks unannounced at request 11, 30% at request 30, 45% at request 61. The model can read the file again. `STATEFRAME_EVICTFIX=on` (opt-in, off by default) keeps more recent reads in the frame, but in this release it makes host time per turn grow on long runs, and we have not measured an edit gain from it.

## Experimental switches

`STATEFRAME_MICROGRAPH=on` is experimental and off by default. With it off, requests are byte-identical to a build without it. We have not measured whether turning it on helps, so we make no quality claims for it.

## Models

This release has an early five-run result on the previously stalled multi-file refactor: Qwen3.6-35B-A3B submitted with all 14 tests passing in all five runs. On 0.2.1, Qwen3.6-35B-A3B solved the HTTP transport task (graded as a correct candidate), while the same refactor ended in a no-progress stop. DeepSeek V4 Flash solved the refactor on that build in 2 of 2 runs, with all 14 tests passing. These small samples are smoke tests, not success rates. On an earlier release, Flash also solved the HTTP transport task and solved a harder multi-step task in 1 of 2 runs (hidden tests); the other run exhausted its request budget mid-fix. Repeated reads can still occur on a larger single-file task. Other models are untested.

## Per-step models

- A routed run's in-flight request (the one that had no reply when the run stopped) is checked against its rebuilt copy on the first resume. On later resumes it is checked only if the previous resume recorded that its own check passed. Otherwise, for example when a resumed run stops again before its check, StateFrame resumes by full replay without an in-flight check, prints a line saying so and records it in the run.
- Routed runs with checkpoints enabled: resume replays; checkpoint restore of routed runs is not supported. Checkpoints are still written if `STATEFRAME_CHECKPOINT=save` is set, but a routed resume never uses them.
- The reason shown for a failed background checkpoint write can be wrong or generic if the checkpoint events journal is replaced during the write, or is truncated in place and regrown while a process id is reused. The failure is still counted.
- If only a route record was written before a stop, the original send had not started. Resume checks the route, then sends the rebuilt request live. Replay also masks standalone 32-character hex values, test durations and object addresses; a meaningful change with one of those shapes can compare equal.
- Roles are assigned mechanically. The engine cannot tell reading from editing before the reply, because the tools it offers do not depend on what the step is for. So an edit step first goes to the model of the role it was assigned, usually `read` (or `plan` on the first request and after a failed test run); if that reply writes files it is thrown away unrun and the step is asked again of the `edit` model. Each edit step costs one extra request on that first model.
- Shell commands are not escalated. A `shell` call counts as a reading step and runs on whichever role's model asked for it, even when the command writes files, so a `read` model can change the working copy through `shell`. The sandbox and effect checks still apply and record every change. Use `--shell read-only` to prevent this.
- Switching models between requests resets the server's prompt cache for that request, so a routed run reuses less cache than a single-model run.
- The token allowance for chat-template overhead is calibrated on Qwen3.6-35B-A3B. Each role's tokens are counted on its own server, but a model with a much larger template can come close to its slot on the largest frames.
- Every role's server slot must be at least the run's context size (65,536 tokens by default). A small model served with a smaller slot is refused at start when its server reports the slot size; a server that reports none is not checked.
- Routed roles speak the OpenAI-compatible chat API. There is no provider-specific adapter yet.
- Routing makes a run cheaper only when the `read` model is good at the tool protocol. In our first live check (the discount_bug example, reading on MiniCPM5-1B, everything else on Qwen3.6-35B-A3B), both runs passed the tests. The routed run needed 38 requests against 3, because most of the small model's replies made no tool call or ran to their token limit, and it took over 20 times as long. Try a read model on a short task first, and cap `read.max_tokens`.
- Cost figures are estimates from the rates you set, using the token counts each server reports. A server that reports no usage leaves its cost unknown.

## Multi-file source and repeated reads

With `STATEFRAME_CODE_BOOKMARKS` on by default, the frame offers current editable product source before repeated-read and navigation bookkeeping. Each editable product path has a coverage line showing which source ranges are in view and whether the source changed since its last read when that comparison is available. Files of at most 60 lines and 2 KiB can be shown whole when the request budget allows. Very large repositories still get selected windows, not every whole file. Bookmarks use a current failing check to keep its test code and related product source in view, but need a usable source location. Setup and collection failures, and failures without a `file:line`, do not activate them. Set `STATEFRAME_CODE_BOOKMARKS=off` to restore 0.2.1 behavior byte for byte.

The `read` tool reports files containing a NUL byte as binary and withholds their contents. UTF-16 files are reported as binary. With the shipped r2hc3 profile, a Python source file containing a NUL byte or invalid UTF-8 can fail request validation before the first model call.

Measured so far on one multi-file task that had stopped on every previously observed build: all five current live runs completed and were submitted, with all 14 tests passing (three on an earlier build of this release, two on the release code). This is an early result from five runs, not a general success rate. In an offline rebuild of one recorded request, the frame showed 11 of 11 product files whole, up from 1 of 11; complete request size fell from 85,664 to 77,017 bytes, below the 82,026-byte ceiling.

A completed batch made up entirely of unchanged reads costs one no-progress watch unit, rather than one per file. Mixed or unproved batches keep per-action accounting. If the model continues to repeat unchanged reads, the run still ends with `STALLED` and preserves its partial changes for inspection.

## Memory on long runs

This release moves run history out of memory (see "Disk use for run history"). Measured on a release-candidate build in short runs: the engine's memory footprint held at about 1.7 GB from request 10 to 60 (1,723 to 1,782 MB), growing about 0.8 to 1.1 MB per request between requests 20 and 40. The 1.7 GB is a fixed base, mostly repository analysis, and grows with repository size. Runs past about 60 requests on this build are still being measured. Measured on the previous engine (before this change), on one long task: memory grew about 12 to 30 MB per model request, about 11 GB at 240 requests. Measure footprint (Activity Monitor "Memory" or `top -stats mem`), not `ps` rss, which leaves out compressed memory.

## Engine time per turn on long runs

The prompt stays the same size every turn, and on this release's build the engine's own time per turn stays about flat on runs up to about 60 requests. Older engines grew on long runs. Measured on an older engine, in one live long run: median engine time per request went from 8.0 s early in the run to 19.3 s by request 200. On a 55-turn replay of the build this release is cut from (same engine code, comments cleaned), median engine time per turn went from 15.2 s to 16.9 s, and on a 60-request live run the engine's own time between responses did not trend up (about -4 ms per request). Runs past about 60 turns on this build are still being measured.

## Disk use for run history

The engine keeps each run's request history in spool files on disk instead of in memory. Once the run journal is open they sit in the run directory (default `~/.stateframe/runs/<repo>-<time>`, or the folder you pass with `--run-dir`); before the run journal is open they sit, briefly, in a private `sf-history-run-*` folder under the run's own scratch directory (or `TMPDIR` when StateFrame is used without a run directory). It grows with the run; see Requirements in README.md for free disk. The files are opened and then unlinked, so `ls` and `du` do not show them while the run is open; `df` does. They are released when the run closes. A run that is killed can leave an empty `sf-history-run-*` folder behind, which is safe to delete. Checkpoint copies of the history are kept in `<run-dir>/checkpoints/journal-cache` until finish-time retention or `stateframe gc` removes them. Uninstalling StateFrame does not remove run directories; use `stateframe gc` to review reclaimable storage or delete run directories when you no longer need to inspect them.

This behavior is always on in this release and has no setting.

Measured on a large repository without checkpoints: a run directory uses about 3 MB per request, about 550-750 MB for a 209-request run. The largest parts are the run's journal and history (about 200 MB, needed by resume and replay), saved candidate snapshots (about 130 MB), copies of the repository (about 30-75 MB each) and the recorded requests (about 23 MB). Checkpoints come on top while the run is live (see "Resuming a stopped run"; on by default).

Finished runs remove checkpoints and the run environment by default, while retaining the manifest needed to rehydrate that environment. A finished run directory, and a stopped one that can still resume, also stores its measurement journal as `events.jsonl.xz`, journal blobs in one pack and preflight requests in `requests.pack.xz` (records stay loose when a time limit or Ctrl-C cuts that work short), so scripts that read the loose files of older releases need updating; `--keep-run-env` keeps `env/` and `--keep-checkpoints` keeps checkpoints. `stateframe gc` is a dry-run preview by default; use `--apply` to reclaim eligible older-run storage. On filesystems without reflinks, such as ext4, a run's environment is a full private copy of its seed; on Linux its checkpoints link unchanged files to the seed. A linked file is the same file in both places, so a program outside the sandbox that runs as you and writes into a checkpoint also changes the seed that other runs start from. Offline rehydration needs the required wheels in local caches or a wheelhouse. Once its seed is gone (pruned by `stateframe gc`, or on another machine), `stateframe rehydrate` reinstalls with pip, and a project installed from a local directory that no longer exists is reported as a mismatch instead of restored. A run directory started on another release continues in a new run from its saved files; see [Resuming a stopped run](#resuming-a-stopped-run). `stateframe inspect`, request records, measurement journals and `stateframe gc` still work on them. `stateframe rehydrate` refuses them because they have no manifest: "<run> has no env-manifest.json; it still has its environment in env/, so there is nothing to rehydrate" (or, without env/, "<run> has no env-manifest.json, so its environment cannot be rebuilt; runs made before StateFrame recorded one have no manifest"). See [Run storage](docs/guide/storage.md) for formats and commands.

## Identical runs and request bytes

The engine normalizes volatile test and tool output (test-runner durations, memory addresses in tracebacks, run-directory paths) before the model sees it; the raw output stays in the run journal. On the measured 40-request workload, two runs on the same input sent byte-identical requests on 40 of 40 requests, apart from three clock fields. The IDs the engine shows the model (edit receipts, check receipts, request IDs) come from the task, the step and the content, so two runs of the same task that take the same path give them the same values. Tool output the engine does not recognize as volatile can still differ between runs. This is not full determinism. The model's own output is not deterministic, so a live run can take a different path. On purpose, the engine still shows the model some real clock readings: the time in the environment panel, how long a job has run, and when a navigation handle expires. A few rarely used paths still use random ids, the ones that continue an interrupted intention, fork work, or run several attempts side by side, so runs that take those paths can differ in request bytes.

## Prompt cache reuse

Prompt cache reuse is still bounded by the state frame. The tool list is stable by default, which lets the provider reuse the tool schemas, system prompt and task after the first request. The state frame remains one message that changes every turn, so the cache must start again at that message. In the measured comparison, cached share after the first request was 14-22% on the bundled examples. See [Running](docs/guide/running.md#prompt-cache-stable-tool-head).

The final cache layout, on by default since 0.4.0, raised the cached share after the first request to 28% on a long 22-file task and 32% on a smaller one in the measured comparison, from about 23% with it off. That is still well below what plain chat history gets from the same server, and below the 40-45% we are working towards. Earlier long runs under heavy budget pressure sent some requests in plain order (`final_cache_layout_failed_open`; 2 and 6 requests in two of three measured runs). The fitter now reserves measured layout overhead and can reallocate after a larger final layout is measured, but an unsatisfiable request can still fall back. Across requests, source windows keep their first-delivered order; newly selected sources are appended at the end, and evicted sources are removed without reordering the survivors. Failure and bookmark ranks still determine which sources are selected under budget. A clean live measurement of this combined behavior is pending.

`STATEFRAME_STABLE_WIRE=on` is an experimental opt-in layered on the final cache layout. Since 0.6.8 a delivered source window that re-renders starts a fresh layout epoch instead of ending the run with StableWireError. With `STATEFRAME_STABLE_WIRE_RETAIN_PREFIX=on` (default off) it keeps windows that are no longer current in the prompt until an epoch rebase; the status row labels them, but the model can still misread stale lines as current. The source-delivery proof checks current obligations and does not independently prove that model actions ignored retained content. `STATEFRAME_STABLE_WIRE_HEADROOM` defaults to 16000 tokens; values under 6000 are refused because measured compactions every 2-3 requests erase the gain. An offline comparison on recorded runs measured a better score at 16000 than 12000; live runs have not confirmed it yet. When a run sits at the prompt token ceiling it gives no cache gain over the default layout: in a live measurement of a development build on one 22-file example, 23% cached against 25%. Keep it off for ordinary runs.

On llama.cpp hybrid models, reuse also depends on server checkpoint spacing: with default settings only the system and tool head is reused between requests. Start llama.cpp with `-cms 256 -cram 0` for better reuse; see [Prompt cache: recommended llama.cpp server settings](docs/guide/running.md#prompt-cache-recommended-llamacpp-server-settings).

## Token counting

- Exact token counts require a valid `/tokenize` response from a tokenizer origin identified as llama.cpp by `/props` or a populated, typed `/slots` response, or explicitly selected with `STATEFRAME_PROVIDER=llama.cpp`. `LLAMA_CPP_TOKENIZE_URL` can point to a separate tokenizer origin that meets that condition. Each count against a remote server adds a network round trip; a local tokenizer can avoid that delay (QUICKSTART.md). llama.cpp is the tested server type; other server types are untested.
- If the selected endpoint cannot provide a valid tokenizer response, StateFrame uses a conservative estimate. A run can stop before its first model request if even the smallest request does not fit.
- When tokenization becomes unavailable mid-run, StateFrame falls back to a calibrated byte estimate with a raise-only density floor for dense content. The estimate was about 39% high on average in measured requests, so runs without exact tokenization fit less content, but very dense content such as long runs of numbers, base64 data, or dense code can be underestimated and push a request past the server's context limit. Keep the tokenizer available for the whole run.
- A recognized HTTP 400 for a context-limit overflow can trigger one smaller request with reduced byte and token limits when time and a retry attempt remain. Other HTTP 400 responses do not trigger this retry. If the retry is rejected or the minimum request cannot fit, the run ends incomplete. An available `/tokenize` endpoint is the most reliable choice for dense files.

## Endpoint locality

Remote endpoints are rejected by default. An explicit override can enable them and warns that source code will leave the machine. A loopback endpoint may also forward elsewhere, so local-only endpoint checks cannot verify the server's upstream route.

## Mutation units

A pending action can temporarily hide `mutate` from the action menu when the current run restrictions disallow it. During an open authoring episode, StateFrame keeps the control available when those restrictions permit it. Use the callable actions shown for that turn.

- Mutation units default to `off`. The CLI overrides `STATEFRAME_MUTATIONS`, which overrides the profile. Linux uses host qualification. Apple silicon requires macOS 13 or later and a [locally built guest matching the engine](docs/guide/mutations.md#apple-silicon-setup). On unsupported systems, only `list`, `show` and `doctor` remain available. A failed qualification blocks execution. Units that need omitted standard-library extensions can fail.
- The Mac guest stays offline. Public fetches require a separate sandboxed worker, a Python executable that passes macOS signature verification, and the system CA file. If the broker fails qualification, web calls are refused. A fresh guest boots for validation, smoke checks and each payload phase, including the phase that reads the response. Each account can run [one or two guests](docs/guide/mutations.md#startup-and-concurrent-runs), depending on memory. Contention or memory pressure can cause a startup refusal. If the initial self-test cannot get a slot, run `stateframe mutations selftest --json` when the Mac is less busy and start a new run. A missing stop record can leave a runtime unresolved until a reboot.
- On macOS, use exact filename spelling. Edits to files with special flags, extended ACLs or extended attributes other than system provenance are refused. The host uses descriptor-relative operations and exclusive or swap renames. As on Linux, avoid concurrent host writers during edits.
- Inputs are copied to read-only snapshots with at most 16 singly linked regular files, 4 MiB per file and 16 MiB total per request. Paths must be relative and at most 4,096 characters; tail snapshots are limited to 4 MiB. The `mutate` argument string is capped at 16,000 UTF-8 bytes. Mutation read grants and the run's ordinary read scope both apply. Secret-name exclusions do not find secret values embedded in otherwise readable files. `archive_list` does not identify ZIP symlinks. `sqlite_peek` reads an immutable main-file snapshot, reports whether a sibling WAL existed, samples at most 50 tables, 20 rows per table and 100 columns per row, and omits views and WAL contents.
- Authored units accept a goal up to 512 characters and at most 16 input paths, each up to 256 characters. A unit bundle is capped at 64 KiB including its manifest and can contain 1 to 8 Python modules. It needs at least one smoke row with an expected object result. Each schema is limited to 8 KiB and nesting depth 8. Summaries are limited to 2,048 UTF-8 bytes; reader format lists can contain up to 32 unique names, each at most 32 characters. A payload launch is capped at 256 MiB of memory, 120 seconds wall time and 300 seconds CPU time. An invocation has at most four payload phases. A single mutation result is capped at 64 KiB.
- Run budgets apply across validation, smoke checks, watches and hooks, and cannot be changed through `run` or `chat`. Each value is default / validator ceiling, not a user override: authoring episodes 3/6; revisions per unit 3/5 and total revisions 8/16; sends per episode 4/4 and per run 10/20; payload invocations 40/200; payload CPU 60/300 seconds and wall time 120/600 seconds; authored source 256 KiB/1 MiB; output 64 KiB/256 KiB; broker fetches 10/50 and fetched bytes 8/32 MiB; broker CPU 60/300 seconds and wall time 120/600 seconds; committed edit files 16/64 and bytes 256 KiB/1 MiB; journal 2/8 MiB. Exhausting a budget returns `MUTATION_BUDGET`, disables mutations for the rest of that run, and resume does not reset charges. See the [mutation units guide](docs/guide/mutations.md) for the budget table.
- Mutation payloads have no direct network access. The host broker requires `--mutation-network public-web` and `--shell-network full`. Restrict destinations with up to 64 `--mutation-domain` entries. Those restrictions do not apply to the shell. Requests are capped at 16 KiB, URLs at 2,048 UTF-8 bytes, and both the Accept value and encoded response metadata at 8 KiB each. The runtime requests up to 1 MiB per fetch with a ten-second deadline. Run-wide fetch and byte budgets also apply.
- The `--mutation-write` grant covers unit proposals only; ordinary edits use `--edit` and `--protect-tests`. Proposals remain subject to the run's edit scope. Test, collection and interpreter startup files, plus executable targets, are refused. The host checks each target just before replacement, but another process could change it between validation and replacement; do not modify the working copy during an edit commit. Promotion is refused if the installed powerup consumer cannot validate isolated-unit attachments.
- Mutation hooks require retained, offline, read-only units. Each trigger is limited to 1 second, all observers share a 10-second run budget, output is capped at 512 bytes and a unit is disabled after three failures. Watch intervals and tick counts range from 1 to 30. Observers cannot veto the run.
- Mutation-enabled runs resume from the newest qualifying checkpoint and replay only the recorded exchanges after it (from the start when no checkpoint qualifies). Mutations committed after that checkpoint are rolled forward once, all or nothing. A mutation interrupted by a crash is refused on resume with `MUTATION_INTERRUPTED`. Rerun it. An unknown external fetch outcome blocks normal resume. The `--replay-external` option records the lost outcome as interrupted and does not fetch it again. Fetch phases can repeat payload work with recorded responses, so CPU time may repeat. If cleanup cannot prove an interrupted Linux process identity, resume refuses and the runtime root can remain unresolved. The Mac recovery check covers engine termination during an authored payload. It does not simulate power loss or simultaneous loss of the engine and VM owner. Retained project identity uses the original resolved repository path and its first Git commit, so a moved clone is a new project. Mutation output is an untrusted observation and does not prove a file safe or a task correct.
- Offline sandboxed commands (run-env builds and checks) read CA certificates only from the standard system trust store paths (`/etc/ssl/certs`, `/etc/ssl/cert.pem`, `/etc/pki/tls/certs`, `/etc/pki/ca-trust/extracted`, `/etc/ca-certificates`). A trust store kept elsewhere, or set only through `SSL_CERT_FILE` or `SSL_CERT_DIR`, is not visible there. Releases up to 0.7.65 hid these paths too, so on Debian and Ubuntu the run env failed to build and checks could not find `python`.
- The mutation HTTPS broker receives a fixed environment. Custom `SSL_CERT_FILE` and `SSL_CERT_DIR` settings are not forwarded to it; CA bundles come only from Python's default and compiled OpenSSL verify paths and their read-only symlink targets, so a private CA configured solely through those variables may fail verification.
- On a heavily loaded Linux host, sandboxed qualification launches can fail intermittently (SIGKILL or bwrap exit 1). `stateframe mutations selftest` then reports `MUTATION_PLATFORM_UNQUALIFIED_FAILURE` and mutation execution stays disabled. Re-run it on an idle host to confirm.

## Internal identifiers

Internal identifiers keep development names (profile keys, module filenames, schema IDs).

## Mutation edits and concurrent host writers

Repository search reads through descriptors opened from the workspace root. A process that can already write outside the workspace can still defeat this by replacing a parent of the workspace root while search opens it, or by moving a directory out, changing it there and moving it back during a read.

Mutation edits use root-relative `openat2(RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS)` on Linux and revalidate parents around replacement. Nevertheless, a same-user host writer can relocate a parent between validation and `renameat2`: the fd follows the directory, and rename has no beneath-root constraint. Private staging moves with its parent; exchange/no-replace flags protect entries, not ancestry. Locks require cooperation, file leases do not prevent directory renames, and inotify/fanotify move notifications cannot veto them. Detected relocation refuses the edit and attempts inverse operations through retained fds, validating directory identity and entry inodes/bytes; interference produces an indeterminate result and preserves undo evidence. Compensation must access the relocated object to undo the write. Transient bytes remain observable, host writers can race compensation/cleanup or move directories away and back between checks, and process death can interrupt rollback. The isolated payload cannot perform these host renames. Strict containment requires exclusive, cooperating host access. See Linux [openat2](https://man7.org/linux/man-pages/man2/openat2.2.html) and [renameat2](https://man7.org/linux/man-pages/man2/rename.2.html).

## Editing files during a run

If files in the working copy change while a request is being prepared (for example, you edit a file mid-run), the engine refuses that request rather than send stale content. Avoid editing the working copy during a run.

STATEFRAME_HOME must resolve outside the run directory and repository; nested homes and changed startup identities are refused so identity.key cannot enter checkpoints or exports. A refused final.diff export records its reason in the summary; CLI and chat still show the completed run outcomes without displaying an absent or stale diff.

## Slow or shared hardware

A model request is never stopped just because time has passed unless you set a limit. Without one, only silence ends it: a response that stops sending bytes for 300 seconds (the socket timeout) fails as stalled, and every chunk that arrives restarts that wait. `STATEFRAME_PER_REQUEST_TIMEOUT_S` (or the older `REACT_REQUEST_TIMEOUT_S`) sets a per-request limit when you want one; the wrapper no longer sets either for you. While no response bytes have arrived, StateFrame probes `/slots` and `/health` at the selected endpoint's origin with the request's key. Any HTTP answer, including 401, 404 or 503, permits a longer queue wait. The engine sets no queue wait limit by default: a silent request on a reachable server waits until the run deadline, if one is set. `STATEFRAME_QUEUE_WAIT_MAX_S` caps the total silent wait when you set it, or the remaining run deadline if shorter; it must be finite and positive and can be set in the environment or a profile. A probe answer does not guarantee the model request is progressing. If probes give no answer for 90 seconds by default (`STATEFRAME_PROVIDER_LIVENESS_S`, which only a profile file can change), the request fails. A timed-out send may be retried, connection failures before any response bytes are retried up to `STATEFRAME_TRANSPORT_MAX_ATTEMPTS` times, and the server may finish an abandoned attempt anyway, using GPU time. On slow hardware, give the model server the GPU to itself during a run.

## Time and step limits

There is no time limit by default: a run continues until the engine finishes, and you can stop it any time with Ctrl-C. Pass `--timeout <seconds>` to set one; the engine then stops its model loop a finalize reserve (10% of the limit, at most 120 s) before the deadline so it can seal and export its result. Silent or stalled model calls are still bounded by the stall timeout, provider liveness, and any request, queue-wait or run limit you set.

There is no step limit by default either. Pass `--max-turns N` to stop after N model turns.

## Resuming a stopped run

- Checkpoints are on by default. When a compatible checkpoint exists, resume restores it and verifies that the next request matches the recorded one byte for byte. Checkpoint restore applies to compatible runs with and without the shell; runs with hooks, per-step models or widened edit scope resume by replay and never restore a checkpoint. A checkpoint is not taken while a background job is running. An unfaithful restore is refused and resume falls back to full replay. If saving is disabled, the host warns once with the reason and resume uses full replay. If no checkpoint qualifies, full replay is used; its time grows with the run's length.
- Catch-up re-runs reproducible local tool work and checks, but serves recorded observations for Git, web and jobs. It takes time in proportion to the run's length, though it takes no model time. A checkpoint restore covers the run environment and shell scratch state as of the checkpoint; only the exchanges after it are caught up.
- A rebuilt unanswered in-flight request that differs from its record writes `resume-divergence.json` and continues live; a changed completed request refuses replay before its recorded response is used. A tool-tape mismatch, incomplete operation or external operation without `--replay-external` instead refuses resume. On an earlier preview engine we saw request divergence from hash-seed-dependent ordering (fixed in this release) and from journal event-id drift (fixed in later engines).
- Resume needs the same model name (or `--model` with the name the server now lists). It refuses a run that already submitted its result and a run whose records were changed or damaged.
- A run started by another StateFrame release continues as a new run in `<run directory>-continued`. The changed files of its last saved step are restored; its earlier model exchanges are not replayed. The model gets a short note with the changed files, its last actions and its last message, so it may read some files again. Checks run again, and the requirement list and generated checks are made again from the starting files, which takes extra model calls. The new run uses the installed release's version of the same profile with your recorded settings. If the server's context slot changed since then and the engine asks you to unset the context setting, that setting comes from the stopped run: set `STATEFRAME_CONTEXT_TOKENS` in your shell to the size of the slot and resume again.
- When a run is continued in a new run, generated checks that failed before stay in `generated_checks` until the new run has a newer result for them. StateFrame recognizes the same check, or another one written for exactly the same requirement text. A requirement that was reworded, or is 400 characters or longer, cannot be matched, so its old failure stays listed even when a new check passes. If a rewritten check passes on the very files the old one failed on, the old failure stays listed too. As before, these checks only report: the run can still succeed. At most 40 failures are taken over in detail; the rest are counted.
- When a run from another release is continued, resume does not compare the StateFrame home directory with the one recorded for the stopped run, and does not say so if it changed. The new run records the home directory it uses.
- A step that was cut off in the middle is not restored. Resume says so and names the folder that keeps its files. If that step deleted or moved a file, the original is kept and named, because its new name may not have been saved.
- If the saved work deleted or moved the file the task started from, the continued run starts from the closest restored file instead, or from a starting file that is still there.
- A run stops with `HARNESS_CONTRACT` when the model deletes the file the task started from. Moving it with the move tool is fine. The saved work is kept, and `stateframe resume` on another release continues from it.
- A run that puts a directory in the place of a file of the same name, or a file in the place of a directory, cannot submit: `done` answers `Candidate bytes unavailable`. The files stay in the run directory. Such a run cannot continue in a new run either; resume refuses and names the folder with its files.
- A continued run starts with a fresh shell: the working directory, exported variables, background jobs and packages installed during the stopped run are not carried over.
- Runs with hooks, mutations, subframes, per-step models, custom tools, MCP servers, skills, powerups, a container boundary, host authorization or `--edit-scope widen` cannot continue on another release. Finish them on the release that started them.
- On the release that started it, a run keeps its original `--max-turns`: passing a different value is refused, except for a run that stopped at its step limit. In a continued run, `--max-turns` means the turns of the whole task, including those the earlier run used. A run that stopped early for another reason also keeps its limit; start a fresh run to use a different one.
- A run that stopped at its step limit resumes only with a larger `--max-turns`. If it changed files, it continues from them in a new run, as after an upgrade, and the turns already used count toward the new limit; a run type that cannot continue in a new run (see above) is refused instead. If it changed nothing, it restarts live from request 1 in the same directory, because the step limit is part of the first request; `stateframe resume` prints a WARNING when this happens.
- A run of a type that cannot continue in a new run (hooks, mutations, subframes and the others listed above) leaves its changes behind in one case: it reached its step limit and was killed before its result was written. Resuming it with a larger `--max-turns` then starts again from the original files. It prints the usual restart warning, but does not say that there are earlier changes. They are not deleted. Before you resume, they are in `worker/continuation-workspaces/` in the run directory. After you have resumed, look in `attempts/1/worker/continuation-workspaces/` (the highest number is the latest stopped attempt). Copy what you need from there.
- With tree-sitter installed in StateFrame's environment, a run that was resumed from a checkpoint and replayed later model calls may stop saving newer checkpoints. The run itself continues. `checkpoints/events.jsonl` in the run directory then shows `checkpoint_failed` with "checkpoint refused".
- A chat task stopped with Ctrl-C can be resumed with `stateframe resume <its run directory>`; the chat session itself does not pick the result up automatically.
- Checkpoint restore is used only when you resume with the same `--max-turns`, endpoint and model name. Changing the endpoint or `--model` (for a renamed server model) resumes by replay; a larger `--max-turns` after a stop at the limit never uses a checkpoint (see above).
- Checkpoint disk use grows with the run and repository. Earlier pre-compression measurements from kill-and-resume runs found state files of 3-21 MB per checkpoint, checkpoint directories of 3-53 MB, and a root of about 175 MB with default retention. On a larger test repository, earlier measurements found 430-460 MB of raw engine state per checkpoint (mostly repository-analysis structures) plus about 0.13 MB per request, about 1.1 GB with two kept, and briefly about 1.7 GB during a save. New `state.pkl` files use zlib level 1 and were about 4x smaller in a measured long replay; the earlier disk totals are historical, not current stored-size promises. Set `STATEFRAME_CHECKPOINT=off` to avoid this disk use; resume then replays the run. When a run finishes for good, StateFrame removes its checkpoints and prints how much it freed; `--keep-checkpoints` (or `STATEFRAME_KEEP_CHECKPOINTS=1`) keeps them. Stopped, cancelled, killed and crashed runs keep theirs. `du` counts copy-on-write file clones, so allocated space can be lower than the displayed total. Before a save, the engine requires free bytes above the greater of 1 GiB and three times the latest saved state's stored size (or a conservative process-memory estimate before the first save). `STATEFRAME_CHECKPOINT_MIN_FREE_BYTES` overrides this floor; `0` disables the check. Low space skips capture and logs one `checkpoint_skipped_low_disk` event per episode, then saving resumes when space recovers. The check does not reserve disk space, and a failed check leaves free space unknown; a write can still fail and be recorded as `checkpoint_failed` while the run continues.
- On a heavily loaded Linux host the kill-and-resume tests can time out before the run reaches the request they interrupt. They pass when rerun on an idle host, on macOS and in Linux 6.x containers. This affects the test suite, not a resumed run.
- Checkpoints are tied to the engine build and Python version that wrote them. After an upgrade they are not used; the run continues from its saved files instead (see above).
- Loading a checkpoint runs code that was saved with it. Only checkpoints signed with your own install key, owned by you and not writable by others are loaded. Treat a run directory like source code: do not resume one you got from someone else.
- After a checkpoint resume, the time the run spent stopped does not count against an engine time budget; the engine's clock continues from the checkpoint.
- Symbolic links in the repository, to files or directories, are not part of the working copy. A check that reads through one fails in the run. Skipped file links are listed at start.
- A file over 1 MiB that keeps changing while the start copy is made is left out and listed as skipped. A smaller one refuses the start.
- A run killed while its start copy is being written cannot be resumed. Start it again with a new run directory.
- Checkpoint saving needs APFS clones or a POSIX fork; where neither works it saves more slowly or not at all, and resume replays.

## Repository search

Text search excludes a file if it contains a NUL byte or invalid UTF-8, even when the search term itself is plain ASCII. A search can finish scanning its scope and still exclude files. The `non_text_files` count does not identify their paths or establish whether they contain a match. Read errors and other limits can also leave coverage incomplete.

The per-line CPU guard covers repository and unit-policy regex matching on the main thread when `SIGVTALRM` and `ITIMER_VIRTUAL` are available and unowned. If another component owns either resource, or a search runs off the main thread, regex matching has no per-line CPU guard. Whole-document search in the domain adapter is not covered.

## License

StateFrame is licensed under the GNU Affero General Public License v3.0 only (AGPL-3.0-only), or under a separate commercial license from Farside Research LLC (see COMMERCIAL-LICENSE.md). Third-party dependencies keep their own licenses; see THIRD_PARTY_LICENSES.md.
- Best-checkpoint delivery scores captures by parse and import only; it does not rerun the test suite per capture, and parallel runs still deliver their sealed submission.
- The shipped thinking budget (4096) and output ceilings (24000/16000) are tuned for Qwen3.6-35B-A3B and are profile defaults, not per-model sections; set them in config.toml when running a different model.
- After a turn or time limit, write-enabled runs can [apply a checked partial result](#in-place-delivery-while-the-repository-is-being-edited) and exit with status 1. Select `--on-incomplete review` to keep partial edits in the run directory. Resuming an earlier run preserves its original permissions.
- A hard timeout can interrupt snapshot selection or diff export. Inspect `summary.json`, `apply-receipt.json` and `final.diff` when available.
- Final-delivery import checkpoints hold Python sources, visible tests, pytest config and files the model edited. Other bound files (data, binaries) are not copied into checkpoints, so restoring the last importable tree leaves them at their latest bytes.

## Opt-in context switches (0.12.0)

- `STATEFRAME_READ_FIRST_PHASE` attaches source by relevance within `STATEFRAME_READ_FIRST_REQUEST_SHARE` of the request ceiling. Files that do not fit are outlined, so the model may still need to read a large file itself. Only the `attach` form is safe with the working-set allocator; `tools` and `instruction` remain for experiments.
- `STATEFRAME_IMPACTED_SUITE` runs only the original tests that import a changed module when the full suite does not fit its budget. Tests reached through dynamic imports or subprocesses can be missed; such runs fall back to all tests and are marked approximate, and a run that hits the budget is reported as PARTIAL, never as a pass.
