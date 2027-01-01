[![StateFrame by Farside Research: built for bigger models and more agents per GPU, with flat context, predictable token budgets and engine-checked work.](docs/assets/stateframe-banner-tight-logo.webp)](https://farsideresearch.com/open-source/stateframe)

# StateFrame

**Preview release.**

StateFrame is an Open Agent Engine for long-running agents, built and measured on software engineering work. It never sends chat history. Every request is built fresh from the system instructions, the tools, the task, a typed state frame that holds what the task needs right now, and the newest exchange. Earlier turns stay on your machine, in the run's own records.

## Why StateFrame

When you save another checkpoint, the engine can reuse files it has verified in the checkpoint pool. This reduces disk writes on long runs where most files stay unchanged. See [run storage](docs/guide/storage.md) for how to resume.

Each point says whether it is **measured** (we have the number) or **by design** (it follows from how requests are built; no benchmark yet).

- **The engine budgets each prompt.** On a 65,536-token server slot, the default profile starts with 28,512 tokens for the prompt. A required source file can use more room when the minimum reply still fits. In an earlier 300-request run configured for 33,344 prompt tokens, the largest prompt used 32,159.
- **No history compaction.** There is no chat history to summarize, so nothing is lost to repeated summaries. The engine never summarizes away its authoritative state; to stay in budget it only trims lower-priority detail, and it always keeps a ledger of what was read. *Tested so far to 300 requests replayed and about 100 live;* it is designed to hold beyond that, and the evidence points that way.
- **Bigger models on the same hardware.** A 65,536-token server slot is enough, so memory a long-context cache would take can go to model weights. *By design.*
- **More agents per GPU.** Each agent's cache is capped by its fixed slot, so its memory stays flat however long the task runs. *By design;* 4 at once is measured below, and how many fit at most is not benchmarked yet.
- **Steady prompt size every turn.** The model reads about the same amount at turn 300 as at turn 3, so prefill does not creep up. *By design.* Engine time per turn also stays about flat on the build this release is cut from (same engine code, comments cleaned): on a 55-turn replay, median time per turn went from 15.2 s to 16.9 s, and on a 60-request live run the engine's own time between responses did not trend up (about -4 ms per request). Runs much longer than that are still being measured (see KNOWN_LIMITATIONS.md).
- **Behavior is enforced by the engine, not left to the model.** The engine owns the tool menu, the guards, the completion checks, the test gates and exactly what the model sees each turn, so the model cannot step outside those rails. Engine settings live in a versioned profile file you can supply with `--profile`. *By design.*
- **The hosted profile checks its own acceptance tests.** It uses the task and selected documentation to write checks, then reviews each new witness against those sources. A contradiction requires exact quotes from both the specification and the check. The author gets one chance to replace it. [Review settings](docs/guide/running.md) and [limitations](KNOWN_LIMITATIONS.md) explain when checks remain active and how much review can cost.
- **Weak spots get fixed in the frame, not by buying a bigger model.** The engine keeps the bookkeeping (facts, receipts, what was read and tested) in typed state instead of the model's memory, so when a model stumbles you give the frame the missing fact or guard. *Early evidence:* in our tests one such fix took a recurring finishing failure from 21 of 24 runs correct to 24 of 24.
- **Work that isn't code.** *Early evidence:* tasks that produce a report, a data file, or a plan document, each checked by an automatic test, passed 11 of 11 live runs (5/5, 3/3, 3/3) on the build just before this release. These were short tasks (3-4 model requests each); longer non-coding work hasn't been measured yet. Recipe: [Tasks whose output is files](#tasks-whose-output-is-files) and `examples/brief_to_report`.
- **Several agents on one GPU.** *Measured:* with the default settings, 4 sessions ran at once on one 48 GB GPU (an RTX 4090 48 GB variant) serving Qwen3.6-35B-A3B (a mixture-of-experts model, 35B total, about 3B active, 4-bit): 4 of 4 passed and GPU memory held at about 26.4 GB the whole time, because the model and its shared 262,144-token cache are allocated up front. Sharing has a cost: each session ran about 2 times longer than alone, while total throughput was about 1.9 times one-at-a-time. Measured on short tasks; a stock 24 GB card was not tested.
- **Any model can take any step.** Each request is self-contained (task, typed state, newest exchange), so nothing ties a run to one model's history. *By design.*
- **Identical inputs, identical requests.** Request ids are not random and volatile test output is normalized. *Measured on the build just before this release:* two runs on the same input sent byte-identical requests on 40 of 40 requests, apart from three clock fields. Edit-receipt, check and request IDs are now derived from the task, step and content as well; the test suite checks that two same-seed runs and an observer run send identical bytes, and the 40-request workload has not been re-measured with this change yet. The same check on the build this release is cut from: 40 of 40.
- **Resume after interruption.** When a run reaches its wall-clock deadline, use `stateframe resume RUN_DIR --run-timeout-seconds 3600` to set a one-hour limit for the resumed attempt. `stateframe resume` restores a verified checkpoint when available. Otherwise it replays recorded responses locally before calling the model again. A run started by another release continues from its saved files. If a request needs rebuilding to fit the endpoint, the engine checks the current task, source and output reserve before sending it.
- **Steady memory on long runs.** Run history lives in the run directory on disk, not in memory. *Measured (short runs, release-candidate build):* the engine's memory footprint held at about 1.7 GB from request 10 to request 60, growing about 1 MB per request; the engine before this fix grew about 10.5 MB per request. The 1.7 GB is a fixed base for repository analysis and grows with repository size. Longer runs are being measured.
- **You can see exactly what was sent.** Every request is recorded, with typed state, receipts and ledgers, and `stateframe inspect` shows the frame, the messages or the exact bytes of any request. *By design.*
- **Local first.** It talks to any OpenAI-compatible server on your machine, such as llama.cpp, uses the server's prompt cache, and only allows loopback endpoints unless you opt in. *By design.*

Details: [ARCHITECTURE.md](ARCHITECTURE.md), [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

## Mutations

**Mutations let your agent build its own tools on the fly.** It runs or writes small sandboxed programs to do a job in one step, instead of making a long chain of tool calls. Each program returns only the answer.

What it did in our tests, with the local Qwen3.6-35B-A3B model:
- **Wrote its own file reader.** Faced with a compressed binary format it had no tool for, the agent wrote a reader. StateFrame validated and smoke-tested it, and the agent used it to get an answer that matched ground truth. The task went from fail to pass in 10 requests.
- **Fixed its own tool.** When a helper broke on real input, the agent got a precise diagnostic and shipped a corrected revision.
- **Peeked instead of reading everything.** One call returned a data file's columns, row count and sample values.

Built-in helpers also list archives without extracting them, read SQLite schemas, diff snapshots, scan log tails and pull text, links and tables from web pages. At the `authored` level the agent writes its own helper, and StateFrame checks it before running it.

Mutation units are small Python helpers with declared JSON inputs and outputs. They run in a sandbox and return untrusted observations for the model. They help with bounded jobs such as reading a structured file or comparing snapshots, without repeating a long sequence of tool calls.

For a repository with `data/events.csv`, make the shipped `structured_peek` helper available for CSV inspection:

```bash
stateframe run --profile r2hc3 --repo ~/code/shop \
  --task "Inspect data/events.csv and report its columns and row count." \
  --mutations prebuilt
```

`structured_peek` handles CSV, TSV, JSON, JSONL, TOML and INI without a network or write grant. It displays TOML dates and times in ISO 8601 format. See [the prebuilt helpers](docs/guide/mutations.md#prebuilt-catalog) for file encoding and line ending support.

The `authored` level also lets the model submit helpers for validation and smoke checks. Mutations are off by default.

On Apple silicon, [build the offline guest](docs/guide/mutations.md#apple-silicon-setup) once for the installed engine. A Mac with enough free memory can run two independent guests at once. Each guest still handles just one request. All eight prebuilt helpers work on Linux and Apple silicon. Both platforms use a separate broker for `html_extract` and authored web requests. [Grant public web access](docs/guide/mutations.md#public-web-example) with `--mutation-network public-web --shell-network full` and restrict destinations with `--mutation-domain DOMAIN`. Proposed edits still need `--mutation-write GLOB`.

## Parallel subframes

> **Subframes replace sub-agents.** Instead of handing work to separate agents with their own chat histories, briefs and reports, StateFrame forks the task. Each subframe starts from a frozen snapshot of the parent's workspace, works on only the files it owns, and hands back a sealed proposal. The parent verifies every proposal and joins it into its one authoritative state. No hand-offs, no summaries, no drift between agents.

A subframe can return edits to multiple owned files in one response. For each edit, StateFrame verifies the source the model received and checks that the target file still matches.

Use subframes when a task has separate pieces that change different files and each has a focused check. Set the mode
with `stateframe run --repo <repo> --task "<task>" --parallel <off|auto|N>`. For example:

```bash
stateframe run --profile r2hc3 --repo examples/parallel_fixes \
  --task "Repair the pricing calculations and include tax in checkout." \
  --parallel 2
```

`--parallel` accepts `off` (the default), `auto` to let the engine size concurrency, or a positive integer for the
maximum concurrent subframes. Enabling it offers the `parallel` tool to the model; the model decides whether to split the
work, so an enabled run can use zero subframes. `--parallel 1` allows only one subframe at a time.

Each subframe is a fresh StateFrame run with inputs limited to its declared work. The parent verifies its proposal
and commits accepted changes to the shared workspace before dependent work starts. Setup, checks, and competition
for server prefill can make a run slower; subframes do not promise a general speedup. See the
[subframes guide](docs/guide/subframes.md) for the contract, limits, result records, and recovery behavior.

## Observability

OpenTelemetry export is off by default. The supported `stateframe-otel` commands are `export`,
`status`, and `purge`: export sends allowlisted traces from a finished run over OTLP/HTTP, status
reports local delivery, and `purge --yes` clears the local outbox and acknowledgement ledger after
exports stop. The exporter covers run and attempt outcomes, model calls, and recorded action,
check, and worker activity. Timing depends on the records that survived. Live following and metrics
are outside this release. See the
[observability guide](docs/guide/observability.md) for coverage, settings, and delivery behavior.

## Coming next

Upcoming, not in this release:

- Provider-specific adapters for routed roles (APIs other than OpenAI-compatible chat). Routed roles speak the OpenAI-compatible chat API today.
- Published agents-per-GPU benchmark (how many concurrent agents fit on one card).
- Measurements over longer runs than the ranges tested so far.
- Smaller checkpoints.

## Quickstart


```bash
./install.sh
```

The installer links the command into `~/.local/bin`. If `stateframe` is not found afterwards, add that folder to your `PATH` (the installer prints the line):

```bash
export PATH="$HOME/.local/bin:$PATH"
```

If you install with uv instead, add `--compile-bytecode` (for example `uv tool install --compile-bytecode .`). Without compiled files each run starts a few seconds later. StateFrame compiles its own package before the first run when it can; see [Start-up time and compiled Python files](KNOWN_LIMITATIONS.md#start-up-time-and-compiled-python-files).

```bash
export STATEFRAME_ENDPOINT=http://127.0.0.1:8080/v1
export STATEFRAME_MODEL=my-local-model
stateframe run --profile r2hc3 --repo examples/discount_bug --task "Discounts are charged wrong at checkout: a 25% discount on an 80.00 order should cost 60.00, and a 100% discount should be free. Fix the pricing code so the tests pass."
```

The examples target a local server, so they pass `--profile r2hc3`. With no endpoint flags, the default `hosted` profile targets a hosted provider and reads its key from `DEEPINFRA_API_KEY`; see [Default hosted setup](docs/guide/running.md#default-hosted-setup-and-the-local-profile).

For another hosted OpenAI-compatible endpoint, explicitly enable remote access with
`STATEFRAME_ALLOW_REMOTE_ENDPOINT=1`, select its endpoint and model, and use
`--api-key-env` to name an environment variable if it requires an API key.
For strict endpoints, see [provider settings](docs/guide/running.md#hosted-and-openai-compatible-endpoints)
for separate solver and side-call reasoning settings and context limits.

If a required-source request stops before sending, the run summary reports the measured
limit when available. See [troubleshooting](docs/guide/troubleshooting.md#troubleshooting).

Finished runs trim checkpoints and run environments by default. StateFrame compresses the journal and the request records of finished and stopped runs. A stopped run keeps its checkpoints and its environment, so it can still resume. Preview older storage with `stateframe gc`; add `--include-unfinished` to include stopped runs, which cannot resume once they are cleaned up. See [run storage](docs/guide/storage.md) for recovery and cleanup options.

This excerpt comes from a local-model run with a 33,344-token prompt budget. Local paths and the startup banner are omitted.

```text
prompt budget: 33,344 tokens; 65,536-token server slot required
before: python -m pytest -q tests/test_pricing.py -> FAIL (exit 1)
   sent 27794 B, prompt 7298 tok, ... 12.547s -> read(shop/pricing.py), read(tests/test_pricing.py)
   sent 37520 B, prompt 10983 tok, ... 42.455s -> str_replace(shop/pricing.py)
   tests: pytest exit 0: ALL TESTS PASSED.
   sent 33213 B, prompt 10233 tok, ... 33.871s -> done
engine finished: SUBMITTED in 100.7s

=== final diff ===
-    return round(price * percent / 100, 2)
+    return round(price * (100 - percent) / 100, 2)

=== run summary ===
               outcome: runtime=completed checks=pass artifact=saved
        model requests: 3
             wall time: 102.4 s
         files changed: shop/pricing.py
```

```bash
stateframe chat --profile r2hc3 --repo path/to/your-repo
```

Chat keeps a record of files changed during the session. You can refer back to those files without adding their names, hashes or earlier check results to the next task’s checklist.

When you ask a follow-up in chat, StateFrame reports whether project tests passed on the last change kept in the session. A file check alone cannot establish that the tests passed.

When StateFrame verifies a successful foreground shell inspection, its output stays in the tool reply. If an earlier action was refused, the [history the model sees](docs/guide/running.md#foreground-shell-evidence) can still show that refusal. If one reply holds several calls, the next request also lists the output of the earlier commands, searches, folder listings and failed checks, shortened when it is long.

Runs save checkpoints by default, so an interrupted run resumes from where it stopped, with or without the shell. Runs with hooks, per-step models or `--edit-scope widen` resume by replaying the recorded exchanges instead of restoring a checkpoint. To skip checkpoints and their disk use, set `STATEFRAME_CHECKPOINT=off`; see [Checkpoint settings](#checkpoint-settings).

## Skills

Install a reusable instruction bundle with `stateframe skill install path/to/skill`, then select it with `--skill NAME` on `run` or `chat`. The run shows a small catalog and loads the body only when it calls `skill_load`, also when your tests already pass. The run summary names a selected skill that was never loaded. Optional commands need `--trust-skill-tools`. The [skills guide](docs/guide/skills.md) covers the format, limits and resume rules.

Powerups package skills, commands, hooks, and optional MCP definitions for persistent selection. Install and enable one with `stateframe powerups install DIR` and `stateframe powerups enable NAME`, or select it for one run with `--powerup PATH`. See the [powerups guide](docs/guide/powerups.md) and [working examples](examples/powerups/).

## Project instructions

Add `--instructions` to `run` or `chat` to give the agent your repository's own `AGENTS.md` (or `CLAUDE.md` when there is no `AGENTS.md`), or `--instructions=FILE` to use a specific file. The text is added to the end of StateFrame's system prompt in every request, framed as untrusted repository content: it can describe conventions and commands, but it cannot add tools, widen the sandbox or override engine rules. It remains off by default: a comparison on the bundled examples showed no gain, and broader comparisons found no reliable gain from general project guidance (see [known limitations](KNOWN_LIMITATIONS.md)). Details in [Running](docs/guide/running.md#project-instructions).

## Closing requirement check

When StateFrame selects [Python compilation](docs/guide/tools.md#automatic-python-build-checks), it checks the final set of eligible source files. A syntax error in a module created during the run can now stop the change from being applied.

StateFrame uses the [selected Python definition](docs/guide/running.md#reviewing-python-edits-and-empty-files) even if a code sample or another method contains identical text.

The hosted profile can [recognize a generated Python assertion inside an async helper](docs/guide/tools.md#generated-checks-with-async-helpers) when the test runs the helper with `asyncio.run`. A reviewer checks the assertion against the task before StateFrame keeps it.

If your project has no pytest plugin for async tests, StateFrame [runs generated `async def` checks itself](docs/guide/tools.md#generated-checks-that-are-async). It reports a failure without holding up the run.

An edit can turn the public checks green while a requested file is still missing. StateFrame keeps [permitted file creation available](docs/guide/running.md#finishing-a-batch-of-edits) so the agent can finish the change.

If the agent mistypes the name of a test it just edited, it can [correct the selection](docs/guide/running.md#reading-test-summaries) and continue. StateFrame keeps the failed attempt visible.

After an edit, StateFrame can use a passing automatic check to [update the evidence for that edit](docs/guide/running.md#reading-test-summaries). A check queued by a different edit can still pass while the current change needs verification.

If files change while a test runs, StateFrame can ask for another check. A stable automatic rerun on the same inputs can clear that warning even when the test still fails. The failure still needs a fix.

When StateFrame reuses a passing test result, the receipt covers only the public tests requested. Other requirements can still block completion.

Test summaries distinguish the original test suite from runs that may include tests added during the task. A failure still needs attention in either case.

On Apple silicon, StateFrame can now [start a run and check its result](docs/guide/tools.md#starting-checks-on-macos) when macOS protects a command on your PATH or Python lacks `os.waitid`.

If a run starts with broken Python code and runs out of turns after a later regression, StateFrame can [recover an earlier passing repair](docs/guide/tools.md#recovering-a-passing-repair) using the same protected pytest cases.

[Pytest feedback](docs/guide/tools.md#reading-pytest-results) keeps parameter names such as `gift card-usd` intact in failure details. When pytest skips a check before its body runs, the host can report zero test calls even if the command succeeded.

When a pytest failure points to a function in the target file, StateFrame can show the [calling expression](docs/guide/tools.md#following-a-failed-call) from the traceback first. A multiline call can reveal a keyword argument that was missing from the first line of the failure report.

For coding tasks with multiple requirements and pytest, StateFrame can ask the configured model to write additional acceptance tests called witnesses. The author receives the brief and public API signatures, including declared Python input types. A recognized dataclass property appears as an attribute such as `invoice.total`. Calling `invoice.total()` would try to call its value.

A refused behavior witness earns no verification credit. The reply gives the reason and leaves the clause ID field empty if including the submitted ID would make the reply too long. [Refusal details](docs/guide/running.md#common-flags)

The default hosted profile also gives requirement extraction and witness authoring selected text from the documents the task names and the top-level README. For example, naming `docs/limits.md` puts it ahead of the README in the reading budget. The run journal records which files fit. Review can miss a rule even when the document was included.

When extraction splits a document across requests, each fragment keeps its source path. Before the first edit, a uniquely located requirement quote can show its enclosing Markdown headings when the full heading chain fits.

If the same rule appears under both Imports and Exports, a check of Imports alone can leave Exports untested. StateFrame tracks the two sources separately when it can locate both. The model can see the sentence once with both locations.

The hosted profile limits when ordinary witness files start on each revision. It can reuse results for unaffected files. Public test rechecks and individually selected test nodes run separately. To turn off witness authoring, set `spec_witnesses = false` under `[checks]` in your user configuration. See the [running guide](docs/guide/running.md#common-flags) for document, call and execution limits.

When a generated check fails, the hosted profile can show the failing line, the check source and the result together. It selects one check the reviewer found consistent and keeps it in view across requests while it still fails. The reviewer can miss mistakes, so compare a failure with the original requirement before changing the implementation. At the end, the run summary lists generated checks that still fail or were not run on the delivered files.

With the hosted profile, a failing generated check no longer keeps a run from finishing. Once your project's checks pass, the model sees every failing generated check with its result and can then finish. A `done` while your project's checks fail is refused at first. If the model repeats it, the run can end, and it is reported as failed. See [changes and finish status](docs/guide/running.md#common-flags), or set `finish_panel = false` under `[checks]` to turn this off.

When a reply includes both a structured list of requirements and an explanation, StateFrame uses the list to plan these checks.

The host also tracks the evidence behind its requirement assessments. If a source edit makes cited evidence stale, the host reopens the affected requirement and can record the next check.

If the task asks for a Python import and a current witness cannot import it, StateFrame checks where the name is defined. A class attribute or a local variable cannot satisfy a package import. The [completion check](docs/guide/tools.md#checking-a-missing-import) can return the missing name to the agent for repair.

When one check covers several requirements, StateFrame compares the consumers it reached with the consumers each requirement names. For example, a check that exercises only the command line can support the command-line requirement while the API requirement stays open. A [scratch prediction](docs/guide/tools.md#interpreting-a-prediction) reports the selected checks separately from its assessment of each requirement.

A later unrelated check can add useful evidence while a configured check still fails. StateFrame keeps that confirmed failure visible in the model's compact working context while the source and test evidence are current.

After an edit and a passing public check, StateFrame can report a failing witness on the next model request. The observation includes the requirement, the observed failure and a preview of the test that ran.

For a failing witness, StateFrame records delivery only when the answering request carried the whole failure and the result still matches the workspace. Use a check on the resulting files to verify a repair. [Auditing witness delivery](docs/guide/running.md#auditing-witness-delivery)

When the agent rewrites a new pytest check after an assertion fails, StateFrame can remind it what the original assertion observed. A passing test with the same name may now exercise a different case. [Reviewing changed test coverage](docs/guide/running.md#reviewing-changed-test-coverage)

When StateFrame uses a test it added as evidence for new behavior, it replays the same selected pytest cases from that file on the parent revision. If saved source for an ordinary witness check is unavailable at preflight, StateFrame records the setup error and leaves the start available for another eligible check. [Checking witness results](docs/guide/running.md#checking-witness-results)

Set `STATEFRAME_REQUIREMENT_RECHECK=on` in the shell or a custom profile to get one check against the task's own sentences when the model first says it is done. StateFrame returns those sentences as a numbered checklist and asks the model to check them before finishing. The setting is off by default and makes no separate evaluator call, but the refusal can add model steps and requests. Request bytes are unchanged when the setting is off. It does not run when the task has fewer than two sentences or fewer than two model steps remain. See [Running](docs/guide/running.md#closing-check-requirement-recheck) for measurements and details.

## What the agent can do

- **Find and read:** search the code, list files, read files, and recall what it found earlier in the run.
- **Use selected skills:** see a bounded catalog of explicitly selected instruction bundles and load one by name. See [Skills](docs/guide/skills.md).
- **Use powerups:** keep reusable skill, command, hook and MCP bundles installed and turn them on per user, profile, project or run. See [Powerups](docs/guide/powerups.md).
- **Change code:** make a targeted edit, replace an exact string, insert code at a spot, create, delete, or move a file, or rewrite a whole module. When a tool call replaces a complete file, StateFrame keeps its leading whitespace and final line ending so the next edit in the same batch can verify the result. If the engine rejects an edit, it can still apply independent edits to other files. A receipt identifies each call it holds and explains why.
- **Run commands:** foreground shell commands and read-only background jobs with bounded, budget-aware replies, per-run dependencies, protected-test restoration and replay verification. Execution sessions follow the engine lifetime, so a launch wrapper can exit without interrupting a live session and engine exit stops its jobs. See [agent tools](docs/guide/tools.md).
- **Inspect and organize:** read sanitized Git history, see the status and diff of the working copy even when it holds files over 1 MiB, fetch public documentation when enabled, and delete or move files within the task's edit scope. Explicitly trusted command tools can be supplied with `--tools`; local MCP stdio servers can be supplied with `--mcp`.
- **Check its work:** run your tests, try code in a sandboxed probe, write and run its own checks, and read the check results. On Linux, public review probes run within the launcher’s open-file limit and record the pytest output for review.
- **Split independent work:** the parent may use bounded subframes for disjoint file contracts, then verify and commit their proposals into its one authoritative state. See [subframes](docs/guide/subframes.md).
- **Customize run boundaries:** use sandboxed hooks to add start context, guard admitted calls (including `skill_load` and MCP tools), inspect tool results, gate submissions and report final outcomes. A `stop` hook gets the result of the whole check run: one failing test file makes it `FAIL`. See the [hooks guide](docs/guide/hooks.md).
- **Finish:** a run counts as done only after its checks pass. The engine makes that call, not the model.
- **Around that:** a map of your repository's code (12 languages, plus structure for HTML, CSS, JSON, TOML and YAML), an interactive chat with diff, undo and apply, resume after a stop, and inspect to see exactly what the model was sent.

**Not yet:**

- MCP supports explicit stdio tool servers. HTTP transport, resources, prompts, sampling and persistent sessions are not supported. On macOS an MCP server must be a single process (no `npx`-style wrappers); on Linux a wrapper can be allowed with `"processes": "spawn"`. A new engine-owned tool still needs code (see [docs/guide/extending.md](docs/guide/extending.md)).
- No persistent background jobs across resume. A stopped run records their observations but does not relaunch them.
- No executable-bit changes in the sealed result. Such command effects are refused and restored; executable files can be removed with `file_delete` but cannot be moved with `file_move`.

**Live checks on 0.2.0** (single runs, so treat them as smoke tests, not success rates; later releases have not repeated them):

- Qwen3.6-35B-A3B (4-bit, llama.cpp, one 48 GB GPU): the HTTP transport task in a production Python codebase was graded a correct candidate. The 7-file feature submitted with all of its public tests passing and 11 of 18 independent edge-case tests; the previous release, run on the same GPU the same day, reached 17 of 18 (the two runs made different edits from the second request on). The 8-file batch refactor ended in a no-progress stop, as the previous release did on the same task the same day (see the 0.2.2 results under "Multi-file source and repeated reads" in KNOWN_LIMITATIONS.md).
- DeepSeek V4 Flash: the 8-file batch refactor passed all 14 tests (public and hidden) in 2 of 2 runs, in 9 and 12 requests.
- The largest prompt in any of these runs was 31,834 tokens, inside the 33,344-token budget, with no FrameFit refusals.

## Tools and safety

The [agent tools guide](docs/guide/tools.md) lists the tool arguments, command policies, sandbox boundaries and replay rules. Shell commands are sandboxed by default; user hooks always run in the sandbox. Web fetch is opt-in, and host shell execution requires an explicit flag that prints a warning. Shell and workspace-writing custom commands stream workspace scans and restoration in 1 MiB chunks without a per-file size cutoff; entry count and aggregate bytes are also uncapped. Large-file inspection and diff output is summarized with size and SHA-256 instead of file contents. Supervisor exit or communication failures during startup probes and import smoke include a proven exit status and bounded log tail when available. The shipped product profile uses the composed loop; lean mode is not supported. The plain loop only supports foreground shell from this tool set.

## What works today


- **Install:** one command. Dependencies are pinned and hash-checked from PyPI, with a complete offline wheelhouse, including schema validation and the syntax-aware repo map, with platform wheels for CPython 3.11-3.14 on manylinux x86_64/aarch64 and macOS arm64/x86_64.
- **Demos on this build:** a small bug fix, building a multi-file static site from a short spec, and an interactive chat session with diff, undo and apply all pass.
- **Real repositories** (measured on an earlier release; not re-measured since): 13 of 14 recorded real tasks complete, with no crashes. The 14th is a long task that stops with a clear refusal once its task state no longer fits the prompt budget (see KNOWN_LIMITATIONS.md). A real multi-file bug fix in a production Python codebase was solved live with a local model and passed hidden tests. The refusal on some large files from the previous build is fixed.
- **A bigger task** (measured on an earlier release; the 0.2.0 live check of the same task is under "Live checks on 0.2.0" above): with a local model, a 7-file feature passed all of its protected tests and 17 of 18 independent edge-case tests. On that preview build, changes of around 10 files or more could stop with a refusal (see KNOWN_LIMITATIONS.md).
- **Source in view on multi-file work:** each request offers current product code before repeated-read and navigation bookkeeping. A coverage line for every editable product file tells you which lines are shown and whether they changed since the last read when that comparison is available. Files of at most 60 lines and 2 KiB may be shown whole when the budget allows. When a current failing check has a usable source location, code bookmarks keep its test code and related product code in view. *Measured:* an offline rebuild of one recorded request showed all 11 product files whole, up from 1 of 11, while request size fell from 85,664 to 77,017 bytes, below the 82,026-byte ceiling. In two live reruns of a multi-file task that had stopped on every previously observed build, both runs completed and were submitted with all 14 tests passing in 2 to 4 requests per run. This is an early two-run result, not a general success rate. See KNOWN_LIMITATIONS.md.
- **Bounded requests:** the engine fits system instructions, tools, the task, typed state and the newest exchange into the server slot. The default profile sizes the prompt using a 36,000-token expected reply and a 1,024-token margin on a 65,536-token slot. See [endpoint sizing](docs/guide/running.md) for overrides and the minimum reply reserve.
- **No time or step limit:** a run continues until it is done or you stop it with Ctrl-C. `--max-turns N` caps the model turns and `--timeout <seconds>` caps the time, if you want either.
- **Resume:** `stateframe resume <run-dir>` continues a run stopped by Ctrl-C, `kill`, `kill -9`, a crash or power loss, or a lost model server. Checkpoints are on by default. When a compatible checkpoint is available, resume restores it and compares every recorded request after the checkpoint, including the first in-flight request, as raw bytes before continuing live. This also holds when Ctrl-C or `kill` arrives while the model is answering. If no checkpoint qualifies or restore is unfaithful, resume falls back to replaying the recorded run without new model calls. The stopped attempt's files are kept under `<run-dir>/attempts/`; old checkpoint payloads are released while their metadata and events remain. A resume interrupted during catch-up can be resumed again. In kill-and-resume checks at requests 2, 30, 60 and 110 of a 120-request run, and 30 and 60 of a 70-step run with real checks, every checkpoint restored and the next request was byte-identical. At request 110, restore took 72.9 seconds versus 463.6 seconds for full replay; at request 60 with checks, 385 seconds versus 679 seconds. Resume refuses with a reason when the run already finished or its records are damaged. After an upgrade, or with a larger `--max-turns` once files have changed, it continues from the files of the last saved step in a new run at `<run-dir>-continued` and leaves the stopped run unchanged. A few run types still need the release that started them; see [Known limitations](KNOWN_LIMITATIONS.md#resuming-a-stopped-run). If the server lists the same model under a different name, add `--model <name it lists>`; replay checks each recorded request with only the leading top-level model name swapped. See "Checkpoint settings" below.
- **Prompt caching:** tool definitions stay in the server-visible list after they first appear, while only the current step's callable tools can run. *Measured across 30 runs on Qwen3.6-35B-A3B with llama.cpp:* uncached prompt tokens per run fell 25%, wall time per run fell 15%, and hidden-test scores were no worse. The changing state frame still limits reuse (see KNOWN_LIMITATIONS.md); set `STATEFRAME_STABLE_TOOL_HEAD=off` to restore per-step tool lists.
- **Speed** (measured on an earlier release; not re-measured since): on one 48 GB GPU (RTX A6000 class) in one live run, model generation took about 89% of the wall time, and the engine added about 19 seconds per turn. Measured on one machine. Later releases cut some of the engine's own time, mainly for shell calls on large workspaces and for the first start with a large test environment, without changing request bytes; CHANGELOG.md has the measured figures.
- **Safety:** work happens on a copy, changes are applied only when you ask, and the task ledger is schema-validated. Test edits are reported separately; `--protect-tests all` locks existing tests.

## Checkpoint settings

| Variable | Default | Meaning |
|---|---|---|
| `STATEFRAME_CHECKPOINT` | `on` | `on`/`save` (or `1`) saves checkpoints; `off` (or `0`) skips selection, restore and later saves on resume. |
| `STATEFRAME_CHECKPOINT_EVERY` | `1` | Save at most once every N engine steps (about 2.8 steps per model request). The default saves at every step, so resume usually replays nothing; a save pauses the engine about 0.2 s and is written in the background, and a save is skipped while the previous one is still being written. Raise it to save less often. |
| `STATEFRAME_CHECKPOINT_KEEP` | `2` | How many checkpoints to keep; older ones are deleted after each save. |
| `STATEFRAME_CHECKPOINT_MIN_FREE_BYTES` | automatic | Minimum free bytes required before a save. The automatic floor is the greater of 1 GiB and three times the latest saved state size; before the first save it uses three times a conservative process-memory estimate. Set an integer byte count to override it, or `0` to disable the check. |

Checkpoint restore applies to compatible runs with and without the shell; runs with hooks, per-step models or widened edit scope resume by replay.
On a scripted 120-request run, the 121 saves paused the engine 0.10 s each (median; 0.14 s at the 95th
percentile), 13.4 s in total. Each checkpoint's state was 22.6 MB, the checkpoint folder peaked at 236 MB
with two kept, and the run folder peaked at 323 MB versus 80 MB with checkpoints off. A save that fails,
for example on a full disk, is recorded and the run continues with unchanged requests.
Below the free-space floor, the engine skips checkpoint capture and records one low-disk event per episode;
it resumes saving when space recovers. The check cannot reserve disk space, so a concurrent writer can still
fill the disk during a save. The run continues if the free-space check itself fails.
In the measured resume runs, state files were 3-21 MB each, checkpoint
directories were 3-53 MB, and the checkpoint root reached about 175 MB with the default retention.
On a larger repository, earlier pre-compression measurements found 430-460 MB of engine state per checkpoint and
about 1.1 GB with two kept, briefly about 1.7 GB during a save. These are historical figures, not a current size promise; new state files use zlib level 1 (see [run storage](docs/guide/storage.md)). Set `STATEFRAME_CHECKPOINT=off`
to avoid that checkpoint disk cost and use full replay on resume. When a run finishes for good, StateFrame removes its
checkpoints; `--keep-checkpoints` (or `STATEFRAME_KEEP_CHECKPOINTS=1`) keeps them.
Checkpoints are signed with a per-install key in `~/.stateframe/checkpoint.key` (a private file); a checkpoint
that was edited, copied from another machine, or written by another engine build is never loaded.
StateFrame creates `~/.stateframe` with mode 0700 and the key with mode 0600 whatever your umask is, and
tightens its own folder or key if they are too open. If checkpoints are off for a run for any reason, it
prints one warning line saying why.

Precedence: an environment variable wins over a profile setting, which wins over the default. An engine
without checkpoint support ignores these settings and resume replays.

## Token counting

| Variable | Default | Meaning |
|---|---|---|
| `LLAMA_CPP_TOKENIZE_URL` | the model endpoint | Base URL of a llama.cpp server whose `/tokenize` the engine uses to count prompt tokens. Point it at a server on the same machine as `stateframe` when the model endpoint is remote, so each count skips a network round trip. It must serve the same model (same tokenizer). |

Check it before a run: send the same text to `/tokenize` on both servers and compare the token ids; they must be identical (QUICKSTART.md has the commands). Measured: a count took about 0.65 s against a remote server reached over an SSH tunnel and about 0.08 s against a tokenizer on the same machine.

## Requirements

- macOS on Apple silicon (sandbox-exec, built in) or Linux x86_64 (tested on Ubuntu 22.04; needs bubblewrap: `sudo apt install bubblewrap`). Python 3.11+. Running inside a container is opt-in and for trusted repositories only; see [Running inside a container](docs/guide/container.md).
- Free disk: a few GB per long run. Measured on a large repository: a run directory uses about 3 MB per request (about 550-750 MB for a 209-request run), plus checkpoints saved by default while the run is live (see Checkpoint settings).
- Python 3.11 or newer, with `venv` and `ensurepip`. Python 3.14.1 is not supported: a required dependency (networkx 3.6.1) excludes that one release; any other 3.14.x works.
- A local OpenAI-compatible chat server with tool calling, configured with a context slot of 65,536 tokens. Size the server's cache RAM to your machine; to use a different slot size, see [Context size](docs/guide/running.md#context-size). These are the sizes we built and measured with: a single 48 GB GPU (RTX A6000 class) running Qwen3.6-35B-A3B, a mixture-of-experts model (35B total, about 3B active per token), 4-bit UD-Q4_K_XL, under llama.cpp, with one server sharing a 262,144-token cache across 4 slots (`-np 4 -c 262144 --kv-unified`), so 65,536 tokens per run. A stock 24 GB card was not tested. They are the defaults; both can be changed for bigger or smaller servers (see [Context size](docs/guide/running.md#context-size)). Many runs can share one server: a request that is still waiting for a free slot keeps its place in the server's queue as long as the server answers its health check. A request has no time limit unless you set one (`STATEFRAME_PER_REQUEST_TIMEOUT_S`); a response that sends no bytes for 300 seconds is treated as stalled. The engine sets no queue wait limit of its own; the run's own deadline still applies. To cap the wait, set `STATEFRAME_QUEUE_WAIT_MAX_S`. A server that stops answering its health check is still caught by the 90-second liveness probe. The run prints one warning when a request waited in the queue. An upload that stops moving for `STATEFRAME_SEND_STALL_S` (default 90 s) is retried on a fresh connection instead of waiting on a connection that has stopped.
- A model that handles tool calls well. The results above were measured with Qwen3.6-35B-A3B, a mixture-of-experts model (35B total, about 3B active per token), 4-bit UD-Q4_K_XL, under llama.cpp on a single 48 GB GPU (RTX A6000 class); other models and smaller GPUs are untested.

## Configuration

Run `stateframe config init` to create a commented user configuration at
`~/.config/stateframe/config.toml`. To create a project configuration, run
`stateframe config init --path stateframe.toml` from your project directory.
Uncomment only the section headings and settings you want to change.
`config show` lists effective values and their sources, `config diff` shows
changes from built-in defaults, and `config explain KEY` describes a setting.
Use `config check FILE` to validate a file and `config update` to refresh the
reference comments while preserving your lines. See the
[configuration guide](docs/guide/configuration.md) and the
[commented example](examples/stateframe.toml).

- `--endpoint` and `--model` (or `STATEFRAME_ENDPOINT` and `STATEFRAME_MODEL`) choose the server and model. Only loopback addresses are allowed by default; a remote endpoint needs `STATEFRAME_ALLOW_REMOTE_ENDPOINT=1` and prints a warning that your code will leave the machine. An endpoint gets plain OpenAI Chat Completions requests unless its `/props` or a populated, typed `/slots` response proves it is llama.cpp, or you select that dialect explicitly. Features that need llama.cpp stop with a named error when proof is missing; the first run line says which mode was chosen and why. Hosted endpoints without exact token counts can have an oversized request refitted and retried once after a recognized context-limit error. See [Hosted and OpenAI-compatible endpoints](docs/guide/running.md#hosted-and-openai-compatible-endpoints).
- Optional per-step models: send reading to a small local model and edits to a stronger one, each with its own endpoint, sampling and cost rates. With no route settings every request goes to the one model above, unchanged. Shell commands run on whichever role's model asked for them, including commands that write files (`--shell read-only` prevents that). A routed run resumes by replay, never from a checkpoint, and when a run resumed more than once cannot prove its in-flight request was checked it resumes by full replay without that check and says so. Run `stateframe config init --routes` for a commented routing example. See [Per-step models](docs/guide/running.md#per-step-models).
- StateFrame runs your checks before, during and after the fix. With no command, it uses pytest when conventionally named Python test modules (`test_*.py` or `*_test.py`) are present; other files under `tests/` remain test resources but do not select pytest by themselves. If no such Python test modules exist, it chooses an existing build or type check from Python project metadata, `package.json` scripts, `go.mod`, `Cargo.toml`, or a Makefile `check` or `build` target. If none exists, the agent may write a Python check that fails on the original and passes on the candidate; otherwise the result says `unverified: review the diff`. Pass an explicit `--check-cmd 'npm run build'` for a non-test check, or `--test-cmd 'node --test'`, `--test-cmd 'go test ./...'`, `--test-cmd 'cargo test'`, `--test-cmd 'make test'` or `--test-cmd 'sh scripts/check.sh'` for tests. In a repository without discovered test files, `--test-cmd` is labeled as a check command. Exit 0 passes; any other exit, a missing command or a timeout does not. Bounded failure output reaches the agent. Checks run in the existing sandbox.
- StateFrame detects pytest commands automatically. Use `--runner-kind pytest` or `--runner-kind generic` when a wrapper hides the actual runner. Pytest keeps per-test selectors. Generic commands have one whole-command result; `--check PATH` on a generic run adds an existing check file to the protected set.
- `--test-cmd "python -m pytest -q tests"` checks the `tests` directory.
- Command output shows your project folder as `.`, so a path in it works in the next command.
- If a selected test stops, a pass from another test in the same group covers only the test that finished.
- Use `go test -v ./...` when you need named passing tests in the result. Plain `go test ./...` reports package success but is labeled `verified by check command` when the candidate changed files; with no changed files, a passing check is labeled `no files changed; existing check passes`. Go and Rust command paths are implemented, but their toolchains are not exercised on this project's automated gates.
- `--protect-tests off` is the default: test files are editable and every changed test is listed separately in the result. Possible weakening is flagged by test name and file using Python syntax analysis or a line heuristic for other languages. `--protect-tests task` locks tests named by the command or selectors and tests failing at the start; if StateFrame cannot identify them, it locks all discovered tests. `--protect-tests all` locks every pre-existing test file and restores unauthorized shell edits, as in 0.2. For generic runs, test discovery covers Python `test_*.py`, `*_test.py`, `conftest.py`; JavaScript and TypeScript `*.test.*`, `*.spec.*`, `tests/`, `test/`, `__tests__/`; Go `*_test.go`; Rust `tests/`; shell `test*.sh` and `check*.sh`. In `all` mode, common check configuration files and the script that `--test-cmd` runs are also protected, and the start output warns when that script cannot be identified ([details](docs/guide/running.md#which-check-files-are-locked)). Add project-specific patterns with repeatable `--protected-test-glob 'specs/**'`.
- With an explicit `--protect-tests task` or `off` selection, a run can report a judging test as wrong with its path, name, assertion, explanation and observed behavior. Generic runners also offer this ending with explicit `all`. The run stops with `stopped: test reported wrong, see evidence` and makes no verification claim. Omitting the new flags retains the 0.2.6 request schema.
- The engine runs with StateFrame's Python. For pytest, StateFrame first checks the repository's `.venv/`, `venv/` and `env/`. If it finds none, it looks for `python3` and then `python` on PATH, skipping its own virtual environment. Use `--test-python PATH` to select the interpreter with pytest and your project dependencies. Generic commands do not need pytest installed. `--python` sets the engine interpreter and the interpreter used for Python checks.
- `--apply-changes` (also `--in-place`) applies verified work to the repository. This includes the last passing snapshot at an eligible early stop if the same files pass final checks and the repository still matches. **A run can change files and exit with status 1.** Use `--on-incomplete review` to apply completed submissions only. A run that [stops because it stopped making progress](docs/guide/running.md#applying-checked-work-after-a-no-progress-stop) can also apply checked work when it uses pytest and every original test passes unchanged. Without write permission, results stay in the run directory. See [delivery and review](docs/guide/running.md) and check `apply-receipt.json` for the applied paths.
- In runs with [submission coverage](docs/guide/running.md#closing-check-requirement-recheck), an explicit file edit can still be reported as missing when the same sentence asks for a separate Python behavior change. Both targets need permission to edit and must be in files the run can deliver. The behavior also needs a unique Python definition in a different file. Check the named file in the diff and verify the behavior with a project test.
- If a partial result changes an input that a visible pytest check [pins to its original contents](docs/guide/running.md#inputs-used-by-visible-checks), StateFrame keeps the result for review. A mutation write grant alone cannot authorize that change.
- A new empty file such as `py.typed` can affect how a package works. The review diff includes a Git file header for [supported empty files](docs/guide/running.md#reviewing-python-edits-and-empty-files).
- When a change includes a carriage return inside a line, use the saved `final.diff` file to transfer it. Copying a preview from the terminal can change line endings.
- Run `stateframe inspect <run-dir>` to see the recorded check outcome. If verification is incomplete, review the saved work and any omitted checks before applying it.
- Check `non_text_files` before treating an empty repository search as proof that a setting is missing. The count tells you how many files the text search skipped.
- If a literal edit matches more than once, include a nearby line that identifies the intended position. Overlapping matches count too.
- Review `final.diff` in the run directory before applying changes. StateFrame keeps verification-only witness files out of the selected candidate when their recorded origin and contents match. Project test edits follow the existing delivery rules. A fallback checkpoint that verifies a return to the starting files after an edit produces an empty patch. Witness failure records preserve the reached source through verified frozen Python library frames.
- `--hooks FILE` adds a trusted hook definition file to `run` or `chat`; it can be repeated. A project file at `.stateframe/hooks.json` runs only after you trust its exact contents with `stateframe hooks trust --repo PATH`. Use `--no-project-hooks` to skip that file for one run. See [Hooks](docs/guide/hooks.md).
- There is no time limit by default. Stop any run with Ctrl-C, or pass `--timeout <seconds>`.
- There is no step limit by default. `--max-turns N` stops a run after N model turns.
- `STATEFRAME_EVICTFIX=on` (opt-in, off by default) keeps more recent reads in the frame instead of evicting them. It is slower on long runs in this release, and we have not measured an edit gain from it. `legacy` (or `off`) is the default.
- In a profile's switch map, `STATEFRAME_CODE_BOOKMARKS` is on by default; setting it off restores the 0.2.1 behavior byte for byte. Set it in a profile, not as shell variables; see [Profiles and switches](docs/guide/running.md#profiles-and-switches).
- `STATEFRAME_MICROGRAPH=on` is experimental and off by default. When on, the engine keeps a small, deterministic graph of facts taken from its own tool receipts (files, failing tests, error locations) and uses it to track which hypotheses about the bug have been checked; the model's free text is never parsed into it. We make no quality claims for it yet. `off` is the default; any other value is refused at start.

## Real repositories

In a repository with more than 200 source files, say which files the change may touch: `--target` names the starting file and each `--edit` adds another editable file. The whole repository stays available as read-only context. Without them, StateFrame chooses up to 12 files from paths named by the task and imports from up to 8 selected checks; with more than 8 selected checks, only task-named paths steer the scope. Root-level filenames count. It prints the list and stops to request `--target`/`--edit` if ordinary inference finds no match to an existing product file. An edit to an existing file outside that set is refused before anything is written, and the model is told which flag would allow it (`--edit PATH`, or `--edit-scope widen`). When you opt into widening, the next request shows newly admitted files. StateFrame keeps the original scope record intact so it can verify the change.

Files are ranked by relevance, so a giant generated file does not displace a small one the task names or the checks import. When the editable files plus your public checks are too big to send whole, the most relevant files stay in the request in full and the others, test files included, are listed with their size to read on demand. Your task text always comes first. Small files that you name or that the run has changed come next: a long reply to the model's latest read is shortened to make room for them. Very large loaded skills can still leave room only for listing such a file. Other files do not push that reply out. The run stops with `scoped_required_unfit` only when the request does not fit even with every source file left out. Long pytest selections are passed through a file so very large check lists do not overflow the command line. Private paths (grader, hidden, secrets and similar names) stay private at any depth, while `build`, `dist`, `reports` and `coverage` are only private at the top level. A run that makes no product change and turns no check newly red for 40 main requests (`STATEFRAME_PLATEAU_STOP_WINDOW`) stops as `STALLED` and ships the live workspace; `STATEFRAME_PLATEAU_STOP=off` disables that. The run journal records what was chosen in a `scoped_required_selected` event and why a run stopped in `plateau_stop`.

```bash
stateframe run --profile r2hc3 --repo ~/code/shop --task "Discounts above 50% are rejected; allow up to 100%." \
  --target shop/pricing.py --edit shop/checkout.py --check tests/test_pricing.py
```

## Tasks whose output is files

StateFrame handles file-based tasks whose check can inspect the output. The output does not have to be code: a report, a JSON or CSV summary, or documents in a folder all work the same way, as long as a test command can check them. On the build just before this release, 11 of 11 short live runs of report, data-file and plan-document tasks passed their acceptance tests (see "Why StateFrame"); one file-creation demo also passes (`examples/tiny_site`). `examples/brief_to_report` shows the pytest recipe for a written report: the agent reads `input/brief.md` and `input/tickets.csv` and writes `report/summary.json` and `report/report.md`. `tests/test_report.py` recomputes every number from the CSV and checks the headings.

If a task has no configured or discoverable check, the shipped profiles can verify concrete requirements from the request. For example, name the output path and quote a literal it must contain. The run summary lists each item in `acceptance`, and the run directory contains `acceptance.jsonl`. Subjective requirements can receive a separate model self-review.

Self-review uses the run's existing turn budget. If the model finishes on its last turn, StateFrame records any outstanding review items and lets submission proceed.

When the task declares a new output, StateFrame can bind an existing public input file and its revision as evidence. Permission to write the output does not grant permission to read it as evidence.

Recipe:

1. Put the inputs in the repository and say in the task which files to write.
2. Write the acceptance as a pytest file over the output files. Check what can be checked exactly: the files exist, the JSON has the right shape, every number matches a value recomputed from the input, and the required headings and labels are present. The test cannot judge how well the prose reads.
3. Run it with `--check tests/<your test file>.py`. The run fails before and passes after, as with code.

If the test environment can import StateFrame, `stateframe.checks` provides strict checks for these files: `schema_validity`, `closed_set_membership`, `citation_span_grounding` and `deterministic_recomputation`. Each returns a pass/fail receipt with evidence, and `checks.require(...)` turns a failing receipt into a test failure. These checks have not been measured as task acceptance on StateFrame runs yet.

## Repo map

The engine gives the model a short map of the repository's functions and classes. The default install adds individual MIT-licensed tree-sitter grammar packages. The engine has 17 parser entries backed by 16 packages: 12 code-language entries (Python, JavaScript, TypeScript, TSX, Go, Rust, Java, Ruby, PHP, C, C++ and C#) and five structured-file entries (HTML, CSS, JSON, TOML and YAML). TypeScript and TSX share a package. Other languages fall back to a simpler text scan. `./install.sh --no-repomap` skips the grammar packages.

## Known limitations

See [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

## License

StateFrame is licensed under the GNU Affero General Public License v3.0 only (AGPL-3.0-only), or under a separate commercial license from Farside Research LLC (see COMMERCIAL-LICENSE.md). Third-party dependencies keep their own licenses; see THIRD_PARTY_LICENSES.md.

If you modify StateFrame and let others use it over a network, the AGPL requires offering them its source; a commercial license is the alternative.

We do not grant other licenses (for example MIT) over email, for any of this code, including for code indexes, search hubs or training sets. If you need different terms, see COMMERCIAL-LICENSE.md or write to us.

## Contributing

We'd genuinely love your help. Bug reports, small fixes, docs, new benchmarks, or a wild idea about how agents should keep state: all welcome. Open an issue or a pull request and we'll take a look. First-time contributors are very welcome too.

Code contributions need a one-time CLA signature (it takes a minute, and you keep your copyright). Details are in [CONTRIBUTING.md](CONTRIBUTING.md).

Originally created by [Michael Arida](https://www.linkedin.com/in/michael-arida/).
