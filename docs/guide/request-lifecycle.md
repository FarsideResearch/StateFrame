# How a run and a request are built, end to end

Diagram: [ARCHITECTURE.md](../../ARCHITECTURE.md#request-lifecycle).

1. **`stateframe run`** (`stateframe/cli.py` -> `stateframe/runner.py`) checks the interpreter, probes the endpoint (the model must be served, the slot must hold 65,536 tokens), chooses the test interpreter, and creates the run directory (default `~/.stateframe/runs/<repo>-<time>`).
2. **Working copy.** `stateframe/workcopy.py` reflinks your repository into the run directory when supported and otherwise streams copies in 1 MiB blocks. Files over 1 MiB stay in the workspace and are hashed, but are left out of task text. StateFrame writes to your original repository only after checks pass and you authorize writes with `--apply-changes`, `--in-place` or `apply_changes = true` under `[editing]` in your user configuration. The default `on_incomplete` policy follows that permission. Choose `review` to apply completed submissions only.
3. **Task row.** `stateframe/task_row.py` turns the working copy and your task into the engine's task description: the files, the starting file hint, the check files.
4. **Before checks.** Your checks run once on the copy to record the starting point (`stateframe/outer_checks.py`, sandboxed, with your project's Python).
5. **Engine child.** `stateframe/_child.py` starts the engine in its own process with the run's spec (`spec.json`: profile switches, model, endpoint, limits).
6. **Each model turn**, inside the engine:
   - the engine builds the typed state frame from its current state (check results, files in play, recent action results, what is owed);
   - it fits frame, source and the newest execution reply into the 33,344-token budget, trimming lower-priority detail or execution output delivery if needed while retaining engine-owned status and effects;
   - it qualifies the request: complete, within budget, addressed to an allowed endpoint;
   - it sends a sealed request body and records its bytes under `wire/`; a recognized provider context-limit rejection can refit the request and retry once within the same deadline;
   - it admits the tool against the current menu and its host-issued capability, then runs commands in the configured sandbox and network mode;
   - when mutations are enabled, `mutate` runs a one-shot unit in its dedicated sandbox. The typed mutation frame and fixed tool schema are absent when the level is `off`. The host records the observation and any authorized effect through the mutation journal and tool tape;
   - for shell, job, Git, web and custom calls it records a tool-tape intent and completion for replay. Native file operations follow the edit replay path. Authorized workspace effects become receipts, invalidate stale reads and checks, and appear in the next frame. Executable-bit changes and other unauthorized effects are restored. Workspace hashing, capture, and restoration stream in 1 MiB chunks with no per-file, entry-count, or aggregate-byte cutoff; an operating-system error fails reconciliation rather than accepting a partial scan. Job state is snapshotted once for the request.
7. **Done.** When the model calls `done`, the engine checks the result and stores it as the final candidate.
8. **After checks.** StateFrame runs your checks again on the stored candidate, prints the diff and reports the outcome. With `--in-place`, a verified submission can update your repository. On an eligible early stop, the host can also apply the last passing snapshot after verifying its contents, the final checks and the original tree. The run still reports an incomplete outcome. Use `--on-incomplete review` to leave unfinished work in the run directory.
9. **Inspect.** `stateframe inspect <run-dir>` reads `wire/NNNN.request.json`, so what you see is what the model saw.

The tool schemas, bounded observations and job section all use the request's prompt budget. Shell, job and custom-command output delivery shrinks to the measured remaining room; the full taped observation stays in the run directory within collector limits. The shipped product profile uses the composed loop. The plain loop refuses Git, web, custom commands and background jobs before execution; lean mode is unsupported by the product profile. [Agent tools](tools.md) lists arguments, policies and replay classes.

When the parent calls `parallel`, that one tool step projects and launches bounded subframe engine runs. Their requests
are recorded in their own run directories. The parent validates and publishes each proposal through a durable
transaction before returning to its next request. See [Subframes](subframes.md) for the full contract and recovery
path.

## Ticket sentence spans

Ticket prose is split into sentence clauses after soft-wrapped lines are joined. Periods inside dotted names,
versions, paths, URLs, and common abbreviations stay within the clause; a terminal period keeps its matching
closing quote attached. Matched inline code does not expose its internal punctuation, while an unmatched backtick
is treated as ordinary text. Lists and fenced code remain atomic, and blank lines or Markdown hard breaks still
end a prose group. Returned offsets refer to Python character positions in the original ticket, including CRLF
input, so callers can preserve exact source spans while the displayed clause text is normalized.

The shipped profile enables sentence-derived clause and grounding content. Corrected boundaries can change
generated user messages in the current request context. Profiles that disable both grounding and post-green
clause extraction keep their existing request content.
