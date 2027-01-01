# Concepts

Diagrams for everything on this page: [ARCHITECTURE.md](../../ARCHITECTURE.md).

## Typed state frame instead of chat history

A chat agent resends the whole conversation every turn, so the prompt grows with the task. StateFrame does not. Each request carries:

1. the system instructions,
2. the tool definitions,
3. the task,
4. a **typed state frame**: named sections holding what the task needs right now (current check results, the files and code in play, what each recent action did, what is still owed),
5. the **newest exchange**: the model's last action and its result. If one reply held several calls, the output of the earlier ones is listed in the evidence block.

Older turns are not sent. Their content already lives in the typed state, and the full record stays in the run directory, where `stateframe inspect` shows it.

## What decides what goes in the frame

The engine, not the model. Before each send it fits the frame and the selected source code into the prompt budget (33,344 tokens by default, the size it was built and measured with; see [Context size](running.md#context-size)). When something has to give, it trims lower-priority detail; it never summarizes away the authoritative state, and it always keeps a ledger of what was read. Shell, job and custom-command reply delivery can shrink against a measurement of the complete request; the taped observation remains on disk within the command collector's output limit, and the delivered reply states omitted byte counts. If a task cannot fit what it needs, the engine stops with a clear reason instead of sending a broken request.

For multi-file tasks, current editable product source is offered before repeated-read and navigation bookkeeping. Every editable product path gets a coverage line showing which source ranges are in view and whether the file changed since its last read when that comparison is available. Small files of at most 60 lines and 2 KiB may be shown whole when the budget allows; larger repositories still use selected windows. When a current failing check has a usable source location, code bookmarks keep its test code and related product source in view.

## Receipts and ledgers

Every action the engine runs (a read, an edit, a test run) produces a host-recorded result. Facts the engine measured, such as which tests pass, which files were read and what is still owed, are handed to the model plainly in the frame. The model decides what to do; the engine owns the bookkeeping. The task ledger is schema-validated.

Shell and workspace-writing custom tools produce effect receipts for authorized file changes. These changes invalidate earlier reads and checks; forbidden effects are restored before the next request. Workspace files are hashed, captured, and restored in 1 MiB chunks without a per-file, entry-count, or aggregate-byte cutoff. Operating-system errors fail reconciliation instead of accepting incomplete scans. Executable-bit changes are refused and restored because the sealed result does not carry them. Large-file inspection and diff output is summarized with size and SHA-256. Job states and bounded new output appear in a sequenced `jobs` section. Opaque shell, Git and web output is not source-read or check evidence. See [Agent tools](tools.md).

Mutation unit output is also an untrusted observation. It cannot satisfy a test, check, completion requirement or done gate. A unit may propose an edit only under a separate write grant; the host validates and records the effect. See [Mutation units](mutations.md).

## Behavior is controlled by code

The engine owns the tool menu, the guards, the decision that a task is done, the test requirements and exactly what the model sees each turn. The model cannot step outside those rails. You change behavior the way you change software: with profiles and switches that are versioned and testable (see [running.md](running.md)). Many switches ship disabled by default; they are still part of the engine. The shipped product profile uses the composed loop; lean mode is unsupported, and the plain loop refuses Git, web, custom commands and background jobs before execution.

## Done means checked

The model can say it is done; the engine decides. A candidate is accepted only after the engine's checks pass, protected tests cannot be edited by the agent, and StateFrame runs your checks again on the stored result before reporting an outcome.

## Run history on disk

The run's history lives in the run directory on disk, not in process memory, and the engine reads back what it needs. This is always on. Disk use grows with the run; see Requirements in the README. Once a run finishes for good, its journals and preflight records are compressed and its checkpoints and run environment are removed; see [Run storage](storage.md).

## Checkpoints and resume

`stateframe resume <run-dir>` restores a signed checkpoint by default when one qualifies, verifies that the next request matches the recorded one byte for byte, and continues live. Checkpoint restore applies to compatible runs with and without the shell; runs with hooks, per-step models or widened edit scope resume by replay and never restore a checkpoint. If no checkpoint qualifies or the restore is unfaithful, it replays the recorded responses without new model calls. Set `STATEFRAME_CHECKPOINT=off` to skip checkpoint saves.

Checkpoints and replay both need the release that started the run. When another release is installed, or you raise the step limit of a run that changed files, resume starts a new run at `<run-dir>-continued` instead. The new run begins from the same starting files, restores the files of the last saved step, and gets a short note about what was already done. Its checks run again before anything counts as verified. The saved work is read from the step captures every run already writes, so runs from earlier releases work too and nothing extra is stored while a run is going. The stopped run is not changed. Resume names the reason when a run cannot continue this way; [Known limitations](../../KNOWN_LIMITATIONS.md#resuming-a-stopped-run) lists them.

When replay archives an earlier attempt, removing checkpoint payloads is best effort. An I/O failure prints one `checkpoint cleanup` diagnostic for the affected entry and resume continues; later entries are still compacted. A checkpoint whose state payload was partly removed is incomplete and cannot be selected for restore. Files left by a failed removal are not changed by that failure and can be removed by a later compaction attempt.

The tool tape records intent before execution and completion afterward for shell, job, Git, web and custom calls. Native file operations follow the existing edit replay path. Read-only observations are served from the tape. Reproducible taped local effects are repeated and compared with their recorded exit, workspace and environment state. Outside effects require `--replay-external`; an incomplete taped operation or mismatch refuses resume, including during checkpoint fallback. Running background jobs are not relaunched.

The parent-only `parallel` tool follows the same state rule: projected subframe proposals become authoritative only
when their validated transaction is published into the parent workspace. Resume can finish a durable transaction
or replay a completed one without provider calls. See [Subframes](subframes.md).

## Determinism

Wire-visible IDs are derived from the persisted run seed, step, identifying content and an ordinal for duplicate content at that step. Journal sequence, event IDs, random UUIDs and wall-clock values do not mint provider-visible IDs, so repeated runs with the same run seed send identical request bytes and preserve prompt-cache reuse. Volatile test and tool output (durations, memory addresses in tracebacks, run-directory paths) is normalized before the model sees it, with the raw output kept in the run journal. The model's own output is not deterministic. See KNOWN_LIMITATIONS.md.

## Why this matters

The README's "Why StateFrame" section lists the benefits, each marked measured or by design.
