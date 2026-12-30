# How StateFrame works

StateFrame runs coding tasks against a local OpenAI-compatible chat server. It never resends the chat history. Instead, every request is rebuilt from the task's current state.

## Request lifecycle

```mermaid
flowchart LR
    T[Task and repository] --> A[Assemble typed state frame]
    A --> F[Fit to 33,344-token budget]
    F --> Q[Qualify: complete, in budget, allowed endpoint]
    Q --> M[Model server]
    M --> C[Tool call]
    C --> H[Host admits and runs it under a tool capability]
    H --> R[Receipts and ledger updated]
    R --> A
    M --> D[done]
    D --> V[Engine checks the result]
```

Every turn starts from the engine's typed state, not from a transcript. The engine assembles the frame, fits it to the budget, qualifies the request and sends exactly one sealed body. Shell, job and custom-command reply delivery shrinks against a measurement of the complete request, with omitted byte counts; the original taped observation remains on disk within collector limits. The model answers with a tool call; the host checks its capability and runs it under the selected filesystem and network policy. Authorized file effects become receipts. Jobs appear as a bounded frame section. When the model calls `done`, the engine checks the result instead of taking the model's word for it. See [Agent tools](docs/guide/tools.md).

## What a request contains

```mermaid
flowchart TB
    subgraph Request
      S[System instructions]
      TL[Tool definitions]
      TK[Task]
      subgraph Frame[Typed state frame]
        CK[Current check results]
        FL[Files and code in play]
        AC[What recent actions did]
        OW[What is still owed]
      end
      NE[Newest exchange]
    end
    Frame --> P{Over budget?}
    P -->|yes| TR[Trim lower-priority detail; keep the read ledger]
    P -->|no| SND[Send]
    TR --> SND
```

Each request has five parts: the system instructions, the tool definitions, the task, a typed state frame and the newest exchange (the model's last action and its result). The frame is a set of named sections carrying what the task needs right now. To stay inside the budget the engine trims lower-priority detail and can shorten opaque execution output in the newest exchange; it never summarizes away the authoritative state and always keeps a ledger of what was read. If a task cannot fit what it needs, the engine stops with a clear reason instead of sending a broken request. Older turns stay in the run's records, where `stateframe inspect` shows them.

The model server needs a context slot of 65,536 tokens. These sizes (the 33,344-token budget and the 65,536-token slot) are the ones this release is built and measured with, and both can be changed (see docs/guide/running.md, Context size). Only loopback endpoints are allowed by default; a remote endpoint needs an explicit override and prints a warning, because your source code would leave the machine. A loopback address can still forward elsewhere, so a local address alone does not prove the server is local.

## Completion: who decides a task is done

```mermaid
flowchart LR
    B[Before: your checks on the copy] --> W[Engine works on the copy]
    W --> D[Model calls done]
    D --> E[Engine runs the required checks]
    E -->|fail| W
    E -->|pass| K[Candidate stored]
    K --> A[After: your checks again on the candidate]
    A --> O[Outcome and diff]
    O -->|in-place and passing| I[Applied to your repository]
    P[Test edit policy] -. applies to selected test files .-> W
```

The model can say it is done; the engine decides. A candidate is stored only after the engine's checks pass, and StateFrame runs your checks again on the stored result before it reports an outcome. The run's `--protect-tests` setting controls which test files the agent may edit: `all` protects every test, `task` protects the checks selected for the run, and `off` disables test-specific protection. The shipped profile uses `off`. StateFrame writes to your repository only after checks pass and you authorize writes with `--apply-changes`, `--in-place` or `apply_changes = true` under `[editing]` in your user configuration. This permission includes checked work at an eligible incomplete stop unless you select `--on-incomplete review`. The run records this decision at startup and preserves it on resume. Your tests run with your project's Python (`--test-python`, the repository's virtual environment, or `python3` on PATH).

## Checkpoints and resume

```mermaid
flowchart TB
    RUN[Run in progress] -->|eligible step after a new model send| CP[Signed checkpoint]
    RUN -->|every request| REC[Recorded request bytes and responses]
    X[Stopped: Ctrl-C, kill -9, crash, lost server] --> RS[stateframe resume]
    RS --> REL{Same release, and no raised limit after file changes?}
    REL -->|yes| LIM{Step-limit rules allow resume?}
    REL -->|no| CAP[New run: restore files of the last saved step]
    LIM -->|unchanged and resumable| EL{Checkpoint restore eligible?}
    LIM -->|changed: larger or 0 after budget or incomplete outcome| NEW[Start a fresh live attempt at request 1]
    LIM -->|otherwise| REF[Refuse resume]
    EL -->|yes| L{Newest checkpoint usable?}
    EL -->|no: replay| FULL[Full replay of recorded responses]
    L -->|yes| LD[Restore engine state]
    LD --> RP[Replay recorded tail and verify rebuilt request]
    L -->|no| FULL
    RP --> CHK{Rebuilt request matches after replay normalization?}
    FULL --> CHK
    CHK -->|yes: response recorded| REP[Use recorded response]
    REP --> CHK
    CHK -->|yes: request unanswered| LIVE[Send request live]
    CHK -->|no| MODE{Checkpoint replay?}
    MODE -->|yes| FULL
    MODE -->|no: completed request or route/identity refusal| REF
    MODE -->|no: unanswered request; route matches if present; no identity| DIV[Record mismatch and send live]
```

Every request and response is recorded. The shipped profile enables checkpoint saves. At an eligible step boundary, the engine attempts a signed save after a new model send; the default cadence is one send, and a busy writer may skip a boundary. Save failures do not stop the run. It keeps up to the newest two checkpoints by default and removes them after a completed run unless retention is requested with `--keep-checkpoints` or the equivalent setting. If checkpoint support is unavailable or disabled, resume replays.

Resume restores a checkpoint only when the recorded endpoint, model and step limit still match and no per-step routing, hooks or edit-scope widening are configured. Only a budget or incomplete outcome can resume with a changed step limit, and then only with a larger limit or 0 (no limit); that starts a fresh live attempt at request 1 when no file changed, and otherwise continues from the changed files as described below. Other changed limits are refused. Shell-enabled runs can restore checkpoints too; tool operations after the saved point are reconciled through the recorded tool tape. File deletions and moves follow the edit replay path. After restore, recorded exchanges since the checkpoint and the first rebuilt request are checked after replay normalization. Replay normalizes the remaining-time countdown to its recorded value. For an explicitly requested model-name swap, replay may substitute only the leading top-level `model` value. A missing, damaged, foreign or unfaithful checkpoint falls back to full replay, which uses the same request comparison. Full replay refuses a mismatch in a completed request. A mismatch in the unanswered in-flight request is recorded and sent live only if its recorded route matches, when present, and no endpoint identity is attached. Tool-tape or external-effect state can still refuse resume; use `--replay-external` when an external effect requires it.

Checkpoints and replay are tied to one engine build. When the installed release differs, `run_capsule.py` reads the newest step capture under `worker/candidates/` and `run_continuation.py` starts a new run at `<run-dir>-continued`. The engine fixes its test, witness and diff baselines on the original starting files first, then `kernel_run_capsule.py` writes the saved files, so the final diff covers the whole task and every check runs again. The capsule is derived at resume and holds only plain data: changed files, deletions, turns used and a short session note. No engine state or code from the old release is loaded.

## History on disk and identical requests

```mermaid
flowchart LR
    ENG[Engine process] -->|appends| HIST[Run history files in the run directory]
    HIST -->|reads back what it needs| ENG
    OUT[Test and tool output] --> NORM[Normalize durations, addresses, run paths]
    NORM --> FR[Frame]
    OUT -->|raw| J[Run journal]
    IDS[Request, receipt and check ids from run inputs] --> FR
```

Run history lives in the run directory on disk, not in process memory, and the engine reads back what it needs; this is always on and the run directory grows with the run. Request ids come from the run's inputs instead of random values, and volatile test and tool output is normalized before the model sees it, with the raw output kept in the run journal. Identical inputs give identical requests on the measured workload apart from three clock fields and an edit-receipt ID; see KNOWN_LIMITATIONS.md for exactly what can still differ.

## Code map

```mermaid
flowchart TB
    CLI[cli.py: run, resume, inspect, chat] --> RUNNER[runner.py: one run]
    RUNNER --> WC[workcopy.py: safe copy]
    RUNNER --> TI[test_interpreter.py: your tests' Python]
    RUNNER --> OC[outer_checks.py: before and after checks]
    RUNNER --> HH[hook_host.py: trust and runner lifecycle events]
    RUNNER --> CH[_child.py: engine process]
    CH --> LOOP[engine probes/react_repair.py: agent loop and tools]
    LOOP --> RT[engine kernel_stateframe_runtime.py: build, fit, qualify]
    RT --> FRM[engine kernel_frame_*: frame sections and budget]
    LOOP --> EX[engine kernel_exec_session.py: supervised tool execution]
    EX --> CAP[engine kernel_exec_capability.py: filesystem, network and limits]
    LOOP --> EFF[engine kernel_effects.py: reconcile workspace effects]
    RT --> BUD[engine kernel_execution_reply_budget.py: fit execution replies]
    LOOP --> TAPE[engine kernel_tool_tape.py: replay classes]
    LOOP --> CKP[engine kernel_checkpoint.py: checkpoints]
    CH --> HW[engine kernel_hook_wiring.py: child hook boundaries]
    HW --> HK[engine kernel_hooks.py: definitions and request panel]
    HW --> HE[engine kernel_hook_exec.py: sandbox, effects and replay]
    HE --> HD[engine kernel_hook_driver.py: bounded process streams]
    RUNNER --> RES[resume.py and replay_tape.py]
    CLI --> INS[inspect_run.py]
```

The product package (`src/stateframe/`) is standard library only and owns the command line, the run directory, the working copy and the checks around a run. The engine (`src/stateframe/engine/`) runs in its own child process and owns everything about a request: the agent loop and tools, building and fitting the frame, sandboxed execution and checkpoints. [docs/guide/code-map.md](docs/guide/code-map.md) lists each module.

## Parallel subframes

```mermaid
flowchart LR
    P[Parent parallel call] --> A[Admit contracts and dependency DAG]
    A --> R[Project ready subframe inputs]
    R --> W[Fresh engine child]
    W --> S[Seal proposal]
    S --> V[Validate scope, contracts, and checks]
    V --> D[Durable DECIDED transaction]
    D --> M[Materialize every file]
    M --> U[Publish receipt into parent state]
    U -->|producer committed| R
    U -->|all work complete| F[Final parent verification]
    X[Resume] -->|complete or replay transaction| D
```

The parent stays blocked in one `parallel` tool step while the host supervises separate engine children. Each child
gets a compiled frame and its own run directory; it never appends to the parent's journal. The host accepts only a
sealed proposal whose owned paths and before-digests match the current parent tree. The redo transaction is durable
before materialization, and the parent receives file-effect publication only after every file is in place. Dependents
start from the committed export projection. Replay and crash recovery use the same transaction publication path.
See [Subframes](docs/guide/subframes.md) for the contract, measured conditions, records, and limits.
## Lifecycle hooks

Hook configuration and project digest trust are resolved by the runner. Start and end events run in the host process through the same execution sandbox. Child events pass through one wiring module that records gate results, notes and scoped formatter changes. The typed `[USER HOOKS]` panel is optional request context; no hook modules are loaded in the child when no hook source is enabled. See [Lifecycle hooks](docs/guide/hooks.md) for the contract and limits.

## Safety

- **Your repository is not touched** unless you ask. In preview mode the result stays in the run directory. When you authorize writes, StateFrame applies a result only when its checks pass. New write-enabled runs include checked partial work unless you select `--on-incomplete review`. The original run records that choice so a configuration change cannot grant it on resume. The host records the write separately from task completion.
- **Test-file protection follows `--protect-tests`.** `all` protects every test file, `task` protects the checks selected for the run, and `off` disables test-specific protection. The shipped profile uses `off`. For generic commands, `check_scripts.py` finds the script that decides the result; `all` and `task` lock it, and a part of the command it cannot follow is reported at the start.
- **Commands run under a declared policy** (`sandbox-exec` on macOS, bubblewrap on Linux). Shell networking defaults to loopback; full network and host execution require explicit flags. Reconciliation has no limit on file size, entry count or total bytes; large files are read in blocks. Executable-bit changes are refused and restored. Host PATH discovery admits executables and their symlink and shebang chains without admitting whole parent directories. The [tool guide](docs/guide/tools.md) states the platform limits.
- **Repository-code diagnostics stay inside the execution sandbox.** Imports before the first request, post-edit imports, obligation checks and optional Git indexing use sandboxed execution. Git history `show` is rooted at a commit, so raw blob and tree IDs are refused.
- **The shipped profile uses the composed loop.** Lean mode is not supported by the product profile. The plain loop refuses Git, web and custom-tool settings and background jobs before execution.
- **Chat sessions** keep each attempt on a session copy, where `/diff` shows it, `/undo` drops it, and `/apply` applies it to your repository.

## License

StateFrame is licensed under the GNU Affero General Public License v3.0 only (AGPL-3.0-only), or under a separate commercial license from Farside Research LLC (see COMMERCIAL-LICENSE.md). Third-party dependencies keep their own licenses; see THIRD_PARTY_LICENSES.md.
