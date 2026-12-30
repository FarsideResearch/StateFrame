# StateFrame: orientation for AI coding assistants and new developers

StateFrame is an Open Agent Engine for local OpenAI-compatible model servers, built and measured on software engineering work. Each request is rebuilt from the system instructions, tool definitions, task, typed state frame and newest exchange. The default profile starts with a 28,512-token prompt budget on a 65,536-token server slot. See [endpoint sizing](docs/guide/running.md) for the capacity rules.

## Repository map

| Path | What it is |
|---|---|
| `src/stateframe/` | The product package: CLI, run driver, working copy, resume, inspect, chat. Standard library only. |
| `src/stateframe/engine/` | The engine. It builds and qualifies every request, runs the tools, keeps the typed state and decides when a task is done. It runs in its own child process. Shell effects are reconciled with 16 MiB per-file, 256 MiB aggregate and 20,000-entry bounds. |
| `src/stateframe/profiles/` | Switch profiles: the engine settings a run uses (the one JSON file shipped there is the default). |
| `examples/` | Small tasks with tests, plus scripted model responses for offline demos. |
| `install.sh`, `wheelhouse/` | One-command install with pinned, hash-checked dependencies. |
| `docs/guide/` | The guide: concepts, request lifecycle, code map, running, agent tools, extending, troubleshooting, design rationale. |

## Install, run, test

```bash
./install.sh                                   # macOS arm64 or Linux x86_64 (bubblewrap); Python 3.11+ (not 3.14.1)
export STATEFRAME_ENDPOINT=http://127.0.0.1:8080/v1
export STATEFRAME_MODEL=my-local-model
stateframe run --repo examples/discount_bug --task "Fix the pricing code so the tests pass."
stateframe inspect <run-dir> --send 2 --frame   # the exact frame the model saw
```

The installer puts StateFrame in `~/.stateframe/venv` and, if the name is free, links `~/.local/bin/stateframe` to it. `./install.sh --offline` installs from the bundled wheels only; it skips the optional schema-validation and repo-map extras, which the install summary reports as OFF.

No model server? Start `python -m stateframe.scripted_endpoint --script examples/discount_bug.script.json --port 0` in the background; it prints a URL that answers with recorded tool calls (the example scripts also answer `/tokenize`); run with `--endpoint <that URL> --model scripted` (the URL already ends in `/v1`) to exercise the whole pipeline offline.

Add `--instructions` to let a run read your repository's own `AGENTS.md` (else `CLAUDE.md`) as untrusted project instructions; `--instructions=FILE` picks a file. It is off by default.

Your repository's tests run with your project's Python (`.venv/`, `venv/`, `env/`, else `python3` on PATH); `--test-python PATH` overrides it.

`--test-cmd` accepts pytest or a whole-command check such as `node --test`, `go test -v ./...`, `cargo test`, or a shell script. `--check-cmd` declares a non-test check. When a repository has no tests, a declared build or type check or an agent-written check can verify the result; without evidence, the result is `unverified: review the diff`. Use `--protect-tests off` (default) to report editable test changes, `task` to lock judging tests, or `all` to lock every pre-existing test. `task` and `all` also lock the script the command runs; a start warning says when it could not be identified. Selecting protection explicitly advertises structured wrong-test evidence when supported; omitting new flags keeps 0.2.6 request bytes. Plain `go test` needs `-v` for named passing tests. Go and Rust toolchains are not exercised on this project's automated gates.

The shipped product profile uses the composed loop; lean mode is not supported by that profile. The plain loop allows foreground shell but refuses Git, web, custom tools and background jobs. Command replies shrink to the measured request budget, with omitted byte counts and the full taped observation retained within collector limits. Executable-bit effects are refused and restored because the sealed candidate does not transport them.

Checkpoint rule: snapshot task and typed frame state generically, but keep replay controllers and other new-attempt process controls out of the old run's restored state. Checkpoints are on by default after restored request parity and effect-replay authority were verified; preserve those checks when changing restore behavior. Resume across releases uses a run capsule (`run_capsule.py`, `run_continuation.py`, `engine/kernel_run_capsule.py`): plain data read from the step captures, never engine state. Keep reading the capture layout of released versions, and refuse with a named reason what a capsule cannot carry.

Per-step models (`--route ROLE.FIELD=VALUE`, a routes file, or `stateframe config init` for a commented example) send each request role (`read`, `plan`, `edit`, `finish`, `decide2`, `unit`) to its own endpoint and model. With no route settings request bytes match a release without routing. Edits and done replies from another role's model are discarded unrun and re-asked of the `edit` or `finish` model; `shell` calls are not escalated and run on whichever role asked, including ones that write. Routed runs resume by replay, never from a checkpoint; a run resumed more than once that cannot prove its in-flight request was checked resumes by full replay without that check and says so. Routing lives in `src/stateframe/routes.py` and `src/stateframe/engine/kernel_frame_routes.py`; see [Per-step models](docs/guide/running.md#per-step-models).

Lifecycle hooks (`--hooks FILE`, or a digest-trusted `.stateframe/hooks.json`) run in the sandbox at six run boundaries and are replayed from `hook-tape.jsonl` on resume. With no hook source enabled the child never imports the hook modules, so request bytes match a release without hooks; `tests/test_hook_wiring_parity.py` checks this against an untouched checkout of the immediate base (`SF_TEST_BASELINE_IMMEDIATE` names one; otherwise `tests/tools/pinned_tree.py` builds a `git archive` tree of the merge base).

## Where to go next

- [ARCHITECTURE.md](ARCHITECTURE.md): diagrams of the request lifecycle, the frame, completion, resume, history and the code map.
- [Concepts](docs/guide/concepts.md): the typed state frame, requests, receipts, checkpoints, disk-backed history.
- [How a request is built](docs/guide/request-lifecycle.md), end to end.
- [Code map](docs/guide/code-map.md): which module owns what.
- [Running](docs/guide/running.md): CLI, profiles, flags, test interpreter, resume, determinism scope.
- [Agent tools](docs/guide/tools.md): command, job, file, Git, web and custom tool contracts and safety.
- [Hooks](docs/guide/hooks.md): lifecycle events, configuration, project trust, sandbox and replay behavior.
- [Extending](docs/guide/extending.md): tools, profiles, tests.
- [Troubleshooting](docs/guide/troubleshooting.md): common errors and what they mean.
- [Design rationale](docs/guide/design.md): why it is built this way.
- Limits: [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md). License: AGPL-3.0-only or commercial ([COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md)); contributions need the [CLA](CLA.md).
