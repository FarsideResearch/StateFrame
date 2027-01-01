# Quickstart

You need macOS on Apple silicon (with the built-in `sandbox-exec`) or Linux x86_64 (tested on Ubuntu 22.04; needs bubblewrap: `sudo apt install bubblewrap`), Python 3.11 or newer, free disk of a few GB per long run (the run directory holds history; finished-run cleanup removes checkpoints and the run environment, while `stateframe gc` previews older storage), and an OpenAI-compatible server with tool calling. The example below uses a local server. Hosted endpoints require explicit opt-in. For llama.cpp, each slot needs 65,536 tokens of context: `-c` is the total, so use `-c 65536` times your `--parallel` slot count (StateFrame refuses a server whose slots are smaller). With `--kv-unified`, `-c` is the total cache shared by all slots, and every slot reports that total, so StateFrame cannot confirm that the cache is large enough for concurrent runs: still use `-c 65536` times `--parallel` (for example `-np 4 -c 262144 --kv-unified`). Add `--ctx-checkpoints 32 -cms 256 -cram 0` for prompt caching (see [Prompt cache: recommended llama.cpp server settings](docs/guide/running.md#prompt-cache-recommended-llamacpp-server-settings) for why and the measured gain).

Your tests run with your project's Python, not StateFrame's: the repository's `.venv/`, `venv/` or `env/` if there is one, else `python3` on PATH. That interpreter needs your project's dependencies and pytest. Override it with `--test-python PATH`; StateFrame prints the one it chose at the start of each run.

If the sandbox cannot import pytest from the selected interpreter, the suite receipt reports `ENVIRONMENT_ERROR`. Use a project environment with pytest and its dependencies installed inside the environment. A path supplied through an external `.pth` file can be unavailable in the sandbox.

Install, then apply the PATH hint the installer prints:

```bash
./install.sh
```

Point StateFrame at your server, then run these from the unpacked package directory (it holds `examples/`):

```bash
export STATEFRAME_ENDPOINT=http://127.0.0.1:8080/v1
export STATEFRAME_MODEL=my-local-model
stateframe run --profile r2hc3 --repo examples/discount_bug --task "Discounts are charged wrong at checkout: a 25% discount on an 80.00 order should cost 60.00, and a 100% discount should be free. Fix the pricing code so the tests pass."
stateframe run --profile r2hc3 --repo examples/tiny_site --task "Build a small static shop site in site/: index.html with a header, a list of 3 product cards (name, price, button) and a footer; styles.css linked from index.html with a simple card layout; app.js linked from index.html that adds a click handler to each button showing the product name; plus products.json holding the 3 products, with app.js rendering the cards from it. Make tests/test_site.py pass."
stateframe inspect <run-dir> --send 2 --frame
stateframe chat --profile r2hc3 --repo path/to/your-repo
```

The server-visible action list grows as actions first appear, but each step still controls which actions can run. To restore per-step lists, set `STATEFRAME_STABLE_TOOL_HEAD=off` in the shell before starting StateFrame.

If StateFrame automatically selects `compileall`, the final build checks new Python modules too. Supply your own test command when you need to verify behavior. That command controls which files it checks.

When a generated check uses `asyncio.run`, look for its test result in the run summary. Review confirms that the check appears consistent with your request. Only running the test can show whether the code passes it. The summary also lists generated checks that still fail or were not run on the delivered files. With the hosted profile, a run can finish while some of them fail. A `done` while your project's checks fail is refused at first. If the model repeats it, the run can end, and it is reported as failed. A model writes the generated checks, so review them against your request. The [`finish_panel` setting](docs/guide/configuration.md) controls this.

After a rejected edit, a successful foreground shell command such as `cat shop/pricing.py` keeps its output in the latest tool reply. With a complete matching record and no changes to the workspace or the run's Python environment, the prior refusal still points to the rejected edit. A passing test result still requires a check.

Each run prints its run directory. Pass that path to `stateframe inspect` to review the final check status. For example, `UNVERIFIED` means the run did not establish that its saved work passed. Review `final.diff` and run the outstanding checks before applying it. When a check covers several test files, one failing file makes the result the model sees `FAIL`.

Stop a run with Ctrl-C, also while the model is answering, and continue it with `stateframe resume <run-dir>`. After an upgrade it continues in a new run at `<run-dir>-continued`, and the stopped run stays as it was.

With no endpoint flags, `stateframe run` uses the default `hosted` profile: export `DEEPINFRA_API_KEY` and go. To use a local server like the example above, add `--profile r2hc3`. For another hosted OpenAI-compatible endpoint, set `STATEFRAME_ALLOW_REMOTE_ENDPOINT=1`, choose its URL and model, and pass `--api-key-env` with the name of the variable holding your key. See [Hosted and OpenAI-compatible endpoints](docs/guide/running.md#hosted-and-openai-compatible-endpoints) for token counting and context-limit behavior.

Command output shows your project folder as `.`, so a path in it works in the next command.

For a pytest task that depends on a project document, name the file and the sections you want checked. For example, ask the hosted profile to “Handle blank rows as specified in Imports. Handle blank rows as specified in Exports. Follow `docs/format.md`.”
Before the first edit, the hosted request can include a quote's Markdown headings when StateFrame can locate the quote uniquely in one supported section.

For an optional closing check based on the task's own sentences, set `STATEFRAME_REQUIREMENT_RECHECK=on` in the shell before starting StateFrame. It is off by default. See [the running guide](docs/guide/running.md#closing-check-requirement-recheck) for when the check applies and its measured results.

Mutation helpers are optional and off by default. On Apple silicon, first [build the guest](docs/guide/mutations.md#apple-silicon-setup) from the matching source checkout. Linux uses the host sandbox. From the package directory, run the sandbox selftest, then ask the shipped `file_facts` helper to inspect a bundled file without granting network or write access. The helper also recognizes UTF-16 and UTF-32 text with a byte order mark.

```bash
stateframe mutations selftest
stateframe run --profile r2hc3 --repo examples/discount_bug \
  --task "Use the file_facts helper to report the size and line count of shop/pricing.py." \
  --mutations prebuilt --mutation-read 'shop/pricing.py'
```

The `authored` level also lets a run submit helpers for sandboxed validation. Workspace proposals require a separate `--mutation-write` grant. On Linux and Apple silicon, [try html_extract](docs/guide/mutations.md#public-web-example) to read a public page through the broker. The Mac guest stays offline. To measure the complete cost of three local `file_facts` calls on a Mac, run `python3 tools/macos-mutations/verify.py --benchmark` from the matching source directory with the installed interpreter.

## Large repositories

In a repository with more than 200 source files, name the files the change may touch with `--target` and `--edit`. Without them, StateFrame ranks the files by how well they match the task and the checks, picks up to 12, and prints the list. In any project whose checks and editable files are too big to send whole, each request holds your whole task and the most relevant files, and lists the rest by size so the model can read them. Choosing the files takes extra CPU time before each request. The run stops before sending only when the request does not fit even without any source file; the message then names the limit and what to change. A run that goes 40 main requests without changing a product file or turning a check newly red stops as `STALLED` and saves the workspace for review. With write permission it can sometimes [apply a checked change](docs/guide/running.md#applying-checked-work-after-a-no-progress-stop). See [Real repositories](README.md#real-repositories).

## Review or apply a result

Open `final.diff` in the run directory to review the result. By default, your
repository stays unchanged. Use `--apply-changes` (also `--in-place`) to
apply verified work, including a checked partial result on an eligible early stop.
For completed submissions only, add `--on-incomplete review`.
These options also cover a pytest run that stops for lack of progress or because a test process hit its memory limit. If nothing was applied, check `in_place_skipped` in `summary.json`. For example, a passing change to a [pinned check input](docs/guide/running.md#inputs-used-by-visible-checks) stays in the run directory for review.

When an edit to a particular file is required, name it separately from what the code should do. For example, write “Update `headline.py`. Change `total_with_tax` to include tax.” If either edit is optional or needs approval, spell that out. Review the [submission coverage guidance](docs/guide/running.md#closing-check-requirement-recheck) before relying on a missing-file notice.

To lock every original test for the whole run as well:

```bash
stateframe run --profile r2hc3 --repo path/to/your-repo --task "..." --in-place --protect-tests all --on-incomplete apply-checked
```

With your own `--test-cmd`, this mode also locks the script that the command runs, such as `verify.py` in `python scripts/verify.py`. The start output warns when StateFrame cannot tell which file that is.

With write permission, an incomplete run can change files and still exit with status 1.
Check `apply-receipt.json` for the paths and [review the limits](KNOWN_LIMITATIONS.md#in-place-delivery-while-the-repository-is-being-edited).

If a search misses a setting and reports `non_text_files=1`, one file was skipped. Check the relevant configuration file with an authorized reader before adding another copy of the setting.

A command can change files before it fails. If its output was shortened, compare the reported changes with `final.diff` before retrying the command. When the model sends several commands in one reply, the output of the earlier ones is shortened more. The request says how much is missing.

The run records the results
of any witness checks it generated during verification. A witness failure
can include the file and line reached by the check.

If you need to see whether a request carried a failing witness, look for the
receipt linked to that request's response. Rerun a relevant check on the
resulting files to confirm the repair. [Auditing witness delivery](docs/guide/running.md#auditing-witness-delivery)

If you see `Changed test coverage`, compare the earlier assertion with your
request. When the expected behavior still applies, verify that example on
the current code. A rewritten test can pass while missing the original case.

For a test StateFrame added, use its pytest node ID to rerun the same case.
If a witness is marked `could not run`, check the setup error before using
its result as evidence. [Checking witness results](docs/guide/running.md#checking-witness-results)

If StateFrame refuses a behavior probe with `UNRUNNABLE`, read the reason in
the reply. The probe did not run. Use a project test or a manual check to
verify the affected requirement before applying the result. If the clause ID
field in the reply is empty, find the submitted ID in the
`behavior_witness_unrunnable` entry of the
[run journal](docs/guide/storage.md#what-a-run-stores). When a run finishes or stops,
StateFrame normally compresses the journal to `events.jsonl.xz`.

If you use [`predict`](docs/guide/tools.md#interpreting-a-prediction), review the
selected test result and the requirement list separately. An `UNPROBED` item
still needs its own evidence, even when the selected tests pass.

If a witness reports a missing import, check the exact import from the task.
For example, a class defined in a submodule may still need to be exposed from
the package. Rerun the check against the edited workspace.

If a Python check fails, compare the first caller example with the function
signature. Check keyword arguments on later lines of a multiline call.

For a failing pytest example, keep the full name in brackets when you
rerun it. If a successful command reports `pytest_calls=0`, check why
pytest skipped the selected tests.

If one test passes and the next stops, check the stop reason. Address it
before rerunning the stopped test. An earlier pass covers only the test
that finished. StateFrame can reuse a CPU limit result on unchanged files.

If the starting project could not import, inspect the delivered diff
before continuing. A complete pass on the original pytest cases can
preserve an earlier repair after a later regression.

On macOS, leave protected system commands alone. StateFrame skips
inaccessible links while scanning your PATH. If you need a particular
command, check that your user can run it.

## Try subframes (optional)

The [pricing example](examples/parallel_fixes/README.md) has separate files and focused checks for several repairs:

```bash
stateframe run --profile r2hc3 --repo examples/parallel_fixes \
  --task "Repair the pricing calculations and include tax in checkout." \
  --parallel 2
```

Subframes default to off. `--parallel 2` offers the `parallel` tool and permits up to two concurrent subframes;
the model decides whether to use it, so zero subframes is a valid result. In the run directory's `summary.json`,
the `parallel` section reports `totals.subframes` and `totals.requests` when present. A positive request count
confirms subframe model requests were made. See the [subframes guide](docs/guide/subframes.md) for limits and records.
Subframes do not promise a general speedup.

## llama.cpp server on another machine: co-locate the tokenizer

The engine counts tokens many times per turn, by default on the model server. If that server is remote,
run a second llama.cpp server with the same model file on this machine (it only tokenizes: no GPU, small
context) and point the engine at it:

```bash
llama-server -m <same-model>.gguf --port 8081 -c 2048 -ngl 0
export LLAMA_CPP_TOKENIZE_URL=http://127.0.0.1:8081
```

Check it is the same tokenizer before a run. The two token id lists must be identical:

```bash
for u in http://127.0.0.1:8081 http://<model-server>:8080; do
  curl -s "$u/tokenize" -H 'Content-Type: application/json' -d '{"content":"def add(a, b):\n    return a + b  # héllo"}'; echo
done
```

Different ids mean a different tokenizer: wrong counts can overflow the context or trim too much.

## License

StateFrame is licensed under the GNU Affero General Public License v3.0 only (AGPL-3.0-only), or under a separate commercial license from Farside Research LLC (see COMMERCIAL-LICENSE.md). Third-party dependencies keep their own licenses; see THIRD_PARTY_LICENSES.md.

## Save configuration for later runs

Run `stateframe config init` to create a commented reference in
`~/.config/stateframe/config.toml`. Uncomment the section and settings you
want to use, then run `stateframe config show` to confirm which source wins.
The shipped profile can author generated witness checks. To turn them off, set
`spec_witnesses` to `false` in the `[checks]` section.
See the [configuration guide](docs/guide/configuration.md) for project files
and embedded runs.
