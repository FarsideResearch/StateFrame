# Configuration

## Create and inspect a configuration

Run `stateframe config init` to create `~/.config/stateframe/config.toml` with
every setting commented out. To create a project file, run
`stateframe config init --path stateframe.toml` from the project directory.
Uncomment the section heading and each setting you want to set. If a section
already has an active heading, add settings under that heading.
The default command also creates the commented routing example if it is missing.

| Command | What it does |
| --- | --- |
| `stateframe config show` | Shows effective settings, active engine switches, and their sources. Use `--json` for machine-readable output. |
| `stateframe config explain KEY` | Describes a setting, its choices, and when to change it. |
| `stateframe config check FILE` | Validates a file and reports the first problem. Use `--json` for a structured result. |
| `stateframe config diff` | Shows effective values that differ from built-in defaults. Use `--json` for machine-readable output. |
| `stateframe config update` | Refreshes the reference while preserving your lines byte for byte. |

Pass `--config FILE` to `show` or `diff` to include an explicit file. Pass
`--path FILE` to `update` to refresh a file other than your user configuration.
Use `show --mode chat` or `diff --mode chat` for chat defaults. Chat asks
before running shell commands by default. The default inspection mode is `run`.
`check` applies project restrictions to files named `stateframe.toml`.
Use `stateframe config init --routes` for the per-step model routing example.

`stateframe config check FILE --json` prints one object and exits 0 for a valid
file or 2 for an invalid file. The result has `file`, `valid`, and `problems`
fields. Each problem has `key` (a dotted TOML key or null), `line` (1-based or
null), `rule`, `message`, and `suggestion` (a replacement key or null). Both
output formats use the same redacted message.

| Rule | Meaning |
| --- | --- |
| `unknown_key` | No setting matches the key. |
| `wrong_section` | The key belongs under a different heading. |
| `duplicate_key` | A key or table appears twice. |
| `wrong_type` | The value does not match the expected type or form. |
| `out_of_range` | A number falls outside the accepted bounds. |
| `bad_choice` | The setting does not accept the selected value. |
| `malformed_toml` | The file could not be read as TOML. |
| `internal_key` | The setting is reserved for the runtime. |
| `not_project_safe` | The setting requires an operator file. |
| `world_readable` | The user file must be owned by and private to the current user. |
| `cli_only_value` | The value requires an explicit command-line grant. |
| `legacy_name` | Use the suggested current TOML key. |

`stateframe config show --json` includes a `switches` array with each engine
switch's effective value, catalog default, and source (`default`, `profile`, `user`,
`project`, `config`, or `env`). For `REACT_REASONING_EFFORT` and
`REACT_SIDE_CALL_REASONING_EFFORT`, a value set in the switch profile takes priority over the shell.
`stateframe config diff --json` includes only settings and switches that differ from
their catalog defaults.

## Which value wins

From highest to lowest priority, StateFrame uses a command-line flag, an
environment variable, an explicit `--config FILE`, the project's
`stateframe.toml`, your `~/.config/stateframe/config.toml`, the model
profile, then the built-in default.
The user config path is fixed. StateFrame does not read `XDG_CONFIG_HOME`.

Set `[model].reasoning_budget_tokens` to change the main solver turns' thinking
budget (default 4096). The run and chat flag is `--reasoning-budget-tokens`, and
the environment and switch profile use `REACT_REASONING_BUDGET_TOKENS`.
Embedded runs can use `RunOptions.reasoning_budget_tokens` or `extra_env`.

Each configurable auxiliary budget has its own `[model]` key, flag and environment variable
in the reference below. An explicit launcher environment takes precedence
over the inherited shell at the environment layer. Startup reports conflicts
and records the winner and conflicting inputs per setting in
`spec.json` under `reasoning_budgets`.

The design budget defaults to 4096 and participates in the cache key.
DECIDE2 micro calls default to 0 and keep their thinking-off template.
DECIDE2 work calls default to their request's `max_tokens`.
Spec extraction, witness authoring and other auxiliary calls with unset
defaults defer to the transport, where the answer reserve can add a budget.
Public review and self-plan prefill previously read the same REACT budget
as the solver and now start from independent 4096-token defaults.
BIND_QUANTITY previously capped the shared budget at 1024 and now defaults
to 1024. A zero plain-loop budget omits the provider field, and the previous
`STATEFRAME_PLAIN_REASONING_BUDGET` environment spelling still works.

The answer reserve can lower a budget to leave room for the reply. After
a length cutoff, an unbounded primary request can retry with a fixed bound.
`STATEFRAME_REASONING_PROFILE=off` in a custom profile uses an explicit zero, as do the scored
System One and one-token decision protocols. The strict OpenAI-compatible
transport omits the llama.cpp token field.

Project files can set the keys marked **Yes** in the **Project file** column.
Keep the user file private to your account. Authentication settings take the
name of an environment variable. Keep its secret value in the environment.
Internal settings are unavailable in configuration files.
Use command-line flags to grant unrestricted shell access, disable the shell
sandbox, grant full shell network access, or add shell allowlist or read entries.
Configuration files can restrict shell access and turn on shell confirmation.
Use `--web` to enable web fetching. A configuration file can set `web = false`.
When a run loads a file that requests a command-line-only grant, it warns
and ignores that value. `config check` reports it as invalid.

Pass `--config FILE` to use a specific file with `run` or `chat`. Embedded
runs read configuration files when their caller specifies `config_path` or
sets `config_user=True`. Chat reads settings again for each task.
Resume uses the recorded settings, including the selected switch profile and its
routes. It reports changes to configuration and profile files read at run start.

The telemetry commands `export` and `status` read the user configuration.
Use `--stateframe-config FILE` to select a shared configuration explicitly.
The exporter's own `--config FILE` keeps priority for settings it supplies.
Telemetry export settings require operator configuration.

## Settings reference

The section names in code are the table headings to use in the TOML file.
An unset default means the setting has no built-in value.

<!-- Settings reference generated from the configuration catalog. -->

### Model and endpoint

`[model]`. Choose the model and the server that runs it.

| Key | Meaning | Choices | Default | Class | Status | Project file | When to change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `endpoint` | Model server URL | `text` | `unset` | user | opt-in | No | Base URL for the server that receives model requests. An operator must approve where source and prompts are sent. |
| `endpoint_key_environment_variable` | Endpoint credential reference | `env` | `unset` | user | opt-in | No | Name the environment variable that holds the model server credential. Only an operator can select the environment variable used for authentication. |
| `model` | Model identifier | `text` | `unset` | user | opt-in | No | Name served by the configured model endpoint. An operator selects which configured model receives the project data. |
| `routes` | Per-step model settings file | `text` | `unset` | user | opt-in | No | Path to the file that selects model settings by step. Takes effect when explicitly configured. |
| `slot` | Server slot | `min 0` | `unset` | user | opt-in | No | Select a specific model server slot. Use this setting when the default does not suit the run. |
| `switch_profile` | Switch profile | `text` | `"hosted"` | user | on | No | Choose the shipped profile or an operator-controlled profile file. Use this setting when the default does not suit the run. |
| `bind_quantity_reasoning_budget_tokens` | BIND_QUANTITY calls reasoning budget | `min -1` | `1024` | advanced | opt-in | No | The operator has its own 1024-token output ceiling. Tune this budget independently of the main solver turns. |
| `decision_micro_reasoning_budget_tokens` | Decision micro calls reasoning budget | `min -1` | `0` | advanced | opt-in | No | The micro request keeps its thinking-off template and reasoning mode. Tune this budget independently of the main solver turns. |
| `decision_work_reasoning_budget_tokens` | Decision work calls reasoning budget | `min -1` | `unset` | advanced | opt-in | No | When unset, the work request starts with its own max_tokens budget. Tune this budget independently of the main solver turns. |
| `design_reasoning_budget_tokens` | Design call reasoning budget | `min -1` | `4096` | advanced | opt-in | No | The resolved budget participates in the design cache key. Tune this budget independently of the main solver turns. |
| `endpoint_request_format` | Server compatibility mode | `text` | `""` | advanced | opt-in | No | Override automatic selection of the server request format. Takes effect when explicitly configured. |
| `long_horizon_reasoning_budget_tokens` | Long-horizon protocol budget metadata reasoning budget | `min -1` | `-1` | advanced | opt-in | No | Use the long-horizon protocol’s own budget when comparing runs. Tune this budget independently of the main solver turns. |
| `model_profile` | Model guardrail profile | `"large", "small"` | `"small"` | advanced | on | No | Select the standard limits or the wider limits for larger models. Available by default. |
| `plain_reasoning_budget_tokens` | Plain loop reasoning budget | `min -1` | `0` | advanced | opt-in | No | Zero omits the provider budget field, matching the plain-loop default. Tune this budget independently of the main solver turns. |
| `public_identifier_slot_reasoning_budget_tokens` | Public identifier selection reasoning budget | `min -1` | `unset` | advanced | opt-in | No | When unset, use the provider and answer-reserve defaults. Tune this budget independently of the main solver turns. |
| `public_review_reasoning_budget_tokens` | Public review reasoning budget | `min -1` | `4096` | advanced | opt-in | No | The baseline used the shared REACT budget before the answer reserve. Tune this budget independently of the main solver turns. |
| `reasoning_budget_tokens` | Reasoning token budget for main solver turns | `min -1` | `4096` | advanced | on | No | Use -1 for an unbounded provider budget or set a nonnegative solver budget. Change this setting to tune the solver independently of its auxiliary calls. |
| `route_advisory_decision_candidate_token_count` | Advisory decision route sampling candidate limit | `integer` | `unset` | advanced | opt-in | No | Set the sampling candidate limit for the advisory decision route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_advisory_decision_context_tokens` | Advisory decision route serving context size in tokens | `integer` | `unset` | advanced | opt-in | No | Set the serving context size in tokens for the advisory decision route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_advisory_decision_cumulative_token_probability` | Advisory decision route sampling probability cutoff | `number` | `unset` | advanced | opt-in | No | Set the sampling probability cutoff for the advisory decision route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_advisory_decision_endpoint` | Advisory decision route server URL | `text` | `unset` | advanced | opt-in | No | Set the server URL for the advisory decision route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_advisory_decision_max_output_tokens` | Advisory decision route maximum output tokens | `integer` | `unset` | advanced | opt-in | No | Set the maximum output tokens for the advisory decision route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_advisory_decision_minimum_relative_token_probability` | Advisory decision route minimum sampling probability | `number` | `unset` | advanced | opt-in | No | Set the minimum sampling probability for the advisory decision route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_advisory_decision_model` | Advisory decision route model identifier | `text` | `unset` | advanced | opt-in | No | Set the model identifier for the advisory decision route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_advisory_decision_price_per_million_cached_input_tokens` | Advisory decision route price per million cached input tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million cached input tokens for the advisory decision route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_advisory_decision_price_per_million_input_tokens` | Advisory decision route price per million input tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million input tokens for the advisory decision route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_advisory_decision_price_per_million_output_tokens` | Advisory decision route price per million output tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million output tokens for the advisory decision route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_advisory_decision_slot` | Advisory decision route serving slot | `text` | `unset` | advanced | opt-in | No | Set the serving slot for the advisory decision route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_advisory_decision_temperature` | Advisory decision route sampling temperature | `number` | `unset` | advanced | opt-in | No | Set the sampling temperature for the advisory decision route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_advisory_decision_timeout_seconds` | Advisory decision route request timeout in seconds | `number` | `unset` | advanced | opt-in | No | Set the request timeout in seconds for the advisory decision route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_advisory_decision_tokenizer` | Advisory decision route token counting URL | `text` | `unset` | advanced | opt-in | No | Set the token counting URL for the advisory decision route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_edit_candidate_token_count` | Edit route sampling candidate limit | `integer` | `unset` | advanced | opt-in | No | Set the sampling candidate limit for the edit route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_edit_context_tokens` | Edit route serving context size in tokens | `integer` | `unset` | advanced | opt-in | No | Set the serving context size in tokens for the edit route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_edit_cumulative_token_probability` | Edit route sampling probability cutoff | `number` | `unset` | advanced | opt-in | No | Set the sampling probability cutoff for the edit route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_edit_endpoint` | Edit route server URL | `text` | `unset` | advanced | opt-in | No | Set the server URL for the edit route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_edit_max_output_tokens` | Edit route maximum output tokens | `integer` | `unset` | advanced | opt-in | No | Set the maximum output tokens for the edit route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_edit_minimum_relative_token_probability` | Edit route minimum sampling probability | `number` | `unset` | advanced | opt-in | No | Set the minimum sampling probability for the edit route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_edit_model` | Edit route model identifier | `text` | `unset` | advanced | opt-in | No | Set the model identifier for the edit route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_edit_price_per_million_cached_input_tokens` | Edit route price per million cached input tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million cached input tokens for the edit route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_edit_price_per_million_input_tokens` | Edit route price per million input tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million input tokens for the edit route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_edit_price_per_million_output_tokens` | Edit route price per million output tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million output tokens for the edit route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_edit_slot` | Edit route serving slot | `text` | `unset` | advanced | opt-in | No | Set the serving slot for the edit route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_edit_temperature` | Edit route sampling temperature | `number` | `unset` | advanced | opt-in | No | Set the sampling temperature for the edit route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_edit_timeout_seconds` | Edit route request timeout in seconds | `number` | `unset` | advanced | opt-in | No | Set the request timeout in seconds for the edit route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_edit_tokenizer` | Edit route token counting URL | `text` | `unset` | advanced | opt-in | No | Set the token counting URL for the edit route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_finish_candidate_token_count` | Finish route sampling candidate limit | `integer` | `unset` | advanced | opt-in | No | Set the sampling candidate limit for the finish route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_finish_context_tokens` | Finish route serving context size in tokens | `integer` | `unset` | advanced | opt-in | No | Set the serving context size in tokens for the finish route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_finish_cumulative_token_probability` | Finish route sampling probability cutoff | `number` | `unset` | advanced | opt-in | No | Set the sampling probability cutoff for the finish route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_finish_endpoint` | Finish route server URL | `text` | `unset` | advanced | opt-in | No | Set the server URL for the finish route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_finish_max_output_tokens` | Finish route maximum output tokens | `integer` | `unset` | advanced | opt-in | No | Set the maximum output tokens for the finish route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_finish_minimum_relative_token_probability` | Finish route minimum sampling probability | `number` | `unset` | advanced | opt-in | No | Set the minimum sampling probability for the finish route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_finish_model` | Finish route model identifier | `text` | `unset` | advanced | opt-in | No | Set the model identifier for the finish route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_finish_price_per_million_cached_input_tokens` | Finish route price per million cached input tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million cached input tokens for the finish route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_finish_price_per_million_input_tokens` | Finish route price per million input tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million input tokens for the finish route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_finish_price_per_million_output_tokens` | Finish route price per million output tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million output tokens for the finish route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_finish_slot` | Finish route serving slot | `text` | `unset` | advanced | opt-in | No | Set the serving slot for the finish route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_finish_temperature` | Finish route sampling temperature | `number` | `unset` | advanced | opt-in | No | Set the sampling temperature for the finish route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_finish_timeout_seconds` | Finish route request timeout in seconds | `number` | `unset` | advanced | opt-in | No | Set the request timeout in seconds for the finish route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_finish_tokenizer` | Finish route token counting URL | `text` | `unset` | advanced | opt-in | No | Set the token counting URL for the finish route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_plan_candidate_token_count` | Plan route sampling candidate limit | `integer` | `unset` | advanced | opt-in | No | Set the sampling candidate limit for the plan route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_plan_context_tokens` | Plan route serving context size in tokens | `integer` | `unset` | advanced | opt-in | No | Set the serving context size in tokens for the plan route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_plan_cumulative_token_probability` | Plan route sampling probability cutoff | `number` | `unset` | advanced | opt-in | No | Set the sampling probability cutoff for the plan route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_plan_endpoint` | Plan route server URL | `text` | `unset` | advanced | opt-in | No | Set the server URL for the plan route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_plan_max_output_tokens` | Plan route maximum output tokens | `integer` | `unset` | advanced | opt-in | No | Set the maximum output tokens for the plan route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_plan_minimum_relative_token_probability` | Plan route minimum sampling probability | `number` | `unset` | advanced | opt-in | No | Set the minimum sampling probability for the plan route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_plan_model` | Plan route model identifier | `text` | `unset` | advanced | opt-in | No | Set the model identifier for the plan route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_plan_price_per_million_cached_input_tokens` | Plan route price per million cached input tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million cached input tokens for the plan route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_plan_price_per_million_input_tokens` | Plan route price per million input tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million input tokens for the plan route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_plan_price_per_million_output_tokens` | Plan route price per million output tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million output tokens for the plan route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_plan_slot` | Plan route serving slot | `text` | `unset` | advanced | opt-in | No | Set the serving slot for the plan route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_plan_temperature` | Plan route sampling temperature | `number` | `unset` | advanced | opt-in | No | Set the sampling temperature for the plan route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_plan_timeout_seconds` | Plan route request timeout in seconds | `number` | `unset` | advanced | opt-in | No | Set the request timeout in seconds for the plan route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_plan_tokenizer` | Plan route token counting URL | `text` | `unset` | advanced | opt-in | No | Set the token counting URL for the plan route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_read_candidate_token_count` | Read route sampling candidate limit | `integer` | `unset` | advanced | opt-in | No | Set the sampling candidate limit for the read route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_read_context_tokens` | Read route serving context size in tokens | `integer` | `unset` | advanced | opt-in | No | Set the serving context size in tokens for the read route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_read_cumulative_token_probability` | Read route sampling probability cutoff | `number` | `unset` | advanced | opt-in | No | Set the sampling probability cutoff for the read route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_read_endpoint` | Read route server URL | `text` | `unset` | advanced | opt-in | No | Set the server URL for the read route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_read_max_output_tokens` | Read route maximum output tokens | `integer` | `unset` | advanced | opt-in | No | Set the maximum output tokens for the read route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_read_minimum_relative_token_probability` | Read route minimum sampling probability | `number` | `unset` | advanced | opt-in | No | Set the minimum sampling probability for the read route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_read_model` | Read route model identifier | `text` | `unset` | advanced | opt-in | No | Set the model identifier for the read route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_read_price_per_million_cached_input_tokens` | Read route price per million cached input tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million cached input tokens for the read route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_read_price_per_million_input_tokens` | Read route price per million input tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million input tokens for the read route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_read_price_per_million_output_tokens` | Read route price per million output tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million output tokens for the read route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_read_slot` | Read route serving slot | `text` | `unset` | advanced | opt-in | No | Set the serving slot for the read route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_read_temperature` | Read route sampling temperature | `number` | `unset` | advanced | opt-in | No | Set the sampling temperature for the read route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_read_timeout_seconds` | Read route request timeout in seconds | `number` | `unset` | advanced | opt-in | No | Set the request timeout in seconds for the read route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_read_tokenizer` | Read route token counting URL | `text` | `unset` | advanced | opt-in | No | Set the token counting URL for the read route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_unit_candidate_token_count` | Subframe route sampling candidate limit | `integer` | `unset` | advanced | opt-in | No | Set the sampling candidate limit for the subframe route. An unset route field inherits its base value. Route files also support class-specific overrides. Takes effect when explicitly configured. |
| `route_unit_context_tokens` | Subframe route serving context size in tokens | `integer` | `unset` | advanced | opt-in | No | Set the serving context size in tokens for the subframe route. An unset route field inherits its base value. Route files also support class-specific overrides. Takes effect when explicitly configured. |
| `route_unit_cumulative_token_probability` | Subframe route sampling probability cutoff | `number` | `unset` | advanced | opt-in | No | Set the sampling probability cutoff for the subframe route. An unset route field inherits its base value. Route files also support class-specific overrides. Takes effect when explicitly configured. |
| `route_unit_endpoint` | Subframe route server URL | `text` | `unset` | advanced | opt-in | No | Set the server URL for the subframe route. An unset route field inherits its base value. Route files also support class-specific overrides. Takes effect when explicitly configured. |
| `route_unit_max_output_tokens` | Subframe route maximum output tokens | `integer` | `unset` | advanced | opt-in | No | Set the maximum output tokens for the subframe route. An unset route field inherits its base value. Route files also support class-specific overrides. Takes effect when explicitly configured. |
| `route_unit_minimum_relative_token_probability` | Subframe route minimum sampling probability | `number` | `unset` | advanced | opt-in | No | Set the minimum sampling probability for the subframe route. An unset route field inherits its base value. Route files also support class-specific overrides. Takes effect when explicitly configured. |
| `route_unit_model` | Subframe route model identifier | `text` | `unset` | advanced | opt-in | No | Set the model identifier for the subframe route. An unset route field inherits its base value. Route files also support class-specific overrides. Takes effect when explicitly configured. |
| `route_unit_price_per_million_cached_input_tokens` | Subframe route price per million cached input tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million cached input tokens for the subframe route. An unset route field inherits its base value. Route files also support class-specific overrides. Takes effect when explicitly configured. |
| `route_unit_price_per_million_input_tokens` | Subframe route price per million input tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million input tokens for the subframe route. An unset route field inherits its base value. Route files also support class-specific overrides. Takes effect when explicitly configured. |
| `route_unit_price_per_million_output_tokens` | Subframe route price per million output tokens | `number` | `unset` | advanced | opt-in | No | Set the price per million output tokens for the subframe route. An unset route field inherits its base value. Route files also support class-specific overrides. Takes effect when explicitly configured. |
| `route_unit_slot` | Subframe route serving slot | `text` | `unset` | advanced | opt-in | No | Set the serving slot for the subframe route. An unset route field inherits its base value. Route files also support class-specific overrides. Takes effect when explicitly configured. |
| `route_unit_temperature` | Subframe route sampling temperature | `number` | `unset` | advanced | opt-in | No | Set the sampling temperature for the subframe route. An unset route field inherits its base value. Route files also support class-specific overrides. Takes effect when explicitly configured. |
| `route_unit_timeout_seconds` | Subframe route request timeout in seconds | `number` | `unset` | advanced | opt-in | No | Set the request timeout in seconds for the subframe route. An unset route field inherits its base value. Route files also support class-specific overrides. Takes effect when explicitly configured. |
| `route_unit_tokenizer` | Subframe route token counting URL | `text` | `unset` | advanced | opt-in | No | Set the token counting URL for the subframe route. An unset route field inherits its base value. Route files also support class-specific overrides. Takes effect when explicitly configured. |
| `self_plan_reasoning_budget_tokens` | Self-plan prefill advisory calls reasoning budget | `min -1` | `4096` | advanced | opt-in | No | The baseline used the shared REACT budget before the answer reserve. Tune this budget independently of the main solver turns. |
| `spec_reasoning_budget_tokens` | Specification extraction reasoning budget | `min -1` | `unset` | advanced | opt-in | No | When unset, use the provider and answer-reserve defaults. Tune this budget independently of the main solver turns. |
| `summary_reasoning_budget_tokens` | History summaries reasoning budget | `min -1` | `unset` | advanced | opt-in | No | When unset, use the provider and answer-reserve defaults. Tune this budget independently of the main solver turns. |
| `tokenizer_endpoint` | Run-wide tokenizer endpoint | `text` | `unset` | advanced | opt-in | No | Set the URL for token counting when the generation server does not provide a tokenizer. Only an operator can select an endpoint that receives prompt text. Token counting sends prompt text to this endpoint. Use a server you trust. |
| `turtle_reasoning_budget_tokens` | Turtle side calls reasoning budget | `min -1` | `unset` | advanced | opt-in | No | When unset, use the provider and answer-reserve defaults. Tune this budget independently of the main solver turns. |
| `witness_reasoning_budget_tokens` | Blind witness authoring reasoning budget | `min -1` | `unset` | advanced | opt-in | No | When unset, use the provider and answer-reserve defaults. Tune this budget independently of the main solver turns. |

### Run limits and stopping

`[limits]`. Set limits on time, requests, and work.

| Key | Meaning | Choices | Default | Class | Status | Project file | When to change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `max_turns` | Maximum model turns | `min 0, max 500` | `0` | user | opt-in | Yes | Limit model turns in a run. Use zero for an unlimited run. Use this setting when the default does not suit the run. |
| `run_timeout_seconds` | Run time limit in seconds | `min 0` | `unset` | user | opt-in | Yes | Stop when the run has reached this elapsed time limit. Use this setting when the default does not suit the run. |
| `command_supervisor_timeout_seconds` | Execution supervisor timeout | `number` | `15.0` | advanced | on | No | Base seconds to wait for a supervisor reply. The host may scale this wait under load. Available by default. |
| `endpoint_probe_max_bytes` | Endpoint probe response limit | `min 1` | `4194304` | advanced | on | No | Maximum number of bytes allowed in a response to a server capability probe. Available by default. |
| `inherited_request_timeout_seconds` | Default request timeout inherited by routes | `min 0.0` | `5400.0` | advanced | on | No | Use a positive duration for route defaults. Set request_timeout_seconds to impose a separate per-request cap. Adjust this to match the serving provider. |
| `plain_loop_timeout_seconds` | Wall-clock limit for the plain execution loop | `number` | `unset` | advanced | opt-in | No | Use a positive duration for compatible plain-loop profiles. Adjust when the selected run requires a different execution policy. |
| `provider_liveness_seconds` | Time allowed for a provider to show liveness | `min 0.0` | `900.0` | advanced | on | No | Set a positive duration for a responsive provider that queues or delays generation. Adjust this to match the serving provider. |
| `queue_wait_max_seconds` | Model queue wait limit | `number` | `unset` | advanced | opt-in | No | Maximum total seconds of silent waiting for a reachable serving endpoint. Unset leaves the run deadline in effect. Takes effect when explicitly configured. |
| `request_timeout_seconds` | Per request timeout seconds | `number` | `5400.0` | advanced | on | No | Set a positive per-request cap independent of the inherited route timeout. Used by run internals or controlled integrations. |
| `reuse_final_request_checks` | Bound request qualification | `"off", "on"` | `"off"` | advanced | opt-in | No | Limit how much work is spent qualifying a request before sending it. Takes effect when explicitly configured. |
| `startup_probe_timeout_seconds` | Startup probe timeout | `number` | `60.0` | advanced | on | No | Seconds to wait for a startup check before treating it as unresponsive. Available by default. |
| `transport_max_attempts` | Model transport attempts | `1, 2, 3, 4, 5` | `3` | advanced | opt-in | No | Maximum number of send attempts when the transport classifies a failure as retryable. Takes effect when explicitly configured. |
| `transport_retry_delay_seconds` | Model transport retry delay | `number` | `unset` | advanced | opt-in | No | Retry delay in seconds. Unset uses the transport’s retry schedule. Takes effect when explicitly configured. |
| `upload_stall_timeout_seconds` | Request send inactivity limit | `number` | `90.0` | advanced | on | No | Maximum seconds without progress writing a request body. Available by default. |
| `probe_evidence_before_stopping` | Allow one targeted read before a stalled run stops | `true, false` | `false` | experimental | opt-in | No | Enable to let an eligible stalled run request one grounded piece of evidence within the learned request limit. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |

### Context and memory

`[context]`. Control how much information a model request can carry.

| Key | Meaning | Choices | Default | Class | Status | Project file | When to change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `context_tokens` | Model context size | `integer` | `262144` | advanced | on | Yes | Total tokens available in the serving context, including space reserved for output. Use the actual capacity of the serving context. Available by default. Changing this limit changes the available input and response budgets. |
| `cross_file_index` | Cross-file symbol index | `"on", "off"` | `"off"` | advanced | opt-in | No | Build a read-only index of source symbols and their references. Takes effect when explicitly configured. |
| `data_workspace` | Structured data evidence | `"off", "on"` | `"off"` | advanced | opt-in | No | Include structured evidence from the data workspace when preparing requests. Takes effect when explicitly configured. |
| `deliver_requested_source_bytes` | Return the requested source bytes in bounded reads | `"off", "on"` | `"on"` | advanced | on | No | Disable to compare the earlier source selection behavior. Adjust when the selected run requires a different execution policy. |
| `expected_output_tokens` | Expected output tokens reserved while sizing the input | `min 1` | `16000` | advanced | on | No | Set this to the typical full response length for the selected provider and workload. Use this to adjust the shipped behavior. |
| `frame_selection_ceiling_tokens` | Frame selection token ceiling | `min 1` | `40000` | advanced | on | Yes | Limit tokens used to select frame contents. When HERO source evidence is active, a lower ceiling also caps the derived prompt budget without changing the model context size or output settings. Use a lower limit to constrain frame selection separately from the provider's context size. |
| `include_action_identifiers_in_history` | Include recent action identifiers | `"on", "off"` | `"off"` | advanced | opt-in | No | Include action identifiers in the history digest sent in each request. Takes effect when explicitly configured. Including identifiers uses additional input tokens. |
| `index_all_source_files` | Complete structural source index | `"on", "off"` | `"off"` | advanced | opt-in | No | Index every eligible file rather than stopping at the ordinary sampling limit. Takes effect when explicitly configured. |
| `keep_read_source` | Read eviction policy | `"on", "legacy"` | `"legacy"` | advanced | opt-in | No | Select how delivered source windows leave the request working set. Takes effect when explicitly configured. |
| `maintain_source_working_set` | Keep a working set of requested source | `"off", "on"` | `"on"` | advanced | on | No | Disable to compare request assembly without retained source windows. Adjust when the selected run requires a different execution policy. |
| `maximum_output_tokens` | Maximum output tokens requested from the provider | `min 1` | `24000` | advanced | on | No | Set the largest useful response length. The actual limit can be lower when the input needs room. Use this to adjust the shipped behavior. |
| `minimum_output_tokens` | Minimum output tokens during an over-budget retry | `min 1` | `16000` | advanced | on | No | Set the smallest useful response reserve when fitting requested source into the provider window. Use this to adjust the shipped behavior. |
| `prompt_budget_tokens` | Prompt token limit | `integer` | `40000` | advanced | on | Yes | Maximum input tokens for an assembled request. When only the context changes, the prompt limit is derived at the default ratio. Available by default. Higher limits can increase input token usage. |
| `reuse_request_sections` | Grouped turn context | `"off", "on"` | `"off"` | advanced | opt-in | No | Include grouped context for the current turn. Takes effect when explicitly configured. |
| `show_related_source_after_stalled_edits` | Quote one related public file after two no-edit rounds | `true, false` | `true` | advanced | on | No | Disable when comparing request behavior without the related-source prompt. Use this to adjust the shipped behavior. |
| `source_evidence_enabled` | Fit requested source and its delivery receipt together | `true, false` | `true` | advanced | on | No | Disable only to compare the earlier source delivery path. Use this to adjust the shipped behavior. |
| `spec_first_red` | Spec-first on red | `"off", "on"` | `"off"` | advanced | opt-in | No | Ask the model to state spec / assertion / code / fix side before editing after a failing test. Takes effect when explicitly configured. |
| `working_set_allocator` | Request working-set allocation | `"on", "off"` | `"on"` | advanced | on | No | Allocate request space between active source and other content before send. Available by default. |
| `compare_callable_contracts` | Compare discovered Python callable contracts | `true, false` | `false` | experimental | opt-in | No | Enable to add source-backed callable signatures, attributes and quoted contract clauses. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `exact_token_read_recovery` | Reprice requested reads against the provider token window | `true, false` | `false` | experimental | opt-in | No | Enable to try exact token counts and a smaller output reserve before giving up on an over-budget page. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `include_enclosing_condition` | Include a delivered Python source span's enclosing condition | `true, false` | `false` | experimental | opt-in | No | Enable to include a nearby enclosing condition when the request can fit it. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `reduce_over_budget_read_pages` | Return the verified portion of an over-budget read page | `true, false` | `false` | experimental | opt-in | No | Enable to preserve a measured prefix and a continuation cursor when the full page cannot fit. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `remember_verified_effect_consumers` | Remember a verified Python callback and its consumer | `true, false` | `false` | experimental | opt-in | No | Enable to retain consumer evidence while revising the code that registers a callback. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `show_immediate_task_priority` | Show the task's immediate user action in the initial frame | `true, false` | `false` | experimental | opt-in | No | Enable for briefs that distinguish one immediate action from supporting context. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `show_viable_interpretations` | Show two source-linked interpretations when both still fit the evidence | `true, false` | `false` | experimental | opt-in | No | Enable to compare handling of ambiguous open edits or evidence sites. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |

### Prompt caching

`[caching]`. Reuse parts of requests when the server supports caching.

| Key | Meaning | Choices | Default | Class | Status | Project file | When to change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `exact_token_count_cache` | Exact token count cache | `"off", "on"` | `"off"` | advanced | opt-in | Yes | Reuse measured token counts for identical inputs. Takes effect when explicitly configured. |
| `group_stable_prompt_sections` | Group stable sections for prompt caching | `"on", "off"` | `"on"` | advanced | on | No | Group parts of the prompt by how often they change to improve prefix reuse. Available by default. |
| `keep_tool_definitions` | Stable action definitions | `"on", "off"` | `"on"` | advanced | on | Yes | Keep action definitions in first-seen order across requests. Available by default. |
| `place_changing_prompt_content_last` | Stable final request order | `"on", "off"` | `"on"` | advanced | on | No | Move volatile request context after stable content so the server can reuse the prefix. Available by default. |
| `place_stable_source_first` | Prefer stable source first | `"on", "off"` | `"on"` | advanced | on | No | Try placing current source ahead of volatile request content. Available by default. |
| `stable_wire` | Stable source layout | `"on", "off"` | `"off"` | experimental | opt-in | No | Keep unchanged source windows in the same request prefix and append newly delivered windows. Available for explicit evaluation. Compare task results, elapsed time, and model use before keeping this setting. |
| `keep_prior_source_windows` | Retain previously shown source windows | `"on", "off"` | `"off"` | advanced | opt-in | No | Allow previously shown source windows to stay in the prefix within the retention limit. Takes effect when explicitly configured. |
| `source_window_retention_tokens` | Retained source token limit | `integer` | `16000` | advanced | on | No | Maximum tokens for source windows retained after they cease to be current. Available by default. Retained windows count toward the request token budget. |
| `prompt_cache` | Server prompt reuse | `"off", "on"` | `"on"` | advanced | on | No | Control whether requests can reuse the serving endpoint’s prompt cache. Available by default. |
| `prompt_cache_unpinned` | Automatic cache slot selection | `"off", "on"` | `"off"` | advanced | opt-in | No | Allow the server to choose a cache slot when no slot was pinned. Takes effect when explicitly configured. |
| `shared_check_cache` | Reuse exact check results | `"on", "off"` | `"off"` | advanced | opt-in | No | Share check results across repair and completion when all check inputs match. Takes effect when explicitly configured. |

### Tools and shell

`[tools]`. Choose which tools and shell commands are available.

| Key | Meaning | Choices | Default | Class | Status | Project file | When to change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `hooks` | Lifecycle hooks | `list[str]` | `[]` | user | opt-in | No | Load hook definitions from operator-controlled files. Only an operator can authorize lifecycle hooks. |
| `powerups` | Tool bundles | `true, false` | `true` | user | on | No | Use optional tool and instruction bundles. Use this setting when the default does not suit the run. |
| `project_hooks` | Project hooks | `true, false` | `true` | user | on | No | Use the repository hook definitions if the operator has trusted them. Use this setting when the default does not suit the run. |
| `run_environment` | Run environment | `true, false` | `true` | user | on | No | Use an isolated environment for this run. The command line disables it by default when shell access is off. Enabled by default. |
| `tool_servers` | Tool servers | `list[str]` | `[]` | user | opt-in | No | Load tool-server definitions from operator-controlled files. Only an operator can authorize external tool servers. |
| `version_control_tool` | Version control tool | `true, false` | `true` | user | on | No | Enable the version control tool. Enabled by default. |
| `batch_independent_edits` | Keep independent edits running after a rejected edit in one tool-call batch | `"off", "on"` | `"on"` | advanced | on | No | When one edit in a model's multi-call send is not applied, later edits or creates of other files and read-only lookups still run, and every call that does not run gets a receipt naming the action, its target and the earlier call that failed. A later edit of the same file, a check run, done, shell and anything whose target cannot be determined stay held. Set off to drop every later call in the batch, as before. Available by default. |
| `edit` | Edit | `list[str]` | `[]` | advanced | opt-in | No | --edit adds a path to the initial edit scope (repeatable). When both flags are set, --target also joins the scope; explicit paths must fit any parsed task file-scope rule. In repositories over 200 product files, --target alone scopes edits, subject to parsed task file-scope rules. If a large repository has neither flag, scope is inferred from the task and chosen checks; choose a path if none can be inferred. An unparseable task file-scope rule remains unscoped. In smaller repositories, --target alone is only a starting-file hint; parsed task file-scope rules govern edits. Use this setting when the default does not suit the run. |
| `menu_availability_tail` | Tool availability in the volatile tail | `"off", "on"` | `"on"` | advanced | on | No | Keep the current callable menu in the volatile tail and explain tool refusals in terms of current authority. Set to off for historical menu wire behavior. Keeps the callable menu visible through request fitting while allowing historical wire comparisons. |
| `obligations_guidance_gate` | Task ledger guidance | `"off", "on"` | `"on"` | advanced | on | No | Show obligations guidance only when the task's ledger is enabled. Set to off to restore historical wording for byte comparisons. Keeps guidance consistent with the task ledger and allows historical wire comparisons. |
| `powerup` | Powerup | `list[str]` | `[]` | advanced | opt-in | No | select a powerup for this run (repeatable) Use this setting when the default does not suit the run. |
| `project_instructions` | Instructions | `text` | `unset` | advanced | opt-in | No | Set an instruction file path, or use "auto" to discover repository instructions. Omit this setting to keep the default off. See stateframe run --help for the lookup order and command-line override. Use this setting when the default does not suit the run. |
| `shell` | Shell | `"off", "read-only", "standard", "unrestricted"` | `"standard"` | advanced | on | No | Set this option for the current command. Only an operator can grant shell access. |
| `shell_allow` | Shell allow | `list[str]` | `[]` | advanced | opt-in | No | Set this option for the current command. Use this setting when the default does not suit the run. |
| `shell_ask` | Shell ask | `true, false` | `false` | advanced | opt-in | No | Ask before running shell programs outside the allowlist. Chat enables this by default. Use this setting when the default does not suit the run. |
| `shell_deny` | Shell deny | `list[str]` | `[]` | advanced | opt-in | No | Set this option for the current command. Use this setting when the default does not suit the run. |
| `shell_network` | Shell network | `"none", "loopback", "full"` | `"loopback"` | advanced | on | No | Set this option for the current command. Only an operator can grant network access to shell commands. |
| `shell_read` | Shell read | `list[str]` | `[]` | advanced | opt-in | No | Set this option for the current command. Use this setting when the default does not suit the run. |
| `shell_sandbox` | Shell sandbox | `"on", "off"` | `"on"` | advanced | on | No | Set this option for the current command. Use this setting when the default does not suit the run. |
| `shell_state` | Persistent command state | `"on", "off"` | `"off"` | advanced | opt-in | No | Preserve the working directory and exported variables between foreground commands. Takes effect when explicitly configured. |
| `skill` | Skill | `list[str]` | `[]` | advanced | opt-in | No | load a selected instruction bundle (repeatable) Use this setting when the default does not suit the run. |
| `starting_file` | Target | `text` | `unset` | advanced | opt-in | No | starting-file hint (default: first module the checks import) Use this setting when the default does not suit the run. |
| `tools` | Tools | `list[str]` | `[]` | advanced | opt-in | No | Set this option for the current command. Use this setting when the default does not suit the run. |
| `version_control_snapshots` | Record version-control snapshots | `"on", "off"` | `"off"` | advanced | opt-in | No | Offer operations that save patch-series snapshots in the run directory. Takes effect when explicitly configured. |
| `web` | Web | `true, false` | `false` | advanced | opt-in | No | Set this option for the current command. Use this setting when the default does not suit the run. |
| `web_allow` | Web allow | `list[str]` | `[]` | advanced | opt-in | No | Set this option for the current command. Use this setting when the default does not suit the run. |

### Editing and mutations

`[editing]`. Control how changes are prepared and applied.

| Key | Meaning | Choices | Default | Class | Status | Project file | When to change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `apply_changes` | Apply changes | `true, false` | `false` | user | opt-in | No | Apply verified work to the source tree. A checked partial result can change files on exit 1. Set on_incomplete to review for submissions only. Use this setting when the default does not suit the run. |
| `on_incomplete` | Incomplete runs | `"auto", "review", "apply-checked"` | `"auto"` | user | on | No | Auto applies checked partial results only when apply_changes is true. Choose review to apply submissions only. Explicit apply-checked requires write permission. An incomplete run can change files and still exit with status 1. |
| `edit_scope_widen` | Widen an existing-file edit scope | `"scoped", "widen"` | `"scoped"` | user | opt-in | No | Allow qualifying existing product files to enter a scoped edit set. New-file roots remain fixed. Takes effect when explicitly configured. |
| `mutations` | Run extensions | `"off", "prebuilt", "authored"` | `"off"` | user | opt-in | No | Choose whether the run may use installed extensions or author new extensions. Enables authored extensions or mutation authority, which requires operator approval. |
| `concurrent_edit_merge` | Reconcile concurrent source changes | `"off", "on"` | `"off"` | advanced | opt-in | No | Allow an edit to be relocated or merged when the underlying file has changed. Takes effect when explicitly configured. |
| `edit_protocol` | Source edit interface | `"legacy_safe", "handles"` | `"legacy_safe"` | advanced | opt-in | No | Choose the per-run interface for identifying and applying source edits. Takes effect when explicitly configured. |
| `include_cross_file_violations_in_edits` | Recall cross-file violations | `"off", "on"` | `"off"` | advanced | opt-in | No | Bring relevant cross-file evidence back into the edit request. Takes effect when explicitly configured. |
| `merge_compatible_edit_units` | Combine compatible edit units | `"off", "on"` | `"off"` | advanced | opt-in | No | Group compatible edit units into one plan. Takes effect when explicitly configured. |
| `mutation_audit` | Mutation audit | `"source", "digest"` | `"source"` | advanced | on | No | retain source or digest-only audit records (default: source) Use this setting when the default does not suit the run. |
| `mutation_domain` | Mutation domain | `list[str]` | `[]` | advanced | opt-in | No | public-web domain allowed to mutation units (repeatable) Use this setting when the default does not suit the run. |
| `mutation_hook` | Mutation hook | `list[str]` | `[]` | advanced | opt-in | No | attach a retained observing mutation to post_tool or session_end Use this setting when the default does not suit the run. |
| `mutation_network` | Mutation network | `"none", "public-web"` | `"none"` | advanced | on | No | host fetch grant for mutation units (default: none) Only an operator can grant network access to mutation code. |
| `mutation_read` | Mutation read | `list[str]` | `[]` | advanced | opt-in | No | repository path glob mutation units may read (repeatable) Use this setting when the default does not suit the run. |
| `mutation_retain` | Mutation retain | `"run", "project", "user"` | `"run"` | advanced | on | No | default retention scope for mutation units (default: run) Use this setting when the default does not suit the run. |
| `mutation_write` | Mutation write | `list[str]` | `[]` | advanced | opt-in | No | repository path glob mutation units may propose edits for (repeatable) Grants write access for authored mutations; an operator must choose permitted repository paths. |
| `ordered_multi_file_edit_plan` | Ordered multi-file edit plan | `"off", "on"` | `"off"` | advanced | opt-in | No | Plan edits across files using their order in the repository index. Takes effect when explicitly configured. |
| `require_unchanged_edit_source` | Strict revision matching | `"off", "on"` | `"off"` | advanced | opt-in | No | Refuse edits when their delivered source revision differs from the current file. Takes effect when explicitly configured. |
| `group_migration_call_sites` | Group callers that share a verified Python migration | `true, false` | `false` | experimental | opt-in | No | Keep disabled unless qualifying a supported workload. A run with it enabled can hang. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `resolve_typescript_export_names` | Prove a TypeScript export before using its name in an edit | `true, false` | `false` | experimental | opt-in | No | Enable for eligible TypeScript changes involving namespace imports from installed packages. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `show_remaining_edit_sites_after_check` | List remaining edit sites after a partial change passes | `true, false` | `false` | experimental | opt-in | No | Enable to retain a short pointer to unfinished locations after a green check. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `track_clause_footnotes` | Track clause-level Markdown footnotes across report revisions | `true, false` | `false` | experimental | opt-in | No | Enable when report revisions must preserve each footnote and its source range. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `track_task_outcome_milestones` | Track required outcomes as milestones in the work record | `true, false` | `false` | experimental | opt-in | No | Enable when a task lists several independent user-facing outcomes. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |

### Checks and tests

`[checks]`. Choose how changes are verified.

| Key | Meaning | Choices | Default | Class | Status | Project file | When to change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `check_command` | Check command | `text` | `unset` | user | opt-in | No | Run a non-test check such as a build or type check. Only an operator can select the executable used for non-test checks. |
| `protect_tests` | Test edit protection | `"off", "task", "all"` | `"off"` | user | opt-in | No | Choose which existing tests are protected from edits. The shipped profile permits test edits. Only an operator can change which tests are protected from edits. |
| `test_command` | Test command | `text` | `unset` | user | opt-in | No | Run this command to verify the result. Only an operator can select the executable used to verify a run. |
| `test_plugins` | Installed test plugins | `"installed"` | `unset` | user | opt-in | No | Load installed plugins when running checks. Use this setting when the default does not suit the run. |
| `test_python` | Project test interpreter | `text` | `unset` | user | opt-in | No | Path to the interpreter used for checks. The default is inferred from the project and the host path. Used by run internals or controlled integrations. |
| `audit_chart_captions_each_turn` | Check chart captions at turn boundaries | `true, false` | `false` | advanced | opt-in | No | Enable with an explicit chart-caption audit hook bundle. The setting grants no hook authority. Use this to adjust the shipped behavior. |
| `check` | Check | `list[str]` | `[]` | advanced | opt-in | No | pytest file the engine runs as its public check, or an additional protected file for a generic command (repeatable) Use this setting when the default does not suit the run. |
| `check_required_file_operations` | Check required file operations before completion | `true, false` | `true` | advanced | on | No | Disable only to compare runs without the file-operation completion check. Use this to adjust the shipped behavior. |
| `check_stall_seconds` | Check inactivity timeout | `number` | `300.0` | advanced | on | No | Base seconds of inactivity before the host stops a check. The host may scale this wait under load. Available by default. |
| `check_validator` | Retire generated checks that contradict the task documents | `true, false` | `true` | advanced | on | No | Review each new acceptance witness against the task and its documents before saving it. Withhold a check only if the reviewer identifies a contradiction with exact quotes from both sources. The author gets one replacement attempt. Uncertain checks remain active. Review cannot pass checks or approve completion. Enabled in the hosted profile. A custom profile that omits this setting leaves it disabled. One review per witness and at most one follow-up for computed facts. Both count toward check_validator_max_calls. A replacement requires an extra author call and its own review. |
| `check_validator_max_calls` | Most validator calls in one run | `min 0, max 10000` | `40` | advanced | on | No | Validator side calls allowed per run, counting fact follow-ups. Checks reviewed after the budget is spent stay live. Bounds the cost and time of validation on tasks with many requirements. |
| `check_validator_max_tokens` | Output budget of one validator call | `min 256, max 65536` | `8000` | advanced | on | No | Completion tokens allowed for one validator answer, reasoning included. An answer that uses the whole budget counts as cut and keeps the check live. Leaves room for reasoning while bounding each call. |
| `check_validator_reasoning_effort` | Reasoning effort for the check validator | `"none", "minimal", "low", "medium", "high", "xhigh", "max"` | `"low"` | advanced | on | No | Lets the validator side call reason at this effort. With none, or with reasoning switched off for the profile, the validator makes no call and every check stays live. Without reasoning the validator caught few contradicting checks. Reasoning tokens on each validator call. |
| `check_visible_acceptance` | Check visible acceptance criteria before completion | `true, false` | `true` | advanced | on | No | Disable only to compare against submission without the visible acceptance check. Use this to adjust the shipped behavior. |
| `cross_file_existence_check` | Check referenced declarations | `"on", "off"` | `"off"` | advanced | opt-in | No | Check whether edits leave source references pointing at missing declarations. Takes effect when explicitly configured. |
| `cross_file_signature_check` | Check caller compatibility | `"on", "off"` | `"off"` | advanced | opt-in | No | Check whether an edit changes a declaration in a way its callers cannot use. Takes effect when explicitly configured. |
| `decomp_atoms` | Route generated check verdicts by exact node | `"off", "on"` | `"on"` | advanced | on | No | Queue witness construction failures and carry validated product failures to the solver. Enabled with generated test production unless explicitly configured. Requires host-validated public expectations for generated check evidence. Each exact node runs in a separate pytest process with at most one retry per tree revision. |
| `done_deferral` | Defer every completion call with open generated product failures | `"on", "off"` | `"on"` | advanced | opt-in | No | Show all failing nodes for up to three open clauses and summarize every remaining open clause after each refusal. Keep submission blocked while a generated product check still fails on the current tree. Each deferral uses another solver request within the run budget. |
| `focused_red` | Show one validated failing generated check in full on every request | `true, false` | `true` | advanced | on | No | While a generated witness check that the check validator rated consistent fails on the current tree, each request shows that one check in full: its source with the failing line marked and the observed and expected values from a verbose run. Other failing generated checks are only counted. The same check stays shown until it passes or is withdrawn. Checks the validator did not rate consistent are shown as before. Needs decoupled witnesses. Enabled in the shipped profile. A custom profile that omits this setting leaves it disabled. Up to 4 KiB of request text while a validated generated check fails; no extra model calls. |
| `include_check_assertions_in_subframes` | Show declared check assertions | `"off", "on"` | `"off"` | advanced | opt-in | No | Include relevant assertions from declared checks in the unit context. Takes effect when explicitly configured. |
| `preserve_requirement_occurrences` | Preserve requirement occurrences | `"on", "off"` | `"on"` | advanced | opt-in | No | Keep the exact requirement occurrences and record when they exceed the available space. Takes effect when explicitly configured. |
| `protected_test_glob` | Protected test glob | `list[str]` | `[]` | advanced | opt-in | No | also protect existing generic-runner test files matching this relative glob Use this setting when the default does not suit the run. |
| `public_check_cpu_seconds` | Check CPU time limit | `number` | `0.0` | advanced | opt-in | No | Maximum CPU seconds for a public check. Zero leaves the additional CPU limit unset. Takes effect when explicitly configured. |
| `refresh_visible_check_failures` | Refresh visible check failures after changes | `true, false` | `true` | advanced | on | No | Disable only to compare earlier handling of visible check results. Use this to adjust the shipped behavior. |
| `required_test_ledger` | Track baseline test outcomes | `"off", "on"` | `"on"` | advanced | opt-in | No | Compare required test outcomes before and after a change. Missing or incomplete reports remain unknown. Takes effect when explicitly configured. |
| `requirement_recheck` | Make the model check the task requirements once before completion | `"on", "off", "clauses", "clauses_diff"` | `"off"` | advanced | opt-in | No | Once per run, the first completion is refused and the model is asked to check the task's requirements against its change. on: a checklist of the task's sentences. clauses: the issue's own numbered clauses. clauses_diff: the numbered clauses plus the model's own product changes. Takes effect when explicitly configured. May add a model request. |
| `requirement_recheck_min_remaining_share` | Minimum share of provider sends remaining for a first-green requirement recheck | `min 0, max 1` | `0.25` | advanced | on | No | Set a fraction from zero to one for the clauses and clauses_diff modes. A value of zero or a run with no send cap uses the existing step guard alone. Invalid environment or profile values use 0.25. Preserves provider sends for completing a run that reaches green late. |
| `runner_kind` | Runner kind | `"auto", "pytest", "generic"` | `"auto"` | advanced | on | No | check runner kind (default: detect pytest from --test-cmd) Use this setting when the default does not suit the run. |
| `spec_extraction_guards` | Detect cut and empty requirement lists | `true, false` | `true` | advanced | on | No | Treat a reply that fills its output budget as cut. Retry with a larger budget when there is room. A single empty extraction gets one retry. Individual section groups may return empty lists. Enabled in the shipped profile. A custom profile that omits this setting leaves it disabled. Retries can add calls before the first turn. |
| `spec_extraction_reasoning_effort` | Reasoning effort for requirement extraction | `"none", "minimal", "low", "medium", "high", "xhigh", "max"` | `"low"` | advanced | on | No | Set the reasoning effort for requirement extraction independently. Set it to none to disable extraction reasoning. The hosted profile uses low effort. Profiles that omit the setting use none. Reasoning tokens on one or a few calls per run. |
| `spec_obligations_max_tokens` | First output budget for spec obligation extraction | `min 1` | `16000` | advanced | on | No | Limit the first extraction request to this many output tokens. A cut answer can retry with a larger budget when there is room. The engine starts at 6,000 tokens when the profile omits this setting. Tune extraction length independently of the solver output budget. |
| `spec_sources` | Read the documents a task points at for requirement extraction | `true, false` | `true` | advanced | on | No | Include eligible documents named in the task, the top-level README and documents they reference when extracting requirements and writing witnesses. Task references take priority. The selector filters test paths, hidden paths and recognized binaries. Enabled in the shipped profile. A custom profile that omits this setting leaves it disabled. Larger extraction and witness prompts. |
| `spec_sources_file_bytes` | Maximum bytes included from one referenced document | `min 1` | `12288` | advanced | on | No | Limit each document excerpt. StateFrame prefers a nearby line break and marks truncated text. Keeps one long document from filling the extraction prompt. |
| `spec_sources_max_sections` | Maximum initial section groups for extraction | `min 1` | `4` | advanced | on | No | Group document sections into at most this many initial requests. Groups can grow to meet the limit. Limit the number of initial extraction requests. Each group adds a request before the first turn. Retries can add more. |
| `spec_sources_section_bytes` | Target document bytes per extraction group | `min 1` | `2048` | advanced | on | No | Group larger documents at headings, paragraphs and lines, then combine the requirements. Groups can grow to meet the section limit. Allow focused extraction from sections of longer documents. Each group adds a request before the first turn. Retries can add more. |
| `spec_sources_total_bytes` | Maximum document content included with the task, in bytes | `min 1` | `16384` | advanced | on | No | Limit all document excerpts together. The task, headings and omission notices take additional space. Bounds extraction and witness prompt size. |
| `spec_witness_parallelism` | Maximum concurrent specification witness authoring calls | `min 1` | `3` | advanced | on | No | Set the maximum concurrent authoring calls across specification clauses. Use 1 for serial authoring. The shipped profile allows up to three concurrent authoring calls. Only used when independent specification witnesses are enabled. The number of ready clause groups bounds actual concurrency. |
| `spec_witnesses` | Use independent specification witnesses | `true, false` | `true` | advanced | on | No | Author and check independent acceptance witnesses for requirements in the task specification. Enabled in the shipped profile. A custom profile that omits this setting leaves it disabled. Authoring can use additional provider calls. |
| `visible_no_break` | Report regressions in previously passing visible pytest nodes | `"off", "on"` | `"on"` | advanced | on | No | After the first complete green public pytest check, rerun its passing nodes after product edits and send new failures with the next solver request. A product edit can break a previously green public check before the next explicit verification. One bounded pytest recheck per changed product revision, with a shared 120-second deadline. |
| `witness_decoupled` | Run advisory blind witnesses independently of the spec obligation ledger | `"on", "off"` | `"on"` | advanced | opt-in | No | With spec witnesses on and spec obligations off, start authoring after a public check passes on changed product and run the witnesses at each solver step. Opt in to witness feedback without making witness completion a submission gate. A witness repair may trigger a public check on the current revision. |
| `witness_execution` | Execute each independent witness by its exact pytest node | `"on", "off"` | `"off"` | advanced | on | No | Require current individual pytest receipts for independent witness credit. A suite receipt does not establish whether its witness nodes ran. Each independent witness runs in its own pytest process. |
| `witness_max_runs` | Maximum ordinary witness files started per revision | `min 0` | `12` | advanced | on | No | Start files without prior results first, then those waiting longest. Defer additional files and keep their results on the earlier revision. Bound test nodes and public rechecks run separately. Zero removes this limit. With either limit enabled, StateFrame can reuse results unaffected by an edit. |
| `witness_revision_budget_s` | Seconds for starting ordinary witness files per revision | `min 0` | `90.0` | advanced | on | No | Stop starting ordinary witness files when this time expires. An active file may finish later. Bound test nodes and public rechecks run separately. Zero removes this limit. Limit the time spent starting more checks after a change. |
| `check_arithmetic_units` | Compare units in failed numeric checks | `true, false` | `false` | experimental | opt-in | No | Enable when a numeric failure may mix different scales or storage units. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `compare_pytest_predictions` | Compare a pytest prediction with its observed result | `true, false` | `false` | experimental | opt-in | No | Enable to see mismatches for an exact pytest node in the request and run summary. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `honest_submit_regression` | Honest-submit regression gate | `"off", "on"` | `"off"` | experimental | opt-in | No | Refuse done while tests that passed at run start now fail; after three identical refusals, accept and disclose the remaining regression ids. Available for explicit evaluation. Compare task results, elapsed time, and model use before keeping this setting. |
| `reuse_only_passing_shared_checks` | Reuse only shared check results that pass | `true, false` | `false` | experimental | opt-in | No | Enable to compare worker behavior when failing checks must be repeated independently. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |

### Parallel work and subframes

`[parallel]`. Control how independent work runs in parallel.

| Key | Meaning | Choices | Default | Class | Status | Project file | When to change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `parallel` | Parallel execution | `text` | `"off"` | user | opt-in | Yes | Use off, auto, or a positive worker count. Use this setting when the default does not suit the run. |
| `deduplicate_parallel_dispatches` | Close parallel work after completion | `"on", "off"` | `"on"` | advanced | on | No | Remove the ability to start more subframes after a verified terminal result. Available by default. |
| `include_subframe_interface_documentation` | Check subframe interfaces | `"off", "on"` | `"off"` | advanced | opt-in | No | Check how a subframe edit affects its declared interface. Takes effect when explicitly configured. |
| `keep_parallel_context` | Resume subframe evidence in the parent | `"on", "off"` | `"on"` | advanced | on | No | Keep subframe-specific continuation information available to the parent run. Available by default. |
| `parallel_check_concurrency` | Concurrent subframe checks | `min 1` | `unset` | advanced | on | No | Maximum checks subframes may run at once. The host derives the default from its CPU count, between one and four. Takes effect when explicitly configured. |
| `parallel_cleanup_seconds` | Time allowed to clean up stopped subframes | `number` | `30.0` | advanced | on | No | Increase on a host that needs longer to close worker resources. Adjust when the selected run requires a different execution policy. |
| `parallel_host_response_seconds` | Time allowed for the parent to respond to a subframe | `number` | `300.0` | advanced | on | No | Increase for a host that needs a longer response window. Adjust when the selected run requires a different execution policy. |
| `parallel_inspect_seconds` | Time allowed to inspect a subframe result | `number` | `15.0` | advanced | on | No | Increase when inspecting a subframe result needs more time on the host. Adjust when the selected run requires a different execution policy. |
| `parallel_max_concurrent_subframes` | Maximum concurrent subframes | `min 1` | `4` | advanced | on | Yes | Set the maximum number of subframes active at once. Available by default. |
| `parallel_max_owned_source_bytes` | Parallel max owned source bytes | `min 1` | `24576` | advanced | on | Yes | Set the numeric limit for parallel max owned source bytes. Available by default. |
| `parallel_max_paths_per_subframe` | Parallel max paths per subframe | `min 1` | `6` | advanced | on | Yes | Set the numeric limit for parallel max paths per subframe. Available by default. |
| `parallel_max_paths_total` | Parallel max paths total | `min 1` | `24` | advanced | on | Yes | Set the numeric limit for parallel max paths total. Available by default. |
| `parallel_max_subframes` | Parallel max subframes | `min 1` | `6` | advanced | on | Yes | Set the numeric limit for parallel max subframes. Available by default. |
| `parallel_min_subframes` | Parallel min subframes | `min 1` | `2` | advanced | on | No | Set the numeric limit for parallel min subframes. Available by default. |
| `parallel_parent_reserve_requests` | Parallel parent reserve requests | `min 1` | `4` | advanced | on | No | Set the numeric limit for parallel parent reserve requests. Available by default. |
| `parallel_prepare_seconds` | Time allowed to prepare a subframe launch | `number` | `120.0` | advanced | on | No | Increase if worker setup needs more time on the host. Adjust when the selected run requires a different execution policy. |
| `parallel_slots` | Subframe slot pool | `text` | `unset` | advanced | opt-in | No | List the serving slots available for use by subframes. Takes effect when explicitly configured. |
| `parallel_subframe_max_requests` | Parallel subframe max requests | `min 1` | `12` | advanced | on | Yes | Set the numeric limit for parallel subframe max requests. Available by default. |
| `parallel_subframe_request_tokens` | Parallel subframe request tokens | `min 1` | `26675` | advanced | on | Yes | Set the numeric limit for parallel subframe request tokens. Available by default. |
| `parallel_suggest` | Suggest parallel work | `"on", "off"` | `"off"` | advanced | opt-in | No | Suggest parallel work when independent source and check pairs meet the configured limits. Takes effect when explicitly configured. |
| `parallel_suggest_backend` | Parallel suggestion endpoint category | `"auto", "hosted", "local", "unknown"` | `"auto"` | advanced | on | No | Override automatic classification of the serving endpoint for parallel suggestions. Available by default. |
| `parallel_suggest_edit_percent` | Estimated changed lines | `integer` | `25` | advanced | on | No | Expected percentage of source lines an edit will change. Available by default. |
| `parallel_suggest_input_share_percent` | Parallel suggestion input threshold | `integer` | `50` | advanced | on | No | Percentage of the parent input budget that projected inputs must exceed to trigger an input-based suggestion. Available by default. |
| `parallel_suggest_min_file_pairs` | Minimum parallel suggestion size | `integer` | `2` | advanced | on | No | Minimum number of independent units required to suggest parallel work. Available by default. |
| `parallel_suggest_tokens_per_edit_line` | Tokens per changed line | `integer` | `12` | advanced | on | No | Number of output tokens estimated for each changed line. Available by default. |
| `parallel_token_estimate_headroom_percent` | Subframe token estimation margin | `integer` | `10` | advanced | on | No | Percentage margin added to estimated subframe input tokens. Available by default. |
| `parallel_token_estimate_profile` | Subframe token estimation profile | `text` | `"auto"` | advanced | on | No | Select the source-size calibration used when admitting subframes. Available by default. |
| `parallel_watchdog_grace_seconds` | Grace period before stopping an overdue subframe | `number` | `60.0` | advanced | on | No | Increase if workers require a longer shutdown grace period. Adjust when the selected run requires a different execution policy. |
| `record_parallel_token_usage` | Subframe token usage observations | `"observe", "off"` | `"observe"` | advanced | on | No | Record estimates alongside reported usage for comparison. Available by default. |
| `reuse_stopped_subframe_edits` | Reuse stopped subframe edits | `"off", "on"` | `"off"` | advanced | opt-in | No | Offer eligible kept edits from a stopped subframe for ordinary commit checks. Takes effect when explicitly configured. |

### Chat and resume

`[chat]`. Configure interactive sessions and continued runs.

| Key | Meaning | Choices | Default | Class | Status | Project file | When to change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `checkpoint_after_completed_check` | Save checkpoints after completed checks | `true, false` | `false` | experimental | opt-in | No | Enable to compare save cost and recovery distance with checkpoint saving enabled. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |

### Speed

`[speed]`. Tune how work is scheduled and reused.

| Key | Meaning | Choices | Default | Class | Status | Project file | When to change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `best_checkpoint` | Deliver the best unsealed capture | `"on", "off"` | `unset` | advanced | on | No | For runs that end without a submission seal, deliver the best clean capture instead of the newest one. Captures are scored on parse and import, then on baseline tests that still pass. Unset means on: the host records the setting on each new run spec, and older specs without the key keep last-capture delivery. Host-only switch. Available by default. |
| `cache_shell_environment_identity` | Reuse command environment identity | `"on", "off"` | `"on"` | advanced | on | No | Reuse the identity of an unchanged command environment. Available by default. |
| `final_delivery_import` | Import-check the final delivery | `"off", "on"` | `"on"` | advanced | on | No | Imports every submodule of the selected local package and collects the task's visible pytest files in a bounded child process before terminal delivery. A failure gets one repair turn; otherwise the latest passing checkpoint is restored. Set off to keep pre-guard behavior. Available by default. |
| `final_delivery_import_timeout_seconds` | Idle window for one delivery import check | `min 0.1, max 300.0` | `10.0` | advanced | on | No | Seconds the import walk may go without starting another module before it is stopped, clamped to 0.1 through 300; a slow walk that keeps progressing is never stopped by it. Visible-test collection uses the same idle window per collector started. A timeout is journaled with module, elapsed and budget and does not trigger a retry. Custom profile only. Adjust for slow import graphs. |
| `length_cut_tool_refusal` | Refuse tool calls cut off by the output limit | `"off", "on"` | `"on"` | advanced | on | No | When a reply hits the output limit mid tool call, the cut calls are not applied. The model is asked to resend smaller edits. Set off to keep the previous behavior. Available by default. |
| `length_stop_budget` | Give a main turn more output room after it reasons to the length limit without acting | `"off", "on"` | `"on"` | advanced | on | No | When a main solver reply ends at the output limit with no tool call, the next main request gets a larger output window and a short note that carries the end of the cut reasoning, so the model continues instead of thinking from zero. A tool call returns the budget to normal. Set off to keep the previous behavior. Available by default. A raised request can spend up to the factor times the normal output budget, only after a length stop. |
| `length_stop_budget_factor` | Output budget multiplier after a length stop | `min 1, max 4` | `2` | advanced | on | No | Multiplier applied to the output budget for the request after a main reply ends at the length limit without a tool call. The raised budget never exceeds the configured maximum_output_tokens times this factor or the room left after the prompt, so keep that product within the provider's output limit. 1 keeps the budget and still carries the note. Use this to adjust the shipped behavior. |
| `length_stop_tail_chars` | Characters of cut reasoning carried after a length stop | `min 0, max 8000` | `2000` | advanced | on | No | How much of the end of the cut reasoning the continuation note quotes. 0 sends the note without a quote. Use this to adjust the shipped behavior. |
| `plateau_stop` | Stop the run when a window of main requests changed no product and turned no check red | `"off", "on"` | `"on"` | advanced | on | No | When the previous plateau_stop_window main requests (40 by default) changed no product file and no public check, auto-verify, witness or generated-test clause went newly red, the run stops cleanly and delivers the current workspace. A workspace with no checks has no red signal, so only product changes keep the run going. Set off to keep the previous behavior. Available by default. |
| `plateau_stop_window` | Main requests without change or new red before a plateau stop | `min 1, max 1000` | `40` | advanced | on | No | Number of consecutive main requests with no product change and no new red check that ends the run when the plateau stop is on. Use this to adjust the shipped behavior. |
| `prepare_work_during_model_response` | Overlap turn preparation | `"off", "on"` | `"off"` | advanced | opt-in | No | Start eligible turn preparation while generation is still in progress. Takes effect when explicitly configured. |
| `provider_probe_timeout_seconds` | Wait for one provider capability probe | `min 0.1, max 600.0` | `unset` | advanced | on | No | Seconds one GET /props or /slots probe attempt waits before it counts as a timeout, 0.1 through 600 (other values use 30). A slow answer still proves the capability; timeouts are retried with backoff. Custom profile only. Raise for heavily loaded servers. |
| `reuse_repository_analysis` | Reuse repository analysis within a turn | `"off", "on"` | `"off"` | advanced | opt-in | No | Reuse repository facts for the same view of the workspace within a turn. Takes effect when explicitly configured. |
| `reuse_startup_work` | Reuse verified startup work | `"off", "on"` | `"off"` | advanced | opt-in | No | Reuse startup checks from earlier runs when their inputs still match. The cache is updated after the first request is sealed. Takes effect when explicitly configured. |
| `scoped_required` | Keep the relevant scoped files whole when the scope cannot all fit | `"off", "on"` | `"on"` | advanced | on | No | When the editable files of a scoped task are too large to send whole, the files the checks and task point at stay in the request in full and the rest stay editable and are listed to read on demand. Set off to stop with a capacity error instead. Available by default. |
| `start_before_repository_analysis` | Minimal startup context | `"on", "off"` | `"off"` | advanced | opt-in | No | Begin with a smaller request and delay work until it is needed. Takes effect when explicitly configured. |
| `static_delivery_check` | Static check before a done request | `"off", "on"` | `"on"` | advanced | on | No | Runs a standard-library static package check in the same bounded child walk as the import check. A done request is refused, up to three times per run, when it finds unresolved free names or calls to missing methods on in-package classes. Set off to disable. Available by default. |
| `task_acceptance` | Host-verified acceptance for tasks with no check | `"off", "on"` | `"on"` | advanced | on | No | When a generic run has no tests, no --check or --check-cmd and no discovered build check, derive acceptance items from the task text: named files exist, quoted text is present or gone, changed files parse, and backticked commands the task says must pass run in the check sandbox. The host verifies them at the end (check source acceptance) and the model reviews the rest once; those are reported as attested, never host-verified. Set off to keep the unverified no-check behaviour. Available by default. Adds at most two short model turns (one self-review, one reopen) on no-check runs. |
| `turn_indexed_reads` | Use indexed source reads | `"off", "on"` | `"off"` | advanced | opt-in | No | Use the repository index to reduce repeated source scans. Takes effect when explicitly configured. |
| `answer_room_reserve` | Keep answer room under the thinking budget on llama.cpp requests | `true, false` | `true` | experimental | on | No | Caps an unbounded or oversized thinking budget at max_tokens minus a reserve (12000 when write tools are offered, 4096 otherwise) so the model cannot think past the whole output window and return an empty answer. Finite budgets that already fit are unchanged. Shipped on in r2hc3; set off to restore uncapped thinking budgets. Compare task results, elapsed time, and model use before keeping this setting. |
| `collect_continuation_anchors_once` | Collect continuation anchors in one pass | `true, false` | `false` | experimental | opt-in | No | Enable to compare continuation capture overhead when journal capture is active. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `compare_catalog_bytes_before_write` | Compare catalog bytes before rewriting them | `true, false` | `false` | experimental | opt-in | No | Enable to avoid rewriting equivalent serialized source catalog entries. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `first_green_disclosure_wire` | Deliver first-green disclosures to the solver | `"off", "on"` | `"off"` | experimental | opt-in | No | Carry each new first-green disclosure on the next solver request. Requires first-green disclosure to be enabled. Takes effect when explicitly configured. Compare task results, elapsed time, and model use before keeping this setting. |
| `keep_current_request_layout_only` | Limit layout measurement to the current request | `true, false` | `false` | experimental | opt-in | No | Enable to compare stable request measurement overhead. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `mg_bytes` | Shared micrograph block budget | `integer` | `1200` | experimental | opt-in | No | Maximum UTF-8 bytes for the combined micrograph block on one solver request. Invalid or non-positive values use 1200. Takes effect when explicitly configured. Compare task results, elapsed time, and model use before keeping this setting. |
| `mg_caller` | Show a caller after the first applied edit | `"off", "on"` | `"off"` | experimental | opt-in | No | Show a statically resolved caller and the state written by the called definition in or from the edited Python module. Takes effect when explicitly configured. Compare task results, elapsed time, and model use before keeping this setting. |
| `mg_invariant` | Show writes related to an issue invariant | `"off", "on"` | `"off"` | experimental | opt-in | No | After a Python module's first applied edit, show writes that match a numbered invariant in the issue. Takes effect when explicitly configured. Compare task results, elapsed time, and model use before keeping this setting. |
| `mg_red_owner` | Show traceback owners for failing pytest checks | `"off", "on"` | `"off"` | experimental | opt-in | No | Show product frames tied to failures in the current pytest receipt. Takes effect when explicitly configured. Compare task results, elapsed time, and model use before keeping this setting. |
| `mg_runnable_probe` | Suggest a test at first successful import | `"off", "on"` | `"off"` | experimental | opt-in | No | Suggest an interruption test when an edited Python operation named in a numbered issue clause first imports successfully in the check sandbox. Takes effect when explicitly configured. Compare task results, elapsed time, and model use before keeping this setting. |
| `read_first_bytes` | Byte budget for the read-first phase | `integer` | `unset` | experimental | opt-in | No | Maximum bytes of product and test source the read-first phase attaches. Unset, or a value that is not a positive integer, uses the default of 64000. Takes effect when explicitly configured. Compare task results, elapsed time, and model use before keeping this setting. |
| `read_first_form` | How the read-first phase is delivered | `"tools", "attach", "instruction"` | `"attach"` | experimental | opt-in | No | attach: one block after the task. tools: host-run read and run_tests turns (refused by the framefit5 working-set snapshot when a design note follows). instruction: one line in the task asking the model to read everything before editing. Used only when the read-first phase is on. Takes effect when explicitly configured. Compare task results, elapsed time, and model use before keeping this setting. |
| `read_first_phase` | Read the product code and tests before the first edit | `"off", "on"` | `"off"` | experimental | opt-in | No | Before the first solver request, attaches the change's product modules in import order, the public tests, and one run of the public tests on the unchanged starter. The block joins the stable request prefix and is never re-rendered. STATEFRAME_READ_FIRST_FORM chooses how it is delivered. Takes effect when explicitly configured. Compare task results, elapsed time, and model use before keeping this setting. |
| `read_first_request_share` | Share of the request byte ceiling the read-first block may fill | `number` | `unset` | experimental | opt-in | No | Fraction of the request byte ceiling the read-first attach may use, in (0, 1]. The frame, tool schemas and later turns need the rest. Unset, zero, negative, above 1 or non-numeric uses the default of 0.15. Used only when STATEFRAME_READ_FIRST_PHASE is on. Takes effect when explicitly configured. Compare task results, elapsed time, and model use before keeping this setting. |
| `remaining_sites` | Remaining sites | `"off", "on", "wire"` | `"off"` | experimental | opt-in | No | Select the remaining sites mode. Used by run internals or controlled integrations. Compare task results, elapsed time, and model use before keeping this setting. |
| `replan_after_degenerate_response` | Replan a request after a degenerate reply | `true, false` | `false` | experimental | opt-in | No | Enable to compare a fresh plan when the model returns repeated or otherwise unusable output. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `retry_degenerate_response_deterministically` | Try deterministic sampling after a degenerate reply | `true, false` | `false` | experimental | opt-in | No | Enable to compare recovery behavior for repeated or otherwise unusable model output. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `reuse_written_continuation_anchors` | Reuse anchors from recorded continuation writes | `true, false` | `false` | experimental | opt-in | No | Enable to compare continuation capture overhead during edits. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `skip_redundant_request_normalization` | Skip repeated normalization after allocation | `true, false` | `false` | experimental | opt-in | No | Enable to compare request assembly time when the working-set allocator owns the layout. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `skip_unchanged_catalog_writes` | Skip writes to an unchanged source catalog | `true, false` | `true` | experimental | opt-in | No | Enable to keep an unchanged catalog in place instead of serializing it again. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `store_catalog_entries_separately` | Store source catalog entries individually | `true, false` | `false` | experimental | opt-in | No | Enable to compare source catalog write volume on large repositories. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
| `testmaker` | Generate test atoms for issue clauses | `"off", "on"` | `"on"` | experimental | on | No | Generate tests in the background for clauses with a product-module owner at the first green public check. If no public check has passed, the turn limit and completion share one fallback attempt. Validated generated failures can surface untested behavior while the solver can still repair it. Adds model calls and scratch pytest runs. Compare task results, elapsed time, and model use before keeping this setting. |
| `testmaker_construction_check` | Check generated test construction before atom admission | `"off", "on"` | `"on"` | experimental | on | No | Refuse proven import, call, member and operation mismatches using the tested snapshot. Used when testmaker is on. Compare task results, elapsed time, and model use before keeping this setting. |
| `testmaker_filter` | Choose how generated test failures are filtered | `"lenient", "strict"` | `"lenient"` | experimental | opt-in | No | Lenient filtering excludes confirmed domain errors on invalid inputs. Strict filtering requires cross-generation agreement. Used when testmaker is on. Compare task results, elapsed time, and model use before keeping this setting. |
| `testmaker_grounding` | Require public evidence for generated test expectations | `"on", "off"` | `"on"` | experimental | on | No | Before atom admission, check each failing generated assertion against the issue and visible tests. Prevents unsupported generated expectations from becoming product failures. Compare task results, elapsed time, and model use before keeping this setting. |
| `testmaker_max_tokens` | Output token cap per test generation request | `integer` | `16000` | experimental | opt-in | No | Set a positive output token cap for each request made by testmaker. Used when testmaker is on. Compare task results, elapsed time, and model use before keeping this setting. |
| `xc_load` | Show changed Python import failures | `"off", "on"` | `"off"` | experimental | opt-in | No | Surface changed-module import failures from the cached ship-tree smoke result and static name or attribute findings after a clean import. Takes effect when explicitly configured. Compare task results, elapsed time, and model use before keeping this setting. |
| `xc_smoke` | Exercise changed Python entry points with visible fixtures | `"off", "on"` | `"off"` | experimental | opt-in | No | Use pinned original public tests to bind fixtures and exercise changed entry points in the check sandbox. Takes effect when explicitly configured. Compare task results, elapsed time, and model use before keeping this setting. |

### Storage and logs

`[storage]`. Choose what to keep and where to store it.

| Key | Meaning | Choices | Default | Class | Status | Project file | When to change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `home` | Installation directory | `text` | `unset` | user | opt-in | No | Directory for StateFrame identity, run data, and persistent state. Defaults to the current user’s .stateframe directory. Takes effect when explicitly configured. |
| `keep_checkpoints` | Keep finished-run checkpoints | `true, false` | `false` | user | opt-in | No | Retain saved checkpoints after a run finishes. Takes effect when explicitly configured. |
| `keep_run_environment` | Keep finished-run environments | `true, false` | `false` | user | opt-in | No | Retain the run’s isolated environment after completion. Takes effect when explicitly configured. Retained environments use local disk space. |
| `atomic_journal_and_checkpoint_writes` | Atomic turn publication | `"off", "on"` | `"off"` | advanced | opt-in | No | Publish related turn records as one durable unit. Takes effect when explicitly configured. |
| `checkpoint` | Run checkpoints | `"off", "save", "probe"` | `"save"` | advanced | on | No | Save signed snapshots during a run so an eligible resume can restore recent state. Available by default. Snapshots use local disk space. |
| `checkpoint_background_writes` | Background checkpoint writes | `"off", "on"` | `"on"` | advanced | on | No | Write run checkpoints in a background worker. Available by default. |
| `checkpoint_interval_steps` | Checkpoint frequency | `integer` | `1` | advanced | on | No | Number of engine steps between checkpoint attempts. Available by default. |
| `checkpoint_min_free_bytes` | Minimum free space for checkpoints | `integer` | `unset` | advanced | opt-in | No | Set the minimum free disk space for a checkpoint in bytes. Unset derives the threshold from snapshot size. Takes effect when explicitly configured. |
| `checkpoint_retention_count` | Checkpoint retention count | `integer` | `2` | advanced | on | No | Number of recent snapshots to retain per run. Available by default. |
| `checkpoint_restore` | Checkpoint restoration path | `text` | `unset` | advanced | opt-in | No | Path to the snapshot selected for a resumed run. Takes effect when explicitly configured. |
| `environment_cache_max_gigabytes` | Environment seed storage limit | `number` | `10.0` | advanced | on | No | Maximum size of the shared environment seed cache in decimal gigabytes. Zero skips size-based eviction. Available by default. |
| `environment_seed_root` | Shared environment seed root | `text` | `""` | advanced | on | No | Absolute directory, owned by you and not writable by others, that holds one shared env-seeds store for every run on this host. Unset keeps seeds under each run's StateFrame home. Available by default. |
| `run_environment_setup` | Environment creation policy | `"auto", "copy"` | `"auto"` | advanced | on | No | Choose between sharing a reusable, read-only environment seed and making a private copy. Available by default. |
| `store_reusable_workspace_snapshots` | Object-backed workspace snapshots | `"on", "off"` | `"off"` | advanced | opt-in | No | Store reusable workspace records as content-addressed objects. Takes effect when explicitly configured. |

### Observability

`[observability]`. Choose which measurements to collect or export.

| Key | Meaning | Choices | Default | Class | Status | Project file | When to change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `log_level` | Diagnostic log level | `"error", "warn", "info", "debug"` | `"warn"` | user | on | No | Minimum severity to print for diagnostics. Available by default. |
| `label_model_requests` | Label outgoing requests | `"off", "on"` | `"off"` | advanced | opt-in | No | Include the send and attempt indices as request headers. Takes effect when explicitly configured. |
| `record_request_authorship` | Host-written request attribution | `"off", "shadow", "on"` | `"off"` | advanced | opt-in | No | Record which parts of a request StateFrame wrote. Takes effect when explicitly configured. |
| `reuse_result_delivery_evidence` | Record request delivery proofs | `"off", "on"` | `"off"` | advanced | opt-in | No | Record evidence of the assembled request and its delivery. Takes effect when explicitly configured. |
| `telemetry_endpoint` | Choose the server that receives telemetry. | `text` | `"http://127.0.0.1:4318"` | advanced | on | No | Choose the server that receives telemetry. An operator must approve where telemetry is sent. |
| `telemetry_export_enabled` | Whether telemetry export is enabled. | `true, false` | `true` | advanced | on | No | Set whether telemetry export is enabled. An operator must approve whether telemetry is exported. |
| `telemetry_export_timeout_milliseconds` | Set the timeout for each trace export request. | `min 100, max 30000` | `10000` | advanced | on | No | Set the timeout for each trace export request. Use this setting when the default does not suit the run. |
| `telemetry_include_cost` | Include estimated model costs in exported telemetry. | `true, false` | `false` | advanced | opt-in | No | Include estimated model costs in exported telemetry. Use this setting when the default does not suit the run. |
| `telemetry_phase_spans` | Include phase timing spans in trace export | `true, false` | `false` | advanced | opt-in | No | Enable to export journal-bounded timing for frame assembly, provider waits, tools and checks. Use this to adjust the shipped behavior. |
| `telemetry_trace_compression` | Choose compression for exported traces. | `"none", "gzip"` | `"none"` | advanced | on | No | Choose compression for exported traces. Use this setting when the default does not suit the run. |
| `telemetry_trace_endpoint` | Choose the complete destination URL for traces. | `text` | `unset` | advanced | opt-in | No | Choose the complete destination URL for traces. An operator must approve where traces are sent. |
| `telemetry_trace_exporter` | Choose the trace export format or disable trace export. | `"otlp", "none"` | `"otlp"` | advanced | on | No | Choose the trace export format or disable trace export. Use this setting when the default does not suit the run. |
| `telemetry_trace_protocol` | Choose the transport protocol for traces. | `"http/protobuf", "http/json"` | `"http/protobuf"` | advanced | on | No | Choose the transport protocol for traces. Use this setting when the default does not suit the run. |
| `telemetry_trace_sampler` | Choose which traces to export. | `"always_on", "always_off", "traceidratio"` | `"always_on"` | advanced | on | No | Choose which traces to export. Use this setting when the default does not suit the run. |
| `telemetry_trace_sampling_ratio` | Set the fraction of traces selected by proportional sampling. | `text` | `"1"` | advanced | on | No | Set the fraction of traces selected by proportional sampling. Use this setting when the default does not suit the run. |
| `turn_timing` | Record turn timings | `"off", "on"` | `"on"` | advanced | on | No | Record timing for the work performed around each model request. Available by default. |
| `fl_checkpoint_capture` | Record settled-run snapshots | `"on", "off"` | `"on"` | experimental | on | No | Record a bounded diagnostic snapshot at selected settled steps. Available for explicit evaluation. Compare task results, elapsed time, and model use before keeping this setting. |
| `route_settings_evidence` | Report effective numeric route settings on requested probes | `true, false` | `false` | experimental | opt-in | No | Enable for a task-declared route configuration probe to show values and their sources in the frame. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |

### Security and network

`[security]`. Control access to the host and network.

| Key | Meaning | Choices | Default | Class | Status | Project file | When to change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `allow_remote_endpoint` | Remote model endpoints | `true, false` | `false` | advanced | opt-in | No | Permit requests to model endpoints outside the local machine. Allows requests to leave the local machine; remote endpoints require operator approval. |
| `route_advisory_decision_allow_remote` | Advisory decision route remote endpoint permission | `"false", "true"` | `unset` | advanced | opt-in | No | Set the remote endpoint permission for the advisory decision route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_advisory_decision_endpoint_key_environment_variable` | Advisory decision route credential variable name | `text` | `unset` | advanced | opt-in | No | Set the credential variable name for the advisory decision route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_edit_allow_remote` | Edit route remote endpoint permission | `"false", "true"` | `unset` | advanced | opt-in | No | Set the remote endpoint permission for the edit route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_edit_endpoint_key_environment_variable` | Edit route credential variable name | `text` | `unset` | advanced | opt-in | No | Set the credential variable name for the edit route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_finish_allow_remote` | Finish route remote endpoint permission | `"false", "true"` | `unset` | advanced | opt-in | No | Set the remote endpoint permission for the finish route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_finish_endpoint_key_environment_variable` | Finish route credential variable name | `text` | `unset` | advanced | opt-in | No | Set the credential variable name for the finish route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_plan_allow_remote` | Plan route remote endpoint permission | `"false", "true"` | `unset` | advanced | opt-in | No | Set the remote endpoint permission for the plan route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_plan_endpoint_key_environment_variable` | Plan route credential variable name | `text` | `unset` | advanced | opt-in | No | Set the credential variable name for the plan route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_read_allow_remote` | Read route remote endpoint permission | `"false", "true"` | `unset` | advanced | opt-in | No | Set the remote endpoint permission for the read route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_read_endpoint_key_environment_variable` | Read route credential variable name | `text` | `unset` | advanced | opt-in | No | Set the credential variable name for the read route. An unset route field inherits its base value. Takes effect when explicitly configured. |
| `route_unit_allow_remote` | Subframe route remote endpoint permission | `"false", "true"` | `unset` | advanced | opt-in | No | Set the remote endpoint permission for the subframe route. An unset route field inherits its base value. Route files also support class-specific overrides. Takes effect when explicitly configured. |
| `route_unit_endpoint_key_environment_variable` | Subframe route credential variable name | `text` | `unset` | advanced | opt-in | No | Set the credential variable name for the subframe route. An unset route field inherits its base value. Route files also support class-specific overrides. Takes effect when explicitly configured. |

### Experimental

`[experimental]`. Try settings that are still being evaluated.

| Key | Meaning | Choices | Default | Class | Status | Project file | When to change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `zero_progress_nudge_step` | Progress reminder step | `integer` | `35` | advanced | opt-in | No | Step at which to remind the model after a run with no edits or checks. Takes effect when explicitly configured. |
| `compact_batch_check_receipts` | Compact batch check receipts | `"off", "on"` | `"off"` | experimental | opt-in | No | Shorten repeated native batch test failure output to leave room for the tool menu in the next request. Available for explicit evaluation. Compare task results, elapsed time, and model use before keeping this setting. |
| `example_slots` | Annotated task examples | `"off", "on"` | `"off"` | experimental | opt-in | No | Show one annotated task example when the brief identifies a runtime input occurrence and the request has room. Available for explicit evaluation. Compare task results, elapsed time, and model use before keeping this setting. |
| `exception_cause_excerpt` | Python cause excerpts | `"off", "on"` | `"off"` | experimental | opt-in | No | Show hidden Python direct causes and their repository locations in failed whole-command replies. Available for explicit evaluation. Compare task results, elapsed time, and model use before keeping this setting. |
| `impacted_suite` | Impacted-suite receipt | `"off", "on"` | `"on"` | experimental | opt-in | No | Rerun the repository's own tests (host witnesses set aside, no -x) when a broad run stops at collection, and append the result. Available for explicit evaluation. Compare task results, elapsed time, and model use before keeping this setting. |
| `micrograph` | Compact dependency relationships | `"on", "off"` | `"off"` | experimental | opt-in | No | Provide a compact view of relationships between relevant source declarations. Available for explicit evaluation. Compare task results, elapsed time, and model use before keeping this setting. |
| `qgates` | Question gates | `"off", "on"` | `"off"` | experimental | opt-in | No | Ask bounded questions at intake and before the first edit. Available for explicit evaluation. Compare task results, elapsed time, and model use before keeping this setting. |
| `r200_f060_read_only_view` | Read-only Markdown opener view | `"off", "on"` | `"off"` | experimental | opt-in | No | Open Markdown files in a read-only view with source lines and a file digest; handle dates and tables conservatively. Available for explicit evaluation. Compare task results, elapsed time, and model use before keeping this setting. |
| `r200_f094_write_figures_sentence` | Source-backed figure comparison sentence | `"off", "on"` | `"off"` | experimental | opt-in | No | Draft a source-backed comparison sentence before choosing a figure renderer; omit it if it exceeds the skill catalog budget. Available for explicit evaluation. Compare task results, elapsed time, and model use before keeping this setting. |
| `report_chronology` | Chronology for out-of-order bug reports | `"off", "on"` | `"off"` | experimental | opt-in | No | Pair an out-of-order bug report with a chronology of source quotes and mark unsupported transitions unknown. Available for explicit evaluation. Compare task results, elapsed time, and model use before keeping this setting. |
| `report_denominators` | Source-bound report denominators | `"off", "on"` | `"off"` | experimental | opt-in | No | Report CSV counts with numerator, observed denominator, eligible population, and exclusion reasons. Available for explicit evaluation. Compare task results, elapsed time, and model use before keeping this setting. |
| `scan_stat_memo` | Workspace scan digest reuse | `"off", "on"` | `"off"` | experimental | opt-in | No | Reuse a verified digest for a stable regular file within the same process and workspace after a read lease confirms its identity. Available for explicit evaluation. Compare task results, elapsed time, and model use before keeping this setting. |
| `schedule_witness` | Preserve test scratch files | `"off", "on"` | `"off"` | experimental | opt-in | No | With --in-place, preserve pre-existing .test-tmp files when the verified candidate omits them. Available for explicit evaluation. Compare task results, elapsed time, and model use before keeping this setting. |
| `task_guidance_mode` | Select the task guidance used for research runs | `"off", "neither", "ordering", "result_check", "both"` | `"off"` | experimental | opt-in | No | Choose ordering, result checking or both to compare their effect on a controlled run. Enable selectively and compare the run evidence before relying on it. Compare task results, elapsed time, and model use before keeping this setting. |
