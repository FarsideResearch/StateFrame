# F070 live evidence

The F070 test module has two live-evidence checks. They run when their evidence
files are present and skip with a pointer to this page when the files are
absent. Neither file belongs in the default suite until it has been produced by
the stated human reading or live model run.

Both files belong beside the existing F070 fixtures:

`tests/fixtures/r200_f070_turn_captions_central/`

## Human blind readings

Save the real reader's result as:

`tests/fixtures/r200_f070_turn_captions_central/blind-human-readings.json`

Present the four charts in `blind-readback.html` at native size, without showing
the reader the caption or source rows. Record one reading for each chart, in
display order. The top-level object must have:

- `schema`: `stateframe-r200-f070-blind-human-readings/1`
- `protocol`: `masked native-size chart only; caption and source hidden`
- `blind`: `true`
- `reader_id`: a non-empty reader identifier
- `readings`: exactly four objects, with `chart` numbered 1 through 4,
  `answer` an integer or `null`, a non-empty `trace`, and `mark` set to
  `upper`, `lower`, `axis`, or `cannot tell`
- `scores`: the score object computed from those readings by
  `tests/fixtures/r200_f070_turn_captions_central/score_readback.py`, with
  `assigned`, `abstentions`, `answer_matches`, `mark_matches`,
  `attribution_matches`, and `correct_source_answers` counts

For example, pass a JSON file containing the `readings` array to:

```sh
python3 tests/fixtures/r200_f070_turn_captions_central/score_readback.py readings.json
```

Copy the printed score object into the top-level `scores` field. The test checks
that it matches the receipts and the reader's entries.

## Live A3B repair comparison

Run the comparison against the live local A3B chat-completion endpoint. The
runner captures the model's first responses for all three feedback arms, with
faulty and clean controls, and writes the result directly to:

`tests/fixtures/r200_f070_turn_captions_central/repair-comparison.json`

Feedback token counts also require `POST <endpoint with trailing /v1 removed>/tokenize`
with JSON `{"content": "<feedback>"}`. For example, passing
`--endpoint http://127.0.0.1:8080/v1` results in
`POST http://127.0.0.1:8080/tokenize`.
When `STATEFRAME_API_KEY` is set, the runner sends it as a bearer token.

For example, with the endpoint and model configured in the environment:

```sh
python3 tests/fixtures/r200_f070_turn_captions_central/run_repair_comparison.py \
  --endpoint "$STATEFRAME_ENDPOINT" \
  --model "$STATEFRAME_MODEL" \
  --output tests/fixtures/r200_f070_turn_captions_central/repair-comparison.json
```

The runner requires a live endpoint and model and makes 48 first-response
requests. It writes schema `stateframe-r200-f070-repair-comparison/1` with
`evidence` set to `live local chat-completion first responses`, a non-empty
`model`, `temperature` 0, `request_count` 48, an `arms` list, and 48 `trials`.
Each trial retains its `arm`, `condition`, request messages, raw response with
choices and a non-empty response ID, and `edit_status`; the report also includes
the question and summary. The test checks that every arm has eight faulty and
eight clean trials. Keep the runner's output intact; the check is intended to
validate evidence from the live run.
