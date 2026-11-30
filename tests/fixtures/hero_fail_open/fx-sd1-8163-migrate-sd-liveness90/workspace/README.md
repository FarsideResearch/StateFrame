# Profile schema migration example

This standard-library-only package stores a profile's normalized public view
while keeping its physical row format behind `ProfileRepository`. The initial
schema has one `display_name` field; schema version 2 has `first_name` and
`last_name` fields. The codec trims and collapses whitespace, keeps the first
token as the first name, and stores all remaining tokens as the last name.

## Layout

- `migration/types.py` defines profile, schema, and progress value objects.
- `migration/codec.py` contains canonical name conversion rules.
- `migration/store.py` provides synchronized rows and atomic mutation batches.
- `migration/schema.py` exposes the physical columns for the active version.
- `migration/repository.py` provides profile CRUD independent of the row shape.
- `migration/runner.py` contains the existing offline conversion operation.
- `tests/` verifies storage, repository, codec, and migration behavior.

## Current migration behavior

`OfflineMigration.run()` converts all rows in a single transaction, advances
the schema version only after every row converts, and returns the number of
converted rows. A second run after success is a no-op. If a row is malformed
or the transaction fails before commit, rows and schema version stay at their
previous values. The in-memory store can inject a one-time failure at a
transaction boundary for deterministic crash tests.

Run the existing suite from this directory with:

```sh
python3 -m unittest
```
