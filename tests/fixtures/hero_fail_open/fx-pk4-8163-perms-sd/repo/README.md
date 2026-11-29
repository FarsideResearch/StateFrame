# Vaultdocs

Vaultdocs is a small in-memory document service used by a fictional field
archive. It models workspaces, folders, documents, optimistic edits, audit
events, identity groups, and ordered batch requests. It uses only the Python
standard library.

The repository is intentionally the pre-feature document API. Callers of
`DocumentAPI` are trusted services; the companion issue asks for a separately
usable authorization boundary over these operations.

## Run

From this directory:

```sh
python3 -m unittest
```

There are no runtime dependencies or generated files. IDs may be supplied by
callers to make integrations and tests reproducible; omitted IDs are generated
by the service. The in-memory repository is safe for concurrent calls and
returns immutable snapshots rather than live mutable objects.

## Layout

- `vaultdocs.models` contains immutable values exchanged by the API.
- `vaultdocs.storage` owns document and folder state.
- `vaultdocs.document_api` provides validated document operations.
- `vaultdocs.batch` runs independent operations in request order.
- `vaultdocs.identity` maintains workspace users and groups.
- `vaultdocs.audit` records document activity with an injected clock.

Batch calls are bounded and continue after an individual request fails. A
batch is not a transaction: successful earlier operations remain committed if
a later operation fails.
