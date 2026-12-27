# Backend implementation notes

The original process dictionary discarded datasets and jobs on restart. A name-derived
path allowed model replacement. Listing deserialized every artifact. Saving mutated the
evaluated estimator and reused old metrics and a truncated pre-refit sample. The tester
ignored categorical drift, returned zero for constant shifts and cast partial outcomes
to integers. Scoring silently filled missing columns. Provider auto-selection could use
a server credential with a request-supplied URL.

## Implementation

- src/storage.py contains ordered transactional SQLite migrations (PRAGMA user_version).
  Migration 1 creates records(seq,workspace,kind,id,data,artifact,digest), uniqueness
  on workspace/kind/id and history and model lookup indexes. JSON holds metadata.
  Binary files have server-generated exclusive names. Writes flush before record commit.
  SHA-256 verification precedes loading. Model and run dependency versions must match.
  A checksum detects corruption. A writer controlling the database can replace both
  digest and serialized code. Only trust service-owned storage.
- src/runs.py persists jobs, split positions and fitted candidates. Restore reconstructs
  inputs from immutable snapshots using the training preprocessing contract. Keep this
  aligned with Agent 1 and preserve transformer import paths. No public split positions.
  Startup fails unfinished jobs. Cancellation suppresses publication after fitting.
  Training uses the local thread pool. There is no durable worker queue or mid-fit stop.
- src/registry.py allocates versions under BEGIN IMMEDIATE and audits transitions.
  Existing imports from modeler remain available. Audit and model updates commit together.
  A crash or rollback can leave unreferenced files. Large writes serialize in SQLite.
- src/reference.py, reconcile.py, tester.py and simulator.py share fixed reference
  populations and input checks. HTTP scoring rejects more than half of retained inputs
  missing in any row. Direct Python individual simulation preserves sparse exploratory
  cases with warnings. Fully empty retained inputs always fail. Out-of-reference ranges
  and unknown categories warn. No business-specific hard bounds are inferred.
- Advisor recommendations remain suggestions. Only server configuration enables a
  provider. Aggregate prompts omit raw previews, category names and free-form context.
  Offline failures use built-in text. Treat generated prose as untrusted.
- Frontend integrations should use explicit run and export IDs, render nullable metrics,
  display warnings, and use a same-origin proxy. The original UI can still request a
  refit. Workspace IDs are routing keys. Add real authentication, workspace authorization,
  resource quotas and independent approval controls before shared deployment.

Tests in tests/test_backend.py cover restart, job recovery, version consistency, isolation,
integrity failure, offline behavior, API workflows and drift edge cases. Run the full
suite as described in README. External provider calls and production load are untested.
