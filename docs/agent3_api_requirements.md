# Integration notes

The current contract covers the guided workflow including background jobs, versioned saves, independent validation, history, registry transitions and scoped downloads. No backend change is required for the tested path. The following extensions would improve continuity and governance.

| Priority | Endpoint and request | Expected response and business need | Current behavior |
|---|---|---|---|
| High | Extend POST /api/ingest/demo and dataset history with server-assigned provenance, carried into models | source_kind, seed, source_dataset_id and synthetic flag prevent synthetic evidence from being mistaken for operational validation | Generated dataset names start with Synthetic. Users must verify origins and independence |
| High | POST /api/v1/drafts with dataset_id, event_definition, column_roles, exclusions, config and optional job_id | draft_id, updated_at, revision and saved fields support auditable cross-device resumption | Tab session stores setup and completed run ID |
| Medium | Extend GET /api/v1/jobs/{id} with stage, completed_candidates and active_candidate | Identify slow stages and partial failures during waiting | Show actual job state and selected candidates without timing estimates |
| Medium | GET /api/v1/alerts?state=open | items with model_id, report_id, severity, reason and date for a portfolio review queue | Report alerts and history are reviewed per model |
| Medium | POST /api/v1/schema-check with model_id and dataset_id | Return mismatched types, unknown levels and affected counts before scoring | Match headers first and inspect returned alignment warnings after submission |

The interface uses the latest workspace dataset list and recent per-version reports. Dedicated workspace administration, experiment management, server job cancellation and full registry audit browsing remain outside this UI. The contract already provides related endpoints.
