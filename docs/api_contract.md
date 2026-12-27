# Risk Studio API

All endpoints below are implemented. The server provides request schemas and defaults at
`/docs` and `/openapi.json`. Use same-origin requests or a development reverse proxy.
POST JSON with Content-Length. Send `X-Workspace-ID` on **every** request including downloads.
Omission selects `local`. This is a trusted single-operator installation. Workspace IDs do
not authenticate a caller. IDs are opaque strings. Resource records include id and UTC created_at.

Success is 200 unless indicated. Errors have the form
`{"code":"http_422","detail":"Invalid numeric feature"}`.
404 means missing or outside workspace, 409 conflicting operation, 411 missing length,
413 size limit, 422 invalid input or transition, 500 internal or artifact failure.
Nullable metrics and undefined ratios serialize as null. PD and threshold values are fractions.
Fields ending in _pct are percentages.

## Workspace and ingestion

| Method and path | Request | Result |
|---|---|---|
| POST /api/v1/workspaces | {"name":"Development"} in local | 201 record with id and name |
| POST /api/v1/experiments | {"name":"Challengers"} | 201 record |
| GET /api/workspace | none | datasets (latest 100), registered_models, model_catalog |
| GET /api/v1/history/{kind} | limit 1–100, offset from 0, optional model_id | {"items":[]} newest first |
| GET /api/v1/history/{kind}/{id} | none | single record without binary data |
| POST /api/ingest/demo | {"dataset_name":"demo","n_rows":500,"drift":0} | dataset envelope |
| POST /api/ingest/upload-csv | dataset_name, csv_content string, optional duration_cols array | dataset envelope |
| POST /api/ingest/flatten-json | json_content string, optional dataset_name and subscriber_filter | dataset envelope |
| POST /api/eda | dataset_id, optional target_col | rows, cols, column_profiles, preview, histograms, correlation and target_distribution |
| POST /api/advisor/recommend-setup | same as EDA | source, recommendations, rationale and advice_markdown |
| POST /api/advisor/explain-param | topic, optional context | source, topic and explanation |

Kinds are workspaces (local catalog), datasets, experiments, jobs, runs, models, validations,
monitoring, simulations, exports and audit. Use model_id filtering on version-specific
reports and exports. A dataset response is {"dataset":{"dataset_id":"…","name":"demo",
"rows":500,"cols":2,"columns":["age","default"],"dtypes":{"age":"int64","default":"int64"}}}
with additional record fields. Repeated names create fresh IDs. The legacy sample_credit_1000
alias is reserved for the automatically initialized demo.

## Development and registration

POST /api/modeler/run returns a Run synchronously. POST /api/v1/jobs returns a Job (202).
Both accept the same body, for example

```json
{"dataset_id":"…","target_col":"default","date_col":"app_date","id_col":"app_id",
 "models":["LR"],"cv_folds":3,"tune":false,"drop_cols":["gender"],"seed":384}
```

Supply experiment_id to reuse an experiment. Otherwise each submission starts one.
ModelerRunReq in OpenAPI covers categorical_cols, duration_cols, filters, split_mode,
group_col, train_fraction, calibration, calibration_fraction, min_class_count,
min_frequency, custom_params, custom_tune_grid and scoring_metric.
With tune enabled, tune_scope accepts best (default), top3 or all. A specific
tune_model_code overrides scope. Each model gets up to iterations distinct
settings (maximum 100). The tuning object records targets and skipped models.
trials records settings, model_code, validation score or failure and selection.
tuned_comparisons contains matched baseline and tuned metrics. tuned_comparison
retains the first successful comparison for existing clients.

GET /api/v1/jobs/{id} returns state, training_config, experiment_id, progress,
run_id on success and error on failure. Progress is 0 queued, null running and 100
succeeded. POST /api/v1/jobs/{id}/cancel discards pending results (cancelled).
A restart marks unfinished work failed. Resubmit the saved configuration and experiment_id.
GET /api/v1/history/runs/{run_id} returns the Run including leaderboard, detailed,
selection_audit, recommendation, quality_warnings, trials, failures, train_rows and
test_rows. Check candidate failures even on success. Use cv_score with scoring_metric.

POST /api/modeler/save accepts
`{"run_id":"…","candidate_id":"LR","model_name":"Baseline","description":"First review","refit_on_full":false}`.
Returns saved and registered_models. Model metadata includes model_id (unique version ID),
version (per name), parent_model_id, stage, status, run_id, experiment_id, dataset_id,
training_config, feature_cols, retained_features, feature_schema, parameters, metrics,
metrics_provenance, detailed_eval, reference_population, training_date_range, calibration,
software, validation_status and approval_history. A full refit returns the child with
empty metrics. Fetch the evaluated parent by parent_model_id. Calibrated refits return 422.

## Validation and monitoring

POST /api/tester/run or POST /api/v1/validations accepts for example

```json
{"model_id":"…","dataset_id":"…","target_col":"default","date_col":"app_date",
 "segment_col":"housing","period":"Q","approve_cutoff_pd":0.2,"warn":0.1,
 "alert":0.25,"warn_severity":"warning","alert_severity":"critical","min_sample":30}
```

Validation requires a registered dataset. Monitoring accepts exactly one of dataset_id,
csv_content or use_demo_oot=true. Optional drift applies to demo. Period M or Q.
Severity choices are info, warning and critical. Optional compare_model_id adds comparison
on the same rows. Report fields include id, model_id, version, settings, score_psi,
psi_status, alerts, csi_table, score_distribution, overall_metrics, trend_analysis,
segment_breakdown, calibration, threshold_sweep, warnings and ai_memo. Previous report
summary and current-minus-previous changes appear when available for the same version.
Check observed_count, small_sample and has_target before displaying outcomes.
POST /api/v1/models/{id}/status accepts
`{"status":"approved","validation_id":"…","reason":"Reviewed validation and data coverage"}`
and returns updated model metadata. See model_governance.md for transitions.

## Scenarios and export

POST /api/simulator/individual takes model_id, inputs keyed by feature, optional threshold,
sensitivity_feature and changes (multiple retained variables). Returns pd_probability,
credit_score, predicted_class, drivers, explanation_method, sensitivity_curve, policy,
schema_alignment, warnings and optionally modified and pd_delta.
POST /api/simulator/bulk accepts for example
`{"model_id":"…","dataset_id":"…","id_col":"app_id","approve_max_pd":0.2,"review_max_pd":0.35,"policies":[{"approve_max_pd":0.15,"review_max_pd":0.3}]}`.
Replace dataset_id with csv_content or use_demo_bulk=true. Response includes export_id,
summary.decision_counts, scenarios, policy.version, total_rows, preview_rows, pd_histogram,
schema_alignment and warnings such as {"code":"unseen_category","feature":"housing","count":4}.
GET /api/simulator/download?export_id=… returns CSV with record_id, predicted_pd,
credit_score and decision. Use fetch with workspace headers for non-default workspaces.

Legacy clients may omit run_id or export_id for the latest completed workspace result.
Always specify IDs for concurrent work. The original UI explicitly requests full refitting.
Legacy llm_config cannot set server credentials or destinations. No proposed routes are
required for the workflows above.

## Data interpretation v1

CSV ingest stores source cells as strings. The dataset envelope includes
`raw_csv`. Its `dtypes` describe storage. Use POST /api/eda to inspect the
analytical types. It accepts optional id_col, date_col and data_schema alongside
dataset_id and target_col. It returns raw_preview, analytical preview,
data_schema.columns and conversion_audit keyed by the original column names.
Only the review includes raw examples and one-based problem_rows.

POST /api/modeler/run and POST /api/v1/jobs accept the same optional
data_schema. Send overrides only for automatic development-only inference.
Supplying logical_type explicitly locks that type, including when copying a
complete reviewed schema. For example, include this property in the request.

```json
{
  "data_schema": {
    "version": 1,
    "defaults": {
      "numeric": "median", "categorical": "missing",
      "missing_tokens": ["NULL", "null", "NaN", "N/A", "None"],
      "invalid": "convert_to_missing"
    },
    "columns": {
      "application_id": {"role": "application_id"},
      "customer_id": {"role": "customer_id"},
      "start": {"role": "date", "date_format": "%d/%m/%Y"},
      "salary": {"logical_type": "decimal", "thousands": ",",
                 "missing_tokens": ["NULL", "-999"], "indicator": true},
      "employment": {"logical_type": "numeric_category", "unknown": "ignore"},
      "tenure": {"logical_type": "duration", "unit": "years"},
      "comment": {"role": "excluded"}
    }
  }
}
```

The existing target_col remains required for training. Roles include predictor,
excluded, target, application_id, customer_id and date. Use group_col separately
for grouped validation. Existing duration_cols and categorical_cols remain
supported. Explicit logical_type takes precedence for predictors.

Runs and registered versions include data_schema and conversion_audit.
selection_audit.treatment records actual fitted fills and indicators. The
existing feature_schema still describes form fields. Scoring requests use the
registered rules automatically. Send IDs as JSON strings and missing inputs as
null. schema_alignment includes expected_columns, matched_columns, missing_added,
extra_ignored, conversion_audit, datatype_mismatches, model_imputed,
unknown_categories and legacy. A missing column is marked absent_column.
Converted counts cover valid observations processed by typed parsers.
Invalid counts precede imputation. Missing counts include invalid entries.
Rejected requests return 422 or a failed training job. Review the same data
with /api/eda to inspect rejected entries.

See [Data review](data_review.md) for defaults, overrides, and export behavior.
