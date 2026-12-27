# Model review and retention

Each development run retains immutable candidate pipelines and private partition positions.
Candidate CV describes development. Holdout metrics describe the evaluated candidate.
Inspect failed trials, split chronology, sampling, target maturity, leakage, subgroup coverage
and calibration reserve before promotion. Repeated holdout comparisons can bias selection.

Registration preserves the evaluated pipeline by default. A full-data refit clones the
candidate and creates two versions in one database transaction. The new child references
the evaluated parent's model_id and has no independent metrics. Calibrated pipelines
must be rebuilt with a separate calibration reserve. Each version scores its own reference
population, estimator training rows for the evaluated pipeline and all labeled rows for
the refit. Stored reference data consists of distributions and descriptive statistics.
Training date range refers to the estimator sample when date_col is available.

## Review workflow

1. Register a separate immutable validation dataset. Check independence and label maturity manually.
2. Run /api/v1/validations for the precise version. Review observed counts, discrimination,
   calibration, adverse segments, missingness and outcome coverage.
3. Post approved with a reason and validation ID. The service requires matching version and
   target, both classes and distinct snapshot ID and row fingerprint. These checks cannot
   rule out partial overlap, shifted definitions or selection bias. Approval is a local
   review record. There is no independent signer or separation of duties.
4. Move approved to active explicitly. Retire the existing active version of the same name
   first. Registered, approved and active can move to retired, then archived. For rollback
   register a fresh version from a known run and repeat validation. All versions remain
   available for retrospective analysis. No live lending endpoint is provided.

## Interpretation

Prediction PSI compares PD distributions. Feature CSI compares applicant characteristics.
The reference fixes numeric quantiles, separates constant and discrete values, and reserves
tail, null and unknown-category buckets. Proportions are floored at 0.0001 and normalized.
The chart uses uniform PD bands separately. Inspect ranked CSI, missingness changes,
sampling variation and business mix before interpreting shifts. Alert settings are review
heuristics. They do not measure discrimination or calibration loss.

Period grouping uses UTC months or quarters, with invalid dates grouped as Unknown.
Without dates batches follow input order. Observed counts include only valid 0/1 labels.
Expected defaults for outcome comparison sum PD on those same rows. Brier and count-weighted
ECE use observed rows. AUC requires both classes. Compare changes on comparable mature
cohorts only. Partial reporting may bias every outcome metric. Segment approval ratios use
the highest displayed approval rate. Groups below five are suppressed and small samples
flagged. These descriptive comparisons cannot establish fairness or regulatory compliance.

Policies use inclusive upper bounds for approval and review. A content digest identifies
each threshold pair. Simulated actions do not alter PD. Explanations describe the fitted
model and have no causal interpretation. TreeSHAP uses positive-class output in the stated
units. Linear terms use the decision function. Unsupported transformations and calibrated
models use approximate feature masking. Never compare magnitudes across unlike units.

## Data handling

Snapshots, exports, fitted category vocabularies, segment names, optional scenario scores,
audit reasons and metadata can contain sensitive information. Avoid identifiers in features
and free-text notes. Keep encrypted backups and restrict local access. There is no
automatic expiry, per-record purge, signed audit chain or application-level encryption.
Retire a complete data directory and backups under the operator's retention policy.
