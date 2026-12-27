# Strata data review

## Configure a dataset

The restored original UI uses its existing outcome, identifier, duration and missingness controls. Advanced schema overrides are available through the [API](api_contract.md). Review them with POST /api/eda before sending them to training. The Previous Runs tab recalls saved results without reinterpreting the data.

## How suggestions work

The configurable defaults in src/schema.py are starting points. Adjust data_schema.defaults in the [API](api_contract.md) for a particular source.

- IDs and recognizable postal, ZIP and account fields suggest text. Leading zeros favor textual categories. Text and categorical predictors use exact strings unless trim or ignore_case is selected. Text is one-hot encoded, so exclude unstructured prose and high-cardinality personal information.
- Numeric and date-pattern recognition use numeric_rate (0.95 of nonmissing values). Integral quantities suggest integer. Repeated integral values with at most code_levels (12) levels are flagged as possible codes. Status, code and type names favor numeric_category in that case. Numeric categories use decimal canonicalization so 0 and 0.0 match. Explicit text preserves 001, 01 and 1.
- True/false and yes/no suggest boolean. Explicit boolean also accepts 1 and 0. Dates use ISO by default. Supply a full format such as %d/%m/%Y for ambiguous dates. Datetimes normalize to UTC. Date predictors are categorical ISO strings. Recognized year/month durations become months. Set unit for unlabelled values. Other mixed values suggest categorical or text when median length exceeds text_length (80). Missing share at or above sparse_rate (0.5) triggers a review warning.
- Choose decimal and thousands marks explicitly. Percentage mode divides percentage points by 100 with or without a trailing percent sign. Numeric analysis uses floating point. Preserve precision-sensitive codes as text.

## Missing and incompatible observations

Blank or whitespace-only cells are always missing. Defaults also recognize NULL, null, NaN, N/A and None after stripping surrounding whitespace. NA, zero, Unknown and -999 are ordinary values unless configured or incompatible with a declared type. IDs have no default tokens beyond blanks. Application IDs must be unique. Customer IDs may repeat. Neither is filled. Outcomes must be complete binary labels in training and chronological splits require complete dates.

API callers omitting invalid handling get reported conversion to missing during development and strict scoring for compatibility. Specify invalid explicitly to apply the same policy at both stages. Numeric options are median, mean, most_frequent or constant. Categorical options are missing (a reserved category), most_frequent or constant. Provide constant in analytical units. Indicators are fitted only where training gaps exist, enabled by default for numbers. The missingness threshold and constant filter run before imputation. Unseen categories are reported and ignored by the encoder unless rejection is configured.

## Lifecycle and limitations

CSV upload stores one raw frame with its original row order. Bureau JSON retains the existing flattened features. Send textual IDs as strings. Review is exploratory. The estimator training partition fixes automatic predictor types before validation and holdout conversion. Each fold fits selection, fills, scaling and encoding locally. The saved version contains its resolved schema in metadata and fitted transformers in the existing joblib artifact. Reconstruction uses the run's frozen rules. A full refit fits fresh transformers on all labelled rows as a separate version. Monitoring and both simulation paths reconcile before prediction and reuse the saved transformers.

The original legacy preprocessing path remains available for compatible artifacts without schema metadata. A legacy warning indicates that batch consistency requires retraining. Re-upload original source files to recover information lost by older parsers. Strata cannot reconstruct leading zeros already removed upstream.

CSV downloads preserve row order and textual record_id. IDs whose first non-whitespace character is =, +, - or @ receive a protective apostrophe. Import record_id as text in spreadsheets to avoid spreadsheet conversion. Without an ID column, bulk export uses zero-based row numbers.

## Synthetic verification

The before column isolates the former pandas parsing and category representation on the same fixtures. The original audit model was unavailable. The synthetic probabilities differ from the supplied audit example.

| Case | Former interpretation | With saved rules |
| --- | --- | --- |
| MRM-001, single then batch with a missing code | 4.912% then 21.328% | 4.912% in both |
| MRM-002, 100 chronological rows, final value changed to typo | 1 then 70 encoded columns, CV AUC 0.600 then 0.500 | 1 column and 0.600 both times, identical coefficients and intercept |
| UX-004 | 1, 2, 3, 100 | 0001, 0002, 0003, 0100 |

Run the backend tests with `RISK_HOME="$(mktemp -d)" python -m pytest tests`. For browser tests use the [isolated frontend setup](../frontend_v2/README.md) and run `APP=http://localhost:18944 npm test` against your isolated server in frontend_v2. Browser tests write synthetic datasets, models and screenshots.
