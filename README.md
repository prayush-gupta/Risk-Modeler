# Risk Modeling Studio

[Open the live demo](https://prayush-gupta.github.io/Risk-Modeler/) · [Run locally](#run-locally) · [Follow the CSV tutorial](docs/credit-walkthrough.md) · [All projects](https://prayush-gupta.github.io/)

Compare credit models, investigate portfolio drift and explore simulated decisions. In the demo, choose **December portfolio → View Results** to compare six candidates. The highest cross-validation score determines the winner. Holdout AUC reports performance on unseen rows.

![Saved candidates, cross-validation results and holdout metrics](frontend_v2/public/preview.png)

| Task | Browser demo | Local installation |
| --- | --- | --- |
| Explore results | Two saved runs and 400 synthetic applications | Your saved runs |
| Review drift and decisions | Precomputed reports | New analyses and live scoring |
| Upload, train and publish | Read-only | Supported in your local registry |

## What the studio measures

ROC AUC measures ranking, Gini equals twice AUC minus one, and KS measures the largest separation between cumulative score distributions. PSI tracks shifts in the score distribution. CSI applies a similar comparison to individual inputs. Investigate shifts alongside sample size and observed outcomes.

[Generate your own test data](https://prayush-gupta.github.io/synthetic-data-generator/) or download the [400-row tutorial CSV](https://raw.githubusercontent.com/prayush-gupta/Risk-Modeler/main/docs/examples/credit-400.csv). The tutorial sample and the hosted December portfolio are separate datasets.

## Capabilities

1. **Modeler:**
   - **Data Ingestion:** Upload any tabular CSV, flatten nested credit-bureau JSON, or load a sample dataset.
   - **EDA & Visualizations:** Missingness profile, numeric correlation heatmap, feature histograms, and categorical volume vs. target rate charts.
   - **Modeling Setup & Pipeline:** Define ID/target/date/exclusion/duration columns, leak-free missingness, rank-correlation & VIF pruning, scaling, stratified/chronological split, multi-model CV benchmarking (`LGBM`, `XGB`, `RNF`, `GBM`, `ET`, `LR`, `DT`, `MLPC`, `LDA`, `NB`, `AB`), adaptive Optuna tuning, ROC/KS/Gain/Lift/Confusion Matrix diagnostics, and `.joblib` Model Registry export.
2. **Tester:**
   - **Trend Analysis** over date periods or sequential batches.
   - **Population Stability (`PSI`)** & **Feature Drift (`CSI`)** + missingness shift.
   - **Calibration Reliability Curve** (`Brier` + `ECE`), **Threshold Sweep**, and **Segment Stability**.
3. **Simulator:**
   - **Individual Case:** Dynamic schema-driven form, local feature attribution, and 1D What-If sensitivity curve.
   - **Bulk Case:** CSV upload with automatic schema alignment, PD/decision visualizations, and downloadable scored CSV.

## Hosting the demo

In the repository settings choose **Pages → Source → GitHub Actions**. The Pages workflow builds and tests the demo on pushes to the default branch (main or master). Only `frontend_v2/dist-pages/` is deployed. The deployment job reports the site URL. See [frontend instructions](frontend_v2/README.md) to preview or regenerate the demo.

## Run locally

Use Node.js 24 and Python 3.11+ (tested with 3.12). LightGBM and XGBoost require an OpenMP
runtime. On macOS install libomp if the loader cannot find libomp.dylib.

```bash
(cd frontend_v2 && npm ci && npm run build)
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
RISK_HOME="$(mktemp -d)" python -m pytest tests
uvicorn src.api:app --host 127.0.0.1 --workers 1
```

Open http://127.0.0.1:8000/ for the full studio and /docs for interactive API schemas.
This is a **single trusted local operator** service. Keep it on loopback. Use trusted
datasets only. No user authentication, role enforcement or tenant boundary is provided.
Use one process per data directory. Reloading interrupts active training.

SQLite and private joblib files live under RISK_HOME (default ~/.risk-studio).
The service creates the directory and applies schema migrations automatically.
Keep the directory private, outside static roots and source control. Back it up as
a unit with the service stopped and retain a pip freeze and source revision.
Use a fresh directory for tests. Never load downloaded joblib files. Legacy files
under artifacts/models are ignored. Rebuild from source datasets to establish lineage.

- RISK_MAX_BYTES defaults to 10485760 for POST bodies. Snapshots are limited to
  100000 rows, 500 columns and 3 million cells. Dense categorical expansion can
  require much more memory. Exclude identifiers and high-cardinality free text.
- RISK_SIM_HISTORY=1 records scenario summaries. Dataset snapshots and bulk exports
  remain persistent independently. Control retention on the local filesystem.
- LLM_PROVIDER defaults to builtin. Set ollama for local 127.0.0.1:11434 or explicitly
  set openai and OPENAI_API_KEY for external aggregate guidance. LLM_MODEL overrides
  the provider default. Keep secrets in the process environment. No key is required
  for modeling, review or scoring.

See [API contract](docs/api_contract.md), [governance](docs/model_governance.md),
[backend changes](docs/agent2_backend_changes.md) and [ML notes](docs/agent1_ml_changes.md).
