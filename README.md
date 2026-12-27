# Risk Modeling Studio

A standalone ML & Risk Modeling Studio built around an automated multi-model tabular pipeline:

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

## GitHub Pages demo

The read-only demo opens Model History with the 400-row synthetic December portfolio from the browser tests. Explore two saved runs, six candidates in the tuned run, data profiles, drift reports and individual and bulk scores. Uploads, training, live scoring and publishing require the local app.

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
