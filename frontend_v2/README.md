# Risk Modeling Studio

Follow the [local setup](../README.md#run-locally) to build the full app. For live editing run `npm run dev -- --host 127.0.0.1` here alongside the backend. Vite serves port 5174 and proxies API requests to `http://127.0.0.1:8000`. Set `API_URL` to change the backend. The optional read-only legacy metadata bridge is disabled unless you set `ORIGINAL_API_URL`.

## Model History

Choose **View Results** to compare candidates. Bookmarks use the full run ID. The highest cross-validation score determines the winner. An evaluation without a saved run has no recoverable unpublished candidates.

## Demo and testing

Run `npm run build:pages` to generate the standalone demo in `dist-pages/`. Serve this folder over HTTP. The demo reads a synthetic snapshot and requires no API. Regenerate it from the repository root with `python -m scripts.build_demo` in the development environment. The generator creates an isolated temporary database. Regenerating changes run IDs and invalidates previous demo bookmarks.

For a browser check, set `PAGES_URL` to the served demo URL ending with a slash and run `node test-pages.mjs`. For the full app, start FastAPI with a temporary `RISK_HOME` and the standard build, then run `APP=http://127.0.0.1:8000 npm test`. This creates synthetic datasets, runs and model versions. Use a fresh test workspace. Both tests use Chrome.
