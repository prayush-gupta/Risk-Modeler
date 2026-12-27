const formatFigure = value => typeof value === "number" && !Number.isInteger(value)
  ? value.toFixed(2) : value ?? "—";

// Advisor text already contains formatted metrics. Leave IDs and versions intact.
const formatAdvice = text => text?.replace(
  /(?<![\w.])[+-]?\d+\.\d{3,}(?:e[+-]?\d+)?(?!\w|\.\d)/gi,
  match => Number(match).toFixed(2)
);
const numericAxis = { tickformat: ".2~f", hoverformat: ".2~f", automargin: true };
const percentAxis = { tickformat: ".2f", hoverformat: ".2f", automargin: true };
const formatPercent = value => value == null ? "—" : value.toFixed(2) + "%";
let WS = null;
let EDA = null;
let MOD_RES = null;
let AI_REC = null;
let EXCLUDE_SET = new Set();
let DUR_SET = new Set();
let CURRENT_STEP = 1;

const MODEL_DESCRIPTIONS = {
  LR: { badge: "Regulatory Favorite", desc: "Transparent linear scorecard; easiest to explain to Credit Committees." },
  LGBM: { badge: "Fast & Accurate", desc: "Gradient boosted trees; captures complex risk interactions cleanly." },
  XGB: { badge: "High Accuracy", desc: "Industry standard boosted trees for credit & fraud modeling." },
  RNF: { badge: "Stable Ensemble", desc: "Averages hundreds of trees; resistant to noisy outliers." },
  GBM: { badge: "Balanced Boosting", desc: "Smooth sequential trees; reliable on smaller portfolios." },
  ET: { badge: "Variance Reducer", desc: "Randomized tree splits for fast baseline comparison." },
  DT: { badge: "Simple Rules", desc: "Single readable decision tree; great for quick rule intuition." },
  MLPC: { badge: "Neural Network", desc: "Multi-layer perceptron for complex nonlinear patterns." },
  LDA: { badge: "Linear Baseline", desc: "Classical statistical discriminant boundary." },
  NB: { badge: "Probabilistic", desc: "Fast Naive Bayes benchmark." },
  AB: { badge: "Adaptive Boost", desc: "Re-weights hard-to-classify defaults iteratively." },
};

function getLlmConfig() {
  return {
    provider: document.getElementById("llm-provider").value,
    model: document.getElementById("llm-model").value,
    base_url: document.getElementById("llm-url").value,
    api_key: document.getElementById("llm-key").value,
  };
}

function toggleAiSettings() {
  document.getElementById("ai-settings-modal").classList.toggle("hidden");
}

function updateAiPill() {
  const p = document.getElementById("llm-provider").value;
  document.getElementById("ai-provider-pill").textContent = p.toUpperCase();
}

// Keep wrapping headings outside Plotly's fixed drawing area.
function renderChart(id, traces, { title, margin, ...layout }, config) {
  const plot = document.getElementById(id);
  if (title) {
    const headingId = id + "-heading";
    let heading = document.getElementById(headingId);
    if (!heading) {
      heading = document.createElement("h3");
      heading.id = headingId;
      heading.className = "chart-heading";
      plot.before(heading);
      plot.setAttribute("aria-labelledby", headingId);
    }
    heading.textContent = title.text;
  }
  return Plotly.newPlot(plot, traces, {
    ...layout,
    margin: { ...margin, t: 36, autoexpand: true },
    legend: { orientation: "h", x: 0, y: 1.08, yanchor: "bottom" },
  }, config);
}

function resizeVisiblePlots(container) {
  setTimeout(() => {
    container.querySelectorAll(".js-plotly-plot").forEach((el) => Plotly.Plots.resize(el));
  }, 40);
}

function openSection(sec, runId) {
  previousRuns.navigate(sec, runId);
  ["modeler", "tester", "simulator", "runs"].forEach((s) => {
    const el = document.getElementById("section-" + s);
    el.classList.toggle("hidden", s !== sec);
    const btn = document.getElementById("sec-btn-" + s);
    btn.className = s === sec
      ? "px-4 py-2 rounded-lg text-xs font-semibold bg-white text-slate-900 shadow-sm transition"
      : "px-4 py-2 rounded-lg text-xs font-medium text-slate-600 hover:text-slate-900 transition";
    if (s === sec) resizeVisiblePlots(el);
  });
}

function goStep(step) {
  if (isDemo && step === 5 && !MOD_RES) {
    openSection("runs");
    return;
  }
  previousRuns.step(step);
  CURRENT_STEP = step;
  for (let i = 1; i <= 5; i++) {
    const stepEl = document.getElementById("wiz-step-" + i);
    stepEl.classList.toggle("hidden", i !== step);
    const pill = document.getElementById("wiz-pill-" + i);
    pill.className = i === step
      ? "px-3.5 py-2 rounded-lg text-xs font-semibold bg-indigo-600 text-white"
      : "px-3.5 py-2 rounded-lg text-xs font-medium text-slate-600 hover:bg-slate-100";
    if (i === step) resizeVisiblePlots(stepEl);
  }
  if (step === 2 && !EDA) runEda();
}

function switchResTab(tab) {
  ["leader", "tuning", "ks", "roc", "drivers"].forEach((t) => {
    const view = document.getElementById("rview-" + t);
    view.classList.toggle("hidden", t !== tab);
    const btn = document.getElementById("rtab-" + t);
    btn.className = t === tab
      ? "px-3.5 py-1.5 rounded-lg bg-slate-900 text-white font-semibold"
      : "px-3.5 py-1.5 rounded-lg text-slate-600 hover:bg-slate-100 font-medium";
    if (t === tab) resizeVisiblePlots(view);
  });
}

function switchTestTab(tab) {
  ["trend", "psi", "cal", "seg"].forEach((t) => {
    const view = document.getElementById("tview-" + t);
    view.classList.toggle("hidden", t !== tab);
    const btn = document.getElementById("ttab-" + t);
    btn.className = t === tab
      ? "px-3.5 py-1.5 rounded-lg bg-slate-900 text-white font-semibold"
      : "px-3.5 py-1.5 rounded-lg text-slate-600 hover:bg-slate-100 font-medium";
    if (t === tab) resizeVisiblePlots(view);
  });
}

function switchSimMode(mode) {
  document.getElementById("sim-individual").classList.toggle("hidden", mode !== "individual");
  document.getElementById("sim-bulk").classList.toggle("hidden", mode !== "bulk");
  document.getElementById("sim-btn-ind").className = mode === "individual" ? "px-3.5 py-1.5 rounded-lg bg-white font-semibold shadow-sm" : "px-3.5 py-1.5 rounded-lg text-slate-600 font-medium";
  document.getElementById("sim-btn-bulk").className = mode === "bulk" ? "px-3.5 py-1.5 rounded-lg bg-white font-semibold shadow-sm" : "px-3.5 py-1.5 rounded-lg text-slate-600 font-medium";
  resizeVisiblePlots(document.getElementById("section-simulator"));
}

function setTunePreset(mode) {
  ["fast", "balanced", "deep"].forEach((m) => {
    document.getElementById("tune-btn-" + m).className = m === mode
      ? "px-3.5 py-2 rounded-lg font-semibold bg-white text-slate-900 shadow-sm"
      : "px-3.5 py-2 rounded-lg font-medium text-slate-600";
  });
  document.getElementById("m-iters").value = mode === "fast" ? 0 : (mode === "balanced" ? 12 : 30);
  updateTuningBudget();
}

function readFileText(file) {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => res(r.result);
    r.onerror = () => rej(r.error);
    r.readAsText(file);
  });
}

// Keep storage identifiers in request values only.
function displayText(value, fallback = "") {
  const clean = String(value ?? "").replace(/\b(?:[a-f0-9]{24,}|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})\b/gi, "").trim();
  return clean || fallback;
}

function datasetName(d) {
  if (d.name === "sample_credit_1000") return "Sample credit portfolio";
  return displayText(d.name || d.dataset_name, "Unnamed dataset");
}

function datasetLabel(d) {
  const name = datasetName(d);
  const duplicate = WS.datasets.some(other => other !== d && datasetName(other) === name);
  const date = duplicate && d.created_at ? " · " + new Date(d.created_at).toLocaleString("en-GB") : "";
  return name + " · " + d.rows.toLocaleString("en-GB") + " rows" + date;
}

async function refreshWorkspace() {
  const res = await studioRequest("/api/workspace");
  WS = await res.json();

  for (const id of ["m-dataset", "t-dataset", "s-bulk-ds"]) {
    document.getElementById(id).replaceChildren(...WS.datasets.map(d =>
      new Option(datasetLabel(d), d.dataset_id)
    ));
  }

  const defChecked = new Set(["LR", "LGBM", "XGB", "RNF"]);
  document.getElementById("model-cards-grid").innerHTML = Object.keys(WS.model_catalog).map((code) => {
    const info = WS.model_catalog[code];
    const meta = MODEL_DESCRIPTIONS[code] || { badge: "ML Model", desc: "" };
    return `
      <label class="p-3.5 rounded-xl border border-slate-200 hover:border-indigo-300 bg-slate-50/50 cursor-pointer flex items-start gap-3">
        <input type="checkbox" name="mod_chk" value="${code}" ${defChecked.has(code) ? "checked" : ""} class="mt-1 accent-indigo-600 h-4 w-4" />
        <div>
          <div class="flex items-center gap-2">
            <span class="font-bold text-slate-900 text-xs">${info.label}</span>
            <span class="text-[10px] px-1.5 py-0.5 rounded bg-indigo-50 text-indigo-700 font-semibold">${meta.badge}</span>
          </div>
          <p class="text-[11px] text-slate-500 mt-0.5">${meta.desc}</p>
        </div>
      </label>`;
  }).join("");
  updateTuningBudget();

  renderModelOptions();
  onDatasetChange();
  renderIndividualSchemaForm();
}

function publishedName(model) {
  const name = displayText(model?.model_name, model?.model_label || "Unnamed model");
  return model?.version ? name + " · v" + model.version : name;
}

function renderModelOptions(selectedId) {
  for (const id of ["t-model", "s-model"]) {
    const select = document.getElementById(id);
    const previous = selectedId || select.value;
    const options = WS.registered_models.map(model => {
      const auc = model.metrics?.test_roc;
      const details = [model.stage, auc == null ? "" : "AUC " + auc.toFixed(2)].filter(Boolean);
      return new Option([publishedName(model), ...details].join(" · "), model.model_id);
    });
    select.replaceChildren(...options);
    if (!options.length) select.add(new Option("No published models yet — build one in Model Studio", ""));
    if (options.some(option => option.value === previous)) select.value = previous;
  }
}

function labelModelResult(prefix, modelId) {
  const model = WS.registered_models.find(m => m.model_id === modelId);
  document.getElementById(prefix + "-result-model").textContent = publishedName(model);
}

function renderColumnPills(cols) {
  function fill(id, selected, toggle, activeClass, mark, warn) {
    document.getElementById(id).replaceChildren(...cols.map(c => {
      const button = document.createElement("button");
      button.type = "button";
      const active = selected.has(c);
      button.className = "px-2.5 py-1 rounded-full text-xs mono border transition " +
        (active ? activeClass : "bg-white border-slate-200 text-slate-700 hover:bg-slate-50");
      button.textContent = (active ? mark : "") + c + (warn && /gender|sex|race|phone|email/i.test(c) ? " ⚠" : "");
      button.addEventListener("click", () => toggle(c));
      return button;
    }));
  }
  fill("pill-exclude-box", EXCLUDE_SET, toggleExclude, "bg-rose-50 border-rose-300 text-rose-800 font-semibold", "✕ ", true);
  fill("pill-dur-box", DUR_SET, toggleDur, "bg-indigo-50 border-indigo-300 text-indigo-800 font-semibold", "✓ ");
}

function setOptions(id, values, selected, optional = false) {
  const options = values.map(value => new Option(value, value, false, value === selected));
  if (optional) options.unshift(new Option("None", ""));
  document.getElementById(id).replaceChildren(...options);
}

function toggleExclude(col) {
  if (EXCLUDE_SET.has(col)) EXCLUDE_SET.delete(col);
  else EXCLUDE_SET.add(col);
  const ds = WS.datasets.find((d) => d.dataset_id === document.getElementById("m-dataset").value);
  if (ds) renderColumnPills(ds.columns);
}

function toggleDur(col) {
  if (DUR_SET.has(col)) DUR_SET.delete(col);
  else DUR_SET.add(col);
  const ds = WS.datasets.find((d) => d.dataset_id === document.getElementById("m-dataset").value);
  if (ds) renderColumnPills(ds.columns);
}

function onDatasetChange() {
  const dsId = document.getElementById("m-dataset").value;
  const ds = WS.datasets.find((d) => d.dataset_id === dsId);
  if (!ds) return;
  document.getElementById("active-ds-badge").textContent = datasetLabel(ds);

  const cols = ds.columns;
  setOptions("eda-target", cols, "default", true);
  setOptions("m-target-col", cols, "default");
  setOptions("m-id-col", cols, cols.find(c => /(^|[ _-])id$/i.test(c)), true);
  setOptions("m-date-col", cols, cols.find(c => c.includes("date")), true);

  EXCLUDE_SET = new Set(cols.filter((c) => /gender|telephone|phone/i.test(c)));
  DUR_SET = new Set(cols.filter((c) => /employment_length|residence_history/i.test(c)));
  renderColumnPills(cols);
  EDA = null;
}

async function uploadCsv() {
  const f = document.getElementById("up-csv-file").files[0];
  if (!f) { alert("Select a CSV file first."); return; }
  const txt = await readFileText(f);
  const res = await studioRequest("/api/ingest/upload-csv", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dataset_name: document.getElementById("up-csv-name").value, csv_content: txt }),
  });
  const data = await res.json();
  if (!res.ok) { alert(displayText(data.detail, "Request failed.")); return; }
  await refreshWorkspace();
  document.getElementById("m-dataset").value = data.dataset.dataset_id;
  onDatasetChange();
  goStep(2);
}

async function uploadJson() {
  const f = document.getElementById("up-json-file").files[0];
  if (!f) { alert("Select a JSON file first."); return; }
  const txt = await readFileText(f);
  const res = await studioRequest("/api/ingest/flatten-json", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      dataset_name: document.getElementById("up-json-name").value,
      json_content: txt,
      subscriber_filter: document.getElementById("up-json-sub").value,
    }),
  });
  const data = await res.json();
  if (!res.ok) { alert(displayText(data.detail, "Request failed.")); return; }
  await refreshWorkspace();
  document.getElementById("m-dataset").value = data.dataset.dataset_id;
  onDatasetChange();
  goStep(2);
}

async function runEda() {
  const dsId = document.getElementById("m-dataset").value;
  const tgt = document.getElementById("eda-target").value || null;
  const res = await studioRequest("/api/eda", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dataset_id: dsId, target_col: tgt }),
  });
  EDA = await res.json();
  document.getElementById("eda-meta").textContent = `${EDA.rows} applications · ${EDA.numeric_columns.length} numeric fields · ${EDA.categorical_columns.length} categorical fields`;

  const profs = [...EDA.column_profiles].sort((a, b) => b.missing_pct - a.missing_pct).slice(0, 12);
  renderChart("plot-eda-missing", [{
    type: "bar", x: profs.map((p) => p.name), y: profs.map((p) => p.missing_pct), marker: { color: "#4f46e5" },
  }], { title: { text: "Missing Data by Field (%)", font: { size: 13 } }, margin: { t: 38, b: 75, l: 45, r: 15 }, yaxis: { ...percentAxis, range: [0, 100] } }, { responsive: true });

  if (EDA.correlation.columns.length >= 2) {
    renderChart("plot-eda-corr", [{
      type: "heatmap", zhoverformat: ".2f", colorbar: { tickformat: ".2~f" }, z: EDA.correlation.matrix, x: EDA.correlation.columns, y: EDA.correlation.columns, colorscale: "RdBu", zmin: -1, zmax: 1,
    }], { title: { text: "Numeric Feature Correlation", font: { size: 13 } }, margin: { t: 38, b: 80, l: 100, r: 15 } }, { responsive: true });
  }

  setOptions("eda-num-pick", EDA.histograms.map(h => h.column));
  setOptions("eda-cat-pick", EDA.categorical_breakdowns.map(c => c.column));
  renderSelectedHistogram();
  renderSelectedCat();
}

function renderSelectedHistogram() {
  const col = document.getElementById("eda-num-pick").value;
  const item = (EDA?.histograms || []).find((h) => h.column === col);
  if (!item) return;
  renderChart("plot-eda-hist", [{ type: "bar", x: item.labels, y: item.counts, marker: { color: "#0f172a" } }], { margin: { t: 10, b: 60, l: 40, r: 15 } }, { responsive: true });
}

function renderSelectedCat() {
  const col = document.getElementById("eda-cat-pick").value;
  const item = (EDA?.categorical_breakdowns || []).find((c) => c.column === col);
  if (!item) return;
  const traces = [{ type: "bar", name: "Count", x: item.categories, y: item.counts, marker: { color: "#cbd5e1" } }];
  if (item.bad_rate_pct && item.bad_rate_pct[0] !== null) {
    traces.push({ type: "scatter", mode: "lines+markers", name: "Default %", x: item.categories, y: item.bad_rate_pct, yaxis: "y2", line: { color: "#e11d48", width: 2.5 } });
  }
  renderChart("plot-eda-cat", traces, { margin: { t: 15, b: 45, l: 40, r: 45 }, yaxis2: { ...percentAxis, overlaying: "y", side: "right", title: "Default %" } }, { responsive: true });
}

async function askAiSetup() {
  const btn = document.getElementById("btn-ai-setup");
  btn.textContent = "Analyzing...";
  btn.disabled = true;
  try {
    const res = await studioRequest("/api/advisor/recommend-setup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset_id: document.getElementById("m-dataset").value,
        target_col: document.getElementById("m-target-col").value,
        llm_config: getLlmConfig(),
      }),
    });
    const data = await res.json();
    AI_REC = data.recommendations;
    document.getElementById("ai-setup-src").textContent = data.source;
    document.getElementById("ai-setup-src").classList.remove("hidden");
    document.getElementById("ai-setup-advice").textContent = formatAdvice(data.advice_markdown);
    document.getElementById("ai-setup-advice").classList.remove("hidden");
    document.getElementById("btn-ai-apply").classList.remove("hidden");
  } finally {
    btn.textContent = "Analyze & Recommend";
    btn.disabled = false;
  }
}

function applyAiRecommendations() {
  if (!AI_REC) return;
  if (AI_REC.target_col) document.getElementById("m-target-col").value = AI_REC.target_col;
  if (AI_REC.id_col) document.getElementById("m-id-col").value = AI_REC.id_col;
  if (AI_REC.date_col) document.getElementById("m-date-col").value = AI_REC.date_col;
  EXCLUDE_SET = new Set(AI_REC.exclude_cols || []);
  const ds = WS.datasets.find((d) => d.dataset_id === document.getElementById("m-dataset").value);
  if (ds) renderColumnPills(ds.columns);

  document.getElementById("m-miss").value = AI_REC.miss_max;
  document.getElementById("lbl-m-miss").textContent = AI_REC.miss_max + "%";
  document.getElementById("m-corr").value = AI_REC.corr_max;
  document.getElementById("lbl-m-corr").textContent = Number(AI_REC.corr_max).toFixed(2);
  document.getElementById("m-vif").value = String(Boolean(AI_REC.vif_check));
  document.getElementById("m-split").value = AI_REC.split_mode;

  const recSet = new Set(AI_REC.models || ["LR", "LGBM", "XGB"]);
  document.querySelectorAll('input[name="mod_chk"]').forEach((el) => { el.checked = recSet.has(el.value); });
  updateTuningBudget();
}

const explainer = document.getElementById("ai-explainer");
const topicTitles = {
  missingness: "Missing data",
  correlation: "Correlation",
  vif: "Variance inflation factor (VIF)",
  tuning: "How does auto-tuning work?",
  ks: "What is KS %?",
  psi: "What is PSI?",
};
let explanationRequest;
explainer.addEventListener("close", () => {
  if (!explainer.open) explanationRequest?.abort();
});

async function explainParam(topic) {
  explanationRequest?.abort();
  const request = new AbortController();
  explanationRequest = request;
  const body = document.getElementById("ai-exp-body");
  const source = document.getElementById("ai-exp-src");
  const retry = document.getElementById("ai-exp-retry");
  document.getElementById("ai-exp-topic").textContent = topicTitles[topic];
  source.textContent = "";
  retry.hidden = true;
  retry.onclick = () => explainParam(topic);
  body.textContent = "Loading explanation…";
  if (!explainer.open) explainer.showModal();
  else explainer.querySelector("[autofocus]").focus();
  body.scrollTop = 0;

  try {
    const res = await studioRequest("/api/advisor/explain-param", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic, llm_config: getLlmConfig() }),
      signal: request.signal,
    });
    if (!res.ok) throw new Error("Explanation unavailable");
    const data = await res.json();
    if (request.signal.aborted) return;
    if (!data.explanation?.trim()) throw new Error("Empty explanation");
    source.textContent = data.source || "";
    body.textContent = formatAdvice(data.explanation);
  } catch {
    if (request.signal.aborted) return;
    body.textContent = "Couldn’t load this explanation. Please try again.";
    retry.hidden = false;
  }
}

const trainingShare = document.getElementById("m-train-frac");
function updateTrainingSplit() {
  const train = Math.round(trainingShare.valueAsNumber * 100);
  const split = `${train}% Train / ${100 - train}% Test`;
  document.getElementById("m-train-split").textContent = split;
  trainingShare.setAttribute("aria-valuetext", split);
}
trainingShare.addEventListener("input", updateTrainingSplit);
updateTrainingSplit();

async function runModeler() {
  const budget = document.getElementById("m-iters");
  if (!budget.validity.valid) {
    budget.closest("details").open = true;
    budget.reportValidity();
    return;
  }
  const btn = document.getElementById("btn-run-modeler");
  btn.textContent = "Training & Validating...";
  btn.disabled = true;

  let customTuneGrid = {};
  const rawTxt = document.getElementById("m-custom-tune-json").value.trim();
  if (rawTxt) {
    try { customTuneGrid = JSON.parse(rawTxt); } catch (e) { alert("Invalid JSON: " + e.message); btn.disabled = false; btn.textContent = "▶ Build & Compare Models"; return; }
  }

  const iters = Number(document.getElementById("m-iters").value);
  const payload = {
    dataset_id: document.getElementById("m-dataset").value,
    id_col: document.getElementById("m-id-col").value || null,
    target_col: document.getElementById("m-target-col").value,
    date_col: document.getElementById("m-date-col").value || null,
    drop_cols: Array.from(EXCLUDE_SET),
    duration_cols: Array.from(DUR_SET),
    miss_max: Number(document.getElementById("m-miss").value),
    corr_max: Number(document.getElementById("m-corr").value),
    vif_check: document.getElementById("m-vif").value === "true",
    scaling: document.getElementById("m-scale").checked,
    split_mode: document.getElementById("m-split").value,
    train_fraction: Number(document.getElementById("m-train-frac").value),
    cv_folds: Number(document.getElementById("m-folds").value),
    ks_table_rows: Number(document.getElementById("m-ks-rows").value),
    tune: iters > 0,
    tune_scope: document.getElementById("m-tune-scope").value,
    iterations: Math.max(1, iters),
    models: Array.from(document.querySelectorAll('input[name="mod_chk"]:checked')).map((el) => el.value),
    custom_tune_grid: customTuneGrid,
  };

  try {
    const res = await studioRequest("/api/modeler/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) { alert(displayText(data.detail, "Modeling error").replace(/ See job\s*$/, "")); return; }
    previousRuns.clear();
    MOD_RES = data;
    renderModelerResults(data);
    goStep(5);
  } finally {
    btn.textContent = "▶ Build & Compare Models";
    btn.disabled = false;
  }
}

function renderModelerResults(data) {
  renderTuning(data);
  nameField.value = "";
  nameField.setCustomValidity("");
  document.getElementById("m-save-msg").classList.add("hidden");
  document.getElementById("m-empty-notice").classList.add("hidden");
  document.getElementById("modeler-results").classList.remove("hidden");

  const top = data.leaderboard[0];
  document.getElementById("m-winner-title").textContent = `${top.candidate_id} (${top.model_label} · ${top.variant})`;
  document.getElementById("m-winner-summary").textContent =
    `Ranked by cross-validation score (${top.cv_score?.toFixed(3) ?? "—"}). Holdout ROC-AUC: ${top.test_roc?.toFixed(2) ?? "—"} · KS Separation: ${top.test_ks?.toFixed(2) ?? "—"}% · ${data.train_rows == null ? "Saved evaluation only." : `Trained on ${data.train_rows} cases, validated on ${data.test_rows} cases.`}`;

  const aud = data.selection_audit;
  document.getElementById("m-audit-summary").innerHTML = `
    <div>Input Fields: ${aud.total_input_features} → <b>${aud.retained_features.length} kept</b></div>
    <div>Dropped Missing/Const: ${Object.keys(aud.dropped_missing_or_const).length}</div>
    <div>Dropped Correlation: ${previousRuns.escape(aud.dropped_correlation.join(", ") || "none")}</div>
    <div>Dropped VIF: ${previousRuns.escape(aud.dropped_vif.join(", ") || "none")}</div>
  `;

  document.getElementById("m-save-cand").innerHTML = data.leaderboard.map((r) =>
    `<option value="${r.candidate_id}">${r.candidate_id} (KS ${r.test_ks?.toFixed(2) ?? "—"}% · AUC ${r.test_roc?.toFixed(2) ?? "—"})</option>`
  ).join("");

  document.getElementById("m-leader-tbody").innerHTML = data.leaderboard.map((r) => `
    <tr onclick="selectCandidate('${r.candidate_id}')" class="hover:bg-slate-50 cursor-pointer">
      <td class="py-2.5 font-semibold text-slate-900">${r.candidate_id}</td>
      <td class="py-2.5">${r.variant}</td>
      <td class="py-2.5 text-right">${r.cv_roc?.toFixed(2) ?? "—"}</td>
      <td class="py-2.5 text-right text-indigo-700 font-semibold">${r.test_roc?.toFixed(2) ?? "—"}</td>
      <td class="py-2.5 text-right text-emerald-700 font-bold">${r.test_ks?.toFixed(2) ?? "—"}%</td>
      <td class="py-2.5 text-right">${r.test_gini.toFixed(2)}</td>
      <td class="py-2.5 text-right">${(r.cv_acc * 100).toFixed(2)}%</td>
    </tr>`).join("");

  const rocTraces = data.leaderboard.map((r) => {
    const det = data.detailed[r.candidate_id];
    return { type: "scatter", mode: "lines", name: `${r.candidate_id} (${r.test_roc?.toFixed(2) ?? "—"})`, x: det.roc_curve.fpr, y: det.roc_curve.tpr };
  });
  rocTraces.push({ type: "scatter", mode: "lines", name: "Random", x: [0, 1], y: [0, 1], line: { dash: "dot", color: "#94a3b8" } });
  renderChart("plot-m-roc", rocTraces, { title: { text: "Holdout ROC Curves", font: { size: 13 } }, xaxis: { ...numericAxis, title: "False Positive Rate" }, yaxis: { ...numericAxis, title: "True Positive Rate" }, margin: { t: 38, b: 40, l: 45, r: 15 } }, { responsive: true });

  selectCandidate(top.candidate_id);
}

function selectCandidate(cid) {
  if (!MOD_RES) return;
  document.getElementById("m-save-cand").value = cid;
  const det = MOD_RES.detailed[cid];
  const ks = det.ks_table;

  renderChart("plot-m-ks", [
    { type: "bar", name: "Decile Default Rate %", x: ks.map((r) => "D" + r.decile), y: ks.map((r) => r.bad_rate_pct), marker: { color: "rgba(225,29,72,0.3)" } },
    { type: "scatter", mode: "lines+markers", name: "Cum Defaults %", x: ks.map((r) => "D" + r.decile), y: ks.map((r) => r.cum_bad_pct), yaxis: "y2", line: { color: "#0f172a", width: 2 } },
    { type: "scatter", mode: "lines+markers", name: "Cum Goods %", x: ks.map((r) => "D" + r.decile), y: ks.map((r) => r.cum_good_pct), yaxis: "y2", line: { color: "#4f46e5", dash: "dash" } },
  ], { title: { text: `KS Separation Curve (${cid} — KS ${det.ks_stat?.toFixed(2) ?? "—"}%)`, font: { size: 13 } }, yaxis: { ...percentAxis, title: "Default Rate %" }, yaxis2: { ...percentAxis, title: "Cumulative %", overlaying: "y", side: "right", range: [0, 105] }, margin: { t: 38, b: 35, l: 45, r: 45 } }, { responsive: true });

  document.getElementById("m-ks-tbody").innerHTML = ks.map((r) => `
    <tr><td class="py-1.5 text-left font-semibold">D${r.decile}</td><td>${r.total}</td><td>${r.bads}</td><td>${formatPercent(r.bad_rate_pct)}</td><td>${formatPercent(r.cum_bad_pct)}</td><td>${r.lift?.toFixed(2) ?? "—"}x</td><td class="font-bold text-emerald-700">${r.ks_diff?.toFixed(2) ?? "—"}%</td></tr>`
  ).join("");

  const cm = det.confusion_matrix;
  document.getElementById("m-cm-box").innerHTML = `
    <div class="p-3 rounded-xl bg-emerald-50 border border-emerald-200"><div class="text-[11px] text-emerald-700">True Good</div><div class="text-lg font-bold">${cm[0][0]}</div></div>
    <div class="p-3 rounded-xl bg-amber-50 border border-amber-200"><div class="text-[11px] text-amber-700">False Alarm</div><div class="text-lg font-bold">${cm[0][1]}</div></div>
    <div class="p-3 rounded-xl bg-rose-50 border border-rose-200"><div class="text-[11px] text-rose-700">Missed Default</div><div class="text-lg font-bold">${cm[1][0]}</div></div>
    <div class="p-3 rounded-xl bg-slate-100 border border-slate-200"><div class="text-[11px] text-slate-700">Caught Default</div><div class="text-lg font-bold">${cm[1][1]}</div></div>
  `;

  const fi = det.feature_importance.slice(0, 10).reverse();
  renderChart("plot-m-fi", [{ type: "bar", orientation: "h", y: fi.map((f) => f.feature), x: fi.map((f) => f.importance), marker: { color: "#4f46e5" } }], { xaxis: numericAxis, title: { text: "Top Predictive Drivers", font: { size: 13 } }, margin: { t: 35, b: 30, l: 140, r: 15 } }, { responsive: true });
}

const publishForm = document.getElementById("publish-model");
const nameField = document.getElementById("m-save-name");
nameField.addEventListener("input", () => {
  nameField.setCustomValidity(nameField.value.trim() ? "" : "Enter a model name.");
});
publishForm.addEventListener("submit", async event => {
  event.preventDefault();
  const button = publishForm.querySelector("button");
  const msg = document.getElementById("m-save-msg");
  const name = nameField.value.trim();
  if (!name || button.disabled || !MOD_RES?.run_id) return;
  button.disabled = true;
  msg.classList.add("hidden");
  try {
    const res = await studioRequest("/api/modeler/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_name: name,
        candidate_id: document.getElementById("m-save-cand").value,
        run_id: MOD_RES?.run_id,
        refit_on_full: !MOD_RES.training_config?.calibration,
      }),
    });
    const data = await res.json();
    if (!res.ok) { alert(displayText(data.detail, "Could not publish the model.")); return; }
    msg.textContent = "Published “" + publishedName(data.saved) + "”. You can now test or simulate it.";
    msg.classList.remove("hidden");
    nameField.value = "";
    WS.registered_models = data.registered_models;
    renderModelOptions(data.saved.model_id);
    renderIndividualSchemaForm();
  } finally {
    button.disabled = false;
  }
});

// ---------------------------------------------------------------------------
// SECTION 2: TESTER
// ---------------------------------------------------------------------------

async function runTester(useDemoOot) {
  const modelId = document.getElementById("t-model").value;
  if (!modelId) { alert("Publish a model in Model Studio first."); return; }

  let csvTxt = null;
  const f = document.getElementById("t-file").files[0];
  if (!useDemoOot && f) csvTxt = await readFileText(f);

  const res = await studioRequest("/api/tester/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model_id: modelId,
      dataset_id: (!useDemoOot && !f) ? document.getElementById("t-dataset").value : null,
      csv_content: csvTxt,
      use_demo_oot: useDemoOot,
      drift: Number(document.getElementById("t-drift").value),
      date_col: document.getElementById("t-date-col").value || null,
      target_col: document.getElementById("t-target-col").value || null,
      segment_col: document.getElementById("t-seg-col").value || null,
      llm_config: getLlmConfig(),
    }),
  });
  const data = await res.json();
  if (!res.ok) { alert(displayText(data.detail, "Request failed.")); return; }

  labelModelResult("t", modelId);
  document.getElementById("tester-results").classList.remove("hidden");
  if (data.ai_memo) {
    document.getElementById("t-memo-src").textContent = data.ai_memo.source;
    document.getElementById("t-memo-body").textContent = formatAdvice(data.ai_memo.memo);
  }

  document.getElementById("t-kpi-psi").textContent = data.score_psi.toFixed(2);
  const st = document.getElementById("t-kpi-status");
  st.textContent = data.psi_status;
  const pill = { OK: "bg-emerald-100 text-emerald-800", WARN: "bg-amber-100 text-amber-800", ALERT: "bg-rose-100 text-rose-800" };
  st.className = "mt-2 inline-block px-3 py-1 rounded-full text-xs font-bold mono " + pill[data.psi_status];

  const om = data.overall_metrics;
  document.getElementById("t-kpi-rates").textContent = `${formatPercent(om.mean_pred_pd_pct)} / ${om.has_target ? formatPercent(om.observed_bad_rate_pct) : "N/A"}`;
  document.getElementById("t-kpi-auc").textContent = om.roc_auc?.toFixed(2) ?? "N/A";
  document.getElementById("t-kpi-cal").textContent = om.ece?.toFixed(2) ?? "N/A";

  const tr = data.trend_analysis;
  const trendTraces = [
    { type: "bar", name: "Volume", x: tr.map((r) => r.period), y: tr.map((r) => r.count), marker: { color: "#e2e8f0" } },
    { type: "scatter", mode: "lines+markers", name: "Predicted Default %", x: tr.map((r) => r.period), y: tr.map((r) => r.mean_pd_pct), yaxis: "y2", line: { color: "#4f46e5", width: 2.5 } },
  ];
  if (om.has_target) {
    trendTraces.push({ type: "scatter", mode: "lines+markers", name: "Actual Default %", x: tr.map((r) => r.period), y: tr.map((r) => r.observed_bad_rate_pct), yaxis: "y2", line: { color: "#e11d48", width: 2.5 } });
  }
  renderChart("plot-t-trend", trendTraces, { title: { text: "Default Risk Trend Over Time", font: { size: 13 } }, yaxis: { title: "Volume" }, yaxis2: { ...percentAxis, title: "Rate %", overlaying: "y", side: "right" }, margin: { t: 40, b: 45, l: 45, r: 45 } }, { responsive: true });

  const sd = data.score_distribution;
  renderChart("plot-t-psi", [
    { type: "bar", name: "Training Baseline %", x: sd.labels, y: sd.train_pct, marker: { color: "#94a3b8" } },
    { type: "bar", name: "Validation Batch %", x: sd.labels, y: sd.oot_pct, marker: { color: "#e11d48" } },
  ], { barmode: "group", yaxis: percentAxis, title: { text: `Score Distribution Shift (PSI = ${data.score_psi.toFixed(2)})`, font: { size: 13 } }, margin: { t: 40, b: 50, l: 40, r: 15 } }, { responsive: true });

  if (data.calibration) {
    renderChart("plot-t-cal", [
      { type: "scatter", mode: "lines+markers", name: "Model", x: data.calibration.mean_pred_pct, y: data.calibration.frac_pos_pct, line: { color: "#4f46e5", width: 2.5 } },
      { type: "scatter", mode: "lines", name: "Perfect", x: [0, 100], y: [0, 100], line: { dash: "dot", color: "#94a3b8" } },
    ], { title: { text: "Calibration Curve (Predicted vs Actual)", font: { size: 13 } }, xaxis: { ...percentAxis, title: "Predicted %" }, yaxis: { ...percentAxis, title: "Actual %" }, margin: { t: 38, b: 40, l: 45, r: 15 } }, { responsive: true });
  }
  if (data.threshold_sweep.length) {
    const sw = data.threshold_sweep;
    renderChart("plot-t-thresh", [
      { type: "scatter", mode: "lines+markers", name: "Approval %", hovertemplate: "%{y:.2%}<extra>Approval</extra>", x: sw.map((r) => r.threshold), y: sw.map((r) => r.approval_rate_pct / 100) },
      { type: "scatter", mode: "lines+markers", name: "Precision", x: sw.map((r) => r.threshold), y: sw.map((r) => r.precision) },
      { type: "scatter", mode: "lines+markers", name: "Recall", x: sw.map((r) => r.threshold), y: sw.map((r) => r.recall) },
    ], { title: { text: "Cutoff Trade-off Sweep", font: { size: 13 } }, yaxis: numericAxis, xaxis: { ...numericAxis, title: "PD Cutoff" }, margin: { t: 38, b: 40, l: 45, r: 15 } }, { responsive: true });
  }

  document.getElementById("t-csi-tbody").innerHTML = data.csi_table.map((r) => `
    <tr><td class="py-1.5 font-semibold">${previousRuns.escape(r.feature)}</td><td class="py-1.5 text-right">${formatFigure(r.train_mean)}</td><td class="py-1.5 text-right">${formatFigure(r.oot_mean)}</td><td class="py-1.5 text-right">${formatFigure(r.csi)}</td>
    <td class="py-1.5 text-right"><span class="px-2 py-0.5 rounded-full text-[10px] font-bold ${pill[r.status]}">${r.status}</span></td></tr>`).join("");

  document.getElementById("t-seg-tbody").innerHTML = data.segment_breakdown.map((r) => `
    <tr><td class="py-1.5 font-semibold">${previousRuns.escape(r.segment)}</td><td class="py-1.5 text-right">${r.count}</td><td class="py-1.5 text-right">${formatPercent(r.mean_pd_pct)}</td>
    <td class="py-1.5 text-right">${formatPercent(r.observed_bad_rate_pct)}</td><td class="py-1.5 text-right">${formatPercent(r.approval_rate_pct)}</td><td class="py-1.5 text-right">${r.roc_auc?.toFixed(2) ?? "—"}</td></tr>`).join("");
}

// ---------------------------------------------------------------------------
// SECTION 3: SIMULATOR
// ---------------------------------------------------------------------------

function renderIndividualSchemaForm() {
  const modelId = document.getElementById("s-model").value;
  const meta = WS?.registered_models?.find((m) => m.model_id === modelId);
  if (!meta) return;

  const numCols = meta.feature_schema.filter((f) => f.kind === "numeric");
  setOptions("s-sens-col", numCols.map(f => f.name));
  document.getElementById("s-ind-form").replaceChildren(...meta.feature_schema.map(f => {
    const label = document.createElement("label");
    label.className = "block text-xs font-medium text-slate-700";
    label.textContent = f.name;
    const numeric = f.kind === "numeric";
    const field = document.createElement(numeric ? "input" : "select");
    field.dataset.simField = f.name;
    field.dataset.kind = f.kind;
    field.className = "mt-1 w-full border border-slate-300 rounded-lg px-2.5 py-1.5 mono text-xs";
    if (numeric) {
      field.type = "number";
      field.step = "any";
      field.value = f.median;
    } else {
      field.replaceChildren(...f.categories.map(c => new Option(c, c)));
    }
    if (isDemo) {
      field.value = demoData.inputs[f.name];
      field.disabled = true;
    }
    label.append(field);
    return label;
  }));
}

async function runIndividualSim() {
  const modelId = document.getElementById("s-model").value;
  if (!modelId) { alert("Publish a model in Model Studio first."); return; }

  const inputs = {};
  document.querySelectorAll("[data-sim-field]").forEach((el) => {
    const name = el.getAttribute("data-sim-field");
    const kind = el.getAttribute("data-kind");
    inputs[name] = kind === "numeric" ? (el.value === "" ? null : Number(el.value)) : el.value;
  });

  const res = await studioRequest("/api/simulator/individual", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model_id: modelId,
      inputs,
      threshold: Number(document.getElementById("s-ind-thresh").value),
      sensitivity_feature: document.getElementById("s-sens-col").value,
    }),
  });
  const data = await res.json();
  if (!res.ok) { alert(displayText(data.detail, "Request failed.")); return; }

  labelModelResult("s-ind", modelId);
  document.getElementById("s-ind-pd").textContent = formatPercent(data.pd_pct);
  document.getElementById("s-ind-score").textContent = formatFigure(data.credit_score);
  const clsEl = document.getElementById("s-ind-class");
  clsEl.textContent = data.predicted_class === 1 ? "REFER / DECLINE" : "APPROVE";
  clsEl.className = "mt-2 inline-block px-3 py-1 rounded-full text-xs font-bold mono " +
    (data.predicted_class === 1 ? "bg-rose-100 text-rose-800" : "bg-emerald-100 text-emerald-800");

  const drv = [...data.drivers].reverse();
  renderChart("plot-s-drivers", [{
    type: "bar", orientation: "h", y: drv.map((d) => d.feature), x: drv.map((d) => d.impact),
    marker: { color: drv.map((d) => d.impact > 0 ? "#e11d48" : "#059669") },
  }], { xaxis: numericAxis, title: { text: "What Drove This Decision?", font: { size: 13 } }, margin: { t: 35, b: 30, l: 150, r: 15 } }, { responsive: true });

  const sc = data.sensitivity_curve;
  if (sc) {
    renderChart("plot-s-sensitivity", [
      { type: "scatter", mode: "lines+markers", name: "What-If Risk %", x: sc.x_values, y: sc.pd_pct, line: { color: "#4f46e5", width: 2.5 } },
      { type: "scatter", mode: "markers", name: "Current Input", x: [sc.current_x], y: [sc.current_pd_pct], marker: { color: "#e11d48", size: 11 } },
    ], { title: { text: `Sensitivity: How Changing '${sc.feature}' Affects Default Risk`, font: { size: 13 } }, xaxis: { ...numericAxis, title: sc.feature }, yaxis: { ...percentAxis, title: "Default Risk %" }, margin: { t: 35, b: 40, l: 45, r: 15 } }, { responsive: true });
  }
}

async function runBulkSim(useDemo) {
  const modelId = document.getElementById("s-model").value;
  if (!modelId) { alert("Publish a model in Model Studio first."); return; }

  let csvTxt = null;
  const f = document.getElementById("s-bulk-file").files[0];
  if (!useDemo && f) csvTxt = await readFileText(f);

  const res = await studioRequest("/api/simulator/bulk", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model_id: modelId,
      dataset_id: (!useDemo && !f) ? document.getElementById("s-bulk-ds").value : null,
      csv_content: csvTxt,
      use_demo_bulk: useDemo,
      approve_max_pd: Number(document.getElementById("s-app-pd").value),
      review_max_pd: Number(document.getElementById("s-rev-pd").value),
    }),
  });
  const data = await res.json();
  if (!res.ok) { alert(displayText(data.detail, "Request failed.")); return; }

  labelModelResult("sb", modelId);
  document.getElementById("s-bulk-results").classList.remove("hidden");
  document.getElementById("sb-rows").textContent = data.total_rows;
  document.getElementById("sb-pd").textContent = formatPercent(data.summary.mean_pd_pct);
  document.getElementById("sb-score").textContent = formatFigure(data.summary.mean_score);
  const sa = data.schema_alignment;
  document.getElementById("sb-schema").textContent = `${sa.matched}/${sa.expected} matched`;

  renderChart("plot-sb-hist", [{ type: "bar", x: data.pd_histogram.labels, y: data.pd_histogram.counts, marker: { color: "#4f46e5" } }], { title: { text: "Portfolio Risk Distribution", font: { size: 13 } }, margin: { t: 35, b: 50, l: 40, r: 15 } }, { responsive: true });
  const dc = data.summary.decision_counts;
  renderChart("plot-sb-dec", [{ type: "pie", texttemplate: "%{percent:.2%}", hovertemplate: "%{label}: %{value} (%{percent:.2%})<extra></extra>", hole: 0.52, labels: ["APPROVE", "REVIEW", "DECLINE"], values: [dc.APPROVE, dc.REVIEW, dc.DECLINE], marker: { colors: ["#10b981", "#f59e0b", "#e11d48"] } }], { title: { text: "Portfolio Decision Mix", font: { size: 13 } }, margin: { t: 35, b: 20, l: 20, r: 20 } }, { responsive: true });

  const pill = { APPROVE: "bg-emerald-100 text-emerald-800", REVIEW: "bg-amber-100 text-amber-800", DECLINE: "bg-rose-100 text-rose-800" };
  document.getElementById("sb-tbody").innerHTML = data.preview_rows.map((r) => `
    <tr><td class="py-1.5 font-semibold">${previousRuns.escape(r.record_id)}</td><td class="py-1.5 text-right">${formatPercent(r.pd_pct)}</td><td class="py-1.5 text-right">${formatFigure(r.credit_score)}</td>
    <td class="py-1.5 text-right"><span class="px-2 py-0.5 rounded-full text-[10px] font-bold ${pill[r.decision]}">${r.decision}</span></td></tr>`).join("");
}

const workspaceReady = refreshWorkspace();
