// The same controls and result view are used by both Model Studio frontends.
function updateTuningBudget() {
  const count = document.querySelectorAll('input[name="mod_chk"]:checked').length;
  const scope = document.getElementById("m-tune-scope");
  const input = document.getElementById("m-iters");
  const budget = input.valueAsNumber;
  const models = Math.min(count, { best: 1, top3: 3, all: count }[scope.value]);
  scope.disabled = budget === 0;
  document.getElementById("tune-budget").textContent = !input.validity.valid
    ? "Choose 0 to 100 trials per model."
    : !budget ? "Only baseline models will be trained."
    : !count ? "Select at least one model."
    : `Optuna · Up to ${budget} trials per model, ${budget * models} total. Smaller search spaces finish sooner.`;
}

document.getElementById("m-tune-scope").addEventListener("change", updateTuningBudget);
document.getElementById("model-cards-grid").addEventListener("change", updateTuningBudget);
document.getElementById("m-iters").addEventListener("input", updateTuningBudget);

function renderTuning(data) {
  const panel = document.getElementById("rview-tuning");
  panel.replaceChildren();
  function add(parent, tag, text, cls = "") {
    const node = document.createElement(tag);
    node.className = cls;
    node.textContent = text;
    parent.append(node);
    return node;
  }
  const info = data.tuning;
  if (!info?.targets.length) {
    add(panel, "p", info ? "Tuning was off. Choose Balanced or Deep Search in step 4 to compare settings."
      : "This run has no adaptive tuning report.");
    return;
  }
  const fmt = n => Number.isFinite(n) ? n.toFixed(2) : "—";
  const setting = value => typeof value === "number" && value !== 0 && Math.abs(value) < 0.01
    ? value.toExponential() : JSON.stringify(value);
  const params = obj => Object.entries(obj).map(([k, v]) => k + " = " + setting(v)).join(" · ");
  add(panel, "h3", info.method + " · Before and after tuning", "text-base font-bold");
  add(panel, "p", "Trials are ranked by cross-validation score. Holdout results are for review only. A wider training minus validation AUC gap can signal overfitting.", "text-slate-600");
  for (const code of info.targets) {
    const card = add(panel, "section", "", "space-y-3 rounded-xl border border-slate-200 p-4");
    const c = data.tuned_comparisons.find(item => item.base_id === code);
    const trials = data.trials.filter(item => item.model_code === code);
    const name = data.leaderboard.find(r => r.candidate_id === code)?.model_label || code;
    add(card, "h4", name + " · " + trials.length + " trials", "font-bold text-sm text-slate-900");
    if (c) {
      const table = add(add(card, "div", "", "overflow-x-auto"), "table", "", "w-full text-right mono");
      const header = add(add(table, "thead", ""), "tr", "");
      for (const label of ["Metric", "Baseline", "Tuned", "Change"]) {
        add(header, "th", label, "py-2 px-2 first:text-left text-slate-500");
      }
      const body = add(table, "tbody", "");
      const metrics = [["cv_roc", "Validation AUC"], ["test_roc", "Holdout AUC"],
        ["test_ks", "KS (%)"], ["test_gini", "Gini"], ["roc_gap", "Train − validation AUC"]];
      if (c.scoring_metric !== "roc_auc") metrics.unshift(["cv_score", c.scoring_metric]);
      for (const [key, label] of metrics) {
        const row = add(body, "tr", "", "border-t border-slate-100");
        const a = c["base_" + key], b = c["tuned_" + key];
        const delta = Number((b - a).toFixed(2));
        add(row, "th", label, "text-left font-medium py-2 px-2");
        add(row, "td", fmt(a), "px-2");
        add(row, "td", fmt(b), "px-2 font-semibold");
        add(row, "td", (delta > 0 ? "+" : "") + fmt(delta), "px-2");
      }
      add(card, "p", "Best settings · " + params(c.best_params), "break-words text-indigo-800");
    } else {
      add(card, "p", info.skipped[code] || "Tuning failed. The baseline is still available.", "text-amber-800");
    }
    if (!trials.length) continue;
    const history = add(card, "details", "");
    add(history, "summary", "Trial history · " + data.scoring_metric, "cursor-pointer font-semibold text-indigo-700");
    const list = add(history, "ol", "", "mt-2 space-y-2 break-words");
    for (const t of trials) {
      const result = t.error ? "Failed" : fmt(t.score) + (t.selected ? " · Selected" : "");
      add(list, "li", `#${t.number} · ${result} · ${params(t.params)}`, t.selected ? "font-bold" : "");
    }
  }
}
