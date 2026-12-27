// Reuse the studio's Results & Publish screen, including its candidate selector.
// A complete run is keyed by run_id, never by a model name or dataset.
const previousRuns = (() => {
  const list = document.getElementById("run-list");
  const search = document.getElementById("run-search");
  const status = document.getElementById("run-status");
  const badge = document.getElementById("active-ds-badge");
  const submit = publishForm.querySelector("button");
  const help = document.getElementById("m-name-help");
  const originalHelp = help.textContent;
  let entries = [];
  let recalled = null;
  let generation = 0;
  let message = "";

  function escape(value) {
    const node = document.createElement("span");
    node.textContent = value;
    return node.innerHTML;
  }

  async function get(path) {
    const response = await studioRequest(path);
    if (!response.ok) throw new Error("Could not retrieve saved results.");
    return response.json();
  }

  async function historyPages(kind) {
    const rows = [];
    for (let offset = 0; ; offset += 100) {
      const { items } = await get(
        `/api/v1/history/${kind}?limit=100&offset=${offset}`,
      );
      rows.push(...items);
      if (items.length < 100) return rows;
    }
  }

  function runEntry(run, datasets, models) {
    const id = run.run_id;
    const dataset = datasets.get(run.dataset_id) || "Unnamed dataset";
    const published = models.filter((m) => m.run_id === id);
    const names = [
      ...new Set(
        published.map((m) => displayText(m.model_name)).filter(Boolean),
      ),
    ];
    return {
      id,
      dataset,
      title: names.join(" · ") || dataset,
      date: run.created_at,
      count: run.leaderboard.length,
      winner: run.leaderboard[0],
      status: names.length ? "Published" : "Unpublished",
      candidates: run.leaderboard.map((r) => r.candidate_id).join(", "),
    };
  }

  // The earlier service kept the selected evaluation and its refit, but
  // didn't always persist a run or the other candidates. Never invent them.
  function savedEvaluation(model, datasets) {
    return {
      id: "evaluation-" + model.model_id,
      date: model.created_at,
      title: publishedName(model),
      dataset: datasets.get(model.dataset_id) || "",
      candidates: model.candidate_id,
      count: 1,
      status: "Evaluation only",
      model,
    };
  }

  function draw() {
    const term = search.value.trim().toLowerCase();
    const matches = entries.filter((item) =>
      [item.title, item.dataset, item.reference, item.candidates, item.status]
        .join(" ")
        .toLowerCase()
        .includes(term),
    );
    list.replaceChildren();
    status.textContent = [
      message,
      matches.length
        ? ""
        : entries.length
          ? "No matching runs."
          : "No previous runs found.",
    ]
      .filter(Boolean)
      .join(" ");
    for (const entry of matches) {
      const row = list.insertRow();
      const cell = (value, style = "") => {
        const td = row.insertCell();
        td.className = "py-3 pr-4 " + style;
        td.textContent = value;
        return td;
      };
      const title = cell("", "font-semibold text-slate-900 break-words");
      const label = document.createElement("span");
      label.textContent = entry.title;
      title.append(label);
      if (entry.dataset && entry.title !== entry.dataset) {
        const subtitle = document.createElement("div");
        subtitle.className = "mt-1 text-slate-500 font-normal";
        subtitle.textContent = entry.dataset;
        title.append(subtitle);
      }
      cell(
        new Date(entry.date).toLocaleString("en-GB", {
          dateStyle: "medium",
          timeStyle: "short",
        }),
        "whitespace-nowrap",
      );
      cell(entry.reference, "whitespace-nowrap");
      cell(entry.count, "mono").title = entry.candidates;
      cell(entry.winner?.candidate_id ?? "—");
      cell(entry.winner?.cv_score?.toFixed(3) ?? "—");
      cell((entry.winner ?? entry.model?.metrics)?.test_roc?.toFixed(3) ?? "—");
      cell(entry.status, "whitespace-nowrap");
      const link = document.createElement("a");
      link.className =
        "font-semibold text-indigo-600 hover:underline whitespace-nowrap";
      link.href = "#runs/" + entry.slug;
      link.textContent = "View Results →";
      cell("", "text-right").append(link);
    }
  }

  async function load(id) {
    const stamp = ++generation;
    status.textContent = "Loading previous runs…";
    list.replaceChildren();
    try {
      const [runs, datasets, workspace, original] = await Promise.all([
        historyPages("runs"),
        historyPages("datasets"),
        get("/api/workspace"),
        get("/original-models").catch(() => null),
      ]);
      if (stamp !== generation) return;
      const names = new Map(
        datasets.map((d) => [d.dataset_id, datasetName(d)]),
      );
      entries = runs.map((r) =>
        runEntry(r, names, workspace.registered_models),
      );
      const ids = new Set(entries.map((r) => r.id));
      for (const model of [
        ...workspace.registered_models,
        ...(original || []),
      ]) {
        if (ids.has(model.run_id) || !model.detailed_eval?.roc_curve) continue;
        const entry = savedEvaluation(model, names);
        if (!ids.has(entry.id)) {
          entries.push(entry);
          ids.add(entry.id);
        }
      }
      message =
        original === null
          ? "The original service is unavailable. Showing current records."
          : "";
      // Number each source independently so new runs and unavailable legacy
      // records never renumber earlier runs. Bookmarks use immutable IDs.
      let runNumber = runs.length;
      let evaluationNumber = 0;
      for (const entry of entries) {
        entry.reference = entry.model
          ? "Evaluation " + ++evaluationNumber
          : "Run " + runNumber--;
        entry.slug = encodeURIComponent(entry.id);
      }
      entries.sort((a, b) => b.date.localeCompare(a.date));
      draw();
      if (id) await recall(id, stamp);
    } catch (error) {
      if (stamp === generation)
        status.textContent =
          "Could not load previous runs. Select Model History to retry.";
    }
  }

  async function recall(id, stamp) {
    const item = entries.find((r) => r.slug === id || r.id === id);
    if (!item) {
      status.textContent = "This run is unavailable.";
      return;
    }
    const m = item.model;
    const data = m
      ? {
          leaderboard: [m.metrics],
          detailed: { [m.candidate_id]: m.detailed_eval },
          selection_audit: m.selection_audit,
        }
      : await get("/api/v1/history/runs/" + encodeURIComponent(item.id));
    if (stamp !== generation) return;
    if (
      (!m && data.run_id !== item.id) ||
      !data.leaderboard.length ||
      data.leaderboard.some((r) => !data.detailed[r.candidate_id])
    ) {
      status.textContent =
        "Incomplete saved results. This run could not be opened.";
      return;
    }
    recalled = item;
    MOD_RES = data;
    openSection("modeler");
    goStep(5);
    switchResTab("leader");
    renderModelerResults(data);
    nameField.disabled = submit.disabled = Boolean(m) || isDemo;
    help.textContent = m
      ? "Only the published evaluation was saved. The original run is unavailable for publishing."
      : originalHelp;
    window.scrollTo(0, 0);
  }

  function navigate(section, id) {
    if (section === "runs") {
      search.value = "";
      history.replaceState(null, "", "#runs");
      load(id);
    } else {
      generation++;
      if (location.hash.startsWith("#runs"))
        history.replaceState(null, "", location.pathname + location.search);
    }
  }
  function step(number) {
    if (!recalled) return;
    const ds = WS.datasets.find(
      (d) => d.dataset_id === document.getElementById("m-dataset").value,
    );
    badge.textContent =
      number === 5
        ? recalled.title + " · " + recalled.reference
        : ds
          ? datasetLabel(ds)
          : "";
    history.replaceState(
      null,
      "",
      number === 5
        ? "#runs/" + recalled.slug
        : location.pathname + location.search,
    );
  }
  function clear() {
    step(1);
    recalled = null;
    nameField.disabled = submit.disabled = false;
    help.textContent = originalHelp;
  }

  search.oninput = draw;
  async function route() {
    const match = location.hash.match(/^#runs(?:\/(.+))?$/);
    if (!match) return;
    const id = match[1] && decodeURIComponent(match[1]);
    if (!id) {
      openSection("runs");
      return;
    }
    if (entries.some((r) => r.slug === id || r.id === id)) {
      try {
        await recall(id, ++generation);
      } catch {
        status.textContent = "Unable to open this run. Try again.";
      }
    } else {
      openSection("runs", id);
    }
  }
  window.addEventListener("hashchange", route);
  workspaceReady.then(() => {
    if (isDemo && !location.hash) openSection("runs");
    else route();
  });
  return { navigate, step, clear, escape };
})();
