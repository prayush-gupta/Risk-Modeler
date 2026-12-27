// The Pages build reads only an isolated synthetic snapshot.
const isDemo = document.body.dataset.demo === "true";
let demoData;
async function studioRequest(path, options) {
  if (!isDemo) return fetch(path, options);
  if (!demoData) {
    const response = await fetch("./demo.json");
    if (!response.ok) throw Error("Sample data unavailable");
    demoData = await response.json();
  }
  const key = path.split("?")[0];
  const runs = "/api/v1/history/runs";
  const data = key.startsWith(runs + "/")
    ? demoData[runs].items.find(
        (run) => run.run_id === key.slice(runs.length + 1),
      )
    : demoData[key];
  return data === undefined
    ? new Response(null, { status: 404 })
    : Response.json(data);
}

if (isDemo) {
  const banner = document.createElement("div");
  banner.className = "bg-indigo-950 text-white text-center px-4 py-2 text-xs";
  banner.textContent =
    "Sample workspace · 400 synthetic applications · Explore saved results. Uploads, training and publishing require the local app.";
  document.body.prepend(banner);
  document.querySelector("#wiz-pill-1").textContent = "1. Sample data";
  document.querySelector("#wiz-pill-5").textContent = "3. Saved results";
  document.querySelector("#wiz-step-1 button").textContent =
    "Explore sample data →";
  for (const field of document.querySelectorAll("input, select, textarea")) {
    if (
      !["run-search", "m-save-cand", "eda-num-pick", "eda-cat-pick"].includes(
        field.id,
      )
    )
      field.disabled = true;
  }
  for (const [action, label] of Object.entries({
    "runTester(true)": "View sample stress test",
    "runIndividualSim()": "View sample assessment",
    "runBulkSim(false)": "View portfolio scores",
  })) {
    document.querySelector('[onclick="' + action + '"]').textContent = label;
  }
  document.querySelector('label[for="m-save-cand"]').textContent =
    "Inspect model variant";
  document.querySelector("#publish-model button").disabled = true;
}
