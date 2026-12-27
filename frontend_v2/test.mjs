import assert from "node:assert/strict";
import { chromium } from "playwright";

if (!process.env.APP) throw Error("Set APP to an isolated local test server");
const browser = await chromium.launch({ channel: "chrome" });
const p = await browser.newPage({ viewport: { width: 1440, height: 960 } });
p.setDefaultTimeout(12000);
const errors = [];
p.on("pageerror", (e) => {
  errors.push(e.message);
  console.error(e.message);
});
p.on("dialog", async (d) => {
  errors.push(d.message());
  await d.dismiss();
});
const click = (s) => p.locator(s).first().click();
const shot = async (n) =>
  p.screenshot({ path: "screens/" + n + ".png", fullPage: true });
const url = process.env.APP;
async function post(path, data) {
  const response = await p.request.post(url + "/api/" + path, { data });
  assert.ok(response.ok(), await response.text().then((t) => t.slice(0, 150)));
  return response.json();
}
try {
  const ds = (
    await post("ingest/demo", {
      dataset_name: "December portfolio",
      n_rows: 400,
    })
  ).dataset;
  const cfg = {
    dataset_id: ds.dataset_id,
    target_col: "default",
    id_col: "app_id",
    date_col: "app_date",
    models: ["LR", "DT", "NB"],
    cv_folds: 3,
    tune: false,
  };
  const first = await post("modeler/run", {
    ...cfg,
    tune: true,
    tune_scope: "top3",
    iterations: 3,
  });
  const second = await post("modeler/run", { ...cfg, models: ["LR"] });
  await post("modeler/save", {
    run_id: second.run_id,
    candidate_id: "LR",
    model_name: "Existing baseline",
    refit_on_full: true,
  });
  await p.goto(url);
  await p.waitForSelector("#m-dataset option", { state: "attached" });
  await p.selectOption("#m-dataset", ds.dataset_id);
  for (const selector of [
    "#m-dataset",
    "#t-dataset",
    "#s-bulk-ds",
    "#active-ds-badge",
  ]) {
    const label = await p.locator(selector).textContent();
    assert.match(label, /December portfolio · 400 rows/);
    assert.ok(!label.includes(ds.dataset_id));
  }
  await shot("model-studio");
  await click("#sec-btn-runs");
  await p.waitForSelector("#run-list tr");
  assert.equal(await p.locator("#run-list tr").count(), 2);
  const row = (r) =>
    p
      .locator("#run-list tr")
      .filter({ hasText: r === first ? "Run 1" : "Run 2" });
  assert.match(await row(first).innerText(), /December portfolio/);
  assert.match(await row(second).innerText(), /Existing baseline/);
  await shot("previous-runs");
  await row(first).locator("a").click();
  await p.waitForSelector("#modeler-results");
  assert.ok(p.url().endsWith("#runs/" + first.run_id));
  await p.reload();
  await p.waitForSelector("#modeler-results");
  const ids = first.leaderboard.map((r) => r.candidate_id);
  assert.deepEqual(
    await p
      .locator("#m-save-cand option")
      .evaluateAll((opts) => opts.map((o) => o.value)),
    ids,
  );
  assert.equal(await p.locator("#m-leader-tbody tr").count(), ids.length);
  assert.equal(
    await p.locator("#active-ds-badge").textContent(),
    "December portfolio · Run 1",
  );
  await shot("recalled-results");
  await click("#rtab-tuning");
  assert.equal(await p.locator("#rview-tuning table").count(), 3);
  assert.equal(await p.locator("#rview-tuning li").count(), 9);
  assert.equal(await p.locator("#rview-tuning li.font-bold").count(), 3);
  await click("#rtab-leader");
  for (const id of ids) {
    await p.selectOption("#m-save-cand", id);
    const detail = first.detailed[id];
    await click("#rtab-ks");
    assert.equal(
      await p.locator("#m-ks-tbody tr").count(),
      detail.ks_table.length,
    );
    assert.deepEqual(
      await p.locator("#plot-m-ks").evaluate((node) => node.data[0].y),
      detail.ks_table.map((k) => k.bad_rate_pct),
    );
    await click("#rtab-roc");
    assert.equal(
      await p.locator("#plot-m-roc").evaluate((node) => node.data.length),
      ids.length + 1,
    );
    assert.deepEqual(
      await p.locator("#m-cm-box .text-lg").allTextContents(),
      detail.confusion_matrix.flat().map(String),
    );
    await click("#rtab-drivers");
    assert.deepEqual(
      await p.locator("#plot-m-fi").evaluate((node) => node.data[0].y),
      detail.feature_importance
        .slice(0, 10)
        .reverse()
        .map((f) => f.feature),
    );
    await click("#rtab-leader");
  }
  await p.fill("#m-save-name", "Recalled portfolio");
  const saving = p.waitForResponse((r) => r.url().endsWith("/modeler/save"));
  await click("#publish-model button");
  const saved = (await (await saving).json()).saved;
  assert.equal(saved.run_id, first.run_id);
  assert.equal(saved.candidate_id, ids.at(-1));
  await click("#sec-btn-runs");
  await p.getByText("Recalled portfolio", { exact: true }).waitFor();
  assert.equal(await p.locator("#run-list tr").count(), 2);
  await row(second).locator("a").click();
  await p.waitForFunction(
    () => document.querySelector("#m-save-cand").options.length === 1,
  );
  assert.deepEqual(errors, []);
  console.log(
    "Both runs restored. All six candidates, tuning history and result tabs verified. Older run published with correct candidate.",
  );
} finally {
  await browser.close();
}
