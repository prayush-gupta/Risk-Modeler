import assert from "node:assert/strict";
import { chromium } from "playwright";

const browser = await chromium.launch({ channel: "chrome" });
try {
  const page = await browser.newPage();
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on("pageerror", (e) => {
    errors.push(e.message);
    console.error(e.message);
  });
  page.on("request", (r) => {
    if (r.url().includes("/api/") || r.method() !== "GET") errors.push(r.url());
  });
  page.on("dialog", async (d) => {
    errors.push(d.message());
    await d.dismiss();
  });
  await page.goto(process.env.PAGES_URL);
  await page.waitForSelector("#run-list tr");
  assert.equal(await page.locator("#run-list tr").count(), 2);
  await page.locator("#run-list a").last().click();
  await page.waitForSelector("#modeler-results");
  await page.reload();
  await page.waitForSelector("#modeler-results");
  assert.equal(await page.locator("#m-save-cand option").count(), 6);
  await page.click("#wiz-pill-2");
  await page.waitForSelector("#eda-num-pick option", { state: "attached" });
  await page.click("#sec-btn-tester");
  await page.click('[onclick="runTester(true)"]');
  await page.waitForSelector("#tester-results");
  await page.click("#sec-btn-simulator");
  await page.click('[onclick="runIndividualSim()"]');
  await page.waitForSelector("#s-ind-pd");
  await page.click("#sim-btn-bulk");
  await page.click('[onclick="runBulkSim(false)"]');
  await page.waitForSelector("#sb-tbody tr");
  await page.click("#sec-btn-runs");
  await page.setViewportSize({ width: 390, height: 844 });
  await page.waitForSelector("#run-list tr");
  assert.equal(
    await page.evaluate(() => document.documentElement.scrollWidth),
    390,
  );
  const header = 'Borrower\'s <em>balance</em> & "limit"';
  const checked = await page.evaluate((column) => {
    const dataset = WS.datasets[0];
    dataset.columns = [column];
    onDatasetChange();
    const button = document.querySelector("#pill-exclude-box button");
    button.click();
    return [
      button.textContent,
      button.childElementCount,
      document.querySelector("#m-target-col").value,
      EXCLUDE_SET.has(column),
    ];
  }, header);
  assert.deepEqual(checked, [header, 0, header, true]);
  assert.deepEqual(errors, []);
  console.log(
    "Pages history, reload, exploration, drift, cases and phone layout passed.",
  );
} finally {
  await browser.close();
}
