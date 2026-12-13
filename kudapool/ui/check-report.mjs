import assert from "node:assert/strict";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { chromium } from "playwright";

const [input, screenshot] = process.argv.slice(2);
if (!input) throw new Error("Usage: npm run check -- REPORT.html [SCREENSHOT.png]");
const browser = await chromium.launch({channel: "chrome", headless: true, args: ["--disable-gpu"]});
try {
  const page = await browser.newPage({viewport: {width: 1360, height: 1000}, offline: true});
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto(pathToFileURL(resolve(input)).href);
  await page.locator("#timeline .lane").first().waitFor();
  assert.match(await page.locator("#identity").textContent(), /RTX 5070/);
  assert.equal(await page.locator("section.panel").count(), 6);
  assert.ok(await page.locator("#plot circle").count() > 1);
  const start = await page.locator("#cursor").textContent();
  await page.locator("#slider").focus();
  await page.keyboard.press("End");
  assert.notEqual(await page.locator("#cursor").textContent(), start);
  assert.match(await page.locator("#raw").textContent(), /memory/);
  const point = page.locator("#plot circle[tabindex='0']").first();
  await point.focus();
  const before = await page.locator("#cursor").textContent();
  await page.keyboard.press("ArrowLeft");
  assert.notEqual(await page.locator("#cursor").textContent(), before);
  assert.equal(await page.evaluate(() => document.activeElement.closest("#plot")?.id), "plot");
  assert.equal(await page.locator("#raw").isVisible(), true);
  await page.locator("#raw").evaluate(raw => { raw.closest("details").open = false; });
  await page.locator("#arena button").first().click();
  assert.equal(await page.locator("#raw").isVisible(), true);
  assert.match(await page.locator("#raw").textContent(), /offset_bytes/);
  await page.selectOption("#budget", "12");
  const labels = await page.locator("#run option").allTextContents();
  assert.ok(labels.length && labels.every(label => label.includes("12 MiB")));
  await page.selectOption("#run", "pressure-12-cancel-resident");
  const pressure = await page.evaluate(() => ({
    preemptions: run.steps.reduce((total, step) => total + step.preempted.length, 0),
    cancellations: run.requests.filter(request => request.status === "cancelled").length,
  }));
  assert.ok(pressure.preemptions > 0);
  assert.equal(pressure.cancellations, 8);
  assert.match(await page.locator("#comparison").textContent(), new RegExp(`${pressure.preemptions} preemptions.*8 cancellations`));
  await page.selectOption("#budget", "");
  if (await page.locator("#run option[value=profile-resident]").count()) {
    await page.selectOption("#run", "profile-resident");
    const transfers = await page.evaluate(() => ({
      eagerH2D: bytes(data.profiler.eager.measured.h2d_bytes.bytes),
      residentH2D: bytes(data.profiler.resident.measured.h2d_bytes.bytes),
      residentD2H: bytes(data.profiler.resident.measured.d2h_bytes.bytes),
    }));
    assert.ok((await page.locator("#transfer-caption").textContent()).includes(
      `Measured H2D ${transfers.residentH2D} · Measured D2H ${transfers.residentD2H}`));
    assert.ok((await page.locator("#comparison").textContent()).includes(transfers.eagerH2D));
  }
  await page.selectOption("#budget", "12");
  if (screenshot) await page.screenshot({path: screenshot, fullPage: true});
  await page.setViewportSize({width: 390, height: 900});
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  await page.selectOption("#budget", "");
  const naturalPairs = await page.evaluate(() => {
    const summaries = new Map(data.runs.map(row => [row.summary.run_id, row.summary]));
    return [...summaries.values()].filter(resident => /^natural-s\d+-resident$/.test(resident.run_id))
      .map(resident => [summaries.get(resident.run_id.replace(/-resident$/, "-eager")), resident])
      .filter(([eager]) => eager);
  });
  const comparison = page.locator("#comparison");
  for (const modes of naturalPairs) {
    await page.selectOption("#run", modes[1].run_id);
    const cells = label => comparison.getByRole("row").filter({
      has: page.getByRole("cell", {name: label, exact: true}),
    }).getByRole("cell").allTextContents();
    assert.deepEqual(await cells("Completed"), ["Completed", ...modes.map(s => `${s.completed} / ${s.offered}`)]);
    if (modes.every(s => s.valid_main_comparison)) {
      assert.deepEqual(await cells("TTFT p95"), ["TTFT p95", ...modes.map(s => `${(s.ttft_p95_ns / 1e6).toFixed(1)} ms`)]);
    } else {
      assert.match(await comparison.textContent(), /Overload result/);
    }
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  }
  assert.deepEqual(errors, []);
  console.log("Recorded report rendered on Chrome and passed keyboard, budget and narrow-screen checks.");
} finally {
  await browser.close();
}
