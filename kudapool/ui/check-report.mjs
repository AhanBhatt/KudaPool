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
  if (await page.locator("#run option[value=natural-s7-resident]").count()) {
    await page.selectOption("#run", "natural-s7-resident");
    const natural = await page.evaluate(() => {
      const eager = data.runs.find(item => item.summary.run_id === "natural-s7-eager");
      return {
        completed: run.summary.completed,
        offered: run.summary.offered,
        validPair: run.summary.valid_main_comparison && eager?.summary.valid_main_comparison,
      };
    });
    const displayed = await page.locator("#comparison").textContent();
    const completed = `${natural.completed} / ${natural.offered}`;
    assert.ok(displayed.includes(completed));
    if (natural.validPair) assert.match(displayed, /TTFT p95/);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  }
  assert.deepEqual(errors, []);
  console.log("Recorded report rendered on Chrome and passed keyboard, budget and narrow-screen checks.");
} finally {
  await browser.close();
}
