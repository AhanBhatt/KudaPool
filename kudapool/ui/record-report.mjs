import assert from "node:assert/strict";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, resolve } from "node:path";
import { setTimeout } from "node:timers/promises";
import { pathToFileURL } from "node:url";
import { chromium } from "playwright";

const [input, output] = process.argv.slice(2);
if (!input || !output) throw new Error("Usage: npm run record -- DEMO.html DEMO.webm");

const rawEvidence = "https://github.com/AhanBhatt/KudaPool/releases/tag/v1.0";
const size = {width: 1360, height: 900};
const staging = await mkdtemp(resolve(tmpdir(), "kudapool-demo-"));
let browser;
try {
  browser = await chromium.launch({channel: "chrome", args: ["--disable-gpu"]});
  const context = await browser.newContext({viewport: size, recordVideo: {dir: staging, size}});
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto(pathToFileURL(resolve(input)).href);
  await page.locator("#run option[value=profile-eager]").waitFor({state: "attached"});

  await page.addStyleTag({content: `
    body {padding-bottom: 105px}
    #demo-caption {position: fixed; z-index:20; bottom:0; left:0; right:0;
      background:#111c28; border-top: 1px solid #426074; padding: 14px 33px 16px;
      color:#e7f4ff; box-shadow:0 -3px 22px #090e14}
    #demo-caption strong {display:block; font-size:20px; margin-bottom:3px; color:#6ee3dc}
    #demo-caption p {margin:0; font-size:16px}
    #demo-caption a {display:block; color:#b5d5ff; margin-top:3px; font-size:15px}
  `});
  await page.evaluate(() => {
    const caption = document.createElement("aside");
    caption.id = "demo-caption";
    document.body.append(caption);
  });
  async function caption(title, message, link) {
    await page.evaluate(({title, message, link}) => {
      const header = document.createElement("strong");
      const body = document.createElement("p");
      header.textContent = title;
      body.textContent = message;
      const caption = document.querySelector("#demo-caption");
      caption.replaceChildren(header, body);
      if (link) {
        const anchor = document.createElement("a");
        anchor.href = link;
        anchor.textContent = link;
        caption.append(anchor);
      }
    }, {title, message, link});
  }

  await page.selectOption("#run", "profile-eager");
  await caption("Eager transfer on the RTX 5070 Laptop GPU",
    "Two Qwen requests. Every operator uses the same FP32 CUDA kernels and synchronization as the resident run.");
  await setTimeout(6500);
  await page.locator("#play").click();
  await caption("Eager transfers repeat across generation",
    "The trace recorded 15 GiB host to device and 225 MiB device to host. The initial weight upload is separate.");
  await setTimeout(8500);

  await page.selectOption("#run", "profile-resident");
  await caption("Resident execution replays the same two requests",
    "The fixed 4 GiB arena keeps weights, KV and workspace on the GPU. Both modes use the same physical layout.");
  await setTimeout(6000);
  await page.locator("#play").click();
  await caption("Only metadata and token IDs cross during generation",
    "Nsight reconciled 9,872 bytes host to device and 64 bytes device to host. No driver allocations occurred during generation.");
  await setTimeout(10500);

  await page.selectOption("#budget", "12");
  await page.selectOption("#run", "pressure-12-cancel-resident");
  await caption("12 MiB KV capacity inside the fixed arena",
    "Thirty-two requests enter the pressure workload. This capture limits the pool to 32 physical pages.");
  await setTimeout(6500);
  const selection = await page.evaluate(() => {
    const point = run.steps.findIndex(step => step.preempted.length > 0);
    if (point < 0) throw new Error("Pressure run has no recorded preemption");
    select(point);
    return run.steps[point].preempted.length;
  });
  assert.ok(selection > 0);
  await page.locator("#timeline").scrollIntoViewIfNeeded();
  await caption("Page pressure causes preemption and recomputation",
    "The 12 MiB run logged 16 preemptions and 4,096 recomputed tokens. Completed continuations matched the 192 MiB pool.");
  await setTimeout(10500);

  const cancelled = await page.evaluate(() => {
    const request = run.requests.find(request => request.status === "cancelled");
    if (!request) throw new Error("Pressure run has no cancelled request");
    const point = run.steps.findIndex(step => step.end_ns >= request.completed_ns);
    select(point);
    inspect(request);
    document.querySelector("#raw").parentElement.open = true;
    return request.id;
  });
  assert.ok(cancelled);
  await page.locator("#evidence").scrollIntoViewIfNeeded();
  await caption("Eight clients cancel after eight generated tokens",
    "The scheduler releases their pages. The recorded request row shows the cancellation time and exact token IDs.");
  await setTimeout(10000);

  await caption("Replay the data or regenerate the captures",
    "Open the standalone report and download the benchmark rows, sanitizer logs and paired Nsight Systems traces.", rawEvidence);
  await setTimeout(10500);
  assert.deepEqual(errors, []);
  const video = page.video();
  await context.close();
  await mkdir(dirname(resolve(output)), {recursive: true});
  await video.saveAs(resolve(output));
  console.log(`Saved ${resolve(output)}`);
} finally {
  await browser?.close();
  await rm(staging, {recursive: true, force: true});
}
