// Speed benchmark in headless Chromium:
//   node e2e/bench.mjs [url] [out.json]
// Expects the site at `url` (default http://localhost:4173/), e.g. `npm run preview`.
// Loads the page with ?bench, which times the model on synthetic tokens (no Wikipedia calls):
// prefill, decoding speed and resuming after a 200-token tool result, at several context lengths.
import { createRequire } from "node:module";
import { writeFileSync } from "node:fs";
const { chromium } = createRequire(import.meta.url)("playwright");

const url = new URL(process.argv[2] ?? "http://localhost:4173/");
url.searchParams.set("bench", "1");
// the HTTP disk cache can fail on large files in some sandboxes; the page has its own cache
const browser = await chromium.launch({ args: ["--disable-http-cache"] });
const page = await browser.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
page.on("requestfailed", (r) => errors.push(`failed ${r.url()} ${r.failure()?.errorText}`));
await page.goto(url.href);
// coi-sw.js reloads the page once to make it cross-origin isolated (multithreading)
await page.waitForFunction(() => window.crossOriginIsolated, null, { timeout: 15000 }).catch(() => {});
await page.waitForLoadState("load");
await page.getByRole("button", { name: /Load model/ }).click();
await page.waitForSelector("#bench, .model-card.error", { timeout: 600000 });
if (await page.locator(".model-card.error").count()) {
  console.log("error:", await page.locator(".model-card").innerText(), errors);
  process.exit(1);
}
const result = JSON.parse(await page.locator("#bench").innerText());
console.log(`threads ${result.threads}, cross-origin isolated ${result.isolated}`);
console.log("context  prefill ms  decode tok/s  tool-resume ms");
for (const r of result.rows)
  console.log(`${String(r.context).padStart(7)}  ${r.prefillMs.toFixed(0).padStart(10)}  ${r.decodeTokPerS.toFixed(1).padStart(12)}  ${r.resumeMs.toFixed(0).padStart(14)}`);
const c = result.cacheCheck;
console.log(`cache check: ${c.matches ? "same answer with and without the cache" : "ANSWERS DIFFER"}`);
console.log(`  call: ${c.call}\n  answer: ${c.answer}`);
if (!c.matches) process.exitCode = 1;
if (process.argv[3]) writeFileSync(process.argv[3], JSON.stringify(result, null, 1));
await browser.close();
