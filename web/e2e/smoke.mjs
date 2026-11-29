// End-to-end check in headless Chromium:
//   node e2e/smoke.mjs [url] [screenshot.png]
// Expects the site to be served at `url` (default http://localhost:4173/), e.g. `npm run preview`.
// RELAY_WIKI=1 relays the page's Wikipedia API requests through curl (for networks where
// Wikimedia rate-limits the browser's shared IP; the page code is unchanged).
import { createRequire } from "node:module";
// Playwright is used from wherever it is installed (globally or in node_modules).
const { chromium } = createRequire(import.meta.url)("playwright");

const url = process.argv[2] ?? "http://localhost:4173/";
const shot = process.argv[3];
// Use the environment's HTTPS proxy if there is one (credentials must be passed separately).
const proxyEnv = process.env.HTTPS_PROXY || process.env.https_proxy;
let proxy;
if (proxyEnv) {
  const u = new URL(proxyEnv);
  proxy = { server: `${u.protocol}//${u.host}`, bypass: "localhost,127.0.0.1",
    ...(u.username ? { username: decodeURIComponent(u.username), password: decodeURIComponent(u.password) } : {}) };
}
const browser = await chromium.launch(proxy ? { proxy } : {});
const page = await browser.newPage({ viewport: { width: 900, height: 1000 }, deviceScaleFactor: shot ? 2 : 1 });
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });

if (process.env.RELAY_WIKI === "1") {
  const { execFileSync } = await import("node:child_process");
  await page.route("https://simple.wikipedia.org/w/api.php**", async (route) => {
    const req = route.request();
    const ua = req.headers()["api-user-agent"] ?? "sew-slm-web/0.1 (https://github.com/Flickwire/sew-slm)";
    let body = "", status = 200;
    for (let attempt = 0; attempt < 4; attempt++) {
      const out = execFileSync("curl", ["-s", "-w", "\n%{http_code}", "-A", ua, req.url()], { encoding: "utf8" });
      const i = out.lastIndexOf("\n");
      body = out.slice(0, i); status = Number(out.slice(i + 1));
      if (status !== 429) break;
      await new Promise((r) => setTimeout(r, 15000));
    }
    await route.fulfill({ status, body, headers: { "content-type": "application/json", "access-control-allow-origin": "*" } });
  });
}

await page.goto(url);
// coi-sw.js reloads the page once to make it cross-origin isolated (multithreading)
await page.waitForFunction(() => window.crossOriginIsolated, null, { timeout: 15000 }).catch(() => {});
await page.waitForLoadState("load");
console.log("cross-origin isolated:", await page.evaluate(() => window.crossOriginIsolated));

// 1. live Wikipedia from the page (CORS + Api-User-Agent)
const live = await page.evaluate(async () => { try {
  const qs = new URLSearchParams({ action: "query", generator: "search", gsrsearch: "volcano", gsrlimit: "3",
    gsrnamespace: "0", prop: "extracts", exintro: "1", explaintext: "1", exlimit: "3", format: "json",
    formatversion: "2", origin: "*" });
  const r = await fetch(`https://simple.wikipedia.org/w/api.php?${qs}`,
    { headers: { "Api-User-Agent": "sew-slm-web/0.1 (https://github.com/Flickwire/sew-slm)" } });
  if (!r.ok) return { status: r.status };
  const d = await r.json();
  return { status: r.status, titles: (d.query?.pages ?? []).map((p) => p.title) };
} catch (e) { return { error: String(e) }; } });
console.log("live API from browser:", JSON.stringify(live));

// 2. model loads and answers
const t0 = Date.now();
await page.getByRole("button", { name: "What is a volcano?" }).click();
await page.waitForSelector(".model-card.ready, .model-card.error", { timeout: 120000 }).catch(async (e) => {
  console.log("card:", await page.locator(".model-card").innerText(), "\nerrors:", errors); throw e; });
if (await page.locator(".model-card.error").count()) {
  console.log("load error:", await page.locator(".model-card").innerText(), errors); process.exit(1);
}
console.log(`model loaded in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
await page.waitForSelector(".meta, .answer.error", { timeout: 180000 });
const steps = await page.locator(".step-head").allInnerTexts();
const answer = await page.locator(".answer").last().innerText();
const meta = await page.locator(".meta").last().innerText().catch(() => "");
console.log("tool steps:", JSON.stringify(steps.map((s) => s.replace(/\s+/g, " "))));
console.log("answer:", answer.slice(0, 300));
console.log("meta:", meta);
if (shot) {
  if (steps.length) await page.locator(".step-head").first().click().catch(() => {});
  await page.screenshot({ path: shot, fullPage: true });
}
console.log("page errors:", errors.length ? errors : "none");
await browser.close();
