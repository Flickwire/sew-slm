// Simple English Wikipedia tools for the browser. A port of sew_tools (Python): same API
// requests, same text clean-up and same result formatting, so the model sees what it saw
// in training.

const API = "https://simple.wikipedia.org/w/api.php";
// Browsers do not let pages set User-Agent; Wikimedia reads Api-User-Agent instead.
const API_USER_AGENT = "sew-slm-web/0.1 (https://github.com/Flickwire/sew-slm)";

export interface SearchHit { title: string; snippet: string }
export interface Article { title: string; text: string }

// ---- text clean-up (sew_tools/textclean.py) ----

const cp = (s: string) => Array.from(s); // Python slices by code point

export function cleanPlain(text: string): string {
  text = text.replace(/\r/g, "");
  text = text.replace(/\(\s*[,;]?\s*\)/g, "");
  text = text.replace(/[ \t ]+/g, " ");
  text = text.replace(/ +([,.;:!?])/g, "$1");
  const lines = text
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => l && !["thumb|", "|", "{|", "|}", "!"].some((p) => l.startsWith(p)));
  text = lines.join("\n").replace(/\n{3,}/g, "\n\n");
  return text.trim();
}

export function firstSentences(text: string, n = 2, maxChars = 400): string {
  const para = text.trim().split("\n")[0];
  const parts = para.split(/(?<=[.!?])\s+(?=[A-Z0-9"'])/);
  let out = "";
  for (const p of parts.slice(0, n)) {
    if (out && cp(out).length + cp(p).length + 1 > maxChars) break;
    out = (out + " " + p).trim();
  }
  return cp(out).slice(0, maxChars).join("").trim();
}

export function truncate(text: string, maxChars: number): string {
  const c = cp(text);
  if (c.length <= maxChars) return text;
  const s = c.slice(0, maxChars).join("");
  const i = s.lastIndexOf(" ");
  return i < 0 ? s : s.slice(0, i);
}

export function cleanExtract(extract: string | undefined): string {
  return cleanPlain((extract ?? "").replace(/\n?==+[^=]+==+\n?/g, "\n"));
}

// ---- API ----

export class ToolError extends Error {
  // names match the Python exception names the model saw in training ("Error: <name>")
  constructor(public kind: "RateLimited" | "URLError" | "HTTPError" | "TimeoutError") {
    super(kind);
  }
}

async function get(params: Record<string, string | number>): Promise<any> {
  const qs = new URLSearchParams({ ...Object.fromEntries(Object.entries(params).map(([k, v]) => [k, String(v)])),
    format: "json", formatversion: "2", origin: "*" });
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 15000);
  let r: Response;
  try {
    r = await fetch(`${API}?${qs}`, { headers: { "Api-User-Agent": API_USER_AGENT }, signal: ctrl.signal });
  } catch (e) {
    throw new ToolError((e as Error).name === "AbortError" ? "TimeoutError" : "URLError");
  } finally {
    clearTimeout(timer);
  }
  if (r.status === 429) throw new ToolError("RateLimited");
  if (!r.ok) throw new ToolError("HTTPError");
  const data = await r.json();
  if (data.error) throw new ToolError("HTTPError");
  return data;
}

function pagesWithExtracts(data: any): { title: string; text: string; index: number }[] {
  const pages: any[] = data?.query?.pages ?? [];
  return pages
    .map((p) => ({ title: p.title as string, text: cleanExtract(p.extract), index: p.index ?? 0 }))
    .filter((p) => p.text)
    .sort((a, b) => a.index - b.index);
}

const searchParams = (q: string, n: number) => ({
  action: "query", generator: "search", gsrsearch: q, gsrlimit: n, gsrnamespace: 0,
  prop: "extracts", exintro: 1, explaintext: 1, exlimit: n,
});

export async function search(query: string, n = 3): Promise<SearchHit[]> {
  const pages = pagesWithExtracts(await get(searchParams(query, n)));
  return pages.map((p) => ({ title: p.title, snippet: firstSentences(p.text) }));
}

export async function read(title: string, maxChars = 900): Promise<Article | null> {
  let pages = pagesWithExtracts(await get({ action: "query", prop: "extracts", explaintext: 1, exintro: 1,
    redirects: 1, titles: title }));
  if (!pages.length) pages = pagesWithExtracts(await get(searchParams(title, 1)));
  if (!pages.length) return null;
  return { title: pages[0].title, text: truncate(pages[0].text, maxChars) };
}

// ---- formatting (sewslm/chat_format.py) ----

export function formatSearch(hits: SearchHit[]): string {
  if (!hits.length) return "No results.";
  return hits.map((h, i) => `[${i + 1}] ${h.title}: ${h.snippet}`).join("\n");
}

export function formatRead(a: Article | null): string {
  return a ? `${a.title}: ${a.text}` : "No article with that title.";
}

export const articleUrl = (title: string) =>
  `https://simple.wikipedia.org/wiki/${encodeURIComponent(title.replace(/ /g, "_"))}`;
