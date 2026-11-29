import { useCallback, useEffect, useRef, useState } from "react";
import type { FromWorker, ToolStep } from "./protocol";
import { articleUrl } from "./wiki";

const REPO = "https://github.com/Flickwire/sew-slm";
const HF = "https://huggingface.co/Flickwire/sew-slm";
const EXAMPLES = ["What is a volcano?", "Who was Ada Lovelace?", "Tell me more about the Moon.", "Where is Lüdenscheid?"];

type Status = "idle" | "loading" | "ready" | "error";
interface Turn {
  id: number;
  question: string;
  steps: ToolStep[];
  draft: string;
  answer?: string;
  error?: string;
  ms?: number;
  tokens?: number;
}

// ?bench runs a speed benchmark once the model has loaded (see src/bench.ts and e2e/bench.mjs)
const BENCH = new URLSearchParams(location.search).has("bench");

const mb = (b: number) => `${(b / 1e6).toFixed(1)} MB`;

export default function App() {
  const worker = useRef<Worker | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [progress, setProgress] = useState({ loaded: 0, total: 0 });
  const [loadError, setLoadError] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const [bench, setBench] = useState<Extract<FromWorker, { type: "bench" }> | null>(null);
  const [theme, setTheme] = useState<"light" | "dark">(() =>
    (localStorage.getItem("theme") as "light" | "dark") ??
    (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  const pending = useRef<{ id: number; question: string }[]>([]);
  const nextId = useRef(1);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("theme", theme);
  }, [theme]);

  const update = (id: number, f: (t: Turn) => Turn) => setTurns((ts) => ts.map((t) => (t.id === id ? f(t) : t)));

  const send = useCallback((question: string) => {
    const id = nextId.current++;
    setTurns((ts) => [...ts, { id, question, steps: [], draft: "" }]);
    worker.current!.postMessage({ type: "ask", id, question });
  }, []);

  const load = useCallback(() => {
    if (worker.current) return;
    setStatus("loading");
    const w = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    worker.current = w;
    w.onmessage = (e: MessageEvent<FromWorker>) => {
      const m = e.data;
      switch (m.type) {
        case "progress": setProgress({ loaded: m.loaded, total: m.total }); break;
        case "ready":
          setStatus("ready");
          if (BENCH) w.postMessage({ type: "bench" });
          pending.current.splice(0).forEach((p) => w.postMessage({ type: "ask", ...p }));
          break;
        case "load-error": setStatus("error"); setLoadError(m.message); break;
        case "step": update(m.id, (t) => { const steps = [...t.steps]; steps[m.index] = m.step; return { ...t, steps, draft: "" }; }); break;
        case "draft": update(m.id, (t) => ({ ...t, draft: m.text })); break;
        case "answer": update(m.id, (t) => ({ ...t, answer: m.text, draft: "", ms: m.ms, tokens: m.tokens })); break;
        case "ask-error": update(m.id, (t) => ({ ...t, error: m.message })); break;
        case "bench": setBench(m); console.log("bench", JSON.stringify(m)); break;
      }
    };
    // A root-relative path, not a full URL: transformers.js 4.3 skips its local-file check for
    // http(s) URLs when remote models are disabled, and then reports the files as missing.
    const base = new URL(import.meta.env.BASE_URL, location.href);
    w.postMessage({ type: "load", modelUrl: new URL("models/", base).pathname, ortUrl: new URL("ort/", base).href });
  }, []);

  const busy = turns.some((t) => t.answer === undefined && !t.error);

  const submit = (q: string) => {
    q = q.trim();
    if (!q || busy) return;
    setInput("");
    if (status === "ready") return send(q);
    // queue the question until the model has loaded
    const id = nextId.current++;
    setTurns((ts) => [...ts, { id, question: q, steps: [], draft: "" }]);
    pending.current.push({ id, question: q });
    load();
  };

  useEffect(() => { bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }, [turns]);

  const pct = progress.total ? Math.round((100 * progress.loaded) / progress.total) : 0;

  return (
    <div className="page">
      <header className="top">
        <a className="brand" href={REPO}><span className="logo">W</span> SEW-SLM</a>
        <button className="icon-btn" aria-label="Toggle colour theme"
          onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>{theme === "dark" ? "☀" : "☾"}</button>
      </header>

      <main>
        {turns.length === 0 && (
          <section className="hero">
            <h1>A tiny model that <em>looks things up</em>.</h1>
            <p>
              A 14-million-parameter language model trained only on Simple English Wikipedia. It runs entirely in
              your browser and answers by searching and reading Simple English Wikipedia, so it can use articles
              written after it was trained.
            </p>
            <div className="badges">
              <span>14M parameters</span><span>About 20 MB to download</span><span>Runs on your device</span>
            </div>
          </section>
        )}

        <section className={`model-card ${status}`}>
          {status === "idle" && (<>
            <div><strong>Model not loaded</strong><span className="muted">It loads automatically when you ask a question.</span></div>
            <button className="btn" onClick={load}>Load model · 14 MB</button>
          </>)}
          {status === "loading" && (<>
            <div><strong>Loading model…</strong><span className="muted">{progress.total ? `${mb(progress.loaded)} of ${mb(progress.total)}` : "Starting"}</span></div>
            <div className="bar"><div style={{ width: `${pct}%` }} /></div>
          </>)}
          {status === "ready" && (
            <div><strong><span className="dot" />Ready</strong><span className="muted">Running on this device with WebAssembly, 8-bit weights.</span></div>)}
          {status === "error" && (
            <div><strong>Could not load the model</strong><span className="muted">{loadError}</span></div>)}
        </section>

        {bench && <pre id="bench">{JSON.stringify(bench, null, 1)}</pre>}

        <div className="thread">
          {turns.map((t) => (
            <article key={t.id} className="turn">
              <div className="bubble user">{t.question}</div>
              <div className="bubble bot">
                {t.steps.map((s, i) => <StepCard key={i} step={s} />)}
                {t.answer !== undefined ? (
                  <p className="answer">{t.answer}</p>
                ) : t.error ? (
                  <p className="answer error">Something went wrong: {t.error}</p>
                ) : t.draft ? (
                  <p className="answer typing">{t.draft}</p>
                ) : (
                  <p className="thinking"><span /><span /><span /></p>
                )}
                {t.ms !== undefined && (
                  <div className="meta">{(t.ms / 1000).toFixed(1)} s · {t.tokens} tokens generated</div>)}
              </div>
            </article>
          ))}
          <div ref={bottom} />
        </div>

        {turns.length === 0 && (
          <div className="examples">
            {EXAMPLES.map((q) => <button key={q} onClick={() => submit(q)}>{q}</button>)}
          </div>
        )}
      </main>

      <form className="composer" onSubmit={(e) => { e.preventDefault(); submit(input); }}>
        <input value={input} onChange={(e) => setInput(e.target.value)} placeholder="Ask about anything on Simple English Wikipedia…"
          aria-label="Question" maxLength={200} />
        <button className="btn send" disabled={!input.trim() || busy} aria-label="Ask">Ask</button>
      </form>

      <footer>
        <p>
          Trained on text from <a href="https://simple.wikipedia.org">Simple English Wikipedia</a> by Wikipedia
          contributors, licensed under <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.
          The model is released under the same licence.
        </p>
        <p>
          <a href={REPO}>Source code</a> · <a href={HF}>Model on Hugging Face</a> · Not affiliated with or endorsed
          by the Wikimedia Foundation. Answers can be wrong; check the linked articles.
        </p>
      </footer>
    </div>
  );
}

function StepCard({ step }: { step: ToolStep }) {
  const [open, setOpen] = useState(false);
  if (step.tool === "invalid") return <div className="step error">Made an invalid tool call: <code>{step.arg}</code></div>;
  const label = step.tool === "search" ? <>Searched for <b>{step.arg}</b></> : <>Read <b>{step.arg}</b></>;
  const n = step.tool === "search" ? step.hits?.length ?? 0 : step.article ? 1 : 0;
  return (
    <div className={`step ${step.error ? "error" : ""}`}>
      <button className="step-head" onClick={() => setOpen(!open)} disabled={!step.done} aria-expanded={open}>
        <span className="step-icon">{step.tool === "search" ? "⌕" : "❏"}</span>
        <span className="step-label">{label}</span>
        <span className="step-status">
          {!step.done ? "…" : step.error ? step.error : step.tool === "search" ? `${n} result${n === 1 ? "" : "s"}` : n ? "1 article" : "not found"}
        </span>
        {step.done && !step.error && n > 0 && <span className={`chev ${open ? "open" : ""}`}>›</span>}
      </button>
      {open && step.tool === "search" && step.hits && (
        <ul className="hits">
          {step.hits.map((h) => (
            <li key={h.title}><a href={articleUrl(h.title)} target="_blank" rel="noreferrer">{h.title}</a><span>{h.snippet}</span></li>
          ))}
        </ul>
      )}
      {open && step.tool === "read" && step.article && (
        <div className="hits"><a href={articleUrl(step.article.title)} target="_blank" rel="noreferrer">{step.article.title}</a>
          <p>{step.article.text}</p></div>
      )}
    </div>
  );
}
