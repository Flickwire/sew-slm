/// <reference lib="webworker" />
// Runs the model and the tool loop off the main thread.
import { AutoModelForCausalLM, AutoTokenizer, Tensor, TextStreamer, env } from "@huggingface/transformers";
import type { PreTrainedModel, PreTrainedTokenizer } from "@huggingface/transformers";
import { ASSISTANT, CALL, END, END_CALL, END_OF_TEXT, END_RESULT, RESULT, USER, parseCall } from "./format";
import type { FromWorker, ToWorker, ToolStep } from "./protocol";
import { ToolError, formatRead, formatSearch, read, search } from "./wiki";
import { cacheCheck, runBench } from "./bench";
// Vite emits this file as a hashed asset; ONNX Runtime is pointed at it below.
import ortWasmUrl from "../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm?url";

const MAX_CALLS = 3;
const MAX_NEW_TOKENS = 200;
const MODEL_ID = "sew-slm";

let tokenizer: PreTrainedTokenizer;
let model: PreTrainedModel;
let stopIds: number[] = [];
let busy: Promise<void> = Promise.resolve();

const post = (m: FromWorker) => (self as unknown as Worker).postMessage(m);

async function load(modelUrl: string, ortUrl: string) {
  env.allowRemoteModels = false;
  // serve the ONNX Runtime runtime from this site, not a CDN: the .wasm is a Vite asset,
  // the small .mjs loader is copied to public/ort/ by scripts/copy-ort.mjs
  (env.backends.onnx as any).wasm.wasmPaths = {
    mjs: ortUrl + "ort-wasm-simd-threaded.asyncify.mjs",
    wasm: new URL(ortWasmUrl, self.location.href).href,
  };
  env.allowLocalModels = true;
  env.localModelPath = modelUrl;
  const files: Record<string, { loaded: number; total: number }> = {};
  const progress_callback = (p: any) => {
    if (p.status === "progress" && p.total) {
      files[p.file] = { loaded: p.loaded, total: p.total };
      const v = Object.values(files);
      post({ type: "progress", loaded: v.reduce((a, f) => a + f.loaded, 0), total: v.reduce((a, f) => a + f.total, 0) });
    }
  };
  tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID, { progress_callback });
  // The 8-bit model is ~14 MB and fast on WASM; quantised ops are not reliably supported on WebGPU.
  model = await AutoModelForCausalLM.from_pretrained(MODEL_ID, { dtype: "q8", device: "wasm", progress_callback });
  stopIds = [END, END_CALL, END_OF_TEXT].map((t) => tokenizer.convert_tokens_to_ids(t));
  post({ type: "ready", device: "wasm", dtype: "q8" });
}

const encode = (text: string): number[] =>
  Array.from(tokenizer.encode(text, { add_special_tokens: false }) as number[]);

const toTensor = (ids: number[]) =>
  new Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]);

// The attention cache (keys and values for every token read so far) is kept between the
// generate calls of one question, so after a tool result only the new tokens are read instead
// of the whole conversation again.
type Cache = { dispose(): Promise<void> } | null;

async function generate(ids: number[], cache: Cache, onText: (t: string) => void): Promise<{ fresh: number[]; cache: Cache }> {
  let text = "";
  const streamer = new TextStreamer(tokenizer, {
    skip_prompt: true,
    skip_special_tokens: false,
    callback_function: (t: string) => { text += t; onText(text); },
  });
  const out = (await model.generate({
    input_ids: toTensor(ids),
    attention_mask: new Tensor("int64", new BigInt64Array(ids.length).fill(1n), [1, ids.length]),
    max_new_tokens: MAX_NEW_TOKENS,
    do_sample: false,
    eos_token_id: stopIds,
    streamer,
    return_dict_in_generate: true,
    ...(cache ? { past_key_values: cache } : {}),
  } as any)) as { sequences: Tensor; past_key_values: Cache };
  const all = Array.from(out.sequences.data as BigInt64Array, Number);
  return { fresh: all.slice(ids.length), cache: out.past_key_values };
}

async function runTool(tool: "search" | "read", arg: string, step: ToolStep): Promise<string> {
  try {
    if (tool === "search") {
      const hits = await search(arg, 3);
      Object.assign(step, { hits });
      return formatSearch(hits);
    }
    const article = await read(arg);
    Object.assign(step, { article });
    return formatRead(article);
  } catch (e) {
    const kind = e instanceof ToolError ? e.kind : "URLError";
    Object.assign(step, { error: kind });
    return `Error: ${kind}`;
  }
}

async function ask(id: number, question: string) {
  const t0 = performance.now();
  let generated = 0;
  let ids = encode(USER + question + END + ASSISTANT);
  let cache: Cache = null;
  try {
    for (let call = 0; call <= MAX_CALLS; call++) {
      const r = await generate(ids, cache, (text) => {
        if (!text.startsWith(CALL)) post({ type: "draft", id, text: text.replace(/<\|[^|]*\|>/g, "") });
      });
      const fresh = r.fresh;
      cache = r.cache;
      generated += fresh.length;
      ids = ids.concat(fresh);
      const piece = tokenizer.decode(fresh, { skip_special_tokens: false });
      if (piece.endsWith(END_CALL) && piece.includes(CALL)) {
        const raw = piece.slice(piece.indexOf(CALL) + CALL.length, -END_CALL.length);
        const parsed = parseCall(raw);
        let result: string;
        if (!parsed) {
          const step: ToolStep = { tool: "invalid", arg: raw.trim(), done: true };
          post({ type: "step", id, index: call, step });
          result = "Unknown tool.";
        } else {
          const step = { tool: parsed.tool, arg: parsed.arg, done: false } as ToolStep;
          post({ type: "step", id, index: call, step: { ...step } });
          result = await runTool(parsed.tool, parsed.arg, step);
          step.done = true;
          post({ type: "step", id, index: call, step });
        }
        ids = ids.concat(encode(RESULT + result + END_RESULT));
        continue;
      }
      const answer = tokenizer.decode(fresh.filter((t) => !stopIds.includes(t)), { skip_special_tokens: true }).trim();
      post({ type: "answer", id, text: answer, ms: performance.now() - t0, tokens: generated });
      return;
    }
    post({ type: "answer", id, text: "(I stopped after too many lookups.)", ms: performance.now() - t0, tokens: generated });
  } finally {
    await cache?.dispose();
  }
}

self.onmessage = (e: MessageEvent<ToWorker>) => {
  const m = e.data;
  if (m.type === "load") {
    load(m.modelUrl, m.ortUrl).catch((err) => post({ type: "load-error", message: String(err?.message ?? err) }));
  } else if (m.type === "ask") {
    busy = busy.then(() => ask(m.id, m.question)).catch((err) =>
      post({ type: "ask-error", id: m.id, message: String(err?.message ?? err) }));
  } else if (m.type === "bench") {
    busy = busy.then(async () => {
      const wasm = (env.backends.onnx as any).wasm;
      const rows = await runBench(model, m.contexts);
      // a fixed search result (from the "volcano" example), so the check needs no network
      const result = formatSearch([
        { title: "Volcano", snippet: "A volcano is a place where hot melted rock, called magma, comes out of the ground. It is usually a mountain." },
        { title: "Mount Vesuvius", snippet: "Mount Vesuvius is a volcano near Naples in Italy." },
        { title: "Lava", snippet: "Lava is melted rock that comes out of a volcano." },
      ]);
      const check = await cacheCheck(model, encode(USER + "What is a volcano?" + END + ASSISTANT),
        encode(RESULT + result + END_RESULT), stopIds);
      post({ type: "bench", rows, threads: wasm.numThreads ?? 1, isolated: self.crossOriginIsolated,
        cacheCheck: { matches: check.matches, call: tokenizer.decode(check.call), answer: tokenizer.decode(check.cached) } });
    }).catch((err) => post({ type: "load-error", message: String(err?.message ?? err) }));
  }
};
