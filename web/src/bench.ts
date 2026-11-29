// Speed benchmark, run in the worker when the page is opened with ?bench.
// It feeds synthetic token ids (no Wikipedia calls), so the numbers measure only the model.
import { Tensor } from "@huggingface/transformers";
import type { PreTrainedModel } from "@huggingface/transformers";

export interface BenchRow {
  context: number;
  prefillMs: number;      // read N tokens from scratch and produce the first new one
  decodeTokPerS: number;  // greedy generation speed with N tokens already in context
  resumeMs: number;       // N - 200 tokens cached, read 200 new tokens (a tool result), produce one token
}

const ones = (n: number) => new Tensor("int64", new BigInt64Array(n).fill(1n), [1, n]);
const ids = (n: number, seed: number) => {
  // ordinary tokens only (special tokens are the first few ids)
  let s = seed;
  const a = new BigInt64Array(n);
  for (let i = 0; i < n; i++) { s = (s * 1103515245 + 12345) % 2147483648; a[i] = BigInt(16 + (s % 8000)); }
  return new Tensor("int64", a, [1, n]);
};

async function gen(model: PreTrainedModel, input: Tensor, newTokens: number, past?: unknown) {
  const t0 = performance.now();
  const out = (await model.generate({
    input_ids: input,
    attention_mask: ones(input.dims[1]),
    max_new_tokens: newTokens,
    min_new_tokens: newTokens,
    do_sample: false,
    return_dict_in_generate: true,
    ...(past ? { past_key_values: past } : {}),
  } as any)) as any;
  return { ms: performance.now() - t0, out };
}

const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];

export async function runBench(model: PreTrainedModel, contexts = [128, 512, 1000], reps = 3): Promise<BenchRow[]> {
  await gen(model, ids(64, 1), 4); // warm-up
  const rows: BenchRow[] = [];
  for (const n of contexts) {
    const pre: number[] = [], dec: number[] = [], res: number[] = [];
    for (let r = 0; r < reps; r++) {
      const x = ids(n, 7 + r);
      const p = await gen(model, x, 1);
      pre.push(p.ms);
      const d = await gen(model, x, 33);
      dec.push(32 / ((d.ms - p.ms) / 1000));
      // tool resume: cache the first n - 200 tokens, then add 200
      const head = Math.max(n - 200, 1);
      const first = await gen(model, new Tensor("int64", (x.data as BigInt64Array).slice(0, head), [1, head]), 1);
      const seq = first.out.sequences as Tensor;
      const tail = (x.data as BigInt64Array).slice(head);
      const full = new BigInt64Array(seq.dims[1] + tail.length);
      full.set(seq.data as BigInt64Array);
      full.set(tail, seq.dims[1]);
      const fullT = new Tensor("int64", full, [1, full.length]);
      const t = await gen(model, fullT, 1, first.out.past_key_values);
      res.push(t.ms);
    }
    rows.push({ context: n, prefillMs: median(pre), decodeTokPerS: median(dec), resumeMs: median(res) });
  }
  return rows;
}

/** Checks that resuming from the cache gives the same greedy answer as reading from scratch, on a
 *  real conversation: the model writes its tool call, `result` is appended, then the answer is
 *  generated both ways. (Random tokens are no good for this: the 8-bit model quantises
 *  activations per call, so near-ties between candidate tokens can flip either way.) */
export async function cacheCheck(model: PreTrainedModel, prompt: number[], result: number[], stop: number[]) {
  const run = async (input: number[], past?: unknown) => {
    const out = (await model.generate({
      input_ids: new Tensor("int64", BigInt64Array.from(input.map(BigInt)), [1, input.length]),
      attention_mask: ones(input.length), max_new_tokens: 80, do_sample: false, eos_token_id: stop,
      return_dict_in_generate: true, ...(past ? { past_key_values: past } : {}),
    } as any)) as any;
    return { ids: Array.from(out.sequences.data as BigInt64Array, Number), past: out.past_key_values };
  };
  const first = await run(prompt);
  const input = first.ids.concat(result);
  const cached = (await run(input, first.past)).ids.slice(input.length);
  const scratch = (await run(input)).ids.slice(input.length);
  return { call: first.ids.slice(prompt.length), cached, scratch,
    matches: cached.length === scratch.length && cached.every((v, i) => v === scratch[i]) };
}
