import type { SearchHit, Article } from "./wiki";

export type ToolStep =
  | { tool: "search"; arg: string; hits?: SearchHit[]; error?: string; done: boolean }
  | { tool: "read"; arg: string; article?: Article | null; error?: string; done: boolean }
  | { tool: "invalid"; arg: string; done: boolean };

export type ToWorker =
  | { type: "load"; modelUrl: string; ortUrl: string }
  | { type: "ask"; id: number; question: string };

export type FromWorker =
  | { type: "progress"; loaded: number; total: number }
  | { type: "ready"; device: string; dtype: string }
  | { type: "load-error"; message: string }
  | { type: "step"; id: number; index: number; step: ToolStep }
  | { type: "draft"; id: number; text: string }
  | { type: "answer"; id: number; text: string; ms: number; tokens: number }
  | { type: "ask-error"; id: number; message: string };
