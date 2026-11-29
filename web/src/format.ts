// Mirrors sewslm/chat_format.py and the result formatting in sewslm/tools.py.
export const USER = "<|user|>";
export const ASSISTANT = "<|assistant|>";
export const END = "<|end|>";
export const CALL = "<|call|>";
export const END_CALL = "<|/call|>";
export const RESULT = "<|result|>";
export const END_RESULT = "<|/result|>";
export const END_OF_TEXT = "<|endoftext|>";

export type Tool = "search" | "read";

export function parseCall(text: string): { tool: Tool; arg: string } | null {
  const i = text.indexOf(":");
  if (i < 0) return null;
  const tool = text.slice(0, i).trim().toLowerCase();
  const arg = text.slice(i + 1).trim();
  if ((tool !== "search" && tool !== "read") || !arg) return null;
  return { tool, arg };
}
