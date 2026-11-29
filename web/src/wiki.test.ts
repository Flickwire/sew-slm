// The browser tools must produce exactly the text the Python tools produce (and the model saw
// in training). Fixtures: real Simple English Wikipedia extracts run through sew_tools.
import { describe, expect, it } from "vitest";
import cases from "./fixtures/textclean.json";
import { cleanExtract, firstSentences, formatRead, formatSearch, truncate } from "./wiki";
import { parseCall } from "./format";

describe("text clean-up matches sew_tools (Python)", () => {
  for (const c of cases) {
    it(c.title, () => {
      const clean = cleanExtract(c.raw);
      expect(clean).toBe(c.clean);
      expect(firstSentences(clean)).toBe(c.snippet);
      expect(firstSentences(clean, 1)).toBe(c.first1);
      expect(truncate(clean, 900)).toBe(c.read900);
      expect(truncate(clean, 120)).toBe(c.read120);
    });
  }
});

describe("formatting matches training", () => {
  it("search results", () => {
    expect(formatSearch([{ title: "Volcano", snippet: "A volcano is a mountain." }, { title: "Lava", snippet: "Lava is hot." }]))
      .toBe("[1] Volcano: A volcano is a mountain.\n[2] Lava: Lava is hot.");
    expect(formatSearch([])).toBe("No results.");
  });
  it("read results", () => {
    expect(formatRead({ title: "Moon", text: "The Moon." })).toBe("Moon: The Moon.");
    expect(formatRead(null)).toBe("No article with that title.");
  });
  it("parses calls like sewslm.chat_format.parse_call", () => {
    expect(parseCall("search: volcano")).toEqual({ tool: "search", arg: "volcano" });
    expect(parseCall(" Read :  Moon ")).toEqual({ tool: "read", arg: "Moon" });
    expect(parseCall("delete: x")).toBeNull();
    expect(parseCall("search:")).toBeNull();
  });
});
