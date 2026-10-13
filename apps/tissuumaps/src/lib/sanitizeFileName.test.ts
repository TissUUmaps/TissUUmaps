import { describe, expect, it } from "vitest";

import { sanitizeFileName } from "./sanitizeFileName";

describe("sanitizeFileName", () => {
  it("replaces whitespace by hyphens and removes other characters", () => {
    expect(sanitizeFileName("  My  project ")).toBe("My-project");
    expect(sanitizeFileName("Tissue (A) #1")).toBe("Tissue-A-1");
  });

  it("falls back to Untitled", () => {
    expect(sanitizeFileName("")).toBe("Untitled");
    expect(sanitizeFileName(" #! ")).toBe("Untitled");
  });
});
