import { describe, expect, it } from "vitest";
import { absolutePublicUrl, actorDisplayName } from "./format";

describe("absolutePublicUrl", () => {
  it("prefixes relative public paths with the current origin cleanly", () => {
    const origin = window.location.origin.replace(/\/+$/, "");
    expect(absolutePublicUrl("/s/token-abc")).toBe(`${origin}/s/token-abc`);
    expect(absolutePublicUrl("s/token-abc")).toBe(`${origin}/s/token-abc`);
    expect(absolutePublicUrl("///s/token-abc")).toBe(`${origin}/s/token-abc`);
  });

  it("leaves already absolute URLs unchanged", () => {
    expect(absolutePublicUrl("https://film.example.org/s/token-abc")).toBe(
      "https://film.example.org/s/token-abc",
    );
  });
});

describe("actorDisplayName", () => {
  it("prefers resolved display/email names and falls back to IDs or placeholder", () => {
    expect(actorDisplayName("Tess Team", "user-1")).toBe("Tess Team");
    expect(actorDisplayName("  tess@example.org  ", "user-1")).toBe("tess@example.org");
    expect(actorDisplayName(null, "user-1")).toBe("user-1");
    expect(actorDisplayName("", "user-1")).toBe("user-1");
    expect(actorDisplayName(null, null)).toBe("unknown");
    expect(actorDisplayName(undefined, "  ")).toBe("unknown");
  });
});
