import { describe, expect, it } from "vitest";
import { absolutePublicUrl } from "./format";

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
