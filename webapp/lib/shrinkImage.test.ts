import { describe, expect, it } from "vitest";

import { fitWithin } from "./shrinkImage";

describe("fitWithin", () => {
  it("scales the longest side down to the limit, keeping the aspect ratio", () => {
    expect(fitWithin(4000, 3000)).toEqual({ width: 1600, height: 1200 });
    expect(fitWithin(3000, 4000)).toEqual({ width: 1200, height: 1600 });
  });
  it("never scales up", () => {
    expect(fitWithin(800, 600)).toEqual({ width: 800, height: 600 });
  });
  it("keeps at least one pixel", () => {
    expect(fitWithin(100000, 10)).toEqual({ width: 1600, height: 1 });
  });
});
