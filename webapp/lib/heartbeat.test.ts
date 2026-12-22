import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { WAKING_AFTER_SECONDS, searchingLabel, startHeartbeat } from "./heartbeat";

describe("startHeartbeat", () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => void vi.useRealTimers());

  it("beats at once, then at every interval, until stopped", () => {
    const beats: number[] = [];
    const stop = startHeartbeat((s) => beats.push(s), 4000);
    expect(beats).toEqual([0]);
    vi.advanceTimersByTime(8000);
    expect(beats).toEqual([0, 4, 8]);
    stop();
    vi.advanceTimersByTime(20000);
    expect(beats).toHaveLength(3);
  });

  it("stops quietly when a beat throws, first or later", () => {
    for (const failAt of [1, 2]) {
      let calls = 0;
      startHeartbeat(() => {
        if (++calls === failAt) throw new Error("stream closed");
      }, 4000);
      vi.advanceTimersByTime(20000);
      expect(calls).toBe(failAt);
    }
  });
});

it("searchingLabel mentions the server waking up only after a while", () => {
  expect(searchingLabel()).toBe("Searching…");
  expect(searchingLabel(WAKING_AFTER_SECONDS - 1)).toBe("Searching…");
  expect(searchingLabel(WAKING_AFTER_SECONDS)).toContain("Waking up the search server");
});
