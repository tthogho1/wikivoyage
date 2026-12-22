import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { withCooldown } from "./warmup";

beforeEach(() => void vi.useFakeTimers());
afterEach(() => void vi.useRealTimers());

it("skips calls while one is running and during the cooldown", async () => {
  let finish = () => {};
  const run = vi.fn(() => new Promise<void>((r) => (finish = r)));
  const warm = withCooldown(run, 20_000);
  const first = warm();
  expect(await warm()).toBe(false);
  finish();
  expect(await first).toBe(true);
  vi.advanceTimersByTime(19_999);
  expect(await warm()).toBe(false);
  vi.advanceTimersByTime(1);
  void warm();
  expect(run).toHaveBeenCalledTimes(2);
});

it("can be retried at once after a failure", async () => {
  const run = vi.fn().mockRejectedValueOnce(new Error("down")).mockResolvedValue(undefined);
  const warm = withCooldown(run, 20_000);
  await expect(warm()).rejects.toThrow("down");
  expect(await warm()).toBe(true);
});
