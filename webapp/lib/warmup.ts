/** Shorter than the 30 s of idling after which the retrieval API falls asleep. */
export const WARMUP_COOLDOWN_MS = 20_000;

/**
 * Wraps `run` so that it is skipped while a previous run is going or ended less than `cooldownMs` ago.
 * Returns whether it ran. The state is per server instance, so this limits bursts, not every caller.
 */
export function withCooldown(run: () => Promise<unknown>, cooldownMs = WARMUP_COOLDOWN_MS): () => Promise<boolean> {
  let running = false;
  let endedAt = -Infinity;
  return async () => {
    if (running || Date.now() - endedAt < cooldownMs) return false;
    running = true;
    try {
      await run();
      endedAt = Date.now(); // a failed run may be retried at once
    } finally {
      running = false;
    }
    return true;
  };
}
