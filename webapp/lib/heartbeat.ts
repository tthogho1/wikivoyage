/** Seconds of searching after which the page says the search server is waking up (a search takes ~2-5 s awake). */
export const WAKING_AFTER_SECONDS = 8;

export function searchingLabel(seconds = 0): string {
  return seconds >= WAKING_AFTER_SECONDS ? "Waking up the search server… this can take up to a minute." : "Searching…";
}

/**
 * Calls `beat(seconds)` now and every `intervalMs` until the returned function is called. The chat route sends
 * these while it searches: the retrieval API can take 45 s to wake, and a response with no bytes for that long
 * may be dropped on the way. A failing beat (the client has gone) stops the timer instead of throwing.
 */
export function startHeartbeat(beat: (seconds: number) => void, intervalMs = 4000): () => void {
  const started = Date.now();
  let timer: ReturnType<typeof setInterval> | undefined;
  const stop = () => clearInterval(timer);
  const tick = () => {
    try {
      beat(Math.round((Date.now() - started) / 1000));
    } catch {
      stop();
    }
  };
  timer = setInterval(tick, intervalMs);
  tick();
  return stop;
}
