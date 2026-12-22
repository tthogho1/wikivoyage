import { after } from "next/server";

import { searchArticles } from "@/lib/retrieval";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
/** Seconds: waking the retrieval API takes about 45 s. */
export const maxDuration = 120;

/**
 * POST, called once when the page opens: wakes the retrieval API while the visitor types. It runs a real
 * search because /health does not touch the model weights, which are restored from sleep only when used.
 * Answers 202 at once and searches afterwards, so closing the page does not matter; errors are only logged.
 */
export function POST() {
  after(async () => {
    try {
      await searchArticles({ text: "mount fuji", image: null, topK: 1 });
    } catch (e) {
      console.error("[warmup]", e instanceof Error ? e.message : e);
    }
  });
  return new Response(null, { status: 202 });
}
