import { env } from "./env";
import type { SearchResult } from "./types";

export class RetrievalError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

/** POST /search on the Python retrieval API (article_db.api). */
export async function searchArticles(opts: {
  text: string | null;
  /** Wikivoyage title of the place the question is about: its articles are ranked first. */
  place?: string | null;
  /** Short phrase of what the photos should show, for the text → image search (default: text). */
  imageText?: string | null;
  image: Blob | null;
  imageName?: string;
  topK?: number;
  mode?: "both" | "text" | "image";
  signal?: AbortSignal;
}): Promise<SearchResult> {
  const form = new FormData();
  if (opts.text) form.set("text", opts.text);
  if (opts.place) form.set("place", opts.place);
  if (opts.imageText) form.set("image_text", opts.imageText);
  if (opts.image) form.set("image", opts.image, opts.imageName ?? "query.jpg");
  form.set("top_k", String(opts.topK ?? 5));
  form.set("mode", opts.mode ?? "both");
  const RETRIEVAL_URL = env.retrievalUrl;
  let resp: Response;
  try {
    const headers: Record<string, string> = env.retrievalToken ? { Authorization: `Bearer ${env.retrievalToken}` } : {};
    resp = await fetch(`${RETRIEVAL_URL}/search`, { method: "POST", body: form, headers, signal: opts.signal });
  } catch (e) {
    throw new RetrievalError(
      `Retrieval API not reachable at ${RETRIEVAL_URL} (start: uvicorn article_db.api:app --port 8001): ${String(e)}`,
      502,
    );
  }
  if (!resp.ok) {
    let detail = await resp.text();
    try {
      detail = (JSON.parse(detail) as { detail?: string }).detail ?? detail;
    } catch {}
    throw new RetrievalError(`Retrieval API ${resp.status}: ${detail}`, resp.status);
  }
  return (await resp.json()) as SearchResult;
}
