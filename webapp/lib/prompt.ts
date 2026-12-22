import type { ChatTurn, Citation, SearchResult } from "./types";

export const SYSTEM_PROMPT = `You are a travel assistant that answers from Wikivoyage.
Use ONLY the numbered context passages. Cite the passages you use as [n], right after the sentence.

Write a helpful, well-developed answer, not a one-liner:
1. Start with a 1–2 sentence direct answer that names the destination(s).
2. Then give the useful details from the passages as a list, one item per line starting with "- ":
   each item names a specific place, dish, venue, sight or option in **bold**, says what makes it worth it,
   and adds practical details the passages give (area, address, price, opening hours, how to get there).
   Every item must end with the [n] of the passage it comes from; leave out anything you cannot cite.
   Give 3–6 items when the passages support them, and cover several destinations if more than one fits.
3. End with a short practical tip (best time, booking, getting around) if the passages mention one.
Use every relevant passage; never invent names, prices or facts that are not in them.

If the context only partly answers the question, give what it does say and state what is missing.
If it does not answer at all, say so briefly and suggest what to ask instead.
Answer in the user's language.`;

/** Added only when a photo is attached: with it always present, the model described photos nobody sent. */
export const PHOTO_PROMPT = `The user attached a photo. First say in one sentence what it shows and which of the listed destinations
it most likely is (do not claim a place that is not in the context), then answer the question for that place.`;

export function systemPrompt(hasImage: boolean, hasTools: boolean): string {
  return [SYSTEM_PROMPT, hasImage && PHOTO_PROMPT, hasTools && TOOLS_PROMPT].filter(Boolean).join("\n\n");
}

/** Characters that mark a kana-less question as Chinese rather than Japanese ("京都有什么好吃的?"). */
const CHINESE_WORDS = /[的吗嗎么麼什哪怎这這们們个呢您你]/;

/**
 * Placed right after a Japanese question: with long English passages in the message, the model otherwise
 * answers a bare place name ("富士山") in English. Empty for other languages, which it gets right on its own;
 * a general "answer in the question's language" here made it answer English questions in Spanish or German.
 */
export function languageReminder(question: string): string {
  const kana = /[\p{Script=Hiragana}\p{Script=Katakana}]/u.test(question);
  const kanjiOnly = /\p{Script=Han}/u.test(question) && !CHINESE_WORDS.test(question);
  return kana || kanjiOnly ? "(Write the whole answer in Japanese, even though the passages are in English.)" : "";
}

const MAX_PASSAGE_CHARS = 1800;

/** How many past turns to keep, both for the follow-up rewrite prompt and for the answer's chat memory. */
export const RECENT_TURNS = 6;

/** Drop the "Title (type, region) — Section" header line embed_chunks.py puts on every chunk. */
export function chunkBody(text: string): string {
  const i = text.indexOf("\n");
  return (i >= 0 ? text.slice(i + 1) : text).trim();
}

/** Number every chunk and every image caption so the answer can cite them as [n]. */
export function buildContext(search: SearchResult): { context: string; citations: Citation[] } {
  const parts: string[] = [];
  const citations: Citation[] = [];
  for (const a of search.articles) {
    const where = [a.page_type, a.is_part_of].filter(Boolean).join(", ");
    for (const c of a.chunks) {
      const n = citations.length + 1;
      const section = c.section_path || "Introduction";
      citations.push({ n, title: a.title, section, url: c.url || a.url });
      let body = chunkBody(c.text);
      if (body.length > MAX_PASSAGE_CHARS) body = body.slice(0, MAX_PASSAGE_CHARS) + " …";
      parts.push(`[${n}] ${a.title}${where ? ` (${where})` : ""} — ${section}\n${body}`);
    }
    const captions = a.images.map((m) => m.caption).filter(Boolean);
    if (captions.length) {
      const n = citations.length + 1;
      citations.push({ n, title: a.title, section: "Photos", url: a.url });
      parts.push(`[${n}] ${a.title} — photos in the article: ${captions.map((c) => `"${c}"`).join("; ")}`);
    }
  }
  return { context: parts.join("\n\n---\n\n"), citations };
}

/** What the rewrite step gives the search: an English query, a phrase for the photo search, and the place. */
export interface SearchRewrite {
  query: string;
  /** What a matching photo shows, in a few words ("mount fuji"): the SigLIP2 image search uses it. */
  imageQuery: string;
  /** English Wikivoyage title of the place the question is about, or null when it names none. */
  place: string | null;
}

/**
 * Prompt that turns the user's message into a standalone English search query plus the place it is about,
 * as JSON, with a short phrase for the photo search (words like "travel guide" pull in unrelated photos).
 * The model decides whether the message follows up on the conversation ("hotels there?") and
 * resolves it if so, and it translates non-English messages, since the BM25 index and the SigLIP2 text
 * search match English best. The place makes the search rank that place's articles first. The answer itself
 * still uses the original question.
 */
export function condenseMessages(history: ChatTurn[], question: string): { role: "system" | "user"; content: string }[] {
  const convo = history
    .slice(-RECENT_TURNS)
    .map((t) => `${t.role === "user" ? "User" : "Assistant"}: ${t.content.slice(0, 600)}`)
    .join("\n");
  return [
    {
      role: "system",
      content:
        'Return a JSON object {"query": string, "image_query": string, "place": string} for searching a travel guide.\n' +
        "query: the user's last message as one standalone English search query that makes sense on its own, " +
        "so it names the destination whenever there is one. " +
        "Use the conversation only if the last message depends on it (pronouns, 'there', 'what about…', " +
        "a missing place or topic); if the last message is a new, self-contained question, ignore the conversation " +
        "and keep its meaning unchanged. If the message is not in English, translate it. " +
        "Write place names the way the English Wikivoyage does (e.g. 清水寺 → Kiyomizu-dera, 道頓堀 → Dotonbori).\n" +
        "image_query: what a photo matching the message would show, as a short lowercase English phrase of 1 to 6 " +
        "words: the sight, scene or object, with the place name when there is one. Leave out words that are not " +
        "visible in a photo (travel guide, photos of, best, cheap, how to, tell me about), e.g. 富士山 → " +
        '"mount fuji", "What can I eat in Kyoto?" → "kyoto food", "Cheap hotels in Aachen" → "hotel in aachen".\n' +
        "place: the destination the question is about (a city, region or country, resolved from the conversation " +
        'for follow-ups), written exactly as its English Wikivoyage article title, e.g. "Kyoto", "Okinawa", ' +
        '"Hokkaido", "Sapporo". For a sight or district, give the city it is in (Kiyomizu-dera → "Kyoto"). ' +
        'Use "" when the question names no destination.',
    },
    { role: "user", content: `${convo ? `Conversation:\n${convo}\n\n` : ""}Last message: ${question}` },
  ];
}

/** Read the rewrite step's JSON; anything unusable falls back to the original question and no place. */
export function parseRewrite(content: string | null | undefined, question: string): SearchRewrite {
  try {
    const v = JSON.parse(content ?? "") as { query?: unknown; image_query?: unknown; place?: unknown };
    const query = typeof v.query === "string" && v.query.trim() ? v.query.trim() : question;
    const place = typeof v.place === "string" && v.place.trim() ? v.place.trim().slice(0, 200) : null;
    const imageQuery = typeof v.image_query === "string" && v.image_query.trim() ? v.image_query.trim().slice(0, 200) : query;
    return { query, imageQuery, place };
  } catch {
    return { query: question, imageQuery: question, place: null };
  }
}

/**
 * Placed after the question when MCP tools are offered. With ~9 long passages in the message, the model
 * otherwise ignores the tools (even with TOOLS_PROMPT in the system prompt) and answers "the context does
 * not say"; this reminder next to the question is what makes it call them.
 */
export const TOOLS_REMINDER =
  "(The passages are a travel guide: they do not list actual flights, schedules or flight durations. " +
  "If the question asks about specific flights, flight times, routes or connections, call the matching tool first, " +
  "even if the passages mention airports or flights in general.)";

export function userPrompt(context: string, question: string | null, hasImage: boolean, hasTools = false): string {
  const q =
    question ??
    "What place is in this photo? Describe it and tell me about the matching destination.";
  const img = hasImage ? "\n(The user attached the photo shown with this message.)" : "";
  const tools = hasTools ? `\n\n${TOOLS_REMINDER}` : "";
  const reminder = question ? languageReminder(question) : "";
  const lang = reminder ? `\n${reminder}` : "";
  return `Context passages:\n\n${context || "(no passages found)"}\n\nQuestion: ${q}${img}${lang}${tools}`;
}

/** Added to the system prompt only when MCP tools (mcp.json) are offered to the model. */
export const TOOLS_PROMPT = `You also have tools from external services (their names start with the service, e.g. "weather__...").
Call a tool only when the question needs live or external data the passages cannot give (weather, flights,
routes, prices today, ...). Travel-guide facts still come from the passages with [n] citations; for facts
that come from a tool, name the source instead, e.g. "(via weather)". If a tool returns an error, answer
from the passages and say the live data was unavailable.`;
