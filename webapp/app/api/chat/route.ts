import OpenAI from "openai";
import type { ChatCompletionContentPart, ChatCompletionMessageParam } from "openai/resources/chat/completions";
import { z } from "zod";

import { env } from "@/lib/env";
import { startHeartbeat } from "@/lib/heartbeat";
import { mcpRegistry, type Toolset } from "@/lib/mcp/registry";
import { encodeEvent } from "@/lib/ndjson";
import { RECENT_TURNS, buildContext, condenseMessages, parseRewrite, systemPrompt, userPrompt } from "@/lib/prompt";
import { RetrievalError, searchArticles } from "@/lib/retrieval";
import type { ChatEvent } from "@/lib/types";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
/** Seconds: rewrite + retrieval (slow when the API wakes from sleep) + the streamed answer and tool rounds. */
export const maxDuration = 120;

// Vercel rejects request bodies over 4.5 MB; the page shrinks photos well below this before sending.
const MAX_IMAGE_BYTES = 4 * 1024 * 1024;
const IMAGE_TYPES = ["image/jpeg", "image/png", "image/webp", "image/gif"];

const History = z
  .array(z.object({ role: z.enum(["user", "assistant"]), content: z.string().max(8000) }))
  .max(20);

const Mode = z.enum(["both", "text", "image"]).catch("both");

/** Answer rounds when the model calls MCP tools; the last round is sent without tools so it must answer. */
const MAX_TOOL_ROUNDS = 5;

function badRequest(message: string, status = 400) {
  return Response.json({ error: message }, { status });
}

/**
 * POST multipart: question?, image? (file), history? (JSON [{role, content}]).
 * Streams NDJSON: {type:"searching"}+ → {type:"sources"} → {type:"delta"}* → {type:"done"} (or {type:"error"}).
 */
export async function POST(req: Request) {
  if (!env.openaiKey) return badRequest("OPENAI_API_KEY is not set", 500);

  let form: FormData;
  try {
    form = await req.formData();
  } catch {
    return badRequest("expected multipart/form-data");
  }
  const question = (form.get("question")?.toString() ?? "").trim() || null;
  const rawImage = form.get("image");
  const image = rawImage instanceof File && rawImage.size > 0 ? rawImage : null;
  const mode = Mode.parse(form.get("mode")?.toString());
  if (!question && !image) return badRequest("send a question, an image, or both");
  if (question && question.length > 2000) return badRequest("question longer than 2000 characters");
  if (image && image.size > MAX_IMAGE_BYTES) return badRequest("image larger than 4 MB", 413);
  if (image && !IMAGE_TYPES.includes(image.type)) return badRequest(`unsupported image type ${image.type}`);

  let rawHistory: unknown;
  try {
    rawHistory = JSON.parse(form.get("history")?.toString() || "[]");
  } catch {
    return badRequest("history is not JSON");
  }
  const parsed = History.safeParse(rawHistory);
  if (!parsed.success) {
    console.error("[chat] invalid history", parsed.error.issues);
    return badRequest(`invalid history: ${parsed.error.issues.map((i) => `${i.path.join(".")}: ${i.message}`).join("; ")}`);
  }
  const history = parsed.data;

  const openai = new OpenAI({ apiKey: env.openaiKey });
  const MODEL = env.openaiModel;

  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      const send = (ev: ChatEvent) => controller.enqueue(encodeEvent(ev));
      // Keep bytes flowing during the rewrite and the search (slow when the retrieval API wakes from sleep).
      const stopHeartbeat = startHeartbeat((seconds) => send({ type: "searching", seconds }));
      try {
        // 1. Before embedding, the LLM turns the question into a standalone English query and names the
        //    place it is about: with chat history it decides itself whether the question follows up on it,
        //    and non-English questions are translated. The place makes the search rank that place's articles
        //    first. It also gives a short phrase of what to look for in the photos ("mount fuji"), used only by
        //    the text → image search. Chat memory for the answer is separate and always kept.
        let searchQuery = question;
        let imageQuery = question;
        let place: string | null = null;
        if (question) {
          const r = await openai.chat.completions.create({
            model: MODEL,
            messages: condenseMessages(history, question),
            temperature: 0,
            max_completion_tokens: 150,
            response_format: { type: "json_object" },
          });
          ({ query: searchQuery, imageQuery, place } = parseRewrite(r.choices[0]?.message?.content, question));
        }

        // 2. Retrieval: Qwen3 / SigLIP2 run in the Python API.
        const search = await searchArticles({ text: searchQuery, imageText: imageQuery, place, image, imageName: image?.name, mode, signal: req.signal });
        stopHeartbeat();
        const { context, citations } = buildContext(search);
        // Show the query that was really used: images only without a photo searches with the short phrase.
        send({ type: "sources", searchQuery: mode === "image" && !image ? imageQuery : searchQuery, search, citations });

        // Images only: the gallery is the answer. The search brings back no article text to answer from,
        // so skip the LLM answer (and its MCP tools).
        if (mode === "image") {
          send({ type: "done" });
          return;
        }

        // MCP tools from mcp.json (none configured → plain answer, as before). A broken config or server
        // must never break the Wikivoyage answer, so failures here only drop the tools.
        let toolset: Toolset | null = null;
        try {
          toolset = await mcpRegistry().toolset();
        } catch (e) {
          console.error("[chat] mcp unavailable:", e instanceof Error ? e.message : e);
        }
        const tools = toolset?.tools.length ? toolset.tools : undefined;

        // 3. The user turn, with the photo itself when there is one (gpt-4o-mini reads images).
        const content: ChatCompletionContentPart[] = [
          { type: "text", text: userPrompt(context, question, !!image, !!tools) },
        ];
        if (image) {
          const b64 = Buffer.from(await image.arrayBuffer()).toString("base64");
          content.push({ type: "image_url", image_url: { url: `data:${image.type};base64,${b64}`, detail: "low" } });
        }

        const messages: ChatCompletionMessageParam[] = [
          { role: "system", content: systemPrompt(!!image, !!tools) },
          ...history.slice(-RECENT_TURNS).map((t) => ({ role: t.role, content: t.content }) as ChatCompletionMessageParam),
          { role: "user", content },
        ];

        // 4. Answer, letting the model call MCP tools: stream text as it comes, and when a round ends in
        //    tool calls, run them and go round again with the results.
        for (let round = 1; ; round++) {
          const offerTools = tools && round < MAX_TOOL_ROUNDS;
          const completion = await openai.chat.completions.create(
            {
              model: MODEL,
              messages,
              temperature: 0.3,
              max_completion_tokens: 1500,
              stream: true,
              ...(offerTools ? { tools, parallel_tool_calls: true } : {}),
            },
            { signal: req.signal },
          );
          const calls: { id: string; name: string; args: string }[] = [];
          let text = "";
          for await (const chunk of completion) {
            const delta = chunk.choices[0]?.delta;
            if (delta?.content) {
              text += delta.content;
              send({ type: "delta", text: delta.content });
            }
            for (const tc of delta?.tool_calls ?? []) {
              const c = (calls[tc.index] ??= { id: "", name: "", args: "" });
              if (tc.id) c.id = tc.id;
              if (tc.function?.name) c.name += tc.function.name;
              if (tc.function?.arguments) c.args += tc.function.arguments;
            }
          }
          const toolCalls = calls.filter((c) => c.id && c.name);
          if (!offerTools || !toolset || toolCalls.length === 0) break;

          messages.push({
            role: "assistant",
            content: text || null,
            tool_calls: toolCalls.map((c) => ({ id: c.id, type: "function", function: { name: c.name, arguments: c.args } })),
          });
          const ts = toolset;
          const results = await Promise.all(
            toolCalls.map(async (c) => {
              const label = ts.label(c.name);
              send({ type: "tool", name: label, status: "start" });
              const out = await ts.call(c.name, c.args, req.signal);
              send({ type: "tool", name: label, status: out.startsWith("Error:") ? "error" : "done" });
              return out;
            }),
          );
          toolCalls.forEach((c, i) => messages.push({ role: "tool", tool_call_id: c.id, content: results[i] }));
        }
        send({ type: "done" });
      } catch (e) {
        if (!req.signal.aborted) {
          const message = e instanceof RetrievalError || e instanceof Error ? e.message : String(e);
          console.error("[chat]", message);
          send({ type: "error", message });
        }
      } finally {
        stopHeartbeat();
        controller.close();
      }
    },
  });

  return new Response(stream, {
    headers: { "Content-Type": "application/x-ndjson; charset=utf-8", "Cache-Control": "no-store" },
  });
}
