# Wikivoyage Chat (web app)

Next.js (TypeScript) chat UI with RAG over the Zilliz collection `wikivoyage_articles`.
Questions can be text, a photo, or both. Retrieval runs in the Python API (`article_db/api.py`),
because the stored vectors come from Qwen3-Embedding-0.6B and SigLIP2 (PyTorch).
The answer is generated here with OpenAI.

| Query | Text chunks (`chunks[embedding]`) | Images (`images[embedding]`) |
|---|---|---|
| text | Qwen3 (query instruction) + BM25 | SigLIP2 text encoder |
| photo | first chunks of the matched articles | SigLIP2 image encoder |
| text + photo | Qwen3 + BM25 on the text | SigLIP2 image encoder |

The lists are merged per article with weighted RRF (`ARTICLES_W_TEXT`=1.0, `ARTICLES_W_BM25`=1.0,
`ARTICLES_W_IMAGE`=0.5). BM25 runs on the `wikivoyage_chunks_bm25` collection; without it the text search
is dense only. For text + photo, the photo picks the articles and the text picks their passages. The
gallery shows the API's `images` (best image matches from any article), not only the top articles' images.
`gpt-4o-mini` first rewrites every question into a standalone English query (resolving follow-ups and
translating other languages) and names the place it is about. The API ranks that place's articles first
(`ARTICLES_W_PLACE`=2.0), including the places inside it, and limits the photo gallery to it.
The same step gives a short phrase of what a matching photo shows ("mount fuji"), sent as `image_text` and
used only for the text → image search.
The photo is also sent to `gpt-4o-mini` with the context.

## Run (two terminals, from the repo root)

```bash
# 1. Retrieval API (Qwen3 + SigLIP2 stay loaded; needs ZILLIZ_URI / ZILLIZ_TOKEN in ../.env)
source .venv/bin/activate
pip install -r article_db/requirements-search.txt
uvicorn article_db.api:app --host 127.0.0.1 --port 8001
curl localhost:8001/health

# 2. Web app (uses OPENAI_API_KEY from ../.env)
cd webapp && npm install && npm run dev   # http://localhost:3000
```

Settings come from the repo-root `.env`. `webapp/.env.local` overrides it (see `.env.local.example`):
`OPENAI_API_KEY`, `OPENAI_MODEL` (default `gpt-4o-mini`), `RETRIEVAL_URL` (default `http://127.0.0.1:8001`).

## API

`POST /api/chat` takes multipart data: `question?`, `image?` (jpeg/png/webp/gif, at most 4 MB; the page shrinks larger photos to 1600 px JPEG first),
and `history?` (JSON `[{role, content}]`). It streams NDJSON:
`{"type":"searching", seconds}` at once and every 4 s until the search finishes (it keeps the response from
being silent while the retrieval API wakes up), `{"type":"sources", searchQuery, search, citations}`, then `{"type":"delta", text}` events,
then `{"type":"done"}`, or `{"type":"error", message}` on failure. When the model calls an MCP tool,
`{"type":"tool", name: "server/tool", status: "start"|"done"|"error"}` events appear between the deltas.

`POST /api/warmup` answers 202 at once and then runs one small search. The page calls it when it opens, so the
retrieval API (asleep after 30 s idle, ~45 s to wake) starts waking while the visitor types.

## MCP servers (pluggable tools)

The chat can use tools from any MCP server listed in `webapp/mcp.json`. That file uses the same format
as Claude Desktop and Claude Code, and it is gitignored; copy `mcp.example.json` to start. You set the
servers up in this file only, with no code changes:

```jsonc
{
  "mcpServers": {
    "weather": { "command": "npx", "args": ["-y", "some-weather-mcp"], "env": { "API_KEY": "${WEATHER_API_KEY}" } },
    "flights": { "url": "https://example.com/mcp", "headers": { "Authorization": "Bearer ${FLIGHTS_TOKEN}" } },
    "maps":    { "url": "http://127.0.0.1:9000/mcp", "disabled": true }
  }
}
```

- **Add a server:** add an entry. **Remove one:** delete the entry, or set `"disabled": true`. The file
  is re-read when it changes, so the next chat request uses the new list without a restart.
- **Transport:** an entry with `command` starts a stdio server. An entry with `url` uses Streamable HTTP.
- **Secrets:** `${VAR}` is filled from the environment, including `../.env`. An entry that uses an unset
  variable is skipped, and the server log says why.
- **Optional keys:** `allowedTools` and `disabledTools` (MCP tool names) and `timeoutMs` (per call,
  default 20000).
- **Config location:** `MCP_CONFIG` overrides the path (default `mcp.json` in the working directory).
  Set it in Docker or ECS, and mount or copy the file there.
- **How it fits the chat:** Wikivoyage search still runs on every question. The MCP tools are offered
  to the model for the answer, and it may call them for live data, up to 5 rounds.
- **Tool names:** tools reach the model as `<server>__<tool>`.
- **Failures:** a server that fails to connect is skipped and retried after 30 s, and the answer goes
  ahead without it.
- **Deploy image:** the image (`node:22-slim`) can run `npx` stdio servers but not Python/`uvx` ones, so
  prefer `url` servers on ECS.

## Deploy (Vercel)

Production: https://wikivoyage.vercel.app (Vercel project `wikivoyage`, Root Directory `webapp`). The
retrieval API runs on a Fly.io Sprite, see `../infra/SPRITES.md`.

```bash
# From the repo root (Root Directory is webapp, so uploads must start at the root). The root
# .vercelignore uploads only webapp/, without .env*, mcp.json, node_modules and .next.
npx vercel login
npx vercel link --yes --project wikivoyage      # once; writes .vercel/ (gitignored)
npx vercel deploy --prod
```

Production environment variables (`npx vercel env ls production`): `OPENAI_API_KEY` and
`RETRIEVAL_TOKEN` (sensitive), `OPENAI_MODEL`, `RETRIEVAL_URL` (the Sprite URL). `RETRIEVAL_TOKEN` must
equal `RETRIEVAL_API_TOKEN` in the API's `.env`. Vercel caps request bodies at 4.5 MB, so the page
shrinks photos before upload, and `/api/chat` runs up to `maxDuration` = 120 s. `mcp.json` is not
deployed, so the answer runs without MCP tools. The GitHub repo is connected too: pushes create
preview deployments, which have no environment variables yet.

## Checks

```bash
npm test          # vitest: prompt building, NDJSON parsing, MCP config + registry
npm run typecheck
npm run build
```
