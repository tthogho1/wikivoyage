# Retrieval API on Fly.io Sprites 2.0

How the retrieval API (`article_db.api`: Qwen3 + SigLIP2 + Zilliz) was deployed to a Sprite on
2026-12-20. The web app (`webapp/`) is not deployed here; the plan is Vercel, calling this API through
`RETRIEVAL_URL`.

Current deployment: Sprite `wikivoyage-api` in the `personal` org, Virginia (`iad`, the only Sprites 2
region), 4 CPUs / 16 GB RAM, URL `https://wikivoyage-api-zyt7.sprites.app` (private).

## Prerequisites

- flyctl **v0.5.34 or later** (`brew upgrade flyctl`; `fly version`). The standalone `sprite` CLI only
  works with Sprites 1 orgs.
- `fly auth login`. Sprites are not Fly Apps: they show in `fly sprites list -o personal`, not
  `fly apps list`.
- The repo is public, so the Sprite clones it from GitHub; nothing is uploaded except `.env`.

## First deploy

```bash
ORG=personal; S=wikivoyage-api

# 1. Create. Stay at <= 16 GB RAM: only those Sprites are suspended (memory kept) when idle; bigger ones
#    are stopped, so every wake would reload the models.
fly sprites create -o $ORG $S --max-cpus 4 --max-ram-gb 16 --skip-console

# 2. Code + dependencies (Ubuntu image with Python 3.14 and uv). CPU-only torch skips the CUDA wheels.
#    exec/ssh commands are killed after 30 s unless --timeout is given.
fly sprites exec -o $ORG -s $S --timeout 20m -- sh -lc '
  git clone -q https://github.com/tthogho1/wikivoyage.git /home/sprite/app && cd /home/sprite/app &&
  uv venv -q .venv &&
  uv pip install -q --python .venv/bin/python --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cpu -r article_db/requirements-search.txt'

# 3. Secrets: only the Zilliz credentials (the API needs nothing else; collection names etc. default).
#    Files pushed with `file push` are owned by root, hence the chown.
grep -E '^(ZILLIZ_URI|ZILLIZ_TOKEN)=' .env > /tmp/sprite.env
fly sprites file push -o $ORG -s $S /tmp/sprite.env /home/sprite/app/.env && rm /tmp/sprite.env
fly sprites exec -o $ORG -s $S -- sh -lc 'sudo chown sprite:sprite /home/sprite/app/.env && chmod 600 /home/sprite/app/.env'

# 4. Service. Must listen on 0.0.0.0 and the declared port. The service named `http` gets the short URL.
#    Services restart on wake; they do not keep the Sprite awake. MODELS_MMAP=false keeps the weights in
#    ordinary memory (see "Memory" below). Running `register` again replaces the definition.
fly sprites services register -o $ORG -s $S http --port 8001 --protocol http --restart always \
  --cwd /home/sprite/app --env QWEN_DEVICE=cpu --env SIGLIP_DEVICE=cpu --env HF_HUB_DISABLE_TELEMETRY=1 \
  --env MODELS_MMAP=false \
  -- /home/sprite/app/.venv/bin/uvicorn article_db.api:app --host 0.0.0.0 --port 8001
```

The first start downloads the models (~5.4 GB into `~/.cache/huggingface`, kept on the Sprite's disk).
The Sprite sleeps after 30 s without connections, so wait for it from an exec session, which keeps it awake:

```bash
fly sprites exec -o $ORG -s $S --timeout 20m -- sh -lc \
  'until curl -sf -m 5 localhost:8001/health; do sleep 10; done'
```

## Update to a new commit

```bash
fly sprites exec -o $ORG -s $S --timeout 20m -- sh -lc '
  cd /home/sprite/app && git pull -q && git log --oneline -1 &&
  uv pip install -q --python .venv/bin/python --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cpu -r article_db/requirements-search.txt'
fly sprites services restart -o $ORG $S http
```

## Operating

```bash
fly sprites info -o $ORG $S                         # state, URL
fly sprites services status -o $ORG $S http         # "vm_not_running" = asleep, not broken
fly sprites logs -o $ORG $S --service http
fly sprites console -o $ORG -s $S                   # shell
fly sprites exec -o $ORG -s $S -- curl -s localhost:8001/health
fly sprites destroy -o $ORG $S                      # permanent
```

- **Access:** URLs are private by default: org admins in a browser, or `Authorization: Bearer <org token>`.
  `fly sprites config update -o $ORG $S --url-auth public` makes the `http` service public; the platform
  then authenticates nobody, and `article_db.api` has no auth of its own. Add a shared token check first.
- **Limits:** 100 MB request body, 100 s to first byte.
- **A cold stop loses the service.** After `fly sprites stop --cold` (or anything else that cold-starts the
  Sprite) the `http` service came back as the default (port 8080, no process) and the API was down until
  it was registered again (step 4). Files, `.env` and the model cache survived. Normal sleep/wake does not
  do this. Check with `fly sprites services status -o $ORG $S http` after any cold start.
- **Sleep and cost:** sleeps after 30 s idle (`--idle-timeout`, `--no-auto-idle`,
  `fly sprites keep-awake --for 1h`). Asleep costs only storage; awake bills CPU-hours and the memory
  actually used.

## Memory: why MODELS_MMAP=false

transformers memory-maps the safetensors weights by default, so they sit in the page cache. The Sprite's
VM shows 16 GB, but the host reclaims memory through `virtio_balloon`, and what it took varied from minute
to minute (MemAvailable from 0.5 GB to 14.5 GB). When the page cache was squeezed, the weights were
evicted and every SigLIP2 search re-read them from disk (hundreds to thousands of major page faults per
request): 10–17 s instead of ~2 s. Sleep itself was not the cause: a suspend keeps the cache.

`MODELS_MMAP=false` (`image_embedding.embedder.models_mmap`) loads SigLIP2 and Qwen3 with transformers'
`disable_mmap`, so the ~6 GB of weights are ordinary (anonymous) memory that is never evicted. Memory is
billed on use up to 16 GB, so this costs about 5 GB more while awake (~$0.11 per awake hour at
$0.021875/GB-h) and nothing extra while asleep. Keep `--max-ram-gb` at 16: the cost is the same as 8 GB for
the same use, 8 GB leaves no headroom, and above 16 GB memory is billed as requested and the Sprite is
stopped rather than suspended when idle.

Measured 2026-12-20 (single requests on the Sprite, seconds):

| | image search | text (`mode=text`) | default (`both`) |
|---|---|---|---|
| mmap, weights evicted | 9–17 | 4.2 | 7.3–7.7 |
| mmap, weights cached | 2.0–2.4 | 0.9 | 1.5–2.7 |
| `MODELS_MMAP=false`, after restart | 2.0–3.4 | 2.6 (first) | 1.6 |
| `MODELS_MMAP=false`, after sleep + wake | 11 (first), then 2.2 | 2.3 | 2.0 |
| `MODELS_MMAP=false`, after 15 min asleep | 14.8 (first), then 2.2–2.6 | 1.4 | 1.8 |

The first request that runs SigLIP2 after a wake stays slow (11–15 s: the suspended memory is restored
lazily as it is touched); every request after it is steady.

Measured 2026-12-22 through the web app (`both`, after 6-7 min asleep): the search took 44-46 s, for one
question or four at once; 3.5 s when awake. The web app therefore calls `POST /api/warmup` when its page opens.
