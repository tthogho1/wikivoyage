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
#    Services restart on wake; they do not keep the Sprite awake.
fly sprites services register -o $ORG -s $S http --port 8001 --protocol http --restart always \
  --cwd /home/sprite/app --env QWEN_DEVICE=cpu --env SIGLIP_DEVICE=cpu --env HF_HUB_DISABLE_TELEMETRY=1 \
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
- **Sleep and cost:** sleeps after 30 s idle (`--idle-timeout`, `--no-auto-idle`,
  `fly sprites keep-awake --for 1h`). Asleep costs only storage; awake bills CPU-hours and the memory
  actually used.

## Known problem: image searches are slow

Measured on 2026-12-20 on the Sprite:

| Search | Time |
|---|---|
| Text only (`mode=text`) | 0.8–1.0 s |
| Anything that runs SigLIP2 (`mode=both` with text, image only, text + image) | 10–17 s |
| First request after a wake | up to ~23 s |

Qwen3 encodes a query in 0.4 s and a Zilliz round trip (aws-eu-central-1) takes 0.1 s, so neither is the
cause. The VM reports 16 GB, but `virtio_balloon` had taken back ~13 GB (MemAvailable ~1.5 GB, AnonPages
~0.7 GB, uvicorn RSS ~2 GB, 512 MB swap full). The models need ~6 GB, so their memory-mapped weights are
evicted and re-read from disk on each request: high iowait, major page faults climbing per request.
CPU count is not the bottleneck while that happens.

Not yet tried: `--no-auto-idle` / keep-awake to see whether the balloon deflates, or asking Fly.io about it.
The fallback is a regular Fly App (Fly Machines) with fixed RAM, e.g. 4 CPUs / 8 GB with auto stop/start.
