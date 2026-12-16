# Standalone SearXNG service

This directory deploys SearXNG separately from Forge in Docker. The private
instance uses a persistent volume for its search cache and does not need
Valkey.

## Deploy

From this directory, create the ignored runtime configuration and set a real
secret and the URL Forge or your reverse proxy will use:

```powershell
Copy-Item .env.example .env
# Edit .env, then start the isolated search service.
docker compose up -d
```

This deployment runs in Docker; no host installation of SearXNG is needed.
Keep `SEARXNG_HOST=127.0.0.1` unless a reverse proxy on the same host needs to
reach it. A Forge backend running directly on the host can use
`SEARXNG_URL=http://127.0.0.1:8080`.

When Forge also runs in Docker on this host, attach its container to the
`forge-searxng_default` network and set `SEARXNG_URL=http://searxng:8080`.
For a separately hosted service, publish SearXNG through an HTTPS reverse
proxy, set `SEARXNG_BASE_URL` to its public trailing-slash URL, and set the
backend's `SEARXNG_URL` to the same origin without the trailing slash (for
example, `https://search.example.com`). Do not expose port 8080 directly to
the public internet.

The bundled configuration disables SearXNG's IP limiter for private,
loopback-bound use. Do not expose it as a public instance without configuring
the limiter, Valkey, and trusted proxy headers for that deployment.

Verify the endpoint after startup:

```powershell
curl.exe "http://127.0.0.1:8080/search?q=Forge&format=json"
```

Then configure the Forge backend service:

```text
SEARCH_PROVIDER=searxng
SEARXNG_URL=https://search.example.com
```

SearXNG is intentionally not a public search instance (`public_instance:
false`). Keep the service private to Forge. When updating,
choose and review a released SearXNG image tag in `.env`, then run `docker
compose pull` and `docker compose up -d`.
