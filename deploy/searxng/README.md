# Standalone SearXNG service

This directory deploys SearXNG separately from Forge. It includes Valkey for
SearXNG's limiter and persistent volumes for its cache and Valkey data.

## Deploy

From this directory, create the ignored runtime configuration and set a real
secret and public URL:

```powershell
Copy-Item .env.example .env
# Edit .env, then start the isolated search service.
docker compose up -d
```

For a local-only installation, leave `SEARXNG_HOST=127.0.0.1` and set Forge's
`SEARXNG_URL=http://127.0.0.1:8080`. For a separately hosted service, publish
this service through an HTTPS reverse proxy, set `SEARXNG_BASE_URL` to its
public trailing-slash URL, and set the backend service's `SEARXNG_URL` to the
same origin without the trailing slash (for example,
`https://search.example.com`). Do not expose port 8080 directly to the public
internet.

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
false`). Keep the service private to Forge where possible. When updating,
choose and review a released SearXNG image tag in `.env`, then run `docker
compose pull` and `docker compose up -d`.
