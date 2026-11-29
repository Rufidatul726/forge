from __future__ import annotations

import logging

import httpx

from forge.research.models import ResearchQuery, SearchResult
from forge.research.providers.base import (
    SearchError,
    SearchRateLimitError,
    SearchResponseError,
    SearchTimeoutError,
    normalize_results,
    require_json_object,
)

logger = logging.getLogger("forge.research.providers.searxng")


class SearXNGSearchProvider:
    """Search adapter for SearXNG instances."""

    name = "searxng"

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 10.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.strip().rstrip("/")
        self._endpoint = f"{self._base_url}/search"
        self._timeout_seconds = timeout_seconds
        self._custom_client = client

    def _build_query(self, query: ResearchQuery) -> str:
        q = query.query.strip()
        if query.domain_restrictions:
            site_terms = " OR ".join(f"site:{d}" for d in query.domain_restrictions)
            q = f"{q} ({site_terms})"
        return q

    async def search(self, query: ResearchQuery) -> list[SearchResult]:
        q_text = self._build_query(query)
        params: dict[str, str | int] = {
            "q": q_text,
            "format": "json",
        }
        if query.recency:
            # SearXNG instances decide whether a time range is enabled for an
            # engine. The public JSON API documents day/month/year; do not send
            # an arbitrary string and pretend the filter was applied.
            time_range_map = {"day": "day", "month": "month", "year": "year"}
            recency = query.recency.lower()
            if recency not in time_range_map:
                raise SearchError(
                    f"Unsupported SearXNG recency value: {query.recency}",
                    public_message="This SearXNG adapter supports recency values: day, month, or year; the instance may still not enable them.",
                )
            params["time_range"] = time_range_map[recency]

        client = self._custom_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout_seconds),
        )
        try:
            response = await client.get(self._endpoint, params=params, timeout=self._timeout_seconds)
            if response.status_code == 429:
                raise SearchRateLimitError("searxng")
            if response.status_code != 200:
                raise SearchError(
                    f"SearXNG returned HTTP {response.status_code}",
                    public_message=f"SearXNG returned error status {response.status_code}.",
                )

            data = require_json_object(response, provider=self.name)
            return normalize_results(
                data.get("results"), provider=self.name, snippet_field="content", limit=query.limit, domains=query.domain_restrictions
            )

        except httpx.TimeoutException as exc:
            raise SearchTimeoutError("searxng") from exc
        except httpx.HTTPError as exc:
            raise SearchError("Network error querying SearXNG", public_message="Could not reach search provider") from exc
        finally:
            if self._custom_client is None:
                await client.aclose()
