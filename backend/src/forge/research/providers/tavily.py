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

logger = logging.getLogger("forge.research.providers.tavily")

TAVILY_SEARCH_API_ENDPOINT = "https://api.tavily.com/search"


class TavilySearchProvider:
    """Search adapter for Tavily Search API."""

    name = "tavily"

    def __init__(
        self,
        api_key: str,
        *,
        endpoint: str = TAVILY_SEARCH_API_ENDPOINT,
        timeout_seconds: float = 10.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key.strip()
        self._endpoint = endpoint
        self._timeout_seconds = timeout_seconds
        self._custom_client = client

    async def search(self, query: ResearchQuery) -> list[SearchResult]:
        payload: dict[str, object] = {
            "query": query.query.strip(),
            "max_results": max(1, min(query.limit, 20)),
            "search_depth": "basic",
            "include_answer": False,
        }
        if query.domain_restrictions:
            payload["include_domains"] = query.domain_restrictions
            payload["include_domains_mode"] = "restrict"
        if query.recency:
            recency = query.recency.lower()
            if recency not in {"day", "week", "month", "year"}:
                raise SearchError(
                    f"Unsupported Tavily recency value: {query.recency}",
                    public_message="Tavily supports recency values: day, week, month, or year.",
                )
            payload["time_range"] = recency

        client = self._custom_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout_seconds),
            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
        )
        try:
            response = await client.post(
                self._endpoint,
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
                timeout=self._timeout_seconds,
            )
            if response.status_code == 429:
                raise SearchRateLimitError("tavily")
            if response.status_code in {401, 403}:
                raise SearchError(
                    f"Tavily authentication failed (HTTP {response.status_code}). Check TAVILY_API_KEY.",
                    public_message="Tavily authentication failed. Please verify your API key.",
                )
            if response.status_code != 200:
                raise SearchError(
                    f"Tavily returned HTTP {response.status_code}",
                    public_message=f"Tavily search returned error status {response.status_code}.",
                )

            data = require_json_object(response, provider=self.name)
            return normalize_results(
                data.get("results"), provider=self.name, snippet_field="content", limit=query.limit, domains=query.domain_restrictions
            )

        except httpx.TimeoutException as exc:
            raise SearchTimeoutError("tavily") from exc
        except httpx.HTTPError as exc:
            raise SearchError("Network error querying Tavily", public_message="Could not reach search provider") from exc
        finally:
            if self._custom_client is None:
                await client.aclose()
