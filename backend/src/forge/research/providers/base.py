from __future__ import annotations

from typing import Any, Protocol
from urllib.parse import urlsplit, urlunsplit

from forge.research.models import ResearchQuery, SearchResult
from forge.research.protocols import SearchProvider


class SearchError(Exception):
    """Base error for search operations."""

    def __init__(self, message: str, public_message: str | None = None) -> None:
        super().__init__(message)
        self.public_message = public_message or message


class SearchProviderNotConfiguredError(SearchError):
    """Raised when web search is invoked without configured search provider API credentials."""

    def __init__(
        self,
        message: str = (
            "No web search provider configured. Set BRAVE_SEARCH_API_KEY, TAVILY_API_KEY, "
            "or SEARXNG_URL in your environment or .env.local to enable external web search. "
            "Direct documentation retrieval by URL (e.g. fetch_url) remains available."
        ),
    ) -> None:
        super().__init__(message, public_message=message)


class SearchTimeoutError(SearchError):
    """Raised when search provider API request times out."""

    def __init__(self, provider: str) -> None:
        super().__init__(
            f"Search request to {provider} timed out",
            public_message=f"Search service ({provider}) timed out. Please try again.",
        )


class SearchRateLimitError(SearchError):
    """Raised when search provider API rate limit is exceeded."""

    def __init__(self, provider: str) -> None:
        super().__init__(
            f"Rate limit exceeded for {provider}",
            public_message=f"Search rate limit exceeded for {provider}. Please try again later.",
        )


class SearchResponseError(SearchError):
    """Raised when a provider returns an unusable response."""

    def __init__(self, provider: str) -> None:
        super().__init__(
            f"{provider} returned an unexpected response structure",
            public_message=f"Search service ({provider}) returned an invalid response.",
        )


def normalize_results(
    items: object, *, provider: str, snippet_field: str, limit: int, domains: list[str] | None = None
) -> list[SearchResult]:
    """Turn an untrusted provider result list into safe, deduplicated results."""
    if not isinstance(items, list):
        raise SearchResponseError(provider)

    normalized: list[SearchResult] = []
    seen_urls: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_url = item.get("url")
        if not isinstance(raw_url, str):
            continue
        try:
            parsed = urlsplit(raw_url.strip())
            hostname = parsed.hostname
            parsed.port
        except ValueError:
            continue
        if parsed.scheme not in {"http", "https"} or not hostname or parsed.username or parsed.password:
            continue
        if domains and not any(hostname.lower() == domain or hostname.lower().endswith("." + domain) for domain in domains):
            continue
        canonical_url = urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path, parsed.query, ""))
        if canonical_url in seen_urls:
            continue
        seen_urls.add(canonical_url)
        title = item.get("title")
        title = title.strip() if isinstance(title, str) else ""
        snippet = item.get(snippet_field)
        snippet = snippet.strip() if isinstance(snippet, str) else ""
        normalized.append(
            SearchResult(
                url=canonical_url,
                title=title or parsed.hostname,
                snippet=snippet,
                rank=len(normalized) + 1,
                domain=parsed.hostname.lower(),
                source_type="web",
            )
        )
        if len(normalized) >= limit:
            break
    return normalized


def require_json_object(response: Any, *, provider: str) -> dict[str, Any]:
    """Decode provider JSON without surfacing its untrusted body in errors."""
    try:
        payload = response.json()
    except (ValueError, TypeError) as exc:
        raise SearchResponseError(provider) from exc
    if not isinstance(payload, dict):
        raise SearchResponseError(provider)
    return payload
