import httpx
import pytest
from pydantic import SecretStr

from forge.config import ForgeSettings
from forge.research.models import ResearchQuery
from forge.research.providers import (
    BraveSearchProvider,
    MockSearchProvider,
    SearXNGSearchProvider,
    TavilySearchProvider,
    UnconfiguredSearchProvider,
    get_search_provider,
)
from forge.research.providers.base import (
    SearchError,
    SearchProviderNotConfiguredError,
    SearchRateLimitError,
    SearchTimeoutError,
)


@pytest.mark.anyio
async def test_brave_search_provider_normalization():
    response_payload = {
        "web": {
            "results": [
                {
                    "url": "https://fastapi.tiangolo.com/tutorial/",
                    "title": "Tutorial - User Guide - FastAPI",
                    "description": "Learn FastAPI step by step.",
                },
                {
                    "url": "https://docs.pydantic.dev/",
                    "title": "Pydantic Documentation",
                    "description": "Data validation using Python type hints.",
                },
            ]
        }
    }
    mock_transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json=response_payload)
    )
    client = httpx.AsyncClient(transport=mock_transport)
    provider = BraveSearchProvider(api_key="test-brave-key", client=client)

    query = ResearchQuery(query="FastAPI tutorial", limit=5)
    results = await provider.search(query)

    assert len(results) == 2
    assert results[0].url == "https://fastapi.tiangolo.com/tutorial/"
    assert results[0].title == "Tutorial - User Guide - FastAPI"
    assert results[0].domain == "fastapi.tiangolo.com"
    assert results[0].rank == 1
    assert results[1].domain == "docs.pydantic.dev"


@pytest.mark.anyio
async def test_brave_search_provider_errors():
    # 429 Rate limit
    rate_limit_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(429, text="Rate limit"))
    )
    provider = BraveSearchProvider(api_key="test-key", client=rate_limit_client)
    with pytest.raises(SearchRateLimitError):
        await provider.search(ResearchQuery(query="test"))

    # 401 Auth error
    auth_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(401, text="Unauthorized"))
    )
    provider_auth = BraveSearchProvider(api_key="test-key", client=auth_client)
    with pytest.raises(SearchError, match="Brave Search API authentication failed"):
        await provider_auth.search(ResearchQuery(query="test"))


@pytest.mark.anyio
async def test_tavily_search_provider_normalization():
    payload = {
        "results": [
            {
                "url": "https://react.dev/learn",
                "title": "Quick Start - React",
                "content": "Welcome to the React documentation!",
            }
        ]
    }
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=payload))
    )
    provider = TavilySearchProvider(api_key="test-tavily-key", client=client)
    results = await provider.search(ResearchQuery(query="React quick start", limit=3))

    assert len(results) == 1
    assert results[0].domain == "react.dev"
    assert "React" in results[0].title


@pytest.mark.anyio
async def test_tavily_uses_current_auth_contract_and_recency():
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        captured["payload"] = request.json() if hasattr(request, "json") else None
        # httpx Request intentionally has no json() method.
        import json
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json={"results": []})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = TavilySearchProvider(api_key="test-tavily-key", client=client)
    await provider.search(ResearchQuery(
        query="React release notes", limit=2, recency="week", domain_restrictions=["react.dev"]
    ))

    headers = captured["headers"]
    payload = captured["payload"]
    assert headers["authorization"] == "Bearer test-tavily-key"
    assert "api_key" not in payload
    assert payload["time_range"] == "week"
    assert payload["include_domains"] == ["react.dev"]
    assert payload["include_domains_mode"] == "restrict"


@pytest.mark.anyio
@pytest.mark.parametrize("provider_cls, kwargs", [
    (BraveSearchProvider, {"api_key": "key"}),
    (TavilySearchProvider, {"api_key": "key"}),
    (SearXNGSearchProvider, {"base_url": "https://searx.example"}),
])
async def test_providers_skip_malformed_and_duplicate_results(provider_cls, kwargs):
    payload = {"web": {"results": [
        {"url": "javascript:alert(1)", "title": "bad"},
        {"url": "https://example.com/a#fragment", "title": "First"},
        {"url": "https://example.com/a", "title": "Duplicate"},
        {"url": "https://example.com/b", "content": "No title"},
    ]}} if provider_cls is BraveSearchProvider else {"results": [
        {"url": "javascript:alert(1)", "title": "bad"},
        {"url": "https://example.com/a#fragment", "title": "First"},
        {"url": "https://example.com/a", "title": "Duplicate"},
        {"url": "https://example.com/b", "content": "No title"},
    ]}
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload)))
    provider = provider_cls(client=client, **kwargs)
    results = await provider.search(ResearchQuery(query="test", limit=5))
    assert [r.url for r in results] == ["https://example.com/a", "https://example.com/b"]
    assert results[1].title == "example.com"


@pytest.mark.anyio
async def test_searxng_search_provider_normalization():
    payload = {
        "results": [
            {
                "url": "https://docs.python.org/3/library/asyncio.html",
                "title": "asyncio — Asynchronous I/O — Python documentation",
                "content": "asyncio is a library to write concurrent code.",
            }
        ]
    }
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=payload))
    )
    provider = SearXNGSearchProvider(base_url="https://searx.example.org", client=client)
    results = await provider.search(ResearchQuery(query="python asyncio", limit=2))

    assert len(results) == 1
    assert results[0].domain == "docs.python.org"


@pytest.mark.anyio
async def test_mock_search_provider():
    provider = MockSearchProvider()
    query = ResearchQuery(query="dependency injection", limit=3, domain_restrictions=["fastapi.tiangolo.com"])
    results = await provider.search(query)

    assert len(results) == 3
    assert results[0].domain == "fastapi.tiangolo.com"
    assert "dependency injection" in results[0].title


@pytest.mark.anyio
async def test_unconfigured_search_provider_raises():
    provider = UnconfiguredSearchProvider()
    with pytest.raises(SearchProviderNotConfiguredError, match="No web search provider configured"):
        await provider.search(ResearchQuery(query="test"))


def test_search_provider_factory():
    # Mock settings
    s_mock = ForgeSettings(search_provider="mock")
    assert isinstance(get_search_provider(s_mock), MockSearchProvider)

    # Brave settings
    s_brave = ForgeSettings(brave_search_api_key=SecretStr("brave-token"))
    assert isinstance(get_search_provider(s_brave), BraveSearchProvider)

    # Tavily settings
    s_tavily = ForgeSettings(tavily_api_key=SecretStr("tavily-token"))
    assert isinstance(get_search_provider(s_tavily), TavilySearchProvider)

    # SearXNG settings
    s_searx = ForgeSettings(searxng_url="https://searx.internal", tavily_api_key=None)
    assert isinstance(get_search_provider(s_searx), SearXNGSearchProvider)

    # Unconfigured settings
    s_unconfigured = ForgeSettings(tavily_api_key=None)
    assert isinstance(get_search_provider(s_unconfigured), UnconfiguredSearchProvider)


def test_mock_provider_is_rejected_in_production():
    with pytest.raises(ValueError, match="not allowed in production"):
        ForgeSettings(environment="production", search_provider="mock", forge_api_key="a" * 32)


@pytest.mark.anyio
@pytest.mark.parametrize("provider_cls, kwargs, payload", [
    (BraveSearchProvider, {"api_key": "secret"}, {"web": {"results": []}}),
    (TavilySearchProvider, {"api_key": "secret"}, {"results": []}),
    (SearXNGSearchProvider, {"base_url": "https://search.example/base"}, {"results": []}),
])
async def test_provider_request_and_sanitized_failures(provider_cls, kwargs, payload):
    requests = []
    def handle(request):
        requests.append(request)
        return httpx.Response(200, json=payload)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    provider = provider_cls(client=client, timeout_seconds=3, **kwargs)
    await provider.search(ResearchQuery(query="test query", limit=2, domain_restrictions=["example.com"], recency="day"))
    request = requests[0]
    assert request.extensions["timeout"]["read"] == 3
    if provider_cls is BraveSearchProvider:
        assert request.headers["x-subscription-token"] == "secret"
        assert request.url.params["count"] == "2"
        assert request.url.params["freshness"] == "pd"
        assert "site:example.com" in request.url.params["q"]
    elif provider_cls is SearXNGSearchProvider:
        assert request.url.path == "/base/search"
        assert request.url.params["time_range"] == "day"
        assert "site:example.com" in request.url.params["q"]

    for response in (httpx.Response(500, text="secret response"), httpx.Response(200, text="not json"), httpx.Response(200, json=[])):
        failing_client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _, response=response: response))
        failing_provider = provider_cls(client=failing_client, **kwargs)
        with pytest.raises(SearchError) as error:
            await failing_provider.search(ResearchQuery(query="test"))
        assert "secret response" not in str(error.value)


@pytest.mark.anyio
@pytest.mark.parametrize("provider_cls, kwargs", [
    (BraveSearchProvider, {"api_key": "secret"}),
    (TavilySearchProvider, {"api_key": "secret"}),
    (SearXNGSearchProvider, {"base_url": "https://search.example"}),
])
async def test_provider_timeout_and_rate_limit(provider_cls, kwargs):
    def timeout(request):
        raise httpx.ReadTimeout("private diagnostic", request=request)
    for handler, expected in [(timeout, SearchTimeoutError), (lambda _: httpx.Response(429), SearchRateLimitError)]:
        provider = provider_cls(client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), **kwargs)
        with pytest.raises(expected):
            await provider.search(ResearchQuery(query="test"))


@pytest.mark.anyio
async def test_domain_filter_rejects_provider_fallback_and_lookalike_domains():
    payload = {"results": [
        {"url": "https://example.com.attacker.test/x", "title": "lookalike"},
        {"url": "https://docs.example.com/x", "title": "allowed"},
    ]}
    provider = SearXNGSearchProvider("https://search.example", client=httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))))
    results = await provider.search(ResearchQuery(query="test", domain_restrictions=["example.com"]))
    assert [result.domain for result in results] == ["docs.example.com"]
