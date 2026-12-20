"""Regression tests for OIDC caching and claims (M-5), rate-limit client
identity and memory (M-6), and the research deadline and status codes (M-8).
"""

import asyncio
import ipaddress
import time
import uuid
from pathlib import Path

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from forge.api import auth
from forge.api.auth import AuthenticationError, _authenticate_oidc, clear_jwks_cache
from forge.api.main import create_app
from forge.api.rate_limit import SlidingWindowRateLimiter, client_address
from forge.config import ForgeSettings
from forge.research.models import (
    ResearchQuery,
    RetrievalFailureCategory,
    RetrievedDocument,
    SearchResult,
)
from forge.research.providers.mock import MockSearchProvider
from forge.research.service import ResearchService

ISSUER = "https://issuer.example"
AUDIENCE = "forge-api"
API_KEY = "a" * 40

# --- M-5: OIDC ------------------------------------------------------------------


@pytest.fixture
def idp(monkeypatch):
    """A fake identity provider; counts discovery and key-set fetches."""
    clear_jwks_cache()
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
    jwk["kid"] = "kid-1"
    state = {"keys": [jwk], "discovery": 0, "jwks": 0, "key": key}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/.well-known/openid-configuration":
            state["discovery"] += 1
            return httpx.Response(200, json={"jwks_uri": f"{ISSUER}/jwks"})
        if request.url.path == "/jwks":
            state["jwks"] += 1
            return httpx.Response(200, json={"keys": list(state["keys"])})
        return httpx.Response(404)

    real_client = httpx.AsyncClient

    def client(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(auth.httpx, "AsyncClient", client)
    yield state
    clear_jwks_cache()


def _settings() -> ForgeSettings:
    return ForgeSettings(_env_file=None, auth_mode="oidc", oidc_issuer=ISSUER, oidc_audience=AUDIENCE)


def _token(key, *, kid: str = "kid-1", **claims) -> str:
    payload = {"iss": ISSUER, "aud": AUDIENCE, "sub": "user-1", "exp": 4102444800, **claims}
    payload = {name: value for name, value in payload.items() if value is not None}
    return jwt.encode(payload, key, algorithm="RS256", headers={"kid": kid})


def test_discovery_and_keys_are_fetched_once_for_many_requests(idp) -> None:
    async def many() -> None:
        for _ in range(5):
            assert await _authenticate_oidc(_token(idp["key"]), _settings()) == "oidc:user-1"

    asyncio.run(many())

    assert (idp["discovery"], idp["jwks"]) == (1, 1)


@pytest.mark.parametrize("missing", ["exp", "iss", "aud"])
def test_token_missing_a_required_claim_is_rejected(idp, missing: str) -> None:
    token = _token(idp["key"], **{missing: None})

    with pytest.raises(AuthenticationError, match="invalid_token"):
        asyncio.run(_authenticate_oidc(token, _settings()))


def test_unknown_key_ids_cannot_force_repeated_key_fetches(idp) -> None:
    async def flood() -> None:
        assert await _authenticate_oidc(_token(idp["key"]), _settings())
        for _ in range(20):
            with pytest.raises(AuthenticationError):
                await _authenticate_oidc(_token(idp["key"], kid=uuid.uuid4().hex), _settings())

    asyncio.run(flood())

    assert idp["jwks"] <= 2  # the first fetch, plus at most one forced refresh


def test_rotated_key_is_still_picked_up(idp, monkeypatch) -> None:
    monkeypatch.setattr(auth, "_FORCED_REFRESH_MIN_INTERVAL_SECONDS", 0)
    new_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    new_jwk = jwt.algorithms.RSAAlgorithm.to_jwk(new_key.public_key(), as_dict=True)
    new_jwk["kid"] = "kid-2"

    async def rotate() -> str:
        await _authenticate_oidc(_token(idp["key"]), _settings())
        idp["keys"].append(new_jwk)
        return await _authenticate_oidc(_token(new_key, kid="kid-2"), _settings())

    assert asyncio.run(rotate()) == "oidc:user-1"


# --- M-6: rate limiting -----------------------------------------------------------

PROXIES = (ipaddress.ip_network("10.0.0.0/8"),)


@pytest.mark.parametrize(
    ("peer", "forwarded", "expected"),
    [
        ("203.0.113.9", ["198.51.100.1"], "203.0.113.9"),  # untrusted peer: header ignored
        ("10.0.0.2", ["198.51.100.1"], "198.51.100.1"),  # trusted proxy: forwarded client
        ("10.0.0.2", ["6.6.6.6, 198.51.100.1"], "198.51.100.1"),  # client-written left entry ignored
        ("10.0.0.2", ["198.51.100.1, 10.0.0.7"], "198.51.100.1"),  # chain of trusted proxies
        ("10.0.0.2", ["198.51.100.1", "10.0.0.7"], "198.51.100.1"),  # repeated headers
        ("10.0.0.2", ["not-an-ip"], "10.0.0.2"),  # garbage: last trusted address
        ("10.0.0.2", [], "10.0.0.2"),
        (None, ["198.51.100.1"], "unknown"),
    ],
)
def test_client_address(peer, forwarded, expected) -> None:
    assert client_address(peer, forwarded, PROXIES) == expected


def test_no_trusted_proxies_means_forwarded_header_is_ignored() -> None:
    assert client_address("10.0.0.2", ["198.51.100.1"], ()) == "10.0.0.2"


def _limited_app(tmp_path: Path, trusted: str):
    return create_app(
        ForgeSettings(
            _env_file=None,
            forge_api_key=API_KEY,
            agent_workspace_root=tmp_path,
            rate_limit_requests=2,
            trusted_proxies=trusted,
        )
    )


def _statuses(app, forwarded_ips: list[str]) -> list[int]:
    async def send() -> list[int]:
        # ASGITransport connects from 127.0.0.1.
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            return [
                (
                    await client.get(
                        "/api/v1/sessions",
                        headers={"Authorization": f"Bearer {API_KEY}", "X-Forwarded-For": ip},
                    )
                ).status_code
                for ip in forwarded_ips
            ]

    return asyncio.run(send())


def test_clients_behind_a_trusted_proxy_get_separate_buckets(tmp_path: Path) -> None:
    ips = ["198.51.100.1", "198.51.100.1", "198.51.100.2", "198.51.100.2", "198.51.100.1"]

    assert _statuses(_limited_app(tmp_path, "127.0.0.1"), ips) == [200, 200, 200, 200, 429]
    # Without a trusted proxy the header is ignored and everyone shares one bucket.
    assert _statuses(_limited_app(tmp_path, ""), ips) == [200, 200, 429, 429, 429]


def test_invalid_trusted_proxies_setting_is_rejected() -> None:
    with pytest.raises(ValueError, match="TRUSTED_PROXIES"):
        ForgeSettings(_env_file=None, trusted_proxies="10.0.0.0/8, not-a-network")


def test_limiter_forgets_clients_idle_for_a_whole_window() -> None:
    now = [0.0]
    limiter = SlidingWindowRateLimiter(5, 60, clock=lambda: now[0])
    for index in range(1000):
        limiter.check(f"client-{index}")
    assert limiter.tracked_clients() == 1000

    now[0] = 121.0
    limiter.check("newcomer")

    assert limiter.tracked_clients() == 1


# --- M-8: research deadline and status codes ---------------------------------------


def _hits(count: int) -> list[SearchResult]:
    return [
        SearchResult(url=f"https://example.com/{index}", title=f"Page {index}", snippet="", rank=index + 1, domain="example.com")
        for index in range(count)
    ]


def _document(url: str) -> RetrievedDocument:
    return RetrievedDocument(
        canonical_url=url, original_url=url, title="Page", domain="example.com",
        content_type="text/plain", extracted_text="keyword source text", content_hash=url,
    )


def _research_settings(**overrides) -> ForgeSettings:
    return ForgeSettings(_env_file=None, **overrides)


def test_slow_sources_are_cut_off_at_the_overall_deadline(tmp_path: Path) -> None:
    settings = _research_settings(research_total_timeout_seconds=0.5)
    service = ResearchService(tmp_path, search_provider=MockSearchProvider(canned_results=_hits(4)), settings=settings)

    async def fetch(url: str) -> RetrievedDocument:
        if url.endswith(("1", "3")):
            await asyncio.sleep(3600)  # a source that never finishes
        return _document(url)

    service.fetch_url = fetch
    started = time.monotonic()
    report = asyncio.run(service.research(ResearchQuery(query="keyword", limit=4)))

    assert time.monotonic() - started < 3
    by_id = {source.source_id: source for source in report.sources}
    assert {by_id[sid].retrieval_status for sid in ("src_1", "src_3")} == {"success"}
    for sid in ("src_2", "src_4"):
        assert by_id[sid].retrieval_status == "failed"
        assert by_id[sid].retrieval_failure_category == RetrievalFailureCategory.TIMEOUT
    assert any("time limit" in warning for warning in report.warnings)


def test_fetches_run_concurrently_up_to_the_limit(tmp_path: Path) -> None:
    settings = _research_settings(research_max_concurrent_fetches=3)
    service = ResearchService(tmp_path, search_provider=MockSearchProvider(canned_results=_hits(8)), settings=settings)
    active = [0]
    peak = [0]

    async def fetch(url: str) -> RetrievedDocument:
        active[0] += 1
        peak[0] = max(peak[0], active[0])
        await asyncio.sleep(0.05)
        active[0] -= 1
        return _document(url)

    service.fetch_url = fetch
    report = asyncio.run(service.research(ResearchQuery(query="keyword", limit=8)))

    assert peak[0] == 3
    assert sorted(source.source_id for source in report.sources) == sorted(f"src_{i}" for i in range(1, 9))


class _BrokenSearch:
    name = "broken"

    async def search(self, query):
        raise RuntimeError("internal diagnostic text")


class _HangingSearch:
    name = "hanging"

    async def search(self, query):
        await asyncio.sleep(3600)


@pytest.mark.parametrize(
    ("provider", "status", "code"),
    [(_BrokenSearch(), 503, "research_unavailable"), (_HangingSearch(), 504, "research_timeout")],
)
def test_research_api_reports_upstream_failures(monkeypatch, tmp_path: Path, provider, status: int, code: str) -> None:
    monkeypatch.setattr("forge.research.service.get_search_provider", lambda settings: provider)
    app = create_app(
        ForgeSettings(
            _env_file=None,
            forge_api_key=API_KEY,
            agent_workspace_root=tmp_path,
            research_total_timeout_seconds=0.3,
        )
    )

    async def send() -> httpx.Response:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            return await client.post(
                "/api/v1/research",
                json={"query": "keyword"},
                headers={"Authorization": f"Bearer {API_KEY}"},
            )

    response = asyncio.run(send())

    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert "internal diagnostic text" not in response.text
