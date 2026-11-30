from pathlib import Path

import httpx
import pytest

from forge.research.fetcher import FetcherError, SafeDocumentFetcher
from forge.research.models import ResearchQuery, RetrievalFailureCategory, RetrievedDocument, SearchResult
from forge.research.providers.mock import MockSearchProvider
from forge.research.service import ResearchService


def _fetcher(handler) -> SafeDocumentFetcher:
    return SafeDocumentFetcher(
        test_transport=httpx.MockTransport(handler),
        dns_resolver=lambda host, port: ["93.184.216.34"],
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status", "category"),
    [
        (403, RetrievalFailureCategory.ACCESS_FORBIDDEN),
        (404, RetrievalFailureCategory.PAGE_NOT_FOUND),
        (429, RetrievalFailureCategory.RATE_LIMITED),
        (500, RetrievalFailureCategory.REMOTE_SERVER_FAILURE),
        (503, RetrievalFailureCategory.REMOTE_SERVER_FAILURE),
    ],
)
async def test_http_failure_categories_preserve_status(status, category):
    fetcher = _fetcher(lambda request: httpx.Response(status))
    with pytest.raises(FetcherError) as raised:
        await fetcher.fetch("https://example.com/document")
    assert raised.value.http_status == status
    assert raised.value.category == category
    assert "example.com" not in raised.value.public_message


@pytest.mark.anyio
async def test_timeout_and_connection_failures_are_safe_and_distinct():
    class TimeoutTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            raise httpx.ConnectTimeout("timed out")

    class ConnectionTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            raise httpx.ConnectError("internal socket diagnostic")

    for transport, expected in (
        (TimeoutTransport(), RetrievalFailureCategory.TIMEOUT),
        (ConnectionTransport(), RetrievalFailureCategory.CONNECTION_FAILURE),
    ):
        fetcher = SafeDocumentFetcher(test_transport=transport, dns_resolver=lambda host, port: ["93.184.216.34"])
        with pytest.raises(FetcherError) as raised:
            await fetcher.fetch("https://example.com/document")
        assert raised.value.category == expected
        assert "internal socket diagnostic" not in raised.value.public_message


@pytest.mark.anyio
async def test_unsupported_type_and_size_limit_categories():
    unsupported = _fetcher(lambda request: httpx.Response(200, headers={"content-type": "application/pdf"}))
    with pytest.raises(FetcherError) as raised:
        await unsupported.fetch("https://example.com/document")
    assert raised.value.category == RetrievalFailureCategory.UNSUPPORTED_CONTENT_TYPE

    oversized = SafeDocumentFetcher(
        max_response_bytes=4,
        test_transport=httpx.MockTransport(lambda request: httpx.Response(200, headers={"content-type": "text/plain", "content-length": "5"})),
        dns_resolver=lambda host, port: ["93.184.216.34"],
    )
    with pytest.raises(FetcherError) as raised:
        await oversized.fetch("https://example.com/document")
    assert raised.value.category == RetrievalFailureCategory.CONTENT_SIZE_LIMIT_EXCEEDED


@pytest.mark.anyio
async def test_extraction_failure_and_mixed_sources_persist_safe_diagnostics(tmp_path: Path, monkeypatch):
    hits = [
        SearchResult(url="https://example.com/blocked", title="Blocked", snippet="untrusted", rank=1, domain="example.com"),
        SearchResult(url="https://example.org/works", title="Works", snippet="untrusted", rank=2, domain="example.org"),
        SearchResult(url="https://example.net/broken", title="Broken", snippet="untrusted", rank=3, domain="example.net"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "example.com":
            return httpx.Response(403)
        if request.url.host == "example.net":
            return httpx.Response(200, headers={"content-type": "text/plain"}, text="bad")
        return httpx.Response(200, headers={"content-type": "text/plain"}, text="useful keyword evidence")

    service = ResearchService(tmp_path, search_provider=MockSearchProvider(canned_results=hits), fetcher=_fetcher(handler))
    from forge.research import service as service_module
    original_extract = service_module.extract_content

    def selective_extractor(text, *args, **kwargs):
        if text == "bad":
            raise ValueError("parser internals must remain private")
        return original_extract(text, *args, **kwargs)

    monkeypatch.setattr(service_module, "extract_content", selective_extractor)
    report = await service.research(ResearchQuery(query="keyword", limit=3))

    assert report.status.value == "partial"
    by_id = {source.source_id: source for source in report.sources}
    assert by_id["src_1"].retrieval_failure_category == RetrievalFailureCategory.ACCESS_FORBIDDEN
    assert by_id["src_1"].retrieval_http_status == 403
    assert by_id["src_2"].retrieval_status == "success"
    assert by_id["src_3"].retrieval_failure_category == RetrievalFailureCategory.EXTRACTION_FAILURE
    assert all("parser internals" not in warning for warning in report.warnings)

    reloaded = service.get_report(report.research_id)
    assert reloaded is not None
    persisted = {source.source_id: source for source in reloaded.sources}
    assert persisted["src_1"].retrieval_http_status == 403
    assert persisted["src_3"].retrieval_failure_category == RetrievalFailureCategory.EXTRACTION_FAILURE


@pytest.mark.anyio
async def test_failure_warning_uses_stable_source_id_after_ranking(tmp_path: Path):
    """A retrieval ordinal is never exposed as though it were a ranked source ID."""
    hits = [
        SearchResult(
            url=f"https://example.com/{index}", title=f"Document {index}", snippet="",
            # Deliberately make provider ranks differ from retrieval order.
            rank=6 - index, domain="example.com",
        )
        for index in range(1, 6)
    ]
    service = ResearchService(tmp_path, search_provider=MockSearchProvider(canned_results=hits))

    async def fetch(url: str) -> RetrievedDocument:
        if url.endswith("/5"):
            raise FetcherError(
                "403 from remote site",
                public_message="Access forbidden by the remote site",
                category=RetrievalFailureCategory.ACCESS_FORBIDDEN,
                http_status=403,
            )
        return RetrievedDocument(
            canonical_url=url, original_url=url, title="Useful document", domain="example.com",
            content_type="text/plain", extracted_text="keyword evidence", content_hash=url,
        )

    service.fetch_url = fetch
    report = await service.research(ResearchQuery(query="keyword", limit=5))

    failed = next(source for source in report.sources if source.retrieval_status == "failed")
    assert failed.source_id == "src_5"
    assert failed.search_rank == 1
    assert any(
        warning == "src_5 (example.com): Access forbidden by the remote site [access_forbidden; HTTP 403]."
        for warning in report.warnings
    )
