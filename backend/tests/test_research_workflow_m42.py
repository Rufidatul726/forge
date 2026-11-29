from pathlib import Path
import asyncio

import pytest

from forge.research.models import ResearchQuery, ResearchStatus, RetrievedDocument, SearchResult
from forge.research.providers.mock import MockSearchProvider
from forge.research.service import ResearchService


@pytest.mark.anyio
@pytest.mark.parametrize("failed, expected", [(0, ResearchStatus.COMPLETED), (1, ResearchStatus.PARTIAL), (2, ResearchStatus.FAILED)])
async def test_retrieval_outcomes_are_persisted(tmp_path: Path, failed: int, expected: ResearchStatus):
    hits = [SearchResult(url=f"https://example.com/{i}", title=f"Page {i}", snippet="untrusted snippet", rank=i + 1, domain="example.com") for i in range(2)]
    service = ResearchService(tmp_path, search_provider=MockSearchProvider(canned_results=hits))

    async def fetch(url: str) -> RetrievedDocument:
        if int(url[-1]) < failed:
            raise RuntimeError("secret diagnostic")
        return RetrievedDocument(canonical_url=url, original_url=url, title="Page", domain="example.com", content_type="text/plain", extracted_text="keyword source text", content_hash=url)

    service.fetch_url = fetch
    report = await service.research(ResearchQuery(query="keyword", limit=2))
    assert report.status == expected
    assert all("secret diagnostic" not in warning for warning in report.warnings)
    assert all(source.extracted_text != "untrusted snippet" for source in report.sources)
    reloaded = service.get_report(report.research_id)
    assert reloaded is not None and reloaded.status == expected
    assert all(c.provenance_verified and not c.is_verified for c in reloaded.citations)


@pytest.mark.anyio
async def test_search_failure_is_saved_without_exception_details(tmp_path: Path):
    class BrokenProvider:
        name = "broken"

        async def search(self, query):
            raise RuntimeError("secret diagnostic")

    service = ResearchService(tmp_path, search_provider=BrokenProvider())
    with pytest.raises(RuntimeError):
        await service.research(ResearchQuery(query="keyword"))
    records = service.list_reports()
    assert len(records) == 1
    report = service.get_report(records[0]["research_id"])
    assert report is not None and report.status == ResearchStatus.FAILED
    assert "secret diagnostic" not in str(report.warnings)


@pytest.mark.anyio
async def test_cancellation_propagates(tmp_path: Path):
    hit = SearchResult(url="https://example.com/1", title="Page", snippet="", rank=1, domain="example.com")
    service = ResearchService(tmp_path, search_provider=MockSearchProvider(canned_results=[hit]))
    started = asyncio.Event()

    async def fetch(url: str) -> RetrievedDocument:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    service.fetch_url = fetch
    task = asyncio.create_task(service.research(ResearchQuery(query="keyword")))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.anyio
async def test_empty_search_and_empty_extraction_are_distinct(tmp_path: Path):
    class EmptyProvider:
        name = "empty"
        async def search(self, query):
            return []
    empty = await ResearchService(tmp_path, search_provider=EmptyProvider()).research(ResearchQuery(query="keyword"))
    assert empty.status == ResearchStatus.COMPLETED
    assert "No search results" in empty.summary

    hit = SearchResult(url="https://example.com/1", title="Page", snippet="snippet", rank=1, domain="example.com")
    service = ResearchService(tmp_path, search_provider=MockSearchProvider(canned_results=[hit]))
    async def fetch(url):
        return RetrievedDocument(canonical_url=url, original_url=url, title="Page", domain="example.com", content_type="text/html", extracted_text="")
    service.fetch_url = fetch
    report = await service.research(ResearchQuery(query="keyword"))
    assert report.status == ResearchStatus.FAILED
    assert report.sources[0].retrieval_status == "extraction_failed"
    assert any("extractable" in warning for warning in report.warnings)
