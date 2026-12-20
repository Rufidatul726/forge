from pathlib import Path
import asyncio

import pytest

from forge.research.models import ResearchQuery, ResearchStatus, RetrievedDocument, SearchResult
from forge.research.providers.mock import MockSearchProvider
from forge.research.service import ResearchService, ResearchUnavailableError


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
    with pytest.raises(ResearchUnavailableError) as raised:
        await service.research(ResearchQuery(query="keyword"))
    # Clients get a fixed public message; the cause stays server-side.
    assert "secret diagnostic" not in str(raised.value)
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
async def test_document_origin_persists_for_network_and_cache_reports(tmp_path: Path):
    url = "https://example.com/doc"
    hit = SearchResult(url=url, title="Page", snippet="", rank=1, domain="example.com")

    class Fetcher:
        async def fetch(self, requested):
            return requested, "text/plain", "keyword source text"

    service = ResearchService(tmp_path, search_provider=MockSearchProvider(canned_results=[hit]), fetcher=Fetcher())
    first = await service.research(ResearchQuery(query="keyword"))
    second = await service.research(ResearchQuery(query="keyword"))
    assert first.sources[0].retrieval_origin == "network"
    assert second.sources[0].retrieval_origin == "cache"
    assert service.get_report(first.research_id).sources[0].retrieval_origin == "network"
    assert service.get_report(second.research_id).sources[0].retrieval_origin == "cache"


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


@pytest.mark.anyio
async def test_html_evidence_offsets_survive_storage_and_cache_recovery(tmp_path: Path):
    from forge.agent.research import prepare_research_context
    from forge.config import ForgeSettings
    from forge.research.citations import CitationValidator
    from forge.research.models import ResearchReport, ResearchSource

    url = "https://fastapi.tiangolo.com/tutorial/dependencies/"
    hit = SearchResult(url=url, title="Dependencies", snippet="not evidence", rank=1, domain="fastapi.tiangolo.com")

    class Fetcher:
        calls = 0

        async def fetch(self, requested):
            self.calls += 1
            return url, "text/html", '<html><main><h1>Dependencies</h1><p>FastAPI has a dependency injection system.</p><p>Use <code>Depends</code> to declare dependencies.</p></main></html>'

    fetcher = Fetcher()
    service = ResearchService(tmp_path, search_provider=MockSearchProvider(canned_results=[hit]), fetcher=fetcher)
    query = ResearchQuery(query="FastAPI 0.115 dependency", package="FastAPI", version="0.115", limit=5, domain_restrictions=["fastapi.tiangolo.com"])
    stale = RetrievedDocument(canonical_url=url, original_url=url, title="Dependencies", domain="fastapi.tiangolo.com", content_type="text/html", extracted_text="Skip to content", content_hash="old", status="success")
    service.cache.put(stale)
    service.store.save_report(ResearchReport(query=query, sources=[ResearchSource(source_id="src_1", canonical_url=url, original_url=url, page_title="Dependencies", domain="fastapi.tiangolo.com", retrieval_timestamp=stale.retrieval_timestamp, content_type="text/html", extracted_text=stale.extracted_text, content_hash=stale.content_hash)]))
    settings = ForgeSettings()
    rendered, diagnostics = await prepare_research_context("Use FastAPI 0.115 documentation for a dependency.", service, settings)
    assert rendered and diagnostics.recovery_attempted and fetcher.calls == 1
    report = service.get_report(diagnostics.report_ids[0])
    assert report and report.citations
    sources = {source.source_id: source for source in report.sources}
    for citation in report.citations:
        assert CitationValidator.validate_citation(citation, sources)
        assert sources[citation.source_id].extracted_text[citation.start_offset:citation.end_offset] == citation.relevant_excerpt
    rendered_again, next_diagnostics = await prepare_research_context("Use FastAPI 0.115 documentation for a dependency.", service, settings)
    assert rendered_again and next_diagnostics.reused_report and fetcher.calls == 1
