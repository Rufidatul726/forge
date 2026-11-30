"""End-to-end regression coverage for the M4.2.5 evidence boundary."""

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import pytest

from forge.agent import ExecutionPolicy, create_default_registry
from forge.agent.dispatcher import ToolDispatcher
from forge.agent.policy import ExecutionPolicyConfig
from forge.agent.registry import ToolExecutionContext
from forge.context import Workspace
from forge.execution import CommandRunner
from forge.providers.models import ToolCall
from forge.research.citations import format_evidence_for_prompt
from forge.research.fetcher import FetcherError
from forge.research.models import (
    Citation,
    EvidenceExcerpt,
    ResearchQuery,
    ResearchReport,
    ResearchSource,
    ResearchStatus,
    RetrievalFailureCategory,
    RetrievedDocument,
    SearchResult,
)
from forge.research.providers import MockSearchProvider
from forge.research.ranking import rank_and_deduplicate_sources
from forge.research.service import ResearchService
from forge.research.storage import ResearchStore


def source(source_id: str, text: str, *, basis: str = "content_verified", status: str = "success") -> ResearchSource:
    return ResearchSource(
        source_id=source_id,
        canonical_url=f"https://example.com/{source_id}",
        original_url=f"https://example.com/{source_id}",
        page_title=f"Document {source_id}",
        domain="example.com",
        retrieval_timestamp=datetime.now(UTC).isoformat(),
        content_type="text/plain",
        extracted_text=text,
        content_hash=f"hash-{source_id}" if text else "",
        retrieval_status=status,
        evidence_basis=basis,
        search_rank=int(source_id.removeprefix("src_") or 1),
    )


@pytest.mark.anyio
async def test_successful_evidence_survives_research_persistence_and_reload(tmp_path: Path):
    hit = SearchResult(url="https://example.com/ok", title="Useful", snippet="provider snippet", rank=1, domain="example.com")
    service = ResearchService(tmp_path, search_provider=MockSearchProvider(canned_results=[hit]))

    async def fetch(_: str) -> RetrievedDocument:
        return RetrievedDocument(canonical_url=hit.url, original_url=hit.url, title=hit.title, domain=hit.domain,
                                 content_type="text/plain", extracted_text="verified dependency injection evidence", content_hash="ok")

    service.fetch_url = fetch
    report = await service.research(ResearchQuery(query="dependency injection", limit=1))
    loaded = service.get_report(report.research_id)
    assert loaded is not None
    assert loaded.sources[0].evidence_basis == "content_verified"
    assert loaded.evidence_excerpts and loaded.citations
    assert "verified dependency injection evidence" in format_evidence_for_prompt(loaded.sources, loaded.evidence_excerpts)


@pytest.mark.anyio
async def test_failed_retrieval_snippet_never_reaches_persisted_or_prompt_evidence(tmp_path: Path):
    snippet = "SECRET_PROVIDER_SNIPPET_LOOKS_LIKE_EVIDENCE"
    hits = [
        SearchResult(url="https://example.com/blocked", title="Blocked", snippet=snippet, rank=1, domain="example.com"),
        SearchResult(url="https://example.com/ok", title="Useful", snippet=snippet, rank=2, domain="example.com"),
    ]
    service = ResearchService(tmp_path, search_provider=MockSearchProvider(canned_results=hits))

    async def fetch(url: str) -> RetrievedDocument:
        if url.endswith("blocked"):
            raise FetcherError("403", public_message="Access was denied", category=RetrievalFailureCategory.ACCESS_FORBIDDEN, http_status=403)
        return RetrievedDocument(canonical_url=url, original_url=url, title="Useful", domain="example.com",
                                 content_type="text/plain", extracted_text="actual verified evidence", content_hash="ok")

    service.fetch_url = fetch
    report = await service.research(ResearchQuery(query="evidence", limit=2))
    loaded = service.get_report(report.research_id)
    assert loaded is not None and loaded.status == ResearchStatus.PARTIAL
    blocked = next(item for item in loaded.sources if item.source_id == "src_1")
    assert blocked.evidence_basis == "metadata_only"
    assert blocked.extracted_text == ""
    assert blocked.retrieval_failure_category == RetrievalFailureCategory.ACCESS_FORBIDDEN
    prompt = format_evidence_for_prompt(loaded.sources, loaded.evidence_excerpts)
    assert snippet not in prompt
    assert "actual verified evidence" in prompt
    assert all(citation.source_id != "src_1" for citation in loaded.citations)


@pytest.mark.anyio
async def test_empty_extraction_is_metadata_only_and_partial(tmp_path: Path):
    hit = SearchResult(url="https://example.com/empty", title="Empty", snippet="useful looking", rank=1, domain="example.com")
    service = ResearchService(tmp_path, search_provider=MockSearchProvider(canned_results=[hit]))
    service.fetch_url = lambda _: asyncio.sleep(0, result=RetrievedDocument(canonical_url=hit.url, original_url=hit.url, title=hit.title, domain=hit.domain, content_type="text/plain", extracted_text="", content_hash=""))
    report = await service.research(ResearchQuery(query="useful", limit=1))
    assert report.status == ResearchStatus.FAILED
    assert report.sources[0].evidence_basis == "metadata_only"
    assert report.sources[0].retrieval_failure_category == RetrievalFailureCategory.EXTRACTION_FAILURE
    assert not report.evidence_excerpts and not report.citations


def test_metadata_only_text_is_blocked_from_ranking_context_and_citations(tmp_path: Path):
    # Simulates malformed/legacy data claiming success while retaining metadata text.
    metadata = source("src_1", "METADATA_ONLY_VERSION_0.115 dependency injection", basis="metadata_only")
    verified = source("src_2", "verified dependency injection evidence")
    ranked = rank_and_deduplicate_sources([metadata, verified], ResearchQuery(query="dependency injection 0.115", version="0.115"))
    assert ranked[0].source_id == "src_2"
    assert "content_relevance" not in metadata.ranking_signals
    assert metadata.version_relevance != "version_specific"
    fake_excerpt = EvidenceExcerpt(source_id="src_1", exact_text=metadata.extracted_text, start_offset=0, end_offset=len(metadata.extracted_text))
    prompt = format_evidence_for_prompt(ranked, [fake_excerpt])
    assert "METADATA_ONLY_VERSION" not in prompt
    assert 'citation_label="[S2]"' in prompt


def test_store_filters_metadata_only_children_and_preserves_verified_children(tmp_path: Path):
    store = ResearchStore(tmp_path)
    verified = source("src_1", "verified source text")
    metadata = source("src_2", "provider snippet masquerading as text", basis="metadata_only")
    good_excerpt = EvidenceExcerpt(source_id="src_1", exact_text="verified source text", start_offset=0, end_offset=20)
    bad_excerpt = EvidenceExcerpt(source_id="src_2", exact_text=metadata.extracted_text, start_offset=0, end_offset=len(metadata.extracted_text))
    good_citation = Citation(source_id="src_1", source_title=verified.page_title, canonical_url=verified.canonical_url,
                             domain=verified.domain, retrieval_date=verified.retrieval_timestamp, relevant_excerpt=good_excerpt.exact_text,
                             start_offset=0, end_offset=20)
    bad_citation = Citation(source_id="src_2", source_title=metadata.page_title, canonical_url=metadata.canonical_url,
                            domain=metadata.domain, retrieval_date=metadata.retrieval_timestamp, relevant_excerpt=bad_excerpt.exact_text,
                            start_offset=0, end_offset=len(metadata.extracted_text))
    report = ResearchReport(query=ResearchQuery(query="source"), sources=[verified, metadata],
                            evidence_excerpts=[good_excerpt, bad_excerpt], citations=[good_citation, bad_citation])
    store.save_report(report)
    loaded = store.get_report(report.research_id)
    assert loaded is not None
    assert [item.source_id for item in loaded.evidence_excerpts] == ["src_1"]
    assert [item.source_id for item in loaded.citations] == ["src_1"]
    assert next(item for item in loaded.sources if item.source_id == "src_2").extracted_text == ""


def test_agent_inspect_tool_context_excludes_metadata_only_source_text(tmp_path: Path):
    service = ResearchService(tmp_path)
    verified = source("src_1", "verified source text")
    metadata = source("src_2", "METADATA_SNIPPET_MUST_NOT_REACH_AGENT", basis="metadata_only")
    report = ResearchReport(query=ResearchQuery(query="source"), sources=[verified, metadata])
    service.store.save_report(report)
    context = ToolExecutionContext(
        workspace=Workspace(tmp_path), command_runner=CommandRunner(tmp_path),
        policy_config=ExecutionPolicyConfig(policy=ExecutionPolicy.PLAN),
        approve_write=lambda _: False, approve_command=lambda _: False, research_service=service,
    )
    result = asyncio.run(ToolDispatcher(create_default_registry(), context).dispatch(
        ToolCall(name="inspect_research", arguments={"research_id": report.research_id})
    ))
    assert result.ok
    assert "verified source text" in result.content
    assert "METADATA_SNIPPET_MUST_NOT_REACH_AGENT" not in result.content


def test_reload_never_upgrades_invalid_historical_source_to_verified_evidence(tmp_path: Path):
    store = ResearchStore(tmp_path)
    verified = source("src_1", "verified source text")
    excerpt = EvidenceExcerpt(source_id="src_1", exact_text="verified source text", start_offset=0, end_offset=20)
    citation = Citation(source_id="src_1", source_title=verified.page_title, canonical_url=verified.canonical_url,
                        domain=verified.domain, retrieval_date=verified.retrieval_timestamp, relevant_excerpt=excerpt.exact_text,
                        start_offset=0, end_offset=20)
    report = ResearchReport(query=ResearchQuery(query="source"), sources=[verified], evidence_excerpts=[excerpt], citations=[citation])
    store.save_report(report)
    with store._connect() as conn:
        conn.execute("UPDATE research_sources SET retrieval_status = 'failed' WHERE id = ?", (f"{report.research_id}:src_1",))
        conn.execute("UPDATE research_query_sources SET evidence_basis = 'content_verified' WHERE query_id = ?", (f"qry_{report.research_id[:12]}",))
    loaded = store.get_report(report.research_id)
    assert loaded is not None
    assert loaded.sources[0].evidence_basis == "metadata_only"
    assert loaded.sources[0].extracted_text == ""
    assert not loaded.evidence_excerpts and not loaded.citations
