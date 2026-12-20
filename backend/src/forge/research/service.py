from __future__ import annotations

import asyncio
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from forge.config import LOCAL_OWNER, ForgeSettings, get_settings
from forge.research.cache import ResearchCache
from forge.research.citations import (
    CitationValidator,
    extract_evidence_excerpts,
)
from forge.research.extraction import extract_content
from forge.research.fetcher import FetcherError, SafeDocumentFetcher
from forge.research.models import (
    Citation,
    EvidenceExcerpt,
    ResearchQuery,
    ResearchReport,
    ResearchSource,
    ResearchStatus,
    RetrievalFailureCategory,
    RetrievedDocument,
    has_verified_content,
)
from forge.research.protocols import SearchProvider
from forge.research.providers import get_search_provider
from forge.research.ranking import rank_and_deduplicate_sources
from forge.research.storage import ResearchStore, sanitize_url_credentials

logger = logging.getLogger("forge.research.service")


class ResearchService:
    """Unified coordinator for web search, secure document retrieval, caching, and evidence grounding."""

    def __init__(
        self,
        workspace_root: Path,
        *,
        search_provider: SearchProvider | None = None,
        fetcher: SafeDocumentFetcher | None = None,
        store: ResearchStore | None = None,
        cache: ResearchCache | None = None,
        settings: ForgeSettings | None = None,
        refresh_cache: bool = False,
        owner: str = LOCAL_OWNER,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.settings = settings or get_settings()
        self.refresh_cache = refresh_cache
        self.search_provider = search_provider or get_search_provider(self.settings)
        self.fetcher = fetcher or SafeDocumentFetcher()
        self.store = store or ResearchStore(self.workspace_root, owner=owner)
        self.cache = cache or ResearchCache(
            self.workspace_root,
            ttl_days=self.settings.research_cache_ttl_days,
            max_documents=self.settings.research_max_cache_documents,
            max_cache_bytes=self.settings.research_max_cache_bytes,
        )

    async def fetch_url(self, url: str, *, force_refresh: bool = False) -> RetrievedDocument:
        """Retrieve and extract a single document, consulting the persistent cache first."""
        # Cache I/O and HTML extraction are blocking; run them in worker threads.
        cached = None if self.refresh_cache or force_refresh else await asyncio.to_thread(self.cache.get, url)
        if cached is not None:
            logger.info("Research document cache hit")
            return cached.model_copy(update={"retrieval_origin": "cache"})
        logger.info("Research document cache miss")

        final_url, content_type, raw_text = await self.fetcher.fetch(url)
        try:
            extracted = await asyncio.to_thread(extract_content, raw_text, content_type, base_url=final_url)
        except Exception as exc:
            logger.warning("Document extraction failed for retrieved content")
            raise FetcherError(
                "Document extraction failed",
                public_message="Document content could not be extracted",
                category=RetrievalFailureCategory.EXTRACTION_FAILURE,
            ) from exc

        domain = urlsplit(final_url).netloc.lower()
        doc = RetrievedDocument(
            canonical_url=extracted.canonical_url or final_url,
            original_url=url,
            title=extracted.title or domain,
            domain=domain,
            content_type=content_type,
            raw_content=None,
            extracted_text=extracted.text,
            headings=extracted.headings,
            code_blocks=extracted.code_blocks,
            content_hash=extracted.content_hash,
            retrieval_timestamp=datetime.now(UTC).isoformat(),
            status="success",
            retrieval_origin="network",
            extraction_warnings=extracted.warnings,
        )

        await asyncio.to_thread(self.cache.put, doc)
        return doc

    async def research(self, query: ResearchQuery) -> ResearchReport:
        """Perform end-to-end web research, content retrieval, ranking, and evidence generation."""
        report = ResearchReport(query=query, status=ResearchStatus.RETRIEVING)
        started = time.monotonic()

        # 1. Search external provider
        try:
            search_results = await self.search_provider.search(query)
        except Exception:
            report.status = ResearchStatus.FAILED
            report.warnings.append("Search provider request failed.")
            await asyncio.to_thread(self.store.save_report, report)
            raise

        report.raw_result_count = len(search_results)
        report.selected_result_count = min(len(search_results), query.limit)

        if not search_results:
            report.status = ResearchStatus.COMPLETED
            report.summary = f"No search results found for query: {query.query!r}"
            await asyncio.to_thread(self.store.save_report, report)
            logger.info("Research provider=%s returned no results in %.2fs", self.search_provider.name, time.monotonic() - started)
            return report

        logger.info("Research provider=%s returned %d results in %.2fs", self.search_provider.name, len(search_results), time.monotonic() - started)

        # 2. Retrieve documents for search hits
        raw_sources: list[ResearchSource] = []
        for rank_idx, item in enumerate(search_results[:query.limit], start=1):
            # This identity is assigned before ranking and deliberately survives sorting.
            source_id = f"src_{rank_idx}"
            try:
                doc = await self.fetch_url(item.url)
                if not doc.extracted_text.strip():
                    report.warnings.append(f"{source_id} ({doc.domain or item.domain}): extraction failed (no extractable text).")
                    raw_sources.append(ResearchSource(
                        source_id=source_id, canonical_url=sanitize_url_credentials(doc.canonical_url), original_url=sanitize_url_credentials(doc.original_url),
                        page_title=doc.title or item.title, domain=doc.domain or item.domain,
                        retrieval_timestamp=doc.retrieval_timestamp, content_type=doc.content_type,
                        extracted_text="", content_hash="", retrieval_status="extraction_failed", evidence_basis="metadata_only",
                        search_rank=item.rank, source_type=item.source_type,
                        retrieval_failure_category=RetrievalFailureCategory.EXTRACTION_FAILURE,
                    ))
                    continue
                raw_sources.append(
                    ResearchSource(
                        source_id=source_id,
                        canonical_url=sanitize_url_credentials(doc.canonical_url),
                        original_url=sanitize_url_credentials(doc.original_url),
                        page_title=doc.title or item.title,
                        domain=doc.domain or item.domain,
                        publication_or_modification_date=doc.publication_date or doc.modification_date,
                        retrieval_timestamp=doc.retrieval_timestamp,
                        content_type=doc.content_type,
                        extracted_text=doc.extracted_text,
                        content_hash=doc.content_hash,
                        retrieval_status="success",
                        retrieval_origin=doc.retrieval_origin,
                        search_rank=item.rank,
                        source_type=item.source_type,
                        extraction_warnings=doc.extraction_warnings,
                    )
                )
            except asyncio.CancelledError:
                raise
            except FetcherError as exc:
                logger.warning(
                    "Failed retrieving %s (%s): %s",
                    source_id,
                    item.domain or urlsplit(item.url).netloc.lower(),
                    exc.category.value,
                )
                public_error = exc.public_message
                domain = item.domain or urlsplit(item.url).netloc.lower()
                diagnostic = exc.category.value
                if exc.http_status is not None:
                    diagnostic += f"; HTTP {exc.http_status}"
                report.warnings.append(f"{source_id} ({domain}): {public_error} [{diagnostic}].")
                # Keep a failed source record without treating snippets as evidence.
                raw_sources.append(
                    ResearchSource(
                        source_id=source_id,
                        canonical_url=sanitize_url_credentials(item.url),
                        original_url=sanitize_url_credentials(item.url),
                        page_title=item.title,
                        domain=domain,
                        retrieval_timestamp=datetime.now(UTC).isoformat(),
                        content_type="text/plain",
                        extracted_text="",
                        content_hash="",
                        retrieval_status="failed", evidence_basis="metadata_only",
                        retrieval_http_status=exc.http_status,
                        retrieval_failure_category=exc.category,
                        search_rank=item.rank,
                        source_type=item.source_type,
                        extraction_warnings=[public_error],
                    )
                )
            except Exception:
                logger.warning("Failed retrieving %s", source_id)
                domain = item.domain or urlsplit(item.url).netloc.lower()
                public_error = "Document retrieval failed."
                report.warnings.append(f"{source_id} ({domain}): {public_error} [request_failure].")
                raw_sources.append(ResearchSource(
                    source_id=source_id, canonical_url=sanitize_url_credentials(item.url), original_url=sanitize_url_credentials(item.url),
                    page_title=item.title, domain=domain, retrieval_timestamp=datetime.now(UTC).isoformat(),
                    content_type="text/plain", extracted_text="", content_hash="", retrieval_status="failed", evidence_basis="metadata_only",
                    retrieval_failure_category=RetrievalFailureCategory.REQUEST_FAILURE,
                    search_rank=item.rank, source_type=item.source_type, extraction_warnings=[public_error],
                ))

        # 3. Deduplicate and Rank
        ranked_sources = rank_and_deduplicate_sources(raw_sources, query)
        report.sources = ranked_sources
        report.deduplicated_source_count = len(ranked_sources)

        # 4. Extract evidence excerpts and build citations
        all_excerpts: list[EvidenceExcerpt] = []
        all_citations: list[Citation] = []

        for src in ranked_sources:
            if not has_verified_content(src):
                continue

            excerpts = extract_evidence_excerpts(src, query, max_excerpts=3)
            all_excerpts.extend(excerpts)

            for exc in excerpts:
                all_citations.append(
                    Citation(
                        source_id=src.source_id,
                        source_title=src.page_title,
                        canonical_url=src.canonical_url,
                        domain=src.domain,
                        retrieval_date=src.retrieval_timestamp,
                        relevant_excerpt=exc.exact_text,
                        section_heading=exc.section_heading,
                        start_offset=exc.start_offset,
                        end_offset=exc.end_offset,
                        is_verified=False,
                    )
                )

        # Validate all citations against sources
        report.citations = CitationValidator.validate_report_citations(
            all_citations, ranked_sources
        )
        report.evidence_excerpts = all_excerpts

        # 5. Analyze findings and conflicts
        self._synthesize_report_findings(report)

        successful_retrievals = sum(s.retrieval_status == "success" for s in raw_sources)
        if successful_retrievals == 0:
            report.status = ResearchStatus.FAILED
            report.warnings.append("All document retrievals failed; no source text could be evaluated.")
        elif successful_retrievals < len(raw_sources):
            report.status = ResearchStatus.PARTIAL
            report.warnings.append("Research is partial because one or more documents could not be retrieved.")
        else:
            report.status = ResearchStatus.COMPLETED
        await asyncio.to_thread(self.store.save_report, report)
        logger.info("Research provider=%s retrieved=%d failed=%d duration=%.2fs", self.search_provider.name, successful_retrievals, len(raw_sources) - successful_retrievals, time.monotonic() - started)
        return report

    def _synthesize_report_findings(self, report: ResearchReport) -> None:
        """Derive structured verified facts, inferences, and conflicting sources."""
        query_text = report.query.query
        verified_facts: list[str] = []
        inferences: list[str] = []
        unverified_assumptions: list[str] = []
        conflicts: list[dict[str, Any]] = []

        # Distinguish verified facts vs source-backed inferences vs unverified assumptions
        for cit in report.citations[:5]:
            heading_ctx = f" (in {cit.section_heading})" if cit.section_heading else ""
            inf = f"Source-backed statement from {cit.source_title} [{cit.source_id}]{heading_ctx}: {cit.relevant_excerpt[:200]}..."
            inferences.append(inf)
            unverified_assumptions.append(
                f"Claim support for [{cit.source_id}] is unverified; provenance only confirms the excerpt came from the source."
            )

        report.verified_facts = verified_facts
        report.inferences = inferences
        report.unverified_assumptions = unverified_assumptions

        # Detect potential deprecation / removal discrepancies
        dep_sources = [
            src.source_id for src in report.sources
            if any(term in src.extracted_text.lower() for term in ["deprecated", "removed in", "discontinued", "no longer supported"])
        ]
        if dep_sources and len(dep_sources) < len(report.sources):
            conflicts.append({
                "issue": "Deprecation or removal warnings detected in subset of sources",
                "sources_warning": dep_sources,
            })

        report.conflicting_sources = conflicts

        # Formulate recommendations & assumptions
        usable_sources = [src for src in report.sources if src.retrieval_status == "success" and src.extracted_text]
        if usable_sources:
            top_src = usable_sources[0]
            report.recommendations.append(
                f"Refer to {top_src.page_title} ({top_src.canonical_url}) for primary implementation guidance."
            )
        else:
            report.unresolved_questions.append(
                f"No verified documentation could be retrieved for '{query_text}'."
            )

        report.summary = (
            f"Retrieved {len(usable_sources)} sources with {len(report.evidence_excerpts)} evidence excerpts "
            f"for query: {query_text!r}."
        )

    def get_report(self, report_id: str) -> ResearchReport | None:
        """Load an existing report by ID."""
        return self.store.get_report(report_id)

    def list_reports(self, limit: int = 50) -> list[dict[str, Any]]:
        """List summary of recorded research reports."""
        return self.store.list_reports(limit=limit)
