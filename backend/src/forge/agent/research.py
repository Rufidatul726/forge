"""Bounded, evidence-only research preparation for coding tasks.

This module decides whether a task has an external knowledge gap.  It does
not fetch URLs itself: all retrieval remains in :class:`ResearchService`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from forge.config import ForgeSettings
from forge.intelligence.context import estimate_tokens
from forge.research import ResearchQuery, ResearchReport, format_evidence_for_prompt, has_verified_content


_EXTERNAL_CUES = re.compile(
    r"\b(documentation|docs?|api|sdk|library|package|framework|migration|"
    r"release notes?|version\s*\d|latest|upstream|official)\b", re.I
)
_LOCAL_CUES = re.compile(r"\b(this repo|repository|codebase|local file|our project|workspace)\b", re.I)
_VERSION = re.compile(r"\b(?:v(?:ersion)?\s*)?(\d+(?:\.\d+){1,3})\b", re.I)
_PACKAGE = re.compile(r"\b(?:fastapi|pydantic|django|flask|react|vue|angular|sqlalchemy|pytest|typer|httpx)\b", re.I)


@dataclass
class ResearchDiagnostics:
    performed: bool = False
    skipped_reason: str | None = None
    incomplete_reason: str | None = None
    queries: list[str] = field(default_factory=list)
    report_ids: list[str] = field(default_factory=list)
    retrieved_source_ids: list[str] = field(default_factory=list)
    excluded_source_ids: list[str] = field(default_factory=list)
    citation_ids: list[str] = field(default_factory=list)
    reused_report: bool = False
    context_tokens: int = 0

    def summary(self) -> str:
        if not self.performed:
            return f"Research: skipped ({self.skipped_reason or 'not needed'})."
        value = f"Research: {len(self.queries)} query(s), {len(self.retrieved_source_ids)} verified source(s)"
        if self.excluded_source_ids:
            value += f", {len(self.excluded_source_ids)} excluded"
        if self.incomplete_reason:
            value += f"; incomplete: {self.incomplete_reason}"
        return value + "."


def task_requires_research(task_text: str) -> bool:
    """Use a conservative heuristic; repository-only work stays offline."""
    if not task_text.strip():
        return False
    # An explicit external request wins. Local wording alone does not make a
    # package/version question local, but ordinary repository work stays local.
    return bool(_EXTERNAL_CUES.search(task_text) or (_PACKAGE.search(task_text) and _VERSION.search(task_text)))


def _extract_package_version(text: str) -> tuple[str | None, str | None]:
    package = _PACKAGE.search(text)
    version = _VERSION.search(text)
    return (package.group(0) if package else None, version.group(1) if version else None)


def _bounded_evidence(report: ResearchReport, settings: ForgeSettings) -> tuple[str, list[str], list[str], list[str]]:
    """Render only verified excerpts, with per-source and total context caps."""
    sources = []
    excerpts = []
    included: list[str] = []
    excluded: list[str] = []
    for source in report.sources:
        if not has_verified_content(source):
            excluded.append(source.source_id)
            continue
        if report.query.version and source.version_relevance == "version_mismatch":
            excluded.append(source.source_id)
            continue
        clipped = source.model_copy(update={"extracted_text": source.extracted_text[:settings.agent_research_max_chars_per_source]})
        sources.append(clipped)
        included.append(source.source_id)
        # Offset-bearing excerpts outside the retained text are omitted rather
        # than silently truncated, preserving exact-source provenance.
        excerpts.extend(
            excerpt for excerpt in report.evidence_excerpts
            if excerpt.source_id == source.source_id
            and (excerpt.end_offset is None or excerpt.end_offset <= len(clipped.extracted_text))
        )
    max_chars = settings.agent_research_context_max_tokens * 4
    rendered = format_evidence_for_prompt(sources, excerpts, max_chars=max_chars)
    return rendered, included, excluded, [citation.citation_id for citation in report.citations if citation.source_id in included and citation.provenance_verified]


async def prepare_research_context(task_text: str, service: Any, settings: ForgeSettings) -> tuple[str, ResearchDiagnostics]:
    diagnostics = ResearchDiagnostics()
    if not task_requires_research(task_text):
        diagnostics.skipped_reason = "task appears answerable from repository context"
        return "", diagnostics
    if settings.agent_research_max_calls == 0:
        diagnostics.skipped_reason = "disabled by AGENT_RESEARCH_MAX_CALLS=0"
        return "", diagnostics

    package, version = _extract_package_version(task_text)
    query_text = task_text.strip()[:1000]
    diagnostics.queries.append(query_text)
    report = None
    # Exact normalized queries are safe to reuse; close matches are not treated
    # as equivalent because package/version wording may be material.
    normalized = " ".join(query_text.lower().split())
    try:
        for saved in service.list_reports(limit=50):
            if " ".join(str(saved["query"]).lower().split()) == normalized:
                candidate = service.get_report(saved["research_id"])
                if candidate and any(has_verified_content(s) for s in candidate.sources):
                    report, diagnostics.reused_report = candidate, True
                    break
        if report is None:
            report = await service.research(ResearchQuery(
                query=query_text, package=package, version=version,
                limit=settings.agent_research_max_sources_per_call,
            ))
    except Exception:
        diagnostics.performed = True
        diagnostics.incomplete_reason = "documentation research was unavailable"
        return "", diagnostics

    diagnostics.performed = True
    diagnostics.report_ids.append(report.research_id)
    rendered, included, excluded, citations = _bounded_evidence(report, settings)
    diagnostics.retrieved_source_ids = included
    diagnostics.excluded_source_ids = excluded
    diagnostics.citation_ids = citations
    diagnostics.context_tokens = estimate_tokens(rendered) if rendered else 0
    if not included:
        diagnostics.incomplete_reason = "no verified retrieved documentation was available"
    elif report.conflicting_sources:
        diagnostics.incomplete_reason = "sources contain unresolved conflict signals"
    elif report.status.value in {"failed", "partial"}:
        diagnostics.incomplete_reason = "some documentation retrievals failed"
    return rendered, diagnostics
