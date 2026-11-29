from forge.research.models import ResearchQuery, ResearchSource
from forge.research.ranking import (
    classify_version,
    classify_source_type,
    compute_ranking_signals,
    extract_keywords,
    normalize_url,
    rank_and_deduplicate_sources,
)
import pytest


@pytest.mark.parametrize("url,title,requested,status,detected,unpinned", [
    ("https://example.com/v2.3/docs", "Guide", "2.3", "match", "2.3", False),
    ("https://example.com/v2.3/docs", "Guide", "2", "match", "2.3", False),
    ("https://example.com/v2.4/docs", "Guide", "2.3", "mismatch", "2.4", False),
    ("https://example.com/v2/docs", "Guide", "2.3", "unknown", "2", False),
    ("https://example.com/latest/docs", "Version 2.3", "2.3", "match", "2.3", True),
    ("https://example.com/latest/docs", "Guide", "2.3", "unversioned", None, True),
    ("https://example.com/2025/docs", "Guide", "2.3", "unknown", None, False),
    ("https://example.com/v1/docs", "Version 2.3", "2.3", "unknown", None, False),
])
def test_version_classification(url, title, requested, status, detected, unpinned):
    source = ResearchSource(source_id="s", canonical_url=url, original_url=url, page_title=title,
        domain="example.com", retrieval_timestamp="2026-01-01", content_type="text/plain", extracted_text="", content_hash="")
    classify_version(source, ResearchQuery(query="docs", version=requested))
    assert (source.version_status, source.detected_version, source.version_unpinned) == (status, detected, unpinned)
    assert source.requested_version == requested
    assert bool(source.version_evidence) == bool(detected)


def test_version_classification_persists_per_report(tmp_path):
    from forge.research.models import ResearchReport
    from forge.research.storage import ResearchStore
    source = ResearchSource(source_id="s", canonical_url="https://example.com/v2.3/docs",
        original_url="https://example.com/v2.3/docs", page_title="Guide", domain="example.com",
        retrieval_timestamp="2026-01-01", content_type="text/plain", extracted_text="docs", content_hash="hash")
    store = ResearchStore(tmp_path)
    first_query = ResearchQuery(query="docs", version="2.3")
    classify_version(source, first_query)
    first = ResearchReport(query=first_query, sources=[source.model_copy()])
    store.save_report(first)
    second_query = ResearchQuery(query="docs", version="1")
    classify_version(source, second_query)
    second = ResearchReport(query=second_query, sources=[source.model_copy()])
    store.save_report(second)
    first_source = store.get_report(first.research_id).sources[0]
    second_source = store.get_report(second.research_id).sources[0]
    assert (first_source.requested_version, first_source.detected_version, first_source.version_status) == ("2.3", "2.3", "match")
    assert (second_source.requested_version, second_source.version_status) == ("1", "mismatch")


def test_normalize_url():
    url1 = "https://example.com/docs/?utm_source=twitter&utm_medium=cpc&ref=123#overview"
    assert normalize_url(url1) == "https://example.com/docs"

    url2 = "http://EXAMPLE.COM/PATH/"
    assert normalize_url(url2) == "http://example.com/PATH"


def test_classify_source_type():
    assert classify_source_type("docs.pydantic.dev", "https://docs.pydantic.dev") == "official_doc"
    assert classify_source_type("github.com", "https://github.com/owner/repo") == "repository"
    assert classify_source_type("stackoverflow.com", "https://stackoverflow.com/questions/123") == "community"
    assert classify_source_type("myblog.com", "https://myblog.com/guide/intro") == "documentation"
    assert classify_source_type("random.com", "https://random.com/page") == "web"


def test_rank_and_deduplicate_sources():
    query = ResearchQuery(query="Pydantic v2 migration", version="v2")

    # Source 1: Highly relevant official doc
    s1 = ResearchSource(
        source_id="src_1",
        canonical_url="https://docs.pydantic.dev/2.0/migration/",
        original_url="https://docs.pydantic.dev/2.0/migration/?utm_source=test",
        page_title="Pydantic V2 Migration Guide",
        domain="docs.pydantic.dev",
        retrieval_timestamp="2026-01-01T00:00:00Z",
        content_type="text/html",
        extracted_text="# Migration to Pydantic v2\nDetails on migrating models.",
        content_hash="hash_pydantic_v2",
        search_rank=1,
    )

    # Source 2: Duplicate of s1 by canonical URL
    s2 = ResearchSource(
        source_id="src_2",
        canonical_url="https://docs.pydantic.dev/2.0/migration/",
        original_url="https://docs.pydantic.dev/2.0/migration/",
        page_title="Pydantic V2 Migration",
        domain="docs.pydantic.dev",
        retrieval_timestamp="2026-01-01T00:00:00Z",
        content_type="text/html",
        extracted_text="# Migration to Pydantic v2\nDetails on migrating models.",
        content_hash="hash_pydantic_v2",
        search_rank=2,
    )

    # Source 3: Generic web source with older version mismatch
    s3 = ResearchSource(
        source_id="src_3",
        canonical_url="https://blog.example.com/pydantic-v1-notes",
        original_url="https://blog.example.com/pydantic-v1-notes",
        page_title="Pydantic v1.10 overview",
        domain="blog.example.com",
        retrieval_timestamp="2026-01-01T00:00:00Z",
        content_type="text/html",
        extracted_text="Older notes on Pydantic v1 models.",
        content_hash="hash_blog_v1",
        search_rank=3,
    )

    ranked = rank_and_deduplicate_sources([s1, s2, s3], query)

    # Deduped: s2 dropped because same canonical URL and hash as s1
    assert len(ranked) == 2
    assert ranked[0].canonical_url == "https://docs.pydantic.dev/2.0/migration/"
    # s1 score higher than s3
    assert ranked[0].relevance_score > ranked[1].relevance_score
    assert "title_relevance" in ranked[0].ranking_signals
    assert "version_match" in ranked[0].ranking_signals
