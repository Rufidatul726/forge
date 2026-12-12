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


def test_feature_introduction_version_is_not_page_version():
    text = '# Dependencies\n\nFastAPI has a dependency injection system.\n\nFastAPI added support for Annotated in version 0.95.0.\n\nUpgrade FastAPI to at least 0.95.1.'
    source = ResearchSource(source_id='src_1', canonical_url='https://fastapi.tiangolo.com/tutorial/dependencies/', original_url='https://fastapi.tiangolo.com/tutorial/dependencies/', page_title='Dependencies - FastAPI', domain='fastapi.tiangolo.com', retrieval_timestamp='2026-01-01', content_type='text/html', extracted_text=text, content_hash='hash')
    classify_version(source, ResearchQuery(query='FastAPI 0.115 dependency Annotated', package='FastAPI', version='0.115'))
    assert source.version_relevance == 'feature_relevant'
    assert source.version_status != 'mismatch'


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


def test_normalize_url_is_conservative_and_deterministic():
    assert normalize_url("https://EXAMPLE.com/docs?b=2&a=1&utm_source=x#part") == "https://example.com/docs?a=1&b=2"
    assert normalize_url("https://example.com/docs/") == normalize_url("https://example.com/docs")
    assert normalize_url("https://example.com/a") != normalize_url("https://example.com/b")
    assert normalize_url("https://example.com/docs") != normalize_url("https://example.com.evil/docs")
    assert normalize_url("not a url") == ""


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


def test_version_aware_evidence_classification_and_ranking():
    query = ResearchQuery(query="FastAPI dependency injection in version 0.115", limit=4)

    def source(source_id, title, text, url, rank):
        return ResearchSource(source_id=source_id, canonical_url=url, original_url=url,
            page_title=title, domain=url.split("/")[2], retrieval_timestamp="2026-01-01",
            content_type="text/html", extracted_text=text, content_hash=source_id, search_rank=rank)

    specific = source("src_1", "FastAPI 0.115 dependency changes",
        "FastAPI 0.115 documents dependency injection.", "https://community.example/fastapi-0115", 4)
    official = source("src_2", "FastAPI Dependencies",
        "FastAPI dependencies use dependency injection.", "https://fastapi.tiangolo.com/tutorial/dependencies/", 1)
    general = source("src_3", "Dependency injection tutorial",
        "This dependency injection tutorial explains the concept.", "https://example.com/di", 2)
    outdated = source("src_4", "FastAPI 0.110 dependencies",
        "FastAPI 0.110 dependency injection behavior.", "https://example.com/old", 3)

    ranked = rank_and_deduplicate_sources([official, general, outdated, specific], query)
    by_id = {item.source_id: item for item in ranked}
    assert by_id["src_1"].version_relevance == "version_specific"
    assert by_id["src_2"].version_relevance == "feature_relevant"
    assert by_id["src_3"].version_relevance == "general_background"
    assert by_id["src_4"].version_relevance == "version_mismatch"
    assert ranked[0].source_id == "src_1"
    assert ranked[-1].source_id == "src_4"
    assert [item.source_id for item in ranked] == [item.source_id for item in rank_and_deduplicate_sources([official, general, outdated, specific], query)]


def test_unversioned_query_keeps_ranking_and_evidence_neutral():
    query = ResearchQuery(query="FastAPI dependency injection")
    source = ResearchSource(source_id="src_1", canonical_url="https://example.com/guide",
        original_url="https://example.com/guide", page_title="FastAPI dependency injection",
        domain="example.com", retrieval_timestamp="2026-01-01", content_type="text/html",
        extracted_text="FastAPI dependency injection", content_hash="h", search_rank=1)
    ranked = rank_and_deduplicate_sources([source], query)
    assert ranked[0].version_relevance == "unknown"
    assert not any(key.startswith("version_") or key == "general_background" for key in ranked[0].ranking_signals)


def test_version_relevance_persists_with_existing_report_format(tmp_path):
    from forge.research.models import ResearchReport
    from forge.research.storage import ResearchStore
    query = ResearchQuery(query="FastAPI dependency injection version 0.115")
    source = ResearchSource(source_id="src_1", canonical_url="https://example.com/post",
        original_url="https://example.com/post", page_title="FastAPI 0.115 dependencies",
        domain="example.com", retrieval_timestamp="2026-01-01", content_type="text/html",
        extracted_text="FastAPI 0.115 dependency injection", content_hash="h")
    classify_version(source, query)
    report = ResearchReport(query=query, sources=[source])
    store = ResearchStore(tmp_path)
    store.save_report(report)
    loaded = store.get_report(report.research_id)
    assert loaded is not None
    assert loaded.sources[0].source_id == "src_1"
    assert loaded.sources[0].version_relevance == "version_specific"


def test_multiple_versions_use_the_feature_section_not_document_wide_text():
    query = ResearchQuery(query="FastAPI dependency injection in version 0.115")
    source = ResearchSource(
        source_id="sections", canonical_url="https://example.com/changes", original_url="https://example.com/changes",
        page_title="FastAPI dependency changes", domain="example.com", retrieval_timestamp="2026-01-01",
        content_type="text/html", content_hash="sections",
        extracted_text="# FastAPI 0.115 dependencies\nDependency injection changed here.\n\n# FastAPI 0.110 routing\nRouting changed here.",
    )
    classify_version(source, query)
    assert (source.version_relevance, source.detected_version) == ("version_specific", "0.115")
    assert source.version_evidence.startswith("Section heading:")


def test_unrelated_version_does_not_make_feature_document_version_specific():
    query = ResearchQuery(query="FastAPI dependency injection in version 0.115")
    source = ResearchSource(
        source_id="unrelated", canonical_url="https://example.com/dependencies", original_url="https://example.com/dependencies",
        page_title="FastAPI Dependencies", domain="example.com", retrieval_timestamp="2026-01-01",
        content_type="text/html", content_hash="unrelated",
        extracted_text="Dependency injection is described below.\n\nRelease metadata: FastAPI 0.115 was published.",
    )
    classify_version(source, query)
    assert source.version_relevance == "feature_relevant"
    assert source.version_status == "unknown"


def test_title_heading_and_feature_context_are_independent_version_evidence_locations():
    query = ResearchQuery(query="FastAPI dependency injection", version="0.115")
    for title, text, expected_prefix in (
        ("FastAPI 0.115 dependency injection", "Details.", "Title:"),
        ("FastAPI Dependencies", "# FastAPI 0.115\nDependency injection details.", "Section heading:"),
        ("FastAPI Dependencies", "Dependency injection details for FastAPI version 0.115.", "Feature context:"),
    ):
        source = ResearchSource(source_id=expected_prefix, canonical_url="https://example.com/docs", original_url="https://example.com/docs",
            page_title=title, domain="example.com", retrieval_timestamp="2026-01-01", content_type="text/html",
            extracted_text=text, content_hash=expected_prefix)
        classify_version(source, query)
        assert source.version_relevance == "version_specific"
        assert source.version_evidence.startswith(expected_prefix)


def test_relevant_mismatch_conflict_and_versioned_url_are_conservative():
    query = ResearchQuery(query="FastAPI dependency injection", version="0.115")
    def make(source_id, url, text):
        return ResearchSource(source_id=source_id, canonical_url=url, original_url=url, page_title="FastAPI Dependencies",
            domain="docs.example.com", retrieval_timestamp="2026-01-01", content_type="text/html", extracted_text=text, content_hash=source_id)
    mismatch = make("mismatch", "https://docs.example.com/deps", "FastAPI 0.110 dependency injection behavior.")
    conflict = make("conflict", "https://docs.example.com/v0.115/deps", "FastAPI 0.110 dependency injection behavior.")
    url_match = make("url", "https://docs.example.com/v0.115/deps", "FastAPI dependency injection behavior.")
    classify_version(mismatch, query)
    classify_version(conflict, query)
    classify_version(url_match, query)
    assert mismatch.version_relevance == "version_mismatch"
    assert conflict.version_relevance == "unknown"
    assert conflict.detected_version is None
    assert url_match.version_relevance == "version_specific"
    assert url_match.version_evidence.startswith("URL path:")


def test_dates_and_python_versions_are_not_framework_version_evidence():
    query = ResearchQuery(query="FastAPI dependency injection", version="0.115")
    source = ResearchSource(source_id="numbers", canonical_url="https://example.com/2025/guide", original_url="https://example.com/2025/guide",
        page_title="FastAPI Dependencies", domain="example.com", retrieval_timestamp="2026-01-01", content_type="text/html",
        extracted_text="Dependency injection was updated on 2025-06-01 and supports Python version 3.11.", content_hash="numbers")
    classify_version(source, query)
    assert source.version_relevance == "feature_relevant"
    assert source.version_status == "unknown"


def test_contextual_version_ranking_is_deterministic():
    query = ResearchQuery(query="FastAPI dependency injection", version="0.115")
    sources = [
        ResearchSource(source_id="a", canonical_url="https://example.com/a", original_url="https://example.com/a", page_title="FastAPI 0.115 dependencies", domain="example.com", retrieval_timestamp="2026-01-01", content_type="text/html", extracted_text="Dependency injection", content_hash="a"),
        ResearchSource(source_id="b", canonical_url="https://example.com/b", original_url="https://example.com/b", page_title="FastAPI 0.110 dependencies", domain="example.com", retrieval_timestamp="2026-01-01", content_type="text/html", extracted_text="Dependency injection", content_hash="b"),
    ]
    first = [(item.source_id, item.relevance_score) for item in rank_and_deduplicate_sources(sources, query)]
    second = [(item.source_id, item.relevance_score) for item in rank_and_deduplicate_sources(sources, query)]
    assert first == second


def test_metadata_only_version_label_is_not_content_verified_or_ranked_as_evidence():
    query = ResearchQuery(query="FastAPI dependency injection", version="0.115")
    retrieved = ResearchSource(source_id="src_1", canonical_url="https://docs.example.com/deps", original_url="https://docs.example.com/deps",
        page_title="FastAPI Dependencies", domain="docs.example.com", retrieval_timestamp="2026-01-01", content_type="text/html",
        extracted_text="FastAPI dependency injection.", content_hash="retrieved", search_rank=2)
    blocked = ResearchSource(source_id="src_2", canonical_url="https://medium.example.com/fastapi-0115", original_url="https://medium.example.com/fastapi-0115",
        page_title="FastAPI 0.115 dependency injection", domain="medium.example.com", retrieval_timestamp="2026-01-01", content_type="text/plain",
        extracted_text="", content_hash="", retrieval_status="failed", evidence_basis="metadata_only", search_rank=1)

    ranked = rank_and_deduplicate_sources([blocked, retrieved], query)
    assert ranked[0].source_id == "src_1"
    assert blocked.version_relevance == "feature_relevant"
    assert blocked.version_status == "unknown"
    assert blocked.version_relevance != "version_specific"
    assert "content_relevance" not in blocked.ranking_signals
    assert "version_match" not in blocked.ranking_signals


def test_fastapi_localized_documentation_mirrors_are_deduplicated():
    query = ResearchQuery(query="FastAPI dependency overrides")
    spanish = ResearchSource(source_id="src_1", canonical_url="https://fastapi.tiangolo.com/es/advanced/testing-dependencies/", original_url="https://fastapi.tiangolo.com/es/advanced/testing-dependencies/", page_title="Spanish", domain="fastapi.tiangolo.com", retrieval_timestamp="2026-01-01", content_type="text/html", extracted_text="Spanish content", content_hash="spanish", search_rank=1)
    german = ResearchSource(source_id="src_2", canonical_url="https://fastapi.tiangolo.com/de/advanced/testing-dependencies/", original_url="https://fastapi.tiangolo.com/de/advanced/testing-dependencies/", page_title="German", domain="fastapi.tiangolo.com", retrieval_timestamp="2026-01-01", content_type="text/html", extracted_text="German content", content_hash="german", search_rank=2)
    independent = ResearchSource(source_id="src_3", canonical_url="https://docs.example.org/dependencies", original_url="https://docs.example.org/dependencies", page_title="Independent", domain="docs.example.org", retrieval_timestamp="2026-01-01", content_type="text/html", extracted_text="Independent content", content_hash="independent", search_rank=3)
    assert [source.source_id for source in rank_and_deduplicate_sources([spanish, german, independent], query)] == ["src_1", "src_3"]
