import asyncio
import json
from types import SimpleNamespace

import pytest

from forge.research.live_evaluation import evaluate_live
from forge.research.models import ResearchReport, ResearchSource, RetrievedDocument


def test_live_observations_keep_unjudged_results_separate():
    class Service:
        search_provider = SimpleNamespace(name="test")

        async def research(self, query):
            return ResearchReport(query=query, sources=[ResearchSource(
                source_id="src_1", canonical_url="https://example.com/target", original_url="https://example.com/target",
                page_title="Example", domain="example.com", retrieval_timestamp="2026-01-01", content_type="text/html",
                extracted_text="text", content_hash="hash",
            )])

    result = asyncio.run(evaluate_live(Service(), (("test", "example query", "https://example.com/target"),)))
    assert result["known_target_hit_rate"] == 1
    assert result["cases"][0]["sources"][0]["review"]["authority"] is None
    assert result["cases"][0]["answer_review"]["correctness"] is None


def test_provider_failure_is_not_counted_as_a_miss():
    class Service:
        search_provider = SimpleNamespace(name="test")

        async def research(self, query):
            raise RuntimeError("private provider details")

    result = asyncio.run(evaluate_live(Service(), (("test", "example query", "https://example.com/target"),)))
    assert result["known_target_hit_rate"] is None
    assert result["cases"][0]["status"] == "search_failed"
    assert "private provider details" not in str(result)


def test_judge_correct_incorrect_and_insufficient_evidence():
    from forge.research.models import RetrievedDocument

    evidence = "The context manager suppresses exceptions when exit returns true."
    class Service:
        search_provider = SimpleNamespace(name="test")
        async def research(self, query):
            return ResearchReport(query=query, sources=[ResearchSource(
                source_id="src_1", canonical_url="https://example.com/final", original_url="https://example.com/old?utm_source=x",
                page_title="Example", domain="example.com", retrieval_timestamp="2026-01-01", content_type="text/html",
                extracted_text=evidence, content_hash="hash",
            )])
        async def fetch_url(self, url):
            return RetrievedDocument(canonical_url="https://example.com/final", original_url=url, title="Reference", domain="example.com", content_type="text/html", extracted_text=evidence)

    class Provider:
        def __init__(self, correctness, support):
            self.correctness, self.support, self.calls = correctness, support, 0
        async def generate(self, request):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(content="Return true to suppress the exception.")
            return SimpleNamespace(content=json.dumps({"correctness": self.correctness, "evidence_support": "supported", "confidence": 0.8, "notes": "Review", "reference_quote": evidence, "support": self.support, "sources": []}))

    cases = (("test", "example query", "https://example.com/reference"),)
    for verdict, support, expected in [("correct", [{"source_id": "src_1", "quote": evidence}], "correct"), ("incorrect", [{"source_id": "src_1", "quote": evidence}], "incorrect"), ("correct", [], "inconclusive"), ("correct", [{"source_id": "src_1", "quote": "fabricated quote not in source"}], "inconclusive")]:
        result = asyncio.run(evaluate_live(Service(), cases, provider=Provider(verdict, support), model="test"))
        assert result["cases"][0]["reference_found"] is True
        assert result["cases"][0]["answer_review"]["correctness"] == expected


def test_missing_reference_prevents_correctness_judgment():
    class Service:
        search_provider = SimpleNamespace(name="test")
        async def research(self, query):
            return ResearchReport(query=query, sources=[ResearchSource(source_id="src_1", canonical_url="https://example.com/x", original_url="https://example.com/x", page_title="Example", domain="example.com", retrieval_timestamp="2026-01-01", content_type="text/html", extracted_text="Some retrieved evidence.", content_hash="hash")])
        async def fetch_url(self, url):
            raise RuntimeError("failed")
    class Provider:
        async def generate(self, request):
            return SimpleNamespace(content="An answer")
    result = asyncio.run(evaluate_live(Service(), (("test", "example query", "https://example.com/ref"),), provider=Provider(), model="test"))
    assert result["cases"][0]["reference_status"] == "unavailable"
    assert result["cases"][0]["answer_review"]["correctness"] == "inconclusive"
    assert "could not be retrieved" in result["cases"][0]["answer_review"]["notes"]


def test_provider_diagnostics_do_not_leak_provider_error_details():
    from forge.providers.errors import ProviderRequestError
    from forge.research.live_evaluation import _failure

    assert _failure("answer_generation", ProviderRequestError(429)) == {
        "stage": "answer_generation", "code": "provider_request_failed",
        "message": "The model provider rejected the request. HTTP 429.",
    }
    assert "secret" not in str(_failure("judge_request", RuntimeError("secret")))


def test_fenced_json_and_safe_schema_error():
    import pytest
    from pydantic import ValidationError
    from forge.research.live_evaluation import _failure, _parse_judgment

    payload = json.dumps({"correctness": "inconclusive", "evidence_support": "insufficient", "confidence": 0.5, "notes": "unknown"})
    assert _parse_judgment("```json\n" + payload + "\n```").correctness == "inconclusive"
    with pytest.raises(ValidationError) as exc:
        _parse_judgment('{"secret": "private text"}')
    assert "missing" in _failure("judge_validation", exc.value)["message"]
    assert "private text" not in str(_failure("judge_validation", exc.value))


def test_relevant_window_selects_later_passage_and_preserves_exact_text():
    from forge.research.live_evaluation import _relevant_window
    content = "background " * 100 + "Python context manager exception suppression detailed explanation" + " tail" * 100
    selected = _relevant_window(content, "Python context manager exception suppression", limit=200)
    assert "exception suppression" in selected
    assert selected in content
    assert len(selected) <= 200


def test_case_file_validation_metrics_and_comparability(tmp_path):
    from forge.research.live_evaluation import compare_live_runs, load_live_cases

    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": [{
        "id": "one", "query": "a query", "reference_url": "https://example.com/reference",
        "expected_domain": "example.com",
    }]}), encoding="utf-8")
    assert load_live_cases(path)[0].id == "one"
    path.write_text(json.dumps([{"id": "one", "query": "a", "reference_url": "https://example.com/a"},
                                {"id": "one", "query": "b", "reference_url": "https://example.com/b"}]), encoding="utf-8")
    import pytest
    with pytest.raises(ValueError, match="duplicate"):
        load_live_cases(path)
    first = {"schema_version": "m4.3.3", "case_set_hash": "x", "search_provider": "test",
             "evaluation_mode": "observation_only", "judge_provider": None, "judge_model": None, "configuration": {}}
    assert compare_live_runs(first, first)["compatible"] is True
    assert compare_live_runs(first, first | {"case_set_hash": "other"}) == {"compatible": False, "mismatches": ["case_set_hash"]}


def test_case_fields_counts_and_invalid_judgments_are_reported_not_silently_skipped():
    from forge.research.models import RetrievedDocument
    text = "Verified document quotation that is long enough to validate exactly."
    class Service:
        search_provider = SimpleNamespace(name="test")
        async def research(self, query):
            return ResearchReport(query=query, raw_result_count=5, selected_result_count=3, deduplicated_source_count=2, sources=[
                ResearchSource(source_id="src_1", canonical_url="https://docs.example.com/a", original_url="https://docs.example.com/a?utm_source=x", page_title="A", domain="docs.example.com", source_type="official_doc", retrieval_timestamp="2026-01-01", content_type="text/html", extracted_text=text, content_hash="a"),
                ResearchSource(source_id="src_2", canonical_url="https://example.com/b", original_url="https://example.com/b", page_title="B", domain="example.com", retrieval_timestamp="2026-01-01", content_type="text/html", extracted_text="", content_hash="", retrieval_status="failed", evidence_basis="metadata_only"),
            ])
        async def fetch_url(self, url):
            return RetrievedDocument(canonical_url=url, original_url=url, title="Ref", domain="docs.example.com", content_type="text/html", extracted_text=text)
    class Provider:
        calls = 0
        async def generate(self, request):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(content="answer")
            return SimpleNamespace(content=json.dumps({"correctness": "correct", "evidence_support": "supported", "confidence": .8, "notes": "x", "reference_quote": text, "support": [{"source_id": "src_2", "quote": text}], "sources": [{"source_id": "missing", "relevance_grade": 1, "confidence": .5, "notes": "x"}]}))
    from forge.research.live_evaluation import LiveEvaluationCase
    result = asyncio.run(evaluate_live(Service(), (LiveEvaluationCase(id="x", query="q", reference_url="https://docs.example.com/a", expected_domain="example.com", source_category="official_doc"),), provider=Provider(), model="test"))
    case = result["cases"][0]
    assert case["search_observations"] == {"raw_result_count": 5, "selected_result_count": 3, "deduplicated_source_count": 2}
    assert case["case_field_observations"]["expected_domain"]["match_count"] == 2  # example.com includes docs.example.com
    assert case["case_field_observations"]["source_category"]["match_count"] == 1
    assert case["answer_review"]["correctness"] == "inconclusive"
    assert {d["code"] for d in case["diagnostics"]} >= {"unknown_source_id", "metadata_only_source"}
    assert result["metrics"]["raw_results_per_successful_search"] == {"numerator": 5, "denominator": 1, "value": 5.0}


def test_expected_domain_policy_allows_subdomains_but_not_deceptive_suffixes():
    from forge.research.live_evaluation import _domain_matches
    assert _domain_matches("docs.example.com", "example.com") is True
    assert _domain_matches("example.com", "example.com") is True
    assert _domain_matches("example.com.evil", "example.com") is False
    assert _domain_matches(None, "example.com") is False


def _stage_count_service(*, raw=None, selected=None, deduplicated=None, fail_queries=()):
    class Service:
        search_provider = SimpleNamespace(name="test")

        async def research(self, query):
            if query.query in fail_queries:
                raise RuntimeError("search failed")
            return ResearchReport(
                query=query,
                raw_result_count=raw,
                selected_result_count=selected,
                deduplicated_source_count=deduplicated,
                # Deliberately use two retained sources: these must never fill a
                # missing provider/raw or selection-stage measurement.
                sources=[
                    ResearchSource(source_id="src_1", canonical_url="https://example.com/one", original_url="https://example.com/one", page_title="One", domain="example.com", retrieval_timestamp="2026-01-01", content_type="text/html", extracted_text="one", content_hash="one"),
                    ResearchSource(source_id="src_2", canonical_url="https://example.com/two", original_url="https://example.com/two", page_title="Two", domain="example.com", retrieval_timestamp="2026-01-01", content_type="text/html", extracted_text="two", content_hash="two"),
                ],
            )

        async def fetch_url(self, url):
            return RetrievedDocument(canonical_url=url, original_url=url, title="Reference", domain="example.com", content_type="text/html", extracted_text="reference")

    return Service()


@pytest.mark.parametrize(
    ("raw", "selected", "deduplicated", "expected"),
    [
        (5, 3, 2, {"raw_result_count": 5, "selected_result_count": 3, "deduplicated_source_count": 2}),
        (None, 3, 2, {"raw_result_count": None, "selected_result_count": 3, "deduplicated_source_count": 2}),
        (5, None, 2, {"raw_result_count": 5, "selected_result_count": None, "deduplicated_source_count": 2}),
        (5, 3, None, {"raw_result_count": 5, "selected_result_count": 3, "deduplicated_source_count": None}),
        (None, None, None, {"raw_result_count": None, "selected_result_count": None, "deduplicated_source_count": None}),
    ],
)
def test_search_stage_counts_preserve_each_unavailable_measurement(raw, selected, deduplicated, expected):
    result = asyncio.run(evaluate_live(_stage_count_service(raw=raw, selected=selected, deduplicated=deduplicated), (("one", "query", "https://example.com/reference"),)))
    assert result["cases"][0]["search_observations"] == expected
    for field, value in expected.items():
        metric = result["metrics"][field.replace("_count", "s_per_successful_search") if field == "deduplicated_source_count" else field.replace("_result_count", "_results_per_successful_search")]
        assert metric == {"numerator": value or 0, "denominator": 1 if value is not None else 0, "value": float(value) if value is not None else None}
    assert result["cases"][0]["search_observations"]["raw_result_count"] != len(result["cases"][0]["sources"]) or raw == 2


def test_search_stage_metric_denominators_exclude_failures_and_missing_measurements():
    class Service:
        search_provider = SimpleNamespace(name="test")
        calls = 0

        async def research(self, query):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("search failed")
            counts = [(7, 3, None), (None, 2, 1)][self.calls // 3]
            return ResearchReport(query=query, raw_result_count=counts[0], selected_result_count=counts[1], deduplicated_source_count=counts[2], sources=[])

        async def fetch_url(self, url):
            return RetrievedDocument(canonical_url=url, original_url=url, title="Reference", domain="example.com", content_type="text/html", extracted_text="reference")

    cases = (("first", "first", "https://example.com/first"), ("failed", "failed", "https://example.com/failed"), ("last", "last", "https://example.com/last"))
    result = asyncio.run(evaluate_live(Service(), cases))
    assert result["cases"][1]["search_observations"] == {"raw_result_count": None, "selected_result_count": None, "deduplicated_source_count": None}
    assert result["metrics"]["raw_results_per_successful_search"] == {"numerator": 7, "denominator": 1, "value": 7.0}
    assert result["metrics"]["selected_results_per_successful_search"] == {"numerator": 5, "denominator": 2, "value": 2.5}
    assert result["metrics"]["deduplicated_sources_per_successful_search"] == {"numerator": 1, "denominator": 1, "value": 1.0}


def test_search_stage_null_measurements_serialize_as_json_null_and_fixture_output_is_stable(monkeypatch):
    import forge.research.live_evaluation as live_evaluation

    class FrozenDatetime:
        @classmethod
        def now(cls, tz):
            return __import__("datetime").datetime(2026, 1, 1, tzinfo=tz)

    monkeypatch.setattr(live_evaluation, "datetime", FrozenDatetime)
    service = _stage_count_service()
    cases = (("one", "query", "https://example.com/reference"),)
    first = asyncio.run(evaluate_live(service, cases))
    second = asyncio.run(evaluate_live(service, cases))
    assert first == second
    encoded = json.dumps(first)
    assert '"raw_result_count": null' in encoded
    assert json.loads(encoded)["metrics"]["raw_results_per_successful_search"] == {"numerator": 0, "denominator": 0, "value": None}
