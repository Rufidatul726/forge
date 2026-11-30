import asyncio
import json
from types import SimpleNamespace

from forge.research.live_evaluation import evaluate_live
from forge.research.models import ResearchReport, ResearchSource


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
