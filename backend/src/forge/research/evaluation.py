"""Deterministic offline evaluation of research fixture quality."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from forge.research.citations import CitationValidationError, CitationValidator, extract_evidence_excerpts
from forge.research.models import Citation, ResearchQuery, ResearchSource, has_verified_content
from forge.research.ranking import normalize_url, rank_and_deduplicate_sources

DATASET_VERSION = "m4.3.2"
DEFAULT_DATASET = Path(__file__).with_name("benchmarks") / "m43.json"


def _grades(relevance: set[str] | dict[str, int]) -> dict[str, int]:
    return {source_id: 1 for source_id in relevance} if isinstance(relevance, set) else relevance


def precision_at_k(ranked_ids: list[str], relevance: set[str] | dict[str, int], k: int) -> float | None:
    """Positive labels among returned top-K results; null for no returned results."""
    returned = ranked_ids[:k]
    if not returned:
        return None
    grades = _grades(relevance)
    return sum(grades.get(item, 0) > 0 for item in returned) / len(returned)


def recall_at_k(ranked_ids: list[str], relevance: set[str] | dict[str, int], k: int) -> float | None:
    grades = _grades(relevance)
    relevant = {source_id for source_id, grade in grades.items() if grade > 0}
    return None if not relevant else sum(item in relevant for item in ranked_ids[:k]) / len(relevant)


def reciprocal_rank(ranked_ids: list[str], relevance: set[str] | dict[str, int]) -> float | None:
    grades = _grades(relevance)
    if not any(grade > 0 for grade in grades.values()):
        return None
    return next((1 / index for index, item in enumerate(ranked_ids, 1) if grades.get(item, 0) > 0), 0.0)


def ndcg_at_k(ranked_ids: list[str], relevance: set[str] | dict[str, int], k: int) -> float | None:
    """Graded nDCG using ``2**grade - 1`` gains."""
    grades = _grades(relevance)
    if not any(grade > 0 for grade in grades.values()):
        return None
    dcg = sum((2 ** grades.get(item, 0) - 1) / math.log2(index + 1) for index, item in enumerate(ranked_ids[:k], 1))
    ideal = sum((2 ** grade - 1) / math.log2(index + 1) for index, grade in enumerate(sorted(grades.values(), reverse=True)[:k], 1))
    return dcg / ideal if ideal else None


def load_benchmark(path: Path | None = None) -> dict[str, Any]:
    with (path or DEFAULT_DATASET).open(encoding="utf-8") as handle:
        dataset = json.load(handle)
    if dataset.get("version") != DATASET_VERSION or not isinstance(dataset.get("cases"), list):
        raise ValueError("Unsupported or malformed research benchmark dataset")
    if len(dataset["cases"]) < 30:
        raise ValueError("Research benchmark requires at least 30 cases")
    return dataset


def _source(raw: dict[str, Any]) -> ResearchSource:
    """Expand compact fixture candidates into the production source model."""
    if "canonical_url" in raw:
        return ResearchSource.model_validate(raw)
    url = raw["url"]
    status = raw.get("status", "success")
    text = raw.get("text", raw.get("title", "")) if status == "success" else ""
    return ResearchSource(
        source_id=raw["id"], canonical_url=url, original_url=raw.get("original_url", url),
        page_title=raw.get("title", raw["id"]), domain=urlsplit(url).netloc,
        retrieval_timestamp="2026-01-01T00:00:00Z", content_type="text/html", extracted_text=text,
        content_hash=raw.get("content_hash", raw["id"] if text else ""), retrieval_status=status,
        evidence_basis="content_verified" if status == "success" else "metadata_only", search_rank=raw.get("rank"),
    )


def _mean(values: list[float | None]) -> float | None:
    usable = [value for value in values if value is not None]
    return round(sum(usable) / len(usable), 4) if usable else None


def _actual_retrieval(sources: list[ResearchSource]) -> str:
    outcomes = {source.retrieval_status for source in sources}
    if outcomes == {"success"}:
        return "success"
    if outcomes and outcomes <= {"failed", "error"}:
        return "failed"
    return "mixed"


def _evaluate_case(case: dict[str, Any], k: int, shared_distractors: list[dict[str, Any]]) -> dict[str, Any]:
    query = ResearchQuery.model_validate(case["query"])
    sources = [_source(source) for source in case["sources"]]
    if case.get("include_shared_distractors", True):
        sources.extend(_source(source) for source in shared_distractors)
    grades = {source_id: int(grade) for source_id, grade in case.get("relevance_grades", {}).items()}
    if not grades:
        grades = {source_id: 1 for source_id in case.get("relevant_source_ids", [])}
    ranked = rank_and_deduplicate_sources(sources, query)
    ids = [source.source_id for source in ranked]
    raw_urls = [normalize_url(source.canonical_url or source.original_url) for source in sources]
    duplicate_count = len(raw_urls) - len(set(raw_urls))
    raw_hashes = [source.content_hash for source in sources if source.content_hash]
    duplicate_content_hash_count = len(raw_hashes) - len(set(raw_hashes))
    duplicate_rate = duplicate_count / len(raw_urls) if raw_urls else None
    actual_retrieval = _actual_retrieval(sources)
    expected_retrieval = case.get("expected_retrieval", actual_retrieval)
    expected_versions = case.get("expected_versions", {})
    source_by_id = {source.source_id: source for source in ranked}
    version_results = [
        {"source_id": sid, "expected": expected,
         "actual": source_by_id[sid].version_status if sid in source_by_id else "not_returned",
         "matches": sid in source_by_id and source_by_id[sid].version_status == expected}
        for sid, expected in sorted(expected_versions.items())
    ]
    version_checks = [item["matches"] for item in version_results]
    content_checks = [item["matches"] for item in version_results if item["source_id"] in source_by_id and has_verified_content(source_by_id[item["source_id"]])]
    metadata_checks = [item["matches"] for item in version_results if item["source_id"] in source_by_id and not has_verified_content(source_by_id[item["source_id"]])]
    invalid_citation_accepted = boundary_violations = evidence_eligible = 0
    for source in ranked:
        if has_verified_content(source):
            evidence_eligible += 1
            continue
        if extract_evidence_excerpts(source, query):
            boundary_violations += 1
        try:
            CitationValidator.validate_citation(Citation(source_id=source.source_id, source_title=source.page_title, canonical_url=source.canonical_url, domain=source.domain, retrieval_date="2026-01-01", relevant_excerpt="invented"), source_by_id)
            invalid_citation_accepted += 1
        except CitationValidationError:
            pass
    candidate_grades = {source.source_id: grades.get(source.source_id, 0) for source in sources}
    grade_distribution = {
        str(grade): sum(value == grade for value in candidate_grades.values())
        for grade in sorted(set(candidate_grades.values()), reverse=True)
    }
    # This is a diagnostic ideal derived from labels, never a fixture-provided
    # expected implementation order. Equal grades deliberately have no
    # significance beyond a stable JSON representation.
    expected_ranking = [source_id for source_id, _ in sorted(candidate_grades.items(), key=lambda item: (-item[1], item[0]))]
    first_relevant_rank = next((index for index, source_id in enumerate(ids, 1) if grades.get(source_id, 0) > 0), None)
    return {
        "id": case["id"], "query": query.query, "candidate_count": len(sources), "returned_count": len(ids),
        "relevant_candidate_count": sum(grade > 0 for grade in grades.values()), "relevance_grade_distribution": grade_distribution,
        "expected_ranking_by_relevance": expected_ranking, "actual_ranking": [
            {"rank": index, "source_id": source.source_id, "relevance_grade": grades.get(source.source_id, 0)}
            for index, source in enumerate(ranked, 1)
        ], "first_relevant_rank": first_relevant_rank,
        "expected_retrieval": expected_retrieval, "actual_retrieval": actual_retrieval, "retrieval_status_matches": actual_retrieval == expected_retrieval,
        "retrieval_status_mismatch": None if actual_retrieval == expected_retrieval else {"expected": expected_retrieval, "actual": actual_retrieval},
        "ranked_source_ids": ids, "relevance_grades": dict(sorted(grades.items())),
        "precision_at_k": precision_at_k(ids, grades, k), "recall_at_k": recall_at_k(ids, grades, k), "reciprocal_rank": reciprocal_rank(ids, grades), "ndcg_at_k": ndcg_at_k(ids, grades, k),
        "raw_duplicate_url_count": duplicate_count, "raw_duplicate_content_hash_count": duplicate_content_hash_count,
        "deduplicated_candidate_count": len(ids),
        "duplicate_result_rate": round(duplicate_rate, 4) if duplicate_rate is not None else None,
        "successful_retrieval_count": sum(source.retrieval_status == "success" for source in sources), "failed_retrieval_count": sum(source.retrieval_status != "success" for source in sources), "content_evidence_eligible_count": evidence_eligible,
        "version_checks": version_checks, "version_classification_mismatches": [item for item in version_results if not item["matches"]],
        "content_version_checks": content_checks, "metadata_version_checks": metadata_checks,
        "invalid_citation_accepted": invalid_citation_accepted, "invalid_citation_attempts": len(ranked) - evidence_eligible, "evidence_boundary_violations": boundary_violations, "notes": case.get("notes", ""),
    }


def evaluate_benchmark(path: Path | None = None, case_ids: set[str] | None = None, k: int = 5) -> dict[str, Any]:
    """Evaluate version-controlled fixtures with no network or credentials."""
    if k < 1:
        raise ValueError("k must be positive")
    dataset = load_benchmark(path)
    known = {case["id"] for case in dataset["cases"]}
    unknown = (case_ids or set()) - known
    if unknown:
        raise ValueError(f"Unknown benchmark case(s): {', '.join(sorted(unknown))}")
    shared_distractors = dataset.get("shared_distractors", [])
    results = [_evaluate_case(case, k, shared_distractors) for case in dataset["cases"] if case_ids is None or case["id"] in case_ids]
    all_version = [check for result in results for check in result["version_checks"]]
    content_version = [check for result in results for check in result["content_version_checks"]]
    metadata_version = [check for result in results for check in result["metadata_version_checks"]]
    attempts, returned = sum(item["invalid_citation_attempts"] for item in results), sum(item["returned_count"] for item in results)
    definitions = {
        "precision_at_k": "relevant returned sources divided by min(K, returned result count); null when no result is returned", "recall_at_k": "labelled relevant discovery sources returned in top K divided by all labelled relevant discovery sources; null when none are labelled", "mrr": "mean reciprocal rank of first positively graded discovery source; null when no positive labels exist", "ndcg_at_k": "graded normalized discounted cumulative gain using gain 2^grade - 1; null when no positive labels exist", "duplicate_result_rate": "duplicate normalized URLs before deduplication divided by raw fixture candidates; null for empty candidate sets", "retrieval_status_accuracy": "cases whose expected success, failed, or mixed fixture status matches raw source retrieval statuses divided by evaluated cases", "content_evidence_eligibility_rate": "ranked sources with successful non-empty hashed content divided by ranked sources; null when none are returned", "invalid_citation_acceptance_rate": "invalid metadata-only citations accepted divided by attempted invalid citations; null when no attempts exist", "evidence_boundary_violation_count": "metadata-only sources that yielded document excerpts",
    }
    return {"dataset_version": dataset["version"], "configuration": {"k": k, "offline": True, "ranking": "existing deterministic rank_and_deduplicate_sources"}, "metric_definitions": definitions, "metrics": {
        "precision_at_k": _mean([item["precision_at_k"] for item in results]), "recall_at_k": _mean([item["recall_at_k"] for item in results]), "mrr": _mean([item["reciprocal_rank"] for item in results]), "ndcg_at_k": _mean([item["ndcg_at_k"] for item in results]), "duplicate_result_rate": _mean([item["duplicate_result_rate"] for item in results]), "retrieval_status_accuracy": round(sum(item["retrieval_status_matches"] for item in results) / len(results), 4) if results else None, "retrieval_status_mismatch_count": sum(not item["retrieval_status_matches"] for item in results), "successful_retrieval_count": sum(item["successful_retrieval_count"] for item in results), "failed_retrieval_count": sum(item["failed_retrieval_count"] for item in results), "content_evidence_eligibility_rate": round(sum(item["content_evidence_eligible_count"] for item in results) / returned, 4) if returned else None, "version_classification_accuracy": round(sum(all_version) / len(all_version), 4) if all_version else None, "content_verified_version_accuracy": round(sum(content_version) / len(content_version), 4) if content_version else None, "metadata_only_version_accuracy": round(sum(metadata_version) / len(metadata_version), 4) if metadata_version else None, "invalid_citation_acceptance_rate": round(sum(item["invalid_citation_accepted"] for item in results) / attempts, 4) if attempts else None, "evidence_boundary_violation_count": sum(item["evidence_boundary_violations"] for item in results),
    }, "case_count": len(results), "cases": results, "limitations": dataset.get("limitations", [])}


def compare_baseline(current: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """Return deltas only for matching dataset, configuration, and definitions."""
    for key in ("dataset_version", "configuration", "metric_definitions"):
        if current.get(key) != baseline.get(key):
            raise ValueError(f"Baseline {key.replace('_', ' ')} does not match")
    if "baseline_comparison" in baseline or not isinstance(baseline.get("metrics"), dict):
        raise ValueError("Baseline must be a canonical evaluation without baseline_comparison")
    return {name: None if value is None or baseline["metrics"].get(name) is None else round(value - baseline["metrics"][name], 4) for name, value in current["metrics"].items()}
