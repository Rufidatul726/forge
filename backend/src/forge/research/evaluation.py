"""Offline, deterministic quality evaluation for the research subsystem.

The benchmark deliberately evaluates fixture discovery separately from fixture
retrieval.  A failed fetch can therefore never turn a relevant discovered URL
into a ranking false negative.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from forge.research.citations import CitationValidationError, CitationValidator, extract_evidence_excerpts
from forge.research.models import Citation, ResearchQuery, ResearchSource
from forge.research.ranking import normalize_url, rank_and_deduplicate_sources

DATASET_VERSION = "m4.3.0"
DEFAULT_DATASET = Path(__file__).with_name("benchmarks") / "m43.json"


def precision_at_k(ranked_ids: list[str], relevant: set[str], k: int) -> float:
    """Relevant results among the first k slots (missing slots count as misses)."""
    return sum(item in relevant for item in ranked_ids[:k]) / k


def recall_at_k(ranked_ids: list[str], relevant: set[str], k: int) -> float | None:
    """Relevant discovered results / known relevant results; None when no labels exist."""
    return None if not relevant else sum(item in relevant for item in ranked_ids[:k]) / len(relevant)


def reciprocal_rank(ranked_ids: list[str], relevant: set[str]) -> float | None:
    if not relevant:
        return None
    return next((1 / index for index, item in enumerate(ranked_ids, 1) if item in relevant), 0.0)


def ndcg_at_k(ranked_ids: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    dcg = sum((1 / math.log2(index + 1)) for index, item in enumerate(ranked_ids[:k], 1) if item in relevant)
    ideal = sum(1 / math.log2(index + 1) for index in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal else None


def load_benchmark(path: Path | None = None) -> dict[str, Any]:
    with (path or DEFAULT_DATASET).open(encoding="utf-8") as handle:
        dataset = json.load(handle)
    if dataset.get("version") != DATASET_VERSION or not isinstance(dataset.get("cases"), list):
        raise ValueError("Unsupported or malformed research benchmark dataset")
    return dataset


def _source(raw: dict[str, Any]) -> ResearchSource:
    return ResearchSource.model_validate(raw)


def _mean(values: list[float | None]) -> float | None:
    usable = [value for value in values if value is not None]
    return round(sum(usable) / len(usable), 4) if usable else None


def _evaluate_case(case: dict[str, Any], k: int) -> dict[str, Any]:
    query = ResearchQuery.model_validate(case["query"])
    sources = [_source(source) for source in case["sources"]]
    discovered_relevant = set(case.get("relevant_source_ids", []))
    # Rank only the fixture result list.  This is not live provider search.
    ranked = rank_and_deduplicate_sources(sources, query)
    ids = [source.source_id for source in ranked]
    raw_urls = [normalize_url(source.canonical_url or source.original_url) for source in sources]
    duplicate_rate = (len(raw_urls) - len(set(raw_urls))) / len(raw_urls) if raw_urls else 0.0

    expected_versions = case.get("expected_versions", {})
    version_checks = [
        ranked_source.version_status == expected
        for ranked_source in ranked
        for source_id, expected in expected_versions.items()
        if ranked_source.source_id == source_id
    ]
    content_checks = [
        ranked_source.version_status == expected
        for ranked_source in ranked
        for source_id, expected in expected_versions.items()
        if ranked_source.source_id == source_id and ranked_source.evidence_basis == "content_verified"
    ]
    metadata_checks = [
        ranked_source.version_status == expected
        for ranked_source in ranked
        for source_id, expected in expected_versions.items()
        if ranked_source.source_id == source_id and ranked_source.evidence_basis == "metadata_only"
    ]

    invalid_citation_accepted = 0
    boundary_violations = 0
    sources_by_id = {source.source_id: source for source in ranked}
    for source in ranked:
        if source.evidence_basis == "metadata_only":
            if extract_evidence_excerpts(source, query):
                boundary_violations += 1
            try:
                CitationValidator.validate_citation(Citation(source_id=source.source_id, source_title=source.page_title, canonical_url=source.canonical_url, domain=source.domain, retrieval_date="2026-01-01", relevant_excerpt="invented"), sources_by_id)
                invalid_citation_accepted += 1
            except CitationValidationError:
                pass
    return {
        "id": case["id"], "query": query.query, "expected_retrieval": case.get("expected_retrieval", "mixed"),
        "ranked_source_ids": ids, "relevant_source_ids": sorted(discovered_relevant),
        "precision_at_k": precision_at_k(ids, discovered_relevant, k),
        "recall_at_k": recall_at_k(ids, discovered_relevant, k), "reciprocal_rank": reciprocal_rank(ids, discovered_relevant),
        "ndcg_at_k": ndcg_at_k(ids, discovered_relevant, k), "duplicate_result_rate": round(duplicate_rate, 4),
        "version_checks": version_checks, "content_version_checks": content_checks, "metadata_version_checks": metadata_checks,
        "invalid_citation_accepted": invalid_citation_accepted, "evidence_boundary_violations": boundary_violations,
        "invalid_citation_attempts": sum(source.evidence_basis == "metadata_only" for source in ranked),
        "notes": case.get("notes", ""),
    }


def evaluate_benchmark(path: Path | None = None, case_ids: set[str] | None = None, k: int = 5) -> dict[str, Any]:
    """Evaluate version-controlled fixtures with no network or credential use."""
    if k < 1:
        raise ValueError("k must be positive")
    dataset = load_benchmark(path)
    cases = [case for case in dataset["cases"] if case_ids is None or case["id"] in case_ids]
    unknown = (case_ids or set()) - {case["id"] for case in dataset["cases"]}
    if unknown:
        raise ValueError(f"Unknown benchmark case(s): {', '.join(sorted(unknown))}")
    results = [_evaluate_case(case, k) for case in cases]
    all_version = [item for result in results for item in result["version_checks"]]
    content_version = [item for result in results for item in result["content_version_checks"]]
    metadata_version = [item for result in results for item in result["metadata_version_checks"]]
    return {
        "dataset_version": dataset["version"], "configuration": {"k": k, "offline": True, "ranking": "existing deterministic rank_and_deduplicate_sources"},
        "metric_definitions": {
            "precision_at_k": "relevant returned sources divided by K; unfilled slots are misses", "recall_at_k": "relevant returned sources divided by labelled relevant sources", "mrr": "mean reciprocal rank of first labelled relevant source", "ndcg_at_k": "binary relevance discounted cumulative gain normalized by ideal gain", "duplicate_result_rate": "duplicate normalized canonical URLs before deduplication divided by fixture results", "invalid_citation_acceptance_rate": "invalid metadata-only citations accepted divided by attempted invalid citations", "evidence_boundary_violation_count": "metadata-only sources producing document excerpts"},
        "metrics": {"precision_at_k": _mean([item["precision_at_k"] for item in results]), "recall_at_k": _mean([item["recall_at_k"] for item in results]), "mrr": _mean([item["reciprocal_rank"] for item in results]), "ndcg_at_k": _mean([item["ndcg_at_k"] for item in results]), "duplicate_result_rate": _mean([item["duplicate_result_rate"] for item in results]) or 0.0, "version_classification_accuracy": round(sum(all_version) / len(all_version), 4) if all_version else None, "content_verified_version_accuracy": round(sum(content_version) / len(content_version), 4) if content_version else None, "metadata_only_version_accuracy": round(sum(metadata_version) / len(metadata_version), 4) if metadata_version else None, "invalid_citation_acceptance_rate": (round(sum(item["invalid_citation_accepted"] for item in results) / sum(item["invalid_citation_attempts"] for item in results), 4) if sum(item["invalid_citation_attempts"] for item in results) else None), "evidence_boundary_violation_count": sum(item["evidence_boundary_violations"] for item in results)},
        "case_count": len(results), "cases": results, "limitations": dataset.get("limitations", []),
    }


def compare_baseline(current: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """Return deterministic metric deltas; datasets/configurations must agree."""
    if current["dataset_version"] != baseline.get("dataset_version") or current["configuration"] != baseline.get("configuration"):
        raise ValueError("Baseline dataset version or configuration does not match")
    return {name: (None if value is None or baseline["metrics"].get(name) is None else round(value - baseline["metrics"][name], 4)) for name, value in current["metrics"].items()}
