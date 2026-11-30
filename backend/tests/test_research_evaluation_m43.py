import json

import pytest
from typer.testing import CliRunner

from forge.cli import app
from forge.research.evaluation import _evaluate_case, compare_baseline, evaluate_benchmark, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank


def test_hand_verified_ranking_metrics():
    ranked, relevant = ["x", "good", "also-good"], {"good", "also-good"}
    assert precision_at_k(ranked, relevant, 2) == 0.5
    assert recall_at_k(ranked, relevant, 2) == 0.5
    assert reciprocal_rank(ranked, relevant) == 0.5
    assert ndcg_at_k(ranked, relevant, 3) == pytest.approx(0.6934, abs=0.0001)
    assert precision_at_k(["good"], {"good"}, 5) == 1.0
    assert precision_at_k([], {"good"}, 5) is None
    assert ndcg_at_k(["partial", "best"], {"partial": 1, "best": 2}, 2) == pytest.approx(0.7967, abs=0.0001)
    assert recall_at_k([], set(), 5) is None


def test_offline_benchmark_is_stable_and_keeps_failed_discovery():
    first = evaluate_benchmark()
    second = evaluate_benchmark()
    assert first == second
    assert first["case_count"] == 40
    failed = next(item for item in first["cases"] if item["id"] == "failed-retrieval")
    assert failed["ranked_source_ids"] == ["blocked"]
    assert failed["recall_at_k"] == 1.0
    assert first["metrics"]["invalid_citation_acceptance_rate"] == 0.0
    assert first["metrics"]["evidence_boundary_violation_count"] == 0
    assert first["metrics"]["retrieval_status_accuracy"] == 1.0
    assert first["metrics"]["failed_retrieval_count"] > 0
    assert next(item for item in first["cases"] if item["id"] == "empty-candidates")["precision_at_k"] is None
    adversarial = next(item for item in first["cases"] if item["id"] == "adversarial-keyword-meaning")
    assert adversarial["relevant_candidate_count"] == 1
    assert adversarial["first_relevant_rank"] == 2
    assert adversarial["relevance_grade_distribution"] == {"3": 1, "0": 2}
    assert adversarial["version_classification_mismatches"] == []


def test_subset_and_baseline_comparison_and_configuration_guard():
    result = evaluate_benchmark(case_ids={"duplicate-url"})
    assert result["case_count"] == 1
    assert result["metrics"]["duplicate_result_rate"] == pytest.approx(1 / 3, abs=0.0001)
    assert all(value == 0 for value in compare_baseline(result, result).values() if value is not None)
    changed = dict(result)
    changed["configuration"] = {"k": 1}
    with pytest.raises(ValueError, match="configuration"):
        compare_baseline(result, changed)
    changed = dict(result)
    changed["metric_definitions"] = {"different": "definition"}
    with pytest.raises(ValueError, match="metric definitions"):
        compare_baseline(result, changed)


def test_expected_retrieval_status_mismatch_is_reported():
    result = _evaluate_case({
        "id": "mismatch", "query": {"query": "example", "limit": 5}, "expected_retrieval": "failed",
        "sources": [{"id": "success", "url": "https://example.com/doc", "title": "example", "rank": 1}],
    }, 5, [])
    assert result["actual_retrieval"] == "success"
    assert result["retrieval_status_matches"] is False


def test_evaluation_cli_json_and_windows_safe_path(tmp_path):
    output = tmp_path / "evaluation.json"
    result = CliRunner().invoke(app, ["research", "evaluate", "--case", "duplicate-url", "--output", str(output)])
    assert result.exit_code == 0, result.output
    assert "offline" in result.output
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["case_count"] == 1
    assert "baseline_comparison" not in saved
    comparison = CliRunner().invoke(app, ["research", "evaluate", "--case", "duplicate-url", "--output", str(output), "--baseline", str(output)])
    assert comparison.exit_code == 0, comparison.output
    compared = json.loads(output.read_text(encoding="utf-8"))
    assert "baseline_comparison" in compared


def test_unknown_case_is_a_clean_cli_error():
    result = CliRunner().invoke(app, ["research", "evaluate", "--case", "not-a-case"])
    assert result.exit_code == 1
    assert "Unknown benchmark" in result.output
