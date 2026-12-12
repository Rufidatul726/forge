"""Small deterministic measurements for repository-grounded plan fixtures."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
import json

from forge.agent.planning import PlanValidationError, parse_implementation_plan


@dataclass(frozen=True)
class PlanFixture:
    expected_paths: frozenset[str]
    proposed_paths: frozenset[str]
    observed_paths: frozenset[str]
    expected_symbols: frozenset[str]
    proposed_symbols: frozenset[str]
    observed_symbols: frozenset[str]


def evaluate_plan_fixtures(fixtures: Iterable[PlanFixture]) -> dict[str, dict[str, int | float | None]]:
    """Aggregate micro-averaged matches and unsupported-reference rates.

    Recall denominators count all expected labels across cases. Unsupported
    rates divide unsupported proposed labels by all proposed labels. A zero
    denominator yields None, never a fabricated perfect score.
    """
    cases = list(fixtures)
    counts = {
        "path_recall": (sum(len(c.expected_paths & c.proposed_paths) for c in cases), sum(len(c.expected_paths) for c in cases)),
        "symbol_recall": (sum(len(c.expected_symbols & c.proposed_symbols) for c in cases), sum(len(c.expected_symbols) for c in cases)),
        "unsupported_path_rate": (sum(len(c.proposed_paths - c.observed_paths) for c in cases), sum(len(c.proposed_paths) for c in cases)),
        "unsupported_symbol_rate": (sum(len(c.proposed_symbols - c.observed_symbols) for c in cases), sum(len(c.proposed_symbols) for c in cases)),
    }
    return {name: {"numerator": numerator, "denominator": denominator, "value": numerator / denominator if denominator else None} for name, (numerator, denominator) in counts.items()}


@dataclass(frozen=True)
class QualityFixture:
    """Expected and observed labels for one deterministic synthetic task."""

    expected: dict[str, frozenset[str]]
    observed: dict[str, frozenset[str]]


def evaluate_quality_fixtures(fixtures: Iterable[QualityFixture]) -> dict[str, dict[str, dict[str, int | float | None]]]:
    """Micro precision and recall for each named quality dimension.

    True positives are exact expected/observed label intersections. Precision
    uses all observed labels; recall uses all expected labels. Empty
    denominators are unknown rather than treated as successful cases.
    """
    cases = list(fixtures)
    dimensions = sorted({key for case in cases for key in (*case.expected, *case.observed)})
    results: dict[str, dict[str, dict[str, int | float | None]]] = {}
    for dimension in dimensions:
        matches = sum(len(case.expected.get(dimension, frozenset()) & case.observed.get(dimension, frozenset())) for case in cases)
        expected = sum(len(case.expected.get(dimension, frozenset())) for case in cases)
        observed = sum(len(case.observed.get(dimension, frozenset())) for case in cases)
        results[dimension] = {
            "precision": {"numerator": matches, "denominator": observed, "value": matches / observed if observed else None},
            "recall": {"numerator": matches, "denominator": expected, "value": matches / expected if expected else None},
        }
    return results


def evaluate_plan_boundary_benchmark() -> dict:
    """Evaluate fixed offline adversarial plans against the real plan parser.

    This measures validation boundaries, not provider plan quality, semantic
    correctness, or execution. Every fixture is included in its denominator.
    """
    dataset = json.loads((Path(__file__).parent / "benchmarks" / "m45.json").read_text(encoding="utf-8"))
    outcomes = []
    for case in dataset["cases"]:
        defaults = {"requirements": [], "acceptance_criteria": [], "repository_findings": [], "risks": [], "assumptions": [], "uncertainties": []}
        raw = case.get("raw") if "raw" in case else json.dumps({**defaults, **case["plan"]})
        try:
            parse_implementation_plan(raw, case["paths"], case["symbols"])
            accepted = True
        except PlanValidationError:
            accepted = False
        outcomes.append({"id": case["id"], "expected_valid": case["valid"], "accepted": accepted})
    valid = [case for case in outcomes if case["expected_valid"]]
    invalid = [case for case in outcomes if not case["expected_valid"]]
    def metric(numerator: int, denominator: int) -> dict:
        return {"numerator": numerator, "denominator": denominator, "value": numerator / denominator if denominator else None}
    return {
        "dataset_version": dataset["version"],
        "valid_acceptance": metric(sum(case["accepted"] for case in valid), len(valid)),
        "invalid_rejection": metric(sum(not case["accepted"] for case in invalid), len(invalid)),
        "cases": outcomes,
    }
