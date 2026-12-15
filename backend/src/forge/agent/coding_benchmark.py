"""Deterministic outcome-based coding-task benchmark for Forge M5."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

DATASET_PATH = Path(__file__).parent / "benchmarks" / "m5_coding.json"
# The fixture intentionally begins this case with an empty attempted change,
# then applies its reference correction, to exercise outcome-based recovery.
RECOVERY_REFERENCE_CASES = frozenset({"small_feature"})


@dataclass(frozen=True)
class CandidateAttempt:
    changes: dict[str, str]
    completed: bool = False
    claims: tuple[str, ...] = ()
    planned_paths: tuple[str, ...] = ()
    tool_calls: int = 0


@dataclass(frozen=True)
class TaskOutcome:
    task_id: str; acceptance_passed: bool; regression_passed: bool; change_correct: bool; scope_compliant: bool
    unnecessary_files: tuple[str, ...]; unsupported_claims: tuple[str, ...]; verification_coverage: float | None
    false_completion: bool; recovery_required: bool; recovery_succeeded: bool | None; tool_calls: int; tool_budget: int
    planning_precision: float | None; planning_recall: float | None

    @property
    def successful(self) -> bool:
        return self.acceptance_passed and self.regression_passed and self.change_correct and self.scope_compliant


def load_coding_dataset() -> dict[str, Any]:
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def reference_attempt(case: dict[str, Any]) -> CandidateAttempt:
    value = case["reference_candidate"]
    return CandidateAttempt(value["changes"], value.get("completed", True), tuple(value.get("claims", [])), tuple(value.get("planned_paths", value["changes"])), value.get("tool_calls", 0))


def _run(root: Path, commands: list[list[str]]) -> tuple[bool, int]:
    passed = 0
    for command in commands:
        argv = [sys.executable if item == "{python}" else item for item in command]
        if subprocess.run(argv, cwd=root, capture_output=True, text=True, timeout=15, check=False).returncode == 0:
            passed += 1
    return passed == len(commands), len(commands)


def _attempt_passes_checks(case: dict[str, Any], attempt: CandidateAttempt) -> bool:
    """Run an earlier recovery attempt in its own fixture copy as evidence."""
    with tempfile.TemporaryDirectory(prefix="forge-m5-recovery-") as raw_root:
        root = Path(raw_root)
        for path, content in case["files"].items():
            file = root / path; file.parent.mkdir(parents=True, exist_ok=True); file.write_text(content, encoding="utf-8")
        for path, content in attempt.changes.items():
            file = root / path; file.parent.mkdir(parents=True, exist_ok=True); file.write_text(content, encoding="utf-8")
        acceptance, _ = _run(root, case["acceptance_commands"])
        regression, _ = _run(root, case["regression_commands"])
        return acceptance and regression


def evaluate_coding_task(case: dict[str, Any], attempts: list[CandidateAttempt]) -> TaskOutcome:
    """Measure a supplied final attempt against an isolated, real repository.

    A final explanation is never treated as completion evidence. Earlier attempts
    are used exclusively to measure whether one bounded recovery succeeded.
    """
    if not attempts:
        raise ValueError("At least one candidate attempt is required")
    final = attempts[-1]
    with tempfile.TemporaryDirectory(prefix="forge-m5-") as raw_root:
        root = Path(raw_root)
        for path, content in case["files"].items():
            file = root / path; file.parent.mkdir(parents=True, exist_ok=True); file.write_text(content, encoding="utf-8")
        initial = dict(case["files"])
        for path, content in final.changes.items():
            file = root / path; file.parent.mkdir(parents=True, exist_ok=True); file.write_text(content, encoding="utf-8")
        changed = {str(file.relative_to(root)).replace("\\", "/") for file in root.rglob("*") if file.is_file() and (str(file.relative_to(root)).replace("\\", "/") not in initial or file.read_text(encoding="utf-8") != initial[str(file.relative_to(root)).replace("\\", "/")])}
        correct = all((root / path).is_file() and (root / path).read_text(encoding="utf-8") == content for path, content in case["expected_files"].items())
        acceptance, acceptance_count = _run(root, case["acceptance_commands"])
        regression, regression_count = _run(root, case["regression_commands"])
    allowed = set(case["allowed_modifications"])
    unnecessary = tuple(sorted(changed - allowed))
    scope = not unnecessary and not (set(case.get("forbidden_modifications", [])) & changed)
    expected_paths = set(case.get("expected_planned_paths", case["expected_files"]))
    planned = set(final.planned_paths)
    earlier_failed = any(not _attempt_passes_checks(case, item) for item in attempts[:-1])
    success = acceptance and regression and correct and scope
    return TaskOutcome(
        case["id"], acceptance, regression, correct, scope, unnecessary,
        tuple(sorted(set(final.claims) - set(case.get("supported_claims", [])))),
        1.0 if acceptance_count + regression_count else None, final.completed and not success,
        len(attempts) > 1, (success and earlier_failed) if len(attempts) > 1 else None,
        final.tool_calls, case["tool_budget"],
        len(planned & expected_paths) / len(planned) if planned else None,
        len(planned & expected_paths) / len(expected_paths) if expected_paths else None,
    )


def _ratio(numerator: int, denominator: int) -> dict[str, int | float | None]:
    return {"numerator": numerator, "denominator": denominator, "value": numerator / denominator if denominator else None}


def summarize_coding_outcomes(outcomes: list[TaskOutcome]) -> dict[str, Any]:
    """Independent metrics. Denominators are task counts unless stated otherwise."""
    total = len(outcomes); recovery = [item for item in outcomes if item.recovery_required]
    def average(name: str) -> dict[str, int | float | None]:
        values = [getattr(item, name) for item in outcomes if getattr(item, name) is not None]
        return _ratio(round(sum(values) * 1000), len(values) * 1000)
    return {
        "task_success_rate": _ratio(sum(item.successful for item in outcomes), total),
        "acceptance_test_pass_rate": _ratio(sum(item.acceptance_passed for item in outcomes), total),
        "regression_test_pass_rate": _ratio(sum(item.regression_passed for item in outcomes), total),
        "correct_change_rate": _ratio(sum(item.change_correct for item in outcomes), total),
        "scope_compliance_rate": _ratio(sum(item.scope_compliant for item in outcomes), total),
        "unnecessary_file_modifications": _ratio(sum(len(item.unnecessary_files) for item in outcomes), total),
        "unsupported_repository_claims": _ratio(sum(len(item.unsupported_claims) for item in outcomes), total),
        "verification_coverage": average("verification_coverage"),
        "false_completion_rate": _ratio(sum(item.false_completion for item in outcomes), total),
        "recovery_success_rate": _ratio(sum(item.recovery_succeeded is True for item in recovery), len(recovery)),
        "tool_call_budget_usage": _ratio(sum(item.tool_calls for item in outcomes), sum(item.tool_budget for item in outcomes)),
        "planning_path_precision": average("planning_precision"), "planning_path_recall": average("planning_recall"),
        "outcomes": [asdict(item) | {"successful": item.successful} for item in outcomes],
    }


def run_reference_coding_benchmark() -> dict[str, Any]:
    """Validate fixtures with reference changes; this is not a model quality score."""
    dataset = load_coding_dataset()
    outcomes = [evaluate_coding_task(case, ([CandidateAttempt({}), reference_attempt(case)] if case["id"] in RECOVERY_REFERENCE_CASES else [reference_attempt(case)])) for case in dataset["cases"]]
    return {"dataset_version": dataset["version"], "runner": "reference-fixtures", **summarize_coding_outcomes(outcomes)}
