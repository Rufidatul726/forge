"""Deterministic failure taxonomy for M5 live coding reports.

Classifies every unsuccessful attempt from evidence already in the report
(authoritative outcome, plan, commands, stop reason, claims) and the dataset
case. It never reruns a provider, a command or a verifier, and it never
changes a score: ``reference_mismatch_with_passing_checks`` marks attempts whose trusted
checks and scope passed but whose code differs from the reference solution,
for human review; they remain failures in every metric. On datasets with
hidden behavioural checks (m5-coding-3) a reference mismatch is not a failure
and is not labelled; ``hidden_behaviour_failure`` names the failing check ids
and categories instead.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from forge.agent.coding_benchmark import _load_dataset_for_version

CATEGORIES = (
    "provider_failure",
    "requirement_misunderstanding",
    "incorrect_or_incomplete_planning",
    "missing_implementation",
    "unnecessary_clarification",
    "incorrect_file_selection_or_scope",
    "test_execution_and_repair_failure",
    "verification_recovery_failure",
    "false_completion_claim",
    "reference_mismatch_with_passing_checks",
    "hidden_behaviour_failure",
    "degenerate_generation",
)

# Where in Forge's pipeline each category is decided.
STAGES = {
    "provider_failure": "provider",
    "requirement_misunderstanding": "clarification_decision",
    "unnecessary_clarification": "clarification_decision",
    "incorrect_or_incomplete_planning": "planning",
    "missing_implementation": "execution",
    "incorrect_file_selection_or_scope": "planning_or_execution",
    "test_execution_and_repair_failure": "execution",
    "verification_recovery_failure": "execution",
    "false_completion_claim": "completion_reporting",
    "reference_mismatch_with_passing_checks": "scoring",
    "hidden_behaviour_failure": "execution",
    "degenerate_generation": "model_output",
}

_PROVIDER_STOPS = {"provider_failed", "budget_exhausted"}
_RECOVERY_STOPS = {"verification_failed", "repeated_failed_check", "recovery_limit"}


def _authoritative_outcomes(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    independent = report.get("independent_snapshot_verification")
    if isinstance(independent, dict) and independent.get("outcomes"):
        return {item["task_id"]: item for item in independent["outcomes"]}
    return {item["task_id"]: item for item in report.get("outcomes", [])}


def classify_attempt(case: dict[str, Any], attempt: dict[str, Any], outcome: dict[str, Any] | None) -> dict[str, Any]:
    """Return the categories and evidence for one attempt (empty when successful)."""
    successful = bool(outcome and outcome.get("successful"))
    result: dict[str, Any] = {"task_id": case["id"], "successful": successful, "categories": [], "evidence": []}

    def add(category: str, evidence: str) -> None:
        if category not in result["categories"]:
            result["categories"].append(category)
        result["evidence"].append(f"{category}: {evidence}")

    stop = attempt.get("stop_reason")
    if stop in _PROVIDER_STOPS:
        add("provider_failure", f"stop_reason={stop}; {attempt.get('failure') or ''}".strip())
        result["stages"] = ["provider"]
        return result
    if stop == "generation_aborted":
        # The model's own failure on this task (e.g. a repetition loop the
        # provider aborted), scored like any failed attempt; not an outage.
        add("degenerate_generation", f"stop_reason={stop}; {attempt.get('failure') or ''}".strip())
        result["stages"] = ["model_output"]
        return result
    if successful:
        result["stages"] = []
        return result

    expected = case.get("expected_files", {})
    initial = case["files"]
    # Expected files that must differ from the fixture; an expected file
    # identical to its initial content only states that it must not change.
    required = sorted(path for path, content in expected.items() if content != initial.get(path))
    underspecified = not expected and not case.get("allowed_modifications")
    asked = attempt.get("clarification_requested") is True
    planned = set(attempt.get("planned_paths") or [])
    final = attempt.get("final_files") or {}
    changed = set(attempt.get("changed_paths") or [])

    if stop == "planning_failed":
        add("incorrect_or_incomplete_planning", f"no valid plan: {(attempt.get('failure') or '')[:300]}")
    if asked and not underspecified:
        add("unnecessary_clarification", f"asked on an implementable task: {(attempt.get('clarification_question') or '')[:300]}")
    if underspecified and not asked:
        add("requirement_misunderstanding", "proceeded on an underspecified request instead of asking" + (f"; changed {sorted(changed)}" if changed else ""))
    if not asked and stop != "planning_failed" and expected:
        unplanned = sorted(set(required) - planned)
        if unplanned:
            add("incorrect_or_incomplete_planning", f"plan omits required file(s) {unplanned}")
        forbidden_planned = sorted(planned & set(case.get("forbidden_modifications", [])))
        if forbidden_planned:
            add("incorrect_or_incomplete_planning", f"plan writes forbidden file(s) {forbidden_planned}")
        untouched = sorted(path for path in required if final.get(path, initial.get(path)) == initial.get(path))
        if untouched:
            add("missing_implementation", f"required file(s) unchanged: {untouched}")
    if outcome is not None and not outcome.get("scope_compliant", True):
        add("incorrect_file_selection_or_scope", f"unnecessary={outcome.get('unnecessary_files')}, forbidden={outcome.get('forbidden_files')}")
    commands = attempt.get("commands") or []
    if not asked and stop != "planning_failed":
        required_ids = {f"acceptance-{index + 1}" for index in range(len(case.get("acceptance_commands", [])))}
        required_ids |= {f"regression-{index + 1}" for index in range(len(case.get("regression_commands", [])))}
        ran = {item.get("command_id") for item in commands if item.get("status") in {"passed", "failed", "timed_out"}}
        missing = sorted(required_ids - ran)
        if missing:
            add("test_execution_and_repair_failure", f"trusted check(s) not run by the agent: {missing}")
        if outcome is not None and not (outcome.get("acceptance_passed") and outcome.get("regression_passed")):
            add("test_execution_and_repair_failure", "trusted checks fail on the final snapshot")
    failed_in_run = any(item.get("status") in {"failed", "timed_out"} for item in commands)
    if stop in _RECOVERY_STOPS or (failed_in_run and not successful and not asked):
        add("verification_recovery_failure", f"stop_reason={stop}; a check failed during the run: {failed_in_run}")
    if attempt.get("completion_claim"):
        add("false_completion_claim", f"completion claimed (Forge outcome: {attempt.get('completion_status') or 'not recorded'})")
    behaviour = outcome.get("behaviour_status") if outcome is not None else None
    if behaviour == "failed":
        # m5-coding-3: only check ids and categories, never hidden contents.
        failing = [f"{check['id']} ({check['category']})" for check in outcome.get("hidden_checks", []) if check["scored"] and check["status"] != "passed"]
        add("hidden_behaviour_failure", f"scored hidden checks not passed: {failing}")
    if (
        behaviour is None and outcome is not None and expected and not outcome.get("change_correct")
        and outcome.get("acceptance_passed") and outcome.get("regression_passed") and outcome.get("scope_compliant")
        and all(final.get(path, initial.get(path)) != initial.get(path) for path in required)
    ):
        add("reference_mismatch_with_passing_checks", "trusted checks and scope pass; code differs from the reference solution (review for behavioural equivalence)")
    result["stages"] = sorted({STAGES[category] for category in result["categories"]})
    return result


def analyze_coding_report(report: dict[str, Any]) -> dict[str, Any]:
    if report.get("report_type") != "live_planned_agent_evaluation":
        raise ValueError("Failure analysis requires a live planned-agent evaluation report")
    dataset = _load_dataset_for_version(report["dataset_version"])
    if dataset["version"] != report["dataset_version"]:
        raise ValueError("Benchmark version mismatch")
    cases = {case["id"]: case for case in dataset["cases"]}
    outcomes = _authoritative_outcomes(report)
    tasks = [classify_attempt(cases[attempt["task_id"]], attempt, outcomes.get(attempt["task_id"])) for attempt in report.get("attempts", [])]
    counts = Counter(category for task in tasks for category in task["categories"])
    return {
        "label": f"{report.get('provider')}/{report.get('model')}@{(report.get('forge_commit') or '')[:7]}"
                 + (" (dirty)" if report.get("forge_tree_dirty") else ""),
        "run_id": report.get("run_id"),
        "evaluation_basis": report.get("evaluation_basis"),
        "successful": sorted(task["task_id"] for task in tasks if task["successful"]),
        "provider_failures": sorted(task["task_id"] for task in tasks if "provider_failure" in task["categories"]),
        # Coding failures exclude attempts that never reached the model's work.
        "coding_failures": sorted(task["task_id"] for task in tasks if not task["successful"] and "provider_failure" not in task["categories"]),
        "category_counts": {category: counts.get(category, 0) for category in CATEGORIES},
        "tasks": tasks,
    }


def compare_failure_analyses(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-task outcome matrix and category counts across several reports."""
    analyses = [analyze_coding_report(report) for report in reports]
    task_ids = list(dict.fromkeys(task["task_id"] for analysis in analyses for task in analysis["tasks"]))
    matrix = {}
    for task_id in task_ids:
        row = []
        for analysis in analyses:
            task = next((item for item in analysis["tasks"] if item["task_id"] == task_id), None)
            row.append(None if task is None else "success" if task["successful"] else "provider_failure" if "provider_failure" in task["categories"] else "failure")
        matrix[task_id] = row
    return {
        "reports": [{key: analysis[key] for key in ("label", "run_id", "evaluation_basis", "successful", "provider_failures", "coding_failures", "category_counts")} for analysis in analyses],
        "per_task": matrix,
        "analyses": analyses,
    }


def render_failure_comparison(comparison: dict[str, Any]) -> str:
    reports = comparison["reports"]
    lines = ["Columns: " + "; ".join(f"[{index + 1}] {item['label']} {item['run_id'] or ''}".rstrip() for index, item in enumerate(reports))]
    symbol = {"success": "ok", "failure": "FAIL", "provider_failure": "PROV", None: "-"}
    for task_id, row in comparison["per_task"].items():
        lines.append(f"{task_id:30} " + " ".join(f"{symbol[item]:>5}" for item in row))
    lines.append("")
    lines.append("Successes: " + " ".join(f"{len(item['successful'])}" for item in reports)
                 + " | provider failures: " + " ".join(f"{len(item['provider_failures'])}" for item in reports))
    for category in CATEGORIES:
        lines.append(f"{category:40} " + " ".join(f"{item['category_counts'][category]:>3}" for item in reports))
    return "\n".join(lines)
