"""Build factual planned-run summaries from recorded tool results."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from forge.agent.verification import classify_command_failure

if TYPE_CHECKING:
    from forge.agent.service import AgentTaskResult


def planned_run_report(result: AgentTaskResult) -> dict[str, Any]:
    if result.plan_execution is None:
        raise ValueError("A planned run is required")
    modified = sorted({path for outcome in result.tool_outcomes if outcome.name == "write_file" and outcome.ok and outcome.write_changed is True for path in outcome.observed_paths})
    unchanged = sorted({path for outcome in result.tool_outcomes if outcome.name == "write_file" and outcome.ok and outcome.write_changed is False for path in outcome.observed_paths})
    commands = []
    for outcome in result.tool_outcomes:
        if outcome.name != "run_command":
            continue
        hint = classify_command_failure(outcome.command_status, outcome.result)
        commands.append({
            "argv": outcome.command_argv,
            "cwd": outcome.command_cwd,
            "status": outcome.command_status or "not_started",
            "exit_code": outcome.command_exit_code,
            "output_truncated": outcome.command_output_truncated,
            "failure_hint": hint.model_dump() if hint else None,
        })
    planned_checks = [
        {"step_id": step.id, "description": check}
        for step in result.plan_execution.plan.steps for check in step.verification
    ]
    return {
        "modified_files": modified,
        "unchanged_files": unchanged,
        "steps": [{"id": step.step_id, "state": step.state.value} for step in result.plan_execution.steps],
        "commands": commands,
        "planned_checks_unconfirmed": planned_checks,
        "recovery_limit_reached": result.recovery_limit_reached,
        "risks": result.plan_execution.plan.risks,
        "assumptions": result.plan_execution.plan.assumptions,
        "uncertainties": result.plan_execution.plan.uncertainties,
        "note": "Step completion records file operations, not semantic completion. Commands are not automatically matched to planned checks.",
    }
