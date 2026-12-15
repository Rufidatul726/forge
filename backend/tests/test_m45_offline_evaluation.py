import pytest
import asyncio

from forge.agent.evaluation import PlanFixture, QualityFixture, evaluate_plan_boundary_benchmark, evaluate_plan_fixtures, evaluate_quality_fixtures
from forge.agent.planning import ImplementationPlan, PlanExecution, PlanStep, PlanValidationError


def test_versioned_offline_benchmark_exercises_real_plan_parser():
    result = evaluate_plan_boundary_benchmark()
    assert result == evaluate_plan_boundary_benchmark()
    assert result["dataset_version"] == "m45-plan-boundary-2"
    assert result["valid_acceptance"] == {"numerator": 2, "denominator": 2, "value": 1.0}
    assert result["invalid_rejection"] == {"numerator": 9, "denominator": 9, "value": 1.0}


def test_plan_boundary_benchmark_is_available_offline_in_cli():
    from typer.testing import CliRunner
    from forge.cli import app

    result = CliRunner().invoke(app, ["evaluate-planning"])
    assert result.exit_code == 0, result.output
    assert '"m45-plan-boundary-2"' in result.output


def test_offline_metrics_include_positive_negative_and_adversarial_cases():
    fixture = PlanFixture
    cases = [
        fixture(frozenset({"app.py"}), frozenset({"app.py"}), frozenset({"app.py"}), frozenset({"run"}), frozenset({"run"}), frozenset({"run"})),
        fixture(frozenset({"test_app.py"}), frozenset(), frozenset({"test_app.py"}), frozenset(), frozenset(), frozenset()),
        fixture(frozenset({"app.py"}), frozenset({"fake.py"}), frozenset({"app.py"}), frozenset({"run"}), frozenset({"fake"}), frozenset({"run"})),
    ]
    result = evaluate_plan_fixtures(cases)
    assert result == evaluate_plan_fixtures(cases)
    assert result["path_recall"] == {"numerator": 1, "denominator": 3, "value": 1 / 3}
    assert result["symbol_recall"] == {"numerator": 1, "denominator": 2, "value": 0.5}
    assert result["unsupported_path_rate"] == {"numerator": 1, "denominator": 2, "value": 0.5}
    assert result["unsupported_symbol_rate"] == {"numerator": 1, "denominator": 2, "value": 0.5}
    assert evaluate_plan_fixtures([])["path_recall"]["value"] is None


def test_plan_revision_requires_approval_and_preserves_completed_steps():
    initial = ImplementationPlan(task_summary="Fix", steps=[PlanStep(id="step-1", summary="Edit", paths=["app.py"])])
    execution = PlanExecution.start(initial)
    execution.record_write(initial.steps[0], "app.py", ok=True, result="updated")
    candidate = initial.model_copy(update={"steps": [*initial.steps, PlanStep(id="step-2", summary="Correct", paths=["app.py"], depends_on=["step-1"])]})
    assert not execution.revise(candidate, observed_paths=["app.py"], observed_symbols=[], approve=lambda _: False)
    assert len(execution.steps) == 1
    assert execution.revise(candidate, observed_paths=["app.py"], observed_symbols=[], approve=lambda _: True)
    assert execution.steps[0].state.value == "completed"
    assert execution.step_for_write("app.py")[0].id == "step-2"
    with pytest.raises(PlanValidationError, match="limit"):
        execution.revise(candidate, observed_paths=["app.py"], observed_symbols=[], approve=lambda _: True)


def test_revision_rejects_rewriting_history_or_unobserved_paths():
    initial = ImplementationPlan(task_summary="Fix", steps=[PlanStep(id="step-1", summary="Edit", paths=["app.py"])])
    execution = PlanExecution.start(initial)
    altered = initial.model_copy(update={"steps": [PlanStep(id="step-1", summary="Other", paths=["app.py"]), PlanStep(id="step-2", summary="Edit", paths=["app.py"])]})
    with pytest.raises(PlanValidationError, match="preserve"):
        execution.revise(altered, observed_paths=["app.py"], observed_symbols=[], approve=lambda _: True)
    unsupported = initial.model_copy(update={"steps": [*initial.steps, PlanStep(id="step-2", summary="Edit", paths=["invented.py"])]})
    with pytest.raises(PlanValidationError, match="not present"):
        execution.revise(unsupported, observed_paths=["app.py"], observed_symbols=[], approve=lambda _: True)


def test_approved_correction_and_reverification_use_existing_boundaries(tmp_path):
    from forge.agent import AgentService, AgentTaskRequest
    from forge.execution.commands import CommandResult
    from forge.providers.models import ChatMessage, GenerationResult, ToolCall

    (tmp_path / "app.py").write_text("before\n", encoding="utf-8")
    plan = ImplementationPlan(task_summary="Fix", steps=[PlanStep(id="step-1", summary="Edit", paths=["app.py"])])
    revised = plan.model_copy(update={"steps": [*plan.steps, PlanStep(id="step-2", summary="Correct after failure", paths=["app.py"], depends_on=["step-1"])]})

    class Runner:
        def __init__(self):
            self.count = 0

        async def run(self, argv, *, approve, cwd, timeout_seconds):
            assert approve(object()) is True
            self.count += 1
            return CommandResult(executable="pytest", working_directory=".", exit_code=1 if self.count == 1 else 0, stdout="check", stderr="", stdout_truncated=False, stderr_truncated=False, timed_out=False, duration_ms=1)

    class Provider:
        def __init__(self):
            self.count = 0

        async def generate(self, request):
            self.count += 1
            calls = {
                1: ToolCall(name="write_file", arguments={"path": "app.py", "content": "first\n"}),
                2: ToolCall(name="run_command", arguments={"argv": ["pytest"]}),
                3: ToolCall(name="revise_plan", arguments={"plan_json": revised.model_dump_json()}),
                4: ToolCall(name="write_file", arguments={"path": "app.py", "content": "corrected\n"}),
                5: ToolCall(name="run_command", arguments={"argv": ["pytest"]}),
            }
            if self.count in calls:
                return GenerationResult(model=request.model, tool_calls=[calls[self.count]])
            return GenerationResult(model=request.model, content="Finished.")

    write_approvals, command_approvals, revision_approvals = [], [], []
    service = AgentService(tmp_path, Provider(), command_runner=Runner())
    task_id = "0123456789abcdef0123456789abcdef"
    result = asyncio.run(service.run_autonomous(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Fix app.py")], context_paths=["app.py"], session_id=task_id),
        approve_write=lambda proposal: write_approvals.append(proposal) or True,
        approve_command=lambda proposal: command_approvals.append(proposal) or True,
        approved_plan=plan,
        approve_revision=lambda proposal: revision_approvals.append(proposal) or True,
    ))
    assert len(write_approvals) == 2 and len(command_approvals) == 2 and len(revision_approvals) == 1
    assert [outcome.command_exit_code for outcome in result.tool_outcomes if outcome.name == "run_command"] == [1, 0]
    assert result.plan_execution.revision_count == 1
    assert [step.state.value for step in result.plan_execution.steps] == ["completed", "completed"]
    actual = {
        "step_states": frozenset(f"{step.step_id}:{step.state.value}" for step in result.plan_execution.steps),
        "commands": frozenset(outcome.command_status for outcome in result.tool_outcomes if outcome.name == "run_command"),
        "tools": frozenset(outcome.name for outcome in result.tool_outcomes),
        "approvals": frozenset({"write"} if len(write_approvals) == 2 else set()) | frozenset({"command"} if len(command_approvals) == 2 else set()) | frozenset({"revision"} if len(revision_approvals) == 1 else set()),
    }
    expected = {
        "step_states": frozenset({"step-1:completed", "step-2:completed"}),
        "commands": frozenset({"nonzero_exit", "passed"}),
        "tools": frozenset({"write_file", "run_command", "revise_plan"}),
        "approvals": frozenset({"write", "command", "revision"}),
    }
    metrics = evaluate_quality_fixtures([QualityFixture(expected=expected, observed=actual)])
    assert all(item["recall"]["value"] == 1 and item["precision"]["value"] == 1 for item in metrics.values())
    assert service.checkpoint_manager.rollback(task_id).restored == ["app.py"]
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "before\n"


def test_quality_metrics_include_adversarial_execution_and_verification_labels():
    expected = {
        "requirements": frozenset({"change_behavior", "keep_api"}),
        "test_selection": frozenset({"test_app.py"}),
        "tool_order": frozenset({"inspect_before_write", "write_before_test"}),
        "step_states": frozenset({"step-1:completed", "step-2:failed"}),
        "approvals": frozenset({"write_approved", "command_denied"}),
        "verification": frozenset({"failed_check", "unrun_check"}),
        "failure_classification": frozenset({"cause_unknown"}),
        "recovery": frozenset({"bounded"}),
        "report": frozenset({"no_false_pass"}),
        "assumptions": frozenset({"unknown_compatibility"}),
    }
    observed = dict(expected)
    observed["test_selection"] = frozenset({"test_app.py", "invented_test.py"})
    observed["verification"] = frozenset({"failed_check", "false_pass"})
    fixture = QualityFixture(expected=expected, observed=observed)
    metrics = evaluate_quality_fixtures([fixture])
    assert metrics == evaluate_quality_fixtures([fixture])
    assert metrics["test_selection"]["precision"]["value"] == 0.5
    assert metrics["test_selection"]["recall"]["value"] == 1
    assert metrics["verification"]["precision"]["value"] == 0.5
    assert metrics["verification"]["recall"]["value"] == 0.5
    assert metrics["approvals"]["recall"]["denominator"] == 2


@pytest.mark.parametrize("allow,exit_code,expected_write,expected_command", [
    (True, 0, "completed", "passed"),
    # A declined write is a review decision: its step stays pending for a
    # corrected proposal rather than becoming a failed operation.
    (False, 1, "pending", "nonzero_exit"),
    (True, 1, "completed", "nonzero_exit"),
])
def test_offline_execution_fixtures_measure_real_tool_outcomes(tmp_path, allow, exit_code, expected_write, expected_command):
    from forge.agent import AgentService, AgentTaskRequest
    from forge.agent.reporting import planned_run_report
    from forge.execution.commands import CommandResult
    from forge.providers.models import ChatMessage, GenerationResult, ToolCall

    (tmp_path / "app.py").write_text("before\n", encoding="utf-8")
    plan = ImplementationPlan(task_summary="Fix", steps=[PlanStep(id="step-1", summary="Edit", paths=["app.py"], verification=["Run pytest"])])

    class Runner:
        async def run(self, argv, *, approve, cwd, timeout_seconds):
            assert approve(object())
            return CommandResult(executable="pytest", working_directory=".", exit_code=exit_code, stdout="", stderr="", stdout_truncated=False, stderr_truncated=False, timed_out=False, duration_ms=0)

    class Provider:
        def __init__(self):
            self.turn = 0

        async def generate(self, request):
            self.turn += 1
            if self.turn == 1:
                return GenerationResult(model=request.model, tool_calls=[ToolCall(name="write_file", arguments={"path": "app.py", "content": "after\n"}), ToolCall(name="run_command", arguments={"argv": ["pytest"]})])
            return GenerationResult(model=request.model, content="All checks passed.")

    approvals = []
    result = asyncio.run(AgentService(tmp_path, Provider(), command_runner=Runner()).run_autonomous(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Fix app.py")], context_paths=["app.py"]),
        approve_write=lambda proposal: approvals.append(proposal) or allow,
        approve_command=lambda _: True, approved_plan=plan,
    ))
    report = planned_run_report(result)
    actual = {
        "write_state": frozenset({report["steps"][0]["state"]}),
        "command_status": frozenset({report["commands"][0]["status"]}),
        "approval_count": frozenset({str(len(approvals))}),
        "unconfirmed_check": frozenset(item["description"] for item in report["planned_checks_unconfirmed"]),
    }
    expected = {
        "write_state": frozenset({expected_write}),
        "command_status": frozenset({expected_command}),
        "approval_count": frozenset({"1"}),
        "unconfirmed_check": frozenset({"Run pytest"}),
    }
    scores = evaluate_quality_fixtures([QualityFixture(expected=expected, observed=actual)])
    assert all(value["recall"]["value"] == 1 and value["precision"]["value"] == 1 for value in scores.values())
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == ("after\n" if allow else "before\n")
