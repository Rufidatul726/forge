import pytest
import asyncio

from forge.agent import AgentTaskResult, AgentToolOutcome, ImplementationPlan, PlanExecution, PlanStep
from forge.agent.evaluation import QualityFixture, evaluate_quality_fixtures
from forge.agent.reporting import planned_run_report
from forge.agent.verification import compare_command_outcomes
from forge.providers.models import GenerationResult


@pytest.mark.parametrize("baseline,current,base_output,current_output,truncated,expected", [
    ("passed", "nonzero_exit", "exit_code=0", "exit_code=1", False, "passed_before_write_failed_after"),
    ("nonzero_exit", "nonzero_exit", "failure", "failure", False, "same_output_before_and_after_write"),
    ("nonzero_exit", "nonzero_exit", "failure A", "failure B", False, "inconclusive"),
    ("nonzero_exit", "nonzero_exit", "failure", "failure", True, "inconclusive"),
    ("timed_out", "nonzero_exit", "timeout", "failure", False, "inconclusive"),
    ("approval_denied", "nonzero_exit", "denied", "failure", False, "inconclusive"),
    ("passed", "passed", "ok", "ok", False, "inconclusive"),
])
def test_comparison_measures_observations_without_claiming_causation(baseline, current, base_output, current_output, truncated, expected):
    result = compare_command_outcomes(
        baseline_argv=["pytest"], baseline_cwd=".", baseline_timeout=30,
        baseline_status=baseline, baseline_output=base_output, baseline_truncated=truncated,
        current_argv=["pytest"], current_cwd=".", current_timeout=30,
        current_status=current, current_output=current_output, current_truncated=truncated,
    )
    score = evaluate_quality_fixtures([QualityFixture(expected={"attribution": frozenset({expected})}, observed={"attribution": frozenset({result.observation})})])
    assert score["attribution"]["recall"] == {"numerator": 1, "denominator": 1, "value": 1.0}
    assert "cause" in result.explanation or "state" in result.explanation or expected == "inconclusive"


def test_different_command_or_timeout_is_inconclusive():
    args = dict(baseline_argv=["pytest"], baseline_cwd=".", baseline_timeout=30, baseline_status="passed", baseline_output="ok", baseline_truncated=False,
                current_argv=["pytest", "other"], current_cwd=".", current_timeout=30, current_status="nonzero_exit", current_output="failed", current_truncated=False)
    assert compare_command_outcomes(**args).observation == "inconclusive"
    args["current_argv"] = ["pytest"]
    args["current_timeout"] = 60
    assert compare_command_outcomes(**args).observation == "inconclusive"


def test_report_only_uses_baseline_before_a_successful_changed_write():
    plan = ImplementationPlan(task_summary="Fix", steps=[PlanStep(id="step-1", summary="Edit", paths=["app.py"])])
    def command(status, output):
        return AgentToolOutcome(name="run_command", ok=status == "passed", result=output, command_argv=["pytest"], command_cwd=".", command_timeout_seconds=30, command_status=status)
    baseline = command("passed", "passed")
    failed = command("nonzero_exit", "failed")
    changed = AgentToolOutcome(name="write_file", ok=True, result="updated", observed_paths=["app.py"], write_changed=True)
    result = AgentTaskResult(generation=GenerationResult(model="test", content="Done"), workspace_root=".", context_paths=[], plan_execution=PlanExecution.start(plan), tool_outcomes=[baseline, changed, failed])
    report = planned_run_report(result)
    assert report["commands"][1]["baseline_comparison"]["observation"] == "passed_before_write_failed_after"
    result.tool_outcomes = [baseline, failed]
    assert planned_run_report(result)["commands"][1]["baseline_comparison"] is None


def test_real_agent_outcomes_supply_separately_approved_baseline(tmp_path):
    from forge.agent import AgentService, AgentTaskRequest
    from forge.execution.commands import CommandResult
    from forge.providers.models import ChatMessage, ToolCall

    (tmp_path / "app.py").write_text("before\n", encoding="utf-8")
    plan = ImplementationPlan(task_summary="Fix", steps=[PlanStep(id="step-1", summary="Edit", paths=["app.py"])])

    class Runner:
        def __init__(self):
            self.count = 0

        async def run(self, argv, *, approve, cwd, timeout_seconds):
            assert approve(object()) is True
            self.count += 1
            return CommandResult(executable="pytest", working_directory=".", exit_code=0 if self.count == 1 else 1, stdout="", stderr="failure" if self.count == 2 else "", stdout_truncated=False, stderr_truncated=False, timed_out=False, duration_ms=0)

    class Provider:
        def __init__(self):
            self.turn = 0

        async def generate(self, request):
            self.turn += 1
            calls = {
                1: ToolCall(name="run_command", arguments={"argv": ["pytest"]}),
                2: ToolCall(name="write_file", arguments={"path": "app.py", "content": "after\n"}),
                3: ToolCall(name="run_command", arguments={"argv": ["pytest"]}),
            }
            return GenerationResult(model=request.model, tool_calls=[calls[self.turn]]) if self.turn in calls else GenerationResult(model=request.model, content="Done.")

    approvals = []
    result = asyncio.run(AgentService(tmp_path, Provider(), command_runner=Runner()).run_autonomous(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Fix app.py")], context_paths=["app.py"]),
        approve_write=lambda _: True, approve_command=lambda proposal: approvals.append(proposal) or True,
        approved_plan=plan,
    ))
    comparison = planned_run_report(result)["commands"][1]["baseline_comparison"]
    assert len(approvals) == 2
    assert comparison["observation"] == "passed_before_write_failed_after"
    assert "state may also have changed" in comparison["explanation"]
