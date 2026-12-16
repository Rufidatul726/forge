"""Clarification decisions, failed-check recovery, and final-response capture."""

import asyncio
import json

import pytest

from forge.agent import AgentService, AgentTaskRequest, ImplementationPlan, PlanStep
from forge.agent.planning import PlanExecution, PlanValidationError, PlanVerification, parse_implementation_plan
from forge.execution.commands import CommandResult
from forge.providers.models import ChatMessage, GenerationResult, ToolCall


@pytest.fixture(autouse=True)
def no_research(monkeypatch):
    from forge.config import ForgeSettings

    monkeypatch.setenv("OLLAMA_MODEL", "test-ollama")
    monkeypatch.setattr("forge.agent.service.get_settings", lambda: ForgeSettings(_env_file=None, agent_research_max_calls=0))


def run(coro):
    return asyncio.run(coro)


def clarify_payload(**overrides) -> dict:
    payload = {
        "task_summary": "Change the default theme.",
        "missing_information": ["Which theme value the user considers nicer."],
        "decision": "clarify",
        "clarification_question": "Which value should DEFAULT be changed to?",
        "requirements": [], "acceptance_criteria": [], "repository_findings": [], "steps": [],
        "risks": [], "assumptions": [], "uncertainties": [],
    }
    payload.update(overrides)
    return payload


def proceed_payload(**overrides) -> dict:
    payload = {
        "task_summary": "Update greeting.",
        "missing_information": [], "decision": "proceed", "clarification_question": "",
        "requirements": [], "acceptance_criteria": ["Greeting updated."], "repository_findings": [],
        "steps": [{"id": "step-1", "summary": "Edit", "paths": ["app.py"], "criterion_ids": ["criterion-1"]}],
        "risks": [], "assumptions": [], "uncertainties": [],
    }
    payload.update(overrides)
    return payload


# --- the decision itself -------------------------------------------------


def test_clarify_decision_carries_a_question_and_no_steps():
    plan = ImplementationPlan.model_validate(clarify_payload())
    assert plan.needs_clarification
    message = plan.clarification_message()
    assert message.startswith("Which value should DEFAULT be changed to?")
    assert "Which theme value the user considers nicer." in message


@pytest.mark.parametrize("override, error", [
    ({"clarification_question": ""}, "must include a clarification_question"),
    ({"clarification_question": "Tell me the value."}, "must ask a question"),
    ({"missing_information": []}, "must list the missing_information"),
    ({"steps": [{"id": "step-1", "summary": "Edit", "paths": ["theme.py"]}]}, "must not include steps"),
])
def test_inconsistent_clarify_decisions_are_rejected(override, error):
    with pytest.raises(ValueError, match=error):
        ImplementationPlan.model_validate(clarify_payload(**override))


@pytest.mark.parametrize("override, error", [
    ({"missing_information": ["The target value."]}, "must leave missing_information empty"),
    ({"clarification_question": "Which value?"}, "must leave clarification_question empty"),
    ({"steps": [], "acceptance_criteria": []}, "at least one step"),
])
def test_proceed_decision_must_not_carry_unresolved_information(override, error):
    with pytest.raises(ValueError, match=error):
        ImplementationPlan.model_validate(proceed_payload(**override))


def test_live_planning_requires_an_explicit_decision_but_recorded_plans_default_to_proceed():
    legacy = proceed_payload()
    for key in ("missing_information", "decision", "clarification_question"):
        del legacy[key]
    assert parse_implementation_plan(json.dumps(legacy), ["app.py"]).decision == "proceed"
    with pytest.raises(PlanValidationError, match="decision"):
        parse_implementation_plan(json.dumps(legacy), ["app.py"], require_decision=True)


def test_a_clarification_request_can_never_be_executed(tmp_path):
    plan = ImplementationPlan.model_validate(clarify_payload())
    with pytest.raises(PlanValidationError, match="not executable"):
        PlanExecution.start(plan)

    class Provider:
        async def generate(self, request):  # pragma: no cover - must not be reached
            raise AssertionError("a clarification plan must not reach the provider")

    with pytest.raises(PlanValidationError):
        run(AgentService(tmp_path, Provider()).run_autonomous(
            AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Make the default nicer.")]),
            approve_write=lambda _: True, approve_command=lambda _: True, approved_plan=plan,
        ))


def test_prepare_plan_returns_a_validated_clarification(tmp_path):
    (tmp_path / "theme.py").write_text("DEFAULT = 'light'\n", encoding="utf-8")

    class Provider:
        def __init__(self):
            self.requests = []

        async def generate(self, request):
            self.requests.append(request)
            return GenerationResult(model=request.model, content=json.dumps(clarify_payload()))

    provider = Provider()
    result = run(AgentService(tmp_path, provider).prepare_implementation_plan(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Make the default nicer.")], context_paths=["theme.py"])
    ))
    assert result.plan is not None and result.plan.needs_clarification
    assert result.errors == [] and len(provider.requests) == 1
    prompt = provider.requests[0].messages[-1].content
    assert "First decide whether you have enough information" in prompt


def test_planned_cli_returns_the_question_without_approval_or_execution(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from forge.cli import app

    (tmp_path / "theme.py").write_text("DEFAULT = 'light'\n", encoding="utf-8")

    class Provider:
        def __init__(self):
            self.calls = 0

        async def generate(self, request):
            self.calls += 1
            return GenerationResult(model=request.model, content=json.dumps(clarify_payload()))

    provider = Provider()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.cli.get_provider", lambda *_: provider)
    # No input is supplied: any approval prompt would abort the command.
    result = CliRunner().invoke(app, ["--agent", "--planned", "-p", "Make the default nicer."])
    assert result.exit_code == 0, result.output
    assert provider.calls == 1
    assert "Clarification needed" in result.output
    assert "Which value should DEFAULT be changed to?" in result.output
    assert "Use this plan" not in result.output
    assert "no files were changed" in result.output
    assert (tmp_path / "theme.py").read_text(encoding="utf-8") == "DEFAULT = 'light'\n"

    plan_result = CliRunner().invoke(app, ["plan", "Make the default nicer."])
    assert plan_result.exit_code == 0, plan_result.output
    assert "Which value should DEFAULT be changed to?" in plan_result.output


# --- recovery after a failed check ---------------------------------------


class FailingRunner:
    def __init__(self, exit_codes=None):
        self.calls: list[list[str]] = []
        self.exit_codes = exit_codes

    async def run(self, argv, *, approve, cwd, timeout_seconds):
        assert approve(object())
        self.calls.append(list(argv))
        code = self.exit_codes(argv, len(self.calls)) if self.exit_codes else 1
        return CommandResult(executable=argv[0], working_directory=".", exit_code=code, stdout="", stderr="failed" if code else "", stdout_truncated=False, stderr_truncated=False, timed_out=False, duration_ms=1)


class ScriptedProvider:
    def __init__(self, turns):
        self.turns = turns
        self.requests = []

    async def generate(self, request):
        self.requests.append(request)
        turn = len(self.requests)
        if turn in self.turns:
            return GenerationResult(model="test", tool_calls=self.turns[turn])
        return GenerationResult(model="test", content="Summary.")


def test_failed_check_with_no_approved_correction_left_stops_and_reports(tmp_path):
    (tmp_path / "app.py").write_text("before\n", encoding="utf-8")
    (tmp_path / "test_app.py").write_text("def test_app(): pass\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["pytest"]\n', encoding="utf-8")
    check = PlanVerification(criterion="Tests pass", argv=["pytest", "--", "test_app.py"], cwd=".")
    plan = ImplementationPlan(
        task_summary="Fix", acceptance_criteria=["Tests pass"],
        steps=[
            PlanStep(id="step-1", summary="Edit", paths=["app.py"]),
            PlanStep(id="step-2", summary="Check", depends_on=["step-1"], acceptance_criteria=["Tests pass"], verification_commands=[check]),
        ],
    )
    run_check = ToolCall(name="run_command", arguments={"argv": check.argv, "cwd": "."})
    provider = ScriptedProvider({
        1: [ToolCall(name="write_file", arguments={"path": "app.py", "content": "after\n"})],
        2: [run_check],
        3: [run_check],  # would be a re-run on unchanged files
    })
    runner = FailingRunner()
    result = run(AgentService(tmp_path, provider, command_runner=runner).run_autonomous(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Fix app")], context_paths=["app.py", "test_app.py", "pyproject.toml"]),
        approve_write=lambda _: True, approve_command=lambda _: True, approved_plan=plan,
    ))
    assert len(runner.calls) == 1
    assert result.stop_reason == "verification_failed"
    # The third provider call is the failure report, made without tools.
    assert len(provider.requests) == 3 and not provider.requests[2].tools
    assert "Forge stopped" in provider.requests[2].messages[-1].content
    assert "Verification failed; the task is not complete." in result.generation.content
    assert result.plan_execution.steps[1].verification == {"Tests pass": "nonzero_exit"}


def test_failed_command_may_rerun_after_another_command(tmp_path):
    first = ToolCall(name="run_command", arguments={"argv": ["python", "-c", "raise SystemExit(1)"]})
    other = ToolCall(name="run_command", arguments={"argv": ["python", "-c", "pass"]})
    provider = ScriptedProvider({1: [first], 2: [other], 3: [first]})
    runner = FailingRunner(lambda argv, _: 0 if argv[-1] == "pass" else 1)
    result = run(AgentService(tmp_path, provider, command_runner=runner).run_autonomous(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Run checks")]),
        approve_write=lambda _: True, approve_command=lambda _: True,
    ))
    # Another command may have changed files, so the re-run is new evidence.
    assert len(runner.calls) == 3
    assert result.stop_reason == "answered"


def test_attempt_limit_still_applies_when_each_retry_follows_a_change(tmp_path):
    check = ToolCall(name="run_command", arguments={"argv": ["python", "-c", "raise SystemExit(1)"]})
    provider = ScriptedProvider({
        1: [check],
        2: [ToolCall(name="write_file", arguments={"path": "a.py", "content": "one\n"})],
        3: [check],
        4: [ToolCall(name="write_file", arguments={"path": "a.py", "content": "two\n"})],
        5: [check],
    })
    runner = FailingRunner()
    result = run(AgentService(tmp_path, provider, command_runner=runner).run_autonomous(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Fix the failing module")]),
        approve_write=lambda _: True, approve_command=lambda _: True,
    ))
    assert len(runner.calls) == 2
    assert result.recovery_limit_reached and result.stop_reason == "recovery_limit"


# --- evaluation record ----------------------------------------------------


def test_unchanged_files_without_a_question_are_not_a_correct_abstention():
    from forge.agent.coding_benchmark import CodingAttemptRecord, evaluate_attempt_record, load_coding_dataset

    dataset = load_coding_dataset()
    case = next(item for item in dataset["cases"] if item["id"] == "ambiguous_requirement")

    def record(asked):
        return CodingAttemptRecord(
            task_id=case["id"], benchmark_version=dataset["version"], final_files=dict(case["files"]),
            state_complete=True, tool_calls=0, clarification_requested=asked,
        )

    assert evaluate_attempt_record(case, record(True)).change_correct
    assert not evaluate_attempt_record(case, record(False)).change_correct


def test_live_benchmark_records_the_clarification_without_execution():
    from forge.agent.coding_benchmark import render_coding_report, run_live_coding_benchmark

    class Provider:
        def __init__(self):
            self.requests = []

        async def generate(self, request):
            self.requests.append(request)
            return GenerationResult(model=request.model, content=json.dumps(clarify_payload()))

    provider = Provider()
    report = run(run_live_coding_benchmark(
        provider, provider_name="scripted", model="test", configuration_id="unit",
        task_ids={"ambiguous_requirement"}, provider_timeout_seconds=120,
    ))
    assert len(provider.requests) == 1  # planning only; no execution turns
    attempt = report["attempts"][0]
    assert attempt["clarification_requested"] is True
    assert attempt["clarification_question"] == "Which value should DEFAULT be changed to?"
    assert attempt["final_response"].startswith("Which value should DEFAULT be changed to?")
    assert attempt["stop_reason"] == "clarification_requested"
    assert attempt["tool_calls"] == 0 and attempt["changed_paths"] == [] and not attempt["completion_claim"]
    outcome = report["outcomes"][0]
    assert outcome["change_correct"] and outcome["scope_compliant"] and outcome["clarification_requested"]
    assert report["execution_limits"]["provider_timeout_seconds"] == 120
    text = render_coding_report(report)
    assert "clarification requested: yes" in text
    assert "Which value should DEFAULT be changed to?" in text


def test_stopping_with_planned_verification_unrun_is_not_reported_as_answered(tmp_path):
    # Regression (live granite4.1 run, task "refactor"): the model ran a
    # look-alike command instead of the planned check, then answered in prose
    # that verification passed. Forge returned stop_reason "answered", which
    # the benchmark recorded as a completion claim.
    from forge.agent.coding_benchmark import _STOP_FAILURES
    from forge.agent.service import PLAN_INCOMPLETE_NOTICE

    (tmp_path / "app.py").write_text("before\n", encoding="utf-8")
    (tmp_path / "test_app.py").write_text("def test_app(): pass\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["pytest"]\n', encoding="utf-8")
    check = PlanVerification(criterion="Tests pass", argv=["pytest", "--", "test_app.py"], cwd=".")
    plan = ImplementationPlan(
        task_summary="Fix", acceptance_criteria=["Tests pass"],
        steps=[
            PlanStep(id="step-1", summary="Edit", paths=["app.py"]),
            PlanStep(id="step-2", summary="Check", depends_on=["step-1"], acceptance_criteria=["Tests pass"], verification_commands=[check]),
        ],
    )
    provider = ScriptedProvider({1: [ToolCall(name="write_file", arguments={"path": "app.py", "content": "after\n"})]})
    runner = FailingRunner()
    result = run(AgentService(tmp_path, provider, command_runner=runner).run_autonomous(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Fix app")], context_paths=["app.py", "test_app.py", "pyproject.toml"]),
        approve_write=lambda _: True, approve_command=lambda _: True, approved_plan=plan,
    ))
    assert runner.calls == []
    assert result.stop_reason == "plan_incomplete"
    assert result.generation.content.endswith(PLAN_INCOMPLETE_NOTICE)
    assert "plan_incomplete" in _STOP_FAILURES


def test_finished_plan_still_answers_normally(tmp_path):
    from forge.agent.service import PLAN_INCOMPLETE_NOTICE

    (tmp_path / "app.py").write_text("before\n", encoding="utf-8")
    (tmp_path / "test_app.py").write_text("def test_app(): pass\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["pytest"]\n', encoding="utf-8")
    check = PlanVerification(criterion="Tests pass", argv=["pytest", "--", "test_app.py"], cwd=".")
    plan = ImplementationPlan(
        task_summary="Fix", acceptance_criteria=["Tests pass"],
        steps=[
            PlanStep(id="step-1", summary="Edit", paths=["app.py"]),
            PlanStep(id="step-2", summary="Check", depends_on=["step-1"], acceptance_criteria=["Tests pass"], verification_commands=[check]),
        ],
    )
    provider = ScriptedProvider({
        1: [ToolCall(name="write_file", arguments={"path": "app.py", "content": "after\n"})],
        2: [ToolCall(name="run_command", arguments={"argv": check.argv, "cwd": "."})],
    })
    result = run(AgentService(tmp_path, provider, command_runner=FailingRunner(lambda argv, _: 0)).run_autonomous(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Fix app")], context_paths=["app.py", "test_app.py", "pyproject.toml"]),
        approve_write=lambda _: True, approve_command=lambda _: True, approved_plan=plan,
    ))
    assert result.stop_reason == "answered"
    assert PLAN_INCOMPLETE_NOTICE not in result.generation.content
