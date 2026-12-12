import asyncio

import pytest

from forge.agent import (
    AgentService,
    AgentTaskRequest,
    PlanValidationError,
    parse_implementation_plan,
)
from forge.providers.models import ChatMessage, GenerationResult, ToolCall


def run(coro):
    return asyncio.run(coro)


def plan_json(path: str = "app.py") -> str:
    return f'''{{
      "task_summary": "Add a greeting option.",
      "requirements": ["Preserve the existing command."],
      "acceptance_criteria": ["The existing test continues to pass."],
      "repository_findings": [{{"kind": "observed", "detail": "Command is defined here.", "path": "{path}", "symbol": "greet"}}],
      "steps": [{{"id": "step-1", "summary": "Update greeting behavior.", "paths": ["{path}"], "symbols": ["greet"], "depends_on": [], "verification": ["Run the observed greeting test."]}}],
      "risks": [], "assumptions": [], "uncertainties": []
    }}'''


def test_plan_parser_rejects_unobserved_path():
    with pytest.raises(PlanValidationError, match="not present in inspected context"):
        parse_implementation_plan(plan_json("invented.py"), ["app.py"])


def test_plan_parser_rejects_unobserved_symbol():
    with pytest.raises(PlanValidationError, match="symbols not observed"):
        parse_implementation_plan(plan_json(), ["app.py"], ["other_symbol"])


def test_plan_parser_rejects_malformed_and_invalid_dependencies():
    with pytest.raises(PlanValidationError, match="JSON object"):
        parse_implementation_plan("not json", ["app.py"])
    invalid = plan_json().replace('"depends_on": []', '"depends_on": ["step-9"]')
    with pytest.raises(PlanValidationError, match="unknown steps"):
        parse_implementation_plan(invalid, ["app.py"])


def test_prepare_plan_uses_repository_context_and_repairs_once(tmp_path):
    (tmp_path / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")

    class Provider:
        def __init__(self):
            self.requests = []

        async def generate(self, request):
            self.requests.append(request)
            if len(self.requests) == 1:
                return GenerationResult(model=request.model, content="{}")
            return GenerationResult(model=request.model, content=plan_json())

    provider = Provider()
    result = run(AgentService(tmp_path, provider).prepare_implementation_plan(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Add a greeting option")], context_paths=["app.py"])
    ))
    assert result.plan is not None
    assert result.repaired
    assert result.plan.steps[0].paths == ["app.py"]
    assert result.observed_paths == ["app.py"]
    assert result.observed_symbols == ["greet"]
    assert len(provider.requests) == 2
    assert not provider.requests[0].tools


def test_prepare_plan_rejects_tool_call_and_does_not_execute_it(tmp_path):
    (tmp_path / "app.py").write_text("before\n", encoding="utf-8")

    class Provider:
        async def generate(self, request):
            return GenerationResult(
                model=request.model,
                tool_calls=[ToolCall(name="write_file", arguments={"path": "app.py", "content": "after"})],
            )

    result = run(AgentService(tmp_path, Provider()).prepare_implementation_plan(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Change app")], context_paths=["app.py"])
    ))
    assert result.plan is None
    assert result.errors == ["Plan generation must not invoke tools.", "Plan generation must not invoke tools."]
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "before\n"


def test_plan_cli_prints_validated_advisory_plan(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from forge.cli import app

    (tmp_path / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")

    class Provider:
        async def generate(self, request):
            assert not request.tools
            return GenerationResult(model=request.model, content=plan_json())

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.cli.get_provider", lambda _name, _settings: Provider())
    result = CliRunner().invoke(app, ["plan", "Add a greeting option to app.py"])
    assert result.exit_code == 0
    assert '"task_summary": "Add a greeting option."' in result.stdout
    assert "does not authorize file writes or commands" in result.stdout
