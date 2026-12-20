"""Deterministic quality measurements using the real planner and selector.

The scripted provider makes this a workflow measurement, not an estimate of
LLM performance. Expected requirement labels are exact fixture strings.
"""

import asyncio
import json

import pytest

from forge.agent import AgentService, AgentTaskRequest
from forge.agent.evaluation import QualityFixture, evaluate_quality_fixtures
from forge.agent.verification import suggest_verification
from forge.context import Workspace
from forge.providers.models import ChatMessage, GenerationResult


def make_plan(requirements, path="app.py"):
    return json.dumps({
        "task_summary": "Update greeting",
        "missing_information": [], "decision": "proceed", "clarification_question": "",
        "requirements": requirements,
        "acceptance_criteria": ["Greeting behavior remains compatible"],
        "repository_findings": [],
        "steps": [{"id": "step-1", "summary": "Update greeting", "paths": [path], "criterion_ids": ["criterion-1"]}],
        "risks": [], "assumptions": [], "uncertainties": [],
    })


def test_scripted_planner_requirement_coverage_includes_partial_and_rejected_plans(tmp_path, monkeypatch):
    from forge.config import ForgeSettings

    monkeypatch.setattr("forge.agent.service.get_settings", lambda: ForgeSettings(_env_file=None, agent_research_max_calls=0))
    expected = frozenset({"preserve existing API", "support empty input"})
    cases = [
        ("complete", make_plan(sorted(expected)), expected),
        ("partial", make_plan(["preserve existing API"]), expected),
        ("unobserved_path", make_plan(sorted(expected), path="invented.py"), expected),
    ]
    measured = []
    for name, response, expected_requirements in cases:
        root = tmp_path / name
        root.mkdir()
        (root / "app.py").write_text("def greet(): pass\n", encoding="utf-8")

        class Provider:
            def __init__(self):
                self.calls = 0

            async def generate(self, request, response=response):
                self.calls += 1
                assert "preserve existing API" in request.messages[1].content
                return GenerationResult(model=request.model, content=response)

        provider = Provider()
        result = asyncio.run(AgentService(root, provider).prepare_implementation_plan(
            AgentTaskRequest(model="mock", context_paths=["app.py"], messages=[ChatMessage(role="user", content="Update greeting; preserve existing API and support empty input")])
        ))
        actual = frozenset(result.plan.requirements) if result.plan else frozenset()
        measured.append(QualityFixture(expected={"requirements": expected_requirements}, observed={"requirements": actual}))
        if name == "unobserved_path":
            assert result.plan is None and provider.calls == 2
    metrics = evaluate_quality_fixtures(measured)["requirements"]
    assert metrics["recall"] == {"numerator": 3, "denominator": 6, "value": 0.5}
    assert metrics["precision"] == {"numerator": 3, "denominator": 3, "value": 1.0}


@pytest.mark.parametrize("test_paths,expected,numerator,denominator", [
    (["tests/test_greet.py"], {"tests/test_greet.py"}, 1, 1),
    (["tests/test_greet.py", "tests/test_unrelated.py"], {"tests/test_greet.py"}, 1, 2),
    ([], {"tests/test_greet.py"}, 0, 0),
])
def test_actual_verification_selection_metrics_include_irrelevant_and_missing_cases(tmp_path, test_paths, expected, numerator, denominator):
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["pytest"]\n', encoding="utf-8")
    (tmp_path / "tests").mkdir()
    for path in ("tests/test_greet.py", "tests/test_unrelated.py"):
        (tmp_path / path).write_text("def test_example(): pass\n", encoding="utf-8")
    candidates = suggest_verification(Workspace(tmp_path), test_paths)
    selected = frozenset(item.argv[-1] for item in candidates)
    score = evaluate_quality_fixtures([QualityFixture(expected={"tests": frozenset(expected)}, observed={"tests": selected})])["tests"]
    assert score["precision"]["numerator"] == numerator
    assert score["precision"]["denominator"] == denominator
    assert score["recall"]["denominator"] == 1
    if not selected:
        assert score["precision"]["value"] is None
