import asyncio

import pytest

from forge.agent import (
    AgentService,
    AgentTaskRequest,
    ImplementationPlan,
    PlanValidationError,
    parse_implementation_plan,
)
from forge.providers.models import ChatMessage, GenerationResult, ToolCall


@pytest.fixture(autouse=True)
def configured_ollama_model(monkeypatch):
    """Keep CLI mock tests independent of a developer's local model list."""
    monkeypatch.setenv("OLLAMA_MODEL", "test-ollama")


def run(coro):
    return asyncio.run(coro)


def plan_json(path: str = "app.py") -> str:
    return f'''{{
      "task_summary": "Add a greeting option.",
      "missing_information": [], "decision": "proceed", "clarification_question": "",
      "requirements": ["Preserve the existing command."],
      "acceptance_criteria": ["The existing test continues to pass."],
      "repository_findings": [{{"kind": "observed", "detail": "Command is defined here.", "path": "{path}", "symbol": "greet", "evidence": ["def greet"]}}],
      "steps": [{{"id": "step-1", "summary": "Update greeting behavior.", "paths": ["{path}"], "symbols": ["greet"], "depends_on": [], "criterion_ids": ["criterion-1"], "verification": ["Run the observed greeting test."]}}],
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


def test_plan_parser_accepts_one_json_object_after_small_model_preamble():
    plan = parse_implementation_plan("Here is the requested plan:\n" + plan_json(), ["app.py"], ["greet"])
    assert plan.steps[0].id == "step-1"


def test_plan_output_schema_requires_every_top_level_section():
    schema = ImplementationPlan.output_schema()
    assert set(schema["required"]) == set(schema["properties"])
    assert schema["$defs"]["PlanFinding"]["properties"]["detail"]["enum"] == ["Observed repository excerpt."]


def test_grounded_plan_schema_limits_evidence_paths_symbols_and_candidates():
    schema = ImplementationPlan.grounded_output_schema(
        {"app.py": ["def greet(name: str) -> str:"], "test_app.py": ["from app import greet"]},
        ["app.py", "test_app.py"],
        {"app.py": {"greet"}, "test_app.py": set()},
        ["candidate-1"],
    )
    proceed, clarify = schema["anyOf"]
    observed, test_file, unsupported = proceed["properties"]["repository_findings"]["items"]["anyOf"]
    assert observed["properties"]["path"]["enum"] == ["app.py"]
    assert observed["properties"]["evidence"]["items"]["enum"] == ["def greet(name: str) -> str:"]
    assert observed["properties"]["symbol"]["enum"] == ["greet"]
    assert "symbol" not in test_file["properties"]
    assert unsupported["properties"]["kind"]["enum"] == ["assumption", "uncertainty"]
    write_step, check_step = (option["properties"] for option in schema["$defs"]["PlanStep"]["anyOf"])
    assert write_step["paths"]["items"]["enum"] == ["app.py", "test_app.py"]
    assert write_step["paths"]["minItems"] == 1
    assert write_step["verification_commands"]["maxItems"] == 0
    assert check_step["paths"]["maxItems"] == 0
    assert check_step["verification_commands"]["minItems"] == 1
    assert check_step["verification_commands"]["items"]["properties"]["candidate_id"]["enum"] == ["candidate-1"]
    assert "acceptance_criteria" not in write_step


def test_grounded_plan_schema_branches_on_an_explicit_decision_before_any_step():
    schema = ImplementationPlan.grounded_output_schema({"app.py": ["def greet():"]}, ["app.py"], {"app.py": {"greet"}}, [])
    proceed, clarify = schema["anyOf"]
    for branch in (proceed, clarify):
        order = list(branch["properties"])
        # Decoding emits properties in order: the decision precedes every step.
        assert order.index("missing_information") < order.index("decision") < order.index("steps")
        assert set(branch["required"]) == set(branch["properties"])
    assert proceed["properties"]["decision"]["enum"] == ["proceed"]
    assert proceed["properties"]["missing_information"]["maxItems"] == 0
    assert proceed["properties"]["clarification_question"]["enum"] == [""]
    assert proceed["properties"]["steps"]["minItems"] == 1
    assert schema["$defs"]["PlanStep"]["properties"]["verification_commands"]["maxItems"] == 0
    assert clarify["properties"]["decision"]["enum"] == ["clarify"]
    assert clarify["properties"]["missing_information"]["minItems"] == 1
    assert clarify["properties"]["clarification_question"]["minLength"] == 1
    assert clarify["properties"]["steps"]["maxItems"] == 0


def test_plan_resolves_verification_candidate_id_to_exact_command():
    from forge.agent.verification import VerificationCandidate

    plan = parse_implementation_plan(
        plan_json().replace(
            '"verification": ["Run the observed greeting test."]',
            '"verification": ["Run the observed greeting test."], "verification_commands": [{"criterion_id": "criterion-1", "candidate_id": "candidate-1"}]',
        ),
        ["app.py"],
        ["greet"],
    )
    plan.resolve_verification_candidates([
        VerificationCandidate(argv=["pytest", "--", "test_app.py"], cwd=".", evidence=["test_app.py"])
    ])
    check = plan.steps[0].verification_commands[0]
    assert check.argv == ["pytest", "--", "test_app.py"]
    assert check.cwd == "."
    assert check.candidate_id is None


def test_plan_resolves_criterion_ids_to_exact_top_level_text():
    plan = parse_implementation_plan(
        plan_json().replace(
            '"verification": ["Run the observed greeting test."]',
            '"criterion_ids": ["criterion-1"], "verification": ["Run the observed greeting test."]',
        ),
        ["app.py"],
        ["greet"],
    )

    plan.resolve_criterion_ids()

    assert plan.steps[0].acceptance_criteria == ["The existing test continues to pass."]
    assert plan.steps[0].criterion_ids == []


def test_safe_planner_metadata_normalization_keeps_execution_boundaries_intact():
    """A local model's stale optional symbol must not discard a safe plan."""
    plan = ImplementationPlan.model_validate({
        "task_summary": "Update greeting.", "missing_information": [], "decision": "proceed",
        "clarification_question": "", "requirements": [],
        "acceptance_criteria": ["Greeting changes.", "Existing test still passes."],
        "repository_findings": [],
        "steps": [{
            "id": "step-1", "summary": "Update greeting.", "paths": ["app.py"],
            "symbols": ["greet", "unrelated"], "depends_on": [],
            "criterion_ids": ["criterion-1"], "verification": [], "verification_commands": [],
        }],
        "risks": [], "assumptions": [], "uncertainties": [],
    })

    notes = plan.normalize_safe_planner_metadata({"app.py": {"greet"}})

    assert plan.steps[0].symbols == ["greet"]
    assert plan.steps[0].criterion_ids == ["criterion-1", "criterion-2"]
    plan.resolve_criterion_ids().validate_criterion_ownership()
    # Every correction is reported; nothing is changed silently.
    assert len(notes) == 2
    assert "unrelated" in notes[0] and "app.py" in notes[0]
    assert "criterion-2" in notes[1]


def test_safe_planner_metadata_normalization_reports_nothing_for_a_correct_plan():
    plan = ImplementationPlan.model_validate({
        "task_summary": "Update greeting.", "missing_information": [], "decision": "proceed",
        "clarification_question": "", "requirements": [], "acceptance_criteria": ["Greeting changes."],
        "repository_findings": [],
        "steps": [{"id": "step-1", "summary": "Update greeting.", "paths": ["app.py"], "symbols": ["greet"],
                   "depends_on": [], "criterion_ids": ["criterion-1"], "verification": [], "verification_commands": []}],
        "risks": [], "assumptions": [], "uncertainties": [],
    })
    assert plan.normalize_safe_planner_metadata({"app.py": {"greet"}}) == []


def test_safe_planner_metadata_normalization_leaves_multi_write_ownership_to_validation():
    plan = ImplementationPlan.model_validate({
        "task_summary": "Two files.", "missing_information": [], "decision": "proceed",
        "clarification_question": "", "requirements": [], "acceptance_criteria": ["A.", "B."],
        "repository_findings": [],
        "steps": [
            {"id": "step-1", "summary": "A.", "paths": ["a.py"], "symbols": [], "depends_on": [],
             "criterion_ids": ["criterion-1"], "verification": [], "verification_commands": []},
            {"id": "step-2", "summary": "B.", "paths": ["b.py"], "symbols": [], "depends_on": [],
             "criterion_ids": [], "verification": [], "verification_commands": []},
        ],
        "risks": [], "assumptions": [], "uncertainties": [],
    })
    assert plan.normalize_safe_planner_metadata({}) == []
    with pytest.raises(PlanValidationError, match="not owned"):
        plan.resolve_criterion_ids().validate_criterion_ownership()


def test_plan_rejects_verification_criterion_id_not_owned_by_its_step():
    with pytest.raises(PlanValidationError, match="must bind an acceptance criterion"):
        parse_implementation_plan(
            plan_json().replace(
                '"verification": ["Run the observed greeting test."]',
                '"criterion_ids": [], "verification": ["Run the observed greeting test."], "verification_commands": [{"criterion_id": "criterion-1", "candidate_id": "candidate-1"}]',
            ),
            ["app.py"],
            ["greet"],
        )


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
    assert provider.requests[0].max_tokens == 2048
    schema = provider.requests[0].response_schema
    proceed, clarify = schema["anyOf"]
    finding_options = proceed["properties"]["repository_findings"]["items"]["anyOf"]
    assert finding_options[0]["properties"]["path"]["enum"] == ["app.py"]
    assert finding_options[0]["properties"]["evidence"]["items"]["enum"] == ["def greet():", "return 'hello'"]
    assert set(proceed["required"]) == set(proceed["properties"])
    assert clarify["properties"]["steps"]["maxItems"] == 0
    assert "Add a greeting option" in provider.requests[0].messages[-1].content
    assert "every criterion is owned by an appropriate step" in provider.requests[0].messages[-1].content
    assert "bind that candidate to the relevant criterion" in provider.requests[0].messages[-1].content


def test_prepare_plan_reports_forge_metadata_corrections(tmp_path):
    """A cross-file symbol is corrected visibly, not silently accepted."""
    import json
    (tmp_path / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")
    (tmp_path / "util.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
    plan = json.loads(plan_json())
    plan["steps"][0]["symbols"] = ["greet", "helper"]

    class Provider:
        calls = 0
        async def generate(self, request):
            self.calls += 1
            return GenerationResult(model=request.model, content=json.dumps(plan))

    provider = Provider()
    result = run(AgentService(tmp_path, provider).prepare_implementation_plan(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Update greeting")], context_paths=["app.py", "util.py"])
    ))
    assert result.plan is not None and not result.repaired and provider.calls == 1
    assert result.plan.steps[0].symbols == ["greet"]
    assert len(result.normalizations) == 1 and "helper" in result.normalizations[0]


def test_prepare_plan_has_no_corrections_for_a_correct_plan(tmp_path):
    (tmp_path / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")

    class Provider:
        async def generate(self, request):
            return GenerationResult(model=request.model, content=plan_json())

    result = run(AgentService(tmp_path, Provider()).prepare_implementation_plan(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Update greeting")], context_paths=["app.py"])
    ))
    assert result.plan is not None and result.normalizations == []


def test_repair_suggests_only_exact_context_source_lines(tmp_path):
    import json
    (tmp_path / "app.py").write_text('def greet():\n    return "hello"\n', encoding="utf-8")
    bad = json.loads(plan_json())
    bad["repository_findings"][0]["evidence"] = ["    return 'hello'"]

    class Provider:
        def __init__(self): self.requests = []
        async def generate(self, request):
            self.requests.append(request)
            return GenerationResult(model=request.model, content=json.dumps(bad) if len(self.requests) == 1 else plan_json())

    provider = Provider()
    result = run(AgentService(tmp_path, provider).prepare_implementation_plan(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Update greeting")], context_paths=["app.py"])
    ))
    assert result.plan is not None and result.repaired
    assert 'return \\"hello\\"' in provider.requests[1].messages[-1].content


def test_plan_evidence_decodes_double_escaped_newlines(tmp_path):
    (tmp_path / "app.py").write_bytes(b"def greet():\r\n    return 'hello'\r\n")
    plan = parse_implementation_plan(
        plan_json().replace(
            '"evidence": ["def greet"]',
            '"evidence": ["def greet():\\\\n    return \'hello\'"]',
        ),
        ["app.py"],
        ["greet"],
    )

    AgentService(tmp_path, object())._validate_plan_finding_evidence(plan)

    assert plan.repository_findings[0].evidence == ["def greet():\n    return 'hello'"]


def test_plan_rejects_free_text_unobserved_path(tmp_path):
    (tmp_path / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")

    class Provider:
        async def generate(self, request):
            return GenerationResult(model=request.model, content=plan_json().replace("Preserve the existing command.", "Modify invented.py."))

    result = run(AgentService(tmp_path, Provider()).prepare_implementation_plan(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Update greeting")], context_paths=["app.py"])
    ))
    assert result.plan is None
    assert "invented.py" in result.errors[-1]


def test_plan_rejects_symbol_at_wrong_file(tmp_path):
    (tmp_path / "app.py").write_text("# no definition here\n", encoding="utf-8")
    (tmp_path / "other.py").write_text("def greet(): pass\n", encoding="utf-8")

    class Provider:
        async def generate(self, request):
            return GenerationResult(model=request.model, content=plan_json())

    result = run(AgentService(tmp_path, Provider()).prepare_implementation_plan(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Update greeting")], context_paths=["app.py", "other.py"])
    ))
    assert result.plan is None
    assert "not observed in app.py" in result.errors[-1]


@pytest.mark.parametrize("detail", [
    "The function invented is defined here.",
    "The invented function is defined here.",
])
def test_plan_rejects_free_text_symbol_claim_that_disagrees_with_structured_symbol(tmp_path, detail):
    (tmp_path / "app.py").write_text("def greet(): pass\n", encoding="utf-8")

    class Provider:
        async def generate(self, request):
            return GenerationResult(
                model="test",
                content=plan_json().replace("Command is defined here.", detail),
            )

    result = run(AgentService(tmp_path, Provider()).prepare_implementation_plan(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Update greeting")], context_paths=["app.py"])
    ))
    assert result.plan is None
    assert "unsupported free-text symbol claim" in result.errors[-1]


def test_plan_accepts_matching_free_text_symbol_claim_in_either_order(tmp_path):
    (tmp_path / "app.py").write_text("def greet(): pass\n", encoding="utf-8")

    class Provider:
        async def generate(self, request):
            return GenerationResult(
                model="test",
                content=plan_json().replace(
                    "Command is defined here.",
                    "The greet function is defined here.",
                ),
            )

    result = run(AgentService(tmp_path, Provider()).prepare_implementation_plan(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Update greeting")], context_paths=["app.py"])
    ))
    assert result.plan is not None


def test_observed_symbols_use_language_parsers_for_exports_and_methods(tmp_path):
    (tmp_path / "app.ts").write_text(
        "export async function loadData() {}\n"
        "export interface User { id: string }\n"
        "export class Service {\n"
        "  run() {}\n"
        "}\n",
        encoding="utf-8",
    )
    service = AgentService(tmp_path, object())
    assert service._observed_symbols(["app.ts"]) == {"loadData", "User", "Service", "run"}


def test_plan_rejects_unavailable_citation(tmp_path):
    (tmp_path / "app.py").write_text("def greet(): pass\n", encoding="utf-8")

    class Provider:
        async def generate(self, request):
            return GenerationResult(model=request.model, content=plan_json().replace("Preserve the existing command.", "Evidence [ffffffffffffffff:12345678]."))

    result = run(AgentService(tmp_path, Provider()).prepare_implementation_plan(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Update greeting")], context_paths=["app.py"])
    ))
    assert result.plan is None
    assert "unavailable research citation" in result.errors[-1]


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


def test_approved_plan_tracks_write_result_and_blocks_unplanned_paths(tmp_path):
    (tmp_path / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")
    (tmp_path / "other.py").write_text("before\n", encoding="utf-8")
    plan = parse_implementation_plan(plan_json(), ["app.py"], ["greet"])

    class Provider:
        def __init__(self):
            self.calls = 0

        async def generate(self, request):
            self.calls += 1
            if self.calls == 1:
                assert "APPROVED IMPLEMENTATION PLAN" in request.messages[0].content
                assert "Implement every planned write with write_file" in request.messages[0].content
                assert "Implement every planned write with write_file" in request.messages[-1].content
                assert [tool.name for tool in request.tools] == ["write_file", "run_command"]
                assert request.tool_choice is None
                return GenerationResult(model=request.model, tool_calls=[ToolCall(name="write_file", arguments={"path": "app.py", "content": "def greet():\n    return 'hi'\n"})])
            if self.calls == 2:
                return GenerationResult(model=request.model, tool_calls=[ToolCall(name="write_file", arguments={"path": "other.py", "content": "after\n"})])
            assert [tool.name for tool in request.tools] == ["run_command"]
            assert request.tool_choice is None
            return GenerationResult(model=request.model, content="Done.")

    approvals = []
    result = run(AgentService(tmp_path, Provider()).run_autonomous(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Update app.py and other.py")], context_paths=["app.py", "other.py"]),
        approve_write=lambda proposal: approvals.append(proposal) or True,
        approve_command=lambda _: False,
        approved_plan=plan,
    ))
    assert len(approvals) == 1
    assert result.tool_outcomes[0].plan_step_id == "step-1"
    assert result.tool_outcomes[0].plan_step_state == "completed"
    assert result.plan_execution.steps[0].state.value == "completed"
    assert not result.tool_outcomes[1].ok
    assert "not associated" in result.tool_outcomes[1].result
    assert (tmp_path / "other.py").read_text(encoding="utf-8") == "before\n"


def test_plan_execution_waits_for_dependencies_and_records_failure():
    from forge.agent import ImplementationPlan, PlanExecution, PlanStep

    plan = ImplementationPlan(task_summary="Update both files", steps=[
        PlanStep(id="step-1", summary="First", paths=["a.py"]),
        PlanStep(id="step-2", summary="Second", paths=["b.py"], depends_on=["step-1"]),
    ])
    execution = PlanExecution.start(plan)
    step, error = execution.step_for_write("b.py")
    assert step is None and "step-1" in error
    step, error = execution.step_for_write("a.py")
    assert error is None
    assert execution.record_write(step, "a.py", ok=False, result="not approved").value == "failed"
    assert execution.step_for_write("b.py")[0] is None
    assert execution.step_for_write("a.py")[0] is None


def test_planned_cli_decline_never_dispatches_write(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from forge.cli import app

    (tmp_path / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")

    class Provider:
        def __init__(self):
            self.calls = 0
            self.requests = []

        async def generate(self, request):
            self.calls += 1
            self.requests.append(request)
            return GenerationResult(model=request.model, content=plan_json())

    provider = Provider()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.cli.get_provider", lambda *_: provider)
    result = CliRunner().invoke(app, ["--agent", "--planned", "-p", "Update app.py"], input="n\n")
    assert result.exit_code == 0, result.output
    assert provider.calls == 1
    assert provider.requests[0].max_tokens == 8192
    assert "no execution was started" in result.output
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "def greet():\n    return 'hello'\n"


def test_planned_cli_rejects_autonomous_policy(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from forge.cli import app

    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["--agent", "--planned", "--policy", "autonomous", "-p", "Update app.py"])
    assert result.exit_code != 0
    assert "normal policy" in result.output


def test_planned_cli_approved_write_creates_checkpoint(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from forge.cli import app
    from forge.context import CheckpointManager
    from forge.sessions.store import SessionStore

    original = "def greet():\n    return 'hello'\n"
    (tmp_path / "app.py").write_text(original, encoding="utf-8")

    class Provider:
        def __init__(self):
            self.calls = 0

        async def generate(self, request):
            self.calls += 1
            if self.calls == 1:
                return GenerationResult(model=request.model, content=plan_json())
            if self.calls == 2:
                return GenerationResult(model=request.model, tool_calls=[ToolCall(name="write_file", arguments={"path": "app.py", "content": "def greet():\n    return 'hi'\n"})])
            return GenerationResult(model=request.model, content="Write completed; verification was not run.")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.cli.get_provider", lambda *_: Provider())
    result = CliRunner().invoke(app, ["--agent", "--planned", "-p", "Update app.py"], input="y\ny\n")
    assert result.exit_code == 0, result.output
    assert "completed" in result.output
    assert "return 'hi'" in (tmp_path / "app.py").read_text(encoding="utf-8")
    session_id = SessionStore(tmp_path).list()[0].id
    checkpoint = CheckpointManager(tmp_path).get_checkpoint(session_id)
    assert checkpoint is not None and "app.py" in checkpoint.snapshots
    rollback = CheckpointManager(tmp_path).rollback(session_id)
    assert rollback.restored == ["app.py"]
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == original


def test_command_outcome_preserves_failure_and_denial(tmp_path):
    class Provider:
        def __init__(self):
            self.turn = 0

        async def generate(self, request):
            self.turn += 1
            if self.turn == 1:
                return GenerationResult(model=request.model, tool_calls=[ToolCall(name="run_command", arguments={"argv": ["python", "-c", "import sys; print('failure detail'); sys.exit(3)"]})])
            if self.turn == 2:
                return GenerationResult(model=request.model, tool_calls=[ToolCall(name="run_command", arguments={"argv": ["python", "-c", "print('second check')"]})])
            return GenerationResult(model=request.model, content="Commands reported.")

    decisions = iter([True, False])
    result = run(AgentService(tmp_path, Provider()).run_autonomous(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Run checks")]),
        approve_write=lambda _: False,
        approve_command=lambda _: next(decisions),
    ))
    first, second = result.tool_outcomes
    assert not first.ok and first.command_exit_code == 3
    assert first.command_status == "nonzero_exit"
    assert first.command_timed_out is False and "failure detail" in first.result
    assert not second.ok and second.command_exit_code is None
    assert second.command_status == "approval_denied"
    assert second.command_timed_out is None and "not approved" in second.result


def test_command_failure_retains_stderr_when_stdout_is_large(tmp_path):
    from forge.execution.commands import CommandResult

    class Runner:
        async def run(self, *args, **kwargs):
            return CommandResult(executable="python", working_directory=".", exit_code=1, stdout="x" * 100_000, stderr="specific failure", stdout_truncated=False, stderr_truncated=False, timed_out=False, duration_ms=1)

    class Provider:
        def __init__(self):
            self.turn = 0

        async def generate(self, request):
            self.turn += 1
            if self.turn == 1:
                return GenerationResult(model=request.model, tool_calls=[ToolCall(name="run_command", arguments={"argv": ["python", "--version"]})])
            return GenerationResult(model=request.model, content="Command failed.")

    result = run(AgentService(tmp_path, Provider(), command_runner=Runner()).run_autonomous(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Run check")]),
        approve_write=lambda _: False, approve_command=lambda _: True,
    ))
    outcome = result.tool_outcomes[0]
    assert outcome.command_status == "nonzero_exit"
    assert outcome.command_output_truncated
    assert "specific failure" in outcome.result


def test_command_retry_limit_stops_following_tools_in_same_batch(tmp_path):
    from forge.execution.commands import CommandResult

    class Runner:
        def __init__(self):
            self.calls = 0

        async def run(self, *args, **kwargs):
            self.calls += 1
            return CommandResult(executable="pytest", working_directory=".", exit_code=1, stdout="failed", stderr="", stdout_truncated=False, stderr_truncated=False, timed_out=False, duration_ms=1)

    class Provider:
        def __init__(self):
            self.calls = 0

        async def generate(self, request):
            self.calls += 1
            if self.calls == 1:
                return GenerationResult(model=request.model, tool_calls=[
                    ToolCall(name="run_command", arguments={"argv": ["pytest"]}),
                    ToolCall(name="run_command", arguments={"argv": ["pytest"], "timeout_seconds": 60}),
                    ToolCall(name="run_command", arguments={"argv": ["pytest"]}),
                    ToolCall(name="write_file", arguments={"path": "unexpected.py", "content": "changed"}),
                ])
            assert not request.tools
            return GenerationResult(model=request.model, content="Checks failed.")

    runner = Runner()
    result = run(AgentService(tmp_path, Provider(), command_runner=runner).run_autonomous(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Run checks")]),
        approve_write=lambda _: True, approve_command=lambda _: True,
    ))
    # The failed command is not re-run on unchanged files; a second repeat
    # stops the task and the rest of the batch is not executed.
    assert runner.calls == 1
    assert [outcome.command_status for outcome in result.tool_outcomes[:3]] == ["nonzero_exit", "repeat_blocked", "repeat_blocked"]
    assert result.stop_reason == "repeated_failed_check"
    assert not result.tool_outcomes[3].ok
    assert not (tmp_path / "unexpected.py").exists()
    assert "Verification failed; the task is not complete." in result.generation.content


def test_planned_report_distinguishes_actual_commands_and_unconfirmed_checks():
    from forge.agent import AgentTaskResult, AgentToolOutcome, ImplementationPlan, PlanExecution, PlanStep
    from forge.agent.reporting import planned_run_report

    plan = ImplementationPlan(task_summary="Fix", steps=[PlanStep(id="step-1", summary="Change", paths=["app.py"], verification=["Run tests"])])
    result = AgentTaskResult(
        generation=GenerationResult(model="test", content="All tests passed."),
        workspace_root=".", context_paths=[], plan_execution=PlanExecution.start(plan),
        tool_outcomes=[
            AgentToolOutcome(name="write_file", ok=True, result="unchanged", observed_paths=["app.py"], write_changed=False),
            AgentToolOutcome(name="run_command", ok=False, result="failed", command_argv=["pytest"], command_cwd=".", command_status="nonzero_exit", command_exit_code=1),
            AgentToolOutcome(name="run_command", ok=False, result="denied", command_argv=["pytest"], command_cwd=".", command_status="approval_denied"),
        ],
    )
    report = planned_run_report(result)
    assert report["modified_files"] == []
    assert report["unchanged_files"] == ["app.py"]
    assert [item["status"] for item in report["commands"]] == ["nonzero_exit", "approval_denied"]
    assert report["commands"][0]["failure_hint"]["category"] == "unknown"
    assert report["commands"][1]["failure_hint"] is None
    assert report["planned_checks_unconfirmed"] == [{"step_id": "step-1", "description": "Run tests"}]
    assert "All tests passed" not in str(report)


def test_bound_verification_records_the_exact_command_result_against_its_criterion(tmp_path):
    from forge.agent import ImplementationPlan, PlanStep
    from forge.agent.planning import PlanVerification
    from forge.execution.commands import CommandResult

    (tmp_path / "app.py").write_text("before\n", encoding="utf-8")
    (tmp_path / "test_app.py").write_text("def test_app(): pass\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["pytest"]\n', encoding="utf-8")
    check = PlanVerification(criterion="Tests pass", argv=["pytest", "--", "test_app.py"], cwd=".")
    plan = ImplementationPlan(
        task_summary="Fix",
        acceptance_criteria=["Tests pass"],
        steps=[
            PlanStep(id="step-1", summary="Edit", paths=["app.py"], acceptance_criteria=["Tests pass"], verification_commands=[check]),
            PlanStep(id="step-2", summary="Adjust the test", paths=["test_app.py"]),
        ],
    )

    class Runner:
        def __init__(self): self.attempts = 0
        async def run(self, argv, *, approve, cwd, timeout_seconds):
            assert approve(object()) and argv == check.argv and cwd == "."
            self.attempts += 1
            return CommandResult(executable="pytest", working_directory=".", exit_code=1 if self.attempts == 1 else 0, stdout="", stderr="failed" if self.attempts == 1 else "", stdout_truncated=False, stderr_truncated=False, timed_out=False, duration_ms=1)

    class Provider:
        def __init__(self): self.turn = 0
        async def generate(self, request):
            self.turn += 1
            calls = {
                1: ToolCall(name="write_file", arguments={"path": "app.py", "content": "after\n"}),
                2: ToolCall(name="run_command", arguments={"argv": check.argv, "cwd": "."}),
                3: ToolCall(name="write_file", arguments={"path": "test_app.py", "content": "def test_app(): assert True\n"}),
                4: ToolCall(name="run_command", arguments={"argv": check.argv, "cwd": "."}),
            }
            return GenerationResult(model="test", tool_calls=[calls[self.turn]]) if self.turn in calls else GenerationResult(model="test", content="Done")

    result = run(AgentService(tmp_path, Provider(), command_runner=Runner()).run_autonomous(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Fix app")], context_paths=["app.py", "test_app.py", "pyproject.toml"]),
        approve_write=lambda _: True, approve_command=lambda _: True, approved_plan=plan,
    ))
    from forge.agent.reporting import planned_run_report
    report = planned_run_report(result)
    assert [item["status"] for item in report["commands"]] == ["nonzero_exit", "passed"]
    assert report["commands"][0]["verification_binding"] == {"step_id": "step-1", "criterion": "Tests pass", "status": "nonzero_exit"}
    assert report["commands"][1]["verification_binding"] == {"step_id": "step-1", "criterion": "Tests pass", "status": "passed"}
    assert report["acceptance_criteria"] == [{"criterion": "Tests pass", "bindings": [{"step_id": "step-1", "step_state": "completed", "verification_status": "passed"}]}]


def test_suggested_checks_match_exact_command_and_latest_attempt():
    from forge.agent import AgentTaskResult, AgentToolOutcome, ImplementationPlan, PlanExecution, PlanStep
    from forge.agent.reporting import planned_run_report
    from forge.agent.verification import VerificationCandidate

    plan = ImplementationPlan(task_summary="Fix", steps=[PlanStep(id="step-1", summary="Edit", paths=["app.py"], verification=["Run tests"])])
    candidate = VerificationCandidate(argv=["pytest", "--", "test_app.py"], cwd=".", evidence=["test_app.py", "pyproject.toml"])
    def command(argv, cwd, status):
        return AgentToolOutcome(name="run_command", ok=status == "passed", result=status, command_argv=argv, command_cwd=cwd, command_status=status)
    write = AgentToolOutcome(name="write_file", ok=True, result="updated", observed_paths=["app.py"], write_changed=True)
    result = AgentTaskResult(generation=GenerationResult(model="test", content="Done"), workspace_root=".", context_paths=[], plan_execution=PlanExecution.start(plan), tool_outcomes=[])
    assert planned_run_report(result, [candidate])["suggested_checks"][0]["latest_status"] == "not_run"
    result.tool_outcomes = [command(candidate.argv, ".", "passed"), write]
    before = planned_run_report(result, [candidate])["suggested_checks"][0]
    assert before["latest_status"] == "passed" and before["attempt_after_last_recorded_write"] is False
    result.tool_outcomes += [command(candidate.argv, "other", "passed"), command(candidate.argv, ".", "approval_denied")]
    denied = planned_run_report(result, [candidate])["suggested_checks"][0]
    assert denied["latest_status"] == "approval_denied" and denied["attempts"] == 2
    assert denied["attempt_after_last_recorded_write"] is True
    result.tool_outcomes.append(command(candidate.argv, ".", "nonzero_exit"))
    assert planned_run_report(result, [candidate])["suggested_checks"][0]["latest_status"] == "nonzero_exit"
    result.tool_outcomes.append(command(candidate.argv, ".", "passed"))
    assert planned_run_report(result, [candidate])["suggested_checks"][0]["latest_status"] == "passed"
    assert planned_run_report(result, [candidate])["planned_checks_unconfirmed"]


def test_planned_cli_displays_unrun_suggestions_without_persisting_argv(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from forge.agent import AgentService, PlanPreparationResult
    from forge.agent.verification import VerificationCandidate
    from forge.cli import app
    from forge.sessions.store import SessionStore

    (tmp_path / "app.py").write_text("def greet(): pass\n", encoding="utf-8")
    plan = parse_implementation_plan(plan_json(), ["app.py"], ["greet"])
    candidate = VerificationCandidate(argv=["pytest", "--", "test_app.py"], cwd=".", evidence=["test_app.py"])

    async def prepare(self, task, *, planning_max_tokens=2048):
        return PlanPreparationResult(plan=plan, verification_candidates=[candidate])

    class Provider:
        async def generate(self, request):
            return GenerationResult(model=request.model, content="Done.")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(AgentService, "prepare_implementation_plan", prepare)
    monkeypatch.setattr("forge.cli.get_provider", lambda *_: Provider())
    result = CliRunner().invoke(app, ["--agent", "--planned", "-p", "Update app.py"], input="y\n")
    assert result.exit_code == 0, result.output
    assert '"latest_status": "not_run"' in result.output
    store = SessionStore(tmp_path)
    stored = store.get(store.list()[0].id).turns[-1].content
    assert '"latest_status": "not_run"' in stored
    assert '"argv"' not in stored


def test_planned_acceptance_record_uses_observed_report(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from forge.agent import AgentService, PlanPreparationResult
    from forge.cli import app

    (tmp_path / "app.py").write_text("def greet(): pass\n", encoding="utf-8")
    plan = parse_implementation_plan(plan_json(), ["app.py"], ["greet"])

    async def prepare(self, task, *, planning_max_tokens=2048):
        return PlanPreparationResult(plan=plan)

    class Provider:
        async def generate(self, request):
            return GenerationResult(model=request.model, content="Unverified success claim")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(AgentService, "prepare_implementation_plan", prepare)
    monkeypatch.setattr("forge.cli.get_provider", lambda *_: Provider())
    result = CliRunner().invoke(app, ["--agent", "--planned", "--acceptance-record", "record.json", "-p", "Update app.py"], input="y\n")
    assert result.exit_code == 0, result.output
    import json
    record = json.loads((tmp_path / "record.json").read_text(encoding="utf-8"))
    assert record["final_answer"] is None
    assert record["planned_run"]["preparation"]["validated"] is True
    assert record["planned_run"]["report"]["commands"] == []
    assert record["planned_run"]["report"]["modified_files"] == []


def test_planned_cli_does_not_display_or_persist_unverified_model_success(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from forge.cli import app
    from forge.sessions.store import SessionStore

    (tmp_path / "app.py").write_text("def greet(): pass\n", encoding="utf-8")

    class Provider:
        def __init__(self):
            self.calls = 0

        async def generate(self, request):
            self.calls += 1
            return GenerationResult(model=request.model, content=plan_json() if self.calls == 1 else "All tests passed.")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.cli.get_provider", lambda *_: Provider())
    result = CliRunner().invoke(app, ["--agent", "--planned", "-p", "Update app.py"], input="y\n")
    assert result.exit_code == 0, result.output
    assert "All tests passed" not in result.output
    assert "planned_checks_unconfirmed" in result.output
    store = SessionStore(tmp_path)
    assert "All tests passed" not in store.get(store.list()[0].id).turns[-1].content


def test_plan_rejects_acceptance_criterion_without_owning_step():
    import json
    payload = json.loads(plan_json())
    payload["acceptance_criteria"].append("A custom punctuation test exists.")
    plan = parse_implementation_plan(json.dumps(payload), ["app.py"], ["greet"])
    plan.resolve_criterion_ids()
    with pytest.raises(PlanValidationError, match="not owned by any step: criterion-2"):
        plan.validate_criterion_ownership()


def test_approved_plan_rendering_and_remaining_work_name_exact_verification_argv():
    import json
    from forge.agent.planning import PlanExecution
    from forge.agent.verification import VerificationCandidate

    payload = json.loads(plan_json())
    payload["acceptance_criteria"].append("The focused test passes.")
    payload["steps"].append({
        "id": "step-2", "summary": "Run the focused test.", "paths": [], "depends_on": ["step-1"],
        "criterion_ids": ["criterion-2"],
        "verification_commands": [{"criterion_id": "criterion-2", "candidate_id": "candidate-1"}],
    })
    plan = parse_implementation_plan(json.dumps(payload), ["app.py"], ["greet"])
    plan.resolve_criterion_ids()
    plan.resolve_verification_candidates([VerificationCandidate(argv=["pytest", "--", "test_app.py"], cwd=".", evidence=["test_app.py"])])
    plan.validate_criterion_ownership()

    rendered = AgentService._render_approved_plan(plan)
    assert 'argv=["pytest", "--", "test_app.py"]' in rendered

    execution = PlanExecution.start(plan)
    remaining = AgentService._remaining_plan_work(execution)
    assert "step-1 (Update greeting behavior.): write_file app.py" in remaining
    assert 'argv=["pytest", "--", "test_app.py"]' in remaining

    # A baseline pass before the planned write still leaves the check owed.
    execution.record_verification(plan.steps[1], plan.steps[1].verification_commands[0], status="passed")
    remaining = AgentService._remaining_plan_work(execution)
    assert "write_file app.py" in remaining and 'argv=["pytest", "--", "test_app.py"]' in remaining

    execution.record_write(plan.steps[0], "app.py", ok=True, result="ok")
    execution.record_verification(plan.steps[1], plan.steps[1].verification_commands[0], status="passed")
    assert AgentService._remaining_plan_work(execution) is None


def test_denied_planned_write_keeps_step_pending_for_a_reapproved_correction(tmp_path):
    (tmp_path / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")
    plan = parse_implementation_plan(plan_json(), ["app.py"], ["greet"])

    class Provider:
        def __init__(self):
            self.calls = 0

        async def generate(self, request):
            self.calls += 1
            if self.calls == 1:
                return GenerationResult(model=request.model, tool_calls=[ToolCall(name="write_file", arguments={"path": "app.py", "content": "def greet():\n    return 'wrong'\n"})])
            if self.calls == 2:
                assert "step-1 remains pending" in request.messages[-1].content
                return GenerationResult(model=request.model, tool_calls=[ToolCall(name="write_file", arguments={"path": "app.py", "content": "def greet():\n    return 'hi'\n"})])
            return GenerationResult(model=request.model, content="Done.")

    decisions = iter([False, True])
    proposals = []
    result = run(AgentService(tmp_path, Provider()).run_autonomous(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Update app.py")], context_paths=["app.py"]),
        approve_write=lambda proposal: proposals.append(proposal) or next(decisions),
        approve_command=lambda _: False,
        approved_plan=plan,
    ))
    assert len(proposals) == 2
    assert not result.tool_outcomes[0].ok and result.tool_outcomes[0].plan_step_state is None
    assert result.tool_outcomes[1].plan_step_state == "completed"
    assert result.plan_execution.steps[0].state.value == "completed"
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "def greet():\n    return 'hi'\n"


def test_check_only_step_completes_after_dependencies_and_reopens_on_failure():
    import json
    from forge.agent.planning import PlanExecution
    from forge.agent.verification import VerificationCandidate

    payload = json.loads(plan_json())
    payload["acceptance_criteria"].append("The focused test passes.")
    payload["steps"].append({
        "id": "step-2", "summary": "Run the focused test.", "paths": [], "depends_on": ["step-1"],
        "criterion_ids": ["criterion-2"],
        "verification_commands": [{"criterion_id": "criterion-2", "candidate_id": "candidate-1"}],
    })
    plan = parse_implementation_plan(json.dumps(payload), ["app.py"], ["greet"])
    plan.resolve_criterion_ids()
    plan.resolve_verification_candidates([VerificationCandidate(argv=["pytest", "--", "test_app.py"], cwd=".", evidence=["test_app.py"])])
    execution = PlanExecution.start(plan)
    check_step, check = plan.steps[1], plan.steps[1].verification_commands[0]

    execution.record_verification(check_step, check, status="passed")  # baseline before the write
    assert execution.steps[1].state.value == "pending"
    execution.record_write(plan.steps[0], "app.py", ok=True, result="ok")
    execution.record_verification(check_step, check, status="passed")
    assert execution.steps[1].state.value == "completed"
    execution.record_verification(check_step, check, status="nonzero_exit")
    assert execution.steps[1].state.value == "pending"
