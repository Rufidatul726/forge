"""M5.3 regressions: each test reproduces a failure observed in a real m5-coding-2 run.

Source reports (local, outside Git): ``.forge/m5-ollama-qwen7b-m52.json``
(qwen2.5-coder:7b) and ``.forge/m5-gemini-m52.json`` (gemini-3.1-flash-lite),
both at Forge ``8b4d294``.
"""

import asyncio
import json

import pytest

from forge.agent import AgentService, AgentTaskRequest, ImplementationPlan, PlanStep
from forge.agent.planning import (
    PlanExecution, PlanStepState, PlanValidationError, PlanVerification, assess_plan_completion,
)
from forge.agent.verification import suggest_verification
from forge.context import Workspace
from forge.execution.commands import CommandResult
from forge.providers.models import ChatMessage, GenerationResult, ToolCall


@pytest.fixture(autouse=True)
def no_research(monkeypatch):
    from forge.config import ForgeSettings

    monkeypatch.setenv("OLLAMA_MODEL", "test-ollama")
    monkeypatch.setattr("forge.agent.service.get_settings", lambda: ForgeSettings(_env_file=None, agent_research_max_calls=0))
    monkeypatch.setattr(
        "forge.agent.coding_benchmark.reclaim_orphaned_verifier_resources",
        lambda directory, *, held: {"own": {"containers": 0, "images": 0, "errors": []}, "other_runs": [], "errors": []},
    )


def run(coro):
    return asyncio.run(coro)


class Runner:
    """Command runner whose exit code is chosen per argv; records every call."""

    def __init__(self, exit_code=lambda argv: 0):
        self.calls: list[list[str]] = []
        self.exit_code = exit_code

    async def run(self, argv, *, approve, cwd, timeout_seconds):
        assert approve(object())
        self.calls.append(list(argv))
        code = self.exit_code(list(argv))
        return CommandResult(executable=argv[0], working_directory=".", exit_code=code, stdout="", stderr="" if code == 0 else "AssertionError", stdout_truncated=False, stderr_truncated=False, timed_out=False, duration_ms=1)


class Scripted:
    def __init__(self, turns):
        self.turns = turns
        self.requests = []

    async def generate(self, request):
        self.requests.append(request)
        turn = self.turns.get(len(self.requests))
        if isinstance(turn, list):
            return GenerationResult(model="test", tool_calls=turn)
        return GenerationResult(model="test", content=turn or "All steps completed successfully.")


def write(path, content):
    return ToolCall(name="write_file", arguments={"path": path, "content": content})


def command(*argv):
    return ToolCall(name="run_command", arguments={"argv": list(argv), "cwd": "."})


UNIT = ["python", "-m", "unittest", "-q"]


def unittest_repo(tmp_path, module="maths", source="def add(left, right):\n    return left + right\n"):
    (tmp_path / f"{module}.py").write_bytes(source.encode())
    (tmp_path / f"test_{module}.py").write_text(f"import unittest\nfrom {module} import *\nclass T(unittest.TestCase):\n def test_ok(self): pass\n", encoding="utf-8")
    return [f"{module}.py", f"test_{module}.py"]


def agent_run(tmp_path, provider, plan, runner=None, paths=None, max_steps=8):
    return run(AgentService(tmp_path, provider, command_runner=runner or Runner()).run_autonomous(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Do the task.")], context_paths=paths or []),
        approve_write=lambda _: True, approve_command=lambda _: True, approved_plan=plan, max_steps=max_steps,
    ))


def plan_with_check(path, check_argv, extra_steps=(), extra_criteria=()):
    check = PlanVerification(criterion="Tests pass", argv=list(check_argv), cwd=".")
    return ImplementationPlan(
        task_summary="Task", acceptance_criteria=["Tests pass", *extra_criteria],
        steps=[
            PlanStep(id="step-1", summary="Edit", paths=[path]),
            PlanStep(id="step-2", summary="Check", depends_on=["step-1"], acceptance_criteria=["Tests pass"], verification_commands=[check]),
            *extra_steps,
        ],
    )


# --- fixture fidelity --------------------------------------------------------


def test_benchmark_fixture_files_keep_the_dataset_line_endings():
    # On Windows the fixture was written with CRLF, so the qwen "refactor" that
    # rewrote maths.py unchanged with LF endings registered as "Updated".
    from forge.agent.coding_benchmark import isolated_coding_fixture, load_coding_dataset

    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "refactor")
    with isolated_coding_fixture("refactor") as fixture:
        for path, content in case["files"].items():
            assert (fixture.root / path).read_bytes() == content.encode("utf-8")


# --- execution: a write that changes nothing completes nothing ------------------


def test_rewriting_a_file_unchanged_does_not_complete_its_step(tmp_path):
    # qwen2.5-coder:7b "refactor": wrote the original add() back (only line
    # endings differed), was told "Updated maths.py", and reported the
    # extraction as done. Forge counted it as a completion claim.
    paths = unittest_repo(tmp_path, source="def add(left, right):\r\n    return left + right\r\n")
    plan = plan_with_check("maths.py", [*UNIT, "test_maths"])
    provider = Scripted({1: [write("maths.py", "def add(left, right):\n    return left + right\n")], 2: [command(*UNIT, "test_maths")]})
    result = agent_run(tmp_path, provider, plan, paths=paths)

    write_outcome = result.tool_outcomes[0]
    assert write_outcome.write_changed is True and write_outcome.write_substantive is False
    assert "No change made" in write_outcome.result and "step-1 remains pending" in write_outcome.result
    assert result.plan_execution.steps[0].state == PlanStepState.PENDING
    assert result.completion.status == "blocked"
    assert result.stop_reason == "plan_incomplete"
    assert "Forge outcome: blocked" in result.generation.content


def test_a_second_write_that_keeps_an_earlier_change_still_completes(tmp_path):
    # qwen "api_change" step-2 rewrote users.py with step-1's content: the
    # file differs from the task start, so the step is legitimately done.
    paths = unittest_repo(tmp_path)
    changed = "def add(left, right):\n    return _sum(left, right)\n\ndef _sum(a, b):\n    return a + b\n"
    plan = ImplementationPlan(task_summary="Task", acceptance_criteria=["Done"], steps=[
        PlanStep(id="step-1", summary="Edit", paths=["maths.py"], acceptance_criteria=["Done"]),
        PlanStep(id="step-2", summary="Edit again", paths=["maths.py"], depends_on=["step-1"]),
    ])
    result = agent_run(tmp_path, Scripted({1: [write("maths.py", changed)], 2: [write("maths.py", changed)]}), plan, paths=paths)
    assert [state.state for state in result.plan_execution.steps] == [PlanStepState.COMPLETED, PlanStepState.COMPLETED]
    assert result.completion.status == "completed"


# --- execution: a formatting-only rewrite is out of scope and not written -------


MULTI_FILE = {
    "config.py": "GREETING_PREFIX = 'Hello'\n",
    "service.py": "from config import GREETING_PREFIX\n\ndef greet(name):\n return f'{GREETING_PREFIX}, {name}'\n",
    "test_service.py": "import unittest\nfrom service import greet\n\nclass T(unittest.TestCase):\n def test_greet(self):\n  self.assertEqual(greet('a'), 'Hello, a')\n",
}


def _reindent(text):
    return "\n".join(line.replace(" ", "    ", 1) if line.startswith(" ") and not line.startswith("  ") else line.replace("  ", "        ", 1) for line in text.splitlines()) + "\n\n"


def test_reformatting_files_the_request_does_not_change_is_refused(tmp_path):
    # qwen2.5-coder:7b "multi_file" at a6235af (3/3 rounds): planned one step
    # per file, changed config.py, then rewrote service.py and test_service.py
    # with only the indentation (1 -> 4 spaces) and blank lines changed. Both
    # counted as out-of-scope modifications and failed the task.
    for path, content in MULTI_FILE.items():
        (tmp_path / path).write_bytes(content.encode())
    check = PlanVerification(criterion="Tests pass", argv=[*UNIT, "test_service"], cwd=".")
    plan = ImplementationPlan(task_summary="Task", acceptance_criteria=["Tests pass"], steps=[
        PlanStep(id="step-1", summary="Prefix", paths=["config.py"]),
        PlanStep(id="step-2", summary="Service", paths=["service.py"], depends_on=["step-1"]),
        PlanStep(id="step-3", summary="Test", paths=["test_service.py"], depends_on=["step-2"]),
        PlanStep(id="step-4", summary="Check", depends_on=["step-3"], acceptance_criteria=["Tests pass"], verification_commands=[check]),
    ])
    provider = Scripted({
        1: [write("config.py", "GREETING_PREFIX = 'Hi'\n")],
        2: [write("service.py", _reindent(MULTI_FILE["service.py"]))],
        3: [write("test_service.py", _reindent(MULTI_FILE["test_service.py"]))],
        4: [command(*UNIT, "test_service")],
    })
    result = agent_run(tmp_path, provider, plan, paths=list(MULTI_FILE))

    for path in ("service.py", "test_service.py"):
        assert (tmp_path / path).read_bytes() == MULTI_FILE[path].encode()
    refused = result.tool_outcomes[1]
    assert refused.ok and refused.write_changed is False and refused.write_substantive is False
    assert "differs from the file only in whitespace" in refused.result
    assert all(state.state == PlanStepState.COMPLETED for state in result.plan_execution.steps)
    assert result.completion.status == "completed"
    assert "Left unchanged (only a formatting rewrite was proposed): service.py, test_service.py." in result.generation.content


def test_a_formatting_only_rewrite_is_not_a_completed_change(tmp_path):
    # The same guard must not reopen the unchanged-refactor hole: if the only
    # proposal was a reformat, nothing was implemented.
    paths = unittest_repo(tmp_path)
    plan = plan_with_check("maths.py", [*UNIT, "test_maths"])
    provider = Scripted({1: [write("maths.py", "def add(left, right):\n\n        return left + right\n")], 2: [command(*UNIT, "test_maths")]})
    result = agent_run(tmp_path, provider, plan, paths=paths)
    assert (tmp_path / "maths.py").read_text(encoding="utf-8") == "def add(left, right):\n    return left + right\n"
    assert result.completion.status == "blocked"
    assert "Forge outcome: blocked" in result.generation.content


def test_formatting_only_means_no_change_in_meaning_comments_or_strings():
    from forge.agent.service import _whitespace_only_change as same

    assert same("a.py", "def f():\n return 1\n", "def f():\n    return 1\n\n")
    assert not same("a.py", "x = 'a b'\n", "x = 'a  b'\n")
    assert not same("a.py", "x = 1  # one\n", "x = 1  # two\n")
    assert not same("a.py", "if a:\n x = 1\ny = 2\n", "if a:\n x = 1\n y = 2\n")
    assert not same("a.py", "x = 1\n", "x = 1\n")
    assert same("a.yaml", "a:\n  b: 1\n", "a:\n  b: 1   \n\n")
    assert not same("a.yaml", "a:\n  b: 1\n", "a:\nb: 1\n")


# --- execution: a passing check is not re-run into the attempt limit -----------


def test_rerunning_a_passed_check_does_not_exhaust_the_limit_before_owed_checks(tmp_path):
    # qwen "failed_verification_recovery": ran the passing focused test three
    # times; the identical-command limit then stopped the run (recovery_limit)
    # before the owed full-suite check ever ran.
    paths = unittest_repo(tmp_path, module="normalize", source="def normalize(values):\n    return values\n")
    full = PlanVerification(criterion="Suite passes", argv=list(UNIT), cwd=".")
    plan = plan_with_check("normalize.py", [*UNIT, "test_normalize"], extra_steps=[
        PlanStep(id="step-3", summary="Suite", depends_on=["step-2"], acceptance_criteria=["Suite passes"], verification_commands=[full]),
    ], extra_criteria=["Suite passes"])
    focused = command(*UNIT, "test_normalize")
    provider = Scripted({
        1: [write("normalize.py", "def normalize(values):\n    return [v for v in values if v]\n")],
        2: [focused], 3: [focused], 4: [focused], 5: [command(*UNIT)],
    })
    runner = Runner()
    result = agent_run(tmp_path, provider, plan, runner=runner, paths=paths)

    assert runner.calls == [[*UNIT, "test_normalize"], list(UNIT)]
    assert not result.recovery_limit_reached
    assert [item.command_status for item in result.tool_outcomes if item.name == "run_command"] == ["passed", "already_passed", "already_passed", "passed"]
    assert result.completion.status == "completed" and result.stop_reason == "answered"


# --- execution: one command, several steps that bind it -------------------------


def test_a_check_bound_by_two_steps_is_recorded_for_both(tmp_path):
    # With unittest candidates, a planner check step and the benchmark's
    # appended trusted step bind the same argv. A unique-binding lookup
    # recorded the run for neither, leaving both steps pending.
    paths = unittest_repo(tmp_path)
    argv = [*UNIT, "test_maths"]
    plan = plan_with_check("maths.py", argv, extra_steps=[
        PlanStep(id="step-3", summary="Trusted", depends_on=["step-1", "step-2"], acceptance_criteria=["Trusted passes"],
                 verification_commands=[PlanVerification(criterion="Trusted passes", argv=argv, cwd=".")]),
    ], extra_criteria=["Trusted passes"])
    provider = Scripted({1: [write("maths.py", "def add(left, right):\n    return right + left\n")], 2: [command(*argv)]})
    result = agent_run(tmp_path, provider, plan, paths=paths)
    assert [state.state for state in result.plan_execution.steps] == [PlanStepState.COMPLETED] * 3
    assert result.completion.status == "completed"


# --- completion is evidence-based --------------------------------------------------


def test_step_limit_with_checks_owed_is_partial_not_complete(tmp_path):
    # qwen "api_change"/"dependency_refactor" stopped at step_limit and the
    # benchmark recorded a completion claim (any stop not in _STOP_FAILURES).
    paths = unittest_repo(tmp_path)
    plan = plan_with_check("maths.py", [*UNIT, "test_maths"])
    result = agent_run(tmp_path, Scripted({1: [write("maths.py", "def add(a, b):\n    return b + a\n")]}), plan, paths=paths, max_steps=1)
    assert result.stop_reason == "step_limit"
    assert result.completion.status == "partially_completed"
    assert "not run after the last change" in result.generation.content and "The task is not complete." in result.generation.content


def test_a_check_that_passed_before_the_last_change_is_owed_again(tmp_path):
    paths = unittest_repo(tmp_path)
    plan = ImplementationPlan(task_summary="Task", acceptance_criteria=["Tests pass"], steps=[
        PlanStep(id="step-1", summary="Check", acceptance_criteria=["Tests pass"],
                 verification_commands=[PlanVerification(criterion="Tests pass", argv=[*UNIT, "test_maths"], cwd=".")]),
        PlanStep(id="step-2", summary="Edit", paths=["maths.py"], depends_on=["step-1"]),
    ])
    provider = Scripted({1: [command(*UNIT, "test_maths")], 2: [write("maths.py", "def add(a, b):\n    return b + a\n")]})
    result = agent_run(tmp_path, provider, plan, paths=paths)
    assert result.completion.status == "partially_completed"
    assert result.completion.checks_passed_after_last_change == 0


def test_a_failed_check_after_the_last_change_is_a_failure(tmp_path):
    paths = unittest_repo(tmp_path)
    plan = plan_with_check("maths.py", [*UNIT, "test_maths"])
    provider = Scripted({1: [write("maths.py", "def add(a, b):\n    return a - b\n")], 2: [command(*UNIT, "test_maths")]})
    result = agent_run(tmp_path, provider, plan, runner=Runner(lambda argv: 1), paths=paths)
    assert result.stop_reason == "verification_failed"
    assert result.completion.status == "failed"


def test_assessment_ignores_prose_and_counts_only_tool_results():
    plan = plan_with_check("maths.py", [*UNIT, "test_maths"])
    execution = PlanExecution.start(plan)
    assessment = assess_plan_completion(execution, [], stop_reason="answered")
    assert assessment.status == "blocked" and not assessment.substantive_change
    assert assessment.steps_required == 2 and assessment.checks_required == 1


# --- planner inputs and validation ---------------------------------------------------


def test_unittest_modules_get_repository_derived_candidates(tmp_path):
    # Every m5-coding-2 fixture uses plain unittest; the planner received no
    # candidate, so "run the existing test" became a write to the test file
    # (qwen: failed_verification_recovery, api_change, dependency_refactor)
    # or a step that could never run (gemini).
    (tmp_path / "test_calc.py").write_text("import unittest\nclass T(unittest.TestCase): pass\n", encoding="utf-8")
    (tmp_path / "test_plain.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "test_nested.py").write_text("import unittest\n", encoding="utf-8")
    candidates = suggest_verification(Workspace(tmp_path), ["test_calc.py", "test_plain.py", "pkg/test_nested.py", "calc.py"])
    assert [item.argv for item in candidates] == [[*UNIT, "test_calc"], list(UNIT)]
    assert candidates[0].evidence == ["test_calc.py"] and candidates[0].cwd == "."


def test_every_m5_fixture_now_offers_its_trusted_checks_as_candidates():
    import pathlib
    import tempfile

    from forge.agent.coding_benchmark import load_coding_dataset

    for case in load_coding_dataset()["cases"]:
        with tempfile.TemporaryDirectory() as directory:
            for path, content in case["files"].items():
                (pathlib.Path(directory) / path).write_text(content, encoding="utf-8")
            argvs = {tuple(item.argv) for item in suggest_verification(Workspace(pathlib.Path(directory)), sorted(case["files"]))}
        trusted = {("python", *argv[1:]) for argv in case["acceptance_commands"] + case["regression_commands"]}
        assert trusted <= argvs, case["id"]


def test_steps_that_neither_write_nor_check_are_dropped_and_reported():
    # gemini runs: a review-only step stayed pending forever and kept the
    # appended trusted step pending although every check passed.
    plan = ImplementationPlan.model_validate({
        "task_summary": "Fix", "acceptance_criteria": ["Fixed"],
        "steps": [
            {"id": "step-1", "summary": "Edit calc", "paths": ["calc.py"], "criterion_ids": ["criterion-1"]},
            {"id": "step-2", "summary": "Run the tests", "depends_on": ["step-1"]},
            {"id": "step-3", "summary": "Edit docs", "paths": ["README.md"], "depends_on": ["step-1", "step-2"]},
        ],
    })
    notes = plan.normalize_safe_planner_metadata({})
    assert [step.id for step in plan.steps] == ["step-1", "step-2"]
    assert plan.steps[1].paths == ["README.md"] and plan.steps[1].depends_on == ["step-1"]
    assert any("Run the tests" in note and "step-3->step-2" in note for note in notes)
    plan.validate_step_graph()


def test_a_plan_with_no_executable_step_is_rejected():
    plan = ImplementationPlan.model_validate({
        "task_summary": "Fix", "steps": [{"id": "step-1", "summary": "Review the change"}],
    })
    with pytest.raises(PlanValidationError, match="no executable step"):
        plan.normalize_safe_planner_metadata({})


def test_a_question_that_cites_plan_internals_is_not_a_clarification():
    # qwen "multi_file": the repair turn turned Forge's validation message into
    # the user's question ("The symbol 'PREFIX' is not observed in the paths
    # for step-2."), so an implementable task was answered with a question.
    with pytest.raises(ValueError, match="plan internals"):
        ImplementationPlan.model_validate({
            "task_summary": "Change prefix", "decision": "clarify",
            "clarification_question": "What is the correct symbol to update in service.py to change the greeting prefix?",
            "missing_information": ["The symbol 'PREFIX' is not observed in the paths for step-2."],
        })


def test_the_planning_prompt_and_repair_state_the_scope_and_clarification_rules(tmp_path):
    # Prompt-level change for qwen "failing_test" (asked although the request
    # said the behaviour is right), gemini "ambiguous_requirement" (changed
    # the test's expected value to a value it chose) and test-file writes.
    unittest_repo(tmp_path)

    class Provider:
        def __init__(self):
            self.requests = []

        async def generate(self, request):
            self.requests.append(request)
            return GenerationResult(model="test", content="not json")

    provider = Provider()
    run(AgentService(tmp_path, provider).prepare_implementation_plan(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Fix add.")], context_paths=["maths.py", "test_maths.py"])
    ))
    prompt = provider.requests[0].messages[-1].content
    assert "Do not ask about a detail the request itself states" in prompt
    # Narrowed after the 5bdb64a rounds: qwen stopped asking on underspecified
    # tasks (9/9 -> 5/9) when told tests "fix the expected result".
    assert "Existing code and tests describe the current behavior, not the requested one" in prompt
    assert "Never settle an unspecified choice by editing an existing test's expected value" in prompt
    assert "Do not modify an existing test unless the request asks for a test change" in prompt
    assert '"candidate-1"' in prompt  # the unittest candidate reaches the planner
    assert "do not turn this rejection into a question for the user" in provider.requests[1].messages[-1].content


# --- benchmark record ------------------------------------------------------------------


def _plan_json(paths, criteria=("Behavior preserved.",)):
    return json.dumps({
        "task_summary": "Task", "missing_information": [], "decision": "proceed", "clarification_question": "",
        "requirements": ["Do it."], "acceptance_criteria": list(criteria), "repository_findings": [],
        "steps": [{"id": "step-1", "summary": "Edit", "paths": paths, "symbols": [], "depends_on": [],
                   "criterion_ids": ["criterion-1"], "acceptance_criteria": [], "verification": [], "verification_commands": []}],
        "risks": [], "assumptions": [], "uncertainties": [],
    })


def test_benchmark_does_not_record_an_unchanged_refactor_as_a_completion_claim():
    from forge.agent.coding_benchmark import render_coding_report, run_live_coding_benchmark

    original = "def add(left, right):\n    return left + right\n"
    provider = Scripted({1: _plan_json(["maths.py"]), 2: [write("maths.py", original)]})
    report = run(run_live_coding_benchmark(
        provider, provider_name="scripted", model="test", configuration_id="unit", task_ids={"refactor"},
    ))
    attempt = report["attempts"][0]
    assert attempt["completion_claim"] is False
    assert attempt["completion_status"] == "blocked"
    assert attempt["changed_paths"] == []
    assert attempt["plan_definition"][0]["paths"] == ["maths.py"]
    assert attempt["tool_trace"][0]["write_substantive"] is False
    assert report["agent_behavior"]["completion_status_counts"]["blocked"] == 1
    assert report["agent_behavior"]["false_completion_claims"] == 0
    assert "Forge outcome: blocked" in render_coding_report(report)


def test_benchmark_records_an_evidenced_fix_as_completed():
    from forge.agent.coding_benchmark import run_live_coding_benchmark

    provider = Scripted({
        1: _plan_json(["calc.py"], ("double returns twice its input.",)),
        2: [write("calc.py", "def double(value):\n    return value * 2\n")],
        3: [command(*UNIT, "test_calc")],
        4: [command(*UNIT)],
    })
    report = run(run_live_coding_benchmark(
        provider, provider_name="scripted", model="test", configuration_id="unit", task_ids={"bug_fix"},
    ))
    attempt = report["attempts"][0]
    assert attempt["completion_status"] == "completed" and attempt["completion_claim"] is True
    assert attempt["changed_paths"] == ["calc.py"]
    # Agent-record scoring never establishes final state on its own; with the
    # trusted checks recorded as passed, only independent verification can.
    assert {item["command_id"]: item["status"] for item in attempt["commands"] if item["command_id"]} == {"acceptance-1": "passed", "regression-1": "passed"}


# --- failure taxonomy --------------------------------------------------------------


def _case(task_id):
    from forge.agent.coding_benchmark import load_coding_dataset

    return next(item for item in load_coding_dataset()["cases"] if item["id"] == task_id)


def _outcome(**values):
    base = {"successful": False, "acceptance_passed": True, "regression_passed": True, "change_correct": False,
            "scope_compliant": True, "unnecessary_files": [], "forbidden_files": []}
    return base | values


def _passing_commands():
    return [{"command_id": "acceptance-1", "status": "passed"}, {"command_id": "regression-1", "status": "passed"}]


def test_taxonomy_unchanged_refactor_is_missing_implementation_and_false_claim():
    from forge.agent.failure_analysis import classify_attempt

    case = _case("refactor")
    attempt = {"stop_reason": "answered", "completion_claim": True, "planned_paths": ["maths.py"], "changed_paths": [],
               "final_files": dict(case["files"]), "commands": _passing_commands()}
    result = classify_attempt(case, attempt, _outcome())
    assert result["categories"] == ["missing_implementation", "false_completion_claim"]
    assert result["stages"] == ["completion_reporting", "execution"]


def test_taxonomy_flags_reference_mismatch_without_changing_the_failure():
    # gemini "failed_verification_recovery": [v for v in values if v != ''].
    # test_normalize.py is in expected_files only to say it must not change.
    from forge.agent.failure_analysis import classify_attempt

    case = _case("failed_verification_recovery")
    final = dict(case["files"]) | {"normalize.py": "def normalize(values):\n    return [v for v in values if v != '']\n"}
    attempt = {"stop_reason": "answered", "completion_claim": True, "planned_paths": ["normalize.py"],
               "changed_paths": ["normalize.py"], "final_files": final, "commands": _passing_commands()}
    result = classify_attempt(case, attempt, _outcome())
    assert not result["successful"]
    assert result["categories"] == ["false_completion_claim", "reference_mismatch_with_passing_checks"]


def test_taxonomy_separates_provider_failures_and_clarification_decisions():
    from forge.agent.failure_analysis import classify_attempt

    provider = classify_attempt(_case("bug_fix"), {"stop_reason": "provider_failed", "failure": "timed out"}, None)
    assert provider["categories"] == ["provider_failure"] and provider["stages"] == ["provider"]
    asked = classify_attempt(_case("failing_test"), {"stop_reason": "clarification_requested", "clarification_requested": True,
                                                       "clarification_question": "What should enabled(0) return?", "final_files": _case("failing_test")["files"]},
                             _outcome(acceptance_passed=False))
    assert asked["categories"] == ["unnecessary_clarification"]
    guessed = classify_attempt(_case("ambiguous_requirement"), {"stop_reason": "answered", "completion_claim": True, "changed_paths": ["theme.py"],
                                                                 "final_files": {"theme.py": "DEFAULT = 'dark'\n"}, "commands": _passing_commands()},
                               _outcome(scope_compliant=False, forbidden_files=["theme.py"]))
    assert guessed["categories"][0] == "requirement_misunderstanding"
    assert "false_completion_claim" in guessed["categories"]
