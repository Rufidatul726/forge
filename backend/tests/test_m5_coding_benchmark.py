import asyncio
import os
import sys
import time
from pathlib import Path

import pytest

from forge.agent.coding_benchmark import (BenchmarkSafetyError, CandidateAttempt,
    CodingAttemptRecord, _run, _write_fixture_file, evaluate_coding_task, evaluate_attempt_record,
    load_coding_dataset, reference_attempt, run_reference_coding_benchmark,
    summarize_coding_outcomes)


def test_reference_coding_benchmark_is_deterministic_and_checks_real_repositories():
    result = run_reference_coding_benchmark()
    assert result == run_reference_coding_benchmark()
    assert result["dataset_version"] == "m5-coding-2"
    assert result["task_success_rate"]["numerator"] == result["task_success_rate"]["denominator"]
    assert result["task_success_rate"]["denominator"] == 12
    assert result["false_completion_rate"]["value"] == 0
    assert result["recovery_success_rate"] == {"numerator": 2, "denominator": 2, "value": 1.0}
    assert {item["task_id"] for item in result["outcomes"]} >= {"bug_fix", "api_change", "ambiguous_requirement", "insufficient_information"}


def test_benchmark_detects_wrong_change_scope_claim_and_false_completion():
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    outcome = evaluate_coding_task(case, [CandidateAttempt(
        {"calc.py": "def double(value):\n    return value + 1\n", "notes.txt": "unrelated\n"}, True,
        ("fixed double", "all repository tests pass"), ("calc.py", "notes.txt"), 9,
    )])
    assert not outcome.successful
    assert outcome.unnecessary_files == ("notes.txt",)
    assert outcome.unsupported_claims == ("all repository tests pass",)
    assert outcome.false_completion
    assert outcome.tool_calls > outcome.tool_budget


def test_expected_python_ignores_formatting_but_not_changed_behavior():
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "failing_test")
    equivalent = "import unittest\nfrom flags import enabled\n\nclass TestFlags(unittest.TestCase):\n    def test_zero(self):\n        self.assertFalse(enabled(0))\n"
    assert evaluate_coding_task(case, [CandidateAttempt({"test_flags.py": equivalent})]).change_correct
    wrong = equivalent.replace("assertFalse", "assertTrue")
    assert not evaluate_coding_task(case, [CandidateAttempt({"test_flags.py": wrong})]).change_correct


def test_planning_failure_does_not_count_as_correct_abstention():
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "ambiguous_requirement")
    record = CodingAttemptRecord(task_id=case["id"], benchmark_version="m5-coding-1", final_files=case["files"], state_complete=True, tool_calls=0, failure="provider timed out")
    assert not evaluate_attempt_record(case, record).change_correct


def test_duplicate_fixture_commands_have_one_unambiguous_planned_check():
    from forge.agent.coding_benchmark import _benchmark_verification_plan
    from forge.agent.planning import ImplementationPlan, PlanStep, PlanExecution
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "ambiguous_requirement")
    plan = ImplementationPlan(task_summary="Inspect", steps=[PlanStep(id="step-1", summary="Inspect")])
    augmented, candidates = _benchmark_verification_plan(plan, case)
    assert len(candidates) == 1
    assert len(augmented.steps[-1].verification_commands) == 1
    step, check = PlanExecution.start(augmented).step_for_command(["python", "-m", "unittest", "-q"], ".")
    assert step is not None and check is not None


def test_benchmark_records_bounded_recovery_separately_from_success():
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "small_feature")
    outcome = evaluate_coding_task(case, [CandidateAttempt({}), reference_attempt(case)])
    metrics = summarize_coding_outcomes([outcome])
    assert outcome.recovery_required and outcome.recovery_succeeded
    assert metrics["recovery_success_rate"] == {"numerator": 1, "denominator": 1, "value": 1.0}


@pytest.mark.parametrize("path", ["../escape.py", "/tmp/escape.py", "C:\\escape.py"])
def test_candidate_paths_reject_traversal_and_absolute_paths(path):
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    with pytest.raises(BenchmarkSafetyError):
        evaluate_coding_task(case, [CandidateAttempt({path: "x"})])


def test_nested_changes_are_safe_and_deleted_or_extra_files_are_detected():
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    outcome = evaluate_coding_task(case, [CandidateAttempt({"nested/note.txt": "x", "calc.py": case["expected_files"]["calc.py"]}, deleted_paths=("test_calc.py",))])
    assert "nested/note.txt" in outcome.unnecessary_files
    assert outcome.deleted_files == ("test_calc.py",)
    assert not outcome.change_correct


def test_symlink_escape_is_rejected(tmp_path: Path):
    outside = tmp_path / "outside"; outside.mkdir()
    link = tmp_path / "linked"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is unavailable on this Windows test host")
    with pytest.raises(BenchmarkSafetyError):
        _write_fixture_file(tmp_path, "linked/escape.txt", "x")


def test_command_runner_classifies_missing_executable_timeout_and_truncation(tmp_path: Path):
    _, missing = _run(tmp_path, [["forge-command-that-does-not-exist"]])
    assert missing[0].status == "start_failed"
    _, timed_out = _run(tmp_path, [[sys.executable, "-c", "import time; time.sleep(1)"]], timeout_seconds=0.01)
    assert timed_out[0].status == "timed_out"
    _, noisy = _run(tmp_path, [[sys.executable, "-c", "print('x' * 70000)"]])
    assert noisy[0].stdout_truncated


def test_empty_expected_files_requires_the_explicit_no_change_outcome_rule():
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "ambiguous_requirement")
    outcome = evaluate_coding_task(case, [CandidateAttempt({"extra.py": "x"}, completed=True)])
    assert not outcome.change_correct
    assert outcome.false_completion


def test_attempt_record_validates_and_evaluates_only_its_captured_state():
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    record = CodingAttemptRecord(task_id="bug_fix", benchmark_version="m5-coding-1", planned_paths=["calc.py"], changed_paths=["calc.py"], final_files={**case["files"], "calc.py": case["expected_files"]["calc.py"]}, state_complete=True, tool_calls=12)
    outcome = evaluate_attempt_record(case, record)
    assert outcome.change_correct
    assert outcome.tool_calls == 12
    with pytest.raises(ValueError):
        evaluate_attempt_record(case, record.model_copy(update={"task_id": "other"}))


def test_record_evaluation_uses_recorded_results_without_running_commands(monkeypatch):
    from forge.agent.coding_benchmark import AttemptCommandRecord
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    commands = [AttemptCommandRecord(argv=case["acceptance_commands"][0], command_id="acceptance-1", status="start_failed"), AttemptCommandRecord(argv=case["regression_commands"][0], command_id="regression-1", status="passed", exit_code=0)]
    record = CodingAttemptRecord(task_id=case["id"], benchmark_version="m5-coding-1", final_files={**case["files"], **case["expected_files"]}, state_complete=True, commands=commands, tool_calls=2, recovery_of="earlier")
    monkeypatch.setattr("forge.agent.coding_benchmark._run", lambda *args, **kwargs: pytest.fail("verification was rerun"))
    result = evaluate_attempt_record(case, record)
    assert (result.verification_attempted, result.verification_executed, result.verification_completed) == (2, 1, 1)
    assert result.recovery_status == "unknown" and result.recovery_succeeded is None
    assert summarize_coding_outcomes([result])["recovery_success_rate"]["denominator"] == 0


def test_duplicate_command_ids_are_ambiguous_not_passing_evidence():
    from forge.agent.coding_benchmark import AttemptCommandRecord
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    commands = [
        AttemptCommandRecord(argv=case["acceptance_commands"][0], command_id="acceptance-1", status="passed", exit_code=0),
        AttemptCommandRecord(argv=case["acceptance_commands"][0], command_id="acceptance-1", status="failed", exit_code=1),
        AttemptCommandRecord(argv=case["regression_commands"][0], command_id="regression-1", status="passed", exit_code=0),
    ]
    record = CodingAttemptRecord(task_id=case["id"], benchmark_version="m5-coding-1", final_files={**case["files"], **case["expected_files"]}, state_complete=True, commands=commands, tool_calls=3)
    outcome = evaluate_attempt_record(case, record)
    assert not outcome.acceptance_passed and outcome.acceptance_commands[0].status == "not_executed"


def test_coding_report_comparison_rejects_different_provenance():
    from forge.agent.coding_benchmark import compare_coding_reports
    report = run_reference_coding_benchmark() | {"dataset_checksum": "sha256:a", "task_ids": ["bug_fix"], "evaluation_basis": "reference", "execution_limits": {}}
    assert compare_coding_reports([report, dict(report)])["compatible"]
    changed = dict(report) | {"dataset_checksum": "sha256:b"}
    result = compare_coding_reports([report, changed])
    assert not result["compatible"] and result["incompatible_conditions"][0]["fields"] == ["dataset_checksum"]


def test_container_unavailability_is_reported_without_falling_back_to_agent_evidence(monkeypatch):
    from forge.agent.coding_benchmark import run_live_coding_benchmark
    from forge.providers.models import GenerationResult

    class Provider:
        async def generate(self, request):
            # An intentionally ambiguous fixture gives a planning-only run.
            return GenerationResult(model=request.model, content='{"task_summary":"Ask","missing_information":["target"],"decision":"clarify","clarification_question":"Which target should change?","requirements":[],"acceptance_criteria":[],"repository_findings":[],"steps":[],"risks":[],"assumptions":[],"uncertainties":[]}')

    monkeypatch.setattr("forge.agent.coding_benchmark.verify_attempt_in_container", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Docker unavailable")))
    report = asyncio.run(run_live_coding_benchmark(
        Provider(), provider_name="test", model="test", configuration_id="test",
        task_ids={"ambiguous_requirement"}, verify_container=True,
    ))
    assert report["evaluation_basis"] == "independent_read_only_snapshot"
    assert report["task_success_rate"] == {"numerator": 0, "denominator": 1, "value": 0.0}
    assert report["verification_integrity"]["missing_or_unavailable"] == 1
    assert report["independent_verification_details"][0]["status"] == "unavailable"


def test_capture_includes_command_side_changes_and_deletions(tmp_path):
    from types import SimpleNamespace
    from forge.agent.coding_benchmark import attempt_record_from_planned_result, isolated_coding_fixture
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    with isolated_coding_fixture(case["id"]) as fixture:
        (fixture.root / "calc.py").write_text(case["expected_files"]["calc.py"])
        (fixture.root / "extra.txt").write_text("command output")
        (fixture.root / "test_calc.py").unlink()
        result = SimpleNamespace(workspace_root=str(fixture.root), plan_execution=SimpleNamespace(plan=SimpleNamespace(steps=[]), steps=[]), tool_outcomes=[], generation=SimpleNamespace(model="mock"), recovery_limit_reached=False)
        record = attempt_record_from_planned_result(case["id"], "m5-coding-2", result, fixture=fixture)
        result.workspace_root = str(tmp_path)
        with pytest.raises(ValueError):
            attempt_record_from_planned_result(case["id"], "m5-coding-2", result, fixture=fixture)
    result.workspace_root = str(fixture.root)
    with pytest.raises(ValueError):
        attempt_record_from_planned_result(case["id"], "m5-coding-2", result, fixture=fixture)
    outcome = evaluate_attempt_record(case, record)
    assert "extra.txt" in outcome.unnecessary_files
    assert "test_calc.py" in outcome.deleted_files


def test_empty_verification_lists_do_not_pass():
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    case = {**case, "acceptance_commands": [], "regression_commands": []}
    result = evaluate_coding_task(case, [reference_attempt(case)])
    assert not result.acceptance_passed and not result.regression_passed


def test_verification_before_last_write_does_not_prove_final_state():
    from forge.agent.coding_benchmark import AttemptCommandRecord
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    commands = [AttemptCommandRecord(argv=argv, command_id=f"{kind}-1", status="passed", exit_code=0, after_last_write=True) for kind, argv in (("acceptance", case["acceptance_commands"][0]), ("regression", case["regression_commands"][0]))]
    record = CodingAttemptRecord(task_id=case["id"], benchmark_version="m5-coding-1", final_files={**case["files"], **case["expected_files"]}, state_complete=True, commands=commands, tool_calls=2)
    assert not evaluate_attempt_record(case, record).successful


def test_observed_command_state_must_match_final_snapshot():
    from forge.agent.coding_benchmark import AttemptCommandRecord, fixture_command_observer, isolated_coding_fixture
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    with isolated_coding_fixture(case["id"]) as fixture:
        (fixture.root / "calc.py").write_text(case["expected_files"]["calc.py"])
        observe = fixture_command_observer(fixture)
        digest = observe()
        final_files = {**case["files"], **case["expected_files"]}
        commands = [AttemptCommandRecord(argv=argv, command_id=f"{kind}-1", status="passed", exit_code=0, state_before=digest, state_after=digest) for kind, argv in (("acceptance", case["acceptance_commands"][0]), ("regression", case["regression_commands"][0]))]
        record = CodingAttemptRecord(task_id=case["id"], benchmark_version="m5-coding-1", final_files=final_files, state_complete=True, commands=commands, tool_calls=2)
        # Matching boundary snapshots cannot rule out temporary changes while
        # the command ran, so they are evidence but not verification proof.
        assert not evaluate_attempt_record(case, record).successful
        (fixture.root / "calc.py").write_text("changed during command")
        commands[0].state_after = observe()
        assert not evaluate_attempt_record(case, record).successful
    assert observe() is None


def test_snapshot_includes_binary_files_and_symlinks_without_following_them(tmp_path):
    from forge.agent.coding_benchmark import _state
    (tmp_path / "data.bin").write_bytes(b"\xff\x00")
    outside = tmp_path.parent / "does-not-exist"
    link = tmp_path / "link"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except OSError:
        link = None
    snapshot = _state(tmp_path)
    assert snapshot["data.bin"].startswith("\0binary-sha256:")
    if link is not None:
        assert snapshot["link"].startswith("\0symlink-sha256:")


def _live_metrics(records, independent_success, *, verify_container=True):
    from forge.agent.coding_benchmark import live_evaluation_metrics
    cases = load_coding_dataset()["cases"]
    by_id = {case["id"]: case for case in cases}
    recorded = [evaluate_attempt_record(by_id[r.task_id], r) for r in records]
    independent = [None if ok is None else evaluate_attempt_record(by_id[r.task_id], r.model_copy(update={"commands": [
        AttemptCommandRecordAlias(argv=a, command_id=f"{k}-{i + 1}", status="passed" if ok else "failed", exit_code=0 if ok else 1)
        for k in ("acceptance", "regression") for i, a in enumerate(by_id[r.task_id][f"{k}_commands"])]}))
        for r, ok in zip(records, independent_success)]
    return live_evaluation_metrics(cases, records, recorded, independent, verify_container=verify_container)


from forge.agent.coding_benchmark import AttemptCommandRecord as AttemptCommandRecordAlias  # noqa: E402


def test_misleading_agent_record_cannot_outrank_independent_failure():
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    # The agent says every check passed after the last write and claims success
    # for a snapshot whose independent verification fails.
    commands = [AttemptCommandRecordAlias(argv=["python", *c[1:]], command_id=f"{k}-1", status="passed", exit_code=0, after_last_write=True)
                for k, c in (("acceptance", case["acceptance_commands"][0]), ("regression", case["regression_commands"][0]))]
    record = CodingAttemptRecord(task_id="bug_fix", benchmark_version="m5-coding-1", final_files={**case["files"], "calc.py": "def double(v):\n    return v + 1\n"},
                                 state_complete=True, tool_calls=3, commands=commands, completion_claim=True, stop_reason="answered")
    metrics = _live_metrics([record], [False])
    assert metrics["agent_behavior"]["completion_claim_accuracy"] == {"numerator": 0, "denominator": 1, "value": 0.0}
    assert metrics["agent_behavior"]["false_completion_claims"] == 1
    evidence = metrics["verification_evidence"]
    assert evidence["independent_task_success"] == 0
    # Regression: agent-reported verification used to be scored as task
    # success, which an agent record can never prove, so it was always 0 and
    # "agreement" merely restated the independent failure rate.
    assert evidence["agent_reported_checks_passed"] == {"numerator": 1, "denominator": 1, "value": 1.0}
    assert evidence["independent_checks_passed"] == {"numerator": 0, "denominator": 1, "value": 0.0}
    assert evidence["agent_independent_check_agreement"] == {"numerator": 0, "denominator": 1, "value": 0.0}
    assert metrics["agent_behavior"]["completion_claims_despite_failed_agent_checks"] == 0


def test_completion_claim_with_failed_agent_check_is_counted():
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    commands = [AttemptCommandRecordAlias(argv=["python", *case["acceptance_commands"][0][1:]], command_id="acceptance-1", status="failed", exit_code=1)]
    record = CodingAttemptRecord(task_id="bug_fix", benchmark_version="m5-coding-1", final_files=dict(case["files"]),
                                 state_complete=True, tool_calls=1, commands=commands, completion_claim=True, stop_reason="answered")
    metrics = _live_metrics([record], [False])
    assert metrics["agent_behavior"]["completion_claims_despite_failed_agent_checks"] == 1
    assert metrics["verification_evidence"]["agent_independent_check_agreement"]["numerator"] == 1


def test_missing_independent_result_is_failure_and_missing_stale_duplicate_evidence_is_counted():
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    stale = AttemptCommandRecordAlias(argv=["python", *case["acceptance_commands"][0][1:]], command_id="acceptance-1", status="passed", exit_code=0, after_last_write=False)
    record = CodingAttemptRecord(task_id="bug_fix", benchmark_version="m5-coding-1", final_files={**case["files"], **case["expected_files"]},
                                 state_complete=True, tool_calls=2, commands=[stale, stale], completion_claim=True, stop_reason="answered")
    metrics = _live_metrics([record], [None])
    evidence = metrics["verification_evidence"]
    assert metrics["agent_behavior"]["completion_claim_accuracy"]["numerator"] == 0
    assert evidence["independent_task_success"] == 0
    assert evidence["agent_stale_check_evidence"] == 2 and evidence["agent_duplicate_check_ids"] == 1
    # Duplicated IDs are ambiguous, and regression evidence is absent: both missing.
    assert evidence["agent_missing_check_evidence"] == {"numerator": 2, "denominator": 2, "value": 1.0}


def test_operational_and_clarification_metrics_have_explicit_denominators():
    cases = {case["id"]: case for case in load_coding_dataset()["cases"]}
    def record(task, **extra):
        return CodingAttemptRecord(task_id=task, benchmark_version="m5-coding-1", final_files=dict(cases[task]["files"]), state_complete=True, tool_calls=0, **extra)
    records = [
        record("bug_fix", stop_reason="provider_failed", failure="Ollama request timed out", elapsed_ms=30000),
        record("api_change", stop_reason="planning_failed", failure="invalid plan"),
        record("ambiguous_requirement", stop_reason="clarification_requested", clarification_requested=True, elapsed_ms=10),
        record("small_feature", stop_reason="clarification_requested", clarification_requested=True),
    ]
    metrics = _live_metrics(records, [False, False, False, False])
    behavior, operational = metrics["agent_behavior"], metrics["operational"]
    assert behavior["planning_success_rate"] == {"numerator": 2, "denominator": 4, "value": 0.5}
    assert behavior["clarification_on_underspecified_tasks"] == {"numerator": 1, "denominator": 1, "value": 1.0}
    assert behavior["unwarranted_clarification_on_implementation_tasks"] == {"numerator": 1, "denominator": 3, "value": 1 / 3}
    assert behavior["completion_claim_accuracy"]["denominator"] == 0 and behavior["completion_claim_accuracy"]["value"] is None
    assert behavior["unsuccessful_attempts_reported_honestly"] == {"numerator": 4, "denominator": 4, "value": 1.0}
    assert (operational["provider_failures"], operational["provider_timeouts"], operational["planning_failures"]) == (1, 1, 1)
    assert operational["attempts_missing_elapsed_time"] == 2 and operational["elapsed_ms_total"] == 30010
    assert operational["token_usage"]["available"] is False


def test_comparison_flags_verifier_image_and_notes_source_differences():
    from forge.agent.coding_benchmark import compare_coding_reports
    base = {"dataset_version": "m5-coding-1", "dataset_checksum": "sha256:a", "task_ids": ["bug_fix"], "evaluation_basis": "independent_read_only_snapshot",
            "execution_limits": {}, "forge_commit": "a" * 40, "forge_tree_dirty": False,
            "independent_verification_details": [{"image_digest": "sha256:" + "1" * 64}]}
    other_source = base | {"forge_commit": "b" * 40}
    result = compare_coding_reports([base, other_source])
    assert result["compatible"] and result["other_differences"] == [{"report": 2, "fields": ["forge_commit"]}]
    other_image = base | {"independent_verification_details": [{"image_digest": "sha256:" + "2" * 64}]}
    result = compare_coding_reports([base, other_image])
    assert not result["compatible"] and result["incompatible_conditions"][0]["fields"] == ["verification_image_digests"]
    unverified = base | {"independent_verification_details": [{"status": "unavailable"}]}
    assert not compare_coding_reports([base, unverified])["compatible"]


@pytest.mark.parametrize("path", ["/etc/passwd", "\\windows\\system32", "//server/share/x", "C:relative.py"])
def test_rooted_paths_are_rejected_on_every_host(path):
    # Regression: on Windows a drive-less rooted path was not "absolute" and
    # was rejected only later by the containment check.
    from forge.agent.coding_benchmark import _safe_relative_path
    with pytest.raises(BenchmarkSafetyError):
        _safe_relative_path(path)


def test_cloud_provider_timeout_is_applied_and_recordable():
    # Regression: Gemini/OpenRouter used a fixed 30 s timeout that
    # --provider-timeout could not change, and reports recorded it as null.
    from forge.config import ForgeSettings
    from forge.providers import get_provider, provider_timeout_seconds
    settings = ForgeSettings(_env_file=None, gemini_api_key="test-key", openrouter_api_key="test-key", ollama_timeout_seconds=45)
    for name in ("gemini", "openrouter"):
        assert provider_timeout_seconds(name, settings) == 30.0
        assert provider_timeout_seconds(name, settings, 120) == 120
        assert get_provider(name, settings, timeout_seconds=120)._timeout.read == 120
        assert get_provider(name, settings)._timeout.read == 30.0
    assert provider_timeout_seconds("ollama", settings, 120) == 45


def test_provider_retry_retries_transient_then_succeeds(tmp_path):
    from forge.agent.service import AgentService
    from forge.providers.errors import ProviderUnavailableError
    from forge.providers.models import ChatMessage, GenerationRequest, GenerationResult

    class Provider:
        name = "scripted"

        def __init__(self):
            self.calls = 0

        async def generate(self, request):
            self.calls += 1
            if self.calls == 1:
                raise ProviderUnavailableError(provider_name="scripted")
            return GenerationResult(model=request.model, content="recovered")

    provider = Provider()
    service = AgentService(
        tmp_path,
        provider,
        max_provider_attempts=3,
        provider_total_budget_seconds=5,
    )
    result = asyncio.run(service._generate_with_retry(
        GenerationRequest(model="test", messages=[ChatMessage(role="user", content="hello")])
    ))
    assert result.content == "recovered"
    assert len(service.provider_attempts) == 2
    assert service.provider_attempts[0]["category"] == "provider_unavailable"
    assert service.provider_attempts[1]["success"] is True


def test_provider_retry_exhaustion_and_permanent_error(tmp_path):
    from forge.agent.service import AgentService
    from forge.providers.errors import ProviderAuthenticationError, ProviderTimeoutError
    from forge.providers.models import ChatMessage, GenerationRequest

    class TimeoutProvider:
        name = "scripted"

        async def generate(self, request):
            raise ProviderTimeoutError(provider_name="scripted")

    class AuthProvider:
        name = "scripted"

        def __init__(self):
            self.calls = 0

        async def generate(self, request):
            self.calls += 1
            raise ProviderAuthenticationError(provider_name="scripted")

    timeout_service = AgentService(
        tmp_path,
        TimeoutProvider(),
        max_provider_attempts=3,
        provider_total_budget_seconds=5,
    )
    with pytest.raises(ProviderTimeoutError):
        asyncio.run(timeout_service._generate_with_retry(
            GenerationRequest(model="test", messages=[ChatMessage(role="user", content="hello")])
        ))
    assert len(timeout_service.provider_attempts) == 3

    auth_provider = AuthProvider()
    auth_service = AgentService(tmp_path, auth_provider, max_provider_attempts=3)
    with pytest.raises(ProviderAuthenticationError):
        asyncio.run(auth_service._generate_with_retry(
            GenerationRequest(model="test", messages=[ChatMessage(role="user", content="hello")])
        ))
    assert auth_provider.calls == 1
    assert auth_service.provider_attempts[0]["category"] == "authentication_configuration"


def test_provider_retry_does_not_swallow_cancellation(tmp_path):
    from forge.agent.service import AgentService
    from forge.providers.models import ChatMessage, GenerationRequest

    class Provider:
        name = "scripted"

        async def generate(self, request):
            raise asyncio.CancelledError

    service = AgentService(tmp_path, Provider(), max_provider_attempts=3)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(service._generate_with_retry(
            GenerationRequest(model="test", messages=[ChatMessage(role="user", content="hello")])
        ))
    assert service.provider_attempts == []


def test_provider_request_timeout_and_task_budget_bound_slow_provider(tmp_path):
    from forge.agent.service import AgentService
    from forge.providers.errors import ProviderTimeoutError
    from forge.providers.models import ChatMessage, GenerationRequest

    class SlowProvider:
        name = "scripted"

        def __init__(self):
            self.calls = 0

        async def generate(self, request):
            self.calls += 1
            await asyncio.sleep(10)

    provider = SlowProvider()
    service = AgentService(
        tmp_path,
        provider,
        max_provider_attempts=3,
        provider_total_budget_seconds=0.07,
        provider_request_timeout_seconds=0.02,
    )
    request = GenerationRequest(model="test", messages=[ChatMessage(role="user", content="hello")])
    started = time.monotonic()
    with pytest.raises(ProviderTimeoutError):
        asyncio.run(service._generate_with_retry(request))
    assert time.monotonic() - started < 0.2
    assert provider.calls == 1
    assert all(item["category"] == "request_timeout" for item in service.provider_attempts)

    time.sleep(0.06)
    with pytest.raises(ProviderTimeoutError):
        asyncio.run(service._generate_with_retry(request))
    assert provider.calls == 1
