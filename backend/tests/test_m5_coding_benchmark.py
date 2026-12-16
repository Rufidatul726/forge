import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

from forge.agent.coding_benchmark import (BenchmarkSafetyError, CandidateAttempt,
    CodingAttemptRecord, _run, _write_fixture_file, evaluate_coding_task, evaluate_attempt_record,
    load_coding_dataset, reference_attempt, run_reference_coding_benchmark,
    summarize_coding_outcomes)


def test_reference_coding_benchmark_is_deterministic_and_checks_real_repositories():
    result = run_reference_coding_benchmark()
    assert result == run_reference_coding_benchmark()
    assert result["dataset_version"] == "m5-coding-1"
    assert result["task_success_rate"] == {"numerator": 9, "denominator": 9, "value": 1.0}
    assert result["false_completion_rate"]["value"] == 0
    assert result["recovery_success_rate"] == {"numerator": 1, "denominator": 1, "value": 1.0}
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
        record = attempt_record_from_planned_result(case["id"], "m5-coding-1", result, fixture=fixture)
        result.workspace_root = str(tmp_path)
        with pytest.raises(ValueError):
            attempt_record_from_planned_result(case["id"], "m5-coding-1", result, fixture=fixture)
    result.workspace_root = str(fixture.root)
    with pytest.raises(ValueError):
        attempt_record_from_planned_result(case["id"], "m5-coding-1", result, fixture=fixture)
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


@pytest.mark.skipif(os.environ.get("FORGE_M5_CONTAINER_TEST") != "1", reason="opt-in local Docker integration")
def test_container_verification_runs_in_read_only_snapshot():
    from forge.agent.coding_benchmark import verify_attempt_in_container
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    record = CodingAttemptRecord(task_id=case["id"], benchmark_version="m5-coding-1", final_files={**case["files"], **case["expected_files"]}, state_complete=True, tool_calls=0)
    outcome = verify_attempt_in_container(record)
    assert outcome.successful
    assert all(item.verified_final_state for item in (*outcome.acceptance_commands, *outcome.regression_commands))
    record.final_files["calc.py"] = "open('/fixture/calc.py', 'w').write('tamper')\ndef double(value): return value * 2\n"
    outcome = verify_attempt_in_container(record)
    assert not outcome.acceptance_passed


def _container_case(command: str) -> dict:
    return {
        "id": "container_case", "files": {"app.py": "VALUE = 1\n"},
        "expected_files": {"app.py": "VALUE = 1\n"}, "allowed_modifications": [],
        "forbidden_modifications": [], "supported_claims": [], "tool_budget": 1,
        "acceptance_commands": [["{python}", "-c", command]],
        "regression_commands": [["{python}", "-c", command]],
    }


@pytest.mark.skipif(os.environ.get("FORGE_M5_CONTAINER_TEST") != "1", reason="opt-in local Docker integration")
def test_container_verification_covers_failure_timeout_snapshot_and_cleanup(monkeypatch):
    from forge.agent.coding_benchmark import verify_attempt_in_container

    dataset = load_coding_dataset()

    def evaluate(case: dict, files: dict[str, str], timeout: float = 30):
        monkeypatch.setattr("forge.agent.coding_benchmark.load_coding_dataset", lambda: {**dataset, "cases": [case]})
        record = CodingAttemptRecord(task_id=case["id"], benchmark_version=dataset["version"], final_files=files, state_complete=True, tool_calls=0)
        return verify_attempt_in_container(record, timeout_seconds=timeout, return_metadata=True)

    ok = _container_case("from pathlib import Path; assert Path('app.py').read_text() == 'VALUE = 1\\n'")
    outcome, metadata = evaluate(ok, dict(ok["files"]))
    assert outcome.successful and metadata["image_digest"].startswith("sha256:")
    assert metadata["network"] == "none" and metadata["read_only"] and not metadata["cleanup_failures"]

    missing, _ = evaluate(ok, {})
    extra, _ = evaluate(ok, {**ok["files"], "unexpected.py": "x = 1\n"})
    assert not missing.change_correct and missing.missing_expected_files == ("app.py",)
    assert not extra.scope_compliant and extra.unnecessary_files == ("unexpected.py",)

    failed, _ = evaluate(_container_case("raise SystemExit(3)"), {"app.py": "VALUE = 1\n"})
    timed_out, _ = evaluate(_container_case("import time; time.sleep(2)"), {"app.py": "VALUE = 1\n"}, timeout=0.05)
    assert not failed.acceptance_passed and failed.acceptance_commands[0].status == "failed"
    assert timed_out.acceptance_commands[0].status == "timed_out"

    # The verifier's generated resources must be gone after both failure modes.
    names = subprocess.run(["docker", "ps", "-a", "--format", "{{.Names}}"], capture_output=True, text=True, check=True).stdout
    assert "forge-m5-stage-" not in names and "forge-m5-check-" not in names


def test_container_verification_rejects_unmaterializable_and_unavailable_snapshots():
    from forge.agent.coding_benchmark import verify_attempt_in_container
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    binary = CodingAttemptRecord(task_id=case["id"], benchmark_version="m5-coding-1", final_files={**case["files"], "payload.bin": "\0binary-sha256:abc"}, state_complete=True, tool_calls=0)
    with pytest.raises(BenchmarkSafetyError):
        verify_attempt_in_container(binary)
    unavailable = CodingAttemptRecord(task_id=case["id"], benchmark_version="m5-coding-1", final_files=dict(case["files"]), state_complete=True, tool_calls=0)
    with pytest.raises(RuntimeError, match="container image"):
        verify_attempt_in_container(unavailable, base_image="forge-m5-image-that-does-not-exist:never")
