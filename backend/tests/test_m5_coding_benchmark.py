import os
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
    commands = [AttemptCommandRecord(argv=case["acceptance_commands"][0], status="start_failed"), AttemptCommandRecord(argv=case["regression_commands"][0], status="passed", exit_code=0)]
    record = CodingAttemptRecord(task_id=case["id"], benchmark_version="m5-coding-1", final_files={**case["files"], **case["expected_files"]}, state_complete=True, commands=commands, tool_calls=2, recovery_of="earlier")
    monkeypatch.setattr("forge.agent.coding_benchmark._run", lambda *args, **kwargs: pytest.fail("verification was rerun"))
    result = evaluate_attempt_record(case, record)
    assert (result.verification_attempted, result.verification_executed, result.verification_completed) == (2, 1, 1)
    assert result.recovery_status == "unknown" and result.recovery_succeeded is None
    assert summarize_coding_outcomes([result])["recovery_success_rate"]["denominator"] == 0


def test_capture_includes_command_side_changes_and_deletions(tmp_path):
    from types import SimpleNamespace
    from forge.agent.coding_benchmark import attempt_record_from_planned_result
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    (tmp_path / "calc.py").write_text(case["expected_files"]["calc.py"])
    (tmp_path / "extra.txt").write_text("command output")
    result = SimpleNamespace(workspace_root=str(tmp_path), plan_execution=SimpleNamespace(plan=SimpleNamespace(steps=[]), steps=[]), tool_outcomes=[], generation=SimpleNamespace(model="mock"), recovery_limit_reached=False)
    record = attempt_record_from_planned_result(case["id"], "m5-coding-1", result)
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
    commands = [AttemptCommandRecord(argv=argv, status="passed", exit_code=0, after_last_write=False) for argv in (*case["acceptance_commands"], *case["regression_commands"])]
    record = CodingAttemptRecord(task_id=case["id"], benchmark_version="m5-coding-1", final_files={**case["files"], **case["expected_files"]}, state_complete=True, commands=commands, tool_calls=2)
    assert not evaluate_attempt_record(case, record).successful
