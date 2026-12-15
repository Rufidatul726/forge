from forge.agent.coding_benchmark import CandidateAttempt, evaluate_coding_task, load_coding_dataset, reference_attempt, run_reference_coding_benchmark, summarize_coding_outcomes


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
