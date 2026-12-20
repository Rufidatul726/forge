import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from forge.agent.coding_benchmark import (BenchmarkSafetyError, CandidateAttempt,
    CodingAttemptRecord, _run, _write_fixture_file, evaluate_coding_task, evaluate_attempt_record,
    load_coding_dataset, reference_attempt, run_reference_coding_benchmark,
    summarize_coding_outcomes)


@pytest.fixture(autouse=True)
def _no_real_docker_reclaim(monkeypatch):
    """Live-run tests never touch the real Docker daemon's resources."""
    monkeypatch.setattr("forge.agent.coding_benchmark.reclaim_orphaned_verifier_resources",
                        lambda directory, *, held: {"own": {"containers": 0, "images": 0, "errors": []}, "other_runs": [], "errors": []})


def test_reference_coding_benchmark_is_deterministic_and_checks_real_repositories():
    result = run_reference_coding_benchmark()
    assert result == run_reference_coding_benchmark()
    assert result["dataset_version"] == "m5-coding-2"
    assert result["task_success_rate"]["numerator"] == result["task_success_rate"]["denominator"]
    assert result["task_success_rate"]["denominator"] == 12
    assert result["false_completion_rate"]["value"] == 0
    assert result["recovery_success_rate"] == {"numerator": 2, "denominator": 2, "value": 1.0}
    assert {item["task_id"] for item in result["outcomes"]} >= {"bug_fix", "api_change", "ambiguous_requirement", "insufficient_information"}


@pytest.mark.parametrize("returncode, result_text", [(0, "OK"), (1, "FAILED (failures=1)")])
def test_reference_report_normalizes_only_unittest_summary_time(monkeypatch, returncode, result_text):
    calls = 0

    def run_with_varying_elapsed(*args, **kwargs):
        nonlocal calls
        calls += 1
        return returncode, False, "diagnostic 1.25s\n", f"Ran 1 test in {calls / 1000:.3f}s\n\n{result_text}\n", False, False

    monkeypatch.setattr("forge.agent.coding_benchmark._run_bounded_command", run_with_varying_elapsed)
    first = run_reference_coding_benchmark()
    second = run_reference_coding_benchmark()
    assert first == second
    command = first["outcomes"][0]["acceptance_commands"][0]
    assert command["stderr"] == f"Ran 1 test in <elapsed>s\n\n{result_text}\n"
    assert command["stdout"] == "diagnostic 1.25s\n"
    assert command["status"] == ("passed" if returncode == 0 else "failed")
    assert command["exit_code"] == returncode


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


def test_command_runner_bounds_stdout_and_stderr_while_draining_both_pipes(tmp_path: Path):
    code = "import sys; sys.stdout.write('x' * 200000); sys.stderr.write('y' * 200000)"
    _, outcomes = _run(tmp_path, [[sys.executable, "-c", code]])
    outcome = outcomes[0]
    assert outcome.status == "passed"
    assert outcome.stdout == "x" * 65536 and outcome.stdout_truncated
    assert outcome.stderr == "y" * 65536 and outcome.stderr_truncated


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


def test_live_checkpoint_persists_completed_task_and_resume_does_not_rerun_it(tmp_path):
    """A cancellation leaves prior terminal evidence usable, never a pass by omission."""
    from forge.agent.coding_benchmark import LiveRunStore, run_live_coding_benchmark
    from forge.providers.models import GenerationResult

    clarification = ('{"task_summary":"Ask","missing_information":["target"],'
                     '"decision":"clarify","clarification_question":"Which target should change?",'
                     '"requirements":[],"acceptance_criteria":[],"repository_findings":[],"steps":[],"risks":[],"assumptions":[],"uncertainties":[]}')

    class InterruptedProvider:
        def __init__(self): self.calls = 0
        async def generate(self, request):
            self.calls += 1
            if self.calls == 2: raise asyncio.CancelledError()
            return GenerationResult(model=request.model, content=clarification)

    path = tmp_path / "run.json"
    provider = InterruptedProvider()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run_live_coding_benchmark(
            provider, provider_name="test", model="test", configuration_id="test",
            task_ids={"ambiguous_requirement", "small_feature"}, checkpoint_path=path,
        ))
    saved = LiveRunStore.load(path)
    assert len(saved.state["tasks"]) == 1

    class ResumedProvider:
        def __init__(self): self.calls = 0
        async def generate(self, request):
            self.calls += 1
            return GenerationResult(model=request.model, content=clarification)

    resumed = ResumedProvider()
    report = asyncio.run(run_live_coding_benchmark(
        resumed, provider_name="test", model="test", configuration_id="test",
        task_ids={"ambiguous_requirement", "small_feature"}, checkpoint_path=path, resume=True,
    ))
    assert resumed.calls == 1
    assert report["run_status"] == "completed" and report["task_counts"]["completed"] == 2


def test_live_checkpoint_corruption_and_incompatible_resume_are_rejected(tmp_path):
    from forge.agent.coding_benchmark import LiveRunStore
    path = tmp_path / "run.json"
    store = LiveRunStore.create(path=path, configuration={"model": "one"}, run_id="run")
    with pytest.raises(ValueError, match="Incompatible"):
        store.validate_resume({"model": "two"})
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt"):
        LiveRunStore.load(path)


def test_new_live_run_cannot_overwrite_existing_checkpoint(tmp_path):
    from forge.agent.coding_benchmark import LiveRunStore
    path = tmp_path / "run.json"
    LiveRunStore.create(path=path, configuration={"model": "first"}, run_id="run")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        LiveRunStore.create(path=path, configuration={"model": "second"}, run_id="run")
    assert path.read_bytes() == before


def test_live_run_lock_rejects_duplicate_and_is_released(tmp_path):
    from forge.agent.coding_benchmark import _live_run_lock
    path = tmp_path / "run.json"
    with _live_run_lock(path):
        with pytest.raises(ValueError, match="already in progress"):
            with _live_run_lock(path):
                pass
    with _live_run_lock(path):
        pass


def test_live_run_lock_excludes_another_process(tmp_path):
    from forge.agent.coding_benchmark import _live_run_lock
    path = tmp_path / "run.json"
    code = ("import sys; from pathlib import Path; "
            "from forge.agent.coding_benchmark import _live_run_lock; "
            "lock = _live_run_lock(Path(sys.argv[1])); lock.__enter__()")
    with _live_run_lock(path):
        child = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, timeout=20)
    assert child.returncode != 0 and "already in progress" in child.stderr
    child = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, timeout=20)
    assert child.returncode == 0, child.stderr


def test_live_run_lock_released_when_owner_process_terminates(tmp_path):
    from forge.agent.coding_benchmark import _live_run_lock
    path = tmp_path / "run.json"
    code = ("import sys,time; from pathlib import Path; "
            "from forge.agent.coding_benchmark import _live_run_lock; "
            "lock = _live_run_lock(Path(sys.argv[1])); lock.__enter__(); "
            "print('locked', flush=True); time.sleep(60)")
    child = subprocess.Popen([sys.executable, "-c", code, str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "locked"
        with pytest.raises(ValueError, match="already in progress"):
            with _live_run_lock(path):
                pass
    finally:
        child.terminate()
        child.communicate(timeout=20)
    with _live_run_lock(path):
        pass


@pytest.mark.skipif(os.name == "nt", reason="Windows terminate does not deliver a catchable SIGTERM")
def test_sigterm_during_provider_request_records_interruption(tmp_path):
    import signal
    from forge.agent.coding_benchmark import LiveRunStore, _live_run_lock, run_live_coding_benchmark
    path = tmp_path / "run.json"
    script = '''import asyncio,sys
from pathlib import Path
from forge.agent.coding_benchmark import run_live_coding_benchmark
class Provider:
    async def generate(self, request):
        print("provider-started", flush=True)
        await asyncio.sleep(60)
asyncio.run(run_live_coding_benchmark(Provider(), provider_name="test", model="test", configuration_id="test", task_ids={"bug_fix"}, checkpoint_path=Path(sys.argv[1])))
'''
    child = subprocess.Popen([sys.executable, "-c", script, str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "provider-started"
        child.send_signal(signal.SIGTERM)
        child.communicate(timeout=10)
        assert child.returncode != 0
        state = LiveRunStore.load(path).state
        assert state["status"] == "interrupted"
        assert state["interrupted_attempts"][0]["task_id"] == "bug_fix"
        assert state["interrupted_attempts"][0]["provider_attempts"][0]["category"] == "cancelled"
        partial = json.loads(path.with_name("run.partial-report.json").read_text(encoding="utf-8"))
        assert partial["missing_task_ids"] == ["bug_fix"]
        # communicate() reaps the subprocess; acquiring the OS lock proves its
        # shutdown also released the checkpoint for a later resume.
        with _live_run_lock(path):
            pass

        class ResumingProvider:
            async def generate(self, request):
                from forge.providers.models import GenerationResult
                return GenerationResult(model=request.model, content='{"task_summary":"Ask","missing_information":["target"],"decision":"clarify","clarification_question":"Which target should change?","requirements":[],"acceptance_criteria":[],"repository_findings":[],"steps":[],"risks":[],"assumptions":[],"uncertainties":[]}')

        report = asyncio.run(run_live_coding_benchmark(
            ResumingProvider(), provider_name="test", model="test", configuration_id="test",
            task_ids={"bug_fix"}, checkpoint_path=path, resume=True,
        ))
        assert report["run_status"] == "completed"
    finally:
        if child.poll() is None:
            child.terminate()
            child.communicate(timeout=20)


@pytest.mark.skipif(os.name == "nt", reason="Windows terminate does not deliver a catchable SIGTERM")
def test_sigterm_during_checkpoint_persistence_finishes_interruption_safely(tmp_path):
    """A signal in synchronous checkpoint I/O must not tear down its write."""
    import signal
    from forge.agent.coding_benchmark import LiveRunStore, _live_run_lock
    path = tmp_path / "run.json"
    script = '''import asyncio,sys,time
from pathlib import Path
from forge.agent import coding_benchmark
from forge.agent.coding_benchmark import LiveRunStore, run_live_coding_benchmark
original_replace = coding_benchmark._atomic_replace
delayed = False
def atomic_replace(source, target):
    global delayed
    if Path(target) == Path(sys.argv[1]) and not delayed and b'"request_in_flight": {' in Path(source).read_bytes():
        delayed = True
        print("checkpoint-saving", flush=True)
        time.sleep(0.5)
    return original_replace(source, target)
coding_benchmark._atomic_replace = atomic_replace
class Provider:
    async def generate(self, request):
        await asyncio.sleep(60)
asyncio.run(run_live_coding_benchmark(Provider(), provider_name="test", model="test", configuration_id="test", task_ids={"bug_fix"}, checkpoint_path=Path(sys.argv[1])))
'''
    child = subprocess.Popen([sys.executable, "-c", script, str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "checkpoint-saving"
        child.send_signal(signal.SIGTERM)
        child.communicate(timeout=10)
        state = LiveRunStore.load(path).state
        assert state["status"] == "interrupted"
        assert state["interrupted_attempts"][0]["task_id"] == "bug_fix"
        with _live_run_lock(path):
            pass
    finally:
        if child.poll() is None:
            child.terminate()
            child.communicate(timeout=20)


@pytest.mark.parametrize("error_name", ["ProviderTimeoutError", "ProviderRateLimitError"])
def test_provider_failure_stops_run_and_resume_preserves_attempts(tmp_path, error_name):
    from forge.agent.coding_benchmark import LiveRunStore, run_live_coding_benchmark
    from forge.providers import errors
    from forge.providers.models import GenerationResult
    error = getattr(errors, error_name)
    class FailingProvider:
        name = "test"
        async def generate(self, request):
            raise error(provider_name="test")
    class WorkingProvider:
        async def generate(self, request):
            return GenerationResult(model=request.model, content='{"task_summary":"Ask","missing_information":["target"],"decision":"clarify","clarification_question":"Which target should change?","requirements":[],"acceptance_criteria":[],"repository_findings":[],"steps":[],"risks":[],"assumptions":[],"uncertainties":[]}')
    path = tmp_path / "run.json"
    options = dict(provider_name="test", model="test", configuration_id="test", task_ids={"ambiguous_requirement"}, checkpoint_path=path)
    report = asyncio.run(run_live_coding_benchmark(FailingProvider(), **options))
    assert report["run_status"] == "provider_failed"
    assert report["task_counts"]["completed"] == 0
    original = LiveRunStore.load(path).state["tasks"]["ambiguous_requirement"]["attempt"]
    assert len(original["provider_attempts"]) == 3
    resumed = asyncio.run(run_live_coding_benchmark(WorkingProvider(), resume=True, **options))
    assert resumed["run_status"] == "completed"
    assert LiveRunStore.load(path).state["task_history"]["ambiguous_requirement"][0]["attempt"] == original


def test_provider_task_budget_exhaustion_is_not_a_completed_task(tmp_path):
    from forge.agent.coding_benchmark import LiveRunStore, run_live_coding_benchmark
    class SlowProvider:
        name = "test"
        async def generate(self, request):
            await asyncio.sleep(1)
    path = tmp_path / "run.json"
    report = asyncio.run(run_live_coding_benchmark(SlowProvider(), provider_name="test", model="test", configuration_id="test", task_ids={"bug_fix"}, provider_total_budget_seconds=0.02, checkpoint_path=path))
    assert report["run_status"] == "budget_exhausted"
    assert report["task_counts"]["completed"] == 0
    assert LiveRunStore.load(path).state["tasks"]["bug_fix"]["attempt"]["provider_attempts"][0]["category"] == "request_timeout"


def test_incompatible_resume_does_not_modify_checkpoint(tmp_path):
    from forge.agent.coding_benchmark import LiveRunStore, run_live_coding_benchmark
    path = tmp_path / "run.json"
    LiveRunStore.create(path=path, configuration={"model": "first"})
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Incompatible"):
        asyncio.run(run_live_coding_benchmark(object(), provider_name="test", model="other", configuration_id="test", task_ids={"bug_fix"}, checkpoint_path=path, resume=True))
    assert path.read_bytes() == before


@pytest.mark.parametrize("field", ["dataset_checksum", "dataset_version", "task_ids", "provider", "model", "configuration_id", "tool_budgets", "provider_timeout_seconds"])
def test_resume_rejects_changed_configuration_fields(tmp_path, field):
    from forge.agent.coding_benchmark import LiveRunStore
    path = tmp_path / "run.json"
    configuration = {field: "original"}
    store = LiveRunStore.create(path=path, configuration=configuration)
    with pytest.raises(ValueError, match=field):
        store.validate_resume({field: "changed"})
    assert LiveRunStore.load(path).state["configuration"] == configuration


def test_resume_rejects_changed_verifier_digest_before_provider_call(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from forge.agent.coding_benchmark import LiveRunStore, run_live_coding_benchmark
    path = tmp_path / "run.json"
    store = LiveRunStore.create(path=path, configuration={})
    store.state["verifier_image_digest"] = "sha256:" + "1" * 64
    store.save()
    monkeypatch.setattr("forge.agent.coding_benchmark.subprocess.run", lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="sha256:" + "2" * 64))
    with pytest.raises(ValueError, match="verifier image digest"):
        asyncio.run(run_live_coding_benchmark(object(), provider_name="test", model="test", configuration_id="test", task_ids={"bug_fix"}, checkpoint_path=path, verify_container=True, resume=True))
    assert LiveRunStore.load(path).state["status"] == "running"


def test_checkpoint_atomic_replace_failure_preserves_prior_state(tmp_path, monkeypatch):
    from forge.agent.coding_benchmark import LiveRunStore
    path = tmp_path / "run.json"
    store = LiveRunStore.create(path=path, configuration={"task_ids": []})
    before = path.read_bytes()
    monkeypatch.setattr("forge.agent.coding_benchmark.os.replace", lambda *args: (_ for _ in ()).throw(OSError("disk failure")))
    with pytest.raises(OSError, match="disk failure"):
        store.mark("interrupted")
    assert path.read_bytes() == before
    assert LiveRunStore.load(path).state["status"] == "running"


@pytest.mark.skipif(os.name != "nt", reason="POSIX replace does not conflict with open readers")
def test_checkpoint_save_survives_concurrent_reader_on_windows(tmp_path):
    """Regression (M5.2.1 drill): a process reading the checkpoint made
    ``os.replace`` fail with WinError 5 and crashed the live run."""
    import threading
    from forge.agent.coding_benchmark import LiveRunStore
    path = tmp_path / "run.json"
    store = LiveRunStore.create(path=path, configuration={"task_ids": []})
    opened, release = threading.Event(), threading.Event()
    def reader():
        with path.open("rb"):
            opened.set()
            release.wait(5)
    thread = threading.Thread(target=reader)
    thread.start()
    opened.wait(5)
    threading.Timer(0.3, release.set).start()
    try:
        store.mark("interrupted")
    finally:
        release.set(); thread.join(5)
    assert LiveRunStore.load(path).state["status"] == "interrupted"


def test_checkpoint_replace_retries_sharing_violation_then_fails_safely(tmp_path, monkeypatch):
    from forge.agent import coding_benchmark
    from forge.agent.coding_benchmark import LiveRunStore
    path = tmp_path / "run.json"
    store = LiveRunStore.create(path=path, configuration={"task_ids": []})
    real_replace = os.replace
    failures = {"left": 3}
    def flaky(source, target):
        if failures["left"]:
            failures["left"] -= 1
            raise PermissionError(5, "Access is denied")
        real_replace(source, target)
    monkeypatch.setattr(coding_benchmark, "_RETRY_SHARING_VIOLATIONS", True)
    monkeypatch.setattr(coding_benchmark, "_REPLACE_RETRY_DELAYS", (0, 0, 0, 0))
    monkeypatch.setattr("forge.agent.coding_benchmark.os.replace", flaky)
    store.mark("interrupted")
    assert failures["left"] == 0 and LiveRunStore.load(path).state["status"] == "interrupted"

    before = path.read_bytes()
    monkeypatch.setattr("forge.agent.coding_benchmark.os.replace", lambda *args: (_ for _ in ()).throw(PermissionError(5, "Access is denied")))
    with pytest.raises(PermissionError):
        store.mark("cancelled")
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp-*"))


def test_interrupted_verification_preserves_agent_snapshot(tmp_path, monkeypatch):
    from forge.agent.coding_benchmark import LiveRunStore, run_live_coding_benchmark
    from forge.providers.models import GenerationResult
    class Provider:
        async def generate(self, request):
            return GenerationResult(model=request.model, content='{"task_summary":"Ask","missing_information":["target"],"decision":"clarify","clarification_question":"Which target should change?","requirements":[],"acceptance_criteria":[],"repository_findings":[],"steps":[],"risks":[],"assumptions":[],"uncertainties":[]}')
    monkeypatch.setattr("forge.agent.coding_benchmark.verify_attempt_in_container", lambda *args, **kwargs: (_ for _ in ()).throw(KeyboardInterrupt()))
    path = tmp_path / "run.json"
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(run_live_coding_benchmark(Provider(), provider_name="test", model="test", configuration_id="test", task_ids={"ambiguous_requirement"}, verify_container=True, checkpoint_path=path))
    state = LiveRunStore.load(path).state
    assert state["status"] == "interrupted"
    assert state["tasks"]["ambiguous_requirement"]["state"] == "verification_incomplete"
    partial = json.loads(path.with_name("run.partial-report.json").read_text(encoding="utf-8"))
    assert partial["task_success_rate"]["numerator"] == 0
    assert partial["missing_task_ids"] == ["ambiguous_requirement"]


def test_resume_retries_verification_without_rerunning_provider(tmp_path, monkeypatch):
    from dataclasses import replace
    from forge.agent.coding_benchmark import run_live_coding_benchmark
    from forge.providers.models import GenerationResult
    class Provider:
        calls = 0
        async def generate(self, request):
            self.calls += 1
            return GenerationResult(model=request.model, content='{"task_summary":"Ask","missing_information":["target"],"decision":"clarify","clarification_question":"Which target should change?","requirements":[],"acceptance_criteria":[],"repository_findings":[],"steps":[],"risks":[],"assumptions":[],"uncertainties":[]}')
    provider = Provider()
    path = tmp_path / "run.json"
    monkeypatch.setattr("forge.agent.coding_benchmark.verify_attempt_in_container", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("daemon unavailable")))
    options = dict(provider_name="test", model="test", configuration_id="test", task_ids={"ambiguous_requirement"}, verify_container=True, checkpoint_path=path)
    first = asyncio.run(run_live_coding_benchmark(provider, **options))
    assert first["run_status"] == "verification_incomplete"
    assert first["task_counts"]["verification_incomplete"] == 1 and first["task_counts"]["completed"] == 0
    assert first["task_success_rate"]["numerator"] == 0
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "ambiguous_requirement")
    monkeypatch.setattr("forge.agent.coding_benchmark.verify_attempt_in_container", lambda record, **kwargs: (replace(evaluate_attempt_record(case, record), acceptance_commands=(), regression_commands=()), {"cleanup_failures": []}))
    second = asyncio.run(run_live_coding_benchmark(provider, resume=True, **options))
    assert provider.calls == 1
    assert second["run_status"] == "completed"


def test_interrupted_verification_is_counted_and_rendered_after_resume(tmp_path, monkeypatch):
    from dataclasses import replace
    from forge.agent.coding_benchmark import render_coding_report, run_live_coding_benchmark
    from forge.providers.models import GenerationResult
    class Provider:
        calls = 0
        async def generate(self, request):
            self.calls += 1
            return GenerationResult(model=request.model, content=_CLARIFY)
    provider = Provider()
    path = tmp_path / "run.json"
    options = dict(provider_name="test", model="test", configuration_id="test", task_ids={"ambiguous_requirement"}, verify_container=True, checkpoint_path=path)
    monkeypatch.setattr("forge.agent.coding_benchmark.verify_attempt_in_container", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(run_live_coding_benchmark(provider, **options))
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "ambiguous_requirement")
    monkeypatch.setattr("forge.agent.coding_benchmark.verify_attempt_in_container",
                        lambda record, **kwargs: (replace(evaluate_attempt_record(case, record), acceptance_commands=(), regression_commands=()), {"cleanup_failures": []}))
    report = asyncio.run(run_live_coding_benchmark(provider, resume=True, **options))
    assert provider.calls == 1
    assert report["resume_history"][-1]["previous_active_task_state"] == "verification_incomplete"
    assert report["task_counts"]["interrupted_verifications"] == 1
    assert report["task_counts"]["interrupted"] == 0  # no provider attempt was lost
    assert "interrupted verifications retried from saved snapshots: ambiguous_requirement" in render_coding_report(report)


_CLARIFY = ('{"task_summary":"Ask","missing_information":["target"],"decision":"clarify",'
            '"clarification_question":"Which target should change?","requirements":[],"acceptance_criteria":[],'
            '"repository_findings":[],"steps":[],"risks":[],"assumptions":[],"uncertainties":[]}')


def test_abrupt_termination_is_recorded_as_abandoned_attempt_on_resume(tmp_path):
    """Regression (M5.2.1 drill): a process killed without running handlers
    left no trace of the attempt it abandoned, so the resumed final report
    showed ``interrupted_attempts: []`` for a task that was in fact rerun."""
    from forge.agent.coding_benchmark import LiveRunStore, render_coding_report, run_live_coding_benchmark
    from forge.providers.models import GenerationResult
    path = tmp_path / "run.json"
    tasks = {"ambiguous_requirement", "small_feature"}
    # os._exit skips every handler and finally block, like SIGKILL or a
    # terminated Windows process tree.
    script = f'''import asyncio,os,sys
from pathlib import Path
from forge.agent.coding_benchmark import run_live_coding_benchmark
from forge.providers.models import GenerationResult
class Provider:
    calls = 0
    async def generate(self, request):
        self.calls += 1
        if self.calls == 2:
            os._exit(9)
        return GenerationResult(model=request.model, content={_CLARIFY!r})
asyncio.run(run_live_coding_benchmark(Provider(), provider_name="test", model="test", configuration_id="test", task_ids={tasks!r}, checkpoint_path=Path(sys.argv[1])))
'''
    child = subprocess.run([sys.executable, "-c", script, str(path)], capture_output=True, text=True, timeout=60)
    assert child.returncode == 9, child.stderr
    killed = LiveRunStore.load(path).state
    assert killed["status"] == "running" and len(killed["tasks"]) == 1
    abandoned = killed["active_task"]
    assert abandoned not in killed["tasks"]
    completed_attempt = next(iter(killed["tasks"].values()))["attempt"]

    class Provider:
        calls = 0
        async def generate(self, request):
            self.calls += 1
            return GenerationResult(model=request.model, content=_CLARIFY)
    provider = Provider()
    report = asyncio.run(run_live_coding_benchmark(
        provider, provider_name="test", model="test", configuration_id="test",
        task_ids=tasks, checkpoint_path=path, resume=True,
    ))
    assert provider.calls == 1
    assert report["run_status"] == "completed" and report["task_counts"]["completed"] == 2
    assert [item["task_id"] for item in report["interrupted_attempts"]] == [abandoned]
    assert report["interrupted_attempts"][0]["state"] == "abandoned"
    # The request the kill interrupted was persisted before it was sent, so
    # the abandoned attempt's provider evidence survives the hard kill.
    assert killed["in_progress"]["task_id"] == abandoned
    assert killed["in_progress"]["request_in_flight"]["attempt"] == 1
    assert report["interrupted_attempts"][0]["request_in_flight"]["attempt"] == 1
    assert report["interrupted_attempts"][0]["provider_attempts"] == []
    assert report["interrupted_attempts"][0]["started_at"]
    assert "in_progress" not in LiveRunStore.load(path).state
    assert report["resume_history"][0]["previous_status"] == "running"
    assert report["task_counts"]["interrupted"] == 1 and report["task_counts"]["resumes"] == 1
    assert report["resume_history"][0]["previous_active_task"] == abandoned
    assert completed_attempt in [item["attempt"] for item in report["task_results"]]
    assert f"{abandoned} (abandoned)" in render_coding_report(report)


def test_graceful_interruption_is_not_double_recorded_on_resume(tmp_path):
    from forge.agent.coding_benchmark import LiveRunStore
    path = tmp_path / "run.json"
    store = LiveRunStore.create(path=path, configuration={"task_ids": ["bug_fix"]})
    store.state["active_task"] = "bug_fix"
    store.state["interrupted_attempts"] = [{"task_id": "bug_fix", "state": "interrupted"}]
    store.mark("interrupted")
    store.validate_resume({"task_ids": ["bug_fix"]})
    assert LiveRunStore.load(path).state["interrupted_attempts"] == [{"task_id": "bug_fix", "state": "interrupted"}]


def test_report_task_results_keep_checkpoint_state_for_provider_failures(tmp_path):
    """Regression: every exported task result was labelled ``completed``, so an
    agent-record comparison could treat a provider failure as a common task."""
    from forge.agent.coding_benchmark import compare_coding_reports, run_live_coding_benchmark
    from forge.providers.errors import ProviderTimeoutError
    class FailingProvider:
        name = "test"
        async def generate(self, request):
            raise ProviderTimeoutError(provider_name="test")
    options = dict(provider_name="test", model="test", configuration_id="test", task_ids={"ambiguous_requirement"})
    failed = asyncio.run(run_live_coding_benchmark(FailingProvider(), checkpoint_path=tmp_path / "a.json", **options))
    assert [item["state"] for item in failed["task_results"]] == ["provider_failed"]
    compared = compare_coding_reports([failed, failed], common_completed=True)
    assert compared["common_completed_task_ids"] == []
    assert compared["common_completed_metrics"][0]["metrics"]["task_success_rate"]["denominator"] == 0


def test_partial_report_uses_agent_outcome_when_container_verification_is_off(tmp_path):
    """Regression: without --verify-container the partial report read only the
    absent independent outcome, so its success rate was always zero."""
    from forge.agent.coding_benchmark import LiveRunStore
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    record = CodingAttemptRecord(task_id="bug_fix", benchmark_version="m5-coding-2",
                                 final_files={**case["files"], **case["expected_files"]}, state_complete=True, tool_calls=0)
    from dataclasses import replace
    passing = replace(evaluate_attempt_record(case, record), acceptance_passed=True, regression_passed=True)
    assert passing.change_correct and passing.scope_compliant
    for verify, expected in ((False, 1), (True, 0)):
        path = tmp_path / f"run-{verify}.json"
        store = LiveRunStore.create(path=path, configuration={"task_ids": ["bug_fix"], "verify_container": verify})
        store.persist_task("bug_fix", record, passing, None, None)
        store.state["tasks"]["bug_fix"]["state"] = "completed"
        store.save()
        partial = json.loads(path.with_name(path.stem + ".partial-report.json").read_text(encoding="utf-8"))
        assert partial["task_success_rate"]["numerator"] == expected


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


def test_common_completed_recalculates_independent_metrics_from_task_outcomes():
    """Common-task comparison must never reuse a whole-run aggregate."""
    from dataclasses import asdict
    from forge.agent.coding_benchmark import compare_coding_reports

    cases = {case["id"]: case for case in load_coding_dataset()["cases"]}

    def result(task_id):
        record = CodingAttemptRecord(
            task_id=task_id, benchmark_version="m5-coding-2",
            final_files=dict(cases[task_id]["files"]), state_complete=True, tool_calls=0,
        )
        outcome = evaluate_attempt_record(cases[task_id], record)
        return {"state": "completed", "attempt": record.model_dump(mode="json"),
                "agent_outcome": asdict(outcome), "independent_outcome": asdict(outcome)}

    def report(results, task_ids):
        return {
            "dataset_version": "m5-coding-2", "dataset_checksum": "sha256:test",
            "task_ids": task_ids, "evaluation_basis": "independent_read_only_snapshot",
            "execution_limits": {}, "provider": "test", "model": "test",
            "configuration_id": "test", "run_status": "provider_failed",
            "task_results": results,
            # Deliberately misleading aggregates: a regression would expose
            # these as the common-task score instead of recomputing it.
            "task_success_rate": {"numerator": 99, "denominator": 99, "value": 1.0},
        }

    compared = compare_coding_reports([
        report([result("bug_fix"), result("api_change")], ["bug_fix", "api_change"]),
        report([result("bug_fix")], ["bug_fix"]),
    ], common_completed=True)
    assert compared["compatible"]
    assert compared["common_completed_task_ids"] == ["bug_fix"]
    for metrics in compared["common_completed_metrics"]:
        assert metrics["metrics"]["task_success_rate"]["denominator"] == 1
    assert compared["reports"][0]["common_completed_task_success_rate"]["denominator"] == 1
    # Each report's missing tasks are relative to its own selection.
    assert compared["missing_tasks"] == [{"report": 1, "task_ids": []}, {"report": 2, "task_ids": []}]


def test_common_completed_rejects_legacy_report_without_per_task_outcomes():
    from forge.agent.coding_benchmark import compare_coding_reports
    report = {"dataset_version": "m5-coding-2", "dataset_checksum": "sha256:test", "task_ids": ["bug_fix"],
              "evaluation_basis": "independent_read_only_snapshot", "execution_limits": {},
              "provider": "test", "model": "test", "configuration_id": "test"}
    with pytest.raises(ValueError, match="per-task outcomes"):
        compare_coding_reports([report, report], common_completed=True)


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
    assert len(service.provider_attempts) == 1
    assert service.provider_attempts[0]["category"] == "cancelled"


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


def test_plan_corrections_are_counted_separately_from_unaided_planning():
    """A plan Forge had to correct must not read as the model planning unaided."""
    from forge.agent.coding_benchmark import live_evaluation_metrics
    cases = [case for case in load_coding_dataset()["cases"] if case["id"] in {"bug_fix", "small_feature", "api_change"}]
    by_id = {case["id"]: case for case in cases}
    def record(task_id, stop, notes=()):
        return CodingAttemptRecord(task_id=task_id, benchmark_version="m5-coding-2", final_files=dict(by_id[task_id]["files"]),
                                   state_complete=True, tool_calls=0, stop_reason=stop, plan_normalizations=list(notes))
    attempts = [record("bug_fix", "answered", ["step-1: removed symbol(s) ..."]), record("small_feature", "answered"),
                record("api_change", "planning_failed")]
    outcomes = [evaluate_attempt_record(by_id[item.task_id], item) for item in attempts]
    metrics = live_evaluation_metrics([by_id[item.task_id] for item in attempts], attempts, outcomes, [None] * 3, verify_container=False)
    assert metrics["agent_behavior"]["planning_success_rate"]["numerator"] == 2
    assert metrics["agent_behavior"]["plans_with_forge_corrections"] == {"numerator": 1, "denominator": 2, "value": 0.5}


def test_attempt_records_without_plan_corrections_field_still_load():
    record = CodingAttemptRecord.model_validate({"task_id": "bug_fix", "benchmark_version": "m5-coding-2",
                                                 "final_files": {}, "state_complete": True, "tool_calls": 0})
    assert record.plan_normalizations == []


def test_completed_provider_attempts_are_persisted_before_the_task_finishes(tmp_path):
    """Each provider attempt reaches the checkpoint as it happens."""
    from forge.agent.coding_benchmark import LiveRunStore, run_live_coding_benchmark
    from forge.providers.models import GenerationResult
    path = tmp_path / "run.json"
    seen = []
    class Provider:
        calls = 0
        async def generate(self, request):
            self.calls += 1
            state = LiveRunStore.load(path).state
            seen.append((len(state["in_progress"]["provider_attempts"]), state["in_progress"]["request_in_flight"]["attempt"]))
            if self.calls == 1:
                from forge.providers.errors import ProviderTimeoutError
                raise ProviderTimeoutError(provider_name="test")
            return GenerationResult(model=request.model, content=_CLARIFY)
    report = asyncio.run(run_live_coding_benchmark(Provider(), provider_name="test", model="test", configuration_id="test",
                                                   task_ids={"ambiguous_requirement"}, checkpoint_path=path))
    # The retry saw the failed first attempt already on disk.
    assert seen == [(0, 1), (1, 2)]
    assert report["run_status"] == "completed"
    assert "in_progress" not in LiveRunStore.load(path).state


def test_checkpoint_creation_never_exposes_an_empty_file(tmp_path, monkeypatch):
    """Regression: creation reserved an empty file before the first write, so a
    crash in between left a checkpoint that could neither resume nor restart."""
    from forge.agent.coding_benchmark import LiveRunStore
    path = tmp_path / "run.json"
    def crash(*args):
        assert not path.exists(), "checkpoint path appeared before its content"
        raise KeyboardInterrupt()
    monkeypatch.setattr("forge.agent.coding_benchmark.os.link", crash)
    with pytest.raises(KeyboardInterrupt):
        LiveRunStore.create(path=path, configuration={"task_ids": []}, run_id="run")
    assert not path.exists() and not list(tmp_path.glob("*.tmp-*"))
    monkeypatch.undo()
    store = LiveRunStore.create(path=path, configuration={"task_ids": []}, run_id="run")
    assert LiveRunStore.load(path).state["run_id"] == store.state["run_id"] == "run"


def test_checkpoint_creation_falls_back_without_hard_links(tmp_path, monkeypatch):
    from forge.agent.coding_benchmark import LiveRunStore
    path = tmp_path / "run.json"
    monkeypatch.setattr("forge.agent.coding_benchmark.os.link", lambda *args: (_ for _ in ()).throw(OSError("unsupported")))
    LiveRunStore.create(path=path, configuration={"task_ids": []}, run_id="run")
    assert LiveRunStore.load(path).state["status"] == "running"
    with pytest.raises(ValueError, match="already exists"):
        LiveRunStore.create(path=path, configuration={"task_ids": []}, run_id="run")


def test_empty_checkpoint_left_by_a_crash_is_reclaimed_by_a_new_run(tmp_path):
    from forge.agent.coding_benchmark import LiveRunStore, run_live_coding_benchmark
    from forge.providers.models import GenerationResult
    class Provider:
        async def generate(self, request):
            return GenerationResult(model=request.model, content=_CLARIFY)
    path = tmp_path / "run.json"
    path.write_bytes(b"")
    options = dict(provider_name="test", model="test", configuration_id="test", task_ids={"ambiguous_requirement"}, checkpoint_path=path)
    with pytest.raises(ValueError, match="never initialized"):
        asyncio.run(run_live_coding_benchmark(Provider(), resume=True, **options))
    report = asyncio.run(run_live_coding_benchmark(Provider(), **options))
    assert report["run_status"] == "completed"
    assert LiveRunStore.load(path).state["status"] == "completed"


def test_resume_with_container_verification_reclaims_labelled_leftovers(tmp_path, monkeypatch):
    from dataclasses import replace
    from forge.agent.coding_benchmark import run_live_coding_benchmark, verifier_owner_label
    from forge.providers.models import GenerationResult
    class Provider:
        async def generate(self, request):
            return GenerationResult(model=request.model, content=_CLARIFY)
    path = tmp_path / "run.json"
    options = dict(provider_name="test", model="test", configuration_id="test", task_ids={"ambiguous_requirement"}, verify_container=True, checkpoint_path=path)
    labels = []
    monkeypatch.setattr("forge.agent.coding_benchmark.verify_attempt_in_container", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("daemon unavailable")))
    asyncio.run(run_live_coding_benchmark(Provider(), **options))
    monkeypatch.setattr("forge.agent.coding_benchmark.reclaim_orphaned_verifier_resources",
                        lambda directory, *, held: labels.append(verifier_owner_label(held)) or {"own": {"containers": 2, "images": 1, "errors": []}, "other_runs": [], "errors": []})
    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "ambiguous_requirement")
    def verify(record, **kwargs):
        labels.append(kwargs["owner_label"])
        assert kwargs["run_label"] == "run"
        return replace(evaluate_attempt_record(case, record), acceptance_commands=(), regression_commands=()), {"cleanup_failures": []}
    monkeypatch.setattr("forge.agent.coding_benchmark.verify_attempt_in_container", verify)
    report = asyncio.run(run_live_coding_benchmark(Provider(), resume=True, **options))
    assert labels == [verifier_owner_label(path)] * 2
    assert report["resume_history"][-1]["reclaimed_verifier_resources"] == {"containers": 2, "images": 1, "errors": []}



def test_orphan_reclaim_skips_live_runs_and_foreign_owners(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from forge.agent import coding_benchmark
    from forge.agent.coding_benchmark import _live_run_lock, verifier_owner_label
    monkeypatch.undo()  # use the real reclaimer, with a fake Docker client
    from forge.agent.coding_benchmark import reclaim_orphaned_verifier_resources
    own, dead, live = (tmp_path / f"{name}.json" for name in ("own", "dead", "live"))
    foreign = verifier_owner_label(tmp_path / "elsewhere" / "dead.json")
    labels = {"c-own": (verifier_owner_label(own), "own"), "c-dead": (verifier_owner_label(dead), "dead"),
              "c-live": (verifier_owner_label(live), "live"), "c-foreign": (foreign, "dead"), "c-bad": (verifier_owner_label(dead), "../x")}
    reclaimed = []
    def run(argv, **kwargs):
        if argv[:2] == ["docker", "ps"] and "-aq" in argv and argv[-1] == "label=forge.m5.owner":
            return SimpleNamespace(returncode=0, stdout="\n".join(labels), stderr="")
        if argv[:2] == ["docker", "images"] and argv[-1] == "label=forge.m5.owner":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if argv[:2] == ["docker", "inspect"]:
            return SimpleNamespace(returncode=0, stdout="\n".join(f"{o} {r}" for o, r in labels.values()), stderr="")
        if argv[:2] in (["docker", "ps"], ["docker", "images"]):
            owner = argv[-1].split("=", 2)[-1]
            reclaimed.append(owner)
            return SimpleNamespace(returncode=0, stdout="x\n" if argv[1] == "ps" else "", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(coding_benchmark.subprocess, "run", run)
    with _live_run_lock(live), _live_run_lock(own):
        report = reclaim_orphaned_verifier_resources(tmp_path, held=own)
    assert report["own"]["containers"] == 1
    assert [item["run_id"] for item in report["other_runs"]] == ["dead"]
    assert set(reclaimed) == {verifier_owner_label(own), verifier_owner_label(dead)}
    # A run with no checkpoint gets no stray lock file left behind.
    assert not (tmp_path / "dead.json.lock").exists()
