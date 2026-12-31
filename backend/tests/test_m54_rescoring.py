"""M5.4 increment 3: re-scoring saved m5-coding-2 attempts under m5-coding-3.

Unit tests use synthetic source reports with a local hidden-check runner in
place of Docker. The ``docker`` test runs the real container on the real
verifier image (FORGE_M5_CONTAINER_TEST=1).
"""
from dataclasses import asdict
import hashlib
import json
import os
import subprocess

import pytest
from typer.testing import CliRunner

from forge.agent import behavioural, rescoring
from forge.agent.coding_benchmark import CandidateAttempt, _dataset_checksum, evaluate_coding_task, load_coding_dataset
from forge.agent.rescoring import RescoringError, render_rescoring_report, rescore_reports

USE_DOCKER = os.environ.get("FORGE_M5_CONTAINER_TEST") == "1"
IMAGE = os.environ.get("FORGE_M5_VERIFIER_IMAGE", "forge-backend:latest")
FAKE_DIGEST = "sha256:" + "b" * 64
CRLF_V2 = "sha256:551d3146ea22721365aa8122056a2d136e30b6f2e7f241f4f6dfb44203495be9"
ALTERNATIVE_GREET = "def greet(name):\n    if not name:\n        return 'Hello, world'\n    return 'Hello, ' + name\n"
NO_OP = {}


def _case(task):
    return next(case for case in load_coding_dataset("m5-coding-2")["cases"] if case["id"] == task)


def _task_result(task, changes, state="completed"):
    case = _case(task)
    outcome = evaluate_coding_task(case, [CandidateAttempt(changes)])
    return {"state": state, "attempt": {"task_id": task, "state_complete": True, "final_files": {**case["files"], **changes}},
            "independent_outcome": asdict(outcome) if state == "completed" else None}


def _report(tmp_path, name, results, *, digest=FAKE_DIGEST, **overrides):
    report = {"report_type": "live_planned_agent_evaluation", "run_status": "completed",
              "evaluation_basis": "independent_read_only_snapshot", "forge_tree_dirty": False,
              "dataset_version": "m5-coding-2", "dataset_checksum": _dataset_checksum("m5-coding-2"),
              "verification_image_digests": [digest], "run_id": name, "provider": "test", "model": "m",
              "forge_commit": "abc1234", "task_results": results} | overrides
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


@pytest.fixture
def local_container(monkeypatch):
    """Docker stand-in: same harness, local interpreter, a fixed digest."""
    monkeypatch.setattr(rescoring, "_local_image_digest", lambda image: FAKE_DIGEST)

    def batch(items, *, base_image, **kwargs):
        assert base_image == FAKE_DIGEST
        return [behavioural.run_hidden_checks_locally(files, checks, trusted_reference=True) for files, checks in items], {"image_digest": FAKE_DIGEST, "cleanup_failures": []}

    monkeypatch.setattr(behavioural, "run_hidden_checks_in_container_batch", batch)


def test_rescoring_separates_reference_mismatch_from_wrong_behaviour(tmp_path, local_container):
    source = _report(tmp_path, "r1", [
        _task_result("small_feature", {"greet.py": ALTERNATIVE_GREET}),                # correct, not the reference
        _task_result("refactor", NO_OP),                                               # visible checks pass, nothing extracted
        _task_result("bug_fix", {"calc.py": "def double(value):\n    return value * 2\n"}),
        _task_result("api_change", {}, state="provider_failed"),
    ])
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    report = rescore_reports([source], container_image="any")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    by_task = {item["task_id"]: item for item in report["attempts"]}
    assert by_task["small_feature"]["transition"] == "fail->pass"
    assert "reference_mismatch_with_correct_behaviour" in by_task["small_feature"]["explanation"]
    assert by_task["refactor"]["transition"] == "fail->fail"
    assert by_task["refactor"]["explanation"] == ["hidden_behaviour_failed:structural"]
    assert by_task["bug_fix"]["transition"] == "pass->pass"
    assert report["not_rescored"] == [{"source": 0, "task_id": "api_change", "state": "provider_failed", "reason": "no completed independent verification"}]
    group = report["groups"][0]
    assert group["v2_task_success"] == {"numerator": 1, "denominator": 3, "value": 1 / 3}
    assert group["v3_task_success"]["numerator"] == 2
    assert report["sources"][0]["sha256"] == before and report["sources"][0]["dataset_encoding"] == "lf"
    text = render_rescoring_report(report)
    assert "m5-coding-2 method 1/3; behavioural 2/3" in text
    text.encode("cp1252")  # renders on a legacy Windows console


def test_rounds_are_grouped_by_commit_and_model_with_spread(tmp_path, local_container):
    sources = [
        _report(tmp_path, "a1", [_task_result("small_feature", {"greet.py": ALTERNATIVE_GREET})]),
        _report(tmp_path, "a2", [_task_result("small_feature", NO_OP)]),
        _report(tmp_path, "b1", [_task_result("small_feature", {"greet.py": ALTERNATIVE_GREET})], model="other"),
    ]
    report = rescore_reports(sources, container_image="any")
    groups = {group["model"]: group for group in report["groups"]}
    assert groups["m"]["rounds"] == 2 and groups["m"]["v3_successes_per_round"]["per_round"] == [1, 0]
    assert groups["m"]["per_task"]["small_feature"]["transitions"] == {"fail->fail": 1, "fail->pass": 1}
    assert groups["other"]["rounds"] == 1


def test_crlf_encoding_of_m5_coding_2_is_recognised(tmp_path, local_container):
    source = _report(tmp_path, "r1", [_task_result("bug_fix", NO_OP)], dataset_checksum=CRLF_V2)
    assert rescore_reports([source], container_image="any")["sources"][0]["dataset_encoding"] == "crlf"


@pytest.mark.parametrize("overrides, message", [
    ({"run_status": "provider_failed"}, "not completed"),
    ({"evaluation_basis": "agent_execution_record"}, "independently verified"),
    ({"forge_tree_dirty": True}, "dirty"),
    ({"forge_tree_dirty": None}, "dirty"),
    ({"dataset_version": "m5-coding-3"}, "m5-coding-2"),
    ({"dataset_checksum": "sha256:" + "0" * 64}, "m5-coding-2"),
    ({"verification_image_digests": []}, "one image"),
    ({"report_type": "reference_fixture_validation"}, "live"),
])
def test_incomparable_sources_are_refused(tmp_path, local_container, overrides, message):
    with pytest.raises(RescoringError, match=message):
        rescore_reports([_report(tmp_path, "r1", [_task_result("bug_fix", NO_OP)], **overrides)], container_image="any")


def test_sources_from_different_images_are_refused(tmp_path, local_container):
    sources = [_report(tmp_path, "r1", [_task_result("bug_fix", NO_OP)]),
               _report(tmp_path, "r2", [_task_result("bug_fix", NO_OP)], digest="sha256:" + "c" * 64)]
    with pytest.raises(RescoringError, match="different images"):
        rescore_reports(sources, container_image="any")


def test_local_image_must_be_the_sources_verifier_image(tmp_path, local_container, monkeypatch):
    monkeypatch.setattr(rescoring, "_local_image_digest", lambda image: "sha256:" + "d" * 64)
    with pytest.raises(RescoringError, match="were verified on"):
        rescore_reports([_report(tmp_path, "r1", [_task_result("bug_fix", NO_OP)])], container_image="any")


def test_cli_refuses_to_overwrite_a_source(tmp_path, local_container):
    from forge.cli import app

    source = _report(tmp_path, "r1", [_task_result("bug_fix", NO_OP)])
    before = source.read_bytes()
    result = CliRunner().invoke(app, ["rescore-coding-reports", str(source), "--output", str(source)])
    assert result.exit_code != 0 and source.read_bytes() == before
    output = tmp_path / "out" / "rescore.json"
    result = CliRunner().invoke(app, ["rescore-coding-reports", str(source), "--output", str(output)])
    assert result.exit_code == 0, result.output
    assert json.loads(output.read_text(encoding="utf-8"))["report_type"] == "behavioural_rescoring"


@pytest.mark.skipif(not USE_DOCKER, reason="opt-in Docker integration")
def test_rescoring_on_the_real_verifier_image(tmp_path):
    digest = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE], capture_output=True, text=True, check=True).stdout.strip()
    source = _report(tmp_path, "r1", [_task_result("small_feature", {"greet.py": ALTERNATIVE_GREET}), _task_result("refactor", NO_OP)], digest=digest)
    report = rescore_reports([source], container_image=IMAGE)
    assert report["verification_image_digest"] == digest and not report["hidden_check_cleanup_failures"]
    assert [item["transition"] for item in report["attempts"]] == ["fail->pass", "fail->fail"]
