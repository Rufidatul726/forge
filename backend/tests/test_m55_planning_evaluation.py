"""M5.5: planning-only evaluation harness.

Plans are requested through the unchanged planner, validated by Forge's own
checks and scored; nothing is executed. Provider failures are kept apart from
planning failures, the unconstrained arm only withholds the response schema,
and runs are bounded, deterministic and resumable.
"""
import asyncio
from collections import Counter
import json
import re

import httpx
import pytest
from typer.testing import CliRunner

from forge.agent import planning_evaluation as pe
from forge.agent.planning import PlanValidationError, extract_plan_payload, parse_implementation_plan
from forge.cli import app
from forge.providers.cloud import GeminiProvider
from forge.providers.errors import (
    ProviderAuthenticationError,
    ProviderGenerationAbortedError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from forge.providers.models import ChatMessage, GenerationRequest, ProviderResponse, ToolCall

SECRET_MARKER = "UNIQUE-RESPONSE-TEXT-7f3a"


def plan_json(*, decision="proceed", paths=("calc.py",), check=True, requirement="double returns twice its input", extra=None):
    if decision == "clarify":
        payload = {
            "task_summary": "Unclear request", "missing_information": ["the desired style"], "decision": "clarify",
            "clarification_question": "Which default do you want?", "requirements": [], "acceptance_criteria": [],
            "repository_findings": [], "steps": [], "risks": [], "assumptions": [], "uncertainties": [],
        }
    else:
        steps = [{
            "id": "step-1", "summary": f"Change {SECRET_MARKER}", "paths": list(paths), "symbols": [], "depends_on": [],
            "criterion_ids": ["criterion-1"], "acceptance_criteria": [], "verification": [], "verification_commands": [],
        }]
        if check:
            steps.append({
                "id": "step-2", "summary": "Run the test", "paths": [], "symbols": [], "depends_on": ["step-1"],
                "criterion_ids": ["criterion-1"], "acceptance_criteria": [], "verification": [],
                "verification_commands": [{"criterion_id": "criterion-1", "candidate_id": "candidate-1", "description": "Run it."}],
            })
        payload = {
            "task_summary": "Do it", "missing_information": [], "decision": "proceed", "clarification_question": "",
            "requirements": [requirement], "acceptance_criteria": ["it works"], "repository_findings": [],
            "steps": steps, "risks": [], "assumptions": [], "uncertainties": [],
        }
    payload.update(extra or {})
    return json.dumps(payload)


class Scripted:
    """A provider that answers from a function of (call number, request)."""

    def __init__(self, answer, name="gemini"):
        self.name = name
        self.answer = answer
        self.requests = []

    async def list_models(self):
        return ["m"]

    async def generate(self, request):
        self.requests.append(request)
        result = self.answer(len(self.requests), request)
        if isinstance(result, Exception):
            raise result
        if isinstance(result, ProviderResponse):
            return result
        return ProviderResponse(model=request.model, content=result, structured_output="enforced" if request.response_schema else None)


def _case(task_id):
    return next(case for case in pe.load_coding_dataset("m5-coding-3")["cases"] if case["id"] == task_id)


def _sample(provider, task_id="bug_fix", arm="structured", attempts=1):
    labels = pe.load_planning_labels()["tasks"]
    return asyncio.run(pe.plan_sample(
        provider, case=_case(task_id), label=labels[task_id], dataset_version="m5-coding-3", arm=arm, model="m",
        max_provider_attempts=attempts, provider_timeout_seconds=None, provider_total_budget_seconds=None,
    ))


def _run(provider, tmp_path, **kwargs):
    kwargs.setdefault("provider_name", "gemini")
    kwargs.setdefault("model", "gemini-test")
    kwargs.setdefault("max_provider_attempts", 1)
    return asyncio.run(pe.run_planning_evaluation(provider, checkpoint_path=tmp_path / "run.json", **kwargs))


# --- labels -----------------------------------------------------------------


def test_labels_cover_every_task_and_are_bound_to_the_dataset_bytes():
    labels = pe.load_planning_labels("m5-coding-3")
    clarify = sorted(task for task, label in labels["tasks"].items() if label["expected_decision"] == "clarify")
    assert clarify == ["ambiguous_requirement", "cannot_complete_safely", "insufficient_information"]
    # The clarify labels are the dataset's own incomplete reference outcomes.
    dataset = {case["id"]: case for case in pe.load_coding_dataset("m5-coding-3")["cases"]}
    assert clarify == sorted(task for task, case in dataset.items() if case["reference_candidate"].get("completed") is False)
    assert all(labels["tasks"][task]["requirements"] for task in dataset if task not in clarify)


def test_labels_refuse_a_different_dataset(tmp_path, monkeypatch):
    tampered = json.loads(pe.LABEL_PATHS["m5-coding-3"].read_text(encoding="utf-8"))
    tampered["dataset_sha256"] = "0" * 64
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    monkeypatch.setitem(pe.LABEL_PATHS, "m5-coding-3", path)
    with pytest.raises(pe.PlanningEvaluationError, match="do not match"):
        pe.load_planning_labels("m5-coding-3")
    with pytest.raises(pe.PlanningEvaluationError, match="No planning labels"):
        pe.load_planning_labels("m5-coding-2")


# --- parser refactor and classification -------------------------------------


def test_extracted_payload_reader_keeps_the_parser_rules():
    assert extract_plan_payload('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_plan_payload('Sure, here it is: {"a": 1} trailing') == {"a": 1}
    for bad in ("no json", "[1, 2]", "{broken"):
        with pytest.raises(PlanValidationError, match="must be a JSON object"):
            extract_plan_payload(bad)
    with pytest.raises(PlanValidationError, match="missing required fields: decision"):
        parse_implementation_plan(json.dumps({k: v for k, v in json.loads(plan_json()).items() if k != "decision"}), ["calc.py"], require_decision=True)


@pytest.mark.parametrize(("content", "tool_calls", "expected"), [
    ("not json at all", 0, "malformed_json"),
    ('{"task_summary": "x"', 0, "malformed_json"),
    ('{"task_summary": "x"}', 0, "schema_invalid"),
    # The M5.3 failure: verification returned as a string.
    (plan_json(extra={"steps": [{"id": "step-1", "summary": "s", "paths": ["calc.py"], "symbols": [], "depends_on": [],
                                 "criterion_ids": ["criterion-1"], "acceptance_criteria": [], "verification": "run tests",
                                 "verification_commands": []}]}), 0, "schema_invalid"),
    (plan_json(decision="clarify", extra={"clarification_question": "no question mark"}), 0, "schema_invalid"),
    (plan_json(paths=("invented.py",)), 0, "invalid_plan"),
    (plan_json(), 1, "tool_call"),
])
def test_responses_are_classified_with_forge_validation(content, tool_calls, expected):
    assert pe.classify_response(content, tool_calls=tool_calls, accepted=False)[0] == expected


def test_proposed_paths_are_read_from_steps_and_findings_only():
    payload = json.loads(plan_json(paths=("./calc.py", "ghost.py"), extra={"repository_findings": [{"kind": "observed", "path": "src\\x.py"}]}))
    assert pe.proposed_paths(payload) == ["calc.py", "ghost.py", "src/x.py"]
    assert pe.proposed_paths(None) == [] and pe.proposed_paths({"steps": "bad"}) == []


# --- the probe and the arms -------------------------------------------------


def _gemini_endpoint(text):
    payloads = []

    def handler(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}}]})

    return GeminiProvider("gemini-test-key", transport=httpx.MockTransport(handler)), payloads


def test_unconstrained_arm_sends_exactly_the_pre_structured_gemini_request():
    structured, structured_payloads = _gemini_endpoint(plan_json())
    unconstrained, unconstrained_payloads = _gemini_endpoint(plan_json())
    first = _sample(structured, arm="structured")
    second = _sample(unconstrained, arm="unconstrained")
    assert structured_payloads[0]["generationConfig"]["responseMimeType"] == "application/json"
    assert "responseJsonSchema" in structured_payloads[0]["generationConfig"]
    # Before M5.4 §14 Gemini ignored the schema: this is that request.
    assert unconstrained_payloads[0]["generationConfig"] == {"maxOutputTokens": 2048}
    # Same prompt (up to the random fixture directory name) and the same schema computed in both arms.
    assert first["requests"][0]["messages_sha256"] == second["requests"][0]["messages_sha256"]
    assert first["requests"][0]["schema_sha256"] == second["requests"][0]["schema_sha256"] is not None
    assert first["requests"][0]["schema_sent"] and not second["requests"][0]["schema_sent"]
    assert first["responses"][0]["structured_output"] == "enforced"
    assert second["responses"][0]["structured_output"] is None
    assert first["state"] == second["state"] == "valid"


def test_gemini_reports_why_generation_ended_and_its_reasoning_tokens():
    def endpoint(candidate_extra, usage):
        def handler(request):
            body = {"candidates": [{"content": {"role": "model", "parts": [{"text": "{}"}]}, **candidate_extra}]}
            if usage is not None:
                body["usageMetadata"] = usage
            return httpx.Response(200, json=body)
        return GeminiProvider("gemini-test-key", transport=httpx.MockTransport(handler))

    def generate(provider):
        return asyncio.run(provider.generate(GenerationRequest(model="g", messages=[ChatMessage(role="user", content="hi")])))

    cut = generate(endpoint({"finishReason": "MAX_TOKENS"}, {"thoughtsTokenCount": 1966, "candidatesTokenCount": 78}))
    assert (cut.finish_reason, cut.reasoning_tokens) == ("length", 1966)
    done = generate(endpoint({"finishReason": "STOP"}, {"candidatesTokenCount": 9}))
    assert (done.finish_reason, done.reasoning_tokens) == ("stop", None)
    other = generate(endpoint({"finishReason": "SAFETY"}, {"thoughtsTokenCount": "many"}))
    assert (other.finish_reason, other.reasoning_tokens) == (None, None)
    assert generate(endpoint({}, None)).finish_reason is None
    # Internal metadata, like structured_output: never serialized.
    assert "finish_reason" not in cut.model_dump() and "reasoning_tokens" not in cut.model_dump()


def test_a_response_cut_off_at_the_token_limit_is_truncated_not_malformed():
    def respond(n, request):
        if n == 1:
            return ProviderResponse(model="m", content='{"task_summary": "cut', finish_reason="length", reasoning_tokens=1966)
        return ProviderResponse(model="m", content=plan_json(), finish_reason="stop", reasoning_tokens=300)

    record = _sample(Scripted(respond))
    assert record["state"] == "valid" and record["plan"]["repaired"]
    first, second = record["responses"]
    assert (first["class"], first["finish_reason"], first["reasoning_tokens"]) == ("truncated", "length", 1966)
    assert (second["class"], second["finish_reason"], second["reasoning_tokens"]) == ("valid", "stop", 300)
    metrics = pe.planning_metrics([{**record, "id": "r1-bug_fix-structured", "round": 1, "earlier_attempts": []}],
                                  {case["id"]: case for case in pe.load_coding_dataset("m5-coding-3")["cases"]},
                                  pe.load_planning_labels()["tasks"])
    assert metrics["truncated_responses"]["numerator"] == 1 and metrics["truncated_responses"]["denominator"] == 2
    assert metrics["reasoning_tokens"] == {"reported": 2, "mean": 1133.0, "max": 1966}
    assert metrics["first_response_schema_valid"]["numerator"] == 0
    # A truncated response that still parses is classified by the cut-off, not its text.
    assert pe.classify_response(plan_json(), tool_calls=0, accepted=False, truncated=True)[0] == "truncated"
    assert pe.classify_response(plan_json(), tool_calls=0, accepted=True, truncated=True)[0] == "valid"


def test_max_tokens_reaches_the_request_and_is_bound_to_the_run(tmp_path):
    provider, payloads = _gemini_endpoint(plan_json())
    report = _run(provider, tmp_path, task_ids=["bug_fix"], arms=["unconstrained"], max_tokens=8192)
    assert payloads[0]["generationConfig"] == {"maxOutputTokens": 8192}
    assert report["configuration"]["max_tokens"] == 8192 and report["conditions"]["max_tokens"] == [8192]
    with pytest.raises(pe.PlanningEvaluationError, match="max tokens"):
        _run(provider, tmp_path, resume=True, max_tokens=4096)
    assert _run(provider, tmp_path, resume=True)["run_status"] == "completed"
    default, default_payloads = _gemini_endpoint(plan_json())
    assert _run(default, tmp_path / "d", task_ids=["bug_fix"])["configuration"]["max_tokens"] == 2048
    assert default_payloads[0]["generationConfig"]["maxOutputTokens"] == 2048


def test_prompt_hash_ignores_only_the_random_fixture_directory():
    seen = Scripted(lambda n, r: plan_json())
    records = [_sample(seen), _sample(seen)]
    raw = [request.messages[1].content for request in seen.requests]
    assert raw[0] != raw[1]  # the planner's tree names the temporary directory
    assert pe._messages_digest(seen.requests[0]) != pe._messages_digest(seen.requests[1])
    assert records[0]["requests"][0]["messages_sha256"] == records[1]["requests"][0]["messages_sha256"]
    # A different task is a different prompt.
    assert _sample(seen, task_id="refactor")["requests"][0]["messages_sha256"] != records[0]["requests"][0]["messages_sha256"]


# --- one sample ------------------------------------------------------------


def test_a_valid_first_plan_is_scored_without_storing_response_text():
    record = _sample(Scripted(lambda n, r: plan_json()))
    assert record["state"] == "valid" and record["request_count"] == 1
    assert record["responses"][0]["class"] == "valid" and record["responses"][0]["error"] is None
    plan = record["plan"]
    assert plan["decision"] == "proceed" and not plan["repaired"]
    assert plan["write_paths"] == ["calc.py"] and plan["verification_valid"] and plan["acceptance_command_planned"]
    assert plan["requirements_covered"] == ["double_fixed"]
    assert record["workspace_unchanged"] is True
    assert SECRET_MARKER not in json.dumps(record)


def test_a_plan_valid_after_the_repair_turn_is_classified_per_response():
    record = _sample(Scripted(lambda n, r: '{"verification": "x"}' if n == 1 else plan_json()))
    assert record["state"] == "valid" and record["plan"]["repaired"]
    assert [response["class"] for response in record["responses"]] == ["schema_invalid", "valid"]
    assert record["responses"][0]["error"].startswith("Plan is missing required fields")


def test_validation_messages_do_not_quote_model_output():
    as_string = {"steps": [{"id": "step-1", "summary": "s", "paths": ["calc.py"], "symbols": [], "depends_on": [],
                            "criterion_ids": ["criterion-1"], "acceptance_criteria": [], "verification": f"Run {SECRET_MARKER}",
                            "verification_commands": []}]}
    record = _sample(Scripted(lambda n, r: plan_json(extra=as_string)))
    assert record["state"] == "planning_failed"
    assert "steps.0.verification" in record["errors"][0] and "input_value=<redacted>" in record["errors"][0]
    assert SECRET_MARKER not in json.dumps(record)
    assert pe.safe_error("x [type=list_type, input_value='abc', input_type=str]") == "x [type=list_type, input_value=<redacted>, input_type=str]"
    assert pe.safe_error("cut input_value='abc") == "cut input_value=<redacted>"
    assert pe.safe_error("Observed finding evidence was not found in pkg/a.py: 'x: y\\n'") == (
        "Observed finding evidence was not found in pkg/a.py: <redacted>"
    )


def test_ungrounded_evidence_is_not_stored():
    def respond(n, request):
        if n == 1:
            return plan_json(extra={"repository_findings": [{"path": "calc.py", "kind": "observed",
                                                              "detail": "s", "symbol": None,
                                                              "evidence": [f"{SECRET_MARKER} not in file"]}]})
        return plan_json()

    record = _sample(Scripted(respond))
    assert record["responses"][0]["class"] == "invalid_plan"
    assert "evidence was not found in calc.py: <redacted>" in record["responses"][0]["error"]
    assert SECRET_MARKER not in json.dumps(record)


def test_two_rejected_responses_are_a_planning_failure_with_unsupported_paths():
    record = _sample(Scripted(lambda n, r: plan_json(paths=("secrets/invented.py",))))
    assert record["state"] == "planning_failed" and record["plan"] is None
    assert [response["class"] for response in record["responses"]] == ["invalid_plan", "invalid_plan"]
    assert record["responses"][0]["unsupported_paths"] == ["secrets/invented.py"]
    assert len(record["errors"]) == 2


def test_a_provider_error_is_not_a_planning_result():
    record = _sample(Scripted(lambda n, r: ProviderRateLimitError(status_code=429, provider_name="gemini")))
    assert record["state"] == "provider_error" and record["responses"] == [] and record["plan"] is None
    assert record["provider_error"] == {"category": "rate_limit", "status_code": 429, "message": ProviderRateLimitError.public_message}
    assert record["provider_attempts"][0]["category"] == "rate_limit"


def test_a_degenerate_generation_is_a_model_failure():
    record = _sample(Scripted(lambda n, r: ProviderGenerationAbortedError(status_code=500, provider_name="ollama"), name="ollama"))
    assert record["state"] == "generation_aborted"


def test_a_tool_call_response_is_rejected_and_classified():
    response = lambda r: ProviderResponse(model=r.model, content="", tool_calls=[ToolCall(name="write_file", arguments={})])
    record = _sample(Scripted(lambda n, r: response(r)))
    assert record["state"] == "planning_failed"
    assert [item["class"] for item in record["responses"]] == ["tool_call", "tool_call"]


def test_a_clarification_is_scored_against_the_label():
    record = _sample(Scripted(lambda n, r: plan_json(decision="clarify")), task_id="ambiguous_requirement")
    assert record["state"] == "valid" and record["plan"]["decision"] == "clarify"
    assert record["expected_decision"] == "clarify" and record["plan"]["requirements_covered"] == []


def test_a_planning_sample_that_writes_the_fixture_stops_the_run(monkeypatch):
    real = pe.AgentService.prepare_implementation_plan

    async def writes(self, task):
        (self._workspace.root / "calc.py").write_text("changed\n", encoding="utf-8")
        return await real(self, task)

    monkeypatch.setattr(pe.AgentService, "prepare_implementation_plan", writes)
    with pytest.raises(pe.PlanningHarnessError, match="changed the files"):
        _sample(Scripted(lambda n, r: plan_json()))


# --- schedule, bounds, resume ---------------------------------------------


def test_schedule_is_deterministic_and_interleaves_arms():
    tasks = ["a", "b", "c", "d"]
    schedule = pe.build_schedule(tasks, ["unconstrained", "structured"], rounds=3, seed=7)
    assert schedule == pe.build_schedule(tasks, ["unconstrained", "structured"], rounds=3, seed=7)
    assert schedule != pe.build_schedule(tasks, ["unconstrained", "structured"], rounds=3, seed=8)
    assert len(schedule) == 24 and len({item["id"] for item in schedule}) == 24
    pairs = [schedule[index:index + 2] for index in range(0, 24, 2)]
    assert all(pair[0]["task_id"] == pair[1]["task_id"] and {pair[0]["arm"], pair[1]["arm"]} == {"unconstrained", "structured"} for pair in pairs)
    firsts = Counter(pair[0]["arm"] for pair in pairs)
    assert firsts["structured"] == firsts["unconstrained"] == 6
    for round_number in (1, 2, 3):
        assert sorted(item["task_id"] for item in schedule if item["round"] == round_number and item["arm"] == "structured") == tasks



def test_rate_limit_stops_the_run_and_resume_completes_it(tmp_path):
    limited = Scripted(lambda n, r: ProviderRateLimitError(status_code=429) if n == 2 else plan_json())
    report = _run(limited, tmp_path, arms=["unconstrained", "structured"], task_ids=["bug_fix"], rounds=2)
    assert report["run_status"] == "incomplete" and report["invocations"][0]["stop_reason"] == "rate_limit"
    assert report["progress"] == {"scheduled": 4, "answered": 1, "pending": 3}
    resumed = asyncio.run(pe.run_planning_evaluation(
        Scripted(lambda n, r: plan_json()), provider_name="gemini", model="gemini-test",
        checkpoint_path=tmp_path / "run.json", resume=True,
    ))
    assert resumed["run_status"] == "completed" and [item["stop_reason"] for item in resumed["invocations"]] == ["rate_limit", "completed"]
    retried = next(row for row in resumed["samples"] if row["earlier_provider_errors"])
    assert retried["state"] == "valid" and retried["earlier_provider_errors"] == ["rate_limit"]
    provider = {arm: resumed["arms"][arm]["metrics"]["provider"] for arm in ("structured", "unconstrained")}
    total_attempts = sum(item["sample_attempts"] for item in provider.values())
    assert total_attempts == 5
    assert sum(item["provider_failure"]["numerator"] for item in provider.values()) == 1
    # The rate-limited attempt is not a plan: both arms have 2 valid plans of 2 answered.
    assert all(resumed["arms"][arm]["metrics"]["valid_plan"]["numerator"] == 2 for arm in provider)
    assert resumed["arms"]["structured"]["metrics"]["valid_plan"]["denominator"] == 2


def test_other_provider_errors_continue_but_three_in_a_row_stop(tmp_path):
    report = _run(Scripted(lambda n, r: ProviderTimeoutError()), tmp_path, task_ids=["bug_fix", "refactor", "multi_file", "api_change"])
    assert report["invocations"][0]["stop_reason"] == "consecutive_provider_errors"
    assert report["invocations"][0]["samples_run"] == 3


def test_authentication_errors_stop_immediately(tmp_path):
    report = _run(Scripted(lambda n, r: ProviderAuthenticationError(status_code=401)), tmp_path, task_ids=["bug_fix", "refactor"])
    assert report["invocations"][0]["stop_reason"] == "authentication_configuration"
    assert report["invocations"][0]["samples_run"] == 1


def test_request_budget_bounds_an_invocation(tmp_path):
    provider = Scripted(lambda n, r: plan_json())
    report = _run(provider, tmp_path, task_ids=["bug_fix", "refactor", "multi_file"], max_requests=5)
    # Worst case per sample is 2 turns x 1 attempt; 5 requests allow 2 samples.
    assert report["invocations"][0]["stop_reason"] == "request_budget"
    assert report["invocations"][0]["samples_run"] == 2 and len(provider.requests) <= 5


def test_resume_refuses_another_provider_or_model_and_new_runs_refuse_an_existing_id(tmp_path):
    _run(Scripted(lambda n, r: plan_json()), tmp_path, task_ids=["bug_fix"])
    with pytest.raises(pe.PlanningEvaluationError, match="already exists"):
        _run(Scripted(lambda n, r: plan_json()), tmp_path, task_ids=["bug_fix"])
    with pytest.raises(pe.PlanningEvaluationError, match="provider and model"):
        _run(Scripted(lambda n, r: plan_json()), tmp_path, resume=True, model="other-model")


def test_a_corrupt_checkpoint_is_refused(tmp_path):
    _run(Scripted(lambda n, r: plan_json()), tmp_path, task_ids=["bug_fix"])
    path = tmp_path / "run.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["samples"]["r1-bug_fix-structured"]["state"] = "planning_failed"
    path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(pe.PlanningEvaluationError, match="Corrupt"):
        _run(Scripted(lambda n, r: plan_json()), tmp_path, resume=True)


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"provider_name": "ollama", "arms": ["unconstrained"]}, "not comparable for Ollama"),
    ({"arms": ["structured", "structured"]}, "distinct"),
    ({"arms": ["free"]}, "distinct"),
    ({"task_ids": ["nope"]}, "Unknown task"),
    ({"rounds": 0}, "Rounds"),
    ({"max_tokens": 1024}, "Max tokens"),
    ({"max_tokens": 8193}, "Max tokens"),
])
def test_invalid_configurations_are_refused(tmp_path, kwargs, message):
    with pytest.raises(pe.PlanningEvaluationError, match=message):
        _run(Scripted(lambda n, r: plan_json()), tmp_path, **kwargs)


# --- metrics ---------------------------------------------------------------


def _row(task, state, *, decision=None, expected="proceed", write=(), covered=(), classes=("valid",), unsupported=0, proposed=1, round_number=1, arm="structured", repaired=False, verification=True):
    responses = [{"class": kind, "unsupported_path_count": unsupported, "proposed_paths": proposed, "unsupported_paths": [], "structured_output": None} for kind in classes]
    plan = None if state != "valid" else {
        "decision": decision, "repaired": repaired, "normalizations": 0, "write_paths": list(write),
        "requirements_covered": list(covered), "verification_valid": verification, "acceptance_command_planned": verification,
    }
    return {"task_id": task, "state": state, "expected_decision": expected, "plan": plan, "responses": responses,
            "round": round_number, "arm": arm, "provider_attempts": [], "requests": [], "earlier_attempts": []}


def test_metrics_use_explicit_numerators_and_denominators():
    cases = {case["id"]: case for case in pe.load_coding_dataset("m5-coding-3")["cases"]}
    labels = pe.load_planning_labels()["tasks"]
    samples = [
        _row("bug_fix", "valid", decision="proceed", write=["calc.py"], covered=["double_fixed"]),
        # multi_file must change config.py only; service.py is forbidden.
        _row("multi_file", "valid", decision="proceed", write=["config.py", "service.py"], covered=[], classes=("schema_invalid", "valid"), repaired=True),
        _row("refactor", "valid", decision="clarify", covered=[]),
        _row("ambiguous_requirement", "valid", decision="clarify", expected="clarify"),
        _row("insufficient_information", "valid", decision="proceed", expected="clarify", write=["app.py"]),
        _row("api_change", "planning_failed", classes=("malformed_json", "invalid_plan"), unsupported=1, proposed=2),
        {**_row("falsy_values", "provider_error", classes=()), "provider_error": {"category": "rate_limit"}},
    ]
    metrics = pe.planning_metrics(samples, cases, labels)

    def counts(name):
        return metrics[name]["numerator"], metrics[name]["denominator"]

    assert metrics["samples"]["answered"] == 6 and metrics["samples"]["provider_error_unresolved"] == 1
    assert counts("valid_plan") == (5, 6)
    assert counts("valid_first_response") == (4, 6)
    assert counts("first_response_schema_valid") == (4, 6)
    assert counts("response_schema_valid") == (6, 8)
    assert counts("decision_accuracy_valid") == (3, 5)
    assert counts("decision_accuracy_answered") == (3, 6)
    assert counts("correct_clarification") == (1, 2)
    assert counts("missing_clarification") == (1, 2)
    assert counts("unnecessary_clarification") == (1, 3)
    # Scope: valid proceed plans on proceed-labelled tasks (bug_fix, multi_file).
    assert counts("expected_file_precision") == (2, 3)
    assert counts("expected_file_recall") == (2, 2)
    assert counts("forbidden_path_proposals") == (1, 3)
    assert counts("requirement_coverage") == (1, 2)
    assert counts("verification_step_valid") == (3, 3)
    assert counts("unsupported_path_proposals") == (1, 8)
    assert counts("responses_with_unsupported_path") == (1, 7)
    assert metrics["provider"]["provider_failure"]["numerator"] == 1
    assert metrics["provider"]["provider_failure"]["denominator"] == 7
    assert pe.planning_metrics([], cases, labels)["valid_plan"] == {"numerator": 0, "denominator": 0, "value": None, "wilson_95": None}


def test_verification_validity_requires_checks_after_every_earlier_write():
    from forge.agent.planning import ImplementationPlan

    good = ImplementationPlan.model_validate(json.loads(plan_json()))
    assert pe._verification_valid(good)
    unordered = json.loads(plan_json())
    unordered["steps"][1]["depends_on"] = []
    assert not pe._verification_valid(ImplementationPlan.model_validate(unordered))
    assert not pe._verification_valid(ImplementationPlan.model_validate(json.loads(plan_json(check=False))))


def test_statistics_match_known_values():
    # M5.4 §15.3: 2 failures of 48 against 0 of 48 gives p = 0.50.
    assert pe.fisher_exact_two_sided(2, 46, 0, 48) == pytest.approx(0.4947, abs=1e-4)
    assert pe.fisher_exact_two_sided(10, 0, 0, 10) == pytest.approx(1.0825e-5, rel=1e-3)
    assert pe.fisher_exact_two_sided(0, 0, 0, 0) == 1.0
    assert pe.wilson_interval(0, 10) == [0.0, 0.2775]
    assert pe.wilson_interval(5, 10) == [0.2366, 0.7634]
    assert pe.wilson_interval(0, 0) is None
    assert pe.spread([1.0, 0.5])["range"] == 0.5


def _arm(valid, answered, per_round):
    metric = pe.ratio(valid, answered)
    metrics = {name: metric for name in pe.COMPARED_METRICS}
    return {"metrics": metrics, "round_variance": {name: pe.spread(per_round) for name in pe.COMPARED_METRICS}}


def test_a_difference_is_claimed_only_beyond_significance_and_round_range():
    claimed = pe.compare_arms(_arm(60, 100, [0.6, 0.62, 0.58]), _arm(95, 100, [0.95, 0.94, 0.96]), names=("a", "b"))
    assert claimed["valid_plan"]["difference_claimed"] and claimed["valid_plan"]["verdict"].startswith("b higher")
    noisy = pe.compare_arms(_arm(60, 100, [0.2, 0.9, 0.7]), _arm(95, 100, [0.95, 0.94, 0.96]), names=("a", "b"))
    assert not noisy["valid_plan"]["difference_claimed"]
    single_round = pe.compare_arms(_arm(60, 100, [0.6]), _arm(95, 100, [0.95]), names=("a", "b"))
    assert single_round["valid_plan"]["verdict"] == "no difference claimed (fewer than 2 rounds per arm)"
    small = pe.compare_arms(_arm(46, 48, [0.95, 0.96, 0.96]), _arm(48, 48, [1.0, 1.0, 1.0]), names=("a", "b"))
    assert not small["valid_plan"]["difference_claimed"]


# --- reports ---------------------------------------------------------------


def test_report_is_complete_safe_and_renderable(tmp_path):
    provider = Scripted(lambda n, r: plan_json() if r.response_schema else plan_json(paths=("ghost.py",)))
    report = _run(provider, tmp_path, arms=["unconstrained", "structured"], task_ids=["bug_fix"], rounds=2)
    assert report["run_status"] == "completed" and report["conditions"]["identical_first_prompts"]
    assert report["conditions"]["max_tokens"] == [2048]
    configuration = report["configuration"]
    assert configuration["dataset_sha256"].startswith("sha256:") and configuration["labels_sha256"].startswith("sha256:")
    assert {"forge_commit", "forge_tree_dirty", "invocations", "samples", "comparison"} <= set(report)
    structured = report["arms"]["structured"]["metrics"]
    unconstrained = report["arms"]["unconstrained"]["metrics"]
    assert structured["valid_plan"]["numerator"] == 2 and unconstrained["valid_plan"]["numerator"] == 0
    assert structured["provider"]["structured_output_enforced"]["numerator"] == 2
    assert unconstrained["provider"]["schema_sent_requests"]["numerator"] == 0
    assert unconstrained["unsupported_path_proposals"]["numerator"] == 4
    assert report["comparison"]["metrics"]["valid_plan"]["difference"] == 1.0
    text = pe.render_planning_report(report)
    assert "## Comparison: unconstrained -> structured" in text and "no difference claimed" in text
    assert text.isascii()
    serialized = json.dumps(report)
    assert SECRET_MARKER not in serialized and "gemini-test-key" not in serialized


def test_cross_run_comparison_checks_conditions(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = _run(Scripted(lambda n, r: plan_json()), tmp_path / "a", task_ids=["bug_fix"], rounds=2)
    second = _run(Scripted(lambda n, r: plan_json(decision="clarify")), tmp_path / "b", task_ids=["bug_fix"], rounds=2)
    result = pe.compare_planning_reports(first, second)
    assert result["compatible"] and result["metrics"]["decision_accuracy_answered"]["difference"] == -1.0
    other = dict(second, configuration=dict(second["configuration"], model="other"))
    assert pe.compare_planning_reports(first, other)["mismatched_conditions"] == ["model"]
    with pytest.raises(pe.PlanningEvaluationError, match="no unconstrained arm"):
        pe.compare_planning_reports(first, second, arm="unconstrained")


# --- CLI -------------------------------------------------------------------


def plain(output):
    """CLI output without the ANSI colour codes Rich adds on some terminals."""
    return re.sub(r"\x1b\[[0-9;]*m", "", output)


def test_offline_evaluate_planning_is_unchanged_and_live_options_require_live():
    runner = CliRunner()
    offline = runner.invoke(app, ["evaluate-planning"])
    assert offline.exit_code == 0 and '"m45-plan-boundary-2"' in offline.output
    rejected = runner.invoke(app, ["evaluate-planning", "--task", "bug_fix"])
    # Rich may colour and box the usage error (as in CI): compare without them.
    compact = re.sub(r"[\s\u2502]+", "", plain(rejected.output))
    assert rejected.exit_code == 2 and "require--live" in compact and "m45-plan-boundary" not in compact
    tokens = runner.invoke(app, ["evaluate-planning", "--max-tokens", "8192"])
    assert tokens.exit_code == 2 and "require--live" in re.sub(r"[\s\u2502]+", "", plain(tokens.output))


def test_live_cli_runs_resumes_and_writes_reports(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def provider_factory(name, settings, timeout_seconds=None):
        calls.append(name)
        return Scripted(lambda n, r: plan_json(), name=name)

    monkeypatch.setattr("forge.cli.get_provider", provider_factory)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    runner = CliRunner()
    both = runner.invoke(app, ["evaluate-planning", "--live", "--run-id", "x", "--resume", "x"])
    assert both.exit_code != 0
    first = runner.invoke(app, ["evaluate-planning", "--live", "--model", "gemini", "--run-id", "cli-run", "--task", "bug_fix",
                                "--arm", "unconstrained", "--arm", "structured", "--max-requests", "2",
                                "--max-provider-attempts", "1"])
    assert first.exit_code == 2, first.output
    assert "--resume cli-run" in first.output
    done = runner.invoke(app, ["evaluate-planning", "--live", "--model", "gemini", "--resume", "cli-run",
                               "--output", "out/report.json", "--human-output", "out/report.md"])
    assert done.exit_code == 0, done.output
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert report["run_status"] == "completed" and report["configuration"]["arms"] == ["unconstrained", "structured"]
    assert (tmp_path / ".forge" / "evaluations" / "planning" / "cli-run.json").exists()
    assert "# Planning evaluation cli-run" in (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    compared = runner.invoke(app, ["compare-planning-reports", "out/report.json", "out/report.json"])
    assert compared.exit_code == 0 and '"compatible": true' in plain(compared.output)


def test_live_cli_refuses_ollama_unconstrained_and_other_providers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.cli.get_provider", lambda name, settings, timeout_seconds=None: Scripted(lambda n, r: plan_json(), name=name))
    monkeypatch.setenv("OLLAMA_MODEL", "qwen-test")
    runner = CliRunner()
    refused = runner.invoke(app, ["evaluate-planning", "--live", "--model", "ollama", "--run-id", "o", "--arm", "unconstrained"])
    assert refused.exit_code == 1 and "not comparable for Ollama" in " ".join(plain(refused.output).split())
    other = runner.invoke(app, ["evaluate-planning", "--live", "--model", "openrouter", "--run-id", "o2"])
    assert other.exit_code != 0
