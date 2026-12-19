"""M5.4 Phase 4 finding: Ollama's repetition abort is a model failure, not an outage.

qwen2.5-coder:7b loops on one m5-coding-3 task at temperature 0 and Ollama
answers HTTP 500 ``prediction aborted, token repeat limit reached`` on every
attempt. Forge used to classify that as ``provider_unavailable`` (retryable),
so the benchmark run stopped and could never complete.
"""
import asyncio
import json

import httpx
import pytest

from forge.agent.failure_analysis import analyze_coding_report
from forge.providers import OllamaProvider, ProviderGenerationAbortedError, ProviderUnavailableError
from forge.providers.models import ChatMessage, GenerationRequest, GenerationResult

ABORT_BODY = {"error": "prediction aborted, token repeat limit reached"}
REQUEST = GenerationRequest(model="qwen2.5-coder:7b", messages=[ChatMessage(role="user", content="hi")])


def _provider(handler) -> OllamaProvider:
    return OllamaProvider("http://127.0.0.1:11434", transport=httpx.MockTransport(handler))


def test_repetition_abort_is_a_non_retryable_generation_failure():
    provider = _provider(lambda request: httpx.Response(500, json=ABORT_BODY))
    with pytest.raises(ProviderGenerationAbortedError) as raised:
        asyncio.run(provider.generate(REQUEST))
    error = raised.value
    assert error.category == "generation_aborted" and error.retryable is False and error.status_code == 500
    # The upstream body is matched, never echoed.
    assert "token repeat" not in error.public_message and error.safe_detail is None


@pytest.mark.parametrize("body", [{"error": "model runner has unexpectedly stopped"}, "not json", ""])
def test_other_server_errors_stay_provider_unavailable(body):
    content = body if isinstance(body, str) else json.dumps(body)
    provider = _provider(lambda request: httpx.Response(500, content=content.encode()))
    with pytest.raises(ProviderUnavailableError):
        asyncio.run(provider.generate(REQUEST))


def test_streaming_classifies_the_abort_before_and_during_the_stream():
    async def collect(provider):
        return [chunk async for chunk in provider.stream_generate(REQUEST)]

    with pytest.raises(ProviderGenerationAbortedError):
        asyncio.run(collect(_provider(lambda request: httpx.Response(500, json=ABORT_BODY))))
    mid_stream = json.dumps({"message": {"role": "assistant", "content": "a"}, "done": False}) + "\n" + json.dumps(ABORT_BODY) + "\n"
    with pytest.raises(ProviderGenerationAbortedError):
        asyncio.run(collect(_provider(lambda request: httpx.Response(200, content=mid_stream.encode()))))


def test_live_run_scores_an_aborted_task_and_continues(tmp_path):
    from forge.agent.coding_benchmark import LiveRunStore, run_live_coding_benchmark

    clarify = '{"task_summary":"Ask","missing_information":["target"],"decision":"clarify","clarification_question":"Which target should change?","requirements":[],"acceptance_criteria":[],"repository_findings":[],"steps":[],"risks":[],"assumptions":[],"uncertainties":[]}'

    class LoopingThenWorkingProvider:
        name = "test"
        calls = 0

        async def generate(self, request):
            type(self).calls += 1
            if type(self).calls == 1:
                raise ProviderGenerationAbortedError(status_code=500, provider_name="ollama")
            return GenerationResult(model=request.model, content=clarify)

    path = tmp_path / "run.json"
    report = asyncio.run(run_live_coding_benchmark(
        LoopingThenWorkingProvider(), provider_name="test", model="test", configuration_id="test",
        task_ids={"bug_fix", "ambiguous_requirement"}, checkpoint_path=path))

    assert report["run_status"] == "completed" and report["task_counts"]["completed"] == 2
    aborted = LiveRunStore.load(path).state["tasks"]["bug_fix"]["attempt"]
    assert aborted["stop_reason"] == "generation_aborted" and aborted["failure_category"] == "generation_aborted"
    assert len(aborted["provider_attempts"]) == 1  # not retried: it fails the same way again
    outcomes = {item["task_id"]: item for item in report["outcomes"]}
    assert outcomes["bug_fix"]["successful"] is False
    # The run went on to the next task, which the model handled.
    assert outcomes["ambiguous_requirement"]["clarification_requested"] is True

    analysis = analyze_coding_report(report)
    assert analysis["category_counts"]["degenerate_generation"] == 1
    assert analysis["category_counts"]["provider_failure"] == 0
