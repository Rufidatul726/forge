"""M5.4 increment 4: Gemini structured planning output.

Gemini's ``responseJsonSchema`` accepts Forge's grounded plan schema once the
decoding-state-heavy keywords are removed (verified against
gemini-3.1-flash-lite for all 16 m5-coding-3 planning schemas). The provider
applies it only to requests that carry a schema and no tools, falls back to
the unconstrained request on HTTP 400, and reports which happened. Forge's
own plan validation stays authoritative either way.
"""
import asyncio
import json

import httpx
import pytest

from forge.agent import AgentService, AgentTaskRequest
from forge.agent.coding_benchmark import ProviderRequestAttempt, isolated_coding_fixture
from forge.providers.cloud import GeminiProvider, _GEMINI_DECODING_OMITTED, _gemini_response_json_schema
from forge.providers.errors import ProviderRateLimitError, ProviderRequestError, ProviderUnavailableError
from forge.providers.models import ChatMessage, GenerationRequest, ToolDefinition

SCHEMA = {
    "type": "object", "title": "Plan", "required": ["steps"], "additionalProperties": False,
    "$defs": {"Step": {"type": "object", "required": ["verification"], "properties": {
        "verification": {"type": "array", "items": {"type": "string", "maxLength": 300}, "maxItems": 8},
        "id": {"type": "string", "pattern": "^step-[0-9]+$", "default": "step-1"},
        "kind": {"anyOf": [{"enum": ["observed"]}, {"enum": ["uncertainty"]}]},
    }}},
    "properties": {"steps": {"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/Step"}}},
}


def _reply(text: str) -> httpx.Response:
    return httpx.Response(200, json={"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}]})


class Gemini:
    """Mock Gemini endpoint: returns the queued responses and records payloads."""

    def __init__(self, *responses: httpx.Response):
        self.responses = list(responses)
        self.payloads: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith(":generateContent")
        self.payloads.append(json.loads(request.content))
        return self.responses.pop(0)

    def provider(self) -> GeminiProvider:
        return GeminiProvider("gemini-test-key", transport=httpx.MockTransport(self))


def _request(**extra) -> GenerationRequest:
    return GenerationRequest(model="gemini-3.1-flash-lite", messages=[ChatMessage(role="user", content="Plan.")], max_tokens=2048, **extra)


def test_schema_requests_are_decoded_with_a_reduced_json_schema():
    endpoint = Gemini(_reply('{"steps": []}'))
    response = asyncio.run(endpoint.provider().generate(_request(response_schema=SCHEMA)))
    config = endpoint.payloads[0]["generationConfig"]
    assert config["maxOutputTokens"] == 2048 and config["responseMimeType"] == "application/json"
    sent = config["responseJsonSchema"]
    assert sent == _gemini_response_json_schema(SCHEMA)
    text = json.dumps(sent)
    assert not any(f'"{keyword}"' in text for keyword in _GEMINI_DECODING_OMITTED)
    # Structure that decoding enforces is kept: references, unions, enums, required fields.
    assert sent["$defs"]["Step"]["required"] == ["verification"]
    assert sent["properties"]["steps"]["items"] == {"$ref": "#/$defs/Step"}
    assert sent["$defs"]["Step"]["properties"]["kind"]["anyOf"][0] == {"enum": ["observed"]}
    assert sent["additionalProperties"] is False
    assert "responseSchema" not in config
    assert response.structured_output == "enforced" and response.content == '{"steps": []}'


def test_requests_without_a_schema_are_unchanged():
    endpoint = Gemini(_reply("hello"))
    response = asyncio.run(endpoint.provider().generate(_request()))
    assert endpoint.payloads[0]["generationConfig"] == {"maxOutputTokens": 2048}
    assert response.structured_output is None


def test_schema_is_not_combined_with_tools():
    endpoint = Gemini(_reply("hello"))
    tool = ToolDefinition(name="read_file", description="Read a file.", parameters={"type": "object", "properties": {"path": {"type": "string"}}})
    response = asyncio.run(endpoint.provider().generate(_request(response_schema=SCHEMA, tools=[tool])))
    assert endpoint.payloads[0]["generationConfig"] == {"maxOutputTokens": 2048}
    assert "tools" in endpoint.payloads[0] and response.structured_output is None


def test_a_rejected_schema_falls_back_to_the_unconstrained_request():
    endpoint = Gemini(httpx.Response(400, json={"error": {"message": "too many states"}}), _reply('{"steps": []}'))
    response = asyncio.run(endpoint.provider().generate(_request(response_schema=SCHEMA)))
    assert len(endpoint.payloads) == 2
    assert "responseJsonSchema" in endpoint.payloads[0]["generationConfig"]
    assert endpoint.payloads[1]["generationConfig"] == {"maxOutputTokens": 2048}
    assert endpoint.payloads[1]["contents"] == endpoint.payloads[0]["contents"]
    assert response.structured_output == "fallback_unconstrained"


def test_a_second_rejection_surfaces_as_the_usual_request_error():
    endpoint = Gemini(httpx.Response(400, json={}), httpx.Response(400, json={}))
    with pytest.raises(ProviderRequestError) as caught:
        asyncio.run(endpoint.provider().generate(_request(response_schema=SCHEMA)))
    assert caught.value.status_code == 400 and len(endpoint.payloads) == 2


@pytest.mark.parametrize("status, error", [(429, ProviderRateLimitError), (500, ProviderUnavailableError), (401, ProviderRequestError)])
def test_other_failures_do_not_trigger_the_fallback(status, error):
    endpoint = Gemini(httpx.Response(status, json={}))
    with pytest.raises(error):
        asyncio.run(endpoint.provider().generate(_request(response_schema=SCHEMA)))
    assert len(endpoint.payloads) == 1  # retries stay the agent loop's decision


def test_upstream_error_bodies_are_never_exposed():
    endpoint = Gemini(httpx.Response(400, json={"error": {"message": "secret-upstream-detail"}}), httpx.Response(400, json={"error": {"message": "secret-upstream-detail"}}))
    with pytest.raises(ProviderRequestError) as caught:
        asyncio.run(endpoint.provider().generate(_request(response_schema=SCHEMA)))
    assert "secret-upstream-detail" not in f"{caught.value} {caught.value.public_message} {caught.value.safe_detail}"


def test_reduction_keeps_real_planning_schemas_structural():
    """The schemas Forge actually sends lose only the omitted keywords."""
    captured = []

    class Capture:
        name = "capture"

        async def generate(self, request):
            captured.append(request.response_schema)
            from forge.providers.models import GenerationResult
            return GenerationResult(model="t", content="{}")

    with isolated_coding_fixture("dependency_refactor", "m5-coding-3") as fixture:
        asyncio.run(AgentService(fixture.root, Capture()).prepare_implementation_plan(
            AgentTaskRequest(model="t", messages=[ChatMessage(role="user", content="Rename name to title.")])))
    reduced = _gemini_response_json_schema(captured[0])

    def keys(value):
        if isinstance(value, dict):
            yield from value
            for item in value.values():
                yield from keys(item)
        elif isinstance(value, list):
            for item in value:
                yield from keys(item)

    assert not set(keys(reduced)) & _GEMINI_DECODING_OMITTED
    assert set(keys(captured[0])) - set(keys(reduced)) <= _GEMINI_DECODING_OMITTED
    assert {"$defs", "$ref", "anyOf", "enum", "required"} <= set(keys(reduced))


# --- through Forge's planner -----------------------------------------------------

@pytest.fixture
def no_research(monkeypatch):
    from forge.config import ForgeSettings

    monkeypatch.setenv("OLLAMA_MODEL", "test-ollama")
    monkeypatch.setattr("forge.agent.service.get_settings", lambda: ForgeSettings(_env_file=None, agent_research_max_calls=0))


def _plan(verification) -> str:
    return json.dumps({
        "task_summary": "Fix double.", "missing_information": [], "decision": "proceed", "clarification_question": "",
        "requirements": ["double returns twice its input."], "acceptance_criteria": ["double returns twice its input."], "repository_findings": [],
        "steps": [{"id": "step-1", "summary": "Edit calc.py", "paths": ["calc.py"], "symbols": [], "depends_on": [],
                   "criterion_ids": ["criterion-1"], "acceptance_criteria": [], "verification": verification, "verification_commands": []}],
        "risks": [], "assumptions": [], "uncertainties": [],
    })


def _prepare(endpoint):
    with isolated_coding_fixture("bug_fix", "m5-coding-3") as fixture:
        service = AgentService(fixture.root, endpoint.provider())
        result = asyncio.run(service.prepare_implementation_plan(
            AgentTaskRequest(model="gemini-3.1-flash-lite", messages=[ChatMessage(role="user", content="Fix double.")])))
    return service, result


def test_valid_structured_plan_is_accepted_and_recorded(no_research):
    endpoint = Gemini(_reply(_plan(["calc.py doubles its input."])))
    service, result = _prepare(endpoint)
    assert result.plan is not None and not result.errors
    assert "responseJsonSchema" in endpoint.payloads[0]["generationConfig"]
    attempt = service.provider_attempts[-1]
    assert attempt["success"] and attempt["structured_output"] == "enforced"
    assert ProviderRequestAttempt.model_validate(attempt | {"configuration": "unit"}).structured_output == "enforced"


@pytest.mark.parametrize("content", [
    _plan("run the tests"),          # the M5.3 Gemini failure: verification as a string
    '{"task_summary": "x"',          # malformed (e.g. truncated) JSON
    "Here is the plan: step 1",      # not JSON at all
])
def test_invalid_output_is_still_rejected_by_forge_validation(no_research, content):
    endpoint = Gemini(_reply(content), _reply(content))
    service, result = _prepare(endpoint)
    assert result.plan is None and result.errors
    assert len(endpoint.payloads) == 2  # the existing repair turn ran, with the schema again
    assert all("responseJsonSchema" in payload["generationConfig"] for payload in endpoint.payloads)


def test_schema_fallback_is_recorded_and_planning_continues(no_research):
    endpoint = Gemini(httpx.Response(400, json={}), _reply(_plan(["calc.py doubles its input."])))
    service, result = _prepare(endpoint)
    assert result.plan is not None
    assert service.provider_attempts[-1]["structured_output"] == "fallback_unconstrained"


def test_ollama_behaviour_is_unchanged():
    from forge.providers.ollama import OllamaProvider

    seen = []

    def respond(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"model": "m", "message": {"role": "assistant", "content": "{}"}, "done": True})

    response = asyncio.run(OllamaProvider("http://127.0.0.1:11434", transport=httpx.MockTransport(respond)).generate(_request(response_schema=SCHEMA)))
    assert seen[0]["format"] == SCHEMA and response.structured_output is None


def test_structured_output_metadata_is_not_part_of_serialized_responses():
    from forge.providers.models import ProviderResponse

    response = ProviderResponse(model="m", content="{}", structured_output="enforced")
    assert "structured_output" not in response.model_dump() and response.structured_output == "enforced"


def test_live_report_counts_structured_output_modes():
    from forge.agent.coding_benchmark import CodingAttemptRecord, live_evaluation_metrics, load_coding_dataset, render_coding_report

    case = next(item for item in load_coding_dataset()["cases"] if item["id"] == "bug_fix")
    base = {"attempt": 1, "category": "success", "provider": "gemini", "model": "m", "elapsed_ms": 1, "retry_count": 0, "success": True}
    record = CodingAttemptRecord(task_id="bug_fix", benchmark_version="m5-coding-2", final_files=case["files"], state_complete=True, tool_calls=0,
                                 provider_attempts=[base | {"structured_output": "enforced"}, base | {"structured_output": "fallback_unconstrained"}, base])
    metrics = live_evaluation_metrics([case], [record], [], [None], verify_container=False)
    assert metrics["operational"]["structured_output_requests"] == {"enforced": 1, "fallback_unconstrained": 1}
