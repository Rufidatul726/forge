"""Regression tests: a client-chosen model name cannot steer provider URLs.

Gemini places the model in the request path. A name such as
``x/../../v1beta/cachedContents?pageSize=1#`` used to send the request, with
the server's API key, to a different Gemini endpoint.
"""

import asyncio
import contextlib

import httpx
import pytest
from forge.agent import AgentTaskRequest
from forge.api.main import create_app
from forge.config import ForgeSettings
from forge.model_names import validate_model_name
from forge.providers.cloud import GeminiProvider
from forge.providers.errors import ProviderError
from forge.providers.models import ChatMessage, GenerationRequest
from pydantic import ValidationError

API_KEY = "a" * 40
ATTACK = "x/../../v1beta/cachedContents?pageSize=1#"

VALID_NAMES = [
    "qwen2.5-coder:7b",
    "gemini-3.1-flash-lite",
    "recursive/flint-v1.1:free",
    "hf.co/bartowski/Qwen2.5-Coder-7B-GGUF:Q4_K_M",
    "~anthropic/claude-latest",
    "llama3",
]

UNSAFE_NAMES = [
    ATTACK,
    "../v1beta/files",
    "models/./gemini",
    "vendor//model",
    "model/",
    "/absolute",
    "gemini?key=x",
    "gemini#frag",
    "gemini%2F..%2Fx",
    "gemini x",
    "gem\\ini",
    "user@host",
    "",
    "   ",
    "m" * 256,
]


@pytest.mark.parametrize("name", VALID_NAMES)
def test_real_model_names_are_accepted(name: str) -> None:
    assert validate_model_name(f"  {name} ") == name
    assert GenerationRequest(model=name, messages=[ChatMessage(role="user", content="hi")]).model == name
    assert AgentTaskRequest(model=name, messages=[ChatMessage(role="user", content="hi")]).model == name


@pytest.mark.parametrize("name", UNSAFE_NAMES)
def test_unsafe_model_names_are_rejected_everywhere(name: str) -> None:
    with pytest.raises(ValueError):
        validate_model_name(name)
    with pytest.raises(ValidationError):
        GenerationRequest(model=name, messages=[ChatMessage(role="user", content="hi")])
    with pytest.raises(ValidationError):
        AgentTaskRequest(model=name, messages=[ChatMessage(role="user", content="hi")])


def test_configured_model_names_use_the_same_rule() -> None:
    with pytest.raises(ValidationError):
        ForgeSettings(_env_file=None, gemini_model="../v1beta/files")
    assert ForgeSettings(_env_file=None, gemini_model="gemini-3.1-flash-lite").gemini_model == "gemini-3.1-flash-lite"


@pytest.mark.parametrize(
    "path",
    ["/api/v1/generate", "/api/v1/agent/tasks", "/api/v1/agent/tasks/stream"],
)
def test_api_rejects_unsafe_model_before_any_provider_call(monkeypatch, tmp_path, path: str) -> None:
    def must_not_be_called(name, settings):
        raise AssertionError("provider must not be reached with an unsafe model name")

    monkeypatch.setattr("forge.api.routes.generation.get_provider", must_not_be_called)
    monkeypatch.setattr("forge.api.routes.agent.get_provider", must_not_be_called)
    app = create_app(
        ForgeSettings(_env_file=None, forge_api_key=API_KEY, agent_workspace_root=tmp_path)
    )

    async def send() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.post(
                path,
                json={"model": ATTACK, "messages": [{"role": "user", "content": "hi"}]},
                headers={"Authorization": f"Bearer {API_KEY}"},
            )

    response = asyncio.run(send())

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


@pytest.mark.parametrize("streaming", [False, True])
def test_gemini_keeps_even_an_unvalidated_name_in_one_path_segment(streaming: bool) -> None:
    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return httpx.Response(500)

    provider = GeminiProvider("k" * 10, transport=httpx.MockTransport(handler))
    # model_construct skips validation, standing in for any future code path
    # that builds a request without it.
    request = GenerationRequest.model_construct(
        model=ATTACK,
        messages=[ChatMessage(role="user", content="hi")],
        max_tokens=16,
        tools=[],
        tool_choice=None,
        temperature=None,
        response_schema=None,
    )

    async def call() -> None:
        # The mock answers 500; only the URL matters here.
        with contextlib.suppress(ProviderError):
            if streaming:
                async for _ in provider.stream_generate(request):
                    pass
            else:
                await provider.generate(request)

    asyncio.run(call())

    assert seen
    for url in seen:
        # raw_path is what goes on the wire; url.path would decode %2F back to "/".
        raw_path = url.raw_path.decode().split("?", 1)[0]
        assert url.host == "generativelanguage.googleapis.com"
        assert raw_path.startswith("/v1beta/models/")
        assert raw_path.count("/") == 3  # /v1beta/models/<one segment>
        assert "pageSize" not in url.query.decode()
        assert url.fragment == ""
