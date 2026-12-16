import asyncio
import json

import httpx
import pytest
from pydantic import ValidationError

from forge.providers import (
    GeminiProvider,
    OllamaProvider,
    OpenRouterProvider,
    ProviderAuthenticationError,
    ProviderModelUnavailableError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderResponseError,
    ProviderResponseTooLargeError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from forge.providers import get_provider
from forge.providers.models import ChatMessage, GenerationRequest
from forge.config import ForgeSettings


def provider(handler, *, max_response_bytes: int = 1024) -> OllamaProvider:
    return OllamaProvider(
        "http://127.0.0.1:11434",
        max_response_bytes=max_response_bytes,
        transport=httpx.MockTransport(handler),
    )


def gemini_provider(handler) -> GeminiProvider:
    return GeminiProvider("gemini-test-key", transport=httpx.MockTransport(handler))


def openrouter_provider(handler) -> OpenRouterProvider:
    return OpenRouterProvider("openrouter-test-key", transport=httpx.MockTransport(handler))


def test_list_models_uses_ollama_tags_endpoint():
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/api/tags"
        return httpx.Response(
            200,
            json={"models": [{"name": "qwen2.5-coder:7b"}, {"name": "llama3.2:3b"}]},
        )

    models = asyncio.run(provider(respond).list_models())
    assert models == ["qwen2.5-coder:7b", "llama3.2:3b"]


def test_generate_sends_bounded_non_streaming_request():
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/chat"
        assert json.loads(request.content) == {
            "model": "qwen2.5-coder:7b",
            "messages": [{"role": "user", "content": "Explain this function"}],
            "stream": False,
            "options": {"num_predict": 128},
        }
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5-coder:7b",
                "message": {"role": "assistant", "content": "It maps each item."},
                "done": True,
            },
        )

    result = asyncio.run(
        provider(respond).generate(
            GenerationRequest(
                model="qwen2.5-coder:7b",
                messages=[ChatMessage(role="user", content="Explain this function")],
                max_tokens=128,
            )
        )
    )
    assert result.model == "qwen2.5-coder:7b"
    assert result.content == "It maps each item."
    assert result.done is True


def test_ollama_generate_passes_optional_response_schema():
    schema = {"type": "object", "properties": {"summary": {"type": "string"}}}

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["format"] == schema
        return httpx.Response(
            200,
            json={"model": "qwen2.5-coder:7b", "message": {"role": "assistant", "content": "{}"}, "done": True},
        )

    result = asyncio.run(
        provider(respond).generate(
            GenerationRequest(
                model="qwen2.5-coder:7b",
                messages=[ChatMessage(role="user", content="Return JSON")],
                response_schema=schema,
            )
        )
    )
    assert result.content == "{}"


def test_provider_http_errors_do_not_expose_upstream_body():
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="sensitive upstream response")

    with pytest.raises(ProviderUnavailableError) as error:
        asyncio.run(provider(respond).list_models())

    assert error.value.public_message == "The configured model provider is unavailable."
    assert "sensitive upstream response" not in error.value.public_message


@pytest.mark.parametrize(
    "status_code, expected_error",
    [
        (401, ProviderAuthenticationError),
        (403, ProviderAuthenticationError),
        (404, ProviderModelUnavailableError),
        (429, ProviderRateLimitError),
        (503, ProviderUnavailableError),
    ],
)
def test_provider_status_codes_have_explicit_categories(status_code, expected_error):
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text="sensitive upstream response")

    with pytest.raises(expected_error) as error:
        asyncio.run(provider(respond).generate(
            GenerationRequest(
                model="missing-model",
                messages=[ChatMessage(role="user", content="hello")],
            )
        ))
    assert error.value.status_code == status_code
    assert "sensitive upstream response" not in error.value.public_message


def test_cloud_provider_errors_include_only_fixed_safe_hints():
    def openrouter_rejected(request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, text="sensitive upstream response")

    with pytest.raises(ProviderRequestError) as error:
        asyncio.run(openrouter_provider(openrouter_rejected).list_models())

    assert error.value.provider_name == "openrouter"
    assert "budget restriction" in (error.value.operator_hint or "")
    assert "sensitive upstream response" not in (error.value.operator_hint or "")


def test_provider_connection_and_timeout_errors_are_mapped():
    def connection_failure(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("sensitive connection detail", request=request)

    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("sensitive timeout detail", request=request)

    with pytest.raises(ProviderUnavailableError):
        asyncio.run(provider(connection_failure).list_models())
    with pytest.raises(ProviderTimeoutError):
        asyncio.run(provider(timeout).list_models())


def test_provider_response_size_is_bounded():
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 128)

    with pytest.raises(ProviderResponseTooLargeError):
        asyncio.run(provider(respond, max_response_bytes=32).list_models())


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"not-json"),
        httpx.Response(200, json={"models": [{"name": ""}]}),
        httpx.Response(200, json={"models": "not-a-list"}),
    ],
)
def test_provider_rejects_malformed_model_responses(response: httpx.Response):
    with pytest.raises(ProviderResponseError):
        asyncio.run(provider(lambda request: response).list_models())


def test_generation_request_validates_model_and_token_limits():
    with pytest.raises(ValidationError):
        GenerationRequest(
            model=" ",
            messages=[ChatMessage(role="user", content="Hello")],
        )

    settings = ForgeSettings(_env_file=None, openrouter_model="~recursive/flint-latest:free")
    assert settings.openrouter_model == "~recursive/flint-latest:free"

    with pytest.raises(ValidationError):
        GenerationRequest(
            model="model",
            messages=[ChatMessage(role="user", content="Hello")],
            max_tokens=8193,
        )


@pytest.mark.parametrize(
    "ollama_host",
    ["ftp://ollama.local", "http://user:password@localhost:11434", "http://localhost/path"],
)
def test_settings_reject_invalid_ollama_hosts(ollama_host: str):
    with pytest.raises(ValidationError):
        ForgeSettings(_env_file=None, ollama_host=ollama_host)


@pytest.mark.parametrize("timeout_seconds", [0, -1, 301])
def test_settings_reject_invalid_ollama_timeouts(timeout_seconds: float):
    with pytest.raises(ValidationError):
        ForgeSettings(_env_file=None, ollama_timeout_seconds=timeout_seconds)


def test_provider_factory_passes_configured_ollama_timeout():
    provider_instance = get_provider(
        "ollama",
        ForgeSettings(_env_file=None, ollama_timeout_seconds=90),
    )
    assert provider_instance._timeout.read == 90


def test_provider_does_not_swallow_cancellation():
    async def cancel(request: httpx.Request) -> httpx.Response:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(provider(cancel).list_models())


def test_gemini_lists_models_and_uses_server_side_key():
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/v1beta/models"
        assert request.headers["x-goog-api-key"] == "gemini-test-key"
        return httpx.Response(200, json={"models": [{"name": "models/gemini-2.5-flash"}]})

    assert asyncio.run(gemini_provider(respond).list_models()) == ["gemini-2.5-flash"]


def test_gemini_generates_with_neutral_messages():
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1beta/models/gemini-2.5-flash:generateContent"
        assert json.loads(request.content) == {
            "systemInstruction": {"parts": [{"text": "Be concise."}]},
            "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
            "generationConfig": {"maxOutputTokens": 128},
        }
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": "Hi there."}]}}
                ]
            },
        )

    result = asyncio.run(
        gemini_provider(respond).generate(
            GenerationRequest(
                model="gemini-2.5-flash",
                messages=[
                    ChatMessage(role="system", content="Be concise."),
                    ChatMessage(role="user", content="Hello"),
                ],
                max_tokens=128,
            )
        )
    )

    assert result.content == "Hi there."
    assert result.done is True


def test_openrouter_lists_models_and_generates_with_bearer_key():
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer openrouter-test-key"
        if request.url.path == "/api/v1/models":
            return httpx.Response(200, json={"data": [{"id": "openai/gpt-4.1-mini"}]})
        assert request.url.path == "/api/v1/chat/completions"
        assert json.loads(request.content) == {
            "model": "openai/gpt-4.1-mini",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 128,
            "stream": False,
        }
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-4.1-mini",
                "choices": [{"message": {"role": "assistant", "content": "Hi there."}}],
            },
        )

    provider_instance = openrouter_provider(respond)
    assert asyncio.run(provider_instance.list_models()) == ["openai/gpt-4.1-mini"]
    result = asyncio.run(
        provider_instance.generate(
            GenerationRequest(
                model="openai/gpt-4.1-mini",
                messages=[ChatMessage(role="user", content="Hello")],
                max_tokens=128,
            )
        )
    )
    assert result.content == "Hi there."
    assert result.done is True


def test_ollama_stream_generate():
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/chat"
        payload = json.loads(request.content)
        assert payload["stream"] is True
        ndjson = (
            json.dumps({"model": "qwen2.5-coder:7b", "message": {"content": "Hello "}, "done": False})
            + "\n"
            + json.dumps({"model": "qwen2.5-coder:7b", "message": {"content": "world!"}, "done": True})
            + "\n"
        )
        return httpx.Response(200, text=ndjson)

    provider_instance = provider(respond)

    async def collect():
        chunks = []
        async for chunk in provider_instance.stream_generate(
            GenerationRequest(
                model="qwen2.5-coder:7b",
                messages=[ChatMessage(role="user", content="Hi")],
                max_tokens=64,
            )
        ):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(collect())
    assert len(chunks) == 2
    assert chunks[0].content == "Hello "
    assert chunks[0].done is False
    assert chunks[1].content == "world!"
    assert chunks[1].done is True


def test_ollama_stream_too_large():
    def respond(request: httpx.Request) -> httpx.Response:
        line = json.dumps({"model": "m", "message": {"content": "x" * 200}, "done": False}) + "\n"
        return httpx.Response(200, text=line * 10)

    provider_instance = provider(respond, max_response_bytes=100)

    async def collect():
        async for _ in provider_instance.stream_generate(
            GenerationRequest(
                model="m",
                messages=[ChatMessage(role="user", content="Hi")],
                max_tokens=64,
            )
        ):
            pass

    with pytest.raises(ProviderResponseTooLargeError):
        asyncio.run(collect())


def test_gemini_stream_generate():
    def respond(request: httpx.Request) -> httpx.Response:
        assert "streamGenerateContent" in request.url.path
        sse = (
            'data: {"candidates": [{"content": {"parts": [{"text": "Gemini "}],"role": "model"}}]}\n\n'
            'data: {"candidates": [{"content": {"parts": [{"text": "stream"}],"role": "model"}}]}\n\n'
        )
        return httpx.Response(200, text=sse)

    provider_instance = gemini_provider(respond)

    async def collect():
        chunks = []
        async for chunk in provider_instance.stream_generate(
            GenerationRequest(
                model="gemini-2.5-pro",
                messages=[ChatMessage(role="user", content="Hi")],
                max_tokens=64,
            )
        ):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(collect())
    assert len(chunks) == 3
    assert chunks[0].content == "Gemini "
    assert chunks[0].done is False
    assert chunks[1].content == "stream"
    assert chunks[1].done is False
    assert chunks[2].done is True


def test_openrouter_stream_generate():
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["stream"] is True
        sse = (
            'data: {"choices": [{"delta": {"content": "OpenRouter "}}]}\n\n'
            'data: {"choices": [{"delta": {"content": "streaming"}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=sse)

    provider_instance = openrouter_provider(respond)

    async def collect():
        chunks = []
        async for chunk in provider_instance.stream_generate(
            GenerationRequest(
                model="openai/gpt-4.1-mini",
                messages=[ChatMessage(role="user", content="Hi")],
                max_tokens=64,
            )
        ):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(collect())
    assert len(chunks) == 3
    assert chunks[0].content == "OpenRouter "
    assert chunks[0].done is False
    assert chunks[1].content == "streaming"
    assert chunks[1].done is False
    assert chunks[2].done is True


@pytest.mark.parametrize("status_code, expected_error", [
    (400, ProviderRequestError),
    (401, ProviderRequestError),
    (404, ProviderRequestError),
    (500, ProviderUnavailableError),
])
def test_stream_http_errors_raise_provider_request_error(status_code: int, expected_error):
    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text="sensitive upstream text")

    ollama = provider(respond)
    gemini = gemini_provider(respond)
    openrouter = openrouter_provider(respond)

    async def consume(p):
        async for _ in p.stream_generate(
            GenerationRequest(
                model="test-model",
                messages=[ChatMessage(role="user", content="Hi")],
            )
        ):
            pass

    for p in (ollama, gemini, openrouter):
        with pytest.raises(expected_error) as exc_info:
            asyncio.run(consume(p))
        assert "sensitive upstream text" not in exc_info.value.public_message
        if p is gemini:
            assert exc_info.value.status_code == status_code


@pytest.mark.parametrize(
    ("provider_factory", "body"),
    [
        (provider, '{"error":"upstream failure"}\n'),
        (gemini_provider, 'data: {"error":{"message":"upstream failure"}}\n\n'),
        (openrouter_provider, 'data: {"error":{"message":"upstream failure"}}\n\n'),
    ],
)
def test_stream_error_payloads_raise_provider_request_error(provider_factory, body: str):
    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body)

    provider_instance = provider_factory(respond)

    async def consume():
        async for _ in provider_instance.stream_generate(
            GenerationRequest(
                model="test-model",
                messages=[ChatMessage(role="user", content="Hi")],
            )
        ):
            pass

    with pytest.raises(ProviderRequestError):
        asyncio.run(consume())


def test_ollama_stream_yields_terminal_chunk_if_not_sent():
    def respond(_request: httpx.Request) -> httpx.Response:
        ndjson = json.dumps({"model": "m", "message": {"content": "hello"}, "done": False}) + "\n"
        return httpx.Response(200, text=ndjson)

    provider_instance = provider(respond)

    async def collect():
        chunks = []
        async for chunk in provider_instance.stream_generate(
            GenerationRequest(
                model="m",
                messages=[ChatMessage(role="user", content="Hi")],
            )
        ):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(collect())
    assert len(chunks) == 2
    assert chunks[0].content == "hello"
    assert chunks[0].done is False
    assert chunks[1].content == ""
    assert chunks[1].done is True


def test_ollama_generate_with_tools_and_tool_call_response():
    from forge.providers.models import ToolDefinition

    def respond(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        assert "tools" in data
        assert data["tool_choice"] == "required"
        assert data["tools"][0]["type"] == "function"
        assert data["tools"][0]["function"]["name"] == "read_file"
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5-coder:7b",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "read_file",
                                "arguments": {"path": "src/main.py"},
                            }
                        }
                    ],
                },
                "done": True,
            },
        )

    result = asyncio.run(
        provider(respond).generate(
            GenerationRequest(
                model="qwen2.5-coder:7b",
                messages=[ChatMessage(role="user", content="Read src/main.py")],
                tools=[
                    ToolDefinition(
                        name="read_file",
                        description="Read a file",
                        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                    )
                ],
                tool_choice="required",
            )
        )
    )
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "read_file"
    assert result.tool_calls[0].arguments == {"path": "src/main.py"}
    assert result.message.tool_calls[0].name == "read_file"


def test_gemini_generate_with_tools_and_function_call_response():
    from forge.providers.models import ToolDefinition

    def respond(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        assert "tools" in data
        assert data["tools"][0]["functionDeclarations"][0]["name"] == "search_text"
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "search_text",
                                        "args": {"query": "auth"},
                                    }
                                }
                            ],
                        }
                    }
                ]
            },
        )

    result = asyncio.run(
        gemini_provider(respond).generate(
            GenerationRequest(
                model="gemini-2.5-pro",
                messages=[ChatMessage(role="user", content="Find auth")],
                tools=[
                    ToolDefinition(
                        name="search_text",
                        description="Search text",
                        parameters={"type": "object", "properties": {"query": {"type": "string"}}},
                    )
                ],
            )
        )
    )
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "search_text"
    assert result.tool_calls[0].arguments == {"query": "auth"}


def test_gemini_generate_preserves_multiple_function_calls():
    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"candidates": [{"content": {"role": "model", "parts": [
            {"functionCall": {"name": "list_files", "args": {}}},
            {"functionCall": {"name": "read_file", "args": {"path": "README.md"}}},
        ]}}]})

    result = asyncio.run(gemini_provider(respond).generate(
        GenerationRequest(model="gemini-2.5-pro", messages=[ChatMessage(role="user", content="Inspect")])
    ))
    assert [(call.name, call.arguments) for call in result.tool_calls] == [
        ("list_files", {}), ("read_file", {"path": "README.md"}),
    ]


def test_gemini_rejects_malformed_function_call_arguments():
    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"candidates": [{"content": {"role": "model", "parts": [
            {"functionCall": {"name": "read_file", "args": "not-an-object"}},
        ]}}]})

    with pytest.raises(ProviderResponseError):
        asyncio.run(gemini_provider(respond).generate(
            GenerationRequest(model="gemini-2.5-pro", messages=[ChatMessage(role="user", content="Inspect")])
        ))


def test_gemini_tool_schema_and_signature_round_trip():
    from forge.agent.registry import create_default_registry

    def respond(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        assert "additionalProperties" not in json.dumps(data["tools"])
        if len(data["contents"]) > 1:
            assert data["contents"][1]["parts"][0]["thoughtSignature"] == "opaque-signature"
            return httpx.Response(200, json={"candidates": [{"content": {"role": "model", "parts": [{"text": "Done"}]}}]})
        return httpx.Response(200, json={"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": "list_files", "args": {}}, "thoughtSignature": "opaque-signature"}]}}]})

    instance = gemini_provider(respond)
    tools = create_default_registry().get_definitions()
    first = asyncio.run(instance.generate(GenerationRequest(model="test", messages=[ChatMessage(role="user", content="List files")], tools=tools)))
    assert first.tool_calls[0].thought_signature == "opaque-signature"
    result = asyncio.run(instance.generate(GenerationRequest(model="test", messages=[ChatMessage(role="user", content="List files"), ChatMessage(role="assistant", content="", tool_calls=first.tool_calls), ChatMessage(role="tool", name="list_files", content="a.py")], tools=tools)))
    assert result.content == "Done"


def test_openrouter_generate_with_tools_and_tool_call_response():
    from forge.providers.models import ToolDefinition

    def respond(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        assert "tools" in data
        assert data["tools"][0]["type"] == "function"
        assert data["tools"][0]["function"]["name"] == "read_file"
        return httpx.Response(
            200,
            json={
                "model": "qwen/qwen3-coder",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_abc123",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path": "README.md"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
            },
        )

    result = asyncio.run(
        openrouter_provider(respond).generate(
            GenerationRequest(
                model="qwen/qwen3-coder",
                messages=[ChatMessage(role="user", content="Read README.md")],
                tools=[
                    ToolDefinition(
                        name="read_file",
                        description="Read file",
                        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                    )
                ],
            )
        )
    )
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].id == "call_abc123"
    assert result.tool_calls[0].name == "read_file"
    assert result.tool_calls[0].arguments == {"path": "README.md"}


def test_gemini_streaming_structured_tool_calls():
    from forge.providers.models import ToolDefinition

    def respond(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        assert "tools" in data
        assert data["tools"][0]["functionDeclarations"][0]["name"] == "read_file"
        sse_lines = [
            'data: {"candidates": [{"content": {"role": "model", "parts": [{"text": "I will read the file."}]}}]}\n\n',
            'data: {"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": "read_file", "args": {"path": "main.py"}}}]}}]}\n\n',
        ]
        return httpx.Response(200, content="".join(sse_lines).encode("utf-8"))

    async def collect():
        chunks = []
        async for chunk in gemini_provider(respond).stream_generate(
            GenerationRequest(
                model="gemini-2.5-pro",
                messages=[ChatMessage(role="user", content="Read main.py")],
                tools=[
                    ToolDefinition(
                        name="read_file",
                        description="Read file",
                        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                    )
                ],
            )
        ):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(collect())
    assert len(chunks) == 3  # text chunk, tool call chunk, terminal done chunk
    assert chunks[0].content == "I will read the file."
    assert not chunks[0].tool_calls
    assert len(chunks[1].tool_calls) == 1
    assert chunks[1].tool_calls[0].name == "read_file"
    assert chunks[1].tool_calls[0].arguments == {"path": "main.py"}
    assert chunks[2].done is True


def test_gemini_streaming_function_call_survives_transport_chunk_splitting():
    class SplitStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"candidates": [{"content": {"role": "model", "parts": [{"functionCall": '
            yield b'{"name": "read_file", "args": {"path": "main.py"}}}]}}]}\n\n'

        async def aclose(self):
            return None

    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=SplitStream())

    async def collect():
        return [chunk async for chunk in gemini_provider(respond).stream_generate(
            GenerationRequest(model="gemini-2.5-pro", messages=[ChatMessage(role="user", content="Read main.py")])
        )]

    chunks = asyncio.run(collect())
    assert chunks[0].tool_calls[0].arguments == {"path": "main.py"}
    assert chunks[-1].done


def test_ollama_streaming_structured_tool_calls():
    from forge.providers.models import ToolDefinition

    def respond(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        assert "tools" in data
        lines = [
            json.dumps({
                "model": "qwen2.5-coder:7b",
                "message": {"role": "assistant", "content": "Checking...", "tool_calls": []},
                "done": False,
            }) + "\n",
            json.dumps({
                "model": "qwen2.5-coder:7b",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "tc-123",
                            "function": {"name": "search_text", "arguments": {"query": "hello"}},
                        }
                    ],
                },
                "done": True,
            }) + "\n",
        ]
        return httpx.Response(200, content="".join(lines).encode("utf-8"))

    async def collect():
        chunks = []
        async for chunk in provider(respond).stream_generate(
            GenerationRequest(
                model="qwen2.5-coder:7b",
                messages=[ChatMessage(role="user", content="Find hello")],
                tools=[
                    ToolDefinition(
                        name="search_text",
                        description="Search text",
                        parameters={"type": "object", "properties": {"query": {"type": "string"}}},
                    )
                ],
            )
        ):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(collect())
    assert len(chunks) == 2
    assert chunks[0].content == "Checking..."
    assert chunks[1].done is True
    assert len(chunks[1].tool_calls) == 1
    assert chunks[1].tool_calls[0].name == "search_text"
    assert chunks[1].tool_calls[0].arguments == {"query": "hello"}


def test_openrouter_streaming_structured_tool_calls():
    from forge.providers.models import ToolDefinition

    def respond(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        assert "tools" in data
        sse_lines = [
            'data: {"choices": [{"delta": {"content": "Inspecting..."}}], "model": "qwen/qwen3-coder"}\n\n',
            'data: {"choices": [{"delta": {"tool_calls": [{"id": "or_tc_1", "function": {"name": "read_file", "arguments": "{\\"path\\": \\"config.py\\"}"}}]}}], "model": "qwen/qwen3-coder"}\n\n',
            "data: [DONE]\n\n",
        ]
        return httpx.Response(200, content="".join(sse_lines).encode("utf-8"))

    async def collect():
        chunks = []
        async for chunk in openrouter_provider(respond).stream_generate(
            GenerationRequest(
                model="qwen/qwen3-coder",
                messages=[ChatMessage(role="user", content="Read config")],
                tools=[
                    ToolDefinition(
                        name="read_file",
                        description="Read file",
                        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                    )
                ],
            )
        ):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(collect())
    assert len(chunks) == 3
    assert chunks[0].content == "Inspecting..."
    assert len(chunks[1].tool_calls) == 1
    assert chunks[1].tool_calls[0].name == "read_file"
    assert chunks[1].tool_calls[0].arguments == {"path": "config.py"}
    assert chunks[2].done is True


def test_provider_safe_handling_of_malformed_tool_call_payloads():
    from forge.providers.models import ToolDefinition

    # OpenRouter with malformed JSON string in arguments should safely preserve raw arguments rather than crash
    def openrouter_malformed(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "qwen/qwen3-coder",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Using tool",
                            "tool_calls": [
                                {
                                    "id": "bad_call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": "{malformed json}",
                                    },
                                },
                                {
                                    # Missing function name - should be safely skipped
                                    "id": "bad_call_2",
                                    "type": "function",
                                    "function": {"name": "", "arguments": "{}"},
                                },
                            ],
                        }
                    }
                ],
            },
        )

    res = asyncio.run(
        openrouter_provider(openrouter_malformed).generate(
            GenerationRequest(
                model="qwen/qwen3-coder",
                messages=[ChatMessage(role="user", content="test")],
            )
        )
    )
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].name == "read_file"
    assert "_raw_malformed_arguments" in res.tool_calls[0].arguments

    # Ollama with malformed arguments and missing name
    def ollama_malformed(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5-coder:7b",
                "done": True,
                "message": {
                    "role": "assistant",
                    "content": "Doing work",
                    "tool_calls": [
                        {
                            "id": "bad_ollama_1",
                            "function": {"name": "write_file", "arguments": "{invalid json}"},
                        },
                        {
                            "id": "bad_ollama_2",
                            "function": {"name": None},
                        },
                    ],
                },
            },
        )

    res_ollama = asyncio.run(
        provider(ollama_malformed).generate(
            GenerationRequest(
                model="qwen2.5-coder:7b",
                messages=[ChatMessage(role="user", content="test")],
            )
        )
    )
    assert len(res_ollama.tool_calls) == 1
    assert res_ollama.tool_calls[0].name == "write_file"
    assert "_raw_malformed_arguments" in res_ollama.tool_calls[0].arguments




def test_ollama_request_temperature_overrides_default_options():
    import asyncio
    import httpx
    from forge.providers.models import ChatMessage, GenerationRequest
    from forge.providers.ollama import OllamaProvider

    bodies = []

    def handler(request):
        import json
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"model": "m", "message": {"role": "assistant", "content": "ok"}, "done": True})

    provider = OllamaProvider("http://127.0.0.1:11434", transport=httpx.MockTransport(handler))
    asyncio.run(provider.generate(GenerationRequest(model="m", messages=[ChatMessage(role="user", content="hi")], temperature=0)))
    asyncio.run(provider.generate(GenerationRequest(model="m", messages=[ChatMessage(role="user", content="hi")])))
    assert bodies[0]["options"]["temperature"] == 0
    assert "temperature" not in bodies[1]["options"]
