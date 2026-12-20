import json
from collections.abc import AsyncIterator, Mapping
from typing import Any
from urllib.parse import quote
from uuid import uuid4

import httpx

from forge.providers.errors import (
    classify_provider_request_status,
    ProviderRequestError,
    ProviderResponseError,
    ProviderResponseTooLargeError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from forge.providers.models import (
    AssistantMessage,
    GenerationChunk,
    GenerationRequest,
    ProviderResponse,
    ToolCall,
)
from forge.providers.ollama import (
    DEFAULT_MAX_RESPONSE_BYTES,
    DEFAULT_TIMEOUT_SECONDS,
    MAX_MODELS,
)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


# Keywords whose constraints make Gemini's decoder state machine too large
# ("too many states for serving", HTTP 400, observed with Forge's grounded plan
# schema on gemini-3.1-flash-lite). Removing them keeps the structure (types,
# required fields, enums, anyOf, $defs/$ref) that decoding enforces; Forge's
# plan validation still checks every removed bound afterwards.
_GEMINI_DECODING_OMITTED = frozenset({"pattern", "minLength", "maxLength", "minItems", "maxItems", "default", "title"})


def _gemini_response_json_schema(value: Any) -> Any:
    """Reduce a JSON Schema to what Gemini's responseJsonSchema can serve."""
    if isinstance(value, dict):
        return {k: _gemini_response_json_schema(v) for k, v in value.items() if k not in _GEMINI_DECODING_OMITTED}
    if isinstance(value, list):
        return [_gemini_response_json_schema(item) for item in value]
    return value


def _gemini_schema(value: Any) -> Any:
    """Translate schemas for Gemini's OpenAPI subset; dispatch still validates strictly."""
    if isinstance(value, dict):
        return {k: _gemini_schema(v) for k, v in value.items() if k != "additionalProperties"}
    if isinstance(value, list):
        return [_gemini_schema(item) for item in value]
    return value


class _CloudProvider:
    name: str

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("Provider API key must not be blank")
        if timeout_seconds <= 0 or max_response_bytes <= 0:
            raise ValueError("Timeout and response-size limits must be positive")

        self._api_key = api_key
        self._base_url = base_url
        self._timeout = httpx.Timeout(timeout_seconds, connect=min(timeout_seconds, 5.0))
        self._max_response_bytes = max_response_bytes
        self._transport = transport

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(
                base_url=self._base_url,
                timeout=self._timeout,
                transport=self._transport,
            ) as client:
                async with client.stream(
                    method,
                    path,
                    headers=headers,
                    json=payload,
                ) as response:
                    if response.status_code >= 400:
                        error_type = classify_provider_request_status(response.status_code, self.name)
                        raise error_type(status_code=response.status_code, provider_name=self.name)
                    body = await self._read_limited(response)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError from exc
        except httpx.RequestError as exc:
            raise ProviderUnavailableError from exc

        try:
            decoded = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ProviderResponseError from exc
        if not isinstance(decoded, dict):
            raise ProviderResponseError
        return decoded

    async def _read_limited(self, response: httpx.Response) -> bytes:
        chunks: list[bytes] = []
        total_bytes = 0
        async for chunk in response.aiter_bytes():
            total_bytes += len(chunk)
            if total_bytes > self._max_response_bytes:
                raise ProviderResponseTooLargeError
            chunks.append(chunk)
        return b"".join(chunks)


_GEMINI_FINISH_REASONS = {"STOP": "stop", "MAX_TOKENS": "length"}


def _gemini_reasoning_tokens(usage: Any) -> int | None:
    """Gemini's thought-token count; thinking counts against maxOutputTokens."""
    if not isinstance(usage, Mapping):
        return None
    value = usage.get("thoughtsTokenCount")
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _gemini_model_segment(model: str) -> str:
    """Encode a model name as exactly one URL path segment.

    Names are validated on input; encoding here means that even an
    unvalidated name cannot add path segments, a query or a fragment to a
    request that carries the server's Gemini API key.
    """
    return quote(model, safe="")


class GeminiProvider(_CloudProvider):
    name = "gemini"

    def __init__(self, api_key: str, **kwargs: Any) -> None:
        super().__init__(api_key, base_url=GEMINI_BASE_URL, **kwargs)

    async def list_models(self) -> list[str]:
        payload = await self._request_json(
            "GET",
            "/v1beta/models",
            headers={"x-goog-api-key": self._api_key},
        )
        models = payload.get("models")
        if not isinstance(models, list) or len(models) > MAX_MODELS:
            raise ProviderResponseError

        names: list[str] = []
        for item in models:
            if not isinstance(item, Mapping):
                raise ProviderResponseError
            name = item.get("name")
            if not isinstance(name, str) or not name.startswith("models/"):
                raise ProviderResponseError
            model = name.removeprefix("models/")
            if not model or len(model) > 255:
                raise ProviderResponseError
            names.append(model)
        return names

    def _format_gemini_contents(
        self, request: GenerationRequest
    ) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[dict[str, Any]] | None]:
        contents: list[dict[str, Any]] = []
        system_parts: list[dict[str, str]] = []
        for message in request.messages:
            if message.role == "system":
                system_parts.append({"text": message.content})
            elif message.role == "tool":
                contents.append({
                    "role": "user",
                    "parts": [{
                        "functionResponse": {
                            "name": message.name or "tool",
                            "response": {"result": message.content},
                        }
                    }],
                })
            elif message.tool_calls:
                parts: list[dict[str, Any]] = []
                if message.content:
                    parts.append({"text": message.content})
                for tc in message.tool_calls:
                    part: dict[str, Any] = {"functionCall": {"name": tc.name, "args": tc.arguments}}
                    if tc.thought_signature:
                        part["thoughtSignature"] = tc.thought_signature
                    parts.append(part)
                contents.append({"role": "model", "parts": parts})
            else:
                contents.append(
                    {"role": "model" if message.role == "assistant" else "user", "parts": [{"text": message.content}]}
                )
        tools = None
        if request.tools:
            function_declarations = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": _gemini_schema(tool.parameters),
                }
                for tool in request.tools
            ]
            tools = [{"functionDeclarations": function_declarations}]
        return contents, system_parts, tools

    async def generate(self, request: GenerationRequest) -> ProviderResponse:
        contents, system_parts, tools = self._format_gemini_contents(request)
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"maxOutputTokens": request.max_tokens},
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}
        if tools:
            payload["tools"] = tools

        response: dict[str, Any] | None = None
        structured_output = None
        if request.response_schema is not None and not tools:
            constrained = {**payload, "generationConfig": {
                **payload["generationConfig"],
                "responseMimeType": "application/json",
                "responseJsonSchema": _gemini_response_json_schema(request.response_schema),
            }}
            try:
                response = await self._request_json(
                    "POST", f"/v1beta/models/{_gemini_model_segment(request.model)}:generateContent",
                    headers={"x-goog-api-key": self._api_key}, payload=constrained,
                )
                structured_output = "enforced"
            except ProviderRequestError as exc:
                # Gemini answers an unservable schema with HTTP 400 (bodies are
                # never read). Repeat the request exactly as before structured
                # output existed; any other failure, or a second 400, surfaces.
                if type(exc) is not ProviderRequestError or exc.status_code != 400:
                    raise
                structured_output = "fallback_unconstrained"
        if response is None:
            response = await self._request_json(
                "POST",
                f"/v1beta/models/{_gemini_model_segment(request.model)}:generateContent",
                headers={"x-goog-api-key": self._api_key},
                payload=payload,
            )
        candidates = response.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ProviderResponseError
        candidate = candidates[0]
        if not isinstance(candidate, Mapping):
            raise ProviderResponseError
        content = candidate.get("content")
        if not isinstance(content, Mapping) or content.get("role") != "model":
            raise ProviderResponseError
        parts = content.get("parts")
        if not isinstance(parts, list):
            raise ProviderResponseError

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for part in parts:
            if not isinstance(part, Mapping):
                continue
            if "text" in part and isinstance(part["text"], str):
                text_parts.append(part["text"])
            if "functionCall" in part and not isinstance(part["functionCall"], Mapping):
                raise ProviderResponseError
            if "functionCall" in part and isinstance(part["functionCall"], Mapping):
                fc = part["functionCall"]
                fn_name = fc.get("name")
                fn_args = fc.get("args") or {}
                if not isinstance(fn_name, str) or not fn_name or not isinstance(fn_args, Mapping):
                    # Do not silently turn malformed provider output into an
                    # empty call. The agent must never dispatch a weakened
                    # approximation of the provider's requested contract.
                    raise ProviderResponseError
                signature = part.get("thoughtSignature")
                tool_calls.append(ToolCall(id=uuid4().hex, name=fn_name, arguments=dict(fn_args), thought_signature=signature if isinstance(signature, str) else None))

        text = "".join(text_parts)
        if not text and not tool_calls:
            raise ProviderResponseError

        assistant_message = AssistantMessage(
            role="assistant",
            content=text,
            tool_calls=tool_calls,
        )
        return ProviderResponse(
            model=request.model,
            content=text,
            message=assistant_message,
            tool_calls=tool_calls,
            done=True,
            structured_output=structured_output,
            finish_reason=_GEMINI_FINISH_REASONS.get(candidate.get("finishReason")),
            reasoning_tokens=_gemini_reasoning_tokens(response.get("usageMetadata")),
        )

    async def stream_generate(
        self, request: GenerationRequest
    ) -> AsyncIterator[GenerationChunk]:
        contents, system_parts, tools = self._format_gemini_contents(request)
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"maxOutputTokens": request.max_tokens},
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}
        if tools:
            payload["tools"] = tools

        try:
            async with httpx.AsyncClient(
                base_url=self._base_url,
                timeout=self._timeout,
                transport=self._transport,
            ) as client:
                async with client.stream(
                    "POST",
                    f"/v1beta/models/{_gemini_model_segment(request.model)}:streamGenerateContent?alt=sse",
                    headers={"x-goog-api-key": self._api_key},
                    json=payload,
                ) as response:
                    if response.status_code >= 400:
                        error_type = classify_provider_request_status(response.status_code, self.name)
                        raise error_type(status_code=response.status_code, provider_name=self.name)
                    total_bytes = 0
                    async for line in response.aiter_lines():
                        line = line.strip()
                        if not line:
                            continue
                        line_bytes = len(line.encode("utf-8"))
                        total_bytes += line_bytes
                        if total_bytes > self._max_response_bytes:
                            raise ProviderResponseTooLargeError
                        if not line.startswith("data:"):
                            continue
                        data_str = line.removeprefix("data:").strip()
                        if not data_str:
                            continue
                        try:
                            data = json.loads(data_str)
                        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                            raise ProviderResponseError from exc
                        if not isinstance(data, Mapping):
                            raise ProviderResponseError
                        if "error" in data:
                            raise ProviderRequestError
                        candidates = data.get("candidates")
                        if isinstance(candidates, list) and candidates:
                            candidate = candidates[0]
                            if isinstance(candidate, Mapping):
                                content = candidate.get("content")
                                if isinstance(content, Mapping):
                                    parts = content.get("parts")
                                    if isinstance(parts, list):
                                        text_parts: list[str] = []
                                        chunk_tool_calls: list[ToolCall] = []
                                        for p in parts:
                                            if not isinstance(p, Mapping):
                                                continue
                                            if "text" in p and isinstance(p["text"], str):
                                                text_parts.append(p["text"])
                                            if "functionCall" in p and not isinstance(p["functionCall"], Mapping):
                                                raise ProviderResponseError
                                            if "functionCall" in p and isinstance(p["functionCall"], Mapping):
                                                fc = p["functionCall"]
                                                fn_name = fc.get("name")
                                                fn_args = fc.get("args") or {}
                                                if not isinstance(fn_name, str) or not fn_name or not isinstance(fn_args, Mapping):
                                                    raise ProviderResponseError
                                                chunk_tool_calls.append(
                                                    ToolCall(id=uuid4().hex, name=fn_name, arguments=dict(fn_args), thought_signature=p.get("thoughtSignature") if isinstance(p.get("thoughtSignature"), str) else None)
                                                )
                                        text = "".join(text_parts)
                                        if text or chunk_tool_calls:
                                            yield GenerationChunk(
                                                content=text,
                                                done=False,
                                                model=request.model,
                                                tool_calls=chunk_tool_calls,
                                            )
                    yield GenerationChunk(content="", done=True, model=request.model)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError from exc
        except httpx.RequestError as exc:
            raise ProviderUnavailableError from exc


class OpenRouterProvider(_CloudProvider):
    name = "openrouter"

    def __init__(self, api_key: str, **kwargs: Any) -> None:
        super().__init__(api_key, base_url=OPENROUTER_BASE_URL, **kwargs)

    @property
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    async def list_models(self) -> list[str]:
        payload = await self._request_json("GET", "/models", headers=self._headers)
        models = payload.get("data")
        if not isinstance(models, list) or len(models) > MAX_MODELS:
            raise ProviderResponseError

        names: list[str] = []
        for item in models:
            if not isinstance(item, Mapping):
                raise ProviderResponseError
            name = item.get("id")
            if not isinstance(name, str) or not name.strip() or len(name) > 255:
                raise ProviderResponseError
            names.append(name.strip())
        return names

    def _format_openrouter_payload(
        self, request: GenerationRequest, *, stream: bool
    ) -> dict[str, Any]:
        messages_payload: list[dict[str, Any]] = []
        for message in request.messages:
            if message.role == "tool":
                messages_payload.append({
                    "role": "tool",
                    "content": message.content,
                    "tool_call_id": message.tool_call_id or "",
                })
            elif message.tool_calls:
                messages_payload.append({
                    "role": "assistant",
                    "content": message.content or None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments) if isinstance(tc.arguments, dict) else str(tc.arguments),
                            },
                        }
                        for tc in message.tool_calls
                    ],
                })
            else:
                messages_payload.append({
                    "role": message.role,
                    "content": message.content,
                })

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": messages_payload,
            "max_tokens": request.max_tokens,
            "stream": stream,
        }
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in request.tools
            ]
        return payload

    async def generate(self, request: GenerationRequest) -> ProviderResponse:
        payload = self._format_openrouter_payload(request, stream=False)

        response = await self._request_json(
            "POST",
            "/chat/completions",
            headers=self._headers,
            payload=payload,
        )
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderResponseError
        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise ProviderResponseError
        message = choice.get("message")
        if not isinstance(message, Mapping) or message.get("role") != "assistant":
            raise ProviderResponseError
        content = message.get("content") or ""
        model = response.get("model", request.model)

        raw_tool_calls = message.get("tool_calls")
        tool_calls: list[ToolCall] = []
        if isinstance(raw_tool_calls, list):
            for raw_call in raw_tool_calls:
                if not isinstance(raw_call, Mapping):
                    continue
                fn = raw_call.get("function")
                if not isinstance(fn, Mapping):
                    continue
                fn_name = fn.get("name")
                if not isinstance(fn_name, str) or not fn_name:
                    continue
                fn_args = fn.get("arguments", {})
                if isinstance(fn_args, str):
                    try:
                        fn_args = json.loads(fn_args)
                    except json.JSONDecodeError:
                        fn_args = {"_raw_malformed_arguments": fn.get("arguments")}
                if not isinstance(fn_args, Mapping):
                    fn_args = {"_raw_arguments": str(fn_args)}
                call_id = raw_call.get("id") or uuid4().hex
                tool_calls.append(ToolCall(id=str(call_id), name=fn_name, arguments=dict(fn_args)))

        if not content and not tool_calls:
            raise ProviderResponseError

        assistant_message = AssistantMessage(
            role="assistant",
            content=content,
            tool_calls=tool_calls,
        )
        return ProviderResponse(
            model=model,
            content=content,
            message=assistant_message,
            tool_calls=tool_calls,
            done=True,
        )

    async def stream_generate(
        self, request: GenerationRequest
    ) -> AsyncIterator[GenerationChunk]:
        payload = self._format_openrouter_payload(request, stream=True)
        try:
            async with httpx.AsyncClient(
                base_url=self._base_url,
                timeout=self._timeout,
                transport=self._transport,
            ) as client:
                async with client.stream(
                    "POST",
                    "/chat/completions",
                    headers=self._headers,
                    json=payload,
                ) as response:
                    if response.status_code >= 400:
                        error_type = classify_provider_request_status(response.status_code, self.name)
                        raise error_type(status_code=response.status_code, provider_name=self.name)
                    total_bytes = 0
                    async for line in response.aiter_lines():
                        line = line.strip()
                        if not line:
                            continue
                        line_bytes = len(line.encode("utf-8"))
                        total_bytes += line_bytes
                        if total_bytes > self._max_response_bytes:
                            raise ProviderResponseTooLargeError
                        if not line.startswith("data:"):
                            continue
                        data_str = line.removeprefix("data:").strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                            raise ProviderResponseError from exc
                        if not isinstance(data, Mapping):
                            raise ProviderResponseError
                        if "error" in data:
                            raise ProviderRequestError
                        choices = data.get("choices")
                        if isinstance(choices, list) and choices:
                            choice = choices[0]
                            if isinstance(choice, Mapping):
                                delta = choice.get("delta")
                                if isinstance(delta, Mapping):
                                    text = delta.get("content") or ""
                                    chunk_tool_calls: list[ToolCall] = []
                                    raw_tool_calls = delta.get("tool_calls")
                                    if isinstance(raw_tool_calls, list):
                                        for raw_call in raw_tool_calls:
                                            if not isinstance(raw_call, Mapping):
                                                continue
                                            fn = raw_call.get("function")
                                            if not isinstance(fn, Mapping):
                                                continue
                                            fn_name = fn.get("name")
                                            if not isinstance(fn_name, str) or not fn_name:
                                                continue
                                            fn_args = fn.get("arguments", {})
                                            if isinstance(fn_args, str):
                                                try:
                                                    fn_args = json.loads(fn_args)
                                                except json.JSONDecodeError:
                                                    fn_args = {"_raw_malformed_arguments": fn.get("arguments")}
                                            if not isinstance(fn_args, Mapping):
                                                fn_args = {"_raw_arguments": str(fn_args)}
                                            call_id = raw_call.get("id") or uuid4().hex
                                            chunk_tool_calls.append(
                                                ToolCall(id=str(call_id), name=fn_name, arguments=dict(fn_args))
                                            )
                                    if text or chunk_tool_calls:
                                        yield GenerationChunk(
                                            content=text,
                                            done=False,
                                            model=data.get("model", request.model),
                                            tool_calls=chunk_tool_calls,
                                        )
                    yield GenerationChunk(content="", done=True, model=request.model)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError from exc
        except httpx.RequestError as exc:
            raise ProviderUnavailableError from exc
