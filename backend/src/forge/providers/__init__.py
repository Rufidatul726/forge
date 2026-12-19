from forge.config import ForgeSettings
from forge.providers.errors import (
    ProviderError,
    ProviderAuthenticationError,
    ProviderGenerationAbortedError,
    ProviderModelUnavailableError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderResponseError,
    ProviderResponseTooLargeError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from forge.providers.cloud import GeminiProvider, OpenRouterProvider
from forge.providers.ollama import DEFAULT_TIMEOUT_SECONDS, OllamaProvider
from forge.providers.models import (
    AssistantMessage,
    ChatMessage,
    GenerationChunk,
    GenerationRequest,
    GenerationResult,
    ProviderResponse,
    ToolCall,
    ToolDefinition,
    ToolResult,
)
from forge.providers.protocol import ModelProvider


def provider_timeout_seconds(name: str, settings: ForgeSettings, timeout_seconds: float | None = None) -> float:
    """The per-request timeout get_provider applies, for recording in reports."""
    if name == "ollama":
        return settings.ollama_timeout_seconds
    return timeout_seconds if timeout_seconds is not None else DEFAULT_TIMEOUT_SECONDS


def get_provider(name: str, settings: ForgeSettings | None = None, *, timeout_seconds: float | None = None) -> ModelProvider:
    """Build a provider. ``timeout_seconds`` overrides the cloud providers' default."""
    active_settings = settings or ForgeSettings()
    cloud_timeout = provider_timeout_seconds(name, active_settings, timeout_seconds)
    if name == "ollama":
        if not active_settings.ollama_host:
            raise ProviderUnavailableError
        return OllamaProvider(
            active_settings.ollama_host,
            timeout_seconds=active_settings.ollama_timeout_seconds,
        )
    if name == "gemini":
        if active_settings.gemini_api_key is None:
            raise ProviderUnavailableError
        return GeminiProvider(active_settings.gemini_api_key.get_secret_value(), timeout_seconds=cloud_timeout)
    if name == "openrouter":
        if active_settings.openrouter_api_key is None:
            raise ProviderUnavailableError
        return OpenRouterProvider(active_settings.openrouter_api_key.get_secret_value(), timeout_seconds=cloud_timeout)
    raise ValueError(f"Unsupported model provider: {name}")


__all__ = [
    "AssistantMessage",
    "ChatMessage",
    "GeminiProvider",
    "GenerationChunk",
    "GenerationRequest",
    "GenerationResult",
    "ModelProvider",
    "OllamaProvider",
    "OpenRouterProvider",
    "ProviderError",
    "ProviderAuthenticationError",
    "ProviderGenerationAbortedError",
    "ProviderModelUnavailableError",
    "ProviderRateLimitError",
    "ProviderRequestError",
    "ProviderResponseError",
    "ProviderResponseTooLargeError",
    "ProviderTimeoutError",
    "ProviderUnavailableError",
    "ProviderResponse",
    "ToolCall",
    "ToolDefinition",
    "ToolResult",
    "get_provider",
]
