class ProviderError(Exception):
    code = "provider_error"
    public_message = "The model provider request failed."


class ProviderUnavailableError(ProviderError):
    code = "provider_unavailable"
    public_message = "The configured model provider is unavailable."


class ProviderTimeoutError(ProviderError):
    code = "provider_timeout"
    public_message = "The model provider request timed out."


class ProviderRequestError(ProviderError):
    code = "provider_request_failed"
    public_message = "The model provider rejected the request."

    def __init__(self, status_code: int | None = None, provider_name: str | None = None):
        super().__init__(self.public_message)
        self.status_code = status_code
        self.provider_name = provider_name

    @property
    def operator_hint(self) -> str | None:
        """Return only a fixed, safe diagnostic; never echo upstream bodies."""
        if self.provider_name == "openrouter" and self.status_code == 402:
            return (
                "OpenRouter HTTP 402 indicates an account or API-key budget restriction. "
                "Check the key spending limit and credits in OpenRouter."
            )
        if self.provider_name == "gemini" and self.status_code == 503:
            return "Gemini HTTP 503 usually indicates temporary upstream capacity; retry later with backoff."
        return None


class ProviderResponseError(ProviderError):
    code = "provider_invalid_response"
    public_message = "The model provider returned an invalid response."


class ProviderResponseTooLargeError(ProviderError):
    code = "provider_response_too_large"
    public_message = "The model provider response exceeded the configured limit."
