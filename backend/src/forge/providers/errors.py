class ProviderError(Exception):
    code = "provider_error"
    category = "provider_request_failed"
    public_message = "The model provider request failed."
    retryable = False

    def __init__(
        self,
        status_code: int | str | None = None,
        provider_name: str | None = None,
        safe_detail: str | None = None,
    ) -> None:
        super().__init__(self.public_message)
        if isinstance(status_code, str) and safe_detail is None:
            safe_detail = status_code
            status_code = None
        if isinstance(status_code, int):
            self.status_code = status_code
        else:
            self.status_code = None
        self.provider_name = provider_name
        self.safe_detail = safe_detail[:500] if safe_detail else None


def classify_provider_request_status(status_code: int, provider_name: str) -> type["ProviderError"]:
    if status_code in {401, 403}:
        return ProviderAuthenticationError
    if status_code == 404:
        return ProviderModelUnavailableError
    if status_code == 429:
        return ProviderRateLimitError
    if status_code in {408, 504}:
        return ProviderTimeoutError
    if status_code >= 500:
        return ProviderUnavailableError
    return ProviderRequestError


class ProviderUnavailableError(ProviderError):
    code = "provider_unavailable"
    category = "provider_unavailable"
    public_message = "The configured model provider is unavailable."
    retryable = True


class ProviderGenerationAbortedError(ProviderError):
    """The provider stopped a degenerate generation (e.g. a repetition loop).

    The model, not the service, failed: at the same input it fails the same
    way, so retrying only repeats it.
    """

    code = "provider_generation_aborted"
    category = "generation_aborted"
    public_message = "The model's output was aborted by the provider because it degenerated (repetition)."
    retryable = False


class ProviderTimeoutError(ProviderError):
    code = "provider_timeout"
    category = "request_timeout"
    public_message = "The model provider request timed out."
    retryable = True


class ProviderRequestError(ProviderError):
    code = "provider_request_failed"
    category = "provider_request_failed"
    public_message = "The model provider rejected the request."
    retryable = False

    def __init__(self, status_code: int | None = None, provider_name: str | None = None):
        super().__init__(status_code=status_code, provider_name=provider_name)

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
    category = "invalid_structured_response"
    public_message = "The model provider returned an invalid response."


class ProviderResponseTooLargeError(ProviderError):
    code = "provider_response_too_large"
    category = "invalid_structured_response"
    public_message = "The model provider response exceeded the configured limit."


class ProviderRateLimitError(ProviderRequestError):
    code = "provider_rate_limited"
    category = "rate_limit"
    public_message = "The model provider rate-limited the request."
    retryable = True


class ProviderModelUnavailableError(ProviderRequestError):
    code = "provider_model_unavailable"
    category = "model_unavailable"
    public_message = "The requested model is unavailable."
    retryable = False


class ProviderAuthenticationError(ProviderRequestError):
    code = "provider_authentication_failed"
    category = "authentication_configuration"
    public_message = "The model provider authentication or configuration failed."
    retryable = False
