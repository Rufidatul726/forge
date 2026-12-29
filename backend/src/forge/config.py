import ipaddress
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from forge.model_names import validate_model_name

_BACKEND_ROOT = Path(__file__).resolve().parents[2]

# Owner of sessions and research reports created by the workspace's operator:
# the local CLI and holders of FORGE_API_KEY. OIDC users get their own
# "oidc:<sub>" owner and never see these records.
LOCAL_OWNER = "local"
_INSTANCE_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_\-\.]{1,64}$")
_REDIS_KEY_PREFIX_PATTERN = re.compile(r"[A-Za-z0-9:_\-\.]{1,64}")


class ForgeSettings(BaseSettings):
    environment: Literal["development", "test", "production"] = "development"
    instance_id: str | None = None
    auth_mode: Literal["api_key", "oidc", "api_key_or_oidc"] = "api_key"
    forge_api_key: SecretStr | None = None
    # Bearer token for scraping /metrics without the full API key. When unset,
    # /metrics accepts the normal API authentication.
    metrics_token: SecretStr | None = None
    oidc_issuer: str | None = None
    oidc_audience: str | None = None
    oidc_jwks_url: str | None = None
    oidc_required_scope: str | None = None
    oidc_required_role: str | None = None
    gemini_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    brave_search_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None
    searxng_url: str | None = None
    search_provider: Literal["auto", "brave", "tavily", "searxng", "mock"] = "auto"
    research_cache_ttl_days: int = 7
    research_max_cache_documents: int = 500
    research_max_cache_bytes: int = 50 * 1024 * 1024
    research_search_timeout_seconds: float = 10.0
    # Overall limit on one research request (search plus every fetch), and how
    # many documents are fetched at once. Per-read HTTP timeouts alone let a
    # slow source hold a request for a long time.
    research_total_timeout_seconds: float = 60.0
    research_max_concurrent_fetches: int = 4
    # Agent-side limits are deliberately independent from fetcher security
    # limits. They bound how much external material can influence one task.
    agent_research_max_calls: int = 2
    agent_research_max_sources_per_call: int = 5
    agent_research_max_chars_per_source: int = 6_000
    agent_research_context_max_tokens: int = 1_200
    ollama_host: str = "http://127.0.0.1:11434"
    # Local models can take longer than remote APIs to load and generate a
    # tool-call response.  Keep this bounded, but make the bound operable.
    ollama_timeout_seconds: float = 30.0
    # When unset, CLI workflows discover the first model exposed by Ollama.
    # An explicit value remains useful where a deterministic model is needed.
    ollama_model: str | None = None
    default_model: str = "ollama"
    gemini_model: str = "gemini-3.1-flash-lite"
    # Use OpenRouter's explicitly zero-priced route by default.  Selecting
    # `openrouter` chooses a provider; this setting chooses its model ID.
    openrouter_model: str = "recursive/flint-v1.1:free"
    agent_workspace_root: Path | None = None
    cors_origins: str = "http://localhost:5173"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["text", "json"] = "text"
    metrics_enabled: bool = True
    rate_limit_requests: int = 60
    rate_limit_window_seconds: int = 60
    # memory: each process counts on its own. redis: every process using the
    # same RATE_LIMIT_REDIS_URL and key prefix shares one quota per client.
    rate_limit_backend: Literal["memory", "redis"] = "memory"
    rate_limit_redis_url: SecretStr | None = None
    rate_limit_redis_key_prefix: str = "forge:ratelimit:"
    # Per-process caps on requests running at once: provider generation
    # (generate and agent task routes) and, within that, SSE streams.
    max_concurrent_generations: int = 16
    max_concurrent_streams: int = 8
    # Comma-separated IPs or CIDR ranges of reverse proxies whose
    # X-Forwarded-For header is believed when identifying clients for rate
    # limiting. Empty: always use the connecting address.
    trusted_proxies: str = ""

    model_config = SettingsConfigDict(
        env_file=_BACKEND_ROOT / ".env.local",
        extra="ignore",
        validate_default=True,
        # Validation errors would otherwise echo the raw input, secrets
        # included (API keys, the Redis URL's password).
        hide_input_in_errors=True,
    )

    @field_validator(
        "forge_api_key",
        "metrics_token",
        "gemini_api_key",
        "openrouter_api_key",
        "brave_search_api_key",
        "tavily_api_key",
        "rate_limit_redis_url",
        "agent_workspace_root",
        "instance_id",
        mode="before",
    )
    @classmethod
    def empty_api_key_is_unset(cls, value: object) -> object:
        return None if value == "" else value

    @field_validator("ollama_model", mode="before")
    @classmethod
    def empty_ollama_model_is_unset(cls, value: object) -> object:
        return None if value is None or value == "" else value

    @field_validator("ollama_model", "gemini_model", "openrouter_model")
    @classmethod
    def validate_model_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_model_name(value)

    @field_validator("searxng_url")
    @classmethod
    def validate_searxng_url(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        value = value.strip().rstrip("/")
        try:
            parsed = urlsplit(value)
            _ = parsed.port  # raises ValueError for an invalid port
        except ValueError as exc:
            raise ValueError("SEARXNG_URL must be a valid HTTP(S) base URL") from exc
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("SEARXNG_URL must be a valid HTTP(S) base URL without credentials or query")
        return value

    @field_validator("ollama_host")
    @classmethod
    def validate_ollama_host(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value:
            return value

        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.path
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
        ):
            raise ValueError("OLLAMA_HOST must be an HTTP(S) origin without credentials or a path")
        try:
            _ = parsed.port  # raises ValueError for an invalid port
        except ValueError as exc:
            raise ValueError("OLLAMA_HOST contains an invalid port") from exc
        return value

    @field_validator("trusted_proxies")
    @classmethod
    def validate_trusted_proxies(cls, value: str) -> str:
        for entry in (item.strip() for item in value.split(",")):
            if not entry:
                continue
            try:
                ipaddress.ip_network(entry, strict=False)
            except ValueError as exc:
                raise ValueError(f"Invalid TRUSTED_PROXIES entry: {entry!r}") from exc
        return value

    @property
    def trusted_proxy_networks(self) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
        return tuple(
            ipaddress.ip_network(entry, strict=False)
            for entry in (item.strip() for item in self.trusted_proxies.split(","))
            if entry
        )

    @model_validator(mode="after")
    def validate_cors_origins(self) -> "ForgeSettings":
        if self.instance_id:
            if not _INSTANCE_ID_PATTERN.match(self.instance_id):
                raise ValueError("INSTANCE_ID must contain 1-64 alphanumeric characters, underscores, hyphens, or dots")
        else:
            self.instance_id = uuid4().hex[:12]

        if self.rate_limit_requests < 1:
            raise ValueError("RATE_LIMIT_REQUESTS must be at least 1")
        if self.rate_limit_window_seconds < 1:
            raise ValueError("RATE_LIMIT_WINDOW_SECONDS must be at least 1")
        if self.rate_limit_backend == "redis":
            if self.rate_limit_redis_url is None:
                raise ValueError("RATE_LIMIT_BACKEND=redis requires RATE_LIMIT_REDIS_URL")
            try:
                redis_url = urlsplit(self.rate_limit_redis_url.get_secret_value())
                _ = redis_url.port  # raises ValueError for an invalid port
            except ValueError as exc:
                # The URL may hold a password: never echo it.
                raise ValueError("RATE_LIMIT_REDIS_URL must be a valid redis:// or rediss:// URL") from exc
            if redis_url.scheme not in {"redis", "rediss"} or not redis_url.hostname:
                raise ValueError("RATE_LIMIT_REDIS_URL must be a valid redis:// or rediss:// URL")
        if not _REDIS_KEY_PREFIX_PATTERN.fullmatch(self.rate_limit_redis_key_prefix):
            raise ValueError("RATE_LIMIT_REDIS_KEY_PREFIX must be 1-64 letters, digits, or ':_-.' characters")
        if not 1 <= self.max_concurrent_generations <= 1000:
            raise ValueError("MAX_CONCURRENT_GENERATIONS must be between 1 and 1000")
        if not 1 <= self.max_concurrent_streams <= self.max_concurrent_generations:
            raise ValueError("MAX_CONCURRENT_STREAMS must be between 1 and MAX_CONCURRENT_GENERATIONS")
        if not 0 < self.research_search_timeout_seconds <= 60:
            raise ValueError("RESEARCH_SEARCH_TIMEOUT_SECONDS must be between 0 and 60")
        if not 0 < self.research_total_timeout_seconds <= 600:
            raise ValueError("RESEARCH_TOTAL_TIMEOUT_SECONDS must be between 0 and 600")
        if not 1 <= self.research_max_concurrent_fetches <= 10:
            raise ValueError("RESEARCH_MAX_CONCURRENT_FETCHES must be between 1 and 10")
        if not 0 < self.ollama_timeout_seconds <= 300:
            raise ValueError("OLLAMA_TIMEOUT_SECONDS must be between 0 and 300")
        if not 0 <= self.agent_research_max_calls <= 5:
            raise ValueError("AGENT_RESEARCH_MAX_CALLS must be between 0 and 5")
        if not 1 <= self.agent_research_max_sources_per_call <= 20:
            raise ValueError("AGENT_RESEARCH_MAX_SOURCES_PER_CALL must be between 1 and 20")
        if not 256 <= self.agent_research_max_chars_per_source <= 50_000:
            raise ValueError("AGENT_RESEARCH_MAX_CHARS_PER_SOURCE must be between 256 and 50000")
        if not 64 <= self.agent_research_context_max_tokens <= 1_200:
            raise ValueError("AGENT_RESEARCH_CONTEXT_MAX_TOKENS must be between 64 and 1200")
        if self.environment == "production" and self.search_provider == "mock":
            raise ValueError("SEARCH_PROVIDER=mock is not allowed in production")
        if self.auth_mode in {"oidc", "api_key_or_oidc"}:
            if not self.oidc_issuer or not self.oidc_audience:
                raise ValueError("OIDC auth requires OIDC_ISSUER and OIDC_AUDIENCE")
            for name, value in (
                ("OIDC_ISSUER", self.oidc_issuer),
                ("OIDC_JWKS_URL", self.oidc_jwks_url),
            ):
                if value is None:
                    continue
                parsed = urlsplit(value)
                if (
                    parsed.scheme not in {"http", "https"}
                    or not parsed.hostname
                ):
                    raise ValueError(f"{name} must be a valid HTTP(S) URL")
                if self.environment == "production" and parsed.scheme != "https":
                    raise ValueError(f"{name} must use HTTPS in production")
        if self.metrics_token is not None and len(self.metrics_token.get_secret_value()) < 32:
            raise ValueError("METRICS_TOKEN must contain at least 32 characters")
        if self.forge_api_key is not None:
            if len(self.forge_api_key.get_secret_value()) < 32:
                raise ValueError("FORGE_API_KEY must contain at least 32 characters")
        elif self.environment == "production" and self.auth_mode == "api_key":
            raise ValueError("Production requires FORGE_API_KEY with at least 32 characters")

        origins = [origin.strip().rstrip("/") for origin in self.cors_origins.split(",")]
        if not origins or any(not origin for origin in origins):
            raise ValueError("CORS_ORIGINS must contain at least one valid origin")

        normalized_origins: list[str] = []
        for origin in origins:
            parsed = urlsplit(origin)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.path
                or parsed.query
                or parsed.fragment
                or parsed.username
                or parsed.password
                or "*" in origin
            ):
                raise ValueError(f"Invalid CORS origin: {origin!r}")

            try:
                _ = parsed.port  # raises ValueError for an invalid port
            except ValueError as exc:
                raise ValueError(f"Invalid CORS origin port: {origin!r}") from exc

            normalized_origins.append(origin)

            if self.environment == "production":
                try:
                    loopback = ipaddress.ip_address(parsed.hostname).is_loopback
                except ValueError:
                    loopback = parsed.hostname.lower() == "localhost"
                if parsed.scheme != "https" or loopback:
                    raise ValueError(
                        "Production CORS origins must use HTTPS and cannot target localhost"
                    )

        self.cors_origins = ",".join(dict.fromkeys(normalized_origins))
        return self

    @property
    def allowed_origins(self) -> list[str]:
        return self.cors_origins.split(",")


@lru_cache
def get_settings() -> ForgeSettings:
    return ForgeSettings()


def forge_directory(workspace: Path) -> Path:
    return workspace / ".forge"


def instructions_path(workspace: Path) -> Path:
    return workspace / "FORGE.md"
