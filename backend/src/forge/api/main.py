import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from forge.api.errors import (
    handle_http_error,
    handle_provider_error,
    handle_research_error,
    handle_unexpected_error,
    handle_validation_error,
)
from forge.api.observability import (
    JsonLogFormatter,
    TraceContext,
    canonical_metric_path,
    get_metrics_registry,
    sanitize_header_id,
)
from forge.api.routes import agent, generation, health, metrics, providers, research, sessions
from forge.config import ForgeSettings, get_settings
from forge.api.concurrency import ConcurrencyCap, ConcurrencyLimitMiddleware
from forge.api.rate_limit import (
    RateLimiter,
    RateLimiterUnavailableError,
    RedisSlidingWindowRateLimiter,
    SlidingWindowRateLimiter,
    client_address,
)
from forge.providers.errors import ProviderError
from forge.research.service import ResearchError
from forge.sessions import initialize_session_database


def build_rate_limiter(settings: ForgeSettings) -> RateLimiter:
    if settings.rate_limit_backend == "redis":
        assert settings.rate_limit_redis_url is not None  # enforced by ForgeSettings
        return RedisSlidingWindowRateLimiter.from_url(
            settings.rate_limit_redis_url.get_secret_value(),
            settings.rate_limit_requests,
            settings.rate_limit_window_seconds,
            key_prefix=settings.rate_limit_redis_key_prefix,
        )
    return SlidingWindowRateLimiter(settings.rate_limit_requests, settings.rate_limit_window_seconds)


def create_app(settings: ForgeSettings | None = None, *, rate_limiter: RateLimiter | None = None) -> FastAPI:
    """Build the API. Pass rate_limiter to share one limiter between app instances."""
    active_settings = settings or get_settings()
    api_logger = logging.getLogger("forge.api")
    api_logger.setLevel(active_settings.log_level)

    if active_settings.log_format == "json":
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        api_logger.handlers = [handler]
        api_logger.propagate = False
    else:
        logging.basicConfig(
            level=active_settings.log_level,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )

    active_rate_limiter = rate_limiter or build_rate_limiter(active_settings)
    trusted_proxies = active_settings.trusted_proxy_networks
    metrics_registry = get_metrics_registry()
    instance_id = active_settings.instance_id or "unknown"

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # Schema work happens here, once, rather than on the first request.
        # A workspace that cannot hold a session database fails startup.
        if active_settings.agent_workspace_root is not None:
            await asyncio.to_thread(initialize_session_database, active_settings.agent_workspace_root)
        yield
        # A limiter passed in is owned by the caller.
        if rate_limiter is None:
            await active_rate_limiter.aclose()

    application = FastAPI(
        title="Forge API",
        description="HTTP API for the Forge coding agent.",
        version="0.1.0",
        lifespan=lifespan,
    )
    # Innermost of the middleware: CORS still decorates its 503 responses,
    # and requests refused by the rate limiter never take a slot.
    application.add_middleware(
        ConcurrencyLimitMiddleware,
        generation_cap=ConcurrencyCap(active_settings.max_concurrent_generations),
        stream_cap=ConcurrencyCap(active_settings.max_concurrent_streams),
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["DELETE", "GET", "POST"],
        allow_headers=[
            "Accept",
            "Authorization",
            "Content-Type",
            "X-Request-ID",
            "X-Correlation-ID",
            "traceparent",
        ],
        expose_headers=["X-Request-ID", "X-Instance-ID", "X-Correlation-ID", "traceparent"],
    )
    application.dependency_overrides[get_settings] = lambda: active_settings

    @application.middleware("http")
    async def request_context(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        raw_request_id = request.headers.get("X-Request-ID")
        request_id = sanitize_header_id(raw_request_id) or uuid4().hex
        correlation_id = sanitize_header_id(request.headers.get("X-Correlation-ID"))
        trace_context = TraceContext.parse_or_create(request.headers.get("traceparent"))

        request.state.request_id = request_id
        request.state.instance_id = instance_id
        request.state.correlation_id = correlation_id
        request.state.trace_context = trace_context

        if active_settings.metrics_enabled:
            metrics_registry.inc_in_flight()

        started_at = perf_counter()
        metric_path = canonical_metric_path(request.url.path)
        try:
            protected_path = request.url.path in {
                "/api/v1/generate",
                "/api/v1/agent/tasks",
                "/api/v1/agent/tasks/stream",
                "/api/v1/sessions",
                "/api/v1/research",
            } or request.url.path.startswith("/api/v1/sessions/") or request.url.path.startswith("/api/v1/research/")
            if request.method != "OPTIONS" and protected_path:
                client_id = client_address(
                    request.client.host if request.client else None,
                    request.headers.getlist("x-forwarded-for"),
                    trusted_proxies,
                )
                try:
                    allowed, retry_after = await active_rate_limiter.allow(client_id)
                    rejection_status, rejection_code, rejection_message = (
                        429, "rate_limited", "Too many requests. Please try again later."
                    )
                except RateLimiterUnavailableError:
                    # Fail closed: without a decision the quota cannot be enforced.
                    api_logger.warning(
                        "rate_limiter_unavailable instance_id=%s request_id=%s path=%s",
                        instance_id,
                        request_id,
                        metric_path,
                        extra={"instance_id": instance_id, "request_id": request_id, "path": metric_path},
                    )
                    allowed, retry_after = False, 1
                    rejection_status, rejection_code, rejection_message = (
                        503, "rate_limit_unavailable", "The service is temporarily unavailable. Please try again later."
                    )
                if not allowed:
                    headers = {
                        "Retry-After": str(retry_after),
                        "X-Request-ID": request_id,
                        "X-Instance-ID": instance_id,
                        "traceparent": trace_context.traceparent,
                    }
                    if correlation_id:
                        headers["X-Correlation-ID"] = correlation_id
                    response = JSONResponse(
                        status_code=rejection_status,
                        content={
                            "error": {
                                "code": rejection_code,
                                "message": rejection_message,
                            },
                            "request_id": request_id,
                        },
                        headers=headers,
                    )
                    duration_ms = (perf_counter() - started_at) * 1000
                    if active_settings.metrics_enabled:
                        if rejection_status == 429:
                            metrics_registry.record_rate_limited(metric_path)
                        metrics_registry.record_request(
                            request.method,
                            metric_path,
                            rejection_status,
                            duration_ms / 1000.0,
                        )
                    api_logger.info(
                        "request_rate_limited instance_id=%s request_id=%s method=%s path=%s client=%s retry_after=%d",
                        instance_id,
                        request_id,
                        request.method,
                        metric_path,
                        client_id,
                        retry_after,
                        extra={
                            "instance_id": instance_id,
                            "request_id": request_id,
                            "correlation_id": correlation_id,
                            "trace_id": trace_context.trace_id,
                            "client": client_id,
                            "method": request.method,
                            "path": metric_path,
                            "status_code": rejection_status,
                        },
                    )
                    return response

            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Instance-ID"] = instance_id
            response.headers["traceparent"] = trace_context.traceparent
            if correlation_id:
                response.headers["X-Correlation-ID"] = correlation_id

            duration_ms = (perf_counter() - started_at) * 1000
            if active_settings.metrics_enabled:
                metrics_registry.record_request(
                    request.method,
                    metric_path,
                    response.status_code,
                    duration_ms / 1000.0,
                )
            api_logger.info(
                "request_completed instance_id=%s request_id=%s method=%s path=%s status_code=%d duration_ms=%.2f",
                instance_id,
                request_id,
                request.method,
                metric_path,
                response.status_code,
                duration_ms,
                extra={
                    "instance_id": instance_id,
                    "request_id": request_id,
                    "correlation_id": correlation_id,
                    "trace_id": trace_context.trace_id,
                    "span_id": trace_context.parent_id,
                    "method": request.method,
                    "path": metric_path,
                    "status_code": response.status_code,
                    "duration_ms": round(duration_ms, 2),
                },
            )
            return response
        finally:
            if active_settings.metrics_enabled:
                metrics_registry.dec_in_flight()

    application.add_exception_handler(StarletteHTTPException, handle_http_error)
    application.add_exception_handler(RequestValidationError, handle_validation_error)
    application.add_exception_handler(ProviderError, handle_provider_error)
    application.add_exception_handler(ResearchError, handle_research_error)
    application.add_exception_handler(Exception, handle_unexpected_error)

    application.include_router(generation.router, prefix="/api/v1")
    application.include_router(agent.router, prefix="/api/v1")
    application.include_router(sessions.router, prefix="/api/v1")
    application.include_router(health.router, prefix="/api/v1")
    application.include_router(metrics.router, prefix="/api/v1")
    application.include_router(providers.router, prefix="/api/v1")
    application.include_router(research.router, prefix="/api/v1")
    return application


app = create_app()
