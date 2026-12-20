import hmac

from fastapi import APIRouter, Depends, Response
from fastapi.security import HTTPAuthorizationCredentials

from forge.api.errors import ERROR_RESPONSES
from forge.api.observability import get_metrics_registry
from forge.api.routes.generation import api_key_scheme, require_generation_api_key
from forge.config import ForgeSettings, get_settings

router = APIRouter(tags=["metrics"])


async def require_metrics_access(
    credentials: HTTPAuthorizationCredentials | None = Depends(api_key_scheme),
    settings: ForgeSettings = Depends(get_settings),
) -> None:
    """Allow the dedicated METRICS_TOKEN, or otherwise normal API authentication.

    Metrics name the environment and instance and reveal traffic patterns, so
    they are not public. A scraper can hold METRICS_TOKEN instead of the API key.
    """
    token = settings.metrics_token
    if token is not None and credentials is not None and hmac.compare_digest(
        credentials.credentials.encode("utf-8"), token.get_secret_value().encode("utf-8")
    ):
        return
    await require_generation_api_key(credentials, settings)


@router.get(
    "/metrics",
    summary="Scrape operational metrics",
    description=(
        "Prometheus-compatible metrics scrape endpoint for multi-instance distributed monitoring. "
        "Requires METRICS_TOKEN or normal API authentication as a bearer token."
    ),
    response_class=Response,
    responses=ERROR_RESPONSES,
    dependencies=[Depends(require_metrics_access)],
)
def get_metrics(settings: ForgeSettings = Depends(get_settings)) -> Response:
    if not settings.metrics_enabled:
        return Response(content="# Metrics collection is disabled\n", media_type="text/plain")
    registry = get_metrics_registry()
    content = registry.render_prometheus(
        instance_id=settings.instance_id or "unknown",
        environment=settings.environment,
        version="0.1.0",
    )
    return Response(
        content=content,
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
