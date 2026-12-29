"""Regression tests for F-02: rate limits across workers, and concurrency caps.

F-02: the limiter was process-local, so each worker or instance granted its
own full quota and a client behind a load balancer got N times the limit.
There was also no cap on how many provider calls or SSE streams one process
would run at once.

Tests against a real Redis are opt-in: set FORGE_REDIS_TEST_URL, for example
redis://127.0.0.1:6379/15. They use a unique key prefix and delete its keys.
"""

import asyncio
import os
import time
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from forge.api.concurrency import ConcurrencyCap, ConcurrencyLimitMiddleware
from forge.api.main import build_rate_limiter, create_app
from forge.api.rate_limit import (
    RateLimiterUnavailableError,
    RedisSlidingWindowRateLimiter,
    SlidingWindowRateLimiter,
)
from forge.config import ForgeSettings
from forge.providers.models import GenerationChunk, GenerationResult

API_KEY = "a" * 40
MODEL = "qwen2.5-coder:7b"
REDIS_URL = os.environ.get("FORGE_REDIS_TEST_URL")
needs_redis = pytest.mark.skipif(not REDIS_URL, reason="opt-in Redis integration: set FORGE_REDIS_TEST_URL")


def _settings(workspace: Path, **overrides) -> ForgeSettings:
    values = {"forge_api_key": API_KEY, "agent_workspace_root": workspace, "agent_research_max_calls": 0}
    values.update(overrides)
    return ForgeSettings(_env_file=None, **values)


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")


async def _list_sessions(client: httpx.AsyncClient) -> httpx.Response:
    return await client.get("/api/v1/sessions", headers={"Authorization": f"Bearer {API_KEY}"})


async def _alternate(apps: list, count: int) -> list[int]:
    """Send `count` requests from one client, round-robin across app instances."""
    clients = [_client(app) for app in apps]
    try:
        return [(await _list_sessions(clients[index % len(clients)])).status_code for index in range(count)]
    finally:
        for client in clients:
            await client.aclose()


# --- one quota across app instances -----------------------------------------------


def test_instances_sharing_one_limiter_cap_the_aggregate(tmp_path: Path) -> None:
    settings = _settings(tmp_path, rate_limit_requests=3)
    shared = SlidingWindowRateLimiter(3, 60)
    apps = [create_app(settings, rate_limiter=shared) for _ in range(2)]

    assert asyncio.run(_alternate(apps, 6)) == [200, 200, 200, 429, 429, 429]


def test_instances_with_their_own_limiters_each_grant_the_full_quota(tmp_path: Path) -> None:
    """The F-02 failure mode, kept as a control for the test above."""
    settings = _settings(tmp_path, rate_limit_requests=3)
    apps = [create_app(settings) for _ in range(2)]

    assert asyncio.run(_alternate(apps, 6)) == [200] * 6


# --- Redis limiter behaviour, without a server --------------------------------------


class FakeRedis:
    """Stands in for redis.asyncio.Redis: returns scripted results or raises."""

    def __init__(self, results=None, error: Exception | None = None) -> None:
        self.results = list(results or [])
        self.error = error
        self.calls: list[tuple[list[str], list]] = []
        self.closed = False

    def register_script(self, source: str):
        async def run(*, keys, args):
            self.calls.append((keys, args))
            if self.error is not None:
                raise self.error
            return self.results.pop(0)

        return run

    async def aclose(self) -> None:
        self.closed = True


def test_redis_limiter_maps_script_results_and_namespaces_keys() -> None:
    fake = FakeRedis(results=[[1, 0], [0, 2500], [0, 10]])
    limiter = RedisSlidingWindowRateLimiter(fake, 5, 60, key_prefix="forge:test:")

    async def run() -> list[tuple[bool, int]]:
        return [await limiter.allow("198.51.100.7") for _ in range(3)]

    assert asyncio.run(run()) == [(True, 0), (False, 3), (False, 1)]
    keys, args = fake.calls[0]
    assert keys == ["forge:test:198.51.100.7"]
    assert args[:2] == [5, 60_000]
    # Each request is a distinct sorted-set member, even within one millisecond.
    assert len({call_args[2] for _, call_args in fake.calls}) == 3


def test_unreachable_redis_fails_closed_with_503(tmp_path: Path) -> None:
    limiter = RedisSlidingWindowRateLimiter(
        FakeRedis(error=ConnectionError("connection refused")), 5, 60, key_prefix="forge:test:"
    )
    app = create_app(_settings(tmp_path), rate_limiter=limiter)

    async def one() -> httpx.Response:
        async with _client(app) as client:
            return await _list_sessions(client)

    response = asyncio.run(one())

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "1"
    assert response.json()["error"]["code"] == "rate_limit_unavailable"
    with pytest.raises(RateLimiterUnavailableError):
        asyncio.run(limiter.allow("client"))


def test_redis_backend_is_built_from_settings_without_connecting(tmp_path: Path) -> None:
    # Needs the redis extra (uv sync --extra redis), which CI installs.
    pytest.importorskip("redis")
    settings = _settings(
        tmp_path,
        rate_limit_backend="redis",
        rate_limit_redis_url="redis://:secret@127.0.0.1:1/0",
        rate_limit_redis_key_prefix="forge:prod:",
    )
    limiter = build_rate_limiter(settings)
    try:
        assert isinstance(limiter, RedisSlidingWindowRateLimiter)
        assert (limiter.limit, limiter.window_seconds) == (60, 60)
    finally:
        asyncio.run(limiter.aclose())
    assert isinstance(build_rate_limiter(_settings(tmp_path)), SlidingWindowRateLimiter)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"rate_limit_backend": "redis"}, "requires RATE_LIMIT_REDIS_URL"),
        ({"rate_limit_backend": "redis", "rate_limit_redis_url": "http://:hunter2@cache:6379"}, "RATE_LIMIT_REDIS_URL"),
        ({"rate_limit_backend": "redis", "rate_limit_redis_url": "redis://:hunter2@cache:notaport"}, "RATE_LIMIT_REDIS_URL"),
        ({"rate_limit_redis_key_prefix": "has space"}, "RATE_LIMIT_REDIS_KEY_PREFIX"),
        ({"max_concurrent_generations": 0}, "MAX_CONCURRENT_GENERATIONS"),
        ({"max_concurrent_generations": 4, "max_concurrent_streams": 5}, "MAX_CONCURRENT_STREAMS"),
    ],
)
def test_invalid_limit_settings_are_rejected(overrides: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message) as excinfo:
        ForgeSettings(_env_file=None, **overrides)
    assert "hunter2" not in str(excinfo.value)


# --- Redis limiter against a real server (opt-in) ----------------------------------


@needs_redis
def test_separate_instances_share_one_redis_quota(tmp_path: Path) -> None:
    prefix = f"forge:test:{uuid4().hex}:"
    settings = _settings(
        tmp_path,
        rate_limit_requests=3,
        rate_limit_window_seconds=1,
        rate_limit_backend="redis",
        rate_limit_redis_url=REDIS_URL,
        rate_limit_redis_key_prefix=prefix,
    )

    async def scenario() -> tuple[list[int], list[int], int, int]:
        # Two apps with their own limiter and connection: two workers.
        limiters = [build_rate_limiter(settings) for _ in range(2)]
        apps = [create_app(settings, rate_limiter=limiter) for limiter in limiters]
        try:
            first_window = await _alternate(apps, 6)
            key = f"{prefix}127.0.0.1"
            ttl_ms = await limiters[0]._client.pttl(key)
            await asyncio.sleep(1.2)
            second_window = await _alternate(apps, 2)
            await limiters[0]._client.delete(key)
            return first_window, second_window, ttl_ms, await limiters[0]._client.exists(key)
        finally:
            for limiter in limiters:
                await limiter.aclose()

    first_window, second_window, ttl_ms, remaining = asyncio.run(scenario())

    assert first_window == [200, 200, 200, 429, 429, 429]
    # The window slides, so the quota comes back once it has passed.
    assert second_window == [200, 200]
    # Keys expire with the window, so idle clients do not accumulate.
    assert 0 < ttl_ms <= 1000
    assert remaining == 0


@needs_redis
def test_concurrent_requests_through_redis_never_exceed_the_limit() -> None:
    prefix = f"forge:test:{uuid4().hex}:"

    async def scenario() -> list[bool]:
        limiters = [
            RedisSlidingWindowRateLimiter.from_url(REDIS_URL, 10, 60, key_prefix=prefix) for _ in range(4)
        ]
        try:
            decisions = await asyncio.gather(*(
                limiters[index % 4].allow("burst") for index in range(40)
            ))
            await limiters[0]._client.delete(f"{prefix}burst")
            return [allowed for allowed, _ in decisions]
        finally:
            for limiter in limiters:
                await limiter.aclose()

    assert sum(asyncio.run(scenario())) == 10


# --- concurrency caps ----------------------------------------------------------------


class GatedProvider:
    """Holds the first call open until released; later calls answer at once."""

    name = "fake"

    def __init__(self) -> None:
        self.calls = 0
        self.first_entered = asyncio.Event()
        self.release_first = asyncio.Event()

    async def _gate(self) -> None:
        self.calls += 1
        if self.calls == 1:
            self.first_entered.set()
            await asyncio.wait_for(self.release_first.wait(), timeout=5)

    async def generate(self, request):
        await self._gate()
        return GenerationResult(model=request.model, content="answer")

    async def stream_generate(self, request):
        await self._gate()
        yield GenerationChunk(content="answer", done=True, model=request.model)


def _task_body() -> dict:
    return {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}


async def _post(client: httpx.AsyncClient, path: str, headers: dict | None = None) -> httpx.Response:
    return await client.post(
        path, json=_task_body(), headers={"Authorization": f"Bearer {API_KEY}", **(headers or {})}
    )


def _held_open(monkeypatch, tmp_path: Path, held_path: str, probes: list[str], **caps) -> tuple[list, httpx.Response]:
    """Hold one request open on `held_path`, send each probe, then release it."""
    (tmp_path / "main.py").write_text("print('hi')\n", encoding="utf-8")
    provider = GatedProvider()
    monkeypatch.setattr("forge.api.routes.agent.get_provider", lambda name, settings: provider)
    app = create_app(_settings(tmp_path, cors_origins="http://localhost:5173", **caps))

    async def scenario():
        async with _client(app) as client:
            held = asyncio.create_task(_post(client, held_path))
            await asyncio.wait_for(provider.first_entered.wait(), timeout=5)
            during = [await _post(client, path, {"Origin": "http://localhost:5173"}) for path in probes]
            provider.release_first.set()
            held_response = await held
            after = await _post(client, held_path)
            return during, held_response, after

    during, held_response, after = asyncio.run(scenario())
    assert held_response.status_code == 200
    assert after.status_code == 200, "the slot was not released"
    return during, held_response


STREAM = "/api/v1/agent/tasks/stream"
TASKS = "/api/v1/agent/tasks"


def test_stream_cap_refuses_extra_streams_but_not_other_generation(monkeypatch, tmp_path: Path) -> None:
    (busy_stream, plain_task), _ = _held_open(
        monkeypatch, tmp_path, STREAM, [STREAM, TASKS], max_concurrent_generations=2, max_concurrent_streams=1
    )

    assert busy_stream.status_code == 503
    assert busy_stream.headers["Retry-After"] == "1"
    assert busy_stream.json()["error"]["code"] == "server_busy"
    # The refusal still carries CORS and request-ID headers, so browsers can read it.
    assert busy_stream.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert busy_stream.headers["X-Request-ID"]
    assert plain_task.status_code == 200


def test_generation_cap_covers_streaming_and_plain_tasks(monkeypatch, tmp_path: Path) -> None:
    (busy_stream, busy_task), _ = _held_open(
        monkeypatch, tmp_path, TASKS, [STREAM, TASKS], max_concurrent_generations=1, max_concurrent_streams=1
    )

    assert [busy_stream.status_code, busy_task.status_code] == [503, 503]


def test_caps_do_not_apply_to_other_routes(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("print('hi')\n", encoding="utf-8")
    provider = GatedProvider()
    monkeypatch.setattr("forge.api.routes.agent.get_provider", lambda name, settings: provider)
    app = create_app(_settings(tmp_path, max_concurrent_generations=1, max_concurrent_streams=1))

    async def scenario() -> int:
        async with _client(app) as client:
            held = asyncio.create_task(_post(client, STREAM))
            await asyncio.wait_for(provider.first_entered.wait(), timeout=5)
            status = (await _list_sessions(client)).status_code
            provider.release_first.set()
            await held
            return status

    assert asyncio.run(scenario()) == 200


def _middleware(inner) -> tuple[ConcurrencyLimitMiddleware, ConcurrencyCap]:
    cap = ConcurrencyCap(1)
    return ConcurrencyLimitMiddleware(inner, generation_cap=cap, stream_cap=ConcurrencyCap(1)), cap


async def _call(middleware, path: str = STREAM) -> list[dict]:
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    await middleware({"type": "http", "method": "POST", "path": path}, receive, send)
    return sent


def test_slot_is_released_when_the_app_fails() -> None:
    async def failing(scope, receive, send):
        raise RuntimeError("boom")

    middleware, cap = _middleware(failing)
    with pytest.raises(RuntimeError):
        asyncio.run(_call(middleware))
    assert cap.active == 0


def test_slot_is_released_when_the_client_disconnects_mid_stream() -> None:
    started = asyncio.Event()

    async def streaming(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"data: partial\n\n", "more_body": True})
        started.set()
        await asyncio.sleep(3600)

    middleware, cap = _middleware(streaming)

    async def scenario() -> tuple[int, int]:
        call = asyncio.create_task(_call(middleware))
        await asyncio.wait_for(started.wait(), timeout=5)
        during = cap.active
        call.cancel()  # what the server does when the client goes away
        with pytest.raises(asyncio.CancelledError):
            await call
        return during, cap.active

    assert asyncio.run(scenario()) == (1, 0)


def test_slot_is_held_for_the_whole_streamed_body() -> None:
    async def slow_body(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await asyncio.sleep(0.2)
        await send({"type": "http.response.body", "body": b"done"})

    middleware, cap = _middleware(slow_body)

    async def scenario() -> tuple[list[dict], list[dict]]:
        first = asyncio.create_task(_call(middleware))
        await asyncio.sleep(0.05)  # first has sent its headers, body pending
        second = await _call(middleware)
        return await first, second

    started = time.monotonic()
    first, second = asyncio.run(scenario())

    assert first[0]["status"] == 200
    assert second[0]["status"] == 503
    assert cap.active == 0
    assert time.monotonic() - started < 5
