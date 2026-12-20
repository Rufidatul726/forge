"""Regression tests: slow, blocking context building must not stall the API.

Agent handlers are ``async``. Repository scans and SQLite used to run inline
on the event loop, so one task held up every other request, including
``/health``. They now run in worker threads.
"""

import asyncio
import threading
import time
from pathlib import Path

import httpx

from forge.agent.service import AgentService
from forge.api.main import create_app
from forge.config import ForgeSettings
from forge.providers.models import GenerationChunk, GenerationResult

API_KEY = "a" * 40
SLOW_SECONDS = 0.8


def _app(workspace: Path):
    return create_app(
        ForgeSettings(
            _env_file=None,
            forge_api_key=API_KEY,
            agent_workspace_root=workspace,
            agent_research_max_calls=0,
        )
    )


class _SlowBuild:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.finished = threading.Event()


def _make_context_building_slow(monkeypatch) -> _SlowBuild:
    original = AgentService.build_context
    state = _SlowBuild()

    def slow_build_context(self, *args, **kwargs):
        state.started.set()
        time.sleep(SLOW_SECONDS)  # stands in for a large repository scan
        state.finished.set()
        return original(self, *args, **kwargs)

    monkeypatch.setattr(AgentService, "build_context", slow_build_context)
    return state


async def _health_during_build(
    app, path: str, body: dict, state: _SlowBuild
) -> tuple[bool, httpx.Response]:
    """Return whether /health answered while context building was still running."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        task = asyncio.create_task(
            client.post(path, json=body, headers={"Authorization": f"Bearer {API_KEY}"})
        )
        # On a blocked loop this poll cannot resume until the build is over.
        while not state.started.is_set() and not task.done():
            await asyncio.sleep(0.01)
        health = await client.get("/api/v1/health")
        answered_during_build = not state.finished.is_set()
        assert health.status_code == 200
        return answered_during_build, await task


def test_health_stays_responsive_during_agent_task(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("print('hello')\n", encoding="utf-8")
    state = _make_context_building_slow(monkeypatch)

    class FakeProvider:
        async def generate(self, payload):
            return GenerationResult(model=payload.model, content="ok", done=True)

    monkeypatch.setattr("forge.api.routes.agent.get_provider", lambda name, settings: FakeProvider())

    answered_during_build, response = asyncio.run(
        _health_during_build(
            _app(tmp_path),
            "/api/v1/agent/tasks",
            {"model": "m", "messages": [{"role": "user", "content": "Explain main.py"}]},
            state,
        )
    )

    assert response.status_code == 200
    assert answered_during_build


def test_health_stays_responsive_during_streaming_task(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("print('hello')\n", encoding="utf-8")
    state = _make_context_building_slow(monkeypatch)

    class FakeStreamingProvider:
        async def stream_generate(self, payload):
            yield GenerationChunk(content="ok", done=True, model=payload.model)

    monkeypatch.setattr(
        "forge.api.routes.agent.get_provider", lambda name, settings: FakeStreamingProvider()
    )

    answered_during_build, response = asyncio.run(
        _health_during_build(
            _app(tmp_path),
            "/api/v1/agent/tasks/stream",
            {"model": "m", "messages": [{"role": "user", "content": "Explain main.py"}]},
            state,
        )
    )

    assert response.status_code == 200
    assert '"done": true' in response.text
    assert answered_during_build
