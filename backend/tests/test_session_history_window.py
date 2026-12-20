"""Regression tests: long sessions keep working through the HTTP agent endpoints.

The API used to reject any request once stored history plus the new message
exceeded 32, so every web chat locked up permanently after 16 exchanges.
"""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from forge.api.main import create_app
from forge.api.routes.agent import MAX_TASK_MESSAGES, _history_window
from forge.config import ForgeSettings
from forge.providers.models import ChatMessage, GenerationChunk, GenerationResult
from forge.sessions import SessionStore

API_KEY = "a" * 40


def _post(app, path: str, body: dict) -> httpx.Response:
    async def send() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.post(path, json=body, headers={"Authorization": f"Bearer {API_KEY}"})

    return asyncio.run(send())


def _app(workspace: Path):
    return create_app(
        ForgeSettings(
            _env_file=None,
            forge_api_key=API_KEY,
            agent_workspace_root=workspace,
            agent_research_max_calls=0,
        )
    )


def _seed(store: SessionStore, exchanges: int) -> str:
    session = store.create("Long chat")
    for index in range(exchanges):
        store.append_turns(
            session.id,
            [
                ChatMessage(role="user", content=f"question {index}"),
                ChatMessage(role="assistant", content=f"answer {index}"),
            ],
        )
    return session.id


def _replayed(messages: list[ChatMessage]) -> list[ChatMessage]:
    return [message for message in messages if message.role != "system"]


def test_history_window_keeps_latest_turns_and_starts_with_user() -> None:
    stored = [
        ChatMessage(role="user" if index % 2 == 0 else "assistant", content=str(index))
        for index in range(40)
    ]

    window = _history_window(stored, new_message_count=1)

    assert len(window) <= MAX_TASK_MESSAGES - 1
    assert window[0].role == "user"
    assert window[-1].content == "39"
    assert _history_window(stored, new_message_count=MAX_TASK_MESSAGES) == []
    assert _history_window([], new_message_count=1) == []


@pytest.mark.parametrize("exchanges", [16, 40])
def test_long_session_still_answers_and_persists(monkeypatch, tmp_path: Path, exchanges: int) -> None:
    (tmp_path / "main.py").write_text("print('hello')\n", encoding="utf-8")
    store = SessionStore(tmp_path)
    session_id = _seed(store, exchanges)
    captured: list[ChatMessage] = []

    class FakeProvider:
        async def generate(self, payload):
            captured.extend(payload.messages)
            return GenerationResult(model=payload.model, content="latest answer", done=True)

    monkeypatch.setattr("forge.api.routes.agent.get_provider", lambda name, settings: FakeProvider())

    response = _post(
        _app(tmp_path),
        "/api/v1/agent/tasks",
        {
            "model": "test-model",
            "messages": [{"role": "user", "content": "next question"}],
            "session_id": session_id,
        },
    )

    assert response.status_code == 200
    replayed = _replayed(captured)
    assert len(replayed) <= MAX_TASK_MESSAGES
    assert replayed[0].role == "user"
    assert replayed[-2].content == f"answer {exchanges - 1}"
    assert replayed[-1].content == "next question"

    # Full history is kept in storage even though only a window was replayed.
    turns = store.get(session_id).turns
    assert len(turns) == exchanges * 2 + 2
    assert [turn.content for turn in turns[-2:]] == ["next question", "latest answer"]


def test_long_session_still_streams_and_persists(monkeypatch, tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    session_id = _seed(store, 16)
    captured: list[ChatMessage] = []

    class FakeStreamingProvider:
        async def stream_generate(self, payload):
            captured.extend(payload.messages)
            yield GenerationChunk(content="streamed", done=True, model=payload.model)

    monkeypatch.setattr(
        "forge.api.routes.agent.get_provider", lambda name, settings: FakeStreamingProvider()
    )

    response = _post(
        _app(tmp_path),
        "/api/v1/agent/tasks/stream",
        {
            "model": "test-model",
            "messages": [{"role": "user", "content": "next question"}],
            "session_id": session_id,
        },
    )

    assert response.status_code == 200
    events = [
        json.loads(block.removeprefix("data: "))
        for block in response.text.strip().split("\n\n")
        if block.startswith("data: ")
    ]
    assert events[-1]["done"] is True
    assert "error" not in response.text
    replayed = _replayed(captured)
    assert len(replayed) <= MAX_TASK_MESSAGES
    assert replayed[0].role == "user"
    assert replayed[-1].content == "next question"

    turns = store.get(session_id).turns
    assert len(turns) == 34
    assert [turn.content for turn in turns[-2:]] == ["next question", "streamed"]
