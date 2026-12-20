"""Regression tests for the streaming agent path (M-3) and per-session ordering (M-4).

M-3: /agent/tasks/stream built context with no task text, so retrieval had no
keywords, and stream() skipped research, citation checks, retries and any
overall deadline that /agent/tasks applies.

M-4: two requests on one session both read the same history, ran the model,
and appended their turns afterwards in separate transactions, so the second
request never saw the first exchange and turns could interleave.
"""

import asyncio
import gc
import time
from pathlib import Path

import httpx
import pytest
from forge.agent import AgentService, AgentTaskRequest
from forge.agent.research import ResearchDiagnostics
from forge.agent.service import PreparedContext
from forge.api.main import create_app
from forge.api.routes import agent as agent_routes
from forge.config import ForgeSettings
from forge.providers.errors import ProviderTimeoutError, ProviderUnavailableError
from forge.providers.models import ChatMessage, GenerationChunk, GenerationResult
from forge.sessions import SessionStore

API_KEY = "a" * 40
MODEL = "qwen2.5-coder:7b"
TASK = "Explain how calculate_invoice_total in billing works"


def _app(workspace: Path):
    return create_app(
        ForgeSettings(
            _env_file=None,
            forge_api_key=API_KEY,
            agent_workspace_root=workspace,
            agent_research_max_calls=0,
        )
    )


def _workspace(root: Path) -> Path:
    # Enough unrelated files that the context budget cannot hold them all, so
    # billing.py is only selected if retrieval is keyed on the task text.
    for index in range(40):
        (root / f"module_{index:02d}.py").write_text(
            "\n".join(f"def helper_{index}_{line}(value):\n    return value + {line}\n" for line in range(40)),
            encoding="utf-8",
        )
    (root / "billing.py").write_text(
        "def calculate_invoice_total(lines):\n    return sum(line.amount for line in lines)\n",
        encoding="utf-8",
    )
    return root


class RecordingProvider:
    """Answers every request; records the messages each request carried."""

    name = "fake"

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.requests: list[list[ChatMessage]] = []

    def _answer(self, request) -> str:
        return f"answer to {request.messages[-1].content}"

    async def generate(self, request):
        self.requests.append(list(request.messages))
        await asyncio.sleep(self.delay)
        return GenerationResult(model=request.model, content=self._answer(request))

    async def stream_generate(self, request):
        self.requests.append(list(request.messages))
        await asyncio.sleep(self.delay)
        yield GenerationChunk(content=self._answer(request), done=False, model=request.model)
        yield GenerationChunk(content="", done=True, model=request.model)


async def _post(client: httpx.AsyncClient, path: str, body: dict) -> httpx.Response:
    return await client.post(path, json=body, headers={"Authorization": f"Bearer {API_KEY}"})


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")



# --- M-3: one context path for both endpoints -----------------------------------


def test_stream_and_run_send_the_model_the_same_context(monkeypatch, tmp_path: Path) -> None:
    provider = RecordingProvider()
    monkeypatch.setattr("forge.api.routes.agent.get_provider", lambda name, settings: provider)
    app = _app(_workspace(tmp_path))
    body = {"model": MODEL, "messages": [{"role": "user", "content": TASK}]}

    async def both() -> None:
        async with _client(app) as client:
            assert (await _post(client, "/api/v1/agent/tasks", body)).status_code == 200
            assert (await _post(client, "/api/v1/agent/tasks/stream", body)).status_code == 200

    asyncio.run(both())

    run_system, stream_system = (messages[0] for messages in provider.requests)
    assert run_system.role == stream_system.role == "system"
    assert "calculate_invoice_total" in stream_system.content
    assert stream_system.content == run_system.content


def _service(tmp_path: Path, provider, **kwargs) -> tuple[AgentService, AgentTaskRequest]:
    (tmp_path / "main.py").write_text("print('hi')\n", encoding="utf-8")
    service = AgentService(tmp_path, provider, **kwargs)
    task = AgentTaskRequest(model=MODEL, messages=[ChatMessage(role="user", content="hi")])
    return service, task


async def _collect(service: AgentService, task: AgentTaskRequest, prepared=None) -> list[GenerationChunk]:
    return [chunk async for chunk in service.stream(task, prepared=prepared)]


def test_research_answers_are_checked_before_anything_is_streamed(tmp_path: Path) -> None:
    class NoStreaming(RecordingProvider):
        async def stream_generate(self, request):
            raise AssertionError("a research answer must not stream unchecked")
            yield  # pragma: no cover

    service, task = _service(tmp_path, NoStreaming())
    checked: list[str] = []

    async def fake_repair(task, messages, response, diagnostics, *args, **kwargs):
        checked.append(response.content)
        return response.model_copy(update={"content": "checked answer [0123456789abcdef:01234567]"})

    service._repair_research_answer = fake_repair  # type: ignore[method-assign]
    prepared = PreparedContext(service.build_context([]), "context", ResearchDiagnostics(performed=True))

    chunks = asyncio.run(_collect(service, task, prepared))

    assert checked == ["answer to hi"]
    assert [(chunk.content, chunk.done) for chunk in chunks] == [
        ("checked answer [0123456789abcdef:01234567]", True)
    ]


def test_stalled_stream_stops_at_the_overall_deadline(tmp_path: Path) -> None:
    class Trickle(RecordingProvider):
        async def stream_generate(self, request):
            yield GenerationChunk(content="partial", done=False, model=request.model)
            await asyncio.sleep(3600)
            yield GenerationChunk(content="never", done=True, model=request.model)  # pragma: no cover

    service, task = _service(tmp_path, Trickle(), provider_total_budget_seconds=0.3)
    received: list[str] = []

    async def consume() -> None:
        async for chunk in service.stream(task):
            received.append(chunk.content)

    started = time.monotonic()
    with pytest.raises(ProviderTimeoutError):
        asyncio.run(consume())

    assert received == ["partial"]
    assert time.monotonic() - started < 5


def test_transient_failure_before_first_chunk_is_retried(tmp_path: Path) -> None:
    class FlakyOnce(RecordingProvider):
        calls = 0

        async def stream_generate(self, request):
            FlakyOnce.calls += 1
            if FlakyOnce.calls == 1:
                raise ProviderUnavailableError(provider_name="fake")
            yield GenerationChunk(content="ok", done=True, model=request.model)

    service, task = _service(tmp_path, FlakyOnce())

    chunks = asyncio.run(_collect(service, task))

    assert FlakyOnce.calls == 2
    assert [chunk.content for chunk in chunks] == ["ok"]


def test_failure_after_text_was_sent_is_not_retried(tmp_path: Path) -> None:
    class FailsMidway(RecordingProvider):
        calls = 0

        async def stream_generate(self, request):
            FailsMidway.calls += 1
            yield GenerationChunk(content="partial", done=False, model=request.model)
            raise ProviderUnavailableError(provider_name="fake")

    service, task = _service(tmp_path, FailsMidway())

    with pytest.raises(ProviderUnavailableError):
        asyncio.run(_collect(service, task))
    assert FailsMidway.calls == 1


# --- M-4: one request at a time per session --------------------------------------


@pytest.mark.parametrize("path", ["/api/v1/agent/tasks", "/api/v1/agent/tasks/stream"])
def test_concurrent_requests_on_one_session_run_in_order(monkeypatch, tmp_path: Path, path: str) -> None:
    (tmp_path / "main.py").write_text("print('hi')\n", encoding="utf-8")
    provider = RecordingProvider(delay=0.2)
    monkeypatch.setattr("forge.api.routes.agent.get_provider", lambda name, settings: provider)
    store = SessionStore(tmp_path)
    session_id = store.create("chat").id
    app = _app(tmp_path)

    async def both() -> list[httpx.Response]:
        async with _client(app) as client:
            return await asyncio.gather(*(
                _post(client, path, {
                    "model": MODEL,
                    "session_id": session_id,
                    "messages": [{"role": "user", "content": question}],
                })
                for question in ("first question", "second question")
            ))

    responses = asyncio.run(both())

    assert [response.status_code for response in responses] == [200, 200]
    turns = [(turn.role, turn.content) for turn in store.get(session_id).turns]
    assert [role for role, _ in turns] == ["user", "assistant", "user", "assistant"]
    for (_, question), (_, answer) in zip(turns[::2], turns[1::2], strict=True):
        assert answer == f"answer to {question}"
    # The later request saw the earlier exchange instead of stale history.
    later = provider.requests[1]
    assert [message.content for message in later[1:]] == [content for _, content in turns[:3]]


def test_stream_context_is_prepared_after_the_session_lock(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("print('hi')\n", encoding="utf-8")
    provider = RecordingProvider(delay=0.1)
    monkeypatch.setattr("forge.api.routes.agent.get_provider", lambda name, settings: provider)
    prepared_message_sets: list[list[str]] = []
    original_prepare_context = AgentService.prepare_context

    async def record_prepared_context(self, task):
        prepared_message_sets.append([message.content for message in task.messages])
        return await original_prepare_context(self, task)

    monkeypatch.setattr(AgentService, "prepare_context", record_prepared_context)
    session_id = SessionStore(tmp_path).create("chat").id
    app = _app(tmp_path)

    async def both() -> None:
        async with _client(app) as client:
            responses = await asyncio.gather(*(
                _post(client, "/api/v1/agent/tasks/stream", {
                    "model": MODEL,
                    "session_id": session_id,
                    "messages": [{"role": "user", "content": question}],
                })
                for question in ("first question", "second question")
            ))
        assert [response.status_code for response in responses] == [200, 200]

    asyncio.run(both())

    assert len(prepared_message_sets) == 2
    assert any(len(messages) > 1 for messages in prepared_message_sets)


def test_requests_on_different_sessions_do_not_wait_for_each_other(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("print('hi')\n", encoding="utf-8")

    class OverlapProvider(RecordingProvider):
        """Require both requests to reach the provider before either completes."""

        def __init__(self) -> None:
            super().__init__()
            self.entered = 0
            self.both_entered = asyncio.Event()

        async def generate(self, request):
            self.requests.append(list(request.messages))
            self.entered += 1
            if self.entered == 2:
                self.both_entered.set()
            await asyncio.wait_for(self.both_entered.wait(), timeout=2)
            return GenerationResult(model=request.model, content=self._answer(request))

    provider = OverlapProvider()
    monkeypatch.setattr("forge.api.routes.agent.get_provider", lambda name, settings: provider)
    store = SessionStore(tmp_path)
    sessions = [store.create(f"chat {index}").id for index in range(2)]
    app = _app(tmp_path)

    async def both() -> list[httpx.Response]:
        async with _client(app) as client:
            return await asyncio.gather(*(
                _post(client, "/api/v1/agent/tasks", {
                    "model": MODEL,
                    "session_id": session_id,
                    "messages": [{"role": "user", "content": "hi"}],
                })
                for session_id in sessions
            ))

    responses = asyncio.run(both())
    assert [response.status_code for response in responses] == [200, 200]
    assert provider.entered == 2


def test_session_locks_are_released_after_use(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("print('hi')\n", encoding="utf-8")
    monkeypatch.setattr("forge.api.routes.agent.get_provider", lambda name, settings: RecordingProvider())
    session_id = SessionStore(tmp_path).create("chat").id
    app = _app(tmp_path)

    async def one() -> None:
        async with _client(app) as client:
            for path in ("/api/v1/agent/tasks", "/api/v1/agent/tasks/stream"):
                response = await _post(client, path, {
                    "model": MODEL,
                    "session_id": session_id,
                    "messages": [{"role": "user", "content": "hi"}],
                })
                assert response.status_code == 200

    asyncio.run(one())
    gc.collect()

    assert not any(key[2] == session_id for key in list(agent_routes._session_locks))
