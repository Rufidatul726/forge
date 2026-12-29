"""Regression tests for the streaming agent path (M-3) and per-session ordering (M-4).

M-3: /agent/tasks/stream built context with no task text, so retrieval had no
keywords, and stream() skipped research, citation checks, retries and any
overall deadline that /agent/tasks applies.

M-4: two requests on one session both read the same history, ran the model,
and appended their turns afterwards in separate transactions, so the second
request never saw the first exchange and turns could interleave.

F-01: a streaming request selected repository context from history read before
it held the session lock, so a request that waited behind another one answered
with the earlier exchange in its history but context chosen without it.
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
from forge.config import LOCAL_OWNER, ForgeSettings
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


@pytest.mark.parametrize("path", ["/api/v1/agent/tasks", "/api/v1/agent/tasks/stream"])
def test_requests_on_different_sessions_do_not_wait_for_each_other(
    monkeypatch, tmp_path: Path, path: str
) -> None:
    (tmp_path / "main.py").write_text("print('hi')\n", encoding="utf-8")

    class OverlapProvider(RecordingProvider):
        """Require both requests to reach the provider before either completes."""

        def __init__(self) -> None:
            super().__init__()
            self.entered = 0
            self.both_entered = asyncio.Event()

        async def _enter(self, request) -> None:
            self.requests.append(list(request.messages))
            self.entered += 1
            if self.entered == 2:
                self.both_entered.set()
            await asyncio.wait_for(self.both_entered.wait(), timeout=2)

        async def generate(self, request):
            await self._enter(request)
            return GenerationResult(model=request.model, content=self._answer(request))

        async def stream_generate(self, request):
            await self._enter(request)
            yield GenerationChunk(content=self._answer(request), done=True, model=request.model)

    provider = OverlapProvider()
    monkeypatch.setattr("forge.api.routes.agent.get_provider", lambda name, settings: provider)
    store = SessionStore(tmp_path)
    sessions = [store.create(f"chat {index}").id for index in range(2)]
    app = _app(tmp_path)

    async def both() -> list[httpx.Response]:
        async with _client(app) as client:
            return await asyncio.gather(*(
                _post(client, path, {
                    "model": MODEL,
                    "session_id": session_id,
                    "messages": [{"role": "user", "content": "hi"}],
                })
                for session_id in sessions
            ))

    responses = asyncio.run(both())
    assert [response.status_code for response in responses] == [200, 200]
    # A provider timeout would surface as an SSE error event, not a status code.
    assert all("event: error" not in response.text for response in responses)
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


# --- F-01: streaming context is prepared from the locked session state -----------

SYMBOL = "reconcile_ledger_zq7"
INTRODUCING_QUESTION = f"Explain what {SYMBOL} does"
# Shares no identifier with zz_ledger.py, so retrieval only finds that file when
# the earlier turn is part of the task text.
FOLLOW_UP = "Should it be renamed?"
STREAM = "/api/v1/agent/tasks/stream"


def _ledger_workspace(root: Path) -> Path:
    _workspace(root)
    (root / "zz_ledger.py").write_text(
        f"def {SYMBOL}(entries):\n    return [entry for entry in entries if not entry.cleared]\n",
        encoding="utf-8",
    )
    return root


def _included_paths(prepared: PreparedContext) -> set[str]:
    return {item.path for item in prepared.built.manifest.included_items}


def _stream_body(session_id: str, question: str) -> dict:
    return {"model": MODEL, "session_id": session_id, "messages": [{"role": "user", "content": question}]}


class GatedProvider(RecordingProvider):
    """Holds the first stream open until the test releases it."""

    def __init__(self) -> None:
        super().__init__()
        self.first_entered = asyncio.Event()
        self.release_first = asyncio.Event()

    async def stream_generate(self, request):
        self.requests.append(list(request.messages))
        if len(self.requests) == 1:
            self.first_entered.set()
            await asyncio.wait_for(self.release_first.wait(), timeout=5)
        yield GenerationChunk(content=self._answer(request), done=True, model=request.model)


async def _wait_until(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition was not reached in time")
        await asyncio.sleep(0.01)


def test_follow_up_alone_does_not_retrieve_the_introduced_file(tmp_path: Path) -> None:
    """Control: without the first turn in its history, the follow-up misses zz_ledger.py.

    This is what makes the concurrency test below meaningful: the second
    request can only see zz_ledger.py if its context was built from history that
    already contains the first exchange.
    """
    service = AgentService(_ledger_workspace(tmp_path), RecordingProvider())
    alone = AgentTaskRequest(model=MODEL, messages=[ChatMessage(role="user", content=FOLLOW_UP)])
    with_history = AgentTaskRequest(model=MODEL, messages=[
        ChatMessage(role="user", content=INTRODUCING_QUESTION),
        ChatMessage(role="assistant", content="It filters entries."),
        ChatMessage(role="user", content=FOLLOW_UP),
    ])

    without_history = asyncio.run(service.prepare_context(alone))
    assert "zz_ledger.py" not in _included_paths(without_history)
    assert SYMBOL not in without_history.text
    assert "zz_ledger.py" in _included_paths(asyncio.run(service.prepare_context(with_history)))


def test_queued_stream_prepares_context_from_the_exchange_it_waited_for(monkeypatch, tmp_path: Path) -> None:
    provider = GatedProvider()
    monkeypatch.setattr("forge.api.routes.agent.get_provider", lambda name, settings: provider)
    events: list[tuple[str, list[str]]] = []
    prepared_contexts: list[PreparedContext] = []
    original_prepare_context = AgentService.prepare_context
    original_persist = agent_routes._persist_exchange
    original_session_lock = agent_routes._session_lock
    lock_requests: list[asyncio.Lock] = []

    async def recording_prepare_context(self, task):
        events.append(("prepare", [message.content for message in task.messages]))
        prepared = await original_prepare_context(self, task)
        prepared_contexts.append(prepared)
        return prepared

    def recording_persist(store, session_id, new_messages, *args):
        events.append(("persist", [message.content for message in new_messages]))
        return original_persist(store, session_id, new_messages, *args)

    def recording_session_lock(*args):
        lock = original_session_lock(*args)
        lock_requests.append(lock)
        return lock

    monkeypatch.setattr(AgentService, "prepare_context", recording_prepare_context)
    monkeypatch.setattr(agent_routes, "_persist_exchange", recording_persist)
    monkeypatch.setattr(agent_routes, "_session_lock", recording_session_lock)
    store = SessionStore(_ledger_workspace(tmp_path))
    session_id = store.create("chat").id
    app = _app(tmp_path)

    async def scenario() -> tuple[httpx.Response, httpx.Response]:
        async with _client(app) as client:
            first = asyncio.create_task(_post(client, STREAM, _stream_body(session_id, INTRODUCING_QUESTION)))
            await asyncio.wait_for(provider.first_entered.wait(), timeout=5)
            second = asyncio.create_task(_post(client, STREAM, _stream_body(session_id, FOLLOW_UP)))
            # The second request has asked for the lock the first one holds.
            await _wait_until(lambda: len(lock_requests) == 2)
            assert lock_requests[0] is lock_requests[1] and lock_requests[1].locked()
            # ...and has prepared no context while it waits.
            assert [kind for kind, _ in events] == ["prepare"]
            provider.release_first.set()
            return await first, await second

    first_response, second_response = asyncio.run(scenario())

    for response in (first_response, second_response):
        assert response.status_code == 200
        assert "event: error" not in response.text
        assert '"done": true' in response.text
    first_answer = f"answer to {INTRODUCING_QUESTION}"
    assert events == [
        ("prepare", [INTRODUCING_QUESTION]),
        ("persist", [INTRODUCING_QUESTION]),
        ("prepare", [INTRODUCING_QUESTION, first_answer, FOLLOW_UP]),
        ("persist", [FOLLOW_UP]),
    ]
    # Repository context for the second turn includes the file the first introduced.
    second_prepared = prepared_contexts[1]
    assert "zz_ledger.py" in _included_paths(second_prepared)
    # The provider got that same context beside that same history.
    system_message, *conversation = provider.requests[1]
    assert system_message.role == "system"
    assert second_prepared.text in system_message.content
    assert SYMBOL in system_message.content
    assert [message.content for message in conversation] == [INTRODUCING_QUESTION, first_answer, FOLLOW_UP]
    assert [turn.content for turn in store.get(session_id).turns] == [
        INTRODUCING_QUESTION, first_answer, FOLLOW_UP, f"answer to {FOLLOW_UP}",
    ]


def test_stream_reads_session_history_once(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("print('hi')\n", encoding="utf-8")
    monkeypatch.setattr("forge.api.routes.agent.get_provider", lambda name, settings: RecordingProvider())
    reads: list[str] = []
    original_get = SessionStore.get

    def recording_get(self, session_id):
        reads.append(session_id)
        return original_get(self, session_id)

    monkeypatch.setattr(SessionStore, "get", recording_get)
    session_id = SessionStore(tmp_path).create("chat").id
    app = _app(tmp_path)

    async def one() -> httpx.Response:
        async with _client(app) as client:
            return await _post(client, STREAM, _stream_body(session_id, "hi"))

    assert asyncio.run(one()).status_code == 200
    assert reads == [session_id]


def test_stream_for_a_missing_session_is_a_404_before_streaming(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("print('hi')\n", encoding="utf-8")
    provider = RecordingProvider()
    monkeypatch.setattr("forge.api.routes.agent.get_provider", lambda name, settings: provider)
    app = _app(tmp_path)

    async def one() -> httpx.Response:
        async with _client(app) as client:
            return await _post(client, STREAM, _stream_body("0" * 32, "hi"))

    assert asyncio.run(one()).status_code == 404
    assert provider.requests == []


def test_stream_lock_is_released_after_a_provider_failure(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("print('hi')\n", encoding="utf-8")

    class FailsOnce(RecordingProvider):
        async def stream_generate(self, request):
            self.requests.append(list(request.messages))
            if len(self.requests) == 1:
                yield GenerationChunk(content="partial", done=False, model=request.model)
                raise ProviderUnavailableError(provider_name="fake")
            yield GenerationChunk(content=self._answer(request), done=True, model=request.model)

    provider = FailsOnce()
    monkeypatch.setattr("forge.api.routes.agent.get_provider", lambda name, settings: provider)
    store = SessionStore(tmp_path)
    session_id = store.create("chat").id
    app = _app(tmp_path)

    async def two() -> tuple[httpx.Response, httpx.Response]:
        async with _client(app) as client:
            failed = await _post(client, STREAM, _stream_body(session_id, "first"))
            # Would hang if the failed stream still held the session lock.
            succeeded = await asyncio.wait_for(_post(client, STREAM, _stream_body(session_id, "second")), 5)
            return failed, succeeded

    failed, succeeded = asyncio.run(two())

    assert "event: error" in failed.text
    assert "event: error" not in succeeded.text
    # The failed exchange was not saved, so the next turn did not replay it.
    assert [turn.content for turn in store.get(session_id).turns] == ["second", "answer to second"]


@pytest.mark.parametrize("how", ["disconnect", "cancel"])
def test_stream_lock_is_released_when_the_client_goes_away(monkeypatch, tmp_path: Path, how: str) -> None:
    (tmp_path / "main.py").write_text("print('hi')\n", encoding="utf-8")

    class Stalls(RecordingProvider):
        async def stream_generate(self, request):
            yield GenerationChunk(content="partial", done=False, model=request.model)
            await asyncio.sleep(3600)
            yield GenerationChunk(content="never", done=True, model=request.model)  # pragma: no cover

    monkeypatch.setattr("forge.api.routes.agent.get_provider", lambda name, settings: Stalls())
    store = SessionStore(tmp_path)
    session_id = store.create("chat").id
    settings = ForgeSettings(
        _env_file=None, forge_api_key=API_KEY, agent_workspace_root=tmp_path, agent_research_max_calls=0
    )
    payload = agent_routes.AgentTaskApiRequest(
        model=MODEL, session_id=session_id, messages=[ChatMessage(role="user", content="hi")]
    )

    async def scenario() -> None:
        response = await agent_routes.stream_task(payload, settings=settings, owner=LOCAL_OWNER)
        body = response.body_iterator
        assert '"partial"' in await body.__anext__()
        lock = agent_routes._session_lock(settings.agent_workspace_root, LOCAL_OWNER, session_id)
        assert lock.locked()
        if how == "disconnect":
            await body.aclose()
        else:
            pending = asyncio.ensure_future(body.__anext__())
            await asyncio.sleep(0.05)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        assert not lock.locked()

    asyncio.run(scenario())
    # An abandoned stream saves nothing.
    assert store.get(session_id).turns == []
