import asyncio
import json
import weakref
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import field_validator

from forge.agent import AgentService, AgentTaskRequest, AgentTaskResult
from forge.agent.service import PreparedContext
from forge.api.errors import ERROR_RESPONSES
from forge.api.routes.generation import require_generation_api_key
from forge.config import ForgeSettings, get_settings
from forge.context import WorkspaceError
from forge.providers import get_provider
from forge.providers.models import ChatMessage
from forge.sessions import SessionNotFoundError, SessionStore

router = APIRouter(prefix="/agent", tags=["agent"])

# Upper bound on messages sent to the provider for one task. Matches the
# AgentTaskRequest.messages limit, so a fresh request is never trimmed.
MAX_TASK_MESSAGES = 32


class AgentTaskApiRequest(AgentTaskRequest):
    """An agent task as HTTP clients may submit it: plain user messages only.

    System, assistant and tool messages carry authority the model trusts, and
    session tasks store the new messages and replay them on later turns. Only
    the server writes those roles; the CLI builds AgentTaskRequest in-process.
    """

    @field_validator("messages")
    @classmethod
    def messages_must_be_plain_user_text(cls, messages: list[ChatMessage]) -> list[ChatMessage]:
        for message in messages:
            if message.role != "user":
                raise ValueError("Agent task messages must have role 'user'")
            if message.tool_calls or message.tool_call_id is not None or message.name is not None:
                raise ValueError("Agent task messages must not carry tool calls, tool call IDs or names")
        return messages


def _history_window(stored: list[ChatMessage], new_message_count: int) -> list[ChatMessage]:
    """Return the most recent stored turns that fit beside the new messages.

    Sessions grow without limit, so the provider sees a sliding window of the
    latest turns instead of the request being rejected once the session is
    long. The window never starts on an assistant turn, so the replayed
    conversation always opens with the user's side of an exchange.
    """
    room = MAX_TASK_MESSAGES - new_message_count
    if room <= 0:
        return []
    window = stored[-room:]
    while window and window[0].role != "user":
        window = window[1:]
    return window


# One lock per (workspace, owner, session). A task holds it from reading the
# history until its exchange is saved, so a second request on the same session
# (a double submit, another tab) waits and then sees the first exchange instead
# of replaying stale history. Entries disappear once no request holds them.
# The lock is per process; with several workers, _persist_exchange still keeps
# each exchange's turns together.
_session_locks: "weakref.WeakValueDictionary[tuple[str, str, str], asyncio.Lock]" = weakref.WeakValueDictionary()


def _session_lock(workspace_root: Path, owner: str, session_id: str) -> asyncio.Lock:
    key = (str(workspace_root), owner, session_id)
    lock = _session_locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _session_locks[key] = lock
    return lock


def _load_session_window(
    workspace_root: Path, session_id: str, new_message_count: int, owner: str
) -> tuple[SessionStore, list[ChatMessage]]:
    """Open the caller's session and return the replay window (blocking; run in a thread).

    Another owner's session raises SessionNotFoundError, so it is reported as 404.
    """
    store = SessionStore(workspace_root, owner=owner)
    return store, _read_session_window(store, session_id, new_message_count)


def _open_owned_session(workspace_root: Path, session_id: str, owner: str) -> SessionStore:
    """Open the store and confirm the caller owns the session, reading no turns (blocking)."""
    store = SessionStore(workspace_root, owner=owner)
    store.require(session_id)
    return store


def _read_session_window(store: SessionStore, session_id: str, new_message_count: int) -> list[ChatMessage]:
    """Return the replay window for an already-open store (blocking; run in a thread)."""
    saved_session = store.get(session_id)
    return _history_window(
        [ChatMessage(role=turn.role, content=turn.content) for turn in saved_session.turns],
        new_message_count,
    )


def _persist_exchange(
    store: SessionStore,
    session_id: str,
    new_messages: list[ChatMessage],
    assistant_text: str,
    model: str,
    done: bool,
) -> None:
    """Save one user/assistant exchange (blocking; run in a thread).

    The complete exchange and outcome go in one transaction, so a concurrent
    request cannot observe a partial saved generation.
    """
    store.append_exchange(
        session_id,
        [*new_messages, ChatMessage(role="assistant", content=assistant_text)],
        "generation",
        {"model": model, "done": done},
    )


@router.post(
    "/tasks",
    response_model=AgentTaskResult,
    response_model_exclude_none=True,
    responses=ERROR_RESPONSES,
)
async def run_task(
    payload: AgentTaskApiRequest,
    settings: ForgeSettings = Depends(get_settings),
    owner: str = Depends(require_generation_api_key),
) -> AgentTaskResult:
    if settings.default_model not in {"ollama", "gemini", "openrouter"}:
        raise HTTPException(status_code=501)
    if settings.agent_workspace_root is None:
        raise HTTPException(status_code=503)

    # Filesystem scans and SQLite are synchronous: run them in worker threads
    # so one task cannot stall every other request on the event loop.
    try:
        if payload.session_id is None:
            service = await asyncio.to_thread(
                AgentService,
                settings.agent_workspace_root,
                get_provider(settings.default_model, settings),
                settings=settings,
            )
            return await service.run(payload)
        session_id = payload.session_id
        async with _session_lock(settings.agent_workspace_root, owner, session_id):
            store, history = await asyncio.to_thread(
                _load_session_window,
                settings.agent_workspace_root,
                session_id,
                len(payload.messages),
                owner,
            )
            new_messages = payload.messages
            payload = payload.model_copy(update={"messages": [*history, *new_messages]})
            service = await asyncio.to_thread(
                AgentService,
                settings.agent_workspace_root,
                get_provider(settings.default_model, settings),
                settings=settings,
            )
            result = await service.run(payload)
            await asyncio.to_thread(
                _persist_exchange,
                store,
                session_id,
                new_messages,
                result.generation.content,
                result.generation.model,
                result.generation.done,
            )
        return result.model_copy(update={"session_id": session_id})
    except SessionNotFoundError as exc:
        raise HTTPException(status_code=404) from exc
    except WorkspaceError as exc:
        raise HTTPException(status_code=422, detail="Workspace context could not be read.") from exc


@router.post(
    "/tasks/stream",
    responses=ERROR_RESPONSES,
)
async def stream_task(
    payload: AgentTaskApiRequest,
    settings: ForgeSettings = Depends(get_settings),
    owner: str = Depends(require_generation_api_key),
) -> StreamingResponse:
    if settings.default_model not in {"ollama", "gemini", "openrouter"}:
        raise HTTPException(status_code=501)
    if settings.agent_workspace_root is None:
        raise HTTPException(status_code=503)

    new_messages = payload.messages
    session_store: SessionStore | None = None
    try:
        service = await asyncio.to_thread(
            AgentService,
            settings.agent_workspace_root,
            get_provider(settings.default_model, settings),
            settings=settings,
        )
        # Keep malformed context paths as normal HTTP validation failures. The
        # full context must still be prepared later under the session lock.
        await asyncio.to_thread(service.validate_context_paths, payload.context_paths)
        if payload.session_id is not None:
            # Confirm ownership/existence before committing to an SSE response.
            # No history is read here: anything read before the lock could be
            # stale by the time this request holds it.
            session_store = await asyncio.to_thread(
                _open_owned_session,
                settings.agent_workspace_root,
                payload.session_id,
                owner,
            )
    except SessionNotFoundError as exc:
        raise HTTPException(status_code=404) from exc
    except WorkspaceError as exc:
        raise HTTPException(status_code=422, detail="Workspace context could not be read.") from exc

    def error_event(code: str, message: str) -> str:
        return f"event: error\ndata: {json.dumps({'error': {'code': code, 'message': message}})}\n\n"

    async def answer(
        task: AgentTaskRequest, store: SessionStore | None, prepared: PreparedContext
    ) -> AsyncIterator[str]:
        full_content: list[str] = []
        last_model = task.model
        try:
            async for chunk in service.stream(task, prepared=prepared):
                if chunk.model:
                    last_model = chunk.model
                if chunk.content:
                    full_content.append(chunk.content)
                    data = json.dumps({"content": chunk.content, "done": False, "model": last_model})
                    yield f"data: {data}\n\n"
                if chunk.done:
                    break

            if store is not None and task.session_id is not None:
                await asyncio.to_thread(
                    _persist_exchange,
                    store,
                    task.session_id,
                    new_messages,
                    "".join(full_content),
                    last_model,
                    True,
                )
            final_data = json.dumps({
                "content": "",
                "done": True,
                "model": last_model,
                "session_id": task.session_id,
            })
            yield f"data: {final_data}\n\n"
        except WorkspaceError:
            yield error_event("workspace_error", "Workspace context could not be read.")
        except Exception as exc:
            yield error_event(
                str(getattr(exc, "code", "provider_error")),
                str(getattr(exc, "public_message", "Streaming task execution failed.")),
            )

    async def event_generator() -> AsyncIterator[str]:
        if payload.session_id is None:
            try:
                prepared = await service.prepare_context(payload)
            except WorkspaceError:
                yield error_event("workspace_error", "Workspace context could not be read.")
                return
            async for event in answer(payload, None, prepared):
                yield event
            return
        # The lock is taken inside the generator, so it is only ever held
        # while the response is actually streaming and is released when the
        # stream ends or the client goes away. Order under the lock: read the
        # history, build the task, prepare context from that task, stream it,
        # persist the exchange. Nothing context-bearing is read before it.
        assert session_store is not None
        store = session_store
        async with _session_lock(settings.agent_workspace_root, owner, payload.session_id):
            try:
                history = await asyncio.to_thread(
                    _read_session_window, store, payload.session_id, len(new_messages)
                )
            except SessionNotFoundError:
                yield error_event("not_found", "The session no longer exists.")
                return
            task = payload.model_copy(update={"messages": [*history, *new_messages]})
            try:
                # Context selection must use the same history protected by
                # this lock as the generation request itself.
                prepared = await service.prepare_context(task)
            except WorkspaceError:
                yield error_event("workspace_error", "Workspace context could not be read.")
                return
            async for event in answer(task, store, prepared):
                yield event

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
