import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import field_validator

from forge.agent import AgentService, AgentTaskRequest, AgentTaskResult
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


def _load_session_window(
    workspace_root: Path, session_id: str, new_message_count: int, owner: str
) -> tuple[SessionStore, list[ChatMessage]]:
    """Open the caller's session and return the replay window (blocking; run in a thread).

    Another owner's session raises SessionNotFoundError, so it is reported as 404.
    """
    store = SessionStore(workspace_root, owner=owner)
    saved_session = store.get(session_id)
    history = _history_window(
        [ChatMessage(role=turn.role, content=turn.content) for turn in saved_session.turns],
        new_message_count,
    )
    return store, history


def _persist_exchange(
    store: SessionStore,
    session_id: str,
    new_messages: list[ChatMessage],
    assistant_text: str,
    model: str,
    done: bool,
) -> None:
    """Save one user/assistant exchange (blocking; run in a thread)."""
    store.append_turns(session_id, new_messages)
    store.append_turns(session_id, [ChatMessage(role="assistant", content=assistant_text)])
    store.append_outcome(session_id, "generation", {"model": model, "done": done})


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
        store: SessionStore | None = None
        history: list[ChatMessage] = []
        if payload.session_id:
            store, history = await asyncio.to_thread(
                _load_session_window,
                settings.agent_workspace_root,
                payload.session_id,
                len(payload.messages),
                owner,
            )
            payload = payload.model_copy(update={"messages": [*history, *payload.messages]})
        service = await asyncio.to_thread(
            AgentService,
            settings.agent_workspace_root,
            get_provider(settings.default_model, settings),
        )
        result = await service.run(payload)
        if store is not None and payload.session_id is not None:
            await asyncio.to_thread(
                _persist_exchange,
                store,
                payload.session_id,
                payload.messages[len(history) :],
                result.generation.content,
                result.generation.model,
                result.generation.done,
            )
            return result.model_copy(update={"session_id": payload.session_id})
        return result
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

    store: SessionStore | None = None
    history: list[ChatMessage] = []
    if payload.session_id:
        try:
            store, history = await asyncio.to_thread(
                _load_session_window,
                settings.agent_workspace_root,
                payload.session_id,
                len(payload.messages),
                owner,
            )
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404) from exc
        payload = payload.model_copy(update={"messages": [*history, *payload.messages]})

    try:
        service = await asyncio.to_thread(
            AgentService,
            settings.agent_workspace_root,
            get_provider(settings.default_model, settings),
        )
        built_context = await asyncio.to_thread(service._build_context, payload.context_paths)
    except WorkspaceError as exc:
        raise HTTPException(status_code=422, detail="Workspace context could not be read.") from exc

    async def event_generator() -> AsyncIterator[str]:
        full_content: list[str] = []
        last_model = payload.model
        try:
            async for chunk in service.stream(payload, context=built_context):
                if chunk.model:
                    last_model = chunk.model
                if chunk.content:
                    full_content.append(chunk.content)
                    data = json.dumps({"content": chunk.content, "done": False, "model": last_model})
                    yield f"data: {data}\n\n"
                if chunk.done:
                    break

            completed_text = "".join(full_content)
            if store is not None and payload.session_id is not None:
                await asyncio.to_thread(
                    _persist_exchange,
                    store,
                    payload.session_id,
                    payload.messages[len(history) :],
                    completed_text,
                    last_model,
                    True,
                )
            final_data = json.dumps({
                "content": "",
                "done": True,
                "model": last_model,
                "session_id": payload.session_id,
            })
            yield f"data: {final_data}\n\n"
        except WorkspaceError:
            err = json.dumps({"error": {"code": "workspace_error", "message": "Workspace context could not be read."}})
            yield f"event: error\ndata: {err}\n\n"
        except Exception as exc:
            code = getattr(exc, "code", "provider_error")
            msg = getattr(exc, "public_message", "Streaming task execution failed.")
            err = json.dumps({"error": {"code": str(code), "message": str(msg)}})
            yield f"event: error\ndata: {err}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
